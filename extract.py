"""
RedGifs Frame Extractor  (layout A: dark sidebar workspace)
-----------------------
Paste a RedGifs link (or a direct .mp4/.webm/.gif URL, or open a local file),
extract every frame, browse them as thumbnails, tick the ones you want and
save them as full-resolution PNG/JPG images. Optionally auto-caption the saved
frames (N.png -> N.txt) with a vision model served by LM Studio, then review/edit them.

Requirements:  pip install requests opencv-python pillow   (optional: tkinterdnd2 for drag & drop)
Run:           python redgifs_frame_extractor.py
"""

import datetime
import hashlib
import html
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import tkinter as tk
import webbrowser
from tkinter import filedialog, messagebox, simpledialog, ttk

import cv2
import numpy as np
import requests
from PIL import Image, ImageTk

try:                                    # optional: drag & drop of links / files (pip install tkinterdnd2)
    from tkinterdnd2 import DND_FILES, DND_TEXT, TkinterDnD
    HAVE_DND = True
    _TkBase = TkinterDnD.Tk
except Exception:  # noqa: BLE001
    HAVE_DND = False
    _TkBase = tk.Tk

# Folders live next to the script (or next to the .exe if packaged with PyInstaller).
if getattr(sys, "frozen", False):
    BASE_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOWNLOAD_DIR = os.path.join(BASE_DIR, "downloads")   # downloaded videos are kept here
FRAMES_DIR = os.path.join(BASE_DIR, "frames")        # default location offered for saved frames

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
AUTH_URL = "https://api.redgifs.com/v2/auth/temporary"
GIF_URL = "https://api.redgifs.com/v2/gifs/{}"

THUMB_W, THUMB_H = 190, 120
PAD = 10
LABEL_H = 20
CELL_W = THUMB_W + PAD * 2
CELL_H = THUMB_H + LABEL_H + PAD * 2

# Palette (graphite dark theme)
BG = "#141518"            # window / grid background
PANEL = "#1a1c20"         # header, sidebar, bars
CELL_BG = "#1d1f23"       # thumbnail cards
CELL_SEL_BG = "#1b2536"
FIELD = "#111215"         # inputs
RAISED = "#23262b"        # buttons
RAISED_HOVER = "#2b2f35"
BORDER = "#2a2d33"
BORDER_HI = "#363a42"
TEXT = "#e6e8eb"
MUTED = "#9aa1ab"
ACCENT = "#2f6fe4"
ACCENT_HOVER = "#3a7bf0"
SEL_COLOR = "#4c9aff"
OK_GREEN = "#35b36b"
UI_FONT = "Segoe UI"


# --------------------------------------------------------------------------
# Networking
# --------------------------------------------------------------------------
def resolve_video_url(link: str):
    """Return (direct_video_url, suggested_name) for a RedGifs link or direct URL."""
    link = link.strip()
    if re.search(r"\.(mp4|webm|gif|mkv|mov)(\?.*)?$", link, re.I) and "redgifs.com/watch" not in link:
        name = os.path.splitext(os.path.basename(link.split("?")[0]))[0]
        return link, name or "video"

    m = re.search(r"redgifs\.com/(?:watch|ifr|i)/([A-Za-z0-9_-]+)", link)
    if not m:
        raise ValueError("Couldn't find a RedGifs ID in that link.")
    gif_id = m.group(1).split("-")[0].lower()

    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Referer": "https://www.redgifs.com/"})
    tok = s.get(AUTH_URL, timeout=20)
    tok.raise_for_status()
    token = tok.json()["token"]

    r = s.get(GIF_URL.format(gif_id), headers={"Authorization": f"Bearer {token}"}, timeout=20)
    if r.status_code == 404:
        raise ValueError("That RedGif wasn't found (deleted or private?).")
    r.raise_for_status()
    urls = r.json()["gif"]["urls"]
    video = urls.get("hd") or urls.get("sd")
    if not video:
        raise ValueError("No downloadable video URL was returned.")
    return video, gif_id


def next_file_number(folder: str) -> int:
    """Return the next free number for saved frames: 1 in an empty folder, otherwise
    one more than the highest 'N.png' / 'N.jpg' already there (any image extension counts,
    so PNG and JPG saves share one sequence)."""
    highest = 0
    for name in os.listdir(folder):
        m = re.fullmatch(r"(\d+)\.(png|jpe?g)", name, re.I)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


def apply_crop(frame, crop):
    """Crop a frame (numpy array) to crop = (x0, y0, x1, y1), given as fractions of the frame."""
    if not crop:
        return frame
    h, w = frame.shape[:2]
    x0, y0 = int(round(crop[0] * w)), int(round(crop[1] * h))
    x1, y1 = int(round(crop[2] * w)), int(round(crop[3] * h))
    x0, y0 = max(0, min(x0, w - 1)), max(0, min(y0, h - 1))
    x1, y1 = max(x0 + 1, min(x1, w)), max(y0 + 1, min(y1, h))
    return np.ascontiguousarray(frame[y0:y1, x0:x1])


def detect_watermark_crop(video_path, samples=40, max_cut=0.25, margin=0.015):
    """Guess a crop that removes a static watermark/logo near the frame edges.

    Idea: sample frames across the clip. A watermark stays pixel-for-pixel the same while the
    picture underneath changes, so it shows up as small, sharp-edged, unchanging blobs near the
    edges. For each blob we pick the thinnest strip (top, bottom, left or right) that removes it.
    Returns (crop, message); crop = (x0, y0, x1, y1) as fractions, or None if nothing was found.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, "Couldn't open the video."
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    def prep(f):
        h, w = f.shape[:2]
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        if w > 480:
            g = cv2.resize(g, (480, max(1, int(h * 480.0 / w))), interpolation=cv2.INTER_AREA)
        return g.astype(np.float32)

    frames = []
    if total > samples:
        for i in np.linspace(0, total - 1, samples).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                frames.append(prep(f))
    if len(frames) < max(6, samples // 2):        # seeking failed or clip is short: read in order
        cap.release()
        cap = cv2.VideoCapture(video_path)
        frames, step, idx = [], max(1, total // samples) if total else 2, 0
        while len(frames) < samples:
            ok, f = cap.read()
            if not ok:
                break
            if idx % step == 0:
                frames.append(prep(f))
            idx += 1
    cap.release()
    if len(frames) < 6:
        return None, "Not enough frames to analyse."
    shape = frames[0].shape
    frames = [f for f in frames if f.shape == shape]

    arr = np.stack(frames)
    H, W = shape
    std = arr.std(axis=0)
    med = np.median(arr, axis=0).astype(np.uint8)

    motion = float(np.percentile(std, 75))
    if motion < 4.0:
        return None, ("The video barely moves, so a watermark can't be told apart from the "
                      "background. Drag a crop by hand instead.")

    mag = cv2.magnitude(cv2.Sobel(med, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(med, cv2.CV_32F, 0, 1, ksize=3))
    edges = mag > max(40.0, float(np.percentile(mag, 93)))
    static = std < max(3.0, motion * 0.3)
    cand = ((edges & static).astype(np.uint8)) * 255
    kern = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9))
    cand = cv2.dilate(cv2.morphologyEx(cand, cv2.MORPH_CLOSE, kern), kern)

    band = 0.25                                   # watermarks live near the edges
    zone = np.zeros_like(cand)
    zone[:int(H * band), :] = 255
    zone[int(H * (1 - band)):, :] = 255
    zone[:, :int(W * band)] = 255
    zone[:, int(W * (1 - band)):] = 255
    cand = cv2.bitwise_and(cand, zone)
    if cand.mean() / 255.0 > 0.35:
        return None, ("Too much of the picture is static to pick out a watermark. "
                      "Drag a crop by hand instead.")

    n, _labels, stats, _c = cv2.connectedComponentsWithStats(cand)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 0.0004 * W * H:                 # specks
            continue
        if w * h > 0.08 * W * H:                  # too big to be a logo: probably static scenery
            continue
        boxes.append((x, y, w, h))
    if not boxes:
        return None, "No static watermark found near the edges."

    cut = {"l": 0.0, "t": 0.0, "r": 0.0, "b": 0.0}
    found = skipped = 0
    for x, y, w, h in sorted(boxes, key=lambda b: -b[2] * b[3])[:4]:
        options = {"t": (y + h) / H, "b": (H - y) / H, "l": (x + w) / W, "r": (W - x) / W}
        side = min(options, key=options.get)      # the thinnest strip that covers it
        c = options[side] + margin
        if c > max_cut:
            skipped += 1
            continue
        cut[side] = max(cut[side], c)
        found += 1
    if not found:
        return None, (f"Found something that looks like a watermark, but cropping it out would "
                      f"remove more than {int(max_cut * 100)}% of the frame. Check it by hand.")
    crop = (cut["l"], cut["t"], 1 - cut["r"], 1 - cut["b"])
    note = f"Found {found} possible watermark(s)"
    if skipped:
        note += f" ({skipped} more would need too large a cut and was skipped)"
    return crop, note + ". Check the preview and adjust if needed."


def download_file(url: str, dest: str, progress_cb, should_stop=None):
    headers = {"User-Agent": UA, "Referer": "https://www.redgifs.com/"}
    with requests.get(url, headers=headers, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=64 * 1024):
                if should_stop and should_stop():
                    raise InterruptedError("stopped")
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        progress_cb(done / total)


# --------------------------------------------------------------------------
# Auto-captioning (talks to a local OpenAI-compatible server such as LM Studio)
# --------------------------------------------------------------------------
import base64
import difflib
import io
import json

SETTINGS_PATH = os.path.join(BASE_DIR, "settings.json")
PROJECTS_DIR = os.path.join(BASE_DIR, "projects")
PRESETS_PATH = os.path.join(BASE_DIR, "presets.json")
TRASH_NAME = "_trash"                         # deleted images are moved here, not erased
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

DEFAULT_PROMPT = (
    "Write a training caption for this image. Describe it in one to three plain, factual "
    "sentences: who or what is shown, their pose and action, clothing, the setting, the "
    "lighting and the camera framing. Do not mention image quality, watermarks, text "
    "overlays, or that it is an image or video. Do not add analysis, commentary or "
    "explanations, and never refer to these instructions or to any description you were "
    "given. Do not use lists or markdown. Start "
    "directly with the subject, never with phrases like 'Based on the image', 'In this "
    "image' or 'This image shows'. Output only the caption."
)

DEFAULT_SETTINGS = {
    "server_url": "http://localhost:1234/v1",   # LM Studio's default local server address
    "model": "",
    "trigger": "",
    "prompt": DEFAULT_PROMPT,
    "skip_existing": True,
    "auto_caption": False,
    "max_tokens": 200,
    "strip_setting": False,
    "strip_clothing": False,
    "accuracy_rules": True,     # tell the model to describe only what is clearly visible
    "verify": False,            # second pass: the model checks its own caption against the image
    "image_size": 1024,         # longest side (px) of the image sent to the model
    "temperature": 0.1,         # lower = fewer invented details
    "learn": True,              # remember captions you correct and show them to the model as examples
    "n_examples": 3,            # how many of your corrected captions to show the model
    "context_frames": 0,        # neighbouring frames of the same clip to show as context (each side)
    "last_project": "",
    "never_mention": "",        # words that must never appear in a caption (removed afterwards)
    "action_pass": False,       # look at the action first, then write the caption from that
    "samples": 1,               # caption several times and keep the most typical one
}

# Settings that belong to a project (a concept/dataset). The rest (server, model...) are global.
PROJECT_KEYS = ("prompt", "trigger", "strip_setting", "strip_clothing", "accuracy_rules",
                "verify", "skip_existing", "never_mention", "action_pass")
_project = {"name": None}                     # the active project, or None


_SETTING_WORDS = ("setting", "location", "background", "surroundings", "environment", "scenery",
                  "room", "furniture")
_CLOTHING_WORDS = ("clothing", "clothes", "outfits?", "attire", "accessories",
                   "what (?:they|she|he|everyone|anyone) (?:is|are) wearing")


def _drop_list_items(text, words):
    """Remove an item from a comma list in the prompt ('pose, clothing, the setting, lighting')
    so the prompt doesn't ask for something the checkbox says to leave out."""
    w = "|".join(words)
    # one item, or a pair like "the setting and background"
    item = rf"(?:the |their |any )?(?:{w})(?:\s+(?:and|or)\s+(?:the |their )?(?:{w}))*"
    text = re.sub(rf",\s*(?:and\s+)?{item}\b(?=\s*[,.;:)])", "", text, flags=re.I)   # ", clothing,"
    text = re.sub(rf"(?:(?<=, )|(?<=: )){item}\b\s*,\s*", "", text, flags=re.I)       # "clothing, ..."
    text = re.sub(rf"\s+and\s+{item}\b", "", text, flags=re.I)                         # " and the setting"
    return text


ACCURACY_NOTE = ("\n\nAccuracy: describe only what is clearly visible in this image. Do not guess, "
                 "infer, or fill in details that are not visible or that are merely typical of this "
                 "kind of scene. If something is unclear, leave it out. Count the people or subjects "
                 "carefully and describe each one correctly.")


def leave_out_note(strip_setting=False, strip_clothing=False):
    """The short amendment added when the Setting / Clothing boxes are ticked ('' if neither)."""
    left_out = []
    if strip_setting:
        left_out.append("any description of the setting, location, room, furniture or background")
    if strip_clothing:
        left_out.append("any mention of clothing, accessories or what anyone is wearing")
    if not left_out:
        return ""
    return ("\n\nOne amendment to the instructions above: leave out " + " and ".join(left_out) + ". "
            "Everything else above still applies in full, including how long and detailed the "
            "caption should be. Spend that space on the subjects, their positions and movements, "
            "the action taking place, interactions, expressions, and the camera angle and framing.")


def build_prompt(base, strip_setting=False, strip_clothing=False, accuracy=False):
    """Apply the tick boxes to the user's prompt without weakening it.

    The user's own prompt stays in charge: left-out items are removed from any list in it, and
    short notes are added after it (accuracy, then the leave-out amendment)."""
    if not (strip_setting or strip_clothing or accuracy):
        return base
    text = base
    if strip_setting:
        text = _drop_list_items(text, _SETTING_WORDS)
    if strip_clothing:
        text = _drop_list_items(text, _CLOTHING_WORDS)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" +([,.;:])", r"\1", text)
    notes = (ACCURACY_NOTE if accuracy else "") + leave_out_note(strip_setting, strip_clothing)
    return text.rstrip() + notes


def safe_name(name):
    return re.sub(r"[^\w .-]", "_", name or "").strip(" .")[:60]


def project_file(name):
    return os.path.join(PROJECTS_DIR, safe_name(name) + ".json")


def list_projects():
    try:
        return sorted(os.path.splitext(n)[0] for n in os.listdir(PROJECTS_DIR) if n.lower().endswith(".json"))
    except OSError:
        return []


def load_project(name):
    data = {"name": name, "dataset_dir": "", "crop": None, "view": {}, "caption": {}}
    try:
        with open(project_file(name), "r", encoding="utf-8") as f:
            data.update(json.load(f))
    except (OSError, ValueError):
        pass
    return data


def save_project(name, data):
    try:
        os.makedirs(PROJECTS_DIR, exist_ok=True)
        save_json(project_file(name), data)
    except OSError:
        pass


def _read_global_settings():
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def load_settings():
    """Defaults, then settings.json, then (if a project is active) that project's caption settings."""
    s = dict(DEFAULT_SETTINGS)
    s.update(_read_global_settings())
    if _project["name"]:
        s.update(load_project(_project["name"]).get("caption", {}))
    return s


def update_settings(**kw):
    if _project["name"]:
        mine = {k: v for k, v in kw.items() if k in PROJECT_KEYS}
        if mine:
            proj = load_project(_project["name"])
            proj.setdefault("caption", {}).update(mine)
            save_project(_project["name"], proj)
        kw = {k: v for k, v in kw.items() if k not in PROJECT_KEYS}
    if not kw:
        return
    d = _read_global_settings()
    d.update(kw)
    try:
        save_json(SETTINGS_PATH, d)
    except OSError:
        pass


def list_images(folder):
    out = [os.path.join(folder, n) for n in os.listdir(folder) if n.lower().endswith(IMAGE_EXTS)]

    def key(p):
        stem = os.path.splitext(os.path.basename(p))[0]
        return (0, int(stem), "") if stem.isdigit() else (1, 0, stem.lower())
    return sorted(out, key=key)


def caption_path(img_path):
    return os.path.splitext(img_path)[0] + ".txt"


def has_good_caption(img_path):
    """A caption file exists and isn't a saved refusal / empty file."""
    try:
        with open(caption_path(img_path), "r", encoding="utf-8") as f:
            t = f.read().strip()
    except OSError:
        return False
    return bool(t) and not is_refusal(t)


def write_caption(img_path, text):
    with open(caption_path(img_path), "w", encoding="utf-8") as f:
        f.write(text.strip() + "\n")


def read_caption(img_path):
    try:
        with open(caption_path(img_path), "r", encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def encode_image(path, max_side=1024):
    """Downscale (the model doesn't need full resolution) and return a base64 JPEG."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _api(base_url):
    return base_url.strip().rstrip("/")


def list_models(base_url):
    try:
        r = requests.get(_api(base_url) + "/models", timeout=8)
        r.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"Couldn't reach the server at {base_url}.\n"
                           "Is LM Studio's local server running (Developer tab → Start Server)?\n"
                           f"({e.__class__.__name__})") from None
    return [m["id"] for m in r.json().get("data", [])]


_REFUSAL_RE = re.compile(
    r"^(i['’]?m sorry|i am sorry|sorry|i can['’]?t|i cannot|i can not|i won['’]?t|"
    r"i['’]?m (unable|not able)|i am (unable|not able)|unable to|as an ai)", re.I)


def is_refusal(text):
    """True if a (short) model reply is a refusal such as "I can't help with that."."""
    t = (text or "").strip()
    return 0 < len(t) < 300 and bool(_REFUSAL_RE.match(t))


_OPENER_RES = [re.compile(p, re.I) for p in (
    # "Based on the image provided, ..." / "From this image, I can see ..."
    r"^(based on|judging (by|from)|from|looking at|according to)\s+(the|this)\s+"
    r"(provided\s+|given\s+|above\s+)?(image|photo|photograph|picture|frame|screenshot)"
    r"(\s+(provided|given|above))?\s*,?\s*(i can see( that)?|it appears( that)?|we can see( that)?)?\s*,?\s*",
    # "In this image, there is ..." / "In the picture, we see ..."
    r"^in\s+(the|this)\s+(provided\s+|given\s+)?(image|photo|photograph|picture|frame)"
    r"(\s+(provided|given))?\s*,?\s*(there (is|are)|we (can )?see|i (can )?see)?\s*,?\s*",
    # "The image shows ..." / "This photo depicts ..."
    r"^(the|this)\s+(image|photo|photograph|picture|frame|screenshot)\s+"
    r"(shows|depicts|features|captures|displays|portrays|presents|contains|appears to show)(\s+that)?\s*:?\s*",
    # "Here is a caption for the image:" / "Caption:"
    r"^here(?:'s|’s| is)\s+(a|the)\s+(detailed\s+)?(caption|description)(\s+for\s+(the|this)\s+image)?\s*:?\s*",
    r"^(caption|description|analysis|image description|description of the image)\s*:\s*",
    # Any "Here is ... :" lead-in, e.g. "Here is an analysis of what is depicted:"
    r"^here(?:'s|’s| is| are)\b[^:]{0,100}:\s*",
)]

# Trailing commentary where the model talks about the prompt instead of the picture,
# e.g. ', consistent with a "bad dragon" theme as mentioned in your description'.
_META_CLAUSE_RE = re.compile(
    r",?\s*(?:which is\s+|and is\s+|that is\s+)?(?:(?:consistent|in line|aligned) with|matching|reflecting|fitting)"
    r"[^.]*?\b(?:as|per)\s+(?:mentioned|described|stated|noted|specified|indicated|requested|given)"
    r"\s+(?:in|by)\s+(?:your|the|this)\s+[^.]*"
    r"|,?\s*\b(?:as|per)\s+(?:mentioned|described|stated|noted|specified|indicated|requested|given)"
    r"\s+(?:in|by)\s+(?:your|the|this)\s+(?:description|prompt|request|instructions?|caption|text)\b[^.]*"
    r"|,?\s*(?:which is\s+|and is\s+|that is\s+)?(?:(?:consistent|in line|aligned) with|matching|reflecting|fitting)"
    r"[^.]*?\b(?:your|the given|the provided)\s+(?:description|prompt|request|instructions?)\b[^.]*"
    r"|,?\s*\bas\s+you\s+(?:mentioned|requested|described|instructed|said)\b[^.]*",
    re.I)
_META_SENTENCE_RE = re.compile(
    r"\b(?:your|the given|the provided|this)\s+(?:description|prompt|request|instructions?)\b"
    r"|\bas\s+(?:you\s+)?(?:mentioned|requested|instructed)\b|\bthe description you\b", re.I)


def strip_preamble(text):
    """Remove filler openers ('Based on the image provided,', 'Here is an analysis…:') and
    commentary about the prompt ('…as mentioned in your description') from a caption."""
    original = text.strip()
    t = original
    for _ in range(3):                      # openers can be stacked
        before = t
        for rx in _OPENER_RES:
            t = rx.sub("", t, count=1).lstrip()
        if t == before:
            break
    kept = []
    for s in re.split(r"(?<=[.!?])\s+", t):
        if _META_SENTENCE_RE.search(s):
            # A commentary sentence ("This matches the theme as mentioned in your description.")
            # is dropped; a real description with a commentary clause tacked on is trimmed.
            if re.match(r"(this|that|these|it|the (image|scene|picture))\b", s, re.I):
                continue
            s = _META_CLAUSE_RE.sub("", s).strip()
            if _META_SENTENCE_RE.search(s):
                continue
        else:
            s = _META_CLAUSE_RE.sub("", s).strip()
        if s and re.search(r"\w", s):
            kept.append(s if s[-1] in ".!?" else s + ".")
    if kept:
        t = " ".join(kept)
    t = t.strip()
    if not t:
        return original
    return t[0].upper() + t[1:]


_MODS = (r"long|short|shoulder-length|medium|medium-length|blonde|blond|brown|brunette|black|red|auburn|dark|"
         r"light|grey|gray|white|silver|pink|blue|green|purple|curly|straight|wavy|messy|tousled|loose|"
         r"tied|pulled|slicked|wet|thick|thin|shiny|styled|bleached|dyed|golden|ginger|bald|shaved|"
         r"braided|bunched|up|down|back")
_DET = r"(?:(?:her|his|their|its|a|an|the)\s+)?"


def parse_terms(text):
    """'hair, tattoos; piercing' -> ['hair', 'tattoos', 'piercing']"""
    return [t.strip().lower() for t in re.split(r"[,;\n]", text or "") if t.strip()]


def strip_terms(text, terms):
    """Remove every mention of the given words (and the little phrase around each, such as
    'with long red hair') from a caption. A sentence that is only about the word is dropped.
    Models often ignore 'don't mention X' in a prompt, so this is done afterwards."""
    terms = [t for t in terms if t]
    if not terms:
        return text
    alt = "|".join(re.escape(t) for t in terms)
    word = rf"(?<![A-Za-z])(?:[A-Za-z]+-)?(?:{alt})[A-Za-z]*"
    mods = rf"(?:(?:{_MODS})\s*,?\s*(?:and\s+)?){{0,3}}"
    noun = rf"{_DET}{mods}{word}"
    out = []
    compound = rf"(?<![A-Za-z])[A-Za-z]+-(?:{alt})[a-z]*\s+"            # 'blonde-haired '
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        sent = re.sub(compound, "", sent, flags=re.I)
        if not re.search(word, sent, re.I):
            out.append(sent)
            continue
        if re.match(rf"\s*{noun}\b", sent, re.I):                      # the sentence is about it
            continue
        tail = r"(?:\s+(?:tied|pulled|pinned|slicked|swept|braided)(?:\s+(?:back|up|down))?)?"
        s2 = re.sub(rf",?\s*(?:and\s+)?(?:(?:with|in|by|through|over|on)\s+)?{noun}{tail}", "", sent, flags=re.I)
        s2 = re.sub(r"\b(?:in|on|with|through|by|into|over|and|her|his|their)\s*(?=[,.;!?]|$)", "", s2)
        s2 = re.sub(r"\s+([,.;!?])", r"\1", s2)
        s2 = re.sub(r"\s{2,}", " ", s2).strip(" ,;")
        if len(re.findall(r"[A-Za-z]+", s2)) >= 3:
            out.append(s2 if s2[-1] in ".!?" else s2 + ".")
    return " ".join(out).strip()


def tidy_caption(text, trigger="", banned=None):
    """strip_preamble (and banned words) for an already-saved caption that may start with the
    trigger phrase."""
    t = (trigger or "").strip().rstrip(".,;: ")
    head, body = "", text
    if t and text.startswith(t + ". "):
        head, body = f"{t}. ", text[len(t) + 2:]
    body = strip_preamble(body)
    if banned:
        nb = strip_terms(body, banned)
        if len(nb.split()) >= 4:
            body = nb
    return head + body


def clean_caption(text, trigger):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I)
    text = re.sub(r"\s+", " ", text).strip().strip('"').strip()
    if not text:
        raise RuntimeError("The model returned an empty caption.")
    text = strip_preamble(text)
    if is_refusal(text):
        raise RuntimeError(f"The model refused: “{text}”. Try a model that doesn't "
                           "refuse (see the notes), or a different prompt.")
    t = (trigger or "").strip()
    if t:
        text = f"{t.rstrip('.,;: ')}. {text}"
    return text


VERIFY_TEMPLATE = (
    "Below is a draft caption written for this image.\n\nDRAFT CAPTION:\n{draft}\n\n"
    "Check every statement in the draft against the image. Remove or correct anything that is "
    "wrong, guessed, or not clearly visible, including the number of people or subjects and what "
    "they are doing. Do not add new details unless they are clearly visible and important. Where "
    "the draft is correct, keep its wording, style and length. Output only the corrected caption, "
    "with no commentary and no mention of the draft."
)


def with_note(prompt, note, clip_note=""):
    """Add the user's notes (about the whole clip and/or this one image) to a prompt."""
    out = prompt
    clip_note = (clip_note or "").strip()
    note = (note or "").strip()
    if clip_note:
        out = (out.rstrip() + "\n\nNote from the user about the clip this frame comes from (true in "
               "general, but describe only what is visible in THIS frame): " + clip_note)
    if note:
        out = (out.rstrip() + "\n\nNote from the user about this specific image (it is correct, "
               "use it): " + note)
    return out


ACTION_PROMPT = (
    "Look carefully at this image and answer these questions in three short lines. Only state what "
    "is clearly visible. If you cannot tell, write 'unclear' instead of guessing.\n"
    "1. Contact: which body parts or objects are touching, and what is touching what?\n"
    "2. Insertion: is any object or body part clearly entering or inserted into anything? Answer "
    "yes, no or unclear, and if yes say exactly what and where.\n"
    "3. Positions: how are the people or subjects positioned (posture, orientation, direction faced)?\n"
    "Output only the three lines."
)

ACTION_USE = (
    "\n\nObservations from a careful first look at this image (trust them for what is happening "
    "and where; never contradict them; say nothing about anything marked 'unclear' or 'no'; do not "
    "quote or mention these observations as such):\n{facts}"
)


def consensus(texts):
    """The most typical of several captions, and how much they agree (0-1)."""
    if len(texts) == 1:
        return texts[0], 1.0
    sim = [[difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio() if i != j else 0.0
            for j, b in enumerate(texts)] for i, a in enumerate(texts)]
    avg = [sum(row) / (len(texts) - 1) for row in sim]
    best = max(range(len(texts)), key=lambda i: avg[i])
    return texts[best], sum(avg) / len(avg)


def generate_caption(base_url, model, prompt, img_path, max_tokens, trigger,
                     temperature=0.1, max_side=1024, verify=False, verify_note="",
                     note="", examples=None, context=None, clip_note="", banned=None,
                     samples=1, action_pass=False):
    """Caption one image. Returns (caption, needs_review).

    note / clip_note - the user's notes for this image / its whole clip.
    examples  - [(image_path, caption)] captions you corrected earlier (style examples).
    context   - [(label, image_path)] neighbouring frames of the same clip, for context only.
    banned    - words to remove from the result afterwards.
    action_pass - first ask the model focused questions about what is touching / inserted / where,
                and write the caption from those answers.
    samples   - caption this many times and keep the most typical one; if the runs disagree a lot
                the caption is flagged for review.
    verify    - a second look at the draft; flagged if it changes the caption a lot."""
    extras = {"examples": examples or [], "context": context or []}
    full_prompt = with_note(prompt, note, clip_note)
    if action_pass:
        try:
            facts = clean_caption(_chat(base_url, model, with_note(ACTION_PROMPT, note, clip_note),
                                        img_path, 200, 0.0, max_side), "")
            if not is_refusal(facts):
                full_prompt += ACTION_USE.format(facts=facts)
        except RuntimeError as e:
            if "Couldn't reach" in str(e) or "Server returned" in str(e) or "too long" in str(e):
                raise
    samples = max(1, int(samples))
    drafts, last_err = [], None
    for k in range(samples):
        try:
            drafts.append(clean_caption(_chat(base_url, model, full_prompt, img_path, max_tokens,
                                              temperature if samples == 1 else max(temperature, 0.5),
                                              max_side, extras), ""))
        except RuntimeError as e:
            last_err = e
            if "refused" not in str(e) and "empty caption" not in str(e):
                raise
    if not drafts:
        raise last_err
    draft, agreement = consensus(drafts)
    final, needs_review = draft, samples > 1 and len(drafts) > 1 and agreement < 0.55
    if verify:
        vprompt = with_note(VERIFY_TEMPLATE.format(draft=draft) + verify_note, note, clip_note)
        try:
            final = clean_caption(_chat(base_url, model, vprompt, img_path, max_tokens, 0.0, max_side), "")
        except RuntimeError as e:
            if "refused" not in str(e) and "empty caption" not in str(e):
                raise
            final = draft                       # the check failed; keep the first caption
        needs_review = needs_review or difflib.SequenceMatcher(None, draft.lower(), final.lower()).ratio() < 0.85
    if banned:
        trimmed = strip_terms(final, banned)
        if len(trimmed.split()) >= 4:
            final = trimmed
        else:
            needs_review = True                 # nothing sensible would be left: keep it, flag it
    return clean_caption(final, trigger), needs_review


def request_caption(base_url, model, prompt, img_path, max_tokens, trigger):
    return clean_caption(_chat(base_url, model, prompt, img_path, max_tokens, 0.3, 1024), trigger)


def _image_part(path, max_side):
    return {"type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + encode_image(path, max_side)}}


def _build_content(prompt, img_path, max_side, extras=None):
    """The message content. Plain (text, image) normally; with examples / context frames the
    extra pictures come first, clearly labelled, and the image to caption comes last."""
    extras = extras or {}
    examples = [(p, c) for p, c in extras.get("examples", []) if p and os.path.isfile(p)]
    context = [(l, p) for l, p in extras.get("context", []) if p and os.path.isfile(p)]
    if not examples and not context:
        return [{"type": "text", "text": prompt}, _image_part(img_path, max_side)]
    small = min(max_side, 640)
    parts = [{"type": "text", "text": prompt}]
    if examples:
        parts.append({"type": "text", "text": (
            "\n\nHere are example captions that the user wrote or corrected for other images. "
            "Match their wording, style, level of detail and length. Do not copy their content; "
            "describe only what is in the target image.")})
        for k, (p, c) in enumerate(examples, 1):
            parts.append({"type": "text", "text": f"\nExample image {k}:"})
            parts.append(_image_part(p, small))
            parts.append({"type": "text", "text": f"Caption {k}: {c}"})
    if context:
        parts.append({"type": "text", "text": (
            "\n\nFor context only, here are other frames from the same clip. They are NOT the image "
            "to caption; use them only to understand what is happening in the clip.")})
        for label, p in context:
            parts.append({"type": "text", "text": f"\n{label}:"})
            parts.append(_image_part(p, small))
    parts.append({"type": "text", "text": "\n\nNow write the caption for THIS image (the target):"})
    parts.append(_image_part(img_path, max_side))
    return parts


def _chat(base_url, model, prompt, img_path, max_tokens, temperature, max_side, extras=None):
    """One request to the local vision model; returns its raw text reply."""
    payload = {
        "messages": [{"role": "user", "content": _build_content(prompt, img_path, max_side, extras)}],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if model.strip():
        payload["model"] = model.strip()
    try:
        r = requests.post(_api(base_url) + "/chat/completions", json=payload, timeout=600)
    except requests.ConnectionError:
        raise RuntimeError(f"Couldn't reach the server at {base_url}. "
                           "Is LM Studio's local server running?") from None
    except requests.Timeout:
        raise RuntimeError("The server took too long to answer (10 min).") from None
    if not r.ok:
        raise RuntimeError(f"Server returned {r.status_code}: {r.text[:300]}")
    try:
        return r.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError):
        raise RuntimeError(f"Unexpected reply from server: {r.text[:300]}") from None


# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------
BUILTIN_PRESETS = {
    "Detailed (default)": {"prompt": DEFAULT_PROMPT, "strip_setting": False, "strip_clothing": False,
                           "accuracy_rules": True},
    "Action focus": {
        "prompt": ("Write a training caption for this image in two to four plain, factual sentences. "
                   "Focus on the action taking place: who or what is involved, their positions and "
                   "body movements, how they interact, their expressions, and the camera angle and "
                   "framing. Do not mention image quality, watermarks or text overlays. Do not add "
                   "analysis or commentary. No lists or markdown. Start directly with the subject. "
                   "Output only the caption."),
        "strip_setting": True, "strip_clothing": True, "accuracy_rules": True},
    "Short": {
        "prompt": ("Write a one-sentence caption for this image: who or what is shown and what they "
                   "are doing. Be factual and specific. No commentary, no lists. Start directly with "
                   "the subject. Output only the caption."),
        "strip_setting": False, "strip_clothing": False, "accuracy_rules": True},
}


def load_presets():
    """Built-in presets plus the ones you saved (presets.json)."""
    out = {k: dict(v) for k, v in BUILTIN_PRESETS.items()}
    user = load_json(PRESETS_PATH, {})
    if isinstance(user, dict):
        for k, v in user.items():
            if isinstance(v, dict) and v.get("prompt") and k not in BUILTIN_PRESETS:
                out[k] = v
    return out


def save_preset(name, prompt, strip_setting, strip_clothing, accuracy_rules):
    user = load_json(PRESETS_PATH, {})
    user[name] = {"prompt": prompt, "strip_setting": bool(strip_setting),
                  "strip_clothing": bool(strip_clothing), "accuracy_rules": bool(accuracy_rules)}
    save_json(PRESETS_PATH, user)


def delete_preset(name):
    user = load_json(PRESETS_PATH, {})
    if name in user:
        del user[name]
        save_json(PRESETS_PATH, user)
        return True
    return False


# --------------------------------------------------------------------------
# JSON files, sources, notes, learned examples, trash
# --------------------------------------------------------------------------
def load_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def sidecar(folder, name):
    return os.path.join(folder, name)


def record_sources(folder, entries):
    """Remember where every saved image came from (sources.json in the dataset folder).
    entries: [{"file", "video", "source", "frame", "time", "crop"}]"""
    path = sidecar(folder, "sources.json")
    data = load_json(path, {})
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    for e in entries:
        e = dict(e)
        name = e.pop("file")
        e["saved"] = stamp
        data[name] = e
    save_json(path, data)
    return data


def source_text(info):
    """One line describing an image's origin, for the caption window."""
    if not info:
        return "No source recorded for this image."
    t = info.get("time")
    when = f" · {fmt_time(t)}" if isinstance(t, (int, float)) else ""
    src = info.get("source") or info.get("video") or "?"
    return f"From {info.get('video', '?')} · frame {info.get('frame', '?')}{when}   ({src})"


def strip_trigger(text, trigger):
    t = (trigger or "").strip().rstrip(".,;: ")
    if t and text.startswith(t + ". "):
        return text[len(t) + 2:]
    return text


def add_example(folder, name, caption, trigger="", keep=30):
    """Remember a caption you wrote/corrected so the model can imitate it (examples.json)."""
    caption = strip_trigger(caption.strip(), trigger)
    if not caption:
        return
    path = sidecar(folder, "examples.json")
    data = [e for e in load_json(path, []) if isinstance(e, dict) and e.get("file") != name]
    data.append({"file": name, "caption": caption})
    save_json(path, data[-keep:])


def pick_examples(folder, k, exclude=None):
    """The k most recent learned examples whose image still exists -> [(path, caption)]."""
    if k <= 0:
        return []
    out = []
    for e in reversed(load_json(sidecar(folder, "examples.json"), [])):
        if not isinstance(e, dict) or e.get("file") == exclude:
            continue
        p = os.path.join(folder, e.get("file", ""))
        if os.path.isfile(p) and e.get("caption"):
            out.append((p, e["caption"]))
        if len(out) >= k:
            break
    return out[::-1]


def clear_examples(folder):
    path = sidecar(folder, "examples.json")
    if os.path.exists(path):
        os.remove(path)


def context_neighbors(folder, name, n, sources=None):
    """Up to n saved frames of the same clip before and after this one -> [(label, path)]."""
    if n <= 0:
        return []
    sources = sources if sources is not None else load_json(sidecar(folder, "sources.json"), {})
    me = sources.get(name)
    if not me or not isinstance(me.get("frame"), int):
        return []
    mates = [(v["frame"], k) for k, v in sources.items()
             if v.get("video") == me.get("video") and isinstance(v.get("frame"), int) and k != name
             and os.path.isfile(os.path.join(folder, k))]
    before = sorted([m for m in mates if m[0] < me["frame"]], reverse=True)[:n]
    after = sorted([m for m in mates if m[0] > me["frame"]])[:n]
    out = [(f"Earlier frame of the same clip (frame {f})", os.path.join(folder, k)) for f, k in before[::-1]]
    out += [(f"Later frame of the same clip (frame {f})", os.path.join(folder, k)) for f, k in after]
    return out


def trash_images(folder, names):
    """Move images (and their .txt captions) to <folder>/_trash instead of erasing them, and drop
    them from sources / notes / examples. Returns how many images were moved."""
    trash = os.path.join(folder, TRASH_NAME)
    os.makedirs(trash, exist_ok=True)
    moved = 0
    for name in names:
        src = os.path.join(folder, name)
        if not os.path.isfile(src):
            continue
        for path in (src, caption_path(src)):
            if not os.path.isfile(path):
                continue
            base, ext = os.path.splitext(os.path.basename(path))
            dest, n = os.path.join(trash, base + ext), 1
            while os.path.exists(dest):
                n += 1
                dest = os.path.join(trash, f"{base}_{n}{ext}")
            shutil.move(path, dest)
        moved += 1
    gone = set(names)
    for fname in ("sources.json", "notes.json"):
        p = sidecar(folder, fname)
        d = load_json(p, None)
        if isinstance(d, dict) and gone & set(d):
            save_json(p, {k: v for k, v in d.items() if k not in gone})
    p = sidecar(folder, "examples.json")
    d = load_json(p, None)
    if isinstance(d, list):
        save_json(p, [e for e in d if isinstance(e, dict) and e.get("file") not in gone])
    return moved


# --------------------------------------------------------------------------
# Frame quality: sharpness, dark / faded, shots, duplicates, black bars
# --------------------------------------------------------------------------
def sharpness(frame):
    """Focus measure (variance of the Laplacian) on a normalised, downscaled copy."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    if w > 320:
        g = cv2.resize(g, (320, max(1, int(h * 320.0 / w))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def blur_cutoff(sharp, percent):
    """Frames softer than this value count as blurry: percent % of the clip's median sharpness."""
    if not len(sharp):
        return 0.0
    return float(np.median(sharp)) * float(percent) / 100.0


def is_dark_or_faded(sig, dark=28.0, bright=238.0, flat=9.0):
    """Nearly black, blown-out white, or washed-out (very little contrast) frame."""
    m, sd = float(sig.mean()), float(sig.std())
    return m < dark or m > bright or sd < flat


def detect_shots(sigs, min_cut=20.0, factor=5.0):
    """Shot number for every frame. A new shot starts where two neighbouring frames differ far
    more than usual for this clip (a hard cut)."""
    n = len(sigs)
    if n == 0:
        return []
    if n == 1:
        return [0]
    arr = np.stack(sigs).astype(np.float32)
    d = np.abs(np.diff(arr, axis=0)).mean(axis=(1, 2))
    thr = max(min_cut, factor * float(np.median(d)))
    ids, cur = [0], 0
    for v in d:
        if v > thr:
            cur += 1
        ids.append(cur)
    return ids


def best_per_shot(sharp, shot_ids, candidates, per_shot=1, min_gap=3):
    """From each shot keep the `per_shot` sharpest frames (at least min_gap frames apart)."""
    groups = {}
    for i in candidates:
        groups.setdefault(shot_ids[i], []).append(i)
    keep = []
    for ids in groups.values():
        chosen = []
        for i in sorted(ids, key=lambda j: -sharp[j]):
            if all(abs(i - j) >= min_gap for j in chosen):
                chosen.append(i)
            if len(chosen) >= per_shot:
                break
        keep += chosen
    return sorted(keep)


def dhash_gray(g):
    """64-bit difference hash of a grayscale image (any size)."""
    small = cv2.resize(np.asarray(g, dtype=np.float32), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(np.packbits(bits).tobytes().hex(), 16)


def sig_dhash(sig, crop=None):
    return dhash_gray(apply_crop(sig, crop) if crop else sig)


def image_dhash(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        g = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except OSError:
        return None
    return None if g is None else dhash_gray(g)


def hamming(a, b):
    return bin(a ^ b).count("1")


DUP_DISTANCE = 8                       # hashes this close (out of 64 bits) count as the same picture


def dataset_hashes(folder, stop=None):
    """{filename: hash} for every image in the folder. Cached, so only new images are read."""
    cache_file = os.path.join(cache_root(), "hashes_" + hashlib.sha1(
        os.path.abspath(folder).encode("utf-8", "replace")).hexdigest()[:16] + ".json")
    cache = load_json(cache_file, {})
    out, changed = {}, False
    for p in list_images(folder):
        if stop and stop():
            break
        name = os.path.basename(p)
        try:
            st = os.stat(p)
        except OSError:
            continue
        key = [st.st_size, int(st.st_mtime)]
        hit = cache.get(name)
        if hit and hit[:2] == key:
            out[name] = int(hit[2])
            continue
        h = image_dhash(p)
        if h is not None:
            out[name] = h
            cache[name] = key + [str(h)]
            changed = True
    if changed:
        try:
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            save_json(cache_file, cache)
        except OSError:
            pass
    return out


def find_duplicate_pairs(hashes, max_dist=DUP_DISTANCE):
    """[(name_a, name_b, distance)] for images that look alike."""
    names = sorted(hashes, key=lambda n: (int(os.path.splitext(n)[0]) if os.path.splitext(n)[0].isdigit() else 10 ** 9, n))
    pairs = []
    for i, a in enumerate(names):
        ha = hashes[a]
        for b in names[i + 1:]:
            d = hamming(ha, hashes[b])
            if d <= max_dist:
                pairs.append((a, b, d))
    return pairs


def _sample_gray(video_path, samples=24, max_w=480):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    out = []

    def prep(f):
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        h, w = g.shape
        if w > max_w:
            g = cv2.resize(g, (max_w, max(1, int(h * max_w / w))), interpolation=cv2.INTER_AREA)
        return g

    if total > samples:
        for i in np.linspace(0, total - 1, samples).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                out.append(prep(f))
    if len(out) < max(4, samples // 2):          # seeking failed or the clip is short: read in order
        cap.release()
        cap = cv2.VideoCapture(video_path)
        out, step, idx = [], max(1, total // samples) if total else 2, 0
        while len(out) < samples:
            ok, f = cap.read()
            if not ok:
                break
            if idx % step == 0:
                out.append(prep(f))
            idx += 1
    cap.release()
    shape = out[0].shape if out else None
    return [g for g in out if g.shape == shape]


def find_black_bars(grays, thresh=16.0, max_cut=0.4):
    """Letterbox / pillarbox bars: rows and columns that stay black in every sampled frame.
    Returns crop fractions (x0, y0, x1, y1) or None."""
    if len(grays) < 3:
        return None
    mx = np.stack(grays).astype(np.float32).max(axis=0)       # brightest value of each pixel over time
    H, W = mx.shape
    rows, cols = mx.mean(axis=1), mx.mean(axis=0)

    def lead(v):
        n = 0
        while n < len(v) and v[n] < thresh:
            n += 1
        return n

    t, b, l, r = lead(rows), lead(rows[::-1]), lead(cols), lead(cols[::-1])
    if t + b >= 0.8 * H or l + r >= 0.8 * W:                  # a (nearly) all-black video: nothing to trim
        return None
    pad_y, pad_x = 2, 2                                        # soften the bar edge a little
    t, b = (t + pad_y if t else 0), (b + pad_y if b else 0)
    l, r = (l + pad_x if l else 0), (r + pad_x if r else 0)
    fr = (l / W, t / H, 1 - r / W, 1 - b / H)
    if max(fr[0], fr[1], 1 - fr[2], 1 - fr[3]) < 0.01:         # under 1 %: not worth cropping
        return None
    cap = max_cut
    return (min(fr[0], cap), min(fr[1], cap), max(fr[2], 1 - cap), max(fr[3], 1 - cap))


def detect_black_bars(video_path):
    grays = _sample_gray(video_path)
    crop = find_black_bars(grays)
    return crop, ("Found black bars." if crop else "No black bars found.")


def merge_crops(a, b):
    """The area kept by both crops (either may be None)."""
    if not a:
        return b
    if not b:
        return a
    out = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return out if out[2] - out[0] > 0.05 and out[3] - out[1] > 0.05 else a


def parse_time(text):
    """'', '12.5', '1:05', '1:02:03' -> seconds (None for blank). Raises ValueError if unreadable."""
    t = (text or "").strip()
    if not t:
        return None
    parts = [float(p) for p in t.split(":")]
    if len(parts) > 3 or any(p < 0 for p in parts):
        raise ValueError(t)
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def fmt_time(sec):
    sec = max(0.0, float(sec))
    m, s = divmod(sec, 60)
    h, m = divmod(int(m), 60)
    return f"{h}:{m:02d}:{s:04.1f}" if h else f"{m}:{s:04.1f}"


def open_capture_at(path, first_frame):
    """Open a video positioned so the next read() returns frame `first_frame`."""
    cap = cv2.VideoCapture(path)
    if first_frame <= 0:
        return cap
    ok = False
    if first_frame > 120:                        # seeking is quick; verify it landed exactly
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
        ok = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) == first_frame
    if not ok:
        cap.release()
        cap = cv2.VideoCapture(path)
        for _ in range(first_frame):
            if not cap.grab():
                break
    return cap


# --------------------------------------------------------------------------
# Thumbnail cache on disk
# --------------------------------------------------------------------------
_cache_dir = {"path": None}


def cache_root():
    """Where thumbnails are kept: <script folder>/cache, or the temp folder if that isn't writable."""
    if _cache_dir["path"]:
        return _cache_dir["path"]
    for base in (os.path.join(BASE_DIR, "cache"),
                 os.path.join(tempfile.gettempdir(), "RedGifsFrameExtractor_cache")):
        try:
            os.makedirs(base, exist_ok=True)
            probe = os.path.join(base, ".w")
            with open(probe, "w") as f:
                f.write("x")
            os.remove(probe)
            _cache_dir["path"] = base
            return base
        except OSError:
            continue
    raise OSError("No writable folder for the thumbnail cache.")


def cache_key(video_path, first, last):
    st = os.stat(video_path)
    raw = f"{os.path.abspath(video_path)}|{st.st_size}|{int(st.st_mtime)}|{first}|{last}"
    return hashlib.sha1(raw.encode("utf-8", "replace")).hexdigest()[:20]


def thumb_file(folder, i):
    return os.path.join(folder, f"{i:06d}.jpg")


def cache_size(root=None):
    total = 0
    for dp, _dn, fn in os.walk(root or cache_root()):
        for f in fn:
            try:
                total += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return total


def clear_cache():
    root = cache_root()
    for name in os.listdir(root):
        p = os.path.join(root, name)
        try:
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        except OSError:
            pass


def fmt_bytes(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0


class ThumbStore:
    """The frame thumbnails live on disk (one small JPEG each) and are loaded on demand, so a long
    clip doesn't fill memory and a clip you opened before comes back instantly."""

    def __init__(self, limit=600):
        self.folder = None
        self.count = 0
        self.limit = limit
        self._mem = {}

    def reset(self, folder=None, count=0):
        self.folder, self.count, self._mem = folder, count, {}

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        if not 0 <= i < self.count:
            raise IndexError(i)
        im = self._mem.get(i)
        if im is None:
            try:
                with Image.open(thumb_file(self.folder, i)) as f:
                    im = f.convert("RGB")
            except OSError:
                im = Image.new("RGB", (THUMB_W, THUMB_H), (60, 60, 60))   # cache folder was cleared
            if len(self._mem) >= self.limit:
                self._mem.pop(next(iter(self._mem)))
            self._mem[i] = im
        return im


def save_cache_meta(folder, sigs, sharp, fps, total, first):
    np.savez(os.path.join(folder, "meta.npz"),
             sigs=np.stack(sigs).astype(np.uint8) if sigs else np.zeros((0, 27, 48), np.uint8),
             sharp=np.asarray(sharp, dtype=np.float32), fps=float(fps), total=int(total),
             first=int(first), complete=1)


def load_cache_meta(folder):
    """-> (sigs, sharp, fps, total, first) if this clip was fully extracted before, else None."""
    try:
        with np.load(os.path.join(folder, "meta.npz")) as m:
            if not int(m["complete"]):
                return None
            sigs = [s.astype(np.float32) for s in m["sigs"]]
            n = len(sigs)
            if n == 0 or not os.path.isfile(thumb_file(folder, n - 1)):
                return None
            return sigs, [float(x) for x in m["sharp"]], float(m["fps"]), int(m["total"]), int(m["first"])
    except (OSError, ValueError, KeyError):
        return None


# --------------------------------------------------------------------------
# Dataset statistics and report
# --------------------------------------------------------------------------
_STOP = set("a an the and or of in on at to with is are was were be being been it its their his her "
            "this that these those as by from for while up down into over under out off one two "
            "there which who whom has have had not no than then so such".split())


def _aspect_label(w, h):
    r = w / float(h)
    for label, val in (("1:1", 1.0), ("4:3", 4 / 3), ("3:2", 1.5), ("16:9", 16 / 9), ("3:4", 3 / 4),
                       ("2:3", 2 / 3), ("9:16", 9 / 16)):
        if abs(r - val) / val < 0.04:
            return label
    return f"{r:.2f}:1"


def dataset_stats(folder, trigger=""):
    """Numbers and warnings about a dataset folder (pure function, safe to run in a thread)."""
    images = list_images(folder)
    sources = load_json(sidecar(folder, "sources.json"), {})
    notes = load_json(sidecar(folder, "notes.json"), {})
    sizes, aspects, caps, words = {}, {}, {}, {}
    total_bytes, small, missing, refused, short, long_, no_trig = 0, [], [], [], [], [], []
    word_counts = []
    for p in images:
        name = os.path.basename(p)
        try:
            total_bytes += os.path.getsize(p)
            with Image.open(p) as im:
                w, h = im.size
        except Exception:  # noqa: BLE001
            continue
        sizes[(w, h)] = sizes.get((w, h), 0) + 1
        a = _aspect_label(w, h)
        aspects[a] = aspects.get(a, 0) + 1
        if min(w, h) < 512:
            small.append(name)
        cap = read_caption(p)
        if not cap:
            missing.append(name)
            continue
        if is_refusal(cap):
            refused.append(name)
            continue
        body = strip_trigger(cap, trigger) if trigger else cap
        if trigger and not cap.startswith(trigger.strip().rstrip(".,;: ")):
            no_trig.append(name)
        wc = len(body.split())
        word_counts.append(wc)
        if wc < 8:
            short.append(name)
        if wc > 120:
            long_.append(name)
        caps.setdefault(cap.lower(), []).append(name)
        for wd in re.findall(r"[a-z][a-z'-]+", body.lower()):
            if wd not in _STOP and len(wd) > 2:
                words[wd] = words.get(wd, 0) + 1
    per_video = {}
    for p in images:
        v = (sources.get(os.path.basename(p)) or {}).get("video") or "(unknown source)"
        per_video[v] = per_video.get(v, 0) + 1
    same = [v for v in caps.values() if len(v) > 1]
    orphans = [n for n in os.listdir(folder) if n.lower().endswith(".txt")
               and not any(os.path.exists(os.path.join(folder, os.path.splitext(n)[0] + e)) for e in IMAGE_EXTS)]
    warnings = []
    if missing:
        warnings.append(f"{len(missing)} image(s) have no caption: " + ", ".join(missing[:8]) + (" …" if len(missing) > 8 else ""))
    if refused:
        warnings.append(f"{len(refused)} caption(s) look like refusals: " + ", ".join(refused[:8]))
    if short:
        warnings.append(f"{len(short)} caption(s) are under 8 words: " + ", ".join(short[:8]) + (" …" if len(short) > 8 else ""))
    if long_:
        warnings.append(f"{len(long_)} caption(s) are over 120 words: " + ", ".join(long_[:8]))
    if no_trig:
        warnings.append(f"{len(no_trig)} caption(s) don't start with the trigger phrase: " + ", ".join(no_trig[:8]))
    if same:
        warnings.append(f"{len(same)} caption text(s) are used more than once (e.g. " + ", ".join(same[0][:4]) + ")")
    if small:
        warnings.append(f"{len(small)} image(s) have a side under 512 px: " + ", ".join(small[:8]) + (" …" if len(small) > 8 else ""))
    if len(aspects) > 3:
        warnings.append(f"{len(aspects)} different aspect ratios — consider cropping to a few shapes (bucketing handles some).")
    if orphans:
        warnings.append(f"{len(orphans)} .txt file(s) have no image: " + ", ".join(orphans[:8]))
    if len(images) < 15 and images:
        warnings.append("Fewer than 15 images — fine for a very narrow concept, thin for most.")
    if per_video and len(images) >= 10:
        top, cnt = max(per_video.items(), key=lambda kv: kv[1])
        if cnt / len(images) > 0.5 and len(per_video) > 1:
            warnings.append(f"{cnt} of {len(images)} images come from one clip ({top}); the LoRA may learn that clip.")
        elif len(per_video) == 1:
            warnings.append("All images come from a single clip; the LoRA may memorise its look and background.")
    wc_sorted = sorted(word_counts)
    return {
        "folder": folder, "images": len(images), "captioned": len(word_counts), "bytes": total_bytes,
        "sizes": sorted(sizes.items(), key=lambda kv: -kv[1]), "aspects": sorted(aspects.items(), key=lambda kv: -kv[1]),
        "words_min": wc_sorted[0] if wc_sorted else 0,
        "words_median": wc_sorted[len(wc_sorted) // 2] if wc_sorted else 0,
        "words_max": wc_sorted[-1] if wc_sorted else 0,
        "top_words": sorted(words.items(), key=lambda kv: -kv[1])[:25],
        "per_video": sorted(per_video.items(), key=lambda kv: -kv[1]),
        "notes": len(notes), "warnings": warnings, "missing": missing,
    }


def stats_text(st):
    lines = [f"Folder: {st['folder']}",
             f"Images: {st['images']}   Captioned: {st['captioned']}   Size on disk: {fmt_bytes(st['bytes'])}"]
    if st["captioned"]:
        lines.append(f"Caption length (words): min {st['words_min']} · median {st['words_median']} · max {st['words_max']}")
    if st["aspects"]:
        lines.append("Shapes: " + ", ".join(f"{a} × {n}" for a, n in st["aspects"][:6]))
    if st["sizes"]:
        lines.append("Sizes: " + ", ".join(f"{w}×{h} × {n}" for (w, h), n in st["sizes"][:5])
                     + (" …" if len(st["sizes"]) > 5 else ""))
    if st["per_video"]:
        lines += ["", "Images per source clip:"] + [f"   {n:>4}  {v}" for v, n in st["per_video"][:15]]
    if st["top_words"]:
        lines += ["", "Most common words:", "   " + ", ".join(f"{w} ({n})" for w, n in st["top_words"])]
    lines += ["", "Warnings:" if st["warnings"] else "No warnings — looks tidy."]
    lines += [f"   • {w}" for w in st["warnings"]]
    return "\n".join(lines)


def _thumb_b64(path, side=180):
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((side, side), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=70)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:  # noqa: BLE001
        return ""


def build_report_html(folder, trigger="", max_images=500):
    """Write dataset_report.html (stats, warnings, per-clip table, contact sheet with captions).
    Returns the file path."""
    st = dataset_stats(folder, trigger)
    sources = load_json(sidecar(folder, "sources.json"), {})
    e = html.escape
    parts = ["<!doctype html><meta charset='utf-8'><title>Dataset report</title>",
             "<style>body{font:14px Segoe UI,Arial,sans-serif;background:#1e1e1e;color:#ddd;margin:24px}"
             "h1,h2{color:#fff}table{border-collapse:collapse}td,th{padding:3px 10px;border-bottom:1px solid #444;text-align:left}"
             ".warn{color:#ffb347}.grid{display:flex;flex-wrap:wrap;gap:10px}"
             ".c{width:200px;background:#2b2b2b;padding:6px;border-radius:4px;font-size:12px}"
             ".c img{width:188px;display:block;margin-bottom:4px}.n{color:#8ab4ff}.s{color:#888}</style>",
             f"<h1>Dataset report</h1><p>{e(folder)}<br>Generated {datetime.datetime.now():%Y-%m-%d %H:%M}</p>",
             f"<p><b>{st['images']}</b> images · <b>{st['captioned']}</b> captioned · {fmt_bytes(st['bytes'])}</p>"]
    if st["captioned"]:
        parts.append(f"<p>Caption length (words): min {st['words_min']}, median {st['words_median']}, max {st['words_max']}</p>")
    parts.append("<h2>Warnings</h2>")
    parts.append("<ul>" + "".join(f"<li class='warn'>{e(w)}</li>" for w in st["warnings"]) + "</ul>"
                 if st["warnings"] else "<p>No warnings.</p>")
    parts.append("<h2>Shapes and sizes</h2><table><tr><th>Aspect</th><th>Images</th></tr>"
                 + "".join(f"<tr><td>{e(a)}</td><td>{n}</td></tr>" for a, n in st["aspects"]) + "</table>")
    parts.append("<table><tr><th>Size</th><th>Images</th></tr>"
                 + "".join(f"<tr><td>{w}×{h}</td><td>{n}</td></tr>" for (w, h), n in st["sizes"][:12]) + "</table>")
    parts.append("<h2>Source clips</h2><table><tr><th>Clip</th><th>Images</th></tr>"
                 + "".join(f"<tr><td>{e(v)}</td><td>{n}</td></tr>" for v, n in st["per_video"]) + "</table>")
    parts.append("<h2>Common words</h2><p>" + e(", ".join(f"{w} ({n})" for w, n in st["top_words"])) + "</p>")
    imgs = list_images(folder)
    parts.append(f"<h2>Contact sheet</h2><p class='s'>{min(len(imgs), max_images)} of {len(imgs)} images</p><div class='grid'>")
    for p in imgs[:max_images]:
        name = os.path.basename(p)
        info = sources.get(name) or {}
        cap = read_caption(p) or "(no caption)"
        src = f"{info.get('video', '')} · frame {info.get('frame', '?')}" if info else ""
        parts.append(f"<div class='c'><img src='data:image/jpeg;base64,{_thumb_b64(p)}'>"
                     f"<span class='n'>{e(name)}</span> <span class='s'>{e(src)}</span><br>{e(cap)}</div>")
    parts.append("</div>")
    out = os.path.join(folder, "dataset_report.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write("".join(parts))
    return out


def open_in_system(path):
    """Open a file or folder with the system's default program."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                 # noqa: S606
        elif sys.platform == "darwin":
            import subprocess
            subprocess.Popen(["open", path])
        else:
            import subprocess
            subprocess.Popen(["xdg-open", path])
    except Exception:  # noqa: BLE001
        webbrowser.open("file:///" + os.path.abspath(path).replace("\\", "/"))


def register_drop(widget, callback):
    """Let files/links be dropped on a widget (only if tkinterdnd2 is installed).
    callback receives a list of strings (file paths or URLs)."""
    if not HAVE_DND:
        return False
    try:
        widget.drop_target_register(DND_FILES, DND_TEXT)
        widget.dnd_bind("<<Drop>>", lambda e: callback(list(widget.tk.splitlist(e.data))))
        return True
    except Exception:  # noqa: BLE001
        return False


class CaptionWindow(tk.Toplevel):
    """Caption every image in a folder with a local vision model, then review/edit the results."""

    def __init__(self, app, folder=None, only=None, autostart=False):
        super().__init__(app)
        self.app = app
        self.title("Auto-caption (LM Studio)")
        self.geometry("1100x860")
        self.minsize(820, 580)
        self.s = load_settings()
        self.q = queue.Queue()
        self.stop_flag = False
        self.working = False
        self.files = []
        self.current = None
        self.loaded_text = ""
        self.photo = None
        self.cur_pil = None
        self.flagged = set()               # captions the double-check changed a lot: review first
        self.sources = {}                  # sources.json of the open folder
        self.notes = {}                    # notes.json of the open folder
        self.loaded_note = ""
        self.loaded_clip_note = ""
        self.preview_msg = "Select an image to review its caption"
        self._resize_job = None
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(60, self._poll)
        self.folder_var.set(folder or FRAMES_DIR)
        self.load_folder()
        self.refresh_models()
        if autostart:
            self.after(500, lambda: self.start_all(only=only))

    # ---------------- UI ----------------
    def _build(self):
        cfg = ttk.Frame(self, padding=8)
        cfg.pack(fill="x")
        cfg.columnconfigure(1, weight=1)

        self.folder_var = tk.StringVar()
        ttk.Label(cfg, text="Image folder:").grid(row=0, column=0, sticky="w")
        folder_entry = ttk.Entry(cfg, textvariable=self.folder_var)
        folder_entry.grid(row=0, column=1, sticky="ew", padx=6, pady=2)
        register_drop(self, self._on_drop)
        ttk.Button(cfg, text="Browse…", command=self.browse).grid(row=0, column=2)
        ttk.Button(cfg, text="Reload", command=self.load_folder).grid(row=0, column=3, padx=(6, 0))

        self.url_var = tk.StringVar(value=self.s["server_url"])
        ttk.Label(cfg, text="Server URL:").grid(row=1, column=0, sticky="w")
        ttk.Entry(cfg, textvariable=self.url_var).grid(row=1, column=1, sticky="ew", padx=6, pady=2)
        ttk.Button(cfg, text="Connect / list models", command=self.refresh_models).grid(
            row=1, column=2, columnspan=2, sticky="ew")

        self.model_var = tk.StringVar(value=self.s["model"])
        ttk.Label(cfg, text="Model:").grid(row=2, column=0, sticky="w")
        self.model_box = ttk.Combobox(cfg, textvariable=self.model_var)
        self.model_box.grid(row=2, column=1, sticky="ew", padx=6, pady=2)
        ttk.Label(cfg, text="blank = whatever is loaded", foreground="#888").grid(
            row=2, column=2, columnspan=2, sticky="w")

        self.trigger_var = tk.StringVar(value=self.s["trigger"])
        ttk.Label(cfg, text="Trigger phrase:").grid(row=3, column=0, sticky="w")
        ttk.Entry(cfg, textvariable=self.trigger_var).grid(row=3, column=1, sticky="ew", padx=6, pady=2)
        ttk.Label(cfg, text="Max tokens:").grid(row=3, column=2, sticky="e")
        self.tokens_var = tk.IntVar(value=self.s["max_tokens"])
        ttk.Spinbox(cfg, from_=50, to=1000, increment=50, width=6,
                    textvariable=self.tokens_var).grid(row=3, column=3, sticky="w", padx=(6, 0))

        pre = ttk.Frame(cfg)
        pre.grid(row=4, column=1, columnspan=3, sticky="ew", padx=6, pady=(4, 0))
        ttk.Label(pre, text="Preset:").pack(side="left")
        self.preset_var = tk.StringVar(value="")
        self.preset_box = ttk.Combobox(pre, textvariable=self.preset_var, state="readonly", width=26)
        self.preset_box.pack(side="left", padx=(6, 0))
        self.preset_box.bind("<<ComboboxSelected>>", lambda e: self.apply_preset())
        ttk.Button(pre, text="Save current as…", command=self.save_preset_dialog).pack(side="left", padx=(8, 0))
        ttk.Button(pre, text="Delete preset", command=self.delete_preset_dialog).pack(side="left", padx=(6, 0))
        self._refresh_presets()

        ttk.Label(cfg, text="Prompt:").grid(row=5, column=0, sticky="nw", pady=(4, 0))
        self.prompt_text = tk.Text(cfg, height=5, wrap="word")
        self.prompt_text.grid(row=5, column=1, columnspan=3, sticky="ew", padx=6, pady=(4, 2))
        self.prompt_text.insert("1.0", self.s["prompt"])

        leave = ttk.Frame(cfg)
        leave.grid(row=6, column=1, columnspan=3, sticky="w", padx=6, pady=(4, 0))
        ttk.Label(leave, text="Leave out of captions:").pack(side="left")
        self.strip_setting_var = tk.BooleanVar(value=bool(self.s.get("strip_setting")))
        self.strip_clothing_var = tk.BooleanVar(value=bool(self.s.get("strip_clothing")))
        ttk.Checkbutton(leave, text="Setting / background",
                        variable=self.strip_setting_var).pack(side="left", padx=(8, 0))
        ttk.Checkbutton(leave, text="Clothing",
                        variable=self.strip_clothing_var).pack(side="left", padx=(8, 0))
        ttk.Label(leave, text="   Never mention:").pack(side="left")
        self.never_var = tk.StringVar(value=str(self.s.get("never_mention", "")))
        ttk.Entry(leave, textvariable=self.never_var, width=26).pack(side="left", padx=(4, 0))
        ttk.Label(leave, text="(comma-separated; removed afterwards)", foreground="#888").pack(side="left", padx=(6, 0))

        acc = ttk.Frame(cfg)
        acc.grid(row=7, column=1, columnspan=3, sticky="w", padx=6, pady=(4, 0))
        ttk.Label(acc, text="Accuracy:").pack(side="left")
        self.accuracy_var = tk.BooleanVar(value=bool(self.s.get("accuracy_rules")))
        self.verify_var = tk.BooleanVar(value=bool(self.s.get("verify")))
        ttk.Checkbutton(acc, text="Only describe what's clearly visible",
                        variable=self.accuracy_var).pack(side="left", padx=(8, 0))
        ttk.Checkbutton(acc, text="Double-check each caption (about 2× slower)",
                        variable=self.verify_var).pack(side="left", padx=(8, 0))
        ttk.Label(acc, text="   Image size:").pack(side="left")
        self.imgsize_var = tk.StringVar(value=str(self.s.get("image_size", 1024)))
        ttk.Combobox(acc, textvariable=self.imgsize_var, values=["768", "1024", "1280", "1536"],
                     width=6, state="readonly").pack(side="left", padx=(4, 0))
        ttk.Label(acc, text="   Randomness:").pack(side="left")
        self.temp_var = tk.DoubleVar(value=float(self.s.get("temperature", 0.1)))
        ttk.Spinbox(acc, from_=0.0, to=1.0, increment=0.05, width=5, format="%.2f",
                    textvariable=self.temp_var).pack(side="left", padx=(4, 0))

        acc2 = ttk.Frame(cfg)
        acc2.grid(row=8, column=1, columnspan=3, sticky="w", padx=6, pady=(4, 0))
        ttk.Label(acc2, text="Action:").pack(side="left")
        self.action_var = tk.BooleanVar(value=bool(self.s.get("action_pass")))
        ttk.Checkbutton(acc2, text="Look at the action first (extra request)",
                        variable=self.action_var).pack(side="left", padx=(8, 0))
        ttk.Label(acc2, text="   Agreement runs:").pack(side="left")
        self.samples_var = tk.IntVar(value=int(self.s.get("samples", 1)))
        ttk.Spinbox(acc2, from_=1, to=5, width=3, textvariable=self.samples_var).pack(side="left", padx=(4, 0))
        ttk.Label(acc2, text="(keeps the most typical caption; flags ? if runs disagree)",
                  foreground="#888").pack(side="left", padx=(6, 0))

        learn = ttk.Frame(cfg)
        learn.grid(row=9, column=1, columnspan=3, sticky="w", padx=6, pady=(4, 0))
        ttk.Label(learn, text="Learning:").pack(side="left")
        self.learn_var = tk.BooleanVar(value=bool(self.s.get("learn", True)))
        ttk.Checkbutton(learn, text="Learn from my corrections",
                        variable=self.learn_var).pack(side="left", padx=(8, 0))
        ttk.Label(learn, text="  Examples shown to the model:").pack(side="left")
        self.nex_var = tk.IntVar(value=int(self.s.get("n_examples", 3)))
        ttk.Spinbox(learn, from_=0, to=5, width=3, textvariable=self.nex_var).pack(side="left", padx=(4, 0))
        ttk.Label(learn, text="  Context frames each side:").pack(side="left")
        self.ctx_var = tk.StringVar(value=str(self.s.get("context_frames", 0)))
        ttk.Combobox(learn, textvariable=self.ctx_var, values=["0", "1", "2"], width=3,
                     state="readonly").pack(side="left", padx=(4, 0))
        ttk.Button(learn, text="Forget examples", command=self.forget_examples).pack(side="left", padx=(10, 0))

        row5 = ttk.Frame(cfg)
        row5.grid(row=10, column=1, columnspan=3, sticky="ew", padx=6, pady=(4, 0))
        self.skip_var = tk.BooleanVar(value=self.s["skip_existing"])
        ttk.Checkbutton(row5, text="Skip images that already have a caption",
                        variable=self.skip_var).pack(side="left")
        ttk.Button(row5, text="Reset prompt", command=self._reset_prompt).pack(side="right")
        ttk.Button(row5, text="Tidy existing captions", command=self.tidy_all).pack(side="right", padx=6)
        self.btn_stop = ttk.Button(row5, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.pack(side="right", padx=6)
        self.btn_run = ttk.Button(row5, text="Caption images", command=self.start_all)
        self.btn_run.pack(side="right")

        paned = ttk.PanedWindow(self, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=8, pady=6)

        left = ttk.Frame(paned)
        self.listbox = tk.Listbox(left, width=24, exportselection=False, activestyle="none")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        self.listbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self._on_select)
        paned.add(left, weight=1)

        right = ttk.Frame(paned)
        # Picture on top, caption below; drag the divider between them to give the caption more room.
        vsplit = ttk.PanedWindow(right, orient="vertical")
        vsplit.pack(fill="both", expand=True)

        top = ttk.Frame(vsplit)
        self.preview = tk.Canvas(top, bg=BG, highlightthickness=0, width=200, height=120)
        self.preview.pack(fill="both", expand=True)
        self.preview.bind("<Configure>", self._on_preview_resize)
        vsplit.add(top, weight=3)

        low = ttk.Frame(vsplit)
        textwrap = ttk.Frame(low)
        textwrap.pack(fill="both", expand=True, pady=(6, 4))
        textwrap.columnconfigure(0, weight=1)
        textwrap.rowconfigure(0, weight=1)
        self.text = tk.Text(textwrap, height=5, wrap="word", font=("Segoe UI", 11), padx=6, pady=4)
        self.text_sb = ttk.Scrollbar(textwrap, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=self._text_scroll)
        self.text.grid(row=0, column=0, sticky="nsew")
        self.text_sb.grid(row=0, column=1, sticky="ns")
        self.src_info = tk.StringVar(value="")
        ttk.Label(low, textvariable=self.src_info, foreground="#888", wraplength=700).pack(anchor="w")
        noterow = ttk.Frame(low)
        noterow.pack(fill="x", pady=(2, 4))
        ttk.Label(noterow, text="Note for this image:").pack(side="left")
        self.note_var = tk.StringVar(value="")
        ttk.Entry(noterow, textvariable=self.note_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Label(noterow, text="(added to the prompt when this image is captioned)",
                  foreground="#888").pack(side="left")
        cliprow = ttk.Frame(low)
        cliprow.pack(fill="x", pady=(0, 4))
        ttk.Label(cliprow, text="Note for this whole clip:").pack(side="left")
        self.clip_var = tk.StringVar(value="")
        self.clip_entry = ttk.Entry(cliprow, textvariable=self.clip_var)
        self.clip_entry.pack(side="left", fill="x", expand=True, padx=6)
        ttk.Label(cliprow, text="(used for every frame from the same clip)",
                  foreground="#888").pack(side="left")
        btns = ttk.Frame(low)
        btns.pack(fill="x")
        ttk.Button(btns, text="Save caption", command=self.save_current).pack(side="left")
        self.btn_regen = ttk.Button(btns, text="Regenerate this one", command=self.regenerate)
        self.btn_regen.pack(side="left", padx=6)
        ttk.Button(btns, text="Use as example", command=self.use_as_example).pack(side="left")
        ttk.Button(btns, text="Delete image…", command=self.delete_current).pack(side="right")
        vsplit.add(low, weight=2)
        paned.add(right, weight=4)

        bottom = ttk.Frame(self, padding=(8, 0, 8, 8))
        bottom.pack(fill="x")
        self.progress = ttk.Progressbar(bottom, maximum=1.0)
        self.progress.pack(side="left", fill="x", expand=True)
        self.status = tk.StringVar(value="")
        ttk.Label(bottom, textvariable=self.status, width=52, anchor="e").pack(side="left", padx=(8, 0))

    def _reset_prompt(self):
        self.prompt_text.delete("1.0", "end")
        self.prompt_text.insert("1.0", DEFAULT_PROMPT)

    # ---------------- Presets ----------------
    def _refresh_presets(self):
        self.presets = load_presets()
        self.preset_box.configure(values=list(self.presets))

    def apply_preset(self):
        p = self.presets.get(self.preset_var.get())
        if not p:
            return
        self.prompt_text.delete("1.0", "end")
        self.prompt_text.insert("1.0", p["prompt"])
        self.strip_setting_var.set(bool(p.get("strip_setting")))
        self.strip_clothing_var.set(bool(p.get("strip_clothing")))
        self.accuracy_var.set(bool(p.get("accuracy_rules", True)))
        self.status.set(f"Preset “{self.preset_var.get()}” loaded.")

    def save_preset_dialog(self):
        prompt = self.prompt_text.get("1.0", "end").strip()
        if not prompt:
            return
        name = simpledialog.askstring("Save preset", "Name for this preset (prompt + the tick boxes):",
                                      parent=self)
        name = (name or "").strip()
        if not name:
            return
        if name in BUILTIN_PRESETS:
            messagebox.showinfo("Preset", "That name belongs to a built-in preset. Pick another name.",
                                parent=self)
            return
        save_preset(name, prompt, self.strip_setting_var.get(), self.strip_clothing_var.get(),
                    self.accuracy_var.get())
        self._refresh_presets()
        self.preset_var.set(name)
        self.status.set(f"Saved preset “{name}”.")

    def delete_preset_dialog(self):
        name = self.preset_var.get()
        if not name or name in BUILTIN_PRESETS:
            messagebox.showinfo("Preset", "Pick one of your own presets to delete "
                                "(the built-in ones stay).", parent=self)
            return
        if messagebox.askyesno("Delete preset", f"Delete the preset “{name}”?", parent=self):
            delete_preset(name)
            self._refresh_presets()
            self.preset_var.set("")

    def _on_drop(self, paths):
        """Drag a folder (or an image inside one) onto the window to caption that folder."""
        for p in paths:
            folder = p if os.path.isdir(p) else os.path.dirname(p)
            if os.path.isdir(folder):
                self._commit_current()
                self.folder_var.set(folder)
                self.load_folder()
                return

    # ---------------- Folder / list ----------------
    def browse(self):
        d = filedialog.askdirectory(title="Folder with the images to caption",
                                    initialdir=self.folder_var.get() or FRAMES_DIR, parent=self)
        if d:
            self._commit_current()
            self.folder_var.set(d)
            self.load_folder()

    def load_folder(self):
        folder = self.folder_var.get().strip()
        self.current = None
        self.text.delete("1.0", "end")
        self.loaded_text = ""
        self.note_var.set("")
        self.loaded_note = ""
        self.clip_var.set("")
        self.loaded_clip_note = ""
        self.src_info.set("")
        self._set_preview(None, "Select an image to review its caption")
        if not folder or not os.path.isdir(folder):
            self.files = []
            self._refresh_list()
            self.status.set("Folder not found.")
            return
        self.files = list_images(folder)
        self.sources = load_json(sidecar(folder, "sources.json"), {})
        self.notes = load_json(sidecar(folder, "notes.json"), {})
        self._refresh_list()
        self._update_count()

    def _update_count(self):
        done = sum(1 for p in self.files if has_good_caption(p))
        self.status.set(f"{len(self.files)} images, {done} captioned")

    def _refresh_list(self):
        sel = self.files.index(self.current) if self.current in self.files else None
        self.listbox.delete(0, "end")
        for p in self.files:
            if has_good_caption(p):
                mark = "?" if p in self.flagged else "✓"       # ? = the double-check changed it a lot
            else:
                mark = "!" if os.path.exists(caption_path(p)) else "·"
            self.listbox.insert("end", f" {mark}  {os.path.basename(p)}")
        if sel is not None:
            self.listbox.selection_set(sel)
            self.listbox.see(sel)

    def _on_select(self, _e=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        path = self.files[sel[0]]
        if path == self.current:
            return
        self._commit_current()
        self._show(path)

    def _show(self, path):
        self.current = path
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((1400, 1400), Image.LANCZOS)
            self._set_preview(im)
        except Exception as e:  # noqa: BLE001
            self._set_preview(None, f"Couldn't open image:\n{e}")
        self.loaded_text = read_caption(path)
        self.text.delete("1.0", "end")
        self.text.insert("1.0", self.loaded_text)
        name = os.path.basename(path)
        self.loaded_note = self.notes.get(name, "")
        self.note_var.set(self.loaded_note)
        video = self._video_of(name)
        self.loaded_clip_note = self.notes.get("clip:" + video, "") if video else ""
        self.clip_var.set(self.loaded_clip_note)
        self.clip_entry.configure(state="normal" if video else "disabled")
        self.src_info.set(source_text(self.sources.get(name)))

    # ---------------- Preview / caption box sizing ----------------
    def _set_preview(self, pil_image, message=""):
        self.cur_pil = pil_image
        self.preview_msg = message
        self._render_preview()

    def _on_preview_resize(self, _e=None):
        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(50, self._render_preview)

    def _render_preview(self):
        """Draw the picture scaled to whatever room the picture pane has right now."""
        self._resize_job = None
        c = self.preview
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 10 or h < 10:
            return
        im = self.cur_pil
        if im is None:
            c.create_text(w // 2, h // 2, text=self.preview_msg, fill="#888888",
                          width=max(60, w - 20), justify="center")
            return
        scale = min((w - 8) / im.width, (h - 8) / im.height, 1.0)
        size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
        shown = im if size == im.size else im.resize(size, Image.LANCZOS)
        self.photo = ImageTk.PhotoImage(shown)
        c.create_image(w // 2, h // 2, image=self.photo)

    def _text_scroll(self, first, last):
        """Scroll bar for the caption box that only appears when the caption doesn't fit."""
        self.text_sb.set(first, last)
        if float(first) <= 0.0 and float(last) >= 1.0:
            self.text_sb.grid_remove()
        else:
            self.text_sb.grid()

    def _text_changed(self):
        return self.text.get("1.0", "end").strip() != self.loaded_text

    def _commit_current(self):
        """Save hand edits (caption and note) before moving on, so nothing is lost."""
        if not self.current:
            return
        self._save_note()
        if self._text_changed():
            txt = self.text.get("1.0", "end").strip()
            if txt:
                try:
                    write_caption(self.current, txt)
                    self._learn_from(self.current, self.loaded_text, txt)
                    self.loaded_text = txt
                except OSError as e:
                    messagebox.showerror("Couldn't save caption", str(e), parent=self)

    def _video_of(self, name):
        return (self.sources.get(name) or {}).get("video")

    def _save_note(self):
        """Save the note for this image and the note for its whole clip."""
        if not self.current:
            return
        name = os.path.basename(self.current)
        changed = False
        note = self.note_var.get().strip()
        if note != self.loaded_note.strip():
            if note:
                self.notes[name] = note
            else:
                self.notes.pop(name, None)
            self.loaded_note = note
            changed = True
        video = self._video_of(name)
        clip = self.clip_var.get().strip()
        if video and clip != self.loaded_clip_note.strip():
            if clip:
                self.notes["clip:" + video] = clip
            else:
                self.notes.pop("clip:" + video, None)
            self.loaded_clip_note = clip
            changed = True
        if changed:
            try:
                save_json(sidecar(self.folder_var.get().strip(), "notes.json"), self.notes)
            except OSError:
                pass

    def _learn_from(self, path, old, new):
        """A caption you changed becomes an example for future captions."""
        if self.learn_var.get() and old.strip() and new.strip() != old.strip():
            try:
                add_example(self.folder_var.get().strip(), os.path.basename(path), new,
                            self.trigger_var.get())
            except OSError:
                pass

    def use_as_example(self):
        """Mark the caption on screen as a good example for the model to imitate."""
        if not self.current:
            return
        txt = self.text.get("1.0", "end").strip()
        if not txt:
            return
        self.save_current()
        try:
            add_example(self.folder_var.get().strip(), os.path.basename(self.current), txt,
                        self.trigger_var.get())
            self.status.set("Saved as an example — the model will imitate it in later captions.")
        except OSError as e:
            messagebox.showerror("Couldn't save example", str(e), parent=self)

    def forget_examples(self):
        folder = self.folder_var.get().strip()
        n = len(load_json(sidecar(folder, "examples.json"), [])) if folder else 0
        if not n:
            self.status.set("No learned examples in this folder.")
            return
        if messagebox.askyesno("Forget examples", f"Forget all {n} learned example caption(s)?\n"
                               "Your captions and images are not touched.", parent=self):
            clear_examples(folder)
            self.status.set("Examples cleared.")

    def delete_current(self):
        """Move the image on screen (and its caption) to the _trash folder."""
        if not self.current or self.working:
            return
        name = os.path.basename(self.current)
        if not messagebox.askyesno("Delete image", f"Move {name} and its caption to the "
                                   f"{TRASH_NAME} folder?\n(Nothing is erased; you can move it back.)",
                                   parent=self):
            return
        folder = self.folder_var.get().strip()
        idx = self.files.index(self.current) if self.current in self.files else 0
        self.current, self.loaded_text, self.loaded_note = None, "", ""
        try:
            trash_images(folder, [name])
        except OSError as e:
            messagebox.showerror("Couldn't delete", str(e), parent=self)
        self.load_folder()
        if self.files:
            idx = min(idx, len(self.files) - 1)
            self.listbox.selection_set(idx)
            self._on_select()

    def save_current(self):
        if not self.current:
            return
        txt = self.text.get("1.0", "end").strip()
        if not txt:
            messagebox.showinfo("Empty caption", "Type a caption first.", parent=self)
            return
        try:
            write_caption(self.current, txt)
        except OSError as e:
            messagebox.showerror("Couldn't save caption", str(e), parent=self)
            return
        self._save_note()
        self._learn_from(self.current, self.loaded_text, txt)
        self.loaded_text = txt
        self.flagged.discard(self.current)       # you've read it, so it no longer needs flagging
        self._refresh_list()
        self._update_count()

    # ---------------- Server ----------------
    def refresh_models(self):
        url = self.url_var.get()
        self.status.set("Connecting…")
        threading.Thread(target=self._models_worker, args=(url,), daemon=True).start()

    def _models_worker(self, url):
        try:
            self.q.put(("models", list_models(url)))
        except Exception as e:  # noqa: BLE001
            self.q.put(("models_err", str(e)))

    def _collect_cfg(self):
        url = self.url_var.get().strip()
        if not url:
            messagebox.showinfo("Server URL", "Enter the server URL first.", parent=self)
            return None
        prompt = self.prompt_text.get("1.0", "end").strip()
        if not prompt:
            messagebox.showinfo("Prompt", "The prompt is empty.", parent=self)
            return None
        try:
            tokens = max(20, int(self.tokens_var.get()))
        except (tk.TclError, ValueError):
            tokens = 200
        cfg = {"server_url": url, "model": self.model_var.get().strip(),
               "trigger": self.trigger_var.get().strip(), "prompt": prompt,
               "skip_existing": bool(self.skip_var.get()), "max_tokens": tokens,
               "strip_setting": bool(self.strip_setting_var.get()),
               "strip_clothing": bool(self.strip_clothing_var.get()),
               "accuracy_rules": bool(self.accuracy_var.get()),
               "verify": bool(self.verify_var.get()),
               "learn": bool(self.learn_var.get()),
               "never_mention": self.never_var.get().strip(),
               "action_pass": bool(self.action_var.get())}
        try:
            cfg["samples"] = min(max(int(self.samples_var.get()), 1), 5)
        except (tk.TclError, ValueError):
            cfg["samples"] = 1
        try:
            cfg["n_examples"] = min(max(int(self.nex_var.get()), 0), 5)
        except (tk.TclError, ValueError):
            cfg["n_examples"] = 3
        try:
            cfg["context_frames"] = min(max(int(self.ctx_var.get()), 0), 2)
        except ValueError:
            cfg["context_frames"] = 0
        try:
            cfg["temperature"] = min(max(float(self.temp_var.get()), 0.0), 1.5)
        except (tk.TclError, ValueError):
            cfg["temperature"] = 0.1
        try:
            cfg["image_size"] = int(self.imgsize_var.get())
        except ValueError:
            cfg["image_size"] = 1024
        update_settings(**cfg)                 # saves your own prompt text, not the extra rules
        cfg = dict(cfg)
        cfg["prompt"] = build_prompt(prompt, cfg["strip_setting"], cfg["strip_clothing"],
                                     cfg["accuracy_rules"])
        cfg["verify_note"] = leave_out_note(cfg["strip_setting"], cfg["strip_clothing"])
        cfg["folder"] = self.folder_var.get().strip()
        cfg["banned"] = parse_terms(cfg["never_mention"])
        return cfg

    def _extras(self, path, cfg):
        """Per-image extras: your note, learned examples, neighbouring frames."""
        name = os.path.basename(path)
        folder = cfg["folder"]
        notes = load_json(sidecar(folder, "notes.json"), {})
        video = (load_json(sidecar(folder, "sources.json"), {}).get(name) or {}).get("video")
        return {
            "note": notes.get(name, ""),
            "clip_note": notes.get("clip:" + video, "") if video else "",
            "examples": pick_examples(folder, cfg["n_examples"], exclude=name) if cfg["learn"] else [],
            "context": context_neighbors(folder, name, cfg["context_frames"]),
        }

    # ---------------- Batch captioning ----------------
    def start_all(self, only=None):
        if self.working:
            return
        self._commit_current()
        cfg = self._collect_cfg()
        if cfg is None:
            return
        if not self.files:
            self.status.set("No images in this folder.")
            return
        pool = self.files
        if only is not None:
            wanted = {os.path.normcase(os.path.abspath(p)) for p in only}
            pool = [p for p in self.files if os.path.normcase(os.path.abspath(p)) in wanted]
        todo = [p for p in pool if not (cfg["skip_existing"] and has_good_caption(p))]
        if not todo:
            self.status.set("Nothing to caption — every image already has a caption.")
            return
        self.working = True
        self.stop_flag = False
        self.progress["value"] = 0
        self.btn_run.configure(state="disabled")
        self.btn_regen.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.status.set(f"Captioning 0/{len(todo)}…")
        threading.Thread(target=self._worker, args=(todo, cfg), daemon=True).start()

    def tidy_all(self):
        """Strip filler openers ('Based on the image provided, ...') from captions already on disk."""
        if self.working:
            return
        self._commit_current()
        trigger = self.trigger_var.get()
        changed = 0
        for p in self.files:
            old = read_caption(p)
            if not old or is_refusal(old):
                continue
            new = tidy_caption(old, trigger, parse_terms(self.never_var.get()))
            if new != old:
                try:
                    write_caption(p, new)
                    changed += 1
                except OSError:
                    pass
        if self.current:
            self._show(self.current)
        self._refresh_list()
        self.status.set(f"Tidied {changed} caption(s).")

    def stop(self):
        self.stop_flag = True
        self.status.set("Stopping after the current image…")

    def _worker(self, todo, cfg):
        ok = failed = consecutive = 0
        first_error = None
        total = len(todo)
        for n, path in enumerate(todo, 1):
            if self.stop_flag:
                break
            try:
                ex = self._extras(path, cfg)
                text, review = generate_caption(
                    cfg["server_url"], cfg["model"], cfg["prompt"], path, cfg["max_tokens"],
                    cfg["trigger"], temperature=cfg["temperature"], max_side=cfg["image_size"],
                    verify=cfg["verify"], verify_note=cfg["verify_note"],
                    banned=cfg["banned"], samples=cfg["samples"], action_pass=cfg["action_pass"], **ex)
                write_caption(path, text)
                ok += 1
                consecutive = 0
                self.q.put(("done", path, n, total, review))
            except Exception as e:  # noqa: BLE001
                failed += 1
                consecutive += 1
                first_error = first_error or f"{os.path.basename(path)}: {e}"
                self.q.put(("fail", n, total))
                if consecutive >= 3:       # server is probably down / wrong model — stop early
                    break
        self.q.put(("finished", ok, failed, first_error, self.stop_flag))

    def regenerate(self):
        if not self.current or self.working:
            return
        self._save_note()
        cfg = self._collect_cfg()
        if cfg is None:
            return
        self.working = True
        self.btn_run.configure(state="disabled")
        self.btn_regen.configure(state="disabled")
        self.status.set("Regenerating…")
        path = self.current

        def run():
            try:
                ex = self._extras(path, cfg)
                text, review = generate_caption(
                    cfg["server_url"], cfg["model"], cfg["prompt"], path, cfg["max_tokens"],
                    cfg["trigger"], temperature=cfg["temperature"], max_side=cfg["image_size"],
                    verify=cfg["verify"], verify_note=cfg["verify_note"],
                    banned=cfg["banned"], samples=cfg["samples"], action_pass=cfg["action_pass"], **ex)
                self.q.put(("regen", path, text, review))
            except Exception as e:  # noqa: BLE001
                self.q.put(("regen_err", str(e)))
        threading.Thread(target=run, daemon=True).start()

    # ---------------- Queue ----------------
    def _idle(self):
        self.working = False
        self.btn_run.configure(state="normal")
        self.btn_regen.configure(state="normal")
        self.btn_stop.configure(state="disabled")

    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                k = m[0]
                if k == "models":
                    self.model_box.configure(values=m[1])
                    self.status.set(f"Connected — {len(m[1])} model(s) available.")
                elif k == "models_err":
                    self.status.set("Server not reachable (start LM Studio's local server).")
                elif k == "done":
                    _, path, n, total, review = m
                    if review:
                        self.flagged.add(path)
                    else:
                        self.flagged.discard(path)
                    self.progress["value"] = n / total
                    self.status.set(f"Captioned {n}/{total}…")
                    if path == self.current and not self._text_changed():
                        self._show(path)
                    self._refresh_list()
                elif k == "fail":
                    self.progress["value"] = m[1] / m[2]
                elif k == "finished":
                    _, ok, failed, err, stopped = m
                    self._idle()
                    self._refresh_list()
                    msg = f"Done — {ok} captioned" + (f", {failed} failed" if failed else "")
                    if self.flagged:
                        msg += f", {len(self.flagged)} marked ? to check first"
                    self.status.set(("Stopped. " if stopped else "") + msg)
                    if err:
                        messagebox.showwarning("Some captions failed", err, parent=self)
                elif k == "regen":
                    _, path, text, review = m
                    self._idle()
                    if path == self.current:
                        self.text.delete("1.0", "end")
                        self.text.insert("1.0", text)
                        self.status.set("New caption generated — click Save caption to keep it."
                                        + (" (The double-check changed it a lot, so read it carefully.)"
                                           if review else ""))
                    else:
                        write_caption(path, text)
                        self._refresh_list()
                elif k == "regen_err":
                    self._idle()
                    self.status.set("Regenerate failed.")
                    messagebox.showwarning("Regenerate failed", m[1], parent=self)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(80, self._poll)

    def _close(self):
        self.stop_flag = True
        self._commit_current()
        self.app.cap_win = None
        self.destroy()


# --------------------------------------------------------------------------
# Crop window
# --------------------------------------------------------------------------
class CropWindow(tk.Toplevel):
    """Drag a rectangle over a sample frame to choose the area to KEEP. The same crop is applied
    to every frame when you save. 'Auto-detect watermark' proposes a crop for you to check."""
    MAX_W, MAX_H = 900, 500

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.title("Crop frames")
        self.q = queue.Queue()
        self.photo = None
        self.disp_w = self.disp_h = 1
        self.src_w = self.src_h = 1
        self.drag = None
        self._guard = False                 # True while we set the trim boxes ourselves
        self._scale_job = None
        c = app.crop or (0.0, 0.0, 1.0, 1.0)
        self.v = {
            "left": tk.DoubleVar(value=round(c[0] * 100, 1)),
            "top": tk.DoubleVar(value=round(c[1] * 100, 1)),
            "right": tk.DoubleVar(value=round((1 - c[2]) * 100, 1)),
            "bottom": tk.DoubleVar(value=round((1 - c[3]) * 100, 1)),
        }
        self._build()
        for var in self.v.values():
            var.trace_add("write", lambda *a: self._on_vars())
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(100, self._poll)
        self._load_frame(0)

    # ---------------- UI ----------------
    def _build(self):
        ttk.Label(self, text="Drag on the picture to choose the part to keep. The crop is applied "
                             "to every frame you save.", padding=(8, 8, 8, 0)).pack(anchor="w")
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0, cursor="crosshair")
        self.canvas.pack(padx=8, pady=8)
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._motion)

        n = len(self.app.thumbs)
        if n > 1:
            row = ttk.Frame(self, padding=(8, 0))
            row.pack(fill="x")
            ttk.Label(row, text="Preview frame:").pack(side="left")
            ttk.Scale(row, from_=0, to=n - 1, command=self._on_scale).pack(
                side="left", fill="x", expand=True, padx=8)

        trim = ttk.Frame(self, padding=(8, 8, 8, 0))
        trim.pack(fill="x")
        ttk.Label(trim, text="Trim off (%):").pack(side="left")
        for key, label in (("left", "Left"), ("top", "Top"), ("right", "Right"), ("bottom", "Bottom")):
            ttk.Label(trim, text=f"  {label}").pack(side="left")
            ttk.Spinbox(trim, from_=0, to=90, increment=0.5, width=6,
                        textvariable=self.v[key]).pack(side="left", padx=(3, 0))
        self.info = tk.StringVar(value="")
        ttk.Label(trim, textvariable=self.info).pack(side="right")

        btns = ttk.Frame(self, padding=8)
        btns.pack(fill="x")
        self.btn_auto = ttk.Button(btns, text="Auto-detect watermark", command=self.auto_detect)
        self.btn_auto.pack(side="left")
        self.btn_bars = ttk.Button(btns, text="Auto-trim black bars", command=self.auto_bars)
        self.btn_bars.pack(side="left", padx=(6, 0))
        ttk.Button(btns, text="Reset", command=lambda: self._set_trim(0, 0, 0, 0)).pack(side="left", padx=6)
        ttk.Button(btns, text="Cancel", command=self._close).pack(side="right")
        ttk.Button(btns, text="Apply crop", command=self.apply).pack(side="right", padx=6)
        self.msg = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.msg, wraplength=860, foreground="#9aa1ab",
                  padding=(8, 0, 8, 8)).pack(anchor="w")

    # ---------------- Frame display ----------------
    def _on_scale(self, value):
        if self._scale_job is not None:
            self.after_cancel(self._scale_job)
        self._scale_job = self.after(150, lambda: self._load_frame(int(float(value))))

    def _load_frame(self, idx):
        self._scale_job = None
        frame = self.app._read_frame(idx)
        if frame is None:
            self.msg.set("Couldn't read that frame.")
            return
        self.src_h, self.src_w = frame.shape[:2]
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        scale = min(self.MAX_W / img.width, self.MAX_H / img.height, 1.0)
        self.disp_w, self.disp_h = max(1, int(img.width * scale)), max(1, int(img.height * scale))
        self.photo = ImageTk.PhotoImage(img.resize((self.disp_w, self.disp_h), Image.LANCZOS))
        self.canvas.configure(width=self.disp_w, height=self.disp_h)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self._draw_overlay()

    def _trim(self):
        vals = []
        for k in ("left", "top", "right", "bottom"):
            try:
                x = float(self.v[k].get())
            except (tk.TclError, ValueError):
                x = 0.0
            vals.append(min(max(x, 0.0), 90.0) / 100.0)
        l, t, r, b = vals
        if l + r > 0.95:                      # always keep at least 5% of the width / height
            r = max(0.0, 0.95 - l)
        if t + b > 0.95:
            b = max(0.0, 0.95 - t)
        return l, t, r, b

    def _draw_overlay(self):
        c = self.canvas
        c.delete("ov")
        l, t, r, b = self._trim()
        w, h = self.disp_w, self.disp_h
        x0, y0, x1, y1 = l * w, t * h, (1 - r) * w, (1 - b) * h
        for box in ((0, 0, w, y0), (0, y1, w, h), (0, y0, x0, y1), (x1, y0, w, y1)):
            c.create_rectangle(*box, fill="black", stipple="gray50", outline="", tags="ov")
        c.create_rectangle(x0, y0, x1, y1, outline="#ffffff", width=2, dash=(5, 3), tags="ov")
        kw, kh = int((1 - l - r) * self.src_w), int((1 - t - b) * self.src_h)
        self.info.set(f"Keeps {kw} × {kh} of {self.src_w} × {self.src_h}")

    def _set_trim(self, l, t, r, b):
        self._guard = True
        try:
            for key, val in zip(("left", "top", "right", "bottom"), (l, t, r, b)):
                self.v[key].set(round(val * 100, 1))
        finally:
            self._guard = False
        self._draw_overlay()

    def _on_vars(self):
        if not self._guard:
            self._draw_overlay()

    # ---------------- Mouse ----------------
    def _clamp(self, e):
        return min(max(e.x, 0), self.disp_w), min(max(e.y, 0), self.disp_h)

    def _press(self, e):
        self.drag = self._clamp(e)

    def _motion(self, e):
        if not self.drag:
            return
        x0, y0 = self.drag
        x1, y1 = self._clamp(e)
        if abs(x1 - x0) < 4 or abs(y1 - y0) < 4:        # a click, not a drag
            return
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        self._set_trim(left / self.disp_w, top / self.disp_h,
                       1 - right / self.disp_w, 1 - bottom / self.disp_h)

    # ---------------- Auto-detect / apply ----------------
    def auto_detect(self):
        path = self.app.video_path
        if not path:
            return
        self.btn_auto.configure(state="disabled")
        self.msg.set("Analysing the video for static watermarks…")

        def run():
            try:
                crop, note = detect_watermark_crop(path)
            except Exception as e:  # noqa: BLE001
                crop, note = None, f"Detection failed: {e}"
            self.q.put(("auto", crop, note))
        threading.Thread(target=run, daemon=True).start()

    def auto_bars(self):
        path = self.app.video_path
        if not path:
            return
        self.btn_bars.configure(state="disabled")
        self.msg.set("Looking for black bars…")

        def run():
            try:
                crop, note = detect_black_bars(path)
            except Exception as e:  # noqa: BLE001
                crop, note = None, f"Detection failed: {e}"
            self.q.put(("bars", crop, note))
        threading.Thread(target=run, daemon=True).start()

    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "bars":
                    self.btn_bars.configure(state="normal")
                    self.msg.set(m[2])
                    if m[1]:
                        l, t, r, b = self._trim()
                        cur = (l, t, 1 - r, 1 - b) if max(l, t, r, b) >= 0.0005 else None
                        c = merge_crops(cur, m[1])
                        self._set_trim(c[0], c[1], 1 - c[2], 1 - c[3])
                if m[0] == "auto":
                    self.btn_auto.configure(state="normal")
                    self.msg.set(m[2])
                    if m[1]:
                        c = m[1]
                        self._set_trim(c[0], c[1], 1 - c[2], 1 - c[3])
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._poll)

    def apply(self):
        l, t, r, b = self._trim()
        crop = None if max(l, t, r, b) < 0.0005 else (l, t, 1 - r, 1 - b)
        self.app.set_crop(crop)
        self._close()

    def _close(self):
        self.app.crop_win = None
        self.destroy()


# --------------------------------------------------------------------------
# Preview window (step through frames, play, select)
# --------------------------------------------------------------------------
class PreviewWindow(tk.Toplevel):
    """Full-size player for the loaded clip: step frame by frame, play, scrub, tick frames.

    Keys: ←/→ one frame · ↑/↓ previous/next frame that is shown in the grid · Space play/pause ·
    S or Enter select/deselect · C crop view on/off · Home/End · Esc close."""

    def __init__(self, app, index):
        super().__init__(app)
        self.app = app
        self.configure(bg=BG)
        self.geometry("1000x720")
        self.minsize(520, 380)
        self.cap = None
        self.cap_next = -1                 # real frame number the next read() will return
        self.idx = 0
        self.playing = False
        self.frame = None
        self.photo = None
        self.use_crop = tk.BooleanVar(value=True)
        self._scrub_job = None
        self._guard = False
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._close)
        for key, fn in (("<Left>", lambda e: self.step(-1)), ("<Right>", lambda e: self.step(1)),
                        ("<Up>", lambda e: self.jump_shown(-1)), ("<Down>", lambda e: self.jump_shown(1)),
                        ("<space>", lambda e: self.toggle_play()), ("<Return>", lambda e: self.toggle_select()),
                        ("s", lambda e: self.toggle_select()), ("c", lambda e: self._flip_crop()),
                        ("<Home>", lambda e: self.show(0)),
                        ("<End>", lambda e: self.show(len(self.app.thumbs) - 1)),
                        ("<Escape>", lambda e: self._close())):
            self.bind(key, fn)
        self.show(index)

    def _build(self):
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=(8, 4))
        self.canvas.bind("<Configure>", lambda e: self._render())
        n = max(1, len(self.app.thumbs))
        self.scrub = ttk.Scale(self, from_=0, to=max(1, n - 1), command=self._on_scrub)
        self.scrub.pack(fill="x", padx=8)
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Button(bar, text="⏮ Prev shown", command=lambda: self.jump_shown(-1)).pack(side="left")
        ttk.Button(bar, text="◀", width=3, command=lambda: self.step(-1)).pack(side="left", padx=4)
        self.btn_play = ttk.Button(bar, text="▶ Play", width=8, command=self.toggle_play)
        self.btn_play.pack(side="left")
        ttk.Button(bar, text="▶", width=3, command=lambda: self.step(1)).pack(side="left", padx=4)
        ttk.Button(bar, text="Next shown ⏭", command=lambda: self.jump_shown(1)).pack(side="left")
        self.btn_sel = ttk.Button(bar, text="Select this frame", command=self.toggle_select)
        self.btn_sel.pack(side="left", padx=(14, 0))
        ttk.Checkbutton(bar, text="Show crop", variable=self.use_crop,
                        command=self._render).pack(side="left", padx=(14, 0))
        self.info = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.info).pack(side="right")

    # ---- reading frames ----
    def _read(self, i):
        app = self.app
        real = app.first_frame + i
        if self.cap is None or real != self.cap_next:
            if self.cap is not None:
                self.cap.release()
            self.cap = open_capture_at(app.video_path, real)
        ok, f = self.cap.read()
        self.cap_next = real + 1 if ok else -1
        return f if ok else None

    def show(self, i):
        app = self.app
        n = len(app.thumbs)
        if n == 0 or not app.video_path:
            return
        i = max(0, min(int(i), n - 1))
        f = self._read(i)
        if f is None:
            self.info.set(f"Couldn't read frame {app.first_frame + i}.")
            self.playing = False
            self.btn_play.configure(text="▶ Play")
            return
        self.idx, self.frame = i, f
        self._guard = True
        try:
            self.scrub.set(i)
        finally:
            self._guard = False
        self._render()
        self._update_info()

    def _update_info(self):
        app = self.app
        real = app.first_frame + self.idx
        state = []
        if self.idx in app.selected:
            state.append("SELECTED")
        elif self.idx not in set(app.visible):
            state.append("hidden by filters")
        sharp = f" · sharpness {app.sharp[self.idx]:.0f}" if self.idx < len(app.sharp) else ""
        self.info.set(f"Frame {real} · {fmt_time(real / app.fps)}{sharp}" + (f" · {', '.join(state)}" if state else ""))
        self.btn_sel.configure(text=("Deselect" if self.idx in app.selected else "Select") + " this frame")
        self.title(f"Preview — frame {real}")

    def _render(self):
        c = self.canvas
        c.delete("all")
        if self.frame is None:
            return
        f = self.frame
        if self.use_crop.get() and self.app.crop:
            f = apply_crop(f, self.app.crop)
        w, h = max(40, c.winfo_width()), max(40, c.winfo_height())
        ih, iw = f.shape[:2]
        scale = min((w - 8) / iw, (h - 8) / ih)
        size = (max(1, int(iw * scale)), max(1, int(ih * scale)))
        img = cv2.resize(f, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        c.create_image(w // 2, h // 2, image=self.photo)

    def _flip_crop(self):
        self.use_crop.set(not self.use_crop.get())
        self._render()

    # ---- moving around ----
    def step(self, d):
        self.show(self.idx + d)

    def jump_shown(self, d):
        vis = self.app.visible
        if not vis:
            return
        if d > 0:
            nxt = [v for v in vis if v > self.idx]
            self.show(nxt[0] if nxt else vis[-1])
        else:
            prv = [v for v in vis if v < self.idx]
            self.show(prv[-1] if prv else vis[0])

    def _on_scrub(self, value):
        if self._guard:
            return
        if self._scrub_job is not None:
            self.after_cancel(self._scrub_job)
        self._scrub_job = self.after(60, lambda: self.show(int(float(value))))

    def toggle_play(self):
        self.playing = not self.playing
        self.btn_play.configure(text="⏸ Pause" if self.playing else "▶ Play")
        if self.playing:
            self._tick()

    def _tick(self):
        if not self.playing or not self.winfo_exists():
            return
        if self.idx >= len(self.app.thumbs) - 1:
            self.playing = False
            self.btn_play.configure(text="▶ Play")
            return
        self.show(self.idx + 1)
        self.after(max(15, int(1000 / max(1.0, self.app.fps))), self._tick)

    def toggle_select(self):
        app = self.app
        if self.idx in app.selected:
            app.selected.discard(self.idx)
        else:
            app.selected.add(self.idx)
        app._rebuild_visible(prune=False)        # a selected frame that a filter hid comes back
        app._update_status()
        self._update_info()

    def _close(self):
        self.playing = False
        if self.cap is not None:
            self.cap.release()
        self.app.preview_win = None
        self.destroy()


# --------------------------------------------------------------------------
# Dataset window (statistics, duplicates, delete by clip, report)
# --------------------------------------------------------------------------
class DatasetWindow(tk.Toplevel):
    def __init__(self, app, folder):
        super().__init__(app)
        self.app = app
        self.title("Dataset")
        self.geometry("900x720")
        self.minsize(640, 460)
        self.q = queue.Queue()
        self.busy = False
        self.pairs = []
        self.stats = None
        self.video_names = []
        self._build()
        self.folder_var.set(folder)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.after(80, self._poll)
        self.refresh()

    def _build(self):
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Dataset folder:").pack(side="left")
        self.folder_var = tk.StringVar()
        ttk.Entry(top, textvariable=self.folder_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(top, text="Browse…", command=self.browse).pack(side="left")
        ttk.Button(top, text="Refresh", command=self.refresh).pack(side="left", padx=(6, 0))

        mid = ttk.Frame(self, padding=(8, 0))
        mid.pack(fill="both", expand=True)
        mid.columnconfigure(0, weight=1)
        mid.rowconfigure(0, weight=1)
        self.text = tk.Text(mid, wrap="word", font=("Consolas", 10), padx=8, pady=6, state="disabled")
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=sb.set)
        self.text.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")

        row = ttk.Frame(self, padding=(8, 8, 8, 0))
        row.pack(fill="x")
        self.btn_dups = ttk.Button(row, text="Check for duplicates", command=self.check_dups)
        self.btn_dups.pack(side="left")
        self.btn_rm_dups = ttk.Button(row, text="Move the later image of each pair to trash",
                                      command=self.remove_dups, state="disabled")
        self.btn_rm_dups.pack(side="left", padx=6)

        row2 = ttk.Frame(self, padding=(8, 6, 8, 0))
        row2.pack(fill="x")
        ttk.Label(row2, text="Clip:").pack(side="left")
        self.video_var = tk.StringVar()
        self.video_box = ttk.Combobox(row2, textvariable=self.video_var, state="readonly", width=40)
        self.video_box.pack(side="left", padx=6)
        ttk.Button(row2, text="Move all its images to trash…", command=self.delete_video).pack(side="left")

        row3 = ttk.Frame(self, padding=8)
        row3.pack(fill="x")
        ttk.Button(row3, text="Make report (opens in browser)", command=self.make_report).pack(side="left")
        ttk.Button(row3, text="Open folder", command=lambda: open_in_system(self._folder())).pack(side="left", padx=6)
        ttk.Button(row3, text="Open trash", command=self.open_trash).pack(side="left")
        ttk.Button(row3, text="Caption these…",
                   command=lambda: self.app.open_captioner(folder=self._folder())).pack(side="right")
        self.status = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.status, padding=(8, 0, 8, 8), foreground="#888").pack(anchor="w")

    def _folder(self):
        return self.folder_var.get().strip()

    def _set_text(self, text):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", text)
        self.text.configure(state="disabled")

    def browse(self):
        d = filedialog.askdirectory(title="Dataset folder", initialdir=self._folder() or FRAMES_DIR, parent=self)
        if d:
            self.folder_var.set(d)
            self.pairs = []
            self.btn_rm_dups.configure(state="disabled")
            self.refresh()

    def _trigger(self):
        return load_settings().get("trigger", "")

    def refresh(self):
        folder = self._folder()
        if not os.path.isdir(folder):
            self._set_text("Folder not found.")
            return
        self.status.set("Reading the dataset…")
        trig = self._trigger()

        def run():
            try:
                self.q.put(("stats", dataset_stats(folder, trig)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("err", str(e)))
        threading.Thread(target=run, daemon=True).start()

    def check_dups(self):
        folder = self._folder()
        if self.busy or not os.path.isdir(folder):
            return
        self.busy = True
        self.btn_dups.configure(state="disabled")
        self.status.set("Comparing images…")

        def run():
            try:
                self.q.put(("dups", find_duplicate_pairs(dataset_hashes(folder))))
            except Exception as e:  # noqa: BLE001
                self.q.put(("err", str(e)))
        threading.Thread(target=run, daemon=True).start()

    def remove_dups(self):
        if not self.pairs:
            return
        later = sorted({b for _a, b, _d in self.pairs})
        if not messagebox.askyesno("Remove duplicates", f"Move {len(later)} image(s) (the later one of each "
                                   f"pair) and their captions to the {TRASH_NAME} folder?", parent=self):
            return
        trash_images(self._folder(), later)
        self.pairs = []
        self.btn_rm_dups.configure(state="disabled")
        self._changed()

    def delete_video(self):
        name = self.video_var.get()
        if not name:
            return
        folder = self._folder()
        sources = load_json(sidecar(folder, "sources.json"), {})
        files = [f for f, v in sources.items() if v.get("video") == name.split("  (")[0]]
        if not files:
            return
        if not messagebox.askyesno("Delete clip's images", f"Move all {len(files)} image(s) taken from "
                                   f"“{name.split('  (')[0]}” and their captions to {TRASH_NAME}?", parent=self):
            return
        trash_images(folder, files)
        self._changed()

    def _changed(self):
        self.app.dataset_changed(self._folder())
        self.refresh()

    def make_report(self):
        folder = self._folder()
        if not os.path.isdir(folder):
            return
        self.status.set("Building the report…")
        trig = self._trigger()

        def run():
            try:
                self.q.put(("report", build_report_html(folder, trig)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("err", str(e)))
        threading.Thread(target=run, daemon=True).start()

    def open_trash(self):
        p = os.path.join(self._folder(), TRASH_NAME)
        if os.path.isdir(p):
            open_in_system(p)
        else:
            self.status.set("The trash folder is empty (nothing has been deleted).")

    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                if m[0] == "stats":
                    self.stats = m[1]
                    txt = stats_text(m[1])
                    if self.pairs:
                        txt += "\n\nDuplicate pairs:\n" + "\n".join(f"   {a} ≈ {b}" for a, b, _d in self.pairs[:60])
                    self._set_text(txt)
                    self.video_names = [f"{v}  ({n})" for v, n in m[1]["per_video"] if not v.startswith("(")]
                    self.video_box.configure(values=self.video_names)
                    self.video_var.set("")
                    self.status.set("")
                elif m[0] == "dups":
                    self.busy = False
                    self.btn_dups.configure(state="normal")
                    self.pairs = m[1]
                    self.btn_rm_dups.configure(state="normal" if self.pairs else "disabled")
                    if self.stats:
                        txt = stats_text(self.stats)
                        txt += ("\n\nDuplicate pairs:\n" + "\n".join(f"   {a} ≈ {b}" for a, b, _d in self.pairs[:60])
                                if self.pairs else "\n\nNo near-duplicate images found.")
                        self._set_text(txt)
                    self.status.set(f"{len(self.pairs)} near-duplicate pair(s).")
                elif m[0] == "report":
                    self.status.set("Report saved: " + m[1])
                    open_in_system(m[1])
                elif m[0] == "err":
                    self.busy = False
                    self.btn_dups.configure(state="normal")
                    self.status.set("Error: " + m[1])
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(100, self._poll)

    def _close(self):
        self.app.data_win = None
        self.destroy()


# --------------------------------------------------------------------------
# App
def apply_theme(root):
    """Dark, flat styling for every ttk and classic Tk widget (all windows share it)."""
    st = ttk.Style(root)
    try:
        st.theme_use("clam")
    except tk.TclError:
        pass
    root.option_add("*Font", (UI_FONT, 10))
    root.option_add("*Toplevel.background", BG)
    for cls, opts in {
        "Text": dict(background=FIELD, foreground=TEXT, insertBackground=TEXT, selectBackground=ACCENT,
                     selectForeground="#ffffff", relief="flat", highlightThickness=1,
                     highlightBackground=BORDER_HI, highlightColor=SEL_COLOR),
        "Listbox": dict(background=FIELD, foreground=TEXT, selectBackground=ACCENT,
                        selectForeground="#ffffff", relief="flat", highlightThickness=1,
                        highlightBackground=BORDER_HI, highlightColor=SEL_COLOR),
    }.items():
        for k, v in opts.items():
            root.option_add(f"*{cls}.{k}", v)
    root.option_add("*TCombobox*Listbox.background", FIELD)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")

    st.configure(".", background=BG, foreground=TEXT, fieldbackground=FIELD, bordercolor=BORDER_HI,
                 lightcolor=BG, darkcolor=BG, troughcolor="#33373e", focuscolor=PANEL,
                 font=(UI_FONT, 10))
    st.configure("TFrame", background=BG)
    st.configure("Panel.TFrame", background=PANEL)
    st.configure("TLabel", background=BG, foreground=TEXT)
    st.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
    st.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
    st.configure("Section.TLabel", background=PANEL, foreground=MUTED, font=(UI_FONT, 8, "bold"))
    st.configure("Brand.TLabel", background=PANEL, foreground=TEXT, font=(UI_FONT, 12, "bold"))
    st.configure("Count.TLabel", background=BG, foreground=MUTED)
    st.configure("Warn.TLabel", background=BG, foreground="#e8826f")
    st.configure("Status.TLabel", background="#101114", foreground=MUTED, font=(UI_FONT, 9))
    st.configure("Status.TFrame", background="#101114")

    btn = dict(background=RAISED, foreground=TEXT, bordercolor=BORDER_HI, lightcolor=RAISED,
               darkcolor=RAISED, padding=(14, 6), relief="flat", focusthickness=0)
    st.configure("TButton", **btn)
    st.map("TButton", background=[("disabled", PANEL), ("pressed", BORDER), ("active", RAISED_HOVER)],
           foreground=[("disabled", "#5d636d")], bordercolor=[("active", "#4a505a")])
    st.configure("Primary.TButton", background=ACCENT, foreground="#ffffff", bordercolor=ACCENT,
                 lightcolor=ACCENT, darkcolor=ACCENT, padding=(16, 7), font=(UI_FONT, 10, "bold"))
    st.map("Primary.TButton", background=[("disabled", "#2a3550"), ("pressed", "#2459b8"), ("active", ACCENT_HOVER)],
           foreground=[("disabled", "#8a93a6")], bordercolor=[("disabled", "#2a3550"), ("active", ACCENT_HOVER)])
    st.configure("Ghost.TButton", background=PANEL, foreground=MUTED, bordercolor=PANEL, lightcolor=PANEL,
                 darkcolor=PANEL, padding=(8, 3))
    st.map("Ghost.TButton", background=[("active", RAISED)], foreground=[("active", TEXT)],
           bordercolor=[("active", RAISED)])
    st.configure("Seg.Toolbutton", background=FIELD, foreground=MUTED, bordercolor=BORDER_HI,
                 lightcolor=FIELD, darkcolor=FIELD, padding=(16, 5), relief="flat")
    st.map("Seg.Toolbutton", background=[("selected", ACCENT), ("active", RAISED_HOVER)],
           foreground=[("selected", "#ffffff")], bordercolor=[("selected", ACCENT)],
           lightcolor=[("selected", ACCENT)], darkcolor=[("selected", ACCENT)])

    for name, bg in (("TCheckbutton", BG), ("Panel.TCheckbutton", PANEL)):
        st.configure(name, background=bg, foreground=TEXT, indicatorbackground=FIELD,
                     indicatorforeground="#ffffff", indicatormargin=(0, 0, 8, 0), padding=(0, 3))
        st.map(name, background=[("active", bg)], indicatorbackground=[("selected", ACCENT), ("pressed", BORDER)],
               foreground=[("disabled", "#5d636d")])
    st.configure("TRadiobutton", background=BG, foreground=TEXT)

    for name in ("TEntry", "TCombobox", "TSpinbox"):
        st.configure(name, fieldbackground=FIELD, foreground=TEXT, insertcolor=TEXT, bordercolor=BORDER_HI,
                     lightcolor=FIELD, darkcolor=FIELD, padding=(8, 5), arrowcolor=MUTED)
        st.map(name, bordercolor=[("focus", SEL_COLOR)], lightcolor=[("focus", FIELD)],
               fieldbackground=[("readonly", FIELD), ("disabled", PANEL)],
               foreground=[("disabled", "#5d636d")], selectbackground=[("readonly", FIELD)],
               selectforeground=[("readonly", TEXT)])
    st.configure("TCombobox", arrowsize=14)
    st.configure("TSpinbox", arrowsize=12)

    for name, bg in (("Horizontal.TScale", PANEL), ("Panel.Horizontal.TScale", PANEL)):
        st.configure(name, background=ACCENT, troughcolor="#33373e", bordercolor=PANEL, lightcolor=ACCENT,
                     darkcolor=ACCENT, gripcount=0)
        st.map(name, background=[("active", ACCENT_HOVER)])
    st.configure("Horizontal.TProgressbar", background=OK_GREEN, troughcolor="#2a2d33", bordercolor="#2a2d33",
                 lightcolor=OK_GREEN, darkcolor=OK_GREEN, thickness=6)
    for name in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
        st.configure(name, background="#2f333a", troughcolor=BG, bordercolor=BG, arrowcolor=MUTED,
                     lightcolor="#2f333a", darkcolor="#2f333a", relief="flat")
        st.map(name, background=[("active", "#3d424b")])
    st.configure("TPanedwindow", background=BG)
    st.configure("Sash", sashthickness=6, background=BORDER)
    st.configure("TSeparator", background=BORDER)


def rounded_rect(c, x0, y0, x1, y1, r, **kw):
    """Rounded rectangle on a canvas (a smoothed polygon)."""
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1,
           x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return c.create_polygon(pts, smooth=True, **kw)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
VIDEO_EXTS = (".mp4", ".webm", ".gif", ".mkv", ".mov", ".avi")


class App(_TkBase):
    def __init__(self):
        super().__init__()
        self.title("RedGifs Frame Extractor")
        self.geometry("1280x820")
        self.minsize(1040, 620)
        self.configure(bg=BG)

        self.q = queue.Queue()
        self.video_path = None
        self.base_name = "video"
        self.source_url = ""
        self.thumbs = ThumbStore()  # thumbnails live on disk (index = frame number in the loaded range)
        self.sigs = []              # tiny grayscale signature per frame, for comparing frames
        self.sharp = []             # sharpness per frame
        self.fps = 25.0
        self.first_frame = 0        # real frame number of thumbnail 0 (time-range start)
        self.visible = []           # thumbnail numbers currently shown in the grid
        self.photo_cache = {}
        self.filter_var = tk.BooleanVar(value=False)
        self.sens_var = tk.DoubleVar(value=8.0)
        self.blur_var = tk.BooleanVar(value=False)
        self.blur_pct = tk.DoubleVar(value=50.0)
        self.dark_var = tk.BooleanVar(value=False)
        self.best_var = tk.BooleanVar(value=False)
        self.best_n = tk.IntVar(value=1)
        self.dup_var = tk.BooleanVar(value=False)
        self.trim_var = tk.BooleanVar(value=False)
        self.from_var = tk.StringVar(value="")
        self.to_var = tk.StringVar(value="")
        self.project_var = tk.StringVar(value="(no project)")
        self.folder_info = tk.StringVar(value="")
        self.cache_info = tk.StringVar(value="")
        self.sel_info = tk.StringVar(value="0 selected")
        self.status = tk.StringVar(value="")
        self._filter_job = None
        self.selected = set()
        self.last_clicked = None
        self.cols = 1
        self.busy = False
        self.cancel = False
        self.stop_req = False
        self.cap_win = None
        self.crop_win = None
        self.preview_win = None
        self.data_win = None
        self.crop = None
        self.project = None
        self.dataset_dir = ""
        self.last_save_folder = None
        self._dup_arr = None         # hashes of images already in the dataset (np.uint64)
        self._frame_hash = {}
        self._dup_cache = {}
        self._hash_job = 0
        self._dup_hidden = 0
        self.autocap_var = tk.BooleanVar(value=bool(load_settings().get("auto_caption")))

        last = _read_global_settings().get("last_project", "")
        if last and last in list_projects():
            self.project = last
            _project["name"] = last

        self._build_ui()
        self._load_project_state()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(40, self._poll)
        self._update_cache_label()
        register_drop(self, self._on_drop)

    # ---------------- UI ----------------
    def _build_ui(self):
        apply_theme(self)

        # ---- header ----
        hdr = ttk.Frame(self, style="Panel.TFrame", padding=(16, 10))
        hdr.pack(fill="x")
        ttk.Label(hdr, text="Frame Extractor", style="Brand.TLabel").pack(side="left", padx=(0, 18))
        ttk.Label(hdr, text="PROJECT", style="Section.TLabel").pack(side="left", padx=(0, 8))
        self.project_box = ttk.Combobox(hdr, textvariable=self.project_var, state="readonly", width=24)
        self.project_box.pack(side="left")
        self.project_box.bind("<<ComboboxSelected>>", lambda e: self._on_project_pick())
        ttk.Button(hdr, text="New…", style="Ghost.TButton", command=self.new_project).pack(side="left", padx=(8, 0))
        ttk.Button(hdr, text="Delete", style="Ghost.TButton", command=self.delete_project).pack(side="left")
        ttk.Button(hdr, text="Dataset…", command=self.open_dataset).pack(side="right")
        ttk.Button(hdr, text="Captioning…", command=self.open_captioner).pack(side="right", padx=(0, 8))
        ttk.Button(hdr, text="Crop…", command=self.open_crop).pack(side="right", padx=(0, 8))
        tk.Frame(self, height=1, bg=BORDER).pack(fill="x")

        # ---- status bar (packed first so it keeps its place at the bottom) ----
        status = ttk.Frame(self, style="Status.TFrame", padding=(16, 5))
        status.pack(side="bottom", fill="x")
        self.progress = ttk.Progressbar(status, maximum=1.0, length=200)
        self.progress.pack(side="left")
        ttk.Label(status, textvariable=self.status, style="Status.TLabel").pack(side="left", padx=(12, 0))
        self.btn_stop = ttk.Button(status, text="Stop", style="Ghost.TButton", command=self.stop_work,
                                   state="disabled")
        self.btn_stop.pack(side="right")
        ttk.Button(status, text="Clear", style="Ghost.TButton", command=self.clear_thumb_cache).pack(side="right")
        ttk.Label(status, textvariable=self.cache_info, style="Status.TLabel").pack(side="right", padx=(0, 4))
        tk.Frame(self, height=1, bg=BORDER).pack(side="bottom", fill="x")

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)

        # ---- sidebar ----
        side = ttk.Frame(body, style="Panel.TFrame", padding=(16, 14), width=300)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Frame(body, width=1, bg=BORDER).pack(side="left", fill="y")

        def section(title, first=False):
            ttk.Label(side, text=title.upper(), style="Section.TLabel").pack(
                anchor="w", pady=(0 if first else 16, 6))

        section("Source", first=True)
        self.url_var = tk.StringVar()
        entry = ttk.Entry(side, textvariable=self.url_var)
        entry.pack(fill="x")
        entry.bind("<Return>", lambda e: self.start_download())
        register_drop(entry, self._on_drop)
        row = ttk.Frame(side, style="Panel.TFrame")
        row.pack(fill="x", pady=(8, 0))
        self.btn_go = ttk.Button(row, text="Download & Extract", style="Primary.TButton", command=self.start_download)
        self.btn_go.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Open file…", command=self.open_local).pack(side="left", padx=(8, 0))
        ttk.Button(side, text="Paste link from clipboard & go", style="Ghost.TButton",
                   command=self.paste_and_go).pack(anchor="w", pady=(4, 0))

        section("Time range")
        row = ttk.Frame(side, style="Panel.TFrame")
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.from_var, width=8).pack(side="left", fill="x", expand=True)
        ttk.Label(row, text="to", style="Muted.TLabel").pack(side="left", padx=8)
        ttk.Entry(row, textvariable=self.to_var, width=8).pack(side="left", fill="x", expand=True)
        ttk.Label(side, text="seconds or m:ss · blank = whole clip", style="Muted.TLabel").pack(anchor="w", pady=(4, 4))
        ttk.Checkbutton(side, text="Auto-trim black bars", style="Panel.TCheckbutton", variable=self.trim_var,
                        command=self._save_view).pack(anchor="w")

        section("Filters")

        def check(text, var, cmd):
            ttk.Checkbutton(side, text=text, style="Panel.TCheckbutton", variable=var,
                            command=cmd).pack(anchor="w")

        def slider(var, lo, hi):
            f = ttk.Frame(side, style="Panel.TFrame")
            f.pack(fill="x", padx=(24, 4), pady=(0, 4))
            ttk.Scale(f, from_=lo, to=hi, variable=var, command=self._on_sens).pack(fill="x")

        check("Differs significantly", self.filter_var, self._filters_changed)
        slider(self.sens_var, 1, 40)
        check("Hide blurry frames", self.blur_var, self._filters_changed)
        slider(self.blur_pct, 10, 100)
        check("Hide dark / faded", self.dark_var, self._filters_changed)
        row = ttk.Frame(side, style="Panel.TFrame")
        row.pack(fill="x")
        ttk.Checkbutton(row, text="Best frame(s) per shot", style="Panel.TCheckbutton", variable=self.best_var,
                        command=self._filters_changed).pack(side="left")
        ttk.Spinbox(row, from_=1, to=10, width=3, textvariable=self.best_n,
                    command=self._on_sens).pack(side="left", padx=(8, 0))
        check("Skip frames already in dataset", self.dup_var, self._dup_toggled)

        section("Saves to")
        ttk.Label(side, textvariable=self.folder_info, style="Muted.TLabel", wraplength=262,
                  justify="left").pack(anchor="w")
        ttk.Button(side, text="Folder…", command=self.choose_dataset_folder).pack(anchor="w", pady=(6, 0))

        hint = ("Double-click a frame to preview · Shift+click selects a range"
                + ("\nDrop a link, video or folder on the window" if HAVE_DND else
                   "\n(pip install tkinterdnd2 for drag & drop)"))
        ttk.Label(side, text=hint, style="Muted.TLabel", justify="left", wraplength=262).pack(
            side="bottom", anchor="w")

        # ---- main area ----
        main = ttk.Frame(body)
        main.pack(side="left", fill="both", expand=True)

        bar = ttk.Frame(main, padding=(16, 10))
        bar.pack(fill="x")
        ttk.Button(bar, text="Select all", command=self.select_all).pack(side="left")
        ttk.Button(bar, text="None", command=self.select_none).pack(side="left", padx=6)
        ttk.Button(bar, text="Invert", command=self.invert).pack(side="left")
        ttk.Label(bar, text="Every", style="Count.TLabel").pack(side="left", padx=(14, 6))
        self.nth_var = tk.IntVar(value=5)
        ttk.Spinbox(bar, from_=2, to=1000, width=5, textvariable=self.nth_var).pack(side="left")
        ttk.Button(bar, text="Select", command=self.select_nth).pack(side="left", padx=(6, 0))
        self.filter_info = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.filter_info, style="Count.TLabel").pack(side="right")
        self.crop_info = tk.StringVar(value="")
        ttk.Label(bar, textvariable=self.crop_info, style="Warn.TLabel").pack(side="right", padx=(0, 16))
        tk.Frame(main, height=1, bg=BORDER).pack(fill="x")

        act = ttk.Frame(main, style="Panel.TFrame", padding=(16, 10))
        act.pack(side="bottom", fill="x")
        tk.Frame(main, height=1, bg=BORDER).pack(side="bottom", fill="x")
        ttk.Label(act, text="Format", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        self.fmt_var = tk.StringVar(value="PNG")
        ttk.Radiobutton(act, text="PNG", value="PNG", variable=self.fmt_var, style="Seg.Toolbutton").pack(side="left")
        ttk.Radiobutton(act, text="JPG", value="JPG", variable=self.fmt_var, style="Seg.Toolbutton").pack(side="left")
        ttk.Checkbutton(act, text="Auto-caption after saving", style="Panel.TCheckbutton", variable=self.autocap_var,
                        command=lambda: update_settings(auto_caption=bool(self.autocap_var.get()))
                        ).pack(side="left", padx=(18, 0))
        self.btn_save = ttk.Button(act, text="Save selected…", style="Primary.TButton", command=self.save_selected)
        self.btn_save.pack(side="right")
        ttk.Label(act, textvariable=self.sel_info, style="Muted.TLabel").pack(side="right", padx=(0, 14))

        mid = ttk.Frame(main)
        mid.pack(fill="both", expand=True, padx=(12, 0))
        self.canvas = tk.Canvas(mid, bg=BG, highlightthickness=0)
        self.vsb = ttk.Scrollbar(mid, orient="vertical", command=self._on_scrollbar)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vsb.pack(side="right", fill="y")
        self.canvas.bind("<Configure>", lambda e: self._relayout())
        self.canvas.bind("<MouseWheel>", self._on_wheel)
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Double-Button-1>", self._on_double)
        self.canvas.bind("<Control-a>", lambda e: self.select_all())
        register_drop(self.canvas, self._on_drop)
        self.canvas.focus_set()
        self.view_top = 0

        self.status.set("Paste a RedGifs link and click Download & Extract.")

    # ---------------- Projects / view settings ----------------
    def _view_dict(self):
        def num(v, d):
            try:
                return float(v.get())
            except (tk.TclError, ValueError):
                return d
        return {"differ": bool(self.filter_var.get()), "sens": num(self.sens_var, 8.0),
                "blur": bool(self.blur_var.get()), "blur_pct": num(self.blur_pct, 50.0),
                "dark": bool(self.dark_var.get()), "best": bool(self.best_var.get()),
                "best_n": int(num(self.best_n, 1)), "dup": bool(self.dup_var.get()),
                "trim": bool(self.trim_var.get())}

    def _apply_view(self, v):
        self.filter_var.set(bool(v.get("differ", False)))
        self.sens_var.set(float(v.get("sens", 8.0)))
        self.blur_var.set(bool(v.get("blur", False)))
        self.blur_pct.set(float(v.get("blur_pct", 50.0)))
        self.dark_var.set(bool(v.get("dark", False)))
        self.best_var.set(bool(v.get("best", False)))
        self.best_n.set(int(v.get("best_n", 1)))
        self.dup_var.set(bool(v.get("dup", False)))
        self.trim_var.set(bool(v.get("trim", False)))

    def _save_view(self):
        """Remember filter settings (and, in a project, the crop and folder)."""
        try:
            view = self._view_dict()
            if self.project:
                proj = load_project(self.project)
                proj.update({"view": view, "crop": list(self.crop) if self.crop else None,
                             "dataset_dir": self.dataset_dir})
                save_project(self.project, proj)
            else:
                update_settings(view=view)
        except Exception:  # noqa: BLE001
            pass

    def _load_project_state(self):
        names = list_projects()
        self.project_box.configure(values=["(no project)"] + names)
        if self.project:
            proj = load_project(self.project)
            self.project_var.set(self.project)
            self.dataset_dir = proj.get("dataset_dir") or os.path.join(FRAMES_DIR, safe_name(self.project))
            c = proj.get("crop")
            self.crop = tuple(c) if c and len(c) == 4 else None
            self._apply_view(proj.get("view") or {})
        else:
            self.project_var.set("(no project)")
            self.dataset_dir = ""
            self.crop = None                          # a crop belongs to its project
            self._apply_view(load_settings().get("view") or {})
        self._update_crop_info()
        self._update_folder_info()
        self._refresh_hashes()

    def _on_project_pick(self):
        name = self.project_var.get()
        self._switch_project(None if name == "(no project)" else name)

    def _switch_project(self, name):
        if self.busy:
            messagebox.showinfo("Busy", "Wait for the current job to finish (or press Stop) first.")
            self.project_var.set(self.project or "(no project)")
            return
        self._save_view()
        if self.cap_win is not None and self.cap_win.winfo_exists():
            self.cap_win._close()                     # it reads the project's prompt/trigger when opened
        self.project = name
        _project["name"] = name
        update_settings(last_project=name or "")
        self.photo_cache.clear()
        self._frame_hash.clear()
        self._dup_cache.clear()
        self._load_project_state()
        self._rebuild_visible()

    def new_project(self):
        name = safe_name(simpledialog.askstring("New project", "Project name (e.g. the concept you are training):",
                                                parent=self) or "")
        if not name:
            return
        if name in list_projects():
            messagebox.showinfo("Project", "A project with that name already exists.")
            return
        self._save_view()
        # the new project starts from the current view settings, with its own folder and crop
        save_project(name, {"name": name, "dataset_dir": os.path.join(FRAMES_DIR, name), "crop": None,
                            "view": self._view_dict(), "caption": {}})
        self._switch_project(name)

    def delete_project(self):
        if not self.project:
            return
        if messagebox.askyesno("Delete project", f"Delete the project “{self.project}”?\n"
                               "Its images and captions are NOT deleted — only the saved settings."):
            try:
                os.remove(project_file(self.project))
            except OSError:
                pass
            self._switch_project(None)

    def choose_dataset_folder(self):
        d = filedialog.askdirectory(title="Folder for saved frames", initialdir=self._dataset_folder() or FRAMES_DIR)
        if not d:
            return
        if self.project:
            self.dataset_dir = d
            self._save_view()
        else:
            self.last_save_folder = d
        self._update_folder_info()
        self._refresh_hashes()

    def _dataset_folder(self):
        if self.project and self.dataset_dir:
            return self.dataset_dir
        return self.last_save_folder or ""

    def _update_folder_info(self):
        f = self._dataset_folder()
        self.folder_info.set(f if (self.project and f) else ("(you choose when saving)" if not f else f))

    # ---------------- Loading ----------------
    def open_local(self):
        if self.busy:
            return
        path = filedialog.askopenfilename(
            title="Open video / GIF",
            filetypes=[("Video / GIF", "*.mp4 *.webm *.gif *.mkv *.mov *.avi"), ("All files", "*.*")])
        if path:
            self.base_name = os.path.splitext(os.path.basename(path))[0]
            self.source_url = path
            self._begin_extract(path)

    def paste_and_go(self):
        try:
            text = self.clipboard_get().strip()
        except tk.TclError:
            text = ""
        if not text:
            self.status.set("The clipboard is empty.")
            return
        self.url_var.set(text)
        self.start_download()

    def _on_drop(self, items):
        if self.busy:
            self.status.set("Busy — drop again when the current job is done.")
            return
        for it in items:
            it = it.strip().strip("{}")
            if re.match(r"https?://", it, re.I):
                self.url_var.set(it)
                self.start_download()
                return
            if os.path.isdir(it):
                self.open_captioner(folder=it)
                return
            if os.path.isfile(it):
                if it.lower().endswith(VIDEO_EXTS):
                    self.base_name = os.path.splitext(os.path.basename(it))[0]
                    self.source_url = it
                    self._begin_extract(it)
                else:
                    self.open_captioner(folder=os.path.dirname(it))
                return
        self.status.set("Drop a RedGifs link, a video file, or a folder of images.")

    def start_download(self):
        if self.busy:
            return
        link = self.url_var.get().strip()
        if not link:
            messagebox.showinfo("No link", "Paste a RedGifs link first.")
            return
        self.source_url = link
        self.stop_req = False
        self._set_busy(True)
        self.status.set("Resolving link…")
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)
        threading.Thread(target=self._download_worker, args=(link,), daemon=True).start()

    def stop_work(self):
        """Stop button: cancels whatever is running (download, frame extraction or saving).
        Frames already extracted stay on screen and can still be selected and saved."""
        if not self.busy:
            return
        self.stop_req = True
        self.btn_stop.configure(state="disabled")
        self.status.set("Stopping…")

    def _download_worker(self, link):
        part = None
        try:
            video_url, name = resolve_video_url(link)
            if self.stop_req:
                self.q.put(("stopped", "Stopped."))
                return
            ext = os.path.splitext(video_url.split("?")[0])[1] or ".mp4"
            name = re.sub(r"[^\w.-]", "_", name)[:80] or "video"
            os.makedirs(DOWNLOAD_DIR, exist_ok=True)
            dest = os.path.join(DOWNLOAD_DIR, f"{name}{ext}")
            if os.path.isfile(dest) and os.path.getsize(dest) > 0:
                self.q.put(("status", "Already downloaded — reusing saved file…"))
            else:
                self.q.put(("status", "Downloading…"))
                self.q.put(("progress_mode", "determinate"))
                part = dest + ".part"
                download_file(video_url, part, lambda f: self.q.put(("progress", f)),
                              should_stop=lambda: self.stop_req or self.cancel)
                os.replace(part, dest)
            self.q.put(("downloaded", dest, name))
        except InterruptedError:
            if part and os.path.exists(part):
                try:
                    os.remove(part)
                except OSError:
                    pass
            self.q.put(("stopped", "Download stopped."))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", f"Download failed:\n{e}"))

    def _read_range(self):
        """(start_seconds, end_seconds) from the time-range boxes, or None if they can't be read."""
        try:
            a, b = parse_time(self.from_var.get()), parse_time(self.to_var.get())
        except ValueError:
            messagebox.showinfo("Time range", "Couldn't read the time range. Use seconds (12.5) or "
                                "minutes:seconds (1:05), or leave the boxes empty.")
            return None
        if a is not None and b is not None and b <= a:
            messagebox.showinfo("Time range", "The end of the range must be after its start.")
            return None
        return (a or 0.0, b)

    def _begin_extract(self, path):
        rng = self._read_range()
        if rng is None:
            self._set_busy(False)
            return
        self.stop_req = False
        self._set_busy(True)
        self._clear()
        self.video_path = path
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self.status.set("Extracting frames…")
        self._save_view()
        threading.Thread(target=self._extract_worker, args=(path, rng, bool(self.trim_var.get())),
                         daemon=True).start()

    def _extract_worker(self, path, rng, autotrim):
        try:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise RuntimeError("OpenCV couldn't open this file.")
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if not 1.0 <= fps <= 240.0:
                fps = 25.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            cap.release()
            first = max(0, int(round(rng[0] * fps)))
            last = int(round(rng[1] * fps)) if rng[1] is not None else None     # exclusive
            if total:
                first = min(first, max(0, total - 1))
                if last is None or last > total:
                    last = total
            expected = (last - first) if last else 0

            if autotrim:
                crop, _note = detect_black_bars(path)
                if crop:
                    self.q.put(("autotrim", crop))

            folder = os.path.join(cache_root(), cache_key(path, first, last if last else -1))
            cached = load_cache_meta(folder)
            if cached:
                sigs, sharp, cfps, ctotal, cfirst = cached
                self.q.put(("cached", folder, sigs, sharp, cfps, ctotal, cfirst))
                return
            os.makedirs(folder, exist_ok=True)
            self.q.put(("begin", folder, fps, total, first))
            cap = open_capture_at(path, first)
            all_sigs, all_sharp, batch, count = [], [], [], 0
            while not self.cancel and not self.stop_req:
                if last and first + count >= last:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img.thumbnail((THUMB_W, THUMB_H), Image.LANCZOS)
                img.save(thumb_file(folder, count), "JPEG", quality=85)
                sig = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (48, 27),
                                 interpolation=cv2.INTER_AREA).astype(np.float32)
                sh = sharpness(frame)
                all_sigs.append(sig)
                all_sharp.append(sh)
                batch.append((sig, sh))
                count += 1
                if len(batch) >= 8:
                    self.q.put(("frames", batch, count, expected))
                    batch = []
            if batch:
                self.q.put(("frames", batch, count, expected))
            cap.release()
            stopped = self.stop_req or self.cancel
            if not stopped and count:
                try:
                    save_cache_meta(folder, all_sigs, all_sharp, fps, total, first)
                except OSError:
                    pass
            self.q.put(("extract_done", count, expected, stopped))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", f"Extraction failed:\n{e}"))

    # ---------------- Queue polling ----------------
    def _poll(self):
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "status":
                    self.status.set(msg[1])
                elif kind == "progress_mode":
                    self.progress.stop()
                    self.progress.configure(mode=msg[1], value=0)
                elif kind == "progress":
                    self.progress["value"] = msg[1]
                elif kind == "downloaded":
                    self.base_name = msg[2]
                    if self.stop_req:
                        self.progress.stop()
                        self.status.set("Stopped — the video was downloaded but not extracted.")
                        self._set_busy(False)
                    else:
                        self._begin_extract(msg[1])
                elif kind == "stopped":
                    self.progress.stop()
                    self.progress.configure(mode="determinate", value=0)
                    self.status.set(msg[1])
                    self._set_busy(False)
                elif kind == "autotrim":
                    self.set_crop(merge_crops(self.crop, msg[1]))
                    self.status.set("Black bars found and trimmed (see Crop… to adjust).")
                elif kind == "begin":
                    _, folder, fps, total, first = msg
                    self.thumbs.reset(folder, 0)
                    self.fps, self.first_frame = fps, first
                elif kind == "cached":
                    _, folder, sigs, sharp, fps, total, first = msg
                    self.sigs, self.sharp = sigs, sharp
                    self.fps, self.first_frame = fps, first
                    self.thumbs.reset(folder, len(sigs))
                    self.progress["value"] = 1.0
                    self.status.set(f"Loaded {len(sigs)} frames instantly from the thumbnail cache.")
                    self._set_busy(False)
                    self._rebuild_visible(prune=False)
                    self._update_cache_label()
                elif kind == "frames":
                    for sig, sh in msg[1]:
                        self.sigs.append(sig)
                        self.sharp.append(sh)
                    self.thumbs.count = len(self.sigs)
                    total = msg[3]
                    if total:
                        self.progress["value"] = min(1.0, msg[2] / total)
                    self.status.set(f"Extracted {msg[2]}" + (f" / {total}" if total else "") + " frames…")
                    self._rebuild_visible(prune=False)
                elif kind == "extract_done":
                    stopped = len(msg) > 3 and msg[3]
                    if stopped:
                        total = msg[2] if len(msg) > 2 and msg[2] else 0
                        self.status.set(f"Stopped — {msg[1]} frames loaded"
                                        + (f" of {total}" if total else "") + ". Select the ones you want.")
                    else:
                        self.progress["value"] = 1.0
                        self.status.set(f"Done — {msg[1]} frames. Select the ones you want.")
                    self._set_busy(False)
                    self._rebuild_visible(prune=False)
                    self._update_cache_label()
                elif kind == "hashes":
                    if msg[1] == self._hash_job:
                        vals = msg[2]
                        self._dup_arr = np.array(vals, dtype=np.uint64) if vals else None
                        self._dup_cache.clear()
                        self._rebuild_visible(prune=not self.busy)
                elif kind == "save_progress":
                    self.progress["value"] = msg[1]
                elif kind == "saved":
                    stopped = self.stop_req
                    self.progress["value"] = 1.0
                    self.status.set(("Stopped — saved " if stopped else "Saved ") + f"{msg[1]} frame(s).")
                    self._set_busy(False)
                    self.last_save_folder = msg[2]
                    self._update_folder_info()
                    self._refresh_hashes()
                    messagebox.showinfo("Stopped" if stopped else "Saved",
                                        f"{'Stopped early. ' if stopped else ''}Saved {msg[1]} frame(s) to:\n{msg[2]}")
                    if self.autocap_var.get() and msg[3] and not stopped:
                        self.open_captioner(folder=msg[2], only=msg[3], autostart=True)
                elif kind == "error":
                    self.progress.stop()
                    self.status.set("Error.")
                    self._set_busy(False)
                    messagebox.showerror("Error", msg[1])
        except queue.Empty:
            pass
        self.after(40, self._poll)

    def _set_busy(self, busy):
        self.busy = busy
        state = "disabled" if busy else "normal"
        self.btn_go.configure(state=state)
        self.btn_save.configure(state=state)
        self.btn_stop.configure(state="normal" if busy else "disabled")

    # ---------------- Grid drawing ----------------
    def _clear(self):
        self.thumbs.reset(None, 0)
        self.sigs.clear()
        self.sharp.clear()
        self._frame_hash.clear()
        self._dup_cache.clear()
        self.visible = []
        self.filter_info.set("")
        self.photo_cache.clear()
        self.selected.clear()
        self.last_clicked = None
        self.view_top = 0
        self.canvas.delete("all")
        self._update_scroll()

    # ---------------- Filters ----------------
    def _on_sens(self, _value=None):
        if self._filter_job is not None:
            self.after_cancel(self._filter_job)
        self._filter_job = self.after(150, self._filters_changed)

    def _filters_changed(self):
        self._filter_job = None
        self._save_view()
        self._rebuild_visible()

    def _dup_toggled(self):
        self._save_view()
        self._refresh_hashes()
        self._rebuild_visible()

    def _any_filter(self):
        return any(v.get() for v in (self.filter_var, self.blur_var, self.dark_var, self.best_var, self.dup_var))

    def _refresh_hashes(self):
        """Read (in a thread) the fingerprints of the images already in the dataset folder."""
        folder = self._dataset_folder()
        self._hash_job += 1
        job = self._hash_job
        self._dup_cache.clear()
        if not self.dup_var.get() or not folder or not os.path.isdir(folder):
            self._dup_arr = None
            return

        def run():
            try:
                h = dataset_hashes(folder, stop=lambda: job != self._hash_job or self.cancel)
                self.q.put(("hashes", job, list(h.values())))
            except Exception:  # noqa: BLE001
                self.q.put(("hashes", job, []))
        threading.Thread(target=run, daemon=True).start()

    def _is_dup(self, i):
        v = self._dup_cache.get(i)
        if v is not None:
            return v
        h = self._frame_hash.get(i)
        if h is None:
            h = self._frame_hash[i] = sig_dhash(self.sigs[i], self.crop)
        x = np.bitwise_xor(self._dup_arr, np.uint64(h))
        d = int(_POP[x.view(np.uint8)].reshape(-1, 8).sum(axis=1).min())
        v = self._dup_cache[i] = d <= DUP_DISTANCE
        return v

    def dataset_changed(self, folder):
        """Called by the dataset window after images were moved to the trash."""
        if os.path.normcase(os.path.abspath(folder)) == os.path.normcase(os.path.abspath(self._dataset_folder() or "?")):
            self._refresh_hashes()
        if self.cap_win is not None and self.cap_win.winfo_exists():
            if self.cap_win.folder_var.get().strip() == folder:
                self.cap_win.load_folder()

    def _compute_visible(self):
        """Thumbnail numbers to show. Order: blurry → dark/faded → best per shot → "differs
        significantly" (against the last kept frame) → already in the dataset."""
        n = min(len(self.thumbs), len(self.sigs), len(self.sharp))
        self._dup_hidden = 0
        if n == 0:
            return []
        idx = list(range(n))
        if self.blur_var.get():
            cut = blur_cutoff(self.sharp[:n], float(self.blur_pct.get()))
            idx = [i for i in idx if self.sharp[i] >= cut]
        if self.dark_var.get():
            idx = [i for i in idx if not is_dark_or_faded(self.sigs[i])]
        if self.best_var.get() and idx:
            try:
                per = max(1, int(self.best_n.get()))
            except (tk.TclError, ValueError):
                per = 1
            idx = best_per_shot(self.sharp, detect_shots(self.sigs[:n]), idx, per_shot=per)
        if self.filter_var.get() and idx:
            thresh = float(self.sens_var.get())
            kept, anchor = [idx[0]], self.sigs[idx[0]]
            for i in idx[1:]:
                if float(np.mean(np.abs(self.sigs[i] - anchor))) >= thresh:
                    kept.append(i)
                    anchor = self.sigs[i]
            idx = kept
        if self.dup_var.get() and self._dup_arr is not None and idx:
            keep = [i for i in idx if not self._is_dup(i)]
            self._dup_hidden = len(idx) - len(keep)
            idx = keep
        return idx

    def _with_selected(self, idx):
        """Frames you selected stay in the grid even if a filter would hide them, so a pick made
        in the preview window is always visible (and gets saved)."""
        if not self.selected:
            return idx
        n = len(self.thumbs)
        return sorted(set(idx) | {i for i in self.selected if 0 <= i < n})

    def _rebuild_visible(self, prune=True):
        self._filter_job = None
        self.visible = self._with_selected(self._compute_visible())
        if prune:
            self.last_clicked = None
            self.view_top = 0
        n = len(self.thumbs)
        if self._any_filter() and n:
            info = f"Showing {len(self.visible)} of {n} frames"
            if self._dup_hidden:
                info += f" ({self._dup_hidden} already in the dataset)"
            self.filter_info.set(info)
        else:
            self.filter_info.set("")
        self._relayout(keep_scroll=True)
        self.sel_info.set(f"{len(self.selected)} selected")
        if prune and not self.busy:
            self._update_status()

    def _content_height(self):
        rows = (len(self.visible) + self.cols - 1) // self.cols
        return rows * CELL_H

    def _relayout(self, keep_scroll=True):
        w = max(self.canvas.winfo_width(), CELL_W)
        self.cols = max(1, w // CELL_W)
        self._clamp_view()
        self._update_scroll()
        self._draw()

    def _clamp_view(self):
        max_top = max(0, self._content_height() - self.canvas.winfo_height())
        self.view_top = max(0, min(self.view_top, max_top))

    def _update_scroll(self):
        total = max(1, self._content_height())
        h = max(1, self.canvas.winfo_height())
        first = self.view_top / total
        last = min(1.0, (self.view_top + h) / total)
        self.vsb.set(first, last)

    def _on_scrollbar(self, action, *args):
        total = self._content_height()
        h = self.canvas.winfo_height()
        if action == "moveto":
            self.view_top = int(float(args[0]) * total)
        elif action == "scroll":
            n, unit = int(args[0]), args[1]
            self.view_top += n * (CELL_H if unit == "pages" else CELL_H // 2) * (1 if unit != "pages" else max(1, h // CELL_H))
        self._clamp_view()
        self._update_scroll()
        self._draw()

    def _on_wheel(self, e):
        self.view_top -= int(e.delta / 120) * (CELL_H // 2)
        self._clamp_view()
        self._update_scroll()
        self._draw()

    def _draw(self):
        c = self.canvas
        c.delete("all")
        if not self.visible:
            return
        h = c.winfo_height()
        first_row = self.view_top // CELL_H
        last_row = (self.view_top + h) // CELL_H + 1
        x_off = max(0, (c.winfo_width() - self.cols * CELL_W) // 2)
        keep = set()
        for row in range(first_row, last_row + 1):
            for col in range(self.cols):
                pos = row * self.cols + col
                if pos >= len(self.visible):
                    break
                i = self.visible[pos]
                x0 = x_off + col * CELL_W
                y0 = row * CELL_H - self.view_top
                sel = i in self.selected
                rounded_rect(c, x0 + 4, y0 + 4, x0 + CELL_W - 4, y0 + CELL_H - 4, 10,
                             fill=CELL_SEL_BG if sel else CELL_BG, outline=SEL_COLOR if sel else BORDER,
                             width=2 if sel else 1)
                photo = self.photo_cache.get(i)
                if photo is None:
                    photo = ImageTk.PhotoImage(self._display_thumb(i))
                    self.photo_cache[i] = photo
                keep.add(i)
                c.create_image(x0 + CELL_W // 2, y0 + PAD + THUMB_H // 2, image=photo)
                # tick box + label
                bx, by = x0 + PAD + 4, y0 + PAD + THUMB_H + 12
                c.create_rectangle(bx, by, bx + 14, by + 14, outline=SEL_COLOR if sel else "#4a505a",
                                   fill=ACCENT if sel else FIELD, width=1)
                if sel:
                    c.create_line(bx + 3, by + 7, bx + 6, by + 10, bx + 11, by + 4, fill="#ffffff", width=2)
                c.create_text(bx + 22, by + 7, anchor="w", text=f"Frame {self.first_frame + i}",
                              fill="#ffffff" if sel else MUTED, font=(UI_FONT, 9))
        if len(self.photo_cache) > 600:
            for k in [k for k in self.photo_cache if k not in keep]:
                del self.photo_cache[k]

    # ---------------- Selection ----------------
    def _index_at(self, x, y):
        x_off = max(0, (self.canvas.winfo_width() - self.cols * CELL_W) // 2)
        col = (x - x_off) // CELL_W
        if col < 0 or col >= self.cols:
            return None
        row = (y + self.view_top) // CELL_H
        pos = row * self.cols + col
        return self.visible[pos] if 0 <= pos < len(self.visible) else None

    def _on_click(self, e):
        self.canvas.focus_set()
        i = self._index_at(e.x, e.y)
        if i is None:
            return
        if e.state & 0x0001 and self.last_clicked is not None and self.last_clicked in self.visible:
            a, b = sorted((self.visible.index(self.last_clicked), self.visible.index(i)))
            self.selected.update(self.visible[a:b + 1])
        else:
            if i in self.selected:
                self.selected.discard(i)
            else:
                self.selected.add(i)
        self.last_clicked = i
        self._update_status()
        self._draw()

    def _on_double(self, e):
        i = self._index_at(e.x, e.y)
        if i is not None:
            self.preview(i)

    def _update_status(self):
        n = len(self.selected)
        self.sel_info.set(f"{n} selected")
        self.status.set(f"{n} of {len(self.visible)} shown frames selected")

    def select_all(self):
        self.selected = set(self.visible)
        self._update_status(); self._draw()

    def select_none(self):
        self.selected.clear()
        if self._any_filter():
            self._rebuild_visible(prune=False)
        self._update_status(); self._draw()

    def invert(self):
        self.selected = set(self.visible) - self.selected
        self._update_status(); self._draw()

    def select_nth(self):
        try:
            n = max(1, int(self.nth_var.get()))
        except (tk.TclError, ValueError):
            return
        self.selected.update(self.visible[::n])
        self._update_status(); self._draw()

    # ---------------- Preview ----------------
    def _read_frame(self, index):
        """Full-resolution frame for thumbnail number `index` (None if it can't be read)."""
        cap = open_capture_at(self.video_path, self.first_frame + index)
        ok, frame = cap.read()
        cap.release()
        return frame if ok else None

    def preview(self, index):
        if not self.video_path:
            return
        win = self.preview_win
        if win is not None and win.winfo_exists():
            win.lift()
            win.show(index)
            return
        self.preview_win = PreviewWindow(self, index)

    # ---------------- Saving ----------------
    def _choose_save_folder(self):
        if self.project and self.dataset_dir:
            os.makedirs(self.dataset_dir, exist_ok=True)
            return self.dataset_dir
        os.makedirs(FRAMES_DIR, exist_ok=True)
        return filedialog.askdirectory(title="Choose a folder to save the frames in",
                                       initialdir=self.last_save_folder or FRAMES_DIR)

    def save_selected(self):
        if not self.video_path or not self.selected:
            messagebox.showinfo("Nothing selected", "Select at least one frame first.")
            return
        folder = self._choose_save_folder()
        if not folder:
            return
        ext = "jpg" if self.fmt_var.get().lower() == "jpg" else "png"
        wanted = sorted(self.selected)
        self.stop_req = False
        self._set_busy(True)
        self.progress.configure(mode="determinate", value=0)
        self.status.set(f"Saving to {folder}…")
        info = {"video": self.base_name, "source": self.source_url, "path": self.video_path,
                "first": self.first_frame, "fps": self.fps}
        threading.Thread(target=self._save_worker, args=(folder, ext, wanted, self.crop, info),
                         daemon=True).start()

    def _save_worker(self, folder, ext, wanted, crop, info):
        try:
            want = set(wanted)
            first = info["first"]
            params = [cv2.IMWRITE_JPEG_QUALITY, 97] if ext == "jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 3]
            os.makedirs(folder, exist_ok=True)
            next_num = next_file_number(folder)
            cap = open_capture_at(info["path"], first + wanted[0])
            idx = wanted[0]
            saved = 0
            paths, entries = [], []
            while idx <= wanted[-1] and not self.stop_req and not self.cancel:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx in want:
                    name = f"{next_num}.{ext}"
                    out = os.path.join(folder, name)
                    next_num += 1
                    ok2, buf = cv2.imencode("." + ext, apply_crop(frame, crop), params)
                    if ok2:
                        buf.tofile(out)
                        paths.append(out)
                        real = first + idx
                        entries.append({"file": name, "video": info["video"], "source": info["source"],
                                        "frame": real, "time": round(real / info["fps"], 3),
                                        "crop": [round(v, 4) for v in crop] if crop else None})
                        saved += 1
                        self.q.put(("save_progress", saved / len(wanted)))
                idx += 1
            cap.release()
            if entries:
                try:
                    record_sources(folder, entries)
                except OSError:
                    pass
            self.q.put(("saved", saved, folder, paths))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", f"Saving failed:\n{e}"))

    # ---------------- Cropping ----------------
    def open_crop(self):
        if not self.video_path or not self.thumbs:
            messagebox.showinfo("Crop", "Load a video first, then set the crop.")
            return
        win = self.crop_win
        if win is not None and win.winfo_exists():
            win.lift()
            return
        self.crop_win = CropWindow(self)

    def _update_crop_info(self):
        c = self.crop
        if c:
            w, h = round((c[2] - c[0]) * 100), round((c[3] - c[1]) * 100)
            self.crop_info.set(f"Crop on — keeping {w}% × {h}% of each frame")
        else:
            self.crop_info.set("")

    def set_crop(self, crop):
        """Store the crop (fractions of the frame) and refresh the thumbnails to show it."""
        self.crop = crop
        self.photo_cache.clear()
        self._frame_hash.clear()
        self._dup_cache.clear()
        self._update_crop_info()
        self._save_view()
        if self.dup_var.get() and self._dup_arr is not None:
            self._rebuild_visible(prune=False)
        else:
            self._draw()

    def _display_thumb(self, i):
        t = self.thumbs[i]
        c = self.crop
        if not c:
            return t
        w, h = t.size
        x0, y0 = int(c[0] * w), int(c[1] * h)
        x1, y1 = max(x0 + 1, int(round(c[2] * w))), max(y0 + 1, int(round(c[3] * h)))
        t = t.crop((x0, y0, x1, y1))
        s = min(THUMB_W / t.width, THUMB_H / t.height)
        return t.resize((max(1, int(t.width * s)), max(1, int(t.height * s))), Image.LANCZOS)

    # ---------------- Thumbnail cache ----------------
    def _update_cache_label(self):
        try:
            self.cache_info.set("Thumbnail cache: " + fmt_bytes(cache_size()))
        except OSError:
            self.cache_info.set("")

    def clear_thumb_cache(self):
        if self.busy:
            messagebox.showinfo("Busy", "Wait for the current job to finish (or press Stop) first.")
            return
        try:
            size = fmt_bytes(cache_size())
        except OSError:
            return
        if not messagebox.askyesno("Clear cache", f"Delete the saved thumbnails ({size})?\n"
                                   "Your downloaded videos and saved frames are not touched. "
                                   "The current clip will be re-read."):
            return
        clear_cache()
        self._update_cache_label()
        if self.video_path and os.path.isfile(self.video_path):
            self._begin_extract(self.video_path)
        else:
            self._clear()
            self.status.set("Cache cleared.")

    # ---------------- Dataset / captioning ----------------
    def open_dataset(self):
        folder = self._dataset_folder() or FRAMES_DIR
        os.makedirs(folder, exist_ok=True)
        win = self.data_win
        if win is not None and win.winfo_exists():
            win.lift()
            win.folder_var.set(folder)
            win.refresh()
            return
        self.data_win = DatasetWindow(self, folder)

    def open_captioner(self, folder=None, only=None, autostart=False):
        folder = folder or self._dataset_folder() or FRAMES_DIR
        os.makedirs(folder, exist_ok=True)
        win = self.cap_win
        if win is not None and win.winfo_exists():
            win.lift()
            win.folder_var.set(folder)
            win.load_folder()
            if autostart:
                win.start_all(only=only)
            return
        self.cap_win = CaptionWindow(self, folder=folder, only=only, autostart=autostart)

    # ---------------- Cleanup ----------------
    def _on_close(self):
        self.cancel = True
        self._save_view()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
