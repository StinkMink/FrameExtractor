# Frame Extractor

A Windows desktop app for turning a video clip into a clean set of still images, with optional
auto-captioning, so they can be used as training data (for example for a LoRA).

You paste a RedGifs link (or open a video you already have), the app splits the video into every
frame, you pick the frames you want, and it saves them as numbered images. It can crop out
watermarks and write a caption file for each saved image using a vision model running locally in
LM Studio.

## Features

- Download a RedGifs clip from its link, or open a local video / GIF
- See every frame as a thumbnail while extraction is still running
- Hide near-duplicate frames with an adjustable "differs significantly" filter
- Select frames by clicking, ranges, every Nth frame, or select all / none / invert
- Crop every saved frame with one manual selection, or auto-detect a watermark
- Save as PNG or JPG at full resolution, numbered `1.png`, `2.png`, `3.png`, ...
- Stop button for downloading, extracting and saving
- Auto-caption saved images with a local vision model (LM Studio), then review and edit the captions
- Quality filters: hide blurry, dark or faded frames, keep only the best frame(s) of each shot, skip
  frames already in your dataset
- Extract only a time range, and auto-trim black bars
- Named projects (own folder, crop, filters, prompt and trigger phrase)
- Thumbnails kept on disk, so a clip you've opened before comes back instantly
- Preview player with frame stepping, play, scrubber and selection
- Captions that learn from your corrections, per-image notes, context frames and saved prompt presets
- Source tracking, delete-from-app (to a `_trash` folder), a dataset panel and an HTML report
- Drag and drop of links, videos and folders (optional)
- May or may not work with other video services. If there is one you want support for, post an Issue and let me now.

## Two interface versions

- `redgifs_frame_extractor.py` — the original layout (rows of controls across the top).
- `redgifs_frame_extractor_v2.py` — the same program with a dark sidebar layout: Source, Time range,
  Filters and Saves-to in a left panel, the frame grid in the middle, format / auto-caption / Save in a
  bottom bar, progress and cache in a status bar. Cards, ticks and buttons are restyled, and the
  caption, crop, dataset and preview windows share the dark theme.

Both use the same folders and settings, so you can switch between them freely.

## Requirements

- Windows with Python 3.9 or newer (Tkinter is included with the standard Windows Python)
- The Python packages in `requirements.txt`: `requests`, `opencv-python`, `pillow`
- Optional: `tkinterdnd2` enables drag and drop (the app works without it)
- For captioning only: [LM Studio](https://lmstudio.ai/) with a vision-capable model

## Install and run

```
pip install -r requirements.txt
python extract.py
```

The app creates these next to the script:

| Folder / file   | What it holds |
|-----------------|---------------|
| `downloads/`    | Every video you download. A link you've already downloaded is reused, not fetched again. |
| `frames/`       | The folder offered by default when you save frames. |
| `settings.json` | Your captioning settings and the filter settings used when no project is active. |
| `projects/`     | One `.json` per project (folder, crop, filters, prompt, trigger phrase). |
| `presets.json`  | Prompt presets you saved. |
| `cache/`        | Thumbnails of clips you've opened (see below). Safe to delete. |

## Extracting and saving frames

1. **Load a video.** Paste a RedGifs link (or a direct .mp4, .webm or .gif address) and click
   **Download & Extract**, or click **Open local file...**.
2. **Browse the frames.** Thumbnails appear while extraction is running. Double-click one for a
   full-size preview.
3. **Hide near-duplicates (optional).** Tick **Only show frames that differ significantly** and move
   the slider. Each frame is compared with the last frame kept, so slow movement still adds a new
   frame once it has changed enough. Left shows more frames, right shows fewer.
4. **Select frames.** Click a thumbnail to toggle it, Shift+click to select a range, or use
   Select all, Select none, Invert and Every Nth. These act only on the frames currently shown.
5. **Save.** Choose PNG or JPG and click **Save selected...**. Frames are saved at the video's full
   resolution.

Saved files are named with just a number. The app finds the highest number already in the folder
and continues from there, so you can save from many videos into one folder without overwriting
anything. PNG and JPG saves share one sequence.

**Stop.** The **Stop** button beside the progress bar cancels a download, an extraction or a save.
Stopping an extraction keeps the frames loaded so far, and you can still select and save them.
Stopping a download deletes the partial file.

## Time range, quality filters and duplicates

**Time range.** Type a start and end (`12.5` or `1:05`; blank means the whole clip) before loading.
Only that part is extracted. Frame numbers and times shown and recorded are the clip's real ones.

**Quality filters** (second row of tick boxes). They combine, applied in this order:

| Filter | What it does |
|--------|--------------|
| Hide blurry frames | Hides frames softer than the chosen % of the clip's typical sharpness (variance of the Laplacian). |
| Hide dark / faded | Hides nearly black, blown-out white and washed-out low-contrast frames. |
| Best frame(s) per shot | Splits the clip at hard cuts and keeps the sharpest N frames of each shot, spaced apart. |
| Only show frames that differ significantly | The existing filter, applied to what's left. |
| Skip frames already in the dataset | Hides frames that look like an image already saved in your dataset folder (a 64-bit perceptual hash, so crops and re-encodes still match). The count of hidden frames is shown. |

Dark frames at the start of a fade count as a cut for "per shot", so a fade can give you an extra
frame. The filter settings are remembered.

**Auto-trim black bars.** Tick it to trim letterbox/pillarbox bars when a clip loads, or use the
button in the Crop window. It's merged with any crop you've already set.

## Projects

Use the **Project** box at the top. **New...** creates a project that starts with the current filter
settings and its own save folder (`frames/<name>`; change it with **Folder...**). A project remembers
its folder, crop, filter settings, and the prompt, trigger phrase and leave-out/accuracy options. When
a project is active, **Save selected...** saves straight into its folder without asking. Choose
**(no project)** for the old behaviour. Deleting a project doesn't delete its images.

## Thumbnail cache

Thumbnails are written to `cache/` as small JPEGs while a clip is extracted, so long clips don't fill
memory, and reopening the same clip (and time range) is instant. The label at the top right shows the
cache size; **Clear cache** deletes it and re-reads the current clip.

## Preview player

Double-click a thumbnail. Keys: Left/Right = one frame, Up/Down = previous/next frame shown in the
grid, Space = play/pause, S or Enter = select/deselect, C = crop view on/off, Home/End. A scrubber and
buttons do the same. Frames hidden by a filter can still be selected here.

## Cropping and watermarks

Click **Crop...** once a video is loaded.

- **Manual crop:** drag a rectangle over the part you want to keep, or type the trim amounts (in %)
  for the left, top, right and bottom. The "Keeps ..." readout shows the resulting size, and the
  Preview frame slider lets you check other frames.
- **Auto-detect watermark:** samples about 40 frames and looks for small, sharp shapes near the
  edges that never change while the picture behind them does. It proposes the thinnest strip that
  removes each one. Check the result and adjust it before applying.
- **Apply crop** stores it. The crop is applied to every frame you save, and the thumbnails and
  preview show it too. A red note shows while a crop is active.

Auto-detect only finds static, fairly small watermarks near an edge. It can't find moving or very
faint ones, it won't suggest cutting more than 25% of the frame, and it can't tell a watermark from
the background when the camera never moves. In those cases, drag a crop by hand.

The crop is stored as fractions of the frame and stays on when you load another video. Use
**Reset** in the crop window, then **Apply crop**, to clear it. **Auto-trim black bars** looks for
rows and columns that stay black in every sampled frame.

## Auto-captioning

The app sends each saved image to a vision model served by LM Studio on your own computer and
writes the result next to the image: `1.png` gets `1.txt`. Nothing is uploaded.

### Set up LM Studio

1. Download a vision-capable **Instruct** model (keep its `mmproj` file next to the main GGUF if you
   download manually; LM Studio's own downloader handles this).
2. Load the model and start LM Studio's local server from the Developer tab.
3. The default address, `http://localhost:1234/v1`, is already filled in.

Standard Qwen-VL models often refuse explicit images. If you see refusals, try an uncensored
("abliterated") Qwen3-VL build or a model made for captioning, such as JoyCaption.

### Use it

Click **Captioning...** to open the caption window, or tick **Auto-caption after saving** to caption
new frames as soon as they are saved. Click **Connect / list models** to pick a model, then
**Caption images**.

| Setting | What it does |
|---------|--------------|
| Image folder | The folder of images to caption. |
| Model | The model to use. Blank means whatever LM Studio has loaded. |
| Trigger phrase | Placed at the start of every caption. |
| Max tokens | Longest reply allowed. Raise it if captions are cut off. |
| Prompt | Tells the model how to describe each image. Reset prompt restores the default. |
| Leave out of captions | Setting / background and Clothing. Removes those items from your prompt and adds a short note to leave them out, so captions can focus on the action. Your prompt stays in charge, and length and detail are kept. |
| Only describe what's clearly visible | Adds a note telling the model not to guess, and to count people carefully. |
| Double-check each caption | A second pass shows the model the image and its draft and asks it to remove anything wrong. About twice as slow. |
| Image size | Longest side, in pixels, of the image sent to the model (768 to 1536). |
| Randomness | Lower means fewer invented details. The default is 0.10. |
| Skip images that already have a caption | Only captions images that don't have one yet. |
| Never mention | Comma-separated words (e.g. `hair`). They're removed from every caption afterwards, along with the little phrase around them ("with long red hair"). Models often ignore "don't mention X" in a prompt, so this is done after the fact. If nothing sensible would be left, the caption is kept and marked `?`. **Tidy existing captions** applies it to captions already saved. |
| Look at the action first | An extra request before the caption: the model answers three short questions (what is touching what, whether anything is inserted — yes / no / unclear and where — and positions), and the caption is written from those answers. Helps with missed actions and invented insertions. |
| Agreement runs | Captions each image 1–5 times and keeps the most typical result. If the runs disagree a lot the caption is marked `?`. Costs one request per run. |
| Preset | Saved prompt + leave-out/accuracy options. Three are built in (Detailed, Action focus, Short); **Save current as...** adds your own. |
| Learn from my corrections | Captions you change are remembered and shown to the model (with their images) as examples of your wording. |
| Examples shown to the model | How many of your most recent examples to send (0 to 5). More examples cost more time and memory. |
| Context frames each side | 0, 1 or 2 other saved frames from the same clip (before and after) sent as context. The model is told to caption only the target. |

### Review and edit

Click an image in the list to see it and its caption. Edit the caption by hand and click
**Save caption** (edits are also saved when you move to another image), or use
**Regenerate this one** to ask the model again. Drag the divider between the picture and the caption
to give the caption more room.

Under the caption: a **note for the whole clip** (used for every frame from the same clip, with "describe only what is visible in this frame"), the image's **source** (clip, frame, time), a **note for this image** that is added
to the prompt whenever that image is captioned (for example "the person is on the left"),
**Use as example** (marks the caption as a good example), and **Delete image...** (moves the image
and caption to the `_trash` folder inside the dataset folder; nothing is erased).

Marks in the list:

| Mark | Meaning |
|------|---------|
| `✓`  | Has a caption |
| `·`  | No caption yet |
| `!`  | The caption file holds a refusal or is empty. It counts as not captioned. |
| `?`  | The double-check changed the caption a lot, so check this one first. Lasts for the session. |

**Tidy existing captions** removes filler openers such as "Based on the image provided," from
captions already on disk. New captions are cleaned the same way automatically, including lead-ins
like "Here is an analysis of what is depicted:" and comments about your prompt.

If a model refuses an image, the refusal is not saved as a caption. After three failures in a row the
run stops and shows the first error.

## Sources, examples and the dataset folder

Next to your images the app keeps three small files: `sources.json` (which clip, source link, real
frame number, time and crop each image came from), `notes.json` (per-image notes) and `examples.json`
(captions you corrected). Image trainers ignore them. Deleting an image removes its entries.

## Dataset panel and report

**Dataset...** shows image and caption counts, sizes and shapes, caption length, the most common words,
images per source clip, and warnings (missing, very short or very long captions, captions missing the
trigger phrase, repeated captions, small images, many different shapes, one clip dominating).

- **Check for duplicates** finds near-identical images in the folder; **Move the later image of each
  pair to trash** cleans them up.
- **Move all its images to trash...** removes everything taken from one clip.
- **Make report** writes `dataset_report.html` in the folder (stats, warnings, per-clip table, and a
  contact sheet with each image's caption) and opens it in your browser.

## Drag and drop

With `pip install tkinterdnd2`, drop a RedGifs link on the window to download it, a video file to open
it, or a folder of images to open it in the caption window. Without it, use **Paste & go** (reads the
clipboard) or paste into the link box.

## Tips for training data

- **Use many sources.** Frames from one clip look alike. Take a few different frames from many
  different clips rather than hundreds from one.
- **Crop out watermarks, logos and text.** They get learned along with everything else.
- **Keep the concept name out of the prompt.** Put it in the trigger phrase. If the prompt names the
  concept, the model tends to describe the prompt instead of the picture.
- **Use natural-language captions** for models with a vision-language text encoder (Krea 2, Flux,
  Qwen-Image and similar), not tag lists.
- **Read through the captions.** Check the `?` ones first. A bigger model gives more accurate captions
  than any prompt change.
- Only train on material you have the right to use, and don't build the likeness of a real person
  without their consent.

## Troubleshooting

| Problem | What to try |
|---------|-------------|
| "Couldn't reach the server" | Start LM Studio's local server (Developer tab) and check the Server URL. |
| Every caption is "I can't help with that." | Switch to a model that doesn't refuse (see above). |
| Captions are cut off | Raise Max tokens, and drag the divider to enlarge the caption box. |
| Captions describe things that aren't there | Tick the accuracy options, lower Randomness, try a larger model. |
| A download fails | RedGifs may have changed its site. **Open local file...** still works with a video you saved yourself. |
| Auto-detect finds nothing | Drag a crop by hand. |
| "Skip frames already in the dataset" hides nothing | Set the dataset folder (a project's folder, or **Folder...**, or save once) so the app knows where to look. |
| Thumbnails look grey after deleting `cache/` by hand | Click **Clear cache** or reload the clip. |
| Drag and drop does nothing | Install `tkinterdnd2`. |

## Limits

- Downloading depends on RedGifs' own web interface, so a change on their side can break it.
- Captions come from a vision model and will contain mistakes. Review them before training.
- Watermark auto-detect is a heuristic and only handles static overlays near the edges.
- Blur, dark/faded, shot and duplicate detection are simple image measurements. Check the result and
  adjust the sliders; they can be wrong on unusual footage.
- Learned examples make each request larger. If the server is slow or runs out of memory, use fewer
  examples or no context frames.
