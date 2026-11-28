# Degas — UX and visual design

Status: v1 · 2026-09-27. Companion to [design.md](design.md) §8. This covers the visual system built in the Phase 1 redesign and the UX plan for Phases 2–7.

## 1. Point of view

Degas is a one-person studio on a phone. The loop is: write a prompt, send it to a rented GPU, watch images arrive, keep the good ones. Two facts shape the interface:

- **The images are the content.** The interface should recede so images read true. It uses a mid-tone toned-paper ground rather than white or black, the way you judge a picture against a grey wall.
- **The GPU is a meter that's running.** The session is always visible, and the time left before it stops for idleness is never more than a glance away.

The visual language comes from Degas's working materials. He drew in pastel on toned paper, usually blue-grey or grey-green, and many of his pictures stop partway, with the hatching still visible. So the app is pastel on toned paper, and **hatching means "not drawn yet"** everywhere: an image being denoised, a queued image, the area outpainting will fill.

## 2. Tokens

Defined in `web/src/styles/tokens.css` (every sheet uses them: the global ones in `web/src/styles/`, the others beside the code they style, which imports them). Dark is the default look on the phone; light follows the system setting.

| Token | Dark (slate paper) | Light (grey-green paper) | Use |
|---|---|---|---|
| `--paper` | `#333b46` | `#dadfd8` | Page ground |
| `--paper-raised` | `#3e4753` | `#e8ebe5` | Prompt block, selected controls |
| `--well` | `#232930` | `#c4cbc3` | Behind every image and in the viewer |
| `--ink` | `#ece8e1` | `#1f262d` | Text (chalk / charcoal) |
| `--ink-muted` | `#a6aeb8` | `#545e68` | Labels, metadata |
| `--accent` | `#efa3b5` | `#a83f60` | Rose chalk: the primary action, focus, the hatching, and later the mask overlay |
| `--ok` / `--warn` / `--danger` | viridian / ochre / vermilion chalks | darker equivalents | Session state, errors |

**Rules for the accent.** Rose means "your action" or "what will change". It's used for the one primary button per screen, focus rings, sliders, the in-progress hatching and, from Phase 6, the painted mask and outpaint margins, both drawn as hatching. It's never used for decoration.

**Type.** Two families, self-hosted through `@fontsource-variable` so the installed PWA works offline:

- *Newsreader* (serif, optical sizes) is for the words you write: the prompt field, prompt captions in the feed, and the viewer's wall label. Prompts are shown in italic, as the title of the work.
- *Schibsted Grotesk* is for the interface: controls, settings, numbers. Numbers that update in place (countdowns, slider values, progress) use tabular figures. Nothing else does, because this face's tabular punctuation is wide.

Scale: 13 / 15 / 16 / 20 / 26 px (`--step--1` … `--step-2`). Labels are sentence case, never all caps.

**Shape.** Radius follows the role: 3 px for image tiles (they're sheets of paper), 6 px for the prompt block, 10–12 px for buttons, full pills for the session chip and counts. There are no drop shadows; separation comes from hairline rules (`--rule`) and paper tone.

**Motion.** There are three moments: sheets rise, the viewer fades in, and hatching fills in as denoising progresses. An indeterminate phase (copying or loading a model) slowly pulses its hatching. All of it is off under `prefers-reduced-motion`.

## 3. Structure

```
┌───────────────────────────────┐
│ Degas               ● L4 12:40│  header: wordmark + session chip (opens GPU sheet)
├───────────────────────────────┤
│                               │
│   screen                      │
│                               │
├───────────────────────────────┤
│ [– 2 +] [ Generate 2 images ] │  generate bar (Create only)
├───────────────────────────────┤
│    Create      Results (2)    │  tabs; Library joins in Phase 3
└───────────────────────────────┘
```

- **Session chip** (replaces the Session tab). It shows *No GPU*, *L4 starting*, *L4 12:40* (idle countdown) or *L4* while a job runs, with a coloured state dot. Tapping it opens the **GPU session sheet**: start (GPU choice, high memory), status, VRAM, stop, keep running, restart worker, and Drive status and rescan. Under VRAM, the session's compute units count up in place every second, in large tabular figures like a taxi meter (*2.41 units*, then *spent this session, at 1.62 an hour*). Under that is the balance: *196.26 compute units left, about 5 days at this rate.* It turns ochre when fewer than 10 hours remain. The start form ends with *198.67 compute units left. The last session used 3.08.* Without figures from Colab, these lines are left out. When the model open in Create needs more than a T4, GPUs below its minimum are dimmed but still selectable, and a line under the choice says *Wan 2.2 T2V A14B needs an A100 or better.* The choice defaults to the last GPU used, raised to the minimum when that one is too small. Choosing a smaller one turns the line into a warning: *Wan 2.2 T2V A14B needs an A100; an L4 may run it slowly.*
- **Results** merges the old Queue and Results tabs into one contact-sheet feed. Each job is a group with its prompt as an italic caption, the model and size underneath, and its images in a grid (three columns for portrait and square, two for landscape). Running and queued jobs come first, with sketch tiles for images that aren't finished. The corner of each group shows *Cancel* while it's pending, then the time the images have left. A sketch tile opens the viewer like a finished one, with the hatching on the well, the job's settings on the wall label, and *Remix*; the viewer stays on it when the image lands.
- **Create** stays put after Generate. A confirmation line in the generate bar says *Queued 2 images* and links to Results. When no GPU is running, the same line says jobs will wait and offers *Start a session*. Each slider has a small `--ink-muted` tick under its track at the family's default, and the default size preset has the same tick under its box. When a slider, number or select differs from its default, *Reset to 28* appears under its label. It sits in the label column, so the row doesn't grow while you drag. Seed, prompts and checkboxes don't get one.
- **Viewer** is full screen on the image well, with swipe, arrow keys and ‹ › to move through the feed. Under the image is a **wall label**: the prompt as the title, then the model, the size and seed, and the sampling settings on separate lines. An image made with image prompts shows their pictures under its prompt (Phase 11). Actions: *Save to Photos* and *Reuse settings*, which loads the spec and its seed into Create.

### Vocabulary

One name per action, used in buttons, confirmations and empty states:

| Action | Button | Confirmation or state |
|---|---|---|
| Submit a job | Generate / Generate 3 images | Queued 3 images. |
| Stop a job | Cancel | Cancelled |
| Run a failed job again | Retry (in the group's corner) | Retrying… The images that didn't finish are queued again with their seeds, in place of the failed group; images it did finish stay, without the error. |
| Load a result's spec into Create | Reuse settings (becomes **Remix** in Phase 3) | — |
| Keep a result (Phase 3) | Keep | Kept |
| Export to the phone | Save to Photos | — |
| Delete one finished job's results | Delete (in the group's corner) | Delete these 4 images? Kept ones stay in the library. The images that will go fade to grey while it asks. |
| Delete every finished result now | Clear results | Delete every finished image and clip? Kept ones stay in the library. |
| GPU | Start L4 session / Stop session / Keep running | Starting L4 / Ready on NVIDIA L4 / Generating on … |
| Worker | Restart worker | — |
| Drive | Rescan Drive | Models indexed 3 h ago. |
| Copy a LoRA from Civitai (or CivArchive) or Hugging Face into Drive | Import a LoRA / Check link / Import | Copying to Drive, 45% of 228 MB · Imported Film Grain XL and added it. |
| Delete a LoRA from Drive | Delete LoRAs (beside Done in the LoRA picker) / Stop deleting | Delete Film Grain XL? Its files go to Drive’s trash. (*Both halves* for an A14B pair.) The row fades to grey while it asks; *Deleted Film Grain XL.* It also comes out of the form. |
| Open the mask editor | Paint the area to redraw / Edit mask | — |
| Close the mask editor | Done | — |
| Use a SAM selection | Add / Subtract / Replace | Shown as an outline. |
| Re-crop a masked image | — | The mask moved with the crop. / The crop left out the whole mask. |
| Letterboxed source | Outpaint the bars | — |
| Add a ControlNet unit | Add (ControlNet row) | — |
| Make a control image | As is / Depth / Pose / Edges | Tracing on the GPU… |
| Limit a unit to part of the image | Limit to an area / Edit area | — |
| Drop a unit | Remove this ControlNet | — |
| Add a reference image (Qwen or FLUX.2 [klein] edit) | Add image (Images row) | — |
| Reorder or drop a reference | Earlier / Remove | — |
| Add an image prompt (SDXL) | Add (Image prompts row) | — |
| Choose what an image prompt carries | Everything / Style / Layout / Style and layout / Face | The line under the chips says what the choice does |
| Drop an image prompt | Remove this image prompt | — |
| FLUX.1 Redux: how closely to follow the picture | Closely / Somewhat / Loosely / Just the gist | The line under the chips says what the choice does |
| FaceID: find the face (automatic with a ready session) | — | The tile shows the face found; *The biggest of 3 faces*; *No face found in this picture.* |
| Put a setting back to the family's default | Reset to 28 (under the label, only when changed) | — |
| Discretion mode (Phase 9) | Cover images (header switch) | Covered tiles read *Show image 1*; prompts *Show prompt* |

"Keep" and "Save to Photos" are deliberately different words. Keeping is about retention inside Degas; Save to Photos exports to the phone.

## 4. Phase plans

Each phase lists the screens it adds or changes, then any new components. Wireframes are phone-width.

### Phase 2: Assets and LoRA

**Model picker sheet.** The Model row opens a sheet instead of a native select once sidecars exist. Each row shows the sidecar label (falling back to the file name), the variant's minimum GPU when it's above a T4 (*needs an L4*), the size, and whether the file is already on the GPU. The cold copy costs about 90 s, so that last fact matters when choosing.

```
┌ Model ─────────────────── Done ┐
│ [search models             ]   │
│ ▣ Studio XL v10                │
│   6.9 GB, on the GPU           │
│ ▢ SDXL base 1.0                │
│   6.9 GB, about 90 s to copy   │
│ ─────────────────────────────  │
│ Indexed 3 h ago.  Rescan Drive │
└────────────────────────────────┘
```

**LoRAs in Create.** A *LoRAs* row sits under Model in the settings list. Each added LoRA is a row with its name, a weight slider and a remove button. Trigger words from the sidecar appear as small chips under the row, and tapping one inserts it at the cursor in the prompt. *Add LoRA* opens the same picker sheet filtered to LoRAs, with preview thumbnails from the index.

```
│ Model            Studio XL v10 ▸│
│ LoRAs                     Add ▸ │
│   Film Grain v3   ──●──  0.80 ✕ │
│   filmgrain                     │  ← trigger-word chip
```

**Import a LoRA.** At the foot of the LoRA picker, above the rescan footer, a quiet *Import a LoRA* button opens a link field (*Civitai or Hugging Face link*) with *Paste* and *Check link*. Checking shows what it is before anything is copied: the name, then the version (a Hugging Face LoRA's repo), base model, *high- and low-noise pair* for a Wan A14B version, and size, then the trigger words and the Drive folder. If it's for another family, that line says so (*for FLUX.1 [dev], so it won't be listed for this model*). Warnings are ochre, such as a Wan version with only one half and no other version holding the other (when one does, both are planned and shown as a pair), or a Hugging Face LoRA whose page doesn't say which model it's for (it's planned for the model Create is on). *Import* starts the copy on the server, and a progress bar reads *Copying to Drive, 45% of 228 MB*, then *Adding its preview and rescanning Drive…*. Closing the sheet doesn't stop it, and the bar is there when you reopen it. When it finishes, the LoRA is added to the form and the line reads *Imported Film Grain XL and added it.* Errors (not a LoRA, a base model Degas doesn't run, already in Drive) appear under the field. The sheet is inside Create's form, so this is a plain group, not a nested form.

**Copy progress.** The sketch tile already shows *Copying model 45%*. The session sheet gains an *On the GPU* section listing cached files and disk used out of the 150 GB budget.

### Phase 3: Save, library and remix

Built. Notes on what shipped: *Kept* in the viewer is a toggle, so tapping it again removes the image from the library (the result stays in the feed until it expires). The kept mark is a rose dog-ear with a paper edge; the *Kept* button repeats it beside its label. The library's viewer adds a *Tags* field (comma-separated, saved on blur) so tag search has something to match. The library grid keeps each image's proportions in three columns under day headings (*Today*, *Yesterday*, *Sep 24*). Deleting from the library asks for confirmation inline.

- **Keep.** In the viewer, *Keep* becomes the primary action and *Save to Photos* moves to second place. Kept tiles carry a small rose corner mark in the feed. A group whose images are all kept shows *Kept* instead of the time left, and the time left turns ochre under 2 hours.
- **Library tab** (the third tab). It has a search field for prompt text and tags, and an *Images / Prompts* switch. The images grid is by date, and opens the same viewer and wall label with *Remix*, *Delete* and (from Phase 4) *Use as source*.
- **Remix** replaces *Reuse settings*. It restores LoRAs and inputs as well as parameters. Any asset that's no longer in the Drive index is flagged on its row: *Not found in Drive. Pick another model.*
- **Saved prompts.** A *Prompts* button at the top right of the prompt block opens a sheet listing saved prompts. Tapping one replaces the prompt fields, and *Save this prompt* sits at the top of the sheet. The viewer in Results and the Library offers *Save prompt* for the item's prompt (*Prompt saved* once it's in the list). The Library's Prompts view lists the same items with rename and delete. There a prompt is cut at three lines; tapping it shows the whole text, and tapping again folds it.
- The empty-state copy changes to *Images you don't keep are deleted 24 hours after the GPU session ends.*

### Phase 4: Wan 2.2 video, image picker, crop editor

Built. Notes on what shipped: the *Image / Video* switch keeps a separate draft per family, and carries the prompt over to a family that has none. The variant follows the model (each variant's models live in their own Drive folder); its name appears under the Model row when the model's label doesn't already say it. A *Fit* row (*Crop to fit*, *Letterbox*, *Stretch*) appears under the source only when its shape differs from the output size. Applying a crop of a different shape (*Free* or a preset) changes the form's size to the crop's, snapped to the model's step. The crop frame's corners are rose chalk L-marks; in *Free* they are the drag handles, and the frame settles back to the middle of the stage when released. The viewer plays clips with the native controls, since Wan clips have no sound to unmute. *Use as source* on an image switches Create to the first image-to-video mode. A14B LoRAs are pairs (`…_high_noise` / `…_low_noise`) with a weight slider per expert. *High memory* in the session sheet starts ticked when the Create model is an A14B.

**Choosing what to make.** A segmented control at the top of Create picks *Image* or *Video* (the family's media type). Below it, above the prompt, a row of mode chips lists every mode that any family of that media offers: *From text*, *From image*, *Edit*, *Inpaint*, *Outpaint*. The mode comes first and the model follows it. The Model picker lists only models that can do the mode. Choosing a mode the current model can't do takes the first model that can, from the same family if it has one, otherwise from the family used most recently that can, carrying the prompt and the source. The variant appears in the Model row. If the variant's minimum GPU is above the running session's, a warning line appears under the row: *Needs an A100; this L4 session may run it slowly.*

**Source slot.** It's a settings row with a thumbnail. Tapping it opens the image picker, and a filled slot has *Crop* and *Remove*.

```
┌ Choose image ──────────── Done ┐
│ Recent  Library  Photos  Link  │
│ ┌──┐┌──┐┌──┐┌──┐                │
│ └──┘└──┘└──┘└──┘                │
│ ──── after picking ──────────   │
│ [ preview, 3024 × 2016 ]        │
│ [ Crop ]         [ Use image ]  │
└────────────────────────────────┘
```

The Link tab has a URL field and a *Paste* button. For a video, the picker offers *First frame*, *Last frame*, or a scrubber.

**Crop editor** (full screen, on the image well):

```
│ Cancel      Crop       Apply │
│ ┌───────────────────────────┐ │
│ │ ░░░┌───────────────┐░░░░░ │ │  image pans and zooms under a fixed frame
│ │ ░░░│               │░░░░░ │ │
│ │ ░░░└───────────────┘░░░░░ │ │
│ └───────────────────────────┘ │
│ Match size  1:1  3:2  16:9  Free│
│ ⟲ rotate   ⇋ flip       Reset │
│ 832 × 1216 from 2016 × 3024   │
└───────────────────────────────┘
```

When the crop scales the image up more than 1.5×, the readout turns ochre and says so. *Resize* (a toggle next to *Flip*, on by default) resizes the crop to the output size; turned off, the crop keeps its own pixels, the readout adds *Kept at its own size; it’s fitted to 1280 × 704 when it’s used.*, and the form's size still follows the crop's shape. Reopening a crop remembers the choice. Reference and image-prompt crops keep their own size already, so they don't show it.

**Video results.** Tiles show the poster frame with the duration in the corner. The viewer plays the clip inline, looped and muted, and tapping it unmutes. The wall label adds a line for frames, fps and duration. *Extend* opens Create in i2v mode with the last frame as the source. A stitched chain appears as its own group captioned *Extended, 3 clips*.

### Phase 5: Queue UX and push

Built. Notes on what shipped: the drag handle is three strokes of hatching, since a queued job isn't drawn yet. A lifted group is raised paper that extends past its edges (a spread, not a shadow) and follows the finger; a rose line marks where it will land. The handle also moves a group with the arrow keys. With a mouse the group lifts at once. *Move to top* sits under *Cancel* in the group's corner. The *Cancelled / Undo* toast is an inverted pill above the tab bar, and only appears for queued jobs, since a running job can't be restored. A batch's Seed row offers *Random seeds* and *Count up*, with a *from* field under *Count up*. An empty field means counting up from a random seed. The notification question is a raised-paper strip under the header. The sheet's switch reads *When images finish*, and when Degas isn't installed it explains how to add it to the Home Screen instead. The icon keeps the upper half of the *D* in solid chalk and leaves the lower half in hatching (`web/public/icon.svg`, PNGs from `web/scripts/icons.sh`).

- **Reorder and cancel.** Queued groups in Results get a drag handle (long-press to lift) and a *Move to top* action. Cancelling a queued job shows an *Undo* link in a toast for 5 s.
- **Seeds for batches.** When the batch size is above 1, the Seed row becomes a two-way choice: *Random seeds* or *Count up from 1234*. A fixed seed with a batch is disallowed, as the design doc says.
- **PWA.** The icon is an italic *D* in chalk on slate paper, with rose hatching across its lower half. `theme-color` is already set per scheme.
- **Notifications.** Degas asks once, after the first job finishes while installed to the home screen: *Get a notification when images finish?* with *Allow* and *Not now*. After that it's a toggle in the GPU session sheet. The idle warning 2 minutes before shutdown uses the same wording as the sheet: *L4 stops in 2:00 if no job runs.* When a new session or a reset worker is ready: *L4 is ready.*

### Phase 6: Image-to-image, inpaint and outpaint

Built. Notes on what shipped, including where it changed from the plan below:

- **The mask is hatching, not a wash.** The plan said rose at 50%. A translucent red wash is every inpaint tool's default and muddies the picture; the masked area is literally what isn't drawn yet, so it's drawn in the same rose hatching as a sketch tile, and you see the image between the strokes. The brush paints with a hatch pattern anchored to the canvas, so strokes join without seams. The hatching is sized for the fitted zoom and scales with pinch-zoom like paper.
- **Mask editor.** *Brush*, *Erase* and *Select* in a three-way switch; a *Size* slider with a ring under the pointer; undo and redo, *Invert*, *Clear*, and *Blur*, which previews the form's mask blur. An *Image* slider fades the photo, not the mask. It paints at up to 2048 px a side; the server scales the mask to the image. One finger paints, two pinch and pan; a stroke started just before a pinch is dropped.
- **Select (SAM 3, pulled forward from Phase 7).** Tap to include (a rose dot), long-press or *Exclude* to leave out (a hollow ring), or type what to select and *Find*. The answer is an outline, not hatching, until *Add*, *Subtract* or *Replace*, so the mask's meaning stays "will be redrawn". *Smaller* and *Bigger* move between SAM's candidates; *Grow* (default 8 px, up to 128) gives the selection a margin to blend into, and the outline shows it grown; it sits above the candidates so it can be set before selecting. On a short screen the tools scroll under the image. Without a ready session, or without SAM 3 in Drive, the Select panel says which.
- **Mask row.** Under Source in Inpaint: the source thumbnail with the mask laid over in rose, *Edit mask*, and *Clear*. Generate stays disabled until there's a mask. Cropping the source again carries the mask with it.
- **Outpaint** is placement on the canvas rather than a stepper per side: the Size row is the canvas, and the source sits on it with hatched margins. Drag it, scale it with *Image size*, or push it *Left*, *Right*, *Top*, *Bottom* or back to the *Centre* (buttons that wouldn't move it are dimmed). The readout says *+288 px left, +288 px right*. The default fits the source inside the canvas, centred; if that fills it, the source starts at 75%. Choosing *Letterbox* in the Fit row offers *Outpaint the bars*.
- The mode chips scroll sideways instead of wrapping when four don't fit. Only *Inpaint* and *Outpaint* offer inpainting checkpoints, and a checkpoint's variant name shows under the Model row.
- *Use as source* sends an image to the family Create has open: an image goes to *From image* (or stays in *Inpaint* or *Outpaint*), and only a video draft sends it on to image-to-video.

The plan as written before building:

**Mask editor** (full screen). The mask is painted in rose at 50% over the image, so "affected area" uses the same colour as every other "what will change" cue.

```
│ Cancel       Mask        Done │
│ ┌───────────────────────────┐ │
│ │   image + rose mask       │ │  two fingers pinch and pan; one finger paints
│ └───────────────────────────┘ │
│  Brush  Erase     ●───── size │
│  ↶ ↷   Invert  Clear  ◐ image │
└───────────────────────────────┘
```

**Outpaint.** A preview shows the source inside its padded canvas, and the new margins are drawn in the same hatching as a sketch tile, since that's where new pixels will go. Each side has a stepper, the edges can be dragged, and *Fill to target size* pads to the current Size preset.

A *Denoise strength* slider row appears for i2i and inpaint, from the schema.

### Phase 7: Control

Built. Notes on what shipped, including where it changed from the plan below:

- **A control image is a study, not a picture.** In the ControlNet rows, each unit's image is drawn in chalk on the paper: greyscale and screen-blended on the slate, inverted and multiplied as charcoal on the grey-green. An edge map reads as a line drawing and a depth map as tone. Thin lines are level-stretched so they survive the 34 px thumbnail. With an area, the trace fades to a quarter outside it, since the unit only guides there. No new colour is involved.
- **The editor shows what the model reads**, in its true colours on the well (a pose's colours tell the model which limb is which). *Over the picture* lays the trace on the photo it came from, dimmed, to check they line up.
- **Tracing is a tap.** The chips are *As is*, *Depth*, *Pose* and *Edges*; tapping one traces the picture straight away (there's no *Run*), with the preview in pulsing hatching while the GPU works. *Edges* adds a *Detail* slider (0 to 100%, one value for Canny's two thresholds) that traces again when it rests. Without a ready session the trace chips are disabled and a note says why. A trace picks a ControlNet that reads it when the unit has none, and a model that reads another kind gets a warning: *This looks like an edges model; the image is a depth map.*
- **The picture comes first.** An empty unit asks for the picture whose layout the image should follow, with *Use the source* (when Create has one) and *Choose image*. Cropping crops the picture, not the trace, and traces it again; an area follows the crop.
- **Weight, not strength**, so it doesn't collide with *Denoise strength* in the same form, and matches the LoRA rows.
- **Steps** is two thumbs on one track counted in the form's steps, with the guided span in rose and a readout, *1–24 of 30*, rather than fractions. The note under it says what the range is for: *Early steps set the layout; ending early leaves the details free.*
- **Area** opens the mask editor titled *Area*, painting over the photo the trace came from (same size) and selecting in it with SAM. The blur preview is hidden, since areas aren't blurred.
- A ControlNet model can guide one unit; up to three units. A unit closed with neither an image nor a model is dropped. Generate stays disabled until every unit has both.

The plan as written before building:

- **ControlNet section** in Create, under LoRAs. Each unit is a row showing a thumbnail of its control image, the model name and the scale. Tapping a unit opens the **control editor sheet**: an image slot (using the picker), preprocessor chips (*Depth*, *Pose*, *Edges*) with a *Run* button and a preview, the model, strength, a two-thumb start–end range, and *Limit to an area*, which opens the mask editor for regional control.
- SAM in the mask editor shipped in Phase 6.

### Phase 8: Qwen-Image 2.1

The plan:

- **A second image family, no new screen.** Under Image, the Model picker lists SDXL checkpoints and Qwen models together, each row naming its family; choosing one from the other family switches Create to it, carrying the prompt. Qwen does *From text*, *Edit* and *Inpaint*. The form comes from the schema, so CFG, Steps, Schedule and *Remove VAE grid* need no new widgets. CFG's note says what the number does: *Above 1 uses the negative prompt and takes twice as long.*
- **Images row.** In *Edit* and *Inpaint*, a row under Source lists the other images the prompt can refer to, as thumbnails numbered from 2. The source is image 1, and the Source row says so (*Image 1*). *Add image* opens the image picker. Each thumbnail has *Crop*, *Earlier* (move up one) and *Remove*. There are up to 9, and the row says *Refer to them by number: "the jacket from image 2".* A reference has no Fit row, because the model takes each at its own shape. Its *Crop* (on the row, or in the picker) opens the crop editor without *Match size*: the crop starts as the whole image, is *Free* by default, and keeps its own pixel size. The readout turns ochre when the model will scale the crop up more than 1.5× (to the output's pixel count): *The model scales it up 2.4×, so fine detail will be soft.*
- **Inpaint** reads as it does for SDXL (Source, Mask), plus the Images row. There's no *Denoise strength*, because the model redraws the whole picture and the mask decides what is kept.
- **Size.** The presets come in two tiers, 1K and 2K. 2048² is selected by default. The GPU warning under Model already covers a T4 session.
- **Nothing is rose that isn't changing:** reference thumbnails are ordinary image thumbnails, not hatched.
- **Upsample prompt** (added later, in *From text* and *Edit*) works as it does for FLUX 3 (Phase 16), but it's **off** by default, as in Kokon. The text encoder writes the rewrite, so no other model loads. *Upsample style* (*Kokon* or *Degas*, the system prompt it writes with) is under More settings.

### Phase 9: Discretion

Built. For the subway or the couch: a switch in the header, left of the session chip, covers every image and prompt until you touch it. It's an eye, closed and on raised paper while it's on (`aria-pressed`, labelled *Cover images*), and it's remembered on the device. An inline script in `index.html` sets `<html data-discreet>` before the first paint, so a relaunch never flashes an image.

- **Glassine, not hatching.** A covered image lies under glassine, the paper laid over a pastel to protect it: blurred past recognition, desaturated and washed with paper. Hatching still means only "not drawn yet". A covered prompt keeps the shape of its words but not the words.
- **Where.** Tiles in Results, Library and the image picker's Recent and Library grids, the viewer's image, its wall-label prompts and the image prompts' pictures under them (uncovered with the image or the prompt), the feed's captions and model names (uncovered together), the viewer's model and LoRA line (uncovered with its image), and a failed job's error, whose blur stays vermilion so a failure still shows. Create's 34 px source, reference, mask and control thumbnails stay covered, as there's no tap to spare on them. The full-screen editors (crop, mask, placement) and the picked preview are clear, because you open them on purpose.
- **Uncovering.** Tap a covered tile to uncover it, and tap again to open it. Hold it to see it only while your finger is down (a move first means scrolling). In the viewer, each image starts covered unless its tile was uncovered, and a tap uncovers it. An uncovered image shows its prompt too; a covered image's prompt can still be uncovered on its own. Swipes don't count as taps. Tap a prompt to uncover it.
- **Covering again.** Closing the viewer, changing tabs, and leaving the app cover everything.
- **App switcher.** When the app loses focus, a plain paper shield with the wordmark covers the screen. It's set on the DOM directly, not through React, so it paints as soon as possible. It drops when the app has focus again. A share sheet or photo picker also raises it, but only hiding the app covers what you'd uncovered. iOS may take its snapshot before the shield paints, so covered is also the resting state: at worst, the snapshot shows what you uncovered just before leaving.
- **Notifications.** While the mode is on, the service worker drops the body (the prompt, or an error) and keeps the title, *2 images finished*.

### Phase 10: Flux

Built. Two new families, found under the Model button like Qwen. They need no new widgets, because each form is built from its family's schema.

- **FLUX.1 [dev]** has only *From text*. Its settings are *Guidance* (3.5), *Steps* (28) and the size. There's no *Negative prompt* and no *CFG*, because the model is guidance-distilled, and the Guidance field says so.
- **FLUX.2 [klein]** does *From text* and *Edit*. Its settings are *Steps* (4, and the field says the model is distilled to 4) and the size. In *Edit*, the *Images* row takes up to 3 images after the source, since klein reads 4 in all. Its *Add image* is disabled at that limit, as Qwen's is at 9: the limit comes from the variant (`max_refs`). A family whose variant declares no references has no Images row, even in *Edit*.
- **Crop readout.** Klein scales references down to 1 megapixel and never up, so cropping a reference small doesn't bring the ochre *The model scales it up* warning that Qwen shows.

### Phase 11: Image prompts

Built. SDXL gets pictures that work like the prompt (IP-Adapter; [ip-adapter.md](ip-adapter.md) has the research). No new colour or shape.

- **Name.** *Image prompts*: what IP stands for, and distinct from Qwen's *Images* (referred to by number) and from *ControlNet* (which fixes layout). The row sits under ControlNet in every SDXL mode, and a unit with two pictures shows them as a small pile.
- **The pictures are cut square**, because the encoder sees a small square from the middle: the tile shows what the model reads. The note under them says so (*fine detail and text don't carry*). *Crop* opens the crop editor at 1:1 with the other shapes still there; a picture's size doesn't matter, so there's no upscale warning, and a non-square crop says *The model sees the middle square.* Non-square pictures get *Show it: The middle square / All of it, letterboxed*.
- **Chips say what to take**, not which blocks: *Everything*, *Style*, *Layout*, *Style and layout*, *Face*. Each sets the blocks, its default weight (0.6 for Everything and Face, 1 for the rest) and a model of the kind it wants (a plus model; a composition model for Layout; a face model for Face). The Model row stays underneath, and a model that doesn't suit the choice gets an ochre line (*This is a face model; it reads faces, not style.*).
- **Steps** reuses ControlNet's range, with its own note: *Ending early keeps its influence on the big shapes and leaves the details to the prompt.*
- **Area** is where in the output the picture applies, painted in the mask editor titled *Area* over Create's source when it has the output's shape, else over a plain canvas of that shape.
- **On the wall label.** The viewer shows an image's image prompts under its written prompt, in Results and Library alike: each unit's pictures as 64 px squares (the squares the model read), then its model and the row's summary without the picture count (*Style, weight 1.00, steps 1–24*; *Face, weight 0.80*; *Loosely, weight 1.00*). The text sits beside one or two pictures and under three or four. There's no heading; the group is named *Image prompts* for a screen reader. A tap on a picture opens it over the viewer on the well, up to the 1024 px square that's stored, with its unit's two lines under it, *Back*, and ‹ › through the image's pictures when there are several. A covered picture uncovers on the first tap, like a tile.
- Thumbnails are ordinary images, never rose or hatched. Discretion covers the 34 px ones in the row; the sheet is opened on purpose and stays clear.

### Phase 12: Faces

Built. *Face* prefers a FaceID model when Drive has one, which reads who the person is rather than what the photo looks like.

- **The face the model reads is what the tile shows.** With a ready session, each picture is sent to the GPU as it's added, and its tile turns into the aligned face crop InsightFace found: the model's own view, so a wrong face is obvious. Several faces add *The biggest of 3 faces*; none shows *No face found in this picture.* in ochre. Without a session, one line says the face is found when the job runs.
- **No cropping needed**, and the note under the chips says so: *Who the person is. The model finds the face itself, so the picture needn't be cropped.*
- **Two more sliders**, only for FaceID: *Face structure* (how much of the face's shape comes from the picture, on top of who it is) and *Face LoRA* (the LoRA trained with the model; lower lets the checkpoint's look through). Each has its note under it. The LoRA isn't added to the LoRAs row, because it belongs to the model.
- Weight starts at 0.8 for FaceID, 0.6 for a CLIP face model.

### Phase 13: FLUX.1 Redux

Built. FLUX.1 gets the same *Image prompts* row and sheet, showing only what Redux can do. The family says what that is (`image_prompt_options`), so no screen knows about Redux by name.

- **One question instead of five chips.** Redux has no blocks to pick, so the *Everything / Style / Layout* chips, *Area* and *Steps* are gone. In their place, *How closely*: *Closely*, *Somewhat*, *Loosely* (the default) and *Just the gist*, each with a line saying what it does, from *Close variations of the picture; the prompt has little say.* to *Its overall colour and feel; the prompt leads.* It shrinks how much of the picture the model reads, which is the best lever on a model that otherwise copies the picture and ignores the prompt.
- **Weight starts at 1.** The row reads *Loosely, weight 1.00*.
- Pictures are still cut square: SigLIP squashes them to 384 px squares.

### Phase 14: LTX-2

Built. LTX-2 is a video family found under the Model button. Its form comes from the schema, with one new row.

- **First and last.** A third video mode chip after *From text* and *From image*. The Source row becomes *First frame*, and a *Last frame* row under it works the same way: *Choose an image* opens the image picker, and it has *Crop* (at the output's shape) and *Remove*. *Generate* stays disabled until both frames are set. The last frame is fitted to the output with the source's *Fit*. A family offers the chip only if a variant declares `flf2v`.
- **Sound.** LTX clips have sound. The viewer still starts every clip muted and looping, because iOS autoplays only muted video. The player's own controls unmute it, and there's no separate sound button. A stitched chain keeps its sound.
- **Distilled variants** (LTX-2.5 and LTX-2.3 Distilled) have no *Steps* or *CFG*: the schedule is fixed. Under More settings they have *Upscale 2×* (*Make the video at half size, then upsample and refine it*). LTX-2.3 has *Steps*, *CFG*, and under More settings *Audio CFG* and *STG*.
- **Extend** shows for every family that can continue a clip (`extendable`), so LTX clips get it too. It is no longer tied to Wan.

### Phase 16: FLUX 3

Built. FLUX 3 Image is an image family found under the Model button. Its form comes from the schema, with one new switch.

- **Upsample prompt.** A switch under CFG, on by default. On, BFL's prompt upsampler expands the prompt (and, for an edit, what it sees in the images) into a full scene caption, which is what the model is trained on. Off sends the prompt as written, for a caption you wrote or pasted yourself.
- **Writing caption.** While the upsampler works, the sketch tile reads *Writing caption* and its hatching pulses, as it does for loading.
- **On the wall label.** Under the prompt (and its negative), *Caption:* and the caption in full, in roman Newsreader at the negative prompt's size and colour: the italic title stays your words, and the caption is the model's. It's covered with the prompt in discretion mode (*Show caption*). Kept images keep it. *Remix* loads the prompt you wrote, not the caption.

### Phase 17: MOSS-Image

Built. MOSS-Image is an image family found under the Model button, with three variants, *MOSS-Image Base*, *MOSS-Image SFT* and *Kromoss*. Each one lists only the models in its own folder. The form comes from the schema. The LoRAs row works as it does for other families (up to 4); it has no reference or control rows.

- **CFG** is a slider on the main form, default 3. Its description says to raise it for short prompts, and that the 8-step turbo LoRA wants CFG 1 with 8 steps. The form doesn't change Steps or CFG when that LoRA is added.
- **Shift** and **Skip layer** are under More settings. *Skip layer* is a select: *Block 22* (the default), *Block 24*, *Block 26* or *Off*.

### Phase 18: Fibo 2.0

Built. Fibo 2.0 is an image family found under the Model button, with one variant, *Fibo 2.0 Dev*, doing *From text*, *From image* and *Edit*. The form comes from the schema, with no new widgets.

- **Upsample prompt** works as it does for FLUX 3, on by default, but Bria's model writes a structured JSON caption, which the wall label shows as it is. Its description says that an edit with more than one image always sends the prompt as written (Bria's edit model reads only one image).
- **Edit.** The Images row takes up to 4 images after the source. The prompt refers to them as `<image_1>`, `<image_2>` and so on, or by number.
- **From image** is Bria's *Inspire*: the picture inspires a new one rather than being redrawn, so there's no *Denoise strength* and no *Upsample prompt*. The prompt is optional; its description gives an example change ("the same scene, the whale is blue"), and *Generate* is enabled with it empty. Create allows an empty prompt for any schema that doesn't list `prompt` as required.
- There's no negative prompt and no LoRAs row: Fibo uses Bria's own negative, and the pipeline loads no LoRAs. CFG is a slider, default 5, and Steps default to 50.

### Phase 19: Krea 2

Built. Krea 2 is an image family found under the Model button, with three variants, *Krea 2 Raw*, *Krea 2 Turbo* and *Kroma* (added later), each doing *From text* and *Edit*. Each one lists only the models in its own folder. The form comes from the schema, with no new widgets.

- **Raw** has a negative prompt and a CFG slider (default 5.5, or 3 in *Edit*; its description says 1 turns it off). **Turbo** has neither, and *Steps* defaults to 8, with the field saying the model is distilled to 8. Raw's sizes go up to 1536², Turbo's to 2048².
- **Kroma** (lodestones' fine-tune with Turbo merged in) has Turbo's sizes and 8 steps (the field says 8 to 12, or 4 with its 4-step DMD LoRA), plus a negative prompt and a CFG slider that defaults to 1 (off); its description says Kroma runs at 1 to 1.5. Its 4-step DMD LoRA is listed in the LoRAs row as *Kroma 4-step DMD*.
- **Edit LoRA** (in *Edit* only) is a select: *General edit* (the default) or *Identity*. Its description says Identity puts the person from the photo into the scene or pose the prompt describes, and that a second image is the person and the source the scene.
- **Images row.** It takes 1 image after the source, which only *Identity* reads. With *General edit*, Generate is refused with *Only Identity reads a second image, the person*.
- The edit LoRAs are ordinary LoRAs in `loras/krea2/`, so the LoRAs row lists them too. Choosing one there sets its weight. The job loads the one *Edit LoRA* names either way.

### Phase 20: BluePixel

Built. BluePixel is an image family found under the Model button, with one variant, *BluePixel-Turbo*, which does *Edit* only, so the Model picker lists it only in *Edit*. The form comes from the schema, with no new widget.

- **Settings:** *Steps* (4, and the field says the model is distilled to 4), *CFG* (3; its description says 1 turns it off and halves the time) and the size. Sizes are multiples of 64 and default to 4096². The presets are 4K at four aspects each way, plus 1K and 2K squares for quicker edits.
- **No Images row**: the variant reads no references (`max_refs` 0). Its LoRAs row stays empty, and a job with a LoRA is refused with *BluePixel doesn't take LoRAs*.

### Phase 21: MiniMax H3 Image

Built. MiniMax H3 Image is an image family found under the Model button, with one variant, *MiniMax-H3-Image*, doing *From text* and *Edit*. The form comes from the schema, with no new widgets.

- **Settings:** only the size and seed. The model is distilled to six fixed steps with no CFG, so there's no *Steps*, *CFG* or negative prompt. Sizes are multiples of 32 and default to 2048²; the presets are 2K at four aspects each way, then MiniMax's 16-megapixel sizes. The prompt's description says to describe the whole picture, and in an edit to name the images as `<Picture 1>` (the source), `<Picture 2>` and so on, saying what to keep and then what to change.
- **Images row** (*Edit*): up to 15 images after the source.
- Its LoRAs row stays empty, and a job with a LoRA is refused with *MiniMax H3 Image doesn't take LoRAs*.

### Phase 22: PAN 2

Built. PAN 2 is a video family found under the Model button, with one variant, *PAN 2*, doing *From text* and *From image*. The form comes from the schema, with no new widgets.

- **Upsample prompt.** On by default, as for FLUX 3: Qwen3.5 writes PAN 2's structured JSON caption from the prompt and the clip's length, seeing the first frame in *From image*. The tile reads *Writing caption* meanwhile, and the caption shows on the wall label. Off sends the prompt as written, and it must then be a PAN 2 JSON caption: plain text is refused at Generate ("needs a JSON caption, turn Upsample prompt on for plain text"), since PAN 2 draws noise from it. The prompt's description says so.
- **Settings:** size (multiples of 32, 1248×704 as trained, or 960×544 either way for drafts), *Frames* (up to 241, 10 s), *Frame rate*, *Steps* (50), *CFG* (2.5), and *Shift* under More settings. There's no negative prompt: the model's own structured negative is always used.
- **Extend** continues a clip from its last frame. Its LoRAs row stays empty.

## 5. Component inventory

| Component | Status | Notes |
|---|---|---|
| `Sheet` | Phase 1 | Bottom sheet; Escape and scrim close it; focus returns to the opener |
| `SessionChip`, `SessionSheet` | Phase 1 | |
| `SchemaForm` | Phase 1 | Prompt block + settings rows; `leadingRows` slot for non-schema rows; default ticks and *Reset to …* (`resetLabel` in `lib/schema.ts`) |
| Sketch tile | Phase 1 | `.tile.sketch` with `--p` in 0..1; `.waiting` and `.indeterminate` variants |
| Viewer + wall label | Phase 1 | Shared by Results and Library |
| `AssetPicker` | Phase 2 | Models and LoRAs (ControlNets in Phase 7); search from 7 rows; a `footer` slot |
| `CivitaiImport` | Civitai import | The LoRA picker's footer: link, plan, progress (`import` events) |
| `LoraList` | Phase 2 | Single weight 0–2; paired high/low weights in Phase 4 |
| `Viewer`, `SaveToPhotos` | Phase 3 | Shared by Results and Library; actions and extra wall-label rows are slots; `Viewer/ImagePrompts` shows a spec's image prompts, and `Viewer/PictureViewer` one of their pictures larger |
| `SavedPromptsSheet` | Phase 3 | Saved prompts from the prompt block |
| `LibraryScreen` | Phase 3 | Images / Prompts, search, day-grouped grid |
| `ImagePicker` | Phase 4 | Recent, Library, Photos, Link; frame choice for videos |
| `CropEditor` | Phase 4 | Full screen; geometry in `crop/crop.ts`; `free` for references (Phase 8) |
| `MaskEditor`, `MaskThumb` | Phase 6 | Full screen, canvas; helpers in `mask/mask.ts` and `mask/canvas.ts`; SAM 3 Select |
| `PlaceEditor` | Phase 6 | Outpaint placement; geometry in `place/place.ts` |
| `ControlList`, `ControlThumb` | Phase 7 | Unit rows; the chalk-study thumbnail |
| `ControlEditor` | Phase 7 | Sheet; hosts the image picker, crop, area and model pickers in its place; `StepRange`; helpers in `control/control.ts` |
| `RefList` | Phase 8 | Ordered reference images for Qwen edits; *Crop*, *Earlier* and *Remove* |
| `ImagePromptList`, `ImagePromptEditor` | Phase 11 | Image prompt rows and their sheet; helpers in `image-prompt/imagePrompt.ts`, and the words shared with the viewer in `lib/imagePrompts.ts`; `StepRange` is shared with `ControlEditor`; `CropEditor` has a `square` mode |
| `Tile`, `CoveredText`, `DiscretionToggle` | Phase 9 | Result/library/picker tile with covering; a covered prompt; the header switch. State and the shield in `lib/discretion.ts`; `useCover` in `hooks/useDiscretion.ts` |

## 6. Quality floor

- Tap targets are at least 44 px. Inputs are 16 px so iOS doesn't zoom on focus.
- Every control has a visible label or an `aria-label`. Sketch tiles are `role="img"` with their progress as the label.
- Focus is visible (a 2 px rose ring) and sheets move focus in and back out.
- `prefers-reduced-motion` turns off all animation, including the pulsing hatching.
- Safe-area insets are respected at the top, in the tab bar, and in sheets.
