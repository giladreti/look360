# look360

Turn Insta360 X4 footage into finished flat video: stitch the two lenses, stabilise
with the camera's own gyro, and move a virtual camera through the sphere, by hand in
a web editor or from a plan file that a script or an AI agent writes.

Python; ffmpeg does the pixel work, on the GPU.

![The editor: preview, timeline with keyframes, and the side panel](docs/editor.jpg)

## What it does

- **Stitches from the camera file.** Each lens is projected with the factory
  calibration stored in the `.insv`; the seam shifts with the scene to hide parallax
  and is blended in several frequency bands.
- **Stabilises in 3D** with the camera's gyro, keeps the horizon level, and can
  correct rolling shutter row by row.
- **Reframes with keyframes.** A shot is a path of `[time, yaw, pitch, field of view]`
  keyframes. Between them the camera can glide, ease, move linearly or hold; each
  stretch can play at 0.5x to 20x; the view can go from flat to wide to a small world
  within one shot.
- **Renders in one GPU pass**, lenses to finished frame, with no intermediate 360
  video. About 10 frames a second at 4K on an Intel Iris Xe.
- **Fixes what the camera left behind:** fog or smear on a lens, compression grain
  in narrow views, a seam that twitches next to something close.
- **Grades the picture:** HDR, black-and-white or the picture as recorded, plus
  brightness, contrast, shadows, highlights, clarity and the rest by hand.
- **Edits photos too:** a `.insp` is stitched like a video frame, levelled, and reframed
  into as many pictures as you like, from a flat view to a small world.
- **Handles dive-case footage:** the refraction of the Invisible Dive Case under
  water, and the band neither lens sees there.

## Requirements

- Linux, Python 3.9 or newer.
- ffmpeg with VAAPI and OpenCL (`program_opencl`), and a GPU that provides both.
  Version 6.1 is the one it was tested with.
- Footage from an Insta360 X4: the `.insv` files and, next to them, the camera's
  `.lrv` preview files.

It was built and tested on one machine (Intel Iris Xe, Ubuntu's ffmpeg 6.1.1) with
5.7K 30 fps footage from one camera. Other GPUs, cameras and recording modes are
untested. Stitching a whole clip falls back to the CPU when OpenCL is missing; the
one-pass render and the editor's full-resolution frames need the GPU.

## Install

```bash
git clone <this repository> look360 && cd look360
python3 -m venv .venv && .venv/bin/pip install -e ".[finder]"
```

`uv sync --extra finder` does the same if you use uv (and takes torch without the
CUDA libraries). The command is then `.venv/bin/look360`.

The `finder` extra is the `ultralytics` package (AGPL-3.0, with torch, about 1 GB):
the editor needs it once, to prepare the model that finds people. Without it
(`pip install -e .`: only numpy, onnxruntime and OpenCV) everything else works the same and
the editor finds people with a smaller detector in the browser.

## Quick start

```bash
look360 probe /path/to/sdcard                  # what is on the card
look360 edit /path/to/DCIM/Camera01/VID_..._00_026.insv
look360 edit /path/to/DCIM/Camera01          # or the whole folder: pick a clip or a photo from its pictures
look360 edit /path/to/DCIM/Camera01/IMG_..._00_003.insp    # a photo
```

`edit` opens the editor at `http://127.0.0.1:8124/` (this computer only). The first
start stitches a small preview from the camera's `.lrv`. Aim, add keyframes, save,
and render from the page. The plan is saved as `plans/<clip>.json` in the folder you
started from; open it again with `look360 edit plans/<clip>.json`, or render it
without the editor:

```bash
look360 render plans/<clip>.json -o clips/<clip>          # 4K, one clip per shot
look360 render plans/<clip>.json --join film.mp4          # and one film of all shots
look360 render plans/<clip>.json --cut 12.5-20 --cut 1:02-1:30   # without these stretches of the clip
```

## Trim a camera file

Keep part of a recording as a new, editable `.insv`. The matching `.lrv` follows it
unless you pass `--no-lrv`. Both files keep the same picture times, lens calibration,
gyro, accelerometer and exposure data. Originals are never overwritten.

```bash
look360 trim recording.insv --start 1:20 --end 1:35 -o run.insv
look360 trim recording.insv --start 42 --duration 12 --keyframe
look360 insv trim recording.insv -o aligned.insv
```

Times are seconds or `H:MM:SS.s`, rounded to the nearest frame. The end is
exclusive. Keep at least two frames. Omit `-o` to append `-trim` to the name.

- **For a fast cut**, use `--keyframe`. The start moves back to the previous
  keyframe when necessary. The command prints the actual interval.
- **For an exact start**, leave that option off. A cut on a keyframe copies the
  X4 lens streams. Between keyframes, lossless HEVC encoding of the selected
  frames preserves every decoded pixel but can take much longer and use much
  more space. A shorter cut re-encodes sound as AAC and can re-encode the
  preview as H.264.
- **To make an already trimmed clip self-contained**, omit both time bounds. The command
  keeps the existing video and audio bytes and rebuilds the sensor records.
  This works for a continuous trim with a verified original time map. If the
  map is missing and the clocks disagree, trim the original recording instead.

Some trimmed clips keep the entire recording's gyro history. You can open
them directly. The editor and renderer read the embedded time map (record
`0x80`) to find each picture's original exposure time. The trim command
requires a continuous run of source frames so it can copy the corresponding
sensor records.

Tested with X4 and X4 Air dual-stream camera files. The output is for look360.
It omits the camera's cached thumbnails, which could show discarded footage.
Compatibility with other editors has not been verified.

## The editor

Drag the picture to aim the camera. While the video plays, dragging steers and the
path is recorded as keyframes. A paused frame is shown at the camera's full
resolution, stitched on the spot with the shot's fog removal and seam setting; a few
seconds later its fine seam and steady blend are in it too.

The side panel has **Save** at the top and **Render** at the bottom, both always
visible, and tabs in between:

**Timeline** (picture above). Shots, and for each keyframe a thumbnail of its view,
its time and direction, how the camera gets to the next keyframe, and how fast that
stretch plays. Coloured bands on the timeline mark the stretches that are not 1x.
Trimming is here too: drag the ends of a shot's bar, or cut stretches out of its
middle (mark with `I` and `O`, cut with `X`; any number of cuts, each can be put
back). A shot with cuts still renders as one clip, the pieces joined.

**Flattening.** Flat, Wide, Small world or Tunnel at the playhead, blended between
keyframes. Small world shows the ground as a planet with the filmed sky around it,
and turns and tilts itself to where the most sky surrounds the planet.

![Small world, aimed at the sky](docs/small-world.jpg)

**Objects.** Click a thing in the picture to mark it ("Mark one myself"): its outline
is drawn at once, a click on it adds what is missing and an Alt-click takes away what
does not belong. Then let the camera aim at it
or follow it: the editor finds it again in every frame and writes the keyframes,
while the video plays ("follow") or for the whole shot at once ("track shot"). A
person, animal or vehicle is followed by the detector: "follow" first looks through
the shot for it (15 to 20 s for half a minute of footage, once), then plays with the
camera on it and its outline drawn.
"Find everyone in this shot" follows every person, animal and vehicle through the
shot, also people far away, and lists each with its whole path: somebody who walks
behind a rock and comes out seconds later somewhere else stays one object, and the
camera travels on to where they come out. It also offers what stands apart from its
surroundings as a shape of its own -- a sea stack, a rock in the water -- and follows
that by its outline. "Suggest in this frame" does the same for
the paused frame only. The picture shows each object's outline, not just a marker. Both use a detector that runs on your machine (YOLOE; the
first time, the editor fetches and prepares its model: 266 MB, a few minutes;
nothing of your footage leaves the machine). On a selfie stick that includes you,
as "Camera holder".

![Objects marked in the picture](docs/objects.jpg)

**Color & effects.** A filter and a slider per control, previewed live.

![The HDR look and its controls](docs/color.jpg)

**Corrections.** Per shot: lens-fog removal, rolling shutter, a steady seam, the fine
seam and the steady blend (both on unless switched off), lens colours, purple fringes,
lamp flicker, clean-up, fades.

**Info.** What the camera file says about itself: when it was recorded, its length,
camera and firmware, and which files of the project belong to it.

**Render.** This shot or all shots, as landscape, portrait or square from 540p to
4K (the preview takes the shape at once), optionally joined into one
film. A bar shows how far the render is, what it is doing, and roughly how long it
still takes.

![The timeline with speed bands, and a render in progress](docs/render.jpg)

## The plan file

Everything the editor does ends up in a JSON file, and everything in it can be
written by hand or by a program:

```json
{
  "insv": "/path/to/VID_20240101_120000_00_001.insv",
  "coord_frame": "world",
  "curve": 1,
  "look": "hdr",
  "rolling_shutter": true,
  "shots": [
    {
      "name": "coast",
      "start": 340.2,
      "end": 390.6,
      "keyframes": [[340.2, 160, -8, 140], [352.0, 190, -14, 140], [365.0, 184, -24, 140]],
      "transitions": ["spline", "linear", "spline"],
      "speeds": [1, 4, 1],
      "fade": [0.5, 0.5]
    }
  ]
}
```

| key | on | meaning |
| --- | --- | --- |
| `keyframes` | shot | `[time, yaw, pitch, fov]`, in seconds and degrees; a fifth number is the projection at that keyframe |
| `transitions` | shot | per keyframe, the way to the next: `spline`, `smoothstep`, `linear`, `ease-in`, `ease-out`, `hold` |
| `speed`, `speeds` | plan, shot | playback speed, 0.5 to 20; `speeds` is per keyframe interval. The sound follows at the same pitch |
| `cuts` | shot | `[[from, to], ...]` in seconds: stretches left out of the shot. It still renders as one clip, the remaining pieces joined |
| `curve` | plan, shot | 0 = flat (rectilinear), 1 = wide (stereographic); fov 285 looking down is a small world |
| `look`, `grade` | plan, shot | `hdr`, `bw`, `original`, and single controls on top (`look360 looks` lists them) |
| `defog` | plan, shot | measure and remove the grey veil of a fogged or smeared lens |
| `rolling_shutter` | plan, shot | stabilise every sensor row with the rotation of its own moment |
| `seam_steady` | plan, shot | `"static"` holds the seam still when something close sits on it |
| `lens_guard` | plan, shot | `"auto"`, `"bare"`, `"standard"` (plastic), `"premium"` (glass), `"mixed"` (material unknown) or `"legacy"` (pre-guard calibration). New camera edits default to Auto. Existing plans with no key keep Legacy. |
| `seam_blend` | plan, shot | `"steady"` (default): no line and no faint clouds of colour at the seam on snow, sand or plain sky; `"frame"`: the older blend |
| `parallax` | plan, shot | on unless `false`: solves the seam and the parallax together, so that things close to the camera run on across the join; `false` renders faster, with the older seam |
| `color_match` | plan, shot | bring the two lenses to one brightness and colour |
| `defringe` | plan, shot | take the violet out of fringes beside burnt-out areas (`true`, or a strength from 0 to 1) |
| `deflicker` | plan, shot | take out the flicker of lamps on 50 / 60 Hz mains |
| `denoise`, `fade` | plan, shot | clean-up: `"auto"` (every patch as strongly as its noise asks for), `"iso"` (by the camera's ISO) or a number; fade in and out, in seconds |
| `bits` | plan, shot | `10` renders HEVC with 10 bits per sample |
| `dive_case`, `water` | plan | dive-case footage and the time spans spent under water |
| `objects` | plan | named directions over time, for the editor's Objects tab |

Angles are in a gravity-levelled world frame when `"coord_frame"` is `"world"`, so a
keyframe keeps pointing at the same thing however the camera shakes.

**View width decides sharpness.** The lens records about 15.5 pixels per degree. A
narrow flat view at 4K enlarges that two to four times and looks soft or grainy; a
wide view (`"curve": 1`, fov 130 to 150) enlarges it about 1.5 times and stays crisp.

### Lens guards on X4, X4 Air, X5 and X6

`look360 guard CLIP.insv` shows the profile chosen for a file and the evidence for it.
Auto reads the camera tags and checks the overlap at several points through the clip.
It can reject an apparent guard when the lenses line up much better without it.
The choice holds throughout the clip. Close objects alone cannot identify the guard
material. If you know the hardware, select **Lens guard** under **Corrections and finish**
or set the plan or shot key. The shot overrides the plan. A command-line choice applies
to all shots for one run.

```sh
look360 render plans/ride.json --lens-guard auto
look360 frame plans/ride.json --t 3 --lens-guard premium -o check.png
look360 stitch CLIP.insv --lens-guard bare -o processed/bare
```

Use the original camera file for exports. An already stitched master cannot change
its lens geometry. Standalone `stitch` defaults to Auto and skips existing outputs
unless you specify `--force`. The video's preview and pause image keep their old
geometry. Check a frame export to see the correction. New photo plans also use Auto.
For a photo override, set `lens_guard` in its JSON plan and reopen it.

Profiles cover the measured X4, X4 Air, X5 and X6 V6 lens families. The Air, X5 and
X6 each use one profile for all guard settings, and Auto uses the X5's for its ND16,
ND32 and ND64 filters as well. The X5 and X6 guard profiles match MediaSDK's
calibration, but no footage shot through those guards was at hand. Auto retains the existing calibration on unsupported
files. A manual profile needs a supported calibration. Dive cases use their own optics.

## Commands

| command | purpose |
| --- | --- |
| `guard PATH` | show lens guard selection for a clip, photo or folder |
| `probe PATH` | list clips, their layout and length |
| `edit PLAN.json`, `edit CLIP.insv`, `edit PHOTO.insp` or `edit FOLDER` | the web editor: a clip, a photo, or everything in a folder |
| `render PLAN.json` | render every shot of a plan (`--join`, `--cut`, `--keep`, `--look`, `--grade`, `--defog`, `--denoise`, `--parallax`, `--color-match`, `--defringe`, `--deflicker`, `--bits 10`, `--enhance`, `--aspect 9:16`) |
| `enhance PLAN.json` | set the picture controls of every shot from what it looks like (`-n` only prints them) |
| `frame PLAN.json --t 12.3 -o PIC.jpg` | one frame of a plan as a picture, as a render shows it (JPEG or PNG) |
| `sheet FILE -o OUT` | contact sheets: times down, directions across, labelled |
| `view FILE -o PNG` | one flat still at a time, yaw, pitch and fov |
| `still FILE -o PNG` | one frame of the whole sphere, in any projection |
| `stitch PATH` | a whole clip to 360 video (`--quality proxy` or `master`, `-p` for other projections) |
| `plan FILE -o PLAN.json` | propose shots by motion, as a starting point |
| `reframe FILE --shot ...` | one-off clips from a stitched video, without a plan |
| `metadata get FILE`, `metadata set date 2026 FILE...` | what a camera file says about itself (date, camera, firmware); `set date` corrects the date of files recorded with a wrong clock, inside the files and without renaming them (`-n` lists the changes; setting the old date again takes them back) |
| `looks`, `projections` | list the colour filters and the projections |
| `viewer FILE` | write a small HTML 360 player next to a video |

## For agents and scripts

The tool was built so that a program can look at 360 footage before deciding where
to point the camera: `sheet` writes labelled contact sheets of every direction over
time, `view` checks one framing, the plan file carries the decision, and `render`
executes it.

- [`.claude/skills/edit-clip/`](.claude/skills/edit-clip/SKILL.md) is a skill for
  agents that **edit a clip**: the loop from probing a card to handing a plan over,
  every plan key, and how to diagnose a soft, grainy or shaky picture. Claude Code
  picks it up by itself in this repository; any other agent can read the files.
- [AGENTS.md](AGENTS.md) is for agents and people who **change the code**: what
  must not break, how the stitching, stabilisation and corrections work, what was
  measured, and what was tried and dropped.

## Limits

- Tested on one camera model, one recording mode and one GPU (see Requirements).
- `metadata set` is the only command that writes into camera files. It changes the
  date inside them in place, at the same length, and never renames.
- Photos: the 5888x2944 `.insp` of the X4. Their pictures are drawn by the editor page
  (what you see is what is saved); they get the look, not sharpening or the video
  corrections, and `look360 render` does not take a photo's plan.
- The preview shows framing, motion and the look. The fine seam and the steady blend
  show in a paused frame, not while the video plays. Sharpening, rolling-shutter
  correction, lens colours, fringes, flicker, clean-up and fades only appear in a render.
- The camera records 8 bits; a 10-bit render keeps what blending and grading make of
  them, it does not add what was not recorded. Flicker removal was only tested with
  flicker put into clips: none of the test footage was shot under such lamps.
- Object suggestions know people, animals and vehicles, and scenery that stands
  apart from what is around it as one shape (a sea stack against the sea; not a
  peak among peaks or a house among houses). For anything else there is
  only a contrast finder, which offers a few places that stand out; on a body-worn
  camera some of those are the person carrying it. A detector's guess is a guess.
- An outline is the detector's, or, where it has none for the place you clicked,
  cut out by colour (GrabCut): good for a thing that differs from its surroundings,
  rough for one that does not. A thing followed by its outline is followed at the
  camera file's key frames (one every 0.67 s) for as long as something of its shape
  is found where it should be.
- The people-finder's model comes from Ultralytics and is AGPL-3.0, as is the
  `ultralytics` package of the `finder` extra.
- People, animals and vehicles are followed through a shot by the detector; that
  takes about as long as the shot plays. Two people walking one behind the other
  can be taken for each other where one covers the other, and somebody who is only
  a few degrees tall and never came near may not be found at all.
- Following anything else needs something compact with a shape of its own; it slides
  along roads, hops between identical things and gives up on faint things in mist.
  It stops when it is no longer sure, sometimes while the thing is still in view.
- A stitched 360 file carries no spherical metadata, so an ordinary player shows it
  as a flat 2:1 picture; `look360 viewer` plays it as a sphere.
- `plan` scores motion, not interest.
