---
name: edit-clip
description: Edit Insta360 360-degree footage (.insv) into finished flat video with the look360 CLI of this repository - look at a clip, decide where the virtual camera points, write or refine a plan (keyframes, flattening, transitions, speed, looks, corrections), check the framing, render, and hand the plan to the person in the web editor. Use this whenever someone asks to review, reframe, cut, edit, grade, speed up, stabilise or render a clip, to pick angles or make a film from shots, to fix a soft, grainy, shaky or foggy picture, or to open the editor - also when they only name a clip or an SD-card folder and want something made from it.
---

# Editing a clip with look360

An Insta360 camera records everything around it. Editing means deciding where a
virtual camera looks at each moment and rendering that view as ordinary video.
With look360 the decision lives in a **plan**: a JSON file of shots and keyframes.
You write the plan, the renderer executes it, and the person can open the same plan
in a web editor and keep going by hand.

You cannot watch video. You work from pictures: contact sheets that show every
direction over time, single stills, and frames taken from short test renders. Look
at them with your image-reading tool before you decide anything, and again before
you report a result. A framing you have not seen is a guess.

Run the tool as `look360`; inside this repository that is `.venv/bin/look360`.

## The loop

### 1. Find the footage

```bash
look360 probe /path/to/sdcard          # clips, layout, length
```

On an SD card the real files are in `DCIM/Camera01/`: `VID_<date>_<time>_00_<n>.insv`
is the recording, `LRV_..._01_<n>.lrv` its low-resolution twin. The `MISC/` folder
holds small stubs with the same names; paths into it are redirected for you, and
the `.lrv` is found and used automatically wherever a quick look is enough.

### 2. Look

```bash
look360 sheet CLIP.insv -o review/CLIP --rows 6 --pages 2
```

This writes `review/CLIP-01.png`, `-02.png`, ... and `review/CLIP.index.json`. Each
row is a moment (the time is printed on it), each column a direction (`yaw 0`,
`yaw 60`, ...). Read the pages. Use `--every SECONDS` or more `--pages` for a finer
look at a stretch, `--pitch` to look up or down.

For one direction at one moment:

```bash
look360 view CLIP.insv -o check.png --t 12.5 --yaw 135 --pitch -5 --fov 85
```

**Sheets and `view` are in camera coordinates**: yaw 0 is where the front lens
pointed at that instant, and nothing is stabilised or levelled. They tell you what
is where, and when. They are not what a render will look like.

`look360 plan` can propose shots by motion (it needs a stitched proxy, see
`references/commands.md`). It finds activity, not the best subject; treat it as a
list of moments to look at.

### 3. Write the plan

Start from this and save it as `plans/CLIP.json`:

```json
{
  "insv": "/full/path/to/CLIP.insv",
  "coord_frame": "camera",
  "ease": "spline",
  "curve": 1,
  "shots": [
    {
      "name": "lookout",
      "start": 4.0,
      "end": 16.0,
      "keyframes": [[4.0, 120, -8, 140], [10.0, 150, -10, 140], [16.0, 170, -12, 140]]
    }
  ]
}
```

A keyframe is `[time, yaw, pitch, field of view]`, seconds and degrees. Times are
times in the clip, not in the shot.

- `"coord_frame": "camera"` lets you use the yaw and pitch you read off a sheet at
  that time. Each keyframe is converted to a direction in the world, so between
  keyframes the camera glides steadily even while the real camera shakes and turns.
  A plan saved by the web editor says `"world"`: its angles are already in the
  gravity-levelled world frame. Do not mix sheet readings into a `"world"` plan;
  the two frames differ by however the camera was held at that instant.
- `"ease": "spline"` makes one continuous move through all keyframes. Without it
  the camera stops at every keyframe.
- `"curve": 1` with a field of view of 130 to 150 is the wide, action-camera view.
  It is the default to reach for, because of sharpness (next section).

Everything else a plan can say (transitions per keyframe, speed, cuts inside a shot,
small world, looks, corrections, fades, dive-case footage, objects) is in `references/plan-format.md`.
Read it before you use a key you have not used in this session.

### 4. Check before the long render

A direct render decodes both lens streams at full size whatever the output size,
so a small picture is not faster; a short one is. Check with short shots:

```bash
look360 render plans/CLIP_test.json -o review/CLIP_test --w 640 --h 360
ffmpeg -v error -i review/CLIP_test/01_lookout.mp4 -frames:v 1 review/CLIP_test/01.png
```

Make a test plan with half-second shots at the moments that matter (each keyframe,
anything doubtful), take a frame from each and look at it. Check that the subject is in frame, that
the horizon sits where you meant, and that nothing unwanted has come into a wide
frame: the person carrying the camera, a strap, a hand over a lens.

### 5. Render

```bash
look360 render plans/CLIP.json -o clips/CLIP                 # 4K, one clip per shot
look360 render plans/CLIP.json -o clips/CLIP --join clips/CLIP/film.mp4
```

Expect about 10 frames a second at 4K on the development machine, so a one-minute
shot takes about three minutes, plus up to a minute of preparation per shot. Run
one render at a time. `--aspect 9:16` (or `3:4`) renders upright; `--w` / `--h` set
a size. Each clip is reported with motion figures (`dx`, `dy`, `jerk`, `black`);
`black` above 0 means the picture ran out at an edge.

Then look at the result, across its whole length:

```bash
ffmpeg -v error -i clips/CLIP/01_lookout.mp4 -vf "fps=1/3,scale=640:-1" review/CLIP_check_%02d.png
```

Report what you saw, not what you intended.

### 6. Hand over

```bash
look360 edit plans/CLIP.json
```

This opens a page on `http://127.0.0.1:8124/` where the person aims by dragging,
edits keyframes on a timeline, and renders. You cannot see that page, so keep
checking with stills and test renders yourself. When they have saved, read the plan
again before you touch it: it is now in world coordinates, with their changes.
`references/editor.md` says what they can do there and how to leave things for
them, such as objects to follow.

## Choosing the view: width decides sharpness

The lens records about 15.5 pixels per degree. Whatever the output size, a view
only looks as sharp as the lens image is enlarged:

| view at 4K | enlargement in the centre | at the edges |
| --- | --- | --- |
| `curve` 1, fov 140 (wide) | 1.5x | 2.3x |
| `curve` 1, fov 130 | 1.7x | 2.4x |
| `curve` 0, fov 110 (flat) | 1.5x | 2.6x to 4.6x |
| `curve` 0, fov 90 (flat) | 2.2x | 3x to 4.3x |

Above about 1.7x the picture turns soft, and the camera's own compression shows as
coarse grain. So choose the width first and go narrow only where the subject needs
it. When someone calls a shot blurry or grainy, compare its width with this table
before reaching for a filter. `references/picture-quality.md` has the rest: what
keeps a wide shot calm, lens fog, grain, shake, looks.

Two habits follow from a wide view:

- **Move slowly, in one direction.** In a wide view a pan or tilt bends the horizon
  and changes the size of things near the edges, which reads as the picture being
  squeezed. Keep to a few degrees per second and do not wander back and forth.
- **Know where the carrier is.** A wide frame sees more of whoever holds or wears
  the camera. Find them on the sheets and keep the path clear of them, or narrow the
  view a little for that stretch.

## Rules for the footage

- **Show what the camera saw.** Nothing in a render is borrowed from another moment
  or drawn in unless the person asked for it. `--temporal-fill` (dive-case footage)
  does borrow; leave it off unless asked, and say so when it is on.
- **Keep the action whole.** If someone asked for a moment, do not cut seconds out
  of it to hide a flaw. Reduce the flaw as far as you can and say what remains.
- **Do not overwrite their work.** Plans the person edited and clips they rendered
  are theirs. Write test plans and test renders somewhere else (`review/`).

## Reporting

Say which plan and which clips you made and where they are, what you checked by
looking (which frames, which moments), and what is still not right. If a shot is
soft because the subject needed a narrow view, say that rather than leaving it to
be found.

## Reference files

- `references/plan-format.md`: every plan key, with ranges and examples. Read before
  writing anything beyond plain keyframes.
- `references/picture-quality.md`: diagnosing and fixing soft, grainy, shaky,
  squeezed or hazy pictures, and what each correction costs.
- `references/editor.md`: the web editor, for handing a plan to a person.
- `references/commands.md`: all commands and their options, the projections of
  `stitch` and `still`, and the stitched-master route.
