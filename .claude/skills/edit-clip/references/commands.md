# Commands

| command | purpose |
| --- | --- |
| `probe PATH` | list clips, their layout and length |
| `sheet FILE -o OUT` | contact sheets: `--rows`, `--pages`, `--every SECONDS`, `--yaws`, `--pitch`, `--tfov` (tile field of view) |
| `view FILE -o PNG` | one flat still: `--t`, `--yaw`, `--pitch`, `--fov`, `--aspect`. Camera coordinates, flat projection only |
| `still FILE -o PNG` | one frame of the whole sphere: `--t`, `-p PROJECTION` |
| `render PLAN.json -o OUT` | render every shot of a plan |
| `frame PLAN.json --t T -o PIC.jpg` | one frame of a plan as a picture, exactly as a render shows it |
| `edit PLAN.json` or `edit CLIP.insv` | the web editor (`references/editor.md`) |
| `metadata get FILE` | what a camera file says about itself: date, name, camera, firmware, serial |
| `metadata set date VALUE FILE...` | correct the date of files recorded with a wrong clock (inside the files; no renaming) |
| `looks` | the colour filters and grade controls with their ranges |
| `plan PROXY.mp4 -o PLAN.json` | propose shots by motion |
| `stitch PATH` | a whole clip to 360 video |
| `reframe FILE --shot ...` | one-off clips from a stitched video |
| `projections` | the projections of `stitch` and `still` |
| `viewer FILE` | an HTML 360 player next to a stitched video (`--serve`) |

## `render`

```
look360 render PLAN.json -o OUT [--w W --h H | --aspect 9:16] [--join FILM.mp4]
        [--cut FROM-TO ...] [--keep FROM-TO ...]
        [--look NAME] [--grade name=value,...] [--defog [STRENGTH]] [--denoise auto|N]
        [--dis | --parallax | --no-parallax] [--color-match] [--defringe [STRENGTH]] [--deflicker]
        [--bits 10] [--enhance [STRENGTH]]
        [--no-audio] [-q]
```

- A shot with `"cuts"` renders as one clip: each remaining piece is rendered
  (`part 2/3: ...` in the output) and the pieces are joined without encoding the
  picture again.
- `--cut 12.5-20` (seconds or `m:ss`, repeatable) leaves that stretch of the clip
  out of whatever shot it falls into, for this run, on top of the plan's own
  `"cuts"`. `--keep 5-12` (repeatable) keeps only those stretches; a shot nothing
  is kept of is left out and named in the output.

- `--look` replaces the look of every shot for this run; `--grade` changes single
  controls on top of whatever look is in force.
- `--defog`, `--defog 1.4`, `--defog 0` switch fog removal on or off whatever the
  plan says; measuring the map reads the shot's span once (25 to 45 s for a
  one- or two-minute shot) and shows how far it is: percentage, key frames read,
  time left.
- `--denoise 2` switches the clean-up on (about 2 frames a second at 4K), `--denoise
  0` off.
- `--denoise auto` measures the shot's noise and cleans as strongly as it asks for.
- `--dis`, `--parallax` and `--no-parallax` choose the stitch for this run: DIS (the
  default for X4 and X4 Air clips in air), the fine seam, the basic seam.
- `--color-match`, `--deflicker` (or `--no-...`), `--defringe` and
  `--bits 10` switch what the plan keys of those names do, for this run.
- `--enhance` sets every shot's picture controls from what it looks like, for this run
  only; `look360 enhance PLAN.json [--strength S] [-n] [-o OUT]` writes them into the
  plan, which is kept as it was as `NAME.before_enhance.json`.
- `--join FILM.mp4` joins the rendered shots afterwards. The picture is copied, not
  encoded again; the sound is cut to each shot and faded like its `"fade"`.
- `--temporal-fill` (dive-case footage) fills the unseen band with objects from
  neighbouring frames. It shows footage from other moments: off unless asked for.

## `frame`

```
look360 frame PLAN.json --t 12.3 [--shot N] [-o PIC.jpg|PIC.png]
        [--w W --h H | --aspect 9:16] [--look NAME] [--grade name=value,...]
```

One frame as a picture: the view the shot's keyframes give at that time, with the
shot's look and corrections, without its fades. It takes about ten seconds, and is
also the quickest way to check a framing or a look at full quality: a picture is
one frame of the film, not an approximation of it.

## `metadata`

```bash
look360 metadata get FILE                      # everything, with every place a date is stored
look360 metadata get date FILE...              # one field: date | name | camera | firmware | serial
look360 metadata set date 2026 -n FILE...      # list what would change (nothing is written)
look360 metadata set date 2026 FILE...         # same day, month and time, in 2026
look360 metadata set date "2026-10-06 22:31:38" FILE     # or a day (2026-10-06), or a shift (+3h, -1d12h)
```

`get` only reads. `set date` is for a camera whose clock was wrong: it changes when
a file says it was recorded -- the camera's metadata record, the MP4 header, photo
EXIF and the file's time -- **inside the camera file**, in place and at the same
length. It works on files, never on a folder, and **never renames**: a file keeps
its name, so plans and caches keep working, and the editor's folder page shows it
under the day its metadata says. For a whole card give `DCIM/Camera01/*`, `MISC/*`
and `DCIM/fileinfo_list.list`: the card's index follows the files it is given with.
Checksums before and after show that nothing else changed (they read every file
twice: about 4 minutes per 50 GB each; `--no-verify` skips them). To take a change
back, set the old date again (the old year, or the opposite shift): the same bytes
come back.

**Only with the person's word**: this is the one command that writes into camera
files. Run it with `-n` first and show them the list.

## Motion proposals

`plan` scores every direction and time window by motion, and needs a stitched
proxy to do it:

```bash
look360 stitch CLIP.insv --quality proxy -o processed/proxies
look360 plan processed/proxies/CLIP.mp4 -o plans/CLIP_proposal.json --clip 5
```

The result is a plan in camera coordinates with one shot per window. It marks
where things move, which is often not the subject. Add `"insv"` to it and drop
`"source"` / `"master"` before rendering, or use it only as a list of moments.

## The stitched-master route

Older plans name a `"source"` and `"master"`: stitched 360 videos that shots are
cut from (`stitch CLIP.insv --quality master`). A plan with `"insv"` is rendered
straight from the camera file instead whenever no master has been stitched, with
one resampling instead of two; `--from-master` forces the old route. `curve`,
looks, speed and the corrections need the direct route.

## Projections of `stitch` and `still`

`-p NAME` picks how the whole sphere is laid out; `--proj-fov` and `--proj-pitch`
adjust it.

| `-p` | aliases | shape | what it is |
| --- | --- | --- | --- |
| `equirect` | `panorama` | 2:1 | the full sphere |
| `littleplanet` | `smallworld`, `tinyplanet` | 1:1 | stereographic little planet, looking down |
| `dewarp` | `rectilinear`, `gnomonic`, `perspective` | 16:9 | a flat view, fov 100 |
| `pannini` | | 2:1 | wide architectural view, fov 120 |
| `cylindrical` | | 2:1 | panoramic cylinder |
| `mercator` | | 2:1 | Mercator map |
| `fisheye` | | 1:1 | one 200-degree circle |
| `hammer` | | 2:1 | equal-area globe |
| `sinusoidal` | | 2:1 | equal-area |
| `cubemap` | | 3:2 | 3x2 cube faces |
| `eac` | | 4:3 | equi-angular cubemap |

```bash
look360 still CLIP.insv --t 3 -p smallworld -o smallworld.png
look360 stitch CLIP.insv -p dewarp --proj-fov 95 --size 1920x1080 -o flat.mp4
```

For dive-case footage `stitch` takes `--dive-case on --water START-END`.
