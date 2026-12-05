# look360

Stitch Insta360 dual-fisheye footage into real equirectangular 360 video, look
at it, and reframe it with a virtual camera — built so an agent can *see* the
footage and then decide the angles.

Zero Python dependencies. ffmpeg/ffprobe do all the pixel work.

```bash
look360 probe /path/to/sdcard          # what is in there?
look360 stitch video.insv --quality proxy          # fast preview master
look360 stitch video.insv                          # 5760x2880 master
look360 sheet processed/proxies/video.mp4 -o review/video
look360 plan processed/proxies/video.mp4 -o plan.json \
        --master processed/masters/video.mp4
look360 render plan.json -o clips/
```

## Inputs it understands

| file | layout | how it is handled |
| --- | --- | --- |
| `.insv` | two square lens streams in one file (front = stream 0) | each lens projected at its own FOV, overlap cross-faded |
| `.lrv` | one 2:1 frame, two circles packed side by side | used directly |
| `.insp` | 2:1 dual-fisheye still | project to a flat view |
| `.mp4` / `.mov` | equirect export or flat | scale (equirect) or reject |

## Why stitching looks like this

Each X4 lens covers about 200°, so the lenses overlap by roughly 20° and the
sphere has no gap.

The tempting one-liner is `v360=dfisheye:equirect` on the two circles side by
side. It does not work for these cameras: `dfisheye` assumes each circle holds
exactly one hemisphere, so it squeezes a 200° lens into 180°. Both halves come
out radially compressed and the seams land on content that cannot match — hard
vertical cuts and a subtly pinched panorama. Measured against real footage, the
two lenses agree best at `ih_fov=200` and get *worse* toward the 180 that
`dfisheye` implies, which is how the bug was pinned down.

So each lens is projected on its own at its true field of view and the overlap
is cross-faded. The blend weight is the angular distance to each lens axis
(`cos(d) = sin(pitch)·cos(yaw)`), not a vertical line: a plain yaw ramp is
correct at the horizon and wrong everywhere else, asking a lens for pixels far
outside its cone near the zenith and dragging in the blue-fringed outer ring of
each lens. The weight field is smooth, so it is evaluated on a 720×360 grid and
upscaled — a fraction of the cost of the projections themselves.

One ffmpeg trap worth knowing: feeding a `color` source into `maskedmerge`'s
third input stalls the filtergraph after the first frame (5 minutes of wall
clock, 5 seconds of CPU). The mask is derived from a video frame instead, which
stays locked to the footage.

`.insv` streams are square and must be stacked rear-first, because `v360`
expects the left circle at yaw 180. `--swap` flips that if a body packs them
the other way round.

If a clip looks radially stretched, the lens FOV is off: `--fov 206` (or 194)
usually fixes it. 200° is the X4 default.

## Flattening

The stitched sphere is only one way to look at the footage. `-p` picks the
output projection, and the same stitch feeds all of them:

```bash
look360 projections                      # what is available
look360 stitch clip.insv -p littleplanet # square little planet
look360 stitch clip.insv -p dewarp --size 1920x1080   # rectilinear, no wrap
look360 still clip.insv -o look.png -p cylindrical    # one frame to check
```

`equirect` (panorama), `littleplanet`/`smallworld`, `dewarp`/`rectilinear`,
`cylindrical`, `mercator`, `pannini`, `fisheye`, `hammer`, `sinusoidal`,
`cubemap`, `eac`. `--proj-fov` / `--proj-pitch` override the per-projection
defaults, and `--size` is the *delivered* frame: the sphere behind it is always
stitched at 2:1.

## The agent loop

1. **Stitch a proxy** — 2560x1280, seconds instead of minutes.
2. **Look** — `look360 sheet` writes labeled PNG grids *and* an `index.json`
   that maps every row to a time and every column to a yaw. The labels are
   rendered into the images, so what you see is what you get.
3. **Propose** — `look360 plan` scores each yaw per time window by temporal
   motion and writes an editable `plan.json`.
4. **Decide** — edit that JSON. A shot is
   `{start, end, yaw, pitch, fov, name}`; `yaw: [12, 48]` pans, `[12, 12]`
   holds. Nothing else is needed to express a camera move.
5. **Render** — `look360 render plan.json` cuts the clips from the master
   (the plan remembers which master to use).  A plan that names its `"insv"` is
   rendered straight from the camera file in one GPU pass whenever no master has been
   stitched (and always for dive-case footage); `--from-master` reframes the stitched
   master instead.  `"ease": "spline"` turns a keyframe list into one continuous move.
   `"curve": 1` makes the virtual camera stereographic instead of rectilinear, so a wide
   view (fov 130-150) is not stretched towards its edges: the lens image is enlarged
   about 1.5x instead of 2-4x, which is what makes a reframed shot look crisp.
   `"rolling_shutter": true` stabilises every sensor row with the camera rotation of its
   own exposure moment (removes the wobble that shake leaves in the picture).
   `"seam_steady": "static"` freezes the stitch seam's geometry for shots where the seam
   is inside a wide frame and the carrier's body sits on it (otherwise it twitches).
   `"defog": true` (or `look360 render --defog`) measures a fogged or smeared patch on
   each lens over the shot and takes its grey veil off before the lenses are stitched.
   `"denoise": 2` (or `look360 render --denoise 2`) cleans up what the camera's own
   encoder left in dark, fast-moving foliage and water -- ripple, blocks and mush that
   read as coarse grain once the lens image is magnified to 4K -- at the lens' native
   scale before the picture is enlarged; `"fade": [in, out]` fades a shot in and out.
   Nothing is taken from other moments: neighbouring frames only contribute
   where they agree with the current one.  The clean-up softens fine texture, so it is
   for shots that have to stay narrow; a grainy shot is better fixed by a wider view.
   **The look**: `"look": "hdr"`, `"bw"` or `"original"` (the picture as the camera
   recorded it) picks a colour filter, and `"grade": {"brightness": 0.2, "contrast": 0.3,
   "saturation": 1.2, "warmth": 2, "tint": 0, "shadows": 0.4, "highlights": -0.4,
   "clarity": 0.2, "sharpen": 0.2, ...}` changes single controls by hand on top of it --
   on the plan or per shot, or for one render with
   `look360 render plan.json --look hdr --grade brightness=0.2,contrast=0.3`.
   `look360 looks` lists the filters and every control with its range.

A fifth number in a keyframe, `[t, yaw, pitch, fov, curve]`, changes the flattening
along the way -- flat into wide, or into a "small world" (`curve` 1, fov ~285, pitch -89).
The editor's "Small world" button looks down, shows the ground as a planet with the filmed
sky around it, and tilts the view towards whatever blocks the sky.

`"transitions": ["spline", "linear", "hold", ...]` on a shot says how the camera gets from
each keyframe to the next (`spline`, `smoothstep`, `linear`, `ease-in`, `ease-out`, `hold`),
and `"speeds": [1, 4, 0.5, ...]` how fast each of those stretches plays (0.5 to 20;
`"speed": 4` for a whole shot): a fast stretch skips frames, a slow one repeats them, and
the sound plays at the same speed.  `"objects": [{"name": ..., "points": [[t, yaw, pitch],
...]}]` on the plan are things to aim at and follow in the editor.

`look360 edit plans/CLIP.json` opens the plan in a web editor (localhost): drag the
picture to aim the camera -- also while the video plays, which records the view as you
steer -- edit the keyframes on a timeline (each with a thumbnail, the way to the next
one and the speed of that stretch), choose the flattening per keyframe (flat, wide, small
world), mark objects in the picture and let the camera follow them, pick a colour filter
and move its sliders with a live preview, switch the corrections (fog removal, rolling
shutter, seam, clean-up, fades) per shot, save the plan and render it from the page (the render controls and a progress bar
stay visible below the tabs).  Whenever the
video stands still the preview shows that frame at the camera's full resolution,
stitched from the camera file in about two seconds with the shot's fog removal and
seam setting; `--sharp-preview` (or the "preview" menu of the page) also stitches a
3840x1920 copy of the clip for sharper playback.

The plan file is the hand-off between looking and rendering, which is what
makes the decision step cheap to repeat.

## Library use

```python
from look360.media import inspect
from look360.stitch import stitch_one, flat_graph
from look360.shots import Shot, reframe
from look360.render import view_png

info = inspect("clip.insv")
stitch_one(info.path, "clip.mp4", quality="proxy")

reframe(inspect("clip.mp4"),
        Shot(start=2, end=8, yaw0=10, yaw1=55, fov=80),
        "clip_shot.mp4")

view_png(info, "look.png", t="4", yaw=120, fov=100)   # straight from raw
```

`flat_graph()` / `equirect_graph()` return ffmpeg filter chains when you want
to build your own pipeline.

## Commands

| command | purpose |
| --- | --- |
| `probe PATH` | list files, detect packing, total duration |
| `stitch PATH` | `.insv`/`.lrv` → equirect mp4 (`--quality proxy\|master`) |
| `sheet FILE` | contact sheet + `index.json` |
| `view FILE` | one flat still at yaw/pitch/fov |
| `still FILE` | one equirect frame, optional crop |
| `plan FILE` | motion-scored shot proposal → JSON |
| `render PLAN` | render every shot in a plan |
| `reframe FILE --shot …` | one-off clips without a plan |
| `viewer FILE` | self-contained HTML 360 player (`--serve` to open) |

`stitch` uses VAAPI when the GPU supports HEVC, otherwise x265 (master) or
x264 (proxy).

## Known limits

- The mp4 has no spherical XMP metadata, so a plain video player shows it as a
  flat 2:1 frame; use `look360 viewer` (WebGL) or YouTube/Facebook, which
  accept the upload as equirect.
- Lens FOV, not lens distortion calibration: a body whose optics deviate from
  the 200° equidistant model will show slight radial stretch at the poles.
- The two sensors do not share exposure or white balance. Where both lenses
  see the same thing (around the zenith, and in the 20° overlap) the blend
  averages them, so a hazy lens shows up as a paler patch of sky rather than a
  hard line. Matching the lenses per clip would fix that; it is not done here.
- Lens FOV is a single number, not a calibration. If a seam looks stretched,
  `--fov 194` or `--fov 206` usually reads better than the 200 default.
- `plan` scores motion, not interest. It is a starting point for looking, not
  a substitute for it.
