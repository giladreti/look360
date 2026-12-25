# The plan file

A plan is one JSON object. Keys at the top level apply to every shot; most can be
set again on a single shot, which then wins.

Contents: [Source](#source) · [Shots and keyframes](#shots-and-keyframes) ·
[Moves between keyframes](#moves-between-keyframes) · [Flattening](#flattening) ·
[Speed](#speed) · [Corrections](#corrections) · [Look](#look) ·
[Dive-case footage](#dive-case-footage) · [Objects](#objects) · [The plan of a photo](#the-plan-of-a-photo) · [A full example](#a-full-example)

## Source

| key | meaning |
| --- | --- |
| `insv` | full path of the camera file. With it the plan is rendered straight from the lenses in one GPU pass, which is the route to use. |
| `coord_frame` | `"camera"` (default): yaw and pitch are what a sheet or `view` showed at that time. `"world"`: gravity-levelled world angles, as the web editor saves them. |
| `aspect` | e.g. `"9:16"` or `"3:4"`; default 16:9 at 3840x2160. The editor's "Output size" writes it and its preview shows it. |
| `source`, `master` | paths of a stitched proxy and master. Only for the older stitched-master route (`references/commands.md`); leave them out of new plans. |

## Shots and keyframes

```json
{"name": "lookout", "start": 4.0, "end": 16.0,
 "keyframes": [[4.0, 120, -8, 140], [10.0, 150, -10, 140], [16.0, 170, -12, 140]]}
```

- `start`, `end`: seconds in the clip. `name` becomes part of the file name.
- `keyframes`: `[time, yaw, pitch, fov]`. Pitch is negative looking down, about -89
  to 89. Before the first and after the last keyframe the view holds still.
- Which way the camera turns: in a `camera` plan it takes the short way between two
  keyframes unless their yaws differ by 180 or more, and then turns as written. In a
  `world` plan the numbers are used as they stand, so 10 to 350 is a turn of 340
  degrees; write -10 for the short way.
- Without keyframes a shot can say `"yaw": [a, b]`, `"pitch": [p0, p1]`, `"fov": f`
  for a plain move from start to end; `[a, a]` holds.

## Moves between keyframes

- `"ease": "spline"` (plan or shot): one continuous move through all keyframes. No
  overshoot; the camera rests only at both ends and where the motion reverses. Use it
  for long tracking shots.
- `"ease": "smoothstep"` (the default): every pair of keyframes is its own move, and
  the camera comes to rest at each keyframe.
- `"transitions": ["spline", "linear", "hold", ...]` (shot): one entry per keyframe,
  the way from it to the next. Besides the two above: `linear`, `ease-in` (starts
  slowly), `ease-out` (arrives slowly), `hold` (stays, then cuts to the next
  keyframe). The last entry is unused. A run of `spline` entries is one continuous
  move through its keyframes.

## Flattening

`"curve"` (plan or shot) is the projection of the virtual camera:

- `0`: flat (rectilinear), like a normal lens. Straight lines stay straight; a wide
  view stretches towards its edges. Good up to a fov of about 100.
- `1`: wide (stereographic). Nothing is stretched, so the view can be very wide;
  straight lines away from the centre bend. Fov 130 to 150 is the action-camera
  range. A horizon above the centre arcs, so keep the pitch moderate, about -10 to
  -30, unless looking down is the point.
- values in between blend the two.

A fifth number in a keyframe, `[time, yaw, pitch, fov, curve]`, sets the projection
at that keyframe; it is blended to the next like the other numbers. That is how a
shot goes from flat (`0`, fov ~95) into wide (`1`, fov 140) into a **small world**
(`1`, fov ~285, pitch -89: looking straight down with nearly the whole sphere in the
frame, the ground a planet and the sky around it). Pitch +89 gives the tunnel, with
the sky in the middle. Not together with `"denoise"`.

A small world looks best with sky all round the planet. Where a wall or slope
blocks the sky on one side, tilt the view towards it (pitch -85 to -40, yaw towards
the obstacle) so that it becomes part of the planet; try a few tilts with
half-second test renders and look. The web editor does this by itself.

## Speed

- `"speed": 4` (plan or shot): the whole shot plays four times faster.
- `"speeds": [1, 4, 0.5]` (shot): per keyframe, the speed from it to the next. What
  lies before the first keyframe plays like the first interval, what lies after the
  last like the last.

0.5 to 20, in steps of 0.1. A fast stretch skips frames and a slow one repeats
them; nothing is blended or invented. The sound plays at the same speed with its
pitch kept. `"fade"` times count in seconds of the clip as it plays.

## Trimming: cuts inside a shot

- `"start"` / `"end"` trim a shot at its ends.
- `"cuts": [[12.5, 20], [31, 44.2]]` (shot): stretches of the clip, in seconds,
  that are left out of the shot. Any number of them. The shot is still **one
  clip**: the pieces that remain are rendered and joined, so a shot with two cuts
  is three pieces in one file.

A cut `[a, b]` leaves out the frames from the one at `a` up to, but not including,
the one at `b`: the frame at `b` is where the picture comes back. Cuts may overlap
or reach past the shot; they are sorted, merged and clipped to it, and a plan
whose cuts leave nothing of a shot is refused.

The keyframes stay what they are, times in the clip, so every piece shows exactly
what the same frames of the uncut shot show: the camera path runs on "under" a cut
and the view jumps by however far it moved meanwhile. Put a keyframe on either
side of a cut if the camera should stand still across it. The shot's `"fade"`
fades in the first piece and out the last; the sound is cut with the picture
(hard cuts, as between shots). `"speeds"` apply piece by piece.

Use cuts for one continuous piece of action with dull or spoiled stretches in it
(a hand over the lens, a wait). Use separate shots when the pieces want their own
names, looks or fades, or should be separate files. Direct renders only.

`look360 render` can trim for one run without touching the plan: `--cut 12.5-20`
(repeatable) leaves a stretch out of whatever shot it falls into, `--keep 5-12`
(repeatable) keeps only those stretches and drops shots nothing is kept of.

## Corrections

All on the plan or on a shot.

| key | what it does | when |
| --- | --- | --- |
| `"lens_guard": "auto"` | on an X4 or X4 Air V6 source, read the guard tags and check the overlap once for the clip. Force `"bare"`, `"standard"` (plastic), `"premium"` (glass) or `"mixed"` (material unknown). `"legacy"` keeps the previous calibration | new camera plans use Auto. Plans without the key keep Legacy. Override per shot or with `--lens-guard` for a single render or frame export. Use direct rendering. Dive cases have separate optics |
| `"rolling_shutter": true` | stabilises every sensor row with the camera rotation of its own moment | anything shot in motion: it removes the wobble that shake leaves in a stabilised picture |
| `"seam_steady": "static"` | holds the stitch seam still for the shot (a number is a smoothing time in seconds) | the seam lies inside a wide frame and something close, such as the carrier, sits on it |
| `"seam_blend": "frame"` | goes back to the older blend, worked out anew in every frame; the default (`"steady"`) evens the two lenses out by their difference at the seam alone, held steady over almost a second | a plan has to render as before 2026-12-24. The older blend leaves a faint line at the seam and drifting clouds on snow, sand or plain sky |
| `"defog": true` | measures a fogged or smeared patch on each lens over the shot and removes its grey veil (a number is the strength; `true` is 1.8) | haze that stays at the same place of the frame while the scene moves behind it |
| `"defog_span": [t0, t1]` | measures the fog over a longer stretch than the shot | short or static shots, where the lens never looked at anything dark |
| `"parallax": "dis"` | corrects both axes of parallax per frame using a 16° warp band and a separate 6° blend with lens masks | the default, without the key, for dual-stream X4 or X4 Air V6 video in air (other clips get the fine seam). Written out, a clip that cannot use it is an error. Legacy guard selection resolves as Auto. This mode replaces `seam_steady`, `seam_blend` and texture matching for this render. The editor's preview shows it. |
| `"parallax": true` | the fine seam instead of DIS: seam and one parallax per degree solved together | DIS bends something near the join, or `"seam_steady"` / `"seam_blend"` are wanted |
| `"parallax": false` | goes back to the older seam: seam and parallax one after the other instead of together | a plan has to render exactly as before 2026-12-24 |
| `"color_match": true` | brings the two lenses to one brightness and colour | a visible step in sky or water at the join. Not a cure for a wet or fogged lens |
| `"defringe": true` | takes violet out of the edges beside burnt-out areas (a number from 0 to 1 is the strength) | twigs or railings against a white sky |
| `"deflicker": true` | takes out the moving bands of lamps on 50 / 60 Hz mains; does nothing where there are none | indoor or night footage under lamps |
| `"denoise": "auto"` | clean-up in two passes, as strong as the shot's own noise asks for (`"denoise_strength"` scales it) | dark or noisy shots; try it before a number |
| `"denoise": 2` | clean-up of compression grain; `"denoise_strength": 1.3` to tune | narrow views that must stay narrow. It softens fine texture; try a wider view first |
| `"fade": [in, out]` | fade in and out, seconds | shots that will be joined |
| `"bits": 10` | HEVC with 10 bits per sample | skies and water under a strong look, or a film that will be graded further. Some older players cannot play it |

The seam, colour, fringe and flicker corrections and `"bits"` are for bare-lens
footage rendered from the camera file; a dive-case plan leaves the first four out and
refuses `"bits": 10`.

`look360 render` can switch most of them for one run: `--defog [STRENGTH]`,
`--denoise auto|N`, `--parallax`, `--color-match`, `--deflicker` (each also as
`--no-...`), `--defringe [STRENGTH]`, `--bits 10`, and `--look` / `--grade` below.

## Look

- `"look": "hdr" | "bw" | "original"`: a named colour filter. `original` is the
  picture as the camera recorded it. `look360 looks` prints what each one sets.
- `"grade": {...}`: single controls by hand: `brightness` (-1 to 1), `contrast`
  (-1 to 1), `saturation`, `warmth`, `tint`, `shadows` (+ opens dark areas),
  `highlights` (- pulls sky and cloud down), `clarity`, `sharpen`, `vibrance` (-1 to
  1: colour for what has little of it, skin held back), `blackpoint` (-1 to 1: +
  deepens the darkest tones, - lifts them), and the hard levels `black`, `white`,
  `gamma`.
- `look360 enhance PLAN.json` sets these controls for every shot from what it looks
  like (`--strength 0.5` for half of it, `-n` to only print them, `-o` for another
  file). They are ordinary values afterwards: look at a frame and change them.

They are read in this order: plan `look`, plan `grade`, shot `look`, shot `grade`,
then the command line. A `look` starts from that filter and drops everything set
before it; a `grade` changes single values on top. So `"look": "hdr", "grade":
{"brightness": 0.1}` is HDR made a little brighter, and a shot with
`"look": "original"` ignores a plan-level grade.

With a wide view keep `sharpen` at about 0.2 or below: the camera has sharpened
already, and more only brings out its compression patterns.

## Dive-case footage

Footage shot in the Invisible Dive Case needs to be told where the camera was under
water, because the lenses see differently there:

```json
{"dive_case": true, "water": [[12.0, 95.5], [130.0, 180.0]]}
```

`water` lists the time spans spent under water; a shot can say `"medium": "water"`
instead. Under water the two lenses do not overlap: a band around the seam was seen
by neither and is filled in from the tone and texture of the same frame. A subject
crossing it fades out and reappears. Leave `air_fov`, `water_fov` and `water_cubic`
out; the defaults are calibrated.

## Objects

```json
"objects": [{"name": "Sea stacks", "note": "suggested by an agent",
             "points": [[352.5, 153.5, -20.1], [356.0, 158.2, -19.4]]}]
```

Named directions over time, for the web editor: the person can aim at one or let
the camera follow it. The renderer ignores them. The points are `[time, yaw, pitch]`
in **world** coordinates whatever the plan's `coord_frame`, so a sheet reading will
not do. `references/editor.md` says how to find them.

## The plan of a photo

```json
{"photo": "/path/to/IMG_20181006_155924_00_003.insp", "aspect": "3:4",
 "views": [{"name": "Group", "yaw": 180, "pitch": -8, "fov": 105, "curve": 0,
            "roll": 0, "look": "hdr", "grade": {"shadows": 0.4}}]}
```

A photo (`.insp`) has views instead of shots: each is one picture. `yaw` / `pitch`
are world angles in the photo's own level frame (yaw 0 is where the front lens
points, laid flat), `fov` and `curve` as for a shot, `roll` turns the picture about
its centre, `look` / `grade` as for a shot (no `sharpen`). The pictures are drawn
by the editor's photo page (`look360 edit PHOTO.insp`): `look360 render` and `frame`
refuse this plan. To place a view without the page, read directions off the
stitched photo the editor keeps in `processed/proxies/photos/NAME.jpg` (an equirect
in camera coordinates) or write a guess and let the person adjust it.

## A full example

```json
{
  "insv": "/media/card/DCIM/Camera01/VID_20240101_120000_00_001.insv",
  "coord_frame": "camera",
  "ease": "spline",
  "curve": 1,
  "rolling_shutter": true,
  "look": "hdr",
  "shots": [
    {
      "name": "approach",
      "start": 12.0, "end": 40.0,
      "keyframes": [[12.0, 20, -8, 140], [26.0, 40, -12, 140], [40.0, 55, -14, 140]],
      "speeds": [4, 1],
      "fade": [0.5, 0]
    },
    {
      "name": "from_above",
      "start": 40.0, "end": 52.0,
      "keyframes": [[40.0, 55, -14, 140], [46.0, 60, -50, 200], [52.0, 60, -89, 285]],
      "transitions": ["ease-in", "spline"],
      "seam_steady": "static",
      "fade": [0, 0.8]
    }
  ]
}
```

A photo plan can set `lens_guard` at the top level. Reopen the plan after editing it to refresh the stitched sphere.
