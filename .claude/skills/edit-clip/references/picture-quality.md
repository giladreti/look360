# Picture quality: what goes wrong and what to do

Work out which problem you have before changing anything. Look at a frame at full
size, in the darkest and fastest part of the picture, not at a bright still area,
which always looks fine.

| complaint | usual cause | first thing to do |
| --- | --- | --- |
| soft, blurry, "low resolution" | the view is narrow, so the lens image is enlarged too far | widen the view (`curve` 1, fov 130 to 150) |
| coarse grain, hatching in foliage or water | the camera's own compression, enlarged | widen the view; `denoise` only if it must stay narrow |
| the picture wobbles or "breathes" with every shake | rolling shutter | `"rolling_shutter": true` |
| an edge is squeezed and released | the camera path itself, seen through a wide projection | slow the path down, one direction only |
| scenery twitches next to the carrier | the seam chasing something close | `"seam_steady": "static"` |
| faint pink, green or grey clouds on snow | the older seam blend, or the camera's own colour steps, made stronger by saturation and contrast | no `"seam_blend": "frame"` in the plan, and in the grade `"vibrance": -0.6` with a little more `"saturation"` |
| smoke or haze that stays put in the frame | fog or a smear on a lens | `"defog": true` |
| something close is cut or doubled at the join of the lenses | the parallax there | make sure the plan does not say `"parallax": false` (it is on by default) |
| a step in brightness or colour in sky or water | the lenses were exposed differently | `"color_match": true` |
| violet edges on twigs against a white sky | fringing of the lens | `"defringe": true` |
| bands of light and dark that run through the picture | lamps on the mains | `"deflicker": true` |
| steps in a sky after a strong look | 8 bits per sample | `"bits": 10` |
| horizon tilted | very rare; long clips are corrected by themselves | check the pitch and the keyframes first |
| flat, dull colours | no look set | `look360 enhance`, `"look": "hdr"` or a `grade` |

## Width and sharpness

The lens records about 15.5 pixels per degree, and no setting recovers detail it
did not record. What a render adds is enlargement:

- flat (`curve` 0), fov 90, 4K: 2.2x in the centre, 3x to 4.3x at the left and
  right edges. Soft, and the compression patterns become coarse grain.
- flat, fov 110: 1.5x in the centre but 2.6x to 4.6x at the edges.
- wide (`curve` 1), fov 140: 1.5x in the centre, 2.3x at the far edge. As crisp as
  the camera maker's own wide export.
- wide, fov 130: 1.7x and 2.4x.

Aim for 1.7x or less in the centre. Rendering at a smaller size does not change
this; it only hides it.

## Keeping a wide shot calm

The gyro stabilisation is not what makes a wide shot look unsteady: far scenery
moves less than half a pixel per frame. What does, in order of size:

1. **The virtual camera's own moves.** In a wide view things at the edge are drawn
   1.5 times larger than in the centre, and a horizon above the centre is an arc
   that bends with the pitch. A pan of 5 degrees a second shrinks what enters at
   the edge by about 9% a second; a tilt re-bends the horizon; turning one way and
   back looks like the edge being squeezed and released. Keep yaw to 3 or 4 degrees
   a second and pitch to about 1.5, in one direction, with no reversals. A lower
   `curve` makes it worse; only a narrower view or a calmer path helps.
2. **The seam following the scene.** Next to something close that stays on the
   seam, such as the rider's legs, the stitch flips between matching that and the
   background, and scenery beside it is squeezed several times a second.
   `"seam_steady": "static"` holds it still. Leave it off for handheld footage with
   people walking through the seam, which needs the fast response.
3. **Rolling shutter.** Each sensor row is read a little later than the one before,
   so a shake shears the picture around its centre. `"rolling_shutter": true`
   corrects it. It is calibrated on one camera and one recording mode, so look at
   the result.

## The carrier in a wide frame

A wide frame sees more of whoever carries the camera. Before fixing a path, look at
what is around it: half-second test shots with `"curve": 1, "fov": 230` every few
seconds show the whole usable hemisphere around a direction, with the body, the
straps and any hand over a lens. The clear window can be narrower than the frame;
then narrow the view a little for that stretch (140 to 132, say), not everywhere.

## Lens fog

Condensation or a smear on a lens scatters the bright sky over whatever that part
of the lens looks at: a grey veil at a fixed place on the lens, which reads as
smoke hanging in front of dark trees while they move past. A single frame cannot
tell it from real mist; the giveaway is that it does not move with the scene.

`"defog": true` measures the veil per lens over the shot and subtracts it before
stitching. Limits worth knowing:

- It removes the stray light, not the blur the fog causes.
- It needs every part of the lens to have looked at something dark at some point.
  A short or static shot measures badly; give it a longer stretch with
  `"defog_span": [t0, t1]`.
- Fog that grows or dries off within the span is under- or over-corrected: split
  the shot.
- Sky, cloud and white cloth are left exactly as shot.
- Not for dive-case footage.

## Grain and `denoise`

Most "grain" in this footage is not sensor noise. It is the
camera's encoder giving up on dark foliage, water and rock that move fast, and it
is in the lens frames themselves. Enlarged 2.5 times it reads as coarse grain.

`"denoise": 2` removes it, and softens real fine texture with it, because the two
look alike. It also renders about five times slower. Use it for shots that have to
stay narrow, and leave it off for wide ones.

A blue sky can have real grain, though, most of it towards the edge of a lens, and a
strong grade makes it plainer. For that and for dark shots use `"denoise": "auto"`:
it measures the noise of every small patch, works only as hard as that patch needs,
and leaves clean places and real texture practically as they are. `"denoise": "iso"`
is the simple version: one strength for the whole frame, from the ISO the camera
wrote down. It leaves the fewest dots and takes a little faint texture (dry grass,
ripples) with them. For the hatching of an enlarged narrow view the number is still
the stronger tool.

## Looks

- `hdr` opens dark areas and pulls bright ones down while keeping the contrast
  inside each, which is what reads as HDR. It also lifts what the encoder left in
  the shadows, so do not combine it with a narrow, enlarged view.
- `bw` is black-and-white with more contrast and clarity.
- `original` is the picture as recorded, and switches a plan-level grade off for
  that shot.
- `brightness`, `shadows` and `highlights` take the colour with them; `gamma` and
  `contrast` do not.

A look costs no render time.
