"""Lens-fog removal for direct renders: a condensation / smear patch on a lens, measured and
subtracted per lens before the two lenses are stitched.

What it is (measured on a zipline clip): the fogged part of the front element scatters the bright
sky over whatever that part of the lens looks at -- a grey veil that sits at a **fixed place on
the lens** while the scene moves behind it (the "smoke" over dark trees).  It lifts the blacks
there (dark floor at 12-20% of the surrounding light instead of ~0) and washes out colour.  It is
additive light, so it can be taken off again; what the fog blurred stays blurred.

How it is removed:

1. **Map** (``estimate_fog_tables``, CPU, key frames only): for every lens cell, the lowest ratio
   over the shot's time span of *dark floor / wide blur of the light reaching the lens*.  Wherever
   that part of the lens saw something truly dark at least once, this is the share ``a`` of the
   surrounding light the fog adds there; a clean lens gives ~0.
2. **Veil** per frame (GPU, at 1/8 lens scale): ``V = strength * a * wide_blur(light)``, never
   more than ``FOG_OMEGA`` x the frame's own local dark floor less ``FOG_BLACK`` (so fogged
   shadows end up as dark as clean ones and nothing is pushed below black, whatever the map
   says) and faded out in bright regions (sky, cloud, white cloth are left as shot: the map
   cannot be measured there and nobody sees a veil on white).
3. **Apply** at full lens resolution in linear light: the local mean is corrected in full,
   ``J = (M - V) / (1 - V)``; the fine texture around it and the colour gain are capped
   (``FOG_DETAIL_MAX``, ``FOG_CHROMA_MAX``), because under heavy fog what is left of them is
   mostly the camera encoder's noise.  The map runs out to the edge of the clean
   image circle, so both lenses are cleaned inside their overlap as well and the GPU seam blend
   (which works on these cleaned frames) has nothing left to smear across the seam.

Nothing here invents picture content: every output pixel is the camera's own pixel with a
measured amount of stray light subtracted.
"""
from __future__ import annotations

import functools
import math
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from .util import LookError, even

FOG_GRID = 120              # fog-map cells per lens side
FOG_ANALYSIS = 720          # lens size the map is measured at (4x4 px means of a 2880 px lens)
FOG_SIGMA = 100.0 / 720.0   # sigma of the wide blur of the light, as a fraction of the lens width
FOG_PERCENTILE = 0.03       # "lowest" = this percentile over time (a strap or hand can cover a cell briefly)
FOG_VALID_MAX = 0.25        # a floor above this was never dark there (sky, white cloth): not measured
FOG_AMAX = 0.60             # largest share of the surrounding light ever subtracted
FOG_OMEGA = 0.92            # ...and never more than this much of the frame's own local dark floor,
FOG_BLACK = 0.0025          # less what real black looks like to the camera (linear; ~17/255 coded)
FOG_DETAIL_MAX = 1.25       # taking the veil off may raise the contrast of fine texture at most this much
FOG_CHROMA_MAX = 1.8        # ... and the colour by this much (what is left under heavy fog is mostly noise)
FOG_STRENGTH = 1.8          # default strength: the percentile floor underestimates the veil about this much
FOG_RIM0, FOG_RIM1 = 0.955, 0.985  # map fades out between these radii (fractions of the half width):
                                   # the clean image circle ends at ~0.97, so the lens overlap is cleaned too
FOG_MIN_SPAN = 40.0         # seconds of footage the map is measured over at least
FOG_MIN_FRAMES = 12


def _smoothstep(e0: float, e1: float, x: float) -> float:
    t = min(1.0, max(0.0, (x - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _clean_table(floor: list[float], strength: float) -> list[float] | None:
    """Raw per-cell floor ratios -> the table the kernels use (row-major, ``FOG_GRID`` squared)."""
    g = FOG_GRID
    half = g / 2.0
    rad = [math.hypot(x + 0.5 - half, y + 0.5 - half) / half for y in range(g) for x in range(g)]
    valid = [floor[i] < FOG_VALID_MAX and rad[i] < FOG_RIM0 for i in range(g * g)]
    if sum(valid) < 0.05 * g * g:
        return None
    # cells that never saw anything dark take the nearest measured value (multi-source flood fill)
    tab = [floor[i] if valid[i] else -1.0 for i in range(g * g)]
    frontier = [i for i in range(g * g) if valid[i]]
    while frontier:
        nxt = []
        for i in frontier:
            x, y = i % g, i // g
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < g and 0 <= ny < g:
                    j = ny * g + nx
                    if tab[j] < 0.0:
                        tab[j] = tab[i]
                        nxt.append(j)
        frontier = nxt
    # fog on an out-of-focus front element is smooth: binomial low-pass (sigma ~1.4 cells)
    for _ in range(4):
        tmp = [0.0] * (g * g)
        for y in range(g):
            row = y * g
            for x in range(g):
                tmp[row + x] = 0.25 * (tab[row + max(x - 1, 0)] + 2.0 * tab[row + x] + tab[row + min(x + 1, g - 1)])
        for y in range(g):
            up, dn = max(y - 1, 0) * g, min(y + 1, g - 1) * g
            for x in range(g):
                tab[y * g + x] = 0.25 * (tmp[up + x] + 2.0 * tmp[y * g + x] + tmp[dn + x])
    out = [min(FOG_AMAX, max(0.0, tab[i] * strength)) * (1.0 - _smoothstep(FOG_RIM0, FOG_RIM1, rad[i]))
           for i in range(g * g)]
    return out if max(out) >= 0.02 else None


def estimate_fog_tables(
    src: Path,
    n_streams: int,
    t0: float,
    t1: float,
    *,
    duration: float | None = None,
    strength: float = FOG_STRENGTH,
    progress=None,
) -> list[list[float] | None]:
    """Fog map of each lens stream of ``src`` (one table per video stream, ``None`` where a lens
    is clean or could not be measured), from the key frames between ``t0`` and ``t1`` -- widened
    to at least ``FOG_MIN_SPAN`` seconds, because the map needs every part of the lens to have
    looked at something dark at some point.  The measurement itself does not depend on
    ``strength`` and is kept per span, so trying another strength costs nothing.

    Measuring reads every key frame of the span (25-45 s for a ride of one or two minutes):
    ``progress(done, total)`` is called with the key frames read so far and those expected.  It is
    not called for a span that was measured before."""
    floors = _fog_floors(Path(src), n_streams, float(t0), float(t1), duration, progress)
    if floors is None:
        return [None] * n_streams
    return [_fog_table(floor, float(strength)) for floor in floors]


@functools.lru_cache(maxsize=64)
def _fog_table(floor: tuple[float, ...], strength: float) -> list[float] | None:
    return _clean_table(list(floor), strength)


_FLOORS: dict[tuple, tuple[tuple[float, ...], ...] | None] = {}     # measurements by file and span: shots that share a span share one
_FLOORS_LOCK = threading.Lock()                                     # one measurement at a time; whoever waits for the same span finds it done


def _fog_floors(src: Path, n_streams: int, t0: float, t1: float, duration: float | None,
                progress=None) -> tuple[tuple[float, ...], ...] | None:
    """Per lens stream and map cell, the low percentile over the span of darkest colour channel /
    surrounding light (``None`` when the span holds too few key frames).  Kept for the last eight spans."""
    key = (str(src), n_streams, t0, t1, duration)
    with _FLOORS_LOCK:
        if key not in _FLOORS:
            while len(_FLOORS) >= 8:
                _FLOORS.pop(next(iter(_FLOORS)))
            _FLOORS[key] = _measure_floors(src, n_streams, t0, t1, duration, progress)
        return _FLOORS[key]


def _measure_floors(src: Path, n_streams: int, t0: float, t1: float, duration: float | None,
                    progress=None) -> tuple[tuple[float, ...], ...] | None:
    span = t1 - t0
    if span < FOG_MIN_SPAN:
        t0 -= 0.5 * (FOG_MIN_SPAN - span)
        t1 += 0.5 * (FOG_MIN_SPAN - span)
    t0 = max(0.0, t0 - 2.0)
    t1 = t1 + 2.0 if duration is None else min(duration, t1 + 2.0)
    g, a = FOG_GRID, FOG_ANALYSIS
    erode = ",".join(["erosion"] * max(1, round(a / g / 2)))        # min over ~one cell
    parts, labels = [], []
    for s in range(n_streams):
        # dark floor: the darkest colour channel (a neutral veil lifts all three; saturated dark
        # vegetation has one near zero), min over about one cell; light: wide blur of linear luma
        parts.append(
            f"[0:v:{s}]scale={a}:{a}:flags=area,split=2[fa{s}][fb{s}];"
            f"[fa{s}]format=gbrp,extractplanes=r+g+b[fr{s}][fg{s}][fx{s}];"
            f"[fr{s}][fg{s}]blend=all_mode=darken[fm{s}];"
            f"[fm{s}][fx{s}]blend=all_mode=darken,{erode},scale={g}:{g}:flags=neighbor[fd{s}];"
            f"[fb{s}]format=gray,lut=c0='255*pow(val/255,2.2)',scale={g}:{g}:flags=area,"
            f"gblur=sigma={FOG_SIGMA * g:.3f}[fw{s}]")
        labels += [f"[fd{s}]", f"[fw{s}]"]
    graph = ";".join(parts) + ";" + "".join(labels) + f"hstack=inputs={2 * n_streams}[o]"
    # key frames only, dropped before decoding (the map needs variety over time, not every frame)
    cmd = ["ffmpeg", "-v", "error", "-discard", "nokey", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}",
           "-i", str(src), "-filter_complex", graph, "-map", "[o]", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    row_w = 2 * n_streams * g
    expect = 0
    if progress is not None:
        try:                                    # how many key frames there are to read: what the bar counts against
            from .gyro import video_frame_index
            expect = sum(1 for k in video_frame_index(src)[1] if t0 - 1e-3 <= k < t1)
        except Exception:                       # noqa: BLE001  (a file without a frame index: no bar)
            expect = 0
        if expect:
            progress(0, expect)
    raw = bytearray()
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        try:
            while True:                         # one picture of the map per key frame, as it is decoded
                chunk = proc.stdout.read(row_w * g)
                if not chunk:
                    break
                raw += chunk
                if expect:
                    progress(min(expect, len(raw) // (row_w * g)), expect)
        except BaseException:                   # interrupted: ffmpeg does not go on reading the clip
            proc.kill()
            proc.wait()
            raise
        proc.stdout.close()
        if proc.wait() != 0:
            err.seek(0)
            raise LookError(f"lens-fog analysis failed: {err.read().decode(errors='replace')[-400:]}")
    n = len(raw) // (row_w * g)
    if n < FOG_MIN_FRAMES:
        return None
    lin = np.array([(v / 255.0) ** 2.2 for v in range(256)])
    k = max(1, round(FOG_PERCENTILE * (n - 1)))
    # every frame as [row, picture, column]: per lens the dark floor, then the light around it
    cells = np.frombuffer(raw, dtype=np.uint8, count=n * row_w * g).reshape(n, g, 2 * n_streams, g)
    floors: list[tuple[float, ...]] = []
    for s in range(n_streams):
        ratio = lin[cells[:, :, 2 * s, :]] / np.maximum(cells[:, :, 2 * s + 1, :] / 255.0, 1.0e-3)
        # the k-th smallest over time of every cell: what sorting each cell's values gave (1.5 s for
        # the two lenses over 66 key frames; under a tenth of a second this way)
        floors.append(tuple(np.partition(ratio, k, axis=0)[k].ravel().tolist()))
    return tuple(floors)


_FOG_CL = r"""
#define LW @LW@
#define SW @SW@
#define SH @SH@
#define TW @TW@
#define TH @TH@
#define FG @FG@
#define FOG_OMEGA @OMEGA@f
#define FOG_BLACK @BLACK@f
#define FOG_DETAIL_MAX @DETAIL_MAX@f
#define FOG_CHROMA_MAX @CHROMA_MAX@f
#define FOG_SIGMA @SIGMA@f      // wide blur of the light, in px of the TW x TH image
#define FOG_R @RADIUS@
#define FOG_HI0 0.18f           // linear brightness from which the correction fades out ...
#define FOG_HI1 0.45f           // ... and above which the picture is left as shot

// Share of the surrounding light the fog adds at each lens position (row-major, FG x FG)
__constant float FOGTAB[FG * FG] = {
@TABLE@
};

inline float lin(float y) { return pow(clamp(y, 0.0f, 1.0f), 2.2f); }
inline float gam(float l) { return pow(clamp(l, 0.0f, 1.0f), 0.45454545f); }

inline float fog_a(float2 uv) {
    float fx = clamp(uv.x * (float)FG - 0.5f, 0.0f, (float)(FG - 1));
    float fy = clamp(uv.y * (float)FG - 0.5f, 0.0f, (float)(FG - 1));
    int x0 = (int)fx, y0 = (int)fy;
    int x1 = min(x0 + 1, FG - 1), y1 = min(y0 + 1, FG - 1);
    float ax = fx - (float)x0, ay = fy - (float)y0;
    return mix(mix(FOGTAB[y0 * FG + x0], FOGTAB[y0 * FG + x1], ax),
               mix(FOGTAB[y1 * FG + x0], FOGTAB[y1 * FG + x1], ax), ay);
}

// Lens -> [ mean linear light (sqrt-coded) | dark floor (as coded) ] at 1/8 scale.  The floor is the
// darkest of sixteen 2x2 px means per block, so a single ringing pixel does not set it.
__kernel void fog_dn(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src)
{
    const sampler_t smp = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    if (dsz.x < 2 * SW) { write_imagef(dst, loc, (float4)(0.5f, 0.5f, 0.0f, 1.0f)); return; }
    int side = (loc.x >= SW) ? 1 : 0;
    int cx = loc.x - side * SW;
    float acc = 0.0f, lo = 1.0f;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            float2 uv = (float2)(((float)cx + ((float)i + 0.5f) * 0.25f) / (float)SW,
                                 ((float)loc.y + ((float)j + 0.5f) * 0.25f) / (float)SH);
            float y = read_imagef(src, smp, uv).x;
            acc += lin(y);
            lo = min(lo, y);
        }
    }
    write_imagef(dst, loc, (float4)(side ? lo : sqrt(acc * 0.0625f), 0.0f, 0.0f, 1.0f));
}

// Mean linear light, 1/8 -> 1/32 scale
__kernel void fog_dn2(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src)
{
    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    if (dsz.x < TW) { write_imagef(dst, loc, (float4)(0.5f, 0.5f, 0.0f, 1.0f)); return; }
    const int fx = SW / TW, fy = SH / TH;
    float acc = 0.0f;
    for (int j = 0; j < fy; j++) {
        for (int i = 0; i < fx; i++) {
            float e = read_imagef(src, smp, (int2)(min(loc.x * fx + i, SW - 1), min(loc.y * fy + j, SH - 1))).x;
            acc += e * e;
        }
    }
    write_imagef(dst, loc, (float4)(sqrt(acc / (float)(fx * fy)), 0.0f, 0.0f, 1.0f));
}

// One direction of the wide Gaussian, in linear light; no light comes from outside the frame
inline float fog_blur_dir(__read_only image2d_t src, int2 loc, int2 dir)
{
    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    float acc = 0.0f, wsum = 0.0f;
    for (int k = -FOG_R; k <= FOG_R; k++) {
        float w = exp(-0.5f * (float)(k * k) / (FOG_SIGMA * FOG_SIGMA));
        int2 p = loc + k * dir;
        wsum += w;
        if (p.x < 0 || p.y < 0 || p.x >= TW || p.y >= TH) continue;
        float e = read_imagef(src, smp, p).x;
        acc += w * e * e;
    }
    return sqrt(acc / wsum);
}

__kernel void fog_blur_h(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src)
{
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    if (dsz.x < TW) { write_imagef(dst, loc, (float4)(0.5f, 0.5f, 0.0f, 1.0f)); return; }
    write_imagef(dst, loc, (float4)(fog_blur_dir(src, loc, (int2)(1, 0)), 0.0f, 0.0f, 1.0f));
}

__kernel void fog_blur_v(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src)
{
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    if (dsz.x < TW) { write_imagef(dst, loc, (float4)(0.5f, 0.5f, 0.0f, 1.0f)); return; }
    write_imagef(dst, loc, (float4)(fog_blur_dir(src, loc, (int2)(0, 1)), 0.0f, 0.0f, 1.0f));
}

// 2SW x 2SH, four quadrants at 1/8 scale: [ veil to subtract | chroma gain ] over [ mean light | - ]
// (linear values sqrt-coded, the gain as (g - 1) / 1.5)
__kernel void fog_veil(__write_only image2d_t dst, unsigned int index,
                       __read_only image2d_t low, __read_only image2d_t blur)
{
    const sampler_t smp_n = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    const sampler_t smp_l = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    if (dsz.x < 2 * SW) { write_imagef(dst, loc, (float4)(0.5f, 0.5f, 0.0f, 1.0f)); return; }
    int qx = (loc.x >= SW) ? 1 : 0, qy = (loc.y >= SH) ? 1 : 0;
    int cx = loc.x - qx * SW, cy = loc.y - qy * SH;
    float2 uv = (float2)(((float)cx + 0.5f) / (float)SW, ((float)cy + 0.5f) / (float)SH);
    float em = read_imagef(low, smp_n, (int2)(cx, cy)).x;
    float M = em * em;                                              // this block's mean light
    float fm = 1.0f;                                                // dark floor of the 3x3 blocks around
    for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++)
            fm = min(fm, read_imagef(low, smp_n, (int2)(SW + clamp(cx + i, 0, SW - 1),
                                                        clamp(cy + j, 0, SH - 1))).x);
    float eb = read_imagef(blur, smp_l, uv).x;
    // the map's veil, but the darkest thing nearby must stay as dark as real black is elsewhere
    float V = min(fog_a(uv) * eb * eb, max(FOG_OMEGA * lin(fm) - FOG_BLACK, 0.0f));
    V *= 1.0f - smoothstep(FOG_HI0, FOG_HI1, M);
    V = min(V, 0.9f);
    float o = 0.0f;
    if (qy) {
        o = qx ? 0.0f : em;
    } else if (!qx) {
        o = sqrt(V);
    } else {
        // a neutral veil leaves the linear colour differences alone; in coded values they shrink
        float JM = max((M - V) / (1.0f - V), 1.0e-4f);
        o = (clamp(pow(max(M, 1.0e-4f) / JM, 0.545f) / (1.0f - V), 1.0f, FOG_CHROMA_MAX) - 1.0f) / 1.5f;
    }
    write_imagef(dst, loc, (float4)(o, 0.0f, 0.0f, 1.0f));
}

// Smooth read (2x2 bilinear taps = a 3x3 tent) of one sqrt-coded quadrant of the bridge image's luma
inline float fog_tap(__read_only image2d_t pack, float sx, float sy, float oy, int2 psz)
{
    const sampler_t smp_l = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float acc = 0.0f;
    for (int j = 0; j < 2; j++) {
        for (int i = 0; i < 2; i++) {
            float tx = clamp(sx + (float)i - 0.5f, 0.5f, (float)SW - 0.5f);
            float ty = clamp(sy + (float)j - 0.5f, 0.5f, (float)SH - 0.5f) + oy;
            float e = read_imagef(pack, smp_l, (float2)(tx / (float)psz.x, ty / (float)psz.y)).x;
            acc += e * e;
        }
    }
    return 0.25f * acc;
}

// Lens with the veil taken off.  ``pack`` is the bridge image: fog_veil's quadrants in its luma
// plane, the chroma gain again in its V plane (a chroma pass cannot read a luma plane).
__kernel void fog_apply(__write_only image2d_t dst, unsigned int index,
                        __read_only image2d_t src, __read_only image2d_t pack)
{
    const sampler_t smp_n = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    const sampler_t smp_l = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    float2 uv = (float2)(((float)loc.x + 0.5f) / (float)dsz.x, ((float)loc.y + 0.5f) / (float)dsz.y);
    float4 c = read_imagef(src, smp_n, loc);
    int2 psz = get_image_dim(pack);
    float sx = uv.x * (float)SW, sy = uv.y * (float)SH;
    if (dsz.x >= LW) {
        float V = fog_tap(pack, sx, sy, 0.0f, psz);
        if (V < 1.0e-6f) { write_imagef(dst, loc, c); return; }
        float M = fog_tap(pack, sx, sy, (float)SH, psz);
        // the local mean is corrected in full; fine texture around it only up to FOG_DETAIL_MAX
        // times its coded contrast (under heavy fog it is mostly the encoder's noise)
        float JM = max((M - V) / (1.0f - V), 0.0f);
        float amp = pow(max(M, 1.0e-5f) / max(JM, 1.0e-5f), 0.545f);
        float J = JM + min(1.0f, FOG_DETAIL_MAX / amp) * (lin(c.x) - M) / (1.0f - V);
        // a pixel darker than its block's floor (ringing) stops short of pure black
        write_imagef(dst, loc, (float4)(gam(max(J, min(lin(c.x), 0.3f * FOG_BLACK))), 0.0f, 0.0f, 1.0f));
    } else {
        float tx = clamp(sx, 0.5f, (float)SW - 0.5f), ty = clamp(sy, 0.5f, (float)SH - 0.5f);
        float g = 1.0f + 1.5f * read_imagef(pack, smp_l, (float2)(tx / (float)psz.x, ty / (float)psz.y)).y;
        const float mid = 128.0f / 255.0f;
        write_imagef(dst, loc, (float4)(mid + (c.x - mid) * g, mid + (c.y - mid) * g, 0.0f, 1.0f));
    }
}
"""


def fog_graph(td: Path, tag: str, table: list[float], lens_w: int, lens_h: int, src: str, out: str) -> list[str]:
    """Filter-graph lines that take the OpenCL lens stream ``[src]`` (full-range NV12, ``lens_w`` x
    ``lens_h``) to ``[out]`` with the fog veil of ``table`` removed."""
    tw, th = max(8, round(lens_w / 32)), max(8, round(lens_h / 32))
    sw, sh = 4 * tw, 4 * th
    sigma = FOG_SIGMA * tw
    cl = td / f"fog_{tag}.cl"
    text = _FOG_CL
    for key, val in {
        "LW": str(lens_w), "SW": str(sw), "SH": str(sh), "TW": str(tw), "TH": str(th),
        "FG": str(FOG_GRID), "OMEGA": f"{FOG_OMEGA:.4f}", "SIGMA": f"{sigma:.4f}",
        "BLACK": f"{FOG_BLACK:.5f}", "DETAIL_MAX": f"{FOG_DETAIL_MAX:.3f}", "CHROMA_MAX": f"{FOG_CHROMA_MAX:.3f}",
        "RADIUS": str(int(math.ceil(2.5 * sigma))),
        "TABLE": ",\n".join(", ".join(f"{v:.4f}f" for v in table[r * FOG_GRID:(r + 1) * FOG_GRID])
                            for r in range(FOG_GRID)),
    }.items():
        text = text.replace(f"@{key}@", val)
    cl.write_text(text)
    k = f"program_opencl=source={cl}:kernel="
    p = f"fg{tag}"
    return [
        f"[{src}]split=2[{p}a][{p}b]",
        f"[{p}a]{k}fog_dn:inputs=1:size={2 * sw}x{sh},split=2[{p}l0][{p}l1]",
        f"[{p}l0]{k}fog_dn2:inputs=1:size={tw}x{th},{k}fog_blur_h:inputs=1,{k}fog_blur_v:inputs=1[{p}w]",
        # Plane bridge (as for the clean-up pass' motion vectors): the veil and the chroma gain are
        # computed in a luma plane; the chroma pass of fog_apply can only read chroma planes.
        f"[{p}l1][{p}w]{k}fog_veil:inputs=2:size={2 * sw}x{2 * sh},hwdownload,format=nv12,extractplanes=y,"
        f"split=3[{p}py][{p}u][{p}v]",
        f"[{p}u]crop={sw}:{sh}:0:0[{p}pu]",
        f"[{p}v]crop={sw}:{sh}:{sw}:0[{p}pv]",
        f"[{p}py][{p}pu][{p}pv]mergeplanes=0x001020:yuv420p,format=nv12,hwupload[{p}k]",
        f"[{p}b][{p}k]{k}fog_apply:inputs=2:size={even(lens_w)}x{even(lens_h)}[{out}]",
    ]
