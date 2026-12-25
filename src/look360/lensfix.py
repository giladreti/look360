"""Corrections made to each lens image before the two are stitched: colour matching, flicker, fringes.

*Lens colour matching* (plan ``"color_match"``) and *deflicker* (``"deflicker"``) come down to one small
picture per lens and frame, the *tone map* of that lens: how much brighter, darker or differently
coloured each part of it has to be.  It is worked out here and applied by one short kernel.  Nothing is
taken from another frame: a neighbouring frame only says how bright this one should have been.

*Defringe* (``"defringe"``) takes the colour out of the purple seams a lens draws around burnt-out areas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .calib import DualCalib, LensCalib, _seam_frames
from .seamlens import N_AZ, SeamLook, _bilinear, lens_rays, lens_uv
from .media import inspect
from .util import hwaccel_input_args

MAP = 64                         # tone map: 64 x 64 cells over the lens square, 10 bit
EXP_SPAN = 2.0                   # codes of the exponent (log2) and of the gain (log2) span +- half of this
OFF_SPAN = 0.25                  # codes of the chroma offsets span +- half of this
MATCH_MAX = 0.6                 # largest correction of one lens: exponent, log2 ...
MATCH_MAX_C = 0.08               # ... and chroma
MATCH_REACH = 32.0               # degrees from the seam over which a local difference fades out
MATCH_ARC = 9.0                 # degrees of azimuth it is averaged over
MATCH_TIME = 0.6                 # seconds
FLICKER_BANDS = 32
FLICKER_WINDOW = 1.2             # s over which the lamp's phase and strength are fitted
FLICKER_FLOOR = 0.006            # rms (log2) below which a shot counts as steady
FLICKER_CLEAR = 2.5              # times the fit at frequencies no lamp has

# 10 bit per sample in the kernels.  P010 keeps a code in the high bits of 16; these make a read give the
# value the 8-bit planes give (code / 255 of the 8-bit scale), and a write round to 10 bits.
P010_CL = """\
#define P10(i) (get_image_channel_data_type(i) == CLK_UNORM_INT16)
#define read_imagef(i, s, c) (read_imagef(i, s, c) * (P10(i) ? 1.00390625f : 1.0f))
#define write_imagef(i, c, v) write_imagef(i, c, P10(i) ? round(clamp((v), 0.0f, 1.0029411f) * 1020.0f) * 0.00097657f : (v))
"""

# A limited-range lens image (the X6's) as the full-range one everything here is made for
LENS_FULL_CL = """\
__kernel void lens_full(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src)
{
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    float4 c = read_imagef(src, nst, loc);
    if (get_image_channel_order(src) == CLK_R)
        c.x = (c.x - 0.06274510f) * 1.16438356f;
    else
        c.xy = (c.xy - 0.50196078f) * 1.13839286f + 0.50196078f;
    write_imagef(dst, loc, (float4)(clamp(c.x, 0.0f, 1.0f), clamp(c.y, 0.0f, 1.0f), 0.0f, 1.0f));
}
"""

_LENS_CL = r"""
// ``map``: MAP x 2 MAP cells.  Luma plane: exponent (log2) over gain (log2); chroma plane, half the size:
// offsets of (Cb, Cr) over the gain of the chroma.
inline float4 cell(__read_only image2d_t map, float2 uv, int low) {
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 sz = get_image_dim(map);
    float n = (float)sz.x;
    float2 p = clamp(uv * n, 0.5f, n - 0.5f);
    return read_imagef(map, lin, (float2)(p.x / n, (p.y + (low ? n : 0.0f)) / (float)sz.y)) - 0.50196078f;
}

__kernel void lens_tone(__write_only image2d_t dst, unsigned int index@DUMMY@,
                        __read_only image2d_t src, __read_only image2d_t map)
{
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    float2 uv = ((float2)((float)loc.x, (float)loc.y) + 0.5f) / (float2)((float)dsz.x, (float)dsz.y);
    float4 c = read_imagef(src, nst, loc);
    float4 a = cell(map, uv, 0), b = cell(map, uv, 1);
    if (dsz.x >= @LW@) {
        float y = c.x;
        float g = exp2(b.x * @EXP_SPAN@f);
        g = 1.0f + (g - 1.0f) * (1.0f - smoothstep(0.88f, 1.0f, y));      // what is burnt out does not flicker
        y = clamp(y * g, 0.0f, 1.0f);
        if (y > 0.0f) y = pow(y, exp2(a.x * @EXP_SPAN@f));
        write_imagef(dst, loc, (float4)(y, 0.0f, 0.0f, 1.0f));
    } else {
        float g = exp2(b.x * @EXP_SPAN@f);
        float2 q = ((float2)(c.x, c.y) - 0.50196078f) * g + (float2)(a.x, a.y) * @OFF_SPAN@f + 0.50196078f;
        write_imagef(dst, loc, (float4)(clamp(q.x, 0.0f, 1.0f), clamp(q.y, 0.0f, 1.0f), 0.0f, 1.0f));
    }
}

// [ brightest | darkest ] luma of each 4 x 4 block (as a mean of 2 x 2 px, so a ringing pixel does not count)
__kernel void fringe_dn(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src)
{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    const int q = @LW@ / 4;
    if (dsz.x < 2 * q) { write_imagef(dst, loc, (float4)(0.5f, 0.5f, 0.0f, 1.0f)); return; }
    int side = loc.x >= q;
    float lo = 1.0f, hi = 0.0f;
    for (int j = 0; j < 2; j++)
        for (int i = 0; i < 2; i++) {
            float2 uv = (float2)(((float)(loc.x - side * q) + 0.25f + 0.5f * (float)i) / (float)q,
                                 ((float)loc.y + 0.25f + 0.5f * (float)j) / (float)dsz.y);
            float y = read_imagef(src, lin, uv).x;
            lo = min(lo, y); hi = max(hi, y);
        }
    write_imagef(dst, loc, (float4)(side ? lo : hi, 0.0f, 0.0f, 1.0f));
}

// Violet beside something burnt out, on the dark side of a strong edge and no wider than a few pixels, is
// the lens: its colour goes.  A violet area (a shirt, a wetsuit, evening cloud) is wider than that or lies on
// the bright side, and stays.  ``hl`` carries fringe_dn's two pictures in its chroma planes.
inline float violet(float2 q) {
    // hue: Cb to the right, Cr up; blue-violet (-10 deg) to purple (50 deg)
    float a = atan2(q.y, q.x) * 57.29578f;
    return smoothstep(-24.0f, -8.0f, a) * (1.0f - smoothstep(50.0f, 72.0f, a)) * smoothstep(0.008f, 0.024f, length(q));
}
__kernel void defringe(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src,
                       __read_only image2d_t hl)
{
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    float4 c = read_imagef(src, nst, loc);
    if (dsz.x >= @LW@) { write_imagef(dst, loc, c); return; }
    float2 q = (float2)(c.x, c.y) - 0.50196078f;
    float hue = violet(q);
    if (hue <= 0.0f) { write_imagef(dst, loc, c); return; }
    float2 uv = ((float2)((float)loc.x, (float)loc.y) + 0.5f) / (float2)((float)dsz.x, (float)dsz.y);
    float2 t = 1.0f / (float2)((float)(@LW@ / 4), (float)(@LH@ / 4));
    float hi = 0.0f, lo = 1.0f;
    for (int j = -@REACH@; j <= @REACH@; j++)
        for (int i = -@REACH@; i <= @REACH@; i++) {
            if (i * i + j * j > @REACH@ * @REACH@ + 1) continue;
            float4 s = read_imagef(hl, lin, uv + (float2)((float)i, (float)j) * t);
            hi = max(hi, s.x); lo = min(lo, s.y);
        }
    float w = hue * smoothstep(0.80f, 0.95f, hi) * smoothstep(0.22f, 0.45f, hi - lo);
    if (w > 0.0f) {
        w *= smoothstep(0.08f, 0.25f, hi - read_imagef(hl, lin, uv).y);          // on the dark side
        float wide = 0.0f;                                                       // violet all around: a thing, not a seam
        for (int k = 0; k < 12; k++) {
            float t2 = 0.5235988f * (float)k;
            float4 s = read_imagef(src, lin, uv + (float2)(cos(t2), sin(t2)) * @WIDE@f / (float2)((float)dsz.x, (float)dsz.y));
            wide += violet((float2)(s.x, s.y) - 0.50196078f);
        }
        w *= 1.0f - smoothstep(0.45f, 0.75f, wide / 12.0f);
    }
    q *= 1.0f - clamp(w * @STRENGTH@f, 0.0f, 1.0f);
    write_imagef(dst, loc, (float4)(q.x + 0.50196078f, q.y + 0.50196078f, 0.0f, 1.0f));
}
"""


@dataclass
class LensFix:
    """What is done to the lens images of one shot."""
    match: bool = False
    flicker: list | None = None          # per lens [frames, FLICKER_BANDS] log2 gain, or None
    defringe: float = 0.0
    parallax: bool = False               # not a lens correction, but it needs the same look at the seam
    bits: int = 8
    notes: list = field(default_factory=list)

    @property
    def tone(self) -> bool:
        return self.match or self.flicker is not None


def _lens_grid(cal: LensCalib, crop_ratio: float, rear: bool, n: int) -> tuple[np.ndarray, np.ndarray]:
    """For the cells of an ``n`` x ``n`` grid over a lens' square: angle off its axis (degrees) and azimuth
    around the seam ring (bins of ``N_AZ``)."""
    g = (np.arange(n) + 0.5) / n
    q = lens_rays(cal, crop_ratio, g[None, :], g[:, None])
    v = q @ np.array(cal.rot)                                       # rot^T q
    dx, dy = (-v[..., 0], -v[..., 1]) if rear else (v[..., 0], -v[..., 1])
    az = np.degrees(np.arctan2(dy, dx)) % 360.0
    return np.degrees(np.arccos(np.clip(q[..., 2], -1, 1))), az * N_AZ / 360.0


def _ring_gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian along the ring (axis 1)."""
    k = np.arange(N_AZ)
    g = np.exp(-0.5 * (np.minimum(k, N_AZ - k) / sigma) ** 2)
    ft = np.fft.rfft(g)
    shape = [1] * a.ndim
    shape[1] = -1
    return np.fft.irfft(np.fft.rfft(a, axis=1) * ft.reshape(shape), N_AZ, axis=1)


def _time_gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(3 * sigma)))
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / max(sigma, 1e-3)) ** 2)
    out = np.zeros_like(a, np.float64)
    for i, w in zip(range(-r, r + 1), g):
        k = np.arange(len(a)) + i
        good = (k >= 0) & (k < len(a))
        out[good] += w * a[k[good]]
    return out


def match_fields(look: SeamLook) -> tuple[np.ndarray, np.ndarray]:
    """``(whole, local)``: the difference rear - front of each key as one value for the whole lens
    ``[keys, 3]`` and what is left of it along the seam ``[keys, N_AZ, 3]``, both steady in time."""
    s_t = MATCH_TIME * look.fps
    w = look.weight.astype(np.float64)
    unit = np.array([0.35, 0.02, 0.02])
    one = MATCH_ARC * math.sqrt(2 * math.pi) * s_t * math.sqrt(2 * math.pi)      # what full weight everywhere adds up to

    def smooth(v, ww, arc):
        return (_time_gauss(_ring_gauss(v * ww[..., None], arc), s_t),
                _time_gauss(_ring_gauss(ww, arc), s_t)[..., None])

    # an odd bin (something only one lens sees) must not pull its neighbours: weigh by the distance from them
    for _ in range(2):
        num, den = smooth(look.diff, w, 1.5 * MATCH_ARC)
        far = np.abs(look.diff - num / np.maximum(den, 1e-6)) / unit
        w = look.weight / (1.0 + far.max(2) ** 2)
    num = _time_gauss((look.diff * w[..., None]).sum(1), 2 * s_t)
    den = _time_gauss(w.sum(1), 2 * s_t)[:, None]
    whole = num / (den + 3.0 * 2 * s_t * 2.5)                          # little to go by: no correction
    num, den = smooth(look.diff - whole[:, None], w, MATCH_ARC)
    local = num / (den + 0.05 * one)
    return whole, local


def tone_maps(fix: LensFix, look: SeamLook | None, calib: DualCalib, *, n_frames: int, key_base: float, key_step: float,
              swap: bool = False) -> list[bytes]:
    """The tone map of every frame, per lens (front, rear), as raw P010 video of ``MAP`` x ``2 MAP``."""
    out = []
    kf = np.clip((np.arange(n_frames) + key_base) / key_step, 0, (len(look.shifts) - 1) if look is not None else 0)
    k0 = kf.astype(int)
    whole = local = None
    if fix.match and look is not None:
        whole, local = match_fields(look)
        k1 = np.minimum(k0 + 1, len(whole) - 1)
    for lens in (0, 1):
        cal = (calib.front if (lens == 0) != swap else calib.rear)
        planes = np.zeros((n_frames, 2 * MAP, MAP), np.float32)             # exponent over gain, log2
        chroma = np.zeros((n_frames, MAP, MAP // 2, 2), np.float32)
        if whole is not None:
            sgn = 0.5 if lens == 0 else -0.5                                # half way each
            maps = []
            for n in (MAP, MAP // 2):
                th, az = _lens_grid(cal, calib.crop_ratio, lens == 1, n)
                reach = np.exp(-0.5 * (np.maximum(90.0 - th, 0.0) / MATCH_REACH) ** 2)
                b0 = np.floor(az - 0.5).astype(int)
                f = (az - 0.5 - b0)[None, ..., None]
                rows = local[:, b0 % N_AZ] * (1 - f) + local[:, (b0 + 1) % N_AZ] * f
                maps.append(sgn * (whole[:, None, None] + rows * reach[None, ..., None]))
            f = (kf - k0)[:, None, None].astype(np.float32)
            y = np.clip(maps[0][..., 0], -MATCH_MAX, MATCH_MAX)
            # rear is brighter by an exponent difference d: the front lens' exponent goes down by half of it
            planes[:, :MAP] = -(y[k0] * (1 - f) + y[k1] * f)
            c = np.clip(maps[1][..., 1:], -MATCH_MAX_C, MATCH_MAX_C)
            f = f[..., None]
            chroma[:, :MAP // 2] = c[k0] * (1 - f) + c[k1] * f
        if fix.flicker is not None and fix.flicker[lens] is not None:
            g = fix.flicker[lens]
            x = (np.arange(MAP) + 0.5) * FLICKER_BANDS / MAP - 0.5
            i0 = np.clip(np.floor(x).astype(int), 0, FLICKER_BANDS - 1)
            i1 = np.minimum(i0 + 1, FLICKER_BANDS - 1)
            f = np.clip(x - i0, 0, 1)
            rows = g[:, i0] * (1 - f) + g[:, i1] * f
            planes[:, MAP:] = rows[:, :, None]
            chroma[:, MAP // 2:, :, 0] = rows[:, ::2, None]
            chroma[:, MAP // 2:, :, 1] = rows[:, ::2, None]
        code = lambda v, span: (np.clip(np.round((v / span + 128.0 / 255.0) * 1020.0), 0, 1023).astype(np.uint16) << 6)      # noqa: E731
        cc = np.empty_like(chroma, np.uint16)
        cc[:, :MAP // 2] = code(chroma[:, :MAP // 2], OFF_SPAN)
        cc[:, MAP // 2:] = code(chroma[:, MAP // 2:], EXP_SPAN)
        yy = code(planes, EXP_SPAN)
        out.append(b"".join(yy[i].tobytes() + cc[i].tobytes() for i in range(n_frames)))
    return out


def measure_flicker(src: Path, calib: DualCalib, rotations, f_start: int, n_frames: int, *, t0: float, fps: float,
                    lead: int = 0, readout: float = 0.00896, progress=None) -> tuple[list | None, float]:
    """Flicker of each stream over a shot: ``([stream 0, stream 1], rms)``, each ``[frames, FLICKER_BANDS]``
    of the log2 gain that takes it out, or ``None`` where the light is steady (:func:`fit_flicker`).

    Every frame is compared with the one before it at the same directions in the world (the gyro says where
    those are in the picture): the median brightness ratio in each band of rows (``readout``: the seconds the
    sensor takes from its first row to its last)."""
    size, n = 256, 48
    lenses = [(calib.front, False), (calib.rear, True)]
    grids = []
    for cal, rear in lenses:
        th, _ = _lens_grid(cal, calib.crop_ratio, rear, size)
        g = ((np.arange(n) + 0.5) * size / n).astype(int)
        ok = th[np.ix_(g, g)] < 84.0
        at = (g + 0.5) / size
        v = lens_rays(cal, calib.crop_ratio, at[None, :], at[:, None]) @ np.array(cal.rot)
        s = -1.0 if rear else 1.0
        d = np.stack([s * v[..., 0], -v[..., 1], s * v[..., 2]], -1)               # camera-sphere ray (x, y up, z)
        grids.append((cal, rear, ok, d))
    R = np.asarray(rotations[f_start:f_start + n_frames], np.float64)

    def where(cal, rear, d):
        s = -1.0 if rear else 1.0
        q = np.stack([s * d[..., 0], -d[..., 1], s * d[..., 2]], -1) @ np.array(cal.rot).T
        x, y, th = lens_uv(cal, calib.crop_ratio, q)
        return x * size - 0.5, y * size - 0.5, th < math.radians(88)

    fc = (f"[0:v:0]scale={size}:{size}:flags=area,format=gray[a];[0:v:1]scale={size}:{size}:flags=area,format=gray[b];"
          "[a][b]vstack,avgblur=2[o]")
    cmd = (["ffmpeg", "-v", "error"] + hwaccel_input_args() + (["-ss", f"{t0:.6f}"] if t0 > 0 else [])
           + ["-i", str(src), "-filter_complex", fc, "-map", "[o]", "-frames:v", str(lead + n_frames), "-fps_mode", "passthrough",
              "-f", "rawvideo", "-pix_fmt", "gray", "-"])
    band = np.minimum(np.arange(n) * FLICKER_BANDS // n, FLICKER_BANDS - 1)
    steps = np.zeros((2, n_frames, FLICKER_BANDS))
    seen = np.zeros((2, n_frames, FLICKER_BANDS))
    prev = None
    k = -lead
    for buf in _seam_frames(cmd, size * size * 2):
        if k >= n_frames:
            break
        if k < 0:
            k += 1
            continue
        cur = np.frombuffer(buf, np.uint8).reshape(2, size, size).astype(np.float32)
        if prev is not None:
            turn = R[k].T @ R[k - 1] if k < len(R) else np.eye(3)                 # row vectors: ray now -> ray in the frame before
            for i, (cal, rear, ok, d) in enumerate(grids):
                x, y, in_ = where(cal, rear, d @ turn)
                g = ((np.arange(n) + 0.5) * size / n).astype(int)
                a, b = cur[i][np.ix_(g, g)], _bilinear(prev[i], x, y)
                good = ok & in_ & (a > 14) & (b > 14) & (a < 225) & (b < 225)
                q = np.where(good, np.log2(np.maximum(a, 1) / np.maximum(b, 1)), np.nan)
                for j in range(FLICKER_BANDS):
                    z = q[band == j]
                    z = z[~np.isnan(z)]
                    if len(z) >= 8:
                        steps[i, k, j], seen[i, k, j] = np.median(z), 1.0
        prev = cur
        k += 1
        if progress:
            progress(k, n_frames)
    return fit_flicker(steps, seen, fps, readout)


def _lamp_basis(freq: float, n_frames: int, fps: float, readout: float) -> np.ndarray:
    """What a lamp flickering at ``freq`` (and twice that) does to each frame and band of rows."""
    t = np.arange(n_frames)[:, None] / fps + (np.arange(FLICKER_BANDS) + 0.5)[None] / FLICKER_BANDS * readout
    w = 2 * math.pi * freq * t
    return np.stack([np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], -1)


def _lamp_fit(step: np.ndarray, seen: np.ndarray, freq: float, fps: float, readout: float) -> np.ndarray:
    """The flicker (log2 brightness, ``[frames, bands]``) at ``freq`` that explains the changes from frame to
    frame, fitted over windows of about a second so that the mains may drift."""
    n = len(step)
    b = _lamp_basis(freq, n, fps, readout)
    d = np.zeros_like(b)
    d[1:] = b[1:] - b[:-1]
    half = max(4, int(round(FLICKER_WINDOW * fps / 2)))
    at = np.arange(0, n + half - 1, half)
    out, wsum = np.zeros_like(step), np.zeros((n, 1))
    for c in at:
        w = np.clip(1.0 - np.abs(np.arange(n) - c) / half, 0.0, None)          # triangles that add up to one
        ww = (w[:, None] * seen)
        # robust: a band in which something moves does not vote
        for _ in range(3):
            a = np.einsum("tb,tbi,tbj->ij", ww, d, d) + 1e-2 * np.eye(4)
            x = np.linalg.solve(a, np.einsum("tb,tbi,tb->i", ww, d, step))
            res = np.abs(step - d @ x)
            m = np.median(res[(w > 0)]) if (w > 0).any() else 0.0
            ww = w[:, None] * seen / (1.0 + (res / (3.0 * m + 1e-4)) ** 2)
        out += w[:, None] * (b @ x)
        wsum += w[:, None]
    return out / np.maximum(wsum, 1e-6)


def fit_flicker(steps: np.ndarray, seen: np.ndarray, fps: float, readout: float) -> tuple[list | None, float]:
    """The lamp flicker in the measured changes (see :func:`measure_flicker`).

    Mains light pulses at 100 or 120 Hz and the sensor reads its rows one after another, so a lamp leaves
    bands that move through the picture in one known way.  Only that pattern is looked for, and it only counts
    where it stands clear of the same fit at frequencies no lamp has: other fast changes are the scene."""
    if steps.shape[1] < 10:
        return None, 0.0
    rms = lambda v: float(np.sqrt(np.mean(v ** 2)))                                                          # noqa: E731
    best, found = 0.0, None
    for freq in (100.0, 120.0):
        alias = abs(freq - fps * round(freq / fps))
        if alias < 1.5:                            # the bands (nearly) stand still: they cannot be told from the scene
            continue
        fits = [_lamp_fit(steps[i], seen[i], freq, fps, readout) for i in (0, 1)]
        # the same at frequencies in between, none of them near a standing pattern
        other = [f for f in (freq - 13.0, freq - 7.5, freq + 6.5, freq + 11.0) if abs(f - fps * round(f / fps)) > 2.5]
        for i in (0, 1):
            e = rms(fits[i])
            floor = max([rms(_lamp_fit(steps[i], seen[i], f, fps, readout)) for f in other] or [0.0])
            if e > max(FLICKER_FLOOR, FLICKER_CLEAR * floor) and e > best:
                best, found = e, fits
    if found is None:
        return None, 0.0
    return [np.clip(-f, -0.6, 0.6).astype(np.float32) for f in found], best


def measure_noise(src: Path, times, *, size: int = 1440) -> float:
    """Noise of the lens frames nearest ``times`` (key frames), as a standard deviation in levels of 255: the
    response to a Laplacian, which cancels edges and gradients, in the quietest fifth of the picture's
    16 px blocks.  Daylight footage has 0.3-0.7, noise added at 5 levels reads as 5.0-5.6."""
    got = []
    for t in times:
        cmd = (["ffmpeg", "-v", "error", "-noaccurate_seek", "-ss", f"{max(0.0, t):.3f}", "-i", str(src), "-map", "0:v:0",
                "-vf", f"crop={size}:{size}", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"])
        for buf in _seam_frames(cmd, size * size):
            y = np.frombuffer(buf, np.uint8).reshape(size, size).astype(np.float32)
            lap = np.abs(y[:-2, :-2] - 2 * y[:-2, 1:-1] + y[:-2, 2:] - 2 * y[1:-1, :-2] + 4 * y[1:-1, 1:-1]
                         - 2 * y[1:-1, 2:] + y[2:, :-2] - 2 * y[2:, 1:-1] + y[2:, 2:])
            n = lap.shape[0] // 16
            s = lap[:16 * n, :16 * n].reshape(n, 16, n, 16).mean((1, 3)) * math.sqrt(math.pi / 2) / 6
            m = y[1:16 * n + 1, 1:16 * n + 1].reshape(n, 16, n, 16).mean((1, 3))
            s = s[(m > 30) & (m < 215)]                       # black borders and burnt-out sky have no noise to see
            if s.size > 40:
                got.append(float(np.percentile(s, 20)))
    return float(np.median(got)) if got else 0.0


def measure_texture(src: Path, calib: DualCalib, t0: float, dur: float, *, swap: bool = False, moments: int = 8) -> np.ndarray:
    """How much more fine texture the front lens records than the rear one at the same places of the join:
    the logarithm of the ratio for 72 cells of the ring (5 degrees each, from azimuth 0), measured on up to
    ``moments`` key frames of the stretch ``t0`` ... ``t0 + dur``.

    Texture is the mean square of what a 4 px low-pass (on the X4's 2880 px frame) takes out, 88-92 degrees
    off the front lens, where both lenses see the same brightness.  Per cell the median over the moments,
    smoothed along the ring; not one number for the ring, because on the ski clip it is 1.2 on the snow and
    1.0 over all of it.  Cells with nothing to compare take their neighbours' value, faded to 0."""
    import cv2
    a, b = ("1", "0") if swap else ("0", "1")
    fc, rc = (calib.rear, calib.front) if swap else (calib.front, calib.rear)
    az = (np.arange(1440) + 0.5) * (2.0 * math.pi / 1440)
    th = np.radians(np.arange(88.0, 92.01, 0.25))
    ca, sa = np.cos(az)[:, None], np.sin(az)[:, None]
    grid, got = None, [[] for _ in range(72)]
    n = int(inspect(src).height or 0)
    every = max(1, math.ceil(dur / 0.6 / moments))              # the cameras write a key frame every 0.5-0.7 s
    pick = f"select=not(mod(n\\,{every})),format=gray"
    cmd = ["ffmpeg", "-v", "error", "-skip_frame", "nokey", "-noaccurate_seek", "-ss", f"{max(0.0, t0):.3f}",
           "-t", f"{max(0.1, dur):.3f}", "-i", str(src), "-filter_complex",
           f"[0:v:{a}]{pick}[a];[0:v:{b}]{pick}[b];[a][b]vstack[o]", "-map", "[o]", "-fps_mode", "passthrough",
           "-frames:v", str(moments), "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    for raw in _seam_frames(cmd, 2 * n * n):
        k = n / 2880.0
        if grid is None:
            grid = []
            for cal, sgn, ang in ((fc, 1.0, th), (rc, -1.0, math.pi - th)):
                st, ct = np.sin(ang)[None, :], np.cos(ang)[None, :]
                u, v, _ = lens_uv(cal, calib.crop_ratio, np.stack(np.broadcast_arrays(sgn * st * ca, -st * sa, ct), -1) @ np.array(cal.rot).T)
                ok = (u > 0.004) & (u < 0.996) & (v > 0.004) & (v < 0.996)
                grid.append(((u * n - 0.5).astype(np.float32), (v * n - 0.5).astype(np.float32), ok))
        e, y = [], []
        for img, (gx, gy, _) in zip(np.frombuffer(raw, np.uint8).reshape(2, n, n).astype(np.float32), grid):
            d = img - cv2.GaussianBlur(img, (0, 0), 4.0 * k)
            e.append(cv2.remap(cv2.GaussianBlur(np.minimum(d * d, 100.0), (0, 0), 4.0 * k), gx, gy, cv2.INTER_LINEAR))
            y.append(cv2.remap(cv2.GaussianBlur(img, (0, 0), 4.0 * k), gx, gy, cv2.INTER_LINEAR))
        good = grid[0][2] & grid[1][2] & (np.abs(y[0] - y[1]) < 12.0) & (np.minimum(*y) > 40.0) & (np.maximum(*y) < 225.0)
        for i in range(0, 1440, 20):
            g = good[i:i + 20]
            if g.mean() > 0.6:
                p, q = float(np.median(e[0][i:i + 20][g])), float(np.median(e[1][i:i + 20][g]))
                if min(p, q) > 0.05:
                    got[i // 20].append(0.5 * math.log(p / q))
    v = np.array([np.median(g) if g else 0.0 for g in got])
    n = np.array([float(len(g) > 0) for g in got])
    gap = np.abs((np.arange(72)[:, None] - np.arange(72)[None, :] + 36) % 72 - 36)
    w = np.exp(-0.5 * (gap / 2.0) ** 2)                         # sigma 10 degrees
    return (w @ (v * n)) / (w @ n + 0.3)


def denoise_strength(noise: float) -> float:
    """How strongly the guided clean-up has to work for that much noise."""
    return float(np.clip(0.35 + 0.15 * noise, 0.35, 1.3))


def lens_lines(td: Path, fix: LensFix, lens: int, src: str, out: str, *, lens_w: int, lens_h: int, maps: bytes | None,
               rate: str, ten: bool = False) -> list[str]:
    """Filter-graph lines that take the OpenCL lens stream ``[src]`` to ``[out]`` with the corrections made."""
    text = _LENS_CL
    for k, v in {"LW": str(lens_w), "LH": str(lens_h), "EXP_SPAN": f"{EXP_SPAN:.3f}", "OFF_SPAN": f"{OFF_SPAN:.3f}",
                 "REACH": "4", "WIDE": "14.0", "STRENGTH": f"{fix.defringe:.4f}",
                 "DUMMY": ""}.items():
        text = text.replace(f"@{k}@", v)
    cl = td / "lensfix.cl"
    # the tone map is P010 also where the picture is not
    cl.write_text(P010_CL + text)
    k = f"program_opencl=source={cl}:kernel="
    p = f"lx{lens}"
    lines, cur = [], src
    size = f"size={lens_w}x{lens_h}"
    if fix.defringe > 0.0:
        qw, qh = lens_w // 4, lens_h // 4
        nxt = out if maps is None else f"{p}d"
        lines += [
            f"[{cur}]split=2[{p}a][{p}b]",
            f"[{p}a]{k}fringe_dn:inputs=1:size={2 * qw}x{qh},hwdownload,{'format=p010le,' if ten else ''}format=nv12,extractplanes=y,split=3[{p}y][{p}u][{p}v]",
            f"[{p}y]pad={2 * qw}:{2 * qh}:0:0[{p}py]", f"[{p}u]crop={qw}:{qh}:0:0[{p}pu]",
            f"[{p}v]crop={qw}:{qh}:{qw}:0[{p}pv]",
            f"[{p}py][{p}pu][{p}pv]mergeplanes=0x001020:yuv420p,format=nv12,hwupload[{p}h]",
            f"[{p}b][{p}h]{k}defringe:inputs=2:{size}[{nxt}]"]
        cur = nxt
    if maps is not None:
        path = td / f"tone_{lens}.p010"
        path.write_bytes(maps)
        lines += [
            f"movie=filename={path}:format_name=rawvideo:format_opts=video_size={MAP}x{2 * MAP}\\\\:pixel_format=p010le"
            f"\\\\:framerate={rate},settb=expr={rate.split('/')[1]}/{rate.split('/')[0]},setpts=N,hwupload[{p}m]",
            f"[{cur}][{p}m]{k}lens_tone:inputs=2:{size}[{out}]"]
    return lines
