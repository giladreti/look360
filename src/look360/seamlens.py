"""What the two lenses show of the same directions: the ring they both see, frame by frame.

Used by the dense parallax solver and by the lens colour matching.  Along the seam the two lens
images are resampled into *strips*: azimuth around the ring against the angle off each lens' own
axis.  The lenses sit one behind the other, so a point nearer than the horizon moves along its
meridian only: a shift ``s`` (the same convention as :class:`look360.calib.SeamFlowSolution`) says
that the belt angle ``90 + e`` is found at ``90 + e + s`` in the front lens and ``90 - e + s`` in the
rear one.
"""
from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .calib import DualCalib, LensCalib, SeamFlowSolution, _seam_frames, project_lens_norm
from .media import inspect
from .util import LookError, hwaccel_input_args

N_AZ = 360                       # azimuth bins of the dense solution (1 degree)
TH_LO, TH_HI, TH_STEP = 82.0, 98.0, 0.125     # degrees off a lens' axis a strip covers
R_USABLE = 1424.0                # 2880-scale radius up to which a lens image is compared
S_MAX, S_STEP = 3.75, 0.125      # parallax candidates, degrees
S_CANDS = np.arange(-0.25, S_MAX + 1e-6, S_STEP)
E_SPAN = 1.25                    # belt angles compared: +- this around the seam ring


def lens_uv(cal: LensCalib, crop_ratio: float, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where rays in a lens' own axes (``[..., 3]``, z along the axis) land in its square (0..1, 0..1), and
    their angle off the axis (rad): :func:`look360.calib.project_lens_norm` for arrays.  A calibration may
    carry the file's own camera model (``LensCalib.model``) in place of the polynomial."""
    n = np.maximum(np.hypot(q[..., 0], q[..., 1]), 1e-9)
    th = np.arctan2(n, q[..., 2])
    crop_h = cal.ref_h * crop_ratio
    ex, ey = q[..., 0] / n, q[..., 1] / n
    model = getattr(cal, "model", None)
    if model:
        xi, fx, fy, k1, k2, k3, k4, p1, p2 = model
        m = np.sin(th) / (np.cos(th) + xi)
        x, y, r2 = m * ex, m * ey, m * m
        g = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)))
        ox = fx * (x * g + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x))
        oy = fy * (y * g + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y)
    else:
        u = th / (math.pi / 2)
        c0, c1, c2, c3 = cal.c
        r = cal.radius * u * (c0 + u * (c1 + u * (c2 + u * c3)))
        ox, oy = r * ex, r * ey
    return 0.5 + (cal.cx_off + ox) / crop_h, 0.5 + (cal.cy_off + oy) / crop_h, th


def lens_rays(cal: LensCalib, crop_ratio: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The way back: rays in the lens' own axes for places in its square (0..1), through the lens' radius
    curve (what a camera model has beside it, a few hundredths of a degree, is left out)."""
    crop_h = cal.ref_h * crop_ratio
    x, y = np.broadcast_arrays(x - 0.5 - cal.cx_off / crop_h, y - 0.5 - cal.cy_off / crop_h)
    th = np.linspace(0.0, math.pi * 0.62, 400)
    u, _, _ = lens_uv(cal, crop_ratio, np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], -1))
    r = u - 0.5 - cal.cx_off / crop_h
    k = int(np.argmax(r)) + 1
    rad = np.maximum(np.hypot(x, y), 1e-9)
    t = np.interp(rad, r[:k], th[:k])
    return np.stack([np.sin(t) * x / rad, np.sin(t) * y / rad, np.cos(t)], -1)


@functools.lru_cache(maxsize=8)
def _strip_lut(cal: LensCalib, crop_ratio: float, rear: bool, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel positions (x, y) of a lens' strip in a ``size`` x ``size`` lens frame, and which of them count."""
    ths = np.arange(TH_LO, TH_HI + 1e-6, TH_STEP)
    xy = np.zeros((2, N_AZ, len(ths)), np.float32)
    ok = np.zeros((N_AZ, len(ths)), bool)
    for i in range(N_AZ):
        az = (i + 0.5) * 2.0 * math.pi / N_AZ
        ca, sa = math.cos(az), math.sin(az)
        for j, td in enumerate(ths):
            t = math.radians(float(td))
            st, ct = math.sin(t), math.cos(t)
            # the ray at angle t off this lens' axis; the rear lens looks along -z
            v = (-st * ca, -st * sa, ct) if rear else (st * ca, -st * sa, ct)
            u, w, r = project_lens_norm(cal, *v, crop_ratio=crop_ratio)
            xy[0, i, j], xy[1, i, j] = u * size - 0.5, w * size - 0.5
            ok[i, j] = r <= R_USABLE and 0.004 < u < 0.996 and 0.004 < w < 0.996
    return xy[0], xy[1], ok


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x = np.clip(x, 0.0, w - 1.001)
    y = np.clip(y, 0.0, h - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = x - x0, y - y0
    i = y0 * w + x0
    f = img.ravel()
    return ((f[i] * (1 - fx) + f[i + 1] * fx) * (1 - fy) + (f[i + w] * (1 - fx) + f[i + w + 1] * fx) * fy)


def lens_frames(src: Path, t0: float, dur: float, fps: float | None, size: int, swap: bool = False):
    """The two lens images (front, rear) of a dual-stream file as ``(3, size, size)`` YCbCr arrays."""
    a, b = ("1", "0") if swap else ("0", "1")
    rate = f"fps={fps:.5f}," if fps else ""
    fc = (f"[0:v:{a}]{rate}scale={size}:{size}:flags=area:out_range=pc,format=yuv444p[a];"
          f"[0:v:{b}]{rate}scale={size}:{size}:flags=area:out_range=pc,format=yuv444p[b];[a][b]vstack[o]")
    cmd = (["ffmpeg", "-v", "error"] + hwaccel_input_args() + ["-ss", f"{max(0.0, t0):.6f}", "-t", f"{max(0.04, dur):.6f}",
           "-i", str(src), "-filter_complex", fc, "-map", "[o]", "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"])
    for buf in _seam_frames(cmd, size * size * 6):
        yield np.frombuffer(buf, np.uint8).reshape(3, 2, size, size).transpose(1, 0, 2, 3)


def strips(front: np.ndarray, rear: np.ndarray, calib: DualCalib, swap: bool = False):
    """``(F, R, okF, okR)`` for one plane of the two lens images."""
    size = front.shape[-1]
    fc, rc = (calib.rear, calib.front) if swap else (calib.front, calib.rear)
    fx, fy, fo = _strip_lut(fc, calib.crop_ratio, False, size)
    rx, ry, ro = _strip_lut(rc, calib.crop_ratio, True, size)
    return _bilinear(front.astype(np.float32), fx, fy), _bilinear(rear.astype(np.float32), rx, ry), fo, ro


def _ring_box(a: np.ndarray, r: int) -> np.ndarray:
    """Sum over +-r bins around the ring (axis 0)."""
    pad = np.concatenate([a[-r:], a, a[:r]], 0)
    c = np.cumsum(np.concatenate([np.zeros((1,) + a.shape[1:], a.dtype), pad], 0), 0)
    return c[2 * r + 1:] - c[:-(2 * r + 1)]


def pair_cost(F, R, okF, okR, *, r_az: int = 2, ring: np.ndarray | None = None,
              cands: np.ndarray = S_CANDS) -> tuple[np.ndarray, np.ndarray]:
    """``(1 - NCC, texture)`` per azimuth bin and parallax candidate, over windows of +-``r_az`` bins
    and +-``E_SPAN`` degrees around the seam (``ring``: its offset from 90 degrees per bin, or 90
    everywhere).  Candidates without enough of both lenses are NaN."""
    es = np.arange(-E_SPAN, E_SPAN + 1e-6, TH_STEP)
    base = (90.0 - TH_LO) / TH_STEP
    cost = np.full((N_AZ, len(cands)), np.nan, np.float32)
    tex = np.zeros((N_AZ, len(cands)), np.float32)
    if ring is not None:                     # turn every bin's strip so that its seam lies at 90 degrees
        q = np.round(ring / TH_STEP).astype(int)[:, None]
        i, j = np.arange(N_AZ)[:, None], np.arange(F.shape[1])[None]
        jf, jr = j + q, j - q
        okF = okF[i, np.clip(jf, 0, F.shape[1] - 1)] & (jf >= 0) & (jf < F.shape[1])
        okR = okR[i, np.clip(jr, 0, F.shape[1] - 1)] & (jr >= 0) & (jr < F.shape[1])
        F, R = F[i, np.clip(jf, 0, F.shape[1] - 1)], R[i, np.clip(jr, 0, F.shape[1] - 1)]
    for k, s in enumerate(cands):
        jf = np.round(base + (es + s) / TH_STEP).astype(int)
        jr = np.round(base + (-es + s) / TH_STEP).astype(int)
        keep = (jf >= 0) & (jf < F.shape[1]) & (jr >= 0) & (jr < F.shape[1])
        jf, jr = jf[keep], jr[keep]
        if len(jf) < 5:
            continue
        a, b = F[:, jf], R[:, jr]
        w = (okF[:, jf] & okR[:, jr]).astype(np.float32)
        S = lambda q: _ring_box((q * w).sum(1), r_az)                                # noqa: E731
        n = _ring_box(w.sum(1), r_az)
        nn = np.maximum(n, 1.0)
        ma, mb = S(a) / nn, S(b) / nn
        va, vb = S(a * a) / nn - ma * ma, S(b * b) / nn - mb * mb
        cv = S(a * b) / nn - ma * mb
        # 4 levels^2 of variance on both sides: flat sky matches everything equally instead of noise
        c = 1.0 - (cv + 4.0) / np.sqrt((np.maximum(va, 0) + 4.0) * (np.maximum(vb, 0) + 4.0))
        cost[:, k] = np.where(n >= 0.35 * (2 * r_az + 1) * len(es), c, np.nan)
        tex[:, k] = np.minimum(va, vb)
    return cost, tex


def ring_path(cost: np.ndarray, p1: float, p2: float) -> np.ndarray:
    """Cheapest closed path around the ring (semi-global matching's smoothness: ``p1`` for a step of
    one candidate, ``p2`` for any jump -- an object's edge), by two rounds of dynamic programming
    from every side; returns the aggregated costs."""
    n, m = cost.shape
    out = np.zeros_like(cost)
    for sgn in (1, -1):
        prev = cost[0 if sgn > 0 else n - 1].copy()
        for rnd in range(2):                                     # the second round starts from the first one's end
            for q in range(n):
                i = q if sgn > 0 else n - 1 - q
                lo = prev.min()
                best = np.minimum(prev, lo + p2)
                best[1:] = np.minimum(best[1:], prev[:-1] + p1)
                best[:-1] = np.minimum(best[:-1], prev[1:] + p1)
                prev = cost[i] + best - lo
                if rnd:
                    out[i] += prev
    return out - cost


@dataclass
class SeamLook:
    """What a look along the seam gives, one row per key (``fps`` of them a second from ``t0``)."""
    fps: float
    shifts: np.ndarray           # [keys, N_AZ] parallax, degrees
    diff: np.ndarray             # [keys, N_AZ, 3] rear - front at matching points: luma as the difference of log2
    #                              exponents (see _pair_diff), Cb and Cr in units of 1
    weight: np.ndarray           # [keys, N_AZ] how many matching points that rests on (0..1)
    delta: np.ndarray | None = None      # [keys, N_AZ] where to join (degrees from 90) and with which shift
    bend: np.ndarray | None = None       # (degrees), solved together (join_along)


def _pair_diff(f, r, okF, okR, s_deg, conf, ring=None):
    """Colour difference of the two lenses at the points that show the same thing."""
    es = np.arange(-E_SPAN, E_SPAN + 1e-6, 0.25)
    c0 = (90.0 - TH_LO) / TH_STEP
    q = np.zeros(N_AZ) if ring is None else ring
    i = np.arange(N_AZ)[:, None]
    jf = np.round(c0 + (es[None] + (q + s_deg)[:, None]) / TH_STEP).astype(int)
    jr = np.round(c0 + (-es[None] + (s_deg - q)[:, None]) / TH_STEP).astype(int)
    hi = okF.shape[1] - 1
    ok = (jf >= 0) & (jf <= hi) & (jr >= 0) & (jr <= hi)
    jf, jr = np.clip(jf, 0, hi), np.clip(jr, 0, hi)
    a = [p[i, jf] / 255.0 for p in f]
    b = [p[i, jr] / 255.0 for p in r]
    # both lenses see it, neither is black nor burnt out, and it is the same thing
    ok = ok & okF[i, jf] & okR[i, jr] & (np.minimum(a[0], b[0]) > 0.07) & (np.maximum(a[0], b[0]) < 0.93)
    n = ok.sum(1)
    w = np.where(n >= 4, n / len(es), 0.0) * conf
    nn = np.maximum(n, 1)
    ma, mb = (a[0] * ok).sum(1) / nn, (b[0] * ok).sum(1) / nn
    ma, mb = np.clip(ma, 0.05, 0.95), np.clip(mb, 0.05, 0.95)
    out = np.zeros((N_AZ, 3), np.float32)
    # a power curve y^e keeps black black and white white; e taking either lens to the middle of the two
    out[:, 0] = np.log2(np.log(ma) / np.log(mb))
    out[:, 1] = ((b[1] - a[1]) * ok).sum(1) / nn
    out[:, 2] = ((b[2] - a[2]) * ok).sum(1) / nn
    return out, w.astype(np.float32)


def look_at_seam(src: Path, calib: DualCalib, *, t0: float, dur: float, fps: float = 6.0, size: int = 720,
                 swap: bool = False, p1: float = 0.02, p2: float = 0.12, r_t: int = 1,
                 ring=None, progress=None, join: bool = False, far: np.ndarray | None = None) -> SeamLook:
    """Parallax per degree of azimuth and the lenses' colour difference along the seam.  ``ring(key)``
    gives the seam's offset from 90 degrees per bin (degrees)."""
    vols, frames, rings, joins = [], [], [], []
    for k, (f, r) in enumerate(lens_frames(src, t0, dur, fps, size, swap)):
        pl = [strips(f[c], r[c], calib, swap) for c in range(3)]
        if far is not None:
            pl = [_from_far(q, far) for q in pl]
        F, R, of, or_ = pl[0]
        q = ring(k) if ring is not None else None
        c, _ = pair_cost(F, R, of, or_, ring=q)
        c = np.where(np.isnan(c), 0.5, c) + 0.004 * np.abs(S_CANDS)[None]
        vols.append(c.astype(np.float32))
        rings.append(q)
        if join:
            joins.append(join_cost([x[0] for x in pl], [x[1] for x in pl], of, or_))
        frames.append(([p[0].astype(np.float32) for p in pl], [p[1].astype(np.float32) for p in pl], of, or_))
        if progress:
            progress(k + 1, max(k + 1, int(round(dur * fps))))
    if not vols:
        raise LookError(f"{Path(src).name}: no frames to match the lenses on")
    vols = np.stack(vols)
    n = len(vols)
    res = np.zeros((n, N_AZ), np.float32)
    diff, weight = np.zeros((n, N_AZ, 3), np.float32), np.zeros((n, N_AZ), np.float32)
    w = np.exp(-0.5 * (np.arange(-r_t, r_t + 1) / 0.8) ** 2)
    i = np.arange(N_AZ)
    for k in range(n):
        idx = np.clip(np.arange(k - r_t, k + r_t + 1), 0, n - 1)
        agg = ring_path(np.tensordot(w / w.sum(), vols[idx], 1), p1, p2)
        b = agg.argmin(1)
        l, c, h = agg[i, np.maximum(b - 1, 0)], agg[i, b], agg[i, np.minimum(b + 1, len(S_CANDS) - 1)]
        den = l - 2 * c + h
        sub = np.where((b > 0) & (b < len(S_CANDS) - 1) & (den > 1e-6), 0.5 * (l - h) / np.maximum(den, 1e-6), 0.0)
        res[k] = S_CANDS[b] + np.clip(sub, -0.5, 0.5) * S_STEP
        conf = np.clip((0.45 - vols[k][i, b]) / 0.3, 0.0, 1.0)            # 1 from a correlation of 0.85 up
        diff[k], weight[k] = _pair_diff(*frames[k], res[k], conf, rings[k])
    return SeamLook(fps, res, diff, weight, *(join_along(np.stack(joins)) if join else ()))


def dense_shifts(src, calib, **kw) -> np.ndarray:
    return look_at_seam(src, calib, **kw).shifts


def _flow_at(flow: SeamFlowSolution, rows: list[float], k: float) -> np.ndarray:
    """One frame's row of a seam table (radians), spread to ``N_AZ`` bins."""
    m = np.asarray(rows, np.float64).reshape(flow.n_keys, flow.n_bins)
    k = min(max(k, 0.0), flow.n_keys - 1.0)
    k0 = int(k)
    row = m[k0] + (m[min(k0 + 1, flow.n_keys - 1)] - m[k0]) * (k - k0)
    x = (np.arange(N_AZ) + 0.5) * flow.n_bins / N_AZ - 0.5
    return np.interp(x, np.arange(-1, flow.n_bins + 1), np.concatenate([row[-1:], row, row[:1]]))


FAR_CANDS = np.arange(-2.5, 3.01, 0.125)
FAR_NEGATIVE = -0.3
_FAR: dict = {}


def far_shift(src: Path, calib: DualCalib, duration: float, *, swap: bool = False, moments: int = 6) -> np.ndarray:
    """The shift (degrees, per degree of azimuth) at which the two lenses show *distant* things at one place.

    It should be 0, and nearly is (one X4: -0.1 degrees on the right, 0.4 on the left, in every clip, which changes
    nothing that can be seen) -- but in one clip it was -1.4 ... -0.8 all round with the old polynomial
    (the bare V6 model fits that clip), and everything far away stood there twice.  Measured once per file on a few moments along it; a
    tilt and a scale make a constant and one wave around the ring, so that is fitted.  **Only a negative one is used**:
    a near thing always lies at a positive shift, so a positive fit may be a rail or a rock beside the camera
    (believing it made such a clip worse), a negative one cannot be.  0 otherwise."""
    st = Path(src).stat()
    key = (str(Path(src).resolve()), st.st_size, st.st_mtime_ns, swap, calib.front, calib.rear, calib.crop_ratio)
    if key in _FAR:
        return _FAR[key]
    az, sh = [], []
    up = np.sin(np.radians(np.arange(N_AZ) + 0.5)) > -0.6                # not the stick, nor who holds it
    for k in range(moments):
        got = next(iter(lens_frames(src, duration * (k + 0.5) / moments, 0.04, None, 1440, swap)), None)
        if got is None:
            continue
        F, R, okF, okR = strips(got[0][0], got[1][0], calib, swap)
        c, tex = pair_cost(F, R, okF, okR, cands=FAR_CANDS)
        c = np.where(np.isnan(c), 9.0, c)
        i = c.argmin(1)
        best = c[np.arange(N_AZ), i]
        # a real match stands out from the other shifts (an edge along the shift matches everywhere)
        good = (best < 0.12) & (np.median(np.minimum(c, 1.0), 1) - best > 0.3) & (i > 0) & (i < len(FAR_CANDS) - 1)
        good &= up & (tex[np.arange(N_AZ), i] > 25.0)
        az += np.flatnonzero(good).tolist()
        sh += FAR_CANDS[i[good]].tolist()
    out = np.zeros(N_AZ)
    if len(sh) >= 60:
        x, y = np.radians(np.array(az) + 0.5), np.array(sh)
        A = np.stack([np.ones_like(x), np.cos(x), np.sin(x)], 1)
        near = [np.count_nonzero(np.abs(y - v) < 0.3) for v in y]
        fit = np.array([np.median(y[np.abs(y - y[int(np.argmax(near))]) < 0.3]), 0.0, 0.0])
        for width in (0.8, 0.6, 0.45, 0.35, 0.3, 0.3):
            r = y - A @ fit
            w = np.clip(1.0 - (r / width) ** 2, 0.0, None) ** 2
            # held by a weak pull towards no wave: a clip may have matches on one side only
            fit = np.linalg.solve(A.T @ (A * w[:, None]) + np.diag([0.0, 3.0, 3.0]), A.T @ (w * y))
        if w.sum() >= max(30.0, 0.15 * len(y)) and np.hypot(fit[1], fit[2]) < 1.0 and fit[0] < FAR_NEGATIVE:
            t = np.radians(np.arange(N_AZ) + 0.5)
            out = fit[0] + fit[1] * np.cos(t) + fit[2] * np.sin(t)
    _FAR[key] = out
    return out


_ALIGNED: dict = {}
ALIGN_STEP = 0.05                # degrees between the samples the lenses are matched on
ALIGN_LIKE = 0.75                # likeness (NCC) from which a match counts


def lens_offsets(src: Path, calib: DualCalib, duration: float, *, swap: bool = False, moments: int = 6) -> np.ndarray:
    """``[n, 3]``: azimuth (rad), and how far apart (degrees) the rear lens shows what the front one shows there, across
    the join (away from the front lens' axis) and along it.  Patches of 10 x 6 degrees every 10 degrees of azimuth, at
    the file's own resolution, on key frames along the clip."""
    import cv2
    n = int(inspect(src).height or 0)
    fc, rc = (calib.rear, calib.front) if swap else (calib.front, calib.rear)
    a, b = ("1", "0") if swap else ("0", "1")
    per = round(1.0 / ALIGN_STEP)
    th = np.radians(90.0 + (np.arange(12 * per + 1) - 6 * per) * ALIGN_STEP)
    az = np.radians(np.arange(360 * per) * ALIGN_STEP)
    t, p = np.meshgrid(th, az, indexing="ij")
    ray = np.stack([np.sin(t) * np.cos(p), -np.sin(t) * np.sin(p), np.cos(t)], -1)
    at = []
    for cal, turn in ((fc, (1.0, 1.0, 1.0)), (rc, (-1.0, 1.0, -1.0))):       # the rear lens looks along -z
        u, v, _ = lens_uv(cal, calib.crop_ratio, (ray * np.array(turn)) @ np.array(cal.rot).T)
        at.append(((u * n - 0.5).astype(np.float32), (v * n - 0.5).astype(np.float32)))
    out = []
    for k in range(moments):
        cmd = ["ffmpeg", "-v", "error", "-skip_frame", "nokey", "-noaccurate_seek", "-ss", f"{duration * (k + 0.5) / moments:.3f}",
               "-i", str(src), "-filter_complex", f"[0:v:{a}]format=gray[a];[0:v:{b}]format=gray[b];[a][b]vstack[o]",
               "-map", "[o]", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        for raw in _seam_frames(cmd, 2 * n * n):
            two = []
            for img, (x, y) in zip(np.frombuffer(raw, np.uint8).reshape(2, n, n), at):
                g = cv2.remap(img, x, y, cv2.INTER_CUBIC).astype(np.float32)
                g = cv2.GaussianBlur(g, (0, 0), 2) - cv2.GaussianBlur(g, (0, 0), 16)
                two.append(np.concatenate([g[:, -8 * per:], g, g[:, :8 * per]], 1))
            for deg in range(0, 360, 10):
                c = (deg + 8) * per
                patch = two[0][3 * per:-3 * per, c - 5 * per:c + 5 * per]
                if patch.std() < 1.2:
                    continue
                m = cv2.matchTemplate(two[1][:, c - 8 * per:c + 8 * per], patch, cv2.TM_CCOEFF_NORMED)
                _, like, _, (x, y) = cv2.minMaxLoc(m)
                if like > ALIGN_LIKE and 0 < x < m.shape[1] - 1 and 0 < y < m.shape[0] - 1:
                    out.append((math.radians(deg), y * ALIGN_STEP - 3.0, x * ALIGN_STEP - 3.0))
    return np.array(out, float).reshape(-1, 3)


def align_turn(off: np.ndarray) -> tuple[float, float, float]:
    """The small turn (rad, about x, y, z) of the rear lens that takes away what :func:`lens_offsets` found; the even
    part across the join stays for the seam solver.

    Along the join a near thing shows no parallax, so a common offset there is the lenses' own.  Across it ground that
    is always near looks like a tilt; but it moves things one way only (towards the front lens' axis, below the camera).
    A tilt is believed only when the lower side goes the other way and one wave round the ring explains all of it."""
    if len(off) < 16 or len(np.unique(off[:, 0])) < 9:
        return 0.0, 0.0, 0.0
    az, across, along = off.T
    d = float(np.median(along))
    if np.median(np.abs(along - d)) > 0.08 or abs(d) > 0.6:
        return 0.0, 0.0, 0.0
    A = np.stack([np.cos(az), np.sin(az), np.ones_like(az)], 1)
    keep = np.abs(across - np.median(across)) < 0.8
    for _ in range(4):
        q = np.linalg.lstsq(A[keep], across[keep], rcond=None)[0]
        e = np.abs(across - A @ q)
        keep = e < max(0.08, 2.5 * np.median(e))
    tilt = keep.mean() > 0.75 and np.sqrt(np.mean(e[keep] ** 2)) < 0.06 and q[1] < 0.0 and np.hypot(q[0], q[1]) < 0.6
    x, y = (float(q[1]), float(q[0])) if tilt else (0.0, 0.0)
    if max(abs(d), math.hypot(x, y)) < 0.04:                     # as good as the matching: left as the file has it
        return 0.0, 0.0, 0.0
    return math.radians(x), math.radians(y), -math.radians(d)


def aligned(src: Path, calib: DualCalib, duration: float, *, swap: bool = False) -> DualCalib:
    """The calibration with the rear lens turned to where the footage shows it (once per file and process)."""
    st = Path(src).stat()
    key = (str(Path(src).resolve()), st.st_size, st.st_mtime_ns, swap, calib.front, calib.rear, calib.crop_ratio)
    if key not in _ALIGNED:
        _ALIGNED[key] = align_turn(lens_offsets(src, calib, duration, swap=swap))
    w = np.array(_ALIGNED[key])
    a = float(np.linalg.norm(w))
    if a == 0.0:
        return calib
    x, y, z = w / a
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    R = np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K
    F = np.diag([-1.0, 1.0, -1.0])
    lens = calib.front if swap else calib.rear
    rot = tuple(tuple(float(v) for v in row) for row in np.array(lens.rot) @ F @ R @ F)
    lens = dataclasses.replace(lens, rot=rot)
    return dataclasses.replace(calib, **{"front" if swap else "rear": lens})


def _from_far(strip, far: np.ndarray):
    """Strips read from a clip's own distant alignment (:func:`far_shift`): what is far lies at shift 0."""
    F, R, okF, okR = strip
    w = F.shape[1]
    j = np.arange(w)[None] + np.round(far / TH_STEP).astype(int)[:, None]
    inside = (j >= 0) & (j < w)
    j, i = np.clip(j, 0, w - 1), np.arange(N_AZ)[:, None]
    return F[i, j], R[i, j], okF[i, j] & inside, okR[i, j] & inside


def look_along(flow: SeamFlowSolution, src: Path, calib: DualCalib, *, t0: float, fps: float, swap: bool = False,
               progress=None, join: bool = False, far: np.ndarray | None = None) -> SeamLook:
    """:func:`look_at_seam` at the keys of a seam solution (first key at ``t0``), along its seam."""
    kfps = fps / flow.key_step_frames
    return look_at_seam(src, calib, t0=t0, dur=flow.n_keys / kfps, fps=kfps, swap=swap, progress=progress, join=join, far=far,
                        ring=lambda k: np.degrees(_flow_at(flow, flow.seam_delta_rad, float(k))))


def seam_residual(F, R, okF, okR, s_deg: np.ndarray, e_deg: float = 1.0) -> np.ndarray:
    """How differently the two lenses show the seam (+-``e_deg``) under the shifts ``s_deg`` (one per
    azimuth bin): per bin the mean absolute luma difference once each lens' own mean is taken out."""
    es = np.arange(-e_deg, e_deg + 1e-6, TH_STEP)
    base = (90.0 - TH_LO) / TH_STEP
    i = np.arange(N_AZ)[:, None]

    def rd(A, ok, j):
        j = np.clip(j, 0, A.shape[1] - 1.001)
        j0 = j.astype(int)
        f = j - j0
        return A[i, j0] * (1 - f) + A[i, j0 + 1] * f, ok[i, j0] & ok[i, j0 + 1]

    a, oa = rd(F, okF, base + (es[None] + s_deg[:, None]) / TH_STEP)
    b, ob = rd(R, okR, base + (-es[None] + s_deg[:, None]) / TH_STEP)
    w = (oa & ob).astype(np.float32)
    n = w.sum(1)
    ma, mb = (a * w).sum(1) / np.maximum(n, 1), (b * w).sum(1) / np.maximum(n, 1)
    d = (np.abs((a - ma[:, None]) - (b - mb[:, None])) * w).sum(1) / np.maximum(n, 1)
    return np.where(n >= 0.6 * len(es), d, np.nan)


# ---- where to join, and with which shift: decided together ----------------------------------------
JOIN_DELTAS = np.arange(-5.0, 5.01, 0.5)        # seam offsets from 90 degrees (the blend reads the lenses to about 95)
JOIN_SHIFTS = np.arange(-0.25, 3.76, 0.25)      # parallax shifts
JOIN_E = np.arange(-0.6, 0.61, 0.3)             # belt angles compared: only what the join itself shows
JOIN_BEND = 0.1                                 # price of a degree of shift (grey levels): where nothing says which,
#                                 the shift stays what it was beside it.  At 3.0 it fell to 0 on every plain wall
#                                 and rose again at the next edge, which bent the lines there
JOIN_OFF = 0.15                                 # ... of a degree away from the middle of the overlap
JOIN_EDGE = 0.25                                # ... of joining across an edge rather than on something even
JOIN_DD, JOIN_DS = 0.9, 20.0     # ... of a step of delta / shift from one degree of azimuth to the next (a shift that
#                                 changes fast puts a kink into straight lines)
JOIN_CROSS = 0.5                 # ... and of what a sideways step runs through: the mismatch there, per degree of azimuth
JOIN_BAD = 60.0
JOIN_RIM = 1.5                                  # degrees either side of the seam that both lenses have to show


JOIN_CLEAN = 94.0                               # degrees off its axis to which a lens has no tint (measured on plain sky)
JOIN_TINT = 3.0                                 # price of a degree of cross-fade beyond that: it shows in plain sky
                                                # only, where nothing else has a say; near things may outbid it


def join_cost(planes_f, planes_r, okF, okR) -> np.ndarray:
    """``[N_AZ, deltas, shifts]``: how badly the two lenses join in each direction, for a seam at ``delta``
    with a shift ``s`` -- the difference (luma and colour) right at the seam, without an even offset between the
    lenses (the blend takes that up), and what the choice costs the picture."""
    d, s, e = JOIN_DELTAS[:, None, None], JOIN_SHIFTS[None, :, None], JOIN_E[None, None, :]
    base = (90.0 - TH_LO) / TH_STEP
    w = okF.shape[1]
    jf = np.round(base + (d + e + s) / TH_STEP).astype(int)
    jr = np.round(base + (-d - e + s) / TH_STEP).astype(int)
    inside = (jf >= 0) & (jf < w) & (jr >= 0) & (jr < w)
    jf, jr = np.clip(jf, 0, w - 1), np.clip(jr, 0, w - 1)
    ok = (okF[:, jf] & okR[:, jr] & inside[None]).mean(-1)
    for q in (-JOIN_RIM, JOIN_RIM):              # the cross-fade itself must stay off both rims
        kf = np.round(base + (d + q + s)[..., 0] / TH_STEP).astype(int)
        kr = np.round(base + (-d - q + s)[..., 0] / TH_STEP).astype(int)
        for k, o in ((kf, okF), (kr, okR)):
            ok *= o[:, np.clip(k, 0, w - 1)] & (k < w)[None]
    ok = _ring_box(ok.reshape(N_AZ, -1).astype(np.float32), 1).reshape(ok.shape) / 3.0
    cost = np.zeros(ok.shape, np.float32)
    for c, weight in ((0, 1.0), (1, 0.8), (2, 0.8)):
        a, b = planes_f[c][:, jf].astype(np.float32), planes_r[c][:, jr].astype(np.float32)
        q = a - b
        off = _ring_box(q.mean(-1).reshape(N_AZ, -1), 5).reshape(ok.shape) / 11.0
        off = np.clip(off, -14.0, 14.0)
        r = np.abs(q - off[..., None]).mean(-1)
        if c == 0:
            r = r + JOIN_EDGE * 0.5 * (np.abs(np.diff(a, axis=-1)).mean(-1) + np.abs(np.diff(b, axis=-1)).mean(-1))
        cost += weight * _ring_box(r.reshape(N_AZ, -1), 1).reshape(ok.shape) / 3.0
    cost += JOIN_BEND * np.abs(JOIN_SHIFTS)[None, None] + JOIN_OFF * np.abs(JOIN_DELTAS)[None, :, None]
    out = np.maximum(np.abs(JOIN_DELTAS)[:, None] + JOIN_SHIFTS[None] + JOIN_RIM - (JOIN_CLEAN - 90.0), 0.0)
    cost += JOIN_TINT * out[None]
    return np.where(ok > 0.9, np.minimum(cost, JOIN_BAD), JOIN_BAD).astype(np.float32)


def _spread(c: np.ndarray, axis: int, step: float) -> np.ndarray:
    """``min over j of c[j] + step * |i - j|`` along an axis."""
    c = np.moveaxis(c.copy(), axis, 0)
    for i in range(1, len(c)):
        np.minimum(c[i], c[i - 1] + step, out=c[i])
    for i in range(len(c) - 2, -1, -1):
        np.minimum(c[i], c[i + 1] + step, out=c[i])
    return np.moveaxis(c, 0, axis)


def join_path(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cheapest way round the ring for each key of ``cost`` (``[keys, N_AZ, deltas, shifts]``):
    ``(delta, shift)`` in degrees, ``[keys, N_AZ]``.  It starts overhead, where there is mostly sky, and goes a
    quarter further than once round, so that the end meets the start."""
    nk, _, nd, ns = cost.shape
    # A step sideways pays for what it runs through, like the seam itself.  At a fixed price it jumped from one
    # side of a thing that only one lens sees there to the other, and the thing ended in the air.
    bias = JOIN_BEND * np.abs(JOIN_SHIFTS)[None] + JOIN_OFF * np.abs(JOIN_DELTAS)[:, None]
    miss = np.maximum(cost - bias, 0.0)
    step = (JOIN_DD + JOIN_CROSS * 0.5 * (miss[:, :, 1:] + miss[:, :, :-1])).astype(np.float32)      # delta n -> n + 1
    way = np.concatenate([np.zeros((nk, N_AZ, 1, ns), np.float32), np.cumsum(step, 2)], 2)
    k = np.arange(nk)
    order = [(90 + i) % N_AZ for i in range(N_AZ + 90)]
    dp = np.empty((len(order), nk, nd, ns), np.float32)
    dp[0] = cost[:, order[0]]
    for i, az in enumerate(order[1:], 1):
        p, g = dp[i - 1].copy(), step[:, az]
        for m in range(1, nd):
            np.minimum(p[:, m], p[:, m - 1] + g[:, m - 1], out=p[:, m])
        for m in range(nd - 2, -1, -1):
            np.minimum(p[:, m], p[:, m + 1] + g[:, m], out=p[:, m])
        dp[i] = _spread(p, 2, JOIN_DS) + cost[:, az]
        dp[i] -= dp[i].min((1, 2), keepdims=True)
    at = dp[-1].reshape(nk, -1).argmin(1)
    delta, shift = np.zeros((nk, N_AZ)), np.zeros((nk, N_AZ))
    gs = np.arange(ns)[None, None, :]
    for i in range(len(order) - 1, -1, -1):
        m, j = at // ns, at % ns
        if i >= 90:                              # the first quarter is walked again at the end
            delta[k, order[i]], shift[k, order[i]] = JOIN_DELTAS[m], JOIN_SHIFTS[j]
        if i:
            w = way[:, order[i]]
            move = np.abs(w - w[k, m][:, None, :]) + JOIN_DS * np.abs(gs - j[:, None, None])
            at = (dp[i - 1] + move).reshape(nk, -1).argmin(1)
    return delta, shift


def _ring_smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    r = int(3 * sigma + 1)
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    pad = np.concatenate([a[:, -r:], a, a[:, :r]], 1)
    return sum(w * pad[:, i:i + a.shape[1]] for i, w in enumerate(g / g.sum()))


def join_along(costs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seam offset and shift per key and degree from the keys' costs: each key is solved on what its neighbours in
    time say too, so that the seam does not jump between two ways that are about as good."""
    n = len(costs)
    delta, shift = np.zeros((n, N_AZ)), np.zeros((n, N_AZ))
    w = np.exp(-0.5 * (np.arange(-2, 3) / 1.0) ** 2)
    w /= w.sum()
    for a in range(0, n, 24):
        ks = np.arange(a, min(n, a + 24))
        agg = sum(q * costs[np.clip(ks + o, 0, n - 1)] for q, o in zip(w, range(-2, 3)))
        delta[ks], shift[ks] = join_path(agg)
    t = lambda m: sum(q * m[np.clip(np.arange(n) + o, 0, n - 1)] for q, o in zip(w, range(-2, 3)))     # noqa: E731
    return _ring_smooth(t(delta), 1.5), _ring_smooth(t(shift), 4.0)


def join_flow(flow: SeamFlowSolution, delta: np.ndarray, shift: np.ndarray, far: np.ndarray) -> SeamFlowSolution:
    """The seam solution with position and shift from :func:`join_along`; around the stick, where the lenses
    have nothing in common to match, the seam stays what it was."""
    n = flow.n_keys
    k = np.clip(np.arange(n), 0, len(delta) - 1)
    old_d = np.stack([_flow_at(flow, flow.seam_delta_rad, float(i)) for i in range(n)])
    old_s = np.stack([_flow_at(flow, flow.shifts_rad, float(i)) for i in range(n)])
    az = np.radians((np.arange(N_AZ) + 0.5) * 360.0 / N_AZ)
    m = np.clip((np.sin(az) + 0.84) / 0.10, 0.0, 1.0)[None]              # 0 around the stick, 1 elsewhere
    d = np.radians(delta[k]) * m + old_d * (1 - m)
    s = np.radians(far)[None] + np.radians(shift[k]) * m + np.maximum(0.0, old_s - math.radians(0.15)) * (1 - m)
    return dataclasses.replace(flow, n_bins=N_AZ, shifts_rad=s.ravel().tolist(), seam_delta_rad=d.ravel().tolist())
