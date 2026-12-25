"""Bidirectional overlap registration for X4 and X4 Air video in air.

The left map is stream 1 (look360 rear), the right map is stream 0 (front).
All flow is in pixels of a tangent belt. Coordinates on that belt must never
be added to fisheye UVs or interpreted as per-lens angular offsets.
"""
from __future__ import annotations

import math
import pickle
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .calib import DualCalib, _model_radius, parse_insv_calibration, raw_frames
from .gyro import keyframe_seek_plan, video_frame_index
from .media import inspect, paired_proxy
from .util import LookError, stage_progress

try:
    from . import _dis_native
except ImportError:  # Source tree or installation without a C compiler
    _dis_native = None

W, H = 60, 1080
MW, MH = 200, 100
STEP = 400 / (H - 1)
SCALE = 1 / math.radians(STEP)
PATCH, STRIDE = 8, 3
GW, GH = (W//2 - PATCH)//STRIDE + 1, (H//2 - PATCH)//STRIDE + 1
Y_LIMIT = np.float32(.7407) / np.float32(400 / H)
# The orientation-specific, half-scale histogram spans 159 bins of 0.1 px.
BINS = 159
BIN_SCALE = 10

# Half field of view, angular cutoff, radial polynomial for the mask.
_X4, _AIR = "Insta360 X4", "Insta360 X4 Air"
_PROFILES = {
    (_X4, "bare"): (100, 98, (0., .02249, -5.79e-5, 1.932e-6, -1.295e-8)),
    (_X4, "standard"): (95, 96, (0., .02264, -4.94e-5, 1.811e-6, -1.228e-8)),
    (_X4, "premium"): (95, 96, (0., .02279, -4.871e-5, 1.795e-6, -1.235e-8)),
    (_X4, "mixed"): (95, 93, (0., .02270, -4.905e-5, 1.803e-6, -1.232e-8)),
    (_AIR, "bare"): (100, 98, (0., .023200178479423714, -2.6527512394617657e-5,
                               1.2910990660481257e-6, -1.0421589669384779e-8)),
    (_AIR, "standard"): (97.5, 96, (0., .02347874251877121, -2.7674053581301105e-5,
                                   1.3785975546613045e-6, -1.1205771662550173e-8)),
}
# Bearing in the rotated sensor quadrant and corresponding angle off axis.
_CONTOURS = (
    ((0, 13, 18, 24, 28, 37, 45, 53.5, 57, 61, 70),
     (91.3, 91.3, 93.25, 94.5, 95.5, 96.5, 96.5, 96.5, 97.5, 98.5, 99.5)),
    ((0, 10, 15, 18, 23, 30, 31), (91.5, 91.5, 92, 93.5, 95.25, 97, 97.5)),
)


def supported(calib: DualCalib | None) -> bool:
    """Whether DIS knows this camera with this lens guard."""
    return bool(calib and (calib.camera, calib.lens_guard) in _PROFILES and calib.rear.v6 and calib.front.v6)


def calibration(insv: Path, guard: str = "auto") -> DualCalib | None:
    """The optics DIS works with: it has no use for the legacy calibration and looks for the guard instead."""
    return parse_insv_calibration(insv, "auto" if guard == "legacy" else guard)


def usable(insv: Path, guard: str = "auto") -> bool:
    """Whether a clip in air can be stitched with DIS: what decides where it is the default."""
    try:
        return inspect(insv).kind == "dual2" and supported(calibration(insv, guard))
    except (LookError, OSError):
        return False


def lens_mask(profile, side, size, cx, cy, radius):
    """Soft visibility in sensor space. Calibration values are in cropped sensor pixels."""
    fov, cutoff, poly = _PROFILES[profile]
    ratio = np.float32(800 / size)
    x, y = int(cy) * ratio, int(size - cx) * ratio
    scale = radius * ratio / np.polynomial.polynomial.polyval(fov, poly)
    r = np.float32(scale * np.polynomial.polynomial.polyval(cutoff, poly))
    mask = np.zeros((800, 800), np.uint8)
    cv2.circle(mask, (int(x), int(y)), int(r), 255, -1)
    lo, hi = max(0, int(y - .9396926*r)), min(800, int(y + .9396926*r))
    # The right-hand edge before rotating the mask back is the camera bottom.
    dy = np.abs(np.arange(lo, hi, dtype=np.float32)[:, None] - y)
    dx = np.arange(401, 800, dtype=np.float32) - x
    bearing = np.degrees(np.arctan2(dy, np.abs(dx)))
    knots, angles = _CONTOURS[side]
    off = np.interp(bearing, knots, angles, right=cutoff)
    limit = np.polynomial.polynomial.polyval(off, poly) * scale
    mask[lo:hi, 401:][np.hypot(dx, dy) > limit] = 0
    mask = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)
    mask[[0, -1], :] = 0
    mask[:, [0, -1]] = 0
    return np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 5) / np.float32(4.1), 1)


def sample(src, xy, check_uv=False):
    """Bilinear lookup at pixel coordinates, including non-quantized subpixel weights."""
    if _dis_native is not None and src.dtype == xy.dtype == np.float32:
        a = src.reshape(*src.shape[:2], -1)
        buf = _dis_native.sample(np.ascontiguousarray(a), np.ascontiguousarray(xy), check_uv)
        return np.frombuffer(buf, np.float32).reshape(len(xy), *src.shape[2:])
    xy = np.clip(xy, 0, np.array(src.shape[1::-1], np.float32) - 1)
    ij = xy.astype(np.int32)
    x, y = ij.T
    u, v = np.minimum(ij + 1, np.array(src.shape[1::-1], np.int32) - 1).T
    f, g = (xy - ij.astype(np.float32)).T
    if src.ndim == 3:
        f, g = f[:, None], g[:, None]
    a, b, c, d = src[y, x], src[y, u], src[v, x], src[v, u]
    out = (1-g)*((1-f)*a + f*b) + g*((1-f)*c + f*d)
    if check_uv:
        out[np.minimum(np.minimum(a, b), np.minimum(c, d))[:, 0] < 1e-8] = 0
    return out


def close_ring(flow):
    """Join the duplicate rows on either side of -180 degrees, in place."""
    step = np.float32(STEP)
    for i in range(int(19/step), int(21/step)):
        angle = np.float32(i)*step - 200
        j = int((angle + 360 + 200)/step)
        w = np.clip(abs(angle + 181) * .5, 0, 1)
        flow[i] = flow[j] = flow[i]*w + flow[j]*(1-w)


def warp(base, lens_belt, q, own, incoming, active):
    """Pull a lens map along the flow *into* this lens, weighted by the opposite lens."""
    xy = q + (1 - own[active, None]) * sample(incoming, q)
    uv = sample(lens_belt, xy, check_uv=True)
    result = base.copy()
    result[active] = np.where((uv > 1e-8).all(axis=1, keepdims=True), uv, base[active])
    return result


def straighten_bottom(alpha):
    """Remove isolated islands in the lower cap and make each fractional run linear."""
    for row in alpha[int(.8 * len(alpha)) + 1:]:
        zeros = np.flatnonzero(row == 0)
        if zeros.size:
            row[zeros[0]:zeros[-1]] = 0
        mid = len(row)//2
        left = np.flatnonzero(row[:mid+1] == 1)
        right = np.flatnonzero(row[mid:] == 1) + mid
        if left.size and right.size and left[-1] < right[0]:
            row[:left[-1]] = 1
            row[right[0]:] = 1
        hard = (row == 0) | (row == 1)
        if not hard.any():
            continue
        edges = np.flatnonzero(hard[1:] != hard[:-1])
        if not hard[0]:
            edges = np.r_[-1, edges]
        if not hard[-1]:
            edges = np.r_[edges, len(row)-1]
        for i, j in edges.reshape(-1, 2):
            a, b = max(0, i), min(len(row)-1, j+1)
            if row[a] != row[b]:
                row[a:b+1] = np.linspace(row[a], row[b], b+1-a, dtype=np.float32)


def refine_alpha(maps, template, masks, index=None):
    """Normalize the two visibility-weighted template alphas, preserving double holes."""
    if index is not None:
        # The next column wraps across the meridian. The last row clamps at the pole.
        support = index | np.roll(index, -1, axis=1)
        support[:-1] |= support[1:]
        template = tuple(np.where(support & (1 << k), a, 0) for k, a in enumerate(template))
    # In the normal renderer the index is implicit in the template. Every nonzero
    # entry supplies its own flag, so the footprint cannot exclude that lens.
    weights = []
    for k, a in enumerate(template):
        use = (a > 0) & (a < 1)
        weight = a.copy()
        weight[use] *= sample(masks[k], maps[k][use]*800)
        weights.append(weight)
    total = weights[0] + weights[1]
    fallback = template[0].copy()
    if index is not None:
        original = template[0] + template[1]
        np.divide(fallback, original, out=fallback, where=original > 0)
    alpha = np.divide(weights[0], total, out=fallback, where=total > 0)
    straighten_bottom(alpha)
    return alpha


def sphere():
    """Angles in SDK lens order. The two edges of the equirectangular grid wrap in longitude."""
    lon = np.arange(MW) * (2*np.pi/MW)
    lat = np.linspace(np.pi/2, -np.pi/2, MH)[:, None]
    x = np.sin(lon) * np.cos(lat)
    z = np.cos(lon) * np.cos(lat)
    y = np.broadcast_to(np.sin(lat), x.shape)
    rays = np.stack((x, y, z), -1)
    angle = np.degrees(np.arcsin(z))
    weights = np.clip(.5 + angle/16, 0, 1).astype(np.float32)
    active = (weights > 0) & (weights < 1)
    phi = np.degrees(np.arctan2(x[active], y[active]))
    phi[phi >= 180] -= 360
    u = (W-1)/2 - np.tan(np.radians(angle[active]))*SCALE
    q = np.stack((u, (phi+200)/STEP), -1).astype(np.float32)
    return rays, weights, active, q


def belt():
    phi = np.radians(np.linspace(-200, 200, H))[:, None]
    theta = np.arctan((np.arange(W)-(W-1)/2)/SCALE)
    return np.stack((np.sin(phi)*np.cos(theta), np.cos(phi)*np.cos(theta),
                     np.broadcast_to(-np.sin(theta), (H, W))), -1)


def template_alpha(rays, yaw, pitch, roll):
    # First lens rotation in the file is expressed in the turned sensor frame.
    a, b = math.radians(yaw), math.radians(pitch)
    t = math.radians(roll - 90)
    x, y = -math.sin(b)*math.cos(a), -math.sin(a)
    normal = (x*math.cos(t)+y*math.sin(t), y*math.cos(t)-x*math.sin(t), math.cos(b)*math.cos(a))
    t = np.degrees(np.arcsin(np.clip(rays @ normal, -1, 1)))
    alpha = np.clip(.5 + t/6, 0, 1).astype(np.float32)
    alpha[0], alpha[-1] = alpha[1], alpha[-2]
    return alpha, 1-alpha


class PatchMedian:
    """Three-sample causal histogram median of horizontal half-resolution shifts."""

    def __init__(self, reverse):
        self.origin = np.float32(-Y_LIMIT/2 if reverse else Y_LIMIT/2)
        self.scale = np.float32(BIN_SCALE if reverse else -BIN_SCALE)
        self.history = np.full((3, GH, GW), BINS, np.int16)

    def apply(self, x):
        # The bin order changes with direction. With two entries choose the lower BIN.
        bins = np.trunc((x-self.origin)*self.scale).astype(np.int16)
        ok = (bins >= 0) & (bins < BINS)
        a, b, c = self.history
        np.copyto(a, b, where=ok)
        np.copyto(b, c, where=ok)
        np.copyto(c, bins, where=ok)
        mid = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
        med = np.where(a == BINS, np.minimum(b, c), mid)
        return np.where(ok, med.astype(np.float32)/self.scale + self.origin, x)


def _motion_window():
    y, x = np.ogrid[:H, :W]
    top, bottom = np.maximum(0, y-10)+1, np.minimum(H-1, y+10)+1
    left, right = np.maximum(0, x-6)+1, np.minimum(W-1, x+6)+1
    threshold = ((bottom-top)*(right-left)*np.float32(.2)).astype(np.int32)
    return threshold


_WINDOW = _motion_window()


def motion_mask(pair, previous):
    """Keep isolated changes as 1 and strong motion as 255 until after downscaling."""
    diff = np.maximum(cv2.absdiff(pair[0], previous[0]), cv2.absdiff(pair[1], previous[1]))
    flag = (diff >= 10).astype(np.uint8)
    # SDK integral rectangles exclude the lower bound, even at the top and left edges.
    votes = flag.copy()
    votes[0] = votes[:, 0] = 0
    count = cv2.boxFilter(votes, cv2.CV_16U, (12, 20), anchor=(5, 9),
                          normalize=False, borderType=cv2.BORDER_CONSTANT)
    flag[count >= _WINDOW] = 255
    return cv2.resize(flag, (W//2, H//2), interpolation=cv2.INTER_LINEAR)


def _cover(n):
    """Contiguous patch indices covering each pixel. Hold the last patch at the far edge."""
    pos = np.arange(n, dtype=np.int32)
    last = (n-PATCH)//STRIDE
    lo = np.minimum(np.maximum(0, (pos-PATCH)//STRIDE+1), last)
    hi = np.minimum(pos//STRIDE, last)
    return np.repeat(pos, hi-lo+1), (lo[:, None] + np.arange(3, dtype=np.int32))[np.arange(3) <= (hi-lo)[:, None]]


def _neighbors():
    y, r = _cover(H//2)
    x, c = _cover(W//2)
    idx = (y[:, None]*(W//2) + x).ravel()
    patches = (r[:, None]*GW + c).ravel()
    # Bucket by destination once, keeping row-major patch order inside each bucket.
    order = np.argsort(idx, kind="stable")
    dest = idx[order]
    return (dest, patches[order], (dest % (W//2)).astype(np.float32), (dest // (W//2)).astype(np.float32))


_DEST, _PATCH_ID, _PX, _PY = _neighbors()


def densify(first, second, sx, sy):
    """Vote for each half-size pixel with every overlapping 8x8 patch, using luma residual."""
    if _dis_native is not None:
        buf = _dis_native.dense(np.ascontiguousarray(first), np.ascontiguousarray(second),
                                np.ascontiguousarray(sx, np.float32), np.ascontiguousarray(sy, np.float32))
        return np.frombuffer(buf, np.float32).reshape(H//2, W//2, 2)
    x = sx.ravel()[_PATCH_ID]
    y = sy.ravel()[_PATCH_ID]
    u = np.clip(_PX + x, 0, W//2 - 1.001)
    v = np.clip(_PY + y, 0, H//2 - 1.001)
    i, j = u.astype(np.int32), v.astype(np.int32)
    f, g = u-i.astype(np.float32), v-j.astype(np.float32)
    k = j*(W//2)+i
    s = second.ravel()
    estimate = ((s[k+W//2]*(g*(1-f)) + s[k+W//2+1]*(f*g)) + s[k+1]*(f*(1-g))) + s[k]*((1-f)*(1-g))
    weight = 1 / np.maximum(1, np.abs(estimate-first.ravel()[_DEST]))
    total = np.bincount(_DEST, weight)

    def average(values):
        return (np.bincount(_DEST, weight*values)/total).astype(np.float32).reshape(H//2, W//2)

    return cv2.merge((average(x), average(y)))


def update_dense(dense, previous=None, motion=None):
    if previous is not None:
        mixed = cv2.addWeighted(dense, .02, previous, .98, 0)
        cv2.copyTo(dense, motion, mixed)
        dense = mixed
    full = cv2.resize(dense, (W, H), interpolation=cv2.INTER_LINEAR) * 2
    close_ring(full)
    return dense, full


class Direction:
    """Independent OpenCV patch estimator, followed by the X4 level-0 post-processing."""

    def __init__(self, reverse):
        self.median = PatchMedian(reverse)
        self.previous = None
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis.setPatchSize(PATCH)
        self.dis.setPatchStride(STRIDE)
        self.dis.setFinestScale(1)
        self.dis.setGradientDescentIterations(12)
        self.dis.setVariationalRefinementIterations(0)
        self.dis.setUseMeanNormalization(True)
        self.dis.setUseSpatialPropagation(True)
        # OpenCV exposes the final field, not the private inverse-search patch array.
        j, i = np.indices((GH, GW), dtype=np.float32)
        self.centers = cv2.merge((2*STRIDE*i + PATCH-.5, 2*STRIDE*j + PATCH-.5))

    def solve(self, a, b, motion):
        # DIS overwrites an initial flow passed as its third argument.
        seed = self.previous.copy() if self.previous is not None else None
        field = self.dis.calc(a, b, seed)
        grid = cv2.remap(field, self.centers, None, cv2.INTER_LINEAR)*.5
        # Reject an out-of-range proposal as a pair. Saturating it to the bounds
        # produces persistent false shifts along the black lens rims. OpenCV has no
        # access to FDS's inner-loop fallback, so retain the preceding patch seed.
        sx, sy = grid[:, :, 0], grid[:, :, 1]
        bins = (sx - self.median.origin) * self.median.scale
        reject = (bins < 0) | (bins >= BINS) | (np.abs(sy) >= Y_LIMIT/4)
        if self.previous is None:
            grid[reject] = 0
        else:
            prior = cv2.remap(self.previous, self.centers, None, cv2.INTER_LINEAR)*.5
            grid[reject] = prior[reject]
        first = cv2.resize(a, (W//2, H//2))
        second = cv2.resize(b, (W//2, H//2))
        dense = densify(first, second, self.median.apply(sx), sy)
        prev = None if self.previous is None else cv2.resize(self.previous, (W//2, H//2))*.5
        _, self.previous = update_dense(dense, prev, motion)
        return self.previous


def _project(rays, lens, crop, side):
    d = rays * ((1, -1, 1) if side == 0 else (-1, -1, -1))
    rx, ry, rz = np.moveaxis(d @ np.asarray(lens.rot).T, -1, 0)
    xi, fx, fy, k1, k2, k3, k4, p1, p2 = lens.model
    k5, p3, p4, s1, s2, s3, s4 = lens.v6
    x, y = rx/(rz + xi), ry/(rz + xi)
    q = x*x + y*y
    g = 1 + q*(k1 + q*(k2 + q*(k3 + q*(k4 + q*k5))))
    px, py = p1 + q*p3, p2 + q*p4
    u = x*g + px*(q + 2*x*x) + 2*py*x*y + q*(s1 + q*s3)
    v = y*g + py*(q + 2*y*y) + 2*px*x*y + q*(s2 + q*s4)
    uv = np.stack((lens.cx_off + .5 + fx*u, lens.cy_off + .5 + fy*v), -1)
    uv = (.5 + uv/(lens.ref_h*crop)).astype(np.float32)
    uv[rz < math.cos(math.radians(105))] = 0
    return uv


class Stitcher:
    """Per-shot state. Only the previous belts, fields and three patch grids survive a frame."""

    def __init__(self, calib: DualCalib, size: int, shift: float = 0.):
        """``size``: the lens pictures :meth:`frame` gets, ``shift``: how far they lie right of and below the original."""
        profile = (calib.camera, calib.lens_guard)
        if not supported(calib):
            raise LookError("DIS needs an X4 or X4 Air with V6 calibration and a resolved lens guard. "
                            "If auto detection failed, specify the guard used during recording.")
        rays, alpha, self.active, self.q = sphere()
        self.weights = (alpha, 1-alpha)
        self.template = template_alpha(rays, calib.rear.yaw, calib.rear.pitch, calib.rear.roll)
        self.base, self.belts, self.masks, self.remaps = [], [], [], []
        line = belt()
        for k, lens in enumerate((calib.rear, calib.front)):
            crop = lens.ref_h*calib.crop_ratio
            fov = _PROFILES[profile][0]
            radius = _model_radius(lens.model, math.radians(fov))*(1 + lens.model[2]/lens.model[1])*.5
            mask = lens_mask(profile, k, crop, crop/2+lens.cx_off, crop/2+lens.cy_off, radius)
            self.masks.append(mask)
            self.base.append(_project(rays, lens, calib.crop_ratio, k))
            uv = _project(line, lens, calib.crop_ratio, k)
            self.belts.append(uv)
            self.remaps.append(cv2.convertMaps(uv*size - np.float32(.5-shift), None, cv2.CV_16SC2))
        self.directions = (Direction(False), Direction(True))
        self.previous = None

    def state(self) -> bytes:
        """What the next frame's solution depends on, to go on from later (:meth:`resume`)."""
        return pickle.dumps((self.previous, [(d.previous, d.median) for d in self.directions]))

    def resume(self, state: bytes) -> None:
        self.previous, sides = pickle.loads(state)
        for d, (field, median) in zip(self.directions, sides):
            d.previous, d.median = field, median

    def frame(self, frames, worker=None):
        pair = tuple(cv2.GaussianBlur(cv2.remap(frame, *lut, cv2.INTER_LINEAR,
                                                borderMode=cv2.BORDER_REPLICATE), (5, 5), .8)
                     for frame, lut in zip(frames, self.remaps))
        motion = motion_mask(pair, self.previous) if self.previous is not None else None

        def solve(i):
            d = self.directions[i]
            # On startup the SDK runs three successive solves on the same pair.
            for _ in range(3 if self.previous is None else 1):
                flow = d.solve(pair[i], pair[1-i], motion)
            return flow

        if worker is None:
            flows = (solve(0), solve(1))
        else:
            future = worker.submit(solve, 1)
            flows = (solve(0), future.result())
        self.previous = pair
        maps = [warp(self.base[i], self.belts[i], self.q, self.weights[i], flows[1-i], self.active)
                for i in (0, 1)]
        alpha = refine_alpha(maps, self.template, self.masks)
        return maps[0]-self.base[0], maps[1]-self.base[1], alpha


# One extra column repeats the first meridian for linear OpenCL sampling. Keep the
# map in both NV12 planes because program_opencl dispatches them separately.
MAP_W, MAP_H = 2*(MW+1), 10*MH


def pack(rear, front, alpha):
    values = np.empty((5, MH, MW+1), np.float32)
    values[0, :, :MW] = alpha*65535
    values[1:3, :, :MW] = rear.transpose(2, 0, 1)*262144 + 32768
    values[3:, :, :MW] = front.transpose(2, 0, 1)*262144 + 32768
    values[:, :, MW] = values[:, :, 0]
    codes = np.clip(np.rint(values), 0, 65535).astype(">u2").view(np.uint8).reshape(-1, MW+1, 2)
    buf = np.empty((MAP_H*3//2, MAP_W), np.uint8)
    buf[:MAP_H//2] = codes.transpose(0, 2, 1).reshape(-1, MAP_W)
    buf[MAP_H//2:MAP_H] = 0
    buf[MAP_H:] = codes.reshape(-1, MAP_W)
    return buf


def _proxy(src):
    """Use only a same-capture, side-by-side LRV with exactly matching presentation times."""
    other = paired_proxy(src)
    if other is None and src.stem.endswith("-trim"):
        # Camera-aware trimming keeps the common suffix on the INSV and LRV.
        stamp, sep, tail = src.stem.removeprefix("VID_").partition("_00_")
        if sep:
            other = src.with_name(f"LRV_{stamp}_01_{tail}.lrv")
    if other and other.is_file():
        try:
            info = inspect(other)
            if info.kind == "dfisheye" and video_frame_index(src)[0] == video_frame_index(other)[0]:
                return other, info.height
        except (OSError, LookError, ValueError):
            pass
    return None, 1080


def corner_shift(size: int, full: int) -> float:
    """How far the camera's small copy lies right of and below the full lens picture, in its own pixels.

    The camera shrinks a picture by lining up the first pixels and not the outer edges. 0.36 px of 832 on an
    X4 and 0.39 on an X4 Air are half a belt pixel between the two lenses, 6 px of a 4K view."""
    return .5 - .5*size/full


def small_copy(calib: DualCalib, size: int, full: int) -> DualCalib:
    """The calibration for a picture that is itself taken from the camera's small copy."""
    def moved(lens):
        by = corner_shift(size, full)/size * lens.ref_h*calib.crop_ratio
        return replace(lens, cx_off=lens.cx_off + by, cy_off=lens.cy_off + by)
    return replace(calib, front=moved(calib.front), rear=moved(calib.rear))


def _stitcher(src, calib, proxy, size):
    return Stitcher(calib, size, corner_shift(size, inspect(src).height) if proxy else 0.)


def _lens_pairs(src, seek, skip, count, proxy, size):
    """The luma of both lenses (rear, front), frame by frame, as small squares."""
    window = f"trim=start_frame={skip}:end_frame={skip+count}"
    if proxy:
        graph = f"[0:v:0]{window},format=gray[o]"
    else:
        # The GPU can stall on two simultaneous 8K hardware decoder sessions.
        # Not fast_bilinear: its picture lies 0.65 px to the left.
        window += f",scale={size}:{size}:flags=bilinear,format=gray"
        graph = f"[0:v:1]{window}[r];[0:v:0]{window}[f];[r][f]vstack[o]"
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-ss", f"{seek:.6f}", "-i", str(proxy or src),
           "-filter_complex_threads", "1", "-filter_complex", graph, "-map", "[o]", "-frames:v", str(count),
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    for frame in raw_frames(cmd, 2*size*size):
        a = np.frombuffer(frame, np.uint8)
        yield a.reshape(size, 2, size).transpose(1, 0, 2) if proxy else a.reshape(2, size, size)


def _write_maps(path, src, calib, seek, skip, count, quiet, proxy, size):
    stitch = _stitcher(src, calib, proxy, size)
    sparse = path.is_file() or not path.exists()          # a pipe has to be given the empty rows as well
    n = 0
    progress = stage_progress(f"DIS overlap ({(proxy or src).name})", show=not quiet, unit=" frames")
    with path.open("wb") as fp, progress as tell, ThreadPoolExecutor(1) as worker:
        for n, frames in enumerate(_lens_pairs(src, seek, skip, count, proxy, size), 1):
            data = pack(*stitch.frame(frames, worker))
            if sparse:
                fp.write(data[:MAP_H//2])
                fp.seek(MAP_W * (MAP_H//2), 1)
                fp.write(data[MAP_H:])
            else:
                fp.write(data)
            tell(n, count)
    return n


def write_maps(path: Path, src: Path, calib: DualCalib, seek: float, skip: int, count: int, quiet: bool):
    """Compute each source frame once, including for variable speeds and GPU retries."""
    proxy, size = _proxy(src)
    if proxy is not None:
        try:
            if _write_maps(path, src, calib, seek, skip, count, quiet, proxy, size) == count:
                return
        except subprocess.CalledProcessError:
            pass
        if not quiet:
            print("  DIS proxy decode incomplete, restarting from the original lens streams")
    try:
        n = _write_maps(path, src, calib, seek, skip, count, quiet, None, 1080)
    except subprocess.CalledProcessError as exc:
        raise LookError(f"DIS could not decode the lenses of {src.name}") from exc
    if n != count:
        raise LookError(f"DIS got {n} lens pairs for {count} output frames")


class Track:
    """The maps of single frames as a render from frame ``first`` on has them.

    The filters look back (a still direction keeps 98% of its last flow), so the map of a frame depends on
    where its shot begins: solved from the 30 frames before it alone, single places of an X4 clip lay 34 px of
    3840 beside the render's.  The state is therefore kept every ``EVERY`` frames, in files under ``folder``,
    and a frame goes on from the last one before it.  :meth:`fill` walks through the shot once to leave them."""

    EVERY, NEAR, WARM = 90, 90, 30

    def __init__(self, insv: Path, calib: DualCalib, first: int, folder: Path):
        self.insv, self.calib, self.first, self.folder = insv, calib, first, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.pts, self.keys = video_frame_index(insv)
        self.proxy, self.size = _proxy(insv)
        self.states: dict[int, Path] = {}                 # frame -> the state before it
        self.lock = threading.Lock()
        self.stop = False

    def _from(self, f: int) -> tuple[int, Path | None]:
        with self.lock:
            k = max((k for k in self.states if k <= f), default=None)
            return (self.first, None) if k is None else (k, self.states[k])

    def exact(self, f: int) -> bool:
        """Is the frame's own solution near enough to work out while somebody waits?"""
        return f - self._from(f)[0] <= self.NEAR

    def _run(self, a: int, b: int, state: Path | None, keep: bool, halt=lambda: False):
        """Frames ``a`` to ``b``; returns the last map, or None where the clip ended or ``halt`` said so."""
        proxy, size = self.proxy, self.size
        stitch = _stitcher(self.insv, self.calib, proxy, size)
        if state is not None:
            stitch.resume(state.read_bytes())
        seek, skip = keyframe_seek_plan(self.pts, self.keys, a)
        f, maps = a - 1, None
        with ThreadPoolExecutor(1) as worker:
            for f, frames in enumerate(_lens_pairs(self.insv, seek, skip, b - a + 1, proxy, size), a):
                maps = stitch.frame(frames, worker)
                nxt = f + 1
                if keep and (nxt - self.first) % self.EVERY == 0 and nxt not in self.states:
                    path = self.folder / f"{self.first}_{nxt}.state"
                    part = path.with_suffix(f".{threading.get_ident()}")     # fill() and a paused frame may meet here
                    part.write_bytes(stitch.state())
                    part.replace(path)
                    with self.lock:
                        self.states[nxt] = path
                if halt():
                    return None
        return pack(*maps) if f == b else None

    def map(self, f: int) -> tuple[bytes, bool]:
        """Frame ``f``'s map as the kernel reads it, and whether it is the render's own."""
        f = max(self.first, f)
        for _ in range(2):
            a, state = self._from(f)
            exact = f - a <= self.NEAR
            if not exact:
                a, state = max(self.first, f - self.WARM), None
            try:
                got = self._run(a, f, state, keep=exact)
            except subprocess.CalledProcessError:
                got = None
            if got is not None:
                return got.tobytes(), exact
            if self.proxy is None:
                break
            with self.lock:                               # the small copy does not decode: the lens streams, like a render
                self.proxy, self.size, self.states = None, 1080, {}
        raise LookError(f"DIS could not decode the lenses of {self.insv.name}")

    def fill(self, last: int) -> None:
        """Leave a state every ``EVERY`` frames up to frame ``last`` (100 frames a second from the small copy)."""
        a, state = self._from(last)
        if last - a >= self.EVERY:
            try:
                self._run(a, last, state, keep=True, halt=lambda: self.stop)
            except subprocess.CalledProcessError:
                pass                                      # a paused frame will say so
