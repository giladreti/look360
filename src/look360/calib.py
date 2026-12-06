"""Insta360 X4 factory optical calibration (Record 0x0101), bilateral 1D epipolar
parallax flow, circular Viterbi optimal-seam carving, and adaptive dive-case
refraction.

Parses the per-unit dual-fisheye polynomial calibration embedded in every
Insta360 ``.insv`` trailer (``Record 0x0101``, ``132096`` format: per-lens
radius, principal point ``(cx, cy)``, 3D extrinsic ``(yaw, pitch, roll)``,
physical lens baseline ``tz ≈ 31.6 mm``, and 4-term radial distortion
polynomial ``c0..c3``).

For each video clip, solves:
1. Optional dive-case air<->water refraction scaling ``rad_scales[k]``
   (``dive_case="on"`` plus explicit per-segment ``water_segments``; no
   automatic detection).
2. A bilateral (edge-preserving) spatio-temporally smooth 1D radial epipolar
   parallax shift ``s(t, phi)`` along the 90-degree seam ring (aligning
   close-range subjects like faces at 30 cm without sky-zero dilution).
3. A circular Viterbi dynamic-programming optimal seam contour
   ``theta_seam(t, phi)`` inside ``[86 deg, 94 deg]`` that actively routes
   around faces, glasses, and high-contrast edges into low-error background
   regions while avoiding the outer chromatic-aberration lens rim.
4. Temporally smooth per-frame YUV color/exposure gains along the seam.
"""
from __future__ import annotations

import functools
import json
import math
import re
import struct
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

from .gyro import INSV_MAGIC, Mat3, matmul, matvec
from .media import MediaInfo, inspect, paired_proxy
from .util import hwaccel_input_args

# Empirical ratio between full 6000px sensor height in Record 0x0101 and the
# active square crop encoded into X4 5.7K/LRV dual-fisheye video streams
# (calibrated to sub-pixel horizon alignment: r(90°) ≈ 1347 px on 2880×2880).
DEFAULT_CROP_RATIO = 6260.0 / 6000.0

# Nominal bare-lens X4 FOV corresponding to rad_scale = 1.0 (r(90°) ≈ 1352 px).
FACTORY_REF_FOV = 190.0

# Insta360 X4 Invisible Dive Case refraction (calibrated on real dive-case footage from underwater
# sunbeam vanishing-point geometry: every crepuscular beam must be a great circle through the
# antisolar point, whose direction is known independently from the in-air sun position + gyro +
# Snell's law).
#
# In air (n=1.0) the dome magnifies only slightly: the true mapping is lens angle = 1.03 x true
# angle (fitted by requiring the sun to keep one gyro-stabilised world direction across ~160
# frames at image radii 500..1235 px).  But in air each lens also sees the dive case's own
# hardware from ~84 deg outwards, so a geometrically true air stitch shows a dark blob on the seam
# or needs a ~13 deg temporal fill that looks worse than it helps on fast-moving surface water.
# ``DEFAULT_DIVE_AIR_FOV = 209`` is therefore a deliberate *seam-closing* scale (lens angle =
# 0.909 x true angle, rim capped at ``DIVE_AIR_RIM``): it hides the hardware wedge by joining the
# two lenses at their ~82-deg circles, at the cost of ~9% angular compression in air.
#
# Underwater (n=1.34) the dome magnifies: a ray at true angle ``theta`` from the lens axis lands
# at the lens angle ``alpha`` solving ``theta = alpha / S + C * alpha**3`` with
# ``S = 190 / DEFAULT_DIVE_WATER_FOV`` and ``C = DEFAULT_DIVE_WATER_CUBIC``.  The usable image
# circle (r <= ~1446 px; further out the dome-aperture penumbra turns violet) then ends at only
# ~82 deg from each lens axis (~81 deg at the four cardinal square-sensor edges): the two lenses
# DO NOT overlap underwater and leave a 16-19 deg blind band around the 90-deg seam that no blend
# can recover.  The stitcher bridges its tone from the current frame's own lens edges and takes
# the objects inside it from gyro-registered neighbouring frames (see ``stitch.dive_filter_graph``).
DEFAULT_DIVE_AIR_FOV = 209.0
DEFAULT_DIVE_WATER_FOV = 169.6
DEFAULT_DIVE_WATER_CUBIC = -0.0152
DIVE_WATER_INDEX = 1.34
DIVE_LUT_N = 361               # lens-angle LUT samples over true angle [0, 180] deg (0.5 deg step)
DIVE_AIR_RIM = 1290.0          # px (2880 grid): beyond this the case hardware shows in air
DIVE_WATER_RIM = 1446.0        # px: beyond this the underwater dome-aperture penumbra turns violet
DIVE_ALPHA_CAP = 1.95          # rad; lens angles beyond this are far outside any image circle
N_COL_BINS = 36  # 10-deg azimuth bins for smooth 1D Poisson YUV seam boundary equalization

_CALIB_132096_RE = re.compile(rb"2_[0-9._-]+_132096")


def _r_x(deg: float) -> Mat3:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def _r_y(deg: float) -> Mat3:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _r_z(deg: float) -> Mat3:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


@dataclass(frozen=True)
class LensCalib:
    radius: float          # Nominal 90-degree radius in ref_h sensor pixels
    cx_off: float          # Principal point X offset from sensor half-center (sensor px)
    cy_off: float          # Principal point Y offset from sensor center (sensor px)
    yaw: float             # Extrinsic yaw (deg)
    pitch: float           # Extrinsic pitch (deg)
    roll: float            # Extrinsic roll (deg, ~90.0 on X4)
    c: tuple[float, float, float, float]  # Radial polynomial c0*u + c1*u^2 + c2*u^3 + c3*u^4
    ref_w: float
    ref_h: float
    rot: Mat3              # Precomputed 3x3 extrinsic rotation matrix


@dataclass(frozen=True)
class DualCalib:
    front: LensCalib       # Front lens = stream 0 (.insv) / right half (.lrv)
    rear: LensCalib        # Rear lens  = stream 1 (.insv) / left half (.lrv)
    baseline_m: float      # Physical lens separation |tz| in meters (~0.0316 m on X4)
    crop_ratio: float = DEFAULT_CROP_RATIO


def _make_lens(fields: list[float], half_center_x: float) -> LensCalib:
    r_val, cx, cy, yaw, pitch, roll = fields[0:6]
    c = (fields[9], fields[10], fields[11], fields[12])
    ref_w, ref_h = fields[13], fields[14]
    rot = matmul(matmul(_r_z(-(roll - 90.0)), _r_x(-pitch)), _r_y(yaw))
    return LensCalib(
        radius=r_val,
        cx_off=cx - half_center_x,
        cy_off=cy - ref_h * 0.5,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
        c=c,
        ref_w=ref_w,
        ref_h=ref_h,
        rot=rot,
    )


@functools.lru_cache(maxsize=16)
def _parse_calib_cached(resolved_path: str, mtime_ns: int) -> DualCalib | None:
    del mtime_ns
    path = Path(resolved_path)
    try:
        sz = path.stat().st_size
        if sz < 128:
            return None
        with path.open("rb") as f:
            f.seek(sz - 72)
            footer = f.read(72)
            if len(footer) != 72 or footer[40:72] != INSV_MAGIC:
                return None
            extra_size = struct.unpack("<I", footer[32:36])[0]
            if extra_size < 78 or extra_size > sz:
                return None
            start_meta = sz - extra_size
            f.seek(sz - 78)
            rec_id, rec_len = struct.unpack("<HI", f.read(6))
            if rec_id != 0 or rec_len < 10 or rec_len > extra_size - 78:
                # No record directory: a photo (.insp) chains its records backwards from the footer,
                # each followed by its id and length.  Record 0x0101 is the same there.
                data, pos = b"", sz - 72
                while pos - 6 > start_meta:
                    f.seek(pos - 6)
                    rid, rlen = struct.unpack("<HI", f.read(6))
                    if rlen <= 0 or pos - 6 - rlen < start_meta:
                        break
                    if rid == 0x0101:
                        f.seek(pos - 6 - rlen)
                        data = f.read(rlen)
                        break
                    pos -= 6 + rlen
                if not data:
                    return None
            else:
                f.seek(sz - 78 - rec_len)
                tbl = f.read(rec_len)
                r101 = None
                for off in range(0, len(tbl) - 9, 10):
                    rid, rlen, roff = struct.unpack("<HII", tbl[off:off + 10])
                    if rid == 0x0101 and 0 < rlen <= extra_size:
                        r101 = (rlen, roff)
                        break
                if r101 is None:
                    return None
                f.seek(start_meta + r101[1])
                data = f.read(r101[0])
    except OSError:
        return None

    m = _CALIB_132096_RE.search(data)
    if not m:
        return None
    parts = m.group(0).decode("ascii").split("_")
    if len(parts) != 34 or parts[0] != "2" or parts[-1] != "132096":
        return None
    try:
        l0_vals = [float(x) for x in parts[1:17]]
        l1_vals = [float(x) for x in parts[17:33]]
    except ValueError:
        return None

    # In Insta360's 16000x6000 canvas, block 0 (left half, cx~4000) is Rear (stream 1),
    # and block 1 (right half, cx~12000) is Front (stream 0).
    ref_w = l0_vals[13]
    rear = _make_lens(l0_vals, ref_w * 0.25)
    front = _make_lens(l1_vals, ref_w * 0.75)
    baseline_m = abs(l1_vals[8] - l0_vals[8])
    return DualCalib(front=front, rear=rear, baseline_m=baseline_m)


def parse_insv_calibration(insv_path: Path) -> DualCalib | None:
    """Read factory dual-lens optical calibration from an Insta360 ``.insv`` file."""
    p = Path(insv_path)
    if not p.is_file():
        return None
    try:
        st = p.stat()
    except OSError:
        return None
    return _parse_calib_cached(str(p.resolve()), st.st_mtime_ns)


def project_lens_norm(
    lens: LensCalib,
    vx: float,
    vy: float,
    vz: float,
    *,
    crop_ratio: float = DEFAULT_CROP_RATIO,
    d_theta: float = 0.0,
    rad_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Project local lens ray ``(vx, vy, vz)`` to normalized ``(u, v)`` in ``[0, 1]`` and 2880-scale radius."""
    rx, ry, rz = matvec(lens.rot, (vx, vy, vz))
    th = max(0.0, min(math.pi * 0.56, math.acos(max(-1.0, min(1.0, rz))) * rad_scale + d_theta))
    u_t = th / (math.pi * 0.5)
    c0, c1, c2, c3 = lens.c
    rf = u_t * (c0 + u_t * (c1 + u_t * (c2 + u_t * c3)))
    crop_h = lens.ref_h * crop_ratio
    rad_sensor = lens.radius * rf
    rad_norm = rad_sensor / crop_h
    n = math.hypot(rx, ry) or 1.0
    u = 0.5 + (lens.cx_off / crop_h) + rad_norm * (rx / n)
    v = 0.5 + (lens.cy_off / crop_h) + rad_norm * (ry / n)
    rad_2880 = rad_norm * 2880.0
    return u, v, rad_2880


@dataclass
class SeamFlowSolution:
    n_keys: int
    n_bins: int
    key_step_frames: float
    # Flat row-major [n_keys * n_bins]: radial epipolar parallax shift in radians
    shifts_rad: list[float]
    # Flat row-major [n_keys * n_bins]: optimal seam offset delta from 90 deg in radians
    seam_delta_rad: list[float]
    # Flat row-major [n_keys * n_col_bins * 3]: azimuth-local Poisson (dy_norm, du_norm, dv_norm) in [0..1] units
    color_gains: list[float]
    n_col_bins: int = N_COL_BINS
    # Per-keyframe dive-case refraction scale (1.0 for bare lens; ~1.056 underwater; ~0.909 air dome)
    rad_scales: list[float] = field(default_factory=list)
    water_probs: list[float] = field(default_factory=list)
    dive_case_active: bool = False
    submerged_frac: float = 0.0


def seam_row(flow: SeamFlowSolution, key_pos: float) -> tuple[list[float], list[float]]:
    """The seam parameters at key position ``key_pos`` (in keys, fractional) of a solution: parallax
    shift and seam offset per azimuth bin, interpolated between the two keys as the kernels do."""
    n = flow.n_bins
    kf = min(max(float(key_pos), 0.0), flow.n_keys - 1.0)
    k0 = int(kf)
    k1 = min(k0 + 1, flow.n_keys - 1)
    t = kf - k0
    a, b = k0 * n, k1 * n
    return ([flow.shifts_rad[a + i] * (1.0 - t) + flow.shifts_rad[b + i] * t for i in range(n)],
            [flow.seam_delta_rad[a + i] * (1.0 - t) + flow.seam_delta_rad[b + i] * t for i in range(n)])


def seam_flow_slice(flow: SeamFlowSolution, k0: int, k1: int) -> SeamFlowSolution:
    """Keys ``k0`` .. ``k1`` (exclusive) of a solution as a solution of their own (seam geometry only)."""
    k0 = max(0, min(flow.n_keys - 1, int(k0)))
    k1 = max(k0 + 1, min(flow.n_keys, int(k1)))
    n = flow.n_bins
    return SeamFlowSolution(
        n_keys=k1 - k0, n_bins=n, key_step_frames=flow.key_step_frames,
        shifts_rad=flow.shifts_rad[k0 * n:k1 * n], seam_delta_rad=flow.seam_delta_rad[k0 * n:k1 * n],
        color_gains=[], n_col_bins=flow.n_col_bins,
        rad_scales=flow.rad_scales[k0:k1] or [1.0] * (k1 - k0), water_probs=flow.water_probs[k0:k1] or [0.0] * (k1 - k0))


def save_seam_flow(flow: SeamFlowSolution, path: Path, src: Path) -> None:
    """Keep the seam geometry of a whole-clip solution next to the proxies, to stitch single frames
    of that clip later without solving again (:func:`load_seam_flow`)."""
    st = src.stat()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps({
        "version": 1, "source": src.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
        "n_keys": flow.n_keys, "n_bins": flow.n_bins, "key_step_frames": flow.key_step_frames,
        "shifts_rad": [round(v, 6) for v in flow.shifts_rad],
        "seam_delta_rad": [round(v, 6) for v in flow.seam_delta_rad]}, separators=(",", ":")))
    tmp.replace(path)


def load_seam_flow(path: Path, src: Path) -> SeamFlowSolution | None:
    """The solution saved by :func:`save_seam_flow`, or ``None`` when there is none for this file."""
    try:
        d = json.loads(path.read_text())
        st = src.stat()
        if d.get("version") != 1 or d.get("size") != st.st_size or d.get("mtime_ns") != st.st_mtime_ns:
            return None
        n_keys, n_bins = int(d["n_keys"]), int(d["n_bins"])
        if len(d["shifts_rad"]) != n_keys * n_bins or len(d["seam_delta_rad"]) != n_keys * n_bins:
            return None
        return SeamFlowSolution(n_keys=n_keys, n_bins=n_bins, key_step_frames=float(d["key_step_frames"]),
                                shifts_rad=d["shifts_rad"], seam_delta_rad=d["seam_delta_rad"], color_gains=[],
                                rad_scales=[1.0] * n_keys, water_probs=[0.0] * n_keys)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def steady_seam_flow(flow: SeamFlowSolution, fps: float, seconds: float) -> SeamFlowSolution:
    """The seam solution with its geometry (parallax shift, seam position) held steady over time.

    The solver follows the scene key by key (sigma 0.15 s), which is what a subject walking through
    the seam needs -- but next to something close that stays on the seam (the body of whoever carries
    the camera) it keeps flipping between matching that and matching the background: shifts of
    0.5-2 deg that come and go within a second, and at 4K every degree is 25-35 px of scenery being
    squeezed and released beside the seam.  ``seconds`` is the time constant the geometry may
    follow (running median over +-``seconds``, then a Gaussian of sigma ``seconds`` / 2);
    ``math.inf`` freezes it at each azimuth bin's median over the whole solution: a seam that does
    not move at all, exact for everything far away.
    """
    n_keys, n_bins = flow.n_keys, flow.n_bins
    if n_keys < 3 or seconds <= 0.0:
        return flow
    key_s = flow.key_step_frames / max(1.0, fps)

    def steady(values: list[float]) -> list[float]:
        out = [0.0] * (n_keys * n_bins)
        if math.isinf(seconds):
            for b in range(n_bins):
                col = sorted(values[k * n_bins + b] for k in range(n_keys))
                med = col[n_keys // 2]
                for k in range(n_keys):
                    out[k * n_bins + b] = med
            return out
        half = max(1, round(seconds / key_s))
        sig = max(0.5, 0.5 * seconds / key_s)
        rad = int(math.ceil(3.0 * sig))
        wts = [math.exp(-0.5 * (d / sig) ** 2) for d in range(rad + 1)]
        for b in range(n_bins):
            col = [values[k * n_bins + b] for k in range(n_keys)]
            med = []
            for k in range(n_keys):
                win = sorted(col[max(0, k - half): k + half + 1])
                med.append(win[len(win) // 2])
            for k in range(n_keys):
                num = den = 0.0
                for d in range(-rad, rad + 1):
                    if 0 <= k + d < n_keys:
                        num += wts[abs(d)] * med[k + d]
                        den += wts[abs(d)]
                out[k * n_bins + b] = num / den
        return out

    return replace(flow, shifts_rad=steady(flow.shifts_rad), seam_delta_rad=steady(flow.seam_delta_rad))


def _dive_case_on(dive_case: str | bool | None) -> bool:
    if isinstance(dive_case, bool) or dive_case is None:
        return bool(dive_case)
    s = str(dive_case).strip().lower()
    if s in ("on", "true", "yes", "1", "invisible"):
        return True
    if s in ("off", "false", "no", "0", ""):
        return False
    raise ValueError(f"invalid dive_case {dive_case!r} (expected 'on' or 'off')")


def dive_water_true_angle(alpha: float, water_fov: float = DEFAULT_DIVE_WATER_FOV,
                          cubic: float = DEFAULT_DIVE_WATER_CUBIC) -> float:
    """True underwater ray angle (rad) seen at factory lens angle ``alpha`` (rad) through the dome."""
    scale = FACTORY_REF_FOV / max(120.0, float(water_fov))
    return alpha / scale + cubic * alpha ** 3


def dive_water_lens_lut(water_fov: float = DEFAULT_DIVE_WATER_FOV,
                        cubic: float = DEFAULT_DIVE_WATER_CUBIC,
                        n: int = DIVE_LUT_N) -> list[float]:
    """Lens angle ``alpha`` (rad) for ``n`` true underwater angles evenly spaced over ``[0, pi]``.

    Inverts :func:`dive_water_true_angle` by bisection.  True angles beyond the monotonic range
    of the model continue linearly past ``DIVE_ALPHA_CAP`` so they always project outside the
    image circle (and are therefore classified as not covered by that lens).
    """
    # Restrict to the monotonic part of theta(alpha)
    cap = DIVE_ALPHA_CAP
    scale = FACTORY_REF_FOV / max(120.0, float(water_fov))
    if cubic < 0.0:
        cap = min(cap, 0.98 * math.sqrt(1.0 / (3.0 * scale * -cubic)))
    th_cap = dive_water_true_angle(cap, water_fov, cubic)
    out: list[float] = []
    for i in range(n):
        th = math.pi * i / (n - 1)
        if th >= th_cap:
            out.append(cap + (th - th_cap))
            continue
        lo, hi = 0.0, cap
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if dive_water_true_angle(mid, water_fov, cubic) < th:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi))
    return out


DIVE_RIM_BINS = 72             # 5-deg image-azimuth bins of the per-lens usable-rim tables


def measure_dive_rims(
    frames: bytes,
    width: int,
    height: int,
    frame_times: list[float],
    calib: DualCalib,
    *,
    swap: bool = False,
    water_segments: list[tuple[float, float]] | None = None,
    default_rim: float = DIVE_WATER_RIM,
    default_rim_air: float = DIVE_AIR_RIM,
) -> dict[str, tuple[list[float], list[float]]]:
    """Per-medium, per-lens usable image radius (2880-grid px) for every 5-deg image azimuth.

    ``frames`` are gray ``[rear | front]`` side-by-side frames sampled through the clip.  In air,
    a pixel that stays dark (90th percentile over all in-air frames below 90% of the same
    azimuth's interior level) is not scene but a part of the dive case / grip intruding into the
    view: each azimuth's limit is the first persistently dark radius minus a safety margin, capped
    at ``default_rim_air``.  Azimuths that are dark everywhere are uninformative and keep the cap.
    """
    n_frames = len(frames) // (width * height)
    w2 = width // 2
    probs = water_weights(frame_times[:n_frames], water_segments)
    groups = {
        "air": [i for i in range(n_frames) if probs[i] <= 0.02],
        # Underwater the rim is left at its default: persistently dark directions there are scene
        # (the deep-water antisolar shadow, a hull), not hardware.
        "water": [],
    }
    front_cal = calib.rear if swap else calib.front
    rear_cal = calib.front if swap else calib.rear
    radii = [1150.0 + 6.0 * k for k in range(60)]
    scale = w2 / 2880.0
    out: dict[str, tuple[list[float], list[float]]] = {}
    for medium, idxs in groups.items():
        tables: list[list[float]] = []
        cap = default_rim_air if medium == "air" else default_rim
        for lens, x_off in ((front_cal, w2), (rear_cal, 0)):
            limits = [cap] * DIVE_RIM_BINS
            if len(idxs) >= 10:
                crop_h = lens.ref_h * calib.crop_ratio
                cx = (0.5 + lens.cx_off / crop_h) * 2880.0
                cy = (0.5 + lens.cy_off / crop_h) * 2880.0
                for j in range(DIVE_RIM_BINS):
                    az = (j + 0.5) * (2.0 * math.pi / DIVE_RIM_BINS)
                    ca, sa = math.cos(az), math.sin(az)
                    p90: list[float | None] = []
                    for r in radii:
                        x = int((cx + r * ca) * scale)
                        y = int((cy + r * sa) * scale)
                        if not (1 <= x < w2 - 1 and 1 <= y < height - 1):
                            p90.append(None)
                            continue
                        pos = y * width + x_off + x
                        vals = sorted(frames[i * width * height + pos] for i in idxs)
                        p90.append(float(vals[(len(vals) * 9) // 10]))
                    inner = sorted(v for r, v in zip(radii, p90) if r <= 1240.0 and v is not None)
                    if not inner or inner[len(inner) // 2] < 30.0:
                        continue
                    thr = 0.9 * inner[len(inner) // 2]
                    for k, r in enumerate(radii):
                        if r <= 1240.0 or p90[k] is None:
                            continue
                        nxt = p90[k + 1] if k + 1 < len(radii) else None
                        if p90[k] < thr and (nxt is None or nxt < thr):
                            limits[j] = max(1150.0, min(cap, r - 36.0))
                            break
            # an occluder edge is never sharper than a bin: take the tighter of each neighbourhood
            tables.append([
                min(limits[(j + d) % DIVE_RIM_BINS] for d in (-2, -1, 0, 1, 2))
                for j in range(DIVE_RIM_BINS)
            ])
        out[medium] = (tables[0], tables[1])
    return out



def dive_case_solution(
    info: MediaInfo,
    *,
    water_segments: list[tuple[float, float]] | None = None,
    sample_fps: float = 6.0,
) -> SeamFlowSolution:
    """Per-keyframe underwater weights for a dive-case clip (no seam flow: the lenses barely overlap)."""
    fps_video = info.fps or 30.0
    eff_fps = min(sample_fps, fps_video)
    key_step = fps_video / max(0.1, eff_fps)
    n_keys = max(2, int(math.ceil(max(0.0, info.duration) * eff_fps)) + 2)
    key_times = [k * key_step / fps_video for k in range(n_keys)]
    probs = water_weights(key_times, water_segments)
    return SeamFlowSolution(
        n_keys=n_keys, n_bins=1, key_step_frames=key_step,
        shifts_rad=[0.0] * n_keys, seam_delta_rad=[0.0] * n_keys, color_gains=[],
        rad_scales=[1.0] * n_keys, water_probs=probs, dive_case_active=True,
        submerged_frac=sum(1 for wp in probs if wp >= 0.5) / n_keys,
    )


def water_weights(
    times: list[float],
    water_segments: list[tuple[float, float]] | None,
    ramp: float = 0.2,
) -> list[float]:
    """Per-time underwater weight in ``[0, 1]`` from explicit ``[(start, end), ...]`` segments.

    Each boundary cross-fades over ``2 * ramp`` seconds (weight 0.5 exactly at
    the boundary) so the refraction change rides the splash frames.
    """
    segs = [(float(a), float(b)) for a, b in (water_segments or []) if float(b) > float(a)]
    out: list[float] = []
    for t in times:
        w = 0.0
        for a, b in segs:
            if a - ramp < t < b + ramp:
                rise = (t - (a - ramp)) / (2.0 * ramp)
                fall = ((b + ramp) - t) / (2.0 * ramp)
                w = max(w, max(0.0, min(1.0, rise, fall)))
        out.append(w)
    return out


def solve_clip_seam_flow(
    info: MediaInfo,
    calib: DualCalib,
    *,
    swap: bool = False,
    sample_fps: float = 6.0,
    n_bins: int = 72,
    sample_size: int = 720,
    color_match: bool = True,
    dive_case: str | bool = "off",
    water_segments: list[tuple[float, float]] | None = None,
    air_fov: float = DEFAULT_DIVE_AIR_FOV,
    water_fov: float = DEFAULT_DIVE_WATER_FOV,
    window: tuple[float, float] | None = None,
) -> SeamFlowSolution:
    """Solve bilateral 1D epipolar parallax, circular Viterbi optimal seam, YUV matching & dive-case refraction.

    ``window = (start_s, duration_s)`` solves only that stretch of the clip (keyframe 0 is then the
    first frame at or after ``start_s``), so a short shot out of a long clip costs seconds.

    Decodes the paired ``.lrv`` proxy (when available) or downscaled ``.insv`` at
    ``sample_fps`` into raw YUV420p and evaluates precomputed coordinate LUTs
    along the 90-degree seam circle (~3-5 seconds for a full 30s clip).

    With ``dive_case="on"`` the clip is treated as shot inside an Invisible Dive
    Case: every keyframe uses the in-air dome refraction (``air_fov``, default
    209 deg) except inside the explicit ``water_segments`` ``[(start, end), ...]``
    (seconds), which use ``water_fov`` (default 181.5 deg). Boundaries cross-fade
    over 0.4 s. There is no automatic water detection.
    """
    src_info = info
    if info.kind == "dual2":
        lrv = paired_proxy(info.path)
        if lrv is not None:
            try:
                src_info = inspect(lrv)
            except Exception:
                pass

    S = sample_size
    S2 = S // 2
    fps_video = info.fps or src_info.fps or 30.0
    eff_fps = min(sample_fps, fps_video) if info.duration > 0 else 1.0
    key_step = fps_video / max(0.1, eff_fps)

    # Decode sampled dual-lens frames stacked vertically: [front (S x S); rear (S x S)] as yuv420p
    if src_info.kind == "dual2":
        front_s, rear_s = ("1", "0") if swap else ("0", "1")
        fc = (f"[0:v:{front_s}]fps={eff_fps:.4f},scale={S}:{S}:flags=fast_bilinear,format=yuv420p[f0];"
              f"[0:v:{rear_s}]fps={eff_fps:.4f},scale={S}:{S}:flags=fast_bilinear,format=yuv420p[f1];"
              f"[f0][f1]vstack=inputs=2[o]")
    else:
        w2, h2 = src_info.width // 2, src_info.height
        fl = f"crop={w2}:{h2}:0:0" if swap else f"crop={w2}:{h2}:{w2}:0"
        rl = f"crop={w2}:{h2}:{w2}:0" if swap else f"crop={w2}:{h2}:0:0"
        fc = (f"[0:v]fps={eff_fps:.4f},split=2[a][b];"
              f"[a]{fl},scale={S}:{S}:flags=fast_bilinear,format=yuv420p[f0];"
              f"[b]{rl},scale={S}:{S}:flags=fast_bilinear,format=yuv420p[f1];"
              f"[f0][f1]vstack=inputs=2[o]")

    seek = ["-ss", f"{max(0.0, window[0]):.6f}", "-t", f"{max(0.05, window[1]):.6f}"] if window else []
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error"] + hwaccel_input_args() + seek
        + ["-i", str(src_info.path), "-filter_complex", fc,
           "-map", "[o]", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    )

    y_plane = S * (2 * S)
    uv_plane = S2 * S
    frame_bytes = y_plane + 2 * uv_plane
    n_keys = max(1, len(raw) // frame_bytes)

    front_cal = calib.rear if swap else calib.front
    rear_cal = calib.front if swap else calib.rear

    # --- Explicit dive-case refraction (per-segment, from the plan / CLI) ---
    dive_case_active = _dive_case_on(dive_case)
    water_probs = [0.0] * n_keys
    rad_scales = [1.0] * n_keys
    submerged_frac = 0.0
    water_scale = 1.0
    air_scale = 1.0

    if dive_case_active:
        key_times = [k * key_step / fps_video for k in range(n_keys)]
        water_probs = water_weights(key_times, water_segments)
        submerged_frac = sum(1 for wp in water_probs if wp >= 0.5) / max(1, n_keys)
        water_scale = FACTORY_REF_FOV / max(176.0, float(water_fov))
        air_scale = FACTORY_REF_FOV / max(176.0, float(air_fov))
        for k in range(n_keys):
            rad_scales[k] = air_scale + (water_scale - air_scale) * water_probs[k]

    # --- Precomputed LUT builders (for water_scale / air_scale) ---
    cands_deg = [d * 0.25 for d in range(-2, 16)]  # -0.50 deg to +3.75 deg (18 steps)
    cands_rad = [math.radians(d) for d in cands_deg]
    az_offs = [math.radians(a) for a in (-2.0, -1.0, 0.0, 1.0, 2.0)]
    dt_offs = [math.radians(t) for t in (-0.6, 0.0, 0.6)]

    deltas_deg = [d * 0.5 for d in range(-8, 9)]  # -4.0 .. +4.0 deg (17 states)
    M = len(deltas_deg)
    dp_s_deg = [d * 0.25 for d in range(-1, 13)]  # -0.25 .. +3.00 deg (14 levels)
    dp_s_rad = [math.radians(d) for d in dp_s_deg]
    n_dp_s = len(dp_s_deg)
    win_pts = [(0.0, 0.0), (-0.75, 0.0), (0.75, 0.0), (0.0, -1.0), (0.0, 1.0)]

    def _build_luts(rad_scale: float, *, is_water: bool = False):
        lut = []
        color_lut = []
        dp_lut = []
        # Measure actual 90-deg radius at this rad_scale to bound Viterbi seam carving
        # strictly within the real overlap (prevents carving into underwater subjects when
        # underwater FOV is ~181-182 deg and overlap margin is narrow).
        _, _, r90 = project_lens_norm(
            front_cal, 1.0, 0.0, 0.0, crop_ratio=calib.crop_ratio, rad_scale=rad_scale,
        )
        r_rim_cap = 1436.0 if is_water else min(1400.0, 1398.0 * rad_scale)
        r_valid_ncc = min(1434.0, 1422.0 * rad_scale)
        r_valid_col = 1432.0 if is_water else min(1395.0, 1395.0 * rad_scale)
        r_rim_dp = r_rim_cap
        r_nadir_dp = min(1410.0, 1352.0 * rad_scale)
        max_dd = 4.0 if r90 <= 1370.0 else max(0.0, min(4.0, (r_rim_cap - r90) / 16.0))
        valid_m = [m for m, dd in enumerate(deltas_deg) if abs(dd) <= max_dd + 1e-6] or [M // 2]

        # Radial band just inside 90 deg on each lens for robust 1D Poisson YUV boundary matching
        col_thetas = (
            [math.radians(a) for a in (85.0, 86.2, 87.3, 88.2, 89.0)]
            if is_water
            else [math.radians(a) for a in (86.5, 87.5, 88.5, 89.2)]
        )

        for bi in range(n_bins):
            az = (bi + 0.5) * (2.0 * math.pi / n_bins)
            is_nadir = (math.sin(az) < -0.82)
            bin_entries = []
            bin_col: list[tuple[int, int, int, int]] = []
            if math.sin(az) >= -0.91:
                for ci, (s_deg, s_rad) in enumerate(zip(cands_deg, cands_rad)):
                    idx0 = []
                    idx1 = []
                    valid = True
                    for da in az_offs:
                        aa = az + da
                        ca, sa = math.cos(aa), math.sin(aa)
                        for dt in dt_offs:
                            th = math.pi * 0.5 + dt
                            st, ct = math.sin(th), math.cos(th)
                            dx, dy, dz = st * ca, st * sa, ct
                            u0, v0, r0 = project_lens_norm(
                                front_cal, dx, -dy, dz,
                                crop_ratio=calib.crop_ratio, d_theta=s_rad, rad_scale=rad_scale,
                            )
                            u1, v1, r1 = project_lens_norm(
                                rear_cal, -dx, -dy, -dz,
                                crop_ratio=calib.crop_ratio, d_theta=s_rad, rad_scale=rad_scale,
                            )
                            if (r0 > r_valid_ncc or r1 > r_valid_ncc or
                                    not (0.01 < u0 < 0.99 and 0.01 < v0 < 0.99 and
                                         0.01 < u1 < 0.99 and 0.01 < v1 < 0.99)):
                                valid = False
                                break
                            idx0.append(int(v0 * S) * S + int(u0 * S))
                            idx1.append((S + int(v1 * S)) * S + int(u1 * S))
                        if not valid:
                            break
                    if valid:
                        bin_entries.append((s_rad, 0.005 * abs(s_deg), tuple(idx0), tuple(idx1)))

                if not is_nadir:
                    ca, sa = math.cos(az), math.sin(az)
                    for th_c in col_thetas:
                        st_c, ct_c = math.sin(th_c), math.cos(th_c)
                        u0, v0, r0 = project_lens_norm(
                            front_cal, st_c * ca, -st_c * sa, ct_c,
                            crop_ratio=calib.crop_ratio, rad_scale=rad_scale,
                        )
                        u1, v1, r1 = project_lens_norm(
                            rear_cal, -st_c * ca, -st_c * sa, ct_c,
                            crop_ratio=calib.crop_ratio, rad_scale=rad_scale,
                        )
                        if r0 <= r_valid_col and r1 <= r_valid_col and (
                            0.008 < u0 < 0.992 and 0.008 < v0 < 0.992
                            and 0.008 < u1 < 0.992 and 0.008 < v1 < 0.992
                        ):
                            y0_i = int(v0 * S) * S + int(u0 * S)
                            y1_i = (S + int(v1 * S)) * S + int(u1 * S)
                            uv0_i = int(v0 * S2) * S2 + int(u0 * S2)
                            uv1_i = (S2 + int(v1 * S2)) * S2 + int(u1 * S2)
                            bin_col.append((y0_i, y1_i, uv0_i, uv1_i))
            lut.append(bin_entries)
            color_lut.append(tuple(bin_col))

            # Viterbi DP cost LUT for this bin
            bi_m_list = []
            for m, dd in enumerate(deltas_deg):
                m_s_list = []
                for s_rad in dp_s_rad:
                    pts_idx = []
                    rim_acc = 0.0
                    for d_th, d_az in win_pts:
                        th = math.pi * 0.5 + math.radians(dd + d_th)
                        st, ct = math.sin(th), math.cos(th)
                        aa = az + math.radians(d_az)
                        ca, sa = math.cos(aa), math.sin(aa)
                        u0, v0, r0 = project_lens_norm(
                            front_cal, st * ca, -st * sa, ct,
                            crop_ratio=calib.crop_ratio, d_theta=s_rad, rad_scale=rad_scale,
                        )
                        u1, v1, r1 = project_lens_norm(
                            rear_cal, -st * ca, -st * sa, -ct,
                            crop_ratio=calib.crop_ratio, d_theta=s_rad, rad_scale=rad_scale,
                        )
                        x0 = max(1, min(S - 3, int(u0 * S)))
                        y0 = max(1, min(S - 3, int(v0 * S)))
                        x1 = max(1, min(S - 3, int(u1 * S)))
                        y1 = max(1, min(S - 3, int(v1 * S)))
                        i0 = y0 * S + x0
                        i1 = (S + y1) * S + x1
                        pts_idx.append((i0, i0 + 2, i0 + 2 * S, i1, i1 + 2, i1 + 2 * S))
                        rim_acc += 5.0 * max(0.0, r0 - r_rim_dp) + 5.0 * max(0.0, r1 - r_rim_dp)
                        if is_nadir:
                            rim_acc += 8.0 * max(0.0, r0 - r_nadir_dp)
                    static_pen = (rim_acc / len(win_pts)) + 0.35 * abs(dd)
                    m_s_list.append((static_pen, tuple(pts_idx)))
                bi_m_list.append(m_s_list)
            dp_lut.append(bi_m_list)
        return lut, color_lut, dp_lut, valid_m

    if dive_case_active:
        lut_water, col_water, dp_water, vm_water = _build_luts(water_scale, is_water=True)
        lut_air, col_air, dp_air, vm_air = _build_luts(air_scale, is_water=False)
    else:
        lut_water, col_water, dp_water, vm_water = _build_luts(1.0, is_water=False)
        lut_air, col_air, dp_air, vm_air = lut_water, col_water, dp_water, vm_water

    sp_w = [math.exp(-0.5 * (d / 1.6) ** 2) for d in range(9)]
    seam_sp_w = [math.exp(-0.5 * (d / 1.1) ** 2) for d in range(4)]
    seam_sp_den = sum(seam_sp_w[abs(d)] for d in range(-3, 4))
    n_col_bins = N_COL_BINS
    pois_az_w = [math.exp(-0.5 * (d / 1.8) ** 2) for d in range(8)]  # sigma = 9 deg on 72-bin ring
    start_b = n_bins // 4  # zenith sky (az = 90 deg) for clean circular wrap
    order = [(start_b + idx) % n_bins for idx in range(n_bins)]

    n_pts = len(az_offs) * len(dt_offs)
    inv_n = 1.0 / n_pts
    inv_w = 1.0 / len(win_pts)

    frame_s = [[0.0] * n_bins for _ in range(n_keys)]
    frame_seam = [[0.0] * n_bins for _ in range(n_keys)]
    # Per-keyframe, per-azimuth-bin [n_keys][n_col_bins] -> Poisson (dy_norm, du_norm, dv_norm)
    frame_gains = [[(0.0, 0.0, 0.0)] * n_col_bins for _ in range(n_keys)]

    for k in range(n_keys):
        base = k * frame_bytes
        yb = memoryview(raw)[base: base + y_plane]
        ub = memoryview(raw)[base + y_plane: base + y_plane + uv_plane]
        vb = memoryview(raw)[base + y_plane + uv_plane: base + frame_bytes]

        use_water = (not dive_case_active) or (water_probs[k] >= 0.5)
        lut = lut_water if use_water else lut_air
        color_lut = col_water if use_water else col_air
        dp_lut = dp_water if use_water else dp_air
        valid_m = vm_water if use_water else vm_air
        valid_m_set = set(valid_m)

        # 1. Per-bin raw parallax NCC match
        raw_s = [0.0] * n_bins
        conf = [0.0] * n_bins
        for bi in range(n_bins):
            entries = lut[bi]
            if not entries:
                continue
            best_score = -1.0
            best_s = 0.0
            best_ncc = 0.0
            for _ci_local, (s_rad, pen, idx0, idx1) in enumerate(entries):
                a0 = [yb[i] for i in idx0]
                a1 = [yb[i] for i in idx1]
                m0 = sum(a0) * inv_n
                m1 = sum(a1) * inv_n
                v0 = 0.0
                v1 = 0.0
                cov = 0.0
                for p0, p1 in zip(a0, a1):
                    d0 = p0 - m0
                    d1 = p1 - m1
                    v0 += d0 * d0
                    v1 += d1 * d1
                    cov += d0 * d1
                if v0 < 144.0 or v1 < 144.0:
                    continue
                ncc = cov / math.sqrt(v0 * v1)
                score = ncc - pen
                if score > best_score:
                    best_score = score
                    best_s = s_rad
                    best_ncc = ncc
            if best_ncc > 0.60:
                raw_s[bi] = best_s
                conf[bi] = min(1.0, (best_ncc - 0.5) * 2.0)

        # 2. Bilateral (edge-preserving!) circular smoothing of raw_s
        bilat_s = [0.0] * n_bins
        for i in range(n_bins):
            ci_v = conf[i]
            ri_v = raw_s[i]
            num = 0.0
            den = 0.0 if ci_v > 0.35 else 0.08
            for d in range(-8, 9):
                j = (i + d) % n_bins
                cj = conf[j]
                if cj <= 0.0:
                    continue
                w = sp_w[abs(d)] * cj
                if ci_v > 0.35:
                    ds_deg = (raw_s[j] - ri_v) * 57.2957795
                    w *= math.exp(-0.5 * (ds_deg / 0.85) ** 2)
                num += w * raw_s[j]
                den += w
            bilat_s[i] = num / den if den > 1e-6 else 0.0

        # 3. Overlap-bounded circular Viterbi DP optimal seam contour theta_seam(bi)
        dp_prev = [1e12] * M
        backptr = [[M // 2] * M for _ in range(n_bins)]
        chosen_s_state = [[0.0] * M for _ in range(n_bins)]

        for step, bi in enumerate(order):
            bs_deg = bilat_s[bi] * 57.2957795
            bi_lut = dp_lut[bi]
            dp_cur = [1e12] * M
            bp_row = backptr[step]
            s_row = chosen_s_state[bi]
            for m in valid_m:
                dd = deltas_deg[m]
                s_cap = max(0.0, 3.0 - abs(dd))
                s_clamped_deg = max(-0.25, min(s_cap, bs_deg))
                si = max(0, min(n_dp_s - 1, int(round((s_clamped_deg + 0.25) * 4.0))))
                s_row[m] = dp_s_rad[si]
                static_pen, pts_idx = bi_lut[m][si]
                diff_acc = 0.0
                grad_acc = 0.0
                for i0, i0x, i0y, i1, i1x, i1y in pts_idx:
                    v0 = yb[i0]
                    v1 = yb[i1]
                    diff_acc += abs(v0 - v1)
                    grad_acc += (abs(v0 - yb[i0x]) + abs(v0 - yb[i0y])
                                 + abs(v1 - yb[i1x]) + abs(v1 - yb[i1y])) * 0.5
                c_val = (diff_acc + 1.1 * grad_acc) * inv_w + static_pen

                if step == 0:
                    dp_cur[m] = c_val
                else:
                    bv = 1e12
                    bpm = m
                    lo_m = 0 if m < 4 else m - 4
                    hi_m = M if m + 5 > M else m + 5
                    for pm in range(lo_m, hi_m):
                        if pm not in valid_m_set:
                            continue
                        v = dp_prev[pm] + 1.5 * abs(m - pm)
                        if v < bv:
                            bv = v
                            bpm = pm
                    dp_cur[m] = bv + c_val
                    bp_row[m] = bpm
            dp_prev = dp_cur

        cur_m = min(valid_m, key=lambda m: dp_prev[m])
        raw_dd = [0.0] * n_bins
        raw_s_sel = [0.0] * n_bins
        for step in range(n_bins - 1, -1, -1):
            bi = order[step]
            raw_dd[bi] = deltas_deg[cur_m]
            raw_s_sel[bi] = chosen_s_state[bi][cur_m]
            cur_m = backptr[step][cur_m]

        fs_k = frame_s[k]
        fd_k = frame_seam[k]
        for i in range(n_bins):
            acc_d = 0.0
            acc_s = 0.0
            for d in range(-3, 4):
                w = seam_sp_w[abs(d)]
                j = (i + d) % n_bins
                acc_d += w * raw_dd[j]
                acc_s += w * raw_s_sel[j]
            fd_k[i] = math.radians(acc_d / seam_sp_den)
            fs_k[i] = acc_s / seam_sp_den

        # 4. 1D Poisson YUV seam boundary equalization (72-bin radial median -> 3-bin
        #    circular median outlier filter -> sigma=9 deg Gaussian -> 36x10 deg bins)
        if color_match:
            raw_dy: list[float | None] = [None] * n_bins
            raw_du: list[float | None] = [None] * n_bins
            raw_dv: list[float | None] = [None] * n_bins
            for bi in range(n_bins):
                entries = color_lut[bi]
                if not entries:
                    continue
                dys: list[float] = []
                dus: list[float] = []
                dvs: list[float] = []
                for y0_i, y1_i, uv0_i, uv1_i in entries:
                    yv0, yv1 = yb[y0_i], yb[y1_i]
                    if 18 < yv0 < 238 and 18 < yv1 < 238:
                        dys.append((yv1 - yv0) * 0.5)
                        dus.append((ub[uv1_i] - ub[uv0_i]) * 0.5)
                        dvs.append((vb[uv1_i] - vb[uv0_i]) * 0.5)
                if dys:
                    dys.sort()
                    dus.sort()
                    dvs.sort()
                    mid = len(dys) // 2
                    raw_dy[bi] = max(-28.0, min(28.0, dys[mid])) / 255.0
                    raw_du[bi] = max(-18.0, min(18.0, dus[mid])) / 255.0
                    raw_dv[bi] = max(-18.0, min(18.0, dvs[mid])) / 255.0

            # 3-bin (15 deg) circular median removes localized subjects touching the seam
            med_dy: list[float | None] = [None] * n_bins
            med_du: list[float | None] = [None] * n_bins
            med_dv: list[float | None] = [None] * n_bins
            vy: list[float] = []
            vu: list[float] = []
            vv: list[float] = []
            for bi in range(n_bins):
                wy = [raw_dy[(bi + d) % n_bins] for d in (-1, 0, 1) if raw_dy[(bi + d) % n_bins] is not None]
                wu = [raw_du[(bi + d) % n_bins] for d in (-1, 0, 1) if raw_du[(bi + d) % n_bins] is not None]
                wv = [raw_dv[(bi + d) % n_bins] for d in (-1, 0, 1) if raw_dv[(bi + d) % n_bins] is not None]
                if wy:
                    wy.sort()
                    wu.sort()
                    wv.sort()
                    m_i = len(wy) // 2
                    med_dy[bi] = wy[m_i]
                    med_du[bi] = wu[m_i]
                    med_dv[bi] = wv[m_i]
                    vy.append(wy[m_i])
                    vu.append(wu[m_i])
                    vv.append(wv[m_i])

            if len(vy) >= 8:
                vy.sort()
                vu.sort()
                vv.sort()
                g_dy = vy[len(vy) // 2]
                g_du = vu[len(vu) // 2]
                g_dv = vv[len(vv) // 2]

                # Smooth on the 72-bin ring (sigma = 1.8 bins = 9 deg) then downsample 2:1 -> 36 bins
                sm72: list[tuple[float, float, float]] = []
                for bi in range(n_bins):
                    ay = au = av = den = 0.0
                    for d in range(-7, 8):
                        j = (bi + d) % n_bins
                        mdy = med_dy[j]
                        if mdy is not None:
                            w = pois_az_w[abs(d)]
                            ay += w * mdy
                            au += w * med_du[j]  # type: ignore[operator]
                            av += w * med_dv[j]  # type: ignore[operator]
                            den += w
                    if den > 1e-6:
                        sm72.append((ay / den, au / den, av / den))
                    else:
                        sm72.append((g_dy, g_du, g_dv))

                step_c = max(1, n_bins // n_col_bins)
                sm_row: list[tuple[float, float, float]] = []
                for cb in range(n_col_bins):
                    b_start = (cb * n_bins) // n_col_bins
                    b_end = max(b_start + 1, ((cb + 1) * n_bins) // n_col_bins)
                    cnt = float(b_end - b_start)
                    sm_row.append((
                        sum(sm72[j][0] for j in range(b_start, b_end)) / cnt,
                        sum(sm72[j][1] for j in range(b_start, b_end)) / cnt,
                        sum(sm72[j][2] for j in range(b_start, b_end)) / cnt,
                    ))
                frame_gains[k] = sm_row

    # Temporal Gaussian smoothing across keyframes (sigma = 0.9 samples = 0.15s at 6 fps)
    tm_s_w = [math.exp(-0.5 * (d / 0.9) ** 2) for d in range(4)]
    flat_shifts: list[float] = []
    flat_seam: list[float] = []
    for k in range(n_keys):
        for i in range(n_bins):
            num_s = 0.0
            num_d = 0.0
            den = 0.0
            for d in range(-3, 4):
                kk = k + d
                if 0 <= kk < n_keys:
                    w = tm_s_w[abs(d)]
                    num_s += w * frame_s[kk][i]
                    num_d += w * frame_seam[kk][i]
                    den += w
            flat_shifts.append(num_s / den)
            flat_seam.append(num_d / den)

    tm_c_sig = 1.2 if dive_case_active else 2.5
    tm_c_rad = 4 if dive_case_active else 8
    tm_c_w = [math.exp(-0.5 * (d / tm_c_sig) ** 2) for d in range(tm_c_rad + 1)]
    flat_gains: list[float] = []
    for k in range(n_keys):
        for cb in range(n_col_bins):
            g0 = g1 = g2 = 0.0
            den = 0.0
            for d in range(-tm_c_rad, tm_c_rad + 1):
                kk = k + d
                if 0 <= kk < n_keys:
                    w = tm_c_w[abs(d)]
                    fg = frame_gains[kk][cb]
                    g0 += w * fg[0]
                    g1 += w * fg[1]
                    g2 += w * fg[2]
                    den += w
            flat_gains.extend((g0 / den, g1 / den, g2 / den))

    return SeamFlowSolution(
        n_keys=n_keys,
        n_bins=n_bins,
        key_step_frames=key_step,
        shifts_rad=flat_shifts,
        seam_delta_rad=flat_seam,
        color_gains=flat_gains,
        n_col_bins=n_col_bins,
        rad_scales=rad_scales,
        water_probs=water_probs,
        dive_case_active=dive_case_active,
        submerged_frac=submerged_frac,
    )
