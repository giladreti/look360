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
import tempfile
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .gyro import INSV_MAGIC, Mat3, matmul, matvec
from .media import MediaInfo, inspect, paired_proxy
from .util import LookError, check_decoded, hwaccel_input_args, software_decode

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
# The camera models a file carries besides that one, best first: (format code, numbers per lens, radial terms,
# where p1 and p2 follow them).  Insta360's own stitcher uses the first (measured: AGENTS.md, Section 2, item 23).
_CALIB_CAMERA_MODELS = ((394240, 27, 4, 16), (197632, 19, 3, 14))
_X4_MEASURED = (5760 / 6000, 5888 / 6000)      # X4 crops with a measured polynomial stitch: 5.7K video, 18 MP photos
_X4_CROP = 5760.0 / 6000.0     # the sensor crop DEFAULT_CROP_RATIO was fitted on (X4 5.7K video)
RIM_ANGLE = 96.0               # deg off the lens axis at the X4's 1400 px: every camera's rim limits are read at this angle
# Where the two lenses meet: how much further out than the factory model says a distant point is seen at the
# seam (deg per lens).  Measured on every clip (:func:`seam_base`); these serve clips with nothing to measure on.
SEAM_BASE_DEG = {"Insta360 X4": 1.55, "Insta360 X4 Air": -0.5}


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
    # The file's own camera model (xi, fx, fy, k1, k2, k3, k4, p1, p2), focal lengths in sensor px; empty: the
    # radial polynomial ``c`` above
    model: tuple[float, ...] = ()
    unit: float = 2880.0   # what a radius of one lens width counts as in the rim limits (px of the X4's 2880 grid)
    v6: tuple[float, ...] = field(default=(), repr=False)   # k5, p3, p4 and four prism terms (DIS only)


@dataclass(frozen=True)
class DualCalib:
    front: LensCalib       # Front lens = stream 0 (.insv) / right half (.lrv)
    rear: LensCalib        # Rear lens  = stream 1 (.insv) / left half (.lrv)
    baseline_m: float      # Physical lens separation |tz| in meters (~0.0316 m on X4)
    crop_ratio: float = DEFAULT_CROP_RATIO
    camera: str = ""
    dive: "DualCalib | None" = None      # the polynomial model, which the dive-case refraction was fitted on
    lens_guard: str = "legacy"          # resolved optical profile, not the requested setting
    guard_reason: str = ""

    def for_dive(self) -> "DualCalib":
        if self.dive is None and self.front.model:
            raise LookError(f"{self.camera or 'this camera'}: the dive-case stitch needs the older lens calibration "
                            "(132096), which this file does not carry")
        return self.dive or self


def _model_radius(model: tuple[float, ...], th: float) -> float:
    """Distance from the principal point (sensor px) of a ray ``th`` rad off the axis."""
    m = math.sin(th) / (math.cos(th) + model[0])
    q = m * m
    return model[1] * m * (1.0 + q * (model[3] + q * (model[4] + q * (model[5] + q * model[6]))))


def _make_model_lens(v: list[float], ref_x: float, n_k: int, at_p: int, crop_ratio: float) -> LensCalib | None:
    """One lens of a camera-model calibration, or ``None`` when the numbers make no lens that sees past 90 deg."""
    xi, fx, fy, cx, cy, yaw, pitch, roll = v[:8]
    ref_w, ref_h = v[-3], v[-2]
    k = tuple(v[11:11 + n_k]) + (0.0,) * (4 - n_k)
    model = (xi, fx, fy) + k + (v[at_p], v[at_p + 1])
    if not (xi > 1.0 and fx > 0.0 and fy > 0.0 and ref_w > 0.0 and ref_h > 0.0):
        return None
    radii = [_model_radius(model, math.radians(a)) / (ref_h * crop_ratio) for a in range(0, 101, 2)]
    if any(b <= a for a, b in zip(radii, radii[1:])) or not 0.38 < radii[45] < 0.52:
        return None
    # the lens stands turned by 90 deg: the angle called yaw tilts it about the picture's x axis, pitch about y
    rot = matmul(matmul(_r_z(-(roll - 90.0)), _r_y(pitch)), _r_x(yaw))
    rim = _model_radius(model, math.radians(RIM_ANGLE)) / (ref_h * crop_ratio)
    return LensCalib(radius=fx, cx_off=cx - ref_w * ref_x, cy_off=cy - ref_h * 0.5, yaw=yaw, pitch=pitch, roll=roll,
                     c=(0.0, 0.0, 0.0, 0.0), ref_w=ref_w, ref_h=ref_h, rot=rot, model=model, unit=1400.0 / rim,
                     v6=(v[15], *v[18:24]) if len(v) == 27 else ())


def _fields(b: bytes):
    def varint(o: int) -> tuple[int, int]:
        v = s = 0
        while True:
            c = b[o]
            v |= (c & 127) << s
            s, o = s + 7, o + 1
            if c < 128:
                return v, o
    o = 0
    while o < len(b):
        key, o = varint(o)
        if key & 7 == 0:
            v, o = varint(o)
        elif key & 7 == 2:
            n, o = varint(o)
            v, o = b[o:o + n], o + n
        elif key & 7 in (1, 5):
            v, o = None, o + (8 if key & 7 == 1 else 4)
        else:
            return
        yield key >> 3, v


def _record_crop(data: bytes) -> tuple[float | None, str]:
    """From a metadata record: the share of the sensor's height one lens frame covers (field 27: sensor
    width, height, crop width, height; ``None`` unless it is a square) and the camera's name (field 2)."""
    crop, camera = None, ""
    try:
        for f, v in _fields(data):
            if f == 2 and isinstance(v, bytes):
                camera = v.decode("utf-8", "replace")
            elif f == 27 and isinstance(v, bytes):
                w = {k: x for k, x in _fields(v) if isinstance(x, int)}
                if w.get(3) and w.get(3) == w.get(4) and w.get(2):
                    crop = w[3] / w[2]
    except IndexError:
        pass
    return (crop if crop and 0.5 < crop < 1.2 else None), camera


def _camera_model_calib(data: bytes, crop: float, camera: str, dive: DualCalib | None) -> DualCalib | None:
    """The file's own camera model with its own sensor crop: what Insta360's stitcher uses."""
    for code, n, n_k, at_p in _CALIB_CAMERA_MODELS:
        m = re.search(rb"2_[0-9._-]+_%d(?![0-9])" % code, data)
        parts = m.group(0).decode("ascii").split("_") if m else []
        if len(parts) != 2 * n + 2:
            continue
        try:
            v = [float(x) for x in parts[1:-1]]
        except ValueError:
            continue
        rear, front = (_make_model_lens(v[i * n:(i + 1) * n], x, n_k, at_p, crop) for i, x in ((0, 0.25), (1, 0.75)))
        if rear is not None and front is not None:
            return DualCalib(front=front, rear=rear, baseline_m=abs(v[n + 10] - v[10]), crop_ratio=crop, camera=camera,
                             dive=dive)
    return None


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
def _parse_calib_cached(resolved_path: str, mtime_ns: int, lens_guard: str) -> DualCalib | None:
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

    crop, camera = _record_crop(data)
    old = _polynomial_calib(data, crop, camera)
    if lens_guard != "legacy":
        from .lensguard import resolve
        resolved = resolve(path, data, crop, camera, old, lens_guard)
        if resolved is not None:
            return resolved
    # X4 video and photos at the size this stitch was measured on keep the lens model it was measured with: the
    # joins are as good as with the file's own (AGENTS.md, Section 2, item 23), and finished plans render as before
    if old is not None and camera == "Insta360 X4" and crop in _X4_MEASURED:
        return old
    return (_camera_model_calib(data, crop, camera, old) if crop is not None else None) or old


def _polynomial_calib(data: bytes, crop: float | None, camera: str) -> DualCalib | None:
    """The older radial-polynomial calibration (format 132096) of a metadata record."""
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
    ratio = DEFAULT_CROP_RATIO if crop is None else DEFAULT_CROP_RATIO * (crop / _X4_CROP)
    return DualCalib(front=front, rear=rear, baseline_m=baseline_m, crop_ratio=ratio, camera=camera)


def parse_insv_calibration(insv_path: Path, lens_guard: str = "legacy") -> DualCalib | None:
    """Read dual-lens calibration. Old callers and saved plans keep the original model.
    Pass ``lens_guard="auto"`` to select and verify a guard profile for this source.
    """
    p = Path(insv_path)
    if not p.is_file():
        return None
    try:
        st = p.stat()
    except OSError:
        return None
    from .lensguard import guard_mode
    return _parse_calib_cached(str(p.resolve()), st.st_mtime_ns, guard_mode(lens_guard))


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
    if lens.model:
        xi, fx, fy, k1, k2, k3, k4, p1, p2 = lens.model
        n = math.hypot(rx, ry) or 1.0
        m = math.sin(th) / (math.cos(th) + xi)
        x, y, q = m * rx / n, m * ry / n, m * m
        g = 1.0 + q * (k1 + q * (k2 + q * (k3 + q * k4)))
        crop_h = lens.ref_h * crop_ratio
        ox = fx * (x * g + 2.0 * p1 * x * y + p2 * (q + 2.0 * x * x)) / crop_h
        oy = fy * (y * g + p1 * (q + 2.0 * y * y) + 2.0 * p2 * x * y) / crop_h
        return 0.5 + lens.cx_off / crop_h + ox, 0.5 + lens.cy_off / crop_h + oy, math.hypot(ox, oy) * lens.unit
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


def _seam_version(src: Path) -> int:
    """Of a kept solution: 1 = solved on the polynomial lenses, 2 = on the file's own camera model."""
    calib = parse_insv_calibration(src)
    return 2 if calib is not None and calib.front.model else 1


def save_seam_flow(flow: SeamFlowSolution, path: Path, src: Path) -> None:
    """Keep the seam geometry of a whole-clip solution next to the proxies, to stitch single frames
    of that clip later without solving again (:func:`load_seam_flow`)."""
    st = src.stat()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps({
        "version": _seam_version(src), "source": src.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
        "n_keys": flow.n_keys, "n_bins": flow.n_bins, "key_step_frames": flow.key_step_frames,
        "shifts_rad": [round(v, 6) for v in flow.shifts_rad],
        "seam_delta_rad": [round(v, 6) for v in flow.seam_delta_rad]}, separators=(",", ":")))
    tmp.replace(path)


def load_seam_flow(path: Path, src: Path) -> SeamFlowSolution | None:
    """The solution saved by :func:`save_seam_flow`, or ``None`` when there is none for this file."""
    try:
        d = json.loads(path.read_text())
        st = src.stat()
        if d.get("version") != _seam_version(src) or d.get("size") != st.st_size or d.get("mtime_ns") != st.st_mtime_ns:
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
_DIVE_RIM_RADII = [1150.0 + 6.0 * k for k in range(60)]       # px (2880 grid) along each azimuth


def dive_rim_positions(width: int, height: int, calib: DualCalib, *, swap: bool = False) -> list[int]:
    """Where :func:`measure_dive_rims` looks in a gray ``[rear | front]`` frame of ``width`` x
    ``height``: the pixel (as an offset into the frame) at every 5-deg image azimuth and every
    radius of ``_DIVE_RIM_RADII``, front lens first, ``-1`` where that lies off the lens image.
    8640 pixels of a frame of 1.4 million: only these need keeping while a clip is read."""
    w2 = width // 2
    front_cal = calib.rear if swap else calib.front
    rear_cal = calib.front if swap else calib.rear
    scale = w2 / 2880.0
    out: list[int] = []
    for lens, x_off in ((front_cal, w2), (rear_cal, 0)):
        crop_h = lens.ref_h * calib.crop_ratio
        cx = (0.5 + lens.cx_off / crop_h) * 2880.0
        cy = (0.5 + lens.cy_off / crop_h) * 2880.0
        for j in range(DIVE_RIM_BINS):
            az = (j + 0.5) * (2.0 * math.pi / DIVE_RIM_BINS)
            ca, sa = math.cos(az), math.sin(az)
            for r in _DIVE_RIM_RADII:
                x = int((cx + r * ca) * scale)
                y = int((cy + r * sa) * scale)
                out.append(y * width + x_off + x if 1 <= x < w2 - 1 and 1 <= y < height - 1 else -1)
    return out


def measure_dive_rims(
    frames: "bytes | np.ndarray",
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

    ``frames`` are gray ``[rear | front]`` side-by-side frames sampled through the clip -- whole
    frames one after another (bytes), or of every frame only the pixels at
    :func:`dive_rim_positions` (an array ``[frames, positions]``, which is all that is looked at).
    In air, a pixel that stays dark (90th percentile over all in-air frames below 90% of the same
    azimuth's interior level) is not scene but a part of the dive case / grip intruding into the
    view: each azimuth's limit is the first persistently dark radius minus a safety margin, capped
    at ``default_rim_air``.  Azimuths that are dark everywhere are uninformative and keep the cap.
    """
    places = dive_rim_positions(width, height, calib, swap=swap)
    if isinstance(frames, np.ndarray):
        samples = frames
    else:
        whole = np.frombuffer(frames, dtype=np.uint8, count=(len(frames) // (width * height)) * width * height)
        samples = whole.reshape(-1, width * height)[:, np.maximum(places, 0)]
    n_frames = len(samples)
    probs = water_weights(frame_times[:n_frames], water_segments)
    groups = {
        "air": [i for i in range(n_frames) if probs[i] <= 0.02],
        # Underwater the rim is left at its default: persistently dark directions there are scene
        # (the deep-water antisolar shadow, a hull), not hardware.
        "water": [],
    }
    radii = _DIVE_RIM_RADII
    out: dict[str, tuple[list[float], list[float]]] = {}
    for medium, idxs in groups.items():
        tables: list[list[float]] = []
        cap = default_rim_air if medium == "air" else default_rim
        # each pixel's 90th percentile over the medium's frames (the value a sorted list has there)
        kth = (len(idxs) * 9) // 10
        dark = np.partition(samples[idxs], kth, axis=0)[kth].tolist() if len(idxs) >= 10 else []
        for lens in range(2):                                           # front, rear
            limits = [cap] * DIVE_RIM_BINS
            if len(idxs) >= 10:
                for j in range(DIVE_RIM_BINS):
                    at = (lens * DIVE_RIM_BINS + j) * len(radii)
                    p90: list[float | None] = [float(dark[at + k]) if places[at + k] >= 0 else None
                                               for k in range(len(radii))]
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


_GPU_REFUSED: set = set()       # files the GPU decoder has turned frames down of: measured in software from then on


def _seam_frames(cmd: list, frame_bytes: int):
    """:func:`raw_frames`, decoded in software when the GPU gives nothing: its decoder turns down two 8K
    streams now and then while something else uses it ("HW busy"), and ffmpeg then ends without a frame."""
    src = cmd[cmd.index("-i") + 1]
    if src in _GPU_REFUSED and "-hwaccel" in cmd:
        cmd = software_decode(cmd)
    got = 0
    try:
        for frame in raw_frames(cmd, frame_bytes, strict="-hwaccel" in cmd):
            got += 1
            yield frame
    except (subprocess.CalledProcessError, LookError):
        if "-hwaccel" not in cmd:
            raise
        _GPU_REFUSED.add(src)
    else:
        if got or "-hwaccel" not in cmd:
            return
    for n, frame in enumerate(raw_frames(software_decode(cmd), frame_bytes)):
        if n >= got:                            # the GPU stopped half-way: go on where it did
            yield frame


def raw_frames(cmd: list, frame_bytes: int, strict: bool = False):
    """The frames of the raw video an ffmpeg command writes to its standard output, one ``bytes``
    object of ``frame_bytes`` at a time.  Raises ``subprocess.CalledProcessError`` at the end if the
    command failed, like ``subprocess.check_output`` -- which held the whole stream at once: 3.6 GB
    for the seam samples of a 7-minute clip, 1.2 GB for its dive-case rim frames.  ``strict``: also
    raises (LookError) when the command ended well but lost frames on the way."""
    err = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") if strict else None
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=err)
    whole = False
    try:
        while True:
            frame = proc.stdout.read(frame_bytes)
            if len(frame) < frame_bytes:
                whole = True
                break
            yield frame
    finally:
        proc.stdout.close()
        if not whole:                       # the reader gave up: ffmpeg need not finish
            proc.kill()
        code = proc.wait()
    text = ""
    if err is not None:
        err.seek(0)
        text = err.read()
        err.close()
    if code != 0:
        raise subprocess.CalledProcessError(code, cmd)
    check_decoded(cmd, text)


# The seam solver's search grids
_NCC_SHIFTS_DEG = [d * 0.25 for d in range(-2, 16)]       # parallax candidates: -0.50 deg to +3.75 deg (18 steps)
_NCC_AZ_OFFS = [math.radians(a) for a in (-2.0, -1.0, 0.0, 1.0, 2.0)]
_NCC_DT_OFFS = [math.radians(t) for t in (-0.6, 0.0, 0.6)]
_DP_DELTAS_DEG = [d * 0.5 for d in range(-8, 9)]          # seam offsets: -4.0 .. +4.0 deg (17 states)
_DP_SHIFTS_DEG = [d * 0.25 for d in range(-1, 13)]        # parallax levels of the seam cost: -0.25 .. +3.00 deg (14)
_DP_WIN_PTS = [(0.0, 0.0), (-0.75, 0.0), (0.75, 0.0), (0.0, -1.0), (0.0, 1.0)]


@dataclass(frozen=True, eq=False)
class _SeamLuts:
    """Where the solver looks in a sampled frame (``[front; rear]`` stacked, see
    :func:`solve_clip_seam_flow`): pixel positions per azimuth bin, as index arrays."""
    ncc_ok: np.ndarray       # [bins, candidates]: the parallax candidates whose 15 points lie inside both lenses,
    ncc_s: np.ndarray        #   in the order they are tried; their shift (rad),
    ncc_pen: np.ndarray      #   the penalty on it,
    ncc_i0: np.ndarray       #   [bins, candidates, 15] and the points in the front lens
    ncc_i1: np.ndarray       #   and in the rear lens
    color: tuple             # per bin: (front y, rear y, front uv, rear uv) of the colour samples
    dp_pen: np.ndarray       # [bins, seam offsets, parallax levels]: static cost of putting the seam there
    dp_idx: np.ndarray       # [bins, seam offsets, parallax levels, 5, 6]: a point and its two neighbours, front and rear
    valid_m: tuple           # the seam offsets that stay inside the real overlap


@functools.lru_cache(maxsize=8)
def _seam_luts(front_cal: LensCalib, rear_cal: LensCalib, crop_ratio: float, rad_scale: float, is_water: bool,
               n_bins: int, S: int, base: float = 0.0) -> _SeamLuts:
    """The solver's pixel positions for one pair of lenses at one refraction scale.  They depend on
    the calibration alone, not on the frames: kept, so that a render of many shots (a seam solve
    each) and the editor's single frames build them once (0.3 s) instead of every time.  Worked out
    one ray at a time with ``math``: a position is the integer part of a projection, and numpy's
    cosines are not promised to round the same way.  Shifts are counted from ``base`` (rad per lens,
    :func:`seam_base`)."""
    S2 = S // 2
    cands_deg = _NCC_SHIFTS_DEG
    cands_rad = [math.radians(d) for d in cands_deg]
    az_offs, dt_offs = _NCC_AZ_OFFS, _NCC_DT_OFFS
    deltas_deg = _DP_DELTAS_DEG
    M = len(deltas_deg)
    dp_s_rad = [math.radians(d) for d in _DP_SHIFTS_DEG]
    win_pts = _DP_WIN_PTS

    lut = []
    color_lut = []
    dp_lut = []
    # Measure actual 90-deg radius at this rad_scale to bound Viterbi seam carving
    # strictly within the real overlap (prevents carving into underwater subjects when
    # underwater FOV is ~181-182 deg and overlap margin is narrow).
    _, _, r90 = project_lens_norm(
        front_cal, 1.0, 0.0, 0.0, crop_ratio=crop_ratio, d_theta=base, rad_scale=rad_scale,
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
                            crop_ratio=crop_ratio, d_theta=s_rad + base, rad_scale=rad_scale,
                        )
                        u1, v1, r1 = project_lens_norm(
                            rear_cal, -dx, -dy, -dz,
                            crop_ratio=crop_ratio, d_theta=s_rad + base, rad_scale=rad_scale,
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
                        crop_ratio=crop_ratio, d_theta=base, rad_scale=rad_scale,
                    )
                    u1, v1, r1 = project_lens_norm(
                        rear_cal, -st_c * ca, -st_c * sa, ct_c,
                        crop_ratio=crop_ratio, d_theta=base, rad_scale=rad_scale,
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
                        crop_ratio=crop_ratio, d_theta=s_rad + base, rad_scale=rad_scale,
                    )
                    u1, v1, r1 = project_lens_norm(
                        rear_cal, -st * ca, -st * sa, -ct,
                        crop_ratio=crop_ratio, d_theta=s_rad + base, rad_scale=rad_scale,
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

    # The same tables as arrays, so that a frame is read at all of a step's positions in one go
    n_c, n_p = len(cands_deg), len(az_offs) * len(dt_offs)
    ncc_ok = np.zeros((n_bins, n_c), dtype=bool)
    ncc_s = np.zeros((n_bins, n_c))
    ncc_pen = np.zeros((n_bins, n_c))
    ncc_i0 = np.zeros((n_bins, n_c, n_p), dtype=np.intp)
    ncc_i1 = np.zeros((n_bins, n_c, n_p), dtype=np.intp)
    for bi, entries in enumerate(lut):
        for c, (s_rad, pen, idx0, idx1) in enumerate(entries):      # in the order they are tried
            ncc_ok[bi, c], ncc_s[bi, c], ncc_pen[bi, c] = True, s_rad, pen
            ncc_i0[bi, c], ncc_i1[bi, c] = idx0, idx1
    dp_pen = np.array([[[e[0] for e in m_s] for m_s in bi_m] for bi_m in dp_lut])
    dp_idx = np.array([[[e[1] for e in m_s] for m_s in bi_m] for bi_m in dp_lut], dtype=np.intp)
    for a in (ncc_ok, ncc_s, ncc_pen, ncc_i0, ncc_i1, dp_pen, dp_idx):
        a.flags.writeable = False
    return _SeamLuts(ncc_ok, ncc_s, ncc_pen, ncc_i0, ncc_i1, tuple(color_lut), dp_pen, dp_idx, tuple(valid_m))


def _lens_points(lens: LensCalib, crop_ratio: float, d: np.ndarray, d_theta: np.ndarray, size: int) -> np.ndarray:
    """:func:`project_lens_norm` for arrays, for a camera-model lens: flat pixel index in a ``size`` x ``size`` frame."""
    r = np.array(lens.rot)
    rx, ry, rz = (r[i, 0] * d[0] + r[i, 1] * d[1] + r[i, 2] * d[2] for i in range(3))
    xi, fx, fy, k1, k2, k3, k4, p1, p2 = lens.model
    th = np.clip(np.arccos(np.clip(rz, -1.0, 1.0)) + d_theta, 0.0, math.pi * 0.56)
    n = np.maximum(np.hypot(rx, ry), 1e-9)
    m = np.sin(th) / (np.cos(th) + xi)
    x, y, q = m * rx / n, m * ry / n, m * m
    g = 1.0 + q * (k1 + q * (k2 + q * (k3 + q * k4)))
    crop_h = lens.ref_h * crop_ratio
    u = 0.5 + (lens.cx_off + fx * (x * g + 2.0 * p1 * x * y + p2 * (q + 2.0 * x * x))) / crop_h
    v = 0.5 + (lens.cy_off + fy * (y * g + p1 * (q + 2.0 * y * y) + 2.0 * p2 * x * y)) / crop_h
    return np.clip((v * size).astype(np.intp), 0, size - 1) * size + np.clip((u * size).astype(np.intp), 0, size - 1)


_SEAM_BASES: dict = {}
_SEAM_BASE_LOCK = threading.Lock()


def seam_base(info: MediaInfo, calib: DualCalib) -> float:
    """How far the two lenses' pictures of distant things lie apart at the seam, as a shift per lens (rad).

    The factory model is exact inside each lens but leaves the two a constant angle apart where they meet
    (X4 about 3 deg, X4 Air about -1): all round the ring, in every clip.  Insta360's stitcher closes that near the seam; so
    does this one, by counting the parallax it looks for from here -- also where there is nothing to match
    (snow, sky).  Measured once per clip on eight moments: the shift most directions agree on, which nearby
    things (always further apart) do not move.  0 for a calibration without a camera model."""
    if not calib.front.model:
        return 0.0
    shift, _, _ = seam_evidence(info, calib)
    if shift is not None:
        return shift
    # The X4 +1.55 degree prior already includes a guard. Applying it on top of
    # a corrected profile (or a known bare X4) would count it a second time.
    if calib.lens_guard == "legacy" or (calib.lens_guard == "bare" and calib.camera == "Insta360 X4 Air"):
        return math.radians(SEAM_BASE_DEG.get(calib.camera, 0.0))
    return 0.0


def seam_evidence(info: MediaInfo, calib: DualCalib) -> tuple[float | None, int, int]:
    """Dominant radial shift in radians, number of agreeing patches and distinct sample times."""
    st = info.path.stat()
    key = (str(info.path.resolve()), st.st_size, st.st_mtime_ns, calib.front, calib.rear, calib.crop_ratio)
    with _SEAM_BASE_LOCK:
        if key not in _SEAM_BASES:
            _SEAM_BASES[key] = _measure_seam_base(info, calib)
        return _SEAM_BASES[key]


def _measure_seam_base(info: MediaInfo, calib: DualCalib) -> tuple[float | None, int, int]:
    size, n_az = 960, 72
    cand = np.radians(np.arange(-3.0, 4.51, 0.1))
    az = (np.arange(n_az) + 0.5) * (2.0 * math.pi / n_az)
    az = az[np.sin(az) > -0.6]                        # not the stick or whoever carries the camera
    da, dt = np.meshgrid(np.radians(np.linspace(-6.0, 6.0, 25)), np.radians(np.linspace(-1.5, 1.5, 11)), indexing="ij")
    a = az[:, None, None] + da.ravel()[None, None, :]
    th = np.broadcast_to(math.pi * 0.5 + dt.ravel()[None, None, :], a.shape)
    d = np.array([np.sin(th) * np.cos(a), np.sin(th) * np.sin(a), np.cos(th)])
    s = cand[None, :, None]
    at0 = _lens_points(calib.front, calib.crop_ratio, np.array([d[0], -d[1], d[2]]), s, size)
    at1 = _lens_points(calib.rear, calib.crop_ratio, np.array([-d[0], -d[1], -d[2]]), s, size)
    src = info
    lrv = paired_proxy(info.path) if info.kind == "dual2" else None
    if lrv is not None:
        try:
            src = inspect(lrv)
        except Exception:
            pass
    if src.kind == "dual2":
        graph = ";".join(f"[0:v:{i}]scale={size}:{size}:flags=area,format=gray[l{i}]" for i in (0, 1))
    else:
        w, h = src.width // 2, src.height
        graph = (f"[0:v]split=2[a][b];[a]crop={w}:{h}:{w}:0,scale={size}:{size}:flags=area,format=gray[l0];"
                 f"[b]crop={w}:{h}:0:0,scale={size}:{size}:flags=area,format=gray[l1]")
    found: list[float] = []
    moments: list[int] = []
    photo = info.path.suffix.lower() == ".insp"
    for k in range(1 if photo else 8):
        # the key frame there: any moment will do, and the frames after it cost seconds on two 8K streams
        # A single thread suffices for one key frame, including an 8K file without a proxy.
        threads = [] if calib.lens_guard == "legacy" else ["-threads", "1", "-filter_complex_threads", "1"]
        cmd = ["ffmpeg", "-v", "error", "-noaccurate_seek", *threads, "-skip_frame", "nokey",
               "-ss", f"{max(0.0, src.duration) * (k + 0.5) / 8.0:.3f}", "-i", str(src.path),
               "-filter_complex", graph + ";[l0][l1]vstack=inputs=2[o]", "-map", "[o]", "-frames:v", "1",
               "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        raw = subprocess.run(cmd, capture_output=True).stdout
        if len(raw) != 2 * size * size:
            continue
        y = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        p0, p1 = y[at0], y[at1 + size * size]
        p0 = p0 - p0.mean(axis=2, keepdims=True)
        p1 = p1 - p1.mean(axis=2, keepdims=True)
        v0, v1 = (p0 * p0).mean(axis=2), (p1 * p1).mean(axis=2)
        score = np.where((v0 > 36.0) & (v1 > 36.0), (p0 * p1).mean(axis=2) / np.sqrt(np.maximum(v0 * v1, 1e-6)), -1.0)
        best = score.argmax(axis=1)
        top = score[np.arange(len(az)), best]
        # a real match stands above what the other shifts give (an edge along the shift matches everywhere)
        clear = (top > 0.85) & (top - np.median(score, axis=1) > 0.25) & (best > 0) & (best < len(cand) - 1)
        found += cand[best[clear]].tolist()
        moments.extend([k] * int(clear.sum()))
    if len(found) >= 12:
        f = np.sort(np.array(found))
        half = math.radians(0.4)
        inside = [np.count_nonzero(np.abs(f - c) <= half) for c in f]
        peak = f[int(np.argmax(inside))]
        near = f[np.abs(f - peak) <= half]
        if len(near) >= max(8, 0.2 * len(f)):
            times = {t for t, v in zip(moments, found) if abs(v - peak) <= half}
            return float(np.median(near)), len(near), len(times)
    return None, 0, 0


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

    The sampled frames are read from ffmpeg one at a time (all of a 7-minute clip at once were
    3.6 GB).  Per frame, the two steps that read the most pixels -- the parallax match (72 bins x
    18 candidates x 15 points in each lens) and the cost of every seam position (72 x 17 x 5
    points with their neighbours) -- read them with numpy: 6-8 ms of Python a frame became 2 ms.
    The results are the scalar code's, number for number: sums are added in its order (a loop over
    the 15 points, arrays across bins and candidates), and whatever takes ``math.exp`` or ``**``
    (the bilateral smoothing) and the short loops over a ring of 72 bins (the path through the
    seam costs, the colour medians) are left as they were.  Most of a solve is ffmpeg decoding the
    preview file, which none of this changes.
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
    cmd = (["ffmpeg", "-v", "error"] + hwaccel_input_args() + seek
           + ["-i", str(src_info.path), "-filter_complex", fc,
              "-map", "[o]", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])

    dive_case_active = _dive_case_on(dive_case)
    if dive_case_active:
        calib = calib.for_dive()
    base = 0.0 if dive_case_active else seam_base(info, calib)

    y_plane = S * (2 * S)
    uv_plane = S2 * S
    frame_bytes = y_plane + 2 * uv_plane

    front_cal = calib.rear if swap else calib.front
    rear_cal = calib.front if swap else calib.rear

    # --- Explicit dive-case refraction (per-segment, from the plan / CLI) ---
    water_scale = 1.0
    air_scale = 1.0
    if dive_case_active:
        water_scale = FACTORY_REF_FOV / max(176.0, float(water_fov))
        air_scale = FACTORY_REF_FOV / max(176.0, float(air_fov))

    # --- Precomputed LUTs (for water_scale / air_scale) ---
    deltas_deg = _DP_DELTAS_DEG
    M = len(deltas_deg)
    dp_s_rad = [math.radians(d) for d in _DP_SHIFTS_DEG]
    n_dp_s = len(dp_s_rad)
    if dive_case_active:
        luts_water = _seam_luts(front_cal, rear_cal, calib.crop_ratio, water_scale, True, n_bins, S)
        luts_air = _seam_luts(front_cal, rear_cal, calib.crop_ratio, air_scale, False, n_bins, S)
    else:
        luts_water = luts_air = _seam_luts(front_cal, rear_cal, calib.crop_ratio, 1.0, False, n_bins, S, base)

    sp_w = [math.exp(-0.5 * (d / 1.6) ** 2) for d in range(9)]
    seam_sp_w = [math.exp(-0.5 * (d / 1.1) ** 2) for d in range(4)]
    seam_sp_den = sum(seam_sp_w[abs(d)] for d in range(-3, 4))
    n_col_bins = N_COL_BINS
    pois_az_w = [math.exp(-0.5 * (d / 1.8) ** 2) for d in range(8)]  # sigma = 9 deg on 72-bin ring
    start_b = n_bins // 4  # zenith sky (az = 90 deg) for clean circular wrap
    order = [(start_b + idx) % n_bins for idx in range(n_bins)]

    n_pts = len(_NCC_AZ_OFFS) * len(_NCC_DT_OFFS)
    inv_n = 1.0 / n_pts
    inv_w = 1.0 / len(_DP_WIN_PTS)
    bins = np.arange(n_bins)
    bins_col, m_row = bins[:, None], np.arange(M)[None, :]
    s_caps = np.array([max(0.0, 3.0 - abs(dd)) for dd in deltas_deg])[None, :]
    dp_s_rad_a = np.array(dp_s_rad)

    frame_s: list[list[float]] = []
    frame_seam: list[list[float]] = []
    # Per-keyframe, per-azimuth-bin [n_keys][n_col_bins] -> Poisson (dy_norm, du_norm, dv_norm)
    frame_gains: list[list[tuple[float, float, float]]] = []

    for k, frame in enumerate(_seam_frames(cmd, frame_bytes)):
        planes = memoryview(frame)
        yb = planes[:y_plane]
        ub = planes[y_plane: y_plane + uv_plane]
        vb = planes[y_plane + uv_plane:]
        ya = np.frombuffer(frame, dtype=np.uint8, count=y_plane)

        use_water = (not dive_case_active) or (
            water_weights([k * key_step / fps_video], water_segments)[0] >= 0.5)
        luts = luts_water if use_water else luts_air
        color_lut = luts.color
        valid_m = luts.valid_m
        valid_m_set = set(valid_m)

        # 1. Per-bin raw parallax NCC match: of the candidates in the order they are tried, the first
        #    with the best score (every bin and candidate at once; the 15 points one after another,
        #    which is the order the scalar code summed them in)
        a0 = ya[luts.ncc_i0].astype(np.int64)
        a1 = ya[luts.ncc_i1].astype(np.int64)
        m0 = a0.sum(axis=2) * inv_n
        m1 = a1.sum(axis=2) * inv_n
        v0 = np.zeros(m0.shape)
        v1 = np.zeros(m0.shape)
        cov = np.zeros(m0.shape)
        for p in range(n_pts):
            d0 = a0[:, :, p] - m0
            d1 = a1[:, :, p] - m1
            v0 += d0 * d0
            v1 += d1 * d1
            cov += d0 * d1
        tried = luts.ncc_ok & (v0 >= 144.0) & (v1 >= 144.0)
        ncc = cov / np.sqrt(np.where(tried, v0 * v1, 1.0))
        score = np.where(tried, ncc - luts.ncc_pen, -np.inf)
        best = score.argmax(axis=1)
        best_ncc = ncc[bins, best]
        found = (score[bins, best] > -1.0) & (best_ncc > 0.60)
        raw_s = np.where(found, luts.ncc_s[bins, best], 0.0).tolist()
        conf = np.where(found, np.minimum(1.0, (best_ncc - 0.5) * 2.0), 0.0).tolist()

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

        # 3. Overlap-bounded circular Viterbi DP optimal seam contour theta_seam(bi).  What a seam
        #    offset costs in a bin (the two lenses' difference and gradients at five points, at the
        #    parallax level nearest the bin's) is read for all bins and offsets at once ...
        s_clamped_deg = np.maximum(-0.25, np.minimum(s_caps, (np.array(bilat_s) * 57.2957795)[:, None]))
        si = np.clip(np.rint((s_clamped_deg + 0.25) * 4.0).astype(np.intp), 0, n_dp_s - 1)
        px = ya[luts.dp_idx[bins_col, m_row, si]].astype(np.int64)        # [bins, offsets, 5 points, 6 pixels]
        p0, p1 = px[..., 0], px[..., 3]
        diff_acc = np.abs(p0 - p1).sum(axis=2)
        grad_acc = (np.abs(p0 - px[..., 1]) + np.abs(p0 - px[..., 2])
                    + np.abs(p1 - px[..., 4]) + np.abs(p1 - px[..., 5])).sum(axis=2) * 0.5
        c_vals = ((diff_acc + 1.1 * grad_acc) * inv_w + luts.dp_pen[bins_col, m_row, si]).tolist()
        chosen_s_state = dp_s_rad_a[si].tolist()

        #    ... the path through them is found one bin after another
        dp_prev = [1e12] * M
        backptr = [[M // 2] * M for _ in range(n_bins)]

        for step, bi in enumerate(order):
            c_row = c_vals[bi]
            dp_cur = [1e12] * M
            bp_row = backptr[step]
            for m in valid_m:
                c_val = c_row[m]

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

        fs_k = [0.0] * n_bins
        fd_k = [0.0] * n_bins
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
        frame_s.append(fs_k)
        frame_seam.append(fd_k)
        frame_gains.append([(0.0, 0.0, 0.0)] * n_col_bins)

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

    n_keys = len(frame_s)
    if n_keys == 0:
        # (one buffer of everything used to be indexed past its end here: the same error, said plainly)
        raise IndexError(f"no frames to solve the seam on ({src_info.path.name}"
                         + (f", {window[1]:.2f} s from {window[0]:.2f} s)" if window else ")"))

    water_probs = [0.0] * n_keys
    rad_scales = [1.0] * n_keys
    submerged_frac = 0.0
    if dive_case_active:
        key_times = [k * key_step / fps_video for k in range(n_keys)]
        water_probs = water_weights(key_times, water_segments)
        submerged_frac = sum(1 for wp in water_probs if wp >= 0.5) / max(1, n_keys)
        for k in range(n_keys):
            rad_scales[k] = air_scale + (water_scale - air_scale) * water_probs[k]

    def over_time(values: list, weights: list[float]) -> list[float]:
        """Gaussian over neighbouring keys, the weights of those past either end left out.  The
        neighbours are added in the scalar loop's order (earliest first), all keys at once."""
        a = np.array(values, dtype=np.float64)
        num = np.zeros(a.shape)
        den = np.zeros(n_keys)
        rad = len(weights) - 1
        for d in range(-rad, rad + 1):
            lo, hi = max(0, -d), min(n_keys, n_keys - d)
            if hi > lo:
                num[lo:hi] += weights[abs(d)] * a[lo + d:hi + d]
                den[lo:hi] += weights[abs(d)]
        return (num / den.reshape((n_keys,) + (1,) * (a.ndim - 1))).ravel().tolist()

    # Temporal Gaussian smoothing across keyframes (sigma = 0.9 samples = 0.15s at 6 fps)
    tm_s_w = [math.exp(-0.5 * (d / 0.9) ** 2) for d in range(4)]
    flat_shifts = over_time(frame_s, tm_s_w)
    if base:
        flat_shifts = [s + base for s in flat_shifts]
    flat_seam = over_time(frame_seam, tm_s_w)

    tm_c_sig = 1.2 if dive_case_active else 2.5
    tm_c_rad = 4 if dive_case_active else 8
    tm_c_w = [math.exp(-0.5 * (d / tm_c_sig) ** 2) for d in range(tm_c_rad + 1)]
    flat_gains = over_time(frame_gains, tm_c_w)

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
