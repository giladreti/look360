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
import math
import re
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .gyro import INSV_MAGIC, Mat3, matmul, matvec
from .media import MediaInfo, inspect, paired_proxy
from .util import hwaccel_input_args

# Empirical ratio between full 6000px sensor height in Record 0x0101 and the
# active square crop encoded into X4 5.7K/LRV dual-fisheye video streams
# (calibrated to sub-pixel horizon alignment: r(90°) ≈ 1347 px on 2880×2880).
DEFAULT_CROP_RATIO = 6260.0 / 6000.0

# Adaptive Insta360 X4 Invisible Dive Case refraction defaults:
# In seawater (n=1.333), the outer acrylic dome index-matches water (190°);
# in air (n=1.0), dome refraction compresses the hemisphere inward (209°).
DEFAULT_DIVE_AIR_FOV = 209.0
DEFAULT_DIVE_WATER_FOV = 190.0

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
                return None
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
    # Flat row-major [n_keys * 3]: per-keyframe (gain_y, du_norm, dv_norm) in OpenCL [0..1] units
    color_gains: list[float]
    # Per-keyframe dive-case refraction scale (1.0 for bare lens or underwater; ~0.909 in air dome)
    rad_scales: list[float] = field(default_factory=list)
    water_probs: list[float] = field(default_factory=list)
    dive_case_active: bool = False
    submerged_frac: float = 0.0


def _dive_case_on(dive_case: str | bool | None) -> bool:
    if isinstance(dive_case, bool) or dive_case is None:
        return bool(dive_case)
    s = str(dive_case).strip().lower()
    if s in ("on", "true", "yes", "1", "invisible"):
        return True
    if s in ("off", "false", "no", "0", ""):
        return False
    raise ValueError(f"invalid dive_case {dive_case!r} (expected 'on' or 'off')")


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
) -> SeamFlowSolution:
    """Solve bilateral 1D epipolar parallax, circular Viterbi optimal seam, YUV matching & dive-case refraction.

    Decodes the paired ``.lrv`` proxy (when available) or downscaled ``.insv`` at
    ``sample_fps`` into raw YUV420p and evaluates precomputed coordinate LUTs
    along the 90-degree seam circle (~3-5 seconds for a full 30s clip).

    With ``dive_case="on"`` the clip is treated as shot inside an Invisible Dive
    Case: every keyframe uses the in-air dome refraction (``air_fov``, default
    209 deg) except inside the explicit ``water_segments`` ``[(start, end), ...]``
    (seconds), which use ``water_fov`` (default 190 deg). Boundaries cross-fade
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

    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error"] + hwaccel_input_args()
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
        water_scale = DEFAULT_DIVE_WATER_FOV / max(180.5, float(water_fov))
        air_scale = DEFAULT_DIVE_WATER_FOV / max(180.5, float(air_fov))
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

    def _build_luts(rad_scale: float):
        lut = []
        color_lut = []
        dp_lut = []
        r_valid_ncc = 1422.0 * rad_scale
        r_valid_col = 1380.0 * rad_scale
        r_rim_dp = 1398.0 * rad_scale
        r_nadir_dp = 1352.0 * rad_scale

        for bi in range(n_bins):
            az = (bi + 0.5) * (2.0 * math.pi / n_bins)
            is_nadir = (math.sin(az) < -0.82)
            bin_entries = []
            bin_col: dict[int, tuple[int, int, int, int]] = {}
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

                    ca, sa = math.cos(az), math.sin(az)
                    u0, v0, r0 = project_lens_norm(
                        front_cal, ca, -sa, 0.0,
                        crop_ratio=calib.crop_ratio, d_theta=s_rad, rad_scale=rad_scale,
                    )
                    u1, v1, r1 = project_lens_norm(
                        rear_cal, -ca, -sa, 0.0,
                        crop_ratio=calib.crop_ratio, d_theta=s_rad, rad_scale=rad_scale,
                    )
                    if r0 <= r_valid_col and r1 <= r_valid_col:
                        y0_i = int(v0 * S) * S + int(u0 * S)
                        y1_i = (S + int(v1 * S)) * S + int(u1 * S)
                        uv0_i = int(v0 * S2) * S2 + int(u0 * S2)
                        uv1_i = (S2 + int(v1 * S2)) * S2 + int(u1 * S2)
                        bin_col[ci] = (y0_i, y1_i, uv0_i, uv1_i)
            lut.append(bin_entries)
            color_lut.append(bin_col)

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
        return lut, color_lut, dp_lut

    if dive_case_active:
        lut_water, col_water, dp_water = _build_luts(water_scale)
        lut_air, col_air, dp_air = _build_luts(air_scale)
    else:
        lut_water, col_water, dp_water = _build_luts(1.0)
        lut_air, col_air, dp_air = lut_water, col_water, dp_water

    sp_w = [math.exp(-0.5 * (d / 1.6) ** 2) for d in range(9)]
    seam_sp_w = [math.exp(-0.5 * (d / 1.1) ** 2) for d in range(4)]
    seam_sp_den = sum(seam_sp_w[abs(d)] for d in range(-3, 4))
    start_b = n_bins // 4  # zenith sky (az = 90 deg) for clean circular wrap
    order = [(start_b + idx) % n_bins for idx in range(n_bins)]

    n_pts = len(az_offs) * len(dt_offs)
    inv_n = 1.0 / n_pts
    inv_w = 1.0 / len(win_pts)

    frame_s = [[0.0] * n_bins for _ in range(n_keys)]
    frame_seam = [[0.0] * n_bins for _ in range(n_keys)]
    raw_gains = [[1.0, 0.0, 0.0] for _ in range(n_keys)]

    for k in range(n_keys):
        base = k * frame_bytes
        yb = memoryview(raw)[base: base + y_plane]
        ub = memoryview(raw)[base + y_plane: base + y_plane + uv_plane]
        vb = memoryview(raw)[base + y_plane + uv_plane: base + frame_bytes]

        use_water = (not dive_case_active) or (water_probs[k] >= 0.5)
        lut = lut_water if use_water else lut_air
        color_lut = col_water if use_water else col_air
        dp_lut = dp_water if use_water else dp_air

        # 1. Per-bin raw parallax NCC match
        raw_s = [0.0] * n_bins
        conf = [0.0] * n_bins
        chosen_ci = [2] * n_bins
        for bi in range(n_bins):
            entries = lut[bi]
            if not entries:
                continue
            best_score = -1.0
            best_s = 0.0
            best_ncc = 0.0
            best_ci = 2
            for ci_local, (s_rad, pen, idx0, idx1) in enumerate(entries):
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
                    best_ci = ci_local
            if best_ncc > 0.60:
                raw_s[bi] = best_s
                conf[bi] = min(1.0, (best_ncc - 0.5) * 2.0)
                chosen_ci[bi] = best_ci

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

        # 3. Circular Viterbi DP optimal seam contour theta_seam(bi) in [-4.0..+4.0] deg
        dp_prev = [0.0] * M
        backptr = [[0] * M for _ in range(n_bins)]
        chosen_s_state = [[0.0] * M for _ in range(n_bins)]

        for step, bi in enumerate(order):
            bs_deg = bilat_s[bi] * 57.2957795
            bi_lut = dp_lut[bi]
            dp_cur = [0.0] * M
            bp_row = backptr[step]
            s_row = chosen_s_state[bi]
            for m in range(M):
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
                        v = dp_prev[pm] + 1.5 * abs(m - pm)
                        if v < bv:
                            bv = v
                            bpm = pm
                    dp_cur[m] = bv + c_val
                    bp_row[m] = bpm
            dp_prev = dp_cur

        cur_m = min(range(M), key=lambda m: dp_prev[m])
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

        # 4. Per-keyframe YUV seam color/exposure match
        if color_match:
            y_ratios: list[float] = []
            u_diffs: list[int] = []
            v_diffs: list[int] = []
            for bi in range(n_bins):
                col_map = color_lut[bi]
                if not col_map:
                    continue
                ci = chosen_ci[bi] if chosen_ci[bi] in col_map else (2 if 2 in col_map else next(iter(col_map)))
                y0_i, y1_i, uv0_i, uv1_i = col_map[ci]
                yv0, yv1 = yb[y0_i], yb[y1_i]
                if 25 < yv0 < 230 and 25 < yv1 < 230:
                    y_ratios.append(yv1 / yv0)
                    u_diffs.append(ub[uv1_i] - ub[uv0_i])
                    v_diffs.append(vb[uv1_i] - vb[uv0_i])
            if len(y_ratios) >= 12:
                y_ratios.sort()
                u_diffs.sort()
                v_diffs.sort()
                med_yr = y_ratios[len(y_ratios) // 2]
                med_ud = u_diffs[len(u_diffs) // 2]
                med_vd = v_diffs[len(v_diffs) // 2]
                gy = max(0.85, min(1.18, math.sqrt(med_yr)))
                du = max(-14.0, min(14.0, med_ud * 0.5)) / 255.0
                dv = max(-14.0, min(14.0, med_vd * 0.5)) / 255.0
                raw_gains[k] = [gy, du, dv]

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

    tm_c_sig = 1.2 if dive_case_active else 3.0
    tm_c_rad = 4 if dive_case_active else 9
    tm_c_w = [math.exp(-0.5 * (d / tm_c_sig) ** 2) for d in range(tm_c_rad + 1)]
    flat_gains: list[float] = []
    for k in range(n_keys):
        g_acc = [0.0, 0.0, 0.0]
        den = 0.0
        for d in range(-tm_c_rad, tm_c_rad + 1):
            kk = k + d
            if 0 <= kk < n_keys:
                w = tm_c_w[abs(d)]
                g_acc[0] += w * raw_gains[kk][0]
                g_acc[1] += w * raw_gains[kk][1]
                g_acc[2] += w * raw_gains[kk][2]
                den += w
        flat_gains.extend((g_acc[0] / den, g_acc[1] / den, g_acc[2] / den))

    return SeamFlowSolution(
        n_keys=n_keys,
        n_bins=n_bins,
        key_step_frames=key_step,
        shifts_rad=flat_shifts,
        seam_delta_rad=flat_seam,
        color_gains=flat_gains,
        rad_scales=rad_scales,
        water_probs=water_probs,
        dive_case_active=dive_case_active,
        submerged_frac=submerged_frac,
    )
