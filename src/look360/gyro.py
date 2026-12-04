"""Insta360 .insv 6-axis IMU parser and FlowState 3D SO(3) stabilization.

Reads the 1000 Hz gyroscope & accelerometer track (Record ``0x0003``) and
per-frame hardware timestamps (Record ``0x0004``) embedded in the Insta360 X4
``.insv`` binary trailer, integrates camera orientation in 3D ``SO(3)``, and
computes a single gravity-leveled world reference frame so ``ffmpeg v360``
renders zero-warp, horizon-leveled, zero-edge-wobble flat video in a single
pass.
"""
from __future__ import annotations

import bisect
import functools
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from .media import resolve_card_path
from .util import ffprobe, run

INSV_MAGIC = b"8db42d694ccc418790edff439fe026bf"

# Fallback IMU constants when Record 0x0101 metadata is unavailable;
# normally read per-clip from Record 0x0101 field 24 (first_frame_timestamp,
# exact 0 us match into Record 0x0004) and field 65 (gyro_range / 32768).
DEFAULT_LAG_US = 130_000
DEFAULT_GYRO_SCALE = 2000.0 / 32768.0    # 0.061035 deg/s per signed 16-bit LSB (±2000 dps)

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]

IDENTITY_3: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


# ------------------------------------------------------------------ SO(3) math

def matmul(a: Mat3, b: Mat3) -> Mat3:
    return (
        (
            a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0],
            a[0][0] * b[0][1] + a[0][1] * b[1][1] + a[0][2] * b[2][1],
            a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2] * b[2][2],
        ),
        (
            a[1][0] * b[0][0] + a[1][1] * b[1][0] + a[1][2] * b[2][0],
            a[1][0] * b[0][1] + a[1][1] * b[1][1] + a[1][2] * b[2][1],
            a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2] * b[2][2],
        ),
        (
            a[2][0] * b[0][0] + a[2][1] * b[1][0] + a[2][2] * b[2][0],
            a[2][0] * b[0][1] + a[2][1] * b[1][1] + a[2][2] * b[2][1],
            a[2][0] * b[0][2] + a[2][1] * b[1][2] + a[2][2] * b[2][2],
        ),
    )


def mat_t(a: Mat3) -> Mat3:
    return (
        (a[0][0], a[1][0], a[2][0]),
        (a[0][1], a[1][1], a[2][1]),
        (a[0][2], a[1][2], a[2][2]),
    )


def matvec(a: Mat3, v: Vec3) -> Vec3:
    return (
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    )


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def norm(v: Vec3) -> Vec3:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n == 0.0:
        return (0.0, 0.0, 0.0)
    inv = 1.0 / n
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def orthonormalize(m: Mat3) -> Mat3:
    """Re-orthonormalize a 3x3 rotation matrix via Gram-Schmidt on its columns."""
    c0 = norm((m[0][0], m[1][0], m[2][0]))
    c1_raw = (m[0][1], m[1][1], m[2][1])
    d01 = dot(c0, c1_raw)
    c1 = norm((c1_raw[0] - d01 * c0[0], c1_raw[1] - d01 * c0[1], c1_raw[2] - d01 * c0[2]))
    c2 = cross(c0, c1)
    return (
        (c0[0], c1[0], c2[0]),
        (c0[1], c1[1], c2[1]),
        (c0[2], c1[2], c2[2]),
    )


def r_yaw(deg: float) -> Mat3:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def r_pitch_up(deg: float) -> Mat3:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return ((1.0, 0.0, 0.0), (0.0, c, s), (0.0, -s, c))


def r_roll(deg: float) -> Mat3:
    # Matches ffmpeg v360's roll sign convention (r_sgn = -1.0 verified at yaw=180).
    rad = math.radians(deg)
    c, s = math.cos(rad), -math.sin(rad)
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def v360_matrix(yaw: float, pitch: float, roll: float = 0.0) -> Mat3:
    """3x3 rotation matching ``ffmpeg v360`` default ``rorder=ypr``."""
    return matmul(matmul(r_yaw(yaw), r_pitch_up(pitch)), r_roll(roll))


def decompose_v360(m: Mat3) -> tuple[float, float, float]:
    """Decompose a 3x3 rotation matrix into ``ffmpeg v360`` ``(yaw, pitch, roll)`` degrees."""
    sp = max(-0.999999, min(0.999999, m[1][2]))
    pitch = math.degrees(math.asin(sp))
    if abs(sp) > 0.99999:
        # Gimbal lock at zenith/nadir: fold yaw into roll cleanly
        yaw = 0.0
        roll = math.degrees(math.atan2(-m[0][1], m[0][0]))
        return yaw, pitch, roll
    yaw = math.degrees(math.atan2(m[0][2], m[2][2]))
    r_yp = matmul(r_yaw(yaw), r_pitch_up(pitch))
    r_rem = matmul(mat_t(r_yp), m)
    roll = math.degrees(math.atan2(-r_rem[1][0], r_rem[0][0]))
    return yaw, pitch, roll


# ----------------------------------------------------------- .insv IMU trailer

@dataclass(frozen=True)
class ImuTrack:
    insv_path: Path
    # Each sample: (ts_us, ax, ay, az, gx, gy, gz) with signed 16-bit ints (-32768..32767)
    imu: tuple[tuple[int, int, int, int, int, int, int], ...]
    # Per-frame hardware capture timestamps in microseconds (Record 0x0004)
    frame_ts: tuple[int, ...]
    # Exact hardware timestamp (us) of video frame 0 (Record 0x0101 field 24)
    first_frame_ts: int | None = None
    # Hardware gyro deg/s per LSB from Record 0x0101 field 65 (gyro_range / 32768)
    gyro_scale: float | None = None
    # Sensor readout time of one frame in milliseconds (Record 0x0101 field 25, rolling_shutter_time)
    rolling_shutter_ms: float | None = None


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    return val, pos


def _parse_r101_imu_meta(r101: bytes) -> tuple[int | None, float | None, float | None]:
    """Decode ``first_frame_timestamp`` (field 24), ``rolling_shutter_time`` (field 25, ms) and
    ``gyro_range`` (field 65.2) from Record 0x0101."""
    first_frame_ts: int | None = None
    gyro_scale: float | None = None
    rolling_ms: float | None = None
    i = 0
    n = len(r101)
    while i < n:
        key, i = _read_varint(r101, i)
        fn, wt = key >> 3, key & 7
        if wt == 0:
            val, i = _read_varint(r101, i)
            if fn == 24 and val > 0:
                first_frame_ts = val
        elif wt == 1:
            if fn == 25 and i + 8 <= n:
                val_d = struct.unpack_from("<d", r101, i)[0]
                if 0.5 <= val_d <= 40.0:
                    rolling_ms = val_d
            i += 8
        elif wt == 2:
            ln, i = _read_varint(r101, i)
            if fn == 65 and i + ln <= n:
                sub = r101[i:i + ln]
                si = 0
                while si < len(sub):
                    sk, si = _read_varint(sub, si)
                    sfn, swt = sk >> 3, sk & 7
                    if swt == 0:
                        sv, si = _read_varint(sub, si)
                        if sfn == 2 and 100 <= sv <= 16000:
                            gyro_scale = sv / 32768.0
                    elif swt == 1:
                        si += 8
                    elif swt == 2:
                        sln, si = _read_varint(sub, si)
                        si += sln
                    elif swt == 5:
                        si += 4
                    else:
                        break
            i += ln
        elif wt == 5:
            i += 4
        else:
            break
    return first_frame_ts, gyro_scale, rolling_ms


def parse_insv_imu(insv_path: Path) -> ImuTrack | None:
    """Read Record ``0x0003`` (1000 Hz IMU), ``0x0004`` (frame timestamps), and ``0x0101`` sync metadata."""
    path = Path(insv_path)
    if not path.is_file():
        return None
    r101: bytes = b""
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

            # v3 directory header immediately before the 72-byte footer
            f.seek(sz - 78)
            rec_id, rec_len = struct.unpack("<HI", f.read(6))
            if rec_id != 0 or rec_len < 10 or rec_len > extra_size - 78:
                return None
            f.seek(sz - 78 - rec_len)
            tbl = f.read(rec_len)
            records: dict[int, tuple[int, int]] = {}
            for off in range(0, len(tbl) - 9, 10):
                rid, rlen, roff = struct.unpack("<HII", tbl[off:off + 10])
                records[rid] = (rlen, roff)

            if 0x0003 not in records or 0x0004 not in records:
                return None
            r3_len, r3_off = records[0x0003]
            r4_len, r4_off = records[0x0004]
            if r3_len < 20 or r4_len < 16:
                return None
            if r3_off + r3_len > extra_size or r4_off + r4_len > extra_size:
                return None

            f.seek(start_meta + r3_off)
            r3 = f.read(r3_len)
            f.seek(start_meta + r4_off)
            r4 = f.read(r4_len)
            if 0x0101 in records:
                r101_len, r101_off = records[0x0101]
                if 0 < r101_len <= extra_size and r101_off + r101_len <= extra_size:
                    f.seek(start_meta + r101_off)
                    r101 = f.read(r101_len)
    except OSError:
        return None

    n_imu = len(r3) // 20
    n_frm = len(r4) // 16
    if n_imu < 10 or n_frm < 2:
        return None

    imu = tuple(
        (ts, ax - 32768, ay - 32768, az - 32768, gx - 32768, gy - 32768, gz - 32768)
        for ts, ax, ay, az, gx, gy, gz in (
            struct.unpack_from("<Q6H", r3, i * 20) for i in range(n_imu)
        )
    )
    frame_ts = tuple(
        struct.unpack_from("<Q", r4, i * 16)[0] for i in range(n_frm)
    )
    first_frame_ts, gyro_scale, rolling_ms = _parse_r101_imu_meta(r101) if r101 else (None, None, None)
    return ImuTrack(
        insv_path=path,
        imu=imu,
        frame_ts=frame_ts,
        first_frame_ts=first_frame_ts,
        gyro_scale=gyro_scale,
        rolling_shutter_ms=rolling_ms,
    )


# Clips at least this long get their gyro bias estimated and removed before leveling.  A consumer
# MEMS gyro is off by a few tenths of a degree per second: invisible over a one-minute clip
# (which is why shorter clips keep the plain integration, bit for bit), but tens of degrees of
# horizon tilt over several minutes.
DRIFT_MIN_SECONDS = 90.0


def _rot_exp(v: Vec3) -> Mat3:
    """Rotation matrix of the rotation vector ``v`` (rad)."""
    th = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if th < 1e-12:
        return IDENTITY_3
    x, y, z = v[0] / th, v[1] / th, v[2] / th
    c, sn = math.cos(th), math.sin(th)
    t = 1.0 - c
    return (
        (c + x * x * t, x * y * t - z * sn, x * z * t + y * sn),
        (y * x * t + z * sn, c + y * y * t, y * z * t - x * sn),
        (z * x * t - y * sn, z * y * t + x * sn, c + z * z * t),
    )


def _solve3(a: list[list[float]], b: list[float]) -> tuple[float, float, float]:
    """Solve the 3x3 system ``a x = b`` (Cramer's rule; ``a`` is symmetric positive definite here)."""
    det = (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
           - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
           + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    if abs(det) < 1e-18:
        return (0.0, 0.0, 0.0)
    out = []
    for k in range(3):
        m = [row[:] for row in a]
        for r in range(3):
            m[r][k] = b[r]
        out.append((m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                    - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                    + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])) / det)
    return (out[0], out[1], out[2])


def _accel_frames(frm_ts: list[int], imu: list, lag_us: int) -> tuple[list, list[float], list[float]]:
    """Per video frame: accelerometer up (camera sphere, unit) or ``None``, its magnitude, and the
    relative spread of the magnitude within the frame interval (vibration: ~0 standing, >0.1 riding)."""
    n = len(frm_ts)
    ups: list[Vec3 | None] = [None] * n
    mags = [0.0] * n
    spread = [1.0] * n
    j = 0
    n_imu = len(imu)
    for f in range(n):
        t_a = frm_ts[f] + lag_us
        t_b = (frm_ts[f + 1] if f + 1 < n else frm_ts[f] + 33_367) + lag_us
        while j < n_imu and imu[j][0] < t_a:
            j += 1
        ax = ay = az = m1 = m2 = 0.0
        k = j
        while k < n_imu and imu[k][0] < t_b:
            sx, sy, sz = imu[k][1], imu[k][2], imu[k][3]
            ax += sx; ay += sy; az += sz
            m = math.sqrt(sx * sx + sy * sy + sz * sz)
            m1 += m; m2 += m * m
            k += 1
        if k > j:
            cnt = k - j
            ax, ay, az = ax / cnt, ay / cnt, az / cnt
            mag = math.sqrt(ax * ax + ay * ay + az * az)
            if mag > 1.0:
                # Verified X4 accelerometer -> camera-sphere UP mapping: (+az, -ax, +ay)
                ups[f] = (az / mag, -ax / mag, ay / mag)
                mags[f] = mag
                mean = m1 / cnt
                spread[f] = math.sqrt(max(0.0, m2 / cnt - mean * mean)) / mean if mean > 0.0 else 1.0
    return ups, mags, spread


def _slow_up_reference(r_c: list[Mat3], frm_ts: list[int], imu: list, lag_us: int) -> list[Vec3] | None:
    """World up per frame (t=0 frame), following what is left of the gyro drift after the bias fit.

    Only moments when the camera is carried quietly count (accelerometer magnitude at 1 g and
    steady within the frame); they are averaged with a 15 s Gaussian.  Across a stretch of real
    acceleration -- a zipline run, a jump -- nothing counts, so the reference there is carried
    over from the quiet moments before and after it rather than bent by the ride.
    """
    n = len(r_c)
    ups, mags, spread = _accel_frames(frm_ts, imu, lag_us)
    good = sorted(m for m in mags if m > 0.0)
    if len(good) < 100:
        return None
    med = good[len(good) // 2]
    t0 = frm_ts[0]
    n_sec = int((frm_ts[n - 1] - t0) / 1e6) + 2
    acc = [[0.0, 0.0, 0.0, 0.0] for _ in range(n_sec)]              # per second: weighted up sum + weight
    for f in range(n):
        u = ups[f]
        if u is None:
            continue
        dev = (mags[f] / med - 1.0) / 0.03
        wgt = math.exp(-dev * dev - (spread[f] / 0.03) ** 2)
        if wgt < 1e-4:
            continue
        u_w = matvec(mat_t(r_c[f]), u)
        a = acc[int((frm_ts[f] - t0) / 1e6)]
        a[0] += wgt * u_w[0]; a[1] += wgt * u_w[1]; a[2] += wgt * u_w[2]; a[3] += wgt
    if sum(a[3] for a in acc) < 30.0:
        return None
    sigma = 15.0
    ref_sec: list[Vec3] = []
    for i in range(n_sec):
        sx = sy = sz = 0.0
        for k in range(n_sec):
            if acc[k][3] <= 0.0:
                continue
            g = math.exp(-0.5 * ((k - i) / sigma) ** 2)
            sx += g * acc[k][0]; sy += g * acc[k][1]; sz += g * acc[k][2]
        v = norm((sx, sy, sz))
        ref_sec.append(v if v != (0.0, 0.0, 0.0) else (ref_sec[-1] if ref_sec else (0.0, 1.0, 0.0)))
    out: list[Vec3] = []
    for f in range(n):
        x = (frm_ts[f] - t0) / 1e6 - 0.5                           # second bins are centred at +0.5 s
        i = max(0, min(n_sec - 2, int(math.floor(x))))
        t = max(0.0, min(1.0, x - i))
        a, b = ref_sec[i], ref_sec[i + 1]
        out.append(norm((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)))
    return out


def _remove_gyro_bias(
    r_all: list[Mat3],
    frm_ts: list[int],
    imu: list,
    lag_us: int,
) -> list[Mat3]:
    """Re-integrate ``r_all`` with the constant gyro bias removed.

    Gravity is the reference: with a bias-free gyro, the accelerometer's up direction rotated
    back into the t=0 frame is the same vector all through the clip; a constant bias makes it
    wander.  The bias rotation rate ``c`` (rad/s, camera frame) that keeps it still is found by
    a few Gauss-Newton steps on that drift (robustly weighted, so stretches of real acceleration
    -- footsteps, a zipline run -- count little), re-applying it frame by frame each step.
    Only the tilt components are observable this way; rotation about the vertical is left alone.
    """
    n = len(r_all)
    ups, mags, _ = _accel_frames(frm_ts, imu, lag_us)
    good = sorted(m for m in mags if m > 0.0)
    if len(good) < 100:
        return r_all
    med = good[len(good) // 2]
    dts = [0.0] + [max(0.0, (frm_ts[f] - frm_ts[f - 1]) / 1e6) for f in range(1, n)]
    deltas = [IDENTITY_3] + [matmul(r_all[f], mat_t(r_all[f - 1])) for f in range(1, n)]
    step = max(1, n // 3000)

    c: Vec3 = (0.0, 0.0, 0.0)
    r_c = r_all
    for _ in range(10):
        # drift-corrected orientations and the running integral P_f = sum_j R_c[j]^T dt_j
        r_c = [r_all[0]]
        p_cum = [[0.0] * 3 for _ in range(3)]
        samples = []
        for f in range(1, n):
            cur = matmul(_rot_exp((c[0] * dts[f], c[1] * dts[f], c[2] * dts[f])), matmul(deltas[f], r_c[-1]))
            if f % 64 == 0:
                cur = orthonormalize(cur)
            r_c.append(cur)
            for a in range(3):
                for b in range(3):
                    p_cum[a][b] += cur[b][a] * dts[f]
            u = ups[f]
            if f % step == 0 and u is not None and 0.9 * med <= mags[f] <= 1.1 * med:
                samples.append((matvec(mat_t(cur), u), [row[:] for row in p_cum]))
        if len(samples) < 50:
            return r_all
        g = norm((sum(s[0][0] for s in samples), sum(s[0][1] for s in samples), sum(s[0][2] for s in samples)))
        # one Gauss-Newton step:  u_w(f) + [u_w(f)]x P_f dc = g
        # (Cauchy weights at twice the median residual, never tighter than ~3 deg: wide open while
        # the drift is still large, selective once only real accelerations stand out)
        errs = sorted((s[0][0] - g[0]) ** 2 + (s[0][1] - g[1]) ** 2 + (s[0][2] - g[2]) ** 2 for s in samples)
        scale2 = max(0.0025, 4.0 * errs[len(errs) // 2])
        ata = [[0.0] * 3 for _ in range(3)]
        atb = [0.0] * 3
        for u_w, p in samples:
            e = (u_w[0] - g[0], u_w[1] - g[1], u_w[2] - g[2])
            wgt = 1.0 / (1.0 + (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]) / scale2)
            jac = [cross(u_w, (p[0][k], p[1][k], p[2][k])) for k in range(3)]         # columns of [u_w]x P
            for a in range(3):
                atb[a] -= wgt * dot(jac[a], e)
                for b in range(3):
                    ata[a][b] += wgt * dot(jac[a], jac[b])
        lam = 1e-3 * (ata[0][0] + ata[1][1] + ata[2][2]) / 3.0 + 1e-9
        for a in range(3):
            ata[a][a] += lam
        dc = _solve3(ata, atb)
        c = (c[0] + dc[0], c[1] + dc[1], c[2] + dc[2])
        if math.sqrt(dc[0] ** 2 + dc[1] ** 2 + dc[2] ** 2) < math.radians(0.002):
            break
    # final pass with the converged bias
    out = [r_all[0]]
    for f in range(1, n):
        cur = matmul(_rot_exp((c[0] * dts[f], c[1] * dts[f], c[2] * dts[f])), matmul(deltas[f], out[-1]))
        out.append(orthonormalize(cur))
    return out


def _frame_clock(track: ImuTrack, lag_us: int | None, scale_g: float | None) -> tuple[tuple[int, ...], int, float]:
    """``(frame timestamps starting at video frame 0, lag in us, gyro deg/s per LSB)`` of a clip."""
    frm_ts = track.frame_ts
    eff_scale = track.gyro_scale if scale_g is None and track.gyro_scale is not None else (
        DEFAULT_GYRO_SCALE if scale_g is None else scale_g
    )
    if lag_us is None:
        if track.first_frame_ts is not None:
            # Align video frame 0 directly to Record 0x0101 field 24 (first_frame_timestamp)
            f0_idx = min(range(len(frm_ts)), key=lambda i: abs(frm_ts[i] - track.first_frame_ts))
            if abs(frm_ts[f0_idx] - track.first_frame_ts) < 100_000 and len(frm_ts) - f0_idx >= 2:
                frm_ts = frm_ts[f0_idx:]
                eff_lag = 0
            else:
                eff_lag = DEFAULT_LAG_US
        else:
            eff_lag = DEFAULT_LAG_US
    else:
        eff_lag = lag_us
    return frm_ts, eff_lag, eff_scale


# Rolling shutter of the X4 sensors (calibrated on a zipline clip, see AGENTS.md section 3 item 13):
# how many rotation samples describe one readout, the order the lens image is read in (+1: its first
# row first), how much later than the frame's own timestamp the middle row is exposed (ms; this is
# also where a constant gyro / video offset ends up), and whether the rear lens image runs the other
# way.
RS_SAMPLES = 5
RS_SIGN = 1.0
RS_OFFSET_MS = 1.0
RS_AXIS = 0
RS_REAR_FLIP = False


def _rot_log(m: Mat3) -> Vec3:
    """Rotation vector (axis * angle, rad) of a rotation matrix."""
    c = max(-1.0, min(1.0, 0.5 * (m[0][0] + m[1][1] + m[2][2] - 1.0)))
    th = math.acos(c)
    k = 0.5 if th < 1.0e-6 else th / (2.0 * math.sin(th))
    return (k * (m[2][1] - m[1][2]), k * (m[0][2] - m[2][0]), k * (m[1][0] - m[0][1]))


def rolling_shutter_vectors(
    insv_path: Path,
    f_start: int,
    f_end: int,
    *,
    readout_s: float,
    offset_s: float = 0.0,
    n: int = 5,
    lag_us: int | None = None,
    scale_g: float | None = None,
) -> list[tuple[float, ...]] | None:
    """Rolling-shutter table for frames ``f_start`` .. ``f_end - 1``: per frame ``n`` rotation
    vectors (camera-sphere frame, radians), flattened.  Vector ``k`` is the rotation that takes the
    camera ray of a still world point at the frame's own timestamp to its ray at
    ``timestamp + offset_s + readout_s * (k / (n - 1) - 0.5)`` -- the moment the sensor row at
    ``k / (n - 1)`` of the readout is exposed -- integrated from the 1000 Hz gyro exactly like the
    per-frame rotations (a negative ``readout_s`` reads the rows in the opposite order).
    """
    track = parse_insv_imu(Path(insv_path))
    if track is None or n < 2:
        return None
    imu = track.imu
    frm_ts, eff_lag, eff_scale = _frame_clock(track, lag_us, scale_g)
    ts = [s[0] for s in imu]
    n_imu = len(imu)

    def between(t0: float, t1: float) -> Mat3:
        """Camera-sphere rotation the gyro accumulates from ``t0`` to ``t1`` (us; either order)."""
        a, b = (t0, t1) if t1 >= t0 else (t1, t0)
        r: Mat3 = IDENTITY_3
        k = bisect.bisect_right(ts, a)
        while 0 < k < n_imu:
            lo, hi = max(a, ts[k - 1]), min(b, ts[k])
            if hi > lo and ts[k] - ts[k - 1] < 50_000:
                dt = (hi - lo) / 1e6
                r = matmul(v360_matrix(-imu[k][4] * eff_scale * dt, -imu[k][6] * eff_scale * dt,
                                       -imu[k][5] * eff_scale * dt), r)
            if ts[k] >= b:
                break
            k += 1
        return r if t1 >= t0 else mat_t(r)

    rows: list[tuple[float, ...]] = []
    for f in range(f_start, f_end):
        t_f = frm_ts[max(0, min(len(frm_ts) - 1, f))] + eff_lag
        row: list[float] = []
        for k in range(n):
            tau_us = (offset_s + readout_s * (k / (n - 1) - 0.5)) * 1e6
            row.extend(_rot_log(between(t_f, t_f + tau_us)))
        rows.append(tuple(row))
    return rows


@functools.lru_cache(maxsize=8)
def _build_flowstate_cached(
    resolved_path: str,
    mtime_ns: int,
    lag_us: int | None,
    scale_g: float | None,
    horizon_lock: bool,
) -> tuple[Mat3, ...] | None:
    del mtime_ns  # cache key only
    track = parse_insv_imu(Path(resolved_path))
    if track is None:
        return None

    imu = track.imu
    frm_ts, eff_lag, eff_scale = _frame_clock(track, lag_us, scale_g)

    n_imu = len(imu)
    n_frm = len(frm_ts)

    # 1. Integrate 3D SO(3) camera orientation R_all[f] (t=0 world -> camera sphere at frame f)
    r_cur: Mat3 = IDENTITY_3
    r_all: list[Mat3] = [r_cur]
    j = 0
    for f in range(1, n_frm):
        t_a = frm_ts[f - 1] + eff_lag
        t_b = frm_ts[f] + eff_lag
        while j < n_imu and imu[j][0] <= t_a:
            j += 1
        k = j
        while k < n_imu and imu[k][0] <= t_b:
            dt = (imu[k][0] - imu[k - 1][0]) / 1e6 if k > 0 else 0.001
            if 0.0 < dt < 0.05:
                dy_g = imu[k][4] * eff_scale * dt
                dp_g = imu[k][6] * eff_scale * dt
                dr_g = imu[k][5] * eff_scale * dt
                r_cur = matmul(v360_matrix(-dy_g, -dp_g, -dr_g), r_cur)
            k += 1
        r_cur = orthonormalize(r_cur)
        r_all.append(r_cur)

    if not horizon_lock:
        return tuple(r_all)

    if n_frm >= 2 and (frm_ts[-1] - frm_ts[0]) / 1e6 >= DRIFT_MIN_SECONDS:
        # Long clip: remove the gyro bias, then level every frame against a slowly varying up
        # reference that mops up what drift is left (see _remove_gyro_bias / _slow_up_reference).
        r_all = _remove_gyro_bias(r_all, frm_ts, imu, eff_lag)
        ups_ref = _slow_up_reference(r_all, frm_ts, imu, eff_lag)
        if ups_ref is not None:
            mean_up = norm((sum(u[0] for u in ups_ref), sum(u[1] for u in ups_ref), sum(u[2] for u in ups_ref)))
            ref_l: Vec3 = (0.0, 0.0, 1.0) if abs(dot(mean_up, (0.0, 0.0, 1.0))) < 0.95 else (1.0, 0.0, 0.0)
            leveled: list[Mat3] = []
            for r, u in zip(r_all, ups_ref):
                xr = norm(cross(u, ref_l))
                zf = norm(cross(xr, u))
                leveled.append(matmul(r, ((xr[0], u[0], zf[0]), (xr[1], u[1], zf[1]), (xr[2], u[2], zf[2]))))
            return tuple(leveled)

    # 2. Estimate the single constant world gravity-UP vector from accelerometer samples
    #    rotated back into the t=0 world frame (rejecting footstep shock outliers).
    step = max(1, n_frm // 200)
    samples: list[tuple[float, Vec3]] = []
    jj = 0
    for f in range(0, n_frm, step):
        tf = frm_ts[f] + eff_lag
        while jj < n_imu and imu[jj][0] < tf:
            jj += 1
        if jj >= n_imu:
            break
        _, ax, ay, az, _, _, _ = imu[jj]
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if mag < 1.0:
            continue
        # Verified X4 accelerometer -> camera-sphere UP mapping: (+az, -ax, +ay)
        u_cam = (az / mag, -ax / mag, ay / mag)
        u_w = matvec(mat_t(r_all[f]), u_cam)
        samples.append((mag, u_w))

    if not samples:
        return tuple(r_all)

    mags = sorted(s[0] for s in samples)
    med_mag = mags[len(mags) // 2]
    inliers = [u for m, u in samples if 0.75 * med_mag <= m <= 1.25 * med_mag]
    if not inliers:
        inliers = [u for _, u in samples]

    u_up = norm((
        sum(u[0] for u in inliers),
        sum(u[1] for u in inliers),
        sum(u[2] for u in inliers),
    ))
    if u_up == (0.0, 0.0, 0.0):
        return tuple(r_all)

    # Build orthonormal gravity-leveled world basis aligned with t=0 forward (0, 0, 1)
    ref: Vec3 = (0.0, 0.0, 1.0) if abs(dot(u_up, (0.0, 0.0, 1.0))) < 0.95 else (1.0, 0.0, 0.0)
    x_right = norm(cross(u_up, ref))
    z_fwd = norm(cross(x_right, u_up))
    r_level2t0: Mat3 = (
        (x_right[0], u_up[0], z_fwd[0]),
        (x_right[1], u_up[1], z_fwd[1]),
        (x_right[2], u_up[2], z_fwd[2]),
    )
    return tuple(matmul(r, r_level2t0) for r in r_all)


def build_flowstate_rotations(
    insv_path: Path,
    *,
    lag_us: int | None = None,
    scale_g: float | None = None,
    horizon_lock: bool = True,
) -> tuple[Mat3, ...] | None:
    """Return per-frame ``R_world2cam[f]`` matrices mapping leveled-world rays to camera-sphere rays."""
    p = Path(insv_path)
    if not p.is_file():
        return None
    try:
        st = p.stat()
    except OSError:
        return None
    return _build_flowstate_cached(str(p.resolve()), st.st_mtime_ns, lag_us, scale_g, horizon_lock)


def cam_to_world(
    rotations: tuple[Mat3, ...],
    frame_idx: int,
    cam_yaw: float,
    cam_pitch: float,
) -> tuple[float, float]:
    """Convert camera-sphere ``(yaw, pitch)`` at ``frame_idx`` into gravity-leveled world ``(yaw, pitch)``."""
    fi = max(0, min(len(rotations) - 1, frame_idx))
    m_lvl = matmul(mat_t(rotations[fi]), v360_matrix(cam_yaw, cam_pitch, 0.0))
    wy, wp, _ = decompose_v360(m_lvl)
    return wy, wp


def world_to_v360(
    rotations: tuple[Mat3, ...],
    frame_idx: int,
    world_yaw: float,
    world_pitch: float,
    world_roll: float = 0.0,
) -> tuple[float, float, float]:
    """Map desired gravity-leveled world ``(yaw, pitch, roll)`` at ``frame_idx`` to camera-sphere ``v360`` angles."""
    fi = max(0, min(len(rotations) - 1, frame_idx))
    m_out = matmul(rotations[fi], v360_matrix(world_yaw, world_pitch, world_roll))
    return decompose_v360(m_out)


# ------------------------------------------------------ .insv & PTS discovery

_INSV_TAG_RE = re.compile(r"look360_insv=(.+)")


def find_insv(media_path: Path, explicit: Path | str | None = None) -> Path | None:
    """Locate the original ``.insv`` carrying IMU data for a stitched equirect video."""
    if explicit:
        cand, _ = resolve_card_path(Path(explicit))
        if cand.is_file():
            return cand

    mp = Path(media_path)
    if mp.suffix.lower() == ".insv" and mp.is_file():
        return mp

    # Check MP4 container comment tag written by stitch_one()
    try:
        meta = ffprobe(mp)
        tags = meta.get("format", {}).get("tags", {}) or {}
        for k in ("look360_insv", "comment", "COMMENT"):
            val = tags.get(k)
            if not val:
                continue
            m = _INSV_TAG_RE.search(str(val))
            raw = m.group(1).strip() if m else (str(val).strip() if k == "look360_insv" else "")
            if raw:
                cand, _ = resolve_card_path(Path(raw))
                if cand.is_file():
                    return cand
    except Exception:
        pass

    stem = mp.stem
    search_roots = [mp.parent, mp.parent.parent, mp.parent.parent.parent]
    for root in search_roots:
        if not root or not root.is_dir():
            continue
        direct = root / f"{stem}.insv"
        if direct.is_file():
            return direct
        dcim = root / "DCIM"
        if dcim.is_dir():
            for cam in sorted(p for p in dcim.iterdir() if p.is_dir()):
                cand = cam / f"{stem}.insv"
                if cand.is_file():
                    return cand
    return None


@functools.lru_cache(maxsize=16)
def _video_frame_index_cached(
    resolved_path: str,
    mtime_ns: int,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    del mtime_ns
    out = run([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,flags", "-of", "csv=p=0", resolved_path,
    ])
    pts: list[float] = []
    kfs: list[float] = []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",") if x.strip()]
        if not parts or parts[0] == "N/A":
            continue
        t = float(parts[0])
        pts.append(t)
        if len(parts) >= 2 and "K" in parts[1]:
            kfs.append(t)
    pts.sort()
    kfs.sort()
    return tuple(pts), tuple(kfs)


def video_frame_index(path: Path) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return ``(all_pts, keyframe_pts)`` in seconds for every video frame (packet-level, fast & exact)."""
    p = Path(path)
    st = p.stat()
    return _video_frame_index_cached(str(p.resolve()), st.st_mtime_ns)


def video_frame_pts(path: Path) -> tuple[float, ...]:
    """Return sorted exact presentation timestamps (seconds) for every video frame."""
    return video_frame_index(path)[0]


def nearest_frame(pts: tuple[float, ...], t_sec: float) -> int:
    """Index of the frame whose presentation time is closest to ``t_sec``."""
    lo, hi = 0, len(pts) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if pts[mid] < t_sec:
            lo = mid + 1
        else:
            hi = mid
    if lo > 0 and abs(pts[lo - 1] - t_sec) <= abs(pts[lo] - t_sec):
        return lo - 1
    return lo


def keyframe_seek_plan(
    pts: tuple[float, ...],
    kf_pts: tuple[float, ...],
    f_start: int,
    lead: int = 0,
) -> tuple[float, int]:
    """Return ``(seek_time, skip_frames)`` for exact frame-accurate keyframe seeking.

    Decoding starts at the last keyframe at or before frame ``f_start - lead`` (``lead`` extra
    frames are kept decodable ahead of the first wanted one) and ``skip_frames`` is the number of
    decoded frames that precede frame ``f_start``.
    """
    f_first = max(0, f_start - max(0, lead))
    t_target = pts[f_first]
    kf_t = max((t for t in kf_pts if t <= t_target + 1e-4), default=0.0)
    if kf_t <= 1e-4:
        return 0.0, f_start
    f_kf = nearest_frame(pts, kf_t)
    if f_kf > f_first:
        return 0.0, f_start
    # Subtract 0.5 ms so float rounding never lands after kf_t; ffmpeg emits kf_t as frame 0.
    return max(0.0, kf_t - 0.0005), f_start - f_kf
