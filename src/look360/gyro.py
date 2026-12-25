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
import hashlib
import json
import math
import os
import re
import struct
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .insv import directory, record, timing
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

# One sample of Record 0x0003 (20 bytes): its time in microseconds, then ax, ay, az, gx, gy, gz as
# unsigned 16-bit numbers around 32768.
IMU_SAMPLE = np.dtype([("ts", "<u8"), ("raw", "<u2", (6,))])


@dataclass(frozen=True)
class ImuTrack:
    insv_path: Path
    # Record 0x0003 as it stands in the file, one ``IMU_SAMPLE`` per sample (1000 a second).  Kept
    # as an array: a tuple per sample took 0.2-0.7 s to build for a 7-minute clip, and a few hundred
    # bytes a sample instead of 20, before anything was done with it.
    samples: np.ndarray = field(compare=False, repr=False)
    # Per-frame hardware capture timestamps in microseconds (Record 0x0004)
    frame_ts: tuple[int, ...]
    # Exact hardware timestamp (us) of video frame 0 (Record 0x0101 field 24)
    first_frame_ts: int | None = None
    # Hardware gyro deg/s per LSB from Record 0x0101 field 65 (gyro_range / 32768)
    gyro_scale: float | None = None
    # Sensor readout time of one frame in milliseconds (Record 0x0101 field 25, rolling_shutter_time)
    rolling_shutter_ms: float | None = None
    # Exposure centres in gyro time, aligned with frame_ts. Never rewrite the hardware
    # clock: the 0x80 edit map and lossless cuts refer to those exact timestamps.
    center_ts: tuple[int, ...] = ()
    source: ImuTrack | None = field(default=None, compare=False, repr=False)

    @property
    def imu(self) -> tuple[tuple[int, int, int, int, int, int, int], ...]:
        """Each sample as ``(ts_us, ax, ay, az, gx, gy, gz)`` with signed 16-bit values
        (-32768..32767).  Built on every call; the arithmetic of this module reads ``samples``."""
        vals = self.samples["raw"].astype(np.int64) - 32768
        return tuple((t, *v) for t, v in zip(self.samples["ts"].tolist(), vals.tolist()))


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


def _parse_r101_imu_meta(r101: bytes) -> tuple[int | None, float | None, float | None, float | None]:
    """Decode ``first_frame_timestamp`` (field 24), ``rolling_shutter_time`` (field 25, ms),
    ``gyro_range`` (field 65.2) and X4 gyro delay (field 28, ms) from Record 0x0101."""
    first_frame_ts: int | None = None
    gyro_scale: float | None = None
    rolling_ms: float | None = None
    delay_ms = None
    camera = b""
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
            if fn in (25, 28) and i + 8 <= n:
                val_d = struct.unpack_from("<d", r101, i)[0]
                if fn == 28 and -20.0 <= val_d <= 20.0:
                    delay_ms = val_d
                if fn == 25 and 0.5 <= val_d <= 40.0:
                    rolling_ms = val_d
            i += 8
        elif wt == 2:
            ln, i = _read_varint(r101, i)
            if fn == 2:
                camera = r101[i:i + ln]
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
    if camera not in (b"Insta360 X4", b"Insta360 X4 Air"):
        delay_ms = None
    return first_frame_ts, gyro_scale, rolling_ms, delay_ms


def _exposure_centers(stamps: np.ndarray, seconds: np.ndarray, delay_ms: float | None) -> tuple[int, ...]:
    """Record 4 timestamps mark exposure end. Field 28 shifts that clock onto the IMU."""
    if delay_ms is None or not np.all((seconds > 0) & (seconds <= 1)):
        return ()
    centers = stamps.astype(np.int64) + np.rint(delay_ms * 1000 - seconds * 500_000).astype(np.int64)
    if np.any(centers[1:] <= centers[:-1]):
        return ()
    return tuple(centers.tolist())


def imu_window(samples: np.ndarray, first: int, last: int) -> np.ndarray:
    """Keep gyro readings for these exposures, including both ends of the sensor readout."""
    lo, hi = np.searchsorted(samples["ts"], [max(0, first - 25000), last + 25000])
    return samples[lo:hi]


def parse_insv_imu(insv_path: Path) -> ImuTrack | None:
    """Read Record ``0x0003`` (1000 Hz IMU), ``0x0004`` (frame timestamps), and ``0x0101`` sync metadata."""
    path = Path(insv_path)
    if not path.is_file():
        return None
    try:
        with path.open("rb") as f:
            records = directory(f, path.stat().st_size)
            if 3 not in records or 4 not in records:
                return None
            r3 = record(f, records, 3)
            r4 = record(f, records, 4)
            r101 = record(f, records, 0x0101)
    except (OSError, struct.error):
        return None

    n_imu = len(r3) // 20
    if n_imu < 10:
        return None

    samples = np.frombuffer(r3, dtype=IMU_SAMPLE, count=n_imu)
    if len(r4) < 32:
        return None
    first, scale, readout, delay = _parse_r101_imu_meta(r101)
    stamps = np.frombuffer(r4, "<u8", count=len(r4) // 16 * 2)[::2]
    seconds = np.frombuffer(r4, "<f8", count=len(r4) // 16 * 2)[1::2]
    centers = _exposure_centers(stamps, seconds, delay) if first is not None and first in stamps else ()
    source = ImuTrack(path, samples, tuple(stamps.tolist()), first, scale, readout, centers)
    if 0x80 not in records:
        return source

    # Never fall back to the beginning of the take on an unreadable edit map.
    clock = timing(path)
    frame_ts = clock.mapped_ts
    if not frame_ts:
        return None
    samples = imu_window(samples, frame_ts[0], frame_ts[-1])
    if len(samples) < 10:
        return None
    if centers:
        if clock.trim_start is not None:
            centers = centers[clock.trim_start:clock.trim_start + len(frame_ts)]
        else:
            # Sparse edits can request a time between two exposure records.
            centers = _exposure_centers(np.asarray(frame_ts), np.interp(frame_ts, stamps, seconds), delay)
    return ImuTrack(path, samples, frame_ts, frame_ts[0], scale, readout, centers, source)


# Estimate gyro bias only with enough history. A short edit may retain the whole take.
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


def _accel_frames(frm_ts: tuple[int, ...], ts: list[int], acc: tuple[list[int], list[int], list[int]],
                  lag_us: int) -> tuple[list, list[float], list[float]]:
    """Per video frame: accelerometer up (camera sphere, unit) or ``None``, its magnitude, and the
    relative spread of the magnitude within the frame interval (vibration: ~0 standing, >0.1 riding).
    ``ts`` are the IMU samples' times, ``acc`` their accelerometer values, one list per axis."""
    n = len(frm_ts)
    ups: list[Vec3 | None] = [None] * n
    mags = [0.0] * n
    spread = [1.0] * n
    j = 0
    n_imu = len(ts)
    acc_x, acc_y, acc_z = acc
    for f in range(n):
        t_a = frm_ts[f] + lag_us
        t_b = (frm_ts[f + 1] if f + 1 < n else frm_ts[f] + 33_367) + lag_us
        while j < n_imu and ts[j] < t_a:
            j += 1
        ax = ay = az = m1 = m2 = 0.0
        k = j
        while k < n_imu and ts[k] < t_b:
            sx, sy, sz = acc_x[k], acc_y[k], acc_z[k]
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


SHAKEN_MAG = 1.5 * 1024.0        # median accelerometer reading (1 g = 1024) from which a camera counts as shaken hard


def _mean_up(r_all: list[Mat3], frm_ts: tuple[int, ...], ts: list[int], acc: np.ndarray, lag: int) -> Vec3 | None:
    """The up direction in the t=0 frame from the mean of *all* readings, each turned back by its frame's
    rotation.  For a camera on a motorbike: single readings are several g of vibration there, and keeping those of
    about the median length keeps vibration only (38 degrees off on such a clip); it averages out over all."""
    f = np.clip(np.searchsorted(np.asarray(frm_ts) + lag, np.asarray(ts)), 0, len(r_all) - 1)
    r = np.asarray(r_all)[f]
    u = np.stack([acc[:, 2], -acc[:, 0], acc[:, 1]], 1).astype(np.float64)
    w = np.einsum("nji,nj->ni", r, u).mean(0)
    n = float(np.linalg.norm(w))
    return (float(w[0]) / n, float(w[1]) / n, float(w[2]) / n) if n > 1.0 else None


def _slow_up_reference(r_c: list[Mat3], frm_ts: tuple[int, ...], accel: tuple) -> list[Vec3] | None:
    """World up per frame (t=0 frame), following what is left of the gyro drift after the bias fit.

    Only moments when the camera is carried quietly count (accelerometer magnitude at 1 g and
    steady within the frame); they are averaged with a 15 s Gaussian.  Across a stretch of real
    acceleration -- a zipline run, a jump -- nothing counts, so the reference there is carried
    over from the quiet moments before and after it rather than bent by the ride.
    ``accel`` is what :func:`_accel_frames` says about the frames.
    """
    n = len(r_c)
    ups, mags, spread = accel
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


def _estimate_gyro_bias(
    r_all: list[Mat3],
    frm_ts: tuple[int, ...],
    accel: tuple,
) -> Vec3 | None:
    """Estimate the camera-frame correction rate from a long take.

    Gravity is the reference: with a bias-free gyro, the accelerometer's up direction rotated
    back into the t=0 frame is the same vector all through the clip; a constant bias makes it
    wander.  The bias rotation rate ``c`` (rad/s, camera frame) that keeps it still is found by
    a few Gauss-Newton steps on that drift (robustly weighted, so stretches of real acceleration
    -- footsteps, a zipline run -- count little), re-applying it frame by frame each step.
    Only the tilt components are observable this way; rotation about the vertical is left alone.
    ``accel`` is what :func:`_accel_frames` says about the frames.
    """
    n = len(r_all)
    ups, mags, _ = accel
    good = sorted(m for m in mags if m > 0.0)
    if len(good) < 100:
        return None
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
            return None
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
    return c


def _remove_gyro_bias(r_all: list[Mat3], frm_ts: tuple[int, ...], c: Vec3 | None) -> list[Mat3]:
    """Apply the estimated rate in the local frame, preserving frame zero of an edit."""
    if c is None:
        return r_all
    out = [r_all[0]]
    for f in range(1, len(r_all)):
        dt = max(0.0, (frm_ts[f] - frm_ts[f - 1]) / 1e6)
        delta = matmul(r_all[f], mat_t(r_all[f - 1]))
        cur = matmul(_rot_exp((c[0] * dt, c[1] * dt, c[2] * dt)), matmul(delta, out[-1]))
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
                frm_ts = (track.center_ts or frm_ts)[f0_idx:]
                eff_lag = 0
            else:
                eff_lag = DEFAULT_LAG_US
        else:
            eff_lag = DEFAULT_LAG_US
    else:
        eff_lag = lag_us
    return frm_ts, eff_lag, eff_scale


# Rolling shutter of the X4 sensors (calibrated on a zipline clip, see AGENTS.md section 2 item 13):
# how many rotation samples describe one readout, the order the lens image is read in (+1: its first
# row first), how much later than the frame's own timestamp the middle row is exposed (ms; this is
# also where a constant gyro / video offset ends up), and whether the rear lens image runs the other
# way.
RS_SAMPLES = 5
RS_SIGN = 1.0
RS_OFFSET_MS = 1.0
RS_OFFSET_BY_CAMERA = {"Insta360 X6": -1.5}      # measured like the X4's, on one calm indoor clip (19.52 ms readout)
RS_AXIS = 0
RS_REAR_FLIP = False


def _rot_log(m: Mat3) -> Vec3:
    """Rotation vector (axis * angle, rad) of a rotation matrix."""
    c = max(-1.0, min(1.0, 0.5 * (m[0][0] + m[1][1] + m[2][2] - 1.0)))
    th = math.acos(c)
    k = 0.5 if th < 1.0e-6 else th / (2.0 * math.sin(th))
    return (k * (m[2][1] - m[1][2]), k * (m[0][2] - m[2][0]), k * (m[1][0] - m[0][1]))


def readout_geometry() -> tuple[int, bool]:
    """Sensor axis and rear-lens order, including the calibration overrides."""
    return (int(os.environ.get("LOOK360_RS_AXIS", RS_AXIS)),
            bool(int(os.environ.get("LOOK360_RS_REAR_FLIP", int(RS_REAR_FLIP)))))


def readout_ms(track: ImuTrack | None, setting: float | None) -> float | None:
    """Default on for exposure-timed X4s. Explicit auto (-1), off (0) and ms still win."""
    if track is None or setting == 0 or (setting is None and not track.center_ts):
        return None
    return setting if setting is not None and setting > 0 else track.rolling_shutter_ms


def readout_rotations(track: ImuTrack, camera: str, start: int, end: int, ms: float) -> list[tuple[float, ...]]:
    """The same per-frame rotation samples for the live shader and the OpenCL stitch."""
    # The old calibration folded the timestamp error into a fixed offset. An
    # exposure-centred frame already represents the middle row of the sensor.
    offset = 0.0 if track.center_ts else RS_OFFSET_BY_CAMERA.get(camera, RS_OFFSET_MS)
    return rolling_shutter_vectors(
        track.insv_path, start, end, track=track, n=RS_SAMPLES,
        readout_s=float(os.environ.get("LOOK360_RS_SIGN", RS_SIGN)) * ms / 1000.0,
        offset_s=float(os.environ.get("LOOK360_RS_OFFSET_MS", offset)) / 1000.0,
    ) or []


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
    track: ImuTrack | None = None,
) -> list[tuple[float, ...]] | None:
    """Rolling-shutter table for frames ``f_start`` .. ``f_end - 1``: per frame ``n`` rotation
    vectors (camera-sphere frame, radians), flattened.  Vector ``k`` is the rotation that takes the
    camera ray of a still world point at the frame's own timestamp to its ray at
    ``timestamp + offset_s + readout_s * (k / (n - 1) - 0.5)`` -- the moment the sensor row at
    ``k / (n - 1)`` of the readout is exposed -- integrated from the 1000 Hz gyro exactly like the
    per-frame rotations (a negative ``readout_s`` reads the rows in the opposite order).
    ``track`` is the file's IMU track if the caller has read it already.
    """
    if track is None:
        track = parse_insv_imu(Path(insv_path))
    if track is None or n < 2:
        return None
    frm_ts, eff_lag, eff_scale = _frame_clock(track, lag_us, scale_g)
    ts = track.samples["ts"].tolist()
    n_imu = len(ts)
    raw = track.samples["raw"]
    rates: dict[int, tuple[int, int, int]] = {}         # shared between the knots of one frame

    def gyro(k: int) -> tuple[int, int, int]:
        got = rates.get(k)
        if got is None:
            got = rates[k] = tuple(v - 32768 for v in raw[k, 3:].tolist())
        return got

    def between(t0: float, t1: float) -> Mat3:
        """Camera-sphere rotation the gyro accumulates from ``t0`` to ``t1`` (us; either order)."""
        a, b = (t0, t1) if t1 >= t0 else (t1, t0)
        r: Mat3 = IDENTITY_3
        k = bisect.bisect_right(ts, a)
        while 0 < k < n_imu:
            lo, hi = max(a, ts[k - 1]), min(b, ts[k])
            if hi > lo and ts[k] - ts[k - 1] < 50_000:
                dt = (hi - lo) / 1e6
                gx, gy, gz = gyro(k - 1 if track.center_ts and lag_us is None else k)
                r = matmul(v360_matrix(-gx * eff_scale * dt, -gz * eff_scale * dt, -gy * eff_scale * dt), r)
            if ts[k] >= b:
                break
            k += 1
        return r if t1 >= t0 else mat_t(r)

    rows: list[tuple[float, ...]] = []
    for f in range(f_start, f_end):
        t_f = frm_ts[max(0, min(len(frm_ts) - 1, f))] + eff_lag
        rates.clear()
        row: list[float] = []
        for k in range(n):
            tau_us = (offset_s + readout_s * (k / (n - 1) - 0.5)) * 1e6
            row.extend(_rot_log(between(t_f, t_f + tau_us)))
        rows.append(tuple(row))
    return rows


_STEP_CHUNK_BITS = 16      # the step matrices of this many samples (2^16) are held as Python lists at a time


def _gyro_steps(samples: np.ndarray, scale: float, *, left: bool = False):
    """``turn(k)``: the rotation of the camera sphere over IMU sample ``k`` -- ``v360_matrix`` of
    minus the rates at k-1 (legacy: k) times the time since the sample before it -- or ``None`` where that
    time is not between 0 and 50 ms (a gap in the track, time running backwards).

    The matrices of all samples are worked out together, and they are the ones a sample at a time
    gives, bit for bit:

    - the cosines and sines come from ``math``, once per distinct pair of rate and time step (a
      rate is a 16-bit number and the steps are a few dozen lengths around 1 ms: the 1.3 million
      angles of a 7-minute clip are 14 000 different ones).  numpy's own cosine is not promised to
      be ``math``'s in the last bit;
    - the two matrix products are written out entry by entry in the order ``matmul`` adds them
      (element-wise numpy arithmetic is IEEE arithmetic; ``@`` and ``np.sum`` regroup the sums).

    What stays one sample after another is the running product itself, so integrating a 7-minute
    clip takes 1.1 s instead of 1.6 s and no less.  Multiplying the samples of each frame first and
    the frames afterwards was five times faster and differed in the last bits (6e-14 at the end of
    a synthetic 7-minute track): the rotations reach the render's tables, so that was not done.
    Checked on four clips: every rotation and every rolling-shutter vector has the bits it had.
    """
    ts = samples["ts"]
    n = len(ts)
    gap = np.empty(n, dtype=np.uint64)
    gap[0] = 1000                                       # nothing comes before the first sample: 1 ms
    gap[1:] = ts[1:] - ts[:-1]                          # wraps where time runs backwards; ruled out by `ahead`
    ahead = np.ones(n, dtype=bool)
    ahead[1:] = ts[1:] > ts[:-1]
    counts = ahead & (gap / 1e6 < 0.05)
    step_us = np.where(counts, gap, 1).astype(np.int64)          # 1 .. 49 999 where it counts
    rate = samples["raw"][:, [3, 5, 4]].astype(np.int64)         # gx, gz, gy turn it in yaw, pitch, roll
    if left:
        rate[1:] = rate[:-1]
        counts[0] = False
    pairs, which = np.unique((rate * 50_000 + step_us[:, None]).ravel(), return_inverse=True)
    cos_p, sin_p = [], []
    for pair in pairs.tolist():
        rad = math.radians(-((pair // 50_000 - 32768) * scale * (pair % 50_000 / 1e6)))
        cos_p.append(math.cos(rad))
        sin_p.append(math.sin(rad))
    which = which.reshape(n, 3)
    c, s = np.array(cos_p)[which], np.array(sin_p)[which]
    zero, one = np.zeros(n), np.ones(n)
    cy, cp, cr = c[:, 0], c[:, 1], c[:, 2]
    sy, sp, sr = s[:, 0], s[:, 1], -s[:, 2]             # r_roll() takes its sine with ffmpeg v360's sign

    def mul(a, b):                                      # matmul(), for nine arrays instead of nine numbers
        return tuple(tuple(a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] for j in range(3))
                     for i in range(3))

    m = mul(mul(((cy, zero, sy), (zero, one, zero), (-sy, zero, cy)),                # r_yaw
                ((one, zero, zero), (zero, cp, sp), (zero, -sp, cp))),               # r_pitch_up
            ((cr, -sr, zero), (sr, cr, zero), (zero, zero, one)))                    # r_roll
    mats = np.stack([m[i][j] for i in range(3) for j in range(3)], axis=1).reshape(n, 3, 3)
    counted = counts.tolist()
    mask = (1 << _STEP_CHUNK_BITS) - 1
    at, chunk = -1, []

    def turn(k: int):
        nonlocal at, chunk
        if not counted[k]:
            return None
        if k >> _STEP_CHUNK_BITS != at:                 # the samples are asked for in order: one chunk at a time
            at = k >> _STEP_CHUNK_BITS
            chunk = mats[at << _STEP_CHUNK_BITS:(at + 1) << _STEP_CHUNK_BITS].tolist()
        return chunk[k & mask]

    return turn


# The finished rotations of a camera file are kept on disk (~/.cache/look360/tracks, 72 bytes a
# frame): working them out is the whole 1000 Hz track in Python -- 2 to 6 s for a 7-minute clip,
# depending on what else the machine does -- and every `look360 render`, every picture of a frame,
# every editor that opens the clip and its first thumbnail in the folder page asked for them again.
# Read back they take 15 ms and are the same numbers bit for bit (float64).  A file that changes
# (its size or time: `look360 metadata set date`) is solved again; the old entry is left behind.
# Bump TRACK_VERSION whenever a change here alters a single bit of the result.
TRACK_VERSION = 6


def _track_file(resolved_path: str, size: int, mtime_ns: int, lag_us: int | None, scale_g: float | None,
                horizon_lock: bool) -> Path:
    """Where the rotations of one camera file, solved one way, are kept: named by everything the
    result depends on (the file as it is now, the arguments, the constants of the solver)."""
    key = json.dumps([TRACK_VERSION, resolved_path, size, mtime_ns, lag_us, scale_g, bool(horizon_lock),
                      DEFAULT_LAG_US, DEFAULT_GYRO_SCALE, DRIFT_MIN_SECONDS])
    root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "look360" / "tracks"
    return root / f"{Path(resolved_path).stem}.{hashlib.sha256(key.encode()).hexdigest()[:24]}.npy"


def _load_track(path: Path) -> tuple[Mat3, ...] | None:
    try:
        a = np.load(path, allow_pickle=False)
    except Exception:                                   # noqa: BLE001  (not there, cut short, not ours: solve again)
        return None
    if a.dtype != np.float64 or a.ndim != 3 or a.shape[1:] != (3, 3) or len(a) < 1:
        return None
    return tuple(tuple(map(tuple, m)) for m in a.tolist())


def _save_track(path: Path, rotations: tuple[Mat3, ...]) -> None:
    """Whole or not at all (a temporary file, then a rename); a cache that cannot be written is no loss."""
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=".part", delete=False) as f:
            tmp = f.name
            np.save(f, np.array(rotations, dtype=np.float64))          # float64: read back, the same bits
        os.replace(tmp, path)
    except OSError:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


@functools.lru_cache(maxsize=8)
def _build_flowstate_cached(
    resolved_path: str,
    mtime_ns: int,
    lag_us: int | None,
    scale_g: float | None,
    horizon_lock: bool,
) -> tuple[Mat3, ...] | None:
    try:
        size = os.stat(resolved_path).st_size
    except OSError:
        return None
    kept = _track_file(resolved_path, size, mtime_ns, lag_us, scale_g, horizon_lock)
    rotations = _load_track(kept)
    if rotations is None:
        rotations = _solve_flowstate(resolved_path, lag_us, scale_g, horizon_lock)
        if rotations is not None:
            _save_track(kept, rotations)
    return rotations


def _integrate(track: ImuTrack, frm_ts: tuple[int, ...], ts: list[int], eff_lag: int,
               eff_scale: float, centered: bool) -> list[Mat3]:
    turn = _gyro_steps(track.samples, eff_scale, left=centered)

    def partial(f: int, k: int) -> Mat3:
        # Complete samples stay in the running product. Evaluate the leftover
        # fraction only on the output so it is never counted twice.
        if not 0 < k < len(ts) or not 0 < ts[k] - ts[k - 1] < 50_000:
            return IDENTITY_3
        dt = (frm_ts[f] - ts[k - 1]) / 1e6
        gx, gy, gz = (v - 32768 for v in track.samples["raw"][k - 1, 3:].tolist())
        return v360_matrix(-gx * eff_scale * dt, -gz * eff_scale * dt, -gy * eff_scale * dt)

    n_imu = len(ts)
    n_frm = len(frm_ts)

    # 1. Integrate 3D SO(3) camera orientation R_all[f] (t=0 world -> camera sphere at frame f)
    r_cur: Mat3 = IDENTITY_3
    r_all: list[Mat3] = [r_cur]
    j = 0
    initial = mat_t(partial(0, bisect.bisect_right(ts, frm_ts[0]))) if centered else IDENTITY_3
    for f in range(1, n_frm):
        t_a = frm_ts[f - 1] + eff_lag
        t_b = frm_ts[f] + eff_lag
        while j < n_imu and ts[j] <= t_a:
            j += 1
        k = j
        while k < n_imu and ts[k] <= t_b:
            m = turn(k)
            if m is not None:
                r_cur = matmul(m, r_cur)
            k += 1
        r_cur = orthonormalize(r_cur)
        r_all.append(matmul(partial(f, k), matmul(r_cur, initial)) if centered else r_cur)
    return r_all


def _source_bias(src: ImuTrack, scale_g: float | None) -> Vec3 | None:
    """Use the complete retained take to estimate bias for a short edit."""
    times, lag, scale = _frame_clock(src, None, scale_g)
    if (times[-1] - times[0]) / 1e6 < DRIFT_MIN_SECONDS:
        return None
    stamps = src.samples["ts"].tolist()
    history = _integrate(src, times, stamps, lag, scale, True)
    acc = src.samples["raw"][:, :3].astype(np.int64) - 32768
    gravity = _accel_frames(times, stamps, tuple(acc.T.tolist()), lag)
    return _estimate_gyro_bias(history, times, gravity)


def _clip_up(r_all: list[Mat3], frm_ts: tuple[int, ...], ts: list[int], acc: np.ndarray, eff_lag: int) -> Vec3 | None:
    """Estimate world up in the first camera frame, rejecting footstep shocks."""
    n_frm, n_imu = len(frm_ts), len(ts)
    step = max(1, n_frm // 200)
    samples: list[tuple[float, Vec3]] = []
    jj = 0
    for f in range(0, n_frm, step):
        tf = frm_ts[f] + eff_lag
        while jj < n_imu and ts[jj] < tf:
            jj += 1
        if jj >= n_imu:
            break
        ax, ay, az = acc[jj].tolist()
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if mag < 1.0:
            continue
        # Verified X4 accelerometer -> camera-sphere UP mapping: (+az, -ax, +ay)
        u_cam = (az / mag, -ax / mag, ay / mag)
        u_w = matvec(mat_t(r_all[f]), u_cam)
        samples.append((mag, u_w))

    if not samples:
        return None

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
    if med_mag > SHAKEN_MAG:
        u_up = _mean_up(r_all, frm_ts, ts, acc, eff_lag) or u_up
    if u_up == (0.0, 0.0, 0.0):
        return None
    return u_up


def _level_basis(heading_up: Vec3, u_up: Vec3) -> Mat3:
    """Choose the heading once, then project that right axis onto the level plane."""
    ref: Vec3 = (0.0, 0.0, 1.0) if abs(heading_up[2]) < 0.95 else (1.0, 0.0, 0.0)
    x_right = norm(cross(heading_up, ref))
    z_fwd = norm(cross(x_right, u_up))
    if u_up != heading_up:
        x_right = norm(cross(u_up, z_fwd))
    return (
        (x_right[0], u_up[0], z_fwd[0]),
        (x_right[1], u_up[1], z_fwd[1]),
        (x_right[2], u_up[2], z_fwd[2]),
    )


def _solve_flowstate(
    resolved_path: str,
    lag_us: int | None,
    scale_g: float | None,
    horizon_lock: bool,
) -> tuple[Mat3, ...] | None:
    track = parse_insv_imu(Path(resolved_path))
    if track is None:
        return None

    frm_ts, eff_lag, eff_scale = _frame_clock(track, lag_us, scale_g)
    ts = track.samples["ts"].tolist()
    centered = bool(track.center_ts) and lag_us is None
    r_all = _integrate(track, frm_ts, ts, eff_lag, eff_scale, centered)
    n_frm = len(frm_ts)
    if not horizon_lock:
        return tuple(r_all)

    acc = track.samples["raw"][:, :3].astype(np.int64) - 32768           # ax, ay, az per sample
    long_clip = n_frm >= 2 and (frm_ts[-1] - frm_ts[0]) / 1e6 >= DRIFT_MIN_SECONDS
    if long_clip:
        # Long clip: remove the gyro bias, then level every frame against a slowly varying up
        # reference that mops up what drift is left (see _remove_gyro_bias / _slow_up_reference).
        accel = _accel_frames(frm_ts, ts, tuple(acc.T.tolist()), eff_lag)
        r_all = _remove_gyro_bias(r_all, frm_ts, _estimate_gyro_bias(r_all, frm_ts, accel))
        ups_ref = _slow_up_reference(r_all, frm_ts, accel)
        if ups_ref is not None:
            mean_up = norm((sum(u[0] for u in ups_ref), sum(u[1] for u in ups_ref), sum(u[2] for u in ups_ref)))
            ref_l: Vec3 = (0.0, 0.0, 1.0) if abs(dot(mean_up, (0.0, 0.0, 1.0))) < 0.95 else (1.0, 0.0, 0.0)
            leveled: list[Mat3] = []
            for r, u in zip(r_all, ups_ref):
                xr = norm(cross(u, ref_l))
                zf = norm(cross(xr, u))
                leveled.append(matmul(r, ((xr[0], u[0], zf[0]), (xr[1], u[1], zf[1]), (xr[2], u[2], zf[2]))))
            return tuple(leveled)

    # Keep the original heading of a saved shot. Sampling gravity at a different
    # instant, or applying the fitted bias before choosing the heading, can push
    # a nearly vertical lens past the 0.95 reference-axis switch and pan by 60°.
    raw_times = track.frame_ts[-n_frm:]
    heading_up = _clip_up(r_all, raw_times, ts, acc, eff_lag)
    if heading_up is None:
        return tuple(r_all)
    up = heading_up
    if centered and not long_clip and track.source is not None:
        bias = _source_bias(track.source, scale_g)
        if bias is not None:
            r_all = _remove_gyro_bias(r_all, frm_ts, bias)
            # A single average over all local readings avoids tracking each turn
            # as a change in gravity. The long-take fit supplies only the rate.
            up = _mean_up(r_all, frm_ts, ts, acc, eff_lag) or heading_up
    basis = _level_basis(heading_up, up)
    return tuple(matmul(r, basis) for r in r_all)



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
