"""Insta360 v3 record directory and the relationship between video and sensor clocks."""
from __future__ import annotations

import functools
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .metadata import _boxes, _parse, _trailer_start


def directory(f, size: int) -> dict[int, tuple[int, int]]:
    """Record id -> (absolute file position, byte length), without reading the large payloads."""
    start = _trailer_start(f, size)
    if start is None:
        return {}
    f.seek(size - 78)
    rid, length = struct.unpack("<HI", f.read(6))
    if rid or not 10 <= length <= size - 78 - start or length % 10:
        return {}
    end = size - 78 - length
    f.seek(end)
    records = {}
    for key, n, offset in struct.iter_unpack("<HII", f.read(length)):
        if key and n and start + offset + n <= end:
            records[key] = (start + offset, n)
    return records


def record(f, records: dict, key: int) -> bytes:
    if key not in records:
        return b""
    pos, n = records[key]
    f.seek(pos)
    return f.read(n)


def _video_clock(f, size: int) -> tuple[int, float]:
    """First video track's sample count and duration. No packet scan or extra ffprobe for a folder of clips."""
    video = False
    duration = 0.0
    for name, pos, n, h in _boxes(f, 0, size):
        if name.endswith("/trak"):
            video = False
            duration = 0.0
        elif name.endswith("/mdia/mdhd") and n >= h + 20:
            f.seek(pos + h)
            data = f.read(min(n - h, 32))
            scale, ticks = (struct.unpack_from(">IQ", data, 20) if data[0] == 1
                            else struct.unpack_from(">II", data, 12))
            duration = ticks / scale if scale else 0.0
        elif name.endswith("/mdia/hdlr") and n >= h + 12:
            f.seek(pos + h + 8)
            video = f.read(4) == b"vide"
        elif video and name.endswith("/mdia/minf"):
            for box, p, length, header in _boxes(f, pos + h, pos + n):
                if box != "/stbl":
                    continue
                for tag, q, count, head in _boxes(f, p + header, p + length):
                    if tag == "/stsz" and count >= head + 12:
                        f.seek(q + head + 8)
                        return int.from_bytes(f.read(4), "big"), duration
    return 0, 0.0


def video_frame_count(path: Path) -> int:
    """Count pictures in a cached MP4 without decoding it."""
    try:
        with path.open("rb") as f:
            return _video_clock(f, path.stat().st_size)[0]
    except (OSError, struct.error):
        return 0


@dataclass(frozen=True)
class Timing:
    frames: int = 0                       # MP4 picture count
    trim_start: int | None = None         # first record 4 row if a contiguous cut is possible
    mapped_ts: tuple[int, ...] = ()       # hardware time (us) of each picture for a mapped clip


def _time_map(table: bytes, n: int, duration: float, exposures: np.ndarray) -> np.ndarray | None:
    """Map constant-rate picture times through record 0x80 v1 to source frame positions."""
    if n < 2 or n > len(exposures) or duration <= 0 or len(table) < 56:
        return None
    header, version, size, count = struct.unpack_from("<4I", table)
    if (header, version) != (32, 1) or count < 2 or size != count * 16 or len(table) != 56 + size:
        return None
    clip, source = np.frombuffer(table, "<f8", offset=56).reshape(count, 2).T
    if (not np.isfinite(clip).all() or not np.isfinite(source).all()
            or np.any(clip[1:] <= clip[:-1]) or np.any(source[1:] <= source[:-1])):
        return None

    # The map uses nominal milliseconds. Record 4 uses the camera's own clock,
    # which can drift by milliseconds over a take. Convert via frame positions.
    step = clip[-1] / (n - 1)
    if (clip[0] != 0 or source[0] < 0 or abs(step * n - duration * 1000) > 1
            or abs(np.median(np.diff(exposures)) / 1000 - step) > step * .01
            or source[-1] > (len(exposures) - 1) * step + .001):
        return None
    positions = np.interp(np.arange(n) * step, clip, source) / step
    # Rounding of the stored milliseconds must not move an exposure to the next row.
    nearest = np.rint(positions)
    return np.where(abs(positions - nearest) * step <= .001, nearest, positions)


def timing(path: Path) -> Timing:
    """Resolve the source exposure clock. A map may be usable for playback but unsafe to cut."""
    try:
        st = path.stat()
        return _timing(path.resolve(), st.st_size, st.st_mtime_ns)
    except (OSError, struct.error):
        return Timing()


def frame_iso(path: Path, start: int, n: int) -> np.ndarray | None:
    """The ISO the camera wrote down for pictures ``start`` ... ``start + n`` of a clip, or ``None`` where the file
    does not say.  Record 9 has a 48 byte row per exposure: its time in ms, and at byte 18 a number whose
    upper 13 bits are the ISO in units of 100 / 64 (Insta360's MediaSDK reads it so).  Values under 100 are no
    reading; the ones around them stand in."""
    clock = timing(path)
    try:
        with path.open("rb") as f:
            rec = directory(f, path.stat().st_size)
            rows = record(f, rec, 9)
            stamps = np.frombuffer(record(f, rec, 4), "<u8")[::2].astype(np.float64)
    except (OSError, struct.error, ValueError):
        return None
    if not rows or len(rows) % 48:
        return None
    iso = (np.frombuffer(rows, "<u2").reshape(-1, 24)[:, 9].astype(np.int64) >> 3) * 100 >> 6
    ms = np.frombuffer(rows, "<u8").reshape(-1, 6)[:, 0].astype(np.float64)
    good = iso >= 100
    if not good.any() or np.any(np.diff(ms) < 0):
        return None
    if clock.mapped_ts:
        at = np.asarray(clock.mapped_ts, np.float64)
    elif clock.trim_start is not None:
        at = stamps[clock.trim_start:]
    else:
        return None
    at = at[start:start + n]
    return np.interp(at / 1000.0, ms[good], iso[good]) if len(at) == n else None


@functools.lru_cache(maxsize=16)
def _timing(path: Path, size: int, mtime_ns: int) -> Timing:
    with path.open("rb") as f:
        rec = directory(f, size)
        if 4 not in rec or rec[4][1] < 32 or rec[4][1] % 16 or 3 not in rec or rec[3][1] < 20:
            return Timing()
        n, duration = _video_clock(f, size)
        if not n:
            return Timing()
        fields = _parse(record(f, rec, 0x101)) or []
        origin = next((v for k, w, _, v, _ in fields if k == 24 and w == 0), None)
        ts = np.frombuffer(record(f, rec, 4), "<u8")[::2].astype(np.int64)
        if not origin or origin >= 2**63 or np.any(ts[1:] <= ts[:-1]):
            return Timing(n)
        first = int(np.searchsorted(ts, origin))
        if first == len(ts) or ts[first] != origin:
            return Timing(n)
        pos, length = rec[3]
        f.seek(pos)
        start = int.from_bytes(f.read(8), "little")
        f.seek(pos + length - 20)
        end = int.from_bytes(f.read(8), "little")

        exposures = ts[first:]
        if 0x80 in rec:
            # TEO1 contains separate exposure offsets. Only the time map relates
            # clip time to source time, even when those offsets are missing or stale.
            positions = _time_map(record(f, rec, 0x80), n, duration, exposures)
            if positions is None:
                return Timing(n)
            mapped = np.rint(np.interp(positions, np.arange(len(exposures)), exposures)).astype(np.int64)
            if start > mapped[0] + 2000 or end < mapped[-1] - 2000 or np.any(np.diff(mapped) <= 0):
                return Timing(n)
            offset = int(positions[0])
            contiguous = np.array_equal(positions, offset + np.arange(n))
            return Timing(n, first + offset if contiguous else None, tuple(mapped.tolist()))

    # Original X4s have up to seven extra exposures and 0.30 s of IMU padding.
    # Without a map, never infer a cut position just from the two track lengths.
    if not 0 <= len(exposures) - n <= 7:
        return Timing(n)
    span = (exposures[n - 1] - exposures[0] + np.median(np.diff(ts))) / 1e6
    if (not -2000 <= exposures[0] - start <= 500000 or not -2000 <= end - exposures[n - 1] <= 500000
            or abs(span - duration) > max(0.02, duration * 0.001)):
        return Timing(n)
    return Timing(n, first)
