"""Make a standalone camera clip, with a new v3 trailer on the same frame boundaries."""
from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from .gyro import IMU_SAMPLE, INSV_MAGIC, imu_window, keyframe_seek_plan, video_frame_index
from .insv import directory, record, timing
from .media import _NAME_RE, paired_proxy
from .metadata import _enc_varint, _parse, _trailer_start
from .util import DECODE_ERRORS, LookError, ffprobe, fmt_ts, parse_fps, run_progress


def _update_meta(data: bytes, values: dict[int, int]) -> bytes:
    """Replace only the given integer fields. Preserve factory calibration and recording identity."""
    fields = _parse(data)
    if not fields:
        raise LookError("cannot read camera metadata")
    out = bytearray(data)
    missing = set(values)
    for key, wire, pos, _, size in reversed(fields):
        if key in values and wire == 0:
            out[pos:pos + size] = _enc_varint(values[key])
            missing.discard(key)
    for key in sorted(missing):
        out += _enc_varint(key << 3) + _enc_varint(values[key])
    return bytes(out)


def _write_records(f, records: dict[int, bytes]) -> None:
    """Each payload has a big-endian id and little-endian size suffix. The directory is all LE."""
    base = f.tell()
    entries = []
    for key, data in reversed(list(records.items())):
        if data:
            entries.append((key, len(data), f.tell() - base))
            f.write(data)
            f.write(struct.pack(">H", key) + struct.pack("<I", len(data)))
    for entry in reversed(entries):
        f.write(struct.pack("<HII", *entry))
    f.write(struct.pack("<HI", 0, len(entries) * 10))
    f.write(bytes(32) + struct.pack("<II", f.tell() - base + 72, 3) + INSV_MAGIC)


def _trailer(src: Path, out: Path, start: int, count: int, fps: float) -> np.ndarray:
    # The source can itself be a trim. Both exposure tables share the original pre-roll,
    # whereas the other camera data can have its own start and cadence.
    with src.open("rb") as f:
        index = directory(f, src.stat().st_size)

        def get(key):
            return record(f, index, key)

        exposure = get(4)[16 * start:16 * (start + count)]
        if len(exposure) != 16 * count:
            raise LookError(f"{src.name}: incomplete frame timestamps")
        times = np.frombuffer(exposure, "<u8")[::2]
        if np.any(times[1:] <= times[:-1]):
            raise LookError(f"{src.name}: frame timestamps out of order")
        first, last = int(times[0]), int(times[-1])
        raw = get(3)
        if len(raw) % IMU_SAMPLE.itemsize:
            raise LookError(f"{src.name}: incomplete gyro record")
        samples = imu_window(np.frombuffer(raw, IMU_SAMPLE), first, last)
        if (len(samples) < 10 or samples["ts"][0] > first or samples["ts"][-1] < last
                or np.any(np.diff(samples["ts"]) >= 50000)):
            raise LookError(f"{src.name}: incomplete gyro coverage for this cut")
        duration = count / fps
        meta = _update_meta(get(0x101), {9: out.stat().st_size, 10: int(duration),
                                        24: first, 93: round(duration * 1000)})
        records = {0x101: meta, 3: samples.tobytes(), 4: exposure}
        if 12 in index:
            rear = get(12)[16 * start:16 * (start + count)]
            if len(rear) != len(exposure):
                raise LookError(f"{src.name}: incomplete rear exposure table")
            records[12] = rear

        # Ancillary sensor rows on X4 and Air. 9, 11 and 27 share millisecond timestamps.
        # Keep only rows in the requested interval, including on a previously mapped trim.
        if 10 in index:
            records[10] = get(10)
        for key, stride, offset, dtype in ((9, 48, 0, "<u8"), (11, 0, 0, "<u4"),
                                           (27, 220, 3, "<u4"), (29, 9, 0, "<u8")):
            if key not in index:
                continue
            data = get(key)
            if key == 11:
                rows = index.get(9, (0, 0))[1] // 48
                stride = len(data) // rows if rows else 0
                if stride not in (258, 259) or rows * stride != len(data):
                    raise LookError(f"{src.name}: unsupported camera data layout in record 11")
            if len(data) % stride:
                raise LookError(f"{src.name}: incomplete sensor data in record {key}")
            stamps = np.ndarray(len(data) // stride, dtype, data, offset, strides=(stride,))
            us = stamps.astype(np.int64) * (1 if key == 29 else 1000)
            keep = (us >= first - 500000 / fps) & (us < last + 500000 / fps)
            records[key] = np.frombuffer(data, f"V{stride}")[keep].tobytes()
        # No stale edit lists or cached pictures from *outside* the selected range.
        # Unknown records cannot safely be assumed to be independent of the timeline.
        unknown = set(index) - records.keys() - {2, 0x16, 0x1C, 0x3D, 0x80}
        if 0x39 in unknown and get(0x39).startswith(b"TEO1"):
            unknown.remove(0x39)  # alternate trim exposure offset record
        if unknown:
            raise LookError(f"{src.name}: unsupported camera records {sorted(unknown)}")
    with out.open("ab") as f:
        _write_records(f, records)
    return times


def _streams(path: Path):
    streams = ffprobe(path)["streams"]
    return ([s for s in streams if s["codec_type"] == "video"],
            [s for s in streams if s["codec_type"] == "audio"])


def _copy_media(src: Path, out: Path) -> None:
    """Normalising a pre-trimmed clip needs no remux. Keep the sound and video byte for byte."""
    with src.open("rb") as f, out.open("wb") as dest:
        remaining = _trailer_start(f, src.stat().st_size)
        if not remaining:
            raise LookError(f"{src.name}: missing camera trailer")
        f.seek(0)
        while remaining:
            block = f.read(min(remaining, 4 << 20))
            if not block:
                raise LookError(f"{src.name}: incomplete video")
            dest.write(block)
            remaining -= len(block)


def _cut(src: Path, out: Path, a: int, b: int, fps: float, *, proxy: bool) -> np.ndarray:
    clock = timing(src)
    videos, audio = _streams(src)
    if clock.trim_start is None or not clock.frames or b > clock.frames:
        raise LookError(f"{src.name}: cannot establish the video/gyro alignment for this cut")
    if len(videos) != (1 if proxy else 2) or any(
        int(v.get("nb_frames", 0)) != clock.frames or abs(parse_fps(v["avg_frame_rate"]) - fps) > 0.001
        or float(v.get("start_time", 0)) != 0 for v in videos
    ):
        raise LookError(f"{src.name}: expected matching constant-rate camera streams starting at zero")
    if a == 0 and b == clock.frames:
        _copy_media(src, out)
        return _trailer(src, out, clock.trim_start + a, b - a, fps)
    pts, keys = video_frame_index(src)
    if len(pts) != clock.frames or any(abs(t - i / fps) > 0.0001 for i, t in enumerate(pts)):
        raise LookError(f"{src.name}: unsupported variable frame timing")
    seek, skip = keyframe_seek_plan(pts, keys, a)
    start, length = a / fps, (b - a) / fps
    copy = not skip and (b == clock.frames or not any(v.get("has_b_frames") for v in videos))
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", "2",
           "-ss", f"{start if copy else seek:.9f}", "-i", src]
    # A separate audio seek keeps encoder priming and video pre-roll out of the cut.
    if audio:
        cmd += ["-vn", "-ss", f"{start:.9f}", "-i", src]
    cmd += ["-map", "0:v"]
    if audio:
        cmd += ["-map", "1:a", "-c:a", "aac", "-b:a", "192k"]
    if copy:
        cmd += ["-c:v", "copy"]
    else:
        # Exact non-keyframe start. No hidden packets from before the cut: look360
        # indexes by packet number, so an MP4 edit list alone would break sync.
        cmd += ["-vf", f"trim=start_frame={skip}:end_frame={skip + b - a},setpts=PTS-STARTPTS",
                "-fps_mode", "passthrough", "-g", str(round(fps)), "-bf", "0"]
        if proxy:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-threads", "2"]
        elif all(v["codec_name"] == "hevc" for v in videos):
            print("Lossless HEVC encoding can be slow and produce large files. "
                  "Use --keyframe to start at the preceding keyframe and copy the lenses.", flush=True)
            cmd += ["-c:v", "libx265", "-preset", "ultrafast", "-tag:v", "hvc1",
                    "-x265-params", "lossless=1:pools=2:frame-threads=1:log-level=error"]
        else:
            raise LookError("exact encoding requires HEVC lens streams, try --keyframe")
    cmd += ["-t", f"{length:.9f}", "-movie_timescale", "1000000", "-f", "mp4", out]
    run_progress(cmd, stage=("copying " if copy else "encoding ") + src.name,
                 total_frames=b - a, fail_on=DECODE_ERRORS)
    result, sound = _streams(out)
    if len(result) != len(videos) or any(
        int(v.get("nb_frames", 0)) != b - a or abs(float(v["start_time"])) > 1e-5
        or abs(float(v["duration"]) - length) > 0.0001 for v in result
    ) or len(sound) != len(audio):
        raise LookError(f"{src.name}: ffmpeg returned the wrong streams or frame range")
    for original, cut in zip(audio, sound):
        expected = min(length, max(0, float(original.get("duration", 0)) - start))
        if abs(float(cut["start_time"])) > 0.001 or abs(float(cut["duration"]) - expected) > 0.025:
            raise LookError(f"{src.name}: audio does not match the cut")
    return _trailer(src, out, clock.trim_start + a, b - a, fps)


def trim_insv(src: Path, out: Path | None = None, *, start: float = 0, end: float | None = None,
              keyframe: bool = False, with_lrv: bool = True) -> list[Path]:
    """Cut [start, end) to the nearest frame. Publish only after both files validate."""
    src = src.expanduser().absolute()
    out = out.expanduser().absolute() if out else src.with_name(src.stem + "-trim.insv")
    if not src.is_file() or src.suffix.lower() != ".insv" or out.suffix.lower() != ".insv":
        raise LookError("specify an existing .insv source and a new .insv destination")
    jobs = [(src, out)]
    lrv = paired_proxy(src) if with_lrv else None
    if lrv:
        name = out.stem
        if _NAME_RE.match(name) and name.startswith("VID_") and "_00_" in name:
            name = "LRV_" + name[4:].replace("_00_", "_01_", 1)
        jobs.append((lrv, out.with_name(name + ".lrv")))
    for _, dest in jobs:
        if dest.exists() or dest.is_symlink():
            raise LookError(f"refusing to overwrite {dest}")
    if out.parent.is_dir() and paired_proxy(out):
        raise LookError(f"an existing preview would be paired with {out.name}, choose another name")
    videos, _ = _streams(src)
    if len(videos) != 2:
        raise LookError("expected two lens streams")
    fps = parse_fps(videos[0]["r_frame_rate"])
    clock = timing(src)
    if not clock.frames or clock.trim_start is None or fps <= 0:
        raise LookError("trim requires a continuous sequence of source exposures aligned with the video")
    if end is None:
        end = clock.frames / fps
    if not (0 <= start < end <= clock.frames / fps + 0.0005):
        raise LookError(f"expected 0 <= start < end <= {clock.frames / fps:.6f}s")
    a, b = round(start * fps), min(clock.frames, round(end * fps))
    if b - a < 2:
        raise LookError("keep at least two frames")
    if keyframe:
        pts, keys = video_frame_index(src)
        if len(pts) != clock.frames:
            raise LookError(f"{src.name}: unreliable video frame index")
        _, skip = keyframe_seek_plan(pts, keys, a)
        a -= skip
    print(f"keeping {fmt_ts(a / fps)} to {fmt_ts(b / fps)} ({b - a} frames)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".look360-trim-", dir=out.parent) as tmp:
        exposures = []
        for path, dest in jobs:
            temp = Path(tmp) / dest.name
            exposures.append(_cut(path, temp, a, b, fps, proxy=path == lrv))
            check = timing(temp)
            if check.frames != b - a or check.trim_start != 0 or check.mapped_ts:
                raise LookError(f"{path.name}: output video and motion data do not agree")
        if len(exposures) == 2 and not np.array_equal(*exposures):
            raise LookError("preview and original have different frame times, use --no-lrv")
        published = []
        try:
            for _, dest in jobs:
                os.link(Path(tmp) / dest.name, dest)    # atomic, never replace an existing file
                published.append(dest)
        except OSError:
            for dest in published:
                dest.unlink()
            raise
    return published
