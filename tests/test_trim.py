"""Small camera files generated locally. Run with python -m unittest discover -s tests."""
from __future__ import annotations

import contextlib
import io
import shutil
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from look360.cli import main
from look360.editor import editor_proxy
from look360.gyro import IMU_SAMPLE, _frame_clock, parse_insv_imu, rolling_shutter_vectors
from look360.insv import directory, record, timing
from look360.media import paired_proxy
from look360.metadata import _enc_varint
from look360.trim import _write_records, trim_insv
from look360.util import LookError, ffprobe

ORIGIN = 1_000_000
STEP = 40_000    # 25 fps
COUNT = 20


def trailer(path, *, available=70, offset=32, short=False, origin=ORIGIN,
            points=None, exposure_offsets=None, exposure_id=0x3D, camera=None):
    """Like the Air sample: two pre-roll frames, then frame zero, then a trim within that take."""
    ts = origin + STEP * np.arange(-2, available)
    samples = np.zeros((len(ts) - 1) * 40 + 60, dtype=IMU_SAMPLE)
    samples["ts"] = ts[0] - 25000 + np.arange(len(samples)) * 1000
    samples["raw"] = 32768
    samples["raw"][:, 3] += np.arange(len(samples), dtype=np.uint16)
    frames = b"".join(struct.pack("<Qd", t, 0.01) for t in ts)
    rec = {0x101: _enc_varint(24 << 3) + _enc_varint(origin),
           3: (samples[:300] if short else samples).tobytes(), 4: frames, 12: frames,
           2: b"old picture", 0x16: b"old preview"}
    if camera:
        rec[0x101] += (b"\x12" + _enc_varint(len(camera)) + camera
                       + _enc_varint(25 << 3 | 1) + struct.pack("<d", 16.0)
                       + _enc_varint(28 << 3 | 1) + struct.pack("<d", 1.6))
        rec[4] = b"".join(struct.pack("<Qd", t, i * 0.0002 + 0.0001) for i, t in enumerate(ts))
    if offset is not None:
        t = np.arange(COUNT) * 40.0
        pairs = np.column_stack([t, t + offset * 40.0])
        if points is not None:
            pairs = np.array(points)
        rec[0x80] = struct.pack("<4I16x3d", 32, 1, len(pairs) * 16, len(pairs), pairs[-1, 0],
                               pairs[0, 1], pairs[-1, 1]) + pairs.astype("<f8").tobytes()
    if exposure_offsets is not None:
        rec[exposure_id] = struct.pack("<4sHHII12x", b"TEO1", 1, 3, *exposure_offsets)
    with path.open("ab") as f:
        _write_records(f, rec)


def box(tag, payload):
    return struct.pack(">I4s", len(payload) + 8, tag) + payload


class ClockTests(unittest.TestCase):
    def fixture(self, duration=800, **kwargs):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "sample.insv"
        sizes = box(b"stsz", struct.pack(">3I", 0, 0, COUNT))
        handler = box(b"hdlr", bytes(8) + b"vide")
        header = box(b"mdhd", struct.pack(">12xII", 1000, duration))
        video = box(b"mdia", header + handler + box(b"minf", box(b"stbl", sizes)))
        path.write_bytes(box(b"moov", box(b"trak", video)))
        trailer(path, **kwargs)
        return path

    def test_map_selects_exposures_silently_even_with_stale_offsets(self):
        for offsets in (None, (32, 32), (0, 0), (12, 1)):
            with self.subTest(offsets=offsets), contextlib.redirect_stderr(io.StringIO()) as log:
                path = self.fixture(exposure_offsets=offsets)
                track = parse_insv_imu(path)
                self.assertEqual(timing(path).trim_start, 2 + 32)
                self.assertEqual(log.getvalue(), "")
                self.assertEqual(track.first_frame_ts, ORIGIN + 32 * STEP)
                self.assertEqual(track.frame_ts, tuple(ORIGIN + i * STEP for i in range(32, 52)))
                self.assertLess(track.samples["ts"][0], track.first_frame_ts)
                self.assertGreater(track.samples["ts"][-1], track.frame_ts[-1])

    def test_exposure_centers_use_source_rows_after_preroll(self):
        for model in (b"Insta360 X4", b"Insta360 X4 Air"):
            for offset in (None, 32):
                with self.subTest(model=model, offset=offset):
                    track = parse_insv_imu(self.fixture(camera=model, offset=offset))
                    clock, lag, _ = _frame_clock(track, None, None)
                    start = offset or 0
                    self.assertEqual(lag, 0)
                    for i, t in enumerate(clock):
                        row = i + start + 2
                        self.assertEqual(t, ORIGIN + (i + start) * STEP + 1600 - (row * 100 + 50))
                    self.assertEqual(_frame_clock(track, 123, None)[:2], (track.frame_ts, 123))
                    if offset:
                        self.assertEqual(track.frame_ts, track.source.frame_ts[34:54])
                        self.assertEqual(track.center_ts, track.source.center_ts[34:54])
                        self.assertGreater(len(track.source.samples), len(track.samples))

    def test_sparse_map_interpolates_exposure_duration(self):
        track = parse_insv_imu(self.fixture(camera=b"Insta360 X4 Air",
                                           points=[(0, 1280), (400, 1880), (760, 2240)]))
        # Frame 1 is halfway between exposure rows 35 and 36.
        self.assertEqual(track.center_ts[1], track.frame_ts[1] + 1600 - 3600)

    def test_other_cameras_and_missing_metadata_keep_hardware_clock(self):
        for model in (None, b"Insta360 X6"):
            track = parse_insv_imu(self.fixture(camera=model))
            self.assertFalse(track.center_ts)
            self.assertEqual(_frame_clock(track, None, None)[:2], (track.frame_ts, 0))

    def test_map_uses_hardware_timestamps_with_sensor_drift(self):
        path = self.fixture()
        with path.open("r+b") as f:
            records = directory(f, path.stat().st_size)
            pos, size = records[4]
            frames = np.frombuffer(record(f, records, 4), "<u8").copy()
            frames[::2] = ORIGIN + (np.arange(size // 16) - 2) * (STEP + 3)
            f.seek(pos)
            f.write(frames.tobytes())
        self.assertEqual(parse_insv_imu(path).frame_ts, tuple(ORIGIN + i * (STEP + 3) for i in range(32, 52)))

    def test_sparse_forward_map_interpolates_at_every_picture(self):
        # The first ten intervals advance 1.5 source frames each, then one each.
        path = self.fixture(points=[(0, 1280), (400, 1880), (760, 2240)])
        track = parse_insv_imu(path)
        expected = [ORIGIN + 32 * STEP + i * 60000 for i in range(10)]
        expected += [ORIGIN + i * STEP for i in range(47, 57)]
        self.assertEqual(track.frame_ts, tuple(expected))
        self.assertIsNone(timing(path).trim_start)

    def test_unreadable_map_never_uses_the_start_of_the_take(self):
        for points in ([(0, 0), (760, 7600)], [(0, 100), (760, 0)], [(0, 0), (760, np.nan)],
                       [(0, 0), (0, 400), (760, 760)], [(0, 0), (400, 400)]):
            with self.subTest(points=points):
                path = self.fixture(points=points, exposure_offsets=(32, 32))
                self.assertIsNone(timing(path).trim_start)
                self.assertIsNone(parse_insv_imu(path))

    def test_short_cached_preview_is_skipped_but_preserved(self):
        path = self.fixture(available=COUNT, offset=None)
        cache = path.parent / "processed" / "proxies" / "sample.mp4"
        cache.parent.mkdir(parents=True)
        data = path.read_bytes()
        stsz = data.index(b"stsz") + 12
        stale = data[:stsz] + struct.pack(">I", COUNT - 8) + data[stsz+4:]
        cache.write_bytes(stale)
        path.with_suffix(".lrv").write_bytes(stale)
        with patch.object(Path, "cwd", return_value=path.parent), patch("look360.editor.stitch_one") as stitch:
            stitch.side_effect = lambda src, out, **kw: out.write_bytes(data)
            with contextlib.redirect_stderr(io.StringIO()) as log:
                rebuilt = editor_proxy({}, path, show_progress=False)
                self.assertEqual(editor_proxy({}, path, show_progress=False), rebuilt)
            self.assertEqual(log.getvalue(), "")
            stitch.assert_called_once()
            self.assertEqual(stitch.call_args.args[0], path)
        self.assertEqual(cache.read_bytes(), stale)
        self.assertEqual(rebuilt.read_bytes(), data)

    def test_camera_padding_is_normal(self):
        for extra in (0, 1, 2, 7):
            path = self.fixture(available=COUNT + extra, offset=None)
            self.assertEqual(timing(path).trim_start, 2)
            self.assertEqual(len(parse_insv_imu(path).frame_ts), COUNT + extra + 2)

    def test_untrusted_clocks_are_not_cut(self):
        for kwargs in (dict(offset=None), dict(offset=None, exposure_offsets=(32, 32)), dict(offset=55),
                       dict(available=COUNT - 1, offset=None), dict(available=COUNT, offset=None, short=True),
                       dict(available=COUNT, offset=None, duration=1600)):
            with self.subTest(kwargs=kwargs), contextlib.redirect_stderr(io.StringIO()) as log:
                path = self.fixture(**kwargs)
                info = timing(path)
                self.assertIsNone(info.trim_start)
                self.assertEqual(log.getvalue(), "")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires ffmpeg and ffprobe")
class CutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.src = Path(cls.tmp.name) / "VID_20260101_120000_00_001-trim.insv"
        cls.lrv = cls.src.with_name("LRV_20260101_120000_01_001-trim.lrv")
        for path in (cls.src, cls.lrv):
            proxy = path == cls.lrv
            args = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=" + ("192x96" if proxy else "96x96") + ":rate=25:duration=0.8",
                    "-f", "lavfi", "-i", "sine=frequency=430:sample_rate=48000:duration=0.8", "-map", "0:v"]
            if not proxy:
                args += ["-map", "0:v"]
            args += ["-map", "1:a", "-c:a", "aac", "-c:v", "libx264" if proxy else "libx265",
                     "-g", "10", "-bf", "0", "-preset", "ultrafast", "-threads", "1"]
            if not proxy:
                args += ["-x265-params", "log-level=error:pools=1:frame-threads=1"]
            subprocess.run(args + ["-f", "mp4", path], check=True)
            trailer(path, exposure_offsets=(0, 0), exposure_id=0x39 if proxy else 0x3D)

    def test_exact_repeated_cut_and_matching_lrv(self):
        dest = self.src.with_name("clip.insv")
        self.assertEqual(paired_proxy(self.src), self.lrv)
        original = self.src.read_bytes()
        paths = trim_insv(self.src, dest, start=0.12, end=0.6)
        self.assertEqual(paths, [dest, paired_proxy(dest)])
        for p in paths:
            self.assertEqual(timing(p).trim_start, 0)
            self.assertEqual(timing(p).frames, 12)
            self.assertEqual(parse_insv_imu(p).frame_ts, parse_insv_imu(self.src).frame_ts[3:15])
            self.assertEqual(rolling_shutter_vectors(p, 0, 12, readout_s=.016),
                             rolling_shutter_vectors(self.src, 3, 15, readout_s=.016))
            with p.open("rb") as f:
                records = directory(f, p.stat().st_size)
                self.assertEqual(set(records), {3, 4, 12, 0x101})
                self.assertEqual(record(f, records, 4), record(f, records, 12))
            streams = ffprobe(p)["streams"]
            self.assertEqual(len(streams), 3 if p == dest else 2)
            self.assertAlmostEqual(float(streams[-1]["duration"]), .48, places=3)
        def raw(p):
            return subprocess.check_output(["ffmpeg", "-v", "error", "-i", p, "-map", "0:v:0",
                                            "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"])
        frame_size = 96 * 96 * 3 // 2
        self.assertEqual(raw(dest), raw(self.src)[3 * frame_size:15 * frame_size])
        again, = trim_insv(dest, start=0, end=.2, with_lrv=False)
        self.assertEqual(parse_insv_imu(again).frame_ts, parse_insv_imu(self.src).frame_ts[3:8])
        self.assertEqual(self.src.read_bytes(), original)
        with self.assertRaises(LookError):
            trim_insv(self.src, dest)

    def test_cli_trim_and_insv_trim(self):
        for cmd in (["trim"], ["insv", "trim"]):
            with self.subTest(cmd=cmd):
                dest = self.src.parent / cmd[0] / "VID_20260101_120000_00_002.insv"
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as log:
                    rc = main([*cmd, str(self.src), "--start", "0:00.40", "--duration", ".20",
                               "--no-lrv", "-o", str(dest)])
                self.assertEqual(rc, 0)
                self.assertNotIn("warning:", log.getvalue())
                self.assertIsNone(paired_proxy(dest))
                self.assertEqual(parse_insv_imu(dest).frame_ts, parse_insv_imu(self.src).frame_ts[10:15])

    def test_keyframe_and_invalid_range(self):
        dest = self.src.with_name("key.insv")
        with self.assertRaises(LookError):
            trim_insv(self.src, dest, start=.7, end=.4)
        self.assertFalse(dest.exists())
        trim_insv(self.src, dest, start=.52, end=.76, keyframe=True, with_lrv=False)
        self.assertEqual(parse_insv_imu(dest).frame_ts, parse_insv_imu(self.src).frame_ts[10:19])

    def test_non_contiguous_map_can_play_but_cannot_be_flattened(self):
        src = self.src.with_name("variable.insv")
        with self.src.open("rb") as f:
            n = min(pos for pos, size in directory(f, self.src.stat().st_size).values())
        src.write_bytes(self.src.read_bytes()[:n])
        trailer(src, points=[(0, 1280), (400, 1880), (760, 2240)])
        self.assertEqual(len(parse_insv_imu(src).frame_ts), COUNT)
        with self.assertRaisesRegex(LookError, "continuous"):
            trim_insv(src)
        self.assertFalse(src.with_name("variable-trim.insv").exists())

    def test_bad_companion_cannot_leave_half_a_pair(self):
        bad = self.src.with_name("other.insv")
        bad.write_bytes(self.src.read_bytes())
        proxy = bad.with_suffix(".lrv")
        with self.lrv.open("rb") as f:
            n = min(pos for pos, size in directory(f, self.lrv.stat().st_size).values())
        proxy.write_bytes(self.lrv.read_bytes()[:n])
        trailer(proxy, origin=ORIGIN + STEP)
        out = self.src.with_name("pair.insv")
        with self.assertRaisesRegex(LookError, "different frame times"):
            trim_insv(bad, out)
        self.assertFalse(out.exists())
        self.assertFalse(out.with_suffix(".lrv").exists())

    def test_whole_clip_preserves_media_bytes(self):
        dest, proxy = trim_insv(self.src)
        self.assertEqual(paired_proxy(dest), proxy)
        for p, src in ((dest, self.src), (proxy, self.lrv)):
            self.assertEqual(timing(p).trim_start, 0)
            self.assertEqual(parse_insv_imu(p).frame_ts, parse_insv_imu(src).frame_ts)
            with src.open("rb") as f:
                n = min(pos for pos, size in directory(f, src.stat().st_size).values())
            self.assertEqual(src.read_bytes()[:n], p.read_bytes()[:n])
