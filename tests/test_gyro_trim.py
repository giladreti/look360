"""Trim exposure clock checks. No recordings required."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from look360 import gyro
from look360.util import LookError


def table(start, *, magic=b"TEO1", version=1, mask=3):
    return struct.pack("<4sHHiiiii", magic, version, mask, start, start, 0, 0, 0)


def recording(path, trim):
    # Two pre-roll exposures, then ten original video frames.
    t = [1000000 + i * 33367 for i in range(12)]
    anchor = t[2]
    data = bytearray()
    index = bytearray()
    def add(tag, blob):
        index.extend(struct.pack("<HII", tag, len(blob), len(data)))
        data.extend(blob)
    add(3, b"".join(struct.pack("<Q6H", t[0]+1000*i, 30000, 32768, 32768,
                                32768+i, 32768, 32768) for i in range(400)))
    add(4, b"".join(struct.pack("<Qd", v, .004) for v in t))
    # Field 24, wire type 0.
    v = anchor
    raw = bytearray([0xc0, 1])
    while v >= 128:
        raw.append((v & 127) | 128)
        v >>= 7
    raw.append(v)
    add(0x101, raw)
    if trim is not None:
        add(0x3d, trim)
    data.extend(index)
    data.extend(struct.pack("<HI", 0, len(index)))
    data.extend(bytes(32) + struct.pack("<I", len(data)+72) + bytes(4) + gyro.INSV_MAGIC)
    path.write_bytes(data)
    return gyro.parse_insv_imu(path)


class TestTrim(unittest.TestCase):
    def test_optional_record(self):
        for value in (b"", table(3)[:-1], table(3, magic=b"NONE"), table(3, version=2),
                      table(3, mask=2), table(-1)):
            self.assertIsNone(gyro._trim_start_frame(value))
        self.assertEqual(gyro._trim_start_frame(table(6660)), 6660)
        self.assertEqual(gyro._trim_start_frame(table(0, mask=1)), 0)

    def test_untrimmed(self):
        with tempfile.TemporaryDirectory() as td, patch.object(gyro, "video_frame_index") as probe:
            tr = recording(Path(td)/"no.insv", None)
            self.assertEqual(gyro._frame_clock(tr, None, None)[0], tr.frame_ts[2:])
            probe.assert_not_called()

    @patch.object(gyro, "video_frame_index", return_value=((0., .033, .067), (0.,)))
    def test_window(self, probe):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td)/"trim.insv"
            tr = recording(f, table(4))
            self.assertEqual(gyro._frame_clock(tr, None, None)[:2], (tr.frame_ts[6:9], 0))
            self.assertEqual(len(gyro._solve_flowstate(str(f), None, None, True)), 3)
            full = recording(Path(td)/"full.insv", None)
            rs = gyro.rolling_shutter_vectors
            self.assertEqual(rs(f, 0, 3, readout_s=.015, track=tr),
                             rs(full.insv_path, 4, 7, readout_s=.015, track=full))
            self.assertEqual(gyro._frame_clock(recording(f, table(0)), None, None)[0], tr.frame_ts[2:5])
            with self.assertRaises(LookError):
                gyro._frame_clock(recording(f, table(8)), None, None)


if __name__ == "__main__":
    unittest.main()
