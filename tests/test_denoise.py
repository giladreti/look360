"""What sets the strength of the clean-up. Run with python -m unittest discover -s tests."""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from look360.insv import directory, frame_iso, record
from look360.mctf import Finish, denoise_value, iso_strength
from look360.trim import _write_records
from look360.util import LookError
from test_trim import COUNT, ORIGIN, STEP, box, trailer


def clip(path: Path, isos, **kwargs) -> Path:
    """A small camera file whose record 9 says ``isos``, one per exposure from two before the first picture."""
    sizes = box(b"stsz", struct.pack(">3I", 0, 0, COUNT))
    media = box(b"mdia", box(b"mdhd", struct.pack(">12xII", 1000, 800)) + box(b"hdlr", bytes(8) + b"vide")
                + box(b"minf", box(b"stbl", sizes)))
    path.write_bytes(box(b"moov", box(b"trak", media)))
    size = path.stat().st_size
    trailer(path, **kwargs)
    if isos is not None:
        with path.open("rb") as f:
            index = directory(f, path.stat().st_size)
            records = {k: record(f, index, k) for k in index}
        rows = np.zeros((len(isos), 24), "<u2")
        rows[:, 9] = [-(-iso * 64 // 100) << 3 for iso in isos]
        rows[:, :4] = ((ORIGIN + STEP * (np.arange(len(isos)) - 2)) // 1000).astype("<u8").view("<u2").reshape(-1, 4)
        with path.open("r+b") as f:
            f.truncate(size)
            f.seek(0, 2)
            _write_records(f, records | {9: rows.tobytes()})
    return path


class IsoTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sample.insv"

    def test_every_picture_gets_the_iso_of_its_own_exposure(self):
        # the trim map puts picture 0 on exposure 32, which is row 34 of the record
        isos = [100] * 34 + [400] * 5 + [1600] * 40
        got = frame_iso(clip(self.path, isos), 0, 10)
        np.testing.assert_allclose(got, [400] * 5 + [1600] * 5)
        np.testing.assert_allclose(frame_iso(self.path, 4, 2), [400, 1600])

    def test_rows_without_a_reading_take_their_neighbours(self):
        isos = [100] * 34 + [200, 0, 0, 200] + [200] * 40
        np.testing.assert_allclose(frame_iso(clip(self.path, isos), 0, 6), 200)

    def test_a_file_that_does_not_say(self):
        self.assertIsNone(frame_iso(clip(self.path, None), 0, 10))
        self.assertIsNone(frame_iso(clip(self.path, [0] * 72), 0, 10))
        self.assertIsNone(frame_iso(clip(self.path, [100] * 72), 15, 10))      # beyond the last picture

    def test_strength_grows_with_iso(self):
        s = iso_strength(np.array([50, 100, 200, 565, 5000, 20000]))
        self.assertTrue(np.all(np.diff(s) >= 0))
        self.assertEqual((s[0], s[-1]), (s[1], s[-2]))


class DenoiseValueTests(unittest.TestCase):
    def test_values(self):
        self.assertEqual(denoise_value("auto")[1], "auto")
        self.assertEqual(denoise_value(" ISO ")[1], "iso")
        self.assertEqual(denoise_value(3), (3, ""))
        self.assertEqual(denoise_value(False), (0, ""))
        with self.assertRaises(LookError):
            denoise_value("strong")

    def test_shot_overrides_plan(self):
        self.assertEqual(Finish.from_plan({"denoise": "auto"}, {"denoise": "iso"}).guided, "iso")
        self.assertEqual(Finish.from_plan({"denoise": "iso"}, {"denoise": 2}).guided, "")


if __name__ == "__main__":
    unittest.main()
