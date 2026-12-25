"""Run with PYTHONPATH=src python -m unittest discover -s tests."""
import math
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from look360 import editor, lensguard as guard, stitch
from look360.calib import seam_base
from look360.mctf import Finish
from look360.shots import Shot, plan_shots
from look360.util import LookError


def v6(family=71, fx=4588.56):
    # A V6 pair with the radial terms used to check SDK projection.
    rear = [1.94817, fx, 4588.49, 3995.09, 3018.32, -.424, .021, 89.948, 0, 0, 0,
            .65423673, -1.84178030, 9.84565926, -20.13350296, 0, .00287514, -.00020777,
            0, 0, 0, 0, 0, 0, 16000, 6000, family]
    front = rear.copy()
    front[1:4] = [4585.87, 4586.89, 12001.53]
    front[10:15] = [-.030293, .65069616, -1.76893306, 9.24433708, -19.02107048]
    return "_".join(map(str, [2, *rear, *front, 394240])).encode()


def resolve(mode="auto", state=4, detected=0, offset=None, original=None, deg=None, votes=100, times=6):
    fields = [(111, offset or v6()), (112, original), (104, detected)]
    if state is not None:
        fields.append((68, state))
    evidence = (None if deg is None else math.radians(deg), votes, times)
    with patch.object(guard, "_fields", return_value=fields), \
            patch.object(guard, "inspect", return_value=Mock(kind="dual2")), \
            patch.object(guard, "seam_evidence", return_value=evidence) as measure:
        result = guard.resolve(Path("clip.insv"), b"", .96, "Insta360 X4", None, mode)
        if mode != "auto":
            measure.assert_not_called()
        return result


class Guards(unittest.TestCase):
    def test_sdk_profile(self):
        for mode, rear, front in [("standard", 4650.496, 4644.444), ("premium", 4675.636, 4669.552),
                                  ("mixed", 4661.791, 4655.725)]:
            c = resolve(mode)
            self.assertAlmostEqual(c.rear.model[1], rear, delta=.003)
            self.assertAlmostEqual(c.front.model[1], front, delta=.003)
            self.assertEqual(c.front.model[1], c.front.model[2])
            self.assertEqual(c.rear.model[-2:], (.00287514, -.00020777))
            self.assertAlmostEqual(c.front.cx_off, 1.53)
            self.assertEqual(c.baseline_m, .030293)
        self.assertAlmostEqual(resolve("standard", offset=v6(fx=4688.56)).rear.radius, 4700.897, delta=.005)
        self.assertEqual(resolve("bare").rear.model[1:3], (4588.56, 4588.49))

    def test_enums_are_distinct(self):
        for state, expected in [(0, "bare"), (4, "standard"), (5, "premium"), (6, "mixed")]:
            self.assertEqual(resolve(state=state).lens_guard, expected)
        for detected, expected in [(1, "standard"), (2, "premium"), (3, "bare"), (4, "mixed")]:
            self.assertEqual(resolve(detected=detected).lens_guard, expected)
        self.assertIsNone(resolve(state=7))
        self.assertIsNone(resolve(state=2))
        self.assertIsNone(resolve(detected=5))

    def test_vote_and_override(self):
        self.assertEqual(resolve(deg=-1.5).lens_guard, "bare")
        self.assertEqual(resolve(deg=-1.5, times=1).lens_guard, "standard")
        self.assertEqual(resolve(deg=-1.5, votes=6).lens_guard, "standard")
        self.assertEqual(resolve(deg=2.).lens_guard, "standard")
        self.assertEqual(resolve("premium", detected=3, deg=-1.5).lens_guard, "premium")
        self.assertIsNone(resolve(state=None))
        self.assertEqual(resolve(state=None, deg=.1).lens_guard, "mixed")
        self.assertEqual(resolve(state=None, deg=-1.4).lens_guard, "bare")

    def test_no_double_correction(self):
        current = v6(107)
        self.assertEqual(resolve(offset=current).rear.radius, 4588.56)
        self.assertEqual(resolve("bare", offset=current, original=v6()).rear.radius, 4588.56)
        with self.assertRaises(LookError):
            resolve("premium", offset=current)
        self.assertIsNone(resolve(offset=b"bad"))
        self.assertIsNone(resolve(offset=v6(999)))
        with self.assertRaises(LookError):
            resolve("premium", offset=v6(999))

    def test_air_profile_and_guard_off(self):
        row = [2.31494, 7099.72, 7103.36, 3712, 3712, 0, 0, 90, 0, 0, 0,
               .92996031, -1.45535576, .69847417, 7.18838882, 0, -.00415759, .00042129,
               0, 0, 0, 0, 0, 0, 14848, 7424, 131]
        front = row.copy()
        front[3] = 11136
        data = "_".join(map(str, [2, *row, *front, 394240])).encode()
        args = Path("air.insv"), b"", 29 / 30, "Insta360 X4 Air", None
        with patch.object(guard, "_fields", return_value=[(111, data), (68, 4), (104, 3)]):
            self.assertEqual(guard.resolve(*args, "auto").lens_guard, "bare")
            c = guard.resolve(*args, "premium")
            self.assertEqual(c.lens_guard, "standard")
            self.assertAlmostEqual(c.front.model[1], 7224.647, delta=.003)
            self.assertFalse(stitch._local_parallax(c))

    def test_local_parallax_follows_resolved_optics(self):
        self.assertTrue(stitch._local_parallax(resolve(deg=.1)))
        self.assertTrue(stitch._local_parallax(resolve("premium")))
        self.assertTrue(stitch._local_parallax(resolve("mixed")))
        self.assertFalse(stitch._local_parallax(resolve(deg=-1.5)))
        self.assertFalse(stitch._local_parallax(replace(resolve("standard"), lens_guard="legacy")))

    def test_no_old_seam_prior(self):
        with patch("look360.calib.seam_evidence", return_value=(None, 0, 0)):
            self.assertEqual(seam_base(None, resolve("standard")), 0.)
            self.assertEqual(seam_base(None, resolve("bare")), 0.)

    def test_plan(self):
        plan = {"lens_guard": "auto", "shots": [{"start": 0, "end": 1}]}
        raw = plan["shots"][0]
        self.assertEqual(plan_shots(plan)[0].lens_guard, "auto")
        self.assertEqual(Finish.from_plan({}).lens_guard, "legacy")
        fx = editor.shot_fx(plan, raw)
        editor._apply_fx(raw, dict(fx, lens_guard="premium"), fx)
        self.assertEqual(Shot.from_dict(raw).to_dict()["lens_guard"], "premium")
        self.assertEqual(Finish.from_plan(plan, raw).lens_guard, "premium")
        with self.assertRaises(LookError):
            Finish.from_plan({"lens_guard": "unknown"})
