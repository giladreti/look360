"""Synthetic angular rates and known frame times. No camera files or GPU required."""
import dataclasses
import math
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from look360 import gyro
from look360.calib import DualCalib, LensCalib, sensor_rows
from look360.editor import _apply_fx, shot_fx
from look360.mctf import Finish


def track():
    samples = np.zeros(12, dtype=gyro.IMU_SAMPLE)
    samples["ts"] = np.arange(12) * 1000
    samples["raw"] = 32768
    samples["raw"][:, 0] -= 1024
    samples["raw"][:, 3] += np.arange(12, dtype=np.uint16) * 100
    return gyro.ImuTrack(Path("sample.insv"), samples, (1000, 3000, 4000), 1000, 1., 2., (1250, 3500, 4750))


class StabilizationTests(unittest.TestCase):
    def test_fractional_intervals_do_not_round_or_double_count(self):
        t = track()
        with patch.object(gyro, "parse_insv_imu", return_value=t):
            mats = gyro._solve_flowstate(str(t.insv_path), None, None, False)
            legacy = gyro._solve_flowstate(str(t.insv_path), 0, None, False)
        # 0.75 ms at 100 deg/s, 1 ms at 200, 0.5 ms at 300.
        np.testing.assert_allclose(mats[0], np.eye(3))
        np.testing.assert_allclose(mats[1], gyro.r_yaw(-.425), atol=1e-12)
        np.testing.assert_allclose(mats[2], gyro.r_yaw(-.875), atol=1e-12)
        np.testing.assert_allclose(legacy[1], gyro.r_yaw(-.5), atol=1e-12)

    def test_row_knots_straddle_the_same_center_as_the_frame(self):
        t = track()
        with patch.dict("os.environ", {}, clear=True):
            rows = gyro.readout_rotations(t, "Insta360 X4", 1, 2, 2.)
        # 2500..3500 us crosses rates 200 and 300. 3500..4500 crosses 300 and 400.
        self.assertEqual(len(rows), 1)
        turns = np.asarray(rows[0]).reshape(5, 3)
        np.testing.assert_allclose(np.degrees(turns[:, 1]), [.25, .15, 0, -.15, -.35], atol=1e-10)
        np.testing.assert_allclose(turns[:, [0, 2]], 0, atol=1e-12)

    def test_invalid_exposures_fall_back(self):
        for duration in (0., -1., math.inf, math.nan):
            self.assertFalse(gyro._exposure_centers(np.array([1000]), np.array([duration]), 1.6))

    def test_bias_uses_retained_history_and_preserves_the_edit_origin(self):
        src = track()
        edit = dataclasses.replace(src, source=src, frame_ts=src.frame_ts[:2], center_ts=src.center_ts[:2])
        with patch.object(gyro, "DRIFT_MIN_SECONDS", .003), patch.object(gyro, "parse_insv_imu", return_value=edit), \
                patch.object(gyro, "_estimate_gyro_bias", return_value=(0, math.radians(100), 0)) as fit:
            mats = np.array(gyro._solve_flowstate(str(edit.insv_path), None, None, True))
        self.assertEqual(fit.call_args.args[1], src.center_ts)
        self.assertEqual(len(mats), 2)
        np.testing.assert_allclose(mats[1] @ mats[0].T, gyro.r_yaw(-.425 + .225), atol=1e-12)

    def test_near_vertical_gravity_update_does_not_switch_heading(self):
        old = gyro.norm((-.173, -.275, .946))
        up = gyro.norm((-.144, -.248, .958))
        first = np.array(gyro._level_basis(old, old))
        corrected = np.array(gyro._level_basis(old, up))
        self.assertGreater(first[:, 0] @ corrected[:, 0], .99)
        np.testing.assert_allclose(corrected[:, 1], up)
        np.testing.assert_allclose(corrected.T @ corrected, np.eye(3), atol=1e-12)

    def test_readout_defaults_and_explicit_plan_round_trip(self):
        t = track()
        self.assertEqual(gyro.readout_ms(t, Finish.from_plan({}).rolling_shutter), 2.)
        self.assertIsNone(gyro.readout_ms(dataclasses.replace(t, center_ts=()), None))
        self.assertIsNone(gyro.readout_ms(None, -1.))
        default = shot_fx({}, None, auto_readout=True)
        self.assertEqual(default["rolling_shutter"], -1.)
        raw = {}
        _apply_fx(raw, default, default)
        self.assertEqual(raw, {})
        _apply_fx(raw, dict(default, rolling_shutter=0), default)
        self.assertEqual(raw, {"rolling_shutter": False})
        self.assertIsNone(gyro.readout_ms(t, Finish.from_plan({"rolling_shutter": True}, raw).rolling_shutter))
        self.assertEqual(shot_fx(raw, {"rolling_shutter": 13.5}, auto_readout=True)["rolling_shutter"], 13.5)

    def test_preview_lookup_reads_both_sensors_top_to_bottom(self):
        lens = LensCalib(500, 0, 0, 0, 0, 0, (1, 0, 0, 0), 2000, 1000, gyro.IDENTITY_3)
        with patch.dict("os.environ", {}, clear=True):
            rows = sensor_rows(DualCalib(lens, lens, .03, 1.), width=32)
        image = np.frombuffer(rows, np.uint8).reshape(16, 32)
        self.assertTrue(np.all(np.diff(image[:, [0, 16]].astype(int), axis=0) > 0))
        np.testing.assert_array_equal(image[:, 0], image[:, 16])
