"""Independent numerical checks for the X4 belt, temporal state and map transport."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from look360 import disflow as d, editor, shots, stitch
from look360.calib import _make_model_lens, DualCalib
from look360.cli import build_parser
from look360.lensfix import LensFix
from look360.media import MediaInfo
from look360.mctf import Finish
from look360.util import LookError


def calibration():
    row = [1.94817, 4650., 4650., 2880., 2880., 0., 0., 90., 0., 0., 0.,
           .74735, -2.69539, 13.8048, -27.483, 0., .002, -.003, .001, .002,
           .003, .004, .005, .006, 11520., 5760., 107.]
    lens = _make_model_lens(row, .25, 4, 16, 1.)
    return DualCalib(lens, lens, .03, 1., "Insta360 X4", lens_guard="standard")


class Filtering(unittest.TestCase):
    def test_histogram_order_and_eviction(self):
        for reverse in (True, False):
            f = d.PatchMedian(reverse)
            def apply(x):
                value = np.full((178, 8), f.origin + (x+.4)/f.scale, np.float32)
                return f.apply(value)[0, 0]
            for x, expected in [(14, 14), (2, 2), (9, 9), (5, 5), (6, 6)]:
                self.assertAlmostEqual(apply(x), f.origin + expected/f.scale, places=6)
            self.assertAlmostEqual(apply(161), f.origin + 161.4/f.scale, places=5)
            self.assertAlmostEqual(apply(14), f.origin + 6/f.scale, places=6)

    def test_motion_window_and_threshold(self):
        rng = np.random.default_rng(42)
        a, b = rng.integers(0, 13, size=(2, 1080, 60), dtype=np.uint8)
        old = np.zeros_like(a)
        mask = d.motion_mask((a, b), (old, old))
        flags = (np.maximum(a, b) >= 10).astype(np.uint8)
        w = flags.copy()
        for y in range(1080):
            for x in range(60):
                region = flags[max(0, y-10)+1:y+11, max(0, x-6)+1:x+7]
                if region.sum() >= int(.2 * region.size):
                    w[y, x] = 255
        np.testing.assert_array_equal(mask, cv2.resize(w, (30, 540)))

    def test_dense_translation_and_history(self):
        a = np.zeros((540, 30), np.uint8)
        u = np.full((178, 8), 1.5, np.float32)
        flow = d.densify(a, a, u, -u)
        np.testing.assert_array_equal(flow[..., 0], 1.5)
        np.testing.assert_array_equal(flow[..., 1], -1.5)
        changed = np.zeros_like(a)
        changed[120] = 1
        dense, full = d.update_dense(flow, np.zeros_like(flow), changed)
        self.assertAlmostEqual(dense[0, 0, 0], .03)
        self.assertAlmostEqual(dense[120, 0, 0], 1.5)
        self.assertAlmostEqual(full[-1, -1, 1], -.06)

    @unittest.skipIf(d._dis_native is None, "optional C extension")
    def test_native_matches_reference(self):
        rng = np.random.default_rng(79)
        a, b = rng.integers(0, 256, (2, 540, 30), np.uint8)
        u, v = rng.uniform(-3, 3, (2, 178, 8)).astype(np.float32)
        coords = rng.uniform((-4, -3), (36, 545), (400, 2)).astype(np.float32)
        dense = d.densify(a, b, u, v)
        samples = d.sample(dense, coords, True)
        with patch.object(d, "_dis_native", None):
            np.testing.assert_allclose(d.densify(a, b, u, v), dense, atol=2e-6)
            np.testing.assert_array_equal(d.sample(dense, coords, True), samples)

    def test_direction_and_state(self):
        s = d.Stitcher(calibration(), 256)
        a = np.random.default_rng(4).integers(0, 256, (2, 256, 256), np.uint8)
        for images in (a, a[:, ::-1]):
            rear, front, alpha = s.frame(images)
            for uv in (rear, front):
                self.assertTrue(np.isfinite(uv).all())
                np.testing.assert_array_equal(uv[~s.active], 0)
            self.assertTrue(((alpha >= 0) & (alpha <= 1)).all())


class Geometry(unittest.TestCase):
    def test_warp_and_fallback(self):
        pos = np.array([[1, 1]], np.float32)
        own = np.array([[.25]], np.float32)
        base = np.full((1, 1, 2), .1, np.float32)
        belt = (np.indices((4, 4), dtype=np.float32)[::-1].transpose(1, 2, 0)+1)/5
        flow = np.full_like(belt, .5)
        def shift():
            return d.warp(base, belt, pos, own, flow, own > 0)
        np.testing.assert_allclose(shift(), .475)
        belt[2, 2] = 0
        np.testing.assert_array_equal(shift(), base)

    def test_sphere_and_wrap(self):
        _, rear, use, xy = d.sphere()
        self.assertEqual(rear[50, 0], 1)
        self.assertEqual(rear[50, 100], 0)
        self.assertEqual(rear[50, 50], .5)
        np.testing.assert_allclose(xy[rear[use] == .5, 0], 29.5, atol=1e-4)
        flow = np.ones((1080, 60, 2), np.float32)
        flow[:540] = 0
        d.close_ring(flow)
        self.assertTrue(0 < flow[54, 0, 0] < 1)
        self.assertTrue((flow[60] == 0).all())

    def test_visibility_and_double_holes(self):
        a = np.full((100, 200), .25, np.float32)
        uv = np.full((100, 200, 2), .25, np.float32)
        masks = np.ones((2, 800, 800), np.float32)
        def center():
            return d.refine_alpha([uv, uv], (a, 1-a), masks)[50, 50]
        self.assertAlmostEqual(center(), .25)
        masks[0] *= .5
        self.assertAlmostEqual(center(), 1/7)
        masks[1] = 0
        self.assertEqual(center(), 1)
        masks[0] = 0
        self.assertEqual(center(), .25)

    def test_lens_flags_wrap_in_longitude_only(self):
        a = np.full((100, 200), .25, np.float32)
        uv = np.full((100, 200, 2), .25, np.float32)
        masks = np.ones((2, 800, 800), np.float32)
        flags = np.full(a.shape, 2, np.uint8)
        flags[0, 0] = flags[21, 0] = 1
        alpha = d.refine_alpha([uv, uv], (a, 1-a), masks, flags)
        self.assertEqual(alpha[20, -1], .25)
        self.assertEqual(alpha[20, -2], 0)
        self.assertEqual(alpha[-1, -1], 0)
        masks.fill(0)
        flags.fill(1)
        self.assertEqual(d.refine_alpha([uv, uv], (a, 1-a), masks, flags)[20, 0], 1)

    def test_packed_data_both_planes(self):
        r = np.random.default_rng(7)
        rear, front = r.uniform(-.06, .06, (2, 100, 200, 2)).astype('f')
        alpha = r.random((100, 200), dtype=np.float32)
        raw = d.pack(rear, front, alpha)
        self.assertEqual(raw.nbytes, d.MAP_W*d.MAP_H*3//2)
        y = raw[:500].reshape(500, 2, 201).transpose(0, 2, 1)
        uv = raw[1000:].reshape(500, 201, 2)
        np.testing.assert_array_equal(y, uv)
        np.testing.assert_array_equal(y[:, 0], y[:, -1])
        data = (y[:, :-1, 0].astype(float)*256 + y[:, :-1, 1]).reshape(5, 100, 200)
        np.testing.assert_allclose(data[0]/65535, alpha, atol=8e-6)
        for k, lens in ((1, rear), (3, front)):
            np.testing.assert_allclose((data[k:k+2].transpose(1, 2, 0)-32768)/262144, lens, atol=2e-6)


class Integration(unittest.TestCase):
    def test_modes(self):
        parser = build_parser()
        for arg, value in [([], None), (["--parallax"], True), (["--no-parallax"], False), (["--dis"], "dis")]:
            self.assertEqual(parser.parse_args(["render", "a.json", *arg]).parallax, value)
        self.assertEqual(Finish.from_plan({}).parallax, "auto")
        self.assertIs(Finish.from_plan({"parallax": True}).parallax, True)
        self.assertIs(Finish.from_plan({"parallax": "dis"}, {"parallax": False}).parallax, False)
        with self.assertRaises(LookError):
            Finish.from_plan({"parallax": "DISX"})
        plan = {"parallax": "dis", "shots": [{"start": 0, "end": 1, "keyframes": [[0, 0, 0, 90]]}]}
        self.assertTrue(shots.plan_uses_dis(plan))
        self.assertEqual(shots.plan_shots(plan)[0].to_dict()["parallax"], "dis")
        had = editor.shot_fx({}, {})
        raw = {}
        editor._apply_fx(raw, dict(had, parallax="dis"), had)
        self.assertEqual(editor.shot_fx({}, raw)["parallax"], "dis")

    def test_default(self):
        with tempfile.TemporaryDirectory() as folder:
            src, master = Path(folder)/"a.insv", Path(folder)/"m.mp4"
            src.touch(), master.touch()
            plan = {"insv": str(src), "master": str(master), "shots": [{"start": 0, "end": 1}]}
            info = MediaInfo(src, kind="dual2")
            for cal, kind, want in ((calibration(), "dual2", "dis"), (None, "dual2", True), (calibration(), "dfisheye", True)):
                info.kind = kind
                with patch.object(d, "inspect", return_value=info), patch.object(d, "parse_insv_calibration", return_value=cal), \
                        patch.object(shots, "parse_insv_calibration", return_value=cal), patch.object(shots, "has_opencl", return_value=True):
                    self.assertEqual(shots.resolve_parallax("auto", src), want)
                    self.assertIs(shots.resolve_parallax("auto", src, dive=True), True)
                    self.assertEqual(editor.shot_fx(plan, plan["shots"][0])["parallax"], want)
                    # an older master is not used for a clip that is DIS by default, but is where a seam was asked for
                    self.assertEqual(shots.plan_direct_insv(plan), src if want == "dis" else None)
                    self.assertIsNone(shots.plan_direct_insv({**plan, "parallax": True}))
                    self.assertFalse(shots.plan_uses_dis(plan))
            had = {**editor.shot_fx({}, {}), "parallax": "dis"}
            raw = {}
            editor._apply_fx(raw, dict(had), had)
            self.assertEqual(raw, {})                       # the default is not written into a plan
            editor._apply_fx(raw, dict(had, parallax=True), had)
            self.assertEqual(raw, {"parallax": True})

    def test_state_goes_on(self):
        rng = np.random.default_rng(1)
        c, pairs = calibration(), rng.integers(0, 255, (4, 2, 64, 64), np.uint8)
        whole, half, rest = d.Stitcher(c, 64), d.Stitcher(c, 64), d.Stitcher(c, 64)
        want = [whole.frame(p) for p in pairs][-1]
        for p in pairs[:2]:
            half.frame(p)
        rest.resume(half.state())
        for x, y in zip(want, [rest.frame(p) for p in pairs[2:]][-1]):
            np.testing.assert_array_equal(x, y)

    def test_proxy_has_to_match_every_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder)/"VID_20260121_101350_00_031-trim.insv"
            lrv = Path(folder)/"LRV_20260121_101350_01_031-trim.lrv"
            lrv.touch()
            info = MediaInfo(lrv, kind="dfisheye", width=1664, height=832)
            full = ((0., .033, .066), (0.,))
            shifted = ((0., .034, .066), (0.,))
            with patch.object(d, "inspect", return_value=info), \
                    patch.object(d, "video_frame_index", side_effect=[full, shifted, full, full]):
                self.assertEqual(d._proxy(src), (None, 1080))
                self.assertEqual(d._proxy(src), (lrv, 832))

    def test_restart_on_corrupt_or_short_proxy(self):
        for failure in (2, subprocess.CalledProcessError(1, "ffmpeg")):
            with patch.object(d, "_proxy", return_value=(Path("a.lrv"), 832)), \
                    patch.object(d, "_write_maps", side_effect=[failure, 6]) as compute:
                d.write_maps(Path("maps"), Path("a.insv"), calibration(), 0., 1, 6, True)
                self.assertEqual(compute.call_args.args[-2:], (None, 1080))
                self.assertEqual(compute.call_args.args[3:6], (0., 1, 6))

    def test_data_order_and_file_layout(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"maps"
            x = np.zeros((100, 200, 2), np.float32)
            a = np.ones((100, 200), np.float32)
            # Two pairs of 2x2 proxy squares, left rear and right front.
            pair = bytes([1, 1, 2, 2]*2)
            with patch.object(d, "_proxy", return_value=(Path("a.lrv"), 2)), \
                    patch.object(d, "raw_frames", return_value=[pair, pair]), \
                    patch.object(d, "inspect", return_value=MediaInfo(path, kind="dual2", width=8, height=8)), \
                    patch.object(d, "Stitcher") as factory:
                factory.return_value.frame.side_effect = [(x, x, a), (x, x, 1-a)]
                d.write_maps(path, Path("a.insv"), calibration(), 0., 0, 2, True)
                self.assertEqual(factory.call_args.args[1:], (2, .375))
                frames = factory.return_value.frame.call_args.args[0]
                np.testing.assert_array_equal(frames[0], 1)
                np.testing.assert_array_equal(frames[1], 2)
                self.assertEqual(path.read_bytes(), d.pack(x, x, a).tobytes() + d.pack(x, x, 1-a).tobytes())

    def test_small_copy_lies_where_the_full_picture_does(self):
        # The camera's small copy lines up the first pixels, a reduction of our own the outer edges.
        self.assertAlmostEqual(d.corner_shift(832, 2880), .3556, 4)
        c, full, size = calibration(), 1024, 256
        y, x = np.indices((full, full), dtype=np.float32)
        def scene(x, y):
            return (128 + 60*np.sin(x/41) + 60*np.cos(y/37)).astype(np.float32)
        step = full/size
        own = scene(x[:size, :size]*step + (step-1)/2, y[:size, :size]*step + (step-1)/2)
        camera = scene(x[:size, :size]*step, y[:size, :size]*step)
        uv = d.Stitcher(c, size).belts[0]
        inside = ((uv > .02) & (uv < .98)).all(-1)
        def belt(picture, shift):
            return cv2.remap(picture, *d.Stitcher(c, size, shift).remaps[0], cv2.INTER_LINEAR)[inside]
        want = belt(own, 0.)
        self.assertLess(np.abs(belt(camera, d.corner_shift(size, full)) - want).mean(), .5)
        self.assertGreater(np.abs(belt(camera, 0.) - want).mean(), 2)
        moved = d.small_copy(c, size, full)
        self.assertAlmostEqual((moved.rear.cx_off - c.rear.cx_off)/(c.rear.ref_h*c.crop_ratio)*size, .375, 5)

    def test_profiles(self):
        from dataclasses import replace
        c = calibration()
        self.assertEqual(len(d._PROFILES), 6)
        for camera, guard in d._PROFILES:
            profile = replace(c, camera=camera, lens_guard=guard)
            s = d.Stitcher(profile, 832)
            for mask in s.masks:
                self.assertEqual(mask.shape, (800, 800))
                self.assertEqual(mask[0, 0], 0.)
                self.assertEqual(mask[400, 400], 1.)
        with self.assertRaises(LookError):
            d.Stitcher(replace(c, lens_guard="legacy"), 832)

    def test_graph(self):
        for bits in (8, 10):
            with tempfile.TemporaryDirectory() as folder, patch.object(stitch, "_color_range", return_value="pc"), \
                    patch.object(stitch, "_ten_bit", return_value=False), patch.object(stitch, "solve_clip_seam_flow") as solve:
                td = Path(folder)
                info = MediaInfo(td / "a.insv", kind="dual2", fps=30000/1001)
                inputs = []
                graph, _ = stitch.flow_filter_graph(td, info.path, info, calibration(), w=640, h=360,
                                                     n_frames=2, pts=(0., .033), lens_fix=LensFix(bits=bits),
                                                     steady_blend=True, dis_path=td/"maps", extra_inputs=inputs)
                solve.assert_not_called()
                self.assertIn("30000/1001", inputs)
                self.assertIn(f"kernel=stitch_flow_plain:inputs={3 + (bits == 10)}", graph)
                self.assertNotIn("kernel=mb_", graph)
                self.assertIn("dis_shift", (td/"stitch_flow.cl").read_text())
