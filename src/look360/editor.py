"""Web editor for edit plans: scrub the clip, drag the picture to aim the virtual camera, edit the
keyframes of every shot, save the plan and render it -- all from a browser tab.

``look360 edit plans/CLIP.json`` (or ``look360 edit CLIP.insv`` to start a new plan) serves a
single page on localhost.  The preview is drawn in the browser from an equirect proxy of the clip
with the same maths as the renderer: the plan's keyframes (smoothstep or spline easing), the
per-frame gyro rotation that keeps world coordinates level, the ``curve`` projection, and the look
(colour filter and hand controls, the finishing kernel's maths in a fragment shader).  Whenever the
video stands still, the frame is stitched from the camera file at full resolution with the shot's
fog removal and seam setting; sharpening, rolling-shutter correction, clean-up and fades only
exist in a render.  Rendering runs ``look360 render`` on the plan as edited.

The server binds to 127.0.0.1 only, checks the Host header and requires a custom request header on
everything that writes or starts a job, so another site open in the same browser cannot drive it.
"""
from __future__ import annotations

import array
import hashlib
import http.server
import json
import math
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

from . import disflow
from .calib import (load_seam_flow, parse_insv_calibration, save_seam_flow, seam_flow_slice, seam_row,
                    solve_clip_seam_flow, steady_seam_flow)
from . import detect
from .enhance import enhance_plan
from .lensguard import guard_mode
from .fog import FOG_STRENGTH, estimate_fog_tables
from .gyro import build_flowstate_rotations, video_frame_index
from .mctf import (GRADE_KEYS, GRADE_LIMITS, LOOK_TITLES, LOOKS, Finish, grade_value, grade_values, look_name,
                   look_values)
from .media import inspect, paired_proxy
from .shots import (SPEED_MAX, SPEED_MIN, TRANSITIONS, Shot, _nearest_frame, _to_world_keyframes, clean_cuts, join_clips,
                    load_plan, resolve_parallax, sphere_strip,
                    speed_value, sphere_size, sphere_still, transition_name)
from .stitch import _color_range, stitch_one
from .util import VAAPI_DEV, LookError, has_vaapi, hwaccel_input_args, parse_aspect, resolve_aspect_size, run

SHARP_SIZE = (3840, 1920)         # sharp playback: the largest sphere a browser plays (H.264 stops at 4096 px)
STRIP_W = 3840                    # the key frames the page's detector follows people on (Editor.strip)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.json$")
_SHOT_LINE = re.compile(r"^\[(\d+)/(\d+)\]\s")     # "[2/5] name ..." of look360 render
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)%")
# "  part 2/3: 12.00-15.50 s  [150+105/400 frames]": a piece of a shot with cuts, the frames done before it, its own, all
_PART_LINE = re.compile(r"^\s*part (\d+)/(\d+):.*\[(\d+)\+(\d+)/(\d+) frames\]")
_DONE_SECONDS = re.compile(r"\((\d+(?:\.\d+)?)s\)\s*$")
_CLIP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.(mp4|jpg|png)$")       # what a render leaves in the output folder
# The page's object detector: MediaPipe's vision runtime (npm @mediapipe/tasks-vision 0.10.18) and Google's
# EfficientDet-Lite2 model, both Apache-2.0.  Nothing of it ships with look360 or is a Python package: the
# editor fetches the files the first time "Suggest" is pressed, keeps them in ~/.cache/look360/models and
# serves them to its own page.  Every file is checked against its SHA-256 before it is served (the runtime's
# are those of the npm package), so what runs in the page is what was tested, whatever a CDN hands out.
_MP_CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18"
_JS, _WASM = "text/javascript; charset=utf-8", "application/wasm"
_MODEL_ASSETS: dict[str, tuple[str, str, str]] = {           # name: (source, content type, SHA-256)
    "vision_bundle.mjs": (f"{_MP_CDN}/vision_bundle.mjs", _JS,
                          "92ba6016fd0fc8bbce237086dec6212f72a03b06d0a5ecfdc71ddc724ccdbabb"),
    "vision_wasm_internal.js": (f"{_MP_CDN}/wasm/vision_wasm_internal.js", _JS,
                                "2b120e1c7272905719f7893e5f09e033ead468b46b510e6b490d93e3d94ec69c"),
    "vision_wasm_internal.wasm": (f"{_MP_CDN}/wasm/vision_wasm_internal.wasm", _WASM,
                                  "35d67ac01df034a04a38cb0533d6438595bcc65c485aed61dd47c86c6c3839cd"),
    "vision_wasm_nosimd_internal.js": (f"{_MP_CDN}/wasm/vision_wasm_nosimd_internal.js", _JS,
                                       "d206ba4e27c42a5863b4001c6d9366345f4507979cd6efd087a149ef7781ccd3"),
    "vision_wasm_nosimd_internal.wasm": (f"{_MP_CDN}/wasm/vision_wasm_nosimd_internal.wasm", _WASM,
                                         "17c2bff095305fcae98faa0817cbf72f13df9baf76f2067992a8624ef54d18cb"),
    "efficientdet_lite2_fp16.tflite": (
        "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite2/float16/1/efficientdet_lite2.tflite",
        "application/octet-stream", "5d4ebec1029bc9907aeadb9e7b4ac9cb1da6a19d01ad375210a9ae18ba173302"),
}
_SHOWINFO_PTS = re.compile(r"Parsed_showinfo_\d+ @ [^\]]*\] n: *\d+ pts: *-?\d+ pts_time:(-?[\d.]+)")
# plan keys the editor owns in a shot; everything else (fade, defog, ...) is carried over, and so are
# "look" / "grade" unless the look of that shot was changed in the editor
_SHOT_KEYS = ("name", "start", "end", "yaw", "pitch", "fov", "keyframes", "ease", "transitions", "curve", "coord_frame",
              "speed", "speeds", "cuts")


def shot_fx(plan: dict, raw: dict | None) -> dict:
    """The corrections and finish in force for a shot (plan-level keys, then the shot's own), in
    the form the page edits: fog removal strength (0 = off), rolling-shutter readout (-1 = the
    camera file's own, 0 = off), seam steadiness (seconds, or "static"), clean-up radius ("auto": two
    passes as strong as the shot's noise asks for) and strength, the lens corrections, fades in seconds."""
    f = Finish.from_plan(plan, raw)
    stitch = resolve_parallax(f.parallax, plan.get("insv"), f.lens_guard, bool(plan.get("dive_case")))
    return {"lens_guard": f.lens_guard, "defog": round(f.defog, 4), "rolling_shutter": f.rolling_shutter,
            "seam_steady": "static" if math.isinf(f.seam_steady) else f.seam_steady,
            "denoise": "auto" if f.guided else int(f.denoise), "denoise_strength": f.strength,
            "color_match": f.color_match, "parallax": stitch, "seam_blend": f.seam_blend, "deflicker": f.deflicker,
            "defringe": round(f.defringe, 3), "fade_in": f.fade_in, "fade_out": f.fade_out}


def _apply_fx(raw: dict, fx: dict, had: dict) -> None:
    """Write into the shot ``raw`` what the page changed in ``fx`` relative to ``had``."""
    def num(key: str, lo: float, hi: float) -> float:
        try:
            v = float(fx.get(key, had[key]))
        except (TypeError, ValueError):
            raise LookError(f"'{key}': not a number: {fx.get(key)!r}") from None
        if v != v:
            raise LookError(f"'{key}': not a number")
        return min(hi, max(lo, v))

    fog = num("defog", 0.0, 4.0)
    if abs(fog - had["defog"]) > 1e-6:
        raw["defog"] = False if fog == 0.0 else (True if abs(fog - FOG_STRENGTH) < 1e-6 else round(fog, 3))
    rs = num("rolling_shutter", -1.0, 40.0)
    if abs(rs - had["rolling_shutter"]) > 1e-6:
        raw["rolling_shutter"] = False if rs == 0.0 else (True if rs < 0.0 else round(rs, 3))
    seam = fx.get("seam_steady", had["seam_steady"])
    seam = "static" if str(seam).lower() in ("static", "frozen", "inf") else num("seam_steady", 0.0, 600.0)
    if seam != had["seam_steady"]:
        raw["seam_steady"] = seam if seam == "static" else round(seam, 3)
    dn = "auto" if fx.get("denoise", had["denoise"]) == "auto" else int(round(num("denoise", 0, 4)))
    if dn != had["denoise"]:
        raw["denoise"] = dn
    st = num("denoise_strength", 0.1, 4.0)
    if abs(st - had["denoise_strength"]) > 1e-6:
        raw["denoise_strength"] = round(st, 3)
    if fx.get("parallax", had["parallax"]) != had["parallax"]:
        if fx["parallax"] not in (True, False, "dis"):
            raise LookError("invalid parallax mode")
        raw["parallax"] = fx["parallax"]
    for key in ("color_match", "deflicker"):
        if bool(fx.get(key, had[key])) != had[key]:
            raw[key] = not had[key]
    if "lens_guard" in fx and fx["lens_guard"] != had["lens_guard"]:
        raw["lens_guard"] = guard_mode(fx["lens_guard"])
    if bool(fx.get("seam_blend", had["seam_blend"])) != had["seam_blend"]:
        raw["seam_blend"] = "frame" if had["seam_blend"] else "steady"
    vio = num("defringe", 0.0, 1.0)
    if abs(vio - had["defringe"]) > 1e-6:
        raw["defringe"] = False if vio == 0.0 else (True if vio == 1.0 else round(vio, 3))
    fi, fo = num("fade_in", 0.0, 30.0), num("fade_out", 0.0, 30.0)
    if abs(fi - had["fade_in"]) > 1e-6 or abs(fo - had["fade_out"]) > 1e-6:
        raw["fade"] = [round(fi, 2), round(fo, 2)]


# Solving a clip's seam and stitching its first full-resolution frames is GPU work of minutes: with a folder
# open, the clips somebody clicks through take their turn at it instead of all starting at once.
_HEAVY = threading.Lock()


def clean_objects(value) -> list[dict]:
    """Objects of a plan (things to aim at and follow): ``[{"name", "points": [[t, yaw, pitch], ...]}]``
    in world coordinates, as far as they are well-formed."""
    out: list[dict] = []
    for o in value if isinstance(value, list) else []:
        if not isinstance(o, dict):
            continue
        pts = []
        for q in o.get("points") or []:
            try:
                t, y, pt = float(q[0]), float(q[1]), float(q[2])
            except (TypeError, ValueError, IndexError):
                continue
            if all(math.isfinite(v) for v in (t, y, pt)):
                pts.append([round(t, 3), round(y, 2), round(max(-90.0, min(90.0, pt)), 2)])
        if pts:
            item = {"name": str(o.get("name") or "Object")[:80], "points": sorted(pts)[:4000]}
            if o.get("note"):
                item["note"] = str(o["note"])[:300]
            out.append(item)
    return out[:200]


def starter_plan(insv: Path) -> dict:
    """A one-shot plan covering the whole clip, to start editing from."""
    info = inspect(insv)
    return {
        "insv": str(insv), "lens_guard": "auto", "coord_frame": "world", "ease": "spline", "curve": 1.0,
        "shots": [{"name": f"{insv.stem}_shot_1", "start": 0.0, "end": round(max(1.0, info.duration - 0.1), 2),
                   "keyframes": [[0.0, 0.0, -10.0, 130.0], [round(max(1.0, info.duration - 0.1), 2), 0.0, -10.0, 130.0]]}],
    }


def editor_proxy(plan: dict, insv: Path, *, show_progress: bool = True) -> Path:
    """The equirect picture the browser previews from: the plan's own proxy if it has one, else a
    proxy stitched from the camera's low-resolution ``.lrv`` (or, failing that, the ``.insv``)."""
    src = plan.get("source")
    if src and Path(src).is_file() and Path(src).suffix.lower() == ".mp4":
        try:
            if inspect(Path(src)).kind == "equirect":
                return Path(src)
        except Exception:
            pass
    out = insv.parent / "processed" / "proxies" / f"{insv.stem}.mp4"
    alt = Path.cwd() / "processed" / "proxies" / f"{insv.stem}.mp4"
    for cand in (alt, out):
        if cand.is_file():
            return cand
    out = alt if alt.parent.is_dir() else out
    out.parent.mkdir(parents=True, exist_ok=True)
    lrv = paired_proxy(insv)
    stitch_src = lrv if lrv is not None else insv
    size = None
    if lrv is not None:
        h = inspect(lrv).height
        size = (h * 2, h)
    if show_progress:
        print(f"stitching a preview proxy from {stitch_src.name} -> {out}")
    dive = bool(plan.get("dive_case"))
    stitch_one(stitch_src, out, quality="proxy", size=size, quiet=not show_progress,
               dive_case="on" if dive else "off",
               water_segments=[tuple(s) for s in plan.get("water", [])] if dive else None)
    return out


class Editor:
    """State behind one editing session."""

    def __init__(self, plan_path: Path, plan: dict, insv: Path, proxy: Path, out_dir: Path):
        self.plan_path = plan_path
        self.plan = plan
        self.insv = insv
        self.proxy = proxy
        self.out_dir = out_dir
        self.lock = threading.Lock()
        self.job: dict | None = None
        self.sharp = proxy.parent / "sharp" / f"{insv.stem}.mp4"            # 3840x1920 H.264: sharp playback
        self.full = proxy.parent / "sharp" / f"{insv.stem}.full.mp4"        # a full-resolution sphere, if one was made
        self.seam_path = proxy.parent / "sharp" / f"{insv.stem}.seam.json"  # the clip's seam, solved once
        self.seam_flow = None
        self.seam_state = {"state": "idle", "started": 0.0, "error": ""}
        self.copies: dict[tuple[str, str], dict] = {}      # spheres to play from that are being made: (kind, guard)
        self.track: disflow.Track | None = None            # DIS maps of the shot being looked at
        self.track_lock = threading.Lock()
        self.still_lock = threading.Lock()
        self.fog_lock = threading.Lock()
        self.fog_state = {"state": "idle", "done": 0, "total": 0}      # a lens-fog measurement that is running, for the page
        self.still_dir = tempfile.TemporaryDirectory(prefix="look360_stills_")
        self.stills: list[tuple[tuple, Path]] = []
        self._steady: dict[tuple, object] = {}
        # kernel files keep their place: the GPU driver caches compiled kernels by text, path included
        self.kernel_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "look360" / "kernels"
        self.model_dir = self.kernel_dir.parent / "models"
        self.model_lock = threading.Lock()
        self._model_ok: dict[str, Path] = {}     # detector files whose checksum was verified in this session
        self._finder: detect.Finder | None = None
        self.finder_lock = threading.Lock()
        self.calib = None if plan.get("dive_case") else parse_insv_calibration(insv)
        self.can_still = self.calib is not None
        self._backed_up = False
        self.library = False                     # opened from a folder (look360 edit DIR): the page offers the way back
        self.draft: dict | None = None           # the page's state when it last left: unsaved shots, playhead ...
        info = inspect(insv)
        self.info = info
        self.fps = float(info.fps or 30.0)
        self.pts, self.key_pts = video_frame_index(insv)
        self.duration = float(info.duration or (self.pts[-1] if self.pts else 0.0))
        self._can_strip: bool | None = None
        rot = build_flowstate_rotations(insv, horizon_lock=True)
        self.has_gyro = rot is not None
        if rot is None:
            rot = (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),) * max(1, len(self.pts))
        self.rotations = rot
        self.rot_bytes = array.array("f", (v for m in rot for row in m for v in row)).tobytes()
        try:
            self.full_size = sphere_size(insv)
        except Exception:                                               # noqa: BLE001
            self.full_size, self.can_still = (0, 0), False

    # ---- plan <-> browser
    def client_shots(self) -> list[dict]:
        cf = str(self.plan.get("coord_frame", "camera")).lower()
        ease = str(self.plan.get("ease", "smoothstep")).lower()
        curve = float(self.plan.get("curve", 0.0) or 0.0)
        out = []
        for i, raw in enumerate(self.plan.get("shots", [])):
            sh = Shot.from_dict(raw, default_coord_frame=cf, default_ease=ease, default_curve=curve,
                                default_speed=speed_value(self.plan.get("speed", 1.0) or 1.0))
            kfs = _to_world_keyframes(sh, self.pts, self.rotations)
            look, grade = grade_values(self.plan, raw)
            out.append({"src": i, "name": sh.name or f"shot_{i + 1}", "start": sh.start, "end": sh.end,
                        # stretches of the clip that are left out of the shot
                        "cuts": [[round(a, 3), round(b, 3)] for a, b in sh.cuts or []],
                        "ease": sh.ease, "curve": sh.curve, "look": look, "grade": grade, "fx": shot_fx(self.plan, raw),
                        # of every keyframe: time, yaw, pitch, field of view, projection (0 flat ... 1 wide),
                        # how the camera gets from it to the next keyframe, and how fast that stretch plays
                        "keyframes": [[round(t, 3), round(y, 3), round(p, 3), round(f, 3), round(c, 3), tr, sp]
                                      for (t, y, p, f), c, tr, sp in zip(kfs, sh.curves or [sh.curve] * len(kfs),
                                                                         sh.transitions or [sh.ease] * len(kfs),
                                                                         sh.speeds or [sh.speed] * len(kfs))]})
        return out

    def state(self) -> dict:
        w, h = resolve_aspect_size(self.plan.get("aspect"), None, None)
        return {
            "plan_path": str(self.plan_path), "plan_name": self.plan_path.name, "insv": self.insv.name,
            "fps": self.fps, "n_frames": len(self.pts), "duration": self.duration, "aspect": w / h,
            "aspect_name": str(self.plan.get("aspect") or "16:9"),
            "out_w": w, "out_h": h, "out_dir": str(self.out_dir), "has_gyro": self.has_gyro,
            "shots": self.client_shots(),
            "objects": clean_objects(self.plan.get("objects")),
            "looks": {name: {"title": LOOK_TITLES.get(name, name), "values": look_values(name)} for name in LOOKS},
            "transitions": list(TRANSITIONS),
            "speed_limits": [SPEED_MIN, SPEED_MAX],
            "sharp": self.sharp_status(),
            "still": {"available": self.can_still, "w": self.full_size[0], "h": self.full_size[1],
                      "seam": self.seam_state["state"]},
            "finder": {"available": not detect.why_not(self.model_dir), "why": detect.why_not(self.model_dir),
                       "ready": detect._exported(self.model_dir) is not None,      # nothing left to fetch
                       "downloaded": detect.downloaded(self.model_dir),            # at most an export left to make
                       "title": detect.FINDER_TITLE, "size": detect.FINDER_SIZE},
            "strip": {"available": self.can_strip(), "w": min(STRIP_W, self.full_size[0] or STRIP_W),
                      "keys": [round(t, 4) for t in self.key_pts] if self.can_strip() else []},
            "fog_strength": FOG_STRENGTH, "fx_default": shot_fx(self.plan, None),
            "grade_limits": GRADE_LIMITS, "bits": Finish.from_plan(self.plan).bits,
            "dive": bool(self.plan.get("dive_case")),
            "dis": bool(self.can_still and not self.plan.get("dive_case") and disflow.usable(self.insv)),
            "library": self.library, "draft": self.draft if self.library else None,
        }

    def file_info(self) -> dict:
        """The Info tab: what the camera file says about itself, the clip, and the project's files for it."""
        from .media import paired_proxy
        from .metadata import info_sections
        secs = info_sections(self.insv)
        i = self.info
        rec = secs[0]["rows"]
        rec.insert(1, ["Length", f"{int(self.duration // 60)}:{self.duration % 60:04.1f}  ({len(self.pts)} frames, "
                                 f"{self.fps:.2f} a second)"])
        lens = f"two lenses of {i.width} x {i.height}" if i.kind == "dual2" else f"{i.width} x {i.height} ({i.kind})"
        rec.insert(2, ["Picture", lens + (f"; the whole sphere {self.full_size[0]} x {self.full_size[1]}" if self.full_size[0] else "")])
        rec.insert(3, ["Sound", "yes" if i.audio else "none"])
        rec.insert(4, ["Stabilised by", "the camera's gyro" if self.has_gyro else "nothing: the file has no gyro data"])
        if self.plan.get("dive_case"):
            rec.insert(5, ["Housing", "dive case" + (", with stretches under water" if self.plan.get("water") else "")])
        lrv = paired_proxy(self.insv)
        if lrv is not None and lrv.is_file():
            secs[1]["rows"].append(["The camera's small copy", f"{lrv.name}  ({lrv.stat().st_size / 1e6:.0f} MB)"])
        seam = {"ready": "solved once, kept", "running": "being solved (the first paused frames take longer)",
                "failed": "could not be solved: each paused frame solves its own", "idle": "not solved yet"}
        proj = [["Plan", str(self.plan_path) + ("" if self.plan_path.is_file() else "  (not saved yet)")],
                ["Shots", str(len(self.plan.get("shots", [])))],
                ["Preview video", f"{self.proxy}" + (f"  ({self.proxy.stat().st_size / 1e6:.0f} MB)" if self.proxy.is_file() else "")],
                ["Sharp playback copy", str(self.sharp) if self.sharp.is_file() else "none (preview menu: sharp playback as well)"]]
        if self.can_still:
            proj.append(["Seam for paused frames", seam.get(self.seam_state["state"], self.seam_state["state"])])
        proj.append(["Renders go to", str(self.out_dir)])
        secs.append({"title": "In this project", "rows": proj})
        return {"sections": secs}

    def merged_plan(self, shots: list[dict]) -> dict:
        """The plan with the browser's shots written into it (world coordinates, keyframes)."""
        plan = {k: v for k, v in self.plan.items() if k != "shots"}
        plan["coord_frame"] = "world"
        ease_d = str(plan.get("ease", "smoothstep")).lower()
        curve_d = float(plan.get("curve", 0.0) or 0.0)
        raws = self.plan.get("shots", [])
        new = []
        for c in shots:
            src = c.get("src")
            raw = dict(raws[src]) if isinstance(src, int) and 0 <= src < len(raws) else {}
            for k in _SHOT_KEYS:
                raw.pop(k, None)
            curve_c = min(1.0, max(0.0, float(c.get("curve", curve_d))))
            ease_c = str(c.get("ease", ease_d)).lower()
            kfs = sorted(([float(k[0]), float(k[1]), float(k[2]), float(k[3]), float(k[4]) if len(k) > 4 else curve_c,
                           transition_name(k[5] if len(k) > 5 and k[5] else ease_c),
                           speed_value(k[6] if len(k) > 6 and k[6] else 1.0)]
                          for k in c.get("keyframes", [])), key=lambda k: k[0])
            if not kfs:
                raise LookError(f"shot '{c.get('name')}' has no keyframes")
            start, end = float(c["start"]), float(c["end"])
            if not end > start:
                raise LookError(f"shot '{c.get('name')}': end must be after start")
            for k in kfs:
                if not (-89.5 <= k[2] <= 89.5 and 5.0 <= k[3] <= 330.0 and 0.0 <= k[4] <= 1.0):
                    raise LookError(f"shot '{c.get('name')}': keyframe out of range {k}")
            shot = {"name": str(c.get("name") or "shot"), "start": round(start, 3), "end": round(end, 3),
                    "keyframes": [[round(k[0], 3), round(k[1], 2), round(k[2], 2), round(k[3], 2)] for k in kfs]}
            # the camera's way between keyframes: one "ease" for the shot when every transition is the
            # same smooth kind, else a "transitions" list (one entry per keyframe: the way to the next)
            kinds = [k[5] for k in kfs]
            moves = kinds[:-1] or kinds
            if len(set(moves)) == 1 and moves[0] in ("smoothstep", "spline"):
                if moves[0] != ease_d:
                    shot["ease"] = moves[0]
            else:
                shot["transitions"] = kinds
            # how fast it plays: one "speed" for the shot, or "speeds" per keyframe (from it to the next)
            rates = [k[6] for k in kfs]
            rates[-1] = rates[-2] if len(rates) > 1 else rates[-1]
            if len(set(rates)) > 1:
                shot["speeds"] = rates
            elif abs(rates[0] - speed_value(plan.get("speed", 1.0) or 1.0)) > 1e-6:
                shot["speed"] = rates[0]
            # what is left out of the shot: stretches of the clip, in order and apart
            cuts = clean_cuts(c.get("cuts"), start, end, f"shot '{c.get('name')}'")
            if cuts:
                shot["cuts"] = [[round(a, 3), round(b, 3)] for a, b in cuts]
            # the projection: one "curve" for the shot when every keyframe has the same, else a fifth
            # number per keyframe (blended in between)
            curves = [k[4] for k in kfs]
            if max(curves) - min(curves) > 1e-6:
                shot["keyframes"] = [kf + [round(k[4], 3)] for kf, k in zip(shot["keyframes"], kfs)]
            elif abs(curves[0] - curve_d) > 1e-6:
                shot["curve"] = round(curves[0], 3)
            if isinstance(c.get("fx"), dict):
                # corrections and finish: only what was changed in the editor is written into the shot
                known_fx = isinstance(src, int) and 0 <= src < len(raws)
                _apply_fx(raw, c["fx"], shot_fx(self.plan, raws[src] if known_fx else None))
            if isinstance(c.get("grade"), dict):
                # the look as set in the editor; written into the shot only when it differs from what
                # the plan gives this shot anyway (then in full: a "look" to start from + what was
                # changed by hand, so nothing set at plan level shows through)
                name = look_name(c["look"]) if c.get("look") else ""
                vals = look_values()
                vals.update({k: grade_value(k, c["grade"][k]) for k in GRADE_KEYS if c["grade"].get(k) is not None})
                known = isinstance(src, int) and 0 <= src < len(raws)
                had_name, had = grade_values(self.plan, raws[src]) if known else ("?", {})
                if name != had_name or any(abs(vals[k] - had.get(k, 1e9)) > 1e-6 for k in GRADE_KEYS):
                    base = look_values(name or "original")
                    raw.pop("grade", None)
                    raw["look"] = name or "original"
                    diff = {k: round(vals[k], 4) for k in GRADE_KEYS if abs(vals[k] - base[k]) > 1e-6}
                    if diff:
                        raw["grade"] = diff
            shot.update(raw)
            new.append(shot)
        if not new:
            raise LookError("the plan needs at least one shot")
        plan["shots"] = new
        return plan

    def save(self, shots: list[dict], name: str | None = None, objects=None, aspect: str | None = None) -> Path:
        plan = self.merged_plan(shots)
        if aspect:                              # the shape of the picture, as chosen under "Output size"
            parse_aspect(aspect)                # raises on nonsense
            if "aspect" in plan or str(aspect).replace(" ", "") != "16:9":      # 16:9 is what a plan without the key means
                plan["aspect"] = str(aspect).replace(" ", "")
        if objects is not None:                 # a page that knows about objects sends its list
            plan.pop("objects", None)
            objs = clean_objects(objects)
            if objs:
                plan["objects"] = objs
        path = self.plan_path
        if name:
            if not _SAFE_NAME.match(name):
                raise LookError("plan name must be a plain file name ending in .json")
            path = self.plan_path.parent / name
        if path == self.plan_path and path.is_file() and not self._backed_up:
            backup = path.with_name(path.stem + ".before_edit.json")
            if not backup.exists():
                backup.write_text(path.read_text())
            self._backed_up = True
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(plan, indent=1))
        with self.lock:
            self.plan, self.plan_path = plan, path
        return path

    # ---- rendering
    def enhance(self, shots: list[dict], only: int) -> dict:
        """The picture controls auto enhance would set for one shot, as the page holds it now."""
        plan = self.merged_plan(shots)
        if not 0 <= only < len(plan["shots"]):
            raise LookError("no such shot")
        got = enhance_plan({**plan, "shots": [{k: v for k, v in plan["shots"][only].items() if k != "grade"}]})
        return got["shots"][0].get("grade") or {}

    def start_render(self, shots: list[dict], only: int | None, w: int, h: int, join: bool, bits: int = 8) -> None:
        with self.lock:
            if self.job and self.job.get("state") == "running":
                raise LookError("a render is already running")
        plan = self.merged_plan(shots)
        if only is not None:
            if not 0 <= only < len(plan["shots"]):
                raise LookError("no such shot")
            plan["shots"] = [plan["shots"][only]]
        w, h = max(160, int(w) // 2 * 2), max(90, int(h) // 2 * 2)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.out_dir / "_editor_plan.json"
        tmp.write_text(json.dumps(plan, indent=1))
        cmd = [sys.executable, "-m", "look360.cli", "render", str(tmp), "-o", str(self.out_dir),
               "--w", str(w), "--h", str(h), "--bits", "10" if bits == 10 else "8"]
        job = {"state": "running", "log": [], "progress": "", "outputs": [], "started": time.time(),
               "what": f"{len(plan['shots'])} shot(s) at {w}x{h}", "proc": None, "error": "",
               "n": len(plan["shots"]), "shot": 0, "phase": "render", "pct": 0.0, "stage": "starting", "checked": 0}
        with self.lock:
            self.job = job
        threading.Thread(target=self._run_job, args=(job, cmd, plan, join), daemon=True).start()

    @staticmethod
    def _job_line(job: dict, line: str) -> bool:
        """Follow ``look360 render`` through its output: which shot it is on, what it is doing and how
        far that has got.  Returns True for a progress line (kept apart from the log).

        The command renders every shot first (``[i/n] ...``, then stages and a percentage per shot)
        and checks every written clip afterwards (``verifying stability ...``, then ``wrote ...``).
        """
        m = _SHOT_LINE.match(line)
        if m:
            job.update(shot=int(m.group(1)), phase="render", pct=0.0, stage="preparing",
                       shot_t0=time.time(), shot_prep=None, part=None, part_base=0.0, part_share=1.0, prep_pct=None)
            return False
        m = _PART_LINE.match(line)
        if m:
            # a shot with cuts is rendered piece by piece: each piece's percentage is its share of the shot's frames
            done, own, total = int(m.group(3)), int(m.group(4)), max(1, int(m.group(5)))
            job.update(part=(int(m.group(1)), int(m.group(2))), part_base=done / total, part_share=own / total,
                       pct=0.0, stage="preparing", prep_pct=None)
            return False
        if "%" in line and "[" in line:
            name = line.split("[", 1)[0].strip(" .\u2026")
            pct = _PERCENT.search(line)
            if name.startswith("measuring"):
                # a measurement before the picture (the lens-fog map): its own percentage, shown in words; the bar
                # and the pace of the render do not count it
                job.update(stage=name, prep_pct=min(1.0, float(pct.group(1)) / 100.0) if pct else None,
                           progress=line.strip())
                return True
            if name.startswith("verifying") and job.get("phase") != "verify":
                job.update(phase="verify", checked=0)
            job["prep_pct"] = None
            job.update(pct=min(1.0, float(pct.group(1)) / 100.0) if pct else job.get("pct", 0.0), stage=name,
                       progress=line.strip())
            # How fast the bar moves is only known while a step reports a percentage; what a shot needs
            # before that (gyro, seam, fog map) is timed per shot.  The time left is the rest of the
            # bar at the measured pace plus that wait for every shot still to come.  (Elapsed time
            # over the whole bar said 6:34 for a render with one minute to go; the measured pace
            # alone said 0:07 for the same.)
            now, done = time.time(), Editor._job_progress(job)[0]
            if job.get("phase") == "render" and job.get("shot_prep") is None and job.get("shot_t0"):
                job["shot_prep"] = now - job["shot_t0"]
                job["preps"] = job.get("preps", []) + [job["shot_prep"]]
            step = (job.get("phase"), job.get("shot"), job.get("checked"), job.get("part"))
            last = job.get("last_step")
            if last and last[0] == step and done >= last[2]:
                job["timed_s"] = job.get("timed_s", 0.0) + (now - last[1])
                job["timed_part"] = job.get("timed_part", 0.0) + (done - last[2])
            job["last_step"] = (step, now, done)
            return True
        if line.lstrip().startswith("[stage]"):
            job.update(stage=line.split("]", 1)[1].strip(" ."), prep_pct=None)
        elif line.lstrip().startswith("[done]"):
            job["prep_pct"] = None
            # the gyro track and the frame index are worked out once per render, not once per shot
            took = _DONE_SECONDS.search(line)
            if took and line.split("]", 1)[1].strip().startswith(("solving 3D gyro", "indexing frames")):
                job["once_s"] = job.get("once_s", 0.0) + float(took.group(1))
        elif line.startswith("wrote ") and job.get("phase") == "verify":
            job.update(checked=job.get("checked", 0) + 1, pct=0.0)
        return False

    @staticmethod
    def _job_progress(job: dict) -> tuple[float, str]:
        """How far a running render is (0 .. 1) and one line saying what it is doing.  Rendering the
        shots counts for three quarters, checking the written clips for the last quarter: a rough
        split, good enough for a bar."""
        n = max(1, int(job.get("n", 1)))
        stage, pct = str(job.get("stage") or ""), float(job.get("pct", 0.0))
        if job.get("phase") == "join":
            return 0.99, "joining the shots into one film"
        if job.get("phase") == "verify":
            k = min(n, job.get("checked", 0) + 1)
            return 0.75 + 0.25 * min(1.0, (job.get("checked", 0) + pct) / n), f"checking clip {k} of {n}: {100 * pct:.0f}%"
        i = min(n, max(1, int(job.get("shot", 0) or 1)))
        # a shot with cuts: the piece that is being rendered, and how much of the shot lies before it
        part, base, share = job.get("part"), float(job.get("part_base") or 0.0), float(job.get("part_share") or 1.0)
        where = f"shot {i} of {n}" + (f", part {part[0]} of {part[1]}" if part else "")
        if stage.startswith("stitching"):
            pct = base + share * pct
            what = f"rendering: {100 * pct:.0f}%"
        elif stage.startswith("joining"):
            what, pct = stage, 1.0
        else:
            what, pct = (re.sub(r"\s*\([^)]*\)?\s*$", "", stage) or "starting"), base      # (a long name is cut short in a bar's label)
            if job.get("prep_pct") is not None:             # e.g. "measuring lens fog: 40%"
                what += f": {100 * job['prep_pct']:.0f}%"
        return 0.75 * (i - 1 + pct) / n, f"{where} - {what}"

    @staticmethod
    def _pump(job: dict, cmd: list[str]) -> int | None:
        """Run ``cmd``, keeping its last lines and its progress line in ``job``; returns the exit code."""
        # (a progress line for every 2% of a step: without a terminal the command writes one per quarter)
        env = dict(os.environ, PYTHONUNBUFFERED="1", LOOK360_PROGRESS_STEPS="50")
        try:
            # its own process group: cancelling has to stop the ffmpeg it starts as well
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                    start_new_session=True)
        except OSError as exc:
            job.update(state="failed", error=str(exc))
            return None
        job["proc"] = proc
        buf = b""
        while True:
            chunk = proc.stdout.read1(4096) if proc.stdout else b""
            if not chunk:
                break
            buf += chunk
            *lines, buf = re.split(rb"[\r\n]", buf)
            for raw in lines:
                line = raw.decode(errors="replace").rstrip()
                if not line:
                    continue
                if not Editor._job_line(job, line):
                    job["log"] = (job.get("log", []) + [line])[-200:]
        return proc.wait()

    def _run_job(self, job: dict, cmd: list[str], plan: dict, join: bool) -> None:
        code = self._pump(job, cmd)
        if code is None or job.get("state") == "cancelled":
            # the clip that was being written is incomplete; clips finished before it stay
            i = int(job.get("shot", 0) or 0)
            if job.get("phase") == "render" and 1 <= i <= len(plan["shots"]):
                part = self.out_dir / f"{i:02d}_{Shot.from_dict(plan['shots'][i - 1]).safe_name}.mp4"
                if part.is_file() and part.stat().st_mtime >= job["started"] - 1:
                    part.unlink(missing_ok=True)
                shutil.rmtree(part.with_name(part.stem + ".parts"), ignore_errors=True)     # the pieces of a shot with cuts
            return
        if code != 0:
            job.update(state="failed", error=f"look360 render exited with code {code}", ended=time.time())
            return
        outs = []
        for i, sh in enumerate(plan["shots"], 1):
            safe = Shot.from_dict(sh).safe_name
            p = self.out_dir / f"{i:02d}_{safe}.mp4"
            if p.is_file() and p.stat().st_mtime >= job["started"] - 1:
                outs.append(p)
        if join and len(outs) >= 2:
            film = self.out_dir / f"{self.plan_path.stem}_film.mp4"
            try:
                fades = [(f.fade_in, f.fade_out) for f in (Finish.from_plan(plan, sh) for sh in plan["shots"])]
                job.update(progress="joining the shots", phase="join")
                join_clips(outs, film, fades)
                outs.append(film)
            except Exception as exc:                                    # noqa: BLE001
                job["log"] = (job["log"] + [f"join failed: {exc}"])[-200:]
        job.update(state="done", outputs=[p.name for p in outs], progress="", ended=time.time())

    def start_frame(self, shots: list[dict], only: int, t: float, w: int, h: int) -> None:
        """A picture of the frame at ``t`` of one shot (``look360 frame``), as a job like a render:
        the same bar, the same Cancel, the picture among the outputs."""
        with self.lock:
            if self.job and self.job.get("state") == "running":
                raise LookError("a render is already running")
        plan = self.merged_plan(shots)
        if not isinstance(only, int) or not 0 <= only < len(plan["shots"]):
            raise LookError("no such shot")
        w, h = max(160, int(w) // 2 * 2), max(90, int(h) // 2 * 2)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.out_dir / "_editor_plan.json"
        tmp.write_text(json.dumps(plan, indent=1))
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", self.plan_path.stem).strip("._-") or "frame"
        out = self.out_dir / f"{stem}_{float(t):07.2f}s_{w}x{h}.jpg"
        cmd = [sys.executable, "-m", "look360.cli", "frame", str(tmp), "--shot", str(only + 1),
               "--t", f"{float(t):.4f}", "-o", str(out), "--w", str(w), "--h", str(h)]
        job = {"state": "running", "log": [], "progress": "", "outputs": [], "started": time.time(),
               "what": f"a picture of the frame at {float(t):.2f} s, {w}x{h}", "proc": None, "error": "",
               "n": 1, "shot": 0, "phase": "render", "pct": 0.0, "stage": "starting", "checked": 0}
        with self.lock:
            self.job = job
        threading.Thread(target=self._run_frame, args=(job, cmd, out), daemon=True).start()

    def _run_frame(self, job: dict, cmd: list[str], out: Path) -> None:
        code = self._pump(job, cmd)
        if code is None or job.get("state") == "cancelled":
            return
        if code != 0 or not out.is_file():
            why = next((ln for ln in reversed(job.get("log", [])) if ln.startswith("error")),
                       f"look360 frame exited with code {code}")
            job.update(state="failed", error=why, ended=time.time())
            return
        job.update(state="done", outputs=[out.name], progress="", ended=time.time())

    def cancel(self) -> None:
        with self.lock:
            job = self.job
        if job and job.get("state") == "running" and job.get("proc") is not None:
            job.update(state="cancelled", ended=time.time())
            try:
                os.killpg(job["proc"].pid, signal.SIGTERM)       # the render and the ffmpeg under it
            except OSError:
                job["proc"].terminate()

    # ---- paused frames at full resolution
    def prepare_stills(self) -> None:
        """In the background, once: what makes a paused frame quick and true to the shot -- the fog
        maps of the shots that remove fog, and the seam of the whole clip (kept next to the proxies,
        a few minutes per clip; until it is there each frame solves its own neighbourhood)."""
        if self.can_still:
            threading.Thread(target=self._prepare_stills, daemon=True).start()

    def _prepare_stills(self) -> None:
        try:
            self.seam_flow = load_seam_flow(self.seam_path, self.insv)        # solved in an earlier session?
            if self.seam_flow is not None:
                self.seam_state["state"] = "ready"
        except Exception:                                               # noqa: BLE001
            pass
        shots = []
        for raw in self.plan.get("shots", []):
            try:
                fx = shot_fx(self.plan, raw)
                start, end = float(raw.get("start")), float(raw.get("end"))
                span = raw.get("defog_span") or (start, end)
                if fx["parallax"] == "dis":                             # shown first: it does not wait for the seam
                    self.start_copy("play", fx["lens_guard"])
                if fx["defog"] > 0.0:
                    self._fog(fx["defog"], float(span[0]), float(span[1]))
                shots.append((fx, start, end, (float(span[0]), float(span[1])) if fx["defog"] > 0.0 else (start, end)))
            except Exception:                                           # noqa: BLE001  (a frame will try again)
                pass
        with _HEAVY:
            if self.seam_flow is None:
                try:
                    self.seam_state.update(state="running", started=time.time())
                    flow = solve_clip_seam_flow(self.info, self.calib, swap=False, color_match=True)
                    save_seam_flow(flow, self.seam_path, self.insv)
                    self.seam_flow = flow
                    self.seam_state["state"] = "ready"
                except Exception as exc:                                # noqa: BLE001
                    self.seam_state.update(state="failed", error=str(exc))
            # one frame per shot now, so that the kernels (the stitch, each shot's fog map) are compiled
            # and cached by the time somebody pauses
            for fx, start, end, span in shots or [({"defog": 0.0, "seam_steady": 0.0, "parallax": True}, 0.0, 0.0, None)]:
                try:
                    dis = fx["parallax"] == "dis"
                    self.still(start if dis else 0.5 * (start + end), None, defog=fx["defog"], span=span,
                               seam=fx["seam_steady"], dis=fx["lens_guard"] if dis else "", first=start)
                except Exception:                                       # noqa: BLE001
                    pass

    def _fog(self, strength: float, t0: float, t1: float):
        """Lens-fog tables of a time span (measured once per span and strength), or None if clean."""
        def tell(done, total):                      # only called while a span is really measured (half a minute and more)
            self.fog_state = {"state": "measuring", "done": int(done), "total": int(total)}

        with self.fog_lock:
            try:
                tables = estimate_fog_tables(self.insv, 2, t0, t1, duration=self.duration, strength=strength,
                                             progress=tell)
            finally:
                self.fog_state = {"state": "idle", "done": 0, "total": 0}
        return tables if any(t is not None for t in tables) else None

    def _seam_row(self, f: int, span: tuple[float, float] | None, seam) -> tuple[list[float], list[float]]:
        """Seam parameters of frame ``f``; held steady over the shot ``span`` as a render would."""
        flow = self.seam_flow
        if flow is None:
            # the clip's seam is still being solved: solve this frame's own neighbourhood
            f0 = max(0, f - 6)
            near = solve_clip_seam_flow(self.info, self.calib, swap=False, color_match=True,
                                        window=(max(0.0, self.pts[f0] - 0.0005), 19.0 / self.fps))
            return seam_row(near, (f - f0) / near.key_step_frames)
        kpos = f / flow.key_step_frames
        steady = math.inf if str(seam).lower() in ("static", "frozen", "inf") else float(seam or 0.0)
        if steady > 0.0 and span:
            k0 = int(_nearest_frame(self.pts, span[0]) / flow.key_step_frames)
            k1 = int(math.ceil(_nearest_frame(self.pts, span[1]) / flow.key_step_frames)) + 1
            if k0 <= kpos <= k1 - 1:
                key = (k0, k1, steady)
                if key not in self._steady:
                    if len(self._steady) > 16:
                        self._steady.clear()
                    self._steady[key] = steady_seam_flow(seam_flow_slice(flow, k0, k1), self.fps, steady)
                return seam_row(self._steady[key], kpos - k0)
        return seam_row(flow, kpos)

    def still(self, t: float, width: int | None = None, *, defog: float = 0.0,
              span: tuple[float, float] | None = None, seam=0.0, dis: str = "", first: float = 0.0,
              last: float | None = None) -> Path:
        """The sphere at the frame nearest ``t`` as a JPEG at the camera's full resolution, stitched
        from the camera file for that one frame (:func:`look360.shots.sphere_still` with the seam
        parameters fed in as data: about two seconds once the kernels are compiled).  ``defog`` and
        ``seam`` are the shot's corrections (fog removal strength, seam steadiness) over the shot's
        ``span``, so the frame shows them as a render would.  The JPEG holds the camera's BT.709
        YCbCr; the page undoes the BT.601 matrix a JPEG is read with.

        ``dis`` (a lens guard setting) stitches it with DIS, whose filters start at ``first``, where a render
        of the shot (or of its piece between two cuts) starts; ``last`` is where that ends."""
        if not self.can_still:
            raise LookError("full-resolution frames are not available for this clip")
        f = min(len(self.pts) - 1, max(0, _nearest_frame(self.pts, t)))
        w = self.full_size[0] if not width else max(1024, min(self.full_size[0], int(width) // 2 * 2))
        defog = max(0.0, min(4.0, float(defog or 0.0)))
        if span is None or not (span[0] <= self.pts[f] + 0.5 and self.pts[f] - 0.5 <= span[1]):
            span, defog, seam = None, 0.0, 0.0                          # outside the shot: as shot
        key = (f, w, round(defog, 3), span, str(seam), self.seam_flow is not None)
        track = None
        if dis:
            track = self._track(dis, min(f, _nearest_frame(self.pts, first)),
                                f if last is None else _nearest_frame(self.pts, last))
            key = (f, w, round(defog, 3), span, track.calib.lens_guard, track.first, track.exact(f))
        with self.still_lock:
            for k, path in self.stills:
                if k == key and path.is_file():
                    return path
            out = Path(self.still_dir.name) / f"{f}_{w}_{len(self.stills)}_{int(time.time() * 1000) % 100000}.jpg"
            fog = self._fog(defog, span[0], span[1]) if defog > 0.0 and span else None
            if track is not None:
                maps = out.with_suffix(".maps")
                try:
                    maps.write_bytes(track.map(f)[0])
                    sphere_still(self.insv, self.pts[f], out, width=w, matrix="bt709", gpu_jpeg=True, fog=fog,
                                 kernel_dir=self.kernel_dir, calib=track.calib, dis_map=maps)
                finally:
                    maps.unlink(missing_ok=True)
                return self._keep_still(key, out)
            try:
                sphere_still(self.insv, self.pts[f], out, width=w, matrix="bt709", gpu_jpeg=True,
                             seam_row=self._seam_row(f, span, seam), fog=fog, kernel_dir=self.kernel_dir)
            except LookError:
                if not self.full.is_file():
                    raise
                self._cut_full(f, w, out)                               # an older prepared sphere, as a fallback
            return self._keep_still(key, out)

    def _keep_still(self, key: tuple, out: Path) -> Path:
        self.stills.append((key, out))
        while len(self.stills) > 12:
            _, old = self.stills.pop(0)
            old.unlink(missing_ok=True)
        return out

    # ---- DIS in the preview
    def _dis_calib(self, guard: str):
        """The calibration DIS uses for a lens guard setting; raises where it cannot be used."""
        calib = None if self.plan.get("dive_case") else disflow.calibration(self.insv, guard_mode(guard))
        if not self.can_still or not disflow.supported(calib):
            raise LookError("DIS needs an X4 or X4 Air clip in air and a lens guard it knows")
        return calib

    def _track(self, guard: str, first: int, last: int) -> disflow.Track:
        """The DIS maps of the stretch that starts at frame ``first``; in the background its states are worked
        out up to ``last``, so that every paused frame of a long shot soon is the render's."""
        calib = self._dis_calib(guard)
        with self.track_lock:
            t = self.track
            if t is None or t.first != first or t.calib != calib:
                if t is not None:
                    t.stop = True
                t = disflow.Track(self.insv, calib, first, Path(self.still_dir.name) / f"dis_{time.time_ns()}")
                self.track, t.last = t, -1
            if last > t.last:
                t.last = last
                threading.Thread(target=t.fill, args=(last,), daemon=True).start()
        return t

    def can_strip(self) -> bool:
        """Can the camera file's key frames be stitched in one pass (:meth:`strip`)?"""
        if self._can_strip is None:
            self._can_strip = bool(self.can_still and len(self.key_pts) > 1 and has_vaapi()
                                   and _color_range(self.insv) == "pc")
        return self._can_strip

    def strip(self, t0: float, t1: float, *, w: int = 0, every: int = 1) -> bytes:
        """The sphere at the camera file's key frames between ``t0`` and ``t1`` (every ``every``-th of
        them, at most 24), packed like :meth:`proxy_frames`: what the page's detector follows people
        through a shot on.  :func:`look360.shots.sphere_strip` reads only the key frames -- an X4 clip
        has one every 0.67 s -- so a stretch of twelve seconds is there in a second or two, at a
        width (3840) in which somebody forty metres away is still somebody: in the small preview
        frames the detector scored a hiker at that distance 0 at most moments.

        The seam is the clip's solved one where it is there already; before that the lenses are
        joined as for far things (doubling close to the camera, which does not matter here)."""
        if not self.can_strip():
            raise LookError("key frames at the camera's resolution are not available for this clip")
        w = max(1024, min(self.full_size[0], int(w or STRIP_W) // 4 * 4))
        flow = self.seam_flow

        def rows_for(f: int) -> tuple[list[float], list[float]] | None:
            if flow is None:
                return None                     # the seam where the clip's lenses meet on distant things
            return seam_row(flow, f / flow.key_step_frames)

        with self.still_lock, tempfile.TemporaryDirectory(prefix="strip_", dir=self.still_dir.name) as td:
            got = sphere_strip(self.insv, float(t0), float(t1), Path(td), width=w, rows_for=rows_for,
                               kernel_dir=self.kernel_dir, every=max(1, int(every)), max_frames=24)
            out = [struct.pack("<I", len(got))]
            for tm, path in got:
                jp = path.read_bytes()
                out += [struct.pack("<dI", tm, len(jp)), jp]
        return b"".join(out)

    def _cut_full(self, f: int, w: int, out: Path) -> None:
        """Frame ``f`` out of a prepared full-resolution sphere (decode, range and JPEG on the GPU)."""
        ss = ["-ss", f"{max(0.0, self.pts[f] - 0.4 / self.fps):.6f}", "-i", str(self.full), "-frames:v", "1"]
        head = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if has_vaapi():
            try:
                run(head + ["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV, "-hwaccel_output_format", "vaapi"] + ss
                    + ["-vf", f"scale_vaapi=w={w}:h={w // 2}:out_range=full", "-c:v", "mjpeg_vaapi",
                       "-global_quality", "90", "-f", "image2", str(out)])
                if out.is_file() and out.stat().st_size > 0:
                    return
            except LookError:
                pass
        rng = "full" if _color_range(self.full) == "pc" else "limited"
        run(head + ss + ["-vf", f"scale={w}:{w // 2}:flags=fast_bilinear:in_range={rng}:out_range=full,format=yuvj420p",
                         "-q:v", "3", "-threads", "4", "-f", "image2", str(out)])

    # ---- sharp playback
    def copy_path(self, kind: str, guard: str = "") -> Path:
        """A sphere the page can play: ``"play"`` (the preview size) or ``"sharp"``; with a lens guard setting
        the one stitched with DIS, named by the guard that was found."""
        if not guard:
            return self.sharp if kind == "sharp" else self.proxy
        # dis2: copies called .dis- were stitched half a belt pixel off (disflow.corner_shift)
        name = f"{self.insv.stem}.dis2-{self._dis_calib(guard).lens_guard}.mp4"
        return self.proxy.parent / ("sharp" if kind == "sharp" else "dis") / name

    def start_copy(self, kind: str, guard: str = "") -> None:
        """Make a sphere to play from, once, in the background.  ``"sharp"``, 3840x1920 H.264, the largest a
        browser plays, is stitched from the camera file and takes about as long as a 4K render of the whole
        clip; ``"play"`` (only with DIS) comes from the camera's small copy, at about twice the clip's speed."""
        path = self.copy_path(kind, guard)
        key = (kind, path.name)
        with self.lock:
            if path.is_file() or self.copies.get(key, {}).get("state") == "running":
                return
            job = {"state": "running", "log": [], "progress": "", "started": time.time(), "proc": None, "error": "",
                   "stage": "waiting" if kind == "play" else ""}
            self.copies[key] = job
        threading.Thread(target=self._run_copy, args=(job, kind, guard, path), daemon=True).start()

    def _run_copy(self, job: dict, kind: str, guard: str, path: Path) -> None:
        if kind == "play":                                  # as heavy as solving the seam: in turn with it
            with _HEAVY:
                if job["state"] == "running":
                    self._make_copy(job, kind, guard, path)
        else:
            self._make_copy(job, kind, guard, path)

    def _make_copy(self, job: dict, kind: str, guard: str, path: Path) -> None:
        part = path.parent / (f".part-{path.stem}" if guard else ".part")
        part.mkdir(parents=True, exist_ok=True)
        if guard:
            job["stage"] = "stitching"
            done = part / f"{self.insv.stem}.mp4"
            cmd = [sys.executable, "-m", "look360.cli", "stitch", str(self.insv), "--quality", "proxy", "--dis",
                   "--lens-guard", self._dis_calib(guard).lens_guard, "--force", "-o", str(part)]
            if kind == "sharp":
                cmd += ["--no-lrv", "--size", f"{SHARP_SIZE[0]}x{SHARP_SIZE[1]}", "--crf", "29", "--gop", "30"]
        elif self.full.is_file():
            # a full-resolution sphere exists already: scale that down instead of stitching again
            job["stage"] = "copying"
            done = part / f"{self.insv.stem}.play.mp4"
            head = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
            if has_vaapi():
                cmd = head + ["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV, "-hwaccel_output_format", "vaapi",
                              "-i", str(self.full), "-vf", f"scale_vaapi=w={SHARP_SIZE[0]}:h={SHARP_SIZE[1]}",
                              "-c:v", "h264_vaapi", "-qp", "29", "-g", "30"]
            else:
                cmd = head + ["-i", str(self.full), "-vf", f"scale={SHARP_SIZE[0]}:{SHARP_SIZE[1]}", "-pix_fmt", "yuv420p",
                              "-c:v", "libx264", "-crf", "26", "-preset", "veryfast", "-g", "30"]
            cmd += ["-an", "-movflags", "+faststart", str(done)]
        else:
            job["stage"] = "stitching"
            done = part / f"{self.insv.stem}.mp4"
            cmd = [sys.executable, "-m", "look360.cli", "stitch", str(self.insv), "--quality", "proxy", "--no-lrv",
                   "--size", f"{SHARP_SIZE[0]}x{SHARP_SIZE[1]}", "--crf", "29", "--gop", "30", "--force", "-o", str(part)]
            if self.plan.get("dive_case"):
                cmd += ["--dive-case", "on"]
                for a, b in self.plan.get("water", []):
                    cmd += ["--water", f"{float(a):g}-{float(b):g}"]
        code = self._pump(job, cmd)
        if job["state"] != "running":                       # stopped with the editor
            return
        if code != 0 or not done.is_file():
            why = next((ln for ln in reversed(job["log"]) if ln.startswith("error")), "")
            job.update(state="failed", error=job.get("error") or why or f"making the playback copy failed (exit code {code})")
            return
        done.replace(path)
        try:
            part.rmdir()
        except OSError:
            pass
        job.update(state="done", progress="", stage="")

    def close(self) -> None:
        """The editor is ending: nothing it started goes on."""
        self.cancel()
        if self.track is not None:
            self.track.stop = True
        with self.lock:
            jobs = [j for j in self.copies.values() if j["state"] == "running"]
        for job in jobs:
            job["state"] = "cancelled"
            if job.get("proc") is not None:
                try:
                    os.killpg(job["proc"].pid, signal.SIGTERM)
                except OSError:
                    pass

    def sharp_status(self, guard: str = "", t: float | None = None) -> dict:
        """The sharp copy as the page shows it; with a lens guard setting that of the DIS stitch, and under
        ``"play"`` the preview-size sphere stitched with DIS."""
        out = self._copy_status("sharp", guard)
        out.update(size=list(SHARP_SIZE), minutes=max(1, round(len(self.pts) / 10.0 / 60.0)), seam=self.seam_state["state"])
        if guard:
            out["play"] = self._copy_status("play", guard)
            out["name"] = self._dis_calib(guard).lens_guard
            track = self.track              # whether the frame at t now comes out as in a render: then it is asked for again
            out["exact"] = bool(track and t is not None and track.exact(_nearest_frame(self.pts, t)))
        return out

    def _copy_status(self, kind: str, guard: str) -> dict:
        path = self.copy_path(kind, guard)
        with self.lock:
            job = self.copies.get((kind, path.name))
        out = {"available": path.is_file(), "state": "idle", "stage": "", "progress": "", "error": "", "seconds": 0}
        if job:
            out.update(state=job["state"], stage=job.get("stage", ""), progress=job["progress"], error=job["error"],
                       seconds=round(time.time() - job["started"]))
        return out

    def job_status(self) -> dict:
        with self.lock:
            job = self.job
        if not job:
            return {"state": "idle"}
        fraction, doing = self._job_progress(job) if job["state"] == "running" else (1.0 if job["state"] == "done" else 0.0, "")
        left = None
        if job["state"] == "running" and job.get("timed_part", 0.0) > 0.02 and job.get("timed_s", 0.0) > 2.0:
            left = (1.0 - fraction) * job["timed_s"] / job["timed_part"]
            preps = job.get("preps") or []
            if preps and job.get("phase") == "render":
                later = preps[1:]                                # the first shot also pays for what is done once
                wait = sum(later) / len(later) if later else max(0.0, preps[0] - job.get("once_s", 0.0))
                left += wait * max(0, int(job.get("n", 1)) - int(job.get("shot", 1)))
                if job.get("shot_prep") is None:                 # this shot is still getting ready
                    left += max(0.0, wait - (time.time() - job.get("shot_t0", time.time())))
            left = round(left)
        return {"state": job["state"], "what": job["what"], "progress": job["progress"],
                "fraction": round(fraction, 4), "doing": doing, "left": left,
                "log": job["log"][-14:], "outputs": job["outputs"], "error": job["error"],
                "seconds": round(job.get("ended", time.time()) - job["started"])}

    def model_asset(self, name: str) -> tuple[Path, str]:
        """A file of the page's object detector, from the cache folder; fetched on first use and
        served only when its SHA-256 is the expected one."""
        if name not in _MODEL_ASSETS:
            raise LookError("no such model asset")
        url, ctype, sha = _MODEL_ASSETS[name]
        with self.model_lock:
            if name in self._model_ok:
                return self._model_ok[name], ctype
            local = self.model_dir / name
            # a test editor with its own XDG_CACHE_HOME still finds what the user's editor fetched
            for cand in (local, Path.home() / ".cache" / "look360" / "models" / name):
                try:
                    if cand.is_file() and hashlib.sha256(cand.read_bytes()).hexdigest() == sha:
                        self._model_ok[name] = cand
                        return cand, ctype
                except OSError:
                    pass
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "look360"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = resp.read(64 << 20)
            except Exception as exc:
                raise LookError(f"could not download {name} ({exc}): the object detector needs the internet once") from exc
            if hashlib.sha256(data).hexdigest() != sha:
                raise LookError(f"{name}: the download is not the file that was tested (checksum differs); not used")
            self.model_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.model_dir / f".{name}.{os.getpid()}.part"
            tmp.write_bytes(data)
            tmp.replace(local)
            self._model_ok[name] = local
            return local, ctype

    def finder(self) -> detect.Finder:
        """The finder (detect.py), loaded on first use; its model is prepared then if it is not there (minutes, once)."""
        with self.finder_lock:
            if self._finder is None:
                why = detect.why_not(self.model_dir)
                if why:
                    raise LookError(why)
                try:
                    self._finder = detect.Finder(detect.ensure_model(self.model_dir))
                except Exception as exc:                                 # noqa: BLE001
                    raise LookError(f"the finder is not ready: {exc}") from exc
            return self._finder

    def proxy_frames(self, *, t0: float = 0.0, t1: float = 0.0, fps: float = 6.0,
                     ts: list[float] | None = None, w: int = 1024) -> bytes:
        """Frames of the preview sphere for the page's detector and tracker, packed as ``<uint32
        count>`` and per frame ``<float64 time, uint32 size>`` + JPEG: the frames nearest the times
        ``ts`` (at most 12), or the span ``t0 ... t1`` at about ``fps``, starting with the frame at
        ``t0``.

        The time is the frame's own time stamp, read back from ffmpeg (``showinfo`` behind
        ``select``, with ``-copyts``): it picks the gyro rotation the pixels are turned by, so a
        nominal time will not do.  The ``fps`` filter that was here first hands out the *last*
        frame of each sampling step under the step's first time -- 0.07 s late at 6 fps, up to
        0.9 s at the shot scan's rate -- and whatever was found in such a frame landed 5-15 degrees
        beside its place in the world as soon as the camera turned."""
        w = max(320, min(1664, int(w) // 4 * 4))
        fr = 1.0 / self.fps
        last = max(0.0, self.duration - 0.04)
        skip: list[str] = []
        if ts:
            want = sorted({round(max(0.0, min(last, float(x))) * self.fps) for x in ts[:12]})
            pick = "+".join(f"between(t\\,{(f - 0.5) * fr:.5f}\\,{(f + 0.5) * fr:.5f})" for f in want)
            start, stop = (want[0] - 0.5) * fr, (want[-1] + 0.5) * fr
        else:
            a = max(0.0, min(last, float(t0)))
            b = max(a + fr, min(self.duration, float(t1)))
            rate = max(0.1, min(self.fps, float(fps), 600.0 / (b - a)))
            pick = f"isnan(prev_selected_t)+gte(t-prev_selected_t\\,{1.0 / rate - 0.5 * fr:.5f})"
            start, stop = (round(a * self.fps) - 0.5) * fr, b + 0.5 * fr
            if rate <= 2.5:              # a sparse scan: B-frames need not be decoded for it
                skip = ["-skip_frame", "noref"]
        vf = f"select='{pick}',showinfo,scale={w}:{w // 2}:flags=fast_bilinear,format=yuvj420p"
        tail = skip + ["-ss", f"{max(0.0, start):.5f}", "-t", f"{stop - max(0.0, start):.5f}", "-i", str(self.proxy), "-an",
                       "-vf", vf, "-fps_mode", "passthrough", "-c:v", "mjpeg", "-q:v", "5", "-f", "image2pipe", "-"]
        jpegs: list[bytes] = []
        times: list[float] = []
        for hw in dict.fromkeys((tuple(hwaccel_input_args()), ())):         # GPU decoding first, then without
            run_ = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-loglevel", "info", "-copyts", *hw, *tail],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180)
            raw, pos = run_.stdout, 0
            jpegs = []
            while True:                  # the JPEGs lie end to end: SOI ... EOI
                s0 = raw.find(b"\xff\xd8", pos)
                e0 = raw.find(b"\xff\xd9", s0 + 2) if s0 >= 0 else -1
                if e0 < 0:
                    break
                jpegs.append(raw[s0:e0 + 2])
                pos = e0 + 2
            times = [float(x) for x in _SHOWINFO_PTS.findall(run_.stderr.decode("utf-8", "replace"))]
            if run_.returncode == 0 and jpegs and len(jpegs) == len(times):
                break
        else:
            raise LookError("could not read frames of the preview video")
        out = [struct.pack("<I", len(jpegs))]
        for tm, jp in zip(times, jpegs):
            out += [struct.pack("<dI", tm, len(jp)), jp]
        return b"".join(out)


class _Handler(http.server.BaseHTTPRequestHandler):
    ed: Editor
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):                                   # quiet
        return

    def _ok_host(self) -> bool:
        host = (self.headers.get("Host") or "").split(":")[0].strip("[]")
        return host in ("localhost", "127.0.0.1", "::1")

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):             # the page did not wait for the answer
                pass

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode())

    def _file(self, path: Path, ctype: str) -> None:
        """A file with byte-range support (a browser cannot seek in a video without it)."""
        try:
            size = path.stat().st_size
        except OSError:
            return self._json({"error": "not found"}, 404)
        start, end = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)$", self.headers.get("Range") or "")
        partial = False
        if m and (m.group(1) or m.group(2)):
            partial = True
            if m.group(1):
                start = int(m.group(1))
                end = min(size - 1, int(m.group(2))) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if partial else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if partial:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        try:
            with path.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(256 * 1024, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._ok_host():
            return self._json({"error": "bad host"}, 403)
        path = self.path.split("?")[0]
        ed = self.ed
        if path in ("/", "/index.html"):
            return self._send(200, EDITOR_HTML.encode(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self._json(ed.state())
        if path == "/api/info":
            try:
                return self._json(ed.file_info())
            except (LookError, OSError) as exc:
                return self._json({"error": str(exc)}, 500)
        if path == "/api/rotations":
            return self._send(200, ed.rot_bytes, "application/octet-stream")
        if path == "/api/job":
            return self._json(ed.job_status())
        if path == "/api/sharp":
            q = urllib.parse.parse_qs(self.path.partition("?")[2])
            try:
                return self._json(ed.sharp_status(q.get("dis", [""])[0], float(q["t"][0]) if "t" in q else None))
            except (LookError, ValueError) as exc:
                return self._json({"error": str(exc)}, 400)
        if path == "/api/fog":                      # how far a lens-fog measurement is (for a paused frame, or ahead of one)
            return self._json(ed.fog_state)
        if path == "/api/detector":
            try:
                for name in ("vision_bundle.mjs", "vision_wasm_internal.js", "vision_wasm_internal.wasm",
                             "efficientdet_lite2_fp16.tflite"):
                    ed.model_asset(name)
                return self._json({"ok": True})
            except (LookError, OSError) as exc:
                return self._json({"ok": False, "error": str(exc)})
        if path == "/api/finder":
            try:
                ed.finder()
                return self._json({"ok": True})
            except (LookError, OSError) as exc:
                return self._json({"ok": False, "error": str(exc)})
        if path == "/api/frames":
            q = urllib.parse.parse_qs(self.path.partition("?")[2])
            try:
                one = lambda k, d="": q.get(k, [d])[0]                                              # noqa: E731
                ts_raw = one("ts", "")
                ts_list = [float(x) for x in ts_raw.split(",") if x.strip()] if ts_raw else None
                blob = ed.proxy_frames(t0=float(one("t0", "0") or 0), t1=float(one("t1", "1") or 1),
                                       fps=float(one("fps", "6") or 6), ts=ts_list, w=int(one("w", "1024") or 1024))
                return self._send(200, blob, "application/octet-stream")
            except Exception as exc:
                return self._json({"error": str(exc)}, 500)
        if path == "/api/strip":
            q = urllib.parse.parse_qs(self.path.partition("?")[2])
            try:
                one = lambda k, d="": q.get(k, [d])[0]                                              # noqa: E731
                blob = ed.strip(float(one("t0", "0") or 0), float(one("t1", "0") or 0), w=int(one("w", "0") or 0),
                                every=int(one("every", "1") or 1))
                return self._send(200, blob, "application/octet-stream")
            except Exception as exc:                                    # noqa: BLE001
                return self._json({"error": str(exc)}, 500)
        if path == "/api/still":
            q = urllib.parse.parse_qs(self.path.partition("?")[2])
            try:
                one = lambda k, d="": q.get(k, [d])[0]                                              # noqa: E731
                span = (float(one("f0")), float(one("f1"))) if one("f0") and one("f1") else None
                src = int(one("src", "-1"))
                raws = ed.plan.get("shots", [])
                if span and 0 <= src < len(raws) and isinstance(raws[src].get("defog_span"), (list, tuple)):
                    fog_span = raws[src]["defog_span"]
                    if len(fog_span) == 2:
                        span = (float(fog_span[0]), float(fog_span[1])) if float(one("defog", "0") or 0) > 0 else span
                seam = one("seam", "0")
                path = ed.still(float(one("t", "0")), int(one("w", "0") or 0) or None, defog=float(one("defog", "0") or 0),
                                span=span, seam=seam if seam == "static" else float(seam or 0), dis=one("dis"),
                                first=float(one("d0", "0") or 0), last=float(one("d1")) if one("d1") else None)
                return self._file(path, "image/jpeg")
            except (LookError, ValueError, OSError) as exc:
                return self._json({"error": str(exc)}, 500)
        if path == "/proxy.mp4":
            return self._file(ed.proxy, "video/mp4")
        if path == "/proxy_sharp.mp4":
            return self._file(ed.sharp, "video/mp4")
        if path in ("/dis_play.mp4", "/dis_sharp.mp4"):     # ?dis=GUARD
            q = urllib.parse.parse_qs(self.path.partition("?")[2])
            try:
                return self._file(ed.copy_path(path[5:-4], q.get("dis", ["auto"])[0]), "video/mp4")
            except LookError as exc:
                return self._json({"error": str(exc)}, 400)
        if path.startswith("/models/"):
            try:
                asset, ctype = ed.model_asset(path[8:])
                return self._file(asset, ctype)
            except LookError as exc:
                return self._json({"error": str(exc)}, 503)
        if path.startswith("/out/"):
            name = path[5:]
            if _CLIP_NAME.match(name) and (ed.out_dir / name).is_file():
                kind = {"mp4": "video/mp4", "jpg": "image/jpeg", "png": "image/png"}[name.rsplit(".", 1)[1]]
                return self._file(ed.out_dir / name, kind)
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._ok_host() or self.headers.get("X-Look360") != "1":
            return self._json({"error": "forbidden"}, 403)
        if self.path.startswith("/api/find?"):       # flat views as raw pixels -> what the finder sees in each
            try:
                q = urllib.parse.parse_qs(self.path.partition("?")[2])
                n, size = int(q["n"][0]), int(q["size"][0])
                length = int(self.headers.get("Content-Length") or 0)
                if not (1 <= n <= 16 and 64 <= size <= 1024 and length == n * size * size * 4):
                    return self._json({"error": "bad request"}, 400)
                pixels = self.rfile.read(length)
                finder, t0 = self.ed.finder(), time.time()
                found = finder.find(pixels, n, size, flip=q.get("flip", ["0"])[0] == "1",
                                    outline=max(0.05, min(1.0, float(q.get("outline", ["0.2"])[0]))))
                return self._json({"views": found, "ms": round((time.time() - t0) * 1000)})
            except (LookError, OSError, ValueError, KeyError) as exc:
                return self._json({"error": str(exc)}, 500)
        if self.path.startswith("/api/cut?"):        # one flat view and where the thing is -> its outline, by its colours
            try:
                q = urllib.parse.parse_qs(self.path.partition("?")[2])
                size, length = int(q["size"][0]), int(self.headers.get("Content-Length") or 0)
                if not (64 <= size <= 1024 and length == size * size * 4):
                    return self._json({"error": "bad request"}, 400)
                how = json.loads(q.get("q", ["{}"])[0])
                rings = detect.cut(self.rfile.read(length), size, flip=q.get("flip", ["0"])[0] == "1", rect=how.get("rect"),
                                   rings=how.get("rings"), add=how.get("add") or (), drop=how.get("drop") or ())
                return self._json({"rings": rings})
            except (OSError, ValueError, KeyError, TypeError) as exc:
                return self._json({"error": str(exc)}, 500)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n < 8_000_000 else {}
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "bad request"}, 400)
        ed = self.ed
        try:
            if self.path == "/api/save":
                path = ed.save(body.get("shots", []), body.get("name") or None, body.get("objects"), body.get("aspect"))
                return self._json({"saved": str(path), "plan_name": path.name, "shots": ed.client_shots()})
            if self.path == "/api/render":
                ed.start_render(body.get("shots", []), body.get("only"), int(body.get("w", 3840)),
                                int(body.get("h", 2160)), bool(body.get("join")), int(body.get("bits", 8)))
                return self._json({"started": True})
            if self.path == "/api/enhance":
                return self._json({"grade": ed.enhance(body.get("shots", []), int(body.get("only", 0)))})
            if self.path == "/api/draft":            # the page is leaving for another clip: keep what it had
                ed.draft = body if isinstance(body.get("shots"), list) else None
                return self._json({"kept": ed.draft is not None})
            if self.path == "/api/frame":
                ed.start_frame(body.get("shots", []), body.get("only"), float(body.get("t", 0.0)),
                               int(body.get("w", 3840)), int(body.get("h", 2160)))
                return self._json({"started": True})
            if self.path == "/api/cancel":
                ed.cancel()
                return self._json({"cancelled": True})
            if self.path == "/api/sharp":
                guard = str(body.get("dis") or "")
                ed.start_copy("play" if guard and body.get("kind") == "play" else "sharp", guard)
                return self._json(ed.sharp_status(guard))
        except (LookError, ValueError, KeyError, TypeError) as exc:
            return self._json({"error": str(exc)}, 400)
        self._json({"error": "not found"}, 404)


def open_target(target: Path) -> tuple[Path, dict, Path]:
    """The plan file, the plan and the camera file an editor works on: a plan (``.json``) as it is,
    or for a camera file the plan of its name under ``plans/`` -- a new one-shot plan if there is none."""
    target = Path(target)
    if target.suffix.lower() == ".json":
        plan_path = target
        plan = load_plan(plan_path)
        if not plan.get("insv"):
            raise LookError(f"{plan_path.name}: the editor needs a plan with an 'insv' source")
        insv = Path(plan["insv"])
    else:
        insv = target
        plan_path = Path.cwd() / "plans" / f"{insv.stem}.json"
        plan = load_plan(plan_path) if plan_path.is_file() else starter_plan(insv)
    if not insv.is_file():
        raise LookError(f"camera file not found: {insv}")
    return plan_path, plan, insv


def serve_editor(target: Path, *, port: int = 8124, out_dir: Path | None = None, proxy: Path | None = None,
                 open_browser: bool = True, sharp: bool = False) -> None:
    """Open the editor on a plan (``.json``) or start a new plan for a clip (``.insv``); ``sharp``
    also starts stitching the copy of the sphere sharp playback needs."""
    plan_path, plan, insv = open_target(target)
    proxy = Path(proxy) if proxy else editor_proxy(plan, insv)
    out_dir = Path(out_dir) if out_dir else Path.cwd() / "clips" / plan_path.stem / "editor"
    print(f"preparing the editor for {plan_path.name} (gyro, frame index) ...")
    ed = Editor(plan_path, plan, insv, proxy, out_dir)
    ed.prepare_stills()
    if sharp:
        dis = [fx for fx in (shot_fx(plan, raw) for raw in plan.get("shots", [])) if fx["parallax"] == "dis"]
        ed.start_copy("sharp", dis[0]["lens_guard"] if dis else "")
    handler = type("Handler", (_Handler,), {"ed": ed})
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://127.0.0.1:{port}/"
        print(f"editing {plan_path}  ->  {url}   (renders go to {out_dir}; Ctrl-C to stop)")
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print()
        finally:
            ed.close()                   # a render that is still running does not outlive the editor


EDITOR_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>look360 editor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#14161a;--panel:#1d2026;--line:#30343d;--text:#e6e8ec;--dim:#9aa1ad;--acc:#4da3ff;--warn:#ffb454;--bad:#ff6b6b;--ok:#6fdc8c}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:13px/1.35 system-ui,sans-serif}
#app{display:grid;grid-template-columns:minmax(0,1fr) 384px;height:100%}
#left{display:flex;flex-direction:column;min-width:0;min-height:0}
#stage{position:relative;flex:1;min-height:0;background:#000;display:flex;align-items:center;justify-content:center;overflow:hidden}
#gl{display:block;cursor:grab;touch-action:none;max-width:100%;max-height:100%}
#gl.drag{cursor:grabbing}
#topleft{position:absolute;left:10px;top:8px;display:flex;gap:8px;align-items:flex-start;pointer-events:none;z-index:2}
#topleft button{pointer-events:auto;background:rgba(0,0,0,.6);white-space:nowrap}
#topleft button:hover{background:rgba(40,44,52,.9)}
#hud{background:rgba(0,0,0,.55);padding:5px 9px;border-radius:6px;font:12px ui-monospace,monospace;pointer-events:none;white-space:pre}
#mode{position:absolute;right:10px;top:8px;background:rgba(0,0,0,.55);padding:5px 9px;border-radius:6px;color:var(--warn);display:none}
#msg{position:absolute;left:50%;bottom:10px;transform:translateX(-50%);background:rgba(0,0,0,.7);padding:6px 12px;border-radius:6px;display:none;max-width:80%}
#bar{display:flex;gap:6px;align-items:center;padding:6px 8px;background:var(--panel);border-top:1px solid var(--line);flex-wrap:wrap}
#tl{display:block;width:100%;height:74px;background:#101216;border-top:1px solid var(--line);cursor:pointer;touch-action:none}
#right{background:var(--panel);border-left:1px solid var(--line);display:flex;flex-direction:column;min-height:0;overflow:hidden}
#rtop{padding:10px 10px 0}
#rmid{flex:1;min-height:0;overflow-y:auto;overflow-x:hidden;padding:0 10px 10px}
#rbot{border-top:1px solid var(--line);padding:8px 10px 10px}
#rbot .row{margin:4px 0}
#pbar{position:relative;height:18px;background:#101216;border:1px solid var(--line);border-radius:5px;overflow:hidden;margin:6px 0 4px;display:none}
#pfill{position:absolute;left:0;top:0;bottom:0;width:0;background:var(--acc);opacity:.55;transition:width .5s linear}
#ptext{position:absolute;left:6px;right:6px;top:0;line-height:18px;text-align:center;font-size:11.5px;color:#fff;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
h3{margin:14px 0 6px;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim)}
.inf{display:grid;grid-template-columns:max-content minmax(0,1fr);gap:3px 12px;font-size:12px}
.inf span{color:var(--dim)}
.inf b{font-weight:normal;overflow-wrap:anywhere;user-select:text}
h3:first-child{margin-top:0}
button,select,input{font:inherit;color:var(--text);background:#2a2e36;border:1px solid var(--line);border-radius:5px;padding:4px 8px}
button{cursor:pointer}
button:hover{border-color:var(--acc)}
button.on{background:var(--acc);color:#001a33;border-color:var(--acc)}
button.pri{background:#2563a8;border-color:#2f79cc}
button:disabled{opacity:.45;cursor:default}
input[type=number]{width:78px;padding:3px 5px;-moz-appearance:textfield;appearance:textfield}
input[type=number]::-webkit-inner-spin-button,input[type=number]::-webkit-outer-spin-button{-webkit-appearance:none;margin:0}
input[type=text]{width:100%}
.row{display:flex;gap:6px;align-items:center;margin:4px 0;flex-wrap:wrap}
.row label{color:var(--dim);min-width:44px}
.row label.ck{color:var(--text)}
.shot{padding:5px 7px;border:1px solid var(--line);border-radius:5px;margin:3px 0;cursor:pointer;display:flex;justify-content:space-between;gap:8px}
.shot.sel{border-color:var(--acc);background:#22324a}
.shot small{color:var(--dim)}
.kf{display:grid;grid-template-columns:92px minmax(0,1fr);gap:6px;padding:4px;border:1px solid transparent;border-radius:5px;margin:2px 0}
.kf.sel{background:#22324a;border-color:var(--line)}
.tr{display:flex;gap:4px;align-items:center;margin:0 0 0 34px;padding:2px 4px 2px 10px;border-left:2px solid var(--line);border-radius:0 5px 5px 0;cursor:pointer;font-size:12px}
.tr:hover{border-left-color:var(--dim)}
.tr.sel{background:#3a3320;border-left-color:#ffd166}
.tr select{padding:1px 4px;flex:1;min-width:0}
.tr input.ksp{width:46px;padding:1px 3px}
.tr .len{margin-left:auto;white-space:nowrap}
.cut{display:flex;gap:4px;align-items:center;margin:2px 0 2px 50px;font-size:12px}
.cut input[type=number]{width:62px;padding:2px 3px}
.cut button{padding:1px 7px}
.cut .len{margin-left:auto;white-space:nowrap}
.kth{width:92px;height:52px;object-fit:cover;background:#101216;border-radius:3px;cursor:pointer;display:block}
body.tall .kth{object-fit:contain}
.kl{display:flex;gap:3px;align-items:center;margin-bottom:3px}
.kl input[type=number]{width:54px;padding:2px 3px}
.kl input.ksp{width:46px}
.kl select{padding:2px 4px;flex:1;min-width:0}
.kl button{padding:1px 6px}
.ob{display:grid;grid-template-columns:72px minmax(0,1fr);gap:6px;padding:4px;border:1px solid transparent;border-radius:5px;margin:2px 0}
.ob.on{background:#22324a;border-color:var(--acc)}
.ob img{width:72px;height:54px;object-fit:cover;background:#101216;border-radius:3px;cursor:pointer;display:block}
.ob input[type=text]{padding:2px 5px}
.ob .kl button{padding:1px 7px}
#gl.pick{cursor:crosshair}
#log{font:11px ui-monospace,monospace;color:var(--dim);white-space:pre-wrap;max-height:110px;overflow:auto;background:#101216;border-radius:5px;padding:6px;margin-top:4px}
#logbox summary{cursor:pointer;color:var(--dim);font-size:11.5px}
#outs a{color:var(--acc);display:block;margin:2px 0}
.dim{color:var(--dim)}
.g{display:grid;grid-template-columns:76px minmax(0,1fr) 60px;gap:6px;align-items:center;margin:2px 0}
.g label{color:var(--dim)}
.g input[type=range]{width:100%;padding:0;margin:0;border:0;background:none;accent-color:var(--acc)}
.g input[type=number]{width:60px}
button.part{border-color:var(--acc);color:var(--acc)}
#tabs{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;margin:10px 0 12px}
#tabs button{padding:5px 4px;font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tab{display:none}
.tab.on{display:block}
details summary{color:var(--dim);cursor:pointer;margin:6px 0 4px}
kbd{background:#2a2e36;border:1px solid var(--line);border-radius:3px;padding:0 4px;font:11px ui-monospace,monospace}
</style></head>
<body>
<div id="app">
 <div id="left">
  <div id="stage">
   <canvas id="gl"></canvas><canvas id="ov" style="position:absolute;pointer-events:none"></canvas>
   <div id="topleft"><button id="lib" style="display:none" title="Back to the clips of the folder. This clip stays as you leave it -- unsaved changes, the playhead -- until you come back.">&#9664; All clips</button><div id="hud"></div></div><div id="mode">looking around: nothing is edited</div><div id="msg"></div>
  </div>
  <div id="bar">
   <button id="play" title="Space">Play</button>
   <button id="back" title="Left arrow">&#9664; frame</button><button id="fwd" title="Right arrow">frame &#9654;</button>
   <button id="pk" title="[">&#9664; key</button><button id="nk" title="]">key &#9654;</button>
   <select id="rate" title="playback speed"><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option></select>
   <label><input type="checkbox" id="loop" checked> stay in shot</label>
   <label><input type="checkbox" id="grid"> thirds</label>
   <label title="Dragging the picture while the video plays records the view as you steer. Checked: when you let go, the rest of the shot is shifted by the same amount, so the camera stays where you left it. Unchecked: the camera returns to the next keyframe of the old path."><input type="checkbox" id="carry" checked> steering carries on</label>
   <label title="Checked: turning the picture with the mouse (or the wheel) changes the plan -- paused it sets a keyframe at the playhead, playing it records the steering. Unchecked: you only look around, nothing is edited, and the view returns to the plan's when you check this again. Key L; the choice is remembered."><input type="checkbox" id="stick" checked> dragging sets keyframes</label>
   <select id="pq" title="Picture the preview is drawn from. 'Full resolution when paused' plays from the standard picture and, whenever the video stands still, shows that frame stitched from the camera file at its full resolution (the pixels a 4K render is made from). 'Sharp playback as well' also plays from a 3840x1920 copy - the largest sphere a browser can play - and needs the clip prepared once."><option value="std">preview: standard</option><option value="pause">preview: full resolution when paused</option><option value="sharp">preview: sharp playback as well</option></select>
   <span id="pqstat" class="dim"></span>
   <span style="flex:1"></span>
   <button id="addk" class="pri" title="K">Add keyframe</button>
   <button id="look" title="L">Look around</button>
   <button id="keylook" style="display:none">Keyframe from this view</button>
   <button id="undo" title="Ctrl+Z">Undo</button><button id="redo" title="Ctrl+Shift+Z">Redo</button>
  </div>
  <canvas id="tl"></canvas>
 </div>
 <div id="right">
  <div id="rtop">
  <h3 id="title">Plan</h3>
  <div class="row"><button id="save" class="pri" title="Ctrl+S">Save plan</button><button id="saveas">Save as...</button><span id="dirty" class="dim" style="flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis"></span><button id="helpbtn" data-tab="help" title="How the editor is used: mouse, keys, what each tab does">Help</button></div>
  <div id="tabs"><button data-tab="timeline">Timeline</button><button data-tab="flat">Flattening</button><button data-tab="objects">Objects</button><button data-tab="color">Color &amp; effects</button><button data-tab="fix">Corrections</button><button data-tab="info">Info</button></div>
  </div>
  <div id="rmid">
  <div class="tab" id="tab-timeline">
  <h3>Shots</h3>
  <div id="shots"></div>
  <div class="row"><button id="newshot">New shot at playhead</button><button id="delshot">Delete shot</button></div>
  <h3>Selected shot</h3>
  <div class="row"><label>name</label><input type="text" id="sname" style="flex:1;width:auto"></div>
  <div class="row"><label>start</label><input type="number" id="sstart" step="0.01"><button id="sstartp">= playhead</button></div>
  <div class="row"><label>end</label><input type="number" id="send" step="0.01"><button id="sendp">= playhead</button></div>
  <div class="row"><label title="Leave a stretch out of the middle of the shot: mark where it begins and where the picture comes back, then cut it out. The shot stays one shot and is rendered as one clip without what was cut. Any number of cuts; each can be put back.">cut</label><button id="tin" title="The stretch to cut begins at the playhead: this frame is the first one left out (key I)">from here</button><button id="tout" title="The stretch ends at the playhead: this frame is the first one that stays (key O)">to here</button><button id="tcut" class="pri" title="Leave the marked stretch out of the shot (key X)">Cut out</button></div>
  <div class="row" style="margin-left:50px"><button id="tkeep" title="Keep only the marked stretch: the shot starts and ends at the marks">Keep only</button><span id="tmark" class="dim" style="flex:1;min-width:0"></span></div>
  <div id="cuts"></div>
  <div class="row"><label title="How the camera gets from one keyframe to the next. Set it here for the whole shot, or per keyframe in the list below.">move</label><select id="sease"><option value="spline">smooth through every keyframe</option><option value="smoothstep">ease out and in (rest at every keyframe)</option><option value="linear">linear (constant speed)</option><option value="ease-in">ease in (start slowly)</option><option value="ease-out">ease out (arrive slowly)</option><option value="hold">hold, then cut</option><option value="" disabled>mixed: set per keyframe below</option></select></div>
  <div class="row"><label title="How fast the shot plays: 1 = as shot, 4 = four times faster, 0.5 = half speed. Set it here for the whole shot, or per keyframe in the list below (from that keyframe to the next).">speed</label><input type="number" id="sspeed" min="0.5" max="20" step="0.1" placeholder="mixed" style="width:70px"><span class="dim">x</span><span id="splays" class="dim"></span></div>
  <div class="row"><label>zoom</label><button id="zshot" class="on">shot</button><button id="zclip">whole clip</button></div>
  <h3>Keyframes <span class="dim" style="text-transform:none;letter-spacing:0">(time s, yaw, pitch, field of view; between two: the way from one to the next)</span></h3>
  <div id="kt"></div>
  </div>
  <div class="tab" id="tab-flat">
  <h3>Flattening <span class="dim" style="text-transform:none;letter-spacing:0">(set at the playhead, blended between keyframes)</span></h3>
  <div class="row" id="flatbtns"></div>
  <div class="g"><label title="How the round world is laid flat. 0 keeps straight lines straight (a normal lens) but stretches a wide view towards its edges; 1 stretches nothing, so a view can be very wide - straight lines away from the centre bend instead.">Projection</label><input type="range" id="fcurve" min="0" max="1" step="0.01"><input type="number" id="fcurven" min="0" max="1" step="0.01"></div>
  <div class="g"><label title="How much of the world the frame takes in, left to right.">Field of view</label><input type="range" id="ffov" min="20" max="330" step="1"><input type="number" id="ffovn" min="20" max="330" step="1"></div>
  <div id="flatnote" class="dim" style="margin:6px 0"></div>
  <div class="row"><button id="skyaim" title="For a small world: turn and tilt the view at the playhead so that as much as possible of what surrounds the planet is sky (the frame on screen decides)">Aim at the sky here</button><button id="flatall">Use this projection for the whole shot</button></div>
  <div class="dim" style="margin-top:10px">A choice applies at the playhead: a keyframe is added there if there is none. Give two keyframes different flattenings and the picture changes smoothly from one into the other - for instance from Wide into a Small world. <b>Small world</b> looks down and shows the ground as a planet with the filmed sky around it; it tilts itself towards whatever stands in the sky at that moment (a rock wall, a slope), so that the planet's surroundings are sky as far as possible. "Aim at the sky here" does the same for another keyframe. Drag the picture to turn it.</div>
  </div>
  <div class="tab" id="tab-objects">
  <h3>Objects <span class="dim" style="text-transform:none;letter-spacing:0">(things to aim at and follow)</span></h3>
  <div class="row"><button id="osuggest" class="pri" title="Looks for people, animals and vehicles in the frame on screen, and for a few places that stand out">Suggest in this frame</button><button id="osuggestshot" title="Follows everybody and everything the detector knows (people, animals, vehicles) through the selected shot: each comes with its whole path, also across a few seconds out of sight">Find everyone in this shot</button><button id="opick" title="Then click the thing in the picture">Mark one myself</button></div>
  <div id="olist"></div>
  <div class="row"><button id="ostop" style="display:none">Stop</button><label title="While following, glide the object to the middle of the frame. Unchecked: it stays where it is in the frame now."><input type="checkbox" id="ocentre" checked> bring it to the middle</label><button id="oclear" title="Remove the suggestions that were not renamed or followed">Clear suggestions</button><button id="oforget" style="display:none" title="Suggestions removed with x are left out of later suggestions at the same place of the camera's own picture"></button></div>
  <div id="ostat" class="dim" style="margin:6px 0"></div>
  <div class="dim" style="margin-top:8px"><b>go</b> moves the playhead to where an object was marked, <b>aim</b> points the camera at it at the playhead (one keyframe), <b>follow</b> plays the video and keeps the camera on it, writing keyframes until you stop, the object is lost or the shot ends; <b>track shot</b> does the same for the whole shot at once, without playing it: forward and backward from where the object is marked. A person, animal or vehicle is followed by the object detector and stays one object when it is out of sight for some seconds and comes out somewhere else (the camera travels on to there); anything else is followed by its picture, as far as it can be seen. <b>Suggest in this frame</b> looks for people, animals and vehicles with a detector that runs on this computer (the first time, the editor fetches and prepares its model: 266 MB, a few minutes; where that cannot be done a smaller detector runs in this browser, 22 MB) and adds at most a few places that merely stand out; whoever holds the camera on a stick is offered as "Camera holder", a camera worn on the body leaves its wearer out. <b>Find everyone in this shot</b> follows everybody the detector finds anywhere in the shot, also people far away, and lists each with its whole path: about as long as the shot itself takes to play; "track shot" on one of them then puts the camera on it at once. A detector's guess is a guess: remove what is wrong with <b>x</b> and rename what is worth keeping. Objects are saved with the plan.</div>
  </div>
  <div class="tab" id="tab-color">
  <h3>Look <span id="lookstate" class="dim" style="text-transform:none;letter-spacing:0"></span></h3>
  <div class="row" id="lookbtns"></div>
  <div class="row"><button id="enh" title="Looks at a few frames of the selected shot and sets the controls below for it: light, contrast, colour. They are ordinary settings afterwards: move them, or undo.">Auto enhance</button><span id="enhstat" class="dim"></span></div>
  <div id="gr1"></div>
  <details><summary>More: black and white level, gamma</summary><div id="gr2"></div></details>
  <div class="row"><button id="lookall">Use for all shots</button><button id="before" title="B">Hold: without the look</button></div>
  </div>
  <div class="tab" id="tab-fix">
  <h3>Corrections and finish <span class="dim" style="text-transform:none;letter-spacing:0">(DIS shows in the preview; fog removal and "Seam" in a paused frame; the rest only in a render)</span></h3>
  <div class="row"><label class="ck" title="Joins the two lenses by optical flow, worked out in both directions for every frame, so that near things and long edges run on across the join. The default for X4 and X4 Air clips in air. Off: a seam, with the settings below. Switches the preview as well: paused frames at once, playback as soon as its video is stitched (once per clip)."><input type="checkbox" id="fxdis"> DIS stitching</label>
   <span id="fxdisnote" class="dim"></span></div>
  <div class="row"><label for="fxguard" title="X4 and X4 Air. Applies to rendered video and frame exports, and with DIS to the preview.">Lens guard</label>
   <select id="fxguard"><option value="auto">Auto</option><option value="bare">Bare lenses</option>
    <option value="standard">Standard (plastic)</option><option value="premium">Premium (glass)</option>
    <option value="mixed">Guard of unknown type</option><option value="legacy">Legacy calibration</option></select>
   <span id="fxguardnote" class="dim">exports only</span></div>
  <div class="row"><label class="ck" title="Takes the grey veil of a fogged or smeared lens off: it is measured per lens over the shot and removed before stitching. Adds about half a minute per shot."><input type="checkbox" id="fxfog"> Fog removal</label>
   <span class="dim">strength</span><input type="number" id="fxfogs" step="0.1" min="0.2" max="4" style="width:56px" title="1.8 is the default; 1 takes off exactly the measured veil"></div>
  <div id="fogstat" class="dim" style="margin:-2px 0 4px 22px"></div>
  <div class="row"><label class="ck" title="Stabilises every sensor row with the camera rotation of its own exposure moment: removes the wobble that shake leaves in the picture."><input type="checkbox" id="fxrs"> Rolling-shutter correction</label></div>
  <div class="row"><label style="min-width:60px" title="How the stitch line between the two lenses behaves. It normally follows the scene several times a second (right when people walk through it); held steady it stops squeezing the scenery next to something close that stays on the seam.">Seam</label>
   <select id="fxseam"><option value="0">follows the scene</option><option value="1">steady over 1 s</option><option value="3">steady over 3 s</option><option value="static">frozen for the shot</option></select></div>
  <div class="row"><label for="fxpar" title="Without DIS. The fine seam finds for every degree where and how the two lenses fit together best; the basic seam is quicker. Shows in a render only.">Parallax</label>
   <select id="fxpar"><option value="true">Fine seam</option><option value="false">Basic seam</option></select></div>
  <div class="row"><label class="ck" title="Evens the two lenses out at the seam and holds that steady over almost a second: no line and no drifting clouds of colour on snow, sand or plain sky. Off: the older blend, worked out anew in every frame. Shows in a render only: paused frames keep the older blend."><input type="checkbox" id="fxblend"> Steady blend</label></div>
  <div class="row"><label class="ck" title="Brings the two lenses to one brightness and colour where they meet, for instance with the sun on one side."><input type="checkbox" id="fxmatch"> Match the lenses' colours</label></div>
  <div class="row"><label class="ck" title="Takes the violet out of fringes beside burnt-out sky and water. Violet things stay."><input type="checkbox" id="fxvio"> Remove purple fringes</label>
   <span class="dim">strength</span><input type="number" id="fxvios" step="0.1" min="0.1" max="1" style="width:56px"></div>
  <div class="row"><label class="ck" title="Takes out the flicker and the travelling bands of 50 / 60 Hz lamps. Daylight is left as it is."><input type="checkbox" id="fxflick"> Remove lamp flicker</label></div>
  <div class="row"><label style="min-width:60px" title="Removes the camera encoder's ripple and block patterns. It trades fine texture for smoothness and renders about five times slower: meant for narrow (zoomed-in) shots.">Clean-up</label>
   <select id="fxdn"><option value="0">off</option><option value="auto">auto</option><option value="1">light</option><option value="2">normal</option><option value="3">strong</option></select>
   <span class="dim">strength</span><input type="number" id="fxdns" step="0.1" min="0.1" max="4" style="width:56px"></div>
  <div class="row"><label style="min-width:60px">Fade</label><span class="dim">in</span><input type="number" id="fxfi" step="0.1" min="0" max="30" style="width:56px">
   <span class="dim">out</span><input type="number" id="fxfo" step="0.1" min="0" max="30" style="width:56px"><span class="dim">s</span></div>
  <div class="row"><button id="fxall">Use for all shots</button></div>
  </div>
  <div class="tab" id="tab-info">
  <div id="info" class="dim">...</div>
  </div>
  <div class="tab" id="tab-help">
  <h3>Help</h3>
  <div class="dim">Paused: drag the picture to aim the camera at the playhead (a keyframe is added there); wheel changes the field of view.
   Playing: drag (or use the wheel) to steer - the video keeps running and the view is recorded as keyframes until you let go.
   <kbd>L</kbd>, or unchecking "dragging sets keyframes", looks around without editing. Drag a diamond on the timeline to retime a keyframe.
   <kbd>Space</kbd> play, <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> frame (with Shift: 1 s), <kbd>[</kbd>/<kbd>]</kbd> keyframes, <kbd>K</kbd> add, <kbd>Del</kbd> remove.
   Look: pick a filter, then move any control by hand (double-click its name to put it back); hold <kbd>B</kbd> to see the picture without the look.
   Flattening: pick Flat, Wide, Small world or Tunnel at the playhead; different choices on different keyframes blend into each other. Small world shows the ground as a planet with the filmed sky around it and aims itself where the most sky surrounds the planet.
   Between two keyframes of the list stands the stretch from one to the next: how the camera moves and how fast it plays. A click on that line marks the stretch on the timeline, a click between two diamonds on the timeline marks the line.
   Speed: every stretch has its own (0.5x to 20x; the shot's own field sets all of them). The preview plays each stretch at its speed (a browser plays 16x at most); a render skips or repeats frames and plays the sound at the same speed.
   Trimming: drag the ends of the selected shot's bar on the timeline, or set start and end. To leave out a stretch in the middle, put the playhead where it begins and press "from here" (<kbd>I</kbd>), put it where the picture should come back and press "to here" (<kbd>O</kbd>), then "Cut out" (<kbd>X</kbd>); "Keep only" makes the marked stretch the whole shot. Any number of cuts: each shows as a gap in the shot's bar, its ends can be dragged, and the "x" in the list puts it back. The shot stays one shot and renders as one clip with the pieces joined; playing skips what is cut (start inside a cut to watch it).
   The preview shows framing, motion and the look; a paused frame is shown at the camera's full resolution, with the shot's fog removal and seam setting.
   Sharpening, rolling-shutter correction, clean-up and fades only appear in a render.
   Output size, at the bottom of this panel, sets the shape of the picture (landscape, portrait, square: the preview takes it at once and the plan keeps it) and how large it is rendered. Render is always there: this shot or all shots, with a bar that shows how far it is; "Picture of this frame" saves the frame on screen as a JPEG, as a render shows it.</div>
  </div>
  </div>
  <div id="rbot">
  <div class="row"><b style="font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim);min-width:52px" title="The shape of the picture belongs to the plan and the preview shows it; how large it is rendered is chosen here each time.">Output size</b><select id="size" title="Shape and size of the rendered picture. Choosing another shape (portrait, square ...) changes the preview and is saved with the plan."></select>
   <label title="After rendering all shots, join them into one film (the picture is copied, not encoded again)"><input type="checkbox" id="join" checked> one film</label>
   <label title="Render with 10 bits per sample (HEVC Main 10): skies and other smooth areas stay free of steps under a strong look. Some older players cannot play it."><input type="checkbox" id="bits10"> 10-bit</label></div>
  <div class="row"><button id="rshot" class="pri">Render this shot</button><button id="rall">Render all shots</button><button id="rframe" title="The frame on screen as a picture (JPEG), exactly as a render shows it -- this view, the look, the corrections -- at the output size chosen above. Without the shot's fades.">Picture of this frame</button><button id="cancel" style="display:none">Cancel</button></div>
  <div id="pbar"><div id="pfill"></div><span id="ptext"></span></div>
  <div id="jstat" class="dim"></div><div id="outs"></div>
  <details id="logbox" style="display:none"><summary>what the render says</summary><div id="log"></div></details>
  </div>
 </div>
</div>
<video id="v" muted playsinline preload="auto" style="display:none"></video>
<video id="v2" muted playsinline preload="metadata" style="display:none"></video>
<video id="v3" muted playsinline preload="metadata" style="display:none"></video>
<script>
"use strict";
const $ = id => document.getElementById(id);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
const D2R = Math.PI / 180;
let S = null, shots = [], rot = null, sel = 0, selK = -1;
let selT = -1, selTShot = -1;           // the stretch between keyframe selT and the next one (of shot selTShot), when that is what is selected
let undoStack = [], redoStack = [], dirty = false;
let freeLook = false, look = {yaw: 0, pitch: 0, fov: 0};
let zoomShot = true, lastWheelUndo = 0;
let gradeBusy = false, showBefore = false;
let rec = null;                        // steering while the video plays (see startRec)
let pq = 'std', pqWant = null, sharpPoll = null, needUpload = 3;
// paused frames: time and level of the still in the texture (1 = frame of the 3840 copy, 2 = full camera resolution)
let stillT = -1, stillLvl = 0, stillSig = '', midWant = -1, fullWant = '', stillTimer = null, fullBusy = false, fullBad = 0;
let sharpAvail = false, seamPoll = null, maxTex = 4096;
// a full-resolution frame arrives as a JPEG holding the camera's BT.709 YCbCr; a browser reads a JPEG as BT.601.
// This takes the colours back (column-major: inverse(BT.709 RGB->YCbCr) x (BT.601 RGB->YCbCr)).
const CF_NONE = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
const CF_STILL = new Float32Array([1.0864, 0.09655, -0.01411, -0.07235, 0.84505, -0.02769, -0.01405, 0.0584, 1.0418]);
const gradeIn = {};
const video = $('v'), v2 = $('v2'), v3 = $('v3');

// ---------------------------------------------------------------- keyframe maths (as in look360.shots)
function pchip(ts, vs) {
  const n = ts.length, h = [], d = [], m = new Array(n).fill(0);
  for (let i = 0; i < n - 1; i++) { h.push(Math.max(1e-6, ts[i + 1] - ts[i])); d.push((vs[i + 1] - vs[i]) / h[i]); }
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] > 0) { const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1]; m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]); }
  }
  return m;
}
// kfs: [time, yaw, pitch, field of view, projection, transition to the next keyframe, speed of that stretch]
const segU = (kind, x) => { x = clamp(x, 0, 1); return kind === 'linear' ? x : kind === 'ease-in' ? x * x : kind === 'ease-out' ? 1 - (1 - x) * (1 - x) : kind === 'hold' ? (x >= 1 ? 1 : 0) : x * x * (3 - 2 * x); };
function evalKf(kfs, t, ease) {          // -> [yaw, pitch, field of view, projection]
  const n = kfs.length, pad = v => { while (v.length < 4) v.push(0); return v; };
  if (!n) return [0, 0, 100, 0];
  const C = Math.min(4, kfs[0].length - 1), kind = i => (typeof kfs[i][5] === 'string' && kfs[i][5]) || ease || 'smoothstep';
  if (t <= kfs[0][0]) return pad(kfs[0].slice(1, C + 1));
  let tg = null;
  if (n >= 3 && kfs.some((k, i) => i < n - 1 && kind(i) === 'spline')) { const ts = kfs.map(k => k[0]); tg = []; for (let c = 1; c <= C; c++) tg.push(pchip(ts, kfs.map(k => k[c]))); }
  for (let i = 0; i < n - 1; i++) {
    const a = kfs[i], b = kfs[i + 1];
    if (t <= b[0]) {
      const h = Math.max(0.001, b[0] - a[0]), x = (t - a[0]) / h, out = [], kd = kind(i);
      if (kd !== 'spline' || !tg) { const s = segU(kd === 'spline' ? 'smoothstep' : kd, x); for (let c = 1; c <= C; c++) out.push(a[c] + (b[c] - a[c]) * s); return pad(out); }
      const x2 = x * x, x3 = x2 * x, h00 = 2 * x3 - 3 * x2 + 1, h10 = x3 - 2 * x2 + x, h01 = 3 * x2 - 2 * x3, h11 = x3 - x2;
      for (let c = 1; c <= C; c++) out.push(h00 * a[c] + h10 * h * tg[c - 1][i] + h01 * b[c] + h11 * h * tg[c - 1][i + 1]);
      return pad(out);
    }
  }
  return pad(kfs[n - 1].slice(1, C + 1));
}
function halfWidth(fov, d) { const h = fov * D2R / 2; return d <= 0 ? Math.tan(h) : (d + 1) * Math.sin(h) / (d + Math.cos(h)); }
function maxFov(d) { return d <= 0 ? 150 : 150 + 180 * d; }
function v360(yaw, pitch) {            // view -> world, row-major (r_yaw * r_pitch_up)
  const cy = Math.cos(yaw * D2R), sy = Math.sin(yaw * D2R), cp = Math.cos(pitch * D2R), sp = Math.sin(pitch * D2R);
  return [cy, -sy * sp, sy * cp, 0, cp, sp, -sy, -cy * sp, cy * cp];
}
function mul3(a, b) { const o = new Array(9); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]; return o; }

// ---------------------------------------------------------------- state helpers
const shot = () => shots[sel];
const now = () => video.currentTime || 0;
const frameOf = t => clamp(Math.round(t * S.fps), 0, S.n_frames - 1);
// ---- which video frame is on screen
// While the video runs, video.currentTime is a clock, not the time of the picture: most of the time
// it is already past the frame that is shown.  Picking the gyro rotation by it gave every other
// drawn picture the rotation of the next frame, so the preview shook with the camera although the
// footage and the rotations were right (a render never did): measured on a hand-held clip, the
// picture jumped between two drawn frames by up to several pixels, against none with the frame's
// own time.  requestVideoFrameCallback tells the exact time of every frame as it is presented: the
// texture is filled there, and that time picks the rotation and the place on the camera path.
let frameT = -1;                         // media time of the video frame in the texture (-1: not known)
let seenT = -1;                          // the time the frame in the texture is drawn by (kept while a seek is on its way)
let syncExact = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
const stillShown = () => pq !== 'std' && video.paused && !video.seeking && stillT >= 0 && Math.abs(video.currentTime - stillT) < 1e-4;
// the time of the picture on screen
const shownT = () => (video.seeking && seenT >= 0 ? seenT : syncExact && frameT >= 0 && !stillShown() ? frameT : now());
function onVideoFrame(_ms, meta) {
  video.requestVideoFrameCallback(onVideoFrame);
  if (!syncExact) return;
  // playing: a frame of a cut that is left out is not put on screen (the first one is often presented just before
  // the clock gets there and the page seeks on, and stood for the whole seek: in 35 of 175 samples of one test run)
  if (!video.paused && cutToSkip(shot(), meta.mediaTime)) return;
  frameT = meta.mediaTime;
  if (gl && tex && !stillShown()) {
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
    try { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video); haveFrame = true; seenT = frameT; } catch (e) { frameT = -1; }
  }
  if (seekTimer && !video.seeking) nextSeek();          // the picture of the last seek is on screen: on to the next place
}
function say(text, ms) { const m = $('msg'); m.textContent = text; m.style.display = 'block'; clearTimeout(say.t); say.t = setTimeout(() => m.style.display = 'none', ms || 2600); }
function snapshot() { return JSON.stringify(shots); }
function undoTo(before) { undoStack.push(before); if (undoStack.length > 200) undoStack.shift(); redoStack = []; setDirty(true); }    // one undo step back to an earlier snapshot
function pushUndo() { undoTo(snapshot()); }
function setDirty(d) { dirty = d; $('dirty').textContent = d ? 'unsaved changes' : ''; document.title = (d ? '* ' : '') + S.plan_name + ' - look360 editor'; }
const withCuts = list => { list.forEach(sh => { if (!Array.isArray(sh.cuts)) sh.cuts = []; }); return list; };      // a shot always has its list of cuts
function restore(s) { shots = withCuts(JSON.parse(s)); sel = clamp(sel, 0, shots.length - 1); selK = -1; refresh(); }
function doUndo() { if (!undoStack.length) return; redoStack.push(snapshot()); restore(undoStack.pop()); setDirty(true); }
function doRedo() { if (!redoStack.length) return; undoStack.push(snapshot()); restore(redoStack.pop()); setDirty(true); }
function viewAt(t) {
  const sh = shot();
  let v = sh ? evalKf(sh.keyframes, t, sh.ease) : [0, 0, 100, 0];
  v[3] = clamp(v[3], 0, 1);
  if (rec && rec.sel === sel && !freeLook) return [rec.yaw, rec.pitch, rec.fov, rec.curve];
  if (freeLook) v = [v[0] + look.yaw, clamp(v[1] + look.pitch, -89, 89), clamp(v[2] + look.fov, 20, maxFov(v[3])), v[3]];
  return v;
}
// Speed: the eighth value of a keyframe is how fast the stretch from it to the next one plays (what
// lies before the first keyframe plays like the first stretch, what lies after the last like the last).
const SP_MIN = 0.5, SP_MAX = 20;
const spVal = v => { v = parseFloat(v); return isFinite(v) ? Math.round(clamp(v, SP_MIN, SP_MAX) * 10) / 10 : 1; };
function speedOf(ks, t) {
  const n = ks.length; if (!n) return 1; if (n < 2) return ks[0][6] || 1;
  let i = 0; while (i < n - 2 && t >= ks[i + 1][0]) i++;
  return ks[i][6] || 1;
}
function playLength(sh) {                // seconds the shot takes as it plays: without what is cut out, every stretch at its speed
  const ks = sh.keyframes, n = ks.length; if (n < 2) return (sh.end - sh.start - cutIn(sh, sh.start, sh.end)) / ((ks[0] && ks[0][6]) || 1);
  let sum = 0;
  for (let i = 0; i < n - 1; i++) { const a = i ? clamp(ks[i][0], sh.start, sh.end) : sh.start, b = i < n - 2 ? clamp(ks[i + 1][0], sh.start, sh.end) : sh.end; sum += Math.max(0, b - a - cutIn(sh, a, b)) / (ks[i][6] || 1); }
  return sum;
}
// ---- cuts: stretches of a shot that are left out.  The shot stays one shot (one camera path, one look) and is
// rendered as one clip without them.  A cut [a, b] takes out the frames from the one at a up to, not including,
// the one at b: the frame at b is where the picture comes back.  The page keeps them sorted, apart and inside
// the shot (cleanCuts); what would be a cut at an end of the shot is a later start or an earlier end instead.
const CUT_MIN = 0.1;                     // seconds a piece between two cuts lasts at least (as a shot does)
const cutIn = (sh, a, b) => (sh.cuts || []).reduce((s, c) => s + Math.max(0, Math.min(b, c[1]) - Math.max(a, c[0])), 0);       // seconds of a .. b that are cut out
const cutAt = (sh, t) => { const f = frameOf(t); return (sh && sh.cuts || []).find(c => f >= frameOf(c[0]) && f < frameOf(c[1])) || null; };    // the cut the frame at t is in (frames, as the renderer counts them)
// While the video plays, the preview leaves out what is cut, as the render does: when the clock comes to a cut of the
// selected shot the video is sent on to where the picture comes back (a seek, so the picture stands for a moment).
// A cut the playhead stood in when Play was pressed is played, so that what was cut can be looked at.
let cutSkipping = false;                 // a seek the page started itself to get past a cut: it ends neither steering nor following
let cutSeen = null;                      // the cut that playback was started in
function cutToSkip(sh, t) {              // the cut the frame at t is in, if playing leaves it out (not the one playback was started in)
  const c = cutAt(sh, t);
  return c && !(cutSeen && cutSeen[0] === c[0] && cutSeen[1] === c[1]) ? c : null;
}
function skipCuts(sh) {
  if (!video.seeking) cutSkipping = false;
  if (!sh || !sh.cuts.length) { cutSeen = null; return; }
  if (video.paused) { cutSeen = cutAt(sh, goal()); return; }
  if (video.seeking || seekWant !== null) return;
  if (cutSeen && !cutAt(sh, video.currentTime)) cutSeen = null;      // out of the cut it was started in
  const c = cutToSkip(sh, video.currentTime + 0.5 / S.fps);
  if (!c) return;
  // (on to the first frame that is kept, a third of a frame into it: a seek to a time just short of a frame's own
  // shows the frame before it -- measured: sent to 9.000 s, the frame of 8.976 s came, the last one of the cut)
  cutSeen = null; cutSkipping = true; video.currentTime = Math.min((frameOf(c[1]) + 0.3) / S.fps, S.duration - 0.05);
}
const keptLength = sh => sh.end - sh.start - cutIn(sh, sh.start, sh.end);
const frameTime = t => frameOf(t) / S.fps;
function cleanCuts(sh) {                 // -> false, and nothing changed, if the cuts would leave nothing of the shot
  const cs = (sh.cuts || []).map(c => [Math.min(c[0], c[1]), Math.max(c[0], c[1])]).filter(c => isFinite(c[0]) && isFinite(c[1]) && c[1] > sh.start && c[0] < sh.end && c[1] - c[0] > 1e-3)
    .sort((p, q) => p[0] - q[0]), out = [];
  for (const c of cs) { const l = out[out.length - 1]; if (l && c[0] <= l[1] + CUT_MIN - 1e-6) l[1] = Math.max(l[1], c[1]); else out.push(c); }      // a sliver between two cuts goes with them
  let start = sh.start, end = sh.end;
  if (out.length && out[0][0] <= start + CUT_MIN - 1e-6) start = out.shift()[1];                           // a cut at the start: the shot starts later
  if (out.length && out[out.length - 1][1] >= end - CUT_MIN + 1e-6) end = out.pop()[0];                    // ... at the end: it ends earlier
  if (end - start < CUT_MIN - 1e-6) return false;
  sh.start = +start.toFixed(3); sh.end = +end.toFixed(3); sh.cuts = out.map(c => [+c[0].toFixed(3), +c[1].toFixed(3)]);
  return true;
}
function setSpan(sh, start, end, cuts) { // the shot's start, end and cuts, cleaned; false (and nothing changed) if that leaves nothing
  const trial = {start, end, cuts: (cuts || sh.cuts || []).map(c => c.slice())};
  if (!(end - start >= CUT_MIN - 1e-6) || !cleanCuts(trial)) return false;
  sh.start = trial.start; sh.end = trial.end; sh.cuts = trial.cuts; return true;
}
let mark = [null, null];                 // the stretch that is marked for a cut: where it begins, where the picture comes back
function setMark(i) {
  const sh = shot(); if (!sh) return;
  const t = +frameTime(goal()).toFixed(3);
  if (t < sh.start - 0.5 / S.fps || t > sh.end + 0.5 / S.fps) { say('The playhead is outside this shot: move it to where the cut ' + (i ? 'ends' : 'begins') + '.'); return; }
  mark[i] = t;
  if (mark[1 - i] !== null && mark[1] <= mark[0]) mark[1 - i] = null;          // the other mark no longer fits
  buildCuts();
}
function markedStretch(sh) {             // the marked stretch inside the shot, or null (with a word about what is missing)
  if (mark[0] === null || mark[1] === null) { say('Mark the stretch first: "from here" where it begins (I), "to here" where the picture comes back (O).', 5000); return null; }
  const a = Math.max(sh.start, mark[0]), b = Math.min(sh.end, mark[1]);
  if (b - a < 0.5 / S.fps) { say('The marked stretch is not inside this shot.'); return null; }
  return [a, b];
}
function cutOut() {
  const sh = shot(), m = sh && markedStretch(sh); if (!m) return;
  const before = snapshot();
  if (!setSpan(sh, sh.start, sh.end, sh.cuts.concat([m]))) { say('That would leave nothing of the shot.'); return; }
  undoTo(before);
  mark = [null, null]; video.pause(); refresh();
  seek(clamp(m[1], sh.start, sh.end)); say(`Cut out ${(m[1] - m[0]).toFixed(2)} s: the shot now plays ${playLength(sh).toFixed(1)} s.`);
}
function keepOnly() {
  const sh = shot(), m = sh && markedStretch(sh); if (!m) return;
  const before = snapshot();
  if (!setSpan(sh, m[0], m[1])) { say('The marked stretch is too short to be a shot, or all of it is cut out.'); return; }
  undoTo(before);
  mark = [null, null]; refresh();
}
function buildCuts() {                   // the marks in words, and the list of cuts of the selected shot
  const sh = shot(), box = $('cuts'); if (!sh || !box) return;
  const [a, b] = mark;
  $('tmark').textContent = a === null && b === null ? '' : a !== null && b !== null ? `marked ${a.toFixed(2)} - ${b.toFixed(2)} s (${(b - a).toFixed(2)} s)`
    : a !== null ? `from ${a.toFixed(2)} s; now move to where the picture comes back and press "to here"` : `to ${b.toFixed(2)} s; now move to where the cut begins and press "from here"`;
  $('tin').className = a !== null ? 'part' : ''; $('tout').className = b !== null ? 'part' : '';
  box.innerHTML = '';
  sh.cuts.forEach((c, i) => {
    const row = document.createElement('div'); row.className = 'cut';
    const tag = document.createElement('span'); tag.className = 'dim'; tag.textContent = 'left out';
    const field = j => {
      const inp = document.createElement('input'); inp.type = 'number'; inp.step = 0.01; inp.value = c[j].toFixed(2);
      inp.title = j ? 'where the picture comes back (s): the frame at this time is the first one after the cut' : 'where the cut begins (s): the frame at this time is the first one left out';
      inp.onchange = () => {
        const v = parseFloat(inp.value), cuts = sh.cuts.map(q => q.slice()), before = snapshot();
        if (isFinite(v)) cuts[i][j] = j ? clamp(v, c[0] + 1 / S.fps, sh.end) : clamp(v, sh.start, c[1] - 1 / S.fps);
        if (!isFinite(v) || !setSpan(sh, sh.start, sh.end, cuts)) { inp.value = c[j].toFixed(2); return; }
        undoTo(before); refresh();
      };
      return inp;
    };
    const dash = document.createElement('span'); dash.className = 'dim'; dash.textContent = '-';
    const len = document.createElement('span'); len.className = 'dim len'; len.textContent = (c[1] - c[0]).toFixed(2) + ' s';
    const go = document.createElement('button'); go.textContent = 'go'; go.title = 'move the playhead to just before this cut'; go.onclick = () => { video.pause(); seek(Math.max(sh.start, c[0] - 1 / S.fps)); };
    const back = document.createElement('button'); back.textContent = 'x'; back.title = 'put this stretch back into the shot'; back.onclick = () => { pushUndo(); sh.cuts.splice(i, 1); refresh(); };
    row.append(tag, field(0), dash, field(1), len, go, back); box.append(row);
  });
  if (sh.cuts.length) {
    const sum = document.createElement('div'); sum.className = 'dim'; sum.style.margin = '2px 0 6px 50px';
    sum.textContent = `${sh.cuts.length + 1} pieces, joined into one clip: ${keptLength(sh).toFixed(1)} s of ${(sh.end - sh.start).toFixed(1)} s` + (retimed(sh) ? `, playing ${playLength(sh).toFixed(1)} s` : '');
    box.append(sum);
  }
}
const retimed = sh => sh.keyframes.slice(0, Math.max(1, sh.keyframes.length - 1)).some(k => Math.abs((k[6] || 1) - 1) > 1e-6);
function applyRate(t) {                  // the video runs at the speed of the stretch under the playhead
  if (!video || video.paused) return;
  const sh = shot(), inShot = sh && t >= sh.start - 1e-3 && t <= sh.end + 1e-3 ? sh : shots.find(x => t >= x.start && t <= x.end);
  const want = clamp(parseFloat($('rate').value) * (inShot ? speedOf(inShot.keyframes, t) : 1), 0.07, 16);    // a browser plays 16x at most
  if (Math.abs(video.playbackRate - want) > 1e-3) { try { video.playbackRate = want; } catch (e) { /* not supported: stays as it is */ } }
}
function keyAt(t, create) {            // index of the keyframe at the playhead; optionally made from the current path
  const sh = shot(); if (!sh) return -1;
  const tol = 0.5 / S.fps;
  let i = sh.keyframes.findIndex(k => Math.abs(k[0] - t) <= tol);
  if (i >= 0 || !create) return i;
  if (t < sh.start - tol || t > sh.end + tol) { say('The playhead is outside this shot: move it inside, or change the shot\'s start / end.'); return -1; }
  const v = evalKf(sh.keyframes, t, sh.ease), before = [...sh.keyframes].reverse().find(q => q[0] < t),
        k = [+t.toFixed(3), v[0], v[1], v[2], clamp(v[3], 0, 1), before ? before[5] : (sh.keyframes[0] ? sh.keyframes[0][5] : sh.ease), speedOf(sh.keyframes, t)];
  sh.keyframes.push(k); sh.keyframes.sort((a, b) => a[0] - b[0]);
  return sh.keyframes.indexOf(k);
}
// ---- seeking: one at a time, and each one's picture is shown
// A held arrow key asks for a new place thirty times a second, and a seek takes longer than that.  Started at
// once, every seek cut the one before short: no picture arrived until the key was let go, while the playhead --
// and with it the gyro rotation and the place on the camera path -- moved on, so a frozen frame slid and turned
// about.  Now a place asked for during a seek waits (the latest wins) until the running seek has put its picture
// on screen, and while a seek runs the frame that is still in the texture is drawn as what it is: with its own
// rotation and its own place on the path (seenT, see draw()).
let seekWant = null, seekTimer = null;
function seek(t) {
  t = clamp(t, 0, Math.max(0, S.duration - 0.05));
  if (video.seeking || seekTimer) { seekWant = t; return; }
  seekWant = null; video.currentTime = t;
}
function nextSeek() {
  clearTimeout(seekTimer); seekTimer = null;
  if (seekWant === null || video.seeking) return;
  const t = seekWant; seekWant = null;
  if (Math.abs(t - video.currentTime) > 1e-4) video.currentTime = t;
}
const goal = () => (seekWant !== null ? seekWant : now());        // where the playhead is on its way to

// ---------------------------------------------------------------- WebGL preview
const cv = $('gl'), gl = cv.getContext('webgl', {antialias: false, preserveDrawingBuffer: true});
const VS = 'attribute vec2 p;varying vec2 vUv;void main(){vUv=p;gl_Position=vec4(p,0.,1.);}';
// the planned view, then the look as in the finishing kernel (look360.mctf: finish / tone_map)
const FS = `precision highp float;varying vec2 vUv;uniform sampler2D T;uniform sampler2D LOW;uniform sampler2D TON;
uniform mat3 M;uniform mat3 CF;uniform vec2 HW;uniform float D;uniform float G;uniform float MODE;uniform vec2 LSZ;
uniform vec4 GA;uniform vec4 GB;uniform vec4 GC;uniform vec2 GD;
float toneExp(float m){float ws=clamp(1.-m/.55,0.,1.);float wh=clamp((m-.45)/.55,0.,1.);return exp2(-(GC.x*ws*ws+GC.y*wh*wh));}
float pw(float t,float e){return t>0.?pow(t,e):0.;}
float tap4(sampler2D s,vec2 uv,vec2 o,int ch){
 vec4 a=texture2D(s,uv+vec2(-o.x,-o.y))+texture2D(s,uv+vec2(o.x,-o.y))+texture2D(s,uv+vec2(-o.x,o.y))+texture2D(s,uv+vec2(o.x,o.y));
 return .25*(ch==0?a.r:a.g);}
void main(){
 vec2 v=vUv*HW; vec3 d;
 if(D<=0.){d=vec3(v,1.);}else{float k2=dot(v,v)/((D+1.)*(D+1.));float c=(sqrt(1.+k2*(1.-D*D))-k2*D)/(1.+k2);d=vec3(v*((D+c)/(D+1.)),c);}
 vec3 q=normalize(M*d);
 vec2 uv=vec2(atan(q.x,q.z)/6.28318530718+.5,.5-asin(clamp(q.y,-1.,1.))/3.14159265359);
 vec3 col=clamp(CF*texture2D(T,uv).rgb,0.,1.);
 float y=dot(col,vec3(.2126,.7152,.0722));
 if(MODE>.5){gl_FragColor=vec4(y,y,y,1.);return;}
 if(GC.w>.5){
  vec2 su=vUv*.5+.5;float cb=(col.b-y)/1.8556;float cr=(col.r-y)/1.5748;
  if(GB.w>0.){float dl=y-tap4(LOW,su,.5/LSZ,0);y+=GB.w*dl/(1.+abs(dl)*5.153);}
  float t=clamp(y,0.,1.);t=clamp((t-GA.x)/(GA.y-GA.x),0.,1.);
  float sat=GB.x;
  if(GC.z>.5){t=pw(t,toneExp(tap4(TON,su,.5/LSZ,0)));sat*=exp2((texture2D(TON,su).g-.50196078)*4.);}
  t=pw(t,GA.z);t=mix(t,t*t*(3.-2.*t),GA.w);
  if(GD.y!=0.){float r=1.-t;r=r*r;t=clamp(t-GD.y*r*r*r,0.,1.);}
  if(GD.x!=0.){vec2 q=vec2(cb,cr);float k=1.-clamp(length(q)/.22,0.,1.);float a=(abs(cb)+abs(cr)>0.?atan(cr,cb):0.);a=abs(a-2.15)/.45;sat*=1.+GD.x*k*k*(1.-.65*exp(-a*a));}
  cb=cb*sat+GB.y;cr=cr*sat+GB.z;
  col=clamp(vec3(t+1.5748*cr,t-.1873*cb-.4681*cr,t+1.8556*cb),0.,1.);
 }
 if(G>.5){vec2 g=abs(fract(vUv*1.5+.5)-.5);float l=min(g.x,g.y);if(l<.004)col=mix(col,vec3(1.),.45);}
 gl_FragColor=vec4(col,1.);
}`;
// half-size low-pass, (1 3 3 1) / 8 in each direction
const FS_DN = `precision highp float;varying vec2 vUv;uniform sampler2D A;uniform vec2 SSZ;
void main(){vec2 c=vUv*.5+.5;vec2 o=.75/SSZ;
 gl_FragColor=.25*(texture2D(A,c+vec2(-o.x,-o.y))+texture2D(A,c+vec2(o.x,-o.y))+texture2D(A,c+vec2(-o.x,o.y))+texture2D(A,c+vec2(o.x,o.y)));}`;
// tone mask (r: brightness of the surroundings, edge-following) and how far the colour follows (g)
const FS_TONE = `precision highp float;varying vec2 vUv;uniform sampler2D LOW;uniform sampler2D WIDE;uniform vec2 WSZ;uniform vec4 P;uniform vec2 SH;
float nrm(float y){return clamp((clamp(y,0.,1.)-P.x)/(P.y-P.x),0.,1.);}
float toneExp(float m){float ws=clamp(1.-m/.55,0.,1.);float wh=clamp((m-.45)/.55,0.,1.);return exp2(-(SH.x*ws*ws+SH.y*wh*wh));}
void main(){
 vec2 uv=vUv*.5+.5;float t8=nrm(texture2D(LOW,uv).r);
 vec2 wp=uv*WSZ-.5;vec2 fl=floor(wp);vec2 fr=wp-fl;
 float bx[4];float by[4];
 bx[0]=(1.-fr.x)*(1.-fr.x)*(1.-fr.x)/6.;bx[1]=(3.*fr.x*fr.x*fr.x-6.*fr.x*fr.x+4.)/6.;bx[2]=(-3.*fr.x*fr.x*fr.x+3.*fr.x*fr.x+3.*fr.x+1.)/6.;bx[3]=fr.x*fr.x*fr.x/6.;
 by[0]=(1.-fr.y)*(1.-fr.y)*(1.-fr.y)/6.;by[1]=(3.*fr.y*fr.y*fr.y-6.*fr.y*fr.y+4.)/6.;by[2]=(-3.*fr.y*fr.y*fr.y+3.*fr.y*fr.y+3.*fr.y+1.)/6.;by[3]=fr.y*fr.y*fr.y/6.;
 float acc=0.;float ws=0.;
 for(int j=0;j<4;j++){for(int i=0;i<4;i++){
  vec2 q=clamp(fl+vec2(float(i)-1.,float(j)-1.),vec2(0.),WSZ-1.);
  float v=nrm(texture2D(WIDE,(q+.5)/WSZ).r);float dd=(v-t8)/P.w;float w=bx[i]*by[j]*(exp(-dd*dd)+.02);
  acc+=w*v;ws+=w;}}
 float m=acc/ws;float e=toneExp(m)*P.z;
 float lg=clamp(.7*(e-1.)*log2(max(t8,.04)),-1.6,1.6);
 gl_FragColor=vec4(m,.50196078+lg/4.,0.,1.);
}`;
let prog = null, uni = {}, progDn = null, uniDn = {}, progTone = null, uniTone = {}, tex = null, haveFrame = false, tg = null;
function mkProg(fs, names) {
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(o)); return o; };
  const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(pr, 0, 'p'); gl.linkProgram(pr);
  if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) console.error(gl.getProgramInfoLog(pr));
  const u = {}; names.forEach(n => u[n] = gl.getUniformLocation(pr, n)); return [pr, u];
}
function mkTex() {
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return t;
}
function mkTarget(w, h) {
  const t = mkTex(); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return {tex: t, fb, w, h};
}
function mkTargets() {
  // as in a 4K render: the low-pass picture is ~480 px on its long side, the tone mask three halvings below
  const a = S.aspect, ev = n => Math.max(2, Math.floor(n) - Math.floor(n) % 2), half = z => [ev(z[0] / 2), ev(z[1] / 2)];
  let z = a >= 1 ? [960, ev(960 / a)] : [ev(960 * a), 960];
  const view = mkTarget(z[0], z[1]); z = half(z); const low = mkTarget(z[0], z[1]); const wide = [];
  for (let i = 0; i < 3; i++) { z = half(z); wide.push(mkTarget(z[0], z[1])); }
  tg = {view, low, wide, tone: mkTarget(low.w, low.h)};
  gl.bindTexture(gl.TEXTURE_2D, tex);
}
function initGL() {
  if (!gl) { say('WebGL is not available in this browser: no preview.', 60000); return; }
  [prog, uni] = mkProg(FS, ['T', 'LOW', 'TON', 'M', 'CF', 'HW', 'D', 'G', 'MODE', 'LSZ', 'GA', 'GB', 'GC', 'GD']);
  [progDn, uniDn] = mkProg(FS_DN, ['A', 'SSZ']);
  [progTone, uniTone] = mkProg(FS_TONE, ['LOW', 'WIDE', 'WSZ', 'P', 'SH']);
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  tex = mkTex();
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([20, 22, 26, 255]));
}
function pass(target, w, h) { gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fb : null); gl.viewport(0, 0, target ? target.w : w, target ? target.h : h); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
function bindTex(unit, t) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); }
function fitCanvas() {
  const st = $('stage'), aw = st.clientWidth, ah = st.clientHeight, a = S ? S.aspect : 16 / 9;
  let w = aw, h = aw / a; if (h > ah) { h = ah; w = ah * a; }
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.style.width = Math.floor(w) + 'px'; cv.style.height = Math.floor(h) + 'px';
  cv.width = Math.max(2, Math.floor(w * dpr)); cv.height = Math.max(2, Math.floor(h * dpr));
  if (gl) gl.viewport(0, 0, cv.width, cv.height);
  const tl = $('tl'); tl.width = Math.max(2, Math.floor(tl.clientWidth * dpr)); tl.height = Math.floor(74 * dpr);
  const ov = $('ov'); ov.style.left = cv.offsetLeft + 'px'; ov.style.top = cv.offsetTop + 'px'; ov.style.width = cv.style.width; ov.style.height = cv.style.height;
  ov.width = cv.width; ov.height = cv.height;
}
function draw() {
  requestAnimationFrame(draw);
  if (!S || !gl || !prog) return;
  // the moment that is drawn: while the video runs, the time of the frame that is in the texture
  const exact = syncExact && frameT >= 0, t = video.seeking && seenT >= 0 ? seenT : exact && !video.paused ? frameT : now();
  applyRate(t);
  trackTick(t);
  recTick(t);
  const sh = shot(), v = viewAt(t), d = v[3];
  drawOverlay(t, v);
  flatSync(v);
  wantStill();
  const stillOn = stillShown();
  if (video.readyState >= 2 && !stillOn && !video.seeking && ((!video.paused && !exact) || needUpload > 0 || !haveFrame)) {
    // a paused picture is uploaded once, not sixty times a second (it matters with the sharp preview);
    // a running one is uploaded frame by frame in onVideoFrame(); during a seek the old one stays as it is
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
    try { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video); haveFrame = true; seenT = exact ? frameT : video.currentTime; if (needUpload > 0) needUpload--; } catch (e) { /* frame not ready */ }
  }
  // the gyro rotation of the frame that is shown (a full-resolution still is stitched for the frame nearest the playhead)
  const f = exact && !stillOn ? frameOf(frameT) : frameOf(t), R = rot ? rot.subarray(f * 9, f * 9 + 9) : [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const M = mul3(R, v360(v[0], v[1]));
  const hw = halfWidth(v[2], d);
  // the look: black, white, 1 / gamma, contrast | saturation, chroma offsets, clarity | shadows, highlights, tone, on
  const g = sh && sh.grade && !showBefore ? sh.grade : null;
  const toneOn = !!g && (g.brightness !== 0 || g.shadows !== 0 || g.highlights !== 0), lowOn = !!g && tg && (toneOn || g.clarity > 0);
  gl.useProgram(prog); bindTex(0, tex);
  gl.uniformMatrix3fv(uni.M, false, new Float32Array([M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]]));
  gl.uniform2f(uni.HW, hw, hw / S.aspect); gl.uniform1f(uni.D, d); gl.uniform1i(uni.T, 0); gl.uniform1i(uni.LOW, 1); gl.uniform1i(uni.TON, 2);
  gl.uniformMatrix3fv(uni.CF, false, stillOn && stillLvl >= 2 ? CF_STILL : CF_NONE);
  if (lowOn) {
    // luma of the view at a fixed size -> low-pass -> wide low-pass -> tone mask (as look360.mctf does at 1/8 scale)
    gl.uniform1f(uni.MODE, 1); gl.uniform1f(uni.G, 0); gl.uniform4f(uni.GC, 0, 0, 0, 0); bindTex(1, null); bindTex(2, null); pass(tg.view);
    gl.useProgram(progDn); gl.uniform1i(uniDn.A, 0);
    let src = tg.view;
    for (const dst of [tg.low, ...(toneOn ? tg.wide : [])]) { bindTex(0, src.tex); gl.uniform2f(uniDn.SSZ, src.w, src.h); pass(dst); src = dst; }
    if (toneOn) {
      const wd = tg.wide[tg.wide.length - 1];
      gl.useProgram(progTone); bindTex(0, tg.low.tex); bindTex(1, wd.tex); gl.uniform1i(uniTone.LOW, 0); gl.uniform1i(uniTone.WIDE, 1);
      gl.uniform2f(uniTone.WSZ, wd.w, wd.h); gl.uniform4f(uniTone.P, g.black, g.white, Math.pow(2, -g.brightness), 0.12); gl.uniform2f(uniTone.SH, g.shadows, g.highlights);
      pass(tg.tone);
    }
    gl.useProgram(prog); bindTex(0, tex); bindTex(1, tg.low.tex); bindTex(2, toneOn ? tg.tone.tex : null); gl.activeTexture(gl.TEXTURE0);
    gl.uniform2f(uni.LSZ, tg.low.w, tg.low.h);
  }
  if (g) {
    gl.uniform4f(uni.GA, g.black, g.white, Math.pow(2, -g.brightness) / Math.max(0.1, g.gamma), g.contrast);
    gl.uniform4f(uni.GB, g.saturation, (-g.warmth + 0.5 * g.tint) / 224, (0.8 * g.warmth + 0.5 * g.tint) / 224, lowOn ? g.clarity : 0);
    gl.uniform4f(uni.GC, g.shadows, g.highlights, toneOn && lowOn ? 1 : 0, 1); gl.uniform2f(uni.GD, g.vibrance, 0.12 * g.blackpoint);
  } else gl.uniform4f(uni.GC, 0, 0, 0, 0);
  gl.uniform1f(uni.MODE, 0); gl.uniform1f(uni.G, $('grid').checked ? 1 : 0);
  pass(null, cv.width, cv.height);
  const inShot = sh && t >= sh.start - 1e-3 && t <= sh.end + 1e-3;
  $('hud').textContent = `t ${t.toFixed(2)} s   frame ${f}` + (sh ? `   shot ${inShot ? (t - sh.start).toFixed(2) + ' s in' + (cutAt(sh, t) ? ' (cut out)' : '') : 'outside'}` : '') +
    `\nyaw ${v[0].toFixed(1)}   pitch ${v[1].toFixed(1)}   fov ${v[2].toFixed(1)}` + (d > 0.005 && d < 0.995 ? `   projection ${d.toFixed(2)}` : '') + (sh ? `   look ${showBefore ? 'off (held)' : lookLabel(sh)}` : '') + (video.paused && fullOK() ? (stillOn && stillLvl >= 2 && stillSig === stillWanted(t) ? '   full-resolution frame' + (stillFx(t).fog ? ', fog removed' : '') : (fogProg ? `   (measuring the lens fog of this shot: ${fogProg.total ? Math.round(100 * fogProg.done / fogProg.total) + '%' : '...'})` : '   (full-resolution frame coming)')) : '') +
    (haveFrame ? '' : '\nloading the preview video ...');
  if ($('loop').checked && sh && !video.paused && t > sh.end) { video.pause(); seek(sh.end); }
  skipCuts(sh);
  drawTimeline(video.seeking || seekWant !== null ? goal() : t);       // the playhead mark is where it is going; the picture follows
  $('play').textContent = video.paused ? 'Play' : 'Pause';
}

// ---------------------------------------------------------------- aiming with the mouse
let drag = null;
function degPerPx(fov, d) { return 2 * halfWidth(fov, d) / cv.clientWidth / D2R; }
cv.addEventListener('pointerdown', e => {
  if (!S || !shot()) return;
  if (shaping) { e.preventDefault(); refineClick(e); return; }
  if (pickMode) { markObject(e); return; }
  cv.setPointerCapture(e.pointerId); cv.classList.add('drag');
  if (freeLook) { drag = {x: e.clientX, y: e.clientY, k: -1}; return; }
  if (!video.paused) {                 // playing: steer, the video keeps running
    if (!startRec()) { cv.classList.remove('drag'); return; }
    rec.pointer = true; drag = {x: e.clientX, y: e.clientY, k: -2}; return;
  }
  const before = snapshot(), k = keyAt(now(), true);
  if (k < 0) { cv.classList.remove('drag'); return; }
  video.pause(); selK = k; drag = {x: e.clientX, y: e.clientY, k, before, moved: false}; buildKeyTable();
});
cv.addEventListener('pointermove', e => {
  if (!drag) return;
  const sh = shot(), v = viewAt(now()), s = degPerPx(v[2], v[3]), dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag.x = e.clientX; drag.y = e.clientY;
  if (drag.k === -2) { if (rec && (dx || dy)) { rec.yaw -= dx * s; rec.pitch = clamp(rec.pitch + dy * s, -89, 89); rec.moved = true; } return; }
  if (drag.k < 0) { look.yaw -= dx * s; look.pitch += dy * s; return; }
  const kf = sh.keyframes[drag.k]; if (!kf) return;
  if (!drag.moved && (dx || dy)) { undoStack.push(drag.before); redoStack = []; setDirty(true); drag.moved = true; }
  kf[1] -= dx * s; kf[2] = clamp(kf[2] + dy * s, -89, 89);
  updateKeyRow(drag.k);
});
function endDrag() {
  if (!drag) return;
  cv.classList.remove('drag');
  if (drag.k === -2) { if (rec) rec.pointer = false; drag = null; return; }     // recTick ends the recording
  if (drag.k >= 0 && !drag.moved) { shots = JSON.parse(drag.before); const i = keyAt(now(), false); selK = i; }   // a plain click adds nothing
  drag = null; buildKeyTable();
}
cv.addEventListener('pointerup', endDrag); cv.addEventListener('pointercancel', endDrag);
cv.addEventListener('wheel', e => {
  e.preventDefault(); if (!S || !shot()) return;
  const f = e.deltaY > 0 ? 1.03 : 1 / 1.03, sh = shot();
  if (freeLook) { const v = viewAt(now()); look.fov += clamp(v[2] * f, 20, maxFov(v[3])) - v[2]; return; }
  if (!video.paused) {                 // playing: zoom is steered like the aim
    if (!startRec()) return;
    rec.fov = clamp(rec.fov * f, 20, maxFov(rec.curve)); rec.moved = true; rec.wheelUntil = performance.now() + 600; return;
  }
  const before = snapshot(), k = keyAt(now(), true); if (k < 0) return;
  if (performance.now() - lastWheelUndo > 800) { undoStack.push(before); redoStack = []; }
  lastWheelUndo = performance.now(); setDirty(true);
  video.pause(); selK = k; sh.keyframes[k][3] = clamp(sh.keyframes[k][3] * f, 20, maxFov(sh.keyframes[k][4])); buildKeyTable();
}, {passive: false});

// ---------------------------------------------------------------- steering while the video plays
// The view is held under the mouse (world coordinates, so it stays put when the mouse rests) and
// sampled five times a second; letting go writes the samples into the shot as keyframes, thinned
// to those that matter, in place of the old keyframes of that stretch.
function startRec() {
  if (rec) return true;
  const sh = shot(), t = now(), tol = 0.5 / S.fps;
  if (!sh || t < sh.start - tol || t > sh.end - 0.1) { say('The playhead is outside this shot: steering needs it inside.'); return false; }
  const v = evalKf(sh.keyframes, t, sh.ease);
  rec = {before: snapshot(), sel, t0: t, yaw: v[0], pitch: v[1], fov: v[2], curve: clamp(v[3], 0, 1), samples: [[t, v[0], v[1], v[2], clamp(v[3], 0, 1)]],
         orig: sh.keyframes.map(k => k.slice()), ease: sh.ease, moved: false, pointer: false, wheelUntil: 0};
  $('mode').textContent = 'steering: the view is recorded until you let go'; $('mode').style.display = 'block';
  return true;
}
function recTick(t) {
  if (!rec) return;
  const sh = shots[rec.sel], last = rec.samples[rec.samples.length - 1];
  if (!sh || rec.sel !== sel || video.paused || (video.seeking && !cutSkipping) || t < last[0] - 0.05 || t >= sh.end) { finishRec(); return; }
  if (t - last[0] >= 0.2) rec.samples.push([t, rec.yaw, rec.pitch, rec.fov, rec.curve]);
  if (!rec.pointer && performance.now() > rec.wheelUntil) finishRec();
}
function thinSamples(a) {              // keep the samples a straight line between their neighbours would miss
  if (a.length <= 2) return a.slice();
  const keep = new Array(a.length).fill(false), todo = [[0, a.length - 1]]; keep[0] = keep[a.length - 1] = true;
  while (todo.length) {
    const [i, j] = todo.pop(); let worst = 0, at = -1;
    for (let k = i + 1; k < j; k++) {
      const u = (a[k][0] - a[i][0]) / Math.max(1e-6, a[j][0] - a[i][0]), miss = c => Math.abs(a[k][c] - (a[i][c] + (a[j][c] - a[i][c]) * u));
      const e = Math.max(miss(1), miss(2), 0.5 * miss(3)); if (e > worst) { worst = e; at = k; }
    }
    if (worst > 1.0) { keep[at] = true; todo.push([i, at], [at, j]); }       // 1 degree: below what a hand holds steady
  }
  return a.filter((_, k) => keep[k]);
}
function finishRec() {
  const r = rec; rec = null;
  $('mode').textContent = 'looking around: nothing is edited'; $('mode').style.display = freeLook ? 'block' : 'none';
  const sh = shots[r.sel]; if (!sh || !r.moved) return;
  const last = r.samples[r.samples.length - 1], t1 = clamp(now(), last[0], sh.end);
  if (t1 - last[0] > 0.03) r.samples.push([t1, r.yaw, r.pitch, r.fov, r.curve]); else { last[1] = r.yaw; last[2] = r.pitch; last[3] = r.fov; }
  const end = r.samples[r.samples.length - 1][0], was = evalKf(r.orig, end, r.ease);
  const eps = 0.5 / S.fps, carry = $('carry').checked;
  const head = r.orig.filter(k => k[0] < r.t0 - eps);
  let tail = r.orig.filter(k => k[0] > end + (carry ? eps : 0.75));
  if (carry) tail = tail.map(k => [k[0], k[1] + (r.yaw - was[0]), clamp(k[2] + (r.pitch - was[1]), -89, 89), clamp(k[3] * r.fov / was[2], 20, maxFov(k[4])), k[4], k[5], k[6]]);
  const mid = thinSamples(r.samples).map(k => [+k[0].toFixed(3), k[1], k[2], k[3], k[4], 'spline', speedOf(r.orig, k[0])]);   // every stretch keeps its speed
  undoStack.push(r.before); if (undoStack.length > 200) undoStack.shift(); redoStack = []; setDirty(true);
  sh.keyframes = head.concat(mid, tail); selK = -1; refresh();
}

// ---------------------------------------------------------------- timeline
let tlDrag = null;
function tlRange() {
  const sh = shot();
  if (tlDrag && tlDrag.range) return tlDrag.range;     // an end of the shot is being dragged: the scale stays as it is
  if (zoomShot && sh) { const pad = Math.max(0.5, (sh.end - sh.start) * 0.04); return [Math.max(0, sh.start - pad), Math.min(S.duration, sh.end + pad)]; }
  return [0, S.duration];
}
function tlX(t, w) { const [a, b] = tlRange(); return (t - a) / Math.max(1e-6, b - a) * w; }
function tlT(x, w) { const [a, b] = tlRange(); return a + x / w * (b - a); }
function drawTimeline(t) {
  const c = $('tl'), g = c.getContext('2d'), w = c.width, h = c.height, dpr = w / c.clientWidth;
  g.clearRect(0, 0, w, h);
  const [a, b] = tlRange(), span = b - a;
  let step = 1; for (const s of [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 30, 60, 120]) { step = s; if (span / s <= 14) break; }
  g.font = `${10 * dpr}px ui-monospace,monospace`; g.fillStyle = '#6b7280'; g.strokeStyle = '#262a32'; g.lineWidth = 1;
  for (let s = Math.ceil(a / step) * step; s <= b; s += step) {
    const x = Math.round(tlX(s, w)) + .5; g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke();
    g.fillText(step < 1 ? s.toFixed(1) : (s >= 60 ? Math.floor(s / 60) + ':' + String(Math.round(s % 60)).padStart(2, '0') : String(Math.round(s))), x + 3 * dpr, h - 4 * dpr);
  }
  shots.forEach((sh, i) => {
    const x0 = tlX(sh.start, w), x1 = tlX(sh.end, w);
    g.fillStyle = i === sel ? '#2f6fb5' : '#3a404b'; g.fillRect(x0, 6 * dpr, Math.max(2, x1 - x0), 16 * dpr);
    g.fillStyle = '#e6e8ec'; g.save(); g.beginPath(); g.rect(x0, 6 * dpr, Math.max(2, x1 - x0), 16 * dpr); g.clip();
    g.fillText(sh.name, x0 + 4 * dpr, 18 * dpr); g.restore();
    for (const c of sh.cuts) {                 // what is cut out: a gap in the shot's bar
      const c0 = tlX(c[0], w), c1 = tlX(c[1], w);
      g.fillStyle = '#14161a'; g.fillRect(c0, 5 * dpr, Math.max(1.5 * dpr, c1 - c0), 18 * dpr);
      g.strokeStyle = i === sel ? '#ff8a8a' : '#6b7280'; g.lineWidth = dpr; g.strokeRect(c0 + .5, 6 * dpr + .5, Math.max(1.5 * dpr, c1 - c0) - 1, 16 * dpr - 1);
    }
  });
  const sh = shot();
  if (sh) for (const c of sh.cuts) {           // ... and down through the keyframes, so that it shows which of them lie in it
    const c0 = tlX(c[0], w), c1 = tlX(c[1], w);
    g.fillStyle = 'rgba(8,9,11,.62)'; g.fillRect(c0, 24 * dpr, Math.max(1.5 * dpr, c1 - c0), h - 24 * dpr);
  }
  if (sh && (mark[0] !== null || mark[1] !== null)) {       // the stretch that is marked for a cut
    const m0 = mark[0] !== null ? tlX(mark[0], w) : null, m1 = mark[1] !== null ? tlX(mark[1], w) : null;
    if (m0 !== null && m1 !== null) { g.fillStyle = 'rgba(255,93,93,.28)'; g.fillRect(m0, 2 * dpr, m1 - m0, 24 * dpr); }
    g.fillStyle = '#ff8a8a';
    if (m0 !== null) { g.fillRect(m0, 2 * dpr, 2 * dpr, 24 * dpr); g.fillRect(m0, 2 * dpr, 6 * dpr, 2 * dpr); g.fillRect(m0, 24 * dpr, 6 * dpr, 2 * dpr); }
    if (m1 !== null) { g.fillRect(m1 - 2 * dpr, 2 * dpr, 2 * dpr, 24 * dpr); g.fillRect(m1 - 6 * dpr, 2 * dpr, 6 * dpr, 2 * dpr); g.fillRect(m1 - 6 * dpr, 24 * dpr, 6 * dpr, 2 * dpr); }
  }
  if (sh) {                                    // handles: the ends of the selected shot and of its cuts can be dragged
    g.fillStyle = '#e6e8ec';
    for (const t of [sh.start, sh.end]) g.fillRect(tlX(t, w) - dpr, 4 * dpr, 2 * dpr, 20 * dpr);
  }
  if (sh) for (let i = 0; i < sh.keyframes.length - 1; i++) {
    const v = sh.keyframes[i][6] || 1; if (Math.abs(v - 1) < 1e-6) continue;
    const x0 = tlX(i ? sh.keyframes[i][0] : sh.start, w), x1 = tlX(i < sh.keyframes.length - 2 ? sh.keyframes[i + 1][0] : sh.end, w);
    g.fillStyle = v > 1 ? 'rgba(255,159,67,.30)' : 'rgba(90,170,255,.30)'; g.fillRect(x0, 30 * dpr, x1 - x0, 16 * dpr);
    const label = +v.toFixed(1) + 'x'; if (x1 - x0 > g.measureText(label).width + 16 * dpr) { g.fillStyle = v > 1 ? '#ffb86b' : '#8cc4ff'; g.fillText(label, (x0 + x1) / 2 - g.measureText(label).width / 2, 55 * dpr); }
  }
  if (sh && selT >= 0 && selTShot === sel && selT < sh.keyframes.length - 1 && selK < 0) {       // the stretch that is selected in the list
    const x0 = tlX(sh.keyframes[selT][0], w), x1 = tlX(sh.keyframes[selT + 1][0], w);
    g.fillStyle = 'rgba(255,209,102,.20)'; g.fillRect(x0, 28 * dpr, x1 - x0, 20 * dpr);
    g.fillStyle = '#ffd166'; g.fillRect(x0, 47 * dpr, x1 - x0, 2 * dpr);
  }
  if (sh) sh.keyframes.forEach((k, i) => {
    const x = tlX(k[0], w), y = 38 * dpr, r = 6 * dpr;
    g.beginPath(); g.moveTo(x, y - r); g.lineTo(x + r, y); g.lineTo(x, y + r); g.lineTo(x - r, y); g.closePath();
    g.fillStyle = i === selK ? '#ffd166' : '#9fb3c8'; g.fill();
  });
  if (rec && rec.sel === sel) { g.fillStyle = '#ff9f43'; rec.samples.forEach(k => { g.beginPath(); g.arc(tlX(k[0], w), 38 * dpr, 2.5 * dpr, 0, 6.2832); g.fill(); }); }
  const px = Math.round(tlX(t, w)) + .5; g.strokeStyle = '#ff5d5d'; g.lineWidth = 2 * dpr; g.beginPath(); g.moveTo(px, 0); g.lineTo(px, h); g.stroke();
}
function tlPos(e) { const c = $('tl'), r = c.getBoundingClientRect(); return {x: (e.clientX - r.left) * c.width / r.width, y: (e.clientY - r.top) * c.height / r.height, w: c.width, dpr: c.width / r.width}; }
function tlEdge(p) {                     // the end of the selected shot or of one of its cuts under the mouse (within 5 px, in the bar)
  const sh = shot(); if (!sh || p.y > 26 * p.dpr) return null;
  let best = null, near = 5 * p.dpr;
  const tryEdge = (t, what) => { const d = Math.abs(tlX(t, p.w) - p.x); if (d < near) { near = d; best = what; } };
  sh.cuts.forEach((c, i) => { tryEdge(c[0], {cut: i, j: 0}); tryEdge(c[1], {cut: i, j: 1}); });
  tryEdge(sh.start, {end: 0}); tryEdge(sh.end, {end: 1});
  return best;
}
function tlEdgeMove(t) {                 // the dragged end follows the mouse as far as its neighbours let it
  const sh = shot(), d = tlDrag.edge, gap = 1 / S.fps;
  if (!tlDrag.moved) { undoTo(tlDrag.before); tlDrag.moved = true; }
  if (d.cut === undefined) {
    if (d.end) sh.end = +clamp(t, (sh.cuts.length ? sh.cuts[sh.cuts.length - 1][1] : sh.start) + CUT_MIN, S.duration).toFixed(3);
    else sh.start = +clamp(t, 0, (sh.cuts.length ? sh.cuts[0][0] : sh.end) - CUT_MIN).toFixed(3);
    seek(d.end ? sh.end : sh.start);
  } else {
    const c = sh.cuts[d.cut], prev = d.cut ? sh.cuts[d.cut - 1][1] : sh.start, next = d.cut < sh.cuts.length - 1 ? sh.cuts[d.cut + 1][0] : sh.end;
    c[d.j] = +(d.j ? clamp(t, c[0] + gap, next - CUT_MIN) : clamp(t, prev + CUT_MIN, c[1] - gap)).toFixed(3);
    seek(d.j ? c[1] : Math.max(sh.start, c[0] - gap));      // the picture: the last frame before the cut, or the first one after it
  }
}
$('tl').addEventListener('pointerdown', e => {
  if (!S) return; const p = tlPos(e), sh = shot(); $('tl').setPointerCapture(e.pointerId);
  const edge = tlEdge(p);
  if (edge) { video.pause(); tlDrag = {k: -1, edge, before: snapshot(), moved: false, range: tlRange()}; return; }
  if (sh && p.y > 28 * p.dpr && p.y < 50 * p.dpr) {
    let i = -1, near = 8 * p.dpr;             // the nearest keyframe within 8 px (the first one within reach was taken before: of two close ones always the earlier)
    sh.keyframes.forEach((k, n) => { const d = Math.abs(tlX(k[0], p.w) - p.x); if (d < near) { near = d; i = n; } });
    if (i >= 0) { selK = i; tlDrag = {k: i, before: snapshot(), moved: false}; seek(sh.keyframes[i][0]); buildKeyTable(); return; }
    const tc = tlT(p.x, p.w), j = sh.keyframes.findIndex((k, n) => n < sh.keyframes.length - 1 && tc >= k[0] && tc < sh.keyframes[n + 1][0]);
    if (j >= 0) selectStretch(j, true);          // between two keyframes: that stretch (the playhead goes there as well)
  }
  const t = tlT(p.x, p.w);
  if (p.y < 26 * p.dpr) { const i = shots.findIndex(s => t >= s.start && t <= s.end); if (i >= 0 && i !== sel) { sel = i; selK = -1; refresh(); } }
  tlDrag = {k: -1}; video.pause(); seek(t);
});
$('tl').addEventListener('pointermove', e => {
  if (!tlDrag) { $('tl').style.cursor = S && tlEdge(tlPos(e)) ? 'ew-resize' : ''; return; }
  const p = tlPos(e), t = tlT(p.x, p.w);
  if (tlDrag.edge) { tlEdgeMove(t); return; }
  if (tlDrag.k < 0) { seek(t); return; }
  const sh = shot(), ks = sh.keyframes, i = tlDrag.k, gap = 1 / S.fps;
  const lo = i > 0 ? ks[i - 1][0] + gap : 0, hi = i < ks.length - 1 ? ks[i + 1][0] - gap : S.duration;
  if (!tlDrag.moved) { undoStack.push(tlDrag.before); redoStack = []; setDirty(true); tlDrag.moved = true; }
  ks[i][0] = +clamp(t, lo, hi).toFixed(3); seek(ks[i][0]); updateKeyRow(i);
});
const tlEnd = () => { const d = tlDrag; tlDrag = null; if (d && d.k >= 0) buildKeyTable(); if (d && d.edge && d.moved) refresh(); };
$('tl').addEventListener('pointerup', tlEnd); $('tl').addEventListener('pointercancel', tlEnd);

// ---------------------------------------------------------------- side panel
function buildShots() {
  const box = $('shots'); box.innerHTML = '';
  shots.forEach((sh, i) => {
    const d = document.createElement('div'); d.className = 'shot' + (i === sel ? ' sel' : '');
    const a = document.createElement('span'); a.textContent = sh.name;
    const b = document.createElement('small'); b.textContent = `${sh.start.toFixed(1)}-${sh.end.toFixed(1)} s, ${sh.keyframes.length} keys` + (sh.cuts.length ? `, ${sh.cuts.length} cut${sh.cuts.length > 1 ? 's' : ''}` : '') + (retimed(sh) || sh.cuts.length ? `, plays ${playLength(sh).toFixed(1)} s` : '');
    d.append(a, b); d.onclick = () => { sel = i; selK = -1; refresh(); const t = now(); if (t < sh.start || t > sh.end) seek(sh.start); };
    box.append(d);
  });
}
function buildShotForm() {
  const sh = shot(); if (!sh) return;
  $('sname').value = sh.name; $('sstart').value = sh.start; $('send').value = sh.end;
  const moves = [...new Set(sh.keyframes.slice(0, Math.max(1, sh.keyframes.length - 1)).map(k => k[5]))];
  $('sease').value = moves.length === 1 ? moves[0] : '';
  const rates = [...new Set(sh.keyframes.slice(0, Math.max(1, sh.keyframes.length - 1)).map(k => k[6] || 1))];
  $('sspeed').value = rates.length === 1 ? +rates[0].toFixed(1) : '';
  $('splays').textContent = retimed(sh) ? `plays ${playLength(sh).toFixed(1)} s (shot: ${keptLength(sh).toFixed(1)} s)` : '';
}
function updateKeyRow(i) {
  const row = $('kt').querySelectorAll('.kf')[i], k = shot().keyframes[i]; if (!row || !k) return;
  const ins = row.querySelectorAll('input'); [k[0].toFixed(2), k[1].toFixed(1), k[2].toFixed(1), k[3].toFixed(1)].forEach((v, j) => { if (document.activeElement !== ins[j]) ins[j].value = v; });
}
const MOVES = {spline: 'then: smooth through', smoothstep: 'then: ease out and in', linear: 'then: linear', 'ease-in': 'then: ease in (start slowly)', 'ease-out': 'then: ease out (arrive slowly)', hold: 'then: hold, and cut'};
// The way from one keyframe to the next (how the camera moves, how fast the stretch plays) is a short line of
// its own between the two keyframes.  It and the stretch on the timeline are one thing: a click on either selects both.
function selectStretch(i, show) {
  selT = i; selTShot = sel; selK = -1;
  $('kt').querySelectorAll('.kf').forEach(x => x.classList.remove('sel'));
  $('kt').querySelectorAll('.tr').forEach(x => { const on = +x.dataset.i === i; x.classList.toggle('sel', on); if (on && show) x.scrollIntoView({block: 'center'}); });
}
function buildKeyTable() {
  const box = $('kt'), sh = shot(); box.innerHTML = '';
  if (!sh) return;
  if (selK >= 0 || selTShot !== sel || selT >= sh.keyframes.length - 1) selT = -1;
  sh.keyframes.forEach((k, i) => {
    const row = document.createElement('div'); row.className = 'kf' + (i === selK ? ' sel' : '');
    const go = () => { selK = i; video.pause(); seek(k[0]); buildKeyTable(); };
    const im = document.createElement('img'); im.className = 'kth'; im.alt = ''; im.title = 'move the playhead to this keyframe'; im.onclick = go;
    const main = document.createElement('div'), l1 = document.createElement('div'), l2 = document.createElement('div'); l1.className = l2.className = 'kl';
    [[0, 0.01, 2, 'time (s)'], [1, 0.5, 1, 'yaw'], [2, 0.5, 1, 'pitch'], [3, 1, 1, 'field of view']].forEach(([c, step, dp, tip]) => {
      const inp = document.createElement('input'); inp.type = 'number'; inp.step = step; inp.value = k[c].toFixed(dp); inp.title = tip;
      inp.onfocus = () => { selK = i; selT = -1; box.querySelectorAll('.tr').forEach(x => x.classList.remove('sel')); box.querySelectorAll('.kf').forEach((x, j) => x.className = 'kf' + (j === i ? ' sel' : '')); };
      inp.onchange = () => {
        let v = parseFloat(inp.value); if (!isFinite(v)) { inp.value = k[c].toFixed(dp); return; }
        pushUndo();
        if (c === 0) v = clamp(v, 0, S.duration); if (c === 2) v = clamp(v, -89, 89); if (c === 3) v = clamp(v, 20, maxFov(k[4]));
        k[c] = v;
        if (c === 0) { sh.keyframes.sort((a, b) => a[0] - b[0]); selK = sh.keyframes.indexOf(k); seek(k[0]); }
        refresh();
      };
      l1.append(inp);
    });
    const gb = document.createElement('button'); gb.textContent = 'go'; gb.title = 'move the playhead here'; gb.onclick = go;
    const del = document.createElement('button'); del.textContent = 'x'; del.title = 'delete this keyframe'; del.onclick = () => removeKey(i);
    const ord = document.createElement('span'); ord.className = 'dim'; ord.textContent = i === sh.keyframes.length - 1 ? 'last keyframe' : `keyframe ${i + 1}`; ord.style.flex = '1';
    l2.append(ord, gb, del); main.append(l1, l2); row.append(im, main); box.append(row);
    if (i >= sh.keyframes.length - 1) return;
    const tr = document.createElement('div'); tr.className = 'tr' + (i === selT ? ' sel' : ''); tr.dataset.i = i;
    tr.title = 'the way from this keyframe to the next one; a click shows the stretch on the timeline';
    const mv = document.createElement('select'); mv.title = 'how the camera gets from this keyframe to the next one';
    Object.keys(MOVES).forEach(m => { const o = document.createElement('option'); o.value = m; o.textContent = MOVES[m].replace(/^then: /, ''); mv.append(o); });
    mv.value = k[5] in MOVES ? k[5] : 'smoothstep';
    mv.onchange = () => { pushUndo(); k[5] = mv.value; selT = i; selTShot = sel; selK = -1; refresh(); };
    const sp = document.createElement('input'); sp.type = 'number'; sp.min = SP_MIN; sp.max = SP_MAX; sp.step = 0.1; sp.className = 'ksp';
    sp.title = 'how fast this stretch plays: 1 = as shot, up to 20 = time lapse, down to 0.5 = half speed';
    sp.value = +(k[6] || 1).toFixed(1); sp.onchange = () => { pushUndo(); k[6] = spVal(sp.value); selT = i; selTShot = sel; selK = -1; refresh(); };
    const spx = document.createElement('span'); spx.className = 'dim'; spx.textContent = 'x';
    const len = document.createElement('span'); len.className = 'dim len'; len.textContent = (sh.keyframes[i + 1][0] - k[0]).toFixed(1) + ' s';
    tr.append(mv, sp, spx, len); tr.onclick = () => selectStretch(i, false);
    box.append(tr);
  });
  queueThumbs();
}
// ---------------------------------------------------------------- keyframe thumbnails
// A third video element seeks to each keyframe in turn; its frame is drawn through the preview
// shader with that keyframe's view (no look) into a small target and kept as a JPEG data URL.
let thTex = null, thTarget = null, thQueue = [], thBusy = null, thHold = false;
const thCache = new Map();
const thSig = (sh, k) => [k[0].toFixed(3), k[1].toFixed(1), k[2].toFixed(1), k[3].toFixed(1), k[4].toFixed(2)].join('|');
function queueThumbs() {
  const sh = shot(); if (!sh || !gl || !prog || !rot) return;
  const keys = [], objs = [], rows = $('kt').querySelectorAll('.kf');
  sh.keyframes.forEach((k, i) => {
    const im = rows[i] && rows[i].querySelector('img'); if (!im) return;
    const sig = thSig(sh, k); im.dataset.sig = sig;
    if (thCache.has(sig)) im.src = thCache.get(sig); else keys.push({sig, k: k.slice()});
  });
  objects.forEach((o, i) => {            // an object: a close look (28 degrees, flat) at where it was first marked
    const im = $('olist').children[i] && $('olist').children[i].querySelector('img'); if (!im) return;
    const q = o.points[0], sig = 'o|' + q.map(x => x.toFixed(2)).join('|'); im.dataset.sig = sig;
    if (thCache.has(sig)) im.src = thCache.get(sig); else objs.push({sig, k: [q[0], q[1], q[2], 28, 0]});
  });
  // the pictures of the tab that is open come first (a seek each: dozens of keyframes take a while)
  thQueue = $('tab-objects').className.indexOf('on') >= 0 ? objs.concat(keys) : keys.concat(objs);
  nextThumb();
}
function nextThumb() {
  if (thBusy || thHold || !thQueue.length) return;
  if (v3.readyState < 1) { if (!v3.getAttribute('src')) { v3.src = SRC_STD; v3.addEventListener('loadedmetadata', nextThumb, {once: true}); } return; }
  thBusy = thQueue.shift();
  const t = clamp(thBusy.k[0], 0, Math.max(0, S.duration - 0.05));
  // several pictures of one moment (objects marked in the same frame): no seek, so no "seeked" either
  if (Math.abs(v3.currentTime - t) < 1e-3 && v3.readyState >= 2 && !v3.seeking) setTimeout(thumbDone, 0); else v3.currentTime = t;
}
function renderThumb(job) {
  const W = S.aspect >= 1 ? 184 : Math.max(2, Math.round(184 * S.aspect / 2) * 2), H = S.aspect >= 1 ? Math.max(2, Math.round(184 / S.aspect / 2) * 2) : 184, k = job.k;
  if (!thTarget) { thTarget = mkTarget(W, H); if (!thTex) thTex = mkTex(); }
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, thTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, v3);
  const f = frameOf(k[0]), R = rot.subarray(f * 9, f * 9 + 9), M = mul3(R, v360(k[1], k[2])), hw = halfWidth(k[3], k[4]);
  gl.useProgram(prog);
  gl.uniformMatrix3fv(uni.M, false, new Float32Array([M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]]));
  gl.uniform2f(uni.HW, hw, hw / S.aspect); gl.uniform1f(uni.D, k[4]); gl.uniform1i(uni.T, 0); gl.uniform1i(uni.LOW, 1); gl.uniform1i(uni.TON, 2);
  gl.uniformMatrix3fv(uni.CF, false, CF_NONE);
  gl.uniform1f(uni.MODE, 0); gl.uniform1f(uni.G, 0); gl.uniform4f(uni.GC, 0, 0, 0, 0);
  bindTex(1, null); bindTex(2, null); gl.activeTexture(gl.TEXTURE0);
  pass(thTarget);
  const px = new Uint8Array(W * H * 4); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); bindTex(0, tex);
  const c = renderThumb.c || (renderThumb.c = document.createElement('canvas')); c.width = W; c.height = H;
  const g2 = c.getContext('2d'), im = g2.createImageData(W, H);
  for (let y = 0; y < H; y++) im.data.set(px.subarray((H - 1 - y) * W * 4, (H - y) * W * 4), y * W * 4);     // rows come bottom-up
  g2.putImageData(im, 0, 0);
  return c.toDataURL('image/jpeg', 0.78);
}
function thumbDone() {
  const job = thBusy; thBusy = null; if (!job) return;
  // "seeked" at the very start of the clip can come before there is a picture: that gave a black first thumbnail for good
  if (v3.readyState < 2) { thBusy = job; v3.addEventListener('canplay', thumbDone, {once: true}); return; }
  try {
    thCache.set(job.sig, renderThumb(job)); if (thCache.size > 400) thCache.delete(thCache.keys().next().value);
    document.querySelectorAll('img[data-sig]').forEach(im => { if (im.dataset.sig === job.sig) im.src = thCache.get(job.sig); });
  } catch (e) { /* frame not ready: the next rebuild asks again */ }
  nextThumb();
}
v3.addEventListener('seeked', thumbDone);
function removeKey(i) {
  const sh = shot(); if (!sh || i < 0 || i >= sh.keyframes.length) return;
  if (sh.keyframes.length <= 1) { say('A shot needs at least one keyframe.'); return; }
  pushUndo(); sh.keyframes.splice(i, 1); selK = -1; refresh();
}
// ---------------------------------------------------------------- look: colour filter + hand controls
const GRADE_UI = [
  ['brightness', 'Brightness', -1, 1, 0.01, 'mid-tone brightness; the colour follows'],
  ['contrast', 'Contrast', -1, 1, 0.01, 'S-curve around mid grey'],
  ['saturation', 'Saturation', 0, 2, 0.01, '0 = black and white, 1 = as shot'],
  ['vibrance', 'Vibrance', -1, 1, 0.01, 'colour for what has little of it; strong colours and skin are held back'],
  ['warmth', 'Warmth', -30, 30, 0.5, '+ warmer, - cooler'],
  ['tint', 'Tint', -30, 30, 0.5, '+ magenta, - green'],
  ['shadows', 'Shadows', -1, 1, 0.01, '+ opens up dark areas, - deepens them'],
  ['highlights', 'Highlights', -1, 1, 0.01, '- pulls bright sky and cloud down, + lifts them'],
  ['blackpoint', 'Black point', -1, 1, 0.01, '+ deepens the darkest tones, - lifts them; the rest of the picture stays'],
  ['clarity', 'Clarity', 0, 1, 0.01, 'local contrast'],
  ['sharpen', 'Sharpen', 0, 1.5, 0.01, 'unsharp mask; only visible in a render']];
const GRADE_MORE = [
  ['black', 'Black level', 0, 0.3, 0.005, 'input level shown as black: everything darker is cut'],
  ['white', 'White level', 0.6, 1, 0.005, 'input level shown as white: everything brighter is cut'],
  ['gamma', 'Gamma', 0.5, 2, 0.01, 'mid-tone gamma on the brightness alone (colour stays)']];
const lookBase = sh => S.looks[sh.look || 'original'].values;
function lookEdited(sh) { const b = lookBase(sh); return Object.keys(b).some(k => Math.abs(sh.grade[k] - b[k]) > 1e-6); }
function lookLabel(sh) { const t = S.looks[sh.look || 'original'].title; return lookEdited(sh) ? (sh.look ? t + ', adjusted' : 'set by hand') : t; }
const fmtG = (v, step) => String(+v.toFixed(step < 0.01 ? 3 : (step < 1 ? 2 : 1)));
function buildGradeUI() {
  const lim = S.grade_limits;
  const mk = (box, [key, label, lo, hi, step, tip]) => {
    const row = document.createElement('div'); row.className = 'g';
    const lab = document.createElement('label'); lab.textContent = label; lab.title = tip + ' (double-click: back to the filter\'s own value)';
    const rng = document.createElement('input'); rng.type = 'range'; rng.min = lo; rng.max = hi; rng.step = step; rng.title = tip;
    const num = document.createElement('input'); num.type = 'number'; num.step = step; num.title = tip;
    const set = v => { shot().grade[key] = clamp(v, lim[key][0], lim[key][1]); };
    rng.oninput = () => { if (!shot()) return; if (!gradeBusy) { pushUndo(); gradeBusy = true; } set(+rng.value); num.value = fmtG(shot().grade[key], step); lookState(); };
    rng.onchange = () => { gradeBusy = false; rng.blur(); };
    num.onchange = () => { const v = parseFloat(num.value); if (!isFinite(v) || !shot()) { buildLook(); return; } pushUndo(); set(v); num.blur(); buildLook(); };
    lab.ondblclick = () => { const sh = shot(); if (!sh) return; pushUndo(); sh.grade[key] = lookBase(sh)[key]; buildLook(); };
    row.append(lab, rng, num); box.append(row); gradeIn[key] = {rng, num, step};
  };
  initBits();
  GRADE_UI.forEach(u => mk($('gr1'), u)); GRADE_MORE.forEach(u => mk($('gr2'), u));
  Object.keys(S.looks).forEach(name => {
    const b = document.createElement('button'); b.textContent = S.looks[name].title; b.dataset.look = name;
    b.onclick = () => { const sh = shot(); if (!sh) return; pushUndo(); sh.look = name; sh.grade = Object.assign({}, S.looks[name].values); buildLook(); };
    $('lookbtns').append(b);
  });
}
function lookState() {
  const sh = shot(); if (!sh) return; const ed = lookEdited(sh), cur = sh.look || 'original';
  $('lookstate').textContent = '- ' + lookLabel(sh);
  [...$('lookbtns').children].forEach(b => { b.className = b.dataset.look !== cur || (ed && !sh.look) ? '' : (ed ? 'part' : 'on'); });
}
function buildLook() {
  const sh = shot(); if (!sh) return;
  for (const k in gradeIn) { const {rng, num, step} = gradeIn[k]; rng.value = sh.grade[k]; if (document.activeElement !== num) num.value = fmtG(sh.grade[k], step); }
  lookState();
}
$('enh').onclick = async () => {
  const sh = shot(); if (!sh) return; const i = sel; $('enh').disabled = true; $('enhstat').textContent = 'looking at the shot ...';
  try {
    const r = await api('/api/enhance', {shots, only: i});
    if (!shots.includes(sh)) return;
    pushUndo(); sh.grade = Object.assign({}, lookBase(sh), r.grade); buildLook();
    $('enhstat').textContent = Object.keys(r.grade).length ? 'set for this shot; Undo takes it back' : 'nothing to change in this shot';
  } catch (e) { $('enhstat').textContent = 'not possible: ' + e.message; }
  finally { $('enh').disabled = false; }
};
$('lookall').onclick = () => {
  const sh = shot(); if (!sh || shots.length < 2) return; pushUndo();
  shots.forEach(o => { o.look = sh.look; o.grade = Object.assign({}, sh.grade); }); say('All ' + shots.length + ' shots now have this look.');
};
{ const b = $('before'), on = e => { showBefore = true; b.setPointerCapture(e.pointerId); }, off = () => { showBefore = false; };
  b.addEventListener('pointerdown', on); b.addEventListener('pointerup', off); b.addEventListener('pointercancel', off); }

// ---------------------------------------------------------------- tabs
// The Info tab: what the camera file says about itself and which files of the project belong to it.  Asked for
// when the tab is opened, so that a date corrected meanwhile (look360 metadata set date) shows.
async function loadInfo() {
  const box = $('info');
  try {
    const d = await api('/api/info'); box.className = ''; box.innerHTML = '';
    for (const sec of d.sections) {
      const h = document.createElement('h3'); h.textContent = sec.title;
      const g = document.createElement('div'); g.className = 'inf';
      for (const [label, value] of sec.rows) {
        const a = document.createElement('span'), b = document.createElement('b'); a.textContent = label; b.textContent = value; g.append(a, b);
      }
      box.append(h, g);
    }
  } catch (e) { box.className = 'dim'; box.textContent = 'Could not read the file: ' + e.message; }
}
function showTab(name) {
  if (!$('tab-' + name)) name = 'timeline';
  if (name === 'info') loadInfo();
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id === 'tab-' + name));
  tabButtons().forEach(b => { b.className = b.dataset.tab === name ? 'on' : ''; });
  try { localStorage.setItem('look360.tab', name); } catch (e) { /* private window */ }
}
function tabButtons() { return [...$('tabs').children, $('helpbtn')]; }      // Help sits on the line of Save
tabButtons().forEach(b => { b.onclick = () => showTab(b.dataset.tab); });

// ---------------------------------------------------------------- flattening: the projection of the view, per keyframe
// One family covers them all: a ray a off the centre lands at radius (d + 1) sin a / (d + cos a).
// d = 0 is a normal (rectilinear) lens, d = 1 stereographic; a small world is the stereographic
// view looking straight down with nearly the whole sphere in the frame.
const FLAT = [
  ['Flat', 'Straight lines stay straight, like a normal lens. Best up to about 100 degrees; wider views stretch towards the edges.', {curve: 0, fov: 95, level: true}],
  ['Wide', 'Action-camera view: very wide without stretched edges; straight lines away from the centre bend.', {curve: 1, fov: 140, level: true}],
  ['Small world', 'The ground as a planet in the middle of the frame with the filmed sky around it. It looks down and is tilted towards whatever stands in the sky (a rock wall, a slope), so that as much as possible of what surrounds the planet is sky.', {curve: 1, fov: 285, pitch: -89, aim: true}],
  ['Tunnel', 'Looks straight up: the sky in the middle, the ground wrapped around it.', {curve: 1, fov: 290, pitch: 89}]];
let flatBusy = false, flatShown = '';
// Where the sky is in the frame on screen: a map over world azimuth x elevation (2 degrees a cell,
// from 30 below the horizon to straight up).  A cell counts as sky when it is not below the horizon
// and is either blue (darker allowed) or bright and colourless (cloud, overcast), and smooth.  It is
// a colour test, good enough to aim by: green, brown and anything textured are not sky.
const SKY_AZ = 180, SKY_EL = 61, SKY_EL0 = -30;
function skyMap() {
  if (!rot || video.readyState < 2 || !grabFrame()) return null;
  const R = rotAt(shownT()), Y = new Float32Array(SKY_AZ * SKY_EL), raw = new Uint8Array(SKY_AZ * SKY_EL);
  for (let j = 0; j < SKY_EL; j++) for (let i = 0; i < SKY_AZ; i++) {
    const az = (i * 2 + 1) * D2R, el = (SKY_EL0 + j * 2) * D2R, w = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)];
    const q0 = R[0] * w[0] + R[1] * w[1] + R[2] * w[2], q1 = R[3] * w[0] + R[4] * w[1] + R[5] * w[2], q2 = R[6] * w[0] + R[7] * w[1] + R[8] * w[2];
    const u = Math.atan2(q0, q2) / (2 * Math.PI) + 0.5, vv = 0.5 - Math.asin(clamp(q1, -1, 1)) / Math.PI;
    const o = 4 * (Math.min(FH - 1, Math.max(0, Math.floor(vv * FH))) * FW + ((Math.floor(u * FW) % FW) + FW) % FW);
    const r = fpx[o], g = fpx[o + 1], b = fpx[o + 2], y = 0.2126 * r + 0.7152 * g + 0.0722 * b, k = j * SKY_AZ + i;
    Y[k] = y;
    const blue = b > r + 12 && b > 0.95 * g && y > 60, pale = y > 150 && Math.max(r, g, b) - Math.min(r, g, b) < 42;
    raw[k] = SKY_EL0 + j * 2 >= -3 && (blue || pale) ? 1 : 0;
  }
  const at = (a, i, j) => a[clamp(j, 0, SKY_EL - 1) * SKY_AZ + ((i % SKY_AZ) + SKY_AZ) % SKY_AZ];
  const smooth = new Uint8Array(raw.length), sky = new Uint8Array(raw.length);
  for (let j = 0; j < SKY_EL; j++) for (let i = 0; i < SKY_AZ; i++) {
    const k = j * SKY_AZ + i, y = Y[k];
    const rough = (Math.abs(y - at(Y, i - 1, j)) + Math.abs(y - at(Y, i + 1, j)) + Math.abs(y - at(Y, i, j - 1)) + Math.abs(y - at(Y, i, j + 1))) / 4;
    smooth[k] = raw[k] && rough < 16 ? 1 : 0;
  }
  let up = 0, upSky = 0;
  for (let j = 0; j < SKY_EL; j++) for (let i = 0; i < SKY_AZ; i++) {            // 3x3 majority: no speckles
    let n = 0; for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) n += at(smooth, i + di, j + dj);
    const v = n >= 5 ? 1 : 0; sky[j * SKY_AZ + i] = v;
    if (SKY_EL0 + j * 2 >= 4) { const wgt = Math.cos((SKY_EL0 + j * 2) * D2R); up += wgt; upSky += wgt * v; }
  }
  return {sky, share: upSky / Math.max(1e-6, up)};                               // share: how much of what is above the horizon is sky
}
function skyAt(map, w) {                 // world direction -> 0 / 1
  const el = Math.asin(clamp(w[1], -1, 1)) / D2R, j = Math.round((el - SKY_EL0) / 2); if (j < 0) return 0;
  const az = ((Math.atan2(w[0], w[2]) / D2R) % 360 + 360) % 360;
  return map.sky[Math.min(SKY_EL - 1, j) * SKY_AZ + Math.min(SKY_AZ - 1, Math.floor(az / 2))];
}
// The view of a small world that has the most sky around the planet: every frame pixel further than
// 96 degrees from the view centre should be sky, every pixel within 84 degrees should not (the band
// in between is the horizon's haze: not counted).  Candidates look down, tilted up to 50 degrees
// in any direction; a tilt has to earn its keep (0.15% of the frame per degree), so open country
// stays straight down.  Returns {yaw, pitch, score, level} or null when hardly any sky was found.
function aimSky(fov, curve, yawNow) {
  const map = skyMap(); if (!map || map.share < 0.08) return null;
  const hw = halfWidth(fov, curve), GX = 48, GY = 27, D = curve, dirs = [], side = [];
  for (let j = 0; j < GY; j++) for (let i = 0; i < GX; i++) {
    const x = ((i + 0.5) / GX * 2 - 1) * hw, y = (1 - (j + 0.5) / GY * 2) * hw / S.aspect;
    let d;
    if (D <= 0) d = [x, y, 1];
    else { const k2 = (x * x + y * y) / ((D + 1) * (D + 1)), c = (Math.sqrt(1 + k2 * (1 - D * D)) - k2 * D) / (1 + k2), q = (D + c) / (D + 1); d = [x * q, y * q, c]; }
    const n = Math.hypot(d[0], d[1], d[2]), a = Math.acos(clamp(d[2] / n, -1, 1)) / D2R;
    if (a > 84 && a < 96) continue;
    dirs.push([d[0] / n, d[1] / n, d[2] / n]); side.push(a >= 96 ? 1 : 0);
  }
  if (!side.some(v => v) || !side.some(v => !v)) return null;      // the frame holds only the planet, or none of it
  const score = (yaw, pitch) => {
    const V = v360(yaw, pitch); let ok = 0;
    for (let k = 0; k < dirs.length; k++) { const d = dirs[k];
      const s1 = skyAt(map, [V[0] * d[0] + V[1] * d[1] + V[2] * d[2], V[3] * d[0] + V[4] * d[1] + V[5] * d[2], V[6] * d[0] + V[7] * d[1] + V[8] * d[2]]);
      ok += side[k] ? s1 : 1 - s1; }
    return ok / dirs.length - 0.0015 * (90 + pitch);
  };
  // The frame is wider than high, so turning the planet matters even without a tilt (what blocks the
  // sky is better off on the short axis).  The view is only changed for a real gain: 2% of the frame.
  const level = score(yawNow, -89); let best = {yaw: yawNow, pitch: -89, score: level};
  for (const pitch of [-89, -85, -80, -75, -70, -65, -60, -55, -50, -45, -40]) for (let yaw = 0; yaw < 360; yaw += 10) { const v = score(yaw, pitch); if (v > best.score) best = {yaw, pitch, score: v}; }
  if (best.score > level) { const c = best; for (let pitch = c.pitch - 4; pitch <= c.pitch + 4; pitch++) for (let yaw = c.yaw - 8; yaw <= c.yaw + 8; yaw += 2) { const q = clamp(pitch, -89, -40), v = score(yaw, q); if (v > best.score) best = {yaw, pitch: q, score: v}; } }
  if (best.score - level < 0.02) best = {yaw: yawNow, pitch: -89, score: level};
  const around = (yaw, pitch) => { const V = v360(yaw, pitch); let n = 0, m = 0; for (let k = 0; k < dirs.length; k++) if (side[k]) { const d = dirs[k]; m++; n += skyAt(map, [V[0] * d[0] + V[1] * d[1] + V[2] * d[2], V[3] * d[0] + V[4] * d[1] + V[5] * d[2], V[6] * d[0] + V[7] * d[1] + V[8] * d[2]]); } return n / Math.max(1, m); };
  return {yaw: best.yaw, pitch: best.pitch, sky: around(best.yaw, best.pitch), skyLevel: around(yawNow, -89), turned: Math.abs(wrap180(best.yaw - yawNow)) > 1};
}
function aimNote(a) {
  if (!a) return 'Hardly any sky was found in this frame: the small world looks straight down.';
  const tilt = 90 + a.pitch, gain = `${(100 * a.sky).toFixed(0)}% of what surrounds the planet is sky (it was ${(100 * a.skyLevel).toFixed(0)}% looking straight down as before)`;
  if (tilt > 1.5) return `Tilted ${tilt.toFixed(0)} degrees: ${gain}.`;
  return a.turned ? `Turned, not tilted: ${gain}.` : `Straight down already has the most sky around the planet (${(100 * a.sky).toFixed(0)}%).`;
}
function flatSet(fn, undo) {             // change the keyframe at the playhead (made there if there is none)
  if (!shot()) return;
  video.pause();
  const before = snapshot(), k = keyAt(now(), true); if (k < 0) return;
  if (undo) { undoStack.push(before); if (undoStack.length > 200) undoStack.shift(); redoStack = []; }
  setDirty(true); selK = k;
  const kf = shot().keyframes[k]; fn(kf);
  kf[4] = clamp(kf[4], 0, 1); kf[3] = clamp(kf[3], 20, maxFov(kf[4])); kf[2] = clamp(kf[2], -89, 89);
  buildShots(); buildKeyTable();
}
function flatSync(v) {                   // the controls follow the view at the playhead
  if ($('tab-flat').className.indexOf('on') < 0) return;
  const sh = shot();
  const sig = v[2].toFixed(1) + '|' + v[3].toFixed(3) + '|' + selK + '|' + now().toFixed(2);
  if (sig === flatShown) return; flatShown = sig;
  const put = (id, val) => { if (document.activeElement !== $(id)) $(id).value = val; };
  if (!flatBusy) { put('fcurve', v[3]); put('ffov', v[2]); }
  put('fcurven', +v[3].toFixed(2)); put('ffovn', +v[2].toFixed(1));
  const at = sh ? keyAt(now(), false) : -1;
  // how much the centre of a 4K render enlarges the lens image: the measure of sharpness
  const enl = ((S.aspect >= 1 ? 1920 : 1920 * S.aspect) / halfWidth(v[2], v[3])) * D2R / ((S.still && S.still.w ? S.still.w : 5580) / 360);
  $('flatnote').textContent = (at >= 0 ? `Keyframe ${at + 1} of ${sh.keyframes.length} is at the playhead.` : 'No keyframe at the playhead: a change adds one here.') +
    ` In a render at the largest size the centre of this view shows the lens image at ${enl.toFixed(1)}x` + (enl > 1.9 ? ': it will look soft, a wider view is sharper.' : (enl <= 1.0 ? ' (smaller than recorded: as sharp as it gets).' : ' (sharp up to about 1.7x).'));
}
FLAT.forEach(([label, tip, p]) => {
  const b = document.createElement('button'); b.textContent = label; b.title = tip;
  b.onclick = () => {
    flatSet(kf => {
      kf[4] = p.curve; kf[3] = p.fov;
      if (p.pitch !== undefined) kf[2] = p.pitch; else if (p.level && Math.abs(kf[2]) > 60) kf[2] = -15;
      if (p.aim) { const a = aimSky(p.fov, p.curve, kf[1]); if (a) { kf[1] += wrap180(a.yaw - kf[1]); kf[2] = a.pitch; } say(aimNote(a), 6000); }
    }, true);
    flatShown = '';
  };
  $('flatbtns').append(b);
});
[['fcurve', 'fcurven', 4], ['ffov', 'ffovn', 3]].forEach(([rid, nid, c]) => {
  $(rid).oninput = () => { flatSet(kf => { kf[c] = +$(rid).value; }, !flatBusy); flatBusy = true; };
  $(rid).onchange = () => { flatBusy = false; $(rid).blur(); flatShown = ''; };
  $(nid).onchange = () => { const v = parseFloat($(nid).value); if (isFinite(v)) flatSet(kf => { kf[c] = v; }, true); $(nid).blur(); flatShown = ''; };
});
$('skyaim').onclick = () => {             // aim the view at the playhead again (another moment, another field of view)
  const v = viewAt(now()), a = aimSky(v[2], v[3], v[0]);
  if (a) flatSet(kf => { kf[1] += wrap180(a.yaw - kf[1]); kf[2] = a.pitch; }, true);
  say(aimNote(a), 6000); flatShown = '';
};
$('flatall').onclick = () => {
  const sh = shot(); if (!sh) return; const v = viewAt(now()); pushUndo();
  sh.keyframes.forEach(k => { k[4] = v[3]; k[3] = clamp(k[3], 20, maxFov(v[3])); }); flatShown = ''; refresh();
  say('Every keyframe of this shot now uses this projection.');
};

// ---------------------------------------------------------------- objects: things to aim at and follow
// An object is a name and a path of world directions over time ([t, yaw, pitch], at least one point).
// Suggestions come from an object detector that runs in the browser on flat views cut out of the sphere
// (people, animals, vehicles), plus at most a few places that merely stand out.  Following is a tracker
// on the stabilised sphere that knows the object by its colours against its surroundings, its picture and
// its edges, both as first marked and as it slowly changes: live while the video plays ("follow"), or
// in one pass over the shot's frames ("track shot").
let objects = [], pickMode = false, trk = null, batchJob = null, fc = null, fpx = null;
const FW = 1280, FH = 640, TRK_T = 22, TRK_S = 14, DET_SZ = 448;
// what the detector is asked for: things one follows in travel footage.  Its other names (furniture, food, kites,
// umbrellas, surfboards ...) only ever came up for rocks and clouds, and "airplane" for the land seen from above
// (terraced fields from a zipline: 0.65, and again in a closer view).
const DET_LABELS = {person: 'Person', bicycle: 'Cyclist', car: 'Car', motorcycle: 'Motorbike', bus: 'Bus', truck: 'Truck', boat: 'Boat', bird: 'Bird',
                    cat: 'Cat', dog: 'Dog', horse: 'Horse', sheep: 'Sheep', cow: 'Cow', elephant: 'Elephant', bear: 'Bear', zebra: 'Zebra', giraffe: 'Giraffe'};
const DET_CLASSES = Object.keys(DET_LABELS);
// Words for scenery the finder is also asked for (detect.FINDER_LAND).  Its names for such things are not to be
// believed and its scores are low; what they are good for is that it draws a box and an outline there.  Such a box
// never counts by its score: a thing is offered where it stands apart from what is around it (LAND_SEP), or where
// somebody marks it.
const LAND_LABELS = {'sea stack': 'Sea stack', 'rock in the sea': 'Rock', island: 'Island', 'mountain peak': 'Peak'};
const wrap180 = a => ((a + 180) % 360 + 360) % 360 - 180;
const ypDir = (yaw, pitch) => { const y = yaw * D2R, q = pitch * D2R; return [Math.sin(y) * Math.cos(q), Math.sin(q), Math.cos(y) * Math.cos(q)]; };
const dirYP = w => { const n = Math.hypot(w[0], w[1], w[2]) || 1; return [Math.atan2(w[0], w[2]) / D2R, Math.asin(clamp(w[1] / n, -1, 1)) / D2R]; };
const angDistDeg = (y1, p1, y2, p2) => { const a = ypDir(y1, p1), b = ypDir(y2, p2); return Math.acos(clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1, 1)) / D2R; };
function rotAt(t) { const f = frameOf(t); return rot.subarray(f * 9, f * 9 + 9); }
function pointerDir(e, view) {           // a point of the picture -> world direction
  const r = cv.getBoundingClientRect(), hw = halfWidth(view[2], view[3]), D = view[3];
  const x = (((e.clientX - r.left) / r.width) * 2 - 1) * hw, y = (1 - ((e.clientY - r.top) / r.height) * 2) * hw / S.aspect;
  let d;
  if (D <= 0) d = [x, y, 1];
  else { const k2 = (x * x + y * y) / ((D + 1) * (D + 1)), c = (Math.sqrt(1 + k2 * (1 - D * D)) - k2 * D) / (1 + k2), q = (D + c) / (D + 1); d = [x * q, y * q, c]; }
  const V = v360(view[0], view[1]);
  return [V[0] * d[0] + V[1] * d[1] + V[2] * d[2], V[3] * d[0] + V[4] * d[1] + V[5] * d[2], V[6] * d[0] + V[7] * d[1] + V[8] * d[2]];
}
function project(w, view) {              // world direction -> [x, y] in -1..1 of the picture (null: not in this projection)
  const V = v360(view[0], view[1]);
  const d = [V[0] * w[0] + V[3] * w[1] + V[6] * w[2], V[1] * w[0] + V[4] * w[1] + V[7] * w[2], V[2] * w[0] + V[5] * w[1] + V[8] * w[2]];
  const D = view[3], ca = clamp(d[2], -1, 1), sa = Math.sqrt(1 - ca * ca), den = D + ca; if (den <= 1e-3) return null;
  const k = sa > 1e-6 ? (D + 1) / den : 1, hw = halfWidth(view[2], D);
  return [d[0] * k / hw, d[1] * k / (hw / S.aspect)];
}
function objectAt(o, t) {                // where an object is at time t ([yaw, pitch]); null more than a second off its path
  const q = o.points, n = q.length; if (!n) return null;
  if (t <= q[0][0]) return t > q[0][0] - 1 ? [q[0][1], q[0][2]] : null;
  if (t >= q[n - 1][0]) return t < q[n - 1][0] + 1 ? [q[n - 1][1], q[n - 1][2]] : null;
  for (let i = 0; i < n - 1; i++) if (t <= q[i + 1][0]) { const u = (t - q[i][0]) / Math.max(1e-6, q[i + 1][0] - q[i][0]); return [q[i][1] + wrap180(q[i + 1][1] - q[i][1]) * u, q[i][2] + (q[i + 1][2] - q[i][2]) * u]; }
  return null;
}
function grabFrame(src) {                // the sphere in camera coordinates at FW x FH
  if (!fc) { fc = document.createElement('canvas'); fc.width = FW; fc.height = FH; }
  const g2 = fc.getContext('2d', {willReadFrequently: true});
  try { g2.drawImage(src || video, 0, 0, FW, FH); fpx = g2.getImageData(0, 0, FW, FH).data; return true; } catch (e) { return false; }
}
// Bilinear tangent-plane RGB sample on the stabilised world sphere: Planar [R..., G..., B...] of n x n
function sampleRGB(px, yaw, pitch, stepRad, n, R) {
  const f = ypDir(yaw, pitch), y0 = yaw * D2R, rt = [Math.cos(y0), 0, -Math.sin(y0)];
  const up = [f[1] * rt[2] - f[2] * rt[1], f[2] * rt[0] - f[0] * rt[2], f[0] * rt[1] - f[1] * rt[0]];
  const M = n * n, out = new Float32Array(3 * M), h = (n - 1) * 0.5, i2p = 1 / (2 * Math.PI), ip = 1 / Math.PI;
  for (let j = 0; j < n; j++) {
    const y = (h - j) * stepRad;
    for (let i = 0; i < n; i++) {
      const x = (i - h) * stepRad;
      const w0 = f[0] + x * rt[0] + y * up[0], w1 = f[1] + x * rt[1] + y * up[1], w2 = f[2] + x * rt[2] + y * up[2];
      const q0 = R[0] * w0 + R[1] * w1 + R[2] * w2, q1 = R[3] * w0 + R[4] * w1 + R[5] * w2, q2 = R[6] * w0 + R[7] * w1 + R[8] * w2;
      const u = (Math.atan2(q0, q2) * i2p + 0.5) * FW - 0.5;
      const v = (0.5 - Math.asin(clamp(q1 / (Math.hypot(q0, q1, q2) || 1), -1, 1)) * ip) * FH - 0.5;
      const x0f = Math.floor(u), y0f = Math.floor(v), fx = u - x0f, fy = clamp(v - y0f, 0, 1);
      const x0 = ((x0f % FW) + FW) % FW, x1 = (x0 + 1) % FW;
      const y0c = clamp(y0f, 0, FH - 1), y1c = clamp(y0f + 1, 0, FH - 1);
      const o00 = 4 * (y0c * FW + x0), o10 = 4 * (y0c * FW + x1), o01 = 4 * (y1c * FW + x0), o11 = 4 * (y1c * FW + x1);
      const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy, k = j * n + i;
      out[k]         = w00 * px[o00]     + w10 * px[o10]     + w01 * px[o01]     + w11 * px[o11];
      out[M + k]     = w00 * px[o00 + 1] + w10 * px[o10 + 1] + w01 * px[o01 + 1] + w11 * px[o11 + 1];
      out[2 * M + k] = w00 * px[o00 + 2] + w10 * px[o10 + 2] + w01 * px[o01 + 2] + w11 * px[o11 + 2];
    }
  }
  return out;
}
function estimateRadDeg(px, yaw, pitch, R) {    // compact foreground angular radius around a clicked point (degrees)
  const N = 44, st = 0.25, M = N * N, rgb = sampleRGB(px, yaw, pitch, st * D2R, N, R), c = (N - 1) * 0.5;
  let sL = 0, s1 = 0, s2 = 0, ns = 0;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) if (Math.hypot(i - c, j - c) * st <= 1.6) {
    const k = j * N + i, r = rgb[k], g = rgb[M + k], b = rgb[2 * M + k];
    sL += (r + g + b) / 3; s1 += r - g; s2 += b - 0.5 * (r + g); ns++;
  }
  sL /= ns || 1; s1 /= ns || 1; s2 /= ns || 1;
  const dist = new Float32Array(M), rr = new Float32Array(M);
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const k = j * N + i, r = rgb[k], g = rgb[M + k], b = rgb[2 * M + k];
    rr[k] = Math.hypot(i - c, j - c) * st;
    dist[k] = 0.5 * Math.abs((r + g + b) / 3 - sL) + Math.abs((r - g) - s1) + Math.abs((b - 0.5 * (r + g)) - s2);
  }
  let bestR = 3.8, bestJ = 0;
  for (let r = 2.2; r <= 7.6; r += 0.3) {
    let a = 0, na = 0, b = 0, nb = 0;
    for (let k = 0; k < M; k++) { if (rr[k] <= r) { a += dist[k]; na++; } else if (rr[k] <= r + 2.2) { b += dist[k]; nb++; } }
    const jump = ((b / (nb || 1)) - (a / (na || 1))) / (1 + 0.08 * r);
    if (jump > bestJ) { bestJ = jump; bestR = r; }
  }
  return clamp(bestR * 1.15, 2.8, 8.5);
}

// ---- Multi-Cue Staple / CSR-DCF spherical tracker primitives
const TRK_M = TRK_T * TRK_T, TRK_WCH = [0.26, 0.32, 0.24, 0.18];
const TRK_HANN = new Float32Array(TRK_M), TRK_DIN = new Float32Array(TRK_M), TRK_DOUT = new Float32Array(TRK_M);
(() => {
  const c = (TRK_T - 1) * 0.5; let sIn = 0, sOut = 0;
  for (let j = 0; j < TRK_T; j++) for (let i = 0; i < TRK_T; i++) {
    const r = Math.hypot(i - c, j - c), k = j * TRK_T + i;
    TRK_HANN[k] = Math.exp(-0.5 * (r / (0.36 * TRK_T)) * (r / (0.36 * TRK_T)));
    if (r <= 0.40 * TRK_T) { TRK_DIN[k] = 1; sIn++; }
    else if (r > 0.46 * TRK_T && r <= 0.72 * TRK_T) { TRK_DOUT[k] = 1; sOut++; }
  }
  for (let k = 0; k < TRK_M; k++) { TRK_DIN[k] /= sIn || 1; TRK_DOUT[k] /= sOut || 1; }
})();
function extractBinsAndFeats(rgb, n) {
  const M = n * n, feats = new Float32Array(4 * M), bins = new Uint16Array(M);
  for (let k = 0; k < M; k++) {
    const r = rgb[k], g = rgb[M + k], b = rgb[2 * M + k], s = r + g + b + 45;
    feats[k]     = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    feats[M + k] = 0.5 * (r - g) + 85 * (r - g) / s;
    feats[2 * M + k] = 0.5 * (b - 0.5 * (r + g)) + 85 * (b - 0.5 * (r + g)) / s;
    bins[k] = (clamp(r >> 4, 0, 15) << 8) | (clamp(g >> 4, 0, 15) << 4) | clamp(b >> 4, 0, 15);
  }
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const k = j * n + i;
    const gx = (i > 0 && i < n - 1) ? 0.5 * (feats[k + 1] - feats[k - 1]) : 0;
    const gy = (j > 0 && j < n - 1) ? 0.5 * (feats[k + n] - feats[k - n]) : 0;
    feats[3 * M + k] = 1.6 * Math.hypot(gx, gy);
  }
  return {feats, bins};
}
function buildColorModel(rgb, n) {
  const M = n * n, c = (n - 1) * 0.5, hFg = new Float32Array(4096), hBg = new Float32Array(4096);
  let sFg = 0, sBg = 0;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const k = j * n + i, r = Math.hypot(i - c, j - c);
    const b = (clamp(rgb[k] >> 4, 0, 15) << 8) | (clamp(rgb[M + k] >> 4, 0, 15) << 4) | clamp(rgb[2 * M + k] >> 4, 0, 15);
    if (r <= 0.42 * TRK_T) { const w = Math.exp(-0.5 * (r / (0.28 * TRK_T)) * (r / (0.28 * TRK_T))); hFg[b] += w; sFg += w; }
    else if (r >= 0.66 * TRK_T && r <= 1.30 * TRK_T) { hBg[b] += 1; sBg += 1; }
  }
  const p = new Float32Array(4096);
  for (let b = 0; b < 4096; b++) { const fg = hFg[b] / (sFg || 1), bg = hBg[b] / (sBg || 1); p[b] = (fg + 0.0004) / (fg + 1.4 * bg + 0.0008); }
  let mFg = 0, mBg = 0;
  for (let b = 0; b < 4096; b++) { mFg += (hFg[b] / (sFg || 1)) * p[b]; mBg += (hBg[b] / (sBg || 1)) * p[b]; }
  return {p, disc: clamp(mFg - mBg, 0, 1)};
}
function makeTpl(feats, bins, n, ox, oy, pMap, disc) {
  const M = n * n, rel = new Float32Array(TRK_M), floor = clamp(0.34 - 0.55 * disc, 0.05, 0.34);
  let rSum = 0;
  for (let j = 0; j < TRK_T; j++) for (let i = 0; i < TRK_T; i++) {
    const tk = j * TRK_T + i, pv = pMap[bins[(oy + j) * n + ox + i]];
    const w = TRK_HANN[tk] * (floor + (1 - floor) * pv * (disc > 0.25 ? pv : 1));
    rel[tk] = w; rSum += w;
  }
  for (let k = 0; k < TRK_M; k++) rel[k] /= rSum || 1;
  const tpl = new Float32Array(4 * TRK_M);
  for (let c = 0; c < 4; c++) {
    const base = c * M, tBase = c * TRK_M; let mu = 0, va = 0;
    for (let j = 0; j < TRK_T; j++) { const row = base + (oy + j) * n + ox, tr = j * TRK_T; for (let i = 0; i < TRK_T; i++) mu += feats[row + i] * rel[tr + i]; }
    for (let j = 0; j < TRK_T; j++) { const row = base + (oy + j) * n + ox, tr = j * TRK_T; for (let i = 0; i < TRK_T; i++) { const d = feats[row + i] - mu; va += d * d * rel[tr + i]; } }
    const inv = 1 / Math.sqrt(Math.max(va, 4.0)), wc = TRK_WCH[c];
    for (let j = 0; j < TRK_T; j++) { const row = base + (oy + j) * n + ox, tr = j * TRK_T; for (let i = 0; i < TRK_T; i++) tpl[tBase + tr + i] = (feats[row + i] - mu) * inv * Math.sqrt(rel[tr + i] * wc); }
  }
  return {tpl, rel};
}
function initTrackerState(px, yaw, pitch, radDeg, R) {
  const rad = radDeg || estimateRadDeg(px, yaw, pitch, R), step = clamp(rad / 8.5, 0.17, 0.48) * D2R;
  const S0 = TRK_S, N0 = TRK_T + 2 * S0, win0 = sampleRGB(px, yaw, pitch, step, N0, R);
  const cm = buildColorModel(win0, N0), bf = extractBinsAndFeats(win0, N0);
  const t0 = makeTpl(bf.feats, bf.bins, N0, S0, S0, cm.p, cm.disc);
  return {step, rad, disc: cm.disc, p0: cm.p, pA: new Float32Array(cm.p), tpl0: t0.tpl, rel0: t0.rel, tplA: new Float32Array(t0.tpl), relA: new Float32Array(t0.rel)};
}
function evalTrackerWindow(rgb, Srad, st) {
  const n = TRK_T + 2 * Srad, M = n * n, G = 2 * Srad + 1, {feats, bins} = extractBinsAndFeats(rgb, n);
  const fgProb = new Float32Array(M), relMix = new Float32Array(TRK_M), wSqrt = new Float32Array(4 * TRK_M);
  for (let k = 0; k < M; k++) fgProb[k] = 0.55 * st.p0[bins[k]] + 0.45 * st.pA[bins[k]];
  for (let k = 0; k < TRK_M; k++) {
    const r = 0.5 * (st.rel0[k] + st.relA[k]); relMix[k] = r;
    for (let c = 0; c < 4; c++) wSqrt[c * TRK_M + k] = Math.sqrt(r * TRK_WCH[c]);
  }
  const resp = new Float32Array(G * G).fill(-9), s0Map = new Float32Array(G * G).fill(-9), colMap = new Float32Array(G * G).fill(-9);
  // A match is measured against what the two pictures have to offer.  A channel without contrast (the colour
  // channels of trees in mist) carries no weight in either, and without this division it only capped the score:
  // a perfect match of a grey thing came out at 0.5, and such things were given up after a few seconds.
  let e0 = 0, eA = 0;
  for (let i = 0; i < 4 * TRK_M; i++) { e0 += st.tpl0[i] * st.tpl0[i]; eA += st.tplA[i] * st.tplA[i]; }
  e0 = Math.max(e0, 0.08); eA = Math.max(eA, 0.08);
  const scoreAt = (ox, oy) => {
    const idx = oy * G + ox; if (resp[idx] > -8) return resp[idx];
    let s0 = 0, sA = 0, eW = 0;
    for (let c = 0; c < 4; c++) {
      const base = c * M, tBase = c * TRK_M; let mu = 0, va = 0;
      for (let j = 0; j < TRK_T; j++) { const row = base + (oy + j) * n + ox, tr = j * TRK_T; for (let i = 0; i < TRK_T; i++) mu += feats[row + i] * relMix[tr + i]; }
      for (let j = 0; j < TRK_T; j++) { const row = base + (oy + j) * n + ox, tr = j * TRK_T; for (let i = 0; i < TRK_T; i++) { const d = feats[row + i] - mu; va += d * d * relMix[tr + i]; } }
      const inv = 1 / Math.sqrt(Math.max(va, 4.0));
      eW += TRK_WCH[c] * va / Math.max(va, 4.0);
      for (let j = 0; j < TRK_T; j++) {
        const row = base + (oy + j) * n + ox, tr = j * TRK_T;
        for (let i = 0; i < TRK_T; i++) {
          const ns = (feats[row + i] - mu) * inv * wSqrt[tBase + tr + i], ti = tBase + tr + i;
          s0 += st.tpl0[ti] * ns; sA += st.tplA[ti] * ns;
        }
      }
    }
    eW = Math.max(eW, 0.08); s0 /= Math.sqrt(e0 * eW); sA /= Math.sqrt(eA * eW);
    let cIn = 0, cOut = 0;
    for (let j = 0; j < TRK_T; j++) {
      const row = (oy + j) * n + ox, tr = j * TRK_T;
      for (let i = 0; i < TRK_T; i++) { const fp = fgProb[row + i]; cIn += fp * TRK_DIN[tr + i]; cOut += fp * TRK_DOUT[tr + i]; }
    }
    const scCol = cIn - 0.65 * cOut, sc = 0.42 * s0 + 0.34 * sA + 0.24 * (2 * scCol - 0.15);
    s0Map[idx] = s0; colMap[idx] = scCol; resp[idx] = sc;
    return sc;
  };
  // Coarse stride-2 pass + exact 1-px refinement around top 4 modes
  const seeds = [];
  for (let oy = 0; oy < G; oy += 2) for (let ox = 0; ox < G; ox += 2) seeds.push([scoreAt(ox, oy), ox, oy]);
  seeds.sort((a, b) => b[0] - a[0]);
  const modes = [];
  for (const s of seeds) {
    if (modes.every(m => Math.abs(m[1] - s[1]) > 4 || Math.abs(m[2] - s[2]) > 4)) { modes.push(s); if (modes.length >= 4) break; }
  }
  for (const [, mx, my] of modes) {
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      const ox = mx + dx, oy = my + dy; if (ox >= 0 && ox < G && oy >= 0 && oy < G) scoreAt(ox, oy);
    }
  }
  return {resp, s0Map, colMap, feats, bins, n, G, scoreAt};
}
function offsetToYP(yaw, pitch, stepRad, bx, by) {
  const f = ypDir(yaw, pitch), y0 = yaw * D2R, rt = [Math.cos(y0), 0, -Math.sin(y0)];
  const up = [f[1] * rt[2] - f[2] * rt[1], f[2] * rt[0] - f[0] * rt[2], f[0] * rt[1] - f[1] * rt[0]];
  const x = bx * stepRad, y = -by * stepRad;
  return dirYP([f[0] + x * rt[0] + y * up[0], f[1] + x * rt[1] + y * up[1], f[2] + x * rt[2] + y * up[2]]);
}
function subpixelPeak(ev, ox, oy, Srad) {
  const {G, scoreAt} = ev; let dx = 0, dy = 0;
  if (ox > 0 && ox < G - 1) {
    const l = scoreAt(ox - 1, oy), c = scoreAt(ox, oy), r = scoreAt(ox + 1, oy), den = l - 2 * c + r;
    if (den < -1e-5) dx = clamp(0.5 * (l - r) / den, -0.5, 0.5);
  }
  if (oy > 0 && oy < G - 1) {
    const u = scoreAt(ox, oy - 1), c = scoreAt(ox, oy), d = scoreAt(ox, oy + 1), den = u - 2 * c + d;
    if (den < -1e-5) dy = clamp(0.5 * (u - d) / den, -0.5, 0.5);
  }
  let slSum = 0, slSq = 0, slN = 0;
  for (let y = 0; y < G; y += 2) for (let x = 0; x < G; x += 2) if (Math.abs(x - ox) > 5 || Math.abs(y - oy) > 5) {
    const v = ev.resp[y * G + x]; if (v > -8) { slSum += v; slSq += v * v; slN++; }
  }
  const mu = slSum / (slN || 1), sd = Math.sqrt(Math.max(1e-6, slSq / (slN || 1) - mu * mu));
  return {bx: (ox - Srad) + dx, by: (oy - Srad) + dy, psr: (ev.resp[oy * G + ox] - mu) / sd};
}
function updateAdaptiveModel(st, ev, ox, oy, rgbWin, rate, doHist) {
  const pMix = new Float32Array(4096); for (let b = 0; b < 4096; b++) pMix[b] = 0.5 * (st.p0[b] + st.pA[b]);
  const cur = makeTpl(ev.feats, ev.bins, ev.n, ox, oy, pMix, st.disc);
  for (let i = 0; i < st.tplA.length; i++) st.tplA[i] = (1 - rate) * st.tplA[i] + rate * cur.tpl[i];
  for (let i = 0; i < st.relA.length; i++) st.relA[i] = (1 - rate) * st.relA[i] + rate * cur.rel[i];
  if (doHist) { const cm = buildColorModel(rgbWin, ev.n); for (let b = 0; b < 4096; b++) st.pA[b] = 0.94 * st.pA[b] + 0.06 * cm.p[b]; }
}

// "Mark one myself": a click on a thing makes it an object -- and draws its outline at once (shapeAt): the outline
// the finder has for whatever lies there, under any name and from 0.05 (its outlines are good where its names are
// not), and where it has none the thing is cut out by its colours against what is around it (GrabCut on the editor's
// side, started from a box around the click of the size the picture tracker would take).  Then, until "Done", a
// click adds what is missing and Alt-click (or the right button) takes away what does not belong: the cut is made
// again from the outline as it is, with every point given so far as a point that is, or is not, part of the thing.
let shaping = null;                      // {o, t, add: [[yaw, pitch], ...], drop: [...], busy}
const SHAPE_HINT = ' Click it to add what is missing, Alt-click to take away what does not belong; "Done" when it is right.';
function markObject(e) {                 // a click in pick mode: a new object where the picture was clicked
  const t = now(), yp = dirYP(pointerDir(e, viewAt(t)));
  let rad = 4.0; if (grabFrame()) rad = estimateRadDeg(fpx, yp[0], yp[1], rotAt(shownT()));
  const o = {name: 'Object ' + (objects.length + 1), note: '', rad, points: [[+t.toFixed(3), +yp[0].toFixed(2), +yp[1].toFixed(2)]]};
  objects.push(o);
  setPick(false); setDirty(true); buildObjects();
  shapeAt(o, t, yp);
}
async function cutShape(t, c, fov, how) {  // GrabCut in a view around c: how = {rect} or {rings}, with add / drop points -> outlines in the world, or null
  const FS = FIN_NEAR_PX, body = new Uint8Array(FS * FS * 4);
  ensureDetTargets(); const tg = finTargets[FS] || (finTargets[FS] = mkTarget(FS, FS));
  drawTile(tg, 'screen', t, c[0], clamp(c[1], -82, 82), fov); gl.readPixels(0, 0, FS, FS, gl.RGBA, gl.UNSIGNED_BYTE, body);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); bindTex(0, tex); gl.viewport(0, 0, cv.width, cv.height);
  const tb = tileBoxes(c[0], clamp(c[1], -82, 82), fov), ref = tb.add('x', 1, 0, 0, 10, 10), V = ref.V, hw = ref.hw;
  const toTile = yp => { const w = ypDir(yp[0], yp[1]), pz = V[2] * w[0] + V[5] * w[1] + V[8] * w[2]; if (pz <= 0.05) return null; return [+(((V[0] * w[0] + V[3] * w[1] + V[6] * w[2]) / pz / hw + 1) * 0.5).toFixed(4), +((1 - (V[1] * w[0] + V[4] * w[1] + V[7] * w[2]) / pz / hw) * 0.5).toFixed(4)]; };
  const q = {add: (how.add || []).map(toTile).filter(Boolean), drop: (how.drop || []).map(toTile).filter(Boolean)};
  if (how.rings) q.rings = how.rings.map(r => r.map(toTile).filter(Boolean)).filter(r => r.length >= 3); else q.rect = how.rect;
  const r = await fetch(`/api/cut?size=${FS}&flip=1&q=${encodeURIComponent(JSON.stringify(q))}`, {method: 'POST', headers: {'X-Look360': '1', 'Content-Type': 'application/octet-stream'}, body});
  const j = await r.json().catch(() => ({})); if (!r.ok || !j.rings) return null;
  return j.rings.map(ring => ring.map(pt => { const yp = dirYP(tb.toW(pt[0] * DET_SZ, pt[1] * DET_SZ)); return [+yp[0].toFixed(2), +yp[1].toFixed(2)]; }));
}
function setOutline(o, t, rings, box) {    // an object's outline at t, by hand: its size, and where it is
  const big = rings.slice().sort((p, q) => lineArea(q) - lineArea(p)), b = lineBox(big);
  o.outlines = (o.outlines || []).filter(x => Math.abs(x.t - t) > 0.04).concat({t: +t.toFixed(3), pts: big[0], more: big.slice(1), w: +b.w.toFixed(1), h: +b.h.toFixed(1), key: 1, hand: 1}).sort((x, y) => x.t - y.t);
  o.rad = clamp(0.55 * Math.sqrt(b.w * b.h), 2.6, 10);
  if (box) { if (DET_LABELS[box.cls] && box.sc >= 0.5) { o.cls = box.cls; o.shape = false; } else o.shape = true; }
  const pt = [+t.toFixed(3), +b.c[0].toFixed(2), +(o.cls === 'person' ? b.c[1] + 0.1 * b.h : b.c[1]).toFixed(2)], k = o.points.findIndex(q => Math.abs(q[0] - t) < 0.04);
  if (k >= 0) o.points[k] = pt; else { o.points.push(pt); o.points.sort((p1, p2) => p1[0] - p2[0]); }
  o.traced = null; o.plain = null; o.noOutline = []; setDirty(true); buildObjects();
}
async function shapeAt(o, t, yp) {
  if (!S.finder || !gl || !rot || batchJob) return;
  const line = $('ostat'); line.textContent = finderLoading() + `drawing the outline of "${o.name}" ...`;
  let rings = null, box = null;
  try {
    const fin = S.finder.available ? await ensureFinder() : false;
    if (fin && objects.includes(o)) {
      const sets = await findTiles('screen', shownT(), [clamp(8 * o.rad, 20, 50), 90].map(f => [yp[0], clamp(yp[1], -82, 82), f]), FIN_NEAR_PX, 0.05);
      // of the outlines the place lies in: the surest, and rather a small one than a large one (the thing, not what it stands in)
      const cs = [].concat(...sets).filter(h => h.poly && lineHas(h.poly, yp) && !(h.x < 6 || h.y < 6 || h.x + h.bw > DET_SZ - 6 || h.y + h.bh > DET_SZ - 6));
      if (cs.length) { const a0 = Math.min(...cs.map(h => h.angW * h.angH)), worth = h => h.sc - 0.3 * Math.log(h.angW * h.angH / a0); cs.sort((p, q) => worth(q) - worth(p)); box = cs[0]; rings = [box.poly]; }
    }
    if (!rings && objects.includes(o)) {   // nothing the finder draws a line around: cut out by its colours
      const fov = clamp(9 * o.rad, 16, 70), k = clamp(2.2 * o.rad / fov, 0.08, 0.45);
      rings = await cutShape(shownT(), yp, fov, {rect: [0.5 - k, 0.5 - k, 0.5 + k, 0.5 + k], add: [yp]});
    }
  } catch (err) { rings = null; }
  if (!objects.includes(o)) return;
  if (!rings) { line.textContent = `"${o.name}" is marked. No outline could be drawn around it here` + (S.finder.available ? '.' : ' (that needs the finder on the editor\'s side).'); return; }
  setOutline(o, t, rings, box || {cls: '', sc: 0});
  shaping = {o, t, add: [], drop: [], busy: false};
  cv.classList.add('pick'); $('opick').className = 'on'; $('opick').textContent = 'Done';
  line.textContent = `"${o.name}" is outlined.` + SHAPE_HINT;
}
function endShaping(msg) {
  if (!shaping) return;
  shaping = null; cv.classList.toggle('pick', pickMode); $('opick').className = pickMode ? 'on' : ''; $('opick').textContent = pickMode ? 'Now click it in the picture' : 'Mark one myself';
  if (msg !== undefined) $('ostat').textContent = msg;
}
async function refineClick(e) {
  const s = shaping; if (!s || s.busy) return;
  const cur = (s.o.outlines || []).find(x => Math.abs(x.t - s.t) < 0.04);
  if (!cur || !objects.includes(s.o) || !video.paused || Math.abs(now() - s.t) > 0.05) { endShaping(); return; }
  const yp = dirYP(pointerDir(e, viewAt(now()))), take = e.altKey || e.ctrlKey || e.button === 2;
  (take ? s.drop : s.add).push(yp);
  const rings = [cur.pts].concat(cur.more || []), b = lineBox(rings), far = angDistDeg(b.c[0], b.c[1], yp[0], yp[1]);
  s.busy = true; $('ostat').textContent = take ? 'taking that away ...' : 'adding that ...';
  try {
    const got = await cutShape(shownT(), b.c, clamp(2.8 * Math.max(b.w, b.h, 1.3 * far), 14, 100), {rings, add: s.add, drop: s.drop}).catch(() => null);
    if (shaping !== s) return;
    if (got) { setOutline(s.o, s.t, got, null); $('ostat').textContent = (take ? 'Taken away.' : 'Added.') + SHAPE_HINT; }
    else { (take ? s.drop : s.add).pop(); $('ostat').textContent = 'That left nothing of it, or the outline could not be cut here; it stays as it was.' + SHAPE_HINT; }
  } finally { s.busy = false; }
}
function setPick(on) { pickMode = on; cv.classList.toggle('pick', on); $('opick').className = on ? 'on' : ''; $('opick').textContent = on ? 'Now click it in the picture' : 'Mark one myself'; }
$('opick').onclick = () => { if (shaping) { endShaping('The outline is kept. "track shot" or "follow" takes it from here.'); return; } if (video && !video.paused) video.pause(); setPick(!pickMode); };
cv.addEventListener('contextmenu', e => { if (shaping) e.preventDefault(); });
function setBusyUI(on, label) {
  $('ostop').style.display = on ? '' : 'none';
  if (label) $('ostop').textContent = label;
  $('osuggest').disabled = $('osuggestshot').disabled = on;
}
function buildObjects() {
  const box = $('olist'); box.innerHTML = '';
  objects.forEach((o, i) => {
    const active = (trk && trk.o === o) || (batchJob && batchJob.o === o);
    const row = document.createElement('div'); row.className = 'ob' + (active ? ' on' : '');
    const q = o.points, t0 = q[0][0], t1 = q[q.length - 1][0];
    const go = () => { video.pause(); const t = now(); seek(t >= t0 && t <= t1 ? t : t0); };
    const im = document.createElement('img'); im.alt = ''; im.title = 'move the playhead to where this was marked'; im.onclick = go;
    const main = document.createElement('div'), l1 = document.createElement('div'), l2 = document.createElement('div'); l1.className = l2.className = 'kl';
    const nm = document.createElement('input'); nm.type = 'text'; nm.value = o.name; nm.title = 'name'; nm.onchange = () => { o.name = nm.value.trim() || o.name; o.suggested = false; setDirty(true); };
    const when = document.createElement('span'); when.className = 'dim'; when.style.whiteSpace = 'nowrap'; when.textContent = t1 - t0 > 0.3 ? `${t0.toFixed(1)}-${t1.toFixed(1)} s` : `${t0.toFixed(1)} s`;
    l1.append(nm, when);
    const mk = (label, tip, fn) => { const b = document.createElement('button'); b.textContent = label; b.title = tip; b.onclick = fn; return b; };
    l2.append(mk('go', 'move the playhead to where this was marked', go),
              mk('aim', 'point the camera at it at the playhead (adds a keyframe there)', () => aimAt(o)),
              mk('follow', 'play, and keep the camera on it live from the playhead on', () => startFollow(o)),
              mk('track shot', 'put the camera on it for the whole shot: its path is worked out (or taken, if it is known already) and written as keyframes', () => trackAcrossShot(o)),
              mk('x', o.suggested ? 'remove this suggestion; that place of the camera\'s own picture is not suggested again' : 'remove this object', () => {
                if (trk && trk.o === o) stopFollow('Stopped.');
                if (batchJob && batchJob.o === o) batchJob.stop = true;
                if (o.suggested && rot) { const w = ypDir(q[0][1], q[0][2]), Rm = rotAt(q[0][0]); skipCam.push([Rm[0] * w[0] + Rm[1] * w[1] + Rm[2] * w[2], Rm[3] * w[0] + Rm[4] * w[1] + Rm[5] * w[2], Rm[6] * w[0] + Rm[7] * w[1] + Rm[8] * w[2]]); skipNote(); }
                objects.splice(i, 1); setDirty(true); buildObjects(); }));
    main.append(l1, l2);
    if (o.note) { const nt = document.createElement('div'); nt.className = 'dim'; nt.style.fontSize = '11px'; nt.textContent = o.note; main.append(nt); }
    row.append(im, main); box.append(row);
  });
  queueThumbs();
}
function aimAt(o) {
  const sh = shot(), at = objectAt(o, now());
  if (!sh || !at) { say('The playhead is not where this object was marked: press "go" first.'); return; }
  video.pause();
  const before = snapshot(), k = keyAt(now(), true); if (k < 0) return;
  undoStack.push(before); if (undoStack.length > 200) undoStack.shift(); redoStack = []; setDirty(true);
  const kf = sh.keyframes[k]; kf[1] += wrap180(at[0] - kf[1]); kf[2] = clamp(at[1], -89, 89); selK = k; refresh();
}
// "follow": the video plays and the camera stays on a thing.  People, animals and vehicles are followed along the path
// the finder's boxes give them through the shot (tracePath: there at once after "Find everyone" or "track shot", a
// look through the shot of 15-20 s else): the place at every moment is then known before the video plays, and no
// picture has to be matched.  Following by the picture alone (followByPicture: what the finder has no name for) was
// what a person got too, and it slid off: a woman walking in front of the camera, marked on her back, was followed at
// her feet after 5 s, on the ground beside her after 9 s (8.5 degrees from her in the middle, 21 at worst), and the
// outline asked for at that place was the ground's, the holder's, or a rectangle around both.
async function startFollow(o) {
  if (batchJob) return;
  const sh = shot(), t = now(), at = objectAt(o, t);
  if (!sh || !at) { say('The playhead is not where this object was marked: press "go" first.'); return; }
  if (trk) stopFollow();
  const key = shotKey(sh), inShot = o.points.filter(p => p[0] >= sh.start - 1e-3 && p[0] <= sh.end + 1e-3);
  if (!(o.traced === key && inShot.length >= 3) && o.plain !== key) {
    const got = await tracePath(o, sh, [t, at[0], at[1]], 'Stop');
    if (got === false) return;
    if (got) keepPath(o, key, got); else o.plain = key;       // nothing the finder has a name for: by its picture, and not asked again
    if (now() !== t) { seek(t); await new Promise(r => setTimeout(r, 60)); }
  }
  if (o.traced === key && objectAt(o, t)) return followAlong(o, sh, t);
  followByPicture(o);
}
// The place of an object on its path, evened out over 0.8 s: what the camera is aimed at (the path has a corner at
// every key frame, and a walker's box bobs).
function calmAt(o, t) {
  const c = objectAt(o, t); if (!c) return null;
  let sy = 0, sp = 0, n = 0;
  for (let k = -2; k <= 2; k++) { const w = objectAt(o, t + 0.2 * k); if (w) { sy += wrap180(w[0] - c[0]); sp += w[1]; n++; } }
  return [wrap180(c[0] + sy / n), sp / n];
}
function followAlong(o, sh, t) {
  const at = objectAt(o, t), sm = calmAt(o, t), last = o.points.filter(p => p[0] <= sh.end + 1e-3).pop();
  if (freeLook) setLook(false);
  video.play();
  if (!startRec()) { video.pause(); return; }
  rec.pointer = true; rec.moved = true;
  linesAhead(o, sh);
  trk = {o, path: true, end: last ? last[0] : sh.end, st: null, yaw: at[0], pitch: at[1], cy: sm[0], vyaw: 0, vpitch: 0, psr: 5, doubt: false, turned: 0, cam0: rec.yaw, off: [wrap180(rec.yaw - sm[0]), rec.pitch - sm[1]],
         t0: t, last: t, low: 0, tick: 0, score: 1, pts: [[+t.toFixed(3), +at[0].toFixed(2), +at[1].toFixed(2)]]};
  setBusyUI(true, 'Stop following'); $('mode').textContent = 'following "' + o.name + '": the view is recorded until it stops'; buildObjects();
}
function followByPicture(o) {
  if (batchJob) return;
  const sh = shot(), t = now(), at = objectAt(o, t);
  if (!sh || !at) { say('The playhead is not where this object was marked: press "go" first.'); return; }
  if (trk) stopFollow();
  if (freeLook) setLook(false);
  if (!grabFrame()) { say('No frame on screen yet.'); return; }
  const st = initTrackerState(fpx, at[0], at[1], o.rad, rotAt(shownT()));
  video.play();
  if (!startRec()) { video.pause(); return; }
  rec.pointer = true; rec.moved = true;
  trk = {o, st, yaw: at[0], pitch: at[1], vyaw: 0, vpitch: 0, psr: 5, doubt: false, turned: 0, cam0: rec.yaw, off: [wrap180(rec.yaw - at[0]), rec.pitch - at[1]],
         t0: t, last: t, low: 0, tick: 0, score: 1, pts: [[+t.toFixed(3), +at[0].toFixed(2), +at[1].toFixed(2)]]};
  setBusyUI(true, 'Stop following'); $('mode').textContent = 'following "' + o.name + '": the view is recorded until it stops'; buildObjects();
}
function stopFollow(why) {
  const t = trk; trk = null; if (!t) return;
  setBusyUI(false);
  if (t.pts.length > 1) {                // the object's path over the followed stretch replaces what it had there
    const a = t.pts[0][0], b = t.pts[t.pts.length - 1][0];
    t.o.points = t.o.points.filter(q => q[0] < a - 1e-3 || q[0] > b + 1e-3).concat(t.pts).sort((p1, p2) => p1[0] - p2[0]); t.o.suggested = false;
  }
  if (rec) rec.pointer = false;          // the steering recorder writes the keyframes
  video.pause(); setDirty(true); buildObjects();
  $('ostat').textContent = why || '';
}
$('ostop').onclick = () => { if (trk) stopFollow('Stopped.'); if (batchJob) batchJob.stop = true; };
function trackTick(t) {
  if (!trk) return;
  const sh = shot();
  if (!rec || !sh || video.paused || t >= sh.end - 0.06) { stopFollow(!rec || video.paused ? 'Stopped.' : 'Followed to the end of the shot.'); return; }
  if (trk.path) {                        // along the path the finder's boxes gave: the place is known, nothing is searched for
    if (t <= trk.last + 1e-4 || video.seeking) return;
    const at = t <= trk.end + 0.3 ? objectAt(trk.o, t) : null, sm = at && calmAt(trk.o, t);
    if (!at) { stopFollow(`Followed "${trk.o.name}" to ${trk.end.toFixed(1)} s, where it was last seen.`); return; }
    trk.last = t; trk.tick++; trk.yaw = at[0]; trk.pitch = at[1];
    trk.turned += wrap180(sm[0] - trk.cy); trk.cy = sm[0];
    const u = clamp((t - trk.t0) / 1.5, 0, 1), keep = $('ocentre').checked ? 1 - u * u * (3 - 2 * u) : 1;
    rec.yaw = trk.cam0 - trk.off[0] + trk.turned + trk.off[0] * keep; rec.pitch = clamp(sm[1] + trk.off[1] * keep, -89, 89); rec.moved = true;
    $('ostat').textContent = `following "${trk.o.name}" along its path through the shot`;
    return;
  }
  if (t <= trk.last + 1e-4 || video.seeking || !grabFrame()) return;
  const dt = clamp(t - trk.last, 1 / 120, 0.5); trk.last = t; trk.tick++;
  const R = rotAt(t), st = trk.st, Srad = trk.low > 2 ? Math.min(24, TRK_S + trk.low * 2) : TRK_S;
  const pyaw = trk.yaw + clamp(trk.vyaw * dt, -5, 5), ppitch = clamp(trk.pitch + clamp(trk.vpitch * dt, -4, 4), -87, 87);
  const win = sampleRGB(fpx, pyaw, ppitch, st.step, TRK_T + 2 * Srad, R), ev = evalTrackerWindow(win, Srad, st), G = ev.G;
  const pen = trk.low > 0 ? 0.00018 : 0.00045;
  let best = -9, ox = Srad, oy = Srad;
  for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
    const sc = ev.resp[y * G + x]; if (sc <= -8) continue;
    const v = sc - pen * ((x - Srad) * (x - Srad) + (y - Srad) * (y - Srad));
    if (v > best) { best = v; ox = x; oy = y; }
  }
  const raw = ev.resp[oy * G + ox], raw0 = ev.s0Map[oy * G + ox], scCol = ev.colMap[oy * G + ox];
  const {bx, by, psr} = subpixelPeak(ev, ox, oy, Srad);
  trk.score = raw;
  const colOk = st.disc < 0.22 || scCol > (trk.low > 0 ? 0.07 : -0.02);
  // the match is no better than what lies around it for a while: this is no longer the object (see TRK_PSR_MIN)
  trk.psr += (psr - trk.psr) * (1 - Math.exp(-dt / 1.5));
  if (trk.psr < TRK_PSR_MIN) trk.doubt = true; else if (psr >= TRK_PSR_BACK) trk.doubt = false;
  if (raw < 0.33 || raw0 < 0.22 || !colOk || trk.doubt || (trk.low > 0 && raw0 < 0.36)) {
    trk.vyaw *= 0.88; trk.vpitch *= 0.88;
    const dy = wrap180(pyaw - trk.yaw); trk.turned += dy; trk.yaw = pyaw; trk.pitch = ppitch;
    if (++trk.low > 34) { stopFollow('Lost "' + trk.o.name + '" at ' + t.toFixed(1) + ' s (it left the picture or stayed covered).'); return; }
  } else {
    const yp = offsetToYP(pyaw, ppitch, st.step, bx, by), dy = wrap180(yp[0] - trk.yaw), dp = yp[1] - trk.pitch;
    trk.vyaw = trk.low > 0 ? 0 : 0.78 * trk.vyaw + 0.22 * (dy / dt);
    trk.vpitch = trk.low > 0 ? 0 : 0.78 * trk.vpitch + 0.22 * (dp / dt);
    trk.low = 0; trk.turned += dy; trk.yaw = yp[0]; trk.pitch = yp[1];
    if (trk.tick % 6 === 0 && raw > 0.50 && psr > 2.8) {
      for (const sf of [0.91, 1.09]) {
        const cand = clamp(st.step * sf, 0.16 * D2R, 0.55 * D2R);
        const ws = sampleRGB(fpx, trk.yaw, trk.pitch, cand, TRK_T + 2, R), es = evalTrackerWindow(ws, 1, st);
        if (es.scoreAt(1, 1) - 0.012 > raw) { st.step = 0.75 * st.step + 0.25 * cand; break; }
      }
    }
    if (raw > 0.52 && raw0 > 0.34 && psr > 2.8) updateAdaptiveModel(st, ev, ox, oy, win, 0.03, trk.tick % 6 === 0);
  }
  const u = clamp((t - trk.t0) / 1.5, 0, 1), keep = $('ocentre').checked ? 1 - u * u * (3 - 2 * u) : 1;
  rec.yaw = trk.cam0 - trk.off[0] + trk.turned + trk.off[0] * keep; rec.pitch = clamp(trk.pitch + trk.off[1] * keep, -89, 89); rec.moved = true;
  if (trk.low === 0 && t - trk.pts[trk.pts.length - 1][0] >= 0.22) trk.pts.push([+t.toFixed(3), +trk.yaw.toFixed(2), +trk.pitch.toFixed(2)]);
  $('ostat').textContent = trk.low ? `following "${trk.o.name}": coasting through occlusion ...` : `following "${trk.o.name}": match ${(100 * clamp(raw, 0, 1)).toFixed(0)}%`;
}
// The outline of an object at time t: the nearest one it has in time (within half a second), moved along with the
// object.  Outlines come from the finder's masks -- one per sighting where an object was followed through a shot,
// and one for the frame on screen whenever the picture stands still (wantOutlines).  They live in the page for the
// session; the plan holds an object's name, note and points.
function outlineAt(o, t, at) {          // -> the outline's corners; with .more, further pieces of it (an outline made by hand may have several)
  const ls = o.outlines; if (!ls || !ls.length) return null;
  let best = ls[0]; for (const x of ls) if (Math.abs(x.t - t) < Math.abs(best.t - t)) best = x;
  if (Math.abs(best.t - t) > 0.5) return null;
  const a = at || objectAt(o, t), b = best.at || objectAt(o, best.t), dy = a && b ? wrap180(a[0] - b[0]) : 0, dp = a && b ? a[1] - b[1] : 0;
  const move = ring => ring.map(q => [q[0] + dy, clamp(q[1] + dp, -89.9, 89.9)]), out = move(best.pts);
  if (best.more && best.more.length) out.more = best.more.map(move);
  return out;
}
// How well an outline lies on a person while the video plays is a matter of how old it is.  Measured on a woman
// walking next to a camera that is itself in motion (she crosses a third of her width in 0.2 s), as the overlap
// (intersection over union) of the outline on screen with the outline of that very frame: an answer of the finder is
// of a frame 0.10 s back when it comes (0.13 s for nine in ten) and stays until the next (6.9 answers a second of
// playing) -- 68% in the middle, the worst tenth under 57%.  An outline not more than 0.07 s from the frame on
// screen: 87%, the worst tenth under 76%.  With the outlines of the key frames alone (0.67 s apart): 54%.
//   What did not help: moving the newest outline on by how fast the thing moved between the last two answers (the
// middles of their outlines: 66%, the worst tenth under 50%; a middle jumps when an outline is cut or a leg comes
// into it); half of that and half the path's movement (69%).  And finding the patch of picture under the box again
// in every frame on screen (the picture tracker's matching, started on the frame the finder looked at): where it
// ran the outline sat on the person, but it took 26 ms of every frame on the development machine -- 12 ms to read
// the frame back, also where only a part of it was asked for, 13 ms to match over +-8 samples --, the page fell to
// 15 frames a second and the finder's answers waited 110 ms to be taken instead of 30.
//   So the outlines are made before the frames are on screen (linesAhead): for the object the camera was put on,
// every fourth frame of the preview from the playhead on, each asked about once, at about the pace the video plays.
// The video then finds an outline within 0.07 s of every frame, and the finder is only asked about the frame on
// screen where that pass has not got to yet.
const LINE_STEP = 4;                     // frames from one outline made ahead to the next
let lineJob = null, aheadTex = null;
async function linesAhead(o, sh) {
  if (finderOn !== true || !rot || !gl) return;                // with the finder, once it is in use (never fetched for this)
  const key = shotKey(sh);
  if (lineJob && !lineJob.stop && lineJob.o === o && lineJob.key === key) return;
  if (lineJob) lineJob.stop = true;
  const job = lineJob = {o, key, stop: false, made: 0, none: 0, late: 0, pos: -1, ms: {fetch: 0, parts: 0, decode: 0, wait: 0, ask: 0}}, step = LINE_STEP / S.fps, tick = ms => new Promise(r => setTimeout(r, ms || 0));
  const inShot = () => o.points.filter(q => q[0] >= sh.start - 1e-3 && q[0] <= sh.end + 1e-3);
  const has = t => (o.outlines || []).some(x => Math.abs(x.t - t) < 0.5 * step) || (o.noLine || []).some(x => Math.abs(x - t) < 0.5 * step);
  const alive = () => !job.stop && objects.includes(o) && o.traced === key && shotKey(sh) === key;
  // (a look through a shot has the finder and its own frames; and one question to the finder at a time)
  const free = async () => { while (alive() && (batchJob || liveAsk.busy)) await tick(15); return alive(); };
  const PART = Math.round(6 / step), parts = new Map();
  const part = (a, k0, k1) => {
    const id = `${k0}-${k1}`; let pr = parts.get(id);
    if (!pr) { pr = fetchProxyFrames(`t0=${(a + k0 * step).toFixed(4)}&t1=${(a + k1 * step + 0.5 / S.fps).toFixed(4)}&fps=${(S.fps / LINE_STEP).toFixed(3)}&w=1664`).catch(() => []); parts.set(id, pr); if (parts.size > 3) parts.delete(parts.keys().next().value); }
    return pr;
  };
  try {
    while (alive()) {
      const q = inShot(); if (q.length < 3) break;
      const a = q[0][0], b = q[q.length - 1][0], n = Math.floor((b - a) / step);
      // the next stretch that has none: from a little ahead of the playhead on, then from the beginning
      const from = clamp(Math.ceil((now() + (video.paused ? 0 : 0.6) - a) / step), 0, n);
      let k0 = -1; for (let k = from; k <= n && k0 < 0; k++) if (!has(a + k * step)) k0 = k;
      for (let k = 0; k < from && k0 < 0; k++) if (!has(a + k * step)) k0 = k;
      if (k0 < 0) break;
      // six seconds of frames a request (each request starts ffmpeg: 0.7 s -- asked for in pieces between the outlines
      // that were there already, 28 requests took 19 of the 24 s a shot played), and the next six while these are looked at
      const k1 = Math.min(n, k0 + PART - 1), ahead = k0 >= from, c0 = performance.now();
      const es = await part(a, k0, k1);
      if (k1 < n) part(a, k1 + 1, Math.min(n, k1 + PART));
      job.ms.fetch += performance.now() - c0; job.ms.parts++; window.lineStat = job;
      if (!es.length) { (o.noLine = o.noLine || []).push(a + k0 * step); continue; }
      let skipped = 0;
      for (const e of es) {
        if (!alive()) return;
        // while the video plays: a frame it has reached is too late for this time through, and is made afterwards
        if (ahead && !video.paused && e.t < now() + 0.15) { skipped++; job.late++; continue; }
        const at = objectAt(o, e.t); if (!at || has(e.t)) continue;
        job.pos = e.t;
        const c1 = performance.now(), bm = await createImageBitmap(new Blob([e.bytes], {type: 'image/jpeg'})).catch(() => null); if (!bm) continue;
        const c2 = performance.now(); job.ms.decode += c2 - c1;
        if (!await free()) { bm.close(); return; }
        const c3 = performance.now(); job.ms.wait += c3 - c2;
        if (!aheadTex) aheadTex = mkTex();
        gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, aheadTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bm); bindTex(0, tex); bm.close();
        liveAsk.busy = true;
        let h = null;
        try { h = ownBox(o, (await findTiles('ahead', e.t, [ownView(o, at, e.t)], FIN_NEAR_PX, DET_HINT))[0], at, e.t); } catch (err) { job.stop = true; } finally { liveAsk.busy = false; }
        job.ms.ask += performance.now() - c3;
        if (h) { keepOutline(o, {t: +e.t.toFixed(3), pts: h.poly, at}); job.made++; } else { (o.noLine = o.noLine || []).push(e.t); job.none++; }
        await tick();
      }
      // the frames that were asked for and did not come are not asked for again
      if (!skipped) for (let k = k0; k <= k1; k++) if (!has(a + k * step)) (o.noLine = o.noLine || []).push(a + k * step);
      job.pos = -1;
    }
  } finally { if (lineJob === job) lineJob = null; }
}
// How large an object is at time t ([width, height] in degrees): the box of its sighting nearest in time, where its
// path came from the finder's boxes (within three seconds); null for something that was only marked.
function sizeAt(o, t) {
  let best = null; for (const x of o.outlines || []) if (x.key && (!best || Math.abs(x.t - t) < Math.abs(best.t - t))) best = x;
  return best && Math.abs(best.t - t) <= 3 ? [best.w, best.h] : null;
}
// Of the boxes the finder gives for a view around an object's place, the object's own: the place lies in it and,
// where the object's size is known, it is of that size -- then also a faint box (from 0.08: seen from above the
// finder is unsure of people, and somebody standing next to them is a surer box of another size or beside the
// place).  Of several the one aimed at nearest to the place.  Without this a followed woman's outline was at times
// the camera holder's, or a rectangle around both.
function ownBox(o, hs, at, t) {
  const w = ypDir(at[0], at[1]), ref = sizeAt(o, t), off = c => Math.acos(clamp(c[0] * w[0] + c[1] * w[1] + c[2] * w[2], -1, 1)) / D2R;
  if (!ref) {
    const worth = h => h.sc - 0.35 * off(h.c) / Math.max(2, 0.5 * h.angH);
    return hs.filter(x => x.poly && x.sc >= 0.2 && inBox(x, w, 0.12)).sort((a, b) => worth(b) - worth(a))[0] || null;
  }
  // the size is known: the box that is aimed at the place (as a path aims at a box: four tenths down) and is as wide
  // and as tall, give or take; the score only has to be there (0.08)
  let best = null, bc = 1e9;
  for (const h of hs) {
    if (!h.poly || h.sc < DET_HINT) continue;
    const cut = h.x < 6 || h.y < 6 || h.x + h.bw > DET_SZ - 6 || h.y + h.bh > DET_SZ - 6;
    const rw = Math.log(Math.max(0.5, h.angW) / Math.max(0.5, ref[0])), rh = Math.log(Math.max(1, h.angH) / Math.max(1, ref[1]));
    if (cut ? Math.max(rw, rh) > 0.5 : Math.max(Math.abs(rw), Math.abs(rh)) > 0.5) continue;
    const d = Math.min(off(h.toW(h.x + 0.5 * h.bw, h.y + 0.4 * h.bh)), off(h.c)); if (d > 0.4 * Math.max(ref[0], ref[1])) continue;
    const c = d / Math.max(2, 0.5 * ref[1]) + Math.abs(rw) + Math.abs(rh) - 0.2 * Math.min(h.sc, 0.5);
    if (c < bc) { bc = c; best = h; }
  }
  return best;
}
const ownView = (o, at, t) => { const ref = sizeAt(o, t); return [at[0], clamp(at[1], -82, 82), ref ? clamp(2.4 * Math.max(ref[0], ref[1]), 22, 100) : clamp(9 * (o.rad || 4), 20, 64)]; };
const outlineAsk = {timer: 0, busy: false, t: -1, since: 0};
function wantOutlines() {                // the picture stands still: ask the finder for the outlines of the objects in this frame
  if (outlineAsk.timer || outlineAsk.busy || !video.paused || video.seeking || batchJob || trk || !rot || !gl || !S.finder) return;
  if (!(finderOn === true || (finderOn === null && S.finder.available && S.finder.ready))) return;      // never fetches the model by itself
  const lacks = t => objects.filter(o => objectAt(o, t) && !(o.outlines || []).some(x => Math.abs(x.t - t) < 0.02) && !(o.noOutline || []).some(x => Math.abs(x - t) < 0.02));      // of this very frame
  if (!lacks(shownT()).length) return;
  // The frame as the camera took it comes a moment after the picture stops, and it is the one to ask about: in the
  // small preview frame somebody far away is not found, and would be noted as having no outline here.
  if (outlineAsk.t !== shownT()) { outlineAsk.t = shownT(); outlineAsk.since = performance.now(); }
  if (fullOK() && !(stillShown() && stillLvl >= 2) && performance.now() - outlineAsk.since < 8000) return;
  outlineAsk.timer = setTimeout(async () => {
    outlineAsk.timer = 0;
    if (!video.paused || video.seeking || batchJob || trk) return;
    outlineAsk.busy = true;
    try {
      if (!await ensureFinder()) return;
      const t = shownT(), need = lacks(t); if (!need.length || !video.paused || batchJob) return;
      const views = need.map(o => ownView(o, objectAt(o, t), t));
      const sets = await findTiles('screen', t, views, FIN_NEAR_PX, DET_HINT);
      need.forEach((o, k) => {
        const at = objectAt(o, t), h = ownBox(o, sets[k], at, t);
        if (h) keepOutline(o, {t: +t.toFixed(3), pts: h.poly, at});
        else (o.noOutline = o.noOutline || []).push(t);
      });
    } catch (e) { /* the finder did not answer: the markers stay circles */ } finally { outlineAsk.busy = false; }
  }, 350);
}
// While the video plays, the outline that is shown is the nearest one the object has, and a path that was followed
// through a shot has one per key frame, every 0.67 s: for somebody walking it is up to a third of a second old, and
// arms and legs are elsewhere by then.  (The user took that for the follow losing its object -- "the boundaries not
// too close to the actual object" -- and asked whether slower playback would help.  The follow itself does not gain
// from it: on a hiker it looked at 24 of 30 frames a second at 1x and at all 30 at 0.5x, and was 1.7 degrees from
// him in the middle and 3.2 at worst either way.)  So while the video plays, the finder is asked for the outlines of
// the frame on screen as fast as it answers, ten times a second at most, for the object that is followed and the
// one other nearest the middle of the picture (while following: only the followed one); what comes back is shown and kept.  These outlines are as old as
// the answer takes, in footage time -- so slower playback does give tighter outlines.
const liveAsk = {busy: false, last: 0};
function keepOutline(o, line) {
  const ls = (o.outlines = (o.outlines || []).filter(x => Math.abs(x.t - line.t) > 0.04));
  ls.push(line); if (ls.length > 1 && ls[ls.length - 2].t > line.t) ls.sort((a, b) => a.t - b.t);
}
function wantLive(t, v) {
  if (liveAsk.busy || video.paused || video.seeking || batchJob || !rot || !gl || !S.finder || performance.now() - liveAsk.last < 100) return;
  if (finderOn !== true) {               // made ready first (never fetched for this); the frame is another one by then
    if (finderOn === null && S.finder.available && S.finder.ready) { liveAsk.busy = true; ensureFinder().finally(() => { liveAsk.busy = false; }); }
    return;
  }
  const who = [];
  for (const o of objects) {
    const live = trk && trk.o === o, at = live ? [trk.yaw, trk.pitch] : objectAt(o, t); if (!at) continue;
    const q = project(ypDir(at[0], at[1]), v); if (!q || Math.abs(q[0]) > 1 || Math.abs(q[1]) > 1) continue;
    if ((o.outlines || []).some(x => Math.abs(x.t - t) < 0.07)) continue;        // made ahead (linesAhead), or the last time through
    if (lineJob && lineJob.o === o && !lineJob.stop && lineJob.pos > t) continue;     // its outlines are being made ahead of the video: the finder is left to that
    who.push({o, at, d: live ? -1 : Math.hypot(q[0], q[1])});
  }
  if (!who.length) return;
  // the fewer are asked about at once, the sooner the answer: only the followed one while following, else two
  who.sort((a, b) => a.d - b.d); who.length = Math.min(who.length, trk ? 1 : 2);
  liveAsk.busy = true; liveAsk.last = performance.now();
  findTiles('screen', t, who.map(c => ownView(c.o, c.at, t)), FIN_NEAR_PX, DET_HINT).then(sets => {
    who.forEach((c, k) => {
      const h = ownBox(c.o, sets[k], c.at, t);
      if (h) keepOutline(c.o, {t: +t.toFixed(3), pts: h.poly, at: c.at});
    });
  }).catch(() => 0).finally(() => { liveAsk.busy = false; });
}
function drawOverlay(t, v) {             // the objects on the picture: their outlines where they are known, a circle else
  const ov = $('ov'), g2 = ov.getContext('2d'), dpr = ov.width / Math.max(1, ov.clientWidth);
  g2.clearRect(0, 0, ov.width, ov.height);
  if (shaping && (!video.paused || Math.abs(now() - shaping.t) > 0.05 || !objects.includes(shaping.o))) endShaping();
  if (!objects.length || $('tab-objects').className.indexOf('on') < 0 && !trk) return;
  wantOutlines(); wantLive(t, v);
  g2.font = `${12 * dpr}px system-ui,sans-serif`; g2.lineWidth = 2 * dpr; g2.lineJoin = 'round';
  const placed = [];
  objects.forEach(o => {
    const at = trk && trk.o === o ? [trk.yaw, trk.pitch] : objectAt(o, t); if (!at) return;
    const q = project(ypDir(at[0], at[1]), v); if (!q || Math.abs(q[0]) > 1 || Math.abs(q[1]) > 1) return;
    const x = (q[0] * 0.5 + 0.5) * ov.width, y = (0.5 - q[1] * 0.5) * ov.height, live = trk && trk.o === o;
    const colour = live ? (trk.score < 0.33 ? '#ff6b6b' : '#6fdc8c') : '#ffd166';
    const line = outlineAt(o, t, at), pp = line ? line.map(w => project(ypDir(w[0], w[1]), v)) : null;
    let lx = x + 14 * dpr, ly = y - 9 * dpr;
    if (pp && pp.every(Boolean) && pp.every(w => Math.abs(w[0]) < 3 && Math.abs(w[1]) < 3)) {
      let top = 1e9, mid = 0;
      g2.beginPath();
      pp.forEach((w, k) => { const X = (w[0] * 0.5 + 0.5) * ov.width, Y = (0.5 - w[1] * 0.5) * ov.height; if (k) g2.lineTo(X, Y); else g2.moveTo(X, Y); if (Y < top) top = Y; mid += X / pp.length; });
      g2.closePath();
      for (const ring of line.more || []) { const rr = ring.map(w => project(ypDir(w[0], w[1]), v)); if (!rr.every(Boolean)) continue; rr.forEach((w, k) => { const X = (w[0] * 0.5 + 0.5) * ov.width, Y = (0.5 - w[1] * 0.5) * ov.height; if (k) g2.lineTo(X, Y); else g2.moveTo(X, Y); }); g2.closePath(); }
      g2.fillStyle = live ? 'rgba(111,220,140,.14)' : 'rgba(255,209,102,.14)'; g2.fill(); g2.strokeStyle = colour; g2.stroke();
      g2.font = `${12 * dpr}px system-ui,sans-serif`; lx = mid - (g2.measureText(o.name).width + 8 * dpr) / 2; ly = top - 24 * dpr;
    } else { g2.strokeStyle = colour; g2.beginPath(); g2.arc(x, y, (live ? 16 : 11) * dpr, 0, 6.2832); g2.stroke(); }
    const wd = g2.measureText(o.name).width, bw = wd + 8 * dpr, bh = 18 * dpr;
    // two things close together: the second name goes above the first instead of across it
    for (let k = 0; k < 4 && placed.some(r => lx < r[0] + r[2] + 2 * dpr && r[0] < lx + bw + 2 * dpr && ly < r[1] + bh && r[1] < ly + bh); k++) ly -= bh + 2 * dpr;
    placed.push([lx, ly, bw]);
    g2.fillStyle = 'rgba(0,0,0,.6)'; g2.fillRect(lx, ly, bw, bh);
    g2.fillStyle = '#fff'; g2.fillText(o.name, lx + 4 * dpr, ly + 13 * dpr);
  });
}

// ---- frames from elsewhere in the clip, and the object detector
function seekV3(t) {
  return new Promise(res => {
    const run = () => {
      if (thBusy) { setTimeout(run, 40); return; }
      if (v3.readyState < 1) { if (!v3.getAttribute('src')) v3.src = SRC_STD; v3.addEventListener('loadedmetadata', run, {once: true}); return; }
      const target = clamp(t, 0, Math.max(0, S.duration - 0.05));
      if (Math.abs(v3.currentTime - target) < 1e-3 && v3.readyState >= 2 && !v3.seeking) { res(true); return; }
      let settled = false;
      const done = ok => { if (settled) return; settled = true; clearTimeout(tm); v3.removeEventListener('seeked', onSeek); res(ok); };
      const onSeek = () => done(true);
      const tm = setTimeout(() => done(v3.readyState >= 2), 2500);
      v3.addEventListener('seeked', onSeek, {once: true});
      v3.currentTime = target;
    };
    run();
  });
}
async function frameBefore(t) {          // pixels of the sphere at another time, through the thumbnail video
  thHold = true;
  const ok = await seekV3(t);
  const cur = fpx, got = ok && grabFrame(v3) ? fpx : null;
  fpx = cur; thHold = false; nextThumb();
  return got;
}
// Frames for the passes that do not wait for the video to play.  Each comes with the time stamp of the
// frame it is (not the time that was asked for): that time picks the gyro rotation its pixels are turned by.
const fetchProxyFrames = query => fetchFrames('/api/frames?' + query);
async function fetchFrames(url) {
  const r = await fetch(url);
  if (!r.ok) { let why = ''; try { why = (await r.json()).error || ''; } catch (e) { /* no text */ } throw new Error(why || 'the frames could not be read'); }
  const buf = await r.arrayBuffer(), dv = new DataView(buf), count = dv.getUint32(0, true), out = [];
  let off = 4;
  for (let i = 0; i < count && off + 12 <= buf.byteLength; i++) {
    const t = dv.getFloat64(off, true), len = dv.getUint32(off + 8, true); off += 12;
    if (off + len > buf.byteLength) break;
    out.push({t, bytes: new Uint8Array(buf, off, len)});
    off += len;
  }
  return out;
}
// A shot's frames in parts of a few seconds: a long shot neither waits for all of it nor holds all of it, a
// pass that ends early has not decoded the rest, and the next part is decoded while this one is worked on.
function shotFeed(sh, rate, w, partSeconds) {
  const parts = new Map(), n = Math.max(1, Math.ceil((sh.end - sh.start) / partSeconds - 1e-6));
  const load = i => {
    if (i < 0 || i >= n) return Promise.resolve([]);
    if (!parts.has(i)) {
      const a = sh.start + i * partSeconds, b = Math.min(sh.end, a + partSeconds);
      parts.set(i, fetchProxyFrames(`t0=${a.toFixed(3)}&t1=${b.toFixed(3)}&fps=${rate.toFixed(4)}&w=${w}`));
      for (const k of [...parts.keys()]) if (Math.abs(k - i) > 2) parts.delete(k);
    }
    return parts.get(i);
  };
  return {n, load, partOf: t => clamp(Math.floor((t - sh.start) / partSeconds), 0, n - 1)};
}
async function* feedFrom(feed, t0, dir) {     // the frames after (dir 1) or before (dir -1) the time t0, nearest first
  let i = feed.partOf(t0), last = t0;
  while (i >= 0 && i < feed.n) {
    feed.load(i + dir).catch(() => 0);
    const es = await feed.load(i);
    for (const e of dir > 0 ? es : es.slice().reverse()) if (dir * (e.t - last) > 1e-4) { last = e.t; yield e; }
    i += dir;
  }
}
async function decodeEntryPixels(entry, uploadDetTex) {
  const bm = await createImageBitmap(new Blob([entry.bytes], {type: 'image/jpeg'}));
  try {
    if (uploadDetTex && gl) {
      ensureDetTargets();
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, detTex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bm);
      bindTex(0, tex); detTexStill = false;
    }
    const cur = fpx; grabFrame(bm); const px = new Uint8ClampedArray(fpx); fpx = cur;
    return px;
  } finally { bm.close(); }
}
// The detector (EfficientDet-Lite2 run by MediaPipe in the browser; the editor fetches it once and serves it
// from its cache folder) looks at flat views cut out of the sphere, DET_SZ pixels square.  The scores are
// those of its GPU mode, which run lower than on the CPU (a hiker: 0.4-0.8 against 0.75-0.9) but take a
// fifth of the time.  Measured on a mountain path: every hiker scored 0.4 or more in some view; everything
// the detector made up (a peak in the clouds as bird / umbrella / kite, a rock edge as sheep, the carrier's
// arm as horse) stayed below 0.45 and changed its name from view to view.  So a find counts at once from
// detSure(); below that it has to be found again, under the same name, in a closer view of its own (two
// views are tried: the same hiker scored 0.19 in a view he half filled and 0.4 in a wider one).  Only a
// person counts at first sight: terraced fields seen from a zipline were an "airplane" at 0.65.
const DET_HINT = 0.08, DET_CLOSE = 0.35;       // the closer ring: what counts as a hint there, and what a closer view has to say
// What the finder has to say for a find to count by itself.  Of the people it found in views of 60 degrees, 28 of 29
// scored 0.5 or more; in five frames of a zipline ride with nobody there, its one find was a "person" at 0.41.
const finSure = cls => 0.5;
const DET_MIN = 0.2, detSure = cls => (cls === 'person' ? 0.4 : 2), detAgain = cls => (cls === 'person' ? 0.3 : 0.45), detTry = cls => (cls === 'person' ? DET_MIN : 0.3);
// Six views of 75 degrees around the horizon.  Wider ones are cheaper and miss more: in the preview-sized frames
// the shot scan works on, a hiker in the shade scored 0.3-0.6 in 75-degree views and 0.1-0.5 in 90-degree ones;
// nearer than 7 degrees to a view's edge the scores collapse, so the views overlap by 15.
const DET_RING = [0, 60, 120, 180, 240, 300].map(y => [y, -8, 75]);
// and four looking down, for whoever holds the camera on a stick above their head: from up there they are a
// person seen from above, 45-90 degrees below the horizon, where the ring does not reach (0.7-0.9 in these views;
// in four of 80 degrees at pitch -50 one frame of seven dropped to 0.6)
const DET_LOW = [0, 90, 180, 270].map(y => [y, -55, 90]);
let detPromise = null, detInst = null, detWhy = '', detTarget = null, detTex = null, detCanvas = null, detBuf = null;
async function ensureDetector() {
  if (detInst) return detInst;
  if (detPromise) return detPromise;
  detPromise = (async () => {
    const ready = await (await fetch('/api/detector')).json();          // fetches the files if they are not there yet
    if (!ready.ok) { detWhy = ready.error || 'its files are missing'; return null; }
    const mp = await import('/models/vision_bundle.mjs');
    const vision = await mp.FilesetResolver.forVisionTasks(location.origin + '/models');
    for (const delegate of ['GPU', 'CPU']) {
      try {
        detInst = await mp.ObjectDetector.createFromOptions(vision, {
          baseOptions: {modelAssetPath: '/models/efficientdet_lite2_fp16.tflite', delegate},
          scoreThreshold: DET_MIN, categoryAllowlist: DET_CLASSES, runningMode: 'IMAGE'});
        return detInst;
      } catch (e) { detWhy = String((e && e.message) || e); }
    }
    return null;
  })().catch(e => { detWhy = String((e && e.message) || e); return null; });
  const out = await detPromise;
  if (!out) detPromise = null;
  return out;
}
const detLoading = () => (detInst || (finderOn !== false && S.finder && S.finder.available) ? '' : 'loading the object detector (the first time it is downloaded: 22 MB) ... ');
function ensureDetTargets() {
  if (!detTarget) { detTarget = mkTarget(DET_SZ, DET_SZ); detTex = mkTex(); detBuf = new Uint8Array(DET_SZ * DET_SZ * 4); detCanvas = document.createElement('canvas'); detCanvas.width = detCanvas.height = DET_SZ; }
}
function drawTile(target, srcMode, t, yaw, pitch, fov) {    // a flat view of the sphere (the frame on screen, or the one in detTex) into a target
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, srcMode === 'detTex' ? detTex : srcMode === 'ahead' ? aheadTex : tex);
  const R = rotAt(t), M = mul3(R, v360(yaw, pitch)), hw = Math.tan(fov * D2R * 0.5);
  gl.useProgram(prog);
  gl.uniformMatrix3fv(uni.M, false, new Float32Array([M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]]));
  gl.uniform2f(uni.HW, hw, hw); gl.uniform1f(uni.D, 0); gl.uniform1i(uni.T, 0); gl.uniform1i(uni.LOW, 1); gl.uniform1i(uni.TON, 2);
  gl.uniformMatrix3fv(uni.CF, false, (srcMode === 'screen' ? stillShown() && stillLvl >= 2 : srcMode === 'ahead' ? false : detTexStill) ? CF_STILL : CF_NONE);
  gl.uniform1f(uni.MODE, 0); gl.uniform1f(uni.G, 0); gl.uniform4f(uni.GC, 0, 0, 0, 0);
  bindTex(1, null); bindTex(2, null); gl.activeTexture(gl.TEXTURE0);
  pass(target);
}
function renderDetTile(srcMode, t, yaw, pitch, fov) {      // ... as a canvas of DET_SZ px for the detector in the page
  if (!gl || !prog) return null;
  ensureDetTargets(); drawTile(detTarget, srcMode, t, yaw, pitch, fov);
  gl.readPixels(0, 0, DET_SZ, DET_SZ, gl.RGBA, gl.UNSIGNED_BYTE, detBuf);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); bindTex(0, tex); gl.viewport(0, 0, cv.width, cv.height);
  const g2 = detCanvas.getContext('2d'), im = g2.createImageData(DET_SZ, DET_SZ);
  for (let y = 0; y < DET_SZ; y++) im.data.set(detBuf.subarray((DET_SZ - 1 - y) * DET_SZ * 4, (DET_SZ - y) * DET_SZ * 4), y * DET_SZ * 4);
  g2.putImageData(im, 0, 0);
  return detCanvas;
}
function tileBoxes(ty, tp, tfov) {       // boxes of one view, with their size in degrees: add(cls, score, x, y, w, h) in DET_SZ px of the view
  const hw = Math.tan(tfov * D2R * 0.5), V = v360(ty, tp), out = [];
  const toW = (x, y) => {
    const nx = (x / DET_SZ * 2 - 1) * hw, ny = (1 - y / DET_SZ * 2) * hw;
    const w = [V[0] * nx + V[1] * ny + V[2], V[3] * nx + V[4] * ny + V[5], V[6] * nx + V[7] * ny + V[8]], n = Math.hypot(w[0], w[1], w[2]) || 1;
    return [w[0] / n, w[1] / n, w[2] / n];
  };
  const between = (a, b) => Math.acos(clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1, 1)) / D2R;
  const add = (cls, sc, x, y, bw, bh) => {
    const mx = x + 0.5 * bw, my = y + 0.5 * bh;
    // its centre and its width and height as angles on the sphere: the same in whichever view the thing was found
    out.push({cls, sc, x, y, bw, bh, V, hw, toW, c: toW(mx, my), angW: between(toW(x, my), toW(x + bw, my)), angH: between(toW(mx, y), toW(mx, y + bh))});
    return out[out.length - 1];
  };
  return {out, add, toW};
}
function detectTile(det, srcMode, t, ty, tp, tfov) {       // one view through the detector in the page: its boxes
  const cnv = renderDetTile(srcMode, t, ty, tp, tfov); if (!cnv) return [];
  const {out, add} = tileBoxes(ty, tp, tfov);
  for (const d of det.detect(cnv).detections || []) {
    const cat = d.categories && d.categories[0], b = d.boundingBox; if (!cat || !b) continue;
    const o = add(cat.categoryName, cat.score, b.originX, b.originY, b.width, b.height);
    if (detLooks) o.look = boxLook(o);
  }
  if (detTap) detTap.push(out);
  return out;
}
// The finder: YOLOE-26n on the editor's side (detect.py), which the page hands its views as pixels.  It sees far
// more than the detector in the page and is no slower.  Of 39 people in 23 test views (most of them far away) it
// found 25 in the whole 75-degree view, 29 in a view of 60 degrees and 31-33 in a view of their own; the page's
// detector 14 in the 75-degree view and 27 in a view of their own.  A view takes it 74 ms at 640 px and 40 ms at
// 448 px on four cores, about twice that while the machine is at other things too; the page's detector 85 ms.
// (D-FINE-S found 33 and 34 at four times the time: with it the look through a 47 s shot took 150 s.  SAM 3, which
// was asked for first, found everybody at 33-55 s and 5 GB a view.)  Its boxes come back in the form of the page's
// detector, so everything that works on boxes works on its.  A wide view that has to show whoever is there gets
// 640 px and 60 degrees (FIN_RING: eight of them round the horizon), a path's own view 448 px.  If the finder
// cannot run (no onnxruntime, or its model could not be prepared), the detector in the page does the work as before.
const FIN_NEAR_PX = 448, FIN_WIDE = 60;       // px of a view narrower than FIN_WIDE degrees
const FIN_RING = [0, 45, 90, 135, 180, 225, 270, 315].map(y => [y, -8, 60]);
let finderOn = null, finderWhy = '';
const finTargets = {};
async function ensureFinder() {
  if (finderOn !== null) return finderOn;
  if (!gl || !S.finder || !S.finder.available) { finderWhy = (S.finder && S.finder.why) || ''; return (finderOn = false); }
  try { const r = await (await fetch('/api/finder')).json(); finderOn = !!r.ok; finderWhy = r.ok ? '' : (r.error || ''); }
  catch (e) { finderOn = false; finderWhy = String((e && e.message) || e); }
  return finderOn;
}
const finderLoading = () => (finderOn === null && S.finder && S.finder.available && !S.finder.ready ? (S.finder.downloaded ? 'getting the finder ready (its model is prepared once, from the files kept on disk: a minute or two) ... ' : 'getting the finder ready (the first time its model is fetched and prepared: 266 MB, a few minutes) ... ') : '');
async function findTiles(srcMode, t, views, size, lineFrom) {        // several views of one size through the finder in one request -> per view its boxes (lineFrom: outlines from that score up, 0.2 if not given)
  const FS = size || S.finder.size, n = views.length, px = FS * FS * 4, body = new Uint8Array(n * px), t0 = performance.now();
  if (!n) return [];
  ensureDetTargets(); const finTarget = finTargets[FS] || (finTargets[FS] = mkTarget(FS, FS));
  for (let k = 0; k < n; k++) { drawTile(finTarget, srcMode, t, views[k][0], views[k][1], views[k][2]); gl.readPixels(0, 0, FS, FS, gl.RGBA, gl.UNSIGNED_BYTE, body.subarray(k * px, (k + 1) * px)); }
  gl.bindFramebuffer(gl.FRAMEBUFFER, null); bindTex(0, tex); gl.viewport(0, 0, cv.width, cv.height);
  const t1 = performance.now(), r = await fetch(`/api/find?n=${n}&size=${FS}&flip=1${lineFrom ? '&outline=' + lineFrom : ''}`, {method: 'POST', headers: {'X-Look360': '1', 'Content-Type': 'application/octet-stream'}, body});
  const j = await r.json().catch(() => ({}));
  if (!r.ok || !j.views) throw new Error(j.error || 'the finder did not answer');
  const fs = window.finderStat || (window.finderStat = {}), e = fs[FS] || (fs[FS] = {views: 0, asks: 0, draw: 0, ask: 0, finder: 0});      // where the time goes, per view size (ms)
  e.views += n; e.asks++; e.draw += t1 - t0; e.ask += performance.now() - t1; e.finder += j.ms || 0;
  return j.views.map((list, k) => {
    const {out, add, toW} = tileBoxes(views[k][0], views[k][1], views[k][2]);
    for (const [cls, sc, cx, cy, w, h, line, apart] of list) {
      if (!DET_LABELS[cls] && !LAND_LABELS[cls]) continue;
      const x0 = clamp(cx - w / 2, 0, 1), y0 = clamp(cy - h / 2, 0, 1), x1 = clamp(cx + w / 2, 0, 1), y1 = clamp(cy + h / 2, 0, 1); if (x1 - x0 < 0.004 || y1 - y0 < 0.004) continue;
      const o = add(cls, sc, x0 * DET_SZ, y0 * DET_SZ, (x1 - x0) * DET_SZ, (y1 - y0) * DET_SZ);
      if (detLooks) o.look = boxLook(o, body.subarray(k * px, (k + 1) * px), FS);
      // the outline of the thing (the finder's mask for the box), as directions in the world like everything else
      if (line) o.poly = line.map(q => { const yp = dirYP(toW(q[0] * DET_SZ, q[1] * DET_SZ)); return [+yp[0].toFixed(2), +yp[1].toFixed(2)]; });
      o.sep = apart === undefined ? null : apart;
    }
    if (detTap) detTap.push(out);
    return out;
  });
}
function inBox(h, w, grow) {             // does the world direction w lie in the box h (grown by a share of its size)?
  const V = h.V, pz = V[2] * w[0] + V[5] * w[1] + V[8] * w[2]; if (pz <= 0.05) return false;
  const x = ((V[0] * w[0] + V[3] * w[1] + V[6] * w[2]) / pz / h.hw + 1) * 0.5 * DET_SZ, y = (1 - (V[1] * w[0] + V[4] * w[1] + V[7] * w[2]) / pz / h.hw) * 0.5 * DET_SZ;
  return x >= h.x - grow * h.bw && x <= h.x + (1 + grow) * h.bw && y >= h.y - grow * h.bh && y <= h.y + (1 + grow) * h.bh;
}
const zoomFov = h => clamp(3.2 * Math.max(h.angH, h.angW), 22, 64);         // a view the thing fills a third of
// Is one of these at (yaw, pitch)?  A view centred there: the place has to lie in a box the detector draws.
function detectAt(det, srcMode, t, yaw, pitch, fov, cls) {
  const w = ypDir(yaw, pitch); let best = null;
  for (const h of detectTile(det, srcMode, t, yaw, pitch, fov)) {
    if (cls && h.cls !== cls) continue;
    if (h.bw > 0.85 * DET_SZ && h.bh > 0.85 * DET_SZ) continue;             // "the whole view is one": says nothing
    if (inBox(h, w, 0.12) && (!best || h.sc > best.sc)) best = h;
  }
  return best;
}
function patchAppearHist(px, yaw, pitch, radDeg, R) {    // the colours of a thing (8 x 8 x 8 bins), to know it again in another frame
  const N = 16, M = N * N, rgb = sampleRGB(px, yaw, pitch, clamp(radDeg / 7, 0.18, 0.6) * D2R, N, R), h = new Float32Array(512), c = (N - 1) * 0.5;
  let tot = 0;
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const r = Math.hypot(i - c, j - c); if (r > 0.48 * N) continue;
    const k = j * N + i, w = Math.exp(-0.5 * (r / (0.30 * N)) * (r / (0.30 * N)));
    const b = (clamp(rgb[k] >> 5, 0, 7) << 6) | (clamp(rgb[M + k] >> 5, 0, 7) << 3) | clamp(rgb[2 * M + k] >> 5, 0, 7);
    h[b] += w; tot += w;
  }
  for (let i = 0; i < 512; i++) h[i] /= tot || 1;
  return h;
}
function bhattSim(a, b) { if (!a || !b) return 0.5; let s = 0; for (let i = 0; i < 512; i++) s += Math.sqrt(a[i] * b[i]); return s; }

const HOLD_OFF = 12;                     // degrees from the camera's handle to the box of whoever holds it, at most
let skipCam = [];                        // places of the camera's own picture that are not suggested again
function isSkippedCam(w, R) {
  const cosSkip = Math.cos(12 * D2R);
  const q = [R[0] * w[0] + R[1] * w[1] + R[2] * w[2], R[3] * w[0] + R[4] * w[1] + R[5] * w[2], R[6] * w[0] + R[7] * w[1] + R[8] * w[2]];
  return skipCam.some(c => c[0] * q[0] + c[1] * q[1] + c[2] * q[2] > cosSkip);
}
// Are two finds the same thing?  By their boxes, not by how near their centres are: two hikers walking one behind
// the other were 4.6 degrees apart and came out as one while the test was "within 5.5 degrees".  The same thing
// found in two views has boxes that overlap well, or -- half hidden behind a rock, the views box it differently --
// the smaller box has its centre inside the larger one; of the two hikers neither centre lay in the other's box.
function sameBox(a, b) {
  const big = a.h.angW * a.h.angH >= b.h.angW * b.h.angH ? a.h : b.h, small = big === a.h ? b.h : a.h;
  const A = dirYP(big.c), B = dirYP(small.c), dx = wrap180(B[0] - A[0]) * Math.cos(A[1] * D2R), dy = B[1] - A[1];
  const ix = Math.min(big.angW / 2, dx + small.angW / 2) - Math.max(-big.angW / 2, dx - small.angW / 2), iy = Math.min(big.angH / 2, dy + small.angH / 2) - Math.max(-big.angH / 2, dy - small.angH / 2);
  if (ix <= 0 || iy <= 0) return false;
  const inter = ix * iy, iou = inter / (big.angW * big.angH + small.angW * small.angH - inter);
  return a.cls === b.cls ? iou > 0.4 || (Math.abs(dx) <= big.angW / 2 && Math.abs(dy) <= big.angH / 2) : iou > 0.6;
}
// What the detector finds in one frame of the sphere, as world directions.  opt.again(cls): a find below
// detSure() is looked at once more in a closer view; where that says no it only needs opt.min(cls) (people
// in the shot scan, who have to come back in other frames anyway).  -> {dets, inCarrier(w), nearCarrier(w)}
//
// Whoever carries the camera is a person who fills a view, runs out of it at the bottom or stands under the
// camera.  Seen from a stick that is a person like any other, head and all, and is offered as the camera holder
// (aimed at the head) -- at face level in the ring (on a hiking clip: 0.9, 26-34 degrees wide, the head 18 degrees
// below the view's top), or from above in the views that look down (0.6-0.9, 26-39 wide, the head 33 degrees and
// more below the view's top).  Seen from a chest mount it is a shirt that fills a view (on a zipline clip every
// frame had a box wider than 45 and taller than 52 degrees; the stick never gave one: at most 34 wide at face
// level, at most 50 tall from above) and arms that are boxed like people standing beside the camera (23-38 wide,
// 47-66 tall, up to 0.8).  So: where a box fills a view like that the camera is worn and nobody is the holder;
// otherwise the holder is the most certain such person with room above the head.  What the detector finds inside
// a carrier's box (the pack, an arm) stays out too, unless it is clearly a person.
// Does what the finder drew a line around stand apart from what is around it?  A thing of some size (4.5-30
// degrees across: smaller ones are cars and roofs), whole in the view, that fills its box (a line around a region of
// sea or hillside does not), and whose colour differs from the ring around it by LAND_SEP times as much as the ring
// differs within itself (detect.py: _apart).  Two sea stacks seen from a zipline: 2.8-4.7 in every view, under the
// names "person", "sea stack", "rock in the sea", "dog", "cow" and "boat" at 0.05-0.5.
const LAND_SEP = 2.8;
function standsApart(h) {
  if (!h.poly || h.sep === null || h.sep === undefined || h.sep < LAND_SEP) return false;
  const size = Math.max(h.angW, h.angH); if (size < 4.5 || size > 30) return false;
  if (h.x < 6 || h.y < 6 || h.x + h.bw > DET_SZ - 6 || h.y + h.bh > DET_SZ - 6) return false;
  return lineArea(h.poly) >= 0.45 * h.angW * h.angH;
}
async function detectFrame(det, srcMode, t, tiles, pxSphere, opt) {
  const R = rotAt(t), raw = [], carrier = [], close = [], same = opt.twin || sameBox;
  let worn = false;
  // opt.finder: the finder looks at all the views in one go; what it is sure of needs no closer view to agree
  const sets = opt.finder ? await findTiles(srcMode, t, tiles, undefined, opt.land ? 0.05 : undefined) : null;
  const lands = [];                        // opt.land: what stands apart from its surroundings, whatever the finder calls it
  for (let i = 0; i < tiles.length; i++) {
    if (opt.job && opt.job.stop) break;
    if (opt.say && !sets) { opt.say(i, tiles.length); await new Promise(r => setTimeout(r, 0)); }
    for (const h of sets ? sets[i] : detectTile(det, srcMode, t, tiles[i][0], tiles[i][1], tiles[i][2])) {
      if (opt.land && sets && standsApart(h) && !(DET_LABELS[h.cls] && h.sc >= 0.5) && Math.abs(h.c[1]) < 0.7 && !isSkippedCam(h.c, R)) lands.push(h);
      if (LAND_LABELS[h.cls]) continue;    // a word for scenery is never believed by its score
      if (h.sc < DET_MIN) continue;        // fainter boxes are only there while a shot is followed (opt.hintOn)
      const cx = h.x + 0.5 * h.bw, w = h.toW(cx, h.y + (h.cls === 'person' ? 0.40 : 0.50) * h.bh), wBot = h.toW(cx, Math.min(DET_SZ, h.y + h.bh));
      const botClip = h.y + h.bh >= DET_SZ - 10;
      if (h.cls === 'person' && ((h.angH > 22 && wBot[1] < -0.45) || (botClip && (h.angH > 17 || h.angW > 14)) || h.angH > 34 || (w[1] < -0.32 && h.angW > 18))) {
        carrier.push(h);
        const wTop = h.toW(cx, h.y), wEdge = h.toW(cx, 0), headRoom = Math.acos(clamp(wTop[0] * wEdge[0] + wTop[1] * wEdge[1] + wTop[2] * wEdge[2], -1, 1)) / D2R;
        if (h.angW > 45 && h.angH > 52) worn = true;
        if (h.sc >= 0.5 && headRoom >= 12 && h.angW <= 45) {
          const wh = h.toW(cx, h.y + 0.14 * h.bh), yp = dirYP(wh);
          close.push({t, yaw: yp[0], pitch: yp[1], w: wh, rad: clamp(0.3 * h.angW, 4, 10), cls: 'person', sc: h.sc, pri: h.sc, h});
        }
        continue;
      }
      if (h.bw < 10 || h.bh < 12 || w[1] > 0.72 || w[1] < -0.68 || isSkippedCam(w, R)) continue;
      const edge = (h.x < 6 || h.y < 6 || h.x + h.bw > DET_SZ - 6 || h.y + h.bh > DET_SZ - 6) ? 0.82 : 1.0, yp = dirYP(w);
      raw.push({t, yaw: yp[0], pitch: yp[1], w, rad: clamp(0.55 * Math.sqrt(h.angW * h.angH), 2.6, 10.0), cls: h.cls, sc: h.sc, pri: h.sc * edge, fov: zoomFov(h), h});
    }
  }
  const inCarrier = w => carrier.some(h => inBox(h, w, 0.08)), nearCarrier = w => carrier.some(h => inBox(h, w, 0.35));
  raw.sort((a, b) => b.pri - a.pri);
  const kept = [], seen = [];            // seen: every find and what became of it (window.lastDetect, for a look from the console)
  for (const r of raw) {
    const note = why => seen.push({cls: r.cls, sc: +r.sc.toFixed(2), yaw: +r.yaw.toFixed(1), pitch: +r.pitch.toFixed(1), why});
    if (r.cls === 'person' ? inCarrier(r.w) && r.sc < 0.5 : nearCarrier(r.w)) { note('carrier'); continue; }      // their pack, a strap, an arm
    const twin = kept.find(k => same(k, r));
    if (twin && sets && r.cls === 'person' && twin.cls !== 'person' && r.sc >= 0.4) twin.cls = 'person';      // "dog 0.71, person 0.61" on one box
    if (twin) { note('same as the ' + twin.cls + ' at ' + twin.yaw.toFixed(1) + ' / ' + twin.pitch.toFixed(1)); continue; }
    if (opt.known && opt.known(r)) { note('followed already'); continue; }
    if (sets) { if (r.sc < finSure(r.cls)) { note('low'); continue; } }
    else if (r.sc < detSure(r.cls)) {
      if (!opt.again(r.cls)) { if (r.sc < opt.min(r.cls)) { note('low'); continue; } }
      else {
        let z = 0;
        if (r.sc >= detTry(r.cls)) for (const fov of [r.fov, clamp(1.45 * r.fov, 22, 70)]) { const h = detectAt(det, srcMode, t, r.yaw, r.pitch, fov, r.cls); if (h) z = Math.max(z, h.sc); if (z >= detAgain(r.cls)) break; }
        if (z < detAgain(r.cls)) { note('not again (' + z.toFixed(2) + ')'); continue; }
        r.sc = Math.max(r.sc, z);
      }
    }
    if (pxSphere) r.hist = patchAppearHist(pxSphere, r.yaw, r.pitch, r.rad, R);
    kept.push(r); note('kept');
  }
  // A second, closer ring for people who are small in the wide views (opt.fine: frames at the camera's own
  // resolution).  A hiker in grey on a grey path, 8-10 degrees tall, 40 m behind the camera: in the 75-degree
  // views 0.15 and less at most moments (the wide views never asked again: they need 0.2), in a 26-degree view
  // of the same frame 0.4-0.75.  So fifteen views of 40 degrees go round just below the horizon, anything they
  // call a person from 0.08 up is a hint, and a hint counts when a closer view says "person" with 0.35 or more
  // (on that clip: hints of 0.09-0.17 came back as 0.63-0.86, hints on rock as 0.09-0.11).
  if (opt.fine && !sets && !(opt.job && opt.job.stop)) {
    const hints = [];
    if (!opt.hintOn) await det.setOptions({scoreThreshold: DET_HINT});
    try {
      for (let y = 0; y < 360; y += 24) {
        if (opt.job && opt.job.stop) break;
        if (opt.say) { opt.say(tiles.length + y / 24, tiles.length + 15); await new Promise(r => setTimeout(r, 0)); }
        for (const h of detectTile(det, srcMode, t, y, -12, 40)) {
          if (h.cls !== 'person' || h.angH > 20 || h.angW > 14) continue;                              // someone close: the wide views have them
          if (h.x < 8 || h.y < 8 || h.x + h.bw > DET_SZ - 8 || h.y + h.bh > DET_SZ - 8) continue;      // cut by the view's edge: the next view has it whole
          const w = h.toW(h.x + 0.5 * h.bw, h.y + 0.40 * h.bh), yp = dirYP(w);
          if (w[1] > 0.72 || w[1] < -0.68 || isSkippedCam(w, R) || inCarrier(w)) continue;
          hints.push({t, yaw: yp[0], pitch: yp[1], w, cls: 'person', sc: h.sc, h});
        }
      }
    } finally { if (!opt.hintOn) await det.setOptions({scoreThreshold: DET_MIN}); }
    hints.sort((a, b) => b.sc - a.sc);
    const places = [];
    for (const c of hints) {
      if (kept.some(k => k.cls === 'person' && same(k, c)) || places.some(u => sameBox(u, c) || angDistDeg(u.yaw, u.pitch, c.yaw, c.pitch) < 2) || (opt.known && opt.known(c))) continue;
      places.push(c);
    }
    for (const c of places.slice(0, 10)) {
      if (opt.job && opt.job.stop) break;
      let best = null;
      for (const fov of [clamp(3.2 * c.h.angH, 18, 40), 26, 16]) {
        const h = detectAt(det, srcMode, t, c.yaw, c.pitch, fov, 'person');
        if (h && (!best || h.sc > best.sc)) best = h;
        if (best && best.sc >= 0.5) break;
        if (opt.quick && (!best || best.sc < 0.15)) break;       // while a shot is followed: another frame will show them
      }
      if (best && best.sc < 0.5) {                 // the hint was a part of somebody: once more, centred on the whole of them
        const yp = dirYP(best.toW(best.x + 0.5 * best.bw, best.y + 0.5 * best.bh)), h = detectAt(det, srcMode, t, yp[0], yp[1], clamp(3.0 * best.angH, 16, 40), 'person');
        if (h && h.sc > best.sc) best = h;
      }
      const tell = (sc, yaw, pitch, why) => seen.push({cls: 'person', sc: +sc.toFixed(2), yaw: +yaw.toFixed(1), pitch: +pitch.toFixed(1), why});
      if (!best || best.sc < DET_CLOSE) { tell(c.sc, c.yaw, c.pitch, 'a hint the closer view did not confirm (' + (best ? best.sc.toFixed(2) : '0') + ')'); continue; }
      const w = best.toW(best.x + 0.5 * best.bw, best.y + 0.40 * best.bh), yp = dirYP(w);
      const r = {t, yaw: yp[0], pitch: yp[1], w, rad: clamp(0.55 * Math.sqrt(best.angW * best.angH), 2.6, 10.0), cls: 'person', sc: best.sc, pri: best.sc, fov: zoomFov(best), h: best, close: true};
      if (kept.some(k => k.cls === 'person' && same(k, r))) { tell(r.sc, r.yaw, r.pitch, 'a hint that is one already found'); continue; }
      if (pxSphere) r.hist = patchAppearHist(pxSphere, r.yaw, r.pitch, r.rad, R);
      kept.push(r); tell(r.sc, r.yaw, r.pitch, 'kept: found in a closer view (' + c.sc.toFixed(2) + ' in the closer ring)');
    }
  }
  // the people at arm's or stick's length: the most certain one is taken for the holder; another one counts as a
  // person standing close only if their boxes do not touch (the holder is boxed differently from view to view)
  close.sort((a, b) => b.sc - a.sc);
  // With the detector in the page the holder is boxed differently from view to view, so a second person at arm's
  // length only counts when the two boxes do not touch.  The finder's boxes are cleaner, and that rule cost a woman
  // walking right beside and behind the holder for ten seconds (her box touches his in every frame): with the finder,
  // two boxes are two people unless most of one lies inside the other.  opt.holderBox: the holder is followed already
  // (trackEngine) -- whoever stands close is then either that box again or somebody else, never a new holder.
  const apart = sets ? (a, b) => boxInside(a, b) < 0.5
                     : (a, b) => { const A = dirYP(a.h.c), B = dirYP(b.h.c); return Math.abs(wrap180(B[0] - A[0])) * Math.cos(A[1] * D2R) > (a.h.angW + b.h.angW) / 2 || Math.abs(B[1] - A[1]) > (a.h.angH + b.h.angH) / 2; };
  // Who holds the camera, with the finder: the one whose box holds the camera's handle -- the bottom of its body (-y of
  // the camera), where the stick leads.  By "the surest person near the camera" a woman walking right behind the
  // holder was offered as the camera holder (0.88 against his 0.82), and "track shot" from a mark on her followed
  // whatever stood where a holder stands.  Measured as the angle from the handle to the middle of the box, less half
  // the box: the holder's boxes -17 ... 8 degrees (two clips, seventeen frames; the handle inside the box in all but
  // one of his second boxes), everybody else's 28 ... 49.  Nobody at the handle: nobody is the holder (the camera
  // held to his face, his box 93 degrees tall at 0.48).
  const hdl = [-R[3], -R[4], -R[5]], off = r => Math.acos(clamp(r.h.c[0] * hdl[0] + r.h.c[1] * hdl[1] + r.h.c[2] * hdl[2], -1, 1)) / D2R - 0.5 * Math.max(r.h.angW, r.h.angH);
  const atHandle = r => inBox(r.h, hdl, 0.15) || off(r) <= HOLD_OFF;
  const near = close.map(r => ({sc: +r.sc.toFixed(2), yaw: +r.yaw.toFixed(0), pitch: +r.pitch.toFixed(0), box: [Math.round(r.h.angW), Math.round(r.h.angH)], off: +off(r).toFixed(0), holds: inBox(r.h, hdl, 0.15)}));
  let holder = opt.holderBox || null;
  if (sets && !holder && !worn) { const k = close.findIndex(r => !isSkippedCam(r.w, R) && atHandle(r)); if (k >= 0) { const r = close.splice(k, 1)[0]; r.mayHold = true; close.unshift(r); } }
  for (const r of worn ? [] : close) {
    if (isSkippedCam(r.w, R) || kept.some(k => same(k, r)) || (holder && !apart(holder, r))) continue;
    if (!holder && (!sets || r.mayHold)) { holder = r; r.holder = true; }
    if (pxSphere) r.hist = patchAppearHist(pxSphere, r.yaw, r.pitch, r.rad, R);
    kept.push(r); seen.push({cls: r.holder ? 'holder' : 'person', sc: +r.sc.toFixed(2), yaw: +r.yaw.toFixed(1), pitch: +r.pitch.toFixed(1), why: 'kept'});
  }
  window.lastDetect = {t, seen, carrier: carrier.length, near};
  // What stands apart (opt.land): each such thing once, the clearest first, and only if a closer view of its own
  // draws it again and it stands apart there too.
  const stands = [];
  if (lands.length && !(opt.job && opt.job.stop)) {
    lands.sort((a, b) => b.sep - a.sep);
    const one = []; for (const h of lands) if (!nearCarrier(h.c) && !kept.some(k => k.h && boxIoU(k.h, h) > 0.3) && !one.some(k => boxIoU(k, h) > 0.3 || lineInside(k.poly, h.poly) >= LINE_SAME)) one.push(h);
    const top = one.slice(0, 5), views = top.map(h => { const c = dirYP(h.c); return [c[0], clamp(c[1], -82, 82), clamp(5 * Math.max(h.angW, h.angH), 20, 64)]; });
    const again = views.length ? await findTiles(srcMode, t, views, FIN_NEAR_PX, 0.05) : [];
    top.forEach((h, k) => {
      const x = again[k].filter(q => standsApart(q) && boxIoU(h, q) >= 0.4).sort((a, b) => b.sep - a.sep)[0]; if (!x) return;
      const c = dirYP(x.c), name = [x, h].map(q => q.cls).find(n => LAND_LABELS[n]);
      stands.push({t, yaw: c[0], pitch: c[1], w: x.c, rad: clamp(0.55 * Math.sqrt(x.angW * x.angH), 2.6, 10), cls: name || 'landmark', sc: Math.max(x.sc, h.sc), sep: x.sep, h: x});
    });
  }
  window.lastDetect.lands = lands.map(h => ({cls: h.cls, sc: +h.sc.toFixed(2), sep: h.sep, at: dirYP(h.c).map(v => Math.round(v)), deg: [Math.round(h.angW), Math.round(h.angH)]})); window.lastDetect.stands = stands.map(x => ({cls: x.cls, sc: +x.sc.toFixed(2), sep: x.sep, at: [Math.round(x.yaw), Math.round(x.pitch)]}));
  return {carrier, dets: kept, stands, inCarrier, nearCarrier};
}
// Places that stand out, for what the detector has no name for: something compact that differs from what lies
// around it on every side (not an edge: a ridge against the sky differs on one side only), or that moves against
// the scenery between frames registered by the gyro.  Whoever carries the camera is left out three ways: what
// hangs together with the nadir in colour, what keeps its place in the camera's own picture for seconds, and
// where the detector saw the carrier (inCarrier).
function detectClassical(t, curPx, nearFrames, farPrevs, inCarrier) {
  const R = rotAt(t), W = 416, H = 208, N = W * H, stepX = FW / W, stepY = FH / H;
  const down = px => {
    const o = [new Float32Array(N), new Float32Array(N), new Float32Array(N)];
    for (let y = 0; y < H; y++) {
      const sy = Math.min(FH - 1, Math.floor((y + 0.5) * stepY));
      for (let x = 0; x < W; x++) {
        const k = 4 * (sy * FW + Math.min(FW - 1, Math.floor((x + 0.5) * stepX))), i = y * W + x;
        o[0][i] = px[k]; o[1][i] = px[k + 1]; o[2][i] = px[k + 2];
      }
    }
    return o;
  };
  const integ = a => { const I = new Float64Array((W + 1) * (H + 1)); for (let y = 0; y < H; y++) { let row = 0; for (let x = 0; x < W; x++) { row += a[y * W + x]; I[(y + 1) * (W + 1) + x + 1] = I[y * (W + 1) + x + 1] + row; } } return I; };
  const box = (Ii, x, y, r) => { const x0 = Math.max(0, x - r), x1 = Math.min(W, x + r + 1), y0 = Math.max(0, y - r), y1 = Math.min(H, y + r + 1); return (Ii[y1 * (W + 1) + x1] - Ii[y0 * (W + 1) + x1] - Ii[y1 * (W + 1) + x0] + Ii[y0 * (W + 1) + x0]) / ((x1 - x0) * (y1 - y0)); };
  const C = down(curPx), IC = C.map(integ), IP = farPrevs.map(q => down(q).map(integ));
  const stays = new Float32Array(N);
  if (IP.length) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let same = true;
    for (const P of IP) { let d = 0; for (let c = 0; c < 3; c++) d += Math.abs(box(IC[c], x, y, 3) - box(P[c], x, y, 3)); if (d > 28) { same = false; break; } }
    if (same) stays[y * W + x] = 1;
  }
  // Flood carrier region upward from the nadir ring across connected clothing/skin colours
  const wyGrid = new Float32Array(N), ego = new Uint8Array(N), qx = new Int32Array(N), qy = new Int32Array(N);
  const seedR = new Float32Array(N), seedG = new Float32Array(N), seedB = new Float32Array(N);
  let qh = 0, qt = 0;
  for (let y = 0; y < H; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI, cl = Math.cos(lat), sl = Math.sin(lat);
    for (let x = 0; x < W; x++) {
      const lon = ((x + 0.5) / W - 0.5) * 2 * Math.PI, q0 = Math.sin(lon) * cl, q1 = sl, q2 = Math.cos(lon) * cl, k = y * W + x;
      const wy = R[1] * q0 + R[4] * q1 + R[7] * q2; wyGrid[k] = wy;
      if (wy < -0.80) { ego[k] = 1; seedR[k] = C[0][k]; seedG[k] = C[1][k]; seedB[k] = C[2][k]; qx[qt] = x; qy[qt] = y; qt++; }
    }
  }
  while (qh < qt) {
    const x = qx[qh], y = qy[qh], k = y * W + x; qh++;
    for (const [dx, dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
      const xx = (x + dx + W) % W, yy = y + dy; if (yy < 4 || yy >= H - 4) continue;
      const nk = yy * W + xx; if (ego[nk] || wyGrid[nk] > 0.05) continue;
      const dStep = Math.abs(C[0][nk] - C[0][k]) + Math.abs(C[1][nk] - C[1][k]) + Math.abs(C[2][nk] - C[2][k]);
      const dSeed = Math.abs(C[0][nk] - seedR[k]) + Math.abs(C[1][nk] - seedG[k]) + Math.abs(C[2][nk] - seedB[k]);
      if (dStep < 26 && dSeed < 54) { ego[nk] = 1; seedR[nk] = seedR[k]; seedG[nk] = seedG[k]; seedB[nk] = seedB[k]; qx[qt] = xx; qy[qt] = yy; qt++; }
    }
  }
  const IE = integ(ego), IS = integ(stays);
  // sky by colour, above the horizon: blue, or bright without colour (cloud); as in the small world's sky map
  const sky = new Float32Array(N);
  for (let k = 0; k < N; k++) {
    const r = C[0][k], g = C[1][k], b = C[2][k], lum = (r + g + b) / 3;
    if (wyGrid[k] > -0.05 && ((b > r + 12 && b > 0.95 * g && lum > 65) || (lum > 185 && Math.max(r, g, b) - Math.min(r, g, b) < 35))) sky[k] = 1;
  }
  const IK = integ(sky);
  // World-registered motion map from nearby frames, normalised over non-sky terrain so cliff-sky borders are not misread
  const mot = new Float32Array(N), motValid = new Float32Array(N);
  if (nearFrames.length) {
    for (let y = 6; y < H - 6; y++) {
      const lat = (0.5 - (y + 0.5) / H) * Math.PI, cl = Math.cos(lat), sl = Math.sin(lat);
      for (let x = 0; x < W; x++) {
        const k = y * W + x, lum = (C[0][k] + C[1][k] + C[2][k]) / 3;
        if (ego[k] || sky[k] || wyGrid[k] > 0.45 || wyGrid[k] < -0.58) continue;
        motValid[k] = 1;
        const lon = ((x + 0.5) / W - 0.5) * 2 * Math.PI, q0 = Math.sin(lon) * cl, q1 = sl, q2 = Math.cos(lon) * cl;
        const w0 = R[0] * q0 + R[3] * q1 + R[6] * q2, w1 = R[1] * q0 + R[4] * q1 + R[7] * q2, w2 = R[2] * q0 + R[5] * q1 + R[8] * q2;
        let md = 1e9;
        for (const nf of nearFrames) {
          const Rn = nf.R, p0 = Rn[0] * w0 + Rn[1] * w1 + Rn[2] * w2, p1 = Rn[3] * w0 + Rn[4] * w1 + Rn[5] * w2, p2 = Rn[6] * w0 + Rn[7] * w1 + Rn[8] * w2;
          const u = ((Math.atan2(p0, p2) / (2 * Math.PI) + 0.5) * FW), v = (0.5 - Math.asin(clamp(p1 / (Math.hypot(p0, p1, p2) || 1), -1, 1)) / Math.PI) * FH;
          const o = 4 * (clamp(Math.floor(v), 0, FH - 1) * FW + ((Math.floor(u) % FW + FW) % FW));
          const d = 0.5 * Math.abs(lum - (nf.px[o] + nf.px[o + 1] + nf.px[o + 2]) / 3)
                  + Math.abs((C[0][k] - C[1][k]) - (nf.px[o] - nf.px[o + 1]))
                  + Math.abs((C[2][k] - 0.5 * (C[0][k] + C[1][k])) - (nf.px[o + 2] - 0.5 * (nf.px[o] + nf.px[o + 1])));
          if (d < md) md = d;
        }
        if (md < 1e8) mot[k] = md;
      }
    }
  }
  const IM = integ(mot), IV = integ(motValid);
  // A camera that itself travels fast (a zipline) makes everything nearby move against what lies behind it: the
  // hillside under the rider and a house beside the cable were "moving things".  Where much of the scenery
  // differs like that between the frames, nothing is said to move.
  let nValid = 0, nMoved = 0;
  for (let k = 0; k < N; k++) if (motValid[k]) { nValid++; if (mot[k] > 20) nMoved++; }
  const steady = nValid > 0 && nMoved < 0.05 * nValid;
  window.lastPlaces = {moved: nValid ? +(nMoved / nValid).toFixed(3) : 0};
  const L = new Float32Array(N), A = new Float32Array(N), B = new Float32Array(N);
  for (let k = 0; k < N; k++) { L[k] = 0.5 * (C[0][k] + C[1][k] + C[2][k]) / 3; A[k] = C[0][k] - C[1][k]; B[k] = C[2][k] - (C[0][k] + C[1][k]) / 2; }
  const I = [integ(L), integ(A), integ(B)], PAIRS = [[1, 0], [0, 1], [0.71, 0.71], [-0.71, 0.71]];
  const sal = new Float32Array(N), isMov = new Uint8Array(N);
  for (let y = 8; y < H - 8; y++) {
    const lat = (0.5 - (y + 0.5) / H) * Math.PI, cl = Math.max(0.28, Math.cos(lat));
    for (let x = 0; x < W; x++) {
      const k = y * W + x;
      if (wyGrid[k] > 0.42 || wyGrid[k] < -0.58) continue;
      if (box(IE, x, y, 4) > 0.12 || (IP.length && box(IS, x, y, 3) > 0.45)) continue;
      const lon = ((x + 0.5) / W - 0.5) * 2 * Math.PI, q0 = Math.sin(lon) * Math.cos(lat), q1 = Math.sin(lat), q2 = Math.cos(lon) * Math.cos(lat);
      const w = [R[0] * q0 + R[3] * q1 + R[6] * q2, R[1] * q0 + R[4] * q1 + R[7] * q2, R[2] * q0 + R[5] * q1 + R[8] * q2];
      if (isSkippedCam(w, R) || (inCarrier && inCarrier(w))) continue;
      let best = 0;
      for (const c of [2, 4, 6]) {
        const dd = 2 * c + 3, c0 = box(I[0], x, y, c), c1 = box(I[1], x, y, c), c2 = box(I[2], x, y, c);
        let mn = 1e9, enclosed = true;
        for (const [ox, oy] of PAIRS) {
          const xP = ((Math.round(x + ox * dd / cl) % W) + W) % W, yP = Math.round(y + oy * dd);
          const xN = ((Math.round(x - ox * dd / cl) % W) + W) % W, yN = Math.round(y - oy * dd);
          if (yP < 0 || yP >= H || yN < 0 || yN >= H) { enclosed = false; break; }
          const d0P = c0 - box(I[0], xP, yP, c), d1P = c1 - box(I[1], xP, yP, c), d2P = c2 - box(I[2], xP, yP, c);
          const d0N = c0 - box(I[0], xN, yN, c), d1N = c1 - box(I[1], xN, yN, c), d2N = c2 - box(I[2], xN, yN, c);
          const dot = d0P * d0N + d1P * d1N + d2P * d2N;
          if (dot <= 35) { enclosed = false; break; }
          const mag = Math.min(Math.hypot(d0P, d1P, d2P), Math.hypot(d0N, d1N, d2N));
          if (mag < mn) mn = mag;
        }
        if (enclosed && mn < 1e8 && mn > best) best = mn;
      }
      if (best <= 0) continue;
      const vIn = Math.max(0.2, box(IV, x, y, 3)), vRing = box(IV, x, y, 16);
      const mIn = box(IM, x, y, 3) / vIn, mRing = Math.max(4, box(IM, x, y, 16) / Math.max(0.2, vRing));
      const mov = steady && nearFrames.length && vRing > 0.35 && mRing < 14 && mIn > 20 && mIn > 2.4 * mRing;
      if (mov) isMov[k] = 1;
      sal[k] = best * (mov ? 1 + clamp((mIn / mRing - 1.8) * 0.7, 0, 1.6) : 1.0);
    }
  }
  // The strongest places, one after the other, with what is not a thing left out.  Measured on a mountain path and
  // a zipline: the highest scores of all went to sunlit specks on ridge lines (small, with sky beside them) and
  // to blue gaps between clouds (sky themselves); a peak in the clouds, a dead tree, a patch of lichen measured
  // 10-17 degrees across.  So: not sky; and something small counts only away from the skyline and when it is strong.
  const found = []; let top = 0;
  for (let n = 0; n < 14 && found.length < 4; n++) {
    let bi = -1, bv = 0; for (let k = 0; k < N; k++) if (sal[k] > bv) { bv = sal[k]; bi = k; }
    if (bi < 0 || bv < 30 || (top && bv < 0.45 * top)) break;
    const x = bi % W, y = Math.floor(bi / W), lon = ((x + 0.5) / W - 0.5) * 2 * Math.PI, lat = (0.5 - (y + 0.5) / H) * Math.PI;
    const q = [Math.sin(lon) * Math.cos(lat), Math.sin(lat), Math.cos(lon) * Math.cos(lat)];
    const w = [R[0] * q[0] + R[3] * q[1] + R[6] * q[2], R[1] * q[0] + R[4] * q[1] + R[7] * q[2], R[2] * q[0] + R[5] * q[1] + R[8] * q[2]];
    const yp = dirYP(w), rad = estimateRadDeg(curPx, yp[0], yp[1], R);
    if (isMov[bi] || (box(IK, x, y, 2) < 0.5 && (rad >= 4.5 || (box(IK, x, y, 9) < 0.2 && bv >= 40)))) {
      if (!top) top = bv;
      found.push({t, yaw: yp[0], pitch: yp[1], w, rad, cls: isMov[bi] ? 'moving' : 'landmark', sc: bv / 100, hist: patchAppearHist(curPx, yp[0], yp[1], rad, R)});
    }
    const rSup = 18, sx = Math.max(1, Math.round(rSup / Math.max(0.2, Math.cos(lat))));
    for (let j = -rSup; j <= rSup; j++) for (let i = -sx; i <= sx; i++) { const yy = y + j, xx = ((x + i) % W + W) % W; if (yy >= 0 && yy < H) sal[yy * W + xx] = 0; }
  }
  // does this direction keep its colour at its place in the camera's own picture for seconds?  Then it belongs to
  // the camera: a strap on the rider's shirt was a "bear" at 0.55, twice
  found.fixed = w => {
    if (!IP.length) return false;
    const q0 = R[0] * w[0] + R[1] * w[1] + R[2] * w[2], q1 = R[3] * w[0] + R[4] * w[1] + R[5] * w[2], q2 = R[6] * w[0] + R[7] * w[1] + R[8] * w[2];
    const x = Math.round((Math.atan2(q0, q2) / (2 * Math.PI) + 0.5) * W - 0.5), y = Math.round((0.5 - Math.asin(clamp(q1, -1, 1)) / Math.PI) * H - 0.5);
    return box(IS, ((x % W) + W) % W, clamp(y, 0, H - 1), 4) > 0.6;
  };
  return found;
}
function nextNameFor(cls, holder) {
  if (holder && !objects.some(o => o.name === 'Camera holder')) return 'Camera holder';
  const base = holder ? 'Camera holder' : DET_LABELS[cls] || LAND_LABELS[cls] || (cls === 'moving' ? 'Moving thing' : 'Landmark');
  let n = holder ? 2 : 1; while (objects.some(o => o.name === `${base} ${n}`)) n++;
  return `${base} ${n}`;
}
// is there an object at this place already?  Narrowly: two hikers 4.6 degrees apart are two, and with "within 7 degrees" a girl
// next to one the person had marked themselves was never suggested
const knownAt = (t, yaw, pitch, within) => objects.some(o => { const at = objectAt(o, t); return at && angDistDeg(at[0], at[1], yaw, pitch) < within; });
const tick = () => new Promise(r => setTimeout(r, 0));
// ---- "Suggest in this frame": the detector on the paused frame, then at most a few places that stand out
async function suggestObjects() {
  if (batchJob || trk) return;
  if (!rot || video.readyState < 2 || video.seeking) { $('ostat').textContent = 'the frame is not on screen yet: try again in a moment'; return; }
  video.pause(); const t = shownT(), v = viewAt(now());
  if (!grabFrame()) { $('ostat').textContent = 'no frame to look at yet'; return; }
  const curPx = new Uint8ClampedArray(fpx), job = {stop: false}; batchJob = job; setBusyUI(true, 'Stop');
  try {
    // frames a moment and some seconds away (what moves; who carries the camera): asked for now, needed after the detector
    const nearT = [t - 0.45, t + 0.45].filter(x => x >= 0 && x <= S.duration - 0.08);
    const farT = [4, 8].map(d => (t - d >= 0 ? t - d : t + d)).filter(x => x >= 0 && x <= S.duration - 0.1);
    const others = fetchProxyFrames('w=960&ts=' + nearT.concat(farT).map(x => x.toFixed(3)).join(',')).catch(() => null);
    $('ostat').textContent = (finderLoading() || detLoading()) + 'looking for people, animals and vehicles ...';
    const fin = await ensureFinder(), det = fin ? null : await ensureDetector();
    // The frame as the camera took it, if the editor shows such frames when paused, is worth a moment's wait: a hiker
    // in the shade who scores 0.6-0.7 in it is not found at all in the small preview frame, nor is anyone far away.
    if ((fin || det) && fullOK() && !(stillShown() && stillLvl >= 2)) {
      $('ostat').textContent = 'waiting for the full-resolution frame ...';
      for (let i = 0; i < 40 && !job.stop && fullOK() && !(stillShown() && stillLvl >= 2); i++) await new Promise(r => setTimeout(r, 200));
    }
    let sem = {dets: [], nearCarrier: () => false};
    if ((fin || det) && !job.stop) sem = await detectFrame(det, 'screen', t, (fin ? FIN_RING : DET_RING).concat(DET_LOW, [[v[0], clamp(v[1], -48, 38), 50]]), curPx,
      {again: () => true, job, finder: fin, land: !!fin, fine: stillShown() && stillLvl >= 2, say: (i, n) => { $('ostat').textContent = `looking for people, animals and vehicles (view ${Math.floor(i) + 1} of ${n}) ...`; }});
    if (job.stop) { $('ostat').textContent = 'Stopped.'; return; }
    $('ostat').textContent = 'looking for places that stand out ...';
    const nearFrames = [], farPrevs = [], es = await others;
    if (es) for (const e of es) { const px = await decodeEntryPixels(e, false); if (Math.abs(e.t - t) < 1) nearFrames.push({t: e.t, R: rotAt(e.t), px}); else farPrevs.push(px); }
    else {                               // the frames did not come from the server: seek for them in the browser
      for (const x of nearT) { if (job.stop) break; const q = await frameBefore(x); if (q) nearFrames.push({t: x, R: rotAt(x), px: q}); }
      for (const x of farT) { if (job.stop) break; const q = await frameBefore(x); if (q) farPrevs.push(q); }
    }
    if (job.stop) { $('ostat').textContent = 'Stopped.'; return; }
    const places = detectClassical(t, curPx, nearFrames, farPrevs, sem.nearCarrier);       // a speck of rock beside the carrier's head is no landmark either
    const picks = sem.dets.filter(d => d.cls === 'person' || !places.fixed(d.w)).slice(0, 7); let extra = 0;
    for (const c of sem.stands || []) { if (picks.length >= 10) break; if (!picks.some(q => angDistDeg(q.yaw, q.pitch, c.yaw, c.pitch) < 6)) picks.push(c); }
    for (const c of places) {
      if (extra >= (sem.dets.length ? 2 : 3)) break;                       // people first: a frame with some gets few landmarks
      if (picks.some(p => angDistDeg(p.yaw, p.pitch, c.yaw, c.pitch) < 14)) continue;
      picks.push(c); extra++;
    }
    const kept = picks.filter(p => !knownAt(t, p.yaw, p.pitch, DET_LABELS[p.cls] ? Math.min(3, p.rad) : 6));
    kept.forEach(p => objects.push({name: nextNameFor(p.cls, p.holder), suggested: true, cls: p.cls, holder: !!p.holder, rad: p.rad, points: [[+t.toFixed(3), +p.yaw.toFixed(2), +p.pitch.toFixed(2)]],
      outlines: p.h && p.h.poly ? [{t: +t.toFixed(3), pts: p.h.poly, w: +p.h.angW.toFixed(1), h: +p.h.angH.toFixed(1), key: 1}] : [], shape: !DET_LABELS[p.cls] && !!(p.h && p.h.poly),
      note: p.holder ? `whoever holds the camera (${Math.round(p.sc * 100)}%)` : DET_LABELS[p.cls] ? `the detector's guess (${Math.round(p.sc * 100)}%)` : (p.cls === 'moving' ? 'moves against the scenery' : p.sep ? 'stands apart from what is around it' : 'stands out from what is around it')}));
    $('ostat').textContent = (kept.length ? `Found ${kept.length}: ${objects.slice(-kept.length).map(o => o.name).join(', ')}.` : 'Nothing new found in this frame.') +
      (fin || det ? '' : ` Neither the finder nor the object detector is available (${finderWhy || detWhy}): these are only places that stand out.`);
    if (kept.length) setDirty(true);
    buildObjects();
  } finally { batchJob = null; setBusyUI(false); }
}

// ---- Who and what is in a shot, each as one path ------------------------------------------------------------------
// Tracking by detection, as the literature on following several things at once does it (SORT / ByteTrack / OC-SORT,
// StrongSORT's linking of path pieces; long-term trackers re-detect over the whole picture after a loss):
//   1. Frames with detail: the camera file's key frames as 3840 px spheres, one every 0.67 s (shotFrames).  In the
//      small preview frames somebody 40 m away scored 0 at most moments, at 3840 px 0.2-0.7.
//   2. A path starts from a sure find (the rings of detectFrame, every few seconds) and is then followed frame by
//      frame with one view at the place it should have reached, sized to the thing.  There a faint box counts too
//      (from 0.08) if it has the path's colours: no single frame decides, a path does.
//   3. Colours are those of the trunk inside the detector's box (boxLook), not of a round patch around a point: the
//      patch shares the rock and the path behind people and scored different people as alike as one person at two
//      moments.
//   4. How far something can have got depends on how near it is: its height in the picture says so (trkGate).
//   5. Nobody leaves a sphere.  A path that ends was covered: it is looked for again by its colours wherever it can
//      have got to (the rings again), paths found later are followed backward to where they begin, and pieces that
//      fit in time, place, size and colours are joined, with the hidden stretch bridged.
const TK_HI = 0.3, TK_EVERY_S = 6, TK_SEARCH_S = 10, TK_LINK_S = 12, TK_WEAK_S = 5;
// How alike two sightings look (lookSim), measured on two clips: the same person at two moments 0.76 and more in
// nine of ten pairs (a hiker in pink 0.60 at worst, sun against shade; before and after a corner 0.69-0.92);
// different people about 0.5 (pink against grey and blue 0.44, 0.59 at nine of ten; beige against black 0.51 and
// 0.60).  So "different" is not near 0: what is not simply a path's next step has to reach 0.65-0.68 (with 0.55 a
// path on somebody in beige went over to a man in black who stood in front).  Colours do not tell everybody apart:
// two hikers in grey and blue against the camera holder's light-blue shirt scored 0.78 -- size and place do.
const TK_SIM_NEAR = 0.4, TK_SIM_AFTER = 0.65, TK_SIM_WEAK = 0.6, TK_SIM_BACK = 0.68, TK_SIM_ODD = 0.8;
// Where people look alike, colours decide nothing.  Eight people in the same helmets and suits: two different ones
// 0.82 alike in the middle (27 of 36 pairs at or over the 0.68 that joins two pieces), one of them against herself
// 0.90-0.97.  TK_ALIKE: somebody else about looks that much like a path -- then where its box should be counts for
// more than how the box looks; TK_SIM_OVER: by how much a box has to look more like a path than like somebody else
// who has no box in the frame, before the colours may say whose it is.
const TK_ALIKE = 0.75, TK_SIM_OVER = 0.06;
// Two boxes are one thing (sameBox) only if they are of a size: a hiker far behind, seen beside the camera holder's
// shoulder, has her centre inside his box -- and was thrown away as "him again" for as long as he stood there.
function boxInside(a, b) {               // how much of the smaller of two boxes lies in the larger (0 ... 1)
  const big = a.h.angW * a.h.angH >= b.h.angW * b.h.angH ? a.h : b.h, small = big === a.h ? b.h : a.h;
  const A = dirYP(big.c), B = dirYP(small.c), dx = wrap180(B[0] - A[0]) * Math.cos(A[1] * D2R), dy = B[1] - A[1];
  const ix = Math.min(big.angW / 2, dx + small.angW / 2) - Math.max(-big.angW / 2, dx - small.angW / 2), iy = Math.min(big.angH / 2, dy + small.angH / 2) - Math.max(-big.angH / 2, dy - small.angH / 2);
  return ix > 0 && iy > 0 ? ix * iy / Math.max(1e-6, small.angW * small.angH) : 0;
}
// How much of the smaller of two outlines lies in the larger (0 ... 1; null where one of them has none).  Two boxes
// of one person -- the upper half and the whole -- have outlines that lie in each other; somebody standing behind
// has an outline of their own, beside it.  (By boxes, "of a size" kept a second path from being started on the
// upper half of somebody -- unless the halves differed by more than three times in area: in a line of eight people
// in the same suits, the nearest one was given a second path that way, it took her boxes, and her first path went
// on with the next person in the line.)
function lineInside(pa, pb) {
  if (!pa || !pb || pa.length < 3 || pb.length < 3) return null;
  const y0 = pa[0][0], p0 = pa[0][1], c = Math.cos(p0 * D2R), flat = pl => pl.map(q => [wrap180(q[0] - y0) * c, q[1] - p0]);
  const area = pl => { let a = 0; for (let i = 0, j = pl.length - 1; i < pl.length; j = i++) a += (pl[j][0] - pl[i][0]) * (pl[j][1] + pl[i][1]); return Math.abs(a) / 2; };
  const has = (pl, x, y) => { let k = false; for (let i = 0, j = pl.length - 1; i < pl.length; j = i++) if ((pl[i][1] > y) !== (pl[j][1] > y) && x < (pl[j][0] - pl[i][0]) * (y - pl[i][1]) / (pl[j][1] - pl[i][1]) + pl[i][0]) k = !k; return k; };
  let A = flat(pa), B = flat(pb); if (area(A) > area(B)) [A, B] = [B, A];
  let x0 = 1e9, x1 = -1e9, y1 = -1e9, yy0 = 1e9; for (const q of A) { x0 = Math.min(x0, q[0]); x1 = Math.max(x1, q[0]); yy0 = Math.min(yy0, q[1]); y1 = Math.max(y1, q[1]); }
  let inA = 0, both = 0; const n = 20;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { const x = x0 + (i + 0.5) / n * (x1 - x0), y = yy0 + (j + 0.5) / n * (y1 - yy0); if (has(A, x, y)) { inA++; if (has(B, x, y)) both++; } }
  return inA >= 8 ? both / inA : null;
}
const LINE_SAME = 0.6;                   // of the smaller outline inside the larger: one thing
const lineArea = pl => { const y0 = pl[0][0], c = Math.cos(pl[0][1] * D2R); let a = 0; for (let i = 0, j = pl.length - 1; i < pl.length; j = i++) a += (wrap180(pl[j][0] - y0) - wrap180(pl[i][0] - y0)) * c * (pl[j][1] + pl[i][1]); return Math.abs(a) / 2; };      // square degrees
function lineHas(pl, yp) {               // does a direction lie inside an outline?
  const y0 = pl[0][0], c = Math.cos(pl[0][1] * D2R), x = wrap180(yp[0] - y0) * c, y = yp[1]; let k = false;
  for (let i = 0, j = pl.length - 1; i < pl.length; j = i++) { const xi = wrap180(pl[i][0] - y0) * c, xj = wrap180(pl[j][0] - y0) * c; if ((pl[i][1] > y) !== (pl[j][1] > y) && x < (xj - xi) * (y - pl[i][1]) / (pl[j][1] - pl[i][1]) + xi) k = !k; }
  return k;
}
function lineBox(rings) {                // the box around outlines: its middle [yaw, pitch], its width and height in degrees
  const y0 = rings[0][0][0]; let a = 1e9, b = -1e9, lo = 1e9, hi = -1e9;
  for (const r of rings) for (const q of r) { const x = wrap180(q[0] - y0); a = Math.min(a, x); b = Math.max(b, x); lo = Math.min(lo, q[1]); hi = Math.max(hi, q[1]); }
  const pc = (lo + hi) / 2; return {c: [wrap180(y0 + (a + b) / 2), pc], w: Math.max(0.2, (b - a) * Math.cos(pc * D2R)), h: Math.max(0.2, hi - lo)};
}
function boxIoU(A, B) {                  // two of the detector's boxes: intersection over union, on the sphere around the first
  const a = dirYP(A.c), b = dirYP(B.c), dx = wrap180(b[0] - a[0]) * Math.cos(a[1] * D2R), dy = b[1] - a[1];
  const ix = Math.min(A.angW / 2, dx + B.angW / 2) - Math.max(-A.angW / 2, dx - B.angW / 2), iy = Math.min(A.angH / 2, dy + B.angH / 2) - Math.max(-A.angH / 2, dy - B.angH / 2);
  if (ix <= 0 || iy <= 0) return 0;
  const inter = ix * iy; return inter / (A.angW * A.angH + B.angW * B.angH - inter);
}
const twinBox = (a, b) => { const r = (a.h.angW * a.h.angH) / Math.max(1e-6, b.h.angW * b.h.angH); return r < 3 && r > 1 / 3 && sameBox(a, b); };
let detLooks = false, detTap = null, detTexStill = false, shotScan = null;
const shotKey = sh => `${sh.start.toFixed(3)}|${sh.end.toFixed(3)}`;
const median = a => { const s = a.slice().sort((x, y) => x - y), n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])) : 0; };

// The colours of what a box holds, from the view it was found in (detBuf still holds that view): of a person the
// trunk, of anything else the middle.  Two histograms: the colours as they are, and the colours without their
// brightness (somebody walks from the sun into the shade).
function boxLook(h, buf, size) {           // buf, size: the view's pixels as WebGL read them (rows bottom first); the page's detector's view if left out
  buf = buf || detBuf; size = size || DET_SZ;
  const person = h.cls === 'person', fx = person ? 0.28 : 0.2, fy0 = person ? 0.18 : 0.2, fy1 = person ? 0.56 : 0.8, k = size / DET_SZ;
  const x0 = (h.x + fx * h.bw) * k, xs = (1 - 2 * fx) * h.bw * k, y0 = (h.y + fy0 * h.bh) * k, ys = (fy1 - fy0) * h.bh * k;
  const nx = clamp(Math.round(xs / 2), 3, 16), ny = clamp(Math.round(ys / 2), 3, 16), rgb = new Float32Array(216), ch = new Float32Array(100);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const x = clamp(Math.round(x0 + (i + 0.5) / nx * xs), 0, size - 1), y = clamp(Math.round(y0 + (j + 0.5) / ny * ys), 0, size - 1);
    const o = ((size - 1 - y) * size + x) * 4, r = buf[o], g = buf[o + 1], b = buf[o + 2];
    const fr = r / 255 * 5, fg = g / 255 * 5, fb = b / 255 * 5, r0 = Math.min(4, Math.floor(fr)), g0 = Math.min(4, Math.floor(fg)), b0 = Math.min(4, Math.floor(fb)), ar = fr - r0, ag = fg - g0, ab = fb - b0;
    for (let c = 0; c < 8; c++) rgb[(r0 + (c & 1)) * 36 + (g0 + ((c >> 1) & 1)) * 6 + b0 + (c >> 2)] += ((c & 1) ? ar : 1 - ar) * ((c & 2) ? ag : 1 - ag) * ((c & 4) ? ab : 1 - ab);
    const s = r + g + b + 30, u = clamp(((r - g) / s * 1.6 + 0.5) * 9, 0, 8.999), v = clamp(((b - 0.5 * (r + g)) / s * 1.6 + 0.5) * 9, 0, 8.999), u0 = Math.floor(u), v0 = Math.floor(v), au = u - u0, av = v - v0;
    ch[u0 * 10 + v0] += (1 - au) * (1 - av); ch[(u0 + 1) * 10 + v0] += au * (1 - av); ch[u0 * 10 + v0 + 1] += (1 - au) * av; ch[(u0 + 1) * 10 + v0 + 1] += au * av;
  }
  const n = nx * ny; for (let q = 0; q < 216; q++) rgb[q] /= n; for (let q = 0; q < 100; q++) ch[q] /= n;
  return {rgb, ch};
}
const histSim = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += Math.sqrt(a[i] * b[i]); return s; };
const lookSim = (a, b) => (a && b ? 0.5 * (histSim(a.rgb, b.rgb) + histSim(a.ch, b.ch)) : 0.5);
const lookMix = (a, b, k) => ({rgb: a.rgb.map((v, i) => (1 - k) * v + k * b.rgb[i]), ch: a.ch.map((v, i) => (1 - k) * v + k * b.ch[i])});
const lookMean = ls => { ls = ls.filter(Boolean); if (!ls.length) return null; let m = ls[0]; for (let i = 1; i < ls.length; i++) m = lookMix(m, ls[i], 1 / (i + 1)); return m; };
function boxDet(h, i, t) {               // a box of the detector as a sighting: where to aim, its top, its size
  const cx = h.x + 0.5 * h.bw, aim = dirYP(h.toW(cx, h.y + (h.cls === 'person' ? 0.40 : 0.50) * h.bh)), top = dirYP(h.toW(cx, h.y));
  return {i, t, cls: h.cls, sc: h.sc, yaw: aim[0], pitch: aim[1], top, head: dirYP(h.toW(cx, h.y + 0.14 * h.bh)), angW: h.angW, angH: h.angH, look: h.look, poly: h.poly || null, h, tr: null, under: 0,
          cut: h.x < 6 || h.y < 6 || h.x + h.bw > DET_SZ - 6 || h.y + h.bh > DET_SZ - 6};
}

// The frames a shot is followed on: the camera file's key frames (fetched in parts while the first are worked on),
// or, where those cannot be stitched (a dive-case plan), frames of the preview video at the same rate.
const stripParts = new Map();
function stripPart(t0, t1, every) {
  const key = `${every}|${t0.toFixed(3)}|${t1.toFixed(3)}`;
  let p = stripParts.get(key);
  if (p) stripParts.delete(key);
  else { p = fetchFrames(`/api/strip?t0=${t0.toFixed(4)}&t1=${t1.toFixed(4)}&w=${Math.min(S.strip.w, maxTex)}&every=${every}`); p.catch(() => stripParts.delete(key)); }
  stripParts.set(key, p);                // the part used last is the last to go
  while (stripParts.size > 14) stripParts.delete(stripParts.keys().next().value);
  return p;
}
async function shotFrames(sh) {
  if (S.strip && S.strip.available) {
    let keys = S.strip.keys.filter(t => t >= sh.start - 0.02 && t <= sh.end + 0.02);
    if (keys.length >= 3) {
      const every = Math.max(1, Math.ceil(keys.length / 260)), PART = 12, parts = [];      // a very long shot: every other key frame
      keys = keys.filter((_, i) => i % every === 0);
      for (let a = 0; a < keys.length; a += PART) parts.push([keys[a], keys[Math.min(keys.length, a + PART) - 1]]);
      const load = k => stripPart(parts[k][0], parts[k][1], every);
      const first = await load(0).catch(() => null);         // cannot be stitched after all: the preview's frames
      if (first && first.length) return {sharp: true, times: keys, every, get: async (i, dir) => {
        const k = Math.floor(i / PART), nx = k + (dir < 0 ? -1 : 1);
        if (nx >= 0 && nx < parts.length) load(nx).catch(() => 0);
        const es = await load(k); return es.find(e => Math.abs(e.t - keys[i]) < 0.02) || null;
      }};
    }
  }
  const es = [];
  for (let a = sh.start; a < sh.end - 0.05; a += 16) es.push(...await fetchProxyFrames(`t0=${a.toFixed(3)}&t1=${Math.min(sh.end, a + 16).toFixed(3)}&fps=1.5&w=1664`));
  return {sharp: false, times: es.map(e => e.t), get: async i => es[i] || null};
}
function showBitmap(bm, sharp) {             // a frame into the texture the detector's views are cut from
  ensureDetTargets();
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, detTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bm);
  bindTex(0, tex); detTexStill = !!sharp;
}

// How far a thing can have got in dt seconds: something as tall as a person that is `size` degrees high stands
// 1.7 / tan(size) metres away, and what walks there crosses atan(2.2 / distance) a second.  A hiker 18 degrees
// tall who went behind a corner came out 47 degrees away three seconds later; one 8 degrees tall cannot.
function trkGate(tr, dt) {
  if (tr.holder) return 30;
  const s = clamp(tr.size, 2, 60), k = tr.cls === 'person' ? 1.3 : 3;
  return Math.min(150, Math.max(3, 0.6 * s) + Math.atan(k * Math.tan(s * D2R)) / D2R * dt);
}
// A path's own view: the thing fills four tenths of it.  Somebody 8-13 degrees tall scored 0.05-0.2 in views of
// 40-44 degrees and 0.3-0.7 in views of 16-26; if the thing is not in it, a view twice as wide follows.
const trkFov = tr => (tr.holder ? 90 : clamp(2.4 * Math.max(tr.size, tr.wid), 16, 64));
function trkPredict(tr, t) {
  const st = tr.st, last = st.last, dt = Math.abs(t - last.t);
  if (tr.holder) {                       // whoever holds the camera keeps their place in the camera's own picture
    const A = rotAt(last.t), B = rotAt(t), w = ypDir(last.yaw, last.pitch);
    const q = [A[0] * w[0] + A[1] * w[1] + A[2] * w[2], A[3] * w[0] + A[4] * w[1] + A[5] * w[2], A[6] * w[0] + A[7] * w[1] + A[8] * w[2]];
    return dirYP([B[0] * q[0] + B[3] * q[1] + B[6] * q[2], B[1] * q[0] + B[4] * q[1] + B[7] * q[2], B[2] * q[0] + B[5] * q[1] + B[8] * q[2]]);
  }
  const k = Math.min(dt, 3);
  return [wrap180(last.yaw + st.v[0] * k), clamp(last.pitch + st.v[1] * k, -85, 85)];
}
function trkSize(tr, d, dt, both) {       // is the box of the path's size?  -> how far off (log), null: no
  const rh = Math.log(Math.max(1, d.angH) / Math.max(1, tr.size)), rw = Math.log(Math.max(0.5, d.angW) / Math.max(0.5, tr.wid)), lim = Math.min(1.0, 0.5 + 0.08 * dt);
  if (d.cut ? Math.min(rh, rw) > lim : Math.min(Math.abs(rh), Math.abs(rw)) > lim) return null;
  // both: as tall *and* as wide (a box that is not a path's plain next step: a man 9 x 20 degrees was "found again" for
  // a woman of 22 x 37, his height within the allowance 2.7 s after she was lost and his width not asked about)
  if (both && !d.cut && Math.max(Math.abs(rh), Math.abs(rw)) > lim) return null;
  return Math.min(Math.abs(rh), Math.abs(rw));
}
// What a path is called is voted from its sightings as it goes -- "person" as soon as three tenths of the score says
// so, as at the end -- and a name that carries a fifth of the score so far is one of its names too: somebody seen
// from above is "person", "dog", "bear" and "cat" in turn, and a path that began on a "dog" box of her was looked for
// among dogs once it was lost.  A name it was surely called twice (0.5) is one of its names as well: marked where she
// was "dog", she had been "person" at 0.89 and 0.86 and a tenth short of a fifth of the score.
const trkVote = names => { let tot = 0, top = null; for (const k in names) { tot += names[k]; if (top === null || names[k] > names[top]) top = k; } return (names.person || 0) >= 0.3 * tot ? 'person' : top; };
const trkNamed = (tr, cls) => { if (cls === tr.cls || (tr.sureAs && tr.sureAs[cls] >= 2)) return true; const n = tr.names; if (!n) return false; let tot = 0; for (const k in n) tot += n[k]; return (n[cls] || 0) >= 0.2 * tot; };
const oneBox = (a, b) => sameBox({h: a.h, cls: ''}, {h: b.h, cls: ''});       // the same box, whatever the two are called
// Does a sighting fit a path?  Place (within what the thing can have moved), size, colours; a faint box has to
// look more like it than a sure one.  back: the path was lost and is looked for again, anywhere it can have got to.
function trkFit(tr, d, t, back, plain) {
  if (d.tr || (d.no && d.no.includes(tr))) return null;
  // Another name on the path's own box is the same thing misnamed: a woman walking in front of the camera, seen from
  // above and behind (dark hair, dark jacket), was "person" at 0.69, then "dog" at 0.71 and "bear" at 0.52, the box on
  // her every time -- and her path, which only took boxes of its own name, ended after four seconds.  So the name
  // does not count where a box is the path's plain next step; anywhere else it still has to be the path's.
  const named = trkNamed(tr, d.cls);
  const st = tr.st, dt = Math.abs(t - st.last.t), to = tr.holder && !d.holder ? d.head : [d.yaw, d.pitch];
  // The holder: any tall box where the holder is in the camera's own picture -- the one that looks most like them,
  // whole rather than cut.  (By place and score alone, a piece of the holder cut by the view's edge was taken, the
  // whole of him was followed as "somebody else", and at the next frame the holder's path took the box of the woman
  // standing next to him.)
  // d.grip (set with the finder): the box holds the camera's handle, or lies at it -- as the holder's boxes do
  // (detectFrame).  The holder's path takes no other box, and is given its box first (assign); a box at the handle
  // that lies in the holder's box, or any such box while the holder has none, is the holder's and no other path's
  // (d.hold) -- not every box at the handle: somebody who walks under a camera held up on a stick is at the handle
  // too, and a woman's own box was refused her there while a piece of the holder beside it was not.  Before that:
  // without that a woman's path took the holder's box in every frame in which she had none of her own (once for the
  // rest of the shot), and the holder's path took hers when he had none.
  if (tr.holder ? d.grip === false : d.hold && !(2 * (tr.grips || 0) > tr.obs.length)) return null;
  if (tr.holder) {
    // (not a faint box: one of 0.07, cut by the view, 29 degrees off was taken in the second frame, the holder's place
    // was wrong from then on, and nobody held his boxes when the woman next to him was followed)
    const dist = angDistDeg(st.p[0], st.p[1], to[0], to[1]); if (d.angH < 14 || dist > 30 || d.sc < 0.2) return null;
    const sim = tr.look0 && d.look ? Math.max(lookSim(tr.look0, d.look), lookSim(tr.lookA, d.look)) : 1;
    return {cost: dist / 30 - d.sc + 1.2 * (1 - sim) + (d.cut ? 0.25 : 0), dist, sim};
  }
  // How far from where it should be: from the stretch between where it was and where it would be had it kept moving.
  // Somebody near the camera stops and starts (she walked up to him at 28 degrees a second and stood still: two frames
  // later her path expected her 27 degrees further on and gave her up).
  let dist = 1e9;
  if (st.c) dist = angDistDeg(st.p[0], st.p[1], to[0], to[1]);       // followed there through the frames in between (carry): that is the place
  else { const dy = wrap180(st.p[0] - st.last.yaw), dp = st.p[1] - st.last.pitch; for (let k = 0; k <= 4; k++) dist = Math.min(dist, angDistDeg(st.last.yaw + dy * k / 4, clamp(st.last.pitch + dp * k / 4, -89, 89), to[0], to[1])); }
  if (dist > st.g) return null;
  // How far beside its expected place a path's plain next step may lie: seven tenths of the thing's size -- but where
  // somebody who looks like it is that near (tr.crowd, set in assign), six tenths of its width: in a line of people in
  // the same suits the nearest one's path took the next one's box, 14 degrees off, in every frame in which the finder
  // had no box of her (her own boxes lay 1-7 degrees from where she was expected, she is 20 degrees wide and 41 tall).
  // There a box that is no plain next step is nobody's: neither colours nor place can say whose.
  const near = tr.crowd ? Math.max(3, 0.6 * tr.wid) : Math.max(2.5, 0.7 * Math.max(tr.size, tr.wid));
  if (!named && (back || st.miss > 1 || dist > near)) return null;
  // a faint box only where the path's own box should be, and only while the path is fresh (a hiker's path went on
  // to a rock face 12 degrees away on boxes of 0.2 and 0.09 after the hiker behind her had covered her)
  const faint = d.sc < TK_HI;
  if (faint && !back && (st.miss > 1 || dist > near)) return null;
  // the size: height or width as before, give or take.  A box the view's edge cut can only be too small -- one that
  // is larger all the same is somebody nearer (the camera holder's face in a view of hikers far behind)
  const rs = trkSize(tr, d, dt, back || st.miss > 1); if (rs === null) return null;
  // A small box inside the box of somebody much nearer is a part of them, or lies behind them: a hiker in blue who
  // had gone out of sight was "found again" on the camera holder's light-blue shirt, by its colours.  Only a sure box
  // right where a fresh path expects its own counts there (she walks past his shoulder).
  if (d.under > 22 && d.under > 1.8 * tr.size && (back || faint || st.miss > 1 || dist > near)) return null;
  const sim = Math.max(lookSim(tr.look0, d.look), lookSim(tr.lookA, d.look));
  const step1 = st.miss <= 1 && dist <= near;       // the path's plain next step
  // (faint and under another name at once -- "cat 0.15" on the same woman, right under the camera: only if it looks much like the path)
  if (sim < (back ? TK_SIM_BACK : faint && !named ? TK_SIM_ODD : faint || !named ? TK_SIM_WEAK : step1 ? TK_SIM_NEAR : TK_SIM_AFTER)) return null;
  // plain: the plain next steps are given out first (assign), and a box that is not one -- beside where it was
  // expected, after a gap, found again -- only then: by that time whoever has a box in this frame has it.  If somebody
  // else who has none can have got here, is of the size, and looks as much like the box, the colours cannot say whose
  // it is, and it stays nobody's: the path ends there and whoever it is gets a new one from the rings.
  if (plain !== undefined && plain !== step1) return null;
  if (tr.crowd && (back || !step1)) return null;
  if (!step1 || back) for (const x of tr.peers || []) {
    const xs = x.st; if (!xs || xs.done || xs.hit || x.dead || !xs.p) continue;
    if (Math.max(lookSim(x.look0, d.look), lookSim(x.lookA, d.look)) < sim - TK_SIM_OVER) continue;
    if (angDistDeg(xs.p[0], xs.p[1], d.yaw, d.pitch) <= xs.g && trkSize(x, d, Math.abs(t - xs.last.t)) !== null) return null;
  }
  if (back) return {cost: -sim + 0.25 * dist / st.g, dist, sim};
  // (somebody about looks like this path: then the place and the size say whose box it is, the colours next to nothing)
  if ((tr.rival || 0) >= TK_ALIKE) return {cost: dist / near + 0.25 * (1 - sim) + rs - 0.2 * Math.min(d.sc, 0.6), dist, sim};
  return {cost: dist / st.g + 1.2 * (1 - sim) + 0.5 * rs - 0.4 * Math.min(d.sc, 0.6), dist, sim};
}

// opt.seed {t, yaw, pitch, rad}: follow the one thing there, forward and backward (null: nothing the detector knows).
// Without a seed: everybody and everything the rings find anywhere in the shot.
async function trackEngine(sh, opt) {
  const det = opt.det, fin = !!opt.fin, job = opt.job, say = opt.say || (() => 0), t00 = performance.now();
  const F = await shotFrames(sh), N = F.times.length;
  if (N < 2) return null;
  const gapT = (F.times[N - 1] - F.times[0]) / (N - 1), tracks = [], log = [], at = F.times.map(() => []), stat = {views: 0, decode: 0, frames: 0, sharp: F.sharp};
  // Frames are decoded while the ones before them are looked at (a 3840 px JPEG takes 0.12 s off the main thread,
  // putting it into the texture 0.03 s, a view through the detector 0.085 s): the next two are asked for as soon
  // as one is up.
  let shown = -1;
  const pics = new Map(), pic = (i, dir) => {
    if (i < 0 || i >= N) return null;
    if (!pics.has(i)) {
      pics.set(i, F.get(i, dir).then(e => (e ? createImageBitmap(new Blob([e.bytes], {type: 'image/jpeg'}), {premultiplyAlpha: 'none', colorSpaceConversion: 'none'}) : null)).catch(() => null));
      for (const k of [...pics.keys()]) if (Math.abs(k - i) > 3) { pics.get(k).then(b => b && b.close()); pics.delete(k); }
    }
    return pics.get(i);
  };
  const show = async (i, dir) => {
    if (shown === i) return true;
    const a = performance.now(), bm = await pic(i, dir); if (!bm) return false;
    showBitmap(bm, F.sharp); shown = i; stat.decode += performance.now() - a; stat.frames++;
    pic(i + (dir < 0 ? -1 : 1), dir); pic(i + (dir < 0 ? -2 : 2), dir);
    return true;
  };
  const whole = h => !(h.bw > 0.85 * DET_SZ && h.bh > 0.85 * DET_SZ);            // "the whole view is one": says nothing
  let bigs = [];                           // the frame's boxes of people near the camera, those that fill a view among them
  const sift = (hs, i) => { const out = []; for (const h of hs) { const d = boxDet(h, i, F.times[i]); if (h.cls === 'person' && h.sc >= TK_HI && (h.angH > 22 || !whole(h))) bigs.push(d); if (whole(h)) out.push(d); } return out; };
  // views are looked at by the finder when it is there (several in one request), else by the detector in the page
  const lookMany = async (i, vs) => {
    stat.views += vs.length;
    if (!fin) return vs.map(v => sift(detectTile(det, 'detTex', F.times[i], v[0], v[1], v[2]), i));
    const out = new Array(vs.length);
    for (const wide of [false, true]) {          // the narrow views in one request, the wide ones in another
      const idx = vs.map((v, k) => k).filter(k => (vs[k][2] >= FIN_WIDE) === wide); if (!idx.length) continue;
      (await findTiles('detTex', F.times[i], idx.map(k => vs[k]), wide ? S.finder.size : FIN_NEAR_PX, DET_HINT)).forEach((hs, j) => { out[idx[j]] = sift(hs, i); });
    }
    return out;
  };
  const lookAt = async (i, yaw, pitch, fov) => (await lookMany(i, [[yaw, pitch, fov]]))[0];
  const pour = (pool, ds) => { for (const d of ds) { const k = pool.findIndex(p => (p.cls === d.cls ? twinBox(p, d) : sameBox(p, d))); if (k < 0) pool.push(d); else if (!pool[k].tr && (pool[k].cut && !d.cut || (pool[k].cut === d.cut && d.sc > pool[k].sc))) pool[k] = d; } };
  const cover = pool => { for (const d of pool) { d.under = 0; for (const B of bigs) if (B.h !== d.h && B.angH > 1.5 * d.angH && inBox(B.h, d.h.c, 0)) d.under = Math.max(d.under, B.angH); } };
  const state = (tr, dir) => {
    const o = tr.obs, last = dir > 0 ? o[o.length - 1] : o[0], nxt = dir > 0 ? o[o.length - 2] : o[1];
    let v = [0, 0];
    if (nxt && Math.abs(last.t - nxt.t) < 2.5 * gapT) { const dt = Math.abs(last.t - nxt.t); v = [wrap180(last.yaw - nxt.yaw) / dt, (last.pitch - nxt.pitch) / dt]; }
    const strong = (dir > 0 ? o.slice().reverse() : o).find(x => x.sc >= TK_HI) || last;
    // (the size it has at the end it goes on from: followed forward to where she stood 54 degrees tall and then taken up
    // backward from where she was 34, a woman's path allowed its next step anywhere within 38 degrees)
    const good = o.filter(x => !x.cut && x.sc >= TK_HI), end = dir > 0 ? good.slice(-5) : good.slice(0, 5);
    if (end.length && !tr.holder) { tr.size = median(end.map(x => x.angH)); tr.wid = median(end.map(x => x.angW)); }
    return {dir, last, v, miss: 0, strong, done: false, hit: null, p: null, g: 0};
  };
  const see = (tr, d, dir) => {
    d.tr = tr; if (d.grip) tr.grips = (tr.grips || 0) + 1;
    if (!tr.holder) { (tr.names = tr.names || {})[d.cls] = (tr.names[d.cls] || 0) + d.sc; tr.cls = trkVote(tr.names); if (d.sc >= 0.5) (tr.sureAs = tr.sureAs || {})[d.cls] = (tr.sureAs[d.cls] || 0) + 1; }
    if (tr.holder && !d.holder) { d.yaw = d.head[0]; d.pitch = d.head[1]; }
    const o = {i: d.i, t: d.t, yaw: d.yaw, pitch: d.pitch, top: d.top, sc: d.sc, angW: d.angW, angH: d.angH, cut: d.cut, look: d.look, poly: d.poly, h: d.h, cls: tr.cls, said: d.cls, how: d.how || ''};
    if (dir > 0) tr.obs.push(o); else tr.obs.unshift(o);
    at[d.i].push({tr, o});
    const st = tr.st;
    if (st) {
      const dt = Math.abs(o.t - st.last.t) || 1e-3, vy = wrap180(o.yaw - st.last.yaw) / dt, vp = (o.pitch - st.last.pitch) / dt;
      st.v = dt < 2.5 * gapT ? (st.miss === 0 && tr.obs.length > 2 ? [0.5 * vy + 0.5 * st.v[0], 0.5 * vp + 0.5 * st.v[1]] : [vy, vp]) : [0, 0];
      st.last = o; st.miss = 0;
      if (o.sc >= TK_HI) st.strong = o;
      else if (Math.abs(o.t - st.strong.t) > TK_WEAK_S) {          // only faint boxes for seconds: that is no longer it
        const gone = tr.obs.filter(x => dir * (x.i - st.strong.i) > 0);
        tr.obs = tr.obs.filter(x => !gone.includes(x)); gone.forEach(x => { at[x.i] = at[x.i].filter(y => y.o !== x); });
        st.last = st.strong; st.v = [0, 0]; st.miss = 9;
      }
    }
    const good = tr.obs.filter(x => !x.cut && x.sc >= TK_HI), near = dir > 0 ? good.slice(-5) : good.slice(0, 5);
    if (near.length) { tr.size = median(near.map(x => x.angH)); tr.wid = median(near.map(x => x.angW)); }
    if (o.look && !o.cut && (o.sc >= 0.4 || !tr.sure)) {
      if (o.sc >= 0.4 && !tr.sure) { tr.sure = true; tr.look0 = o.look; tr.lookA = o.look; }
      else if (!tr.look0) { tr.look0 = o.look; tr.lookA = o.look; }
      else tr.lookA = lookMix(tr.lookA, o.look, 0.25);
    }
  };
  const start = (d, dir) => { const tr = {id: tracks.length, cls: d.cls, holder: !!d.holder, obs: [], look0: null, lookA: null, sure: false, size: d.angH, wid: d.angW, st: null, dead: false}; tracks.push(tr); if (fin && d.grip === undefined) d.grip = grip(d, d.t); see(tr, d, dir); tr.st = state(tr, dir); return tr; };
  // Between two key frames (carry).  Where people look alike, a path can only be told from its neighbour's by where
  // its box is -- and from one key frame to the next, 0.67 s, a person moves half the width of their box in the
  // middle and more than the whole width one time in ten: the next person in a line is then as good a "next step"
  // as the person.  So for a path that has a look-alike within reach (tr.crowd), and is large enough to be seen in
  // the preview (MID_MIN), the box is followed through the preview's frames in between, every fourth (0.13 s: a tenth
  // of a width a frame), by how much each frame's box lies on the last one, as trackers that work on every frame of a
  // video do.  It arrives at the next key frame with the place its box should have there (st.c), and the narrow
  // allowance for the next step (trkFit) is then safe.  Only those paths, only with the finder; a look through a shot
  // with nobody alike costs nothing more.
  const MID_MIN = 12, midParts = new Map();
  const midFrames = async (ta, tb) => {
    const ka = F.times.findIndex(x => Math.abs(x - ta) < 0.02); if (ka < 0) return [];
    const k0 = ka - (ka % 9);
    let pr = midParts.get(k0);
    if (!pr) {
      pr = fetchProxyFrames(`t0=${F.times[k0].toFixed(4)}&t1=${(F.times[Math.min(N - 1, k0 + 9)] + 0.5 / S.fps).toFixed(4)}&fps=${(S.fps / 4).toFixed(3)}&w=1664`).catch(() => []);
      midParts.set(k0, pr); if (midParts.size > 3) midParts.delete(midParts.keys().next().value);
    }
    return (await pr).filter(e => e.t > ta + 0.02 && e.t < tb - 0.02);
  };
  const carry = async (cs, i, j) => {
    for (const tr of cs) tr.st.c = null;
    if (!fin || !cs.length || F.every > 1 || !F.sharp) return;
    const ta = Math.min(F.times[i], F.times[j]), tb = Math.max(F.times[i], F.times[j]); if (tb - ta > 1.2) return;
    let es = await midFrames(ta, tb); if (!es.length) return;
    if (j < i) es = es.slice().reverse();
    const cur = new Map(cs.map(tr => [tr, {box: tr.st.last.h, miss: 0}]));
    for (const e of es) {
      if (job.stop) return;
      const on = cs.filter(tr => cur.get(tr)); if (!on.length) break;
      const bm = await createImageBitmap(new Blob([e.bytes], {type: 'image/jpeg'})).catch(() => null); if (!bm) continue;
      if (!aheadTex) aheadTex = mkTex();
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, aheadTex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, bm); bindTex(0, tex); bm.close();
      const views = on.map(tr => { const b = cur.get(tr).box, c = dirYP(b.c); return [c[0], clamp(c[1], -82, 82), clamp(2.4 * Math.max(b.angW, b.angH), 22, 100)]; });
      const sets = await findTiles('ahead', e.t, views, FIN_NEAR_PX); stat.views += views.length; stat.mid = (stat.mid || 0) + 1;
      // each path the box that lies most on its last one and is of its size; a box goes to one path
      const pairs = [];
      on.forEach((tr, k) => { const b = cur.get(tr).box; for (const x of sets[k]) {
        if (x.sc < DET_HINT) continue;
        const cut = x.x < 6 || x.y < 6 || x.x + x.bw > DET_SZ - 6 || x.y + x.bh > DET_SZ - 6, rw = Math.log(x.angW / b.angW), rh = Math.log(x.angH / b.angH);
        if (cut ? Math.max(rw, rh) > 0.35 : Math.max(Math.abs(rw), Math.abs(rh)) > 0.35) continue;
        const u = boxIoU(b, x); if (u >= (cut ? 0.2 : 0.35)) pairs.push({tr, x, u, cut});
      } });
      pairs.sort((p, q) => q.u - p.u);
      const got = new Set(), used = [];
      for (const p of pairs) { if (got.has(p.tr) || used.some(y => boxIoU(y, p.x) > 0.6)) continue; got.add(p.tr); used.push(p.x); const c = cur.get(p.tr); c.miss = 0; if (!p.cut) c.box = p.x; }
      for (const tr of on) if (!got.has(tr) && ++cur.get(tr).miss > 1) cur.set(tr, null);
    }
    for (const tr of cs) { const c = cur.get(tr); if (c && c.box !== tr.st.last.h) { const b = c.box, aim = dirYP(b.toW(b.x + 0.5 * b.bw, b.y + (b.cls === 'person' ? 0.40 : 0.50) * b.bh)); tr.st.c = {yaw: aim[0], pitch: aim[1], box: b}; stat.carried = (stat.carried || 0) + 1; } else if (!c) stat.dropped = (stat.dropped || 0) + 1; }
  };
  const grip = (d, t) => { const R = rotAt(t), g = [-R[3], -R[4], -R[5]]; return inBox(d.h, g, 0.15) || Math.acos(clamp(d.h.c[0] * g[0] + d.h.c[1] * g[1] + d.h.c[2] * g[2], -1, 1)) / D2R - 0.5 * Math.max(d.angW, d.angH) <= HOLD_OFF; };
  // the holder's box in the frame of time t: what the holder's path was just given, or has there from an earlier pass
  const holderBox = t => { const hh = tracks.find(tr => tr.holder && !tr.dead && tr.st && tr.st.hit), k = F.times.indexOf(t), was = !hh && k >= 0 ? at[k].find(x => x.tr.holder && !x.tr.dead) : null; return hh ? hh.st.hit : was ? was.o : null; };
  const held = (x, t) => { if (!fin || !(x.grip === undefined ? grip(x, t) : x.grip)) return false; const H = holderBox(t); return !H || x === H || boxInside(x, H) >= 0.5; };
  const assign = (trs, pool, t, back) => {
    cover(pool);
    if (fin) for (const d of pool) if (d.grip === undefined) d.grip = grip(d, t);
    if (!back) {                           // whoever holds the camera first
      const pairs = [];
      for (const tr of trs) if (tr.holder && !tr.st.hit) for (const d of pool) { if (d.tr) continue; const f = trkFit(tr, d, t, false); if (f) pairs.push({tr, d, f}); }
      pairs.sort((a, b) => a.f.cost - b.f.cost);
      for (const p of pairs) if (!p.tr.st.hit && !p.d.tr) { p.tr.st.hit = p.d; p.d.tr = p.tr; p.d.fit = p.f; }
    }
    for (const d of pool) d.hold = held(d, t);
    // who looks like whom (the holder apart: the holder's boxes are told by the handle)
    const folk = tracks.filter(x => !x.dead && !x.holder && x.lookA && x.obs.length && x.obs[0].t - TK_LINK_S <= t && t <= x.obs[x.obs.length - 1].t + TK_LINK_S);
    for (const tr of trs) {
      tr.peers = folk.filter(x => x !== tr && x.st && !x.side); tr.rival = tr.holder || !tr.lookA ? 0 : Math.max(0, ...folk.filter(x => x !== tr).map(x => lookSim(tr.lookA, x.lookA)));
      // crowd: somebody who looks like this path is expected within its usual reach (or was last seen there) -- for a
      // path that can be followed between key frames (carry); a smaller one would only be cut into pieces by the narrow
      // allowance (two hikers 8-10 degrees tall who walk together came out as three pieces, differently divided)
      const R = Math.max(2.5, 0.7 * Math.max(tr.size, tr.wid)), P = tr.st.p;
      tr.crowd = !tr.holder && !!tr.lookA && !!P && Math.max(tr.size, tr.wid) >= MID_MIN && folk.some(x => x !== tr && lookSim(tr.lookA, x.lookA) >= TK_ALIKE && (() => { const q = x.st && x.st.p ? x.st.p : (() => { let b = x.obs[0]; for (const o of x.obs) if (Math.abs(o.t - t) < Math.abs(b.t - t)) b = o; return Math.abs(b.t - t) <= 2 ? [b.yaw, b.pitch] : null; })(); return q && angDistDeg(q[0], q[1], P[0], P[1]) <= R + 0.5 * Math.max(x.size, x.wid); })());
    }
    for (const plain of back ? [undefined] : [true, false]) {
      const pairs = [];
      for (const tr of trs) if (!tr.st.hit) for (const d of pool) { if (d.tr) continue; const f = trkFit(tr, d, t, back, plain); if (f) pairs.push({tr, d, f}); }
      pairs.sort((a, b) => a.f.cost - b.f.cost);
      for (const p of pairs) if (!p.tr.st.hit && !p.d.tr) { p.tr.st.hit = p.d; p.d.tr = p.tr; p.d.fit = p.f; p.d.how = back ? 'back' : p.d.how; }
    }
  };
  const join = (a, b, why) => {            // b is a's continuation
    const end = a.obs[a.obs.length - 1].i, more = b.obs.filter(x => x.i > end);
    log.push({joined: [a.id, b.id], why, t: +(more.length ? more[0].t : 0).toFixed(2)});
    a.obs = a.obs.concat(more); b.dead = true; if (b.st) b.st.done = true;
    if (b.holder) a.holder = true;           // followed backward into somebody who turns out to hold the camera
    if (b.names && !a.holder) { a.names = a.names || {}; for (const k in b.names) a.names[k] = (a.names[k] || 0) + b.names[k]; a.cls = trkVote(a.names); a.sureAs = a.sureAs || {}; for (const k in b.sureAs || {}) a.sureAs[k] = (a.sureAs[k] || 0) + b.sureAs[k]; }
    for (const fr of at) for (const x of fr) if (x.tr === b) x.tr = a;
    if (a.lookA && b.lookA) a.lookA = lookMix(a.lookA, b.lookA, 0.5);
    if (!a.look0) a.look0 = b.look0;
  };
  // one frame in one direction: a view where each followed thing should be by now, what is found assigned to the paths
  const step = async (i, dir, trs, o2) => {
    if (!await show(i, dir)) return;
    const t = F.times[i], pool = [], views = [], entry = {i, t: +t.toFixed(2), dir, hits: [], miss: [], born: []};
    log.push(entry); bigs = [];
    const viewAll = async vs => { if (!vs.length) return; vs.forEach(v => views.push(v)); (await lookMany(i, vs)).forEach(ds => pour(pool, ds)); };
    const holds = (v, p, fov) => v[2] >= 0.7 * fov && v[2] <= 1.7 * fov && angDistDeg(v[0], v[1], p[0], p[1]) < 0.2 * v[2];
    const seen = (p, fov) => views.some(v => holds(v, p, fov));
    // a view around p, unless one that was looked through (or is asked for in the same go) holds the place already
    const want = (q, p, fov, pitch) => { if (!seen(p, fov) && !q.some(v => holds(v, p, fov))) q.push([p[0], clamp(pitch === undefined ? p[1] : pitch, -82, 82), fov]); };
    const live = trs.filter(tr => !tr.dead && !tr.st.done);
    { const cs = i - dir >= 0 && i - dir < N ? live.filter(tr => tr.crowd && !tr.holder && !tr.side && tr.st.last.i === i - dir && tr.st.last.h && Math.max(tr.size, tr.wid) >= MID_MIN) : [];
      for (const tr of live) if (!cs.includes(tr)) tr.st.c = null;
      await carry(cs, i - dir, i); }
    for (const tr of live) { const st = tr.st; st.p = st.c ? [st.c.yaw, st.c.pitch] : trkPredict(tr, t); st.g = trkGate(tr, Math.abs(t - st.last.t)); st.hit = null; }
    // Its own view for as long as the place is known well enough for one view: by how fast it was moving, not by how
    // fast something of its size could (somebody standing at the top of a stair, covered for a second and a half by
    // an arm in front, was given up at once: 13 degrees tall, so "could be anywhere within 40 degrees")
    const reach = tr => { const st = tr.st, dt = Math.abs(t - st.last.t); return Math.max(3, 0.6 * tr.size) + (1.5 * Math.hypot(st.v[0], st.v[1]) + 3) * dt; };
    // tr.side: somebody else seen in the marked thing's own views (when one thing is followed).  They get no views
    // of their own but keep their own boxes: of two hikers walking together, the one that was marked stays the one.
    const mates = live.filter(tr => tr.side);
    const follow = live.filter(tr => !tr.side && (tr.holder || tr.st.miss < 2 || reach(tr) <= 30));
    { const q = []; for (const tr of follow) want(q, tr.st.p, trkFov(tr), tr.holder ? tr.st.p[1] - 14 : undefined); await viewAll(q); }
    for (const x of at[i]) if (!x.tr.dead && x.o.cls === 'person' && x.o.angH > 22 && !live.includes(x.tr)) bigs.push(x.o);     // who is known to stand near the camera in this frame
    if (o2.merge) for (const d of pool) {        // going backward: is this somebody a path already has in this frame?
      const twin = at[i].find(x => !x.tr.dead && x.o.cls === d.cls && twinBox(x.o, d));
      if (twin) { if (twin.tr.obs[twin.tr.obs.length - 1].i > i) d.tr = twin.tr; else d.ends = twin.tr; }
    }
    // What lies mostly inside the holder's box and is a piece of that size -- head and shoulders from another view, the
    // rest of a box the view cut -- is the holder's and nobody else's (somebody far away seen past his shoulder is
    // much smaller, and somebody standing next to him is mostly outside).  A path that was just given such a piece
    // gives it back if the piece is cut and lies beside where the path expected its own box: a woman next to the
    // holder was given his head and shoulders, 23 degrees from her, in a frame in which the finder had no box of her.
    // (Tried: the holder's box and its pieces before anybody else's -- with the camera at his face his box holds
    // everybody near, her box was "a piece of him" for the last three seconds, and her path took the man behind.)
    const pieces = () => {
      const hh = live.find(tr => tr.holder && tr.st.hit), H = hh && hh.st.hit; if (!H) return;
      for (const d of pool) {
        if (d === H || d.angH < 0.33 * H.angH || boxInside(d, H) < 0.5) continue;
        if (!d.tr) { if (d.cut || d.angW * d.angH <= H.angW * H.angH) { d.tr = hh; d.part = true; } }
        else if (!d.tr.holder && d.tr.st && d.tr.st.hit === d && d.cut && d.angH >= 0.5 * H.angH && boxInside(d, H) >= 0.6 && d.fit && d.fit.dist > 0.35 * Math.max(d.tr.size, d.tr.wid)) { d.tr.st.hit = null; d.tr = hh; d.part = true; }
      }
    };
    assign(follow.concat(mates), pool, t, false); pieces();
    { const q = []; for (const tr of follow) if (!tr.st.hit && !tr.holder) want(q, tr.st.p, clamp(2.0 * trkFov(tr), 34, 75)); await viewAll(q); }
    assign(follow.concat(mates).filter(tr => !tr.st.hit), pool, t, false); pieces();
    for (const tr of follow) {             // a box the view's edge cut: once more with the whole of it in view
      const d = tr.st.hit; if (!d || !d.cut || tr.holder) continue;
      const c = dirYP(d.h.c), k = pool.indexOf(d), ds = await lookAt(i, c[0], c[1], clamp(3.2 * Math.max(d.angH, d.angW), 16, 100)), w = ds.find(x => !x.cut && (x.cls === d.cls || trkNamed(tr, x.cls)) && oneBox(x, d) && x.angH >= 0.8 * d.angH && x.angW >= 0.8 * d.angW && boxInside(x, d) >= 0.7 && !held(x, t) && trkSize(tr, x, Math.abs(t - tr.st.last.t)) !== null);      // the whole of it: no smaller, the cut box inside it, and not the holder's (her cut box became the holder's whole one twice in 370 sightings)
      if (w && k >= 0) { w.tr = tr; w.fit = d.fit; w.ends = d.ends; pool[k] = w; tr.st.hit = w; }
    }
    pieces();
    let kept = [];
    if (o2.rings) {                        // the rings: who is there at all
      detTap = [];
      // whoever holds the camera is followed already: the four views that look down for them are left out, and what
      // the rings find inside their box is theirs (the pack, an arm), as in detectFrame
      const hh = live.find(tr => tr.holder && tr.st.hit), hb = hh && hh.st.hit.h;
      const ring = fin ? FIN_RING : DET_RING;
      const res = await detectFrame(det, 'detTex', t, hb ? ring : ring.concat(DET_LOW), null, {again: F.sharp ? () => true : cls => cls !== 'person', min: () => 0.3, fine: F.sharp, hintOn: true, quick: true, twin: twinBox, finder: fin, holderBox: hh ? hh.st.hit : null, job,
                                    known: r => pool.some(p => p.tr && ((p.cls === r.cls ? twinBox(p, r) : sameBox(p, r)) || lineInside(p.poly, r.h.poly) >= LINE_SAME)) || (hb && (r.cls === 'person' ? r.sc < 0.5 && inBox(hb, r.w, 0.08) : inBox(hb, r.w, 0.35)))});
      const taps = detTap; detTap = null; stat.views += taps.length;
      pour(pool, sift([].concat(...taps), i));
      for (const r of res.dets) {
        let d = pool.find(p => p.h === r.h) || pool.find(p => (p.cls === r.cls ? twinBox(p, r) : sameBox(p, r))) || pool.find(p => p.tr && lineInside(p.poly, r.h.poly) >= LINE_SAME);
        if (!d) { d = boxDet(r.h, i, t); pool.push(d); }
        if (d.tr) continue;
        d.yaw = r.yaw; d.pitch = r.pitch; d.sc = Math.max(d.sc, r.sc); d.holder = !!r.holder; d.how = 'ring'; d.sure = true; kept.push(d);
      }
      assign(follow.filter(tr => !tr.st.hit), pool, t, false);
      const hold = tracks.find(tr => tr.holder && !tr.dead), hd = kept.find(d => d.holder && !d.tr);
      if (hold && hd) {                    // there is one holder
        if (!hold.st.hit) { hold.st.hit = hd; if (hold.st.done) { hold.st.done = false; live.push(hold); } }
        hd.tr = hold;
      }
    }
    const lost = live.filter(tr => !tr.st.hit && !tr.holder && !tr.side && tr.st.miss >= 1);
    if (o2.search && lost.length) {        // out of sight: look where it can have got to
      const q = [];
      for (const tr of lost) {
        const st = tr.st, dt = Math.abs(t - st.last.t); if (st.miss < 2 || (dt > 4 && (i & 1))) continue;
        // wide views for somebody near (and for the finder, which sees small people in them); closer ones else
        if (fin || tr.size >= 11) { for (const v of fin ? FIN_RING : DET_RING) if (Math.abs(wrap180(v[0] - st.p[0])) <= st.g + 0.55 * v[2]) want(q, [v[0], Math.abs(st.p[1] - v[1]) > 0.27 * v[2] ? clamp(st.p[1], -30, 25) : v[1]], v[2]); }
        else for (let y = 0; y < 360; y += 24) if (Math.abs(wrap180(y - st.p[0])) <= st.g + 22) want(q, [y, clamp(st.p[1], -40, 30)], 40);
      }
      await viewAll(q);
    }
    if (lost.length && o2.search) for (let round = 0; round < 3; round++) {
      const need = lost.filter(tr => !tr.st.hit); if (!need.length) break;
      assign(need, pool, t, true);
      let again = false;
      for (const tr of need) {             // found again by its colours: a closer view has to agree; if not, the next best
        const d = tr.st.hit; if (!d || d.sure) continue;
        const c = dirYP(d.h.c), k = pool.indexOf(d), ds = await lookAt(i, c[0], c[1], clamp(3.2 * Math.max(d.angH, d.angW), 16, 64)), w = ds.filter(x => trkNamed(tr, x.cls) && oneBox(x, d)).sort((a, b) => b.sc - a.sc)[0];
        if (w) cover([w]);
        // (and it is the box that was found, not a larger one around it, nor the holder's: looked at closer, "her box" was the holder's whole one)
        const ok = w && w.sc >= TK_HI && trkSize(tr, w, Math.abs(t - tr.st.last.t), true) !== null && !(w.under > 22 && w.under > 1.8 * tr.size) && boxInside(w, d) >= 0.5 && !(!tr.holder && held(w, t) && !(2 * (tr.grips || 0) > tr.obs.length)) &&
                   Math.max(lookSim(tr.look0, w.look), lookSim(tr.lookA, w.look)) >= TK_SIM_BACK;
        entry.back = (entry.back || []).concat({id: tr.id, sc: +d.sc.toFixed(2), sim: +d.fit.sim.toFixed(2), dist: +d.fit.dist.toFixed(1), close: w ? +w.sc.toFixed(2) : 0, ok: !!ok});
        if (ok) { w.tr = tr; w.fit = d.fit; w.how = 'back'; if (k >= 0) pool[k] = w; tr.st.hit = w; }
        else { d.tr = null; (d.no = d.no || []).push(tr); tr.st.hit = null; again = true; }
      }
      if (!again) break;
    }
    // A find that is not simply the path's next step -- after a gap, or beside where it was expected: is somebody
    // much nearer standing there?  One wide view says so (the camera holder's head, from a view sized for hikers far
    // behind him, is a box of a hiker's size in a hiker's colours).
    for (const tr of live) {
      const d = tr.st.hit, st = tr.st; if (!d || tr.holder || tr.side || d.sure || !d.fit) continue;
      if (!(st.miss > 1 || d.how === 'back' || d.fit.dist > Math.max(2.5, 0.7 * Math.max(tr.size, tr.wid)))) continue;
      const c = dirYP(d.h.c);
      if (!views.some(v => v[2] >= 70 && angDistDeg(v[0], v[1], c[0], c[1]) < 22)) await viewAll([[c[0], clamp(c[1] - 8, -82, 82), 80]]);
      cover([d]);
      if (d.under > 22 && d.under > 1.8 * tr.size) { d.tr = null; (d.no = d.no || []).push(tr); st.hit = null; entry.near = (entry.near || []).concat({id: tr.id, sc: +d.sc.toFixed(2), under: +d.under.toFixed(0)}); }
    }
    for (const tr of live) {
      const d = tr.st.hit, st = tr.st;
      if (d) {
        const lostFor = Math.abs(t - st.last.t);
        entry.hits.push({id: tr.id, sc: +d.sc.toFixed(2), yaw: +d.yaw.toFixed(1), pitch: +d.pitch.toFixed(1), dist: d.fit ? +d.fit.dist.toFixed(1) : 0, sim: d.fit ? +d.fit.sim.toFixed(2) : 1, gate: +st.g.toFixed(0),
                         box: [+d.angW.toFixed(0), +d.angH.toFixed(0), d.cut ? 1 : 0, +d.under.toFixed(0)], after: lostFor > 1.6 * gapT ? +lostFor.toFixed(1) : undefined});
        const ends = d.ends;
        see(tr, d, dir);
        if (ends && ends !== tr && !ends.dead && dir < 0) join(ends, tr, 'met');       // followed backward into the end of an earlier path: one thing
      } else {
        st.miss++; entry.miss.push(tr.id);
        if (Math.abs(t - st.last.t) > (tr.holder ? 20 : tr.side ? 2 : o2.keep || TK_SEARCH_S)) st.done = true;
      }
    }
    cover(kept);
    if (o2.births) for (const d of kept) if (!d.tr && !(d.under > 22 && d.under > 1.8 * d.angH && d.sc < 0.5 && !d.holder)) { const tr = start(d, dir); entry.born.push({id: tr.id, cls: d.holder ? 'holder' : d.cls, sc: +d.sc.toFixed(2), yaw: +d.yaw.toFixed(1), pitch: +d.pitch.toFixed(1)}); }
    // (only in a frame in which the marked thing itself was seen: an unclaimed box could be its own otherwise; and
    // not a second box of somebody who has one in this frame -- two views box a person differently, and the "somebody
    // else" born from her second box took her boxes from then on, while her own path looked for her for ten seconds)
    if (o2.sides && live.some(tr => !tr.side && tr.obs.some(x => x.i === i))) for (const d of pool) if (!d.tr && d.sc >= 0.5 && !d.cut && !(d.under > 22 && d.under > 1.8 * d.angH) && !pool.some(q => q.tr && q !== d && (twinBox({h: q.h, cls: ''}, {h: d.h, cls: ''}) || lineInside(q.poly, d.poly) >= LINE_SAME))) start(d, dir).side = true;
    entry.views = views.length; entry.pool = pool.length;
  };

  // A path that looks different after a gap than before it is two things: after a hiker in beige had been covered
  // for two seconds, her path went on with a man in black who stood in front (0.72 alike at that one moment; her
  // sightings before against his after 0.5-0.6).  The pieces are kept apart; each may still join others.
  const sureLook = x => x.sc >= TK_HI && !x.cut && x.look;
  const settle = tr => {
    const good = tr.obs.filter(sureLook), best = good.filter(x => x.sc >= 0.4);
    tr.look0 = (best[0] || good[0] || tr.obs[0]).look; tr.lookA = lookMean((best.length ? best : good).map(x => x.look)) || tr.look0;
    if (good.length) { tr.size = median(good.map(x => x.angH)); tr.wid = median(good.map(x => x.angW)); }
  };
  const purify = () => {
    for (let n = 0; n < tracks.length; n++) {
      const tr = tracks[n]; if (tr.dead || tr.holder) continue;
      for (let k = 1; k < tr.obs.length; k++) {
        if (tr.obs[k].t - tr.obs[k - 1].t <= 1.6 * gapT) continue;
        const a = lookMean(tr.obs.slice(0, k).filter(sureLook).slice(-4).map(x => x.look)), b = lookMean(tr.obs.slice(k).filter(sureLook).slice(0, 4).map(x => x.look));
        if (!a || !b) continue;
        const sim = lookSim(a, b); if (sim >= TK_SIM_AFTER) continue;
        const nt = {id: tracks.length, cls: tr.cls, holder: false, obs: tr.obs.slice(k), look0: null, lookA: null, sure: true, size: tr.size, wid: tr.wid, st: null, dead: false, apart: [tr]};
        tr.obs = tr.obs.slice(0, k); (tr.apart = tr.apart || []).push(nt); tracks.push(nt); settle(tr); settle(nt);
        for (const o of nt.obs) for (const x of at[o.i]) if (x.o === o) x.tr = nt;
        log.push({split: [tr.id, nt.id], t: +nt.obs[0].t.toFixed(2), sim: +sim.toFixed(2)});
        break;                                    // the rest of it is looked at as the new piece
      }
    }
  };
  detLooks = true;
  if (det) await det.setOptions({scoreThreshold: DET_HINT});
  try {
    if (opt.seed) {
      // the one thing that was marked: the box the marked place lies in, in the key frame nearest to that moment
      let i0 = 0; for (let i = 1; i < N; i++) if (Math.abs(F.times[i] - opt.seed.t) < Math.abs(F.times[i0] - opt.seed.t)) i0 = i;
      let d0 = null, hold0 = null;
      for (const i of [i0, i0 + 1, i0 - 1]) {
        if (i < 0 || i >= N || d0 || !await show(i, 1)) continue;
        const pl = opt.seed.at(F.times[i]) || [opt.seed.yaw, opt.seed.pitch], w = ypDir(pl[0], pl[1]);
        for (const fov of [clamp(9 * (opt.seed.rad || 4), 22, 56), 40, 22]) {
          // of the boxes the marked place lies in, the one that is aimed at nearest to it (of two hikers one behind
          // the other, the front one's box holds the other's chest as well, and is the surer box: marked on the
          // chest of the one behind -- 0.53, half a degree from where her box is aimed -- the one in front was
          // taken, 0.83 and 5.5 degrees off, while the score counted in full and the distance for 0.35)
          const worth = d => Math.min(d.sc, 0.6) - 0.6 * angDistDeg(d.yaw, d.pitch, pl[0], pl[1]) / Math.max(2, 0.5 * d.angH);
          const ds = (await lookAt(i, pl[0], pl[1], fov)).filter(d => d.sc >= 0.2 && inBox(d.h, w, 0.12)).sort((a, b) => worth(b) - worth(a));
          if (ds[0] && (!d0 || worth(ds[0]) > worth(d0))) d0 = ds[0];
          if (d0 && d0.sc >= 0.4) break;
        }
        if (d0 && d0.cut) { const c = dirYP(d0.h.c), w2 = (await lookAt(i, c[0], c[1], clamp(3.2 * Math.max(d0.angH, d0.angW), 16, 100))).filter(x => !x.cut && oneBox(x, d0) && x.angH >= 0.8 * d0.angH && x.angW >= 0.8 * d0.angW && boxInside(x, d0) >= 0.7).sort((a, b) => b.sc - a.sc)[0]; if (w2) d0 = w2; }      // (the whole of a cut box is no smaller than the cut box: marked where she filled the view, a man 13 degrees tall behind her was "the whole of it")
        // Somebody near the camera: is it whoever holds it?  Only if the holder's box is the marked one -- that the
        // mark lies in it is not enough (somebody walking right behind the holder).  And if somebody else holds the
        // camera, that one is followed along (hold0), so that their boxes are theirs: marked where she stood next to
        // him, a woman's path went over to the holder and stayed there for eight seconds.
        if (d0 && ((d0.cls === 'person' && pl[1] < -30) || d0.angH > 20)) {
          const ring = await detectFrame(det, 'detTex', F.times[i], (fin ? FIN_RING : DET_RING).concat(DET_LOW), null, {again: () => false, min: () => 0.3, hintOn: true, finder: fin, job});
          const hd = ring.dets.find(x => x.holder), R0 = rotAt(F.times[i]), hdl = [-R0[3], -R0[4], -R0[5]];
          // (no sure box of a holder -- the camera at his face: then the box at the handle, whatever it scores)
          const hh = hd ? hd.h : fin ? ring.carrier.filter(h => h.sc >= 0.3 && inBox(h, hdl, 0.15)).sort((p, q) => q.sc - p.sc)[0] : null;
          const hb = hh && boxDet(hh, i, F.times[i]); if (hb) { hb.yaw = hd ? hd.yaw : hb.head[0]; hb.pitch = hd ? hd.pitch : hb.head[1]; hb.holder = true; }
          if (hb && inBox(hh, w, 0.12) && boxInside(hb, d0) >= 0.5) d0 = hb; else hold0 = hb;
        }
      }
      if (!d0) return {tracks: [], log, stat, none: true};
      const tr = start(d0, 1), iA = d0.i, th = hold0 && hold0.i === iA ? start(hold0, 1) : null;
      if (th) th.extra = true;
      // the holder who is followed along has no boxes for two seconds: the rings look for them again (every three
      // seconds at most), as they do when everybody is looked for
      let ringAt = -99; const K3 = Math.max(2, Math.round(3 / gapT));
      const ring = i => (th && !th.st.done && th.st.miss >= 3 && Math.abs(i - ringAt) >= K3 ? (ringAt = i, true) : false);
      for (let i = iA + 1; i < N && !tr.st.done; i++) {
        if (job.stop) return null;
        say(0.5 * (i - iA) / Math.max(1, N - 1 - iA)); await tick();
        await step(i, 1, tracks, {search: true, sides: true, rings: ring(i)});
      }
      tracks.forEach(x => { if (x.side) x.dead = true; });
      tr.st = state(tr, -1); if (th) th.st = state(th, -1);
      ringAt = -99;
      for (let i = iA - 1; i >= 0 && !tr.st.done; i--) {
        if (job.stop) return null;
        say(0.5 + 0.5 * (iA - i) / Math.max(1, iA)); await tick();
        await step(i, -1, tracks, {search: true, sides: true, rings: ring(i)});
      }
      tracks.forEach(x => { if (x.side) x.dead = true; });
      purify();                                    // of the pieces, the one that was marked
      const mine = tracks.find(x => !x.extra && x.obs.some(o => o.i === iA)) || tr;
      tracks.forEach(x => { x.dead = x !== mine; });
    } else {
      const K = Math.max(2, Math.round(TK_EVERY_S / gapT));
      for (let i = 0; i < N; i++) {
        if (job.stop) return null;
        say(0.8 * i / N); await tick();
        await step(i, 1, tracks, {rings: i % K === 0 || (i === N - 1 && i % K > K / 2), births: true, keep: 5});
      }
      // those found late: backward to where they come from
      tracks.forEach(tr => { tr.st = null; });
      for (let i = N - 2; i >= 0; i--) {
        if (job.stop) return null;
        const trs = tracks.filter(tr => !tr.dead && tr.obs.length && tr.obs[0].i > i && !(tr.st && tr.st.done));
        if (!trs.length) continue;
        trs.forEach(tr => { if (!tr.st) tr.st = state(tr, -1); });
        say(0.8 + 0.2 * (N - 2 - i) / N); await tick();
        await step(i, -1, trs, {merge: true, keep: 2.5});
      }
      purify();
      // Pieces of one path: one ends, the other begins within seconds where the first can have got to, the same size
      // and colours.  The best pair first; a piece has one continuation.  Not where another pair with one of the two
      // pieces fits about as well -- who goes with whom is then a guess --, and where somebody else about looks as
      // much like them only over a short gap, where the path itself would have looked: in the line of people in the
      // same suits a piece was joined to one that began 50 degrees away 9.3 s later (0.75 alike, as any two of them
      // are), and a path was two people and the holder's face.
      const present = (x, a, b) => x.obs.length && x.obs[0].t <= b + 3 && x.obs[x.obs.length - 1].t >= a - 3;
      for (;;) {
        let best = null; const cand = [];
        const alive = tracks.filter(tr => !tr.dead && tr.obs.length);
        for (const a of alive) for (const b of alive) {
          if (a === b || a.holder !== b.holder) continue;
          const ea = a.obs[a.obs.length - 1], sb = b.obs[0], gap = sb.t - ea.t; if (gap <= 0) continue;
          if (a.holder) { if (!best || 9 - 0.01 * gap > best.score) best = {a, b, score: 9 - 0.01 * gap, sim: 1, gap, dist: 0}; continue; }
          if (gap > TK_LINK_S) continue;
          const g = trkGate(a, gap), dist = angDistDeg(ea.yaw, ea.pitch, sb.yaw, sb.pitch); if (dist > g) continue;
          const rs = Math.min(Math.abs(Math.log(b.size / a.size)), Math.abs(Math.log(b.wid / a.wid))); if (rs > Math.min(1.0, 0.5 + 0.08 * gap) || (a.apart && a.apart.includes(b)) || (b.apart && b.apart.includes(a))) continue;
          const tail = lookMean(a.obs.filter(x => x.sc >= TK_HI && !x.cut).slice(-3).map(x => x.look)), head = lookMean(b.obs.filter(x => x.sc >= TK_HI && !x.cut).slice(0, 3).map(x => x.look));
          const sim = Math.max(lookSim(tail, head), lookSim(a.lookA, b.lookA)); if (sim < (a.cls === b.cls ? TK_SIM_BACK : 0.78)) continue;      // pieces under two names: only if they look much alike
          cand.push({a, b, score: sim - 0.25 * dist / g - 0.01 * gap, sim, gap, dist});
        }
        if (!best) for (const p of cand) {
          if (cand.some(q => q !== p && (q.a === p.a || q.b === p.b) && q.score >= p.score - 0.08)) continue;
          const riv = Math.max(0, ...alive.filter(x => x !== p.a && x !== p.b && !x.holder && x.lookA && present(x, p.a.obs[p.a.obs.length - 1].t, p.b.obs[0].t)).map(x => Math.max(lookSim(p.a.lookA, x.lookA), lookSim(p.b.lookA, x.lookA))));
          if (riv >= p.sim - TK_SIM_OVER) {
            const o = p.a.obs, n = o.length, v = n > 1 && o[n - 1].t - o[n - 2].t < 2.5 * gapT ? angDistDeg(o[n - 1].yaw, o[n - 1].pitch, o[n - 2].yaw, o[n - 2].pitch) / (o[n - 1].t - o[n - 2].t) : 0;
            if (p.gap > 3 || p.dist > Math.max(3, 0.6 * p.a.size) + (1.5 * v + 3) * p.gap) continue;
          }
          if (!best || p.score > best.score) best = p;
        }
        if (!best) break;
        join(best.a, best.b, `fits (${best.sim.toFixed(2)}, ${best.dist.toFixed(0)} deg after ${best.gap.toFixed(1)} s)`);
      }
      // One thing boxed twice: with boxes only "the same" when they are of a size, somebody's upper half and the whole
      // of them can each start a path.  Two paths of which one's box lies in the other's in most of the frames they
      // share are one thing; the shorter goes.  (Somebody far behind is in a nearer person's box for moments, not for
      // most of their path.)
      for (const a of tracks) for (const b of tracks) {
        if (a === b || a.dead || b.dead || a.holder || b.holder || a.obs.length < b.obs.length) continue;
        const bi = new Map(b.obs.map(o => [o.i, o])); let both = 0, on = 0;
        for (const o of a.obs) { const q = bi.get(o.i); if (!q) continue; both++; if (boxInside(o, q) >= 0.8) on++; }
        if (both >= 2 && on >= 0.7 * both && both >= 0.6 * b.obs.length) { b.dead = true; log.push({twice: [a.id, b.id], shared: both, inside: on}); }
      }
    }
  } finally { detLooks = false; detTap = null; for (const b of pics.values()) b.then(x => x && x.close()); if (det) await det.setOptions({scoreThreshold: DET_MIN}); }
  // what is offered: a path that begins and ends with a sure sighting and was seen three times
  const out = [];
  for (const tr of tracks) {
    if (tr.dead) continue;
    const o = tr.obs.slice();
    while (o.length && o[0].sc < TK_HI) o.shift();
    while (o.length && o[o.length - 1].sc < TK_HI) o.pop();
    // a faint sighting well off the line between its neighbours is left out, and the path is straight there: next to
    // the holder, one faint box in forty was a leg of his, 20 degrees from her, and the mark went there for a second
    for (let k = o.length - 2; k >= 1; k--) {
      const x = o[k], a = o[k - 1], b = o[k + 1]; if (x.sc >= TK_HI || tr.holder || b.t - a.t > 2.5) continue;
      const u = (x.t - a.t) / (b.t - a.t);
      if (angDistDeg(x.yaw, x.pitch, a.yaw + wrap180(b.yaw - a.yaw) * u, a.pitch + (b.pitch - a.pitch) * u) > Math.max(6, 0.35 * Math.max(a.angH, b.angH))) o.splice(k, 1);
    }
    const best = Math.max(0, ...o.map(x => x.sc));
    if (!opt.seed && (o.length < 3 || best < 0.4)) continue;
    if (!o.length) continue;
    // What it is: the name its sightings carry most (by score) -- but a person as soon as three tenths of them say
    // so: people are called dogs and bears from odd angles far more often than the other way round.
    const votes = {}; o.forEach(x => { votes[x.said || tr.cls] = (votes[x.said || tr.cls] || 0) + x.sc; });
    const total = Object.values(votes).reduce((a, b) => a + b, 0), cls = (votes.person || 0) >= 0.3 * total ? 'person' : Object.keys(votes).sort((a, b) => votes[b] - votes[a])[0];
    // where to aim: a person's chest, measured down from the top of the box by their usual height -- the top stays
    // where it is when a rock covers the legs, the middle of the box does not.  Not for somebody seen from above
    // (35 degrees and more below the horizon): how tall they look changes with the angle from one second to the next,
    // and "the usual height" below the top of a short box was a place beside her, on the camera holder.
    const pts = o.map(x => {
      if (cls !== 'person' || tr.holder || x.cut || x.pitch < -35) return [+x.t.toFixed(3), +x.yaw.toFixed(2), +x.pitch.toFixed(2)];
      const near = o.filter(y => Math.abs(y.t - x.t) <= 2 && !y.cut && y.sc >= TK_HI).map(y => y.angH), H = near.length ? median(near) : x.angH;
      return [+x.t.toFixed(3), +x.top[0].toFixed(2), +clamp(x.top[1] - 0.4 * Math.max(H, x.angH), -89, 89).toFixed(2)];
    });
    const gaps = []; for (let k = 1; k < o.length; k++) if (o[k].t - o[k - 1].t > 2.5 * gapT) gaps.push([o[k - 1].t, o[k].t]);      // one missed frame is not "out of sight"
    out.push({id: tr.id, cls, holder: tr.holder, obs: o, pts, gaps, best, votes, outlines: o.filter(x => x.poly).map(x => ({t: +x.t.toFixed(3), pts: x.poly, w: +x.angW.toFixed(1), h: +x.angH.toFixed(1), key: 1})), rad: clamp(0.55 * Math.sqrt(median(o.map(x => x.angW)) * median(o.map(x => x.angH))), 2.6, 10),
              mean: o.reduce((a, x) => a + x.sc, 0) / o.length});
  }
  stat.ms = Math.round(performance.now() - t00); stat.decode = Math.round(stat.decode); stat.n = N; stat.gap = +gapT.toFixed(3);
  return {tracks: out, all: tracks, log, stat, times: F.times};
}
const pathAt = (pts, t) => objectAt({points: pts}, t);
const gapsNote = gaps => (gaps.length ? `; out of sight ${gaps.map(g => `${g[0].toFixed(1)}-${g[1].toFixed(1)} s`).join(', ')}` : '');

// ---- "Find everyone in this shot": everybody and everything the detector knows, each with its path through the shot
async function suggestAcrossShot() {
  if (batchJob || trk) return;
  const sh = shot(); if (!sh || !rot) return;
  video.pause();
  const job = {stop: false}; batchJob = job; setBusyUI(true, 'Stop');
  try {
    $('ostat').textContent = finderLoading() || (detLoading() + 'reading the frames of the shot ...');
    const fin = await ensureFinder(), det = fin ? null : await ensureDetector();
    if (!fin && !det) { $('ostat').textContent = `Neither the finder (${finderWhy || 'not installed'}) nor the object detector (${detWhy}) is available: a shot can only be looked through with one of them.`; return; }
    const res = await trackEngine(sh, {det, fin, job, say: u => { $('ostat').textContent = `looking through the shot: ${Math.round(100 * u)}% ...`; }});
    if (!res) { $('ostat').textContent = job.stop ? 'Stopped.' : 'The frames of the shot could not be read.'; return; }
    if (fin && !job.stop) {              // and what stands apart: a sea stack, a rock, a peak
      $('ostat').textContent = 'looking for things that stand apart ...';
      res.tracks.push(...await landmarksIn(sh, job, u => { $('ostat').textContent = `following what stands apart: ${Math.round(100 * u)}% ...`; }));
    }
    const key = shotKey(sh);
    window.lastScan = res; shotScan = {key, tracks: res.tracks};
    objects = objects.filter(o => !(o.suggested && o.traced === key));         // what an earlier look through this shot offered
    const ranked = res.tracks.filter(x => !x.shape).sort((a, b) => (b.holder - a.holder) || ((b.pts[b.pts.length - 1][0] - b.pts[0][0] + 1.5) * b.mean - (a.pts[a.pts.length - 1][0] - a.pts[0][0] + 1.5) * a.mean)).slice(0, 8).concat(res.tracks.filter(x => x.shape));
    let added = 0;
    for (const tr of ranked) {
      // Somebody the person has marked already keeps their object; "track shot" on it takes this path.  The same: most
      // of the object's points lie on the path (not one of them: hikers far behind pass the camera holder's shoulder
      // within three degrees of his head, and were left out as "him").
      const a = tr.pts[0][0], b = tr.pts[tr.pts.length - 1][0];
      if (objects.some(o => { const qs = o.points.filter(q => q[0] >= a - 0.5 && q[0] <= b + 0.5), on = qs.filter(q => { const w = pathAt(tr.pts, q[0]); return w && angDistDeg(w[0], w[1], q[1], q[2]) < Math.max(3, 0.6 * tr.rad); }); return qs.length && on.length >= 0.6 * qs.length; })) continue;
      objects.push({name: nextNameFor(tr.cls, tr.holder), note: `followed from ${a.toFixed(1)} to ${b.toFixed(1)} s` + gapsNote(tr.gaps), suggested: true, cls: tr.cls, holder: tr.holder, shape: !!tr.shape, rad: tr.rad, points: tr.pts, outlines: tr.outlines, traced: key});
      added++;
    }
    $('ostat').textContent = (added ? `Found ${added}, each with its path through the shot: ${objects.slice(-added).map(o => o.name).join(', ')}. "track shot" puts the camera on one.`
                                    : res.tracks.length ? 'Nobody new: everyone found is in the list already.' : 'Nobody and nothing was found in this shot.') +
                             (res.stat.sharp ? '' : ' (Only the small preview frames could be used: people far away are missed.)') +
                             (fin ? '' : ` (The finder is not available${finderWhy ? ': ' + finderWhy : ''}; the smaller detector in the browser was used.)`);
    if (added) setDirty(true);
    buildObjects();
  } catch (e) {                          // (without this the line stayed at "looking through the shot: 40% ..." and nothing came)
    console.error(e); $('ostat').textContent = 'The look through the shot stopped on an error: ' + (e && e.message || e) + '.';
  } finally { batchJob = null; setBusyUI(false); }
}

// ---- "track shot": the object's whole path in one pass over the shot's frames, without playing the video.
// From where the object is known the tracker runs forward to the shot's end and then backward to its
// start, TRK_RATE frames a second.  In every frame it keeps the few best places; a place only counts if
// the object is found back from it in the frame before (forward-backward check); at the end the best path
// through the kept places is chosen, and a stretch where the object was not seen is bridged if it was
// found again within TRK_LOST_S.  If the detector knows what the object is, it is asked once a second
// whether one is still there: a tracker alone goes on following the rock behind a hiker who has left.
// Without the detector the tracker has to notice by itself that it has lost the object: then its best match
// is no longer far better than the matches around it (peak-to-sidelobe ratio).  Measured on two hikers walking
// off behind the camera: 3.4-4.4 (mean over 2 s) while they were followed, 1.9-2.6 on the rock face after
// they had gone, with the match itself still at 0.5; a hiker close by: 4.1-7.0.
const TRK_RATE = 6, TRK_LOST_S = 5.5, TRK_SEM_EVERY = 1.0, TRK_SEM_MISSES = 3, TRK_PSR_MIN = 2.6, TRK_PSR_BACK = 3.5, TRK_PSR_N = 12;
function applyTrackedShotKeyframes(sh, pts, calmS) {
  const before = snapshot(), orig = sh.keyframes.map(k => k.slice()), ease = sh.ease;
  const t0 = pts[0][0], t1 = pts[pts.length - 1][0], v0 = evalKf(orig, t0, ease);
  const offYaw = wrap180(v0[0] - pts[0][1]), offPitch = v0[1] - pts[0][2], centre = $('ocentre').checked;
  let turned = 0; const samples = [];
  for (let i = 0; i < pts.length; i++) {
    const [tk, yk, pk] = pts[i];
    if (i > 0) turned += wrap180(yk - pts[i - 1][1]);
    const u = clamp((tk - t0) / 1.5, 0, 1), keep = centre ? 1 - u * u * (3 - 2 * u) : 1;
    const vk = evalKf(orig, tk, ease);
    samples.push([tk, v0[0] - offYaw + turned + offYaw * keep, clamp(pk + offPitch * keep, -89, 89), vk[2], clamp(vk[3], 0, 1)]);
  }
  // The camera follows the object's course, not every step it takes: a walker's back bobs by about half a degree
  // from one sample to the next, and a camera that copies that shakes (a 0.35 s Gaussian over the path).
  const calm = samples.map((q, i) => {
    let sy = 0, sp = 0, sw = 0;
    for (let j = Math.max(0, i - 8); j <= Math.min(samples.length - 1, i + 8); j++) { const d = (samples[j][0] - q[0]) / (calmS || 0.35), w = Math.exp(-0.5 * d * d); sy += w * samples[j][1]; sp += w * samples[j][2]; sw += w; }
    return [q[0], sy / sw, sp / sw, q[3], q[4]];
  });
  const was = evalKf(orig, t1, ease), last = calm[calm.length - 1], eps = 0.5 / S.fps, carry = $('carry').checked;
  const head = orig.filter(k => k[0] < t0 - eps);
  let tail = orig.filter(k => k[0] > t1 + (carry ? eps : 0.75));
  if (carry) tail = tail.map(k => [k[0], k[1] + (last[1] - was[0]), clamp(k[2] + (last[2] - was[1]), -89, 89), k[3], k[4], k[5], k[6]]);
  const mid = thinSamples(calm).map(k => [+k[0].toFixed(3), k[1], k[2], k[3], k[4], 'spline', speedOf(orig, k[0])]);
  undoStack.push(before); if (undoStack.length > 200) undoStack.shift(); redoStack = []; setDirty(true);
  sh.keyframes = head.concat(mid, tail); selK = -1; refresh();
  return mid.length;
}
// "track shot".  Somebody or something the detector knows is followed by it (trackEngine): through the shot's key
// frames, forward and backward from where it is marked, looked for again by its colours after it was covered.  A path
// that a look through the shot has found already is taken as it is.  Anything else is followed by its picture.
// A thing with an outline but no name the finder is sure of -- outlined by hand, or offered because it stands apart
// (a sea stack, a rock, a peak) -- is followed through the shot's key frames by its shape (o.shape): in each frame
// the box, under whatever name and from 0.05, that lies on where its box was and is as wide and as tall.  Scenery
// crosses the sphere slowly and keeps its shape, so that is enough, and nothing about the box's name or score is
// asked: the finder calls a sea stack "person" at 0.36, "sea stack" at 0.32 and "dog" at 0.09 in three frames in a row
// and draws the same outline each time.  Up to six seconds without a box are bridged.
// -> {pts, outlines} like a path of trackEngine; null if it was seen in fewer than three key frames.
async function trackShape(o, sh, mark, job, say) {
  const F = await shotFrames(sh), N = F.times.length; if (N < 3) return null;
  const lines = (o.outlines || []).filter(x => x.key && x.t >= sh.start - 0.02 && x.t <= sh.end + 0.02); if (!lines.length) return null;
  const L0 = lines.reduce((a, b) => (Math.abs(b.t - mark[0]) < Math.abs(a.t - mark[0]) ? b : a)), b0 = lineBox([L0.pts].concat(L0.more || []));
  let i0 = 0; for (let i = 1; i < N; i++) if (Math.abs(F.times[i] - L0.t) < Math.abs(F.times[i0] - L0.t)) i0 = i;
  const seen = new Map(); let done = 0;
  const lookFor = async (i, exp) => {
    const e = await F.get(i, 1); if (!e) return null;
    const bm = await createImageBitmap(new Blob([e.bytes], {type: 'image/jpeg'})).catch(() => null); if (!bm) return null;
    showBitmap(bm, F.sharp); bm.close();
    const hs = (await findTiles('detTex', F.times[i], [[exp.c[0], clamp(exp.c[1], -82, 82), clamp(3.2 * Math.max(exp.w, exp.h), 26, 100)]], FIN_NEAR_PX, 0.05))[0];
    const ref = {c: ypDir(exp.c[0], exp.c[1]), angW: exp.w, angH: exp.h}; let best = null, bu = 0;
    for (const x of hs) {
      if (!x.poly || x.x < 6 || x.y < 6 || x.x + x.bw > DET_SZ - 6 || x.y + x.bh > DET_SZ - 6) continue;
      if (Math.max(Math.abs(Math.log(x.angW / exp.w)), Math.abs(Math.log(x.angH / exp.h))) > 0.45) continue;
      const u = boxIoU(ref, x) + 0.02 * x.sc; if (u > bu) { bu = u; best = x; }
    }
    return bu >= 0.25 ? best : null;
  };
  const run = async dir => {
    // where it should be by now: from how it moved over the last seconds (from one key frame to the next the middle of
    // a box wobbles by more than scenery moves, and a speed taken from two neighbours sent the next look past the
    // thing: a sea stack was lost after 6 s of a ride of 50), and, if it is not there, where it was last seen
    let cur = {c: b0.c.slice(), w: b0.w, h: b0.h}, at = L0.t; const trail = [];
    for (let i = dir > 0 ? i0 : i0 - 1; i >= 0 && i < N; i += dir) {
      if (job.stop) return;
      const t = F.times[i], dt = t - at;
      let v = [0, 0]; { const old = trail.find(q => Math.abs(at - q.t) >= 1.5) || null; if (old) { const d = at - old.t; v = [wrap180(cur.c[0] - old.c[0]) / d, (cur.c[1] - old.c[1]) / d]; } }
      const exp = {c: [wrap180(cur.c[0] + v[0] * dt), clamp(cur.c[1] + v[1] * dt, -85, 85)], w: cur.w, h: cur.h};
      let x = await lookFor(i, exp);
      if (!x && angDistDeg(exp.c[0], exp.c[1], cur.c[0], cur.c[1]) > 0.25 * Math.min(cur.w, cur.h)) x = await lookFor(i, cur);
      if (x) {
        const c = dirYP(x.c);
        trail.unshift({t, c}); while (trail.length > 1 && Math.abs(t - trail[trail.length - 2].t) >= 4) trail.pop();
        cur = {c, w: 0.7 * cur.w + 0.3 * x.angW, h: 0.7 * cur.h + 0.3 * x.angH}; at = t;
        seen.set(i, {t, yaw: c[0], pitch: c[1], w: x.angW, h: x.angH, poly: x.poly});
      } else if (Math.abs(dt) > 6) break;
      done++; if (say) say(Math.min(1, done / N));
      await new Promise(r => setTimeout(r, 0));
    }
  };
  await run(1); await run(-1);
  if (job.stop || seen.size < 3) return null;
  const obs = [...seen.keys()].sort((a, b) => a - b).map(i => seen.get(i));
  const hand = lines.filter(x => x.hand && !obs.some(q => Math.abs(q.t - x.t) < 1e-3));
  return {pts: obs.map(q => [+q.t.toFixed(3), +q.yaw.toFixed(2), +q.pitch.toFixed(2)]), shape: true,
          outlines: obs.map(q => ({t: +q.t.toFixed(3), pts: q.poly, w: +q.w.toFixed(1), h: +q.h.toFixed(1), key: 1})).concat(hand).sort((a, b) => a.t - b.t)};
}
// What stands apart in a shot (sea stacks, a rock, a peak): looked for at three moments, each such thing followed by
// its shape and kept if that holds for six seconds -- something that only stood apart in one frame is not scenery.
async function landmarksIn(sh, job, say) {
  const F = await shotFrames(sh), N = F.times.length, out = []; if (N < 9 || !F.sharp) return out;
  for (const part of [0.5, 0.2, 0.8]) {
    if (job.stop || out.length >= 3) break;
    const i = Math.round(part * (N - 1)), t = F.times[i], e = await F.get(i, 1); if (!e) continue;
    const bm = await createImageBitmap(new Blob([e.bytes], {type: 'image/jpeg'})).catch(() => null); if (!bm) continue;
    showBitmap(bm, F.sharp); bm.close();
    const found = (await detectFrame(null, 'detTex', t, FIN_RING, null, {again: () => false, min: () => 9, finder: true, land: true, job})).stands || [];
    for (const c of found) {
      if (job.stop || out.length >= 3) break;
      if (out.some(tr => { const w = pathAt(tr.pts, t); return w && angDistDeg(w[0], w[1], c.yaw, c.pitch) < Math.max(3, 0.6 * tr.rad); })) continue;
      const tmp = {name: 'it', rad: c.rad, shape: true, points: [[t, c.yaw, c.pitch]], outlines: [{t: +t.toFixed(3), pts: c.h.poly, w: +c.h.angW.toFixed(1), h: +c.h.angH.toFixed(1), key: 1}]};
      const got = await trackShape(tmp, sh, [t, c.yaw, c.pitch], job, say);
      if (got && got.pts[got.pts.length - 1][0] - got.pts[0][0] >= 6) out.push({id: 900 + out.length, cls: c.cls, holder: false, shape: true, pts: got.pts, outlines: got.outlines, gaps: [], rad: c.rad, mean: 0.5, best: c.sc, obs: got.pts});
    }
  }
  return out;
}
// An object's path through a shot as the finder's boxes give it (or the browser detector's, where the finder cannot
// run): what a look through the shot has found at the marked place, else the engine from the mark, forward and
// backward.  -> {pts, outlines, cls, holder}; null: nothing the detector knows there; false: stopped.
async function tracePath(o, sh, mark, stopLabel) {
  const key = shotKey(sh);
  if (shotScan && shotScan.key === key) {
    const tr = shotScan.tracks.find(x => { const w = pathAt(x.pts, mark[0]); return w && mark[0] >= x.pts[0][0] - 0.5 && mark[0] <= x.pts[x.pts.length - 1][0] + 0.5 && angDistDeg(w[0], w[1], mark[1], mark[2]) < Math.max(3, 0.6 * x.rad); });
    if (tr) return tr;
  }
  video.pause();
  const job0 = {stop: false, o}; batchJob = job0; setBusyUI(true, stopLabel); buildObjects();
  let res = null;
  try {
    $('ostat').textContent = (finderLoading() || detLoading()) + `looking for "${o.name}" ...`;
    const fin = await ensureFinder(), det = fin ? null : await ensureDetector();
    if (fin && o.shape && !job0.stop) { const p = await trackShape(o, sh, mark, job0, u => { $('ostat').textContent = `following "${o.name}" through the shot by its shape: ${Math.round(100 * u)}% ...`; }); if (p) res = {tracks: [p]}; }
    if (!res && (fin || det) && !job0.stop) res = await trackEngine(sh, {det, fin, job: job0, seed: {t: mark[0], yaw: mark[1], pitch: mark[2], rad: o.rad, at: t => objectAt(o, t)},
                                                         say: u => { $('ostat').textContent = `following "${o.name}" through the shot: ${Math.round(100 * u)}% ...`; }});
    if (job0.stop) { $('ostat').textContent = 'Tracking stopped.'; return false; }
  } catch (e) {
    console.error(e); $('ostat').textContent = `Looking for "${o.name}" stopped on an error: ` + (e && e.message || e) + '.'; return false;
  } finally { batchJob = null; setBusyUI(false); buildObjects(); }
  window.lastTrace = res;
  const got = res && res.tracks[0];
  return got && got.pts.length >= 3 ? got : null;
}
// The path becomes the object's: its points over that stretch, its outlines, and what else was suggested along it goes.
function keepPath(o, key, got) {
  const full = got.pts, lines = got.outlines;
  if (got.cls !== undefined) { o.cls = got.cls; o.holder = got.holder; }
  if (lines) o.outlines = (o.outlines || []).filter(x => x.t < full[0][0] - 1e-3 || x.t > full[full.length - 1][0] + 1e-3).concat(lines).sort((x, y) => x.t - y.t);
  const a = full[0][0], b = full[full.length - 1][0], gaps = [], usual = median(full.slice(1).map((q, k) => q[0] - full[k][0]));
  for (let k = 1; k < full.length; k++) if (full[k][0] - full[k - 1][0] > Math.max(1.2, 2.5 * usual)) gaps.push([full[k - 1][0], full[k][0]]);
  o.points = o.points.filter(q => q[0] < a - 1e-3 || q[0] > b + 1e-3).concat(full.map(q => q.slice())).sort((p1, p2) => p1[0] - p2[0]);
  o.suggested = false; o.traced = key;
  objects = objects.filter(x => x === o || !x.suggested || !x.points.every(q => { const w = objectAt(o, q[0]); return w && angDistDeg(w[0], w[1], q[1], q[2]) < 3; }));
  return {a, b, gaps};
}
async function trackAcrossShot(o) {
  if (batchJob || trk) return;
  const sh = shot(); if (!sh || !rot) return;
  const curT = now(), inShot = o.points.filter(p => p[0] >= sh.start - 1e-3 && p[0] <= sh.end + 1e-3), key = shotKey(sh);
  if (!inShot.length) { $('ostat').textContent = `"${o.name}" is not marked inside this shot.`; return; }
  const put = got => {
    const full = got.pts, {a, b, gaps} = keepPath(o, key, got), ends = [];
    if (freeLook) setLook(false);
    video.pause();
    const nKf = applyTrackedShotKeyframes(sh, full, 0.8);
    if (a > sh.start + 1) ends.push(`before ${a.toFixed(1)} s`);
    if (b < sh.end - 1) ends.push(`after ${b.toFixed(1)} s`);
    $('ostat').textContent = `Followed "${o.name}" from ${a.toFixed(1)} to ${b.toFixed(1)} s and wrote ${nKf} keyframes` + (ends.length ? `; ${ends.join(' and ')} it is not there or covered` : ' (the whole shot)') +
      gapsNote(gaps) + (gaps.length ? ' (the camera travels on to where it comes out)' : '') + '. Undo takes the keyframes back.';
    buildObjects();
    linesAhead(o, sh);
  };
  if (o.traced === key && inShot.length >= 3) return put({pts: inShot});
  const here = curT >= sh.start && curT <= sh.end ? objectAt(o, curT) : null;
  const mark = here ? [curT, here[0], here[1]] : inShot.reduce((a, b) => (Math.abs(b[0] - curT) < Math.abs(a[0] - curT) ? b : a)).slice();
  const got = await tracePath(o, sh, mark, 'Stop tracking');
  if (got === false) return;
  if (got) return put(got);
  return trackByPicture(o);
}
async function trackByPicture(o) {
  if (batchJob || trk) return;
  const sh = shot(); if (!sh || !rot) return;
  // where to start: where the object is at the playhead if it is known there, else its marked place nearest to it
  const curT = now(), inShot = o.points.filter(p => p[0] >= sh.start - 1e-3 && p[0] <= sh.end + 1e-3);
  if (!inShot.length) { $('ostat').textContent = `"${o.name}" is not marked inside this shot.`; return; }
  const at = curT >= sh.start && curT <= sh.end ? objectAt(o, curT) : null;
  const anchor = at ? [curT, at[0], at[1]] : inShot.reduce((a, b) => (Math.abs(b[0] - curT) < Math.abs(a[0] - curT) ? b : a)).slice();
  if (freeLook) setLook(false);
  video.pause();
  const job = {stop: false, o}; batchJob = job; setBusyUI(true, 'Stop tracking'); buildObjects();
  try {
    $('ostat').textContent = `reading frames for "${o.name}" ...`;
    // (with the finder, whatever the detector has a name for went to trackEngine: what is left has none, and the
    // detector in the page need not be fetched to say so)
    const feed = shotFeed(sh, TRK_RATE, FW, 12), detP = finderOn ? Promise.resolve(null) : ensureDetector();
    const first = await feed.load(feed.partOf(anchor[0]));
    if (!first.length) { $('ostat').textContent = 'the frames of the shot could not be read'; return; }
    const e0 = first.reduce((a, b) => (Math.abs(b.t - anchor[0]) < Math.abs(a.t - anchor[0]) ? b : a)), tA = e0.t, det = await detP;
    if (job.stop) { $('ostat').textContent = 'Tracking stopped.'; return; }
    const px0 = await decodeEntryPixels(e0, !!det), R0 = rotAt(tA);
    const baseSt = initTrackerState(px0, anchor[1], anchor[2], o.rad, R0), app0 = patchAppearHist(px0, anchor[1], anchor[2], baseSt.rad, R0);
    // what kind of thing it is, if the detector sees one there: then it can also say when it is no longer there
    let sem = null;
    if (det) for (const fov of [clamp(9 * baseSt.rad, 26, 56), 45, 24]) {
      const h = detectAt(det, 'detTex', tA, anchor[1], anchor[2], fov, null);
      if (h && h.sc >= 0.3) { sem = {cls: h.cls, fov: zoomFov(h)}; o.cls = h.cls; break; }
    }
    // is it whoever holds the camera?  (an object from a saved plan, or one the person marked, does not say so)
    if (sem && sem.cls === 'person' && !o.holder) {
      const hd = (await detectFrame(det, 'detTex', tA, DET_RING.concat(DET_LOW), px0, {again: () => false, min: () => 0.3, job})).dets.find(d => d.holder);
      if (hd && inBox(hd.h, ypDir(anchor[1], anchor[2]), 0.12)) o.holder = true;
    }
    const log = [], done = [0, 0];
    const sweep = async dir => {
      const st = {step: baseSt.step, rad: baseSt.rad, disc: baseSt.disc, p0: baseSt.p0, pA: new Float32Array(baseSt.p0),
                  tpl0: baseSt.tpl0, rel0: baseSt.rel0, tplA: new Float32Array(baseSt.tpl0), relA: new Float32Array(baseSt.rel0)};
      let yaw = anchor[1], pitch = anchor[2], vyaw = 0, vpitch = 0, lost = 0, prevPx = px0, prevT = tA, idx = 0, ended = false;
      let semT = tA, semMiss = 0, sure = {yaw, pitch, n: -1};        // sure: the last frame at which the detector agreed
      let appLast = app0, psrs = [], doubt = false;                  // its colours when last confirmed; recent match ratios
      const backTo = n => {              // what was followed after frame n was something else: take it back, look again from there
        for (let k = n + 1; k < cands.length; k++) cands[k].vis = false;
        lost = Math.max(3, cands.length - n - 1); vyaw = vpitch = 0; psrs = []; semMiss = 0; doubt = true;
        st.step = baseSt.step; st.pA.set(baseSt.p0); st.tplA.set(baseSt.tpl0); st.relA.set(baseSt.rel0);
        yaw = n >= 0 ? cands[n].at[0] : anchor[1]; pitch = n >= 0 ? cands[n].at[1] : anchor[2];
      };
      const cands = [], reach = Math.abs((dir > 0 ? sh.end : sh.start) - tA) || 1;
      for await (const e of feedFrom(feed, tA, dir)) {
        if (job.stop) return null;
        const t = e.t, dt = clamp(Math.abs(t - prevT), 1e-3, 1);
        done[dir > 0 ? 0 : 1] = clamp(Math.abs(t - tA) / reach, 0, 1);
        if (idx++ % 5 === 0) { $('ostat').textContent = `following "${o.name}" through the shot, ${dir > 0 ? 'forward' : 'backward'}: ${Math.round(50 * (done[0] + done[1]))}% ...`; await tick(); }
        const px = await decodeEntryPixels(e, !!sem), R = rotAt(t);
        const Scur = lost === 0 ? TRK_S : Math.min(30, 16 + lost * 2), sStep = lost < 3 ? st.step : Math.max(st.step, 0.40 * D2R);
        const pyaw = yaw + clamp(vyaw * dt, -5, 5), ppitch = clamp(pitch + clamp(vpitch * dt, -4, 4), -86, 86);
        const win = sampleRGB(px, pyaw, ppitch, sStep, TRK_T + 2 * Scur, R), ev = evalTrackerWindow(win, Scur, st), G = ev.G;
        const penW = lost === 0 ? 0.00048 : 0.00012, val = new Float32Array(G * G).fill(-99);
        for (let q = 0; q < G * G; q++) if (ev.resp[q] > -8) { const x = q % G - Scur, y = Math.floor(q / G) - Scur; val[q] = ev.resp[q] - penW * (x * x + y * y); }
        const peaks = [];
        for (let m = 0; m < 4; m++) {
          let bi = -1, bv = -90; for (let q = 0; q < G * G; q++) if (val[q] > bv) { bv = val[q]; bi = q; }
          if (bi < 0) break;
          const oy = Math.floor(bi / G), ox = bi % G, sc = ev.resp[bi];
          if (peaks.length && sc < 0.22) break;
          const sp = subpixelPeak(ev, ox, oy, Scur), yp = offsetToYP(pyaw, ppitch, sStep, sp.bx, sp.by);
          peaks.push({yaw: yp[0], pitch: yp[1], sc, sc0: ev.s0Map[bi], scCol: ev.colMap[bi], psr: sp.psr, ox, oy});
          for (let yy = Math.max(0, oy - 4); yy <= Math.min(G - 1, oy + 4); yy++) for (let xx = Math.max(0, ox - 4); xx <= Math.min(G - 1, ox + 4); xx++) val[yy * G + xx] = -99;
        }
        let simBest = 0;
        if (sem && lost >= 3 && lost % 4 === 3) {
          // out of sight for a while: has one of its kind, in its colours, turned up around where it should be?
          const found = (await detectFrame(det, 'detTex', t, [-55, 0, 55].map(d => [pyaw + d, clamp(ppitch, -42, 32), 64]), px, {again: () => false, min: () => 0.3, job})).dets;
          for (const h of found) {
            if (h.cls !== sem.cls || !!h.holder !== !!o.holder || angDistDeg(pyaw, ppitch, h.yaw, h.pitch) > 62) continue;
            const sim = Math.max(bhattSim(app0, h.hist), bhattSim(appLast, h.hist)); simBest = Math.max(simBest, sim);
            if (sim < 0.55 && !o.holder) continue;     // a hiker back in the sun after a rock: 0.58-0.67 against how he looked when first marked
            const eS = evalTrackerWindow(sampleRGB(px, h.yaw, h.pitch, st.step, TRK_T + 4, R), 2, st);
            peaks.unshift({yaw: h.yaw, pitch: h.pitch, sc: Math.max(eS.scoreAt(2, 2), 0.35 + 0.35 * sim), sc0: Math.max(eS.s0Map[12], 0.38), scCol: 0.25, psr: 4.5, ox: -1, oy: -1, sem: true});
            break;
          }
        }
        const top = peaks[0] || {yaw: pyaw, pitch: ppitch, sc: -1, sc0: -1, scCol: -1, psr: 0, ox: Scur, oy: Scur};
        let fbErr = 0;
        if (!top.sem && top.ox >= 0 && top.sc >= 0.34) {           // from the found place back into the frame before: does it lead to where we came from?
          const pMix = new Float32Array(4096); for (let b = 0; b < 4096; b++) pMix[b] = 0.5 * (st.p0[b] + st.pA[b]);
          const curM = makeTpl(ev.feats, ev.bins, ev.n, top.ox, top.oy, pMix, st.disc), Sfb = 9;
          const eFb = evalTrackerWindow(sampleRGB(prevPx, top.yaw, top.pitch, sStep, TRK_T + 2 * Sfb, rotAt(prevT)), Sfb, {p0: st.p0, pA: st.pA, tpl0: curM.tpl, rel0: curM.rel, tplA: curM.tpl, relA: curM.rel});
          let bFb = -99, qFb = 0; for (let q = 0; q < eFb.G * eFb.G; q++) if (eFb.resp[q] > bFb) { bFb = eFb.resp[q]; qFb = q; }
          const back = offsetToYP(top.yaw, top.pitch, sStep, qFb % eFb.G - Sfb, Math.floor(qFb / eFb.G) - Sfb);
          fbErr = angDistDeg(back[0], back[1], yaw, pitch);
        }
        const colOk = st.disc < 0.22 || top.scCol > (lost > 0 ? 0.08 : -0.01);
        let vis = top.sc >= 0.36 && top.sc0 >= (lost > 0 ? 0.36 : 0.26) && colOk && (!!top.sem || fbErr <= 2.4 || (lost > 0 && top.sc0 >= 0.48 && top.scCol > 0.14));
        if (vis && doubt && !top.sem && top.psr < TRK_PSR_BACK) vis = false;       // lost once: only a clear match brings it back
        let semOk = null;
        if (top.sem) { semT = t; semMiss = 0; sure = {yaw: top.yaw, pitch: top.pitch, n: cands.length}; appLast = patchAppearHist(px, top.yaw, top.pitch, st.rad, R); }
        else if (sem && vis && Math.abs(t - semT) >= TRK_SEM_EVERY) {
          semT = t; semOk = !!detectAt(det, 'detTex', t, top.yaw, top.pitch, sem.fov, sem.cls);
          if (semOk) { semMiss = 0; sure = {yaw: top.yaw, pitch: top.pitch, n: cands.length}; appLast = patchAppearHist(px, top.yaw, top.pitch, st.rad, R); }
          else if (++semMiss >= TRK_SEM_MISSES) { backTo(sure.n); vis = false; peaks.length = 0; }       // none of its kind here for seconds
        } else if (!sem && vis) {
          psrs.push(top.psr); if (psrs.length > TRK_PSR_N) psrs.shift();
          if (psrs.length === TRK_PSR_N && psrs.reduce((a, b) => a + b, 0) / TRK_PSR_N < TRK_PSR_MIN) { backTo(cands.length - TRK_PSR_N); vis = false; peaks.length = 0; }
        }
        if (vis) doubt = false;
        log.push({t: +t.toFixed(3), dir, sc: +top.sc.toFixed(2), sc0: +top.sc0.toFixed(2), col: +top.scCol.toFixed(2), psr: +top.psr.toFixed(1), fb: +fbErr.toFixed(1), vis, sem: semOk, re: !!top.sem, sim: +simBest.toFixed(2), lost});
        if (!vis) {
          lost++; vyaw *= 0.85; vpitch *= 0.85;
          if (peaks.length) { yaw = pyaw; pitch = ppitch; }
          peaks.unshift({yaw, pitch, sc: 0.25, sc0: 0.20, scCol: 0, psr: 1});
        } else {
          const dy = wrap180(top.yaw - yaw), dp = top.pitch - pitch;
          vyaw = lost > 0 ? 0 : 0.72 * vyaw + 0.28 * (dy / dt);
          vpitch = lost > 0 ? 0 : 0.72 * vpitch + 0.28 * (dp / dt);
          lost = 0; yaw = top.yaw; pitch = top.pitch;
          if (!top.sem && idx % 3 === 0 && top.sc > 0.50 && top.psr > 2.8) {          // has it come closer or gone further?
            for (const sf of [0.91, 1.09]) {
              const cand = clamp(st.step * sf, 0.16 * D2R, 0.55 * D2R), es = evalTrackerWindow(sampleRGB(px, yaw, pitch, cand, TRK_T + 2, R), 1, st);
              if (es.scoreAt(1, 1) - 0.012 > top.sc) { st.step = 0.75 * st.step + 0.25 * cand; break; }
            }
          }
          if (!top.sem && top.ox >= 0 && top.sc > 0.50 && top.sc0 > 0.34 && fbErr < 1.4 && top.psr > 2.8) updateAdaptiveModel(st, ev, top.ox, top.oy, win, 0.055, idx % 4 === 0);
        }
        prevPx = px; prevT = t;
        cands.push({t, vis, at: [yaw, pitch], peaks: peaks.slice(0, 4)});
        if (lost > TRK_LOST_S * TRK_RATE) { ended = true; break; }
      }
      while (cands.length && !cands[cands.length - 1].vis) { cands.pop(); ended = true; }
      if (!cands.length) return {pts: [], ended};
      // the best path through the kept places: a good match in every frame, and no jumps between frames
      const Ns = cands.length, cost = cands.map(c => new Float64Array(c.peaks.length).fill(1e9)), from = cands.map(c => new Int32Array(c.peaks.length));
      cands[0].peaks.forEach((p, j) => { const d0 = angDistDeg(p.yaw, p.pitch, anchor[1], anchor[2]); cost[0][j] = -p.sc + 0.03 * d0 * d0; });
      for (let s = 1; s < Ns; s++) cands[s].peaks.forEach((p, j) => {
        cands[s - 1].peaks.forEach((q, i) => {
          const ang = angDistDeg(q.yaw, q.pitch, p.yaw, p.pitch), tot = cost[s - 1][i] - p.sc - 0.25 * p.sc0 + (ang < 6.5 ? 0.018 * ang * ang : 0.60 + 0.005 * ang * ang);
          if (tot < cost[s][j]) { cost[s][j] = tot; from[s][j] = i; }
        });
      });
      let bj = 0; for (let j = 1; j < cost[Ns - 1].length; j++) if (cost[Ns - 1][j] < cost[Ns - 1][bj]) bj = j;
      const path = new Array(Ns);
      for (let s = Ns - 1; s >= 0; s--) { path[s] = cands[s].peaks[bj]; bj = from[s][bj]; }
      const pts = [];
      for (let s = 0; s < Ns;) {
        if (cands[s].vis) { pts.push([+cands[s].t.toFixed(3), +path[s].yaw.toFixed(2), +path[s].pitch.toFixed(2)]); s++; continue; }
        let e2 = s; while (e2 < Ns && !cands[e2].vis) e2++;        // not seen from s to e2 - 1: a straight, eased bridge between its neighbours
        const A = s > 0 ? path[s - 1] : {yaw: anchor[1], pitch: anchor[2]}, tA2 = s > 0 ? cands[s - 1].t : tA, B = path[e2], dyAB = wrap180(B.yaw - A.yaw);
        for (let m = s; m < e2; m++) {
          const u = (cands[m].t - tA2) / ((cands[e2].t - tA2) || 1), us = u * u * (3 - 2 * u);
          pts.push([+cands[m].t.toFixed(3), +wrap180(A.yaw + dyAB * us).toFixed(2), +(A.pitch + (B.pitch - A.pitch) * us).toFixed(2)]);
        }
        s = e2;
      }
      return {pts, ended};
    };
    const fwd = await sweep(1); if (!fwd) { $('ostat').textContent = 'Tracking stopped.'; return; }
    const bwd = await sweep(-1); if (!bwd) { $('ostat').textContent = 'Tracking stopped.'; return; }
    window.lastTrack = {name: o.name, anchor: [tA, anchor[1], anchor[2]], kind: sem && sem.cls, log};       // for a look from the console
    const full = bwd.pts.reverse().concat([[+tA.toFixed(3), +anchor[1].toFixed(2), +anchor[2].toFixed(2)]], fwd.pts);
    if (full.length < 3) { $('ostat').textContent = `"${o.name}" could not be followed from ${tA.toFixed(1)} s: it is not found again in the frames next to it.`; return; }
    const a = full[0][0], b = full[full.length - 1][0];
    o.points = o.points.filter(q => q[0] < a - 1e-3 || q[0] > b + 1e-3).concat(full).sort((p1, p2) => p1[0] - p2[0]);
    o.suggested = false;
    // a suggestion that lies on this path all along is the same thing seen again: it has served its purpose
    objects = objects.filter(x => x === o || !x.suggested || !x.points.every(q => { const w = objectAt(o, q[0]); return w && angDistDeg(w[0], w[1], q[1], q[2]) < 8; }));
    const nKf = applyTrackedShotKeyframes(sh, full), lostAt = [];
    if (bwd.ended) lostAt.push(`before ${a.toFixed(1)} s`);
    if (fwd.ended) lostAt.push(`after ${b.toFixed(1)} s`);
    $('ostat').textContent = `Followed "${o.name}" from ${a.toFixed(1)} to ${b.toFixed(1)} s and wrote ${nKf} keyframes` +
      (lostAt.length ? `; ${lostAt.join(' and ')} it is ${sem ? 'not there or covered' : 'not recognisable'}.` : ' (the whole shot).') + ' Undo takes the keyframes back.';
  } finally { batchJob = null; setBusyUI(false); buildObjects(); }
}

function skipNote() { $('oforget').style.display = skipCam.length ? '' : 'none'; $('oforget').textContent = `Suggest the ${skipCam.length} removed place${skipCam.length === 1 ? '' : 's'} again`; }
$('oforget').onclick = () => { skipCam = []; skipNote(); };
$('osuggest').onclick = () => { suggestObjects().catch(e => { thHold = false; batchJob = null; setBusyUI(false); $('ostat').textContent = 'could not detect objects: ' + e.message; }); };
$('osuggestshot').onclick = () => { suggestAcrossShot().catch(e => { thHold = false; batchJob = null; setBusyUI(false); $('ostat').textContent = 'shot scan failed: ' + e.message; }); };
$('oclear').onclick = () => { const n = objects.length; objects = objects.filter(o => !o.suggested); if (objects.length !== n) setDirty(true); buildObjects(); };

// ---------------------------------------------------------------- corrections and finish (render only)
function buildFx() {
  const sh = shot(); if (!sh || !sh.fx) return; const f = sh.fx;
  const pick = (id, v, label) => { const el = $(id); if (![...el.options].some(o => o.value === String(v))) { const o = document.createElement('option'); o.value = String(v); o.textContent = label; el.append(o); } el.value = String(v); };
  $('fxfog').checked = f.defog > 0; $('fxfogs').disabled = !(f.defog > 0); $('fxfogs').value = +(f.defog > 0 ? f.defog : S.fog_strength).toFixed(2);
  $('fxrs').checked = f.rolling_shutter !== 0;
  pick('fxseam', f.seam_steady, `steady over ${f.seam_steady} s`); pick('fxdn', f.denoise, `${f.denoise} frames each side`);
  $('fxguard').value = f.lens_guard || 'legacy'; $('fxguard').disabled = !!S.dive;
  const dis = f.parallax === 'dis';
  $('fxdis').checked = dis; $('fxdis').disabled = !S.dis && !dis; $('fxdisnote').textContent = S.dis ? '' : 'not for this clip';
  if (!dis) $('fxpar').value = String(f.parallax);
  $('fxpar').disabled = $('fxseam').disabled = $('fxblend').disabled = dis;
  $('fxguardnote').textContent = dis ? '' : 'exports only';
  $('fxblend').checked = f.seam_blend; $('fxmatch').checked = f.color_match; $('fxflick').checked = f.deflicker;
  $('fxvio').checked = f.defringe > 0; $('fxvios').disabled = !(f.defringe > 0); $('fxvios').value = +(f.defringe || 1).toFixed(2);
  ['fxpar', 'fxblend', 'fxmatch', 'fxflick', 'fxvio'].forEach(id => { if (S.dive) { $(id).disabled = true; $(id).parentNode.title = 'Not for dive-case footage.'; } });
  $('fxdns').disabled = !f.denoise || f.denoise === 'auto'; $('fxdns').title = f.denoise === 'auto' ? 'measured from the noise in the shot' : ''; $('fxdns').value = +f.denoise_strength.toFixed(2);
  $('fxfi').value = +f.fade_in.toFixed(2); $('fxfo').value = +f.fade_out.toFixed(2);
}
const fxSet = fn => () => { const sh = shot(); if (!sh || !sh.fx) return; pushUndo(); fn(sh.fx); buildFx(); };
const fxNum = (id, dflt, lo, hi) => { const v = parseFloat($(id).value); return clamp(isFinite(v) ? v : dflt, lo, hi); };
$('fxfog').onchange = fxSet(f => { f.defog = $('fxfog').checked ? fxNum('fxfogs', S.fog_strength, 0.2, 4) : 0; });
$('fxfogs').onchange = fxSet(f => { f.defog = fxNum('fxfogs', S.fog_strength, 0.2, 4); });
$('fxrs').onchange = fxSet(f => { f.rolling_shutter = $('fxrs').checked ? -1 : 0; });
$('fxseam').onchange = fxSet(f => { const v = $('fxseam').value; f.seam_steady = v === 'static' ? 'static' : parseFloat(v); });
$('fxdn').onchange = fxSet(f => { f.denoise = $('fxdn').value === 'auto' ? 'auto' : parseInt($('fxdn').value, 10) || 0; });
$('fxguard').onchange = fxSet(f => { f.lens_guard = $('fxguard').value; });
$('fxdis').onchange = fxSet(f => { f.parallax = $('fxdis').checked ? 'dis' : $('fxpar').value === 'true'; });
$('fxpar').onchange = fxSet(f => { f.parallax = $('fxpar').value === 'true'; });
$('fxblend').onchange = fxSet(f => { f.seam_blend = $('fxblend').checked; });
$('fxmatch').onchange = fxSet(f => { f.color_match = $('fxmatch').checked; });
$('fxflick').onchange = fxSet(f => { f.deflicker = $('fxflick').checked; });
$('fxvio').onchange = fxSet(f => { f.defringe = $('fxvio').checked ? fxNum('fxvios', 1, 0.1, 1) : 0; });
$('fxvios').onchange = fxSet(f => { f.defringe = fxNum('fxvios', 1, 0.1, 1); });
$('fxdns').onchange = fxSet(f => { f.denoise_strength = fxNum('fxdns', 1, 0.1, 4); });
$('fxfi').onchange = fxSet(f => { f.fade_in = fxNum('fxfi', 0, 0, 30); });
$('fxfo').onchange = fxSet(f => { f.fade_out = fxNum('fxfo', 0, 0, 30); });
$('fxall').onclick = () => {
  const sh = shot(); if (!sh || !sh.fx || shots.length < 2) return; pushUndo();
  shots.forEach(o => { o.fx = Object.assign({}, sh.fx); }); say('All ' + shots.length + ' shots now have these corrections.');
};

function refresh() { buildShots(); buildShotForm(); buildCuts(); buildLook(); buildFx(); buildObjects(); buildKeyTable(); $('zshot').className = zoomShot ? 'on' : ''; $('zclip').className = zoomShot ? '' : 'on'; }
function shotField(fn) { return () => { const sh = shot(); if (!sh) return; pushUndo(); fn(sh); refresh(); }; }
$('sname').onchange = shotField(sh => { sh.name = $('sname').value.trim() || sh.name; });
// the cuts stay inside the shot: a start or end that lands in a cut moves on to where that cut ends or begins
const spanField = fn => () => { const sh = shot(); if (!sh) return; const before = snapshot(), [a, b] = fn(sh); if (setSpan(sh, a, b)) undoTo(before); else say('That would leave nothing of the shot.'); refresh(); };
$('sstart').onchange = spanField(sh => [clamp(parseFloat($('sstart').value) || 0, 0, sh.end - 0.1), sh.end]);
$('send').onchange = spanField(sh => [sh.start, clamp(parseFloat($('send').value) || 0, sh.start + 0.1, S.duration)]);
$('sstartp').onclick = spanField(sh => [+clamp(goal(), 0, sh.end - 0.1).toFixed(3), sh.end]);
$('sendp').onclick = spanField(sh => [sh.start, +clamp(goal(), sh.start + 0.1, S.duration).toFixed(3)]);
$('tin').onclick = () => setMark(0); $('tout').onclick = () => setMark(1); $('tcut').onclick = cutOut; $('tkeep').onclick = keepOnly;
$('sspeed').onchange = shotField(sh => { if ($('sspeed').value === '') return; const v = spVal($('sspeed').value); sh.keyframes.forEach(k => { k[6] = v; }); });
$('sease').onchange = shotField(sh => { const v = $('sease').value; if (!v) return; sh.keyframes.forEach(k => { k[5] = v; }); if (v === 'spline' || v === 'smoothstep') sh.ease = v; });
$('zshot').onclick = () => { zoomShot = true; refresh(); };
$('zclip').onclick = () => { zoomShot = false; refresh(); };
$('newshot').onclick = () => {
  const t = now(), v = viewAt(t), cur = shot();
  const next = shots.map(s => s.start).filter(s => s > t + 0.2).sort((a, b) => a - b)[0];
  const end = +Math.min(S.duration, next !== undefined ? next : t + 10, t + 30).toFixed(3);
  if (end - t < 0.5) { say('Not enough room after the playhead for a new shot.'); return; }
  pushUndo();
  shots.push({src: null, name: `shot_${shots.length + 1}`, start: +t.toFixed(3), end, cuts: [], ease: cur ? cur.ease : 'spline',
              look: cur ? cur.look : '', grade: Object.assign({}, cur ? cur.grade : S.looks.original.values),
              fx: Object.assign({}, cur && cur.fx ? cur.fx : S.fx_default),
              keyframes: [[+t.toFixed(3), v[0], v[1], v[2], v[3], cur ? cur.ease : 'spline', 1], [end, v[0], v[1], v[2], v[3], cur ? cur.ease : 'spline', 1]]});
  shots.sort((a, b) => a.start - b.start); sel = shots.findIndex(s => s.start === +t.toFixed(3)); selK = -1; refresh();
};
$('delshot').onclick = () => { if (shots.length <= 1) { say('The plan needs at least one shot.'); return; } pushUndo(); shots.splice(sel, 1); sel = clamp(sel, 0, shots.length - 1); selK = -1; refresh(); };

// ---------------------------------------------------------------- transport
function addKey() { const before = snapshot(), had = keyAt(now(), false), k = keyAt(now(), true); if (k < 0) return; if (had < 0) { undoStack.push(before); redoStack = []; setDirty(true); } selK = k; refresh(); }
function stepKey(dir) {
  const sh = shot(); if (!sh) return; const t = now(), eps = 0.5 / S.fps;
  const ts = sh.keyframes.map(k => k[0]); const c = dir > 0 ? ts.find(x => x > t + eps) : [...ts].reverse().find(x => x < t - eps);
  if (c !== undefined) { video.pause(); seek(c); selK = ts.indexOf(c); buildKeyTable(); }
}
function setLook(on) {                   // looking around: the mouse turns the view and nothing sticks
  freeLook = on; look = {yaw: 0, pitch: 0, fov: 0}; $('stick').checked = !on;
  $('look').className = on ? 'on' : ''; $('look').textContent = on ? 'Back to the plan view' : 'Look around';
  $('mode').style.display = on ? 'block' : 'none'; $('keylook').style.display = on ? '' : 'none';
}
$('play').onclick = () => { if (video.paused) { const sh = shot(); if ($('loop').checked && sh && (now() >= sh.end - 0.05 || now() < sh.start)) seek(sh.start); video.play(); } else video.pause(); };
$('back').onclick = () => { video.pause(); seek(goal() - 1 / S.fps); };
$('fwd').onclick = () => { video.pause(); seek(goal() + 1 / S.fps); };
$('pk').onclick = () => stepKey(-1); $('nk').onclick = () => stepKey(1);
$('rate').onchange = () => { video.playbackRate = parseFloat($('rate').value); applyRate(now()); };
$('addk').onclick = addKey; $('undo').onclick = doUndo; $('redo').onclick = doRedo;
// the person's own choice is kept for the next visit (following an object switches looking around off without changing it)
function userLook(on) { setLook(on); try { localStorage.setItem('look360.stick', on ? '0' : '1'); } catch (e) { /* private window */ } }
$('look').onclick = () => userLook(!freeLook);
$('stick').onchange = () => userLook(!$('stick').checked);
$('keylook').onclick = () => {
  const v = viewAt(now()), before = snapshot(); freeLook = false; const k = keyAt(now(), true); freeLook = true;
  if (k < 0) return; undoStack.push(before); redoStack = []; setDirty(true);
  const kf = shot().keyframes[k]; kf[1] = v[0]; kf[2] = v[1]; kf[3] = v[2]; selK = k; setLook(false); refresh();
};
addEventListener('keydown', e => {
  const tag = (e.target.tagName || '').toLowerCase(), kind = (e.target.type || '').toLowerCase();
  const typing = tag === 'select' || tag === 'textarea' || (tag === 'input' && !['range', 'checkbox', 'button'].includes(kind));
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); save(); return; }
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); if (e.shiftKey) doRedo(); else doUndo(); return; }
  if (typing || !S) return;
  if (kind === 'range' && e.key.startsWith('Arrow')) return;          // the arrows belong to a focused slider
  if (e.key === ' ') { e.preventDefault(); $('play').onclick(); }
  else if (e.key === 'ArrowLeft') { e.preventDefault(); video.pause(); seek(goal() - (e.shiftKey ? 1 : 1 / S.fps)); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); video.pause(); seek(goal() + (e.shiftKey ? 1 : 1 / S.fps)); }
  else if (e.key === '[') stepKey(-1); else if (e.key === ']') stepKey(1);
  else if (e.key.toLowerCase() === 'k') addKey();
  else if (e.key.toLowerCase() === 'l') userLook(!freeLook);
  else if (e.key.toLowerCase() === 'i') setMark(0); else if (e.key.toLowerCase() === 'o') setMark(1);
  else if (e.key.toLowerCase() === 'x') cutOut();
  else if (e.key.toLowerCase() === 'b') showBefore = true;
  else if (e.key === 'Delete' || e.key === 'Backspace') { const i = selK >= 0 ? selK : keyAt(now(), false); if (i >= 0) removeKey(i); }
});
addEventListener('keyup', e => { if (e.key.toLowerCase() === 'b') showBefore = false; });
addEventListener('blur', () => { showBefore = false; });
addEventListener('resize', fitCanvas);
cv.addEventListener('webglcontextlost', e => { e.preventDefault(); say('The browser lost the graphics context: save the plan and reload the page.', 600000); });
// A folder is open: going to another clip leaves this one as it is.  What the page holds (unsaved shots, objects,
// the playhead) goes to the editor, which hands it back when the clip is opened again.
let leaving = false;
const draftBody = () => JSON.stringify({shots, objects, aspect: S.aspect_name, t: goal(), sel, dirty});
$('lib').onclick = async () => {
  video.pause();
  try { await fetch('/api/draft', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Look360': '1'}, body: draftBody()}); } catch (e) { /* the editor is gone: nothing to keep it in */ }
  leaving = true; location.href = '/library';
};
addEventListener('pagehide', () => { if (S && S.library && !leaving) fetch('/api/draft', {method: 'POST', keepalive: true, headers: {'Content-Type': 'application/json', 'X-Look360': '1'}, body: draftBody()}).catch(() => 0); });
addEventListener('beforeunload', e => { if (dirty && !leaving) { e.preventDefault(); e.returnValue = ''; } });

// ---------------------------------------------------------------- server
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Look360': '1'}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({error: 'bad answer from the server'}));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
async function save(name) {
  try {
    const j = await api('/api/save', {shots, name: name || null, aspect: S.aspect_name, objects: objects.map(o => ({name: o.name, note: o.note, points: o.points}))});
    shots = withCuts(j.shots); S.plan_name = j.plan_name; sel = clamp(sel, 0, shots.length - 1); $('title').textContent = 'Plan: ' + j.plan_name;
    setDirty(false); refresh(); say('Saved ' + j.saved);
  } catch (e) { say('Not saved: ' + e.message, 6000); }
}
$('save').onclick = () => save();
$('saveas').onclick = () => { const n = prompt('Save the plan under which file name (in the same folder)?', S.plan_name.replace(/\.json$/, '') + '_edit.json'); if (n) save(n.endsWith('.json') ? n : n + '.json'); };
// ---------------------------------------------------------------- preview picture: standard or sharp
const SRC_STD = '/proxy.mp4', SRC_SHARP = '/proxy_sharp.mp4';
// With DIS the preview has videos and paused frames of its own.  disKey is the lens guard setting the selected shot
// is stitched with by DIS ('' = by a seam) and disSt what the server has for it; the play loop calls syncDis, so every
// way of changing that -- the check box, another shot, undo -- comes through one place.
let disKey = null, disSt = null, disPoll = null, disExact = '', pqPref = 'std';
const disOf = sh => sh && sh.fx && sh.fx.parallax === 'dis' ? sh.fx.lens_guard || 'auto' : '';
const pieceStart = (sh, t) => (sh.cuts || []).reduce((a, c) => c[1] <= t + 1e-3 ? Math.max(a, c[1]) : a, sh.start);     // a render starts DIS anew behind a cut
const sharpSrc = () => disKey ? '/dis_sharp.mp4?dis=' + disKey : SRC_SHARP;
const srcOf = kind => kind === 'sharp' ? sharpSrc() : disKey && disSt && disSt.play.available ? '/dis_play.mp4?dis=' + disKey : SRC_STD;
function syncDis() {
  if (!S || rec || batchJob || trk) return;                 // not under a pass that is reading the picture
  const key = disOf(shot()); if (key === disKey) return;
  disKey = key; disSt = null; disExact = ''; fullBad = 0; sharpAvail = false;
  clearInterval(disPoll); disPoll = setInterval(tickDis, 1500); tickDis(true);
}
async function tickDis(first) {
  const key = disKey, t = video.currentTime;
  try {
    let st = await api('/api/sharp?dis=' + key + (key ? '&t=' + t.toFixed(4) : ''));
    if (key && first === true && !st.play.available && st.play.state !== 'running') st = await api('/api/sharp', {dis: key, kind: 'play'});
    if (key !== disKey) return;
    if (st.play) disSt = st;
    if (st.exact && video.paused) disExact = t.toFixed(4);
    sharpNote(st);
    const kind = pqPref === 'sharp' && !st.available ? (S.still.available ? 'pause' : 'std') : pqPref;
    if (!rec && !batchJob && !trk && (kind !== pq || video.getAttribute('src') !== srcOf(kind))) setSource(kind, true);
    if (!key) clearInterval(disPoll);
  } catch (e) { if (key === disKey) { clearInterval(disPoll); if (key) $('pqstat').textContent = 'DIS preview: ' + e.message; } }
}
function setSource(kind, keep) {             // keep: the picture's variant changed, not the person's choice of preview
  const t = now(), playing = S && !video.paused && haveFrame, src = srcOf(kind);
  pq = kind; if (!keep) { pqPref = kind; try { localStorage.setItem('look360.pq', kind); } catch (e) { /* private window */ } }
  $('pq').value = kind; stillT = -1; stillLvl = 0; stillSig = ''; midWant = -1; fullWant = ''; needUpload = 3;
  if (video.getAttribute('src') !== src) {
    haveFrame = false; video.src = src;
    video.addEventListener('loadedmetadata', () => { video.playbackRate = parseFloat($('rate').value); seek(t); if (playing) video.play(); }, {once: true});
  }
}
// Paused frames.  Once the video has stood still for a moment the standard frame is replaced, first
// by the same instant of the 3840 playback copy if the clip has one (a second video element: quick),
// then by the frame at the camera's full resolution, which the server cuts or stitches for us.
const midOK = () => pq === 'pause' && sharpAvail;
const fullOK = () => pq !== 'std' && S.still.available && fullBad < 2;
// what a paused frame can show of the corrections: the selected shot's fog removal and seam setting,
// while the playhead is inside that shot
function stillFx(t) {
  const sh = shot(), inside = sh && sh.fx && t >= sh.start - 1e-3 && t <= sh.end + 1e-3, key = disOf(sh);
  // DIS filters over time: from where a render of this frame starts, or outside the shot from a second before it
  const dis = key ? `&dis=${key}&d0=${inside ? pieceStart(sh, t) : Math.max(0, t - 1).toFixed(4)}${inside ? '&d1=' + sh.end : ''}${disExact === t.toFixed(4) ? '&x=1' : ''}` : '';
  if (!inside) return {q: dis, fog: false};
  const f = sh.fx;
  return {q: `&defog=${f.defog}&seam=${key ? 0 : f.seam_steady}&f0=${sh.start}&f1=${sh.end}&src=${Number.isInteger(sh.src) ? sh.src : -1}` + dis, fog: f.defog > 0};
}
const stillWanted = t => t.toFixed(4) + stillFx(t).q;
function wantStill() {
  syncDis();
  if (pq === 'std' || !haveFrame) return;
  const t = video.currentTime;
  if (!video.paused || video.seeking) { stillT = -1; stillLvl = 0; stillSig = ''; midWant = -1; fullWant = ''; clearTimeout(stillTimer); stillTimer = null; return; }
  if (stillT >= 0 && Math.abs(t - stillT) > 1e-4) { stillT = -1; stillLvl = 0; stillSig = ''; }
  if (stillTimer) return;
  const want = stillWanted(t);
  const mid = midOK() && stillLvl < 1 && Math.abs(t - midWant) > 1e-4;
  const full = fullOK() && !(stillLvl >= 2 && stillSig === want) && !fullBusy && fullWant !== want;
  if (!mid && !full) return;
  stillTimer = setTimeout(() => {
    stillTimer = null;
    if (!video.paused || video.seeking || Math.abs(video.currentTime - t) > 1e-4) return;
    if (mid) {
      midWant = t; if (v2.getAttribute('src') !== sharpSrc()) v2.src = sharpSrc();
      if (v2.readyState >= 1) v2.currentTime = t; else v2.addEventListener('loadedmetadata', () => { if (midWant >= 0) v2.currentTime = midWant; }, {once: true});
    }
    if (full) { fullWant = want; loadFull(t, want, stillFx(t).q); }
  }, 250);
}
function putStill(source, t, lvl, sig) {
  if (pq === 'std' || !gl || !video.paused || video.seeking || Math.abs(video.currentTime - t) > 0.02) return;
  if (stillLvl > lvl || (stillLvl === lvl && stillSig === sig)) return;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
  try { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source); stillT = video.currentTime; stillLvl = lvl; stillSig = sig; } catch (e) { /* frame not ready */ }
}
v2.addEventListener('seeked', () => putStill(v2, v2.currentTime, 1, ''));
// The fog map of a shot is measured once, over the whole shot (half a minute and more): while a paused frame
// waits for it the page asks how far the measurement is and says so, in the read-out and under the fog control.
let fogProg = null, fogPoll = null;      // {done, total} of a running measurement | null
function fogWatch(on) {
  clearInterval(fogPoll); fogPoll = null;
  const show = st => {
    fogProg = st && st.state === 'measuring' ? st : null;
    $('fogstat').textContent = fogProg ? `measuring the lens fog of this shot: ${fogProg.total ? Math.round(100 * fogProg.done / fogProg.total) + '% (' + fogProg.done + ' of ' + fogProg.total + ' key frames)' : '...'}` : '';
  };
  if (!on) { show(null); return; }
  const tick = async () => { try { const st = await api('/api/fog'); if (fogPoll) show(st); } catch (e) { /* server gone */ } };
  fogPoll = setInterval(tick, 700); tick();
}
function loadFull(t, sig, q) {
  fullBusy = true; const img = new Image();
  if (/&defog=(?!0&)/.test(q)) fogWatch(true);          // this frame has its fog removed: its map may have to be measured first
  const done = ok => {
    fullBusy = false; fogWatch(false);
    if (!ok) { if (++fullBad >= 2) say('Full-resolution frames could not be made for this clip; the preview stays as it is.', 8000); return; }
    fullBad = 0;
    // still the frame and the settings on screen (one that DIS can by now do better is shown until that comes)
    const plain = s => s.replace('&x=1', '');
    if (plain(sig) === plain(stillWanted(video.currentTime))) putStill(img, t, 2, sig);
  };
  img.onload = () => { if (img.decode) img.decode().then(() => done(true), () => done(true)); else done(true); };
  img.onerror = () => done(false);
  img.src = `/api/still?t=${t.toFixed(4)}&w=${Math.min(S.still.w, maxTex)}${q}`;
}
function sharpNote(st) {
  sharpAvail = st.available;
  $('pq').options[2].textContent = 'preview: sharp playback as well' + (st.available ? '' : ' (stitch a copy first)');
  const pl = st.play, pct = pl && (pl.progress.match(/(\d+)%/) || [])[1];
  $('pqstat').textContent = pl && pl.state === 'running' ? (pl.stage === 'waiting' ? 'DIS playback waits for another preparation' : `stitching the DIS playback${pct ? ' ' + pct + '%' : ''}`) + ' (paused frames show DIS already)'
    : pl && pl.state === 'failed' ? 'DIS playback failed: ' + pl.error
    : st.state === 'running' ? `stitching the sharp playback copy` + (st.progress ? ' ' + st.progress.replace(/^.*?(\d+%).*$/, '$1') : '') + ` (${Math.round(st.seconds / 60)} of about ${st.minutes} min)`
    : (st.state === 'failed' ? 'sharp playback copy failed: ' + st.error
       : (st.seam === 'running' ? 'solving the clip\'s seam once: paused frames come quicker when it is done' : ''));
}
// the clip's seam is solved once in the background; say so while it runs
function pollSeam() {
  clearInterval(seamPoll);
  seamPoll = setInterval(async () => {
    if (disKey) return;                    // tickDis asks then
    try { const st = await api('/api/sharp'); if (st.state !== 'running') sharpNote(st); if (st.seam !== 'running' && st.seam !== 'idle') clearInterval(seamPoll); } catch (e) { /* server gone */ }
  }, 5000);
}
function pollSharp() {
  clearInterval(sharpPoll);
  const key = disKey || '';
  const tick = async () => {
    if (key !== (disKey || '')) { clearInterval(sharpPoll); return; }
    try {
      const st = await api('/api/sharp?dis=' + key); sharpNote(st);
      if (st.available) { clearInterval(sharpPoll); if (pqWant) { setSource(pqWant); pqWant = null; say('The sharp playback copy is ready.'); } }
      else if (st.state !== 'running') clearInterval(sharpPoll);
    } catch (e) { /* server gone */ }
  };
  tick(); sharpPoll = setInterval(tick, 2000);
}
$('pq').onchange = async () => {
  const kind = $('pq').value;
  if (kind === 'pause' && !S.still.available) { $('pq').value = pq; say('Full-resolution frames are not available for this clip (dive-case footage).', 6000); return; }
  if (kind !== 'sharp') { pqWant = null; setSource(kind); return; }
  try {
    const st = await api('/api/sharp?dis=' + (disKey || ''));
    if (st.available) { setSource(kind); return; }
    $('pq').value = pq;
    if (st.state !== 'running') {
      if (!confirm(`Stitch a ${st.size[0]}x${st.size[1]} copy of this clip for sharp playback?\n\nIt takes about ${st.minutes} minutes, once, and you can keep editing meanwhile. Paused frames are shown at full resolution either way.`)) return;
      await api('/api/sharp', {dis: disKey || ''});
    }
    pqWant = kind; pollSharp();
  } catch (e) { $('pq').value = pq; say('Sharp preview: ' + e.message, 6000); }
};
['seeked', 'loadeddata', 'canplay'].forEach(n => video.addEventListener(n, () => { needUpload = 3; }));
['seeking', 'emptied', 'loadstart'].forEach(n => video.addEventListener(n, () => { frameT = -1; }));     // another picture is on its way
['emptied', 'loadstart'].forEach(n => video.addEventListener(n, () => { seenT = -1; seekWant = null; clearTimeout(seekTimer); seekTimer = null; }));
// a place was asked for during this seek: go there once its own picture has been shown (onVideoFrame), or after a
// moment if the browser presents nothing new (the same frame again, a hidden tab)
video.addEventListener('seeked', () => { if (seekWant !== null) { clearTimeout(seekTimer); seekTimer = setTimeout(nextSeek, 90); } });
if (syncExact) video.requestVideoFrameCallback(onVideoFrame);
// a browser that decodes the sharp picture in software may not keep up: say so once instead of stuttering silently
let pbq = null, sharpWarned = false;
setInterval(() => {
  if (!S || pq !== 'sharp' || video.paused || video.seeking || sharpWarned) { pbq = null; return; }
  const q = video.getVideoPlaybackQuality ? video.getVideoPlaybackQuality() : {droppedVideoFrames: 0, totalVideoFrames: 0};
  const cur = {d: q.droppedVideoFrames, n: q.totalVideoFrames, t: video.currentTime, w: performance.now()};
  if (pbq && cur.w - pbq.w > 2000 && cur.t > pbq.t) {
    const speed = (cur.t - pbq.t) / ((cur.w - pbq.w) / 1000) / (video.playbackRate || 1);
    const dropped = cur.n > pbq.n ? (cur.d - pbq.d) / (cur.n - pbq.n) : 0;
    if (speed < 0.7 || dropped > 0.3) { sharpWarned = true; say('The sharp picture is not playing in real time on this computer right now. Set "preview" to "full resolution when paused": it plays from the standard picture and shows the full-resolution frame whenever you stop.', 12000); }
  }
  pbq = cur;
}, 3000);

// ---- output size: the shape of the picture (it belongs to the plan, and the preview shows it) and how large a
// render is (chosen each time; the last choice is remembered).  Sizes go by the short side: 540, 1080, 2160.
const SHAPES = [['16:9', 'Landscape 16:9'], ['9:16', 'Portrait 9:16'], ['1:1', 'Square'], ['4:3', 'Landscape 4:3'], ['3:4', 'Portrait 3:4'], ['4:5', 'Portrait 4:5']];
const LEVELS = [[2160, '4K'], [1080, '1080p'], [540, '540p']];
const shapeRatio = name => { const m = /^([\d.]+)\s*[:x/]\s*([\d.]+)$/.exec(name), a = m ? +m[1] / +m[2] : parseFloat(name); return a > 0 && isFinite(a) ? a : 16 / 9; };
const sizeOf = (ratio, level) => { const ev = x => Math.max(2, Math.round(x / 2) * 2); return ratio >= 1 ? [ev(level * ratio), level] : [level, ev(level / ratio)]; };
function buildSizes() {
  const box = $('size'), shapes = SHAPES.slice(); box.innerHTML = '';
  if (!shapes.some(q => Math.abs(shapeRatio(q[0]) - S.aspect) < 1e-3)) shapes.unshift([S.aspect_name, 'As in the plan (' + S.aspect_name + ')']);
  let level = 1080; try { level = parseInt(localStorage.getItem('look360.level'), 10) || level; } catch (e) { /* private window */ }
  for (const [name, title] of shapes) {
    const g = document.createElement('optgroup'), ratio = shapeRatio(name); g.label = title;
    for (const [lv, tag] of LEVELS) {
      const [w, h] = sizeOf(ratio, lv), o = document.createElement('option');
      o.value = w + 'x' + h; o.dataset.shape = name; o.dataset.level = lv; o.textContent = `${w} x ${h}` + ((name === '16:9' || name === '9:16') ? ` (${tag})` : '');
      if (Math.abs(ratio - S.aspect) < 1e-3 && lv === level) o.selected = true;
      g.append(o);
    }
    box.append(g);
  }
}
function setShape(name) {                // another shape of picture: the preview, the thumbnails, and the plan when it is saved
  S.aspect_name = name; S.aspect = shapeRatio(name);
  document.body.classList.toggle('tall', S.aspect < 1);
  if (gl) {
    if (tg) { for (const q of [tg.view, tg.low, tg.tone, ...tg.wide]) { gl.deleteFramebuffer(q.fb); gl.deleteTexture(q.tex); } tg = null; }
    if (thTarget) { gl.deleteFramebuffer(thTarget.fb); gl.deleteTexture(thTarget.tex); thTarget = null; }
    mkTargets();
  }
  thCache.clear(); flatShown = ''; fitCanvas(); refresh();
}
$('size').onchange = () => {
  const o = $('size').selectedOptions[0]; if (!o) return;
  try { localStorage.setItem('look360.level', o.dataset.level); } catch (e) { /* private window */ }
  if (Math.abs(shapeRatio(o.dataset.shape) - S.aspect) > 1e-3) { setShape(o.dataset.shape); setDirty(true); say('The picture is now ' + o.dataset.shape + ': the preview shows it, and it is saved with the plan.'); }
};
function initBits() {
  let kept = ''; try { kept = localStorage.getItem('look360.bits') || ''; } catch (e) { /* private window */ }
  $('bits10').checked = !S.dive && (S.bits === 10 || kept === '10'); $('bits10').disabled = S.dive;
}
let polling = null;
async function render(only) {
  const [w, h] = $('size').value.split('x').map(Number);
  try { await api('/api/render', {shots, only, w, h, join: only === null && $('join').checked, bits: $('bits10').checked ? 10 : 8}); pollJob(); }
  catch (e) { say('Render not started: ' + e.message, 6000); }
}
$('bits10').onchange = () => { try { localStorage.setItem('look360.bits', $('bits10').checked ? '10' : '8'); } catch (e) { /* private window */ } };
$('rshot').onclick = () => render(sel); $('rall').onclick = () => render(null);
$('rframe').onclick = async () => {      // the frame on screen as a picture
  const sh = shot(), t = shownT(), [w, h] = $('size').value.split('x').map(Number);
  if (!sh || t < sh.start - 0.02 || t > sh.end + 0.02) { say('The playhead is outside this shot: move it to the frame you want a picture of.'); return; }
  if (cutAt(sh, frameTime(t))) { say('This frame is cut out of the shot: move the playhead to a frame that is kept, or put the stretch back.'); return; }
  video.pause();
  try { await api('/api/frame', {shots, only: sel, t, w, h}); pollJob(); }
  catch (e) { say('Picture not started: ' + e.message, 6000); }
};
$('cancel').onclick = () => api('/api/cancel', {}).catch(() => {});
function showJob(j) {
  const running = j.state === 'running';
  $('cancel').style.display = running ? '' : 'none'; $('rshot').disabled = $('rall').disabled = running;
  if (j.state === 'idle') { $('jstat').textContent = 'Renders go to ' + S.out_dir; return; }
  const col = {running: 'var(--warn)', done: 'var(--ok)', failed: 'var(--bad)', cancelled: 'var(--dim)'}[j.state];
  $('jstat').innerHTML = ''; const s = document.createElement('span'); s.style.color = col;
  const clock = x => Math.floor(x / 60) + ':' + String(Math.round(x % 60)).padStart(2, '0');
  s.textContent = `${j.state}: ${j.what}, ${clock(j.seconds)}` + (j.error ? ' - ' + j.error : ''); $('jstat').append(s);
  // the bar: how far the whole render is, what it is doing, and roughly how long it still takes
  $('pbar').style.display = running ? 'block' : 'none';
  if (running) {
    const f = clamp(j.fraction || 0, 0, 1);
    $('pfill').style.width = (100 * f).toFixed(1) + '%';
    $('ptext').textContent = `${(100 * f).toFixed(0)}%  -  ${j.doing || 'starting'}` + (j.left !== null && j.left !== undefined ? `  -  about ${clock(j.left)} left` : '');
    document.title = `${(100 * f).toFixed(0)}% rendering - ` + S.plan_name;
  } else setDirty(dirty);
  $('logbox').style.display = ''; const log = $('log'); log.textContent = (j.log || []).join('\n') + (j.progress ? '\n' + j.progress : ''); log.scrollTop = log.scrollHeight;
  const outs = $('outs'); outs.innerHTML = '';
  (j.outputs || []).forEach(n => { const a = document.createElement('a'); a.href = '/out/' + encodeURIComponent(n); a.target = '_blank'; a.textContent = 'open ' + n; outs.append(a); });
}
function pollJob() {
  clearInterval(polling);
  const tick = async () => { try { const j = await api('/api/job'); showJob(j); if (j.state !== 'running') clearInterval(polling); } catch (e) { /* server gone */ } };
  tick(); polling = setInterval(tick, 1000);
}
async function start() {
  initGL();
  S = await api('/api/state');
  const left = S.library && S.draft && Array.isArray(S.draft.shots) ? S.draft : null;       // how this clip was left
  if (left && left.aspect) { S.aspect_name = left.aspect; S.aspect = shapeRatio(left.aspect); }
  shots = withCuts(left ? left.shots : S.shots); $('title').textContent = 'Plan: ' + S.plan_name; setDirty(left ? !!left.dirty : false);
  objects = left && Array.isArray(left.objects) ? left.objects : (S.objects || []).map(o => ({name: o.name, note: o.note || '', points: o.points}));
  if (left) sel = clamp(left.sel | 0, 0, Math.max(0, shots.length - 1));
  $('lib').style.display = S.library ? '' : 'none';
  if (gl) mkTargets();
  document.body.classList.toggle('tall', S.aspect < 1); buildSizes();
  buildGradeUI();
  let tab = 'timeline'; try { tab = localStorage.getItem('look360.tab') || tab; } catch (e) { /* private window */ }
  showTab(tab);
  try { if (localStorage.getItem('look360.stick') === '0') setLook(true); } catch (e) { /* private window */ }
  const buf = await (await fetch('/api/rotations')).arrayBuffer(); rot = new Float32Array(buf);
  if (!S.has_gyro) say('This clip has no gyro track: the preview is in camera coordinates.', 6000);
  let want = null; try { want = localStorage.getItem('look360.pq'); } catch (e) { /* private window */ }
  sharpNote(S.sharp); if (gl) maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  pq = ['std', 'pause', 'sharp'].includes(want) ? want : 'pause';
  if (pq === 'sharp' && !S.sharp.available) pq = 'pause';
  if (pq === 'pause' && !S.still.available) pq = 'std';
  $('pq').value = pq; pqPref = ['std', 'pause', 'sharp'].includes(want) ? want : pq;
  if (S.sharp.state === 'running') pollSharp(); else if (S.still.available && S.sharp.seam !== 'ready') pollSeam();
  video.src = pq === 'sharp' ? SRC_SHARP : SRC_STD;
  video.addEventListener('loadedmetadata', () => { const sh = shot(); seek(left && isFinite(left.t) ? left.t : sh ? sh.start : 0); }, {once: true});
  fitCanvas(); refresh(); pollJob(); draw();
}
start().catch(e => say('Could not start the editor: ' + e.message, 60000));
</script>
</body></html>
"""
