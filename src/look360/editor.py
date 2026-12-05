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
import http.server
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

from .calib import (load_seam_flow, parse_insv_calibration, save_seam_flow, seam_flow_slice, seam_row,
                    solve_clip_seam_flow, steady_seam_flow)
from .fog import FOG_STRENGTH, estimate_fog_tables
from .gyro import build_flowstate_rotations, video_frame_index
from .mctf import (GRADE_KEYS, GRADE_LIMITS, LOOK_TITLES, LOOKS, Finish, grade_value, grade_values, look_name,
                   look_values)
from .media import inspect, paired_proxy
from .shots import (SPEED_MAX, SPEED_MIN, TRANSITIONS, Shot, _nearest_frame, _to_world_keyframes, join_clips, load_plan,
                    speed_value, sphere_size, sphere_still, transition_name)
from .stitch import _color_range, stitch_one
from .util import VAAPI_DEV, LookError, has_vaapi, resolve_aspect_size, run

SHARP_SIZE = (3840, 1920)         # sharp playback: the largest sphere a browser plays (H.264 stops at 4096 px)
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.json$")
_SHOT_LINE = re.compile(r"^\[(\d+)/(\d+)\]\s")     # "[2/5] name ..." of look360 render
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)%")
_DONE_SECONDS = re.compile(r"\((\d+(?:\.\d+)?)s\)\s*$")
_CLIP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.mp4$")
# plan keys the editor owns in a shot; everything else (fade, defog, ...) is carried over, and so are
# "look" / "grade" unless the look of that shot was changed in the editor
_SHOT_KEYS = ("name", "start", "end", "yaw", "pitch", "fov", "keyframes", "ease", "transitions", "curve", "coord_frame",
              "speed", "speeds")


def shot_fx(plan: dict, raw: dict | None) -> dict:
    """The corrections and finish in force for a shot (plan-level keys, then the shot's own), in
    the form the page edits: fog removal strength (0 = off), rolling-shutter readout (-1 = the
    camera file's own, 0 = off), seam steadiness (seconds, or "static"), clean-up radius and
    strength, fades in seconds."""
    f = Finish.from_plan(plan, raw)
    return {"defog": round(f.defog, 4), "rolling_shutter": f.rolling_shutter,
            "seam_steady": "static" if math.isinf(f.seam_steady) else f.seam_steady,
            "denoise": int(f.denoise), "denoise_strength": f.strength, "fade_in": f.fade_in, "fade_out": f.fade_out}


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
    dn = int(round(num("denoise", 0, 4)))
    if dn != had["denoise"]:
        raw["denoise"] = dn
    st = num("denoise_strength", 0.1, 4.0)
    if abs(st - had["denoise_strength"]) > 1e-6:
        raw["denoise_strength"] = round(st, 3)
    fi, fo = num("fade_in", 0.0, 30.0), num("fade_out", 0.0, 30.0)
    if abs(fi - had["fade_in"]) > 1e-6 or abs(fo - had["fade_out"]) > 1e-6:
        raw["fade"] = [round(fi, 2), round(fo, 2)]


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
        "insv": str(insv), "coord_frame": "world", "ease": "spline", "curve": 1.0,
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
        self.sharp_job: dict | None = None
        self.still_lock = threading.Lock()
        self.fog_lock = threading.Lock()
        self.still_dir = tempfile.TemporaryDirectory(prefix="look360_stills_")
        self.stills: list[tuple[tuple, Path]] = []
        self._steady: dict[tuple, object] = {}
        # kernel files keep their place: the GPU driver caches compiled kernels by text, path included
        self.kernel_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "look360" / "kernels"
        self.calib = None if plan.get("dive_case") else parse_insv_calibration(insv)
        self.can_still = self.calib is not None
        self._backed_up = False
        info = inspect(insv)
        self.info = info
        self.fps = float(info.fps or 30.0)
        self.pts, _ = video_frame_index(insv)
        self.duration = float(info.duration or (self.pts[-1] if self.pts else 0.0))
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
            "out_w": w, "out_h": h, "out_dir": str(self.out_dir), "has_gyro": self.has_gyro,
            "shots": self.client_shots(),
            "objects": clean_objects(self.plan.get("objects")),
            "looks": {name: {"title": LOOK_TITLES.get(name, name), "values": look_values(name)} for name in LOOKS},
            "transitions": list(TRANSITIONS),
            "speed_limits": [SPEED_MIN, SPEED_MAX],
            "sharp": self.sharp_status(),
            "still": {"available": self.can_still, "w": self.full_size[0], "h": self.full_size[1],
                      "seam": self.seam_state["state"]},
            "fog_strength": FOG_STRENGTH, "fx_default": shot_fx(self.plan, None),
            "grade_limits": GRADE_LIMITS,
        }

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

    def save(self, shots: list[dict], name: str | None = None, objects=None) -> Path:
        plan = self.merged_plan(shots)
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
    def start_render(self, shots: list[dict], only: int | None, w: int, h: int, join: bool) -> None:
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
               "--w", str(w), "--h", str(h)]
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
                       shot_t0=time.time(), shot_prep=None)
            return False
        if "%" in line and "[" in line:
            name = line.split("[", 1)[0].strip(" .\u2026")
            pct = _PERCENT.search(line)
            if name.startswith("verifying") and job.get("phase") != "verify":
                job.update(phase="verify", checked=0)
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
            step = (job.get("phase"), job.get("shot"), job.get("checked"))
            last = job.get("last_step")
            if last and last[0] == step and done >= last[2]:
                job["timed_s"] = job.get("timed_s", 0.0) + (now - last[1])
                job["timed_part"] = job.get("timed_part", 0.0) + (done - last[2])
            job["last_step"] = (step, now, done)
            return True
        if line.lstrip().startswith("[stage]"):
            job["stage"] = line.split("]", 1)[1].strip(" .")
        elif line.lstrip().startswith("[done]"):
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
        if stage.startswith("stitching"):
            what = f"rendering: {100 * pct:.0f}%"
        else:
            what, pct = (re.sub(r"\s*\([^)]*\)\s*$", "", stage) or "starting"), 0.0
        return 0.75 * (i - 1 + pct) / n, f"shot {i} of {n} - {what}"

    @staticmethod
    def _pump(job: dict, cmd: list[str]) -> int | None:
        """Run ``cmd``, keeping its last lines and its progress line in ``job``; returns the exit code."""
        env = dict(os.environ, PYTHONUNBUFFERED="1")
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
                if fx["defog"] > 0.0:
                    self._fog(fx["defog"], float(span[0]), float(span[1]))
                shots.append((fx, start, end, (float(span[0]), float(span[1])) if fx["defog"] > 0.0 else (start, end)))
            except Exception:                                           # noqa: BLE001  (a frame will try again)
                pass
        if self.seam_flow is None:
            try:
                self.seam_state.update(state="running", started=time.time())
                flow = solve_clip_seam_flow(self.info, self.calib, swap=False, color_match=True)
                save_seam_flow(flow, self.seam_path, self.insv)
                self.seam_flow = flow
                self.seam_state["state"] = "ready"
            except Exception as exc:                                    # noqa: BLE001
                self.seam_state.update(state="failed", error=str(exc))
        # one frame per shot now, so that the kernels (the stitch, each shot's fog map) are compiled
        # and cached by the time somebody pauses
        for fx, start, end, span in shots or [({"defog": 0.0, "seam_steady": 0.0}, 0.0, 0.0, None)]:
            try:
                self.still(0.5 * (start + end), None, defog=fx["defog"], span=span, seam=fx["seam_steady"])
            except Exception:                                           # noqa: BLE001
                pass

    def _fog(self, strength: float, t0: float, t1: float):
        """Lens-fog tables of a time span (measured once per span and strength), or None if clean."""
        with self.fog_lock:
            tables = estimate_fog_tables(self.insv, 2, t0, t1, duration=self.duration, strength=strength)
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
              span: tuple[float, float] | None = None, seam=0.0) -> Path:
        """The sphere at the frame nearest ``t`` as a JPEG at the camera's full resolution, stitched
        from the camera file for that one frame (:func:`look360.shots.sphere_still` with the seam
        parameters fed in as data: about two seconds once the kernels are compiled).  ``defog`` and
        ``seam`` are the shot's corrections (fog removal strength, seam steadiness) over the shot's
        ``span``, so the frame shows them as a render would.  The JPEG holds the camera's BT.709
        YCbCr; the page undoes the BT.601 matrix a JPEG is read with."""
        if not self.can_still:
            raise LookError("full-resolution frames are not available for this clip")
        f = min(len(self.pts) - 1, max(0, _nearest_frame(self.pts, t)))
        w = self.full_size[0] if not width else max(1024, min(self.full_size[0], int(width) // 2 * 2))
        defog = max(0.0, min(4.0, float(defog or 0.0)))
        if span is None or not (span[0] <= self.pts[f] + 0.5 and self.pts[f] - 0.5 <= span[1]):
            span, defog, seam = None, 0.0, 0.0                          # outside the shot: as shot
        key = (f, w, round(defog, 3), span, str(seam), self.seam_flow is not None)
        with self.still_lock:
            for k, path in self.stills:
                if k == key and path.is_file():
                    return path
            out = Path(self.still_dir.name) / f"{f}_{w}_{len(self.stills)}_{int(time.time() * 1000) % 100000}.jpg"
            fog = self._fog(defog, span[0], span[1]) if defog > 0.0 and span else None
            try:
                sphere_still(self.insv, self.pts[f], out, width=w, matrix="bt709", gpu_jpeg=True,
                             seam_row=self._seam_row(f, span, seam), fog=fog, kernel_dir=self.kernel_dir)
            except LookError:
                if not self.full.is_file():
                    raise
                self._cut_full(f, w, out)                               # an older prepared sphere, as a fallback
            self.stills.append((key, out))
            while len(self.stills) > 12:
                _, old = self.stills.pop(0)
                old.unlink(missing_ok=True)
            return out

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
    def start_sharp(self) -> None:
        """Make the 3840x1920 H.264 copy of the sphere a browser can play (once per clip, in the
        background): stitched from the camera file, about as long as a 4K render of the whole clip."""
        with self.lock:
            if self.sharp.is_file() or (self.sharp_job and self.sharp_job.get("state") == "running"):
                return
            job = {"state": "running", "log": [], "progress": "", "started": time.time(), "proc": None, "error": "",
                   "stage": ""}
            self.sharp_job = job
        threading.Thread(target=self._run_sharp, args=(job,), daemon=True).start()

    def _run_sharp(self, job: dict) -> None:
        part = self.sharp.parent / ".part"
        part.mkdir(parents=True, exist_ok=True)
        if self.full.is_file():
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
        if code != 0 or not done.is_file():
            job.update(state="failed", error=job.get("error") or f"making the sharp playback copy failed (exit code {code})")
            return
        done.replace(self.sharp)
        job.update(state="done", progress="", stage="")

    def sharp_status(self) -> dict:
        with self.lock:
            job = self.sharp_job
        out = {"available": self.sharp.is_file(), "state": "idle", "stage": "", "progress": "", "error": "",
               "seconds": 0, "size": list(SHARP_SIZE), "minutes": max(1, round(len(self.pts) / 10.0 / 60.0)),
               "seam": self.seam_state["state"]}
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
            self.wfile.write(body)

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
        if path == "/api/rotations":
            return self._send(200, ed.rot_bytes, "application/octet-stream")
        if path == "/api/job":
            return self._json(ed.job_status())
        if path == "/api/sharp":
            return self._json(ed.sharp_status())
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
                                span=span, seam=seam if seam == "static" else float(seam or 0))
                return self._file(path, "image/jpeg")
            except (LookError, ValueError, OSError) as exc:
                return self._json({"error": str(exc)}, 500)
        if path == "/proxy.mp4":
            return self._file(ed.proxy, "video/mp4")
        if path == "/proxy_sharp.mp4":
            return self._file(ed.sharp, "video/mp4")
        if path.startswith("/out/"):
            name = path[5:]
            if _CLIP_NAME.match(name) and (ed.out_dir / name).is_file():
                return self._file(ed.out_dir / name, "video/mp4")
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._ok_host() or self.headers.get("X-Look360") != "1":
            return self._json({"error": "forbidden"}, 403)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if n < 8_000_000 else {}
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "bad request"}, 400)
        ed = self.ed
        try:
            if self.path == "/api/save":
                path = ed.save(body.get("shots", []), body.get("name") or None, body.get("objects"))
                return self._json({"saved": str(path), "plan_name": path.name, "shots": ed.client_shots()})
            if self.path == "/api/render":
                ed.start_render(body.get("shots", []), body.get("only"), int(body.get("w", 3840)),
                                int(body.get("h", 2160)), bool(body.get("join")))
                return self._json({"started": True})
            if self.path == "/api/cancel":
                ed.cancel()
                return self._json({"cancelled": True})
            if self.path == "/api/sharp":
                ed.start_sharp()
                return self._json(ed.sharp_status())
        except (LookError, ValueError, KeyError, TypeError) as exc:
            return self._json({"error": str(exc)}, 400)
        self._json({"error": "not found"}, 404)


def serve_editor(target: Path, *, port: int = 8124, out_dir: Path | None = None, proxy: Path | None = None,
                 open_browser: bool = True, sharp: bool = False) -> None:
    """Open the editor on a plan (``.json``) or start a new plan for a clip (``.insv``); ``sharp``
    also starts stitching the copy of the sphere sharp playback needs."""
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
    proxy = Path(proxy) if proxy else editor_proxy(plan, insv)
    out_dir = Path(out_dir) if out_dir else Path.cwd() / "clips" / plan_path.stem / "editor"
    print(f"preparing the editor for {plan_path.name} (gyro, frame index) ...")
    ed = Editor(plan_path, plan, insv, proxy, out_dir)
    ed.prepare_stills()
    if sharp:
        ed.start_sharp()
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
            ed.cancel()                  # a render that is still running does not outlive the editor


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
#hud{position:absolute;left:10px;top:8px;background:rgba(0,0,0,.55);padding:5px 9px;border-radius:6px;font:12px ui-monospace,monospace;pointer-events:none;white-space:pre}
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
.kth{width:92px;height:52px;object-fit:cover;background:#101216;border-radius:3px;cursor:pointer;display:block}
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
#tabs button{padding:5px 1px;font-size:11.5px;white-space:nowrap;overflow:hidden}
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
   <div id="hud"></div><div id="mode">looking around: nothing is edited</div><div id="msg"></div>
  </div>
  <div id="bar">
   <button id="play" title="Space">Play</button>
   <button id="back" title="Left arrow">&#9664; frame</button><button id="fwd" title="Right arrow">frame &#9654;</button>
   <button id="pk" title="[">&#9664; key</button><button id="nk" title="]">key &#9654;</button>
   <select id="rate" title="playback speed"><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option></select>
   <label><input type="checkbox" id="loop" checked> stay in shot</label>
   <label><input type="checkbox" id="grid"> thirds</label>
   <label title="Dragging the picture while the video plays records the view as you steer. Checked: when you let go, the rest of the shot is shifted by the same amount, so the camera stays where you left it. Unchecked: the camera returns to the next keyframe of the old path."><input type="checkbox" id="carry" checked> steering carries on</label>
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
  <div class="row"><button id="save" class="pri" title="Ctrl+S">Save plan</button><button id="saveas">Save as...</button><span id="dirty" class="dim"></span></div>
  <div id="tabs"><button data-tab="timeline">Timeline</button><button data-tab="flat">Flattening</button><button data-tab="objects">Objects</button><button data-tab="color">Color &amp; effects</button><button data-tab="fix">Corrections</button><button data-tab="help">Help</button></div>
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
  <div class="row"><label title="How the camera gets from one keyframe to the next. Set it here for the whole shot, or per keyframe in the list below.">move</label><select id="sease"><option value="spline">smooth through every keyframe</option><option value="smoothstep">ease out and in (rest at every keyframe)</option><option value="linear">linear (constant speed)</option><option value="ease-in">ease in (start slowly)</option><option value="ease-out">ease out (arrive slowly)</option><option value="hold">hold, then cut</option><option value="" disabled>mixed: set per keyframe below</option></select></div>
  <div class="row"><label title="How fast the shot plays: 1 = as shot, 4 = four times faster, 0.5 = half speed. Set it here for the whole shot, or per keyframe in the list below (from that keyframe to the next).">speed</label><input type="number" id="sspeed" min="0.5" max="20" step="0.1" placeholder="mixed" style="width:70px"><span class="dim">x</span><span id="splays" class="dim"></span></div>
  <div class="row"><label>zoom</label><button id="zshot" class="on">shot</button><button id="zclip">whole clip</button></div>
  <h3>Keyframes <span class="dim" style="text-transform:none;letter-spacing:0">(time s, yaw, pitch, field of view; then the way to the next)</span></h3>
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
  <div class="row"><button id="osuggest" class="pri" title="Looks at the frame on screen for places that stand out from their surroundings">Suggest objects in this frame</button><button id="opick" title="Then click the thing in the picture">Mark one myself</button></div>
  <div id="olist"></div>
  <div class="row"><button id="ostop" style="display:none">Stop following</button><label title="While following, glide the object to the middle of the frame. Unchecked: it stays where it is in the frame now."><input type="checkbox" id="ocentre" checked> bring it to the middle</label><button id="oclear" title="Remove the suggestions that were not renamed or followed">Clear suggestions</button><button id="oforget" style="display:none" title="Suggestions removed with x are left out of later suggestions at the same place of the camera's own picture"></button></div>
  <div id="ostat" class="dim" style="margin:6px 0"></div>
  <div class="dim" style="margin-top:8px"><b>go</b> moves the playhead to where an object was marked, <b>aim</b> points the camera at it at the playhead (one keyframe), <b>follow</b> plays the video and keeps the camera on it, writing keyframes until you stop, the object is lost or the shot ends. Suggestions are compact places that differ in colour or brightness from everything around them; the editor does not know what they are, and on a body-worn camera some of them are the carrier's hands, straps or clothes. Remove those with <b>x</b>: that part of the camera's own picture is then left out of later suggestions. Rename the ones worth keeping. Objects are saved with the plan.</div>
  </div>
  <div class="tab" id="tab-color">
  <h3>Look <span id="lookstate" class="dim" style="text-transform:none;letter-spacing:0"></span></h3>
  <div class="row" id="lookbtns"></div>
  <div id="gr1"></div>
  <details><summary>More: black point, white point, gamma</summary><div id="gr2"></div></details>
  <div class="row"><button id="lookall">Use for all shots</button><button id="before" title="B">Hold: without the look</button></div>
  </div>
  <div class="tab" id="tab-fix">
  <h3>Corrections and finish <span class="dim" style="text-transform:none;letter-spacing:0">(fog removal and the seam also show in a paused frame; the rest in a render)</span></h3>
  <div class="row"><label class="ck" title="Takes the grey veil of a fogged or smeared lens off: it is measured per lens over the shot and removed before stitching. Adds about half a minute per shot."><input type="checkbox" id="fxfog"> Fog removal</label>
   <span class="dim">strength</span><input type="number" id="fxfogs" step="0.1" min="0.2" max="4" style="width:56px" title="1.8 is the default; 1 takes off exactly the measured veil"></div>
  <div class="row"><label class="ck" title="Stabilises every sensor row with the camera rotation of its own exposure moment: removes the wobble that shake leaves in the picture."><input type="checkbox" id="fxrs"> Rolling-shutter correction</label></div>
  <div class="row"><label style="min-width:60px" title="How the stitch line between the two lenses behaves. It normally follows the scene several times a second (right when people walk through it); held steady it stops squeezing the scenery next to something close that stays on the seam.">Seam</label>
   <select id="fxseam"><option value="0">follows the scene</option><option value="1">steady over 1 s</option><option value="3">steady over 3 s</option><option value="static">frozen for the shot</option></select></div>
  <div class="row"><label style="min-width:60px" title="Removes the camera encoder's ripple and block patterns. It trades fine texture for smoothness and renders about five times slower: meant for narrow (zoomed-in) shots.">Clean-up</label>
   <select id="fxdn"><option value="0">off</option><option value="1">light</option><option value="2">normal</option><option value="3">strong</option></select>
   <span class="dim">strength</span><input type="number" id="fxdns" step="0.1" min="0.1" max="4" style="width:56px"></div>
  <div class="row"><label style="min-width:60px">Fade</label><span class="dim">in</span><input type="number" id="fxfi" step="0.1" min="0" max="30" style="width:56px">
   <span class="dim">out</span><input type="number" id="fxfo" step="0.1" min="0" max="30" style="width:56px"><span class="dim">s</span></div>
  <div class="row"><button id="fxall">Use for all shots</button></div>
  </div>
  <div class="tab" id="tab-help">
  <h3>Help</h3>
  <div class="dim">Paused: drag the picture to aim the camera at the playhead (a keyframe is added there); wheel changes the field of view.
   Playing: drag (or use the wheel) to steer - the video keeps running and the view is recorded as keyframes until you let go.
   <kbd>L</kbd> looks around without editing. Drag a diamond on the timeline to retime a keyframe.
   <kbd>Space</kbd> play, <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> frame (with Shift: 1 s), <kbd>[</kbd>/<kbd>]</kbd> keyframes, <kbd>K</kbd> add, <kbd>Del</kbd> remove.
   Look: pick a filter, then move any control by hand (double-click its name to put it back); hold <kbd>B</kbd> to see the picture without the look.
   Flattening: pick Flat, Wide, Small world or Tunnel at the playhead; different choices on different keyframes blend into each other. Small world shows the ground as a planet with the filmed sky around it and aims itself where the most sky surrounds the planet.
   Speed: every keyframe has the speed of the stretch up to the next one (0.5x to 20x; the shot's own field sets all of them). The preview plays each stretch at its speed (a browser plays 16x at most); a render skips or repeats frames and plays the sound at the same speed.
   The preview shows framing, motion and the look; a paused frame is shown at the camera's full resolution, with the shot's fog removal and seam setting.
   Sharpening, rolling-shutter correction, clean-up and fades only appear in a render.
   Render, at the bottom of this panel, is always there: this shot or all shots, at 540p, 1080p or 4K, with a bar that shows how far it is.</div>
  </div>
  </div>
  <div id="rbot">
  <div class="row"><b style="font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim);min-width:52px">Render</b><select id="size" title="size of the rendered picture"><option value="3840x2160">4K (3840x2160)</option><option value="1920x1080" selected>1080p</option><option value="960x540">540p (same speed, small file)</option></select>
   <label title="After rendering all shots, join them into one film (the picture is copied, not encoded again)"><input type="checkbox" id="join" checked> one film</label></div>
  <div class="row"><button id="rshot" class="pri">Render this shot</button><button id="rall">Render all shots</button><button id="cancel" style="display:none">Cancel</button></div>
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
let syncExact = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
const stillShown = () => pq !== 'std' && video.paused && !video.seeking && stillT >= 0 && Math.abs(video.currentTime - stillT) < 1e-4;
const shownT = () => (syncExact && frameT >= 0 && !stillShown() ? frameT : now());     // the time of the picture on screen
function onVideoFrame(_ms, meta) {
  video.requestVideoFrameCallback(onVideoFrame);
  if (!syncExact) return;
  frameT = meta.mediaTime;
  if (!gl || !tex || stillShown()) return;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
  try { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video); haveFrame = true; } catch (e) { frameT = -1; }
}
function say(text, ms) { const m = $('msg'); m.textContent = text; m.style.display = 'block'; clearTimeout(say.t); say.t = setTimeout(() => m.style.display = 'none', ms || 2600); }
function snapshot() { return JSON.stringify(shots); }
function pushUndo() { undoStack.push(snapshot()); if (undoStack.length > 200) undoStack.shift(); redoStack = []; setDirty(true); }
function setDirty(d) { dirty = d; $('dirty').textContent = d ? 'unsaved changes' : ''; document.title = (d ? '* ' : '') + S.plan_name + ' - look360 editor'; }
function restore(s) { shots = JSON.parse(s); sel = clamp(sel, 0, shots.length - 1); selK = -1; refresh(); }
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
function playLength(sh) {                // seconds the shot takes as it plays
  const ks = sh.keyframes, n = ks.length; if (n < 2) return (sh.end - sh.start) / ((ks[0] && ks[0][6]) || 1);
  let sum = 0;
  for (let i = 0; i < n - 1; i++) { const a = i ? clamp(ks[i][0], sh.start, sh.end) : sh.start, b = i < n - 2 ? clamp(ks[i + 1][0], sh.start, sh.end) : sh.end; sum += Math.max(0, b - a) / (ks[i][6] || 1); }
  return sum;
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
function seek(t) { video.currentTime = clamp(t, 0, Math.max(0, S.duration - 0.05)); }

// ---------------------------------------------------------------- WebGL preview
const cv = $('gl'), gl = cv.getContext('webgl', {antialias: false, preserveDrawingBuffer: true});
const VS = 'attribute vec2 p;varying vec2 vUv;void main(){vUv=p;gl_Position=vec4(p,0.,1.);}';
// the planned view, then the look as in the finishing kernel (look360.mctf: finish / tone_map)
const FS = `precision highp float;varying vec2 vUv;uniform sampler2D T;uniform sampler2D LOW;uniform sampler2D TON;
uniform mat3 M;uniform mat3 CF;uniform vec2 HW;uniform float D;uniform float G;uniform float MODE;uniform vec2 LSZ;
uniform vec4 GA;uniform vec4 GB;uniform vec4 GC;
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
  [prog, uni] = mkProg(FS, ['T', 'LOW', 'TON', 'M', 'CF', 'HW', 'D', 'G', 'MODE', 'LSZ', 'GA', 'GB', 'GC']);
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
  const exact = syncExact && frameT >= 0, t = exact && !video.paused && !video.seeking ? frameT : now();
  applyRate(t);
  trackTick(t);
  recTick(t);
  const sh = shot(), v = viewAt(t), d = v[3];
  drawOverlay(t, v);
  flatSync(v);
  wantStill();
  const stillOn = stillShown();
  if (video.readyState >= 2 && !stillOn && ((!video.paused && !exact) || video.seeking || needUpload > 0 || !haveFrame)) {
    // a paused picture is uploaded once, not sixty times a second (it matters with the sharp preview);
    // a running one is uploaded frame by frame in onVideoFrame()
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
    try { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video); haveFrame = true; if (needUpload > 0) needUpload--; } catch (e) { /* frame not ready */ }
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
    gl.uniform4f(uni.GC, g.shadows, g.highlights, toneOn && lowOn ? 1 : 0, 1);
  } else gl.uniform4f(uni.GC, 0, 0, 0, 0);
  gl.uniform1f(uni.MODE, 0); gl.uniform1f(uni.G, $('grid').checked ? 1 : 0);
  pass(null, cv.width, cv.height);
  const inShot = sh && t >= sh.start - 1e-3 && t <= sh.end + 1e-3;
  $('hud').textContent = `t ${t.toFixed(2)} s   frame ${f}` + (sh ? `   shot ${inShot ? (t - sh.start).toFixed(2) + ' s in' : 'outside'}` : '') +
    `\nyaw ${v[0].toFixed(1)}   pitch ${v[1].toFixed(1)}   fov ${v[2].toFixed(1)}` + (d > 0.005 && d < 0.995 ? `   projection ${d.toFixed(2)}` : '') + (sh ? `   look ${showBefore ? 'off (held)' : lookLabel(sh)}` : '') + (video.paused && fullOK() ? (stillOn && stillLvl >= 2 && stillSig === stillWanted(t) ? '   full-resolution frame' + (stillFx(t).fog ? ', fog removed' : '') : '   (full-resolution frame coming)') : '') +
    (haveFrame ? '' : '\nloading the preview video ...');
  if ($('loop').checked && sh && !video.paused && t > sh.end) { video.pause(); seek(sh.end); }
  drawTimeline(t);
  $('play').textContent = video.paused ? 'Play' : 'Pause';
}

// ---------------------------------------------------------------- aiming with the mouse
let drag = null;
function degPerPx(fov, d) { return 2 * halfWidth(fov, d) / cv.clientWidth / D2R; }
cv.addEventListener('pointerdown', e => {
  if (!S || !shot()) return;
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
  if (!sh || rec.sel !== sel || video.paused || video.seeking || t < last[0] - 0.05 || t >= sh.end) { finishRec(); return; }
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
  });
  const sh = shot();
  if (sh) for (let i = 0; i < sh.keyframes.length - 1; i++) {
    const v = sh.keyframes[i][6] || 1; if (Math.abs(v - 1) < 1e-6) continue;
    const x0 = tlX(i ? sh.keyframes[i][0] : sh.start, w), x1 = tlX(i < sh.keyframes.length - 2 ? sh.keyframes[i + 1][0] : sh.end, w);
    g.fillStyle = v > 1 ? 'rgba(255,159,67,.30)' : 'rgba(90,170,255,.30)'; g.fillRect(x0, 30 * dpr, x1 - x0, 16 * dpr);
    const label = +v.toFixed(1) + 'x'; if (x1 - x0 > g.measureText(label).width + 16 * dpr) { g.fillStyle = v > 1 ? '#ffb86b' : '#8cc4ff'; g.fillText(label, (x0 + x1) / 2 - g.measureText(label).width / 2, 55 * dpr); }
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
$('tl').addEventListener('pointerdown', e => {
  if (!S) return; const p = tlPos(e), sh = shot(); $('tl').setPointerCapture(e.pointerId);
  if (sh && p.y > 28 * p.dpr && p.y < 50 * p.dpr) {
    const i = sh.keyframes.findIndex(k => Math.abs(tlX(k[0], p.w) - p.x) < 8 * p.dpr);
    if (i >= 0) { selK = i; tlDrag = {k: i, before: snapshot(), moved: false}; seek(sh.keyframes[i][0]); buildKeyTable(); return; }
  }
  const t = tlT(p.x, p.w);
  if (p.y < 26 * p.dpr) { const i = shots.findIndex(s => t >= s.start && t <= s.end); if (i >= 0 && i !== sel) { sel = i; selK = -1; refresh(); } }
  tlDrag = {k: -1}; video.pause(); seek(t);
});
$('tl').addEventListener('pointermove', e => {
  if (!tlDrag) return; const p = tlPos(e), t = tlT(p.x, p.w);
  if (tlDrag.k < 0) { seek(t); return; }
  const sh = shot(), ks = sh.keyframes, i = tlDrag.k, gap = 1 / S.fps;
  const lo = i > 0 ? ks[i - 1][0] + gap : 0, hi = i < ks.length - 1 ? ks[i + 1][0] - gap : S.duration;
  if (!tlDrag.moved) { undoStack.push(tlDrag.before); redoStack = []; setDirty(true); tlDrag.moved = true; }
  ks[i][0] = +clamp(t, lo, hi).toFixed(3); seek(ks[i][0]); updateKeyRow(i);
});
const tlEnd = () => { if (tlDrag && tlDrag.k >= 0) buildKeyTable(); tlDrag = null; };
$('tl').addEventListener('pointerup', tlEnd); $('tl').addEventListener('pointercancel', tlEnd);

// ---------------------------------------------------------------- side panel
function buildShots() {
  const box = $('shots'); box.innerHTML = '';
  shots.forEach((sh, i) => {
    const d = document.createElement('div'); d.className = 'shot' + (i === sel ? ' sel' : '');
    const a = document.createElement('span'); a.textContent = sh.name;
    const b = document.createElement('small'); b.textContent = `${sh.start.toFixed(1)}-${sh.end.toFixed(1)} s, ${sh.keyframes.length} keys` + (retimed(sh) ? `, plays ${playLength(sh).toFixed(1)} s` : '');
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
  $('splays').textContent = retimed(sh) ? `plays ${playLength(sh).toFixed(1)} s (shot: ${(sh.end - sh.start).toFixed(1)} s)` : '';
}
function updateKeyRow(i) {
  const row = $('kt').children[i], k = shot().keyframes[i]; if (!row || !k) return;
  const ins = row.querySelectorAll('input'); [k[0].toFixed(2), k[1].toFixed(1), k[2].toFixed(1), k[3].toFixed(1)].forEach((v, j) => { if (document.activeElement !== ins[j]) ins[j].value = v; });
}
const MOVES = {spline: 'then: smooth through', smoothstep: 'then: ease out and in', linear: 'then: linear', 'ease-in': 'then: ease in (start slowly)', 'ease-out': 'then: ease out (arrive slowly)', hold: 'then: hold, and cut'};
function buildKeyTable() {
  const box = $('kt'), sh = shot(); box.innerHTML = '';
  if (!sh) return;
  sh.keyframes.forEach((k, i) => {
    const row = document.createElement('div'); row.className = 'kf' + (i === selK ? ' sel' : '');
    const go = () => { selK = i; video.pause(); seek(k[0]); buildKeyTable(); };
    const im = document.createElement('img'); im.className = 'kth'; im.alt = ''; im.title = 'move the playhead to this keyframe'; im.onclick = go;
    const main = document.createElement('div'), l1 = document.createElement('div'), l2 = document.createElement('div'); l1.className = l2.className = 'kl';
    [[0, 0.01, 2, 'time (s)'], [1, 0.5, 1, 'yaw'], [2, 0.5, 1, 'pitch'], [3, 1, 1, 'field of view']].forEach(([c, step, dp, tip]) => {
      const inp = document.createElement('input'); inp.type = 'number'; inp.step = step; inp.value = k[c].toFixed(dp); inp.title = tip;
      inp.onfocus = () => { selK = i; [...box.children].forEach((x, j) => x.className = 'kf' + (j === i ? ' sel' : '')); };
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
    const mv = document.createElement('select'); mv.title = 'how the camera gets from this keyframe to the next one';
    if (i < sh.keyframes.length - 1) {
      Object.keys(MOVES).forEach(m => { const o = document.createElement('option'); o.value = m; o.textContent = MOVES[m]; mv.append(o); });
      mv.value = k[5] in MOVES ? k[5] : 'smoothstep';
      mv.onchange = () => { pushUndo(); k[5] = mv.value; refresh(); };
    } else { const o = document.createElement('option'); o.textContent = 'last keyframe'; mv.append(o); mv.disabled = true; }
    const sp = document.createElement('input'); sp.type = 'number'; sp.min = SP_MIN; sp.max = SP_MAX; sp.step = 0.1; sp.className = 'ksp';
    sp.title = 'how fast the stretch from this keyframe to the next plays: 1 = as shot, up to 20 = time lapse, down to 0.5 = half speed';
    if (i < sh.keyframes.length - 1) { sp.value = +(k[6] || 1).toFixed(1); sp.onchange = () => { pushUndo(); k[6] = spVal(sp.value); refresh(); }; } else { sp.value = ''; sp.disabled = true; }
    const spx = document.createElement('span'); spx.className = 'dim'; spx.textContent = 'x';
    const gb = document.createElement('button'); gb.textContent = 'go'; gb.title = 'move the playhead here'; gb.onclick = go;
    const del = document.createElement('button'); del.textContent = 'x'; del.title = 'delete this keyframe'; del.onclick = () => removeKey(i);
    l2.append(mv, sp, spx, gb, del); main.append(l1, l2); row.append(im, main); box.append(row);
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
  thQueue = [];
  sh.keyframes.forEach((k, i) => {
    const im = $('kt').children[i] && $('kt').children[i].querySelector('img'); if (!im) return;
    const sig = thSig(sh, k); im.dataset.sig = sig;
    if (thCache.has(sig)) im.src = thCache.get(sig); else thQueue.push({sig, k: k.slice()});
  });
  objects.forEach((o, i) => {            // an object: a close look (28 degrees, flat) at where it was first marked
    const im = $('olist').children[i] && $('olist').children[i].querySelector('img'); if (!im) return;
    const q = o.points[0], sig = 'o|' + q.map(x => x.toFixed(2)).join('|'); im.dataset.sig = sig;
    if (thCache.has(sig)) im.src = thCache.get(sig); else thQueue.push({sig, k: [q[0], q[1], q[2], 28, 0]});
  });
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
  const W = 184, H = Math.max(2, Math.round(W / S.aspect / 2) * 2), k = job.k;
  if (!thTarget) { thTarget = mkTarget(W, H); thTex = mkTex(); }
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
  ['warmth', 'Warmth', -30, 30, 0.5, '+ warmer, - cooler'],
  ['tint', 'Tint', -30, 30, 0.5, '+ magenta, - green'],
  ['shadows', 'Shadows', -1, 1, 0.01, '+ opens up dark areas, - deepens them'],
  ['highlights', 'Highlights', -1, 1, 0.01, '- pulls bright sky and cloud down, + lifts them'],
  ['clarity', 'Clarity', 0, 1, 0.01, 'local contrast'],
  ['sharpen', 'Sharpen', 0, 1.5, 0.01, 'unsharp mask; only visible in a render']];
const GRADE_MORE = [
  ['black', 'Black point', 0, 0.3, 0.005, 'input level shown as black'],
  ['white', 'White point', 0.6, 1, 0.005, 'input level shown as white'],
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
$('lookall').onclick = () => {
  const sh = shot(); if (!sh || shots.length < 2) return; pushUndo();
  shots.forEach(o => { o.look = sh.look; o.grade = Object.assign({}, sh.grade); }); say('All ' + shots.length + ' shots now have this look.');
};
{ const b = $('before'), on = e => { showBefore = true; b.setPointerCapture(e.pointerId); }, off = () => { showBefore = false; };
  b.addEventListener('pointerdown', on); b.addEventListener('pointerup', off); b.addEventListener('pointercancel', off); }

// ---------------------------------------------------------------- tabs
function showTab(name) {
  if (!$('tab-' + name)) name = 'timeline';
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id === 'tab-' + name));
  [...$('tabs').children].forEach(b => { b.className = b.dataset.tab === name ? 'on' : ''; });
  try { localStorage.setItem('look360.tab', name); } catch (e) { /* private window */ }
}
[...$('tabs').children].forEach(b => { b.onclick = () => showTab(b.dataset.tab); });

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
  const enl = (1920 / halfWidth(v[2], v[3])) * D2R / ((S.still && S.still.w ? S.still.w : 5580) / 360);
  $('flatnote').textContent = (at >= 0 ? `Keyframe ${at + 1} of ${sh.keyframes.length} is at the playhead.` : 'No keyframe at the playhead: a change adds one here.') +
    ` In a 4K render the centre of this view shows the lens image at ${enl.toFixed(1)}x` + (enl > 1.9 ? ': it will look soft, a wider view is sharper.' : (enl <= 1.0 ? ' (smaller than recorded: as sharp as it gets).' : ' (sharp up to about 1.7x).'));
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
// Following one is automatic steering: a small picture of the object (a 13-degree patch around it,
// taken from the stabilised sphere) is looked for again in every new frame near where it was last
// (normalised cross-correlation, +-4 degrees), the camera is turned after it through the steering
// recorder, and letting go writes the keyframes.
let objects = [], pickMode = false, trk = null, fc = null, fpx = null;
const FW = 832, FH = 416, TRK_P = 0.4 * D2R, TRK_T = 32, TRK_S = 10;
const wrap180 = a => ((a + 180) % 360 + 360) % 360 - 180;
const ypDir = (yaw, pitch) => { const y = yaw * D2R, q = pitch * D2R; return [Math.sin(y) * Math.cos(q), Math.sin(q), Math.cos(y) * Math.cos(q)]; };
const dirYP = w => { const n = Math.hypot(w[0], w[1], w[2]) || 1; return [Math.atan2(w[0], w[2]) / D2R, Math.asin(clamp(w[1] / n, -1, 1)) / D2R]; };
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
function grabFrame(src) {                // the frame on screen as pixels (the sphere in camera coordinates)
  if (!fc) { fc = document.createElement('canvas'); fc.width = FW; fc.height = FH; }
  const g2 = fc.getContext('2d', {willReadFrequently: true});
  try { g2.drawImage(src || video, 0, 0, FW, FH); fpx = g2.getImageData(0, 0, FW, FH).data; return true; } catch (e) { return false; }
}
function patchAt(yaw, pitch, n, R) {     // n x n grey picture of the world around a direction, TRK_P rad per pixel
  const f = ypDir(yaw, pitch), y0 = yaw * D2R, rt = [Math.cos(y0), 0, -Math.sin(y0)];
  const up = [f[1] * rt[2] - f[2] * rt[1], f[2] * rt[0] - f[0] * rt[2], f[0] * rt[1] - f[1] * rt[0]], out = new Float32Array(n * n), h = (n - 1) / 2;
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const x = (i - h) * TRK_P, y = (h - j) * TRK_P;
    const w0 = f[0] + x * rt[0] + y * up[0], w1 = f[1] + x * rt[1] + y * up[1], w2 = f[2] + x * rt[2] + y * up[2];
    const q0 = R[0] * w0 + R[1] * w1 + R[2] * w2, q1 = R[3] * w0 + R[4] * w1 + R[5] * w2, q2 = R[6] * w0 + R[7] * w1 + R[8] * w2;
    const u = Math.atan2(q0, q2) / (2 * Math.PI) + 0.5, vv = 0.5 - Math.asin(clamp(q1 / Math.hypot(q0, q1, q2), -1, 1)) / Math.PI;
    const o = 4 * (Math.min(FH - 1, Math.max(0, Math.floor(vv * FH))) * FW + ((Math.floor(u * FW) % FW) + FW) % FW);
    out[j * n + i] = 0.2126 * fpx[o] + 0.7152 * fpx[o + 1] + 0.0722 * fpx[o + 2];
  }
  return out;
}
function normPatch(a) { let m = 0; for (let i = 0; i < a.length; i++) m += a[i]; m /= a.length; let q = 0; const o = new Float32Array(a.length); for (let i = 0; i < a.length; i++) { o[i] = a[i] - m; q += o[i] * o[i]; } q = Math.sqrt(q) || 1; for (let i = 0; i < a.length; i++) o[i] /= q; return o; }
function markObject(e) {                 // a click in pick mode: a new object where the picture was clicked
  const t = now(), yp = dirYP(pointerDir(e, viewAt(t)));
  objects.push({name: 'Object ' + (objects.length + 1), note: '', points: [[+t.toFixed(3), +yp[0].toFixed(2), +yp[1].toFixed(2)]]});
  setPick(false); setDirty(true); buildObjects();
}
function setPick(on) { pickMode = on; cv.classList.toggle('pick', on); $('opick').className = on ? 'on' : ''; $('opick').textContent = on ? 'Now click it in the picture' : 'Mark one myself'; }
$('opick').onclick = () => { if (video && !video.paused) video.pause(); setPick(!pickMode); };
function buildObjects() {
  const box = $('olist'); box.innerHTML = '';
  objects.forEach((o, i) => {
    const row = document.createElement('div'); row.className = 'ob' + (trk && trk.o === o ? ' on' : '');
    const q = o.points, t0 = q[0][0], t1 = q[q.length - 1][0];
    const go = () => { video.pause(); const t = now(); seek(t >= t0 && t <= t1 ? t : t0); };
    const im = document.createElement('img'); im.alt = ''; im.title = 'move the playhead to where this was marked'; im.onclick = go;
    const main = document.createElement('div'), l1 = document.createElement('div'), l2 = document.createElement('div'); l1.className = l2.className = 'kl';
    const nm = document.createElement('input'); nm.type = 'text'; nm.value = o.name; nm.title = 'name'; nm.onchange = () => { o.name = nm.value.trim() || o.name; o.suggested = false; setDirty(true); };
    const when = document.createElement('span'); when.className = 'dim'; when.style.whiteSpace = 'nowrap'; when.textContent = t1 - t0 > 0.3 ? `${t0.toFixed(1)}-${t1.toFixed(1)} s` : `${t0.toFixed(1)} s`;
    l1.append(nm, when);
    const mk = (label, tip, fn) => { const b = document.createElement('button'); b.textContent = label; b.title = tip; b.onclick = fn; return b; };
    l2.append(mk('go', 'move the playhead to where this was marked', go), mk('aim', 'point the camera at it at the playhead (adds a keyframe there)', () => aimAt(o)),
              mk('follow', 'play, and keep the camera on it from the playhead on', () => startFollow(o)),
              mk('x', o.suggested ? 'remove this suggestion; that place of the camera\'s own picture is not suggested again' : 'remove this object', () => {
                if (trk && trk.o === o) stopFollow();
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
function startFollow(o) {
  const sh = shot(), t = now(), at = objectAt(o, t);
  if (!sh || !at) { say('The playhead is not where this object was marked: press "go" first.'); return; }
  if (trk) stopFollow();
  if (freeLook) setLook(false);
  video.play();
  if (!startRec() || !grabFrame()) { video.pause(); return; }
  rec.pointer = true; rec.moved = true;
  trk = {o, tpl: normPatch(patchAt(at[0], at[1], TRK_T, rotAt(t))), yaw: at[0], pitch: at[1], turned: 0, cam0: rec.yaw, off: [wrap180(rec.yaw - at[0]), rec.pitch - at[1]],
         t0: t, last: t, low: 0, score: 1, pts: [[+t.toFixed(3), +at[0].toFixed(2), +at[1].toFixed(2)]]};
  $('ostop').style.display = ''; $('mode').textContent = 'following "' + o.name + '": the view is recorded until it stops'; buildObjects();
}
function stopFollow(why) {
  const t = trk; trk = null; if (!t) return;
  $('ostop').style.display = 'none';
  if (t.pts.length > 1) {                // the object's path over the followed stretch replaces what it had there
    const a = t.pts[0][0], b = t.pts[t.pts.length - 1][0];
    t.o.points = t.o.points.filter(q => q[0] < a - 1e-3 || q[0] > b + 1e-3).concat(t.pts).sort((p1, p2) => p1[0] - p2[0]); t.o.suggested = false;
  }
  if (rec) rec.pointer = false;          // the steering recorder writes the keyframes
  video.pause(); setDirty(true); buildObjects();
  $('ostat').textContent = why || '';
}
$('ostop').onclick = () => stopFollow('Stopped.');
function trackTick(t) {
  if (!trk) return;
  const sh = shot();
  if (!rec || !sh || video.paused || t >= sh.end - 0.06) { stopFollow(!rec || video.paused ? 'Stopped.' : 'Followed to the end of the shot.'); return; }
  if (t <= trk.last || video.seeking || !grabFrame()) return;
  trk.last = t;
  const n = TRK_T + 2 * TRK_S, T = TRK_T, win = patchAt(trk.yaw, trk.pitch, n, rotAt(t)), tpl = trk.tpl;
  let best = -9, bx = 0, by = 0, raw = -1;
  for (let oy = 0; oy <= 2 * TRK_S; oy++) for (let ox = 0; ox <= 2 * TRK_S; ox++) {
    let sum = 0, s1 = 0, s2 = 0;
    for (let j = 0; j < T; j++) { const wi = (oy + j) * n + ox, ti = j * T; for (let i = 0; i < T; i++) { const w = win[wi + i]; sum += tpl[ti + i] * w; s1 += w; s2 += w * w; } }
    const va = s2 - s1 * s1 / (T * T), sc = va > 1e-3 ? sum / Math.sqrt(va) : -1;
    const val = sc - 0.0006 * ((ox - TRK_S) * (ox - TRK_S) + (oy - TRK_S) * (oy - TRK_S));     // when in doubt, stay
    if (val > best) { best = val; bx = ox - TRK_S; by = oy - TRK_S; raw = sc; }
  }
  trk.score = raw;
  if (raw < 0.35) { if (++trk.low > 12) { stopFollow('Lost "' + trk.o.name + '" at ' + t.toFixed(1) + ' s (it left the picture, was covered or changed too much).'); return; } }
  else {
    trk.low = 0;
    const f = ypDir(trk.yaw, trk.pitch), y0 = trk.yaw * D2R, rt = [Math.cos(y0), 0, -Math.sin(y0)], up = [f[1] * rt[2] - f[2] * rt[1], f[2] * rt[0] - f[0] * rt[2], f[0] * rt[1] - f[1] * rt[0]];
    const x = bx * TRK_P, y = -by * TRK_P, yp = dirYP([f[0] + x * rt[0] + y * up[0], f[1] + x * rt[1] + y * up[1], f[2] + x * rt[2] + y * up[2]]);
    trk.turned += wrap180(yp[0] - trk.yaw); trk.yaw = yp[0]; trk.pitch = yp[1];
    if (raw > 0.6) {                     // let the remembered picture follow slow changes (it comes closer, the light changes)
      const cur = new Float32Array(T * T); for (let j = 0; j < T; j++) for (let i = 0; i < T; i++) cur[j * T + i] = win[(TRK_S + by + j) * n + TRK_S + bx + i];
      const nc = normPatch(cur), mix = new Float32Array(T * T); for (let i = 0; i < mix.length; i++) mix[i] = 0.92 * tpl[i] + 0.08 * nc[i];
      trk.tpl = normPatch(mix);
    }
  }
  // the camera: on the object, gliding from where it was in the frame to the middle
  const u = clamp((t - trk.t0) / 1.5, 0, 1), keep = $('ocentre').checked ? 1 - u * u * (3 - 2 * u) : 1;
  rec.yaw = trk.cam0 - trk.off[0] + trk.turned + trk.off[0] * keep; rec.pitch = clamp(trk.pitch + trk.off[1] * keep, -89, 89); rec.moved = true;
  if (t - trk.pts[trk.pts.length - 1][0] >= 0.25) trk.pts.push([+t.toFixed(3), +trk.yaw.toFixed(2), +trk.pitch.toFixed(2)]);
  $('ostat').textContent = `following "${trk.o.name}": match ${(100 * Math.max(0, raw)).toFixed(0)}%`;
}
function drawOverlay(t, v) {             // markers of the objects on the picture
  const ov = $('ov'), g2 = ov.getContext('2d'), dpr = ov.width / Math.max(1, ov.clientWidth);
  g2.clearRect(0, 0, ov.width, ov.height);
  if (!objects.length || $('tab-objects').className.indexOf('on') < 0 && !trk) return;
  g2.font = `${12 * dpr}px system-ui,sans-serif`; g2.lineWidth = 2 * dpr;
  objects.forEach(o => {
    const at = trk && trk.o === o ? [trk.yaw, trk.pitch] : objectAt(o, t); if (!at) return;
    const q = project(ypDir(at[0], at[1]), v); if (!q || Math.abs(q[0]) > 1 || Math.abs(q[1]) > 1) return;
    const x = (q[0] * 0.5 + 0.5) * ov.width, y = (0.5 - q[1] * 0.5) * ov.height, live = trk && trk.o === o;
    g2.strokeStyle = live ? (trk.score < 0.35 ? '#ff6b6b' : '#6fdc8c') : '#ffd166'; g2.beginPath(); g2.arc(x, y, (live ? 16 : 11) * dpr, 0, 6.2832); g2.stroke();
    g2.fillStyle = 'rgba(0,0,0,.6)'; const wd = g2.measureText(o.name).width; g2.fillRect(x + 14 * dpr, y - 9 * dpr, wd + 8 * dpr, 18 * dpr);
    g2.fillStyle = '#fff'; g2.fillText(o.name, x + 18 * dpr, y + 4 * dpr);
  });
}
// Suggestions: places of the frame that stand out from their surroundings in colour or brightness
// and move with the scenery.  What moves with the camera (whoever carries it, its mount) is left
// out by comparing with the frame a moment earlier, in camera coordinates.
function frameBefore(t) {                // pixels of the sphere at another time, through the thumbnail video
  return new Promise(res => {
    thHold = true;
    const run = () => {
      if (thBusy) { setTimeout(run, 60); return; }
      if (v3.readyState < 1) { if (!v3.getAttribute('src')) v3.src = SRC_STD; v3.addEventListener('loadedmetadata', run, {once: true}); return; }
      const done = () => { const cur = fpx; const ok = grabFrame(v3), px = ok ? fpx : null; fpx = cur; thHold = false; nextThumb(); res(px); };
      v3.addEventListener('seeked', done, {once: true}); v3.currentTime = clamp(t, 0, Math.max(0, S.duration - 0.05));
    };
    run();
  });
}
let skipCam = [];                        // places of the camera's own picture that are not suggested again
async function suggestObjects() {
  if (!rot || video.readyState < 2 || video.seeking) { $('ostat').textContent = 'the frame is not on screen yet: try again in a moment'; return; }
  video.pause(); const t = now();
  $('ostat').textContent = 'looking at the frame ...';
  // Whoever carries the camera stays in the same part of the camera's picture with the same colours
  // for seconds, while the scenery there is replaced: compare with two frames well apart in time.
  const far = [4, 8].map(d => (t - d >= 0 ? t - d : t + d)).filter(x => x >= 0 && x <= S.duration - 0.1), prevs = [];
  for (const x of far) { const q = await frameBefore(x); if (q) prevs.push(q); }
  if (!grabFrame()) { $('ostat').textContent = 'no frame to look at yet'; return; }
  const cur = fpx, R = rotAt(shownT()), W = FW / 2, H = FH / 2, N = W * H;
  const half = px => { const o = [new Float32Array(N), new Float32Array(N), new Float32Array(N)];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { let r = 0, g = 0, b = 0;
      for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) { const k = 4 * ((2 * y + j) * FW + 2 * x + i); r += px[k]; g += px[k + 1]; b += px[k + 2]; }
      const k = y * W + x; o[0][k] = r / 4; o[1][k] = g / 4; o[2][k] = b / 4; }
    return o; };
  const integ = a => { const I = new Float64Array((W + 1) * (H + 1)); for (let y = 0; y < H; y++) { let row = 0; for (let x = 0; x < W; x++) { row += a[y * W + x]; I[(y + 1) * (W + 1) + x + 1] = I[y * (W + 1) + x + 1] + row; } } return I; };
  const box = (Ii, x, y, r) => { const x0 = Math.max(0, x - r), x1 = Math.min(W, x + r + 1), y0 = Math.max(0, y - r), y1 = Math.min(H, y + r + 1); return (Ii[y1 * (W + 1) + x1] - Ii[y0 * (W + 1) + x1] - Ii[y1 * (W + 1) + x0] + Ii[y0 * (W + 1) + x0]) / ((x1 - x0) * (y1 - y0)); };
  const C = half(cur), IC = C.map(integ), IP = prevs.map(q => half(q).map(integ));
  // stays: the smoothed colour here is about the same in every compared frame -> it moves with the camera
  const stays = new Float32Array(N); let nStay = 0;
  if (IP.length) for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let same = true;
    for (const P of IP) { let d = 0; for (let c = 0; c < 3; c++) d += Math.abs(box(IC[c], x, y, 4) - box(P[c], x, y, 4)); if (d > 30) { same = false; break; } }
    if (same) { stays[y * W + x] = 1; nStay++; }
  }
  const IS = integ(stays);
  const L = new Float32Array(N), A = new Float32Array(N), B = new Float32Array(N);
  for (let k = 0; k < N; k++) { L[k] = (C[0][k] + C[1][k] + C[2][k]) / 3; A[k] = C[0][k] - C[1][k]; B[k] = C[2][k] - (C[0][k] + C[1][k]) / 2; }
  const I = [integ(L), integ(A), integ(B)], cosSkip = Math.cos(12 * D2R);
  const SECT = [[1, 0], [-1, 0], [0, 1], [0, -1], [.71, .71], [-.71, .71], [.71, -.71], [-.71, -.71]];
  // A place scores by how much it differs from what lies around it on EVERY side (the least of eight
  // neighbours, at two sizes): something compact, not the edge of something large.
  const search = useStay => {
    const sal = new Float32Array(N);
    for (let y = 6; y < H - 6; y++) {
      const lat = (0.5 - (y + 0.5) / H) * Math.PI, cl = Math.max(0.25, Math.cos(lat));
      for (let x = 0; x < W; x++) {
        if (useStay && (box(IS, x, y, 2) > 0.3 || box(IS, x, y, 12) > 0.5)) continue;
        const lon = ((x + 0.5) / W - 0.5) * 2 * Math.PI, q = [Math.sin(lon) * Math.cos(lat), Math.sin(lat), Math.cos(lon) * Math.cos(lat)];
        const wy = R[1] * q[0] + R[4] * q[1] + R[7] * q[2];             // world up component: sin(elevation)
        if (wy > 0.5 || wy < -0.92) continue;                           // not the open sky, not straight down
        let skip = false; for (const c of skipCam) if (c[0] * q[0] + c[1] * q[1] + c[2] * q[2] > cosSkip) { skip = true; break; }
        if (skip) continue;
        let best = 0;
        for (const c of [2, 4]) {
          const dd = 2 * c + 2, c0 = box(I[0], x, y, c), c1 = box(I[1], x, y, c), c2 = box(I[2], x, y, c); let mn = 1e9;
          for (const o of SECT) {
            const xx = ((Math.round(x + o[0] * dd / cl) % W) + W) % W, yy = Math.round(y + o[1] * dd); if (yy < 0 || yy >= H) continue;
            mn = Math.min(mn, 0.5 * Math.abs(c0 - box(I[0], xx, yy, c)) + Math.abs(c1 - box(I[1], xx, yy, c)) + Math.abs(c2 - box(I[2], xx, yy, c)));
          }
          if (mn < 1e8 && mn > best) best = mn;
        }
        sal[y * W + x] = best;
      }
    }
    const found = []; let top = 0;
    for (let n = 0; n < 8; n++) {
      let bi = -1, bv = 0; for (let k = 0; k < N; k++) if (sal[k] > bv) { bv = sal[k]; bi = k; }
      if (bi < 0 || bv < 8 || (n && bv < 0.35 * top)) break; if (!n) top = bv;
      const x = bi % W, y = Math.floor(bi / W), lon = ((x + 0.5) / W - 0.5) * 2 * Math.PI, lat = (0.5 - (y + 0.5) / H) * Math.PI;
      const q = [Math.sin(lon) * Math.cos(lat), Math.sin(lat), Math.cos(lon) * Math.cos(lat)];
      found.push(dirYP([R[0] * q[0] + R[3] * q[1] + R[6] * q[2], R[1] * q[0] + R[4] * q[1] + R[7] * q[2], R[2] * q[0] + R[5] * q[1] + R[8] * q[2]]));
      const rad = 18, sx = Math.max(1, Math.round(rad / Math.max(0.2, Math.cos(lat))));
      for (let j = -rad; j <= rad; j++) for (let i = -sx; i <= sx; i++) { const yy = y + j, xx = ((x + i) % W + W) % W; if (yy >= 0 && yy < H) sal[yy * W + xx] = 0; }
    }
    return found;
  };
  let found = search(IP.length > 0);
  if (found.length < 3 && nStay / N > 0.7) found = search(false);       // a camera that stands still: the comparison tells nothing
  let nth = objects.filter(o => o.suggested).length;
  found.forEach(yp => { objects.push({name: 'Suggestion ' + (++nth), note: '', suggested: true, points: [[+t.toFixed(3), +yp[0].toFixed(2), +yp[1].toFixed(2)]]}); });
  $('ostat').textContent = found.length ? `${found.length} places stand out in this frame. Rename the ones worth keeping, remove the others.` : 'Nothing stands out in this frame.';
  if (found.length) setDirty(true);
  buildObjects();
}
function skipNote() { $('oforget').style.display = skipCam.length ? '' : 'none'; $('oforget').textContent = `Suggest the ${skipCam.length} removed place${skipCam.length === 1 ? '' : 's'} again`; }
$('oforget').onclick = () => { skipCam = []; skipNote(); };
$('osuggest').onclick = () => { suggestObjects().catch(e => { thHold = false; $('ostat').textContent = 'could not look at the frame: ' + e.message; }); };
$('oclear').onclick = () => { const n = objects.length; objects = objects.filter(o => !o.suggested); if (objects.length !== n) setDirty(true); buildObjects(); };

// ---------------------------------------------------------------- corrections and finish (render only)
function buildFx() {
  const sh = shot(); if (!sh || !sh.fx) return; const f = sh.fx;
  const pick = (id, v, label) => { const el = $(id); if (![...el.options].some(o => o.value === String(v))) { const o = document.createElement('option'); o.value = String(v); o.textContent = label; el.append(o); } el.value = String(v); };
  $('fxfog').checked = f.defog > 0; $('fxfogs').disabled = !(f.defog > 0); $('fxfogs').value = +(f.defog > 0 ? f.defog : S.fog_strength).toFixed(2);
  $('fxrs').checked = f.rolling_shutter !== 0;
  pick('fxseam', f.seam_steady, `steady over ${f.seam_steady} s`); pick('fxdn', f.denoise, `${f.denoise} frames each side`);
  $('fxdns').disabled = !f.denoise; $('fxdns').value = +f.denoise_strength.toFixed(2);
  $('fxfi').value = +f.fade_in.toFixed(2); $('fxfo').value = +f.fade_out.toFixed(2);
}
const fxSet = fn => () => { const sh = shot(); if (!sh || !sh.fx) return; pushUndo(); fn(sh.fx); buildFx(); };
const fxNum = (id, dflt, lo, hi) => { const v = parseFloat($(id).value); return clamp(isFinite(v) ? v : dflt, lo, hi); };
$('fxfog').onchange = fxSet(f => { f.defog = $('fxfog').checked ? fxNum('fxfogs', S.fog_strength, 0.2, 4) : 0; });
$('fxfogs').onchange = fxSet(f => { f.defog = fxNum('fxfogs', S.fog_strength, 0.2, 4); });
$('fxrs').onchange = fxSet(f => { f.rolling_shutter = $('fxrs').checked ? -1 : 0; });
$('fxseam').onchange = fxSet(f => { const v = $('fxseam').value; f.seam_steady = v === 'static' ? 'static' : parseFloat(v); });
$('fxdn').onchange = fxSet(f => { f.denoise = parseInt($('fxdn').value, 10) || 0; });
$('fxdns').onchange = fxSet(f => { f.denoise_strength = fxNum('fxdns', 1, 0.1, 4); });
$('fxfi').onchange = fxSet(f => { f.fade_in = fxNum('fxfi', 0, 0, 30); });
$('fxfo').onchange = fxSet(f => { f.fade_out = fxNum('fxfo', 0, 0, 30); });
$('fxall').onclick = () => {
  const sh = shot(); if (!sh || !sh.fx || shots.length < 2) return; pushUndo();
  shots.forEach(o => { o.fx = Object.assign({}, sh.fx); }); say('All ' + shots.length + ' shots now have these corrections.');
};

function refresh() { buildShots(); buildShotForm(); buildLook(); buildFx(); buildObjects(); buildKeyTable(); $('zshot').className = zoomShot ? 'on' : ''; $('zclip').className = zoomShot ? '' : 'on'; }
function shotField(fn) { return () => { const sh = shot(); if (!sh) return; pushUndo(); fn(sh); refresh(); }; }
$('sname').onchange = shotField(sh => { sh.name = $('sname').value.trim() || sh.name; });
$('sstart').onchange = shotField(sh => { sh.start = clamp(parseFloat($('sstart').value) || 0, 0, sh.end - 0.1); });
$('send').onchange = shotField(sh => { sh.end = clamp(parseFloat($('send').value) || 0, sh.start + 0.1, S.duration); });
$('sstartp').onclick = shotField(sh => { sh.start = +clamp(now(), 0, sh.end - 0.1).toFixed(3); });
$('sendp').onclick = shotField(sh => { sh.end = +clamp(now(), sh.start + 0.1, S.duration).toFixed(3); });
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
  shots.push({src: null, name: `shot_${shots.length + 1}`, start: +t.toFixed(3), end, ease: cur ? cur.ease : 'spline',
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
function setLook(on) {
  freeLook = on; look = {yaw: 0, pitch: 0, fov: 0};
  $('look').className = on ? 'on' : ''; $('look').textContent = on ? 'Back to the plan view' : 'Look around';
  $('mode').style.display = on ? 'block' : 'none'; $('keylook').style.display = on ? '' : 'none';
}
$('play').onclick = () => { if (video.paused) { const sh = shot(); if ($('loop').checked && sh && (now() >= sh.end - 0.05 || now() < sh.start)) seek(sh.start); video.play(); } else video.pause(); };
$('back').onclick = () => { video.pause(); seek(now() - 1 / S.fps); };
$('fwd').onclick = () => { video.pause(); seek(now() + 1 / S.fps); };
$('pk').onclick = () => stepKey(-1); $('nk').onclick = () => stepKey(1);
$('rate').onchange = () => { video.playbackRate = parseFloat($('rate').value); applyRate(now()); };
$('addk').onclick = addKey; $('undo').onclick = doUndo; $('redo').onclick = doRedo;
$('look').onclick = () => setLook(!freeLook);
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
  else if (e.key === 'ArrowLeft') { e.preventDefault(); video.pause(); seek(now() - (e.shiftKey ? 1 : 1 / S.fps)); }
  else if (e.key === 'ArrowRight') { e.preventDefault(); video.pause(); seek(now() + (e.shiftKey ? 1 : 1 / S.fps)); }
  else if (e.key === '[') stepKey(-1); else if (e.key === ']') stepKey(1);
  else if (e.key.toLowerCase() === 'k') addKey();
  else if (e.key.toLowerCase() === 'l') setLook(!freeLook);
  else if (e.key.toLowerCase() === 'b') showBefore = true;
  else if (e.key === 'Delete' || e.key === 'Backspace') { const i = selK >= 0 ? selK : keyAt(now(), false); if (i >= 0) removeKey(i); }
});
addEventListener('keyup', e => { if (e.key.toLowerCase() === 'b') showBefore = false; });
addEventListener('blur', () => { showBefore = false; });
addEventListener('resize', fitCanvas);
cv.addEventListener('webglcontextlost', e => { e.preventDefault(); say('The browser lost the graphics context: save the plan and reload the page.', 600000); });
addEventListener('beforeunload', e => { if (dirty) { e.preventDefault(); e.returnValue = ''; } });

// ---------------------------------------------------------------- server
async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Look360': '1'}, body: JSON.stringify(body)});
  const j = await r.json().catch(() => ({error: 'bad answer from the server'}));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
async function save(name) {
  try {
    const j = await api('/api/save', {shots, name: name || null, objects: objects.map(o => ({name: o.name, note: o.note, points: o.points}))});
    shots = j.shots; S.plan_name = j.plan_name; sel = clamp(sel, 0, shots.length - 1); $('title').textContent = 'Plan: ' + j.plan_name;
    setDirty(false); refresh(); say('Saved ' + j.saved);
  } catch (e) { say('Not saved: ' + e.message, 6000); }
}
$('save').onclick = () => save();
$('saveas').onclick = () => { const n = prompt('Save the plan under which file name (in the same folder)?', S.plan_name.replace(/\.json$/, '') + '_edit.json'); if (n) save(n.endsWith('.json') ? n : n + '.json'); };
// ---------------------------------------------------------------- preview picture: standard or sharp
const SRC_STD = '/proxy.mp4', SRC_SHARP = '/proxy_sharp.mp4';
function setSource(kind) {
  const t = now(), playing = S && !video.paused && haveFrame, src = kind === 'sharp' ? SRC_SHARP : SRC_STD;
  pq = kind; try { localStorage.setItem('look360.pq', kind); } catch (e) { /* private window */ }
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
  const sh = shot();
  if (!sh || !sh.fx || t < sh.start - 1e-3 || t > sh.end + 1e-3) return {q: '', fog: false};
  const f = sh.fx;
  return {q: `&defog=${f.defog}&seam=${f.seam_steady}&f0=${sh.start}&f1=${sh.end}&src=${Number.isInteger(sh.src) ? sh.src : -1}`, fog: f.defog > 0};
}
const stillWanted = t => t.toFixed(4) + stillFx(t).q;
function wantStill() {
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
      midWant = t; if (v2.getAttribute('src') !== SRC_SHARP) v2.src = SRC_SHARP;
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
function loadFull(t, sig, q) {
  fullBusy = true; const img = new Image();
  const done = ok => {
    fullBusy = false;
    if (!ok) { if (++fullBad >= 2) say('Full-resolution frames could not be made for this clip; the preview stays as it is.', 8000); return; }
    fullBad = 0;
    if (sig === stillWanted(video.currentTime)) putStill(img, t, 2, sig);       // still the frame and the settings on screen
  };
  img.onload = () => { if (img.decode) img.decode().then(() => done(true), () => done(true)); else done(true); };
  img.onerror = () => done(false);
  img.src = `/api/still?t=${t.toFixed(4)}&w=${Math.min(S.still.w, maxTex)}${q}`;
}
function sharpNote(st) {
  sharpAvail = st.available;
  $('pq').options[2].textContent = 'preview: sharp playback as well' + (st.available ? '' : ' (stitch a copy first)');
  $('pqstat').textContent = st.state === 'running' ? `stitching the sharp playback copy` + (st.progress ? ' ' + st.progress.replace(/^.*?(\d+%).*$/, '$1') : '') + ` (${Math.round(st.seconds / 60)} of about ${st.minutes} min)`
    : (st.state === 'failed' ? 'sharp playback copy failed: ' + st.error
       : (st.seam === 'running' ? 'solving the clip\'s seam once: paused frames come quicker when it is done' : ''));
}
// the clip's seam is solved once in the background; say so while it runs
function pollSeam() {
  clearInterval(seamPoll);
  seamPoll = setInterval(async () => {
    try { const st = await api('/api/sharp'); if (st.state !== 'running') sharpNote(st); if (st.seam !== 'running' && st.seam !== 'idle') clearInterval(seamPoll); } catch (e) { /* server gone */ }
  }, 5000);
}
function pollSharp() {
  clearInterval(sharpPoll);
  const tick = async () => {
    try {
      const st = await api('/api/sharp'); sharpNote(st);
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
    const st = await api('/api/sharp');
    if (st.available) { setSource(kind); return; }
    $('pq').value = pq;
    if (st.state !== 'running') {
      if (!confirm(`Stitch a ${st.size[0]}x${st.size[1]} copy of this clip for sharp playback?\n\nIt takes about ${st.minutes} minutes, once, and you can keep editing meanwhile. Paused frames are shown at full resolution either way.`)) return;
      await api('/api/sharp', {});
    }
    pqWant = kind; pollSharp();
  } catch (e) { $('pq').value = pq; say('Sharp preview: ' + e.message, 6000); }
};
['seeked', 'loadeddata', 'canplay'].forEach(n => video.addEventListener(n, () => { needUpload = 3; }));
['seeking', 'emptied', 'loadstart'].forEach(n => video.addEventListener(n, () => { frameT = -1; }));     // another picture is on its way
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

let polling = null;
async function render(only) {
  const [w, h] = $('size').value.split('x').map(Number);
  try { await api('/api/render', {shots, only, w, h, join: only === null && $('join').checked}); pollJob(); }
  catch (e) { say('Render not started: ' + e.message, 6000); }
}
$('rshot').onclick = () => render(sel); $('rall').onclick = () => render(null);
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
  shots = S.shots; $('title').textContent = 'Plan: ' + S.plan_name; setDirty(false);
  objects = (S.objects || []).map(o => ({name: o.name, note: o.note || '', points: o.points}));
  if (gl) mkTargets();
  buildGradeUI();
  let tab = 'timeline'; try { tab = localStorage.getItem('look360.tab') || tab; } catch (e) { /* private window */ }
  showTab(tab);
  const buf = await (await fetch('/api/rotations')).arrayBuffer(); rot = new Float32Array(buf);
  if (!S.has_gyro) say('This clip has no gyro track: the preview is in camera coordinates.', 6000);
  let want = null; try { want = localStorage.getItem('look360.pq'); } catch (e) { /* private window */ }
  sharpNote(S.sharp); if (gl) maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  pq = ['std', 'pause', 'sharp'].includes(want) ? want : 'pause';
  if (pq === 'sharp' && !S.sharp.available) pq = 'pause';
  if (pq === 'pause' && !S.still.available) pq = 'std';
  $('pq').value = pq;
  if (S.sharp.state === 'running') pollSharp(); else if (S.still.available && S.sharp.seam !== 'ready') pollSeam();
  video.src = pq === 'sharp' ? SRC_SHARP : SRC_STD;
  video.addEventListener('loadedmetadata', () => { const sh = shot(); seek(sh ? sh.start : 0); }, {once: true});
  fitCanvas(); refresh(); pollJob(); draw();
}
start().catch(e => say('Could not start the editor: ' + e.message, 60000));
</script>
</body></html>
"""
