"""Web editor for edit plans: scrub the clip, drag the picture to aim the virtual camera, edit the
keyframes of every shot, save the plan and render it -- all from a browser tab.

``look360 edit plans/CLIP.json`` (or ``look360 edit CLIP.insv`` to start a new plan) serves a
single page on localhost.  The preview is drawn in the browser from an equirect proxy of the clip
with the same maths as the renderer: the plan's keyframes (smoothstep or spline easing), the
per-frame gyro rotation that keeps world coordinates level, the ``curve`` projection, and the look
(colour filter and hand controls, the finishing kernel's maths in a fragment shader).  What it
does not show is what only the real render does: the seam stitch from the full-resolution lenses,
fog removal, sharpening.  Rendering runs ``look360 render`` on the plan as edited.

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
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

from .fog import FOG_STRENGTH
from .gyro import build_flowstate_rotations, video_frame_index
from .mctf import (GRADE_KEYS, GRADE_LIMITS, LOOK_TITLES, LOOKS, Finish, grade_value, grade_values, look_name,
                   look_values)
from .media import inspect, paired_proxy
from .shots import Shot, _nearest_frame, _to_world_keyframes, join_clips, load_plan, sphere_size, sphere_still
from .stitch import _color_range, stitch_one
from .util import VAAPI_DEV, LookError, has_vaapi, resolve_aspect_size, run

SHARP_SIZE = (3840, 1920)         # sharp playback: the largest sphere a browser plays (H.264 stops at 4096 px)
FULL_GOP = 15                     # key-frame distance of the full-resolution sphere paused frames are cut from
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.json$")
_CLIP_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.mp4$")
# plan keys the editor owns in a shot; everything else (fade, defog, ...) is carried over, and so are
# "look" / "grade" unless the look of that shot was changed in the editor
_SHOT_KEYS = ("name", "start", "end", "yaw", "pitch", "fov", "keyframes", "ease", "curve", "coord_frame")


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
        self.sharp = proxy.parent / "sharp" / f"{insv.stem}.mp4"            # 3840x1920 H.264: playback
        self.full = proxy.parent / "sharp" / f"{insv.stem}.full.mp4"        # full-resolution sphere: paused frames
        self.sharp_job: dict | None = None
        self.still_lock = threading.Lock()
        self.still_dir = tempfile.TemporaryDirectory(prefix="look360_stills_")
        self.stills: list[tuple[tuple[int, int], Path]] = []
        self.can_still = not plan.get("dive_case")
        self._backed_up = False
        info = inspect(insv)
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
            sh = Shot.from_dict(raw, default_coord_frame=cf, default_ease=ease, default_curve=curve)
            kfs = _to_world_keyframes(sh, self.pts, self.rotations)
            look, grade = grade_values(self.plan, raw)
            out.append({"src": i, "name": sh.name or f"shot_{i + 1}", "start": sh.start, "end": sh.end,
                        "ease": sh.ease, "curve": sh.curve, "look": look, "grade": grade, "fx": shot_fx(self.plan, raw),
                        "keyframes": [[round(t, 3), round(y, 3), round(p, 3), round(f, 3)] for t, y, p, f in kfs]})
        return out

    def state(self) -> dict:
        w, h = resolve_aspect_size(self.plan.get("aspect"), None, None)
        return {
            "plan_path": str(self.plan_path), "plan_name": self.plan_path.name, "insv": self.insv.name,
            "fps": self.fps, "n_frames": len(self.pts), "duration": self.duration, "aspect": w / h,
            "out_w": w, "out_h": h, "out_dir": str(self.out_dir), "has_gyro": self.has_gyro,
            "shots": self.client_shots(),
            "looks": {name: {"title": LOOK_TITLES.get(name, name), "values": look_values(name)} for name in LOOKS},
            "sharp": self.sharp_status(),
            "still": {"available": self.can_still, "w": self.full_size[0], "h": self.full_size[1]},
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
            kfs = sorted(([float(k[0]), float(k[1]), float(k[2]), float(k[3])] for k in c.get("keyframes", [])),
                         key=lambda k: k[0])
            if not kfs:
                raise LookError(f"shot '{c.get('name')}' has no keyframes")
            start, end = float(c["start"]), float(c["end"])
            if not end > start:
                raise LookError(f"shot '{c.get('name')}': end must be after start")
            for k in kfs:
                if not (-89.5 <= k[2] <= 89.5 and 5.0 <= k[3] <= 330.0):
                    raise LookError(f"shot '{c.get('name')}': keyframe out of range {k}")
            shot = {"name": str(c.get("name") or "shot"), "start": round(start, 3), "end": round(end, 3),
                    "keyframes": [[round(k[0], 3), round(k[1], 2), round(k[2], 2), round(k[3], 2)] for k in kfs]}
            ease = str(c.get("ease", ease_d)).lower()
            if ease not in ("smoothstep", "spline"):
                raise LookError(f"invalid ease '{ease}'")
            if ease != ease_d:
                shot["ease"] = ease
            curve = min(1.0, max(0.0, float(c.get("curve", curve_d))))
            if abs(curve - curve_d) > 1e-6:
                shot["curve"] = round(curve, 3)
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

    def save(self, shots: list[dict], name: str | None = None) -> Path:
        plan = self.merged_plan(shots)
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
               "what": f"{len(plan['shots'])} shot(s) at {w}x{h}", "proc": None, "error": ""}
        with self.lock:
            self.job = job
        threading.Thread(target=self._run_job, args=(job, cmd, plan, join), daemon=True).start()

    @staticmethod
    def _pump(job: dict, cmd: list[str]) -> int | None:
        """Run ``cmd``, keeping its last lines and its progress line in ``job``; returns the exit code."""
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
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
                if "%" in line and "[" in line:
                    job["progress"] = line.strip()
                else:
                    job["log"] = (job.get("log", []) + [line])[-200:]
        return proc.wait()

    def _run_job(self, job: dict, cmd: list[str], plan: dict, join: bool) -> None:
        code = self._pump(job, cmd)
        if code is None or job.get("state") == "cancelled":
            return
        if code != 0:
            job.update(state="failed", error=f"look360 render exited with code {code}")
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
                job["progress"] = "joining the shots"
                join_clips(outs, film, fades)
                outs.append(film)
            except Exception as exc:                                    # noqa: BLE001
                job["log"] = (job["log"] + [f"join failed: {exc}"])[-200:]
        job.update(state="done", outputs=[p.name for p in outs], progress="")

    def cancel(self) -> None:
        with self.lock:
            job = self.job
        if job and job.get("state") == "running" and job.get("proc") is not None:
            job["state"] = "cancelled"
            job["proc"].terminate()

    # ---- the sharp preview
    def start_sharp(self) -> None:
        """Prepare the clip for a sharp preview in the background, once: the sphere stitched from
        the camera file at full resolution (paused frames are cut from it in about a second) and a
        3840x1920 H.264 copy of it that a browser can play."""
        with self.lock:
            if (self.sharp.is_file() and self.full.is_file()) or (self.sharp_job and self.sharp_job.get("state") == "running"):
                return
            job = {"state": "running", "log": [], "progress": "", "started": time.time(), "proc": None, "error": "",
                   "stage": ""}
            self.sharp_job = job
        threading.Thread(target=self._run_sharp, args=(job,), daemon=True).start()

    def _run_sharp(self, job: dict) -> None:
        part = self.sharp.parent / ".part"
        part.mkdir(parents=True, exist_ok=True)
        if not self.full.is_file():
            job["stage"] = "full-resolution sphere"
            cmd = [sys.executable, "-m", "look360.cli", "stitch", str(self.insv), "--quality", "master",
                   "--crf", "27", "--gop", str(FULL_GOP), "--force", "-o", str(part)]
            if self.plan.get("dive_case"):
                cmd += ["--dive-case", "on"]
                for a, b in self.plan.get("water", []):
                    cmd += ["--water", f"{float(a):g}-{float(b):g}"]
            code = self._pump(job, cmd)
            done = part / f"{self.insv.stem}.mp4"
            if code != 0 or not done.is_file():
                job.update(state="failed", error=job.get("error") or f"stitching the full-resolution sphere failed (exit code {code})")
                return
            done.replace(self.full)
        if not self.sharp.is_file():
            job.update(stage="playback copy", progress="")
            tmp = part / f"{self.insv.stem}.play.mp4"
            head = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
            if has_vaapi():
                cmd = head + ["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV, "-hwaccel_output_format", "vaapi",
                              "-i", str(self.full), "-vf", f"scale_vaapi=w={SHARP_SIZE[0]}:h={SHARP_SIZE[1]}",
                              "-c:v", "h264_vaapi", "-qp", "29", "-g", "30"]
            else:
                cmd = head + ["-i", str(self.full), "-vf", f"scale={SHARP_SIZE[0]}:{SHARP_SIZE[1]}", "-pix_fmt", "yuv420p",
                              "-c:v", "libx264", "-crf", "26", "-preset", "veryfast", "-g", "30"]
            code = self._pump(job, cmd + ["-an", "-movflags", "+faststart", str(tmp)])
            if code != 0 or not tmp.is_file():
                job.update(state="failed", error=job.get("error") or f"making the playback copy failed (exit code {code})")
                return
            tmp.replace(self.sharp)
        job.update(state="done", progress="", stage="")

    def sharp_status(self) -> dict:
        with self.lock:
            job = self.sharp_job
        out = {"available": self.sharp.is_file(), "full": self.full.is_file(), "state": "idle", "stage": "", "progress": "",
               "error": "", "seconds": 0, "size": list(SHARP_SIZE),
               "minutes": max(1, round(len(self.pts) / 10.0 / 60.0 * 1.2))}
        if job:
            out.update(state=job["state"], stage=job.get("stage", ""), progress=job["progress"], error=job["error"],
                       seconds=round(time.time() - job["started"]))
        return out

    def still(self, t: float, width: int | None = None) -> Path:
        """The sphere at the frame nearest ``t`` as a JPEG at the camera's full resolution: cut from
        the prepared full-resolution sphere when there is one (about a second), else stitched from
        the camera file for that one frame (several seconds)."""
        if not self.can_still:
            raise LookError("full-resolution frames are not available for this clip")
        f = min(len(self.pts) - 1, max(0, _nearest_frame(self.pts, t)))
        w = self.full_size[0] if not width else max(1024, min(self.full_size[0], int(width) // 2 * 2))
        key = (f, w)
        with self.still_lock:
            for k, path in self.stills:
                if k == key and path.is_file():
                    return path
            out = Path(self.still_dir.name) / f"{f}_{w}.jpg"
            # Either way the JPEG holds the sphere's own BT.709 YCbCr, full range; the page undoes
            # the BT.601 matrix a JPEG is read with (the GPU path below cannot convert it).
            if self.full.is_file():
                ss = ["-ss", f"{max(0.0, self.pts[f] - 0.4 / self.fps):.6f}", "-i", str(self.full), "-frames:v", "1"]
                head = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
                done = False
                if has_vaapi():
                    # decode, range expansion and JPEG encoding on the GPU: about a second
                    try:
                        run(head + ["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV, "-hwaccel_output_format", "vaapi"] + ss
                            + ["-vf", f"scale_vaapi=w={w}:h={w // 2}:out_range=full", "-c:v", "mjpeg_vaapi",
                               "-global_quality", "90", "-f", "image2", str(out)])
                        done = out.is_file() and out.stat().st_size > 0
                    except LookError:
                        done = False
                if not done:
                    rng = "full" if _color_range(self.full) == "pc" else "limited"
                    run(head + ss + ["-vf", f"scale={w}:{w // 2}:flags=fast_bilinear:in_range={rng}:out_range=full,"
                                            "format=yuvj420p", "-q:v", "3", "-threads", "4", "-f", "image2", str(out)])
            else:
                sphere_still(self.insv, self.pts[f], out, width=w, matrix="bt709")
            self.stills.append((key, out))
            while len(self.stills) > 8:
                _, old = self.stills.pop(0)
                old.unlink(missing_ok=True)
            return out

    def job_status(self) -> dict:
        with self.lock:
            job = self.job
        if not job:
            return {"state": "idle"}
        return {"state": job["state"], "what": job["what"], "progress": job["progress"],
                "log": job["log"][-14:], "outputs": job["outputs"], "error": job["error"],
                "seconds": round(time.time() - job["started"])}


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
                return self._file(ed.still(float(q.get("t", ["0"])[0]), int(q.get("w", ["0"])[0]) or None), "image/jpeg")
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
                path = ed.save(body.get("shots", []), body.get("name") or None)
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
    also starts stitching the sharp preview (the page switches to it when it is ready)."""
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
#right{background:var(--panel);border-left:1px solid var(--line);overflow-y:auto;overflow-x:hidden;padding:10px}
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
table{border-collapse:collapse;width:100%}
td,th{padding:1px 2px;text-align:left}
th{color:var(--dim);font-weight:500;font-size:11px}
tr.sel td{background:#22324a}
td input[type=number]{width:68px}
td button{padding:1px 6px}
#log{font:11px ui-monospace,monospace;color:var(--dim);white-space:pre-wrap;max-height:150px;overflow:auto;background:#101216;border-radius:5px;padding:6px;margin-top:6px}
#outs a{color:var(--acc);display:block;margin:2px 0}
.dim{color:var(--dim)}
.g{display:grid;grid-template-columns:76px minmax(0,1fr) 60px;gap:6px;align-items:center;margin:2px 0}
.g label{color:var(--dim)}
.g input[type=range]{width:100%;padding:0;margin:0;border:0;background:none;accent-color:var(--acc)}
.g input[type=number]{width:60px}
button.part{border-color:var(--acc);color:var(--acc)}
details summary{color:var(--dim);cursor:pointer;margin:6px 0 4px}
kbd{background:#2a2e36;border:1px solid var(--line);border-radius:3px;padding:0 4px;font:11px ui-monospace,monospace}
</style></head>
<body>
<div id="app">
 <div id="left">
  <div id="stage">
   <canvas id="gl"></canvas>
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
  <h3 id="title">Plan</h3>
  <div class="row"><button id="save" class="pri" title="Ctrl+S">Save plan</button><button id="saveas">Save as...</button><span id="dirty" class="dim"></span></div>
  <h3>Shots</h3>
  <div id="shots"></div>
  <div class="row"><button id="newshot">New shot at playhead</button><button id="delshot">Delete shot</button></div>
  <h3>Selected shot</h3>
  <div class="row"><label>name</label><input type="text" id="sname" style="flex:1;width:auto"></div>
  <div class="row"><label>start</label><input type="number" id="sstart" step="0.01"><button id="sstartp">= playhead</button></div>
  <div class="row"><label>end</label><input type="number" id="send" step="0.01"><button id="sendp">= playhead</button></div>
  <div class="row"><label>move</label><select id="sease"><option value="spline">spline: one continuous move</option><option value="smoothstep">smoothstep: rest at every keyframe</option></select></div>
  <div class="row"><label>curve</label><input type="number" id="scurve" min="0" max="1" step="0.05"><span class="dim">0 straight lines &middot; 1 wide, unstretched</span></div>
  <div class="row"><label>zoom</label><button id="zshot" class="on">shot</button><button id="zclip">whole clip</button></div>
  <h3>Look <span id="lookstate" class="dim" style="text-transform:none;letter-spacing:0"></span></h3>
  <div class="row" id="lookbtns"></div>
  <div id="gr1"></div>
  <details><summary>More: black point, white point, gamma</summary><div id="gr2"></div></details>
  <div class="row"><button id="lookall">Use for all shots</button><button id="before" title="B">Hold: without the look</button></div>
  <h3>Corrections and finish <span class="dim" style="text-transform:none;letter-spacing:0">(seen in a render only)</span></h3>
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
  <h3>Keyframes <span class="dim" style="text-transform:none;letter-spacing:0">(time s, yaw, pitch, field of view)</span></h3>
  <table id="kt"></table>
  <h3>Render</h3>
  <div class="row"><select id="size"><option value="3840x2160">4K (3840x2160)</option><option value="1920x1080" selected>1080p</option><option value="960x540">540p (same speed, small file)</option></select>
   <label><input type="checkbox" id="join" checked> join shots into one film</label></div>
  <div class="row"><button id="rshot" class="pri">Render this shot</button><button id="rall">Render all shots</button><button id="cancel" style="display:none">Cancel</button></div>
  <div id="jstat" class="dim"></div><div id="outs"></div><div id="log" style="display:none"></div>
  <h3>Help</h3>
  <div class="dim">Paused: drag the picture to aim the camera at the playhead (a keyframe is added there); wheel changes the field of view.
   Playing: drag (or use the wheel) to steer - the video keeps running and the view is recorded as keyframes until you let go.
   <kbd>L</kbd> looks around without editing. Drag a diamond on the timeline to retime a keyframe.
   <kbd>Space</kbd> play, <kbd>&larr;</kbd>/<kbd>&rarr;</kbd> frame (with Shift: 1 s), <kbd>[</kbd>/<kbd>]</kbd> keyframes, <kbd>K</kbd> add, <kbd>Del</kbd> remove.
   Look: pick a filter, then move any control by hand (double-click its name to put it back); hold <kbd>B</kbd> to see the picture without the look.
   The preview shows framing, motion and the look; sharpening and everything under "Corrections and finish" only appear in a render.</div>
 </div>
</div>
<video id="v" muted playsinline preload="auto" style="display:none"></video>
<video id="v2" muted playsinline preload="metadata" style="display:none"></video>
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
let stillT = -1, stillLvl = 0, midWant = -1, fullWant = -1, stillTimer = null, fullBusy = false, fullBad = 0, fullSlowSaid = false;
let sharpAvail = false, fullAvail = false, maxTex = 4096;
// a full-resolution frame arrives as a JPEG holding the camera's BT.709 YCbCr; a browser reads a JPEG as BT.601.
// This takes the colours back (column-major: inverse(BT.709 RGB->YCbCr) x (BT.601 RGB->YCbCr)).
const CF_NONE = new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
const CF_STILL = new Float32Array([1.0864, 0.09655, -0.01411, -0.07235, 0.84505, -0.02769, -0.01405, 0.0584, 1.0418]);
const gradeIn = {};
const video = $('v'), v2 = $('v2');

// ---------------------------------------------------------------- keyframe maths (as in look360.shots)
function pchip(ts, vs) {
  const n = ts.length, h = [], d = [], m = new Array(n).fill(0);
  for (let i = 0; i < n - 1; i++) { h.push(Math.max(1e-6, ts[i + 1] - ts[i])); d.push((vs[i + 1] - vs[i]) / h[i]); }
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] > 0) { const w1 = 2 * h[i] + h[i - 1], w2 = h[i] + 2 * h[i - 1]; m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]); }
  }
  return m;
}
function evalKf(kfs, t, ease) {
  const n = kfs.length;
  if (!n) return [0, 0, 100];
  if (t <= kfs[0][0]) return [kfs[0][1], kfs[0][2], kfs[0][3]];
  const spline = ease === 'spline' && n >= 3;
  let tg = null;
  if (spline) { const ts = kfs.map(k => k[0]); tg = [1, 2, 3].map(c => pchip(ts, kfs.map(k => k[c]))); }
  for (let i = 0; i < n - 1; i++) {
    const a = kfs[i], b = kfs[i + 1];
    if (t <= b[0]) {
      const h = Math.max(0.001, b[0] - a[0]), x = (t - a[0]) / h;
      if (!tg) { const u = clamp(x, 0, 1), s = u * u * (3 - 2 * u); return [1, 2, 3].map(c => a[c] + (b[c] - a[c]) * s); }
      const x2 = x * x, x3 = x2 * x, h00 = 2 * x3 - 3 * x2 + 1, h10 = x3 - 2 * x2 + x, h01 = 3 * x2 - 2 * x3, h11 = x3 - x2;
      return [0, 1, 2].map(c => h00 * a[c + 1] + h10 * h * tg[c][i] + h01 * b[c + 1] + h11 * h * tg[c][i + 1]);
    }
  }
  const l = kfs[n - 1];
  return [l[1], l[2], l[3]];
}
function halfWidth(fov, d) { const h = fov * D2R / 2; return d <= 0 ? Math.tan(h) : (d + 1) * Math.sin(h) / (d + Math.cos(h)); }
function maxFov(d) { return d <= 0 ? 150 : 150 + 150 * d; }
function v360(yaw, pitch) {            // view -> world, row-major (r_yaw * r_pitch_up)
  const cy = Math.cos(yaw * D2R), sy = Math.sin(yaw * D2R), cp = Math.cos(pitch * D2R), sp = Math.sin(pitch * D2R);
  return [cy, -sy * sp, sy * cp, 0, cp, sp, -sy, -cy * sp, cy * cp];
}
function mul3(a, b) { const o = new Array(9); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]; return o; }

// ---------------------------------------------------------------- state helpers
const shot = () => shots[sel];
const now = () => video.currentTime || 0;
const frameOf = t => clamp(Math.round(t * S.fps), 0, S.n_frames - 1);
function say(text, ms) { const m = $('msg'); m.textContent = text; m.style.display = 'block'; clearTimeout(say.t); say.t = setTimeout(() => m.style.display = 'none', ms || 2600); }
function snapshot() { return JSON.stringify(shots); }
function pushUndo() { undoStack.push(snapshot()); if (undoStack.length > 200) undoStack.shift(); redoStack = []; setDirty(true); }
function setDirty(d) { dirty = d; $('dirty').textContent = d ? 'unsaved changes' : ''; document.title = (d ? '* ' : '') + S.plan_name + ' - look360 editor'; }
function restore(s) { shots = JSON.parse(s); sel = clamp(sel, 0, shots.length - 1); selK = -1; refresh(); }
function doUndo() { if (!undoStack.length) return; redoStack.push(snapshot()); restore(undoStack.pop()); setDirty(true); }
function doRedo() { if (!redoStack.length) return; undoStack.push(snapshot()); restore(redoStack.pop()); setDirty(true); }
function viewAt(t) {
  const sh = shot();
  let v = sh ? evalKf(sh.keyframes, t, sh.ease) : [0, 0, 100];
  if (rec && rec.sel === sel && !freeLook) return [rec.yaw, rec.pitch, rec.fov];
  if (freeLook) v = [v[0] + look.yaw, clamp(v[1] + look.pitch, -89, 89), clamp(v[2] + look.fov, 20, maxFov(sh ? sh.curve : 0))];
  return v;
}
function keyAt(t, create) {            // index of the keyframe at the playhead; optionally made from the current path
  const sh = shot(); if (!sh) return -1;
  const tol = 0.5 / S.fps;
  let i = sh.keyframes.findIndex(k => Math.abs(k[0] - t) <= tol);
  if (i >= 0 || !create) return i;
  if (t < sh.start - tol || t > sh.end + tol) { say('The playhead is outside this shot: move it inside, or change the shot\'s start / end.'); return -1; }
  const v = evalKf(sh.keyframes, t, sh.ease), k = [+t.toFixed(3), v[0], v[1], v[2]];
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
}
function draw() {
  requestAnimationFrame(draw);
  if (!S || !gl || !prog) return;
  const t = now();
  recTick(t);
  const sh = shot(), v = viewAt(t), d = sh ? sh.curve : 0;
  wantStill();
  const stillOn = pq !== 'std' && video.paused && !video.seeking && stillT >= 0 && Math.abs(video.currentTime - stillT) < 1e-4;
  if (video.readyState >= 2 && !stillOn && (!video.paused || video.seeking || needUpload > 0 || !haveFrame)) {
    // a paused picture is uploaded once, not sixty times a second (it matters with the sharp preview)
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
    try { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video); haveFrame = true; if (needUpload > 0) needUpload--; } catch (e) { /* frame not ready */ }
  }
  const f = frameOf(t), R = rot ? rot.subarray(f * 9, f * 9 + 9) : [1, 0, 0, 0, 1, 0, 0, 0, 1];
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
    `\nyaw ${v[0].toFixed(1)}   pitch ${v[1].toFixed(1)}   fov ${v[2].toFixed(1)}` + (sh ? `   look ${showBefore ? 'off (held)' : lookLabel(sh)}` : '') + (video.paused && fullOK() ? (stillOn && stillLvl >= 2 ? '   full-resolution frame' : '   (full-resolution frame coming)') : '') +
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
  const sh = shot(), v = viewAt(now()), s = degPerPx(v[2], sh.curve), dx = e.clientX - drag.x, dy = e.clientY - drag.y;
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
  if (freeLook) { const v = viewAt(now()); look.fov += clamp(v[2] * f, 20, maxFov(sh.curve)) - v[2]; return; }
  if (!video.paused) {                 // playing: zoom is steered like the aim
    if (!startRec()) return;
    rec.fov = clamp(rec.fov * f, 20, maxFov(sh.curve)); rec.moved = true; rec.wheelUntil = performance.now() + 600; return;
  }
  const before = snapshot(), k = keyAt(now(), true); if (k < 0) return;
  if (performance.now() - lastWheelUndo > 800) { undoStack.push(before); redoStack = []; }
  lastWheelUndo = performance.now(); setDirty(true);
  video.pause(); selK = k; sh.keyframes[k][3] = clamp(sh.keyframes[k][3] * f, 20, maxFov(sh.curve)); buildKeyTable();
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
  rec = {before: snapshot(), sel, t0: t, yaw: v[0], pitch: v[1], fov: v[2], samples: [[t, v[0], v[1], v[2]]],
         orig: sh.keyframes.map(k => k.slice()), ease: sh.ease, moved: false, pointer: false, wheelUntil: 0};
  $('mode').textContent = 'steering: the view is recorded until you let go'; $('mode').style.display = 'block';
  return true;
}
function recTick(t) {
  if (!rec) return;
  const sh = shots[rec.sel], last = rec.samples[rec.samples.length - 1];
  if (!sh || rec.sel !== sel || video.paused || video.seeking || t < last[0] - 0.05 || t >= sh.end) { finishRec(); return; }
  if (t - last[0] >= 0.2) rec.samples.push([t, rec.yaw, rec.pitch, rec.fov]);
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
  if (t1 - last[0] > 0.03) r.samples.push([t1, r.yaw, r.pitch, r.fov]); else { last[1] = r.yaw; last[2] = r.pitch; last[3] = r.fov; }
  const end = r.samples[r.samples.length - 1][0], was = evalKf(r.orig, end, r.ease);
  const eps = 0.5 / S.fps, carry = $('carry').checked, mx = maxFov(sh.curve);
  const head = r.orig.filter(k => k[0] < r.t0 - eps);
  let tail = r.orig.filter(k => k[0] > end + (carry ? eps : 0.75));
  if (carry) tail = tail.map(k => [k[0], k[1] + (r.yaw - was[0]), clamp(k[2] + (r.pitch - was[1]), -89, 89), clamp(k[3] * r.fov / was[2], 20, mx)]);
  const mid = thinSamples(r.samples).map(k => [+k[0].toFixed(3), k[1], k[2], k[3]]);
  undoStack.push(r.before); if (undoStack.length > 200) undoStack.shift(); redoStack = []; setDirty(true);
  sh.keyframes = head.concat(mid, tail); selK = -1; refresh();
  if (sh.ease !== 'spline' && mid.length > 2) say('Steered path saved. This shot rests at every keyframe ("smoothstep"): set "move" to spline for one fluid move.', 6000);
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
    const b = document.createElement('small'); b.textContent = `${sh.start.toFixed(1)}-${sh.end.toFixed(1)} s, ${sh.keyframes.length} keys`;
    d.append(a, b); d.onclick = () => { sel = i; selK = -1; refresh(); const t = now(); if (t < sh.start || t > sh.end) seek(sh.start); };
    box.append(d);
  });
}
function buildShotForm() {
  const sh = shot(); if (!sh) return;
  $('sname').value = sh.name; $('sstart').value = sh.start; $('send').value = sh.end; $('sease').value = sh.ease; $('scurve').value = sh.curve;
}
function updateKeyRow(i) {
  const row = $('kt').rows[i + 1], k = shot().keyframes[i]; if (!row || !k) return;
  const ins = row.querySelectorAll('input'); [k[0].toFixed(2), k[1].toFixed(1), k[2].toFixed(1), k[3].toFixed(1)].forEach((v, j) => { if (document.activeElement !== ins[j]) ins[j].value = v; });
}
function buildKeyTable() {
  const tb = $('kt'), sh = shot(); tb.innerHTML = '';
  if (!sh) return;
  const head = tb.insertRow(); ['time', 'yaw', 'pitch', 'fov', ''].forEach(t => { const th = document.createElement('th'); th.textContent = t; head.append(th); });
  sh.keyframes.forEach((k, i) => {
    const r = tb.insertRow(); if (i === selK) r.className = 'sel';
    [[0, 0.01, 2], [1, 0.5, 1], [2, 0.5, 1], [3, 1, 1]].forEach(([c, step, dp]) => {
      const inp = document.createElement('input'); inp.type = 'number'; inp.step = step; inp.value = k[c].toFixed(dp);
      inp.onfocus = () => { selK = i; [...tb.rows].forEach((x, j) => x.className = j === i + 1 ? 'sel' : ''); };
      inp.onchange = () => {
        let v = parseFloat(inp.value); if (!isFinite(v)) { inp.value = k[c].toFixed(dp); return; }
        pushUndo();
        if (c === 0) v = clamp(v, 0, S.duration); if (c === 2) v = clamp(v, -89, 89); if (c === 3) v = clamp(v, 20, maxFov(sh.curve));
        k[c] = v;
        if (c === 0) { sh.keyframes.sort((a, b) => a[0] - b[0]); selK = sh.keyframes.indexOf(k); seek(k[0]); }
        refresh();
      };
      r.insertCell().append(inp);
    });
    const go = document.createElement('button'); go.textContent = 'go'; go.title = 'move the playhead here'; go.onclick = () => { selK = i; video.pause(); seek(k[0]); buildKeyTable(); };
    const del = document.createElement('button'); del.textContent = 'x'; del.title = 'delete this keyframe'; del.onclick = () => removeKey(i);
    const cell = r.insertCell(); cell.style.whiteSpace = 'nowrap'; cell.append(go, ' ', del);
  });
}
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

function refresh() { buildShots(); buildShotForm(); buildLook(); buildFx(); buildKeyTable(); $('zshot').className = zoomShot ? 'on' : ''; $('zclip').className = zoomShot ? '' : 'on'; }
function shotField(fn) { return () => { const sh = shot(); if (!sh) return; pushUndo(); fn(sh); refresh(); }; }
$('sname').onchange = shotField(sh => { sh.name = $('sname').value.trim() || sh.name; });
$('sstart').onchange = shotField(sh => { sh.start = clamp(parseFloat($('sstart').value) || 0, 0, sh.end - 0.1); });
$('send').onchange = shotField(sh => { sh.end = clamp(parseFloat($('send').value) || 0, sh.start + 0.1, S.duration); });
$('sstartp').onclick = shotField(sh => { sh.start = +clamp(now(), 0, sh.end - 0.1).toFixed(3); });
$('sendp').onclick = shotField(sh => { sh.end = +clamp(now(), sh.start + 0.1, S.duration).toFixed(3); });
$('sease').onchange = shotField(sh => { sh.ease = $('sease').value; });
$('scurve').onchange = shotField(sh => { sh.curve = clamp(parseFloat($('scurve').value) || 0, 0, 1); sh.keyframes.forEach(k => k[3] = clamp(k[3], 20, maxFov(sh.curve))); });
$('zshot').onclick = () => { zoomShot = true; refresh(); };
$('zclip').onclick = () => { zoomShot = false; refresh(); };
$('newshot').onclick = () => {
  const t = now(), v = viewAt(t), cur = shot();
  const next = shots.map(s => s.start).filter(s => s > t + 0.2).sort((a, b) => a - b)[0];
  const end = +Math.min(S.duration, next !== undefined ? next : t + 10, t + 30).toFixed(3);
  if (end - t < 0.5) { say('Not enough room after the playhead for a new shot.'); return; }
  pushUndo();
  shots.push({src: null, name: `shot_${shots.length + 1}`, start: +t.toFixed(3), end, ease: cur ? cur.ease : 'spline', curve: cur ? cur.curve : 1,
              look: cur ? cur.look : '', grade: Object.assign({}, cur ? cur.grade : S.looks.original.values),
              fx: Object.assign({}, cur && cur.fx ? cur.fx : S.fx_default),
              keyframes: [[+t.toFixed(3), v[0], v[1], v[2]], [end, v[0], v[1], v[2]]]});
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
$('rate').onchange = () => { video.playbackRate = parseFloat($('rate').value); };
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
    const j = await api('/api/save', {shots, name: name || null});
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
  $('pq').value = kind; stillT = -1; stillLvl = 0; midWant = fullWant = -1; needUpload = 3;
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
function wantStill() {
  if (pq === 'std' || !haveFrame) return;
  const t = video.currentTime;
  if (!video.paused || video.seeking) { stillT = -1; stillLvl = 0; midWant = fullWant = -1; clearTimeout(stillTimer); stillTimer = null; return; }
  if (stillT >= 0 && Math.abs(t - stillT) > 1e-4) { stillT = -1; stillLvl = 0; }
  if (stillTimer) return;
  const mid = midOK() && stillLvl < 1 && Math.abs(t - midWant) > 1e-4;
  const full = fullOK() && stillLvl < 2 && !fullBusy && Math.abs(t - fullWant) > 1e-4;
  if (!mid && !full) return;
  stillTimer = setTimeout(() => {
    stillTimer = null;
    if (!video.paused || video.seeking || Math.abs(video.currentTime - t) > 1e-4) return;
    if (mid) {
      midWant = t; if (v2.getAttribute('src') !== SRC_SHARP) v2.src = SRC_SHARP;
      if (v2.readyState >= 1) v2.currentTime = t; else v2.addEventListener('loadedmetadata', () => { if (midWant >= 0) v2.currentTime = midWant; }, {once: true});
    }
    if (full) { fullWant = t; loadFull(t); }
  }, 250);
}
function putStill(source, t, lvl) {
  if (pq === 'std' || !gl || !video.paused || video.seeking || Math.abs(video.currentTime - t) > 0.02 || stillLvl >= lvl) return;
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex);
  try { gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source); stillT = video.currentTime; stillLvl = lvl; } catch (e) { /* frame not ready */ }
}
v2.addEventListener('seeked', () => putStill(v2, v2.currentTime, 1));
function loadFull(t) {
  fullBusy = true; const img = new Image(), t0 = performance.now();
  const done = ok => {
    fullBusy = false;
    if (!ok) { if (++fullBad >= 2) say('Full-resolution frames could not be made for this clip; the preview stays as it is.', 8000); return; }
    fullBad = 0; putStill(img, t, 2);
    if (!fullAvail && !fullSlowSaid && performance.now() - t0 > 5000) {
      fullSlowSaid = true;
      say('Full-resolution frames are stitched from the camera file one at a time for now. Choosing "sharp playback as well" in the preview menu prepares the clip once; after that they appear at once.', 12000);
    }
  };
  img.onload = () => { if (img.decode) img.decode().then(() => done(true), () => done(true)); else done(true); };
  img.onerror = () => done(false);
  img.src = `/api/still?t=${t.toFixed(4)}&w=${Math.min(S.still.w, maxTex)}`;
}
function sharpNote(st) {
  sharpAvail = st.available; fullAvail = st.full;
  $('pq').options[2].textContent = 'preview: sharp playback as well' + (st.available ? '' : ' (prepare the clip first)');
  $('pqstat').textContent = st.state === 'running' ? `preparing the sharp preview: ${st.stage}` + (st.progress ? ' ' + st.progress.replace(/^.*?(\d+%).*$/, '$1') : '') + ` (${Math.round(st.seconds / 60)} of about ${st.minutes} min)`
    : (st.state === 'failed' ? 'sharp preview failed: ' + st.error : '');
}
function pollSharp() {
  clearInterval(sharpPoll);
  const tick = async () => {
    try {
      const st = await api('/api/sharp'); sharpNote(st);
      if (st.available && st.full) { clearInterval(sharpPoll); if (pqWant) { setSource(pqWant); pqWant = null; say('The sharp preview is ready.'); } }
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
      if (!confirm(`Prepare this clip for a sharp preview?\n\nThe whole clip is stitched once from the camera file at full resolution (${S.still.w}x${S.still.h}) and a ${st.size[0]}x${st.size[1]} copy is made for playback: about ${st.minutes} minutes or more, and roughly 10 MB of disk per second of clip. You can keep editing meanwhile; afterwards paused frames appear at full resolution within a second or two.`)) return;
      await api('/api/sharp', {});
    }
    pqWant = kind; pollSharp();
  } catch (e) { $('pq').value = pq; say('Sharp preview: ' + e.message, 6000); }
};
['seeked', 'loadeddata', 'canplay'].forEach(n => video.addEventListener(n, () => { needUpload = 3; }));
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
  s.textContent = `${j.state}: ${j.what}, ${j.seconds} s` + (j.error ? ' - ' + j.error : ''); $('jstat').append(s);
  const log = $('log'); log.style.display = 'block'; log.textContent = (j.log || []).join('\n') + (j.progress ? '\n' + j.progress : ''); log.scrollTop = log.scrollHeight;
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
  if (gl) mkTargets();
  buildGradeUI();
  const buf = await (await fetch('/api/rotations')).arrayBuffer(); rot = new Float32Array(buf);
  if (!S.has_gyro) say('This clip has no gyro track: the preview is in camera coordinates.', 6000);
  let want = null; try { want = localStorage.getItem('look360.pq'); } catch (e) { /* private window */ }
  sharpNote(S.sharp); if (gl) maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  pq = ['std', 'pause', 'sharp'].includes(want) ? want : 'pause';
  if (pq === 'sharp' && !S.sharp.available) pq = 'pause';
  if (pq === 'pause' && !S.still.available) pq = 'std';
  $('pq').value = pq;
  if (S.sharp.state === 'running') pollSharp();
  video.src = pq === 'sharp' ? SRC_SHARP : SRC_STD;
  video.addEventListener('loadedmetadata', () => { const sh = shot(); seek(sh ? sh.start : 0); }, {once: true});
  fitCanvas(); refresh(); pollJob(); draw();
}
start().catch(e => say('Could not start the editor: ' + e.message, 60000));
</script>
</body></html>
"""
