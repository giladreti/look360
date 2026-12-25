"""Shots, edit plans (JSON), and reframing an equirect video to flat clips.

Shot spec string (for one-off CLI use)::

    START-END:YAW[:PITCH[:FOV]][|name]

``YAW``/``PITCH`` accept ``A>B`` for a linear pan/tilt across the clip::

    12-25:90                 static clip, 12s..25s, looking at yaw 90
    12-25:0>60:-5            pan from yaw 0 to 60, pitched 5 degrees down
    0-8:0:10:70              looking 10 degrees up through a 70 degree lens

The same data lives in an agent-editable plan file::

    {"source": "clip.mp4",
     "master": "masters/clip.mp4",
     "insv": "DCIM/Camera01/clip.insv",
     "coord_frame": "world",
     "shots": [{"name": "harbour", "start": 3.0, "end": 9.5,
                "yaw": [12, 48], "pitch": [0, 0], "fov": 78}]}

When an Insta360 ``.insv`` IMU track is available (auto-discovered or passed
via ``insv``), ``reframe()`` performs true 3D ``SO(3)`` FlowState gyro
stabilization and gravity horizon leveling directly inside ``ffmpeg v360`` in
a single GPU-accelerated pass — with zero 2D perspective warping, zero edge
wobble, and zero black-border cropping.
"""
from __future__ import annotations

import functools
import os
from fractions import Fraction
import json
import math
import re
import shutil
import tempfile
import threading
import dataclasses
from dataclasses import dataclass
from pathlib import Path

from .gyro import (
    RS_AXIS,
    RS_OFFSET_BY_CAMERA, RS_OFFSET_MS,
    RS_REAR_FLIP,
    RS_SAMPLES,
    RS_SIGN,
    Mat3,
    build_flowstate_rotations,
    cam_to_world,
    find_insv,
    keyframe_seek_plan as _keyframe_seek_plan,
    matmul,
    nearest_frame as _nearest_frame,
    parse_insv_imu,
    rolling_shutter_vectors,
    v360_matrix,
    video_frame_index,
    world_to_v360,
)
from .lensguard import guard_mode
from .calib import _dive_case_on, parse_insv_calibration, seam_base
from .media import MediaInfo, inspect
from .fog import estimate_fog_tables
from .lensfix import LensFix, denoise_strength, measure_flicker, measure_noise, measure_texture
from .seamlens import aligned
from .mctf import Finish, denoise_value, mctf_graph
from .stitch import (DEFAULT_DIVE_AIR_FOV, DEFAULT_DIVE_WATER_CUBIC, DEFAULT_DIVE_WATER_FOV, PROXY_SIZE,
                     DiveSpec, RollingShutter, _color_range, dive_fill_taps, dive_filter_graph, encoder,
                     flow_filter_graph, pick_encoder, run_gpu_ffmpeg, stitch_one, v_fov, view_half_width)
from .util import (
    VAAPI_DEV,
    LookError,
    even,
    ffprobe,
    has_opencl,
    has_vaapi,
    hwaccel_input_args,
    parse_time,
    resolve_aspect_size,
    run,
    run_progress,
    stage_progress,
    wrap_deg,
)


# How the camera gets from one keyframe to the next:
TRANSITIONS = ("spline",        # one continuous move through the keyframes (monotone cubic, no overshoot)
               "smoothstep",    # ease out of this keyframe and into the next (at rest at both)
               "linear",        # constant speed
               "ease-in",       # start slowly, arrive at full speed
               "ease-out",      # leave at full speed, arrive slowly
               "hold")          # stay here, then cut to the next keyframe
_TRANSITION_ALIASES = {"smooth": "smoothstep", "ease": "smoothstep", "ease-in-out": "smoothstep", "easeinout": "smoothstep",
                       "in": "ease-in", "easein": "ease-in", "out": "ease-out", "easeout": "ease-out",
                       "step": "hold", "cut": "hold", "line": "linear"}


def transition_name(name) -> str:
    key = str(name).strip().lower().replace("_", "-").replace(" ", "-")
    key = _TRANSITION_ALIASES.get(key, key)
    if key not in TRANSITIONS:
        raise LookError(f"unknown transition '{name}' (available: {', '.join(TRANSITIONS)})")
    return key


SPEED_MIN, SPEED_MAX = 0.5, 20.0         # playback speed of a shot or of one keyframe interval


def speed_value(value) -> float:
    """A playback speed from a plan (``1`` = as shot, ``4`` = four times faster, ``0.5`` = half speed),
    kept in steps of 0.1."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise LookError(f"invalid speed {value!r} (expected {SPEED_MIN:g} ... {SPEED_MAX:g})") from None
    if not SPEED_MIN - 1e-9 <= v <= SPEED_MAX + 1e-9:
        raise LookError(f"invalid speed {v:g} (expected {SPEED_MIN:g} ... {SPEED_MAX:g})")
    return round(v, 1)


def clean_cuts(value, start: float, end: float, what: str = "shot") -> list[tuple[float, float]]:
    """A shot's ``"cuts"`` -- stretches of the clip, ``[[from, to], ...]`` in seconds, that are left out
    of the shot -- in order, apart from each other and inside ``start .. end``.  The shot is rendered
    as one clip without them (:func:`shot_parts`).  Raises when they leave nothing of the shot."""
    if value is None or value is False or value == []:
        return []
    if not isinstance(value, (list, tuple)):
        raise LookError(f"{what}: \"cuts\" is a list of [from, to] stretches in seconds, got {value!r}")
    spans = []
    for c in value:
        try:
            a, b = parse_time(c[0]), parse_time(c[1])
            if len(c) != 2 or not (a == a and b == b):
                raise ValueError
        except (TypeError, ValueError, IndexError, KeyError):
            raise LookError(f"{what}: a cut is [from, to] in seconds of the clip, got {c!r}") from None
        if b < a:
            raise LookError(f"{what}: the cut {c!r} ends before it begins")
        a, b = max(a, start), min(b, end)
        if b - a > 1e-6:
            spans.append((a, b))
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    if out and out[0][0] <= start + 1e-6 and out[0][1] >= end - 1e-6:
        raise LookError(f"{what}: its cuts leave nothing of it")
    return out


@dataclass
class Shot:
    start: float
    end: float
    yaw0: float = 0.0
    yaw1: float = 0.0
    pitch0: float = 0.0
    pitch1: float = 0.0
    fov0: float = 90.0
    fov1: float = 90.0
    name: str = ""
    note: str = ""
    score: float | None = None
    keyframes: list[tuple[float, float, float, float]] | None = None  # [(t, yaw, pitch, fov), ...]
    stabilize: bool = True
    smoothing: int = 25
    coord_frame: str = "camera"  # "camera" | "world" (gravity-leveled FlowState world)
    horizon_lock: bool = True
    ease: str = "smoothstep"     # "smoothstep" (ease to rest at every keyframe) | "spline" (one continuous move)
    transitions: list[str] | None = None     # per keyframe, how the camera gets from it to the next (TRANSITIONS)
    curve: float = 0.0           # view projection: 0 rectilinear ... 1 stereographic (direct renders only)
    curves: list[float] | None = None    # the projection per keyframe, when it changes within the shot
    speed: float = 1.0                   # playback speed of the whole shot (direct renders only)
    speeds: list[float] | None = None    # per keyframe: the speed from it to the next, where it changes
    lens_guard: str | None = None
    cuts: list[tuple[float, float]] | None = None    # stretches of the clip left out of the shot (direct renders only)
    parallax: bool | str | None = None

    @property
    def fov(self) -> float:
        return self.fov0

    @property
    def easing(self):
        """What the keyframe evaluator takes: the shot's one easing, or the transition of every segment."""
        return tuple(self.transitions) if self.transitions else self.ease

    @property
    def dur(self) -> float:
        return max(0.1, self.end - self.start)

    @property
    def retimed(self) -> bool:
        """Whether any part of the shot plays faster or slower than it was shot."""
        return any(abs(v - 1.0) > 1e-6 for v in (self.speeds or [self.speed]))

    @property
    def pans(self) -> bool:
        return (bool(self.keyframes)
                or abs(self.yaw1 - self.yaw0) > 0.05
                or abs(self.pitch1 - self.pitch0) > 0.05
                or abs(self.fov1 - self.fov0) > 0.05)

    def label(self) -> str:
        cut = f"{len(self.cuts)} cut{'s' if len(self.cuts) > 1 else ''}" if self.cuts else ""
        if self.keyframes:
            return (f"{self.name or 'path'}  {self.start:.2f}-{self.end:.2f}s  "
                    f"({len(self.keyframes)} keyframes, {self.coord_frame}{', ' + cut if cut else ''})")
        bits = [f"{self.start:.2f}-{self.end:.2f}s",
                f"yaw {self.yaw0:g}" + (f"->{self.yaw1:g}" if abs(self.yaw1 - self.yaw0) > 0.05 else ""),
                f"pitch {self.pitch0:g}" + (f"->{self.pitch1:g}" if abs(self.pitch1 - self.pitch0) > 0.05 else ""),
                f"fov {self.fov0:g}" + (f"->{self.fov1:g}" if abs(self.fov1 - self.fov0) > 0.05 else "")]
        if self.name:
            bits.insert(0, self.name)
        if cut:
            bits.append(cut)
        return "  ".join(bits)

    def to_dict(self) -> dict:
        d: dict = {"name": self.name, "start": round(self.start, 3),
                   "end": round(self.end, 3), "yaw": [self.yaw0, self.yaw1],
                   "pitch": [self.pitch0, self.pitch1],
                   "fov": [self.fov0, self.fov1] if abs(self.fov1 - self.fov0) > 0.05 else self.fov0}
        if self.keyframes:
            d["keyframes"] = [[round(t, 3), round(y, 2), round(p, 2), round(f, 2)]
                              for t, y, p, f in self.keyframes]
            if self.curves:
                d["keyframes"] = [k + [round(c, 3)] for k, c in zip(d["keyframes"], self.curves)]
        if self.coord_frame != "camera":
            d["coord_frame"] = self.coord_frame
        if not self.horizon_lock:
            d["horizon_lock"] = False
        if self.ease != "smoothstep":
            d["ease"] = self.ease
        if self.transitions:
            d["transitions"] = list(self.transitions)
        if self.curve > 0.0:
            d["curve"] = round(self.curve, 3)
        if self.speeds:
            d["speeds"] = [round(v, 1) for v in self.speeds]
        elif abs(self.speed - 1.0) > 1e-6:
            d["speed"] = round(self.speed, 1)
        if self.parallax is not None:
            d["parallax"] = self.parallax
        if self.lens_guard is not None:
            d["lens_guard"] = self.lens_guard
        if self.cuts:
            d["cuts"] = [[round(a, 3), round(b, 3)] for a, b in self.cuts]
        if self.note:
            d["note"] = self.note
        if self.score is not None:
            d["score"] = round(self.score, 4)
        if not self.stabilize:
            d["stabilize"] = False
        return d

    @classmethod
    def from_dict(cls, d: dict, *, default_coord_frame: str = "camera",
                  default_ease: str = "smoothstep", default_curve: float = 0.0,
                  default_speed: float = 1.0) -> "Shot":
        def pair(v, default=0.0):
            if isinstance(v, (list, tuple)):
                return (float(v[0]), float(v[-1])) if v else (default, default)
            return float(v if v is not None else default), float(v if v is not None else default)

        if "start" not in d or "end" not in d:
            raise LookError(f"shot needs start and end: {d}")
        y0, y1 = pair(d.get("yaw"), 0.0)
        p0, p1 = pair(d.get("pitch"), 0.0)
        f0, f1 = pair(d.get("fov"), 90.0)
        kfs = None
        if d.get("keyframes"):
            kfs = [(float(k[0]), float(k[1]), float(k[2]),
                    float(k[3]) if len(k) > 3 else f0)
                   for k in d["keyframes"]]
            y0, p0, f0 = kfs[0][1], kfs[0][2], kfs[0][3]
            y1, p1, f1 = kfs[-1][1], kfs[-1][2], kfs[-1][3]
        coord = str(d.get("coord_frame", default_coord_frame)).lower()
        if coord not in ("camera", "world"):
            raise LookError(f"invalid coord_frame '{coord}' (expected 'camera' or 'world')")
        ease = str(d.get("ease", default_ease)).lower()
        if ease not in ("smoothstep", "spline"):
            raise LookError(f"invalid ease '{ease}' (expected 'smoothstep' or 'spline')")
        # "transitions": how the camera gets from each keyframe to the next, where that differs within the shot
        transitions = None
        if kfs and isinstance(d.get("transitions"), (list, tuple)):
            transitions = [transition_name(x) if x else ease for x in d["transitions"]][:len(kfs)]
            transitions += [ease] * (len(kfs) - len(transitions))
            if len(set(transitions[:-1] or transitions)) == 1 and transitions[0] in ("smoothstep", "spline"):
                ease, transitions = transitions[0], None        # the same everywhere: a plain shot easing
        curve = float(d.get("curve", default_curve) or 0.0)
        if not 0.0 <= curve <= 1.0:
            raise LookError(f"invalid curve {curve:g} (expected 0 = rectilinear ... 1 = stereographic)")
        # a fifth number in a keyframe is the projection at that keyframe; it is blended in between
        curves = None
        if d.get("keyframes") and any(len(k) > 4 for k in d["keyframes"]):
            curves = [float(k[4]) if len(k) > 4 else curve for k in d["keyframes"]]
            if any(not 0.0 <= c <= 1.0 for c in curves):
                raise LookError("invalid keyframe curve (expected 0 = rectilinear ... 1 = stereographic)")
            if max(curves) - min(curves) < 1e-6:
                curve, curves = curves[0], None                 # the same everywhere: a plain shot curve
        # "speed": how fast the shot plays; "speeds": the same per keyframe interval
        speed = speed_value(d.get("speed", default_speed) or 1.0)
        speeds = None
        if kfs and isinstance(d.get("speeds"), (list, tuple)):
            speeds = [speed_value(x) if x else speed for x in d["speeds"]][:len(kfs)]
            speeds += [speeds[-1] if speeds else speed] * (len(kfs) - len(speeds))
            if len(set(speeds[:-1] or speeds)) == 1:
                speed, speeds = speeds[0], None                 # the same everywhere: a plain shot speed
        # "cuts": stretches of the clip that are left out of the shot (it is still rendered as one clip)
        cuts = clean_cuts(d.get("cuts"), float(d["start"]), float(d["end"]),
                          f"shot '{d.get('name') or d['start']}'") or None
        return cls(start=float(d["start"]), end=float(d["end"]),
                   yaw0=y0, yaw1=y1, pitch0=p0, pitch1=p1, fov0=f0, fov1=f1,
                   name=str(d.get("name", "")), note=str(d.get("note", "")),
                   score=d.get("score"), keyframes=kfs,
                   stabilize=bool(d.get("stabilize", True)),
                   smoothing=int(d.get("smoothing", 25)),
                   coord_frame=coord,
                   horizon_lock=bool(d.get("horizon_lock", True)),
                   ease=ease, transitions=transitions, curve=curve, curves=curves,
                   speed=speed, speeds=speeds, cuts=cuts, parallax=d.get("parallax"),
                   lens_guard=guard_mode(d["lens_guard"]) if "lens_guard" in d else None)

    @property
    def safe_name(self) -> str:
        return safe_name(self.name) if self.name else \
            f"t{self.start:06.2f}-{self.end:06.2f}_y{self.yaw0:g}_{self.pitch0:g}_f{self.fov:g}"


def _angle_expr(s: str) -> tuple[float, float]:
    if ">" in s:
        a, b = s.split(">", 1)
        return parse_time(a), parse_time(b)
    v = parse_time(s)
    return v, v


def parse_shot(spec: str) -> Shot:
    fields = str(spec).split(":")
    if len(fields) < 2:
        raise LookError(f"shot spec needs at least START-END:YAW, got '{spec}'")
    rng = fields[0]
    a, b = rng.split("-", 1) if "-" in rng else (rng, rng)
    start, end = parse_time(a), parse_time(b)
    if end <= start:
        raise LookError(f"shot end must be after start: '{spec}'")
    yaw0, yaw1 = _angle_expr(fields[1])
    pitch0 = pitch1 = 0.0
    if len(fields) > 2 and fields[2].strip():
        pitch0, pitch1 = _angle_expr(fields[2])
    fov0 = fov1 = 90.0
    if len(fields) > 3 and fields[3].strip():
        fov0, fov1 = _angle_expr(fields[3])
    return Shot(start=start, end=end, yaw0=yaw0, yaw1=yaw1,
                pitch0=pitch0, pitch1=pitch1, fov0=fov0, fov1=fov1)


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", s).strip("-") or "clip"


# ---------------------------------------------------------------- plans

def load_plan(path: Path) -> dict:
    try:
        plan = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise LookError(f"cannot read plan {path}: {e}") from e
    if isinstance(plan, dict) and plan.get("photo") and "shots" not in plan:
        raise LookError(f"{path} is the plan of a photo: its pictures are drawn by the editor's photo page "
                        f"(look360 edit {plan['photo']}), not rendered")
    if "shots" not in plan or not isinstance(plan["shots"], list):
        raise LookError(f"plan {path} has no 'shots' list")
    return plan


def save_plan(path: Path, plan: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2))
    return path


def plan_shots(plan: dict) -> list[Shot]:
    default_cf = str(plan.get("coord_frame", "camera")).lower()
    default_ease = str(plan.get("ease", "smoothstep")).lower()
    defaults = {k: plan[k] for k in ("lens_guard", "parallax") if k in plan}
    return [Shot.from_dict({**defaults, **d}, default_coord_frame=default_cf, default_ease=default_ease,
                           default_curve=float(plan.get("curve", 0.0) or 0.0),
                           default_speed=speed_value(plan.get("speed", 1.0) or 1.0))
            for d in plan["shots"]]


# ---------------------------------------------------------------- cuts

PART_MIN_FRAMES = 2      # a kept piece shorter than this goes with the cuts around it (the renderer wants two frames)


def shot_parts(shot: Shot, pts) -> list[tuple[int, int]]:
    """The frames of a shot that are kept: runs ``[(a, b)]`` of frames ``a .. b-1`` of the clip, in
    order -- the shot's own frames less its ``"cuts"``.  A cut ``[t0, t1]`` takes out the frames from
    the one at ``t0`` up to, not including, the one at ``t1``: the frame at ``t1`` is where the picture
    comes back.  A shot without cuts is one run."""
    f_start = _nearest_frame(pts, shot.start)
    f_end = max(f_start + 2, min(len(pts), _nearest_frame(pts, shot.end) + 1))
    parts: list[tuple[int, int]] = []
    a = f_start
    for t0, t1 in shot.cuts or []:
        c0 = max(a, min(f_end, _nearest_frame(pts, t0)))
        c1 = f_end if t1 >= shot.end - 1e-6 else max(c0, min(f_end, _nearest_frame(pts, t1)))
        if c0 - a >= PART_MIN_FRAMES:
            parts.append((a, c0))
        a = max(a, c1)
    if f_end - a >= PART_MIN_FRAMES:
        parts.append((a, f_end))
    if not parts:
        raise LookError(f"shot '{shot.name or shot.label()}': its cuts leave nothing of it")
    return parts


def parse_span(spec) -> tuple[float, float]:
    """``'12.5-20'`` | ``'1:02-1:30'`` -> ``(from, to)`` in seconds."""
    a, sep, b = str(spec).partition("-")
    try:
        if not sep:
            raise ValueError
        t0, t1 = parse_time(a), parse_time(b)
    except ValueError:
        raise LookError(f"a stretch of the clip is FROM-TO in seconds or m:ss (12.5-20, 1:02-1:30), got '{spec}'") from None
    if t1 <= t0:
        raise LookError(f"the stretch '{spec}' ends before it begins")
    return t0, t1


def trim_plan(plan: dict, cuts=(), keeps=()) -> tuple[dict, list[str]]:
    """The plan with stretches of the clip left out of every shot they fall into (``cuts``:
    ``[(from, to), ...]``), or with only the stretches in ``keeps`` left of its shots -- on top of the
    cuts the shots carry themselves.  Returns the new plan and the names of the shots nothing is left
    of, which are dropped (``look360 render --cut / --keep``)."""
    cuts, keeps = sorted(cuts), sorted(keeps)
    if not cuts and not keeps:
        return plan, []
    shots, gone = [], []
    for i, raw in enumerate(plan.get("shots", [])):
        if not isinstance(raw, dict) or "start" not in raw or "end" not in raw:
            shots.append(raw)
            continue
        start, end = float(raw["start"]), float(raw["end"])
        extra = [c for c in cuts if c[1] > start and c[0] < end]
        if keeps:                                           # everything between the kept stretches goes
            at = start
            for k0, k1 in keeps:
                if k0 > at:
                    extra.append((at, min(k0, end)))
                at = max(at, k1)
            if at < end:
                extra.append((at, end))
            extra = [c for c in extra if c[1] > c[0]]
        own = clean_cuts(raw.get("cuts"), start, end, f"shot '{raw.get('name') or i + 1}'")
        try:
            both = clean_cuts([list(c) for c in own + extra], start, end)
        except LookError:
            gone.append(str(raw.get("name") or f"shot {i + 1}"))
            continue
        new = {k: v for k, v in raw.items() if k != "cuts"}
        if both:
            new["cuts"] = [[round(a, 3), round(b, 3)] for a, b in both]
        shots.append(new)
    if not shots:
        raise LookError("nothing of the plan's shots is left")
    return {**plan, "shots": shots}, gone


# ---------------------------------------------------------------- reframe

def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return u * u * (3.0 - 2.0 * u)


def _pchip_tangents(ts: list[float], vs: list[float]) -> list[float]:
    """Monotone cubic (Fritsch-Carlson) tangents: C1 through every keyframe, never overshooting
    one, at rest at both ends of the path and wherever the motion reverses."""
    n = len(ts)
    h = [max(1e-6, ts[i + 1] - ts[i]) for i in range(n - 1)]
    d = [(vs[i + 1] - vs[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    for i in range(1, n - 1):
        if d[i - 1] * d[i] > 0.0:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    return m


@functools.lru_cache(maxsize=64)
def _spline_tangents(kfs: tuple[tuple[float, float, float, float], ...]) -> tuple[list[float], ...]:
    ts = [k[0] for k in kfs]
    return tuple(_pchip_tangents(ts, [k[c] for k in kfs]) for c in (1, 2, 3))


def _segment_u(kind: str, x: float) -> float:
    """Progress 0..1 along a segment of the given transition at time fraction ``x``."""
    x = max(0.0, min(1.0, x))
    if kind == "linear":
        return x
    if kind == "ease-in":
        return x * x
    if kind == "ease-out":
        return 1.0 - (1.0 - x) * (1.0 - x)
    if kind == "hold":
        return 1.0 if x >= 1.0 else 0.0
    return _smoothstep(x)


def _eval_keyframes(
    kfs: list[tuple[float, float, float, float]],
    t_abs: float,
    ease="smoothstep",
) -> tuple[float, float, float]:
    """Evaluate ``(yaw, pitch, fov)`` along keyframes.

    ``smoothstep`` eases to rest at every keyframe (a sequence of separate moves); ``spline`` runs
    one continuous monotone-cubic move through all of them (velocity never drops to zero between
    keyframes unless the motion reverses there).  ``ease`` may also be a sequence with one
    transition per keyframe (``TRANSITIONS``): entry ``i`` is how the camera gets from keyframe
    ``i`` to the next.
    """
    if t_abs <= kfs[0][0]:
        return kfs[0][1], kfs[0][2], kfs[0][3]
    if not isinstance(ease, str):
        kinds = list(ease)
        tangents = (_spline_tangents(tuple(tuple(k) for k in kfs))
                    if len(kfs) >= 3 and any(k == "spline" for k in kinds) else None)
        for i in range(len(kfs) - 1):
            t0, y0, p0, f0 = kfs[i]
            t1, y1, p1, f1 = kfs[i + 1]
            if t_abs <= t1:
                kind = kinds[i] if i < len(kinds) and kinds[i] else "smoothstep"
                h = max(0.001, t1 - t0)
                x = (t_abs - t0) / h
                if kind == "spline" and tangents is not None:
                    x2, x3 = x * x, x * x * x
                    h00, h10, h01, h11 = 2 * x3 - 3 * x2 + 1, x3 - 2 * x2 + x, 3 * x2 - 2 * x3, x3 - x2
                    return tuple(h00 * a + h10 * h * m[i] + h01 * b + h11 * h * m[i + 1]
                                 for a, b, m in ((y0, y1, tangents[0]), (p0, p1, tangents[1]), (f0, f1, tangents[2])))
                u = _segment_u("smoothstep" if kind == "spline" else kind, x)
                return y0 + (y1 - y0) * u, p0 + (p1 - p0) * u, f0 + (f1 - f0) * u
        return kfs[-1][1], kfs[-1][2], kfs[-1][3]
    spline = ease == "spline" and len(kfs) >= 3
    tangents = _spline_tangents(tuple(tuple(k) for k in kfs)) if spline else None
    for i in range(len(kfs) - 1):
        t0, y0, p0, f0 = kfs[i]
        t1, y1, p1, f1 = kfs[i + 1]
        if t_abs <= t1:
            h = max(0.001, t1 - t0)
            x = (t_abs - t0) / h
            if tangents is None:
                u = _smoothstep(x)
                return (y0 + (y1 - y0) * u,
                        p0 + (p1 - p0) * u,
                        f0 + (f1 - f0) * u)
            x2, x3 = x * x, x * x * x
            h00, h10, h01, h11 = 2 * x3 - 3 * x2 + 1, x3 - 2 * x2 + x, 3 * x2 - 2 * x3, x3 - x2
            return tuple(h00 * a + h10 * h * m[i] + h01 * b + h11 * h * m[i + 1]
                         for a, b, m in ((y0, y1, tangents[0]), (p0, p1, tangents[1]), (f0, f1, tangents[2])))
    return kfs[-1][1], kfs[-1][2], kfs[-1][3]


def _shot_keyframes(shot: Shot) -> list[tuple[float, float, float, float]]:
    if shot.keyframes:
        return list(shot.keyframes)
    return [
        (shot.start, shot.yaw0, shot.pitch0, shot.fov0),
        (shot.end, shot.yaw1, shot.pitch1, shot.fov1),
    ]


def _eval_shot(shot: Shot, t_abs: float) -> tuple[float, float, float]:
    """Evaluate (yaw, pitch, fov) at absolute clip time `t_abs` with smooth easing."""
    return _eval_keyframes(_shot_keyframes(shot), t_abs, shot.easing)


def _to_world_keyframes(
    shot: Shot,
    pts: tuple[float, ...],
    rotations: tuple[Mat3, ...],
) -> list[tuple[float, float, float, float]]:
    """Convert shot keyframes into continuous gravity-leveled world coordinates."""
    raw = _shot_keyframes(shot)
    if shot.coord_frame == "world":
        return raw

    out: list[tuple[float, float, float, float]] = []
    for idx, (t, cy, cp, cf) in enumerate(raw):
        fi = _nearest_frame(pts, t)
        wy, wp = cam_to_world(rotations, fi, cy, cp)
        if idx > 0:
            prev_wy = out[-1][1]
            dy_cam = cy - raw[idx - 1][1]
            # Unwrap world yaw continuously without 360-degree seam jumps
            if abs(dy_cam) < 180.0:
                wy = prev_wy + wrap_deg(wy - prev_wy)
            else:
                target = prev_wy + dy_cam
                wy = target + wrap_deg(wy - target)
        out.append((t, wy, wp, cf))
    return out


def _sendcmd_camera(shot: Shot, fps: float, path: Path) -> Path:
    """Per-frame yaw/pitch commands for unstabilized or fallback camera-frame pans.

    Note: sending `h_fov`/`v_fov` per frame triggers a full v360 LUT rebuild on
    every frame (100x slower), so `v360` is initialized at the shot's FOV and
    only `yaw` and `pitch` are updated per frame.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n = max(2, int(shot.dur * fps) + 1)
    lines = []
    vary_pitch = bool(shot.keyframes) or abs(shot.pitch1 - shot.pitch0) > 0.05
    for i in range(n):
        u = i / (n - 1)
        t = u * shot.dur
        y, p, _ = _eval_shot(shot, shot.start + t)
        lines.append(f"{t:.4f} v360@v yaw {wrap_deg(y):.4f};")
        if vary_pitch:
            lines.append(f"{t:.4f} v360@v pitch {max(-89.9, min(89.9, p)):.4f};")
    path.write_text("\n".join(lines) + "\n")
    return path


def _sendcmd_flowstate(
    world_kfs: list[tuple[float, float, float, float]],
    pts: tuple[float, ...],
    rotations: tuple[Mat3, ...],
    f_start: int,
    f_end: int,
    path: Path,
    ease: str = "smoothstep",
) -> tuple[Path, tuple[float, float, float]]:
    """Build frame-accurate per-frame ``v360`` SO(3) FlowState commands.

    Each command fires 5 ms before its exact frame PTS so ``v360`` updates
    before the frame is rendered. Returns ``(cmd_path, initial_ypr)``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    t0 = pts[f_start]
    init_ypr = (0.0, 0.0, 0.0)
    for idx, f in enumerate(range(f_start, f_end)):
        wy, wp, _ = _eval_keyframes(world_kfs, pts[f], ease)
        yy, pp, rr = world_to_v360(rotations, f, wy, wp, 0.0)
        pp = max(-89.9, min(89.9, pp))
        if idx == 0:
            init_ypr = (wrap_deg(yy), pp, wrap_deg(rr))
        t_cmd = max(0.0, (pts[f] - t0) - 0.005)
        lines.append(f"{t_cmd:.5f} v360@v yaw {wrap_deg(yy):.4f};")
        lines.append(f"{t_cmd:.5f} v360@v pitch {pp:.4f};")
        lines.append(f"{t_cmd:.5f} v360@v roll {wrap_deg(rr):.4f};")
    path.write_text("\n".join(lines) + "\n")
    return path, init_ypr


_OPENCL_FLOWSTATE_TEMPLATE = """\
#define N_FRAMES {n_frames}
__constant float MATS[N_FRAMES * 10] = {{
{mat_rows}
}};

inline float4 cubic_w(float t) {{
    float t2 = t * t;
    float t3 = t2 * t;
    return (float4)(
        -0.5f * t3 + t2 - 0.5f * t,
         1.5f * t3 - 2.5f * t2 + 1.0f,
        -1.5f * t3 + 2.0f * t2 + 0.5f * t,
         0.5f * t3 - 0.5f * t2
    );
}}

__kernel void eq2flat_linear(__write_only image2d_t dst,
                             unsigned int index,
                             __read_only image2d_t src)
{{
    const sampler_t smp = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_REPEAT | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;

    int fi = (index < (unsigned int)N_FRAMES) ? (int)index : (N_FRAMES - 1);
    int b = fi * 10;
    float tx = MATS[b + 9];
    float ty = tx * ((float)dsz.y / (float)dsz.x);

    float nx = (2.0f * ((float)loc.x + 0.5f) / (float)dsz.x) - 1.0f;
    float ny = 1.0f - (2.0f * ((float)loc.y + 0.5f) / (float)dsz.y);
    float vx = nx * tx;
    float vy = ny * ty;
    float vz = 1.0f;

    float dx = MATS[b + 0] * vx + MATS[b + 1] * vy + MATS[b + 2] * vz;
    float dy = MATS[b + 3] * vx + MATS[b + 4] * vy + MATS[b + 5] * vz;
    float dz = MATS[b + 6] * vx + MATS[b + 7] * vy + MATS[b + 8] * vz;
    float inv_n = rsqrt(dx * dx + dy * dy + dz * dz);
    dx *= inv_n; dy *= inv_n; dz *= inv_n;

    float u = atan2(dx, dz) * 0.15915494309189535f + 0.5f;
    float v = 0.5f - asin(clamp(dy, -1.0f, 1.0f)) * 0.3183098861837907f;
    int2 ssz = get_image_dim(src);
    float half_py = 0.5f / (float)ssz.y;
    v = clamp(v, half_py, 1.0f - half_py);
    write_imagef(dst, loc, read_imagef(src, smp, (float2)(u, v)));
}}

__kernel void eq2flat_cubic(__write_only image2d_t dst,
                            unsigned int index,
                            __read_only image2d_t src)
{{
    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;

    int fi = (index < (unsigned int)N_FRAMES) ? (int)index : (N_FRAMES - 1);
    int b = fi * 10;
    float tx = MATS[b + 9];
    float ty = tx * ((float)dsz.y / (float)dsz.x);

    float nx = (2.0f * ((float)loc.x + 0.5f) / (float)dsz.x) - 1.0f;
    float ny = 1.0f - (2.0f * ((float)loc.y + 0.5f) / (float)dsz.y);
    float vx = nx * tx;
    float vy = ny * ty;
    float vz = 1.0f;

    float dx = MATS[b + 0] * vx + MATS[b + 1] * vy + MATS[b + 2] * vz;
    float dy = MATS[b + 3] * vx + MATS[b + 4] * vy + MATS[b + 5] * vz;
    float dz = MATS[b + 6] * vx + MATS[b + 7] * vy + MATS[b + 8] * vz;
    float inv_n = rsqrt(dx * dx + dy * dy + dz * dz);
    dx *= inv_n; dy *= inv_n; dz *= inv_n;

    int2 ssz = get_image_dim(src);
    float u = atan2(dx, dz) * 0.15915494309189535f + 0.5f;
    float v = 0.5f - asin(clamp(dy, -1.0f, 1.0f)) * 0.3183098861837907f;
    float fx = u * (float)ssz.x - 0.5f;
    float fy = v * (float)ssz.y - 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    float4 wx = cubic_w(fx - (float)ix);
    float4 wy = cubic_w(fy - (float)iy);

    float4 acc = (float4)(0.0f);
    int sw = ssz.x;
    int sh = ssz.y;
    for (int j = -1; j <= 2; j++) {{
        int sy = clamp(iy + j, 0, sh - 1);
        float4 row = (float4)(0.0f);
        float wj = (j == -1) ? wy.x : (j == 0 ? wy.y : (j == 1 ? wy.z : wy.w));
        for (int i = -1; i <= 2; i++) {{
            int sx = (ix + i) % sw;
            if (sx < 0) sx += sw;
            float wi = (i == -1) ? wx.x : (i == 0 ? wx.y : (i == 1 ? wx.z : wx.w));
            row += wi * read_imagef(src, smp, (int2)(sx, sy));
        }}
        acc += wj * row;
    }}
    write_imagef(dst, loc, clamp(acc, 0.0f, 1.0f));
}}
"""


def _eval_curve(world_kfs: list[tuple[float, float, float, float]], curves: list[float], t_abs: float,
                ease: str = "smoothstep") -> float:
    """The projection parameter at ``t_abs``: per-keyframe values blended with the path's easing."""
    c = _eval_keyframes([(k[0], cv, 0.0, 0.0) for k, cv in zip(world_kfs, curves)], t_abs, ease)[0]
    return min(1.0, max(0.0, c))


def _view_matrices(
    world_kfs: list[tuple[float, float, float, float]],
    pts: tuple[float, ...],
    rotations: tuple[Mat3, ...],
    f_start: int,
    f_end: int,
    ease: str = "smoothstep",
    curve: float = 0.0,
    curves: list[float] | None = None,
) -> list[tuple[float, ...]]:
    """Per output frame: row-major 3x3 view->camera rotation followed by half the image-plane
    width (``tan(hfov / 2)`` for a rectilinear view, see :func:`look360.stitch.view_half_width`).
    With ``curves`` (the projection per keyframe) each row ends with that frame's projection."""
    rows: list[tuple[float, ...]] = []
    for f in range(f_start, f_end):
        wy, wp, fov = _eval_keyframes(world_kfs, pts[f], ease)
        fi = max(0, min(len(rotations) - 1, f))
        m = matmul(rotations[fi], v360_matrix(wy, wp, 0.0))
        d = _eval_curve(world_kfs, curves, pts[f], ease) if curves else curve
        tail: tuple[float, ...] = (d,) if curves else ()
        rows.append((
            m[0][0], m[0][1], m[0][2],
            m[1][0], m[1][1], m[1][2],
            m[2][0], m[2][1], m[2][2],
            view_half_width(fov, d),
        ) + tail)
    return rows


def _world_matrices(
    world_kfs: list[tuple[float, float, float, float]],
    pts: tuple[float, ...],
    f_start: int,
    f_end: int,
    ease: str = "smoothstep",
    curve: float = 0.0,
) -> list[tuple[float, ...]]:
    """Per output frame: row-major 3x3 view->world rotation followed by half the image-plane
    width (the virtual camera's own motion, for registering neighbouring output frames)."""
    rows: list[tuple[float, ...]] = []
    for f in range(f_start, f_end):
        wy, wp, fov = _eval_keyframes(world_kfs, pts[f], ease)
        m = v360_matrix(wy, wp, 0.0)
        rows.append((
            m[0][0], m[0][1], m[0][2],
            m[1][0], m[1][1], m[1][2],
            m[2][0], m[2][1], m[2][2],
            view_half_width(fov, curve),
        ))
    return rows


def speed_runs(shot: Shot, pts, f_start: int, f_end: int) -> list[tuple[int, int, int]] | None:
    """The shot's frames as runs of one playback speed: ``[(a, b, tenths)]`` -- frames ``a .. b-1``
    (counted from the shot's first frame) play at ``tenths / 10`` times the speed they were shot at.
    ``None`` when the whole shot plays as shot.  With ``"speeds"`` the speed of keyframe ``i`` holds
    from that keyframe to the next; what lies before the first keyframe plays like the first
    interval, what lies after the last like the last interval."""
    n = f_end - f_start

    def tenths(v) -> int:
        return max(int(round(SPEED_MIN * 10)), min(int(round(SPEED_MAX * 10)), int(round(float(v) * 10))))

    runs: list[tuple[int, int, int]] = []
    if shot.speeds and shot.keyframes and len(shot.keyframes) > 1:
        cuts = [min(n, max(0, _nearest_frame(pts, k[0]) - f_start)) for k in shot.keyframes]
        a = 0
        for i in range(len(cuts) - 1):
            b = n if i == len(cuts) - 2 else cuts[i + 1]
            if b <= a:
                continue
            p = tenths(shot.speeds[i])
            if runs and runs[-1][2] == p:
                runs[-1] = (runs[-1][0], b, p)
            else:
                runs.append((a, b, p))
            a = b
    if not runs:
        runs = [(0, n, tenths(shot.speeds[0] if shot.speeds else shot.speed))]
    return None if all(p == 10 for _a, _b, p in runs) else runs


def retime_frames(runs: list[tuple[int, int, int]]) -> tuple[list[int], list[int]]:
    """Which frame of the shot each frame of the retimed clip shows, and at which output frame each
    run starts.  Output frame ``j`` of a run shows its frame ``floor(j * tenths / 10)``: a fast run
    skips frames, a slow one shows frames twice.  All in whole numbers, so ffmpeg's ``select`` /
    ``setpts`` expressions (:func:`retime_filters`) pick exactly these frames."""
    src: list[int] = []
    starts: list[int] = []
    for i, (a, b, p) in enumerate(runs):
        starts.append(len(src))
        n_i = -(-(b - a) * 10 // p)
        if i == len(runs) - 1 and p < 10:
            n_i = -(-(b - a - 1) * 10 // p) + 1         # nothing repeats the last frame after the end
        src += [a + (j * p) // 10 for j in range(n_i)]
    return src, starts


def retime_filters(runs: list[tuple[int, int, int]], fps_q: Fraction) -> str:
    """The filter chain that turns the shot's frames into the retimed clip (appended after the
    last GPU stage: frames are dropped / repeated by reference, the picture is not resampled).
    ``setpts`` numbers every frame with the output frame it is first shown at, ``select`` drops
    those a fast run skips, ``fps`` repeats a frame over the gaps a slow run leaves."""
    src, starts = retime_frames(runs)
    n = runs[-1][1]
    sel = "+".join(f"between(n,{a},{b - 1})*eq(floor(ceil((n-{a})*10/{p})*{p}/10),n-{a})" for a, b, p in runs)
    num = "+".join(f"between(N,{a},{b - 1})*({j}+ceil((N-{a})*10/{p}))" for (a, b, p), j in zip(runs, starts))
    # The fps filter only lets a frame go when it has seen the next one, and keeps the very last to
    # itself: one copy of the last frame is added behind the end and numbered one past the clip.
    return (f",tpad=stop=1:stop_mode=clone,settb=expr={fps_q.denominator}/{fps_q.numerator},"
            f"setpts='{num}+eq(N,{n})*{len(src)}',select='{sel}+eq(n,{n})',"
            f"fps={fps_q.numerator}/{fps_q.denominator}")


def _sound_spans(pts, f_start: int, f_end: int, runs, fps_q: Fraction, frame_dur: float,
                 exact: bool = False) -> list[tuple[float, float, int, float | None]]:
    """The sound that belongs to the frames ``f_start .. f_end-1`` as they play: stretches of the
    clip's sound ``(from, to, speed in tenths, seconds it has to last)``.  One per speed run, each cut
    to the exact length of that run's frames so that picture and sound cannot drift apart; a stretch
    that plays as shot only gets a length when ``exact`` asks for it (pieces that are joined)."""
    if not runs:
        return [(pts[f_start], pts[f_end - 1] + frame_dur, 10, (f_end - f_start) / float(fps_q) if exact else None)]
    played, starts = retime_frames(runs)
    ends = starts[1:] + [len(played)]
    spans = []
    for (a, b, p), j0, j1 in zip(runs, starts, ends):
        t_b = pts[f_start + b] if f_start + b < len(pts) else pts[f_end - 1] + frame_dur
        spans.append((pts[f_start + a], t_b, p, (j1 - j0) / float(fps_q)))
    return spans


def _sound_chain(src: str, spans: list[tuple[float, float, int, float | None]]) -> str:
    """The filter chain that cuts the sound ``src`` into ``spans`` (:func:`_sound_spans`), plays each
    at its speed with the pitch kept, and joins them as ``[ao]``."""
    if len(spans) == 1 and spans[0][3] is None:
        return f"{src}atrim=start={spans[0][0]:.6f}:end={spans[0][1]:.6f},asetpts=PTS-STARTPTS[ao]"
    chain = f"{src}asplit={len(spans)}" + "".join(f"[as{i}]" for i in range(len(spans)))
    for i, (t_a, t_b, p, secs) in enumerate(spans):
        tempo = f",atempo={p / 10:g}" if p != 10 else ""
        chain += (f";[as{i}]atrim=start={t_a:.6f}:end={t_b:.6f},asetpts=PTS-STARTPTS{tempo},"
                  f"apad,atrim=end={secs:.6f},asetpts=PTS-STARTPTS[ar{i}]")
    return chain + ";" + "".join(f"[ar{i}]" for i in range(len(spans))) + f"concat=n={len(spans)}:v=0:a=1[ao]"


def _lens_fix(insv: Path, info: MediaInfo, calib, finish: Finish | None, dive, rotations, pts, f_start: int, n_out: int,
              seek_t: float, skip: int, show: bool) -> LensFix | None:
    """The corrections a shot asks for on its lens images (:mod:`look360.lensfix`), or ``None``."""
    if finish is None or not (finish.color_match or finish.parallax or finish.defringe > 0.0 or finish.deflicker
                              or finish.bits == 10):
        return None
    wanted = [n for n, on in (("color_match", finish.color_match), ("parallax", finish.parallax and finish.parallax_asked),
                              ("defringe", finish.defringe > 0.0), ("deflicker", finish.deflicker)) if on]
    if dive is not None or info.kind != "dual2":
        if dive is not None and finish.bits == 10:
            raise LookError("\"bits\": 10 is for bare-lens renders; the dive-case stitch is 8 bit")
        if wanted and show:
            print(f"  {', '.join(wanted)}: only for bare lenses with a stream each, left out here")
        return LensFix(bits=finish.bits)
    fix = LensFix(match=finish.color_match, parallax=finish.parallax is True, defringe=finish.defringe, bits=finish.bits)
    if finish.deflicker:
        track = parse_insv_imu(insv)
        ms = track.rolling_shutter_ms if track else None
        with stage_progress(f"measuring flicker ({insv.name})", show=show, unit=" frames") as tell:
            fix.flicker, rms = measure_flicker(insv, calib, rotations, f_start, n_out, t0=seek_t, fps=info.fps or 30.0,
                                               lead=skip, progress=tell, **({"readout": ms / 1000.0} if ms else {}))
        if show:
            print(f"  flicker: {100 * (2 ** rms - 1):.1f}% of the brightness" + ("" if fix.flicker else ", nothing to take out"))
    return fix


def _reframe_direct(
    insv: Path,
    shot: Shot,
    out: Path,
    rotations: tuple[Mat3, ...],
    dive: DiveSpec | None,
    *,
    w: int,
    h: int,
    crf: int,
    chosen_enc: str,
    audio: bool,
    temporal_fill: bool = False,
    finish: Finish | None = None,
    show_progress: bool = True,
) -> Path:
    """Shot rendered straight from the two lenses: stitch (bare-lens seam flow, or dive-case
    refraction + blind-band fill when ``dive`` is given) + 3D FlowState view in one GPU pass, with
    no intermediate equirect master (one resampling instead of two, no intermediate encode, and
    only the shot's own frames are ever decoded and stitched)."""
    info = inspect(insv)
    guard = finish.lens_guard if finish is not None else shot.lens_guard or "legacy"
    mode = resolve_parallax(finish.parallax if finish is not None else shot.parallax, insv, guard, dive is not None)
    if finish is not None:
        finish = dataclasses.replace(finish, parallax=mode)
    dis = mode == "dis"
    if dis:
        if dive is not None or info.kind != "dual2":
            raise LookError("DIS needs an X4 or X4 Air with two lens streams and no dive case")
        if guard == "legacy":
            guard = "auto"
        if show_progress:
            print("  stitching with DIS" + (" (\"seam_steady\" belongs to the older seam: not used)"
                                           if finish is not None and finish.seam_steady else ""))
    if dive and guard not in ("auto", "legacy"):
        raise LookError("a dive case has its own calibration, remove the manual lens guard setting")
    calib = parse_insv_calibration(insv, "legacy" if dive else guard)
    if show_progress and calib and not dive and guard != "legacy":
        print(f"lens guard {calib.lens_guard} ({calib.guard_reason or 'no supported guard profile'})")
    if calib is None:
        raise LookError(f"{insv.name}: no factory lens calibration (Record 0x0101) for a direct render")
    with stage_progress(f"indexing frames ({insv.name})", show=show_progress):
        pts, kf_pts = video_frame_index(insv)
    if len(pts) < 2:
        raise LookError(f"{insv.name}: cannot read video frame timestamps")
    f_start = _nearest_frame(pts, shot.start)
    f_end = max(f_start + 2, min(len(pts), _nearest_frame(pts, shot.end) + 1))
    n_out = f_end - f_start
    world_kfs = _to_world_keyframes(shot, pts, rotations)
    taps = dive_fill_taps(insv, info, temporal=temporal_fill, quiet=not show_progress) if dive else ()
    # decode from the keyframe that still leaves the earliest temporal tap decodable
    seek_t, skip = _keyframe_seek_plan(pts, kf_pts, f_start, lead=-min(taps + (0,)))
    deep = finish is not None and finish.bits == 10
    tail, codec = encoder(chosen_enc, crf, bits=10 if deep else 8)
    mats = _view_matrices(world_kfs, pts, rotations, f_start, f_end, shot.easing, shot.curve, shot.curves)
    fin = finish if finish is not None and finish.picture else None
    if shot.curves and fin is not None and fin.denoise > 0:
        raise LookError(f"shot '{shot.name}': the clean-up pass (\"denoise\") needs one plain projection for the "
                        "whole shot; this shot changes its flattening between keyframes")
    if fin is not None and fin.guided and fin.denoise > 0:
        # "auto": as strong as this shot's noise asks for ("denoise_strength" scales it)
        noise = measure_noise(insv, [shot.start + (shot.end - shot.start) * q for q in (0.15, 0.5, 0.85)])
        fin = dataclasses.replace(fin, strength=fin.strength * denoise_strength(noise))
        if show_progress:
            print(f"  noise: {noise:.1f} levels of 255 -> clean-up at strength {fin.strength:.2f}")
    if not dis and dive is None and finish is not None and finish.parallax:
        with stage_progress(f"aligning the lenses ({insv.name})", show=show_progress):
            calib = aligned(insv, calib, info.duration)
    even = None
    if not dis and dive is None and finish is not None and finish.seam_blend and calib is not None:
        even = measure_texture(insv, calib, shot.start, shot.end - shot.start)
        if fin is not None and fin.denoise > 0:
            even = even * 2.0        # the clean-up keeps what is above its threshold: 1.2 becomes 1.6 (item 29)
        even = [float(v) for v in even.clip(-0.47, 0.47)]
    # with a clean-up pass the shot is stitched at the lens' native scale and enlarged afterwards
    ww, wh = fin.work_size(w, h) if fin else (w, h)
    rolling = None
    if finish is not None and finish.rolling_shutter != 0.0 and dive is None:
        # rolling shutter: every lens row is asked for the camera rotation of its own exposure moment
        track = parse_insv_imu(insv)
        ms = finish.rolling_shutter if finish.rolling_shutter > 0.0 else (track.rolling_shutter_ms if track else None)
        if ms:
            sign = float(os.environ.get("LOOK360_RS_SIGN", RS_SIGN))
            rs_rows = rolling_shutter_vectors(
                insv, f_start, f_end, readout_s=sign * ms / 1000.0,
                offset_s=float(os.environ.get("LOOK360_RS_OFFSET_MS",
                                              RS_OFFSET_BY_CAMERA.get(getattr(calib, "camera", ""), RS_OFFSET_MS))) / 1000.0, n=RS_SAMPLES,
                track=track)                            # read above: not parsed a second time
            if rs_rows:
                rolling = RollingShutter(
                    rs_rows, RS_SAMPLES, axis=int(os.environ.get("LOOK360_RS_AXIS", RS_AXIS)),
                    rear_flip=bool(int(os.environ.get("LOOK360_RS_REAR_FLIP", int(RS_REAR_FLIP)))))
        if show_progress:
            print(f"  rolling shutter: {ms:.2f} ms readout corrected" if rolling else
                  "  rolling shutter: no readout time in the file, not corrected")
    fog = None
    if finish is not None and finish.defog > 0.0 and dive is None and info.kind == "dual2":
        # lens fog: a per-lens map of the veil, measured over the shot (see look360.fog)
        # (reads every key frame of the span, half a minute and more: it says how far it is)
        with stage_progress(f"measuring lens fog ({insv.name})", show=show_progress, unit=" key frames") as tell:
            f0, f1 = finish.defog_span or (shot.start, shot.end)
            fog = estimate_fog_tables(insv, 2, f0, f1, duration=info.duration, strength=finish.defog, progress=tell)
        if show_progress:
            found = [name for name, t in zip(("stream 0", "stream 1"), fog) if t is not None]
            print("  lens fog: " + (", ".join(f"{n} (up to {100 * max(t):.0f}% of the surrounding light)"
                                               for n, t in zip(("stream 0", "stream 1"), fog) if t is not None)
                                    if found else "none found"))
        if not any(t is not None for t in fog):
            fog = None
    lens_fix = _lens_fix(insv, info, calib, finish, dive, rotations, pts, f_start, n_out, seek_t, skip, show_progress)
    fps_q = Fraction(info.fps or 30.0).limit_denominator(1001)
    # speed: every frame of the shot is stitched and finished as usual (so the clean-up pass still sees
    # true neighbours in time); frames are skipped / repeated after the last GPU stage, by reference
    runs = speed_runs(shot, pts, f_start, f_end)
    retime = retime_filters(runs, fps_q) if runs else ""
    n_play = len(retime_frames(runs)[0]) if runs else n_out
    if runs and fin is not None and (fin.fade_in > 0.0 or fin.fade_out > 0.0):
        # fades are given in seconds of the clip as it plays; the kernel counts the shot's own frames
        played = retime_frames(runs)[0]
        k_in = min(n_play - 1, int(round(fin.fade_in * float(fps_q))))
        k_out = min(n_play - 1, int(round(fin.fade_out * float(fps_q))))
        fin = dataclasses.replace(
            fin, fade_in=played[k_in] / float(fps_q) if fin.fade_in > 0.0 else 0.0,
            fade_out=(n_out - played[n_play - 1 - k_out]) / float(fps_q) if fin.fade_out > 0.0 else 0.0)
    if runs and show_progress:
        print("  speed: " + ", ".join(f"{p / 10:g}x for {(b - a) / float(fps_q):.1f} s" for a, b, p in runs)
              + f"  ->  {n_play / float(fps_q):.1f} s")

    with tempfile.TemporaryDirectory() as td:
        dis_path = None
        if dis:
            from .disflow import write_maps
            dis_path = Path(td) / "dis.nv12"
            write_maps(dis_path, insv, calib, seek_t, skip, n_out, not show_progress)

        def build(zero_copy: bool) -> list:
            extra = []
            if dive is not None:
                node, in_opts = dive_filter_graph(
                    Path(td), insv, info, calib, w=ww, h=wh, n_frames=n_out, dive=dive,
                    frame_base=f_start, skip=skip, taps=taps, view_mats=mats, view_curve=shot.curve,
                    limited_out=True, zero_copy=zero_copy, quiet=not show_progress,
                )
            else:
                node, in_opts = flow_filter_graph(
                    Path(td), insv, info, calib, w=ww, h=wh, n_frames=n_out, pts=pts,
                    frame_base=f_start, skip=skip, view_mats=mats, view_curve=shot.curve, fog=fog,
                    seam_steady=finish.seam_steady if finish is not None else 0.0,
                    rolling=rolling,
                    limited_out=True, zero_copy=zero_copy, quiet=not show_progress, lens_fix=lens_fix,
                    steady_blend=not dis and finish is not None and finish.seam_blend, even_texture=even,
                    dis_path=dis_path, extra_inputs=extra,
                )
            if fin:
                node = ";".join([f"{node}[st]"] + mctf_graph(
                    Path(td), w=ww, h=wh, out_w=w, out_h=h, n_frames=n_out,
                    norm_ts=f"settb=expr={fps_q.denominator}/{fps_q.numerator},setpts=N",
                    world_mats=_world_matrices(world_kfs, pts, f_start, f_end, shot.easing, shot.curve),
                    curve=shot.curve, fin=fin, fps=float(fps_q)))
                # the last stage hands its frames straight to the mapping / download below
                assert node.endswith("[fin]")
                node = node[: -len("[fin]")]
            if chosen_enc in ("vaapi", "h264_vaapi"):
                v_chain = f"{node},hwmap=derive_device=vaapi:reverse=1:extra_hw_frames=16{retime}[o]"
            else:
                v_chain = f"{node},hwdownload,format={'p010le' if deep else 'nv12'}{tail}{retime}[o]"
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
                "-init_hw_device", "opencl=ocl@va",
                "-filter_hw_device", "ocl",
            ] + in_opts
            if seek_t > 0.0:
                cmd += ["-ss", f"{seek_t:.6f}"]
            cmd += ["-i", str(insv), *extra]
            maps = ["-map", "[o]", "-frames:v", str(n_play)]
            if audio and info.audio:
                frame_dur = 1.0 / (info.fps or 30.0)
                # Separate audio-only input guarantees 0.000s A/V sync independent of video keyframe seek;
                # with speeds, the sound of every run at the speed of its picture (same pitch)
                cmd += ["-vn", "-i", str(insv)]
                v_chain += ";" + _sound_chain(f"[{2 if extra else 1}:a:0]", _sound_spans(pts, f_start, f_end, runs, fps_q, frame_dur))
                maps += ["-map", "[ao]", "-c:a", "aac", "-b:a", "192k"]
            else:
                maps += ["-an"]
            return cmd + ["-filter_complex", v_chain] + maps + codec + [
                "-color_range", "tv", "-movflags", "+faststart", str(out)]

        stage = (f"stitching + stabilizing + cleaning 3D GPU ({ww}x{wh} -> {w}x{h})" if fin and fin.denoise
                 else f"stitching + stabilizing 3D GPU ({w}x{h})")
        run_gpu_ffmpeg(build, stage=stage, n_frames=n_play, fps=info.fps or 30.0, show=show_progress)
    return out


def _reframe_parts(
    insv: Path,
    shot: Shot,
    out: Path,
    rotations: tuple[Mat3, ...],
    dive: DiveSpec | None,
    *,
    audio: bool,
    finish: Finish | None = None,
    show_progress: bool = True,
    **how,
) -> Path:
    """A shot with ``"cuts"`` as one clip: every piece that is kept is rendered the way a shot is
    (:func:`_reframe_direct` -- so only the kept frames are decoded, seam-solved and stitched, and a
    piece shows what the same frames of the uncut shot show: the keyframes are times in the clip),
    and the pieces are joined without encoding the picture again.

    What the shot has once, the pieces share: the fog map is the shot's (measured over all of it,
    cut stretches included -- the same lens, and more of it to measure on); the fade-in belongs to
    the first piece and the fade-out to the last, neither longer than its piece; the sound is cut
    from the camera file for all pieces at once and encoded once, like an uncut shot's.  Per piece:
    the seam (``"seam_steady": "static"`` holds it still within a piece), the cadence of a speed,
    and the clean-up's neighbours in time (it does not look across a cut)."""
    info = inspect(insv)
    pts, _ = video_frame_index(insv)
    if len(pts) < 2:
        raise LookError(f"{insv.name}: cannot read video frame timestamps")
    parts = shot_parts(shot, pts)
    fps_q = Fraction(info.fps or 30.0).limit_denominator(1001)
    frame_dur = 1.0 / (info.fps or 30.0)
    kfs = _shot_keyframes(shot)                 # a plain move runs from the shot's start to its end, not a piece's
    fin = finish
    if fin is not None:
        fin = dataclasses.replace(fin, through=fin.picture,
                                  defog_span=fin.defog_span or ((shot.start, shot.end) if fin.defog > 0.0 else None))
    total = sum(b - a for a, b in parts)
    tmp = out.with_name(out.stem + ".parts")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        clips, sound, done = [], [], 0
        for i, (a, b) in enumerate(parts):
            piece = dataclasses.replace(shot, start=pts[a], end=pts[b - 1], keyframes=list(kfs), cuts=None)
            runs = speed_runs(piece, pts, a, b)
            secs = (len(retime_frames(runs)[0]) if runs else b - a) / float(fps_q)
            fin_i = fin if fin is None else dataclasses.replace(
                fin, fade_in=min(fin.fade_in, secs) if i == 0 else 0.0,
                fade_out=min(fin.fade_out, secs) if i == len(parts) - 1 else 0.0)
            if show_progress:
                print(f"  part {i + 1}/{len(parts)}: {pts[a]:.2f}-{pts[b - 1]:.2f} s  [{done}+{b - a}/{total} frames]")
            clip = tmp / f"p{i + 1:02d}.mp4"
            _reframe_direct(insv, piece, clip, rotations, dive, audio=False, finish=fin_i,
                            show_progress=show_progress, **how)
            clips.append(clip)
            sound += _sound_spans(pts, a, b, runs, fps_q, frame_dur, exact=True)
            done += b - a
        with stage_progress(f"joining {len(parts)} parts", show=show_progress):
            _join_parts(clips, out, insv if audio and info.audio else None, sound)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def _join_parts(clips: list[Path], out: Path, sound_src: Path | None, spans: list) -> Path:
    """The pieces of a shot (pictures without sound, from the same render) as one clip: the picture
    stream-copied through the concat demuxer, the sound of all pieces cut from ``sound_src`` in one
    go (:func:`_sound_chain`) and encoded once."""
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "list.txt"
        quote = "'\\''"                                    # a single quote inside a concat list entry
        lst.write_text("".join("file '" + str(c.resolve()).replace("'", quote) + "'\n" for c in clips))
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst)]
        if sound_src is not None:
            cmd += ["-vn", "-i", str(sound_src), "-filter_complex", _sound_chain("[1:a:0]", spans),
                    "-map", "0:v", "-c:v", "copy", "-map", "[ao]", "-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-map", "0:v", "-c:v", "copy", "-an"]
        run(cmd + ["-movflags", "+faststart", str(out)])
    return out


def _reframe_flowstate_opencl(
    info: MediaInfo,
    world_kfs: list[tuple[float, float, float, float]],
    pts: tuple[float, ...],
    kf_pts: tuple[float, ...],
    rotations: tuple[Mat3, ...],
    f_start: int,
    f_end: int,
    out: Path,
    *,
    w: int,
    h: int,
    crf: int,
    chosen_enc: str,
    interp: str,
    audio: bool,
    ease: str = "smoothstep",
    show_progress: bool = True,
) -> Path:
    """Zero-copy VAAPI -> OpenCL 3D SO(3) FlowState GPU shader -> VAAPI encode."""
    n_out = f_end - f_start
    seek_t, skip = _keyframe_seek_plan(pts, kf_pts, f_start)
    _, codec = encoder(chosen_enc, crf)

    # Bake per-frame 3x3 SO(3) rotation matrices + tan(hfov/2) directly into OpenCL constant table
    mat_rows = ["  " + ", ".join(f"{v:.8f}f" for v in vals)
                for vals in _view_matrices(world_kfs, pts, rotations, f_start, f_end, ease)]

    kernel = "eq2flat_linear" if interp == "line" else "eq2flat_cubic"
    with tempfile.TemporaryDirectory() as td:
        cl_path = Path(td) / "flowstate.cl"
        cl_path.write_text(_OPENCL_FLOWSTATE_TEMPLATE.format(
            n_frames=n_out,
            mat_rows=",\n".join(mat_rows),
        ))

        trim_part = (
            f"trim=start_frame={skip}:end_frame={skip + n_out},setpts=PTS-STARTPTS,"
            if skip > 0 else
            f"trim=end_frame={n_out},setpts=PTS-STARTPTS,"
        )
        v_chain = (
            f"[0:v]{trim_part}"
            f"format=nv12,hwupload=derive_device=opencl,"
            f"program_opencl=source={cl_path}:kernel={kernel}:size={w}x{h},"
            f"hwmap=derive_device=vaapi:reverse=1:extra_hw_frames=16[o]"
        )

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
            "-init_hw_device", "opencl=ocl@va",
            "-filter_hw_device", "ocl",
        ]
        if seek_t > 0.0:
            cmd += ["-ss", f"{seek_t:.6f}"]
        cmd += ["-i", str(info.path)]

        maps = ["-map", "[o]", "-frames:v", str(n_out)]
        if audio and info.audio:
            frame_dur = 1.0 / (info.fps or 30.0)
            a_start = pts[f_start]
            a_end = pts[f_end - 1] + frame_dur
            # Separate audio-only input guarantees 0.000s A/V sync independent of video keyframe seek
            cmd += ["-vn", "-i", str(info.path)]
            v_chain += (
                f";[1:a:0]atrim=start={a_start:.6f}:end={a_end:.6f},"
                f"asetpts=PTS-STARTPTS[ao]"
            )
            maps += ["-map", "[ao]", "-c:a", "aac", "-b:a", "192k"]
        else:
            maps += ["-an"]

        cmd += ["-filter_complex", v_chain] + maps + codec + ["-movflags", "+faststart", str(out)]
        run_progress(
            cmd,
            stage=f"stabilizing 3D GPU ({w}x{h})",
            total_frames=n_out,
            total_s=n_out / (info.fps or 30.0),
            show=show_progress,
        )
    return out


def _reframe_flowstate(
    info: MediaInfo,
    shot: Shot,
    out: Path,
    rotations: tuple[Mat3, ...],
    *,
    w: int,
    h: int,
    crf: int,
    preset: str,
    chosen_enc: str,
    interp: str,
    audio: bool,
    workdir: Path | None,
    show_progress: bool = True,
) -> Path:
    """Single-pass 3D SO(3) FlowState gyro-stabilized & horizon-leveled render."""
    with stage_progress(f"indexing frames ({info.path.name})", show=show_progress):
        pts, kf_pts = video_frame_index(info.path)
    if len(pts) < 2:
        raise LookError(f"{info.path.name}: cannot read video frame timestamps")

    f_start = _nearest_frame(pts, shot.start)
    f_end_idx = _nearest_frame(pts, shot.end)
    f_end = max(f_start + 2, min(len(pts), f_end_idx + 1))
    n_out = f_end - f_start

    world_kfs = _to_world_keyframes(shot, pts, rotations)

    # Use OpenCL -> VAAPI GPU shader when available (~28x faster at 4K!)
    if (info.kind == "equirect"
            and chosen_enc in ("vaapi", "h264_vaapi")
            and has_opencl()):
        return _reframe_flowstate_opencl(
            info, world_kfs, pts, kf_pts, rotations, f_start, f_end, out,
            w=w, h=h, crf=crf, chosen_enc=chosen_enc, interp=interp,
            audio=audio, ease=shot.easing, show_progress=show_progress,
        )

    seek_t, skip = _keyframe_seek_plan(pts, kf_pts, f_start)
    hfov = shot.fov0
    vfov = v_fov(hfov, w, h)
    tail, codec = encoder(chosen_enc, crf)
    if chosen_enc == "x264":
        codec = ["-c:v", "libx264", "-crf", str(crf), "-preset", preset]

    with tempfile.TemporaryDirectory() as td:
        cmd_dir = workdir or Path(td)
        cmds_path, (y0, p0, r0) = _sendcmd_flowstate(
            world_kfs, pts, rotations, f_start, f_end,
            cmd_dir / f"cmds_{safe_name(out.stem)}.txt",
            ease=shot.easing,
        )
        v_chain = (
            f"[0:v]trim=start_frame={skip}:end_frame={skip + n_out},"
            f"setpts=PTS-STARTPTS,"
            f"sendcmd=f={cmds_path},"
            f"v360@v={info.kind}:flat:reset_rot=1:"
            f"yaw={y0:.4f}:pitch={p0:.4f}:roll={r0:.4f}:"
            f"h_fov={hfov:.4f}:v_fov={vfov:.4f}:"
            f"w={w}:h={h}:interp={interp}{tail}[o]"
        )

        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if chosen_enc in ("vaapi", "h264_vaapi"):
            cmd += ["-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
                    "-filter_hw_device", "va",
                    "-hwaccel", "vaapi", "-hwaccel_device", "va"]
        else:
            cmd += hwaccel_input_args()
        if seek_t > 0.0:
            cmd += ["-ss", f"{seek_t:.6f}"]
        cmd += ["-i", str(info.path)]

        maps = ["-map", "[o]", "-frames:v", str(n_out)]
        if audio and info.audio:
            frame_dur = 1.0 / (info.fps or 30.0)
            a_start = pts[f_start]
            a_end = pts[f_end - 1] + frame_dur
            cmd += ["-vn", "-i", str(info.path)]
            v_chain += (
                f";[1:a:0]atrim=start={a_start:.6f}:end={a_end:.6f},"
                f"asetpts=PTS-STARTPTS[ao]"
            )
            maps += ["-map", "[ao]", "-c:a", "aac", "-b:a", "192k"]
        else:
            maps += ["-an"]

        cmd += ["-filter_complex", v_chain] + maps + codec + ["-movflags", "+faststart", str(out)]
        run_progress(
            cmd,
            stage=f"stabilizing 3D CPU ({w}x{h})",
            total_frames=n_out,
            total_s=n_out / (info.fps or 30.0),
            show=show_progress,
        )
    return out


def reframe(info: MediaInfo, shot: Shot, out: Path, *, out_w: int = 3840,
            out_h: int = 2160, crf: int = 18, preset: str = "medium",
            enc: str = "auto", interp: str = "cube", audio: bool = True,
            stabilize: bool | None = None,
            overscan: float = 1.18,
            insv: Path | str | None = None,
            workdir: Path | None = None,
            show_progress: bool = True) -> Path:
    """Render one flat clip from an equirectangular source.

    Uses true 3D ``SO(3)`` FlowState gyro stabilization inside ``v360``/OpenCL
    whenever the source ``.insv`` IMU track is available. Falls back to bounded
    360° overscan 2D ``vidstab`` when no IMU metadata exists.
    """
    if info.kind == "flat":
        raise LookError(f"{info.path.name}: reframe needs an equirect video")
    out.parent.mkdir(parents=True, exist_ok=True)
    do_stab = shot.stabilize if stabilize is None else stabilize
    w, h = even(out_w), even(out_h)
    chosen_enc = ("h264_vaapi" if has_vaapi() else "x264") if enc == "auto" else enc

    # Prefer true 3D SO(3) FlowState gyro stabilization whenever IMU is available
    if do_stab or shot.coord_frame == "world":
        insv_path = find_insv(info.path, explicit=insv)
        rotations = None
        if insv_path is not None:
            with stage_progress(f"solving 3D gyro ({insv_path.name})", show=show_progress):
                rotations = build_flowstate_rotations(insv_path, horizon_lock=shot.horizon_lock)
        if rotations is not None:
            return _reframe_flowstate(
                info, shot, out, rotations,
                w=w, h=h, crf=crf, preset=preset,
                chosen_enc=chosen_enc, interp=interp,
                audio=audio, workdir=workdir,
                show_progress=show_progress,
            )
        if shot.coord_frame == "world":
            raise LookError(
                f"shot '{shot.name or shot.label()}' requests coord_frame='world', "
                f"but no .insv IMU file was found for {info.path.name} (pass --insv or set 'insv' in plan)"
            )

    # Fallback: unstabilized render or 2D vidstab with strictly bounded maxshift
    pad = max(1.0, float(overscan)) if do_stab else 1.0
    pw, ph = even(round(w * pad)), even(round(h * pad))
    hfov_pad = math.degrees(2.0 * math.atan(pad * math.tan(math.radians(shot.fov0) / 2.0)))
    vfov_pad = v_fov(hfov_pad, pw, ph)
    tail, codec = encoder(chosen_enc, crf)
    base = (f"v360@v={info.kind}:flat:reset_rot=1:yaw={wrap_deg(shot.yaw0):.4f}:"
            f"pitch={shot.pitch0:.4f}:h_fov={hfov_pad:.4f}:v_fov={vfov_pad:.4f}:"
            f"w={pw}:h={ph}:interp={interp}")

    with tempfile.TemporaryDirectory() as td:
        if shot.pans:
            wd = workdir or Path(td)
            cmds = _sendcmd_camera(shot, info.fps or 30.0,
                                   wd / f"cmds_{safe_name(out.stem)}.txt")
            pre = f"[0:v]sendcmd=f={cmds}[sc];[sc]"
            chain = f"{base}{tail}[o]"
        else:
            pre = "[0:v]"
            chain = f"{base}{tail}[o]"

        target_out = Path(td) / "pass1.mp4" if do_stab else out
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if chosen_enc in ("vaapi", "h264_vaapi"):
            cmd += ["-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
                    "-filter_hw_device", "va",
                    "-hwaccel", "vaapi", "-hwaccel_device", "va"]
        else:
            cmd += hwaccel_input_args()
        cmd += ["-ss", f"{shot.start:.4f}", "-t", f"{shot.dur:.4f}",
                "-i", str(info.path), "-filter_complex", pre + chain, "-map", "[o]"]
        if audio and info.audio:
            cmd += ["-map", "0:a:0?", "-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-an"]
        if chosen_enc == "x264":
            codec = ["-c:v", "libx264", "-crf", str(crf), "-preset", preset]
        cmd += codec + ["-movflags", "+faststart", str(target_out)]
        run_progress(
            cmd,
            stage=f"reframing overscan ({pw}x{ph})" if do_stab else f"reframing ({w}x{h})",
            total_s=shot.dur,
            show=show_progress,
        )

        if do_stab:
            trf = Path(td) / "transforms.trf"
            margin = min((pw - w) // 2, (ph - h) // 2)
            # Clamp maxshift/maxangle strictly inside the overscan margin so no black wedges appear.
            max_shift = max(1, int(margin * 0.65))
            run_progress(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
                + hwaccel_input_args()
                + ["-i", str(target_out), "-vf",
                   f"vidstabdetect=shakiness=8:accuracy=15:result={trf}",
                   "-f", "null", "-"],
                stage="stabilizing 2D (detect)",
                total_s=shot.dur,
                show=show_progress,
            )
            stab_chain = (f"vidstabtransform=input={trf}:smoothing={shot.smoothing}:"
                          f"maxshift={max_shift}:maxangle=0.04:crop=black:optzoom=0:zoom=0:"
                          f"interpol=bicubic,crop={w}:{h}:(iw-{w})/2:(ih-{h})/2{tail}")
            cmd2 = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
            if chosen_enc in ("vaapi", "h264_vaapi"):
                cmd2 += ["-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
                         "-filter_hw_device", "va",
                         "-hwaccel", "vaapi", "-hwaccel_device", "va"]
            else:
                cmd2 += hwaccel_input_args()
            cmd2 += ["-i", str(target_out), "-vf", stab_chain,
                     "-map", "0:v", "-map", "0:a?", "-c:a", "copy"]
            cmd2 += codec + ["-movflags", "+faststart", str(out)]
            run_progress(
                cmd2,
                stage=f"stabilizing 2D ({w}x{h})",
                total_s=shot.dur,
                show=show_progress,
            )
    return out


_LM_RE = re.compile(r"\(LM\s+(-?\d+)\s+(-?\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\)")


def verify_stability(path: Path, *, show_progress: bool = True) -> dict[str, float]:
    """Measure stability, edge-to-center divergence, and border cleanliness in one pass."""
    sw, sh = 640, 360
    dw, dh = 320, 180
    dur = 0.0
    try:
        meta = ffprobe(Path(path))
        dur = float(meta.get("format", {}).get("duration") or 0.0)
        vs = [s for s in meta.get("streams", []) if s.get("codec_type") == "video"]
        if vs:
            vw = int(vs[0].get("width") or 0)
            vh = int(vs[0].get("height") or 0)
            if vw > 0 and vh > 0:
                scale_f = 640.0 / max(vw, vh)
                sw, sh = max(64, even(round(vw * scale_f))), max(64, even(round(vh * scale_f)))
                scale_d = 320.0 / max(vw, vh)
                dw, dh = max(32, even(round(vw * scale_d))), max(32, even(round(vh * scale_d)))
    except Exception:
        pass
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        trf = td_p / "flow.trf"
        diff_log = td_p / "diff.txt"
        b_logs = [td_p / f"b{i}.txt" for i in range(4)]

        # Single-decode filter graph: luma diff + optical flow + 4x 4px edge border monitors
        fc = ";".join([
            "[0:v]split=6[v_diff][v_flow][v_t][v_b][v_l][v_r]",
            f"[v_diff]scale={dw}:{dh}:flags=fast_bilinear,format=gray,"
            f"tblend=all_mode=difference,signalstats,"
            f"metadata=print:key=lavfi.signalstats.YAVG:file={diff_log}[o_diff]",
            f"[v_flow]scale={sw}:{sh}:flags=fast_bilinear,format=yuv420p,"
            f"vidstabdetect=shakiness=8:accuracy=12:result={trf}[o_flow]",
            f"[v_t]crop=iw:4:0:0,signalstats,"
            f"metadata=print:key=lavfi.signalstats.YMIN:file={b_logs[0]}[o_t]",
            f"[v_b]crop=iw:4:0:ih-4,signalstats,"
            f"metadata=print:key=lavfi.signalstats.YMIN:file={b_logs[1]}[o_b]",
            f"[v_l]crop=4:ih:0:0,signalstats,"
            f"metadata=print:key=lavfi.signalstats.YMIN:file={b_logs[2]}[o_l]",
            f"[v_r]crop=4:ih:iw-4:0,signalstats,"
            f"metadata=print:key=lavfi.signalstats.YMIN:file={b_logs[3]}[o_r]",
        ])
        run_progress(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
            + hwaccel_input_args()
            + ["-i", str(path), "-filter_complex", fc,
               "-map", "[o_diff]", "-f", "null", "-",
               "-map", "[o_flow]", "-f", "null", "-",
               "-map", "[o_t]", "-f", "null", "-",
               "-map", "[o_b]", "-f", "null", "-",
               "-map", "[o_l]", "-f", "null", "-",
               "-map", "[o_r]", "-f", "null", "-"],
            stage=f"verifying stability",
            total_s=dur,
            show=show_progress,
        )

        vals = [float(m.group(1))
                for m in re.finditer(r"YAVG=([0-9.]+)", diff_log.read_text())] if diff_log.exists() else []
        if len(vals) >= 2:
            diffs = [abs(vals[i + 1] - vals[i]) for i in range(len(vals) - 1)]
            mean_diff = sum(vals) / len(vals)
            max_diff = max(vals)
            mean_jerk = sum(diffs) / len(diffs)
            max_jerk = max(diffs)
        else:
            mean_diff = max_diff = mean_jerk = max_jerk = 0.0

        # Parse optical-flow motion & edge-to-center divergence from vidstabdetect
        dxs: list[float] = []
        dys: list[float] = []
        drs: list[float] = []
        edivs: list[float] = []
        if trf.exists():
            for line in trf.read_text().splitlines():
                if not line.startswith("Frame"):
                    continue
                lms = _LM_RE.findall(line)
                pts = [(float(dx), float(dy), float(x) - sw / 2.0, float(y) - sh / 2.0)
                       for dx, dy, x, y, _sz, _c, q in lms if float(q) < 0.25]
                if not pts:
                    pts = [(float(dx), float(dy), float(x) - sw / 2.0, float(y) - sh / 2.0)
                           for dx, dy, x, y, _sz, _c, _q in lms]
                if not pts:
                    continue
                mdx = sorted(p[0] for p in pts)[len(pts) // 2]
                mdy = sorted(p[1] for p in pts)[len(pts) // 2]
                angs = [
                    ((dy - mdy) * rx - (dx - mdx) * ry) / (rx * rx + ry * ry)
                    for dx, dy, rx, ry in pts if rx * rx + ry * ry > (sw * 0.12) ** 2
                ]
                mda = math.degrees(sorted(angs)[len(angs) // 2]) if angs else 0.0
                dxs.append(abs(mdx))
                dys.append(abs(mdy))
                drs.append(abs(mda))
                c_pts = [p for p in pts if abs(p[2]) < sw * 0.2 and abs(p[3]) < sh * 0.2]
                e_pts = [p for p in pts if abs(p[2]) > sw * 0.3 or abs(p[3]) > sh * 0.3]
                if c_pts and e_pts:
                    mcx = sorted(p[0] for p in c_pts)[len(c_pts) // 2]
                    mcy = sorted(p[1] for p in c_pts)[len(c_pts) // 2]
                    edivs.append(
                        sum(math.hypot(p[0] - mcx, p[1] - mcy) for p in e_pts) / len(e_pts)
                    )

        # Count frames with pure-black (YMIN <= 2) border intrusion on any of the 4 edges
        border_series = [
            [float(m.group(1)) for m in re.finditer(r"YMIN=([0-9.]+)", bl.read_text())]
            if bl.exists() else []
            for bl in b_logs
        ]
        n_b = max((len(s) for s in border_series), default=0)
        black_frames = 0
        for fi in range(n_b):
            if any(fi < len(s) and s[fi] <= 2.0 for s in border_series):
                black_frames += 1

    return {
        "mean_diff": round(mean_diff, 2),
        "max_diff": round(max_diff, 2),
        "mean_jerk": round(mean_jerk, 2),
        "max_jerk": round(max_jerk, 2),
        "flow_dx": round(sum(dxs) / len(dxs), 2) if dxs else 0.0,
        "flow_dy": round(sum(dys) / len(dys), 2) if dys else 0.0,
        "flow_dr": round(sum(drs) / len(drs), 3) if drs else 0.0,
        "edge_div": round(sum(edivs) / len(edivs), 2) if edivs else 0.0,
        "black_borders": black_frames,
    }


def plan_dive_spec(plan: dict) -> DiveSpec | None:
    """Dive-case refraction settings declared in an edit plan, or ``None`` for bare-lens footage."""
    water = [(parse_time(a), parse_time(b)) for a, b in (plan.get("water") or [])]
    for sh in plan.get("shots", []):
        if str(sh.get("medium", "")).lower() == "water" or sh.get("underwater") is True:
            water.append((parse_time(sh["start"]), parse_time(sh["end"])))
    if not _dive_case_on(plan.get("dive_case", "on" if water else "off")):
        return None
    return DiveSpec(
        water_segments=tuple(water),
        air_fov=float(plan.get("air_fov", DEFAULT_DIVE_AIR_FOV)),
        water_fov=float(plan.get("water_fov", DEFAULT_DIVE_WATER_FOV)),
        water_cubic=float(plan.get("water_cubic", DEFAULT_DIVE_WATER_CUBIC)),
    )


def plan_uses_guard(plan: dict) -> bool:
    """Choosing the optics requires the source lenses, even if an older master exists."""
    return any(guard_mode(s.get("lens_guard", plan.get("lens_guard", "legacy"))) != "legacy"
               for s in plan.get("shots", []))


def plan_uses_dis(plan: dict) -> bool:
    """Whether a shot asks for DIS by name (the default does not count: :func:`plan_defaults_to_dis`)."""
    return any(s.get("parallax", plan.get("parallax")) == "dis" for s in plan.get("shots", []))


def resolve_parallax(mode, insv: Path | str | None, guard: str = "auto", dive: bool = False):
    """What ``"parallax": "auto"`` -- a plan that says nothing -- means for a clip: DIS where the camera and its
    calibration allow it, else the fine seam.  Every other setting is returned as it is."""
    if mode != "auto":
        return mode
    if dive or not insv or not Path(insv).is_file():
        return True
    from .disflow import usable
    return "dis" if usable(Path(insv), guard) else True


def plan_defaults_to_dis(plan: dict) -> bool:
    """Whether a shot says nothing about its seam and its clip is stitched with DIS for that reason."""
    dive = plan_dive_spec(plan) is not None
    return any(s.get("parallax", plan.get("parallax")) is None
               and resolve_parallax("auto", plan.get("insv"), s.get("lens_guard", plan.get("lens_guard", "legacy")), dive) == "dis"
               for s in plan.get("shots", []))


def plan_direct_insv(plan: dict) -> Path | None:
    """The ``.insv`` a plan can be rendered from directly (lenses -> flat view in one GPU pass, no
    equirect master), or ``None`` when the plan needs the master / proxy route.

    Dive cases, lens guard profiles and DIS (asked for or by default) require the original lenses.
    Other plans continue to use a master if one has already been stitched."""
    insv = plan.get("insv")
    if not insv:
        return None
    if (not plan_uses_dis(plan) and not plan_uses_guard(plan) and plan_dive_spec(plan) is None
            and plan.get("master") and Path(plan["master"]).exists() and not plan_defaults_to_dis(plan)):
        return None
    insv_p = Path(insv)
    if not insv_p.is_file() or parse_insv_calibration(insv_p) is None or not has_opencl():
        return None
    return insv_p


def ensure_plan_master(
    plan: dict,
    *,
    force: bool = False,
    show_progress: bool = True,
) -> Path | None:
    """Stitch ``plan['master']`` from ``plan['insv']`` honoring dive-case refraction settings."""
    master = plan.get("master")
    insv = plan.get("insv")
    if not master or not insv:
        return Path(master) if master and Path(master).exists() else None
    master_p = Path(master)
    if master_p.exists() and not force:
        return master_p
    insv_p = find_insv(master_p, explicit=insv)
    if insv_p is None:
        return None
    dive = plan_dive_spec(plan)
    return stitch_one(
        insv_p, master_p, quality="master",
        fov=float(plan.get("lens_fov", 190.0)),
        dive_case="on" if dive else "off",
        water_segments=list(dive.water_segments) if dive else [],
        air_fov=dive.air_fov if dive else DEFAULT_DIVE_AIR_FOV,
        water_fov=dive.water_fov if dive else DEFAULT_DIVE_WATER_FOV,
        water_cubic=dive.water_cubic if dive else DEFAULT_DIVE_WATER_CUBIC,
        force=force, quiet=not show_progress,
    )


def reframe_direct(insv: Path, shot: Shot, out: Path, dive: DiveSpec | None = None, *, out_w: int = 3840,
                 out_h: int = 2160, crf: int = 18, enc: str = "auto", audio: bool = True,
                 stabilize: bool | None = None, temporal_fill: bool = False,
                 finish: Finish | None = None,
                 show_progress: bool = True) -> Path:
    """Render one flat clip straight from the ``.insv`` lenses (see :func:`_reframe_direct`);
    ``dive`` carries the dive-case refraction settings, ``None`` means bare lenses; ``finish``
    the clean-up and look (:class:`look360.mctf.Finish`)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    chosen_enc = ("h264_vaapi" if has_vaapi() else "x264") if enc == "auto" else enc
    do_stab = shot.stabilize if stabilize is None else stabilize
    rotations = None
    if do_stab or shot.coord_frame == "world":
        with stage_progress(f"solving 3D gyro ({insv.name})", show=show_progress):
            rotations = build_flowstate_rotations(insv, horizon_lock=shot.horizon_lock)
        if rotations is None:
            raise LookError(f"{insv.name}: no IMU track for 3D stabilization (render with --no-stabilize)")
    else:
        # camera-locked view: yaw / pitch are plain camera-sphere angles on every frame
        ident: Mat3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        rotations = (ident,) * len(video_frame_index(insv)[0])
    one = _reframe_parts if shot.cuts else _reframe_direct      # with cuts: piece by piece, joined into one clip
    return one(insv, shot, out, rotations, dive, w=even(out_w), h=even(out_h),
               crf=crf, chosen_enc=chosen_enc, audio=audio,
               temporal_fill=temporal_fill, finish=finish,
               show_progress=show_progress)


def sphere_size(insv: Path) -> tuple[int, int]:
    """Size of the stitched sphere at the lenses' own resolution (5760x2880 for a 5.7K X4 clip)."""
    info = inspect(insv)
    if info.kind == "dual2":
        return even(info.width * 2), even(info.height)
    return even(info.width), even(info.width // 2)


def sphere_still(insv: Path, t: float, out: Path, *, width: int | None = None, quality: int = 3,
                 matrix: str = "bt601", seam_row: tuple[list[float], list[float]] | None = None,
                 fog: list | None = None, gpu_jpeg: bool = False, kernel_dir: Path | None = None,
                 calib=None, dis_map: Path | None = None) -> Path:
    """One frame of the stitched sphere (equirect) straight from a bare-lens camera file, as a
    JPEG: the frame nearest ``t`` through the factory-calibrated seam-flow stitch of a direct
    render, at the lenses' full resolution unless ``width`` asks for less.

    By default the seam is solved for that frame's neighbourhood and compiled into the kernels
    (~13 s per frame, half of it compilation).  ``seam_row`` -- the frame's seam parameters from a
    solution made earlier (:func:`look360.calib.seam_row`) -- is fed in as data instead: nothing is
    solved, and the kernel text is the same for every frame -- provided the kernel files also keep
    their place: ffmpeg stamps a kernel file's path into the program, so give a ``kernel_dir`` that
    stays (one call at a time per directory); the GPU driver's kernel cache then makes each frame
    after the first take about a second and a half.  ``fog`` (lens-fog tables,
    :func:`look360.fog.estimate_fog_tables`) takes the veil off the lenses first, as a render with
    ``"defog"`` does.

    ``matrix="bt709"`` leaves the picture in the camera's own YCbCr matrix instead of converting
    it to the one a JPEG is read with (for a reader that undoes that itself).  ``gpu_jpeg`` also
    encodes the JPEG on the GPU (VAAPI; full-range lenses only), which always leaves that matrix.

    ``dis_map`` (a file with the frame's map, :meth:`look360.disflow.Track.map`) stitches it with DIS
    instead of a seam; ``calib`` is then the calibration the map was made with."""
    info = inspect(insv)
    if calib is None:                       # given for lens frames that do not carry it themselves (a photo's, see photo.py)
        calib = parse_insv_calibration(insv)
    if calib is None:
        raise LookError(f"{insv.name}: no factory lens calibration (Record 0x0101)")
    pts, kf_pts = video_frame_index(insv)
    if len(pts) < 2:
        raise LookError(f"{insv.name}: cannot read video frame timestamps")
    f = min(len(pts) - 1, _nearest_frame(pts, t))
    seek_t, skip = _keyframe_seek_plan(pts, kf_pts, f, lead=0)
    full_w, _ = sphere_size(insv)
    w = full_w if not width else max(1024, min(full_w, even(width)))
    h = even(w // 2)
    # a JPEG is read as full-range BT.601; the lenses are BT.709 in their own range
    rng = "full" if _color_range(insv) == "pc" else "limited"
    out_matrix = "bt709" if matrix == "bt709" else "bt601"
    on_gpu = gpu_jpeg and rng == "full" and has_vaapi()
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        if kernel_dir is not None:
            td = Path(kernel_dir)
            td.mkdir(parents=True, exist_ok=True)

        def build(zero_copy: bool) -> list:
            extra: list[str] = []
            node, in_opts = flow_filter_graph(td, insv, info, calib, w=w, h=h, n_frames=1, pts=pts,
                                              frame_base=f, skip=skip, fog=fog, zero_copy=zero_copy, quiet=True,
                                              seam_row=None if dis_map else seam_row, dis_path=dis_map,
                                              extra_inputs=extra if dis_map or seam_row is not None else None)
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                   "-init_hw_device", f"vaapi=va:{VAAPI_DEV}", "-init_hw_device", "opencl=ocl@va",
                   "-filter_hw_device", "ocl"] + in_opts
            if seek_t > 0.0:
                cmd += ["-ss", f"{seek_t:.6f}"]
            cmd += ["-i", str(insv)] + extra
            if extra and not dis_map:
                rows.append(Path(extra[-1]))
            if on_gpu:
                return cmd + ["-filter_complex", f"{node},hwmap=derive_device=vaapi:reverse=1:extra_hw_frames=4[o]",
                              "-map", "[o]", "-frames:v", "1", "-c:v", "mjpeg_vaapi", "-global_quality", "90",
                              "-f", "image2", str(out)]
            return cmd + ["-filter_complex",
                          f"{node},hwdownload,format=nv12,scale=in_range={rng}:out_range=full:"
                          f"in_color_matrix=bt709:out_color_matrix={out_matrix},format=yuvj420p[o]",
                          "-map", "[o]", "-frames:v", "1", "-q:v", str(int(quality)), "-f", "image2", str(out)]

        try:
            # Two 3840x3840 streams (X4 Air) hang the GPU's decoder more often than not: 20 s until the driver has
            # reset it, for one frame that software decodes in a second or two.
            run_gpu_ffmpeg(build, stage="stitching one frame", n_frames=1, fps=info.fps or 30.0, show=False,
                           software=info.kind == "dual2" and info.width >= 3840)
        finally:
            for row in rows:
                row.unlink(missing_ok=True)
    return out


def sphere_dis(insv: Path, out: Path, *, lens_guard: str = "auto", size: tuple[int, int] | None = None,
               quality: str = "proxy", lrv: bool = True, crf: int | None = None, gop: int | None = None,
               show: bool = True) -> Path:
    """The whole clip as a sphere (equirect) stitched with DIS: what the editor plays from (``"proxy"``, H.264),
    or a full-size ``"master"`` (HEVC).

    The picture comes from the camera's small copy where that holds the same frames (``lrv``), else from
    the lens streams.  The maps are worked out while the picture is stitched and go to ffmpeg through a
    named pipe: as a file they would be 5 GB for seven minutes."""
    from .disflow import _proxy, calibration, small_copy, supported, write_maps
    calib = calibration(insv, lens_guard)
    if inspect(insv).kind != "dual2" or not supported(calib):
        raise LookError(f"{insv.name}: DIS needs an X4 or X4 Air clip with two lens streams and a known lens guard")
    if not has_opencl():
        raise LookError("DIS needs OpenCL")
    src = (_proxy(insv)[0] if lrv and quality == "proxy" else None) or insv
    info = inspect(src)
    optics = calib if src == insv else small_copy(calib, info.height, inspect(insv).height)
    w, h = size or (sphere_size(insv) if quality != "proxy" else
                    (2 * info.height, info.height) if src != insv else PROXY_SIZE)
    pts, _ = video_frame_index(insv)
    n, enc = len(pts), pick_encoder("auto", quality)
    tail, codec = encoder(enc, crf if crf is not None else 21 if quality == "proxy" else 22, gop)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        td, runs = Path(tmp), []

        def build(zero_copy: bool) -> list:
            pipe = td / f"maps{len(runs)}"                  # a run that is repeated gets its maps anew
            os.mkfifo(pipe)
            runs.append(pipe)

            def feed():
                try:
                    write_maps(pipe, insv, calib, 0.0, 0, n, True)
                except (LookError, OSError):
                    pass                                    # ffmpeg is gone, or gets too few maps: the count below tells

            threading.Thread(target=feed, daemon=True).start()
            extra: list[str] = []
            node, in_opts = flow_filter_graph(td, src, info, optics, w=w, h=h, n_frames=n, pts=pts, limited_out=True,
                                              zero_copy=zero_copy, quiet=True, dis_path=pipe, extra_inputs=extra)
            v = (f"{node},hwmap=derive_device=vaapi:reverse=1:extra_hw_frames=16[o]" if enc in ("vaapi", "h264_vaapi")
                 else f"{node},hwdownload,format=nv12{tail}[o]")
            return ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
                    "-init_hw_device", "opencl=ocl@va", "-filter_hw_device", "ocl", *in_opts, "-i", str(src), *extra,
                    "-filter_complex", v, "-map", "[o]", "-frames:v", str(n), "-map", "0:a:0?", "-c:a", "copy", *codec,
                    "-color_range", "tv", "-movflags", "+faststart", str(out)]

        try:
            run_gpu_ffmpeg(build, stage=f"stitching with DIS {w}x{h}", n_frames=n, fps=info.fps or 30.0, show=show)
        finally:
            for pipe in runs:                               # a writer that nobody ever read from waits in open()
                try:
                    os.close(os.open(pipe, os.O_RDONLY | os.O_NONBLOCK))
                except OSError:
                    pass
    got = len(video_frame_index(out)[0])
    if got != n:
        out.unlink(missing_ok=True)
        raise LookError(f"{insv.name}: DIS stitched {got} of {n} frames")
    return out


def sphere_strip(insv: Path, t0: float, t1: float, out_dir: Path, *, width: int = 3840, rows_for=None,
                 kernel_dir: Path | None = None, every: int = 1, max_frames: int = 40) -> list[tuple[float, Path]]:
    """The stitched sphere at the camera file's **key frames** between ``t0`` and ``t1``, as JPEGs in
    ``out_dir``: ``[(time, path), ...]``.

    A key frame decodes by itself, so only those frames are read (``-discard nokey``): an X4 clip has one
    every 0.67 s, and a stretch of a clip costs a twentieth of decoding it.  This is what the editor's
    detector and tracker look at -- frames with the camera's detail, a few per second, in one pass.
    ``rows_for(frame_index)`` gives a frame's seam parameters from a solution made earlier
    (:func:`look360.calib.seam_row`); without it the seam is left where the lenses meet, which shows as
    doubling close to the camera and is of no matter to a detector.  ``every`` takes every n-th key frame.
    The JPEGs are encoded on the GPU and hold the camera's BT.709 YCbCr (as :func:`sphere_still` with
    ``gpu_jpeg``)."""
    info = inspect(insv)
    calib = parse_insv_calibration(insv)
    if calib is None:
        raise LookError(f"{insv.name}: no factory lens calibration (Record 0x0101)")
    if _color_range(insv) != "pc" or not has_vaapi():
        raise LookError("a strip of key frames needs full-range lens streams and VAAPI")
    pts, kf_pts = video_frame_index(insv)
    keys = [k for k in kf_pts if t0 - 1e-3 <= k <= t1 + 1e-3][::max(1, int(every))][:max(1, int(max_frames))]
    if not keys:
        return []
    frames = [min(len(pts) - 1, _nearest_frame(pts, k)) for k in keys]
    plain = ([seam_base(info, calib)] * 72, [0.0] * 72)
    rows = [(rows_for(f) if rows_for else None) or plain for f in frames]
    full_w, _ = sphere_size(insv)
    w = max(1024, min(full_w, even(width)))
    h = even(w // 2)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("k*.jpg"):
        old.unlink()
    made: list[Path] = []
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(kernel_dir) if kernel_dir is not None else Path(tmp)
        td.mkdir(parents=True, exist_ok=True)

        def build(zero_copy: bool) -> list:
            extra: list[str] = []
            node, in_opts = flow_filter_graph(td, insv, info, calib, w=w, h=h, n_frames=len(keys), pts=pts,
                                              frame_base=frames[0], skip=0, zero_copy=zero_copy, quiet=True,
                                              seam_rows=rows, extra_inputs=extra)
            made.append(Path(extra[-1]))
            cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                   "-init_hw_device", f"vaapi=va:{VAAPI_DEV}", "-init_hw_device", "opencl=ocl@va",
                   "-filter_hw_device", "ocl"] + in_opts + ["-discard", "nokey"]
            if keys[0] > 0.001:
                cmd += ["-ss", f"{keys[0] - 0.0005:.6f}"]
            cmd += ["-i", str(insv)] + extra
            if every > 1:                 # every n-th of the key frames that arrive
                node = node.replace(f"trim=start_frame=0:end_frame={len(keys)},",
                                    f"select='not(mod(n\\,{int(every)}))',trim=start_frame=0:end_frame={len(keys)},")
            return cmd + ["-filter_complex", f"{node},hwmap=derive_device=vaapi:reverse=1:extra_hw_frames=4[o]",
                          "-map", "[o]", "-frames:v", str(len(keys)), "-fps_mode", "passthrough",
                          "-c:v", "mjpeg_vaapi", "-global_quality", "80", "-f", "image2", str(out_dir / "k%04d.jpg")]

        try:
            run_gpu_ffmpeg(build, stage="stitching key frames", n_frames=len(keys), fps=info.fps or 30.0, show=False)
        finally:
            for row in made:
                row.unlink(missing_ok=True)
    got = sorted(out_dir.glob("k*.jpg"))
    return list(zip(keys, got))


def frame_picture(plan: dict, t: float, out: Path, *, shot: int | None = None, out_w: int | None = None,
                  out_h: int | None = None, aspect: str | None = None, look: str | None = None,
                  grade: dict | None = None, quality: int = 2, show_progress: bool = True) -> Path:
    """One frame of a plan as a picture (a JPEG, or a PNG if ``out`` is named so): the frame nearest
    ``t`` as a render of the plan shows it -- the view the shot's keyframes give at that moment,
    its look and its corrections -- but without the shot's fades and at the footage's own speed.

    Nothing is built into the kernels for this.  The quarter second on either side of the frame
    is rendered the usual way into a temporary clip, at a quantiser the eye cannot tell from the
    kernel's output (QP 6), and the one frame is taken out of it: the picture is the film's frame
    (the clean-up pass even sees its true neighbours), at the price of fifteen frames for one.
    The fog map is still measured over the whole shot, as for the film."""
    insv = Path(str(plan.get("insv") or ""))
    if not insv.is_file() or parse_insv_calibration(insv) is None or not has_opencl():
        raise LookError("a picture of a frame needs a plan whose 'insv' can be rendered directly "
                        "(camera file with lens calibration, OpenCL)")
    raws = plan.get("shots") or []
    pts, _ = video_frame_index(insv)
    if len(pts) < 2:
        raise LookError(f"{insv.name}: cannot read video frame timestamps")
    f = _nearest_frame(pts, float(t))
    inside = [i for i, r in enumerate(raws) if isinstance(r, dict)
              and float(parse_time(r.get("start", 0))) - 0.02 <= pts[f] <= float(parse_time(r.get("end", 0))) + 0.02]
    if shot is None:
        if not inside:
            raise LookError(f"no shot of the plan holds {pts[f]:.2f} s")
        shot = inside[0]
    if not 0 <= shot < len(raws) or not isinstance(raws[shot], dict):
        raise LookError("no such shot")
    raw = raws[shot]
    s0, s1 = float(parse_time(raw.get("start", 0))), float(parse_time(raw.get("end", 0)))
    fs, fe = _nearest_frame(pts, s0), min(len(pts) - 1, _nearest_frame(pts, s1))
    if not fs <= f <= fe:
        raise LookError(f"{pts[f]:.2f} s is outside shot {shot + 1} ({s0:.2f}-{s1:.2f} s)")
    cuts = clean_cuts(raw.get("cuts"), s0, s1, f"shot {shot + 1}")
    if cuts:                                            # the frame's neighbours are those of its own piece
        part = next(((a, b) for a, b in shot_parts(Shot(start=s0, end=s1, cuts=cuts), pts) if a <= f < b), None)
        if part is None:
            raise LookError(f"{pts[f]:.2f} s is cut out of shot {shot + 1}")
        fs, fe = part[0], part[1] - 1
    f0, f1 = max(fs, f - 7), min(fe, f + 7)
    if f1 - f0 < 1:                                     # a shot of one frame: the renderer wants two
        f0, f1 = max(0, min(f0, len(pts) - 2)), max(1, min(f0, len(pts) - 2)) + 1
    mini = {k: v for k, v in raw.items() if k not in ("speeds", "cuts")}
    mini.update(name="frame", start=pts[f0], end=pts[f1], fade=[0.0, 0.0], speed=1.0)
    mini.setdefault("defog_span", [s0, s1])            # the lens fog of the shot, not of half a second
    one = {k: v for k, v in plan.items() if k not in ("objects", "master", "source")}
    one["shots"] = [mini]
    for d in (one, mini):                              # a picture file has 8 bits
        d.pop("bits", None)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="look360_frame_") as td:
        clip, _ = render_plan(None, one, Path(td), out_w=out_w, out_h=out_h, aspect=aspect, crf=6, audio=False,
                              direct=True, look=look, grade=grade, show_progress=show_progress)[0]
        # the clip is BT.709, limited range; a JPEG is BT.601, full range; a PNG is RGB
        conv = ("scale=in_color_matrix=bt709:in_range=tv:out_color_matrix=bt601:out_range=pc,format=yuvj444p"
                if out.suffix.lower() in (".jpg", ".jpeg") else "scale=in_color_matrix=bt709:in_range=tv,format=rgb24")
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", clip,
             "-vf", f"select=eq(n\\,{f - f0}),{conv}", "-frames:v", "1", "-q:v", str(int(quality)), out])
    return out


def join_clips(clips: list[Path], out: Path, fades: list[tuple[float, float]] | None = None) -> Path:
    """Join rendered shots into one film **without re-encoding the picture** (concat demuxer, stream
    copy -- the shots must come from the same render settings).  Each shot's sound is cut to the
    length of its picture and faded like the picture (``fades``: ``(in_s, out_s)`` per shot, as
    rendered by the shots' own ``"fade"``), then encoded once; shots without sound give a silent film.
    """
    clips = [Path(c) for c in clips]
    if not clips:
        raise LookError("nothing to join")
    fades = list(fades or []) + [(0.0, 0.0)] * len(clips)
    durs, has_audio = [], []
    for c in clips:
        meta = ffprobe(c)
        v = next((s for s in meta.get("streams", []) if s.get("codec_type") == "video"), None)
        if v is None:
            raise LookError(f"{c.name}: no video stream")
        durs.append(float(v.get("duration") or meta.get("format", {}).get("duration") or 0.0))
        has_audio.append(any(s.get("codec_type") == "audio" for s in meta.get("streams", [])))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "list.txt"
        quote = "'\\''"                                    # a single quote inside a concat list entry
        lst.write_text("".join("file '" + str(c.resolve()).replace("'", quote) + "'\n" for c in clips))
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst)]
        if all(has_audio):
            parts = []
            for i, (c, d, (fi, fo)) in enumerate(zip(clips, durs, fades)):
                cmd += ["-vn", "-i", str(c)]
                chain = f"[{i + 1}:a]apad,atrim=end={d:.6f},asetpts=PTS-STARTPTS"
                if fi > 0.0:
                    chain += f",afade=t=in:st=0:d={fi:.3f}"
                if fo > 0.0:
                    chain += f",afade=t=out:st={max(0.0, d - fo):.6f}:d={fo:.3f}"
                parts.append(chain + f"[a{i}]")
            parts.append("".join(f"[a{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=0:a=1[a]")
            cmd += ["-filter_complex", ";".join(parts), "-map", "0:v", "-c:v", "copy", "-map", "[a]",
                    "-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-map", "0:v", "-c:v", "copy", "-an"]
        cmd += ["-movflags", "+faststart", str(out)]
        run(cmd)
    return out


def render_plan(info: MediaInfo | None, plan: dict, out_dir: Path, *, out_w: int | None = None,
                out_h: int | None = None, aspect: str | None = None,
                crf: int = 18, preset: str = "medium",
                interp: str = "cube", audio: bool = True,
                stabilize: bool | None = None,
                insv: Path | str | None = None,
                direct: bool = False,
                temporal_fill: bool = False,
                denoise: int | str | None = None,
                finish_over: dict | None = None,
                defog: float | None = None,
                look: str | None = None,
                grade: dict | None = None,
                show_progress: bool = True) -> list[tuple[Path, Shot]]:
    """Render every shot in a plan (defaults to 4K UHD); returns [(path, shot)].

    ``direct`` renders straight from the plan's ``.insv`` (see :func:`plan_direct_insv`);
    otherwise ``info`` is the stitched equirect master / proxy the shots are reframed from.
    A direct render honours the plan's (and each shot's) ``"denoise"``, ``"grade"`` and ``"fade"``
    (see :class:`look360.mctf.Finish`); ``denoise`` overrides the plan's setting.  ``look`` (a name
    from :data:`look360.mctf.LOOKS`) replaces the look of every shot, ``grade`` changes single
    values on top of whatever look is in force.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    shots = plan_shots(plan)
    insv_src = insv or plan.get("insv")
    plan_aspect = aspect or plan.get("aspect")
    w, h = resolve_aspect_size(plan_aspect, out_w, out_h)
    dive = plan_dive_spec(plan) if direct else None
    if direct and not insv_src:
        raise LookError("direct render needs a plan with an 'insv' source")
    if not direct and plan_uses_dis(plan):
        raise LookError("DIS needs a direct render from the original dual-stream insv")
    if not direct and plan_uses_guard(plan):
        raise LookError("lens guard correction needs a direct render from the original insv (without --from-master)")
    if not direct and info is None:
        raise LookError("render needs a stitched master / proxy (or a plan with 'insv')")
    results = []
    for i, sh in enumerate(shots, 1):
        if show_progress:
            print(f"[{i}/{len(shots)}] {sh.label()}  ({w}x{h})")
        out = out_dir / f"{i:02d}_{sh.safe_name}.mp4"
        if direct:
            raw = plan.get("shots", [])
            fin = Finish.from_plan(plan, raw[i - 1] if i - 1 < len(raw) and isinstance(raw[i - 1], dict) else None,
                                   look=look, grade=grade)
            if denoise is not None:
                n, guided = denoise_value(denoise)
                fin = dataclasses.replace(fin, denoise=n, guided=guided)
            if finish_over:
                fin = dataclasses.replace(fin, **finish_over)
            if defog is not None:
                fin = dataclasses.replace(fin, defog=max(0.0, float(defog)))
            reframe_direct(Path(insv_src), sh, out, dive, out_w=w, out_h=h, crf=crf,
                         audio=audio, stabilize=stabilize, temporal_fill=temporal_fill,
                         finish=fin, show_progress=show_progress)
        else:
            if sh.curve > 0.0 or sh.curves:
                raise LookError(f"shot '{sh.name}': \"curve\" needs a direct render (a plan with 'insv', "
                                "without --from-master)")
            if any(v and not (k == "bits" and v == 8) for k, v in (finish_over or {}).items()):
                raise LookError("lens corrections and 10 bit need a direct render (a plan with 'insv', without --from-master)")
            if look or grade:
                raise LookError("a look / grade needs a direct render (a plan with 'insv', without --from-master)")
            if sh.retimed:
                raise LookError(f"shot '{sh.name}': \"speed\" needs a direct render (a plan with 'insv', "
                                "without --from-master)")
            if sh.cuts:
                raise LookError(f"shot '{sh.name}': \"cuts\" need a direct render (a plan with 'insv', "
                                "without --from-master)")
            reframe(info, sh, out, out_w=w, out_h=h, crf=crf,
                    preset=preset, interp=interp, audio=audio,
                    stabilize=stabilize, insv=insv_src,
                    show_progress=show_progress)
        results.append((out, sh))
    return results
