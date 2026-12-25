"""Auto enhance: the picture controls of a shot set from what the shot looks like.

A few key frames along the shot's own camera path are looked at -- the view the film will show, small --
and the usual controls are worked out from them, once for the whole shot, so nothing pumps while it plays.
The result is an ordinary ``"grade"``: it is written into the plan (or the editor's sliders), can be read
there and changed by hand.  There is no hidden state and nothing is learned: each control answers one
measured fault, and a picture without that fault leaves it alone.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .calib import parse_insv_calibration, raw_frames
from .mctf import GRADE_LIMITS, GRADE_NEUTRAL
from .media import inspect
from .seamlens import _bilinear, lens_uv
from .util import LookError, hwaccel_input_args

VIEW_W = 192                     # width of the little views that are measured
FRAMES = 9


def _rays(w: int, h: int, half: float, d: float) -> np.ndarray:
    """Directions of a view's pixels (``half``: half image-plane width, ``d``: projection), y up."""
    x = ((np.arange(w) + 0.5) / w * 2 - 1) * half
    y = (1 - (np.arange(h) + 0.5) / h * 2) * half * h / w
    x, y = np.meshgrid(x, y)
    k2 = (x * x + y * y) / (d + 1.0) ** 2
    c = (np.sqrt(np.maximum(0.0, 1.0 + k2 * (1.0 - d * d))) - k2 * d) / (1.0 + k2) if d > 0 else np.ones_like(x)
    s = (d + c) / (d + 1.0) if d > 0 else 1.0
    v = np.stack([x * s, y * s, c], -1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _project(cal, crop_ratio: float, d: np.ndarray, rear: bool, size: int):
    s = -1.0 if rear else 1.0
    q = np.stack([s * d[..., 0], -d[..., 1], s * d[..., 2]], -1) @ np.array(cal.rot).T
    x, y, _ = lens_uv(cal, crop_ratio, q)
    return x * size - 0.5, y * size - 0.5


def shot_views(insv: Path, shot, *, aspect: float = 16 / 9, frames: int = FRAMES) -> np.ndarray:
    """Small pictures of what a shot shows, ``[n, h, w, 3]`` (Y, Cb, Cr; full range, 0..1)."""
    from .shots import _to_world_keyframes, _view_matrices, build_flowstate_rotations, video_frame_index, _nearest_frame
    info = inspect(insv)
    calib = parse_insv_calibration(insv, shot.lens_guard or "legacy")
    if calib is None or info.kind != "dual2":
        raise LookError(f"{Path(insv).name}: auto enhance needs a camera file with a stream per lens")
    pts, kf = video_frame_index(insv)
    a, b = _nearest_frame(pts, shot.start), max(_nearest_frame(pts, shot.start) + 1, _nearest_frame(pts, shot.end))
    rot = build_flowstate_rotations(insv, horizon_lock=shot.horizon_lock)
    if rot is None:
        ident = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        rot = (ident,) * len(pts)
    mats = _view_matrices(_to_world_keyframes(shot, pts, rot), pts, rot, a, b + 1, shot.easing, shot.curve, shot.curves)
    keys = sorted({_nearest_frame(pts, k) for k in kf})
    cuts = [(_nearest_frame(pts, c[0]), _nearest_frame(pts, c[1])) for c in (shot.cuts or [])]
    inside = [k for k in keys if a <= k <= b and not any(c0 <= k < c1 for c0, c1 in cuts)]
    if not inside:                                 # a shot between two key frames: the nearest one, seen from its place
        inside = [min(keys, key=lambda k: abs(k - (a + b) / 2))]
    want = sorted({inside[int(round(i))] for i in np.linspace(0, len(inside) - 1, min(frames, len(inside)))})
    size = 480
    first = want[0]
    span = keys[keys.index(first):keys.index(want[-1]) + 1]
    fc = (f"[0:v:0]scale={size}:{size}:flags=area:out_range=full,format=yuv444p[a];"
          f"[0:v:1]scale={size}:{size}:flags=area:out_range=full,format=yuv444p[b];[a][b]vstack[o]")
    cmd = (["ffmpeg", "-v", "error"] + hwaccel_input_args() + ["-discard", "nokey"]
           + (["-ss", f"{pts[first] - 0.0005:.6f}"] if pts[first] > 0.001 else [])
           + ["-i", str(insv), "-filter_complex", fc, "-map", "[o]", "-frames:v", str(len(span)), "-fps_mode", "passthrough",
              "-f", "rawvideo", "-pix_fmt", "yuv444p", "-"])
    w = VIEW_W if aspect >= 1 else max(64, int(VIEW_W * aspect))
    h = max(48, int(round(w / aspect)))
    out = []
    for k, buf in zip(span, raw_frames(cmd, size * size * 6)):
        if k not in want:
            continue
        lens = np.frombuffer(buf, np.uint8).reshape(3, 2, size, size).astype(np.float32) / 255.0
        m = mats[min(max(k, a), b) - a]
        d = _rays(w, h, m[9], m[10] if len(m) > 10 else shot.curve) @ np.array(m[:9]).reshape(3, 3).T
        fx, fy = _project(calib.front, calib.crop_ratio, d, False, size)
        rx, ry = _project(calib.rear, calib.crop_ratio, d, True, size)
        front = d[..., 2] >= 0
        out.append(np.stack([np.where(front, _bilinear(lens[c, 0], fx, fy), _bilinear(lens[c, 1], rx, ry)) for c in range(3)], -1))
    if not out:
        raise LookError(f"{Path(insv).name}: no key frame to measure in this shot")
    return np.stack(out)


def auto_grade(views: np.ndarray, strength: float = 1.0) -> dict[str, float]:
    """The controls for a shot's views (:func:`shot_views`); empty where the picture needs nothing."""
    y = np.clip(views[..., 0], 0, 1)
    u, v = views[..., 1] - 128 / 255, views[..., 2] - 128 / 255
    p = {q: float(np.percentile(y, q)) for q in (0.5, 5, 25, 50, 75, 95, 99.5)}
    ramp = lambda x, a, b: float(np.clip((x - a) / (b - a), 0.0, 1.0))                                       # noqa: E731
    dark = float((y < 0.22).mean())                # share of the picture in deep shade
    burnt = float((y > 0.90).mean())
    g: dict[str, float] = {}
    # haze: the darkest tones are not dark.  Cut most of the way to them, never past one pixel in 200
    if p[0.5] > 0.035:
        g["black"] = min(0.16, 0.8 * (p[0.5] - 0.02))
    if p[99.5] < 0.93:
        g["white"] = max(0.80, p[99.5] + 0.35 * (1.0 - p[99.5]))
    lo, hi = g.get("black", 0.0), g.get("white", 1.0)
    mid = (min(max(p[50], lo + 0.02), hi) - lo) / (hi - lo)
    # deep shade beside bright parts: open it; bright cloud: bring it back
    g["shadows"] = 0.55 * ramp(dark, 0.10, 0.45)
    g["highlights"] = -0.55 * ramp(burnt, 0.02, 0.22)
    # brightness (hardly ever down: a bright sea is not a fault): halfway (on the exponent) to a middle of 0.44, less where shadows are opened already
    e = math.log(0.44) / math.log(min(0.92, max(0.06, mid)))
    g["brightness"] = float(np.clip(-0.5 * math.log2(e), -0.10, 0.6)) - 0.35 * g["shadows"] * (1 if mid < 0.44 else 0)
    # flat: the middle half of the tones lies close together
    spread = (p[75] - p[25]) / (hi - lo)
    g["contrast"] = 0.30 * (1.0 - ramp(spread, 0.14, 0.42))
    # colour: what is short of it gets some, by the median chroma of what is neither black nor white
    ok = (y > 0.12) & (y < 0.9)
    chroma = np.hypot(u, v)
    c50 = float(np.median(chroma[ok])) if ok.sum() > 100 else 0.1
    g["vibrance"] = 0.55 * (1.0 - ramp(c50, 0.02, 0.13))
    # a cast: grey things that are not grey.  Only a third of it goes: evening light is meant to be warm
    grey = ok & (chroma < 0.06) & (y > 0.25)
    if grey.mean() > 0.08:
        cu, cv = float(np.median(u[grey])) * 255, float(np.median(v[grey])) * 255
        t = (cu * 0.8 + cv) / (0.5 + 0.4)
        w = cu - 0.5 * t
        if abs(w) > 2.0:
            g["warmth"] = float(np.clip(w / 3.0, -4, 4))
        if abs(t) > 3.0:
            g["tint"] = float(np.clip(-t / 3.0, -4, 4))
    g["clarity"] = 0.12
    out = {}
    for k, val in g.items():
        n = GRADE_NEUTRAL[k]
        lo_, hi_ = GRADE_LIMITS[k]
        x = min(hi_, max(lo_, n + (val - n) * strength))
        if abs(x - n) >= (0.5 if k in ("warmth", "tint") else 0.02):
            out[k] = round(x, 3)
    return out


def enhance_shot(insv: Path, shot, *, aspect: float = 16 / 9, strength: float = 1.0) -> dict[str, float]:
    """:func:`auto_grade` for one shot of a camera file."""
    return auto_grade(shot_views(Path(insv), shot, aspect=aspect), strength)


def enhance_plan(plan: dict, *, strength: float = 1.0, aspect: float | None = None, tell=None) -> dict:
    """A copy of the plan with every shot's ``"grade"`` set for it (over the look and values it has)."""
    from .shots import plan_shots, resolve_aspect_size
    insv = Path(str(plan.get("insv") or ""))
    if not insv.is_file():
        raise LookError("auto enhance looks at the camera file: the plan needs an 'insv' that is there")
    if aspect is None:
        w, h = resolve_aspect_size(plan.get("aspect"), None, None)
        aspect = w / h
    raws = []
    for raw, shot in zip(plan.get("shots") or [], plan_shots(plan)):
        got = enhance_shot(insv, shot, aspect=aspect, strength=strength)
        raws.append({**raw, "grade": {**(raw.get("grade") or {}), **got}})
        if tell:
            tell(shot, got)
    return {**plan, "shots": raws}
