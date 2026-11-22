"""Propose an edit plan by scoring yaw candidates on how much is happening.

This is a *proposal*, not a verdict.  The agent (or a person) looks at the
contact sheets, then edits the emitted JSON.  The score is temporal motion
energy in a small tile: a direction where something moves is usually more
worth cutting to than an empty sky.

Plan files carry both the file used for planning (fast proxy) and an optional
master to render from::

    {"source": "processed/proxies/clip.mp4",
     "master": "processed/masters/clip.mp4",
     "lens_fov": 200.0,
     "shots": [{"name": "w0", "start": 0.0, "end": 6.0,
                "yaw": [120, 120], "pitch": [0, 0], "fov": 95,
                "score": 3.21, "note": "motion peak; runner-up yaw 180"}]}
"""
from __future__ import annotations

import re
import tempfile
from pathlib import Path

from .media import MediaInfo, inspect, paired_proxy
from .stitch import dual_lens_graph, flat_graph, v_fov
from .util import LookError, even, fmt_ts, hwaccel_input_args, run, run_progress, wrap_deg


def motion_score(info: MediaInfo, start: float, dur: float, yaw: float, *,
                 pitch: float = 0.0, h_fov: float = 100.0,
                 size: tuple[int, int] = (160, 90), fps: float = 6.0) -> float:
    """Mean frame-to-frame luma difference in a small view at `yaw`."""
    w, h = even(size[0]), even(size[1])
    graph = flat_graph(info, w, h, yaw=yaw, pitch=pitch, h_fov=h_fov, label="[o]")
    chain = (f"{graph};[o]fps={fps},tblend=all_mode=difference,"
             "signalstats,metadata=print:key=lavfi.signalstats.YAVG:file=-")
    out = run(["ffmpeg", "-hide_banner", "-loglevel", "error"]
              + hwaccel_input_args()
              + ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(info.path),
                 "-filter_complex", chain, "-f", "null", "-"])
    vals = [float(m.group(1)) for m in re.finditer(r"YAVG=([0-9.]+)", out)]
    return sum(vals) / len(vals) if vals else 0.0


def _score_all_yaws(info: MediaInfo, yaws: list[float], *, pitch: float = 0.0,
                    h_fov: float = 95.0, size: tuple[int, int] = (160, 90),
                    fps: float = 6.0) -> list[list[tuple[float, float]]]:
    """Single-pass motion scoring across the whole clip for all `yaws` at once.

    Returns a list (one per yaw) of ``[(pts_time, yavg), ...]`` samples.
    """
    src_info = info
    if info.kind == "dual2":
        lrv = paired_proxy(info.path)
        if lrv is not None:
            src_info = inspect(lrv)
    w, h = even(size[0]), even(size[1])
    vf = v_fov(h_fov, w, h)
    n_y = len(yaws)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        if src_info.kind == "equirect":
            parts = [f"[0:v]fps={fps},split={n_y}" + "".join(f"[s{i}]" for i in range(n_y))]
        else:
            eq_w, eq_h = 720, 360
            parts = [
                dual_lens_graph(src_info, eq_w, eq_h, pre_filter=f"fps={fps}",
                                interp="near", label="[eq]"),
                f"[eq]split={n_y}" + "".join(f"[s{i}]" for i in range(n_y)),
            ]
        for i, y in enumerate(yaws):
            parts.append(
                f"[s{i}]v360=equirect:flat:yaw={wrap_deg(y):.4f}:pitch={pitch:.4f}:"
                f"h_fov={h_fov:g}:v_fov={vf:.4f}:w={w}:h={h}:interp=near,"
                f"format=gray,tblend=all_mode=difference,signalstats,"
                f"metadata=print:key=lavfi.signalstats.YAVG:file={td_path}/y{i}.txt[o{i}]"
            )
        cmd = (["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
               + hwaccel_input_args()
               + ["-i", str(src_info.path), "-filter_complex", ";".join(parts)])
        for i in range(n_y):
            cmd += ["-map", f"[o{i}]", "-f", "null", "-"]
        run_progress(cmd, stage=f"scoring motion ({n_y} yaws)", total_s=src_info.duration)
        series: list[list[tuple[float, float]]] = []
        pt_re = re.compile(r"pts_time:([0-9.]+)")
        yv_re = re.compile(r"YAVG=([0-9.]+)")
        for i in range(n_y):
            samples: list[tuple[float, float]] = []
            t_cur = 0.0
            txt = (td_path / f"y{i}.txt").read_text() if (td_path / f"y{i}.txt").exists() else ""
            for line in txt.splitlines():
                mt = pt_re.search(line)
                if mt:
                    t_cur = float(mt.group(1))
                    continue
                my = yv_re.search(line)
                if my:
                    samples.append((t_cur, float(my.group(1))))
            series.append(samples)
        return series


def windows(duration: float, clip: float) -> list[tuple[float, float]]:
    """Split a clip into near-equal windows of roughly `clip` seconds."""
    if duration <= 0:
        return []
    n = max(1, int(round(duration / max(0.5, clip))))
    step = duration / n
    return [(i * step, min(duration, (i + 1) * step)) for i in range(n)]


def make_plan(info: MediaInfo, *, clip: float = 6.0,
              yaws=(0.0, 60.0, 120.0, 180.0, 240.0, 300.0), pitch: float = 0.0,
              fov: float = 95.0, master: str | None = None, min_len: float = 2.0,
              log=print) -> dict:
    """Score each yaw per time window in a single GPU-decoded pass and emit a plan dict."""
    if info.duration <= 0:
        raise LookError(f"{info.path.name}: no duration to plan over")
    yaws_l = [float(y) for y in yaws]
    wins = windows(info.duration, clip)
    series = _score_all_yaws(info, yaws_l, pitch=pitch, h_fov=fov)
    shots = []
    total = len(wins) * len(yaws_l)
    done = 0
    for wi, (a, b) in enumerate(wins):
        if b - a < min_len and shots:
            continue                     # fold a short tail into the previous shot
        scores = []
        for yi, y in enumerate(yaws_l):
            vals = [v for t, v in series[yi] if a <= t <= b]
            mean_v = sum(vals) / len(vals) if vals else 0.0
            scores.append((mean_v, y))
            done += 1
        scores.sort(reverse=True)
        best, best_yaw = scores[0]
        runner = scores[1] if len(scores) > 1 else None
        log(f"  [{done}/{total}] window {fmt_ts(a)}-{fmt_ts(b)}: "
            f"best yaw {best_yaw:g} (motion {best:.2f})")
        note = "motion peak"
        if runner:
            note += f"; runner-up yaw {runner[1]:g} ({runner[0]:.2f})"
        shots.append({
            "name": f"w{wi}",
            "start": round(a, 3),
            "end": round(b, 3),
            "yaw": [best_yaw, best_yaw],
            "pitch": [pitch, pitch],
            "fov": fov,
            "score": round(best, 4),
            "note": note,
        })
    if not shots:
        raise LookError("no windows to plan")
    return {
        "source": str(info.path),
        "master": master,
        "lens_fov": info.lens_fov,
        "clip": clip,
        "candidates": yaws_l,
        "shots": shots,
    }


def plan_source(plan: dict) -> str:
    """File to render from: the master if it exists, else the planning source."""
    from pathlib import Path
    master = plan.get("master")
    if master and Path(master).exists():
        return master
    return plan["source"]


def summarise(plan: dict) -> str:
    shots = plan.get("shots", [])
    total = sum(float(s.get("end", 0)) - float(s.get("start", 0)) for s in shots)
    tail = f", {len(shots)} shots, {fmt_ts(total)}"
    return f"{plan_source(plan)}{tail}"
