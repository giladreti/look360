"""Seeing tools: perspective stills and labeled contact sheets.

These exist so an agent (or a person) can *look* at footage and choose angles.
A raw fisheye file is projected straight to flat views, so a preview never pays
for a full equirect pass.  Every sheet writes a companion ``index.json`` mapping
each tile back to ``(time, yaw)``.
"""
from __future__ import annotations

import json
from pathlib import Path

from .media import MediaInfo, inspect, paired_proxy
from .stitch import (PREVIEW_SIZE, dual_lens_graph, equirect_graph,
                     flat_graph, lens_graph, project_to, projection_size,
                     resolve_projection, v_fov)
from .util import LookError, even, find_font, hwaccel_input_args, parse_time, run, run_progress, wrap_deg

FONT = find_font()


def _font() -> str:
    return f"fontfile={FONT}:" if FONT else ""


def _label(text: str, size: int = 15) -> str:
    return (f"drawtext={_font()}text='{text}':x=6:y=6:fontsize={size}:"
            "fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=4")


def _pack(info: MediaInfo, swap: bool, w: int, h: int,
          fov: float | None = None, pre_filter: str = "",
          label: str = "[pk]") -> str:
    """Chain yielding the stitched sphere (or the source as-is).

    Tiles are cut from the stitched sphere, not from the raw lenses: a flat
    view built straight off one fisheye circle would not match the delivered
    video, and views that straddle the seam would show the join.
    """
    if info.kind in ("dual2", "dfisheye"):
        return dual_lens_graph(info, w, h, fov=fov, swap=swap,
                               pre_filter=pre_filter, label=label)
    if pre_filter:
        return f"[0:v]{pre_filter}{label}"
    return f"[0:v]null{label}"


def _project(yaw: float, pitch: float, h_fov: float, w: int, h: int) -> str:
    """v360 call taking an equirect frame to a flat view (no input label)."""
    return (f"v360=equirect:flat:yaw={wrap_deg(yaw):.4f}:pitch={pitch:.4f}:"
            f"h_fov={h_fov:g}:v_fov={v_fov(h_fov, w, h):.4f}:w={w}:h={h}")


def _eq_size(tile_w: int, tfov: float) -> tuple[int, int]:
    """Equirect size that resolves one `tile_w` tile at `tfov` degrees."""
    need = round(tile_w * 360.0 / max(1.0, tfov))
    w = even(min(4096, max(PREVIEW_SIZE[0], need)))
    return w, even(w // 2)


def view_png(info: MediaInfo, out: Path, *, t="0", yaw: float = 0.0,
             pitch: float = 0.0, fov: float = 90.0, w: int = 1600, h: int = 900,
             stream: int | None = None, lens_fov: float | None = None,
             swap: bool = False) -> Path:
    """Render one flat perspective still."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if stream is not None:
        if info.kind != "dual2":
            raise LookError("--stream needs a raw two-stream .insv")
        graph = lens_graph(info, stream, w, h, yaw=yaw, pitch=pitch, h_fov=fov,
                           fov=lens_fov, label="[o]")
    else:
        graph = flat_graph(info, w, h, yaw=yaw, pitch=pitch, h_fov=fov,
                           fov=lens_fov, swap=swap, label="[o]")
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-ss", str(parse_time(t)), "-i", str(info.path),
         "-filter_complex", f"{graph};[o]format=rgb24[rgb]",
         "-map", "[rgb]", "-frames:v", "1", str(out)])
    return out


def still_png(info: MediaInfo, out: Path, *, t="0", eq: tuple[int, int] = (2880, 1440),
              crop: tuple[int, int, int, int] | None = None, out_w: int = 1600,
              fov: float | None = None, swap: bool = False,
              projection: str = "equirect", proj_fov: float | None = None,
              proj_pitch: float | None = None) -> Path:
    """One frame of the sphere, in any output projection, for inspection."""
    out.parent.mkdir(parents=True, exist_ok=True)
    proj = resolve_projection(projection)
    graph = equirect_graph(info, eq[0], eq[1], fov=fov, swap=swap, label="[eq]")
    if proj.proj != "equirect":
        ow, oh = projection_size(proj, eq[1])
        graph += ";" + project_to("[eq]", proj, ow, oh, fov=proj_fov,
                                   pitch=proj_pitch, label="[pj]")
        tail = f"[pj]scale={out_w}:-2:flags=lanczos"
    elif crop:
        x, y, cw, ch = crop
        tail = f"[eq]crop={cw}:{ch}:{x}:{y},scale={out_w}:-2:flags=lanczos"
    else:
        tail = f"[eq]scale={out_w}:-2:flags=lanczos"
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-ss", str(parse_time(t)), "-i", str(info.path),
         "-filter_complex", f"{graph};{tail},format=rgb24[o]",
         "-map", "[o]", "-frames:v", "1", str(out)])
    return out


def auto_every(duration: float, rows: int, pages: int) -> float:
    """Sampling interval that spreads `rows * pages` samples over a clip."""
    if duration <= 0:
        return 1.0
    return max(0.25, duration / max(1, rows * pages))


def sheet_png(info: MediaInfo, out_base: Path, *, yaws="0,60,120,180,240,300",
              pitch: float = 0.0, tfov: float = 100.0,
              tile: tuple[int, int] = (512, 288), every: float = 0.0,
              rows: int = 6, pages: int = 6, fov: float | None = None,
              swap: bool = False, use_proxy: bool = True,
              index_path: Path | None = None) -> tuple[list[Path], dict]:
    """Contact sheet: sampled times (rows) x yaw angles (columns).

    ``every=0`` spreads the samples across the whole clip.  Returns
    ``(written_paths, index)`` where the index maps rows/columns to time/yaw.
    """
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    src_info = info
    if use_proxy and info.kind == "dual2":
        lrv = paired_proxy(info.path)
        if lrv is not None:
            src_info = inspect(lrv)
    yaws_l = [float(y) for y in str(yaws).split(",") if str(y).strip()]
    if not yaws_l:
        raise LookError("no yaw angles given")
    tw, th = tile
    dur = info.duration or src_info.duration
    if every <= 0:
        every = auto_every(dur, rows, pages)
    if dur <= 0:                       # single still (e.g. .insp)
        rows, pages = 1, 1
        every = 1.0

    eq_w, eq_h = _eq_size(tw, tfov)
    pre_fps = f"fps=1/{every:.6f}" if dur > 0 else ""
    parts = [_pack(src_info, swap, eq_w, eq_h, fov=fov, pre_filter=pre_fps, label="[sp0]")]
    n_y = len(yaws_l)
    parts.append(f"[sp0]split={n_y}" + "".join(f"[y{i}]" for i in range(n_y)))
    for i, y in enumerate(yaws_l):
        parts.append(f"[y{i}]{_project(y, pitch, tfov, tw, th)},"
                     f"{_label(f'yaw {y:g}')}[v{i}]")
    parts.append("".join(f"[v{i}]" for i in range(n_y)) +
                 f"hstack=inputs={n_y}[row]")
    parts.append(f"[row]{_label('t=%{pts\\:hms}')}[rowt]")
    parts.append("[rowt]pad=iw:ih+6:0:0:black[rowg]")
    parts.append(f"[rowg]tile=1x{rows}[tiled]")

    run_progress(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        + hwaccel_input_args()
        + ["-i", str(src_info.path), "-filter_complex", ";".join(parts),
           "-map", "[tiled]", "-an", "-framerate", "1", f"{out_base}-%02d.png"],
        stage=f"contact sheet ({len(yaws_l)} yaws)",
        total_s=dur,
    )

    written = sorted(out_base.parent.glob(out_base.name + "-*.png"))
    times = [min(dur, i * every) if dur > 0 else 0.0
             for i in range(len(written) * rows + rows)]
    index = {
        "source": str(info.path),
        "tile": [tw, th],
        "yaws": yaws_l,
        "pitch": pitch,
        "tile_fov": tfov,
        "rows": rows,
        "every": round(every, 3),
        "layout": "each page: rows = time top->bottom, columns = yaw left->right",
        "pages": [
            {"file": p.name,
             "times": [round(t, 2) for t in times[i * rows:(i + 1) * rows]]}
            for i, p in enumerate(written)
        ],
    }
    if index_path:
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(index, indent=2))
    return written, index
