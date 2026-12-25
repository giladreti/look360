"""Project dual-fisheye footage into a stitched sphere and encode it.

Geometry
--------
An X4 lens sees roughly 200 degrees (:attr:`MediaInfo.lens_fov`), not 180, so
the two lenses overlap by about 20 degrees and the sphere is covered with room
to spare.

The obvious ffmpeg incantation -- ``v360=dfisheye:equirect`` over the two
circles side by side -- is wrong for these cameras.  ``dfisheye`` assumes each
circle holds exactly one hemisphere, so it squeezes a 200 degree lens into 180
degrees.  Both halves end up radially compressed and the two seams land on
content that cannot match, which shows as hard vertical cuts and a subtly
"squeezed" panorama.  Measured on real footage, the two lenses agree far better
at ``ih_fov=200`` than at the 180 that ``dfisheye`` implies.

So each lens is projected on its own with its real field of view, and the
overlap is cross-faded through a mask (:func:`dual_lens_graph`).  The mask is a
one-pixel-tall ramp scaled up, so feathering costs essentially nothing per
frame.  This is the difference between "two hemispheres glued together" and an
actual stitch.

Flattening
----------
A stitched sphere is only one way to look at the footage.  :data:`PROJECTIONS`
maps friendly names to ``v360`` output projections, so the same stitch can be
delivered as a panorama, a little planet, a dewarped rectilinear frame, a
cylinder, and so on (:func:`resolve_projection`).
"""
from __future__ import annotations

import functools
import math
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path

import numpy as np

from .calib import (
    DEFAULT_DIVE_AIR_FOV,
    DEFAULT_DIVE_WATER_CUBIC,
    DEFAULT_DIVE_WATER_FOV,
    DIVE_LUT_N,
    DIVE_RIM_BINS,
    FACTORY_REF_FOV,
    DualCalib,
    SeamFlowSolution,
    _dive_case_on,
    dive_case_solution,
    dive_rim_positions,
    dive_water_lens_lut,
    dive_water_true_angle,
    measure_dive_rims,
    parse_insv_calibration,
    raw_frames,
    solve_clip_seam_flow,
    steady_seam_flow,
)
from .fog import fog_graph
from .lensfix import LENS_FULL_CL, P010_CL, LensFix, lens_lines, tone_maps
from .seamlens import far_shift, join_flow, look_along
from .gyro import Mat3, build_flowstate_rotations, keyframe_seek_plan, nearest_frame, video_frame_index
from .media import MediaInfo, inspect, paired_proxy
from .util import (DECODE_ERRORS, VAAPI_DEV, LookError, even, has_opencl, has_vaapi,
                   hwaccel_input_args, run_progress, software_decode, stage_progress,
                   wrap_deg)

MASTER_SIZE = (5760, 2880)     # X4 stitched output
PROXY_SIZE = (2560, 1280)      # fast preview / agent review
PREVIEW_SIZE = (2880, 1440)    # internal equirect for stills and sheets
FEATHER = 8.0                  # degrees of cross-fade around the 90 deg great circle
MASK_GRID = (720, 360)         # mask is computed small, then upscaled


def v_fov(h_fov: float, w: int, h: int) -> float:
    """Vertical FOV that keeps square pixels for a given horizontal FOV."""
    half = math.tan(math.radians(h_fov) / 2.0) * (h / max(1, w))
    return math.degrees(2.0 * math.atan(half))


# --------------------------------------------------------------------------
# output projections


@dataclass(frozen=True)
class Projection:
    """How to flatten the stitched sphere for delivery."""

    proj: str                  # v360 output projection name
    aspect: float              # width / height of the delivered frame
    h_fov: float | None = None  # default horizontal fov (None: whole sphere)
    with_v_fov: bool = False   # pass an explicit v_fov
    pitch: float = 0.0         # default pitch of the view


_CANON = {
    "equirect": Projection("equirect", 2.0),
    "panorama": Projection("equirect", 2.0),
    "littleplanet": Projection("ball", 1.0, pitch=-90.0),
    "smallworld": Projection("ball", 1.0, pitch=-90.0),
    "tinyplanet": Projection("ball", 1.0, pitch=-90.0),
    "dewarp": Projection("flat", 16 / 9, 100.0, True),
    "rectilinear": Projection("flat", 16 / 9, 100.0, True),
    "gnomonic": Projection("flat", 16 / 9, 100.0, True),
    "perspective": Projection("flat", 16 / 9, 100.0, True),
    "cylindrical": Projection("cylindrical", 2.0),
    "mercator": Projection("mercator", 2.0),
    "hammer": Projection("hammer", 2.0),
    "sinusoidal": Projection("sinusoidal", 2.0),
    "pannini": Projection("pannini", 2.0, 120.0, True),
    "fisheye": Projection("fisheye", 1.0, 200.0, True),
    "cubemap": Projection("c3x2", 1.5),
    "eac": Projection("eac", 4 / 3),
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


PROJECTIONS = {_norm(k): v for k, v in _CANON.items()}

#: the names worth showing in help text (aliases stay accepted, just unlisted)
PROJECTION_NAMES = ["equirect", "littleplanet", "dewarp", "cylindrical",
                    "mercator", "pannini", "fisheye", "hammer", "sinusoidal",
                    "cubemap", "eac"]


def resolve_projection(name: str | None) -> Projection:
    key = _norm(name or "equirect")
    if key not in PROJECTIONS:
        raise LookError(f"unknown projection {name!r}; try one of: "
                        + ", ".join(PROJECTION_NAMES))
    return PROJECTIONS[key]


def projection_size(proj: Projection, height: int) -> tuple[int, int]:
    """Delivered frame size for a sphere of `height` rows."""
    h = even(height)
    return even(round(h * proj.aspect)), h


def project_to(src: str, proj: Projection, w: int, h: int, *,
               fov: float | None = None, pitch: float | None = None,
               interp: str = "line", label: str = "[o]") -> str:
    """Filter chain (tagged `src`) that flattens the sphere into `proj`."""
    w, h = even(w), even(h)
    opts = [f"w={w}", f"h={h}", f"interp={interp}",
            f"yaw={wrap_deg(0.0):.4f}",
            f"pitch={(proj.pitch if pitch is None else pitch):.4f}"]
    f = proj.h_fov if fov is None else fov
    if f is not None:
        opts.append(f"h_fov={f:g}")
        if proj.with_v_fov:
            opts.append(f"v_fov={(f if proj.proj == 'fisheye' else v_fov(f, w, h)):.4f}")
    return f"{src}v360=equirect:{proj.proj}:{':'.join(opts)}{label}"


# --------------------------------------------------------------------------
# stitching


def _feather_mask(src: str, w: int, h: int, fov: float,
                  feather: float = FEATHER) -> str:
    """Blend weight per output pixel: 0 = front lens, 255 = rear lens.

    Weighting is by *angular distance to the front lens axis*, evaluated along
    the 90-degree great-circle boundary between the two hemispheres, not by yaw
    alone and not out at ``fov / 2`` where the physical lens housing and blue
    chromatic-aberration ring sit in the square sensor corners.

    For a pixel at (yaw, pitch), the angular distance ``d`` to the front lens
    axis (at yaw 0, pitch 0) satisfies ``cos(d) = sin(colat) * cos(yaw)``.
    The mask cross-fades across a narrow ``feather``-degree band centered on
    ``d = 90`` degrees (and clamped to the actual overlap ``fov - 180``), so
    every pixel beyond ~92 degrees from a lens axis is taken 100% from the
    opposite lens.

    The field is smooth, so it is computed on a small grid and upscaled rather
    than evaluated per pixel of a 5.7K frame.  It is derived from a video frame
    (``src``) rather than a ``color`` source: an extra infinite input into
    ``maskedmerge``'s framesync stalls the graph after the first frame.
    """
    overlap = max(0.5, fov - 180.0)
    fe = max(0.5, min(feather, overlap))
    mw, mh = MASK_GRID
    deg = 180.0 / math.pi
    c = f"sin(PI*Y/{mh})*cos(PI*(2*X/{mw}-1))"
    angle = f"(acos(clip({c},-1,1))*{deg:.6f})"
    expr = f"255*clip(({angle}-{90.0 - fe / 2.0:.4f})/{fe:.4f},0,1)"
    return (f"{src}trim=end_frame=1,format=gray,scale={mw}:{mh}:flags=fast_bilinear,"
            f"geq=lum='{expr}',scale={w}:{h}:flags=bilinear,split=2[my][mc];"
            f"[mc]scale={w // 2}:{h // 2}:flags=bilinear,split=2[mu][mv];"
            f"[my][mu][mv]mergeplanes=0x001020:yuv420p[mk]")


@functools.lru_cache(maxsize=4)
def _seam_band(w: int, h: int) -> np.ndarray:
    """The pixels of a ``w`` x ``h`` equirect picture that lie 87.5-92.5 degrees from the front lens
    axis, as positions row by row.  Where the band ends is decided with ``math`` (a pixel on its
    edge must not change sides with numpy's arc cosine), once per size."""
    band = []
    for y in range(h):
        sin_c = math.sin(math.pi * y / h)
        for x in range(w):
            cc = max(-1.0, min(1.0, sin_c * math.cos(math.pi * (2.0 * x / w - 1.0))))
            if 87.5 <= math.degrees(math.acos(cc)) <= 92.5:
                band.append(y * w + x)
    return np.array(band, dtype=np.intp)


@functools.lru_cache(maxsize=32)
def _calibrate_color_cached(path_str: str, kind: str, width: int, height: int,
                            duration: float, fov: float,
                            swap: bool) -> tuple[str, str]:
    """Measure overlap YUV differences and return ``(lut_lens0, lut_lens1)``."""
    p = Path(path_str)
    src_info = MediaInfo(path=p, kind=kind, width=width, height=height,
                         duration=duration, lens_fov=fov)
    if kind == "dual2":
        lrv = paired_proxy(p)
        if lrv is not None:
            try:
                src_info = inspect(lrv)
            except Exception:
                pass
    w, h = 360, 180
    lines, front, rear = _lens_parts(src_info, swap)
    common = f"v360=fisheye:equirect:ih_fov={fov:g}:iv_fov={fov:g}:w={w}:h={h}:interp=near"
    lines.append(f"{front}{common}:yaw=0,format=yuv444p[ca]")
    lines.append(f"{rear}{common}:yaw=180,format=yuv444p[cb]")
    lines.append("[ca][cb]vstack=inputs=2[co]")
    t_sample = min(1.0, duration * 0.5) if duration > 0 else 0.0
    try:
        raw = subprocess.check_output(
            ["ffmpeg", "-v", "error"] + hwaccel_input_args()
            + (["-ss", f"{t_sample:.3f}"] if t_sample > 0 else [])
            + ["-i", str(src_info.path), "-filter_complex", ";".join(lines),
               "-map", "[co]", "-frames:v", "1", "-f", "rawvideo", "-"]
        )
    except Exception:
        return "", ""
    plane = w * h
    if len(raw) < 6 * plane:
        return "", ""
    # the six planes (Y, U, V; the front lens' sphere above the rear's) where both lenses see the seam
    planes = np.frombuffer(raw, dtype=np.uint8, count=6 * plane).reshape(6, plane)
    y0, y1, u0, u1, v0, v1 = planes[:, _seam_band(w, h)].astype(np.int64)
    lit = (25 < y0) & (y0 < 230) & (25 < y1) & (y1 < 230)
    n_lit = int(lit.sum())
    if n_lit < 50:
        return "", ""
    med_yr = float(np.sort(y1[lit] / y0[lit])[n_lit // 2])
    med_ud = int(np.sort(u1[lit] - u0[lit])[n_lit // 2])
    med_vd = int(np.sort(v1[lit] - v0[lit])[n_lit // 2])
    gy0 = max(0.85, min(1.18, math.sqrt(med_yr)))
    gy1 = 1.0 / gy0
    du = max(-14.0, min(14.0, med_ud * 0.5))
    dv = max(-14.0, min(14.0, med_vd * 0.5))
    lut0 = (f",lutyuv=y='clip(val*{gy0:.4f},0,255)'"
            f":u='clip(val+{du:+.2f},0,255)'"
            f":v='clip(val+{dv:+.2f},0,255)'")
    lut1 = (f",lutyuv=y='clip(val*{gy1:.4f},0,255)'"
            f":u='clip(val+{-du:+.2f},0,255)'"
            f":v='clip(val+{-dv:+.2f},0,255)'")
    return lut0, lut1


def _lens_parts(info: MediaInfo, swap: bool, pre_filter: str = "") -> tuple[list[str], str, str]:
    """Split the source into (chain lines, front lens label, rear lens label)."""
    pf = f"{pre_filter}," if pre_filter else ""
    if info.kind == "dual2":
        front, rear = ("1", "0") if swap else ("0", "1")
        if not pf:
            return [], f"[0:v:{front}]", f"[0:v:{rear}]"
        return [f"[0:v:{front}]{pre_filter}[fr]", f"[0:v:{rear}]{pre_filter}[rr]"], "[fr]", "[rr]"
    if info.kind == "dfisheye":
        w2, h2 = even(info.width // 2), even(info.height)
        left = f"crop={w2}:{h2}:0:0"
        right = f"crop={w2}:{h2}:{w2}:0"
        fl, rl = (left, right) if swap else (right, left)
        lines = [f"[0:v]{pf}split=2[pa][pb]",
                 f"[pa]{fl}[fr]", f"[pb]{rl}[rr]"]
        return lines, "[fr]", "[rr]"
    raise LookError(f"{info.path.name}: {info.kind} footage has no fisheye lenses")


def dual_lens_graph(info: MediaInfo, w: int, h: int, *, fov: float | None = None,
                    swap: bool = False, interp: str = "line",
                    feather: float = FEATHER, pre_filter: str = "",
                    color_match: bool = True, label: str = "[eq]") -> str:
    """Filter chain producing `label`: the stitched sphere as equirect."""
    w, h = even(w), even(h)
    fov = fov or info.lens_fov
    if fov <= 180.0:
        raise LookError(f"lens fov must exceed 180 degrees to cover the sphere "
                        f"(got {fov:g}); two lenses at 180 would leave a gap")
    lines, front, rear = _lens_parts(info, swap, pre_filter=pre_filter)
    lut0, lut1 = ("", "")
    if color_match:
        lut0, lut1 = _calibrate_color_cached(
            str(info.path), info.kind, info.width, info.height,
            info.duration, float(fov), swap,
        )
    common = (f"v360=fisheye:equirect:ih_fov={fov:g}:iv_fov={fov:g}"
              f":w={w}:h={h}:interp={interp}")
    lines.append(f"{front}{common}:yaw=0,format=yuv420p{lut0}[lens0]")
    lines.append(f"{rear}{common}:yaw=180,format=yuv420p{lut1}[lens1]")
    lines.append("[lens0]split=2[l0][l0m]")
    lines.append(_feather_mask("[l0m]", w, h, fov, feather))
    lines.append(f"[l0][lens1][mk]maskedmerge{label}")
    return ";".join(lines)


def equirect_graph(info: MediaInfo, w: int, h: int, *, fov: float | None = None,
                   swap: bool = False, interp: str = "line",
                   color_match: bool = True, label: str = "[eq]") -> str:
    """Filter chain producing `label`: a stitched equirectangular frame."""
    w, h = even(w), even(h)
    if info.kind == "equirect":
        return f"[0:v]scale={w}:{h}:flags=lanczos,setsar=1{label}"
    return dual_lens_graph(info, w, h, fov=fov, swap=swap, interp=interp,
                           color_match=color_match, label=label)


def _preview_size(w: int, h_fov: float) -> tuple[int, int]:
    """Equirect size that resolves a `w`-pixel view at `h_fov` without waste."""
    need = round(w * 360.0 / max(1.0, h_fov))
    eq_w = even(min(4096, max(1440, need)))
    return eq_w, even(eq_w // 2)


def flat_graph(info: MediaInfo, w: int, h: int, *, yaw: float = 0.0,
               pitch: float = 0.0, h_fov: float = 90.0,
               fov: float | None = None, swap: bool = False,
               interp: str = "line", label: str = "[o]") -> str:
    """Filter chain producing `label`: a flat perspective view of the sphere.

    Raw footage is stitched first, then cropped.  Going straight from the two
    fisheye circles to a flat view was faster but inherited the hemisphere
    squash described in the module docstring, so previews did not match the
    delivered video.
    """
    w, h = even(w), even(h)
    vf = v_fov(h_fov, w, h)
    common = (f"yaw={wrap_deg(yaw):.4f}:pitch={pitch:.4f}:h_fov={h_fov:g}:"
              f"v_fov={vf:.4f}:w={w}:h={h}:interp={interp}")
    if info.kind == "equirect":
        return f"[0:v]v360=equirect:flat:{common}{label}"
    pw, ph = _preview_size(w, h_fov)
    return (dual_lens_graph(info, pw, ph, fov=fov, swap=swap, interp=interp,
                            label="[eq]")
            + f";[eq]v360=equirect:flat:{common}{label}")


def lens_graph(info: MediaInfo, stream: int, w: int, h: int, *, yaw: float = 0.0,
               pitch: float = 0.0, h_fov: float = 90.0,
               fov: float | None = None, label: str = "[o]") -> str:
    """Flat view of one raw fisheye stream (debug aid: check a single lens)."""
    fov = fov or info.lens_fov
    vf = v_fov(h_fov, w, h)
    return (f"[0:v:{stream}]v360=fisheye:flat:ih_fov={fov:g}:iv_fov={fov:g}"
            f":yaw={wrap_deg(yaw):.4f}:pitch={pitch:.4f}:h_fov={h_fov:g}:v_fov={vf:.4f}"
            f":w={even(w)}:h={even(h)}{label}")


# --------------------------------------------------------------------------
# encoding


def encoder(enc: str, crf: int, gop: int | None = None, bits: int = 8) -> tuple[str, list]:
    """Return (filter tail, codec args) for the chosen encoder; ``gop`` sets the key-frame
    distance (a short one makes a file quick to scrub through)."""
    if bits == 10:                    # H.264 has no 10-bit profile the GPU (or a browser) handles: HEVC Main 10
        if enc in ("vaapi", "h264_vaapi"):
            return ",format=p010le,hwupload", \
                   ["-c:v", "hevc_vaapi", "-profile:v", "main10", "-qp", str(crf), "-tag:v", "hvc1"]
        return ",format=yuv420p10le", \
               ["-c:v", "libx265", "-profile:v", "main10", "-crf", str(crf), "-preset", "fast", "-tag:v", "hvc1",
                "-x265-params", "log-level=error"]
    if gop:
        tail, codec = encoder(enc, crf)
        return tail, codec + ["-g", str(int(gop))]
    if enc == "vaapi":
        return ",format=nv12,hwupload", \
               ["-c:v", "hevc_vaapi", "-qp", str(crf), "-tag:v", "hvc1"]
    if enc == "h264_vaapi":
        return ",format=nv12,hwupload", \
               ["-c:v", "h264_vaapi", "-qp", str(crf)]
    if enc == "x265":
        return ",format=yuv420p", \
               ["-c:v", "libx265", "-crf", str(crf), "-preset", "fast",
                "-x265-params", "log-level=error"]
    return ",format=yuv420p", \
           ["-c:v", "libx264", "-crf", str(crf), "-preset", "fast"]


def pick_encoder(enc: str, quality: str) -> str:
    if enc != "auto":
        return enc
    if quality == "proxy":
        return "h264_vaapi" if has_vaapi() else "x264"
    return "vaapi" if has_vaapi() else "x265"


def stitch_cmd(src: Path, out: Path, *, w: int, h: int, fov: float = 190.0,
               swap: bool = False, interp: str = "line", enc: str = "auto",
               crf: int = 22, info: MediaInfo | None = None,
               projection: str = "equirect", proj_fov: float | None = None,
               proj_pitch: float | None = None,
               out_size: tuple[int, int] | None = None,
               color_match: bool = True, quiet: bool = True, gop: int | None = None) -> list:
    """Assemble the full ffmpeg command for one stitch pass.

    `w`/`h` are the equirect working size; `out_size` is the delivered frame
    (they differ whenever the projection is not a panorama).
    """
    info = info or inspect(src)
    proj = resolve_projection(projection)
    ow, oh = out_size or (w, h)
    enc = pick_encoder(enc, "master")
    tail, codec = encoder(enc, crf, gop)
    graph = equirect_graph(info, w, h, fov=fov, swap=swap, interp=interp,
                           color_match=color_match, label="[eq]")
    if proj.proj != "equirect" or (ow, oh) != (w, h):
        graph += ";" + project_to("[eq]", proj, ow, oh, fov=proj_fov,
                                  pitch=proj_pitch, interp=interp, label="[pj]")
        last = "[pj]"
    else:
        last = "[eq]"
    graph += f";{last}null{tail}[out]"
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning"]
    if not quiet:
        cmd.append("-stats")
    if enc in ("vaapi", "h264_vaapi"):
        cmd += ["-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
                "-filter_hw_device", "va",
                "-hwaccel", "vaapi", "-hwaccel_device", "va"]
    else:
        cmd += hwaccel_input_args()
    cmd += ["-i", str(src), "-filter_complex", graph, "-map", "[out]"]
    cmd += ["-map", "0:a:0?", "-c:a", "copy"]
    if src.suffix.lower() == ".insv":
        cmd += ["-metadata", f"comment=look360_insv={src.resolve()}"]
    cmd += codec
    cmd += ["-movflags", "+faststart", str(out)]
    return cmd


# Shared Burt-Adelson 5x5 Gaussian blur + 2x downsample kernel (zero constant arrays -> instant JIT)
_OPENCL_MB_DOWN_SRC = """\
__kernel void mb_down(__write_only image2d_t dst,
                      unsigned int index,
                      __read_only image2d_t src)
{
    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int2 ssz = get_image_dim(src);

    // Burt-Adelson generating kernel [1, 4, 6, 4, 1] / 16 with exact 360-deg circular horizontal wrap
    const float w5[5] = { 0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f };
    int cx = (int)floor(((float)loc.x + 0.5f) * (float)ssz.x / (float)dsz.x);
    int cy = (int)floor(((float)loc.y + 0.5f) * (float)ssz.y / (float)dsz.y);

    float4 acc = (float4)(0.0f);
    for (int j = -2; j <= 2; j++) {
        int sy = clamp(cy + j, 0, ssz.y - 1);
        float wy = w5[j + 2];
        float4 row = (float4)(0.0f);
        for (int i = -2; i <= 2; i++) {
            int sx = (cx + i) % ssz.x;
            if (sx < 0) sx += ssz.x;
            row += w5[i + 2] * read_imagef(src, smp, (int2)(sx, sy));
        }
        acc += wy * row;
    }
    write_imagef(dst, loc, clamp(acc, 0.0f, 1.0f));
}
"""

# "seam_blend": "steady": frames on either side the wide layers of the seam blend are averaged over, and the
# difference between the lenses (luma, chroma; 0..1) from which a place counts as something only one of them sees
BLEND_REACH = 12
BLEND_REACH_FINE = 2             # ... and of the finest layer: by itself in every frame it flickered most
BLEND_OBJECT_Y, BLEND_OBJECT_C = 0.12, 0.04
# One wide layer: the lenses' difference along the seam alone (+-2 degrees), as a ring.  The belt further out
# holds each lens' darkening towards its rim, which is no difference to spread over the picture.
_OPENCL_MB_RING_SRC = f"""
__kernel void mb_ring(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src)
{{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_REPEAT | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int is_uv = (get_image_channel_order(src) != CLK_R);
    const float lim = is_uv ? {BLEND_OBJECT_C}f : {BLEND_OBJECT_Y}f;
    float kf = ((float)index + KEY_BASE) / KEY_STEP;
    int k0 = clamp((int)floor(kf), 0, N_KEYS - 1);
    int k1 = min(k0 + 1, N_KEYS - 1);
    float kt = clamp(kf - (float)k0, 0.0f, 1.0f);
    float u = ((float)loc.x + 0.5f) / (float)dsz.x;
    float reach = 540.0f / (float)(dsz.x * (is_uv ? 2 : 1));      // sigma along the ring, degrees: 3, 6, 12
    float2 acc = (float2)(0.0f);
    float sum = 0.0f;
    for (int i = -8; i <= 8; i++) {{
        float a = (float)i * 0.25f;                                // in sigmas
        float ui = u + a * reach / 360.0f;
        ui -= floor(ui);
        float az = ui * 6.283185307179586f;
        float2 sp = SEAM_PARAMS(az);
        for (int j = -2; j <= 2; j++) {{
            float v = (sp.y + (float)j * 0.0174533f - BELT_ANG_MIN) / BELT_ANG_SPAN;
            float2 c = read_imagef(src, lin, (float2)(ui, v)).xy;
            float2 d = (c - 0.5f) * 2.0f / lim;
            float q = is_uv ? dot(d, d) : d.x * d.x;
            float w = exp(-0.5f * a * a) / (1.0f + q * q);
            acc += w * c;
            sum += w;
        }}
    }}
    // nothing but objects around here: no correction rather than theirs
    acc = (acc + 0.25f) / (sum + 0.5f);
    write_imagef(dst, loc, (float4)(clamp(acc, 0.0f, 1.0f), 0.0f, 1.0f));
}}
"""

# Virtual-camera projection shared by every flat-view kernel (stitchers here, the clean-up pass in
# mctf.py).  ``VIEW_CURVED`` (0 / 1) and ``VIEW_CURVE`` (float) must be defined before it.
VIEW_DIR_CL = r"""
// Image-plane point -> view direction.  A ray ``a`` off the optical axis lands at radius
// r = (d + 1) sin(a) / (d + cos(a)) with d = VIEW_CURVE: 0 is rectilinear (straight lines stay
// straight, but a wide view is stretched towards its edges: 1 / cos^2(a)), 1 is stereographic
// (nothing is stretched, so the lens image is enlarged evenly; straight lines off-centre bend).
inline float3 view_dir(float vx, float vy) {
#if VIEW_CURVED
    float k2 = (vx * vx + vy * vy) / ((VIEW_CURVE + 1.0f) * (VIEW_CURVE + 1.0f));
    float c = (sqrt(1.0f + k2 * (1.0f - VIEW_CURVE * VIEW_CURVE)) - k2 * VIEW_CURVE) / (1.0f + k2);
    float s = (VIEW_CURVE + c) / (VIEW_CURVE + 1.0f);
    return (float3)(vx * s, vy * s, c);
#else
    return (float3)(vx, vy, 1.0f);
#endif
}
// The same for a view whose projection changes from frame to frame (``d`` per frame; d = 0 gives
// the rectilinear direction up to its length).
inline float3 view_dir_d(float vx, float vy, float d) {
    float k2 = (vx * vx + vy * vy) / ((d + 1.0f) * (d + 1.0f));
    float c = (sqrt(1.0f + k2 * (1.0f - d * d)) - k2 * d) / (1.0f + k2);
    float s = (d + c) / (d + 1.0f);
    return (float3)(vx * s, vy * s, c);
}
"""


def view_half_width(fov_deg: float, curve: float = 0.0) -> float:
    """Half the image-plane width of a virtual camera with horizontal field ``fov_deg`` in the
    ``curve`` projection family (see ``VIEW_DIR_CL``): ``tan(fov / 2)`` for a rectilinear view,
    ``2 tan(fov / 4)`` for a stereographic one."""
    half = math.radians(fov_deg) / 2.0
    if curve <= 0.0:
        return math.tan(half)
    return (curve + 1.0) * math.sin(half) / (curve + math.cos(half))


_OPENCL_STITCH_TEMPLATE = """\
#define OUT_W {out_w}
#define BELT_W 720
#define BELT_H 240
#define BELT_ANG_MIN 0.52359878f   // 30 deg
#define BELT_ANG_SPAN 2.09439510f  // 120 deg (30..150 deg around 90-deg seam)
#define N_KEYS {n_keys}
#define N_BINS {n_bins}
#define KEY_STEP {key_step:.6f}f
#define KEY_BASE {key_base:.6f}f       // frames between the first seam keyframe and output frame 0
#define FLOW_IMG {flow_img}                 // 1: this frame's seam parameters arrive in a data image (single frames)
#define VIEW_FLAT {view_flat}
#define VIEW_CURVED {view_curved}
#define VIEW_CURVE {view_curve:.6f}f
#define OUT_LIMITED {out_limited}
#define N_VIEW {n_view}
#define MAT_N {mat_n}                    // floats per MATS row: 10; 11 with the projection (curve) per frame
#define RS_N {rs_n}                    // rolling shutter: rotation samples across the readout per frame (0 = off)
#define RS_AXIS {rs_axis}                 // 0: the sensor reads the lens image row by row, 1: column by column
#define RS_REAR_FLIP {rs_rear_flip}            // 1: the rear lens image is read in the opposite order
#define FEATHER_RAD {feather_rad:.6f}f
#define FEATHER_WATER {feather_water:.6f}f

// Per-lens factory calibration (Record 0x0101 132096):
// [rot(9), R/crop_h, cx_off/crop_h, cy_off/crop_h, c0, c1, c2, c3] = 16 floats, or (LENS_MODEL) the file's
// own camera model: [rot(9), fx/crop_h, cx_off/crop_h, cy_off/crop_h, fy/crop_h, xi, k1..k4, p1, p2, rim unit] = 21
#define LENS_MODEL {lens_model}
#define CAL_N {cal_n}
__constant float FRONT_CAL[CAL_N] = {{ {front_cal} }};
__constant float REAR_CAL[CAL_N]  = {{ {rear_cal} }};

// Spatio-temporally smoothed 1D epipolar radial parallax shifts (radians)
__constant float S_FLOW[N_KEYS * N_BINS] = {{
{s_flow_rows}
}};

// Circular Viterbi DP optimal seam offset from 90 deg (radians)
__constant float SEAM_DELTA[N_KEYS * N_BINS] = {{
{seam_delta_rows}
}};

// Per-keyframe dive-case radial refraction scale & underwater weight [0=air, 1=water]
__constant float RAD_SCALES[N_KEYS] = {{
{rad_scale_rows}
}};
__constant float WATER_PROBS[N_KEYS] = {{
{water_prob_rows}
}};

#if VIEW_FLAT
// Per output frame: 3x3 view->camera rotation (row-major) + half the image-plane width
// (+ the projection parameter of that frame when it changes within the shot)
__constant float MATS[N_VIEW * MAT_N] = {{
{mat_rows}
}};
{view_dir}
#endif


// Full-range lens data -> limited-range delivery (flat renders only)
inline float4 out_range(float4 c, int is_uv) {{
#if OUT_LIMITED
    if (is_uv) {{
        c.x = 0.50196078f + (c.x - 0.50196078f) * 0.87843137f;
        c.y = 0.50196078f + (c.y - 0.50196078f) * 0.87843137f;
    }} else {{
        c.x = 0.06274510f + c.x * 0.85882353f;
    }}
#endif
    return c;
}}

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

inline float4 sample_cubic(__read_only image2d_t img, float2 uv) {{
    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    int2 ssz = get_image_dim(img);
    float fx = uv.x * (float)ssz.x - 0.5f;
    float fy = uv.y * (float)ssz.y - 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    float4 wx = cubic_w(fx - (float)ix);
    float4 wy = cubic_w(fy - (float)iy);
    float4 acc = (float4)(0.0f);
    for (int j = -1; j <= 2; j++) {{
        int sy = clamp(iy + j, 0, ssz.y - 1);
        float4 row = (float4)(0.0f);
        float wj = (j == -1) ? wy.x : (j == 0 ? wy.y : (j == 1 ? wy.z : wy.w));
        for (int i = -1; i <= 2; i++) {{
            int sx = clamp(ix + i, 0, ssz.x - 1);
            float wi = (i == -1) ? wx.x : (i == 0 ? wx.y : (i == 1 ? wx.z : wx.w));
            row += wi * read_imagef(img, smp, (int2)(sx, sy));
        }}
        acc += wj * row;
    }}
    return clamp(acc, 0.0f, 1.0f);
}}

#if LENS_MODEL
// Offset from the principal point (frame widths) of a ray ``th`` off the axis towards (cx, cy) in the image
inline float2 lens_offset(__constant float *cal, float cx, float cy, float th) {{
    float m = sin(th) / (cos(th) + cal[13]);
    float x = m * cx, y = m * cy, q = m * m;
    float g = 1.0f + q * (cal[14] + q * (cal[15] + q * (cal[16] + q * cal[17])));
{projection}
}}
#endif

inline float3 project_lens(__constant float *cal, float vx, float vy, float vz, float rad_scale, float d_theta) {{
    float rx = cal[0]*vx + cal[1]*vy + cal[2]*vz;
    float ry = cal[3]*vx + cal[4]*vy + cal[5]*vz;
    float rz = cal[6]*vx + cal[7]*vy + cal[8]*vz;
    float th = clamp(acos(clamp(rz, -1.0f, 1.0f)) * rad_scale + d_theta, 0.0f, 1.7592919f);
#if LENS_MODEL
    float inv_n = rsqrt(rx*rx + ry*ry + 1e-12f);
    float2 off = lens_offset(cal, rx * inv_n, ry * inv_n, th);
    return (float3)(0.5f + cal[10] + off.x, 0.5f + cal[11] + off.y, length(off) * cal[20]);
#else
    float ut = th * 0.6366197723675814f;  // theta / (pi/2)
    float rf = ut * (cal[12] + ut * (cal[13] + ut * (cal[14] + ut * cal[15])));
    float rad_n = cal[9] * rf;
    float inv_n = rsqrt(rx*rx + ry*ry + 1e-12f);
    float u = 0.5f + cal[10] + rad_n * (rx * inv_n);
    float v = 0.5f + cal[11] + rad_n * (ry * inv_n);
    return (float3)(u, v, rad_n * 2880.0f);
#endif
}}

#if RS_N > 0
// Rolling shutter.  Per output frame RS_N rotation vectors (camera-sphere frame, rad): vector k takes
// the ray of a still world point at the frame's own time to its ray at the moment the sensor reads
// the lens image at k / (RS_N - 1) of its height (width).
__constant float RSQ[N_VIEW * RS_N * 3] = {{
{rs_rows}
}};

// Where the world point seen along ``d`` at the frame's own time is when image position ``pos``
// (0..1 along the readout) is exposed
inline float3 rs_ray(float3 d, unsigned int index, float pos) {{
    int base = min((int)index, N_VIEW - 1) * RS_N * 3;
    float f = clamp(pos, 0.0f, 1.0f) * (float)(RS_N - 1);
    int i0 = min((int)f, RS_N - 2);
    float t = f - (float)i0;
    int b = base + i0 * 3;
    float3 q = (float3)(RSQ[b] * (1.0f - t) + RSQ[b + 3] * t,
                        RSQ[b + 1] * (1.0f - t) + RSQ[b + 4] * t,
                        RSQ[b + 2] * (1.0f - t) + RSQ[b + 5] * t);
    float3 c1 = cross(q, d);
    return normalize(d + c1 + 0.5f * cross(q, c1));
}}
#endif

// A camera-sphere ray in the front / rear lens image.  With the rolling-shutter table the lens is
// asked where the point was when that part of the sensor was read: project once to learn the
// readout position, turn the ray by the camera's rotation up to that moment, project again.
inline float3 lens_front(float dx, float dy, float dz, float rad_scale, float d_theta, unsigned int index) {{
    float3 p = project_lens(FRONT_CAL, dx, -dy, dz, rad_scale, d_theta);
#if RS_N > 0
    float3 r = rs_ray((float3)(dx, dy, dz), index, RS_AXIS ? p.x : p.y);
    p = project_lens(FRONT_CAL, r.x, -r.y, r.z, rad_scale, d_theta);
#endif
    return p;
}}

inline float3 lens_rear(float dx, float dy, float dz, float rad_scale, float d_theta, unsigned int index) {{
    float3 p = project_lens(REAR_CAL, -dx, -dy, -dz, rad_scale, d_theta);
#if RS_N > 0
    float pos = RS_AXIS ? p.x : p.y;
    float3 r = rs_ray((float3)(dx, dy, dz), index, RS_REAR_FLIP ? 1.0f - pos : pos);
    p = project_lens(REAR_CAL, -r.x, -r.y, -r.z, rad_scale, d_theta);
#endif
    return p;
}}

// Clean radial & sensor-border clamping so invalid pixels smoothly extrapolate edge color (zero black halo)
inline float2 clamp_clean_uv(__constant float *cal, float vx, float vy, float vz,
                             float rad_scale, float d_theta, float r_clamp) {{
    float rx = cal[0]*vx + cal[1]*vy + cal[2]*vz;
    float ry = cal[3]*vx + cal[4]*vy + cal[5]*vz;
    float rz = cal[6]*vx + cal[7]*vy + cal[8]*vz;
    float th = clamp(acos(clamp(rz, -1.0f, 1.0f)) * rad_scale + d_theta, 0.0f, 1.7592919f);
    float inv_n = rsqrt(rx*rx + ry*ry + 1e-12f);
#if LENS_MODEL
    float2 off = lens_offset(cal, rx * inv_n, ry * inv_n, th);
    off *= min(1.0f, r_clamp / (cal[20] * length(off) + 1e-6f));
    return clamp((float2)(0.5f + cal[10] + off.x, 0.5f + cal[11] + off.y), 0.004f, 0.996f);
#else
    float ut = th * 0.6366197723675814f;
    float rf = ut * (cal[12] + ut * (cal[13] + ut * (cal[14] + ut * cal[15])));
    float rad_n = min(cal[9] * rf, r_clamp / 2880.0f);
    float u = 0.5f + cal[10] + rad_n * (rx * inv_n);
    float v = 0.5f + cal[11] + rad_n * (ry * inv_n);
    return clamp((float2)(u, v), 0.004f, 0.996f);
#endif
}}

inline float2 lookup_seam_params(int k0, int k1, float kt, float az) {{
    float a = az;
    if (a < 0.0f) a += 6.283185307179586f;
    if (a >= 6.283185307179586f) a -= 6.283185307179586f;
    float bf = a * ((float)N_BINS * 0.15915494309189535f) - 0.5f;
    int bi = (int)floor(bf);
    float bt = bf - (float)bi;
    int b0 = bi % N_BINS; if (b0 < 0) b0 += N_BINS;
    int b1 = (b0 + 1) % N_BINS;
    float s0 = S_FLOW[k0 * N_BINS + b0] * (1.0f - bt) + S_FLOW[k0 * N_BINS + b1] * bt;
    float s1 = S_FLOW[k1 * N_BINS + b0] * (1.0f - bt) + S_FLOW[k1 * N_BINS + b1] * bt;
    float d0 = SEAM_DELTA[k0 * N_BINS + b0] * (1.0f - bt) + SEAM_DELTA[k0 * N_BINS + b1] * bt;
    float d1 = SEAM_DELTA[k1 * N_BINS + b0] * (1.0f - bt) + SEAM_DELTA[k1 * N_BINS + b1] * bt;
    return (float2)(s0 * (1.0f - kt) + s1 * kt, 1.5707963267948966f + (d0 * (1.0f - kt) + d1 * kt));
}}

#if FLOW_IMG
// Single frames: the seam parameters of the frame come in as data instead of being compiled in, so
// this program text is the same for every frame (the driver compiles it once and keeps it).  ``fl``
// is an NV12 image of 2 N_BINS x 4: its luma plane holds a 16-bit code per azimuth bin as the high
// byte at x = bin and the low byte at x = N_BINS + bin (row 0: parallax shift, row 1: seam offset),
// its chroma plane (N_BINS x 2) the same two bytes as (U, V).  Codes span +-FLOW_IMG_RANGE rad.
#define FLOW_IMG_RANGE 0.5f
#define FL_ARG , __read_only image2d_t fl
#define FL_PASS , fl
inline float flow_img_val(__read_only image2d_t fl, int is_uv, int b, int row) {{
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    float hi, lo;
    if (is_uv) {{
        float4 t = read_imagef(fl, nst, (int2)(b, row));
        hi = t.x;
        lo = t.y;
    }} else {{
        hi = read_imagef(fl, nst, (int2)(b, row)).x;
        lo = read_imagef(fl, nst, (int2)(N_BINS + b, row)).x;
    }}
    float code = round(hi * 255.0f) * 256.0f + round(lo * 255.0f);
    return (code / 65535.0f * 2.0f - 1.0f) * FLOW_IMG_RANGE;
}}
inline float2 lookup_seam_img(__read_only image2d_t fl, int is_uv, float az) {{
    float a = az;
    if (a < 0.0f) a += 6.283185307179586f;
    if (a >= 6.283185307179586f) a -= 6.283185307179586f;
    float bf = a * ((float)N_BINS * 0.15915494309189535f) - 0.5f;
    int bi = (int)floor(bf);
    float bt = bf - (float)bi;
    int b0 = bi % N_BINS; if (b0 < 0) b0 += N_BINS;
    int b1 = (b0 + 1) % N_BINS;
    float sh = flow_img_val(fl, is_uv, b0, 0) * (1.0f - bt) + flow_img_val(fl, is_uv, b1, 0) * bt;
    float dl = flow_img_val(fl, is_uv, b0, 1) * (1.0f - bt) + flow_img_val(fl, is_uv, b1, 1) * bt;
    return (float2)(sh, 1.5707963267948966f + dl);
}}
#define SEAM_PARAMS(az) lookup_seam_img(fl, is_uv, az)
#else
#define FL_ARG
#define FL_PASS
#define SEAM_PARAMS(az) lookup_seam_params(k0, k1, kt, az)
#endif

// Fast accurate Gaussian CDF Phi(x / sigma) matching gblur(step_mask, sigma) to ~0.0003
inline float gauss_cdf(float x, float sigma) {{
    float z = x / sigma;
    float t = 0.79788456f * z * (1.0f + 0.044715f * z * z);
    return 0.5f + 0.5f * tanh(t);
}}

inline float mask_m0(float d_ang, float feather) {{
    float w_lin = clamp((d_ang + feather * 0.5f) / feather, 0.0f, 1.0f);
    return w_lin * w_lin * (3.0f - 2.0f * w_lin);
}}

inline float edge_ok(float3 p, float rad_scale, float wp, int is_uv) {{
    // Fade cleanly at square sensor borders (cardinals) AND circular optical rim:
    // air excludes CA/dome flange (~1384/1400 * rad_scale); underwater stops strictly at 1436 px
    // before the dark circular vignette ring (1442..1490 px) begins.
    float edge_uv = min(min(p.x, 1.0f - p.x), min(p.y, 1.0f - p.y));
    float ok_uv = clamp((edge_uv - 0.002f) / 0.008f, 0.0f, 1.0f);
    float rim_air = (is_uv ? 1384.0f : 1400.0f) * rad_scale;
    float rim_max = rim_air * (1.0f - wp) + 1436.0f * wp;
    float ok_r = clamp((rim_max - p.z) / 14.0f, 0.0f, 1.0f);
    return ok_uv * ok_r;
}}

// Pass 1: Pole-free Seam-Belt Difference Image D0 = 0.5 + 0.5*(B_clean - A_clean) at 720x240 NV12.
// Coordinates (az in [0,360), ang in [30,150] deg) are isotropic (0.5 deg/px) all along the 90-deg
// seam ring, eliminating equirectangular polar distortion at 12 o'clock / 6 o'clock.
__kernel void mb_belt(__write_only image2d_t dst,
                      unsigned int index,
                      __read_only image2d_t src0,
                      __read_only image2d_t src1 FL_ARG)
{{
    const sampler_t smp = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int is_uv = (dsz.x < BELT_W) ? 1 : 0;

    float kf = ((float)index + KEY_BASE) / KEY_STEP;
    int k0 = clamp((int)floor(kf), 0, N_KEYS - 1);
    int k1 = min(k0 + 1, N_KEYS - 1);
    float kt = clamp(kf - (float)k0, 0.0f, 1.0f);
    float rad_scale = RAD_SCALES[k0] * (1.0f - kt) + RAD_SCALES[k1] * kt;
    float wp = WATER_PROBS[k0] * (1.0f - kt) + WATER_PROBS[k1] * kt;

    float az  = (((float)loc.x + 0.5f) / (float)dsz.x) * 6.283185307179586f;
    float ang = BELT_ANG_MIN + (((float)loc.y + 0.5f) / (float)dsz.y) * BELT_ANG_SPAN;
    float2 sp = SEAM_PARAMS(az);
    float dist_s = fabs(ang - sp.y);
    float tw = clamp(1.0f - dist_s * 1.79049311f, 0.0f, 1.0f);
    float s_eff = sp.x * (tw * tw * (3.0f - 2.0f * tw));

    float st = sin(ang), ct = cos(ang);
    float ca = cos(az), sa = sin(az);
    float dx = st * ca, dy = st * sa, dz = ct;

    float r_air = (is_uv ? 1376.0f : 1390.0f) * rad_scale;
    float r_clamp = r_air * (1.0f - wp) + 1428.0f * wp;

    float2 uv0 = clamp_clean_uv(FRONT_CAL,  dx, -dy,  dz, rad_scale, s_eff, r_clamp);
    float2 uv1 = clamp_clean_uv(REAR_CAL,  -dx, -dy, -dz, rad_scale, s_eff, r_clamp);
    float4 c0 = read_imagef(src0, smp, uv0);
    float4 c1 = read_imagef(src1, smp, uv1);

    // Gently zero out the 6-o'clock selfie-stick mount spot so stick shadow doesn't bleed upward
    float nad_ok = clamp((sa + 0.90f) / 0.08f, 0.0f, 1.0f);
    if (is_uv) {{
        float du = 0.5f + 0.5f * (c1.x - c0.x) * nad_ok;
        float dv = 0.5f + 0.5f * (c1.y - c0.y) * nad_ok;
        write_imagef(dst, loc, (float4)(clamp(du, 0.0f, 1.0f), clamp(dv, 0.0f, 1.0f), 0.0f, 1.0f));
    }} else {{
        float dy_v = 0.5f + 0.5f * (c1.x - c0.x) * nad_ok;
        write_imagef(dst, loc, (float4)(clamp(dy_v, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f));
    }}
}}

// Pass 6: Compose exact 5-level Burt-Adelson multi-band correction field on the 720x240 Seam-Belt:
//   delta_MB = sum_{{l=1..4}} G_l(B - A) * (M_l - M_{{l-1}})
//   Because |delta_MB| <= 0.50 identically, encoding 0.5 + delta_MB gives full 8-bit precision & zero clipping.
__kernel void mb_compose(__write_only image2d_t dst,
                         unsigned int index,
                         __read_only image2d_t g1,
                         __read_only image2d_t g2,
                         __read_only image2d_t g3,
                         __read_only image2d_t g4 FL_ARG)
{{
    const sampler_t smp_rep = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_REPEAT | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int is_uv = (dsz.x < BELT_W) ? 1 : 0;

    float kf = ((float)index + KEY_BASE) / KEY_STEP;
    int k0 = clamp((int)floor(kf), 0, N_KEYS - 1);
    int k1 = min(k0 + 1, N_KEYS - 1);
    float kt = clamp(kf - (float)k0, 0.0f, 1.0f);
    float wp = WATER_PROBS[k0] * (1.0f - kt) + WATER_PROBS[k1] * kt;
    float feather = FEATHER_RAD * (1.0f - wp) + FEATHER_WATER * wp;

    float u = ((float)loc.x + 0.5f) / (float)dsz.x;
    float v = ((float)loc.y + 0.5f) / (float)dsz.y;
    float az = u * 6.283185307179586f;
    float ang = BELT_ANG_MIN + v * BELT_ANG_SPAN;
    float2 sp = SEAM_PARAMS(az);
    float d_ang = ang - sp.y;

    float m0 = mask_m0(d_ang, feather);
    float m1 = gauss_cdf(d_ang, 0.039270f);  //  2.25 deg
    float m2 = gauss_cdf(d_ang, 0.104720f);  //  6.00 deg
    float m3 = gauss_cdf(d_ang, 0.226893f);  // 13.00 deg
    float m4 = gauss_cdf(d_ang, 0.357792f);  // 20.50 deg

    // Taper smoothly to exact 0 before the top/bottom belt borders (|d_ang| = 48..58 deg)
    float edge_t = clamp((1.01229f - fabs(d_ang)) / 0.17453f, 0.0f, 1.0f);
    float edge_w = edge_t * edge_t * (3.0f - 2.0f * edge_t);

    // Clamp v inside valid row centers so REPEAT wraps horizontally (360 deg) without wrapping vertically
    float vc = clamp(v, 0.04f, 0.96f);
    float4 v1 = (read_imagef(g1, smp_rep, (float2)(u, vc)) - 0.5f) * 2.0f;
    float4 v2 = (read_imagef(g2, smp_rep, (float2)(u, vc)) - 0.5f) * 2.0f;
    float4 v3 = (read_imagef(g3, smp_rep, (float2)(u, vc)) - 0.5f) * 2.0f;
    float4 v4 = (read_imagef(g4, smp_rep, (float2)(u, vc)) - 0.5f) * 2.0f;

    float4 dm = (v1 * (m1 - m0) + v2 * (m2 - m1) + v3 * (m3 - m2) + v4 * (m4 - m3)) * edge_w;
    if (is_uv) {{
        write_imagef(dst, loc, (float4)(clamp(0.5f + dm.x, 0.0f, 1.0f), clamp(0.5f + dm.y, 0.0f, 1.0f), 0.0f, 1.0f));
    }} else {{
        write_imagef(dst, loc, (float4)(clamp(0.5f + dm.x, 0.0f, 1.0f), 0.0f, 0.0f, 1.0f));
    }}
}}

{dis_helpers}inline float4 stitch_base(int2 loc, int2 dsz, unsigned int index,
                          __read_only image2d_t src0, __read_only image2d_t src1 FL_ARG,
                          float *ang_out, float *az_out)
{{
    const sampler_t smp_lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int is_uv = (dsz.x < OUT_W) ? 1 : 0;

#if VIEW_FLAT
    // Virtual camera looking straight at the two lenses (no intermediate sphere)
    int mb = min((int)index, N_VIEW - 1) * MAT_N;
    float tx = MATS[mb + 9];
    float ty = tx * ((float)dsz.y / (float)dsz.x);
    float vx = ((2.0f * ((float)loc.x + 0.5f) / (float)dsz.x) - 1.0f) * tx;
    float vy = (1.0f - (2.0f * ((float)loc.y + 0.5f) / (float)dsz.y)) * ty;
#if MAT_N > 10
    float3 vd = view_dir_d(vx, vy, MATS[mb + 10]);
#else
    float3 vd = view_dir(vx, vy);
#endif
    float3 dv = normalize((float3)(
        MATS[mb + 0] * vd.x + MATS[mb + 1] * vd.y + MATS[mb + 2] * vd.z,
        MATS[mb + 3] * vd.x + MATS[mb + 4] * vd.y + MATS[mb + 5] * vd.z,
        MATS[mb + 6] * vd.x + MATS[mb + 7] * vd.y + MATS[mb + 8] * vd.z));
    float dx = dv.x;
    float dy = dv.y;
    float dz = dv.z;
#else
    float u_eq = ((float)loc.x + 0.5f) / (float)dsz.x;
    float v_eq = ((float)loc.y + 0.5f) / (float)dsz.y;
    float yaw = (u_eq - 0.5f) * 6.283185307179586f;
    float pitch = (0.5f - v_eq) * 3.141592653589793f;
    float cp = cos(pitch);
    float dx = cp * sin(yaw);
    float dy = sin(pitch);
    float dz = cp * cos(yaw);
#endif

{stitch_body}
}}

__kernel void stitch_flow(__write_only image2d_t dst,
                          unsigned int index,
                          __read_only image2d_t src0,
                          __read_only image2d_t src1,
                          __read_only image2d_t mb_corr FL_ARG)
{{
    const sampler_t smp_rep = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_REPEAT | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int is_uv = (dsz.x < OUT_W) ? 1 : 0;

    float ang = 0.0f, az = 0.0f;
    float4 out_px = stitch_base(loc, dsz, index, src0, src1 FL_PASS, &ang, &az);

    if (ang > BELT_ANG_MIN && ang < (BELT_ANG_MIN + BELT_ANG_SPAN)) {{
        float bu = az * 0.15915494309189535f;
        float bv = clamp((ang - BELT_ANG_MIN) / BELT_ANG_SPAN, 0.005f, 0.995f);
        float4 corr = read_imagef(mb_corr, smp_rep, (float2)(bu, bv)) - 0.5f;
        if (is_uv) {{
            out_px.x = clamp(out_px.x + corr.x, 0.0f, 1.0f);
            out_px.y = clamp(out_px.y + corr.y, 0.0f, 1.0f);
        }} else {{
            out_px.x = clamp(out_px.x + corr.x, 0.0f, 1.0f);
        }}
    }}
    write_imagef(dst, loc, out_range(out_px, is_uv));
}}

__kernel void stitch_flow_plain(__write_only image2d_t dst,
                                unsigned int index,
                                __read_only image2d_t src0,
                                __read_only image2d_t src1 FL_ARG)
{{
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    float ang = 0.0f, az = 0.0f;
    int is_uv = (dsz.x < OUT_W) ? 1 : 0;
    write_imagef(dst, loc, out_range(stitch_base(loc, dsz, index, src0, src1 FL_PASS, &ang, &az), is_uv));
}}
"""


# --------------------------------------------------------------------------
# Dive-case stitcher: calibrated dome refraction + multi-scale blind-band fill
#
# ``@NAME@`` tokens are substituted by ``_dive_cl_source`` (plain ``str.replace``; no brace escaping).
_OPENCL_DIVE_TEMPLATE = r"""
#define OUT_W @OUT_W@
#define PYR_W @PYR_W@
#define N_KEYS @N_KEYS@
#define KEY_STEP @KEY_STEP@f
#define FRAME_BASE @FRAME_BASE@              // source frame number of output frame 0
#define PYR_BASE @PYR_BASE@                // source frame number of the first frame the fill-atlas kernels see
#define N_FRAMES @N_FRAMES@
#define N_LUT @N_LUT@
#define LUT_INV_STEP @LUT_INV_STEP@f
#define AIR_SCALE @AIR_SCALE@f
#define WATER_S @WATER_S@f               // underwater dome: true angle = alpha / WATER_S + WATER_C * alpha^3
#define WATER_C @WATER_C@f
#define FEATHER_AIR @FEATHER_AIR@f
#define FEATHER_WATER @FEATHER_WATER@f
#define ALPHA_MAX 1.80f              // lens angles past ~103 deg are outside the calibrated polynomial
#define RIM_BINS @RIM_BINS@
#define RIM_RAMP 16.0f               // in-air rim ramp (px)
#define RIM_TRIM_W 12.0f             // underwater rim trim (px) keeping the direct image out of the violet penumbra
#define RIM_RAMP_W @RIM_RAMP_W@f             // underwater rim ramp (px) over which the direct image hands over to the fill
#define EDGE_MARGIN 0.005f           // unusable strip along the square sensor edges (fraction of the frame)
#define R_SAFE @R_SAFE@f               // px: closer to the lens centre than this no rim, edge or ramp is ever in reach
#define RIM_W_FLAT @RIM_W_FLAT@                // 1 when the underwater rim is the same at every image azimuth
#define PYR_INSET 6.0f               // px inside the usable rim where the fill pyramid stops reading the lens
#define R2A_N @R2A_N@
#define R2A_BASE @R2A_BASE@f
#define BG_W @BG_W@
#define BG_NA 6                      // robust background window: 13 image-azimuth steps of 2 deg (a 24-deg arc) ...
#define BG_DA 0.034907f
#define BG_SIG 3.0f                  // ... Gaussian-tapered (sigma in steps) ...
#define BG_NR 3                      // ... x 3 radial steps of 30 px (~4.5 deg deep)
#define BG_DR 30.0f
#define BG_N ((2 * BG_NA + 1) * BG_NR)
#define BG_H_Y @BG_H_Y@f               // tone bandwidth of the background mode (0..1 scale)
#define BG_H_UV @BG_H_UV@f
#define TAP_TRIM 30.0f               // px inside the usable rim where a neighbouring frame starts to count
#define TAP_RAMP 110.0f              // px over which its weight rises to full
#define TAP_Z_MIN @TAP_Z_MIN@f            // underwater a ray closer to the seam plane than this (|cos|) is blind in any frame
#define BG_D1 @BG_D1@f                 // depths (rad) inside the edge where the background tone and its slope are read
#define BG_D2 @BG_D2@f
#define SLOPE_REL @SLOPE_REL@f             // largest tone change the slope may carry across the band (x local luma)
#define SLOPE_UV @SLOPE_UV@f              // same for chroma (absolute)
#define TEX_LIM_Y @TEX_LIM_Y@f             // fine texture up to this strength is carried into the fill, none above twice it
#define TEX_LIM_UV @TEX_LIM_UV@f
#define TEX_GATE_Y @TEX_GATE_Y@f            // texture is not copied from where the lens deviates this much from its background
#define TEX_GATE_UV @TEX_GATE_UV@f
#define VIEW_FLAT @VIEW_FLAT@
#define VIEW_CURVED @VIEW_CURVED@
#define VIEW_CURVE @VIEW_CURVE@f
#define OUT_LIMITED @OUT_LIMITED@
#define N_VIEW @N_VIEW@

__constant float FRONT_CAL[16] = { @FRONT_CAL@ };
__constant float REAR_CAL[16]  = { @REAR_CAL@ };

// Usable image radius (px, 2880 grid) per 5-deg image azimuth, measured on this clip:
// [air front | air rear | water front | water rear].  Beyond ~1460 px the dome-aperture penumbra
// turns violet (green falls off before blue); in air, case hardware intrudes earlier at some azimuths.
__constant float RIM_TAB[4 * RIM_BINS] = {
@RIM_TAB@
};

// Per-keyframe underwater weight [0 = air, 1 = water]
__constant float WATER_PROBS[N_KEYS] = {
@WATER_PROBS@
};

// Underwater dome refraction: factory lens angle (rad) per true ray angle, 0..pi
__constant float ALPHA_W[N_LUT] = {
@ALPHA_W@
};

// Underwater rim penumbra correction from r = 1400 px in 16 px steps (measured on open water).
// The dome aperture shadow is not neutral (green falls off before blue, turning the rim violet),
// so luma and both chroma axes get their own gain.
__constant float VIG_GY[8] = { 1.001f, 1.004f, 1.018f, 1.083f, 1.217f, 1.805f, 3.000f, 3.000f };
__constant float VIG_GU[8] = { 0.991f, 0.989f, 0.985f, 0.981f, 0.982f, 1.043f, 1.308f, 2.000f };
__constant float VIG_GV[8] = { 1.010f, 1.014f, 1.029f, 1.099f, 1.240f, 1.827f, 3.000f, 3.000f };

// Factory lens angle (rad) per image radius, r = R2A_BASE + 8 px * i: [front | rear]
__constant float R2A[2 * R2A_N] = {
@R2A@
};

// Per source frame: world->camera orientation quaternion (x, y, z, w) from the IMU
__constant float QROT[N_FRAMES * 4] = {
@QROT@
};

#if VIEW_FLAT
// Per output frame: 3x3 view->camera rotation (row-major) + half the image-plane width
#define MAT_N @MAT_N@
__constant float MATS[N_VIEW * MAT_N] = {
@MATS@
};
@VIEW_DIR@
#endif

// Catmull-Rom bicubic read from 9 hardware-bilinear taps (exact: the two positive middle lobes of
// each axis are merged into one bilinear fetch) instead of 16 point reads
inline float4 sample_cubic(__read_only image2d_t img, float2 uv) {
    const sampler_t smp = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 isz = get_image_dim(img);
    float2 sz = (float2)((float)isz.x, (float)isz.y);
    float2 pos = uv * sz;
    float2 p1 = floor(pos - 0.5f) + 0.5f;
    float2 f = pos - p1;
    float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f));
    float2 w1 = 1.0f + f * f * (-2.5f + 1.5f * f);
    float2 w2 = f * (0.5f + f * (2.0f - 1.5f * f));
    float2 w3 = f * f * (-0.5f + 0.5f * f);
    float2 w12 = w1 + w2;
    float2 inv = 1.0f / sz;
    float2 t0 = (p1 - 1.0f) * inv;
    float2 t3 = (p1 + 2.0f) * inv;
    float2 t12 = (p1 + w2 / w12) * inv;
    float4 acc =
        (read_imagef(img, smp, (float2)(t0.x,  t0.y))  * w0.x
       + read_imagef(img, smp, (float2)(t12.x, t0.y))  * w12.x
       + read_imagef(img, smp, (float2)(t3.x,  t0.y))  * w3.x) * w0.y
      + (read_imagef(img, smp, (float2)(t0.x,  t12.y)) * w0.x
       + read_imagef(img, smp, (float2)(t12.x, t12.y)) * w12.x
       + read_imagef(img, smp, (float2)(t3.x,  t12.y)) * w3.x) * w12.y
      + (read_imagef(img, smp, (float2)(t0.x,  t3.y))  * w0.x
       + read_imagef(img, smp, (float2)(t12.x, t3.y))  * w12.x
       + read_imagef(img, smp, (float2)(t3.x,  t3.y))  * w3.x) * w3.y;
    return clamp(acc, 0.0f, 1.0f);
}

inline float rim_at(int lens, float rx, float ry, float wp) {
#if RIM_W_FLAT
    if (wp >= 1.0f) return RIM_TAB[(2 + lens) * RIM_BINS];
#endif
    float a = atan2(ry, rx) * (0.15915494309189535f * (float)RIM_BINS) - 0.5f;
    if (a < 0.0f) a += (float)RIM_BINS;
    int b0 = ((int)floor(a)) % RIM_BINS;
    int b1 = (b0 + 1) % RIM_BINS;
    float t = a - floor(a);
    float r_air = RIM_TAB[lens * RIM_BINS + b0] * (1.0f - t) + RIM_TAB[lens * RIM_BINS + b1] * t;
    float r_wat = RIM_TAB[(2 + lens) * RIM_BINS + b0] * (1.0f - t) + RIM_TAB[(2 + lens) * RIM_BINS + b1] * t;
    return r_air + (r_wat - r_air) * wp;
}

inline float water_prob(float fidx) {
    float kf = fidx / KEY_STEP;
    int k0 = clamp((int)floor(kf), 0, N_KEYS - 1);
    int k1 = min(k0 + 1, N_KEYS - 1);
    float kt = clamp(kf - (float)k0, 0.0f, 1.0f);
    return WATER_PROBS[k0] * (1.0f - kt) + WATER_PROBS[k1] * kt;
}

// True ray angle -> factory lens angle through the dome (air: seam-closing scale; water: calibrated LUT)
inline float lens_angle(float th, float wp) {
    float a_air = th * AIR_SCALE;
    if (wp <= 0.0f) return a_air;
    float x = th * LUT_INV_STEP;
    int i = clamp((int)floor(x), 0, N_LUT - 2);
    float f = x - (float)i;
    float a_w = ALPHA_W[i] + (ALPHA_W[i + 1] - ALPHA_W[i]) * f;
    return a_air + (a_w - a_air) * wp;
}

// Inverse of lens_angle(): factory lens angle -> true ray angle
inline float true_angle(float al, float wp) {
    float t_air = al / AIR_SCALE;
    if (wp <= 0.0f) return t_air;
    float t_w = al / WATER_S + WATER_C * al * al * al;
    if (wp >= 1.0f) return t_w;
    // mid-plunge the forward mapping is a blend of both media: invert it with a few secant steps
    float th = t_air + (t_w - t_air) * wp;
    for (int it = 0; it < 4; it++) {
        float a0 = lens_angle(th, wp);
        float g = (lens_angle(th + 0.01f, wp) - a0) * 100.0f;
        th -= (a0 - al) / max(g, 0.3f);
    }
    return th;
}

// Normalized image radius of a factory lens angle
inline float lens_radius(__constant float *cal, float al) {
    float ut = al * 0.6366197723675814f;
    return cal[9] * ut * (cal[12] + ut * (cal[13] + ut * (cal[14] + ut * cal[15])));
}

inline float radius_to_alpha(int lens, float r_px) {
    float x = clamp((r_px - R2A_BASE) * 0.125f, 0.0f, (float)(R2A_N - 1) - 0.001f);
    int i = (int)floor(x);
    return R2A[lens * R2A_N + i] + (R2A[lens * R2A_N + i + 1] - R2A[lens * R2A_N + i]) * (x - (float)i);
}

// Last usable image radius (px, 2880 grid) along one image azimuth: the optical rim or the square
// sensor edge, whichever comes first
inline float usable_radius(__constant float *cal, int lens, float cxn, float cyn, float wp) {
    float rim = rim_at(lens, cxn, cyn, wp) - RIM_TRIM_W * wp;
    float lim_x = (fabs(cxn) > 1e-4f)
        ? ((cxn > 0.0f ? 0.5f - EDGE_MARGIN - cal[10] : 0.5f - EDGE_MARGIN + cal[10]) / fabs(cxn)) : 10.0f;
    float lim_y = (fabs(cyn) > 1e-4f)
        ? ((cyn > 0.0f ? 0.5f - EDGE_MARGIN - cal[11] : 0.5f - EDGE_MARGIN + cal[11]) / fabs(cyn)) : 10.0f;
    return min(rim, 2880.0f * min(lim_x, lim_y));
}

// Undo the underwater rim penumbra (luma gain + chroma re-saturation) so the last ~40 px stay usable
inline float4 devignette(float4 c, float r_px, float wp, int is_uv) {
    if (wp <= 0.0f || r_px <= 1400.0f) return c;
    float x = clamp((r_px - 1400.0f) * 0.0625f, 0.0f, 6.999f);
    int i = (int)floor(x);
    float f = x - (float)i;
    if (is_uv) {
        float gu = 1.0f + (VIG_GU[i] + (VIG_GU[i + 1] - VIG_GU[i]) * f - 1.0f) * wp;
        float gv = 1.0f + (VIG_GV[i] + (VIG_GV[i + 1] - VIG_GV[i]) * f - 1.0f) * wp;
        c.x = 0.5f + (c.x - 0.5f) * gu;
        c.y = 0.5f + (c.y - 0.5f) * gv;
    } else {
        c.x *= 1.0f + (VIG_GY[i] + (VIG_GY[i + 1] - VIG_GY[i]) * f - 1.0f) * wp;
    }
    return clamp(c, 0.0f, 1.0f);
}

inline float seam_mask(float d_ang, float feather) {
    float w_lin = clamp((d_ang + feather * 0.5f) / feather, 0.0f, 1.0f);
    return w_lin * w_lin * (3.0f - 2.0f * w_lin);
}

// Front/rear blend factor that lets either lens run past the 90-deg seam wherever the other one is blind
inline float lens_alpha(float m, float v0, float v1) {
    float wf = (1.0f - m) * v0 + 0.02f * v0 * (1.0f - v1);
    float wr = m * v1 + 0.02f * v1 * (1.0f - v0);
    float ws = wf + wr;
    return (ws > 1e-6f) ? (wr / ws) : m;
}

// One ray as one lens sees it
typedef struct {
    float2 uv;      // where the ray lands in the lens image (normalized)
    float2 dir;     // unit image azimuth
    float r_px;     // image radius (px, 2880 grid)
    float r_in;     // radius where the direct image starts handing over to the fill
    float r_out;    // last usable radius along this image azimuth
    float cov;      // 0..1 (linear) how far the ray is inside the usable image
    float th;       // true ray angle from the lens axis (rad)
    float x;        // true angle beyond the lens' fully used area (rad): depth into the blind band
} lens_ray;

inline lens_ray lens_geom(__constant float *cal, int lens, float vx, float vy, float vz, float wp) {
    lens_ray g;
    float rx = cal[0]*vx + cal[1]*vy + cal[2]*vz;
    float ry = cal[3]*vx + cal[4]*vy + cal[5]*vz;
    float rz = cal[6]*vx + cal[7]*vy + cal[8]*vz;
    g.th = acos(clamp(rz, -1.0f, 1.0f));
    float inv_n = rsqrt(rx*rx + ry*ry + 1e-12f);
    g.dir = (float2)(rx * inv_n, ry * inv_n);
    float al_raw = lens_angle(g.th, wp);
    float rad_n = lens_radius(cal, min(al_raw, ALPHA_MAX));
    g.r_px = rad_n * 2880.0f;
    g.uv = (float2)(0.5f + cal[10], 0.5f + cal[11]) + rad_n * g.dir;
    if (g.r_px < R_SAFE) {              // deep inside the image: fully covered, nothing else to look up
        g.r_out = g.r_px + 1.0e4f;
        g.r_in = g.r_out;
        g.cov = 1.0f;
        g.x = 0.0f;
        return g;
    }
    float ramp = RIM_RAMP + (RIM_RAMP_W - RIM_RAMP) * wp;
    float r_out = usable_radius(cal, lens, g.dir.x, g.dir.y, wp);
    g.r_in = r_out - ramp;
    g.r_out = r_out;
    g.cov = (al_raw < ALPHA_MAX) ? clamp((r_out - g.r_px) / ramp, 0.0f, 1.0f) : 0.0f;
    g.x = 0.0f;
    if (g.cov < 1.0f)
        g.x = max(g.th - true_angle(radius_to_alpha(lens, g.r_in), wp), 0.0f);
    return g;
}

// Where one lens is read for a ray `depth` (true rad) inside its edge along the same image azimuth
inline float2 lens_uv_inside(__constant float *cal, lens_ray g, float depth, float wp, float *r_px) {
    float th = max(g.th - g.x - depth, 0.05f);
    float rad_n = min(lens_radius(cal, min(lens_angle(th, wp), ALPHA_MAX)), g.r_in / 2880.0f);
    *r_px = rad_n * 2880.0f;
    return (float2)(0.5f + cal[10], 0.5f + cal[11]) + rad_n * g.dir;
}

// Cubic B-spline read of one fill-pyramid level ([rear | front] atlas), every tap kept inside the lens' half
inline float4 pyr_tap(__read_only image2d_t lv, float2 uv, int lens) {
    const sampler_t smp = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 sz = get_image_dim(lv);
    float hw = 0.5f * (float)sz.x;
    float2 p = (float2)(uv.x * hw, uv.y * (float)sz.y) - 0.5f;
    float2 ip = floor(p);
    float2 f = p - ip;
    float2 f2 = f * f;
    float2 f3 = f2 * f;
    float2 w0 = (1.0f - 3.0f * f + 3.0f * f2 - f3) * (1.0f / 6.0f);
    float2 w1 = (3.0f * f3 - 6.0f * f2 + 4.0f) * (1.0f / 6.0f);
    float2 w3 = f3 * (1.0f / 6.0f);
    float2 g0 = w0 + w1;
    float2 g1 = 1.0f - g0;
    float2 lo = (float2)(0.5f, 0.5f);
    float2 hi = (float2)(hw - 0.5f, (float)sz.y - 0.5f);
    float2 h0 = clamp(ip - 0.5f + w1 / g0, lo, hi);
    float2 h1 = clamp(ip + 1.5f + w3 / g1, lo, hi);
    float ox = (lens == 0) ? hw : 0.0f;
    float2 inv = (float2)(1.0f / (float)sz.x, 1.0f / (float)sz.y);
    return g0.x * g0.y * read_imagef(lv, smp, (float2)(ox + h0.x, h0.y) * inv)
         + g1.x * g0.y * read_imagef(lv, smp, (float2)(ox + h1.x, h0.y) * inv)
         + g0.x * g1.y * read_imagef(lv, smp, (float2)(ox + h0.x, h1.y) * inv)
         + g1.x * g1.y * read_imagef(lv, smp, (float2)(ox + h1.x, h1.y) * inv);
}

// One lens' edge as the blind-band fill sees it:
//   tone:  the lens' robust background (dolphins, bubbles, beams removed) extrapolated to the edge
//   rise:  the tone change its slope would produce across the whole band of width `band_w`
inline void fill_edge(__constant float *cal, int lens, lens_ray g, float wp, float band_w, int is_uv,
                      __read_only image2d_t bg, float4 *tone, float4 *rise) {
    float r_px;
    float4 a = pyr_tap(bg, lens_uv_inside(cal, g, BG_D1, wp, &r_px), lens);
    float4 b = pyr_tap(bg, lens_uv_inside(cal, g, BG_D2, wp, &r_px), lens);
    // a gentle illumination gradient passes unchanged; the step next to a hull is capped
    float4 lim = is_uv ? (float4)(SLOPE_UV) : SLOPE_REL * max(a, 0.05f);
    float4 s = lim * tanh((a - b) * (band_w / (BG_D2 - BG_D1)) / lim);
    *tone = a + s * (BG_D1 / band_w);
    *rise = s;
}

// The lens' own fine texture (sensor grain, codec texture) read mirrored about its edge, so the band
// keeps the grain of the live image.  Limited to grain strength, and switched off wherever the
// lens shows an object rather than open water, so no dolphin or bubble is copied into the band.
inline float4 fill_texture(__constant float *cal, int lens, lens_ray g, float wp, int is_uv,
                           __read_only image2d_t src, __read_only image2d_t l3, __read_only image2d_t bg) {
    const sampler_t smp_lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float r_px;
    float2 uv = lens_uv_inside(cal, g, g.x, wp, &r_px);
    float4 p3 = pyr_tap(l3, uv, lens);
    float4 dev = p3 - pyr_tap(bg, uv, lens);
    float gate = is_uv ? exp(-(dev.x * dev.x + dev.y * dev.y) / (TEX_GATE_UV * TEX_GATE_UV))
                       : exp(-(dev.x * dev.x) / (TEX_GATE_Y * TEX_GATE_Y));
    if (gate < 0.01f) return (float4)(0.0f);
    float4 s = is_uv ? read_imagef(src, smp_lin, uv) : sample_cubic(src, uv);
    float4 fine = devignette(s, r_px, wp, is_uv) - p3;
    // grain passes untouched; anything stronger than grain (an edge) fades out completely
    float lim = is_uv ? TEX_LIM_UV : TEX_LIM_Y;
    float mag = is_uv ? max(fabs(fine.x), fabs(fine.y)) : fabs(fine.x);
    return fine * (gate * (1.0f - smoothstep(lim, 2.0f * lim, mag)));
}

// Robust local-linear level of weighted samples v(a, r) at a = r = 0 (a robust LOESS): a plane
// v ~ c0 + c1 a + c2 r is fitted by iteratively re-weighted least squares while the tone bandwidth
// of the Gaussian residual weights is annealed down to `h`.  Because a tone gradient is part of
// the model it is neither flattened nor turned into steps, while a minority of samples that do
// not lie on the plane -- a dolphin and its glow on open water -- stops counting.
inline float robust_plane(float *v, float *w, float *pa, float *pr, int n, float h) {
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    float hk = 1.0e3f;
    for (int it = 0; it < 6; it++) {
        float k = -0.5f / (hk * hk);
        float s0 = 0.0f, sa = 0.0f, sr = 0.0f, saa = 0.0f, sar = 0.0f, srr = 0.0f;
        float t0 = 0.0f, ta = 0.0f, tr = 0.0f, e2 = 0.0f;
        for (int i = 0; i < n; i++) {
            float e = v[i] - (c0 + c1 * pa[i] + c2 * pr[i]);
            float wi = w[i] * exp(k * e * e);
            s0 += wi; sa += wi * pa[i]; sr += wi * pr[i];
            saa += wi * pa[i] * pa[i]; sar += wi * pa[i] * pr[i]; srr += wi * pr[i] * pr[i];
            t0 += wi * v[i]; ta += wi * v[i] * pa[i]; tr += wi * v[i] * pr[i];
            e2 += w[i] * e * e;
        }
        if (it == 0) {
            float ws = 0.0f;
            for (int i = 0; i < n; i++) ws += w[i];
            // first pass: plain weighted fit (all residual weights 1), then anneal from its scatter
            saa += 1.0e-3f * s0; srr += 1.0e-3f * s0;
            float det = s0 * (saa * srr - sar * sar) - sa * (sa * srr - sar * sr) + sr * (sa * sar - saa * sr);
            if (fabs(det) > 1.0e-12f) {
                c0 = (t0 * (saa * srr - sar * sar) - sa * (ta * srr - sar * tr) + sr * (ta * sar - saa * tr)) / det;
                c1 = (s0 * (ta * srr - sar * tr) - t0 * (sa * srr - sar * sr) + sr * (sa * tr - ta * sr)) / det;
                c2 = (s0 * (saa * tr - ta * sar) - sa * (sa * tr - ta * sr) + t0 * (sa * sar - saa * sr)) / det;
            } else {
                c0 = t0 / max(s0, 1.0e-6f);
            }
            float var = 0.0f;
            for (int i = 0; i < n; i++) {
                float e = v[i] - (c0 + c1 * pa[i] + c2 * pr[i]);
                var += w[i] * e * e;
            }
            hk = max(h, 0.7f * sqrt(var / ws));
            continue;
        }
        if (s0 < 1.0e-6f) break;
        saa += 1.0e-3f * s0; srr += 1.0e-3f * s0;
        float det = s0 * (saa * srr - sar * sar) - sa * (sa * srr - sar * sr) + sr * (sa * sar - saa * sr);
        if (fabs(det) > 1.0e-12f * s0 * s0 * s0) {
            c0 = (t0 * (saa * srr - sar * sar) - sa * (ta * srr - sar * tr) + sr * (ta * sar - saa * tr)) / det;
            c1 = (s0 * (ta * srr - sar * tr) - t0 * (sa * srr - sar * sr) + sr * (sa * tr - ta * sr)) / det;
            c2 = (s0 * (saa * tr - ta * sar) - sa * (sa * tr - ta * sr) + t0 * (sa * sar - saa * sr)) / det;
        }
        hk = max(h, hk * 0.6f);
    }
    return c0;
}

// Robust background of one lens: the robust local-linear tone (robust_plane) of the 16x low-pass
// over a window that follows the image circle -- a 24-deg arc, ~4.5 deg deep, Gaussian-tapered along
// the arc.  Whatever does not belong to the smooth tone field (dolphins, even a whole pod with its
// glow, bubbles, a sunbeam) drops out, while tone gradients stay; being shallow, it can be read
// right next to the rim, and being densely sampled and tapered it changes smoothly along the rim
// (no streaks when it is carried across the blind band).  Near and beyond the rim the window is
// slid back along the image azimuth until it lies wholly inside the usable image.
inline float4 pyr_bg_lens(__constant float *cal, int lens, __read_only image2d_t src, float2 uv, float wp, int is_uv) {
    const sampler_t smp_lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float2 c = (float2)(0.5f + cal[10], 0.5f + cal[11]);
    float2 q = uv - c;
    float r = length(q);
    float2 dir = (r > 1e-6f) ? q / r : (float2)(1.0f, 0.0f);
    float r_c = min(r * 2880.0f,
                    usable_radius(cal, lens, dir.x, dir.y, wp) - PYR_INSET - 0.5f * (float)(BG_NR - 1) * BG_DR);
    int2 ssz = get_image_dim(src);
    float2 lo = (float2)(1.0f / (float)ssz.x, 0.5f / (float)ssz.y);      // half a texel of this lens' half
    float ox = (lens == 0) ? 0.5f : 0.0f;
    float va[BG_N];
    float vb[BG_N];
    float wt[BG_N];
    float pa[BG_N];
    float pr[BG_N];
    int n = 0;
    for (int i = -BG_NA; i <= BG_NA; i++) {
        float ang = (float)i * BG_DA;
        float cs = cos(ang), sn = sin(ang);
        float2 d2 = (float2)(dir.x * cs - dir.y * sn, dir.x * sn + dir.y * cs);
        float r_max = usable_radius(cal, lens, d2.x, d2.y, wp) - PYR_INSET;
        float wa = exp(-0.5f * (float)(i * i) / (BG_SIG * BG_SIG));
        for (int j = 0; j < BG_NR; j++) {
            float dr = (float)j - 0.5f * (float)(BG_NR - 1);
            float rr = min(r_c + dr * BG_DR, r_max) * (1.0f / 2880.0f);
            float2 sp = clamp(c + d2 * rr, lo, 1.0f - lo);
            float4 t = read_imagef(src, smp_lin, (float2)(ox + 0.5f * sp.x, sp.y));
            va[n] = t.x;
            vb[n] = t.y;
            wt[n] = wa;
            pa[n] = (float)i * (1.0f / (float)BG_NA);
            pr[n] = dr;
            n++;
        }
    }
    float4 o = (float4)(robust_plane(va, wt, pa, pr, n, is_uv ? BG_H_UV : BG_H_Y), 0.0f, 0.0f, 1.0f);
    if (is_uv) o.y = robust_plane(vb, wt, pa, pr, n, BG_H_UV);
    return o;
}

// Re-express a camera-frame ray at frame f0 in the camera frame of frame f1 (pure IMU rotation)
inline float3 qrot(float4 q, float3 v) {
    float3 t = 2.0f * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

inline float3 ray_at_frame(float3 d, int f0, int f1) {
    float4 qa = (float4)(-QROT[f0*4], -QROT[f0*4 + 1], -QROT[f0*4 + 2], QROT[f0*4 + 3]);
    float4 qb = (float4)( QROT[f1*4],  QROT[f1*4 + 1],  QROT[f1*4 + 2], QROT[f1*4 + 3]);
    return qrot(qb, qrot(qa, d));
}

// One neighbouring frame (`off` frames away) as a source of what is inside the blind band now: as
// the camera turns, a ray that is blind now was seen by a lens a moment earlier or later.  Only
// what that frame shows *on top of its own background tone* is taken -- a dolphin, bubbles, beams,
// grain -- so the band's tone still comes from the current frame alone and nothing but an actual
// object can be cut where a neighbour's coverage ends.  Composited nearest frame first.
inline void fill_tap(float4 *acc, float *rem, __read_only image2d_t tap_f, __read_only image2d_t tap_r,
                     __read_only image2d_t tap_bg, int f0, int off, float3 d, float wp, int is_uv) {
    const sampler_t smp_lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    if (*rem <= 0.004f) return;
    int f1 = clamp(f0 + off, 0, N_FRAMES - 1);
    if (f1 == f0) return;
    // same medium only, and never the splash frames around a plunge or an exit
    float wp1 = water_prob((float)f1);
    if (fabs(wp1 - wp) > 0.05f) return;
    if (wp > 0.5f) {
        if (wp1 < 0.98f
            || water_prob((float)max(0, f1 - 12)) < 0.95f
            || water_prob((float)min(N_FRAMES - 1, f1 + 12)) < 0.95f) return;
    }
    float3 g = ray_at_frame(d, f0, f1);
    if (wp > 0.5f && fabs(g.z) < TAP_Z_MIN) return;      // still inside the blind band at that instant
    float4 det;
    float c;
    if (g.z >= 0.0f) {
        lens_ray t = lens_geom(FRONT_CAL, 0, g.x, -g.y, g.z, wp1);
        c = clamp((t.r_out - TAP_TRIM - t.r_px) / TAP_RAMP, 0.0f, 1.0f);
        if (c <= 0.004f) return;
        float4 sm = is_uv ? read_imagef(tap_f, smp_lin, t.uv) : sample_cubic(tap_f, t.uv);
        det = devignette(sm, t.r_px, wp1, is_uv) - pyr_tap(tap_bg, t.uv, 0);
    } else {
        lens_ray t = lens_geom(REAR_CAL, 1, -g.x, -g.y, -g.z, wp1);
        c = clamp((t.r_out - TAP_TRIM - t.r_px) / TAP_RAMP, 0.0f, 1.0f);
        if (c <= 0.004f) return;
        float4 sm = is_uv ? read_imagef(tap_r, smp_lin, t.uv) : sample_cubic(tap_r, t.uv);
        det = devignette(sm, t.r_px, wp1, is_uv) - pyr_tap(tap_bg, t.uv, 1);
    }
    c = c * c * (3.0f - 2.0f * c);
    *acc += (*rem) * c * det;
    *rem *= (1.0f - c);
}

// Fill atlas level 0: each lens low-passed 8x into a [rear | front] atlas.  Texels beyond the
// usable image keep the value at the rim along their own image azimuth, so no blur ever reads the
// penumbra or the black corners.
inline float4 pyr0_lens(__constant float *cal, int lens, __read_only image2d_t src, float2 uv, float wp, int is_uv) {
    const sampler_t smp_lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float2 c = (float2)(0.5f + cal[10], 0.5f + cal[11]);
    float2 q = uv - c;
    float r = length(q);
    float2 dir = (r > 1e-6f) ? q / r : (float2)(1.0f, 0.0f);
    float r_lim = (usable_radius(cal, lens, dir.x, dir.y, wp) - PYR_INSET) / 2880.0f;
    float r_s = min(r, r_lim);
    float2 p = c + dir * r_s;
    int2 ssz = get_image_dim(src);
    float2 st = (float2)(2.0f / (float)ssz.x, 2.0f / (float)ssz.y);
    float4 acc = (float4)(0.0f);
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++)
            acc += read_imagef(src, smp_lin, p + (float2)(((float)i - 1.5f) * st.x, ((float)j - 1.5f) * st.y));
    return devignette(acc * 0.0625f, r_s * 2880.0f, wp, is_uv);
}

__kernel void dive_pyr0(__write_only image2d_t dst,
                        unsigned int index,
                        __read_only image2d_t src0,
                        __read_only image2d_t src1)
{
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int is_uv = (dsz.x < PYR_W) ? 1 : 0;
    int hw = dsz.x / 2;
    float wp = water_prob((float)((int)index + PYR_BASE));
    float v = ((float)loc.y + 0.5f) / (float)dsz.y;
    float4 c;
    if (loc.x >= hw)
        c = pyr0_lens(FRONT_CAL, 0, src0, (float2)(((float)(loc.x - hw) + 0.5f) / (float)hw, v), wp, is_uv);
    else
        c = pyr0_lens(REAR_CAL, 1, src1, (float2)(((float)loc.x + 0.5f) / (float)hw, v), wp, is_uv);
    write_imagef(dst, loc, c);
}

__kernel void dive_pyr_bg(__write_only image2d_t dst,
                          unsigned int index,
                          __read_only image2d_t src)
{
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int is_uv = (dsz.x < BG_W) ? 1 : 0;
    int hw = dsz.x / 2;
    float wp = water_prob((float)((int)index + PYR_BASE));
    float v = ((float)loc.y + 0.5f) / (float)dsz.y;
    float4 c;
    if (loc.x >= hw)
        c = pyr_bg_lens(FRONT_CAL, 0, src, (float2)(((float)(loc.x - hw) + 0.5f) / (float)hw, v), wp, is_uv);
    else
        c = pyr_bg_lens(REAR_CAL, 1, src, (float2)(((float)loc.x + 0.5f) / (float)hw, v), wp, is_uv);
    write_imagef(dst, loc, c);
}

__kernel void stitch_dive(__write_only image2d_t dst,
                          unsigned int index,
                          __read_only image2d_t src0,
                          __read_only image2d_t src1,
                          __read_only image2d_t mb_corr,
                          __read_only image2d_t l3,
                          __read_only image2d_t bg@TAP_ARGS@)
{
    const sampler_t smp_lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    const sampler_t smp_rep = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_REPEAT | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int is_uv = (dsz.x < OUT_W) ? 1 : 0;

#if VIEW_FLAT
    // Virtual camera looking straight at the two lenses (no intermediate sphere)
    int b = min((int)index, N_VIEW - 1) * MAT_N;
    float tx = MATS[b + 9];
    float ty = tx * ((float)dsz.y / (float)dsz.x);
    float vx = ((2.0f * ((float)loc.x + 0.5f) / (float)dsz.x) - 1.0f) * tx;
    float vy = (1.0f - (2.0f * ((float)loc.y + 0.5f) / (float)dsz.y)) * ty;
#if MAT_N > 10
    float3 vd = view_dir_d(vx, vy, MATS[b + 10]);
#else
    float3 vd = view_dir(vx, vy);
#endif
    float3 d = normalize((float3)(
        MATS[b + 0] * vd.x + MATS[b + 1] * vd.y + MATS[b + 2] * vd.z,
        MATS[b + 3] * vd.x + MATS[b + 4] * vd.y + MATS[b + 5] * vd.z,
        MATS[b + 6] * vd.x + MATS[b + 7] * vd.y + MATS[b + 8] * vd.z));
#else
    float u_eq = ((float)loc.x + 0.5f) / (float)dsz.x;
    float v_eq = ((float)loc.y + 0.5f) / (float)dsz.y;
    float yaw = (u_eq - 0.5f) * 6.283185307179586f;
    float pitch = (0.5f - v_eq) * 3.141592653589793f;
    float cp = cos(pitch);
    float3 d = (float3)(cp * sin(yaw), sin(pitch), cp * cos(yaw));
#endif
    float ang = acos(clamp(d.z, -1.0f, 1.0f));

    int f0 = clamp((int)index + FRAME_BASE, 0, N_FRAMES - 1);
    float wp = water_prob((float)((int)index + FRAME_BASE));
    float feather = FEATHER_AIR + (FEATHER_WATER - FEATHER_AIR) * wp;
    float m = seam_mask(ang - 1.5707963f, feather);

    float4 o = (float4)(0.0f);
    float cov = 0.0f;
    lens_ray g0, g1;
    // Away from the seam feather only the lens a ray points into can see it: when that lens covers
    // the ray fully, the other one is never looked at.
    int both = 1;
    if (ang < 1.5707963f - feather) {
        g0 = lens_geom(FRONT_CAL, 0, d.x, -d.y, d.z, wp);
        if (g0.cov >= 1.0f) {
            float4 c0 = is_uv ? read_imagef(src0, smp_lin, g0.uv) : sample_cubic(src0, g0.uv);
            o = devignette(c0, g0.r_px, wp, is_uv);
            cov = 1.0f;
            both = 0;
        }
    } else if (ang > 1.5707963f + feather) {
        g1 = lens_geom(REAR_CAL, 1, -d.x, -d.y, -d.z, wp);
        if (g1.cov >= 1.0f) {
            float4 c1 = is_uv ? read_imagef(src1, smp_lin, g1.uv) : sample_cubic(src1, g1.uv);
            o = devignette(c1, g1.r_px, wp, is_uv);
            cov = 1.0f;
            both = 0;
        }
    }
    if (both) {
        g0 = lens_geom(FRONT_CAL, 0,  d.x, -d.y,  d.z, wp);
        g1 = lens_geom(REAR_CAL,  1, -d.x, -d.y, -d.z, wp);
        float cov_lin = max(g0.cov, g1.cov);
        cov = cov_lin * cov_lin * (3.0f - 2.0f * cov_lin);
        float a = lens_alpha(m, g0.cov, g1.cov);
        if (cov > 0.0f) {
            if (a < 0.999f) {
                float2 uv0 = clamp(g0.uv, 0.002f, 0.998f);
                float4 c0 = is_uv ? read_imagef(src0, smp_lin, uv0) : sample_cubic(src0, uv0);
                o += (1.0f - a) * devignette(c0, g0.r_px, wp, is_uv);
            }
            if (a > 0.001f) {
                float2 uv1 = clamp(g1.uv, 0.002f, 0.998f);
                float4 c1 = is_uv ? read_imagef(src1, smp_lin, uv1) : sample_cubic(src1, uv1);
                o += a * devignette(c1, g1.r_px, wp, is_uv);
            }
        }
    }
    // In air the lenses do overlap (seam-closing scale) but differ in veiling glare / exposure:
    // add the multi-band (Burt-Adelson) seam-belt correction computed by mb_belt -> mb_compose.
    if (cov > 0.0f && wp < 0.999f && ang > 0.52359878f && ang < 2.61799388f) {
        float az = atan2(d.y, d.x);
        if (az < 0.0f) az += 6.283185307179586f;
        float bv = clamp((ang - 0.52359878f) / 2.09439510f, 0.005f, 0.995f);
        float4 corr = (read_imagef(mb_corr, smp_rep, (float2)(az * 0.15915494309189535f, bv)) - 0.5f) * (1.0f - wp);
        o.x += corr.x;
        if (is_uv) o.y += corr.y;
    }

    if (cov < 0.996f) {
        // Blind band (underwater the lenses do not overlap, so there is nothing to blend).
        // Tone, from the current frame alone: a cubic Hermite span from edge to edge along the
        // ray's own meridian that matches each lens' background value *and* slope, so the band
        // meets both lenses without a step or a crease and a gradient (e.g. the dark antisolar
        // cone) runs on through it.
        float band_w = g0.x + g1.x + 1e-4f;
        float t = g0.x / band_w;
        float t2 = t * t;
        float t3 = t2 * t;
        float4 v0, s0, v1, s1;
        fill_edge(FRONT_CAL, 0, g0, wp, band_w, is_uv, bg, &v0, &s0);
        fill_edge(REAR_CAL,  1, g1, wp, band_w, is_uv, bg, &v1, &s1);
        float4 fill = (2.0f * t3 - 3.0f * t2 + 1.0f) * v0 + (t3 - 2.0f * t2 + t) * s0
                    + (3.0f * t2 - 2.0f * t3) * v1 + (t2 - t3) * s1;
        // Objects, from gyro-registered neighbouring frames (nearest first) wherever one saw this ray
        float4 obj = (float4)(0.0f);
        float rem = 1.0f;
@TAP_CALLS@
        fill += obj;
        // Texture where no neighbour reached: each lens' real grain mirrored about its edge,
        // cross-faded at constant power.  The direct image's grain fades with `cov` across the
        // hand-over ramp and a neighbour's with its coverage, so the mirrored grain is weighted
        // to keep the (independent) grains adding up to the same strength everywhere.
        float got = (1.0f - cov) * (1.0f - rem);
        float wg = sqrt(max(1.0f - cov * cov - got * got, 0.0f));
        float4 tex = (float4)(0.0f);
        if (wg > 0.03f) {
            float wt0 = cos(t * 1.5707963f);
            float wt1 = sin(t * 1.5707963f);
            if (wt0 > 0.03f) tex += wt0 * fill_texture(FRONT_CAL, 0, g0, wp, is_uv, src0, l3, bg);
            if (wt1 > 0.03f) tex += wt1 * fill_texture(REAR_CAL,  1, g1, wp, is_uv, src1, l3, bg);
        }
        o = o * cov + clamp(fill, 0.0f, 1.0f) * (1.0f - cov) + tex * wg;
    }
    o = clamp(o, 0.0f, 1.0f);
#if OUT_LIMITED
    // full-range lens data -> limited-range delivery
    if (is_uv) {
        o.x = 0.50196078f + (o.x - 0.50196078f) * 0.87843137f;
        o.y = 0.50196078f + (o.y - 0.50196078f) * 0.87843137f;
    } else {
        o.x = 0.06274510f + o.x * 0.85882353f;
    }
#endif
    write_imagef(dst, loc, o);
}
"""

# Small table-free helpers (instant JIT): a plain frame copy, and the per-lens 2x downsample of a
# [rear | front] atlas (4x4 binomial)
_OPENCL_DIVE_PYR_DOWN_SRC = """\
__kernel void dive_copy(__write_only image2d_t dst,
                        unsigned int index,
                        __read_only image2d_t src)
{
    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    write_imagef(dst, loc, read_imagef(src, smp, loc));
}

__kernel void dive_pyr_dn(__write_only image2d_t dst,
                          unsigned int index,
                          __read_only image2d_t src)
{
    const sampler_t smp = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int2 ssz = get_image_dim(src);
    int hw = dsz.x / 2;
    float shw = 0.5f * (float)ssz.x;
    int side = (loc.x >= hw) ? 1 : 0;
    float sx = ((float)(loc.x - side * hw) + 0.5f) / (float)hw * shw;
    float sy = ((float)loc.y + 0.5f) / (float)dsz.y * (float)ssz.y;
    float4 acc = (float4)(0.0f);
    for (int j = 0; j < 2; j++) {
        float ty = clamp(sy + ((float)j - 0.5f) * 1.5f, 0.5f, (float)ssz.y - 0.5f) / (float)ssz.y;
        for (int i = 0; i < 2; i++) {
            float tx = clamp(sx + ((float)i - 0.5f) * 1.5f, 0.5f, shw - 0.5f) + (float)side * shw;
            acc += read_imagef(src, smp, (float2)(tx / (float)ssz.x, ty));
        }
    }
    write_imagef(dst, loc, acc * 0.25f);
}
"""

# Blind-band fill atlas sizes ([rear | front], luma grid): 8x low-pass, 16x low-pass, robust background
DIVE_PYR_SIZES = ((720, 360), (360, 180), (180, 90))


def _format_lens_cal(lens, crop_ratio: float, *, dis: bool = False) -> str:
    crop_h = lens.ref_h * crop_ratio
    r = lens.rot
    if lens.model:
        xi, fx, fy, k1, k2, k3, k4, p1, p2 = lens.model
        center = .5 if dis else 0.
        vals = (*r[0], *r[1], *r[2], fx / crop_h, (lens.cx_off + center) / crop_h, (lens.cy_off + center) / crop_h,
                fy / crop_h, xi, k1, k2, k3, k4, p1, p2, lens.unit)
        return ", ".join(f"{v:.8f}f" for v in (vals + lens.v6 if dis else vals))
    vals = (
        r[0][0], r[0][1], r[0][2],
        r[1][0], r[1][1], r[1][2],
        r[2][0], r[2][1], r[2][2],
        lens.radius / crop_h,
        lens.cx_off / crop_h,
        lens.cy_off / crop_h,
        lens.c[0], lens.c[1], lens.c[2], lens.c[3],
    )
    return ", ".join(f"{v:.8f}f" for v in vals)


@dataclass(frozen=True)
class RollingShutter:
    """Rolling-shutter table for a flat-view render: per output frame ``n`` rotation vectors across
    the sensor readout (:func:`look360.gyro.rolling_shutter_vectors`), read along the lens image's
    rows (``axis`` 0) or columns (1); ``rear_flip`` when the rear lens image is read in the opposite
    order."""
    rows: list
    n: int
    axis: int = 0
    rear_flip: bool = False


_SEAM_BODY = """    float ang = acos(clamp(dz, -1.0f, 1.0f));
    float az = atan2(dy, dx);
    if (az < 0.0f) az += 6.283185307179586f;
    *ang_out = ang;
    *az_out = az;

    float kf = ((float)index + KEY_BASE) / KEY_STEP;
    int k0 = clamp((int)floor(kf), 0, N_KEYS - 1);
    int k1 = min(k0 + 1, N_KEYS - 1);
    float kt = clamp(kf - (float)k0, 0.0f, 1.0f);

    float2 sp = SEAM_PARAMS(az);
    float s_az = sp.x;
    float ang_seam = sp.y;

    float dist_s = fabs(ang - ang_seam);
    float tw = clamp(1.0f - dist_s * 1.79049311f, 0.0f, 1.0f);
    float s_eff = s_az * (tw * tw * (3.0f - 2.0f * tw));

    float rad_scale = RAD_SCALES[k0] * (1.0f - kt) + RAD_SCALES[k1] * kt;
    float wp = WATER_PROBS[k0] * (1.0f - kt) + WATER_PROBS[k1] * kt;
    float feather = FEATHER_RAD * (1.0f - wp) + FEATHER_WATER * wp;

    float w_rear = mask_m0(ang - ang_seam, feather);

    if (w_rear <= 0.001f) {
        float3 p0 = lens_front(dx, dy, dz, rad_scale, s_eff, index);
        float2 uv0 = clamp(p0.xy, 0.002f, 0.998f);
        return is_uv ? read_imagef(src0, smp_lin, uv0) : sample_cubic(src0, uv0);
    }
    if (w_rear >= 0.999f) {
        float3 p1 = lens_rear(dx, dy, dz, rad_scale, s_eff, index);
        float2 uv1 = clamp(p1.xy, 0.002f, 0.998f);
        return is_uv ? read_imagef(src1, smp_lin, uv1) : sample_cubic(src1, uv1);
    }
    float3 p0 = lens_front(dx, dy, dz, rad_scale, s_eff, index);
    float3 p1 = lens_rear(dx, dy, dz, rad_scale, s_eff, index);
    float v_ok0 = edge_ok(p0, rad_scale, wp, is_uv);
    float v_ok1 = edge_ok(p1, rad_scale, wp, is_uv);
    float sin_az = sin(az);
    float nadir_lo = min(1410.0f, 1340.0f * rad_scale);
    float nadir_hi = min(1428.0f, 1358.0f * rad_scale);
    if (sin_az < -0.84f && p0.z > nadir_lo) {
        v_ok0 *= clamp((nadir_hi - p0.z) / 18.0f, 0.0f, 1.0f);
    }
    float wf = (1.0f - w_rear) * v_ok0;
    float wr = w_rear * v_ok1;
    float ws = wf + wr;
    float alpha = (ws > 1e-5f) ? (wr / ws) : w_rear;

    float2 uv0 = clamp(p0.xy, 0.002f, 0.998f);
    float2 uv1 = clamp(p1.xy, 0.002f, 0.998f);
    float4 c0 = is_uv ? read_imagef(src0, smp_lin, uv0) : sample_cubic(src0, uv0);
    float4 c1 = is_uv ? read_imagef(src1, smp_lin, uv1) : sample_cubic(src1, uv1);
    return c0 * (1.0f - alpha) + c1 * alpha;"""

_PROJECTION = """    return (float2)(cal[9]  * (x * g + 2.0f * cal[18] * x * y + cal[19] * (q + 2.0f * x * x)),
                    cal[12] * (y * g + cal[18] * (q + 2.0f * y * y) + 2.0f * cal[19] * x * y));"""

_DIS_V6 = """
    // See disflow._project. V6 stores x tangential first, followed by y.
    g += q*q*q*q*q * cal[21];
    float px = cal[18] + q * cal[22], py = cal[19] + q * cal[23];
    return (float2)(cal[9] * (x*g + px*(q + 2*x*x) + 2*py*x*y + q*(cal[24] + q*cal[26])),
                    cal[12] * (y*g + py*(q + 2*y*y) + 2*px*x*y + q*(cal[25] + q*cal[27])));
"""

# Per-frame normalized lens offsets. Interpolate high and low bytes independently
# in hardware. Linear reconstruction commutes with bilinear interpolation.
_DIS_HELPERS = """
inline float dis_code(__read_only image2d_t fl, float2 uv, int layer, int chroma) {
    const sampler_t s = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    uv.y += layer * 100;
    float2 code = read_imagef(fl, s, uv).xy;
    if (!chroma) code.y = read_imagef(fl, s, uv + (float2)(201.0f, 0.0f)).x;
    return dot(code, (float2)(65280.0f, 255.0f));
}

inline float2 dis_shift(__read_only image2d_t fl, float2 uv, int layer, int chroma) {
    float2 d = (float2)(dis_code(fl, uv, layer, chroma), dis_code(fl, uv, layer+1, chroma));
    return (d - 32768.0f) / 262144.0f;
}

"""

_DIS_BODY = """
    // Only the overlap needs the 200 x 100 table. Retain the full-resolution
    // analytic projection, including per-pixel rolling shutter, on both lenses.
    *ang_out = *az_out = 0.0f;
    int overlap = fabs(dz) < 0.2f;
    float alpha = dz < 0.0f ? 1.0f : 0.0f;
    float2 pos = (float2)(0.0f);
    if (overlap) {
        float u = atan2(-dx, -dz) * (100.0f / M_PI_F);
        if (u < 0.0f) u += 200.0f;
        pos = (float2)(u, acos(clamp(dy, -1.0f, 1.0f)) * (99.0f / M_PI_F)) + 0.5f;
        alpha = clamp(dis_code(fl, pos, 0, is_uv) / 65535.0f, 0.0f, 1.0f);
    }
    float4 front = (float4)(0.0f), rear = (float4)(0.0f);
    if (alpha < 1.0f) {
        float2 uv = lens_front(dx, dy, dz, 1.0f, 0.0f, index).xy;
        if (overlap) uv += dis_shift(fl, pos, 3, is_uv);
        uv = clamp(uv, 0.002f, 0.998f);
        front = is_uv ? read_imagef(src0, smp_lin, uv) : sample_cubic(src0, uv);
    }
    if (alpha > 0.0f) {
        float2 uv = lens_rear(dx, dy, dz, 1.0f, 0.0f, index).xy;
        if (overlap) uv += dis_shift(fl, pos, 1, is_uv);
        uv = clamp(uv, 0.002f, 0.998f);
        rear = is_uv ? read_imagef(src1, smp_lin, uv) : sample_cubic(src1, uv);
    }
    return mix(front, rear, alpha);
"""


def _format_flow_cl(flow: SeamFlowSolution, w: int, front_cal, rear_cal, crop_ratio: float, *,
                    key_base: float = 0.0, view_mats: list[tuple[float, ...]] | None = None,
                    view_curve: float = 0.0, limited_out: bool = False,
                    rolling: "RollingShutter | None" = None, flow_img: bool = False, dis: bool = False) -> str:
    """Instantiate ``_OPENCL_STITCH_TEMPLATE`` (seam flow + multi-band belt kernels) for one clip.

    ``key_base`` is the number of frames between the first seam keyframe and output frame 0 (a
    windowed solve); ``view_mats`` renders a virtual camera (projection ``view_curve``, see
    ``VIEW_DIR_CL``) instead of the sphere.  With ``flow_img`` the kernels take the seam
    parameters from an extra data image (:func:`seam_row_image`) and ``flow`` only gives the table
    sizes: the text then does not depend on the frame.
    """
    s_rows = []
    d_rows = []
    for k in range(flow.n_keys):
        chunk = flow.shifts_rad[k * flow.n_bins: (k + 1) * flow.n_bins]
        s_rows.append("  " + ", ".join(f"{v:.6f}f" for v in chunk))
        d_chunk = flow.seam_delta_rad[k * flow.n_bins: (k + 1) * flow.n_bins]
        d_rows.append("  " + ", ".join(f"{v:.6f}f" for v in d_chunk))
    r_rows = [
        "  " + ", ".join(f"{v:.6f}f" for v in flow.rad_scales[i:i + 12])
        for i in range(0, flow.n_keys, 12)
    ]
    w_rows = [
        "  " + ", ".join(f"{v:.6f}f" for v in flow.water_probs[i:i + 12])
        for i in range(0, flow.n_keys, 12)
    ]
    return _OPENCL_STITCH_TEMPLATE.format(
        projection=_DIS_V6 if dis else _PROJECTION,
        dis_helpers=_DIS_HELPERS if dis else "",
        stitch_body=_DIS_BODY if dis else _SEAM_BODY,
        out_w=w,
        n_keys=flow.n_keys,
        n_bins=flow.n_bins,
        key_step=flow.key_step_frames,
        key_base=key_base,
        flow_img=1 if flow_img else 0,
        view_flat=1 if view_mats else 0,
        rs_n=rolling.n if rolling and view_mats else 0,
        rs_axis=rolling.axis if rolling else 0,
        rs_rear_flip=1 if rolling and rolling.rear_flip else 0,
        rs_rows=",\n".join("  " + ", ".join(f"{v:.7f}f" for v in row)
                           for row in (rolling.rows if rolling and view_mats else [])),
        view_curved=1 if view_curve > 0.0 else 0,
        view_curve=max(0.0, view_curve),
        view_dir=VIEW_DIR_CL,
        out_limited=1 if limited_out else 0,
        n_view=len(view_mats) if view_mats else 0,
        mat_n=len(view_mats[0]) if view_mats else 10,
        mat_rows=",\n".join("  " + ", ".join(f"{v:.8f}f" for v in m) for m in (view_mats or [])),
        feather_rad=math.radians(2.6),
        feather_water=math.radians(3.0),
        lens_model=1 if front_cal.model else 0,
        cal_n=28 if dis else (21 if front_cal.model else 16),
        front_cal=_format_lens_cal(front_cal, crop_ratio, dis=dis),
        rear_cal=_format_lens_cal(rear_cal, crop_ratio, dis=dis),
        s_flow_rows=",\n".join(s_rows),
        seam_delta_rows=",\n".join(d_rows),
        rad_scale_rows=",\n".join(r_rows),
        water_prob_rows=",\n".join(w_rows),
    )


def _stitch_opencl_flow(
    src: Path,
    out: Path,
    info: MediaInfo,
    calib: DualCalib,
    *,
    w: int,
    h: int,
    out_size: tuple[int, int],
    proj: Projection,
    proj_fov: float | None,
    proj_pitch: float | None,
    swap: bool,
    interp: str,
    enc: str,
    crf: int,
    color_match: bool,
    dive_case: str | bool = "off",
    water_segments: list[tuple[float, float]] | None = None,
    air_fov: float = DEFAULT_DIVE_AIR_FOV,
    water_fov: float = DEFAULT_DIVE_WATER_FOV,
    quiet: bool,
    gop: int | None = None,
) -> Path:
    """GPU OpenCL factory-calibrated optical-flow dual-fisheye stitcher."""
    if _dive_case_on(dive_case):
        calib = calib.for_dive()
    with stage_progress(f"solving optical-flow seam ({src.name})", show=not quiet):
        flow = solve_clip_seam_flow(
            info, calib, swap=swap, color_match=color_match,
            dive_case=dive_case, water_segments=water_segments,
            air_fov=air_fov, water_fov=water_fov,
        )
    if flow.dive_case_active and not quiet:
        segs = ", ".join(f"{a:g}-{b:g}s" for a, b in (water_segments or [])) or "none"
        print(f"  dive-case refraction: air {air_fov:g}° / water {water_fov:g}° "
              f"(water segments: {segs})")

    front_cal = calib.rear if swap else calib.front
    rear_cal = calib.front if swap else calib.rear
    cl_src = _format_flow_cl(flow, w, front_cal, rear_cal, calib.crop_ratio)

    tail, codec = encoder(enc, crf, gop)
    ow, oh = out_size

    with tempfile.TemporaryDirectory() as td:
        cl_path = Path(td) / "stitch_flow.cl"
        cl_path.write_text(cl_src)
        down_path = Path(td) / "mb_down.cl"
        down_path.write_text(_OPENCL_MB_DOWN_SRC)

        if info.kind == "dual2":
            front_s, rear_s = ("1", "0") if swap else ("0", "1")
            if color_match:
                prep = (
                    f"[0:v:{front_s}]format=nv12,hwupload=derive_device=opencl,split=2[s0a][s0b];"
                    f"[0:v:{rear_s}]format=nv12,hwupload=derive_device=opencl,split=2[s1a][s1b]"
                )
            else:
                prep = (
                    f"[0:v:{front_s}]format=nv12,hwupload=derive_device=opencl[s0];"
                    f"[0:v:{rear_s}]format=nv12,hwupload=derive_device=opencl[s1]"
                )
        else:
            w2, h2 = even(info.width // 2), even(info.height)
            fl = f"crop={w2}:{h2}:0:0" if swap else f"crop={w2}:{h2}:{w2}:0"
            rl = f"crop={w2}:{h2}:{w2}:0" if swap else f"crop={w2}:{h2}:0:0"
            if color_match:
                prep = (
                    f"[0:v]split=2[pa][pb];"
                    f"[pa]{fl},format=nv12,hwupload=derive_device=opencl,split=2[s0a][s0b];"
                    f"[pb]{rl},format=nv12,hwupload=derive_device=opencl,split=2[s1a][s1b]"
                )
            else:
                prep = (
                    f"[0:v]split=2[pa][pb];"
                    f"[pa]{fl},format=nv12,hwupload=derive_device=opencl[s0];"
                    f"[pb]{rl},format=nv12,hwupload=derive_device=opencl[s1]"
                )

        if color_match:
            # Exact GPU 5-level Burt-Adelson multi-band Laplacian pyramid on the pole-free Seam-Belt
            ocl_node = (
                f"[s0a][s1a]program_opencl=source={cl_path}:kernel=mb_belt:inputs=2:size=720x240[mb0];"
                f"[mb0]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=360x120,split=2[m1a][m1b];"
                f"[m1a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=180x60,split=2[m2a][m2b];"
                f"[m2a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=90x30,split=2[m3a][m3b];"
                f"[m3a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=46x16[m4];"
                f"[m1b][m2b][m3b][m4]program_opencl=source={cl_path}:kernel=mb_compose:inputs=4:size=720x240[mbc];"
                f"[s0b][s1b][mbc]program_opencl=source={cl_path}:kernel=stitch_flow:inputs=3:size={w}x{h}"
            )
        else:
            ocl_node = f"[s0][s1]program_opencl=source={cl_path}:kernel=stitch_flow_plain:inputs=2:size={w}x{h}"

        if proj.proj == "equirect" and (ow, oh) == (w, h) and enc in ("vaapi", "h264_vaapi"):
            graph = f"{prep};{ocl_node},hwmap=derive_device=vaapi:reverse=1:extra_hw_frames=16[out]"
        elif proj.proj == "equirect" and (ow, oh) == (w, h):
            graph = f"{prep};{ocl_node},hwdownload,format=nv12{tail}[out]"
        else:
            graph = (
                f"{prep};{ocl_node},hwdownload,format=nv12,format=yuv420p[eq];"
                + project_to("[eq]", proj, ow, oh, fov=proj_fov,
                             pitch=proj_pitch, interp=interp, label="[pj]")
                + f";[pj]null{tail}[out]"
            )

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
            "-init_hw_device", "opencl=ocl@va",
            "-filter_hw_device", "ocl",
            "-i", str(src),
            "-filter_complex", graph,
            "-map", "[out]",
            "-map", "0:a:0?", "-c:a", "copy",
        ]
        if src.suffix.lower() == ".insv":
            cmd += ["-metadata", f"comment=look360_insv={src.resolve()}"]
        cmd += codec + ["-movflags", "+faststart", str(out)]
        run_progress(
            cmd,
            stage=f"stitching GPU {ow}x{oh} ({proj.proj})",
            total_s=info.duration,
            show=not quiet,
        )
    return out


@functools.lru_cache(maxsize=64)
def _color_range(path: Path) -> str:
    """``"pc"`` (full) or ``"tv"`` (limited) range of the first video stream."""
    try:
        txt = subprocess.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=pix_fmt,color_range", "-of", "default=nw=1:nk=1", str(path)],
            text=True,
        )
    except Exception:
        return "tv"
    return "pc" if ("yuvj" in txt or "pc" in txt.split()) else "tv"


@functools.lru_cache(maxsize=64)
def _ten_bit(path: Path) -> bool:
    """Whether the first video stream has 10 bits per sample (an X6 records so)."""
    try:
        txt = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=pix_fmt",
                                       "-of", "default=nw=1:nk=1", str(path)], text=True)
    except Exception:
        return False
    return "10" in txt


# Underwater blind-band fill (see ``_OPENCL_DIVE_TEMPLATE``)
DIVE_RIM_RAMP_W = 56.0         # px over which the direct lens image hands over to the fill at the rim
DIVE_FILL_BG_DEPTH = (1.0, 10.0)   # deg inside each edge where the background tone and its slope are read
DIVE_FILL_BG_BAND = (0.025, 0.02)  # tone bandwidth (luma, chroma) of the robust background mode
DIVE_FILL_SLOPE_LIM = (0.8, 0.10)  # largest tone change a slope may carry across the band (x luma, chroma abs)
DIVE_FILL_TEXTURE = (0.05, 0.025)  # fine texture (luma, chroma) up to this strength is carried into the fill
DIVE_FILL_TEX_GATE = (0.035, 0.03) # no texture is copied from where a lens deviates this much from its background
_R2A_BASE = 1088.0             # px: first radius of the inverse radial polynomial table (8 px steps)
_R2A_N = 65


@dataclass(frozen=True)
class DiveSpec:
    """Explicit dive-case refraction settings of one clip (calibrated defaults live in ``calib``)."""
    water_segments: tuple[tuple[float, float], ...] = ()
    air_fov: float = DEFAULT_DIVE_AIR_FOV
    water_fov: float = DEFAULT_DIVE_WATER_FOV
    water_cubic: float = DEFAULT_DIVE_WATER_CUBIC


@functools.lru_cache(maxsize=8)
def _dive_rim_table_cached(resolved_src: str, mtime_ns: int, kind: str, calib: DualCalib, swap: bool,
                           water_segments: tuple[tuple[float, float], ...]) -> tuple[tuple[float, ...], ...]:
    del mtime_ns  # cache key only
    src = Path(resolved_src)
    rim_fps = 2.0
    side = paired_proxy(src) if kind == "dual2" else None
    if side is not None:
        rim_in = ["-i", str(side), "-vf", f"fps={rim_fps:g},scale=1664:832:flags=bilinear,format=gray"]
    elif kind == "dual2":
        rim_in = ["-i", str(src), "-filter_complex",
                  f"[0:v:1]fps={rim_fps:g},scale=832:832:flags=bilinear[a];"
                  f"[0:v:0]fps={rim_fps:g},scale=832:832:flags=bilinear[b];[a][b]hstack=inputs=2,format=gray"]
    else:
        rim_in = ["-i", str(src), "-vf", f"fps={rim_fps:g},scale=1664:832:flags=bilinear,format=gray"]
    # Of every frame only the pixels the measurement looks at are kept (8640 of 1.4 million): all the
    # frames of a 7-minute clip at once were 1.2 GB.
    places = np.maximum(dive_rim_positions(1664, 832, calib, swap=swap), 0)
    kept = []
    try:
        for frame in raw_frames(["ffmpeg", "-v", "error"] + hwaccel_input_args() + rim_in + ["-f", "rawvideo", "-"],
                                1664 * 832):
            kept.append(np.frombuffer(frame, dtype=np.uint8)[places])
    except Exception:
        kept = []
    n_rim = len(kept)
    rims = measure_dive_rims(
        np.array(kept, dtype=np.uint8).reshape(n_rim, len(places)), 1664, 832,
        [i / rim_fps for i in range(n_rim)], calib, swap=swap, water_segments=list(water_segments),
    )
    return (tuple(rims["air"][0]), tuple(rims["air"][1]), tuple(rims["water"][0]), tuple(rims["water"][1]))


def _dive_rim_table(src: Path, info: MediaInfo, calib: DualCalib, *, swap: bool,
                    water_segments: list[tuple[float, float]] | None, quiet: bool) -> list[float]:
    """Usable rim per lens / medium / image azimuth, measured on this clip's own low-res frames:
    ``[air front | air rear | water front | water rear]`` rows of ``DIVE_RIM_BINS`` radii (px)."""
    segs = tuple((float(a), float(b)) for a, b in (water_segments or []))
    with stage_progress(f"measuring lens rims ({src.name})", show=not quiet):
        tabs = _dive_rim_table_cached(str(src.resolve()), src.stat().st_mtime_ns, info.kind, calib, swap, segs)
    if not quiet:
        print("  usable rim (px): " + ", ".join(
            f"{nm} {min(t):.0f}-{max(t):.0f}"
            for nm, t in zip(("air front", "air rear", "water front", "water rear"), tabs)))
    return [v for t in tabs for v in t]


def _lens_r2a(lens, crop_ratio: float) -> list[float]:
    """Inverse radial polynomial near the rim: lens angle (rad) at ``_R2A_BASE + 8 i`` px (2880 grid)."""
    crop_h = lens.ref_h * crop_ratio
    c0, c1, c2, c3 = lens.c
    out: list[float] = []
    for i in range(_R2A_N):
        target = (_R2A_BASE + 8.0 * i) / 2880.0 * crop_h / lens.radius
        lo, hi = 0.0, 1.35
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if mid * (c0 + mid * (c1 + mid * (c2 + mid * c3))) < target:
                lo = mid
            else:
                hi = mid
        out.append(0.5 * (lo + hi) * math.pi * 0.5)
    return out


# Temporal object taps (frame offsets, nearest first): ~0.17 s .. 1.5 s either side at 30 fps
DIVE_FILL_TAPS = (-5, 5, -12, 12, -24, 24, -45, 45)


def _mat_to_quat(m: Mat3) -> tuple[float, float, float, float]:
    """Unit quaternion ``(x, y, z, w)`` of a 3x3 rotation matrix."""
    tr = m[0][0] + m[1][1] + m[2][2]
    if tr > 0.0:
        k = math.sqrt(tr + 1.0) * 2.0
        q = ((m[2][1] - m[1][2]) / k, (m[0][2] - m[2][0]) / k, (m[1][0] - m[0][1]) / k, 0.25 * k)
    elif m[0][0] > m[1][1] and m[0][0] > m[2][2]:
        k = math.sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]) * 2.0
        q = (0.25 * k, (m[0][1] + m[1][0]) / k, (m[0][2] + m[2][0]) / k, (m[2][1] - m[1][2]) / k)
    elif m[1][1] > m[2][2]:
        k = math.sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]) * 2.0
        q = ((m[0][1] + m[1][0]) / k, 0.25 * k, (m[1][2] + m[2][1]) / k, (m[0][2] - m[2][0]) / k)
    else:
        k = math.sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]) * 2.0
        q = ((m[0][2] + m[2][0]) / k, (m[1][2] + m[2][1]) / k, 0.25 * k, (m[1][0] - m[0][1]) / k)
    n = math.sqrt(sum(c * c for c in q)) or 1.0
    return (q[0] / n, q[1] / n, q[2] / n, q[3] / n)


def _mem_available_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def dive_fill_taps(src: Path, info: MediaInfo, *, temporal: bool = False,
                   quiet: bool = False) -> tuple[int, ...]:
    """Temporal taps to use for this clip.  None unless ``temporal`` is asked for (the default
    fill shows nothing that is not in the current frame) or without an IMU track; the widest pairs
    are dropped while the frames they keep alive would not fit comfortably in the available memory."""
    if not temporal or build_flowstate_rotations(src, horizon_lock=False) is None:
        if not quiet:
            print("  blind-band fill: current frame only" + ("" if not temporal else " (no IMU track found)"))
        return ()
    taps = DIVE_FILL_TAPS
    # Every frame between the earliest and the latest tap stays alive in (shared) GPU memory
    lens_px = (info.width if info.kind == "dual2" else info.width // 2) * info.height
    avail = _mem_available_bytes()
    while taps and avail is not None:
        need = (max(taps) - min(taps) + 1) * 2 * lens_px * 1.5
        if need <= 0.6 * avail:
            break
        widest = max(abs(t) for t in taps)
        taps = tuple(t for t in taps if abs(t) < widest)
        if not quiet:
            print(f"  blind-band fill: dropping ±{widest}-frame taps "
                  f"(need {need / 2**30:.1f} GiB, {avail / 2**30:.1f} GiB available)")
    if not quiet:
        print(f"  blind-band fill: current-frame tone + objects from {len(taps)} gyro-registered neighbouring frames")
    return taps


def dive_filter_graph(
    td: Path,
    src: Path,
    info: MediaInfo,
    calib: DualCalib,
    *,
    w: int,
    h: int,
    n_frames: int,
    swap: bool = False,
    dive: DiveSpec = DiveSpec(),
    frame_base: int = 0,
    skip: int = 0,
    taps: tuple[int, ...] = (),
    view_mats: list[tuple[float, ...]] | None = None,
    view_curve: float = 0.0,
    limited_out: bool = False,
    zero_copy: bool = True,
    quiet: bool = False,
) -> tuple[str, list[str]]:
    """Write the dive-case OpenCL programs into ``td`` and return ``(graph, input_options)``.

    ``graph`` turns input 0 (the dual-fisheye clip) into ``n_frames`` stitched OpenCL frames and
    ends in the unlabelled ``stitch_dive`` node, so the caller appends its own download / encoder
    mapping; ``input_options`` are the decoder flags to put before ``-i``.

    Output frame ``k`` is source frame ``frame_base + k``; the input is expected to start decoding
    ``skip`` frames earlier (an exact keyframe seek).  With temporal ``taps`` that lead-in must
    cover the earliest tap unless decoding starts at the first frame of the clip.
    ``view_mats`` (one ``3x3 view->camera rotation + half image-plane width`` row per output frame)
    renders a virtual camera straight from the lenses instead of the equirect sphere, in the
    projection ``view_curve`` (0 rectilinear ... 1 stereographic, see ``VIEW_DIR_CL``).
    ``zero_copy`` keeps the decoded lens frames on the GPU (decoder surface -> OpenCL) instead of
    downloading and re-uploading every one of them (~5x less per-frame overhead).
    """
    calib = calib.for_dive()
    water_segments = [tuple(s) for s in dive.water_segments]
    flow = dive_case_solution(info, water_segments=water_segments)
    front_cal = calib.rear if swap else calib.front
    rear_cal = calib.front if swap else calib.rear
    rim_tab = _dive_rim_table(src, info, calib, swap=swap, water_segments=water_segments, quiet=quiet)
    lut = dive_water_lens_lut(dive.water_fov, dive.water_cubic)
    air_scale = FACTORY_REF_FOV / max(120.0, float(dive.air_fov))
    rng_main = _color_range(src)
    rotations = build_flowstate_rotations(src, horizon_lock=False) if taps else None
    if rotations is None:
        taps = ()
    quats = [_mat_to_quat(m) for m in rotations] if rotations else [(0.0, 0.0, 0.0, 1.0)]
    if taps and skip + min(taps) < 0 and frame_base != skip:
        raise LookError("dive stitch: decode lead-in is shorter than the earliest temporal tap")
    if info.kind != "dual2":
        zero_copy = False            # the two lenses have to be cropped out of one frame first

    def rows(vals, per: int, fmt: str = "{:.6f}f") -> str:
        return ",\n".join(
            "  " + ", ".join(fmt.format(v) for v in vals[i:i + per])
            for i in range(0, len(vals), per)
        )

    # Closer to a lens centre than this, no rim, sensor edge, hand-over ramp or tap ramp is in reach
    edge_px = min((0.5 - 0.005 - abs(c)) * 2880.0
                  for lens in (front_cal, rear_cal)
                  for c in (lens.cx_off / (lens.ref_h * calib.crop_ratio),
                            lens.cy_off / (lens.ref_h * calib.crop_ratio)))
    r_safe = min(min(rim_tab), edge_px) - 12.0 - max(DIVE_RIM_RAMP_W, 16.0, 30.0 + 110.0) - 4.0
    # Largest true off-axis angle any underwater rim reaches -> |cos| below which a ray is blind
    r2a_f, r2a_r = _lens_r2a(front_cal, calib.crop_ratio), _lens_r2a(rear_cal, calib.crop_ratio)
    rim_w = max(rim_tab[2 * DIVE_RIM_BINS:])
    al_rim = max(tab[min(_R2A_N - 1, max(0, int(math.ceil((rim_w - _R2A_BASE) / 8.0))))] for tab in (r2a_f, r2a_r))
    tap_z_min = max(0.0, math.cos(dive_water_true_angle(al_rim, dive.water_fov, dive.water_cubic)) - 0.01)

    cl_src = _OPENCL_DIVE_TEMPLATE
    for key, val in {
        "@OUT_W@": str(w),
        "@PYR_W@": str(DIVE_PYR_SIZES[0][0]),
        "@BG_W@": str(DIVE_PYR_SIZES[2][0]),
        "@N_KEYS@": str(flow.n_keys),
        "@KEY_STEP@": f"{flow.key_step_frames:.6f}",
        "@FRAME_BASE@": str(frame_base),
        "@PYR_BASE@": str(frame_base - skip),
        "@N_FRAMES@": str(len(quats)),
        "@N_LUT@": str(DIVE_LUT_N),
        "@LUT_INV_STEP@": f"{(DIVE_LUT_N - 1) / math.pi:.8f}",
        "@AIR_SCALE@": f"{air_scale:.8f}",
        "@WATER_S@": f"{FACTORY_REF_FOV / max(120.0, float(dive.water_fov)):.8f}",
        "@WATER_C@": f"{float(dive.water_cubic):.8f}",
        "@FEATHER_AIR@": f"{math.radians(2.6):.6f}",
        "@FEATHER_WATER@": f"{math.radians(2.0):.6f}",
        "@FRONT_CAL@": _format_lens_cal(front_cal, calib.crop_ratio),
        "@REAR_CAL@": _format_lens_cal(rear_cal, calib.crop_ratio),
        "@WATER_PROBS@": rows(flow.water_probs, 12),
        "@ALPHA_W@": rows(lut, 10, "{:.7f}f"),
        "@QROT@": rows([c for q in quats for c in q], 8, "{:.7f}f"),
        "@R2A_N@": str(_R2A_N),
        "@R2A_BASE@": f"{_R2A_BASE:.1f}",
        "@R2A@": rows(r2a_f + r2a_r, 13, "{:.7f}f"),
        "@TAP_Z_MIN@": f"{tap_z_min:.5f}",
        "@RIM_BINS@": str(DIVE_RIM_BINS),
        "@RIM_TAB@": rows(rim_tab, 12, "{:.1f}f"),
        "@RIM_RAMP_W@": f"{DIVE_RIM_RAMP_W:.1f}",
        "@R_SAFE@": f"{r_safe:.1f}",
        "@RIM_W_FLAT@": "1" if all(len(set(rim_tab[k * DIVE_RIM_BINS:(k + 1) * DIVE_RIM_BINS])) == 1
                                   for k in (2, 3)) else "0",
        "@BG_D1@": f"{math.radians(DIVE_FILL_BG_DEPTH[0]):.5f}",
        "@BG_D2@": f"{math.radians(DIVE_FILL_BG_DEPTH[1]):.5f}",
        "@BG_H_Y@": f"{DIVE_FILL_BG_BAND[0]:.4f}",
        "@BG_H_UV@": f"{DIVE_FILL_BG_BAND[1]:.4f}",
        "@SLOPE_REL@": f"{DIVE_FILL_SLOPE_LIM[0]:.4f}",
        "@SLOPE_UV@": f"{DIVE_FILL_SLOPE_LIM[1]:.4f}",
        "@TEX_LIM_Y@": f"{DIVE_FILL_TEXTURE[0]:.5f}",
        "@TEX_LIM_UV@": f"{DIVE_FILL_TEXTURE[1]:.5f}",
        "@TEX_GATE_Y@": f"{DIVE_FILL_TEX_GATE[0]:.5f}",
        "@TEX_GATE_UV@": f"{DIVE_FILL_TEX_GATE[1]:.5f}",
        "@VIEW_FLAT@": "1" if view_mats else "0",
        "@VIEW_CURVED@": "1" if view_curve > 0.0 else "0",
        "@VIEW_CURVE@": f"{max(0.0, view_curve):.6f}",
        "@VIEW_DIR@": VIEW_DIR_CL,
        # The kernels work on full-range lens data; a flat delivery is squeezed to limited range at the end
        "@OUT_LIMITED@": "1" if (limited_out and rng_main == "pc") else "0",
        "@N_VIEW@": str(len(view_mats) if view_mats else 0),
        "@MAT_N@": str(len(view_mats[0]) if view_mats else 10),
        "@MATS@": ",\n".join("  " + ", ".join(f"{v:.8f}f" for v in m) for m in (view_mats or [])),
        "@TAP_ARGS@": "".join(
            f",\n                          __read_only image2d_t tap{i}f"
            f",\n                          __read_only image2d_t tap{i}r"
            f",\n                          __read_only image2d_t tap{i}bg" for i in range(len(taps))),
        "@TAP_CALLS@": "\n".join(
            f"        fill_tap(&obj, &rem, tap{i}f, tap{i}r, tap{i}bg, f0, {off}, d, wp, is_uv);"
            for i, off in enumerate(taps)),
    }.items():
        cl_src = cl_src.replace(key, val)

    cl_path = td / "stitch_dive.cl"
    cl_path.write_text(cl_src)
    pyr_path = td / "dive_pyr_dn.cl"
    pyr_path.write_text(_OPENCL_DIVE_PYR_DOWN_SRC)
    # In-air multi-band seam belt (legacy kernels, evaluated with the in-air lens scale)
    belt_flow = SeamFlowSolution(
        n_keys=flow.n_keys, n_bins=1, key_step_frames=flow.key_step_frames,
        shifts_rad=[0.0] * flow.n_keys, seam_delta_rad=[0.0] * flow.n_keys, color_gains=[],
        rad_scales=[air_scale] * flow.n_keys, water_probs=[0.0] * flow.n_keys,
    )
    belt_path = td / "belt.cl"
    belt_path.write_text(_format_flow_cl(belt_flow, w, front_cal, rear_cal, calib.crop_ratio))
    down_path = td / "mb_down.cl"
    down_path.write_text(_OPENCL_MB_DOWN_SRC)

    fps = Fraction(info.fps or 30.0).limit_denominator(1001)
    norm_ts = f"settb=expr={fps.denominator}/{fps.numerator},setpts=N"

    def window(off: int = 0) -> str:
        """Exactly the ``n_frames`` frames ``off`` frames away from the output frames, re-timed
        0, 1, 2, ... (framesync needs identical PTS on every input).  Frames past either end of
        the clip repeat the first / last one, matching the kernel's clamped frame index."""
        first = skip + off
        parts = []
        if off > 0:
            parts.append(f"tpad=stop={off}:stop_mode=clone")
        if first < 0:
            parts.append(f"tpad=start={-first}:start_mode=clone")
            first = 0
        parts.append(f"trim=start_frame={first}:end_frame={first + n_frames}")
        parts.append(norm_ts)
        return ",".join(parts)

    if zero_copy:
        # Map the decoder's surface into OpenCL and copy it once on the GPU into an OpenCL-owned
        # image: the temporal taps keep ~90 frames per lens alive, far more than a VAAPI decoder
        # pool may hold (iHD caps a decode context at ~127 surfaces).
        up = f"hwmap=derive_device=opencl,program_opencl=source={pyr_path}:kernel=dive_copy:inputs=1"
    else:
        # Every software conversion pins the colour range: a bare ``format=nv12`` on full-range
        # (yuvj420p) frames silently squeezes them to limited range.
        up = f"scale=in_range={rng_main}:out_range={rng_main},format=nv12,hwupload=derive_device=opencl"
    n_taps = len(taps)
    lens_out = lambda p: f"[{p}m][{p}p]" + "".join(f"[{p}t{i}]" for i in range(n_taps))   # noqa: E731
    lines: list[str] = []
    if info.kind == "dual2":
        front_s, rear_s = ("1", "0") if swap else ("0", "1")
        lines.append(f"[0:v:{front_s}]{up},split={2 + n_taps}{lens_out('f')}")
        lines.append(f"[0:v:{rear_s}]{up},split={2 + n_taps}{lens_out('r')}")
    else:
        w2, h2 = even(info.width // 2), even(info.height)
        fl = f"crop={w2}:{h2}:0:0" if swap else f"crop={w2}:{h2}:{w2}:0"
        rl = f"crop={w2}:{h2}:{w2}:0" if swap else f"crop={w2}:{h2}:0:0"
        lines.append("[0:v]split=2[pa][pb]")
        lines.append(f"[pa]{fl},{up},split={2 + n_taps}{lens_out('f')}")
        lines.append(f"[pb]{rl},{up},split={2 + n_taps}{lens_out('r')}")
    lines.append(f"[fm]{window()},split=2[s0][s0b]")
    lines.append(f"[rm]{window()},split=2[s1][s1b]")
    lines.append(
        f"[s0b][s1b]program_opencl=source={belt_path}:kernel=mb_belt:inputs=2:size=720x240[mb0];"
        f"[mb0]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=360x120,split=2[m1a][m1b];"
        f"[m1a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=180x60,split=2[m2a][m2b];"
        f"[m2a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=90x30,split=2[m3a][m3b];"
        f"[m3a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=46x16[m4];"
        f"[m1b][m2b][m3b][m4]program_opencl=source={belt_path}:kernel=mb_compose:inputs=4:size=720x240[mbc]"
    )
    # Blind-band fill atlases ([rear | front]), computed once per decoded frame and then windowed
    # like the lens frames: each lens low-passed 8x, and its robust (object-free) background
    (w3, h3), (w4, h4), (wb, hb) = DIVE_PYR_SIZES
    lines.append(f"[fp][rp]program_opencl=source={cl_path}:kernel=dive_pyr0:inputs=2:size={w3}x{h3},"
                 f"split=2[py3u][py3a]")
    lines.append(f"[py3u]{window()}[py3]")
    lines.append(f"[py3a]program_opencl=source={pyr_path}:kernel=dive_pyr_dn:inputs=1:size={w4}x{h4},"
                 f"program_opencl=source={cl_path}:kernel=dive_pyr_bg:inputs=1:size={wb}x{hb},"
                 f"split={1 + n_taps}[bgm]" + "".join(f"[bgt{i}]" for i in range(n_taps)))
    lines.append(f"[bgm]{window()}[pybg]")
    tap_labels = ""
    for i, off in enumerate(taps):
        lines.append(f"[ft{i}]{window(off)}[tf{i}]")
        lines.append(f"[rt{i}]{window(off)}[tr{i}]")
        lines.append(f"[bgt{i}]{window(off)}[tb{i}]")
        tap_labels += f"[tf{i}][tr{i}][tb{i}]"
    lines.append(f"[s0][s1][mbc][py3][pybg]{tap_labels}program_opencl=source={cl_path}:kernel=stitch_dive"
                 f":inputs={5 + 3 * n_taps}:size={w}x{h}")

    in_opts = ["-hwaccel", "vaapi", "-hwaccel_device", "va"]
    if zero_copy:
        in_opts += ["-hwaccel_output_format", "vaapi", "-extra_hw_frames", "16"]
    return ";".join(lines), in_opts


def run_gpu_ffmpeg(build, *, stage: str, n_frames: int, fps: float, show: bool, software: bool = False) -> None:
    """Run ``build(zero_copy) -> ffmpeg command``: zero-copy first, software frame upload if the
    driver cannot map its decoder surfaces into OpenCL, software decoding if the decoder itself fails.

    The GPU decoder turns frames down now and then ("HW busy", two 3840x3840 streams while another
    program decodes).  ffmpeg drops those frames, delivers later ones in their place and ends without an error: a
    picture of another moment, or no file.  So on the GPU one frame that does not decode fails the run; the
    flags do not catch every case, its error output does.  ``software`` decodes in software from the start."""
    def go(cmd: list, fail_on: tuple[str, ...] = ()) -> None:
        run_progress(cmd, stage=stage, total_frames=n_frames, total_s=n_frames / fps, show=show, fail_on=fail_on)

    def strict(cmd: list) -> list:
        return [cmd[0], "-xerror", "-max_error_rate", "0", *cmd[1:]]

    if software:
        go(software_decode(build(False)))
        return
    try:
        go(strict(build(True)), DECODE_ERRORS)
        return
    except LookError:
        if show:
            print("  zero-copy GPU decode failed on this driver; retrying with software frame upload")
    try:
        go(strict(build(False)), DECODE_ERRORS)
        return
    except LookError:
        if show:
            print("  the GPU decoder failed; decoding in software (slower, same picture)")
    go(software_decode(build(False)))


FLOW_IMG_RANGE = 0.5              # rad covered by the 16-bit codes of a seam data image (kernel: FLOW_IMG_RANGE)


def seam_row_image(shifts: list[float], seams: list[float]) -> tuple[bytes, int, int]:
    """One frame's seam parameters (per azimuth bin: parallax shift and seam offset, rad) as the raw
    NV12 data image the ``FLOW_IMG`` kernels read; returns ``(bytes, width, height)``."""
    n = len(shifts)

    def code(v: float) -> tuple[int, int]:
        c = max(0, min(65535, round((v / FLOW_IMG_RANGE + 1.0) * 0.5 * 65535.0)))
        return c >> 8, c & 255

    cs, cd = [code(v) for v in shifts], [code(v) for v in seams]
    luma = bytearray(2 * n * 4)
    chroma = bytearray(2 * n * 2)
    for row, codes in enumerate((cs, cd)):
        for b, (hi, lo) in enumerate(codes):
            luma[row * 2 * n + b] = hi
            luma[row * 2 * n + n + b] = lo
            chroma[row * 2 * n + 2 * b] = hi
            chroma[row * 2 * n + 2 * b + 1] = lo
    return bytes(luma) + bytes(chroma), 2 * n, 4


# The last seam solutions: a render that falls back to another way of decoding (run_gpu_ffmpeg) builds its graph
# again, and solving takes minutes on two 3840x3840 streams.
_SEAMS: dict = {}


def _seam_level_below(flow: SeamFlowSolution) -> SeamFlowSolution:
    """The seam in the middle of the overlap (90 degrees) straight below the camera.  The solver puts it a degree
    or two towards the front lens there, out of the way of the stick, and what it then cuts is a line over the
    ground; in the middle the cross-fade has its full width and less of the stick's handle is seen."""
    nb = flow.n_bins
    out = list(flow.seam_delta_rad)
    for b in range(nb):
        m = min(1.0, max(0.0, (math.sin((b + 0.5) * 2.0 * math.pi / nb) + 0.84) / 0.12))     # 0 below, 1 elsewhere
        if m < 1.0:
            for k in range(flow.n_keys):
                out[k * nb + b] *= m
    return replace(flow, seam_delta_rad=out)


TEX_REACH = 16.0                 # degrees either side of the seam over which the texture correction fades out

# One lens records finer texture than the other: beside each other they show as an edge along the seam also
# where brightness and colour agree.  ``lg``: logarithm of the gain on what a small ring of samples takes out.
_TEXTURE_CL = """
__constant float TEX_LN[72] = {@TABLE@};
inline float tex_ln(float az) {
    float u = az * 11.4591559f - 0.5f;
    float f = floor(u);
    int i = (((int)f) % 72 + 72) % 72;
    return mix(TEX_LN[i], TEX_LN[(i + 1) % 72], u - f);
}
inline float4 tex_px(__read_only image2d_t im, float2 uv, float lg) {
    float4 c = sample_cubic(im, uv);
    if (lg == 0.0f) return c;
    const sampler_t sm = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float2 q = (float2)(1.0f / get_image_width(im), 1.0f / get_image_height(im));
    float m = 0.0f;
    for (int i = 0; i < 8; i++) {
        float a = 0.78539816f * (float)i;
        float2 e = (float2)(cos(a), sin(a));
        m += read_imagef(im, sm, uv + q * e * 2.5f).x + read_imagef(im, sm, uv + q * e * 6.0f).x;
    }
    float d = c.x - m / 16.0f;
    c.x = clamp(c.x + (exp(lg) - 1.0f) * d / (1.0f + d * d * 400.0f), 0.0f, 1.0f);   // edges are left alone
    return c;
}
"""


def _even_texture(text: str, table: list[float]) -> str:
    """The stitch kernel with both lenses' texture at one strength near the seam."""
    at = text.index("inline float4 stitch_base(")
    head, body = text[:at], text[at:]
    for old, new, n in (
            ("    float w_rear = mask_m0(ang - ang_seam, feather);\n",
             "    float w_rear = mask_m0(ang - ang_seam, feather);\n"
             f"    float txw = clamp(1.0f - fabs(ang - ang_seam) / {math.radians(TEX_REACH):.5f}f, 0.0f, 1.0f);\n"
             "    float txg = is_uv ? 0.0f : 0.5f * tex_ln(az) * txw * txw * (3.0f - 2.0f * txw);\n", 1),
            # where the lenses are mixed, grain that differs between them averages out: made up for
            ("    float2 uv0 = clamp(p0.xy, 0.002f, 0.998f);\n    float2 uv1",
             "    float txm = is_uv ? 0.0f : -0.5f * log(1.0f - alpha * (1.0f - alpha));\n"
             "    float2 uv0 = clamp(p0.xy, 0.002f, 0.998f);\n    float2 uv1", 1),
            ("float4 c0 = is_uv ? read_imagef(src0, smp_lin, uv0) : sample_cubic(src0, uv0);",
             "float4 c0 = is_uv ? read_imagef(src0, smp_lin, uv0) : tex_px(src0, uv0, txm - txg);", 1),
            ("float4 c1 = is_uv ? read_imagef(src1, smp_lin, uv1) : sample_cubic(src1, uv1);",
             "float4 c1 = is_uv ? read_imagef(src1, smp_lin, uv1) : tex_px(src1, uv1, txm + txg);", 1),
            (": sample_cubic(src0, uv0);", ": tex_px(src0, uv0, -txg);", 1),
            (": sample_cubic(src1, uv1);", ": tex_px(src1, uv1, txg);", 1)):
        assert body.count(old) == n, old
        body = body.replace(old, new)
    return head + _TEXTURE_CL.replace("@TABLE@", ", ".join(f"{v:.5f}f" for v in table)) + body


def flow_filter_graph(
    td: Path,
    src: Path,
    info: MediaInfo,
    calib: DualCalib,
    *,
    w: int,
    h: int,
    n_frames: int,
    pts: tuple[float, ...],
    swap: bool = False,
    frame_base: int = 0,
    skip: int = 0,
    view_mats: list[tuple[float, ...]] | None = None,
    view_curve: float = 0.0,
    fog: list[list[float] | None] | None = None,
    seam_steady: float = 0.0,
    rolling: RollingShutter | None = None,
    limited_out: bool = False,
    zero_copy: bool = True,
    quiet: bool = False,
    seam_row: tuple[list[float], list[float]] | None = None,
    extra_inputs: list[str] | None = None,
    seam_rows: list[tuple[list[float], list[float]]] | None = None,
    lens_fix: "LensFix | None" = None,
    steady_blend: bool = False,
    even_texture: list[float] | None = None,
    dis_path: Path | None = None,
) -> tuple[str, list[str]]:
    """Bare-lens counterpart of :func:`dive_filter_graph`: the factory-calibrated seam-flow stitch
    (1D epipolar parallax, optimal seam, multi-band seam belt) for exactly ``n_frames`` frames
    starting at source frame ``frame_base``, as an equirect sphere or -- with ``view_mats`` -- a
    virtual camera (projection ``view_curve``) straight from the lenses.  The seam flow is solved for those frames
    only, so a shot out of a long clip never touches the rest of it.  ``fog`` holds one lens-fog
    table per video stream (:func:`look360.fog.estimate_fog_tables`); a fogged lens is cleaned
    before anything else sees it.  ``seam_steady`` (seconds, ``math.inf`` = frozen) holds the seam
    geometry steady instead of letting it follow the scene key by key
    (:func:`look360.calib.steady_seam_flow`).  Returns ``(graph, input_options)`` like :func:`dive_filter_graph`.

    ``seam_row = (shifts, seam_offsets)`` gives the seam parameters of the (single) frame instead
    of solving them here: they are fed to the kernels as a data image, which is a second ffmpeg
    input -- its arguments are appended to ``extra_inputs`` and belong after the camera file's
    ``-i``.  The kernel text then is the same for every frame, so the driver's kernel cache makes
    every frame after the first start at once.  ``seam_rows`` does the same for ``n_frames`` frames
    that need not follow each other (the key frames of a stretch, see :func:`look360.shots.sphere_strip`):
    one row per frame, in the order the frames arrive.

    ``lens_fix`` (:class:`look360.lensfix.LensFix`) asks for the corrections of the lens images -- colour
    matching, flicker, fringes --, for the dense parallax and for 10 bits per sample.

    ``steady_blend`` (plan ``"seam_blend": "steady"``) averages the wide layers of the seam blend over
    ``BLEND_REACH`` frames on either side, leaves out of them what only one lens sees, and carries the
    blend in 10 bits (AGENTS.md, item 28).  ``even_texture`` (72 numbers round the ring, logarithm of front
    / rear: :func:`look360.lensfix.measure_texture`) brings the fine texture of both lenses to one strength
    near the seam (only with ``steady_blend``). With ``dis_path``, the auxiliary NV12 input supplies
    both lens warps and the final alpha. Skip the legacy multiband belt and use the direct kernel.
    """
    if info.kind != "dual2":
        zero_copy = False            # the two lenses have to be cropped out of one frame first
    fps_f = info.fps or 30.0
    f_k0 = max(0, frame_base - 6)                       # first seam keyframe: a few frames of lead
    fps = Fraction(fps_f).limit_denominator(1001)
    fl_lines: list[str] = []
    rows_in = list(seam_rows) if seam_rows else ([seam_row] if seam_row is not None else None)
    dis = dis_path is not None
    look = None
    if dis:
        from .disflow import MAP_W, MAP_H
        if extra_inputs is None or rows_in is not None or swap or info.kind not in ("dual2", "dfisheye"):
            raise LookError("DIS maps need both lenses in camera order and a dedicated data input")
        extra_inputs += ["-f", "rawvideo", "-pixel_format", "nv12", "-video_size", f"{MAP_W}x{MAP_H}",
                         "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", str(dis_path)]
        fl_lines.append(f"[1:v]settb=expr={fps.denominator}/{fps.numerator},setpts=N,hwupload[dis]")
    if dis and not (lens_fix and lens_fix.match):
        f_k0 = frame_base
        flow = SeamFlowSolution(n_keys=1, n_bins=1, key_step_frames=1.0, shifts_rad=[0.0],
                                seam_delta_rad=[0.0], color_gains=[], rad_scales=[1.0], water_probs=[0.0])
    elif rows_in is not None:
        # the frame's seam parameters as data: nothing frame-specific in the kernel text
        n_bins = len(rows_in[0][0])
        flow = SeamFlowSolution(n_keys=1, n_bins=n_bins, key_step_frames=1.0, shifts_rad=[0.0] * n_bins,
                                seam_delta_rad=[0.0] * n_bins, color_gains=[], rad_scales=[1.0], water_probs=[0.0])
        blobs = [seam_row_image(r[0], r[1]) for r in rows_in]
        dw, dh = blobs[0][1], blobs[0][2]
        row_path = td / f"seam_row_{os.getpid()}_{threading.get_ident()}.nv12"       # data, not kernel text
        row_path.write_bytes(b"".join(b[0] for b in blobs))
        if extra_inputs is None:
            raise LookError("seam_row needs extra_inputs for the data image's ffmpeg input")
        extra_inputs += ["-f", "rawvideo", "-pixel_format", "nv12", "-video_size", f"{dw}x{dh}",
                         "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", str(row_path)]
        fl_lines.append(f"[1:v]settb=expr={fps.denominator}/{fps.numerator},setpts=N,hwupload,split=3[fl0][fl1][fl2]")
        f_k0 = frame_base
    else:
        matched = lens_fix is not None and (lens_fix.match or lens_fix.parallax)
        joined = lens_fix is not None and lens_fix.parallax
        st = src.stat()
        solved = (str(src.resolve()), st.st_size, st.st_mtime_ns, repr(calib), swap, f_k0, frame_base, n_frames, fps_f,
                  pts[f_k0], matched, joined)
        flow, look, far = _SEAMS.get(solved, (None, None, None))
        if flow is None:
            with stage_progress(f"solving optical-flow seam ({src.name})", show=not quiet):
                flow = solve_clip_seam_flow(
                    info, calib, swap=swap, color_match=True,
                    window=(max(0.0, pts[f_k0] - 0.0005), (frame_base - f_k0 + n_frames + 12) / fps_f),
                )
            wet = bool(flow.water_probs) and max(flow.water_probs) > 0.0
            if wet and lens_fix is not None and lens_fix.match:
                raise LookError("\"color_match\" is for bare lenses in air")
            if matched and not wet:                      # "parallax" is on by default: left out in water
                with stage_progress(f"matching the lenses along the seam ({src.name})", show=not quiet, unit=" frames") as tell:
                    far = far_shift(src, calib, info.duration, swap=swap)
                    look = look_along(flow, src, calib, t0=max(0.0, pts[f_k0] - 0.0005), fps=fps_f, swap=swap, progress=tell,
                                      join=joined, far=far)
            while len(_SEAMS) >= 2:
                _SEAMS.pop(next(iter(_SEAMS)), None)
            _SEAMS[solved] = (flow, look, far)
        if joined and look is not None:
            flow = join_flow(flow, look.delta, look.bend, far)
        if seam_steady > 0.0:
            with stage_progress(f"holding the seam steady ({src.name})", show=False):
                flow = steady_seam_flow(flow, fps_f, seam_steady)
    front_cal = calib.rear if swap else calib.front
    rear_cal = calib.front if swap else calib.rear
    rng_main = _color_range(src)
    deep = lens_fix is not None and lens_fix.bits == 10
    steady_blend = steady_blend and rows_in is None and not dis
    if steady_blend:
        flow = _seam_level_below(flow)
    head = P010_CL if deep or steady_blend else ""
    has_fog = fog is not None and any(t is not None for t in fog)
    # The fog removal and the lens corrections work on full-range lens images: others are widened first
    widen = (rng_main != "pc" and limited_out and info.kind == "dual2"
             and (has_fog or (lens_fix is not None and (lens_fix.tone or lens_fix.defringe > 0.0))))
    full = rng_main == "pc" or widen
    # 10-bit lens images stay so for a 10-bit clip; the fog kernels and an 8-bit encoder want 8
    src10 = _ten_bit(src)
    lens10 = src10 and deep and not has_fog
    cl_path = td / "stitch_flow.cl"
    text = _format_flow_cl(
        flow, w, front_cal, rear_cal, calib.crop_ratio,
        key_base=float(frame_base - f_k0), view_mats=view_mats, view_curve=view_curve,
        limited_out=limited_out and full, rolling=rolling, flow_img=rows_in is not None or dis, dis=dis)
    if deep:
        text = _p010_first(text, "stitch_flow_plain" if dis else "stitch_flow")
    if steady_blend:                     # every layer is read at the seam, not at the pixel's own angle
        at = "float vc = clamp(v, 0.04f, 0.96f);"
        assert text.count(at) == 1
        text = text.replace(at, "float vc = clamp((sp.y - BELT_ANG_MIN) / BELT_ANG_SPAN, 0.04f, 0.96f);") + _OPENCL_MB_RING_SRC
        # in 8 bits "no difference" (127.5) is stored as 128: a step of one level at the seam, in all three planes
        text = _p010_first(text, "mb_belt")
        # straight below: no correction and a cut-off one degree wide in the other blend, a line over the ground
        for old, new in (("float nad_ok = clamp((sa + 0.90f) / 0.08f, 0.0f, 1.0f);", "float nad_ok = 1.0f;"),
                         ("if (sin_az < -0.84f && p0.z > nadir_lo)", "if (0)")):
            assert text.count(old) == 1, old
            text = text.replace(old, new)
        if even_texture is not None:
            text = _even_texture(text, even_texture)
    cl_path.write_text(head + text)
    down_path = td / "mb_down.cl"
    down_path.write_text(head + _OPENCL_MB_DOWN_SRC)
    util_path = td / "gpu_util.cl"
    util_path.write_text(_OPENCL_DIVE_PYR_DOWN_SRC)

    window = (f"trim=start_frame={skip}:end_frame={skip + n_frames},"
              f"settb=expr={fps.denominator}/{fps.numerator},setpts=N")
    if zero_copy:
        up = f"hwmap=derive_device=opencl,program_opencl=source={util_path}:kernel=dive_copy:inputs=1"
        if src10 and not lens10:
            up = "scale_vaapi=format=nv12," + up
    else:
        up = (f"scale=in_range={rng_main}:out_range={rng_main},format={'p010le' if lens10 else 'nv12'},"
              "hwupload=derive_device=opencl")
    if widen:
        full_path = td / "lens_full.cl"
        full_path.write_text(P010_CL + LENS_FULL_CL)
        up += f",program_opencl=source={full_path}:kernel=lens_full:inputs=1"
    lines: list[str] = list(fl_lines)
    fl = ("[fl0]", "[fl1]", "[fl2]") if fl_lines else ("", "", "")
    extra = 1 if fl_lines else 0
    rate = f"{fps.numerator}/{fps.denominator}"
    maps = None
    if lens_fix is not None and lens_fix.tone and rows_in is None:
        maps = tone_maps(lens_fix, look, calib, n_frames=n_frames, key_base=float(frame_base - f_k0),
                         key_step=flow.key_step_frames, swap=swap)
    if deep:
        lines.append(p010_source("p10s", n_frames, rate))
    if info.kind == "dual2":
        front_s, rear_s = ("1", "0") if swap else ("0", "1")
        for lens, stream in enumerate((front_s, rear_s)):
            output = f"null[s{lens}b]" if dis else f"split=2[s{lens}a][s{lens}b]"
            table = fog[int(stream)] if fog and int(stream) < len(fog) and full else None
            if maps is not None or (lens_fix is not None and lens_fix.defringe > 0.0):
                lines.append(f"[0:v:{stream}]{window},{up}[lxin{lens}]")
                lines += lens_lines(td, lens_fix, lens, f"lxin{lens}", f"lxout{lens}", lens_w=info.width,
                                    lens_h=info.height, maps=maps[lens] if maps else None, rate=rate, ten=lens10)
                if table is not None:
                    lines += fog_graph(td, str(lens), table, info.width, info.height, f"lxout{lens}", f"fgout{lens}")
                lines.append(f"[{'fgout' if table is not None else 'lxout'}{lens}]{output}")
            elif table is None:
                lines.append(f"[0:v:{stream}]{window},{up},{output}")
            else:
                lines.append(f"[0:v:{stream}]{window},{up}[fgin{lens}]")
                lines += fog_graph(td, str(lens), table, info.width, info.height, f"fgin{lens}", f"fgout{lens}")
                lines.append(f"[fgout{lens}]{output}")
    else:
        w2, h2 = even(info.width // 2), even(info.height)
        fl = f"crop={w2}:{h2}:0:0" if swap else f"crop={w2}:{h2}:{w2}:0"
        rl = f"crop={w2}:{h2}:{w2}:0" if swap else f"crop={w2}:{h2}:0:0"
        lines.append(f"[0:v]{window},split=2[pa][pb]")
        for lens, (half, crop) in enumerate((("pa", fl), ("pb", rl))):
            lines.append(f"[{half}]{crop},{up}," + (f"null[s{lens}b]" if dis else f"split=2[s{lens}a][s{lens}b]"))
    if dis:
        lines.append(f"{'[p10s]' if deep else ''}[s0b][s1b][dis]program_opencl=source={cl_path}"
                     f":kernel=stitch_flow_plain:inputs={3 + int(deep)}:size={w}x{h}")
    elif steady_blend:
        # the layers are tiny (360x120 and less): they cross to the CPU, where the wide ones are averaged over time
        def mean(reach: int) -> str:
            return (f",tpad=stop={reach}:stop_mode=clone,tmix=frames={2 * reach + 1},"
                    f"trim=start_frame={reach}:end_frame={reach + n_frames},"
                    f"settb=expr={fps.denominator}/{fps.numerator},setpts=N")
        lines.append(p010_source("p10b", n_frames, rate))
        lines.append(f"[p10b][s0a][s1a]program_opencl=source={cl_path}:kernel=mb_belt:inputs=3:size=720x240[mb0];"
                     f"[mb0]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=360x120,split=4[m1][m2][m3][m4]")
        same = "scale=in_range=pc:out_range=pc"          # left alone, the luma is squeezed to limited range: a step at the seam
        for n, size in ((1, None), (2, "180x16"), (3, "90x16"), (4, "46x16")):
            ring = f"program_opencl=source={cl_path}:kernel=mb_ring:inputs=1:size={size}," if size else ""
            lines.append(f"[m{n}]{ring}hwdownload,format=p010le,{same},format=yuv420p16le"
                         f"{mean(BLEND_REACH if size else BLEND_REACH_FINE)},{same},format=p010le,hwupload[c{n}]")
        lines.append(f"[c1][c2][c3][c4]program_opencl=source={cl_path}:kernel=mb_compose:inputs=4:size=720x240[mbc]")
    else:
        # Exact GPU 5-level Burt-Adelson multi-band Laplacian pyramid on the pole-free seam belt
        lines.append(
            f"[s0a][s1a]{fl[0]}program_opencl=source={cl_path}:kernel=mb_belt:inputs={2 + extra}:size=720x240[mb0];"
            f"[mb0]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=360x120,split=2[m1a][m1b];"
            f"[m1a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=180x60,split=2[m2a][m2b];"
            f"[m2a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=90x30,split=2[m3a][m3b];"
            f"[m3a]program_opencl=source={down_path}:kernel=mb_down:inputs=1:size=46x16[m4];"
            f"[m1b][m2b][m3b][m4]{fl[1]}program_opencl=source={cl_path}:kernel=mb_compose:inputs={4 + extra}:size=720x240[mbc]"
        )
    if not dis:
        lines.append(f"{'[p10s]' if deep else ''}[s0b][s1b][mbc]{fl[2]}program_opencl=source={cl_path}:kernel=stitch_flow"
                     f":inputs={3 + extra + (1 if deep else 0)}:size={w}x{h}")
    in_opts = ["-hwaccel", "vaapi", "-hwaccel_device", "va"]
    if zero_copy:
        in_opts += ["-hwaccel_output_format", "vaapi", "-extra_hw_frames", "16"]
    return ";".join(lines), in_opts


def _p010_first(text: str, kernel: str) -> str:
    """The kernel with one more picture in front of its inputs: ``program_opencl`` writes the format of its
    first input, so a P010 one there (:func:`p010_source`) makes the result 10 bit."""
    a, b = text.split(f"__kernel void {kernel}(", 1)
    return a + f"__kernel void {kernel}(" + b.replace("__read_only image2d_t", "__read_only image2d_t p10h, __read_only image2d_t", 1)


def p010_source(label: str, n_frames: int, rate: str) -> str:
    """A tiny black P010 stream of exactly ``n_frames`` frames (one that is shorter ends the output early)."""
    num, den = rate.split("/")
    return (f"color=c=black:s=16x16:r={rate},trim=end_frame={n_frames},settb=expr={den}/{num},setpts=N,"
            f"format=p010le,hwupload[{label}]")


def _stitch_opencl_dive(
    src: Path,
    out: Path,
    info: MediaInfo,
    calib: DualCalib,
    *,
    w: int,
    h: int,
    out_size: tuple[int, int],
    proj: Projection,
    proj_fov: float | None,
    proj_pitch: float | None,
    swap: bool,
    interp: str,
    enc: str,
    crf: int,
    dive: DiveSpec = DiveSpec(),
    temporal_fill: bool = False,
    quiet: bool,
    _window: tuple[float, float] | None = None,
    gop: int | None = None,
) -> Path:
    """GPU dive-case stitcher: calibrated dome refraction + blind-band fill.

    Underwater the two dome lenses do not overlap (each ends ~82 deg off-axis), so instead of
    blending an overlap this stitcher (1) maps every ray through the calibrated air/water dome
    refraction model, (2) uses each lens right out to its usable rim, and (3) fills the remaining
    blind band from the current frame alone: each lens' object-free background value and slope,
    bridged edge to edge by a cubic Hermite span, plus the lens' own grain.  Nothing is shown
    there that the camera did not see at that instant, so an object crossing the band fades into
    the water.  ``temporal_fill`` additionally borrows the *objects* inside the band from
    gyro-registered neighbouring frames (a ray that is blind now was seen a moment earlier or later
    as the camera turns): real footage, but up to 1.5 s out of time.
    In air the lenses are joined with a seam-closing scale and the multi-band seam-belt correction.
    """
    if not quiet:
        segs = ", ".join(f"{a:g}-{b:g}s" for a, b in dive.water_segments) or "none"
        print(f"  dive-case refraction: air {dive.air_fov:g}° / water {dive.water_fov:g}° "
              f"(cubic {dive.water_cubic:g}; water segments: {segs})")
    taps = dive_fill_taps(src, info, temporal=temporal_fill, quiet=quiet)
    with stage_progress(f"indexing frames ({src.name})", show=not quiet):
        pts, kf_pts = video_frame_index(src)
    if len(pts) < 2:
        raise LookError(f"{src.name}: cannot read video frame timestamps")

    # Development aid: stitch only [start, start + dur) seconds
    f_start, n_frames = 0, len(pts)
    if _window:
        f_start = nearest_frame(pts, _window[0])
        n_frames = max(1, min(len(pts) - f_start, int(round(_window[1] * (info.fps or 30.0)))))
    seek_t, skip = keyframe_seek_plan(pts, kf_pts, f_start, lead=-min(taps + (0,)))

    tail, codec = encoder(enc, crf, gop)
    ow, oh = out_size
    with tempfile.TemporaryDirectory() as td:
        def build(zero_copy: bool) -> list:
            node, in_opts = dive_filter_graph(
                Path(td), src, info, calib, w=w, h=h, n_frames=n_frames, swap=swap, dive=dive,
                frame_base=f_start, skip=skip, taps=taps, zero_copy=zero_copy, quiet=quiet)
            if proj.proj == "equirect" and (ow, oh) == (w, h) and enc in ("vaapi", "h264_vaapi"):
                graph = f"{node},hwmap=derive_device=vaapi:reverse=1:extra_hw_frames=16[out]"
            elif proj.proj == "equirect" and (ow, oh) == (w, h):
                graph = f"{node},hwdownload,format=nv12{tail}[out]"
            else:
                graph = (f"{node},hwdownload,format=nv12,format=yuv420p[eq];"
                         + project_to("[eq]", proj, ow, oh, fov=proj_fov,
                                      pitch=proj_pitch, interp=interp, label="[pj]")
                         + f";[pj]null{tail}[out]")
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
                "-init_hw_device", "opencl=ocl@va",
                "-filter_hw_device", "ocl",
            ] + in_opts
            if seek_t > 0.0:
                cmd += ["-ss", f"{seek_t:.6f}"]
            cmd += ["-i", str(src), "-filter_complex", graph, "-map", "[out]", "-frames:v", str(n_frames)]
            if not _window:
                cmd += ["-map", "0:a:0?", "-c:a", "copy"]
            if src.suffix.lower() == ".insv":
                cmd += ["-metadata", f"comment=look360_insv={src.resolve()}"]
            return cmd + codec + ["-movflags", "+faststart", str(out)]

        run_gpu_ffmpeg(build, stage=f"stitching GPU dive-case {ow}x{oh} ({proj.proj})",
                        n_frames=n_frames, fps=info.fps or 30.0, show=not quiet)
    return out


def stitch_one(src: Path, out: Path, *, quality: str = "master",
               fov: float = 190.0, swap: bool = False, interp: str = "line",
               enc: str = "auto", crf: int | None = None,
               size: tuple[int, int] | None = None, force: bool = False,
               projection: str = "equirect", proj_fov: float | None = None,
               proj_pitch: float | None = None,
               color_match: bool = True, optical_flow: bool = True, lens_guard: str = "legacy",
               dive_case: str | bool = "off",
               water_segments: list[tuple[float, float]] | None = None,
               air_fov: float = DEFAULT_DIVE_AIR_FOV,
               water_fov: float = DEFAULT_DIVE_WATER_FOV,
               water_cubic: float = DEFAULT_DIVE_WATER_CUBIC,
               temporal_fill: bool = False,
               quiet: bool = False,
               _window: tuple[float, float] | None = None,
               gop: int | None = None) -> Path:
    """Stitch one clip to `out`; returns the path (existing file is reused)."""
    if out.exists() and not force:
        return out
    info = inspect(src)
    if info.kind not in ("dual2", "dfisheye"):
        raise LookError(f"{src.name}: not dual-fisheye footage ({info.kind})")
    proj = resolve_projection(projection)
    if quality == "proxy":
        base = size or PROXY_SIZE
        enc = pick_encoder(enc, "proxy")
        crf = 21 if crf is None else crf
    else:
        if size is not None:
            base = size
        elif info.kind == "dual2" and info.width > 0 and info.height > 0:
            # Preserve full native sensor resolution (e.g. 5760x2880 for 5.7K X4, 7680x3840 for 8K X4)
            base = (max(MASTER_SIZE[0], even(info.width * 2)),
                    max(MASTER_SIZE[1], even(info.height)))
        else:
            base = MASTER_SIZE
        enc = pick_encoder(enc, "master")
        crf = 22 if crf is None else crf
    if proj.proj == "equirect":
        w, h = base
        out_size = base
    else:                                  # `base` is the delivered frame
        h = base[1]
        w = even(2 * h)                    # the sphere itself is always 2:1
        out_size = projection_size(proj, h)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Prefer factory-calibrated OpenCL optical-flow stitcher whenever .insv calibration + OpenCL exist
    if _dive_case_on(dive_case):
        if lens_guard not in ("auto", "legacy"):
            raise LookError("a dive case has its own calibration, remove the manual lens guard setting")
        lens_guard = "legacy"
    if optical_flow and has_opencl():
        calib = parse_insv_calibration(src, lens_guard)
        if calib is None and src.suffix.lower() == ".lrv":
            # Look for sibling .insv carrying Record 0x0101 calibration
            from .media import _NAME_RE
            mm = _NAME_RE.match(src.stem)
            if mm:
                key = (mm.group(1), mm.group(2))
                for sib in src.parent.glob("*.insv"):
                    sm = _NAME_RE.match(sib.stem)
                    if sm and (sm.group(1), sm.group(2)) == key:
                        calib = parse_insv_calibration(sib, lens_guard)
                        break
        if calib is not None and _dive_case_on(dive_case):
            return _stitch_opencl_dive(
                src, out, info, calib,
                w=w, h=h, out_size=out_size, proj=proj,
                proj_fov=proj_fov, proj_pitch=proj_pitch,
                swap=swap, interp=interp, enc=enc, crf=crf,
                dive=DiveSpec(tuple((float(a), float(b)) for a, b in (water_segments or [])),
                              air_fov, water_fov, water_cubic),
                temporal_fill=temporal_fill,
                quiet=quiet, _window=_window, gop=gop,
            )
        if calib is not None:
            if not quiet and lens_guard != "legacy":
                print(f"lens guard {calib.lens_guard} ({calib.guard_reason or 'no supported guard profile'})")
            return _stitch_opencl_flow(
                src, out, info, calib,
                w=w, h=h, out_size=out_size, proj=proj,
                proj_fov=proj_fov, proj_pitch=proj_pitch,
                swap=swap, interp=interp, enc=enc, crf=crf,
                color_match=color_match,
                dive_case=dive_case, water_segments=water_segments,
                air_fov=air_fov, water_fov=water_fov,
                quiet=quiet, gop=gop,
            )

    if lens_guard not in ("legacy", "auto"):
        raise LookError("manual lens guard correction requires calibration and the OpenCL optical-flow stitch")
    if color_match:
        with stage_progress(f"calibrating color ({src.name})", show=not quiet):
            cmd = stitch_cmd(src, out, w=w, h=h, fov=fov, swap=swap, interp=interp,
                             enc=enc, crf=crf, info=info, projection=projection,
                             proj_fov=proj_fov, proj_pitch=proj_pitch,
                             out_size=out_size, color_match=color_match, quiet=True, gop=gop)
    else:
        cmd = stitch_cmd(src, out, w=w, h=h, fov=fov, swap=swap, interp=interp,
                         enc=enc, crf=crf, info=info, projection=projection,
                         proj_fov=proj_fov, proj_pitch=proj_pitch,
                         out_size=out_size, color_match=False, quiet=True, gop=gop)
    run_progress(
        cmd,
        stage=f"stitching {out_size[0]}x{out_size[1]} ({projection})",
        total_s=info.duration,
        show=not quiet,
    )
    return out


def stitch_batch(files: list[Path], out_dir: Path, **kw) -> list[tuple[Path, str]]:
    """Stitch files one by one, skipping outputs that already exist."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, str]] = []
    for i, f in enumerate(files, 1):
        out = out_dir / (f.stem + ".mp4")
        if out.exists() and not kw.get("force"):
            print(f"[{i}/{len(files)}] skip (exists): {out.name}")
            results.append((out, "skipped"))
            continue
        print(f"[{i}/{len(files)}] stitching {f.name}")
        try:
            stitch_one(f, out, **kw)
            results.append((out, "ok"))
        except LookError as e:
            print(f"  !! {f.name}: {e}")
            results.append((f, "FAILED"))
    return results
