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
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .calib import (
    DEFAULT_DIVE_AIR_FOV,
    DEFAULT_DIVE_WATER_FOV,
    DualCalib,
    SeamFlowSolution,
    parse_insv_calibration,
    solve_clip_seam_flow,
)
from .media import MediaInfo, inspect, paired_proxy
from .util import (VAAPI_DEV, LookError, even, has_opencl, has_vaapi,
                   hwaccel_input_args, run, run_progress, stage_progress,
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
    y0, y1 = raw[0:plane], raw[plane:2 * plane]
    u0, u1 = raw[2 * plane:3 * plane], raw[3 * plane:4 * plane]
    v0, v1 = raw[4 * plane:5 * plane], raw[5 * plane:6 * plane]
    y_ratios: list[float] = []
    u_diffs: list[int] = []
    v_diffs: list[int] = []
    for y in range(h):
        sin_c = math.sin(math.pi * y / h)
        for x in range(w):
            cc = max(-1.0, min(1.0, sin_c * math.cos(math.pi * (2.0 * x / w - 1.0))))
            ang = math.degrees(math.acos(cc))
            if 87.5 <= ang <= 92.5:
                idx = y * w + x
                yv0, yv1 = y0[idx], y1[idx]
                if 25 < yv0 < 230 and 25 < yv1 < 230:
                    y_ratios.append(yv1 / yv0)
                    u_diffs.append(u1[idx] - u0[idx])
                    v_diffs.append(v1[idx] - v0[idx])
    if len(y_ratios) < 50:
        return "", ""
    y_ratios.sort()
    u_diffs.sort()
    v_diffs.sort()
    med_yr = y_ratios[len(y_ratios) // 2]
    med_ud = u_diffs[len(u_diffs) // 2]
    med_vd = v_diffs[len(v_diffs) // 2]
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


def encoder(enc: str, crf: int) -> tuple[str, list]:
    """Return (filter tail, codec args) for the chosen encoder."""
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
               color_match: bool = True, quiet: bool = True) -> list:
    """Assemble the full ffmpeg command for one stitch pass.

    `w`/`h` are the equirect working size; `out_size` is the delivered frame
    (they differ whenever the projection is not a panorama).
    """
    info = info or inspect(src)
    proj = resolve_projection(projection)
    ow, oh = out_size or (w, h)
    enc = pick_encoder(enc, "master")
    tail, codec = encoder(enc, crf)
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


_OPENCL_STITCH_TEMPLATE = """\
#define OUT_W {out_w}
#define N_KEYS {n_keys}
#define N_BINS {n_bins}
#define KEY_STEP {key_step:.6f}f
#define FEATHER_RAD {feather_rad:.6f}f

// Per-lens factory calibration (Record 0x0101 132096):
// [rot(9), R/crop_h, cx_off/crop_h, cy_off/crop_h, c0, c1, c2, c3] = 16 floats
__constant float FRONT_CAL[16] = {{ {front_cal} }};
__constant float REAR_CAL[16]  = {{ {rear_cal} }};

// Spatio-temporally smoothed 1D epipolar radial parallax shifts (radians)
__constant float S_FLOW[N_KEYS * N_BINS] = {{
{s_flow_rows}
}};

// Circular Viterbi DP optimal seam offset from 90 deg (radians)
__constant float SEAM_DELTA[N_KEYS * N_BINS] = {{
{seam_delta_rows}
}};

// Temporally smoothed per-keyframe YUV color gains: [gain_y, du_norm, dv_norm]
__constant float COLOR_GAINS[N_KEYS * 3] = {{
{color_rows}
}};

// Per-keyframe dive-case radial refraction scale (1.0 = bare/underwater, ~0.909 = dive-case air)
__constant float RAD_SCALES[N_KEYS] = {{
{rad_scale_rows}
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

inline float3 project_lens(__constant float *cal, float vx, float vy, float vz, float rad_scale, float d_theta) {{
    float rx = cal[0]*vx + cal[1]*vy + cal[2]*vz;
    float ry = cal[3]*vx + cal[4]*vy + cal[5]*vz;
    float rz = cal[6]*vx + cal[7]*vy + cal[8]*vz;
    float th = clamp(acos(clamp(rz, -1.0f, 1.0f)) * rad_scale + d_theta, 0.0f, 1.7592919f);
    float ut = th * 0.6366197723675814f;  // theta / (pi/2)
    float rf = ut * (cal[12] + ut * (cal[13] + ut * (cal[14] + ut * cal[15])));
    float rad_n = cal[9] * rf;
    float inv_n = rsqrt(rx*rx + ry*ry + 1e-12f);
    float u = 0.5f + cal[10] + rad_n * (rx * inv_n);
    float v = 0.5f + cal[11] + rad_n * (ry * inv_n);
    return (float3)(u, v, rad_n * 2880.0f);
}}

__kernel void stitch_flow(__write_only image2d_t dst,
                          unsigned int index,
                          __read_only image2d_t src0,
                          __read_only image2d_t src1)
{{
    const sampler_t smp_lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;

    int is_uv = (dsz.x < OUT_W) ? 1 : 0;

    float u_eq = ((float)loc.x + 0.5f) / (float)dsz.x;
    float v_eq = ((float)loc.y + 0.5f) / (float)dsz.y;
    float yaw = (u_eq - 0.5f) * 6.283185307179586f;
    float pitch = (0.5f - v_eq) * 3.141592653589793f;
    float cp = cos(pitch);
    float dx = cp * sin(yaw);
    float dy = sin(pitch);
    float dz = cp * cos(yaw);

    float ang = acos(clamp(dz, -1.0f, 1.0f));
    float az = atan2(dy, dx);
    if (az < 0.0f) az += 6.283185307179586f;

    // Temporal keyframe interpolation
    float kf = (float)index / KEY_STEP;
    int k0 = clamp((int)floor(kf), 0, N_KEYS - 1);
    int k1 = min(k0 + 1, N_KEYS - 1);
    float kt = clamp(kf - (float)k0, 0.0f, 1.0f);

    // Azimuth bin circular interpolation
    float bf = az * ((float)N_BINS * 0.15915494309189535f) - 0.5f;
    int bi = (int)floor(bf);
    float bt = bf - (float)bi;
    int b0 = bi % N_BINS; if (b0 < 0) b0 += N_BINS;
    int b1 = (b0 + 1) % N_BINS;

    float s0 = S_FLOW[k0 * N_BINS + b0] * (1.0f - bt) + S_FLOW[k0 * N_BINS + b1] * bt;
    float s1 = S_FLOW[k1 * N_BINS + b0] * (1.0f - bt) + S_FLOW[k1 * N_BINS + b1] * bt;
    float s_az = s0 * (1.0f - kt) + s1 * kt;

    float d0 = SEAM_DELTA[k0 * N_BINS + b0] * (1.0f - bt) + SEAM_DELTA[k0 * N_BINS + b1] * bt;
    float d1 = SEAM_DELTA[k1 * N_BINS + b0] * (1.0f - bt) + SEAM_DELTA[k1 * N_BINS + b1] * bt;
    float ang_seam = 1.5707963267948966f + (d0 * (1.0f - kt) + d1 * kt);

    // Smoothly taper parallax shift to 0 over +-32 deg from the optimal seam
    float dist_s = fabs(ang - ang_seam);
    float tw = clamp(1.0f - dist_s * 1.79049311f, 0.0f, 1.0f);  // 1 / radians(32)
    float s_eff = s_az * (tw * tw * (3.0f - 2.0f * tw));

    // Per-frame YUV color/exposure gains & dive-case radial refraction scale
    float gy = COLOR_GAINS[k0 * 3 + 0] * (1.0f - kt) + COLOR_GAINS[k1 * 3 + 0] * kt;
    float du = COLOR_GAINS[k0 * 3 + 1] * (1.0f - kt) + COLOR_GAINS[k1 * 3 + 1] * kt;
    float dv = COLOR_GAINS[k0 * 3 + 2] * (1.0f - kt) + COLOR_GAINS[k1 * 3 + 2] * kt;
    float rad_scale = RAD_SCALES[k0] * (1.0f - kt) + RAD_SCALES[k1] * kt;

    // C1-smooth seam weight centered on the optimal seam contour: 0 = front (src0), 1 = rear (src1)
    float w_lin = clamp((ang - (ang_seam - FEATHER_RAD * 0.5f)) / FEATHER_RAD, 0.0f, 1.0f);
    float w_rear = w_lin * w_lin * (3.0f - 2.0f * w_lin);

    float4 out_px;
    if (w_rear <= 0.001f) {{
        float3 p0 = project_lens(FRONT_CAL, dx, -dy, dz, rad_scale, s_eff);
        float4 c0 = is_uv ? read_imagef(src0, smp_lin, p0.xy) : sample_cubic(src0, p0.xy);
        if (is_uv) {{
            c0.x = clamp(c0.x + du, 0.0f, 1.0f);
            c0.y = clamp(c0.y + dv, 0.0f, 1.0f);
        }} else {{
            c0.x = clamp(c0.x * gy, 0.0f, 1.0f);
        }}
        out_px = c0;
    }} else if (w_rear >= 0.999f) {{
        float3 p1 = project_lens(REAR_CAL, -dx, -dy, -dz, rad_scale, s_eff);
        float4 c1 = is_uv ? read_imagef(src1, smp_lin, p1.xy) : sample_cubic(src1, p1.xy);
        if (is_uv) {{
            c1.x = clamp(c1.x - du, 0.0f, 1.0f);
            c1.y = clamp(c1.y - dv, 0.0f, 1.0f);
        }} else {{
            c1.x = clamp(c1.x / gy, 0.0f, 1.0f);
        }}
        out_px = c1;
    }} else {{
        float3 p0 = project_lens(FRONT_CAL, dx, -dy, dz, rad_scale, s_eff);
        float3 p1 = project_lens(REAR_CAL, -dx, -dy, -dz, rad_scale, s_eff);

        // Exclude outer blue chromatic-aberration / dive-case dome flange rim (stricter on UV chroma to prevent blue halos!)
        float rim_max = (is_uv ? 1384.0f : 1400.0f) * rad_scale;
        float v_ok0 = clamp((rim_max - p0.z) / 16.0f, 0.0f, 1.0f);
        float v_ok1 = clamp((rim_max - p1.z) / 16.0f, 0.0f, 1.0f);
        float sin_az = sin(az);
        if (sin_az < -0.84f && p0.z > 1340.0f * rad_scale) {{
            v_ok0 *= clamp((1358.0f * rad_scale - p0.z) / 18.0f, 0.0f, 1.0f);
        }}
        float wf = (1.0f - w_rear) * v_ok0;
        float wr = w_rear * v_ok1;
        float ws = wf + wr;
        float alpha = (ws > 1e-5f) ? (wr / ws) : w_rear;

        float4 c0 = is_uv ? read_imagef(src0, smp_lin, p0.xy) : sample_cubic(src0, p0.xy);
        float4 c1 = is_uv ? read_imagef(src1, smp_lin, p1.xy) : sample_cubic(src1, p1.xy);
        if (is_uv) {{
            c0.x = clamp(c0.x + du, 0.0f, 1.0f);
            c0.y = clamp(c0.y + dv, 0.0f, 1.0f);
            c1.x = clamp(c1.x - du, 0.0f, 1.0f);
            c1.y = clamp(c1.y - dv, 0.0f, 1.0f);
        }} else {{
            c0.x = clamp(c0.x * gy, 0.0f, 1.0f);
            c1.x = clamp(c1.x / gy, 0.0f, 1.0f);
        }}
        out_px = c0 * (1.0f - alpha) + c1 * alpha;
    }}
    write_imagef(dst, loc, out_px);
}}
"""


def _format_lens_cal(lens, crop_ratio: float) -> str:
    crop_h = lens.ref_h * crop_ratio
    r = lens.rot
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
) -> Path:
    """GPU OpenCL factory-calibrated optical-flow dual-fisheye stitcher."""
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

    s_rows = []
    d_rows = []
    for k in range(flow.n_keys):
        chunk = flow.shifts_rad[k * flow.n_bins: (k + 1) * flow.n_bins]
        s_rows.append("  " + ", ".join(f"{v:.6f}f" for v in chunk))
        d_chunk = flow.seam_delta_rad[k * flow.n_bins: (k + 1) * flow.n_bins]
        d_rows.append("  " + ", ".join(f"{v:.6f}f" for v in d_chunk))
    c_rows = []
    for k in range(flow.n_keys):
        g = flow.color_gains[k * 3: (k + 1) * 3]
        c_rows.append(f"  {g[0]:.6f}f, {g[1]:.6f}f, {g[2]:.6f}f")
    r_rows = [
        "  " + ", ".join(f"{v:.6f}f" for v in flow.rad_scales[i:i + 12])
        for i in range(0, flow.n_keys, 12)
    ]

    cl_src = _OPENCL_STITCH_TEMPLATE.format(
        out_w=w,
        n_keys=flow.n_keys,
        n_bins=flow.n_bins,
        key_step=flow.key_step_frames,
        feather_rad=math.radians(2.6),
        front_cal=_format_lens_cal(front_cal, calib.crop_ratio),
        rear_cal=_format_lens_cal(rear_cal, calib.crop_ratio),
        s_flow_rows=",\n".join(s_rows),
        seam_delta_rows=",\n".join(d_rows),
        color_rows=",\n".join(c_rows),
        rad_scale_rows=",\n".join(r_rows),
    )

    tail, codec = encoder(enc, crf)
    ow, oh = out_size

    with tempfile.TemporaryDirectory() as td:
        cl_path = Path(td) / "stitch_flow.cl"
        cl_path.write_text(cl_src)

        if info.kind == "dual2":
            front_s, rear_s = ("1", "0") if swap else ("0", "1")
            prep = (
                f"[0:v:{front_s}]format=nv12,hwupload=derive_device=opencl[s0];"
                f"[0:v:{rear_s}]format=nv12,hwupload=derive_device=opencl[s1]"
            )
        else:
            w2, h2 = even(info.width // 2), even(info.height)
            fl = f"crop={w2}:{h2}:0:0" if swap else f"crop={w2}:{h2}:{w2}:0"
            rl = f"crop={w2}:{h2}:{w2}:0" if swap else f"crop={w2}:{h2}:0:0"
            prep = (
                f"[0:v]split=2[pa][pb];"
                f"[pa]{fl},format=nv12,hwupload=derive_device=opencl[s0];"
                f"[pb]{rl},format=nv12,hwupload=derive_device=opencl[s1]"
            )

        ocl_node = f"[s0][s1]program_opencl=source={cl_path}:kernel=stitch_flow:inputs=2:size={w}x{h}"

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


def stitch_one(src: Path, out: Path, *, quality: str = "master",
               fov: float = 190.0, swap: bool = False, interp: str = "line",
               enc: str = "auto", crf: int | None = None,
               size: tuple[int, int] | None = None, force: bool = False,
               projection: str = "equirect", proj_fov: float | None = None,
               proj_pitch: float | None = None,
               color_match: bool = True, optical_flow: bool = True,
               dive_case: str | bool = "off",
               water_segments: list[tuple[float, float]] | None = None,
               air_fov: float = DEFAULT_DIVE_AIR_FOV,
               water_fov: float = DEFAULT_DIVE_WATER_FOV,
               quiet: bool = False) -> Path:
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
    if optical_flow and has_opencl():
        calib = parse_insv_calibration(src)
        if calib is None and src.suffix.lower() == ".lrv":
            # Look for sibling .insv carrying Record 0x0101 calibration
            from .media import _NAME_RE
            mm = _NAME_RE.match(src.stem)
            if mm:
                key = (mm.group(1), mm.group(2))
                for sib in src.parent.glob("*.insv"):
                    sm = _NAME_RE.match(sib.stem)
                    if sm and (sm.group(1), sm.group(2)) == key:
                        calib = parse_insv_calibration(sib)
                        break
        if calib is not None:
            return _stitch_opencl_flow(
                src, out, info, calib,
                w=w, h=h, out_size=out_size, proj=proj,
                proj_fov=proj_fov, proj_pitch=proj_pitch,
                swap=swap, interp=interp, enc=enc, crf=crf,
                color_match=color_match,
                dive_case=dive_case, water_segments=water_segments,
                air_fov=air_fov, water_fov=water_fov,
                quiet=quiet,
            )

    if color_match:
        with stage_progress(f"calibrating color ({src.name})", show=not quiet):
            cmd = stitch_cmd(src, out, w=w, h=h, fov=fov, swap=swap, interp=interp,
                             enc=enc, crf=crf, info=info, projection=projection,
                             proj_fov=proj_fov, proj_pitch=proj_pitch,
                             out_size=out_size, color_match=color_match, quiet=True)
    else:
        cmd = stitch_cmd(src, out, w=w, h=h, fov=fov, swap=swap, interp=interp,
                         enc=enc, crf=crf, info=info, projection=projection,
                         proj_fov=proj_fov, proj_pitch=proj_pitch,
                         out_size=out_size, color_match=False, quiet=True)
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
