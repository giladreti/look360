"""Clean-up and finishing pass for reframed shots, on the GPU.

A reframed 4K view magnifies the lens image about 2.5x -- and with it whatever the camera's own
encoder did to the picture.  Flat sky stays clean, but dark foliage rushing past is delivered as
ripple, block edges and mush that boil from frame to frame, and at 2.5x that reads as coarse grain.
A plain blur removes it together with the detail.  This pass instead works at the lens' native
scale (the shot is stitched at 2/3 of the delivery size, which still oversamples the lens) and

1. predicts where each pixel was in the neighbouring frames from the virtual camera's own
   motion (per-frame view->world rotation and field of view, exact),
2. measures what is left -- the parallax of a moving camera -- by hierarchical block matching on
   the luma (full search at 1/8 scale, half-pel refinements at 1/4 and 1/2 scale, one vector per
   8x8 px),
3. averages, for every pixel, the candidates whose neighbourhood matches its own: around the
   pixel in its own frame and around its motion-compensated position in the neighbouring frames
   (a spatio-temporal non-local means).  Ripple and mush average away; an edge, a strap flying
   past, a car or a wave differ and are left out,
4. enlarges the result to the delivery size (Catmull-Rom) with an unsharp mask, optional local
   contrast, a tone curve, saturation / white balance and fades (``finish`` kernel).

Nothing is shown that the current frame does not contain: other pixels only contribute where
they agree with it.  ``program_opencl`` runs a kernel once per image plane and a plane never sees
the other planes, so the motion vectors found on the luma reach the chroma pass through a tiny
software bridge (the 1/8-scale vector image is downloaded, repacked into chroma planes and
uploaded again).
"""
from __future__ import annotations

import math
from fractions import Fraction
import os
from dataclasses import dataclass
from pathlib import Path

from .fog import FOG_STRENGTH
from .lensguard import guard_mode
from .lensfix import P010_CL
from .stitch import VIEW_DIR_CL
from .util import LookError, even

MCTF_RADIUS = 2              # neighbour frames on each side
MCTF_H_LUMA = 0.0165         # neighbourhood difference (luma, 0..1) at which a candidate's weight is 1/e
MCTF_H_PIXEL = 3.0           # tolerated difference of the candidate itself, in units of the above
MCTF_H_CHROMA = 0.014        # the same for chroma
MCTF_SHADOW = 1.0            # extra tolerance in the shadows: x (1 + SHADOW * (1 - luma)^2)
MCTF_FALLOFF = 0.85          # weight of each further frame of temporal distance
MCTF_WORK_SCALE = 2.0 / 3.0  # working picture relative to the delivery size

# ---- the look: named colour filters ("look") and the hand controls ("grade")
GRADE_NEUTRAL = {
    "black": 0.0,        # input luma (0..1 of the legal range) mapped to black
    "white": 1.0,        # input luma mapped to white
    "gamma": 1.0,        # mid-tone gamma on the luma alone (>1 brightens; colours are left as they are)
    "brightness": 0.0,   # mid-tone brightness, -1..1 (the curve of gamma 2^brightness, colour follows)
    "contrast": 0.0,     # S-curve around mid grey, -1..1
    "saturation": 1.0,
    "warmth": 0.0,       # + warmer (towards orange), - cooler; in chroma units of 1/255
    "tint": 0.0,         # + magenta, - green
    "shadows": 0.0,      # + opens up dark areas, - deepens them (-1..1)
    "highlights": 0.0,   # - pulls bright areas down (recovers sky and cloud), + lifts them (-1..1)
    "clarity": 0.0,      # local contrast against the low-pass picture
    "vibrance": 0.0,     # colour for what has little of it; strong colours and skin are held back (-1..1)
    "blackpoint": 0.0,   # + deepens the darkest tones, - lifts them (a soft toe; "black" cuts hard) (-1..1)
    "sharpen": 0.0,      # unsharp mask amount
}
GRADE_KEYS = tuple(GRADE_NEUTRAL)
GRADE_LIMITS = {
    "black": (0.0, 0.45), "white": (0.55, 1.0), "gamma": (0.2, 5.0), "brightness": (-2.0, 2.0),
    "contrast": (-1.0, 1.0), "saturation": (0.0, 4.0), "warmth": (-60.0, 60.0), "tint": (-60.0, 60.0),
    "shadows": (-1.0, 1.0), "highlights": (-1.0, 1.0), "clarity": (0.0, 2.0), "sharpen": (0.0, 3.0),
    "vibrance": (-1.0, 1.0), "blackpoint": (-1.0, 1.0),
}
# Named looks: a complete set of grade values (whatever a look does not name is neutral).
# "original" is the picture as the camera recorded it.
LOOKS: dict[str, dict[str, float]] = {
    "original": {},
    "hdr": {"shadows": 0.6, "highlights": -0.5, "clarity": 0.3, "contrast": 0.1, "saturation": 1.2, "sharpen": 0.1},
    "bw": {"saturation": 0.0, "contrast": 0.35, "clarity": 0.25, "sharpen": 0.2},
}
LOOK_TITLES = {"original": "Original", "hdr": "HDR", "bw": "B&W"}
_LOOK_ALIASES = {"b&w": "bw", "b+w": "bw", "blackwhite": "bw", "black-and-white": "bw", "blackandwhite": "bw",
                 "mono": "bw", "monochrome": "bw", "grey": "bw", "gray": "bw",
                 "none": "original", "off": "original", "neutral": "original", "camera": "original"}
TONE_WIDE_LEVELS = 3         # the tone mask is a low-pass this many halvings below the 1/8-scale picture
TONE_RANGE = 0.12            # luma difference (0..1) at which the mask stops reaching across an edge
TONE_CHROMA_FOLLOW = 0.7     # how far the colour follows a brightness change (1 = same factor as the luma)
TONE_GAIN_SPAN = 4.0         # the chroma gain crosses the plane bridge as 128 + 255 * log2(gain) / SPAN
BLACKPOINT_TOE = 0.12        # how far a black point of 1 moves black itself; the toe ends at about a third grey
VIBRANCE_FULL = 0.22         # chroma (distance from grey, 0..0.5) from which a colour counts as strong
LOW_TARGET = 480             # long side of the low-pass picture clarity and the tone mask work against


def look_name(name) -> str:
    """Canonical name of a look (``"hdr"``, ``"bw"``, ``"original"``); raises on an unknown one."""
    key = str(name).strip().lower().replace(" ", "").replace("_", "-")
    key = _LOOK_ALIASES.get(key, key)
    if key not in LOOKS:
        raise LookError(f"unknown look '{name}' (available: {', '.join(LOOKS)})")
    return key


def look_values(name=None) -> dict[str, float]:
    """All grade values of a look (neutral when ``name`` is empty)."""
    vals = dict(GRADE_NEUTRAL)
    if name:
        vals.update(LOOKS[look_name(name)])
    return vals


def grade_value(key: str, value) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise LookError(f"grade '{key}': not a number: {value!r}") from None
    if v != v:
        raise LookError(f"grade '{key}': not a number")
    lo, hi = GRADE_LIMITS[key]
    return min(hi, max(lo, v))


def parse_grade(text) -> dict[str, float]:
    """``"brightness=0.2,contrast=0.3"`` (or a list of such strings, or a dict) -> grade values."""
    if isinstance(text, dict):
        items = list(text.items())
    else:
        parts = [text] if isinstance(text, str) else list(text or [])
        items = []
        for part in parts:
            for piece in str(part).replace(";", ",").split(","):
                if not piece.strip():
                    continue
                if "=" not in piece:
                    raise LookError(f"grade setting '{piece.strip()}': expected NAME=VALUE")
                k, v = piece.split("=", 1)
                items.append((k.strip().lower(), v.strip()))
    out = {}
    for k, v in items:
        if k not in GRADE_NEUTRAL:
            raise LookError(f"unknown grade setting '{k}' (available: {', '.join(GRADE_KEYS)})")
        out[k] = grade_value(k, v)
    return out


def grade_values(plan: dict, shot_extra: dict | None = None, *, look=None, grade=None) -> tuple[str, dict[str, float]]:
    """The look in force for a shot: ``(look name or "", all grade values)``.

    Read in this order, later entries winning: the plan's ``"look"`` and ``"grade"``, the shot's,
    then the overrides ``look`` / ``grade`` (the command line).  A ``"look"`` starts from that
    look's values and drops everything set before it; a ``"grade"`` changes single values."""
    name, vals = "", dict(GRADE_NEUTRAL)
    for src in (plan or {}, shot_extra or {}, {"look": look, "grade": grade}):
        lk = src.get("look")
        if lk:
            name = look_name(lk)
            vals = look_values(name)
        g = src.get("grade")
        if isinstance(g, dict):
            for k in GRADE_KEYS:
                if k in g and g[k] is not None:
                    vals[k] = grade_value(k, g[k])
    return name, vals


def _ring(radius: float, n: int, phase: float = 0.0) -> list[tuple[float, float]]:
    return [(radius * math.cos(phase + 2.0 * math.pi * i / n), radius * math.sin(phase + 2.0 * math.pi * i / n))
            for i in range(n)]


# candidate positions (working px): in the pixel's own frame, and around its motion-compensated
# position in each neighbouring frame (first entry: that position itself)
MCTF_SPATIAL = _ring(2.0, 8) + _ring(4.5, 8, math.pi / 8.0)
MCTF_TEMPORAL = [(0.0, 0.0)] + _ring(2.0, 8, math.pi / 8.0)
# the second, guided pass: whole-pixel places in the frame itself, the compensated place and its neighbours elsewhere
GUIDED_SPATIAL = [(float(x), float(y)) for x, y in ((-2, 0), (2, 0), (0, -2), (0, 2), (-3, -3), (3, -3), (-3, 3), (3, 3),
                                                    (-5, 0), (5, 0), (0, -5), (0, 5))]
GUIDED_TEMPORAL = [(0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)]
GUIDED_H = 0.0085            # difference on the first pass' picture (luma) at which a weight is 1/e
GUIDED_HC = 0.008            # the same for chroma
GUIDED_SPATIAL_W = 0.8       # a place in the same frame counts this much of one in another frame


def denoise_value(d) -> tuple[int, bool]:
    """A plan's ``"denoise"`` -> (neighbour frames on each side, two guided passes?)."""
    if isinstance(d, str) and d.strip().lower() == "auto":
        return MCTF_RADIUS, True
    try:
        return (MCTF_RADIUS if d is True else max(0, int(d or 0))), False
    except (TypeError, ValueError):
        raise LookError(f"denoise: expected \"auto\" or a number of frames, not {d!r}") from None


def bits_value(v) -> int:
    if str(v).strip() not in ("8", "10"):
        raise LookError(f"bits: 8 or 10, not {v!r}")
    return int(v)


@dataclass(frozen=True)
class Finish:
    """Clean-up and look of the delivered picture (all neutral by default)."""
    denoise: int = 0                 # neighbour frames on each side (0 = off)
    strength: float = 1.0            # scales the tolerances of the clean-up
    black: float = 0.0               # input luma (0..1 of the legal range) mapped to black
    white: float = 1.0               # input luma mapped to white
    gamma: float = 1.0               # mid-tone gamma (>1 brightens)
    brightness: float = 0.0          # mid-tone brightness (-1..1), colour follows
    contrast: float = 0.0            # S-curve strength around mid grey (-1..1)
    saturation: float = 1.0
    warmth: float = 0.0              # + warmer (towards orange), - cooler; in chroma units of 1/255
    tint: float = 0.0                # + magenta, - green
    shadows: float = 0.0             # + opens up dark areas (-1..1)
    highlights: float = 0.0          # - pulls bright areas down (-1..1)
    clarity: float = 0.0             # local contrast against the 1/8-scale picture
    sharpen: float = 0.0             # unsharp mask amount
    fade_in: float = 0.0             # seconds
    fade_out: float = 0.0
    defog: float = 0.0               # lens-fog removal strength (0 = off; see look360.fog)
    defog_span: tuple[float, float] | None = None    # seconds the fog map is measured over (default: the shot)
    seam_steady: float = 0.0         # seconds the seam geometry may follow the scene over (inf = frozen, 0 = as solved)
    rolling_shutter: float = 0.0     # sensor readout in ms to correct for (-1 = the camera file's own value, 0 = off)
    vibrance: float = 0.0            # colour for what has little of it (-1..1)
    blackpoint: float = 0.0          # + deepens the darkest tones, - lifts them (-1..1)
    guided: bool = False             # the clean-up in two passes ("denoise": "auto"): the second is guided by the first
    color_match: bool = False        # bring the two lenses to one brightness and colour (see look360.lensfix)
    lens_guard: str = "legacy"
    parallax: bool | str = False     # true = fine seam, "dis" = two-dimensional registration, "auto" = a plan that
                                     # does not say: DIS where the camera allows it (shots.resolve_parallax)
    parallax_asked: bool = False     # ... and asked for by name: then a shot it cannot be used on says so
    defringe: float = 0.0            # strength of the purple-fringe removal (0 = off)
    deflicker: bool = False          # take the flicker of lamps out (see look360.lensfix)
    seam_blend: bool = False         # the seam blend held steady; on for every plan that does not say "seam_blend": "frame"
    bits: int = 8                    # bits per sample of the delivered film: 8, or 10 (HEVC Main 10)
    through: bool = False            # run the finishing kernel also where it has nothing to change: the pieces of a
                                     # shot with "cuts" all take the way the piece with the shot's fade takes

    @property
    def active(self) -> bool:
        return self != Finish()

    @property
    def picture(self) -> bool:
        """Whether anything is done to the stitched picture (clean-up, grade, fades, enlarging)."""
        return self.denoise > 0 or self.grades

    @property
    def grades(self) -> bool:
        return (self.through or any(getattr(self, k) != v for k, v in GRADE_NEUTRAL.items())
                or (self.fade_in, self.fade_out) != (0.0, 0.0))

    @property
    def tone(self) -> bool:
        """Whether the area-wise tone controls are in use (they need the tone mask and its chroma gain)."""
        return (self.brightness, self.shadows, self.highlights) != (0.0, 0.0, 0.0)

    def work_size(self, w: int, h: int) -> tuple[int, int]:
        """Size the shot is stitched and cleaned at before the finishing kernel enlarges it."""
        if self.denoise <= 0:
            return w, h
        return max(16, 16 * round(w * MCTF_WORK_SCALE / 16)), max(16, 16 * round(h * MCTF_WORK_SCALE / 16))

    @classmethod
    def from_plan(cls, plan: dict, shot_extra: dict | None = None, *, look=None, grade=None) -> "Finish":
        """Settings of a shot from the plan and the shot's own keys; ``look`` / ``grade`` override
        both (see :func:`grade_values`)."""
        cfg: dict = dict(grade_values(plan, shot_extra, look=look, grade=grade)[1])
        cfg["parallax"], cfg["seam_blend"] = "auto", True    # unless the plan says otherwise
        for src in (plan, shot_extra or {}):
            d = src.get("denoise")
            if d is not None:
                cfg["denoise"], cfg["guided"] = denoise_value(d)
            if src.get("denoise_strength") is not None:
                cfg["strength"] = float(src["denoise_strength"])
            f = src.get("fade")
            if isinstance(f, (list, tuple)) and len(f) == 2:
                cfg["fade_in"], cfg["fade_out"] = float(f[0]), float(f[1])
            fog = src.get("defog")
            if fog is not None:
                cfg["defog"] = FOG_STRENGTH if fog is True else max(0.0, float(fog or 0.0))
            rs = src.get("rolling_shutter")
            if rs is not None:
                cfg["rolling_shutter"] = -1.0 if rs is True else max(0.0, float(rs or 0.0))
            st = src.get("seam_steady")
            if st is not None:
                cfg["seam_steady"] = (math.inf if st is True or str(st).lower() in ("static", "frozen", "inf")
                                      else max(0.0, float(st or 0.0)))
            for key in ("color_match", "parallax", "deflicker"):
                if src.get(key) is not None:
                    cfg[key] = bool(src[key])
                    if key == "parallax":
                        if src[key] == "dis":
                            cfg[key] = "dis"
                        elif not isinstance(src[key], bool):
                            raise LookError('parallax accepts true, false or "dis"')
                        cfg["parallax_asked"] = bool(cfg[key])
            if "lens_guard" in src:
                cfg["lens_guard"] = guard_mode(src["lens_guard"])
            sb = src.get("seam_blend")
            if sb is not None:
                if sb not in (True, False, "steady", "frame"):
                    raise LookError(f"\"seam_blend\": {sb!r} -- use \"steady\" (the default) or \"frame\"")
                cfg["seam_blend"] = sb in (True, "steady")
            fr = src.get("defringe")
            if fr is not None:
                cfg["defringe"] = 1.0 if fr is True else min(1.0, max(0.0, float(fr or 0.0)))
            if src.get("bits") is not None:
                cfg["bits"] = bits_value(src["bits"])
            span = src.get("defog_span")
            if isinstance(span, (list, tuple)) and len(span) == 2:
                cfg["defog_span"] = (float(span[0]), float(span[1]))
        return cls(**cfg)


_MCTF_HEADER = r"""
#define OUT_W @OUT_W@
#define OUT_H @OUT_H@
#define GW @GW@
#define GH @GH@
#define NB @NB@
#define N_VIEW @N_VIEW@
#define VIEW_CURVED @VIEW_CURVED@
#define VIEW_CURVE @VIEW_CURVE@f
#define S3 3
#define T3 3
#define T2 3
#define ME_LAMBDA3 0.05f
#define ME_LAMBDA2 0.02f

__constant int OFFS[NB] = { @OFFS@ };
__constant float GAIN[NB] = { @GAINS@ };
#if N_VIEW > 0
// Per output frame: 3x3 view->world rotation (row-major) + half the image-plane width
__constant float WM[N_VIEW * 10] = {
@WM@
};
@VIEW_DIR@
#endif

// Where the scene point shown at ``uv`` (0..1 image coordinates) of frame ``index`` sits in frame
// ``index + off``, from the virtual camera's own rotation and zoom alone.
inline float2 reproject(float2 uv, int index, int off, int *ok) {
#if N_VIEW > 0
    int a = clamp(index, 0, N_VIEW - 1) * 10;
    int b = clamp(index + off, 0, N_VIEW - 1) * 10;
    if (a == b) { *ok = 1; return uv; }
    const float aspect = (float)OUT_H / (float)OUT_W;
    float ta = WM[a + 9];
    float tb = WM[b + 9];
    float vx = (2.0f * uv.x - 1.0f) * ta;
    float vy = (1.0f - 2.0f * uv.y) * ta * aspect;
    float3 vd = view_dir(vx, vy);
    float3 d = (float3)(WM[a + 0] * vd.x + WM[a + 1] * vd.y + WM[a + 2] * vd.z,
                        WM[a + 3] * vd.x + WM[a + 4] * vd.y + WM[a + 5] * vd.z,
                        WM[a + 6] * vd.x + WM[a + 7] * vd.y + WM[a + 8] * vd.z);
    float3 q = (float3)(WM[b + 0] * d.x + WM[b + 3] * d.y + WM[b + 6] * d.z,
                        WM[b + 1] * d.x + WM[b + 4] * d.y + WM[b + 7] * d.z,
                        WM[b + 2] * d.x + WM[b + 5] * d.y + WM[b + 8] * d.z);
    // back onto frame b's image plane: (x, y) = (d + 1) q.xy / (d |q| + q.z), see view_dir()
#if VIEW_CURVED
    float den = VIEW_CURVE * length(q) + q.z;
    float num = VIEW_CURVE + 1.0f;
#else
    float den = q.z;
    float num = 1.0f;
#endif
    *ok = (den > 1.0e-3f) ? 1 : 0;
    float iz = num / max(den, 1.0e-3f);
    return (float2)(0.5f * (q.x * iz / tb + 1.0f), 0.5f * (1.0f - q.y * iz / (tb * aspect)));
#else
    *ok = 1;
    return uv;
#endif
}
"""

_MCTF_DN = r"""
// Half-size low-pass: (1 3 3 1) / 8 in each direction
__kernel void mctf_dn(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src)
{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int2 ssz = get_image_dim(src);
    float2 c = ((float2)((float)loc.x, (float)loc.y) + 0.5f) / (float2)((float)dsz.x, (float)dsz.y);
    float2 o = 0.75f / (float2)((float)ssz.x, (float)ssz.y);
    float4 acc = read_imagef(src, lin, c + (float2)(-o.x, -o.y)) + read_imagef(src, lin, c + (float2)(o.x, -o.y))
               + read_imagef(src, lin, c + (float2)(-o.x, o.y)) + read_imagef(src, lin, c + (float2)(o.x, o.y));
    write_imagef(dst, loc, acc * 0.25f);
}
"""

_MCTF_ME3 = r"""
// Motion fields: one vector per GRID x GRID output pixels, x in the left half and y in the right
// half of each neighbour's band, stored as 128 + 4 * v (v = motion beyond the camera's own, in
// output pixels).

// Coarse motion at 1/8 scale: full search of +-S3 px around the predicted position.
inline float2 me3_block(__read_only image2d_t cur, __read_only image2d_t nb, int2 b, int index, int off)
{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    const float2 gsz = (float2)((float)GW, (float)GH);
    float2 uv = ((float2)((float)b.x, (float)b.y) + 0.5f) / gsz;
    int ok;
    float2 h = reproject(uv, index, off, &ok);
    if (!ok || h.x < 0.0f || h.x > 1.0f || h.y < 0.0f || h.y > 1.0f) return (float2)(0.0f);
    float c[(2 * T3 + 1) * (2 * T3 + 1)];
    float n[(2 * (T3 + S3) + 1) * (2 * (T3 + S3) + 1)];
    const int cw = 2 * T3 + 1;
    const int nw = 2 * (T3 + S3) + 1;
    for (int y = 0; y < cw; y++)
        for (int x = 0; x < cw; x++)
            c[y * cw + x] = read_imagef(cur, lin, uv + (float2)((float)(x - T3), (float)(y - T3)) / gsz).x;
    for (int y = 0; y < nw; y++)
        for (int x = 0; x < nw; x++)
            n[y * nw + x] = read_imagef(nb, lin, h + (float2)((float)(x - T3 - S3), (float)(y - T3 - S3)) / gsz).x;
    float best = 1.0e9f;
    int bx = 0, by = 0;
    for (int cy = -S3; cy <= S3; cy++) {
        for (int cx = -S3; cx <= S3; cx++) {
            float s = ME_LAMBDA3 * (float)(abs(cx) + abs(cy));
            for (int y = 0; y < cw; y++)
                for (int x = 0; x < cw; x++)
                    s += fabs(c[y * cw + x] - n[(y + cy + S3) * nw + (x + cx + S3)]);
            if (s < best) { best = s; bx = cx; by = cy; }
        }
    }
    return (float2)((float)bx, (float)by) / gsz * (float2)((float)OUT_W, (float)OUT_H);
}

inline float mv_code(float v) { return (clamp(round(v * 4.0f), -127.0f, 127.0f) + 128.0f) / 255.0f; }

__kernel void mctf_me3(__write_only image2d_t dst, unsigned int index, __read_only image2d_t cur@NB_ARGS@)
{
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    if (dsz.x < 2 * GW) { write_imagef(dst, loc, (float4)(0.5f, 0.5f, 0.0f, 1.0f)); return; }
    int comp = min(loc.x / GW, 1);
    int j = min(loc.y / GH, NB - 1);
    int2 b = (int2)(loc.x - comp * GW, loc.y - j * GH);
    float2 v = (float2)(0.0f);
    switch (j) {
@ME3_CASES@
    }
    write_imagef(dst, loc, (float4)(mv_code(comp ? v.y : v.x), 0.0f, 0.0f, 1.0f));
}
"""

_MCTF_ME2 = r"""
// Refinement at a finer scale (whatever size ``cur`` / ``nb`` have): half-pel search of +-1 px of
// that scale around the vector found so far, with a parabolic sub-pel fit.
inline float mv_code(float v) { return (clamp(round(v * 4.0f), -127.0f, 127.0f) + 128.0f) / 255.0f; }

inline float2 ref_block(__read_only image2d_t cur, __read_only image2d_t nb, __read_only image2d_t mvp,
                        int2 b, int j, int index, int off)
{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    const float2 gsz = (float2)((float)GW, (float)GH);
    const float2 osz = (float2)((float)OUT_W, (float)OUT_H);
    float2 uv = ((float2)((float)b.x, (float)b.y) + 0.5f) / gsz;
    int ok;
    float2 h = reproject(uv, index, off, &ok);
    float2 v0 = (float2)(read_imagef(mvp, nst, (int2)(b.x, j * GH + b.y)).x,
                         read_imagef(mvp, nst, (int2)(b.x + GW, j * GH + b.y)).x);
    v0 = (v0 * 255.0f - 128.0f) * 0.25f;
    if (!ok || h.x < 0.0f || h.x > 1.0f || h.y < 0.0f || h.y > 1.0f) return v0;
    float2 base = h + v0 / osz;
    int2 lsz = get_image_dim(cur);
    float2 ls = (float2)((float)lsz.x, (float)lsz.y);
    const int cw = 2 * T2 + 1;
    const int nw = 4 * T2 + 5;
    float c[(2 * T2 + 1) * (2 * T2 + 1)];
    float n[(4 * T2 + 5) * (4 * T2 + 5)];
    float cost[25];
    for (int y = 0; y < cw; y++)
        for (int x = 0; x < cw; x++)
            c[y * cw + x] = read_imagef(cur, lin, uv + (float2)((float)(x - T2), (float)(y - T2)) / ls).x;
    for (int y = 0; y < nw; y++)
        for (int x = 0; x < nw; x++)
            n[y * nw + x] = read_imagef(nb, lin, base + 0.5f * (float2)((float)(x - 2 * T2 - 2),
                                                                         (float)(y - 2 * T2 - 2)) / ls).x;
    float best = 1.0e9f;
    int bx = 2, by = 2;
    for (int cy = 0; cy < 5; cy++) {
        for (int cx = 0; cx < 5; cx++) {
            float s = ME_LAMBDA2 * (float)(abs(cx - 2) + abs(cy - 2));
            for (int y = 0; y < cw; y++)
                for (int x = 0; x < cw; x++)
                    s += fabs(c[y * cw + x] - n[(2 * y + cy) * nw + (2 * x + cx)]);
            cost[cy * 5 + cx] = s;
            if (s < best) { best = s; bx = cx; by = cy; }
        }
    }
    float dx = 0.0f, dy = 0.0f;
    if (bx > 0 && bx < 4) {
        float l = cost[by * 5 + bx - 1], r = cost[by * 5 + bx + 1];
        float den = l - 2.0f * best + r;
        if (den > 1.0e-6f) dx = clamp(0.5f * (l - r) / den, -0.5f, 0.5f);
    }
    if (by > 0 && by < 4) {
        float u = cost[(by - 1) * 5 + bx], d = cost[(by + 1) * 5 + bx];
        float den = u - 2.0f * best + d;
        if (den > 1.0e-6f) dy = clamp(0.5f * (u - d) / den, -0.5f, 0.5f);
    }
    float2 c2 = 0.5f * (float2)((float)(bx - 2) + dx, (float)(by - 2) + dy);
    return v0 + c2 / ls * osz;
}

__kernel void mctf_ref(__write_only image2d_t dst, unsigned int index, __read_only image2d_t cur@NB_ARGS@,
                       __read_only image2d_t mvp)
{
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    if (dsz.x < 2 * GW) { write_imagef(dst, loc, (float4)(0.5f, 0.5f, 0.0f, 1.0f)); return; }
    int comp = min(loc.x / GW, 1);
    int j = min(loc.y / GH, NB - 1);
    int2 b = (int2)(loc.x - comp * GW, loc.y - j * GH);
    float2 v = (float2)(0.0f);
    switch (j) {
@ME2_CASES@
    }
    write_imagef(dst, loc, (float4)(mv_code(comp ? v.y : v.x), 0.0f, 0.0f, 1.0f));
}
"""

_MCTF_MERGE = r"""
#define H1 @H1@
#define H0 @H0@
#define HC @HC@
#define SHADOW @SHADOW@
#define NS @NS@
#define NT @NT@
#define DEBUG_W @DEBUG_W@

// candidate positions around a pixel (px): in the frame itself, and around the motion-compensated
// position in each neighbouring frame (first entry: that position itself)
__constant float SP_OFF[NS * 2] = { @SP_OFF@ };
__constant float TP_OFF[NT * 2] = { @TP_OFF@ };

inline float4 cubic_w(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return (float4)(-0.5f * t3 + t2 - 0.5f * t, 1.5f * t3 - 2.5f * t2 + 1.0f,
                    -1.5f * t3 + 2.0f * t2 + 0.5f * t, 0.5f * t3 - 0.5f * t2);
}

// Catmull-Rom from 16 texels
inline float4 sample_cubic(__read_only image2d_t img, float2 uv, int2 ssz) {
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    float fx = uv.x * (float)ssz.x - 0.5f;
    float fy = uv.y * (float)ssz.y - 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    float4 wx = cubic_w(fx - (float)ix);
    float4 wy = cubic_w(fy - (float)iy);
    float4 acc = (float4)(0.0f);
    for (int j = 0; j < 4; j++) {
        int sy = clamp(iy + j - 1, 0, ssz.y - 1);
        float wj = (j == 0) ? wy.x : (j == 1 ? wy.y : (j == 2 ? wy.z : wy.w));
        float4 row = wx.x * read_imagef(img, nst, (int2)(clamp(ix - 1, 0, ssz.x - 1), sy))
                   + wx.y * read_imagef(img, nst, (int2)(clamp(ix, 0, ssz.x - 1), sy))
                   + wx.z * read_imagef(img, nst, (int2)(clamp(ix + 1, 0, ssz.x - 1), sy))
                   + wx.w * read_imagef(img, nst, (int2)(clamp(ix + 2, 0, ssz.x - 1), sy));
        acc += wj * row;
    }
    return acc;
}

// Motion beyond the camera's own, in working pixels, for neighbour j at uv
inline float2 motion_y(__read_only image2d_t mv, float2 uv, int j) {
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float gx = clamp(uv.x * (float)GW, 0.5f, (float)GW - 0.5f);
    float gy = clamp(uv.y * (float)GH, 0.5f, (float)GH - 0.5f) + (float)(j * GH);
    float vx = read_imagef(mv, lin, (float2)(gx / (float)(2 * GW), gy / (float)(NB * GH))).x;
    float vy = read_imagef(mv, lin, (float2)((gx + (float)GW) / (float)(2 * GW), gy / (float)(NB * GH))).x;
    return ((float2)(vx, vy) * 255.0f - 128.0f) * 0.25f;
}

inline float2 motion_uv(__read_only image2d_t mvc, float2 uv, int j) {
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float gx = clamp(uv.x * (float)GW, 0.5f, (float)GW - 0.5f);
    float gy = clamp(uv.y * (float)GH, 0.5f, (float)GH - 0.5f) + (float)(j * GH);
    float4 v = read_imagef(mvc, lin, (float2)(gx / (float)GW, gy / (float)(NB * GH)));
    return ((float2)(v.x, v.y) * 255.0f - 128.0f) * 0.25f;
}

// The pixel's neighbourhood on the half-size low-pass: itself and its four diagonal neighbours
inline void patch_get(__read_only image2d_t lo, float2 q, float2 lp, float4 *p) {
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    p[0] = read_imagef(lo, lin, q);
    p[1] = read_imagef(lo, lin, q + (float2)(-lp.x, -lp.y));
    p[2] = read_imagef(lo, lin, q + (float2)(lp.x, -lp.y));
    p[3] = read_imagef(lo, lin, q + (float2)(-lp.x, lp.y));
    p[4] = read_imagef(lo, lin, q + (float2)(lp.x, lp.y));
}

// mean squared luma difference of two neighbourhoods
inline float patch_dy(__read_only image2d_t lo, float2 q, float2 lp, const float4 *p0) {
    float4 p[5];
    patch_get(lo, q, lp, p);
    float d = p[0].x - p0[0].x;
    float s = 2.0f * d * d;
    d = p[1].x - p0[1].x; s += d * d;
    d = p[2].x - p0[2].x; s += d * d;
    d = p[3].x - p0[3].x; s += d * d;
    d = p[4].x - p0[4].x; s += d * d;
    return s / 6.0f;
}

inline float patch_dc(__read_only image2d_t lo, float2 q, float2 lp, const float4 *p0) {
    float4 p[5];
    patch_get(lo, q, lp, p);
    float2 d = (float2)(p[0].x - p0[0].x, p[0].y - p0[0].y);
    float s = 2.0f * dot(d, d);
    for (int i = 1; i < 5; i++) {
        d = (float2)(p[i].x - p0[i].x, p[i].y - p0[i].y);
        s += dot(d, d);
    }
    return s / 6.0f;
}

inline void frame_y(__read_only image2d_t nb, __read_only image2d_t lo, __read_only image2d_t mv, int j,
                    float2 uv, int2 dsz, int index, float c0, const float4 *p0, float ih1, float ih0, float fl,
                    float *acc, float *wsum)
{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int ok;
    float2 px = 1.0f / (float2)((float)dsz.x, (float)dsz.y);
    float2 p = reproject(uv, index, OFFS[j], &ok) + motion_y(mv, uv, j) * px;
    if (!ok || p.x < 3.0f * px.x || p.x > 1.0f - 3.0f * px.x || p.y < 3.0f * px.y || p.y > 1.0f - 3.0f * px.y) return;
    for (int i = 0; i < NT; i++) {
        float2 q = p + (float2)(TP_OFF[2 * i], TP_OFF[2 * i + 1]) * px;
        float cv = (i == 0) ? clamp(sample_cubic(nb, q, dsz).x, 0.0f, 1.0f) : read_imagef(nb, lin, q).x;
        float d = cv - c0;
        float w = GAIN[j] * exp(-max(patch_dy(lo, q, 2.0f * px, p0) - fl, 0.0f) * ih1 - d * d * ih0);
        *acc += w * cv;
        *wsum += w;
    }
}

inline void frame_uv(__read_only image2d_t nb, __read_only image2d_t lo, __read_only image2d_t mvc, int j,
                     float2 uv, int2 dsz, int index, const float4 *p0, float2 *acc, float *wsum)
{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int ok;
    float2 px = 1.0f / (float2)((float)dsz.x, (float)dsz.y);
    float2 p = reproject(uv, index, OFFS[j], &ok)
             + motion_uv(mvc, uv, j) / (float2)((float)OUT_W, (float)OUT_H);
    if (!ok || p.x < 2.0f * px.x || p.x > 1.0f - 2.0f * px.x || p.y < 2.0f * px.y || p.y > 1.0f - 2.0f * px.y) return;
    for (int i = 0; i < NT; i++) {
        float2 q = p + (float2)(TP_OFF[2 * i], TP_OFF[2 * i + 1]) * px;
        float4 cv = read_imagef(nb, lin, q);
        float w = GAIN[j] * exp(-patch_dc(lo, q, 2.0f * px, p0) / (HC * HC));
        *acc += w * (float2)(cv.x, cv.y);
        *wsum += w;
    }
}

// Spatio-temporal non-local means: every candidate (around the pixel in its own frame, around its
// motion-compensated position in the neighbouring frames) joins the average by how well its
// neighbourhood on the half-size low-pass matches the pixel's own -- compression ripple and mush
// average away, anything that differs (an edge, an object passing) is left out.
__kernel void mctf_merge(__write_only image2d_t dst, unsigned int index, __read_only image2d_t cur@NB_ARGS@,
                         __read_only image2d_t lc@LO_ARGS@,
                         __read_only image2d_t mv, __read_only image2d_t mvc)
{
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    float2 px = 1.0f / (float2)((float)dsz.x, (float)dsz.y);
    float2 uv = ((float2)((float)loc.x, (float)loc.y) + 0.5f) * px;
    float4 c = read_imagef(cur, nst, loc);
    float4 p0[5];
    patch_get(lc, uv, 2.0f * px, p0);
    if (dsz.x < OUT_W) {
        float2 acc = (float2)(c.x, c.y);
        float wsum = 1.0f;
        for (int i = 0; i < NS; i++) {
            float2 q = uv + (float2)(SP_OFF[2 * i], SP_OFF[2 * i + 1]) * px;
            float4 cv = read_imagef(cur, lin, q);
            float w = exp(-patch_dc(lc, q, 2.0f * px, p0) / (HC * HC));
            acc += w * (float2)(cv.x, cv.y);
            wsum += w;
        }
@UV_TAPS@
        acc /= wsum;
#if DEBUG_W
        acc = (float2)(0.5f);
#endif
        write_imagef(dst, loc, (float4)(acc.x, acc.y, 0.0f, 1.0f));
        return;
    }
    // stronger in the shadows, where the camera's encoder gave up first
    float yl = clamp((p0[0].x - 0.0627f) / 0.8588f, 0.0f, 1.0f);
    float h1 = H1 * (1.0f + SHADOW * (1.0f - yl) * (1.0f - yl));
    float ih1 = 1.0f / (h1 * h1);
    float ih0 = 1.0f / (H0 * H0 * (h1 / H1) * (h1 / H1));
    float fl = 0.16f * h1 * h1;
    float acc = c.x;
    float wsum = 1.0f;
    for (int i = 0; i < NS; i++) {
        float2 q = uv + (float2)(SP_OFF[2 * i], SP_OFF[2 * i + 1]) * px;
        float cv = read_imagef(cur, lin, q).x;
        float d = cv - c.x;
        float w = exp(-max(patch_dy(lc, q, 2.0f * px, p0) - fl, 0.0f) * ih1 - d * d * ih0);
        acc += w * cv;
        wsum += w;
    }
@Y_TAPS@
#if DEBUG_W
    acc = 0.0627f + 0.8588f * (wsum - 1.0f) / (float)(NS + NB * NT); wsum = 1.0f;
#endif
    write_imagef(dst, loc, (float4)(acc / wsum, 0.0f, 0.0f, 1.0f));
}
"""

# Second pass of "denoise": "auto".  The first pass gives a picture without most of the noise; compared
# there, two places show the same thing or they do not, and the noise has no say in it -- so the tolerance
# can be a quarter of the first pass' and edges and fine texture keep their contrast.
_MCTF_GUIDED = r"""
#define SPATIAL_W @SPATIAL_W@
inline float diff_y(__read_only image2d_t g, float2 q, float2 px, const float *p0) {
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float s = 0.0f;
    for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
            float d = read_imagef(g, lin, q + (float2)((float)i, (float)j) * px).x - p0[(j + 1) * 3 + i + 1];
            s += ((i | j) ? 1.0f : 2.0f) * d * d;
        }
    return s * 0.1f;
}
inline float diff_uv(__read_only image2d_t g, float2 q, float2 px, const float2 *p0) {
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    float s = 0.0f;
    for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
            float4 c = read_imagef(g, lin, q + (float2)((float)i, (float)j) * px);
            float2 d = (float2)(c.x, c.y) - p0[(j + 1) * 3 + i + 1];
            s += dot(d, d);
        }
    return s / 9.0f;
}
inline void near_y(__read_only image2d_t nb, __read_only image2d_t g, __read_only image2d_t mv, int j, float2 uv, int2 dsz,
                   int index, const float *p0, float ih, float *acc, float *wsum)
{
    int ok;
    float2 px = 1.0f / (float2)((float)dsz.x, (float)dsz.y);
    float2 p = reproject(uv, index, OFFS[j], &ok) + motion_y(mv, uv, j) * px;
    if (!ok || p.x < 3.0f * px.x || p.x > 1.0f - 3.0f * px.x || p.y < 3.0f * px.y || p.y > 1.0f - 3.0f * px.y) return;
    for (int i = 0; i < NT; i++) {
        float2 q = p + (float2)(TP_OFF[2 * i], TP_OFF[2 * i + 1]) * px;
        float w = GAIN[j] * exp(-diff_y(g, q, px, p0) * ih);
        if (w < 0.01f) continue;
        *acc += w * clamp(sample_cubic(nb, q, dsz).x, 0.0f, 1.0f);
        *wsum += w;
    }
}
inline void near_uv(__read_only image2d_t nb, __read_only image2d_t g, __read_only image2d_t mvc, int j, float2 uv, int2 dsz,
                    int index, const float2 *p0, float2 *acc, float *wsum)
{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int ok;
    float2 px = 1.0f / (float2)((float)dsz.x, (float)dsz.y);
    float2 p = reproject(uv, index, OFFS[j], &ok) + motion_uv(mvc, uv, j) / (float2)((float)OUT_W, (float)OUT_H);
    if (!ok || p.x < 2.0f * px.x || p.x > 1.0f - 2.0f * px.x || p.y < 2.0f * px.y || p.y > 1.0f - 2.0f * px.y) return;
    for (int i = 0; i < NT; i++) {
        float2 q = p + (float2)(TP_OFF[2 * i], TP_OFF[2 * i + 1]) * px;
        float4 cv = read_imagef(nb, lin, q);
        float w = GAIN[j] * exp(-diff_uv(g, q, px, p0) / (HC * HC));
        *acc += w * (float2)(cv.x, cv.y);
        *wsum += w;
    }
}

__kernel void mctf_guided(__write_only image2d_t dst, unsigned int index, __read_only image2d_t cur@NB_ARGS@,
                          __read_only image2d_t gc@G_ARGS@, __read_only image2d_t mv, __read_only image2d_t mvc)
{
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    float2 px = 1.0f / (float2)((float)dsz.x, (float)dsz.y);
    float2 uv = ((float2)((float)loc.x, (float)loc.y) + 0.5f) * px;
    float4 c = read_imagef(cur, nst, loc);
    if (dsz.x < OUT_W) {
        float2 p0[9];
        for (int k = 0; k < 9; k++) {
            float4 g = read_imagef(gc, nst, loc + (int2)(k % 3 - 1, k / 3 - 1));
            p0[k] = (float2)(g.x, g.y);
        }
        float2 acc = (float2)(c.x, c.y);
        float wsum = 1.0f;
        for (int i = 0; i < NS; i++) {
            float2 q = uv + (float2)(SP_OFF[2 * i], SP_OFF[2 * i + 1]) * px;
            float4 cv = read_imagef(cur, lin, q);
            float w = SPATIAL_W * exp(-diff_uv(gc, q, px, p0) / (HC * HC));
            acc += w * (float2)(cv.x, cv.y);
            wsum += w;
        }
@UV_TAPS@
        acc /= wsum;
        write_imagef(dst, loc, (float4)(acc.x, acc.y, 0.0f, 1.0f));
        return;
    }
    float p0[9];
    for (int k = 0; k < 9; k++) p0[k] = read_imagef(gc, nst, loc + (int2)(k % 3 - 1, k / 3 - 1)).x;
    float yl = clamp((p0[4] - 0.0627f) / 0.8588f, 0.0f, 1.0f);
    float h = H1 * (1.0f + SHADOW * (1.0f - yl) * (1.0f - yl));
    float ih = 1.0f / (h * h);
    float acc = c.x;
    float wsum = 1.0f;
    for (int i = 0; i < NS; i++) {
        float2 q = uv + (float2)(SP_OFF[2 * i], SP_OFF[2 * i + 1]) * px;
        float w = SPATIAL_W * exp(-diff_y(gc, q, px, p0) * ih);
        acc += w * read_imagef(cur, nst, loc + (int2)((int)SP_OFF[2 * i], (int)SP_OFF[2 * i + 1])).x;
        wsum += w;
    }
@Y_TAPS@
    write_imagef(dst, loc, (float4)(acc / wsum, 0.0f, 0.0f, 1.0f));
}
"""

_FINISH = r"""
#define OUT_W @OUT_W@
#define N_FRAMES @N_FRAMES@
#define BLACK @BLACK@
#define WHITE @WHITE@
#define INV_GAMMA @INV_GAMMA@
#define CONTRAST @CONTRAST@
#define SATURATION @SATURATION@
#define OFF_U @OFF_U@
#define OFF_V @OFF_V@
#define CLARITY @CLARITY@
#define SHARPEN @SHARPEN@
#define FADE_IN @FADE_IN@
#define FADE_OUT @FADE_OUT@
#define Y_LO 0.06274510f
#define Y_SPAN 0.85882353f
#define TONE @TONE@
@TONE_COMMON@
inline float fade_gain(unsigned int index) {
    float g = 1.0f;
    if (FADE_IN > 0.5f) g = min(g, ((float)index + 1.0f) / FADE_IN);
    if (FADE_OUT > 0.5f) g = min(g, ((float)N_FRAMES - (float)index) / FADE_OUT);
    g = clamp(g, 0.0f, 1.0f);
    return g * g * (3.0f - 2.0f * g);
}

inline float4 cubic_w(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return (float4)(-0.5f * t3 + t2 - 0.5f * t, 1.5f * t3 - 2.5f * t2 + 1.0f,
                    -1.5f * t3 + 2.0f * t2 + 0.5f * t, 0.5f * t3 - 0.5f * t2);
}

inline float4 sample_cubic(__read_only image2d_t img, float2 uv, int2 ssz) {
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    float fx = uv.x * (float)ssz.x - 0.5f;
    float fy = uv.y * (float)ssz.y - 0.5f;
    int ix = (int)floor(fx);
    int iy = (int)floor(fy);
    float4 wx = cubic_w(fx - (float)ix);
    float4 wy = cubic_w(fy - (float)iy);
    float4 acc = (float4)(0.0f);
    for (int j = 0; j < 4; j++) {
        int sy = clamp(iy + j - 1, 0, ssz.y - 1);
        float wj = (j == 0) ? wy.x : (j == 1 ? wy.y : (j == 2 ? wy.z : wy.w));
        float4 row = wx.x * read_imagef(img, nst, (int2)(clamp(ix - 1, 0, ssz.x - 1), sy))
                   + wx.y * read_imagef(img, nst, (int2)(clamp(ix, 0, ssz.x - 1), sy))
                   + wx.z * read_imagef(img, nst, (int2)(clamp(ix + 1, 0, ssz.x - 1), sy))
                   + wx.w * read_imagef(img, nst, (int2)(clamp(ix + 2, 0, ssz.x - 1), sy));
        acc += wj * row;
    }
    return acc;
}

// Delivery pass on limited-range video: the working picture ``src`` enlarged to the output size
// (Catmull-Rom), unsharp mask and local contrast on the luma, tone curve, saturation / white
// balance on the chroma, fades.  ``low`` is the 1/8-scale working picture; with the tone controls
// in use ``tone`` is the image written by ``tone_map`` (brightness of the surroundings in the top
// left quadrant of its luma plane, the chroma gain in its chroma planes).
__kernel void finish(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src,
                     __read_only image2d_t low@TONE_ARG@)
{
    const sampler_t lin = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    int2 ssz = get_image_dim(src);
    float g = fade_gain(index);
    float2 uv = ((float2)((float)loc.x, (float)loc.y) + 0.5f) / (float2)((float)dsz.x, (float)dsz.y);
    float4 c = clamp(sample_cubic(src, uv, ssz), 0.0f, 1.0f);
    if (dsz.x < OUT_W) {
#if TONE
        // the colour follows what the tone controls do to the brightness around this pixel
        float sat = SATURATION * exp2((read_imagef(tone, lin, uv).x - 0.50196078f) * TONE_GAIN_SPAN);
#else
        @SAT_CONST@float sat = SATURATION;
#endif
@VIBRANCE@        float u = 0.50196078f + ((c.x - 0.50196078f) * sat + OFF_U) * g;
        float v = 0.50196078f + ((c.y - 0.50196078f) * sat + OFF_V) * g;
        write_imagef(dst, loc, (float4)(clamp(u, 0.0f, 1.0f), clamp(v, 0.0f, 1.0f), 0.0f, 1.0f));
        return;
    }
    float2 sp = 1.0f / (float2)((float)ssz.x, (float)ssz.y);
    float y = c.x;
    if (SHARPEN > 0.0f) {
        // unsharp mask against a ~1 working-pixel blur, soft-limited so that edges do not ring
        float b = 0.125f * (read_imagef(src, lin, uv + (float2)(-1.0f, -1.0f) * sp).x + read_imagef(src, lin, uv + (float2)(1.0f, -1.0f) * sp).x
                          + read_imagef(src, lin, uv + (float2)(-1.0f, 1.0f) * sp).x + read_imagef(src, lin, uv + (float2)(1.0f, 1.0f) * sp).x)
                + 0.125f * (read_imagef(src, lin, uv + (float2)(-1.5f, 0.0f) * sp).x + read_imagef(src, lin, uv + (float2)(1.5f, 0.0f) * sp).x
                          + read_imagef(src, lin, uv + (float2)(0.0f, -1.5f) * sp).x + read_imagef(src, lin, uv + (float2)(0.0f, 1.5f) * sp).x);
        float d = c.x - b;
        y += SHARPEN * d / (1.0f + fabs(d) * 10.0f);
    }
    if (CLARITY > 0.0f) {
        int2 lsz = get_image_dim(low);
        float2 lp = 0.5f / (float2)((float)lsz.x, (float)lsz.y);
        float lo = 0.25f * (read_imagef(low, lin, uv + (float2)(-lp.x, -lp.y)).x + read_imagef(low, lin, uv + (float2)(lp.x, -lp.y)).x
                          + read_imagef(low, lin, uv + (float2)(-lp.x, lp.y)).x + read_imagef(low, lin, uv + (float2)(lp.x, lp.y)).x);
        float d = c.x - lo;
        y += CLARITY * d / (1.0f + fabs(d) * 6.0f);
    }
    float t = clamp((y - Y_LO) / Y_SPAN, 0.0f, 1.0f);
    t = clamp((t - BLACK) / (WHITE - BLACK), 0.0f, 1.0f);
#if TONE
    {
        // brightness of the surroundings, read smoothly (four bilinear taps half a texel apart)
        int2 tsz = get_image_dim(tone);
        float2 tt = 1.0f / (float2)((float)tsz.x, (float)tsz.y);
        float2 q = uv * 0.5f;
        float2 qlo = 0.5f * tt;
        float2 qhi = (float2)(0.5f, 0.5f) - 0.5f * tt;
        float m = 0.25f * (read_imagef(tone, lin, clamp(q + (float2)(-0.5f, -0.5f) * tt, qlo, qhi)).x
                         + read_imagef(tone, lin, clamp(q + (float2)(0.5f, -0.5f) * tt, qlo, qhi)).x
                         + read_imagef(tone, lin, clamp(q + (float2)(-0.5f, 0.5f) * tt, qlo, qhi)).x
                         + read_imagef(tone, lin, clamp(q + (float2)(0.5f, 0.5f) * tt, qlo, qhi)).x);
        t = pow(t, tone_exp(m));
    }
#endif
    t = pow(t, INV_GAMMA);
    // S-curve around mid grey, end points fixed
    float s = t * t * (3.0f - 2.0f * t);
    t = mix(t, s, CONTRAST);
@TOE@    write_imagef(dst, loc, (float4)(Y_LO + Y_SPAN * t * g, 0.0f, 0.0f, 1.0f));
}
"""

# vibrance (chroma pass): the less colour a pixel has the more it gains; hues of skin gain a third
_VIBRANCE = r"""        {
            float2 q = (float2)(c.x, c.y) - 0.50196078f;
            float k = 1.0f - clamp(length(q) / @FULL@, 0.0f, 1.0f);
            float d = fabs(atan2(q.y, q.x) - 2.15f) / 0.45f;       // 123 deg: skin, light or dark
            sat *= 1.0f + @VIB@ * k * k * (1.0f - 0.65f * exp(-d * d));
        }
"""
# black point (luma pass): a toe that moves black by BLACKPOINT_TOE and has died out by a third grey
_TOE = r"""    {
        float r = 1.0f - t, r2 = r * r;
        t = clamp(t - @TOE@ * r2 * r2 * r2, 0.0f, 1.0f);
    }
"""

_TONE_COMMON = r"""
#define SHADOWS @SHADOWS@
#define HIGHLIGHTS @HIGHLIGHTS@
#define TONE_GAIN_SPAN @GAIN_SPAN@

// Luma code -> 0..1 between the black and the white point
inline float tone_norm(float y) {
    float t = clamp((y - Y_LO) / Y_SPAN, 0.0f, 1.0f);
    return clamp((t - BLACK) / (WHITE - BLACK), 0.0f, 1.0f);
}

// Exponent the shadow / highlight controls give a pixel whose surroundings have the brightness
// ``m`` (0..1): below 1 in dark areas when the shadows are opened, above 1 in bright ones when
// the highlights are pulled down.  Black and white themselves stay where they are.
inline float tone_exp(float m) {
    float ws = clamp(1.0f - m / 0.55f, 0.0f, 1.0f);
    float wh = clamp((m - 0.45f) / 0.55f, 0.0f, 1.0f);
    return exp2(-(SHADOWS * ws * ws + HIGHLIGHTS * wh * wh));
}
"""

_TONE = r"""
#define BLACK @BLACK@
#define WHITE @WHITE@
#define Y_LO 0.06274510f
#define Y_SPAN 0.85882353f
#define LW @LW@
#define LH @LH@
#define BRIGHT_EXP @BRIGHT_EXP@
#define TONE_RANGE @RANGE@
#define CHROMA_FOLLOW @FOLLOW@
@TONE_COMMON@
// Tone mask and chroma gain for the finishing kernel, at the scale of the low-pass picture ``low``
// (LW x LH).  The output is 2 LW x 2 LH; its luma plane holds
//   left half  (top):  m, the brightness of each pixel's surroundings -- the much wider low-pass
//                      ``wide``, enlarged with weights that fall off across a brightness edge (joint
//                      bilateral upsampling against ``low``), so a dark slope next to a bright sky
//                      is judged by the slope and not by a mixture of both: no wide halo;
//   right half (top):  how much the colour should follow, 128 + 255 * log2(gain) / TONE_GAIN_SPAN.
// The chroma pass of ``finish`` cannot read a luma plane, so the right half is copied into the
// chroma planes on the CPU (the image is tiny).
__kernel void tone_map(__write_only image2d_t dst, unsigned int index, __read_only image2d_t low,
                       __read_only image2d_t wide)
{
    const sampler_t nst = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    int2 loc = (int2)(get_global_id(0), get_global_id(1));
    int2 dsz = get_image_dim(dst);
    if (loc.x >= dsz.x || loc.y >= dsz.y) return;
    if (dsz.x < 2 * LW || loc.y >= LH) {
        write_imagef(dst, loc, (float4)(0.50196078f, 0.50196078f, 0.0f, 1.0f));
        return;
    }
    int2 p = (int2)(loc.x < LW ? loc.x : loc.x - LW, loc.y);
    float t8 = tone_norm(read_imagef(low, nst, p).x);
    int2 wsz = get_image_dim(wide);
    float2 wp = ((float2)((float)p.x, (float)p.y) + 0.5f) / (float2)((float)LW, (float)LH)
              * (float2)((float)wsz.x, (float)wsz.y) - 0.5f;
    float2 fl = floor(wp);
    float2 fr = wp - fl;
    int2 b = (int2)((int)fl.x, (int)fl.y);
    float bx[4], by[4];
    bx[0] = (1.0f - fr.x) * (1.0f - fr.x) * (1.0f - fr.x) / 6.0f;
    bx[1] = (3.0f * fr.x * fr.x * fr.x - 6.0f * fr.x * fr.x + 4.0f) / 6.0f;
    bx[2] = (-3.0f * fr.x * fr.x * fr.x + 3.0f * fr.x * fr.x + 3.0f * fr.x + 1.0f) / 6.0f;
    bx[3] = fr.x * fr.x * fr.x / 6.0f;
    by[0] = (1.0f - fr.y) * (1.0f - fr.y) * (1.0f - fr.y) / 6.0f;
    by[1] = (3.0f * fr.y * fr.y * fr.y - 6.0f * fr.y * fr.y + 4.0f) / 6.0f;
    by[2] = (-3.0f * fr.y * fr.y * fr.y + 3.0f * fr.y * fr.y + 3.0f * fr.y + 1.0f) / 6.0f;
    by[3] = fr.y * fr.y * fr.y / 6.0f;
    float acc = 0.0f, wsum = 0.0f;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            int2 q = clamp(b + (int2)(i - 1, j - 1), (int2)(0, 0), wsz - 1);
            float v = tone_norm(read_imagef(wide, nst, q).x);
            float d = (v - t8) / TONE_RANGE;
            float w = bx[i] * by[j] * (exp(-d * d) + 0.02f);
            acc += w * v;
            wsum += w;
        }
    }
    float m = acc / wsum;
    if (loc.x < LW) {
        write_imagef(dst, loc, (float4)(m, 0.0f, 0.0f, 1.0f));
        return;
    }
    // luma goes t -> t^e (shadows / highlights, then brightness); the chroma follows part of the way
    float e = tone_exp(m) * BRIGHT_EXP;
    float lg = clamp(CHROMA_FOLLOW * (e - 1.0f) * log2(max(t8, 0.04f)), -1.6f, 1.6f);
    write_imagef(dst, loc, (float4)(0.50196078f + lg / TONE_GAIN_SPAN, 0.0f, 0.0f, 1.0f));
}
"""


def low_sizes(w: int, h: int) -> list[tuple[int, int]]:
    """Sizes of the halvings that take a ``w`` x ``h`` picture to the low-pass picture clarity and
    the tone mask work against (~``LOW_TARGET`` px on the long side: three halvings at 4K, two at
    1080p), so that a look means the same at every delivery size."""
    n = min(4, max(1, round(math.log2(max(w, h) / LOW_TARGET))))
    return [(max(2, even(w >> k)), max(2, even(h >> k))) for k in range(1, n + 1)]


def _world_rows(world_mats) -> str:
    return ",\n".join(", ".join(f"{v:.8f}f" for v in row) for row in world_mats)


def mctf_graph(
    td: Path,
    *,
    w: int,
    h: int,
    out_w: int,
    out_h: int,
    n_frames: int,
    norm_ts: str,
    world_mats: list[tuple[float, ...]] | None,
    fin: Finish,
    fps: float,
    curve: float = 0.0,
    src: str = "st",
    out: str = "fin",
) -> list[str]:
    """Filter-graph lines that take the stitched OpenCL stream ``[src]`` (``w`` x ``h``, exactly
    ``n_frames`` frames, PTS 0, 1, 2, ...) to ``[out]`` (``out_w`` x ``out_h``): clean-up, then the
    finishing kernel.  ``world_mats`` holds, per frame, the 3x3 view->world rotation and half the
    image-plane width of the view, whose projection is ``curve`` (see ``stitch.VIEW_DIR_CL``).
    """
    lines: list[str] = []
    gw, gh = even(w // 8), even(h // 8)
    l1 = (even(w // 2), even(h // 2))
    l2 = (even(w // 4), even(h // 4))
    radius = max(0, int(fin.denoise))
    need_low = fin.clarity > 0.0 or fin.tone
    cur = src

    def sub(text: str, table: dict[str, str]) -> str:
        for k, v in table.items():
            text = text.replace(f"@{k}@", v)
        return text

    def shift(k: int) -> str:
        parts = []
        if k > 0:
            parts.append(f"tpad=stop={k}:stop_mode=clone")
        if k < 0:
            parts.append(f"tpad=start={-k}:start_mode=clone")
        first = max(k, 0)
        parts.append(f"trim=start_frame={first}:end_frame={first + n_frames}")
        parts.append(norm_ts)
        return ",".join(parts)

    dn_path = td / "mctf_dn.cl"
    dn = lambda size: f"program_opencl=source={dn_path}:kernel=mctf_dn:inputs=1:size={size[0]}x{size[1]}"   # noqa: E731
    low_label = None
    deep = fin.bits == 10
    head = P010_CL if deep else ""
    fps_q = Fraction(fps).limit_denominator(1001)
    rate = f"{fps_q.numerator}/{fps_q.denominator}"

    def dn_first(src_label: str, size, tag: str) -> str:
        """The first halving of the picture: an 8-bit one, also of a 10-bit picture."""
        if not deep:
            return f"[{src_label}]{dn(size)}"
        path = td / "mctf_dn10.cl"
        path.write_text(head + _MCTF_DN.replace("__read_only image2d_t src", "__read_only image2d_t nv, __read_only image2d_t src", 1))
        lines.append(f"color=c=black:s=16x16:r={rate},trim=end_frame={n_frames},settb=expr={fps_q.denominator}/{fps_q.numerator},"
                     f"setpts=N,format=nv12,hwupload[{tag}]")
        return f"[{tag}][{src_label}]program_opencl=source={path}:kernel=mctf_dn:inputs=2:size={size[0]}x{size[1]}"

    if radius > 0:
        dn_path.write_text(_MCTF_DN)
        offs = [k for k in range(-radius, radius + 1) if k != 0]
        nb = len(offs)
        k_s = max(0.1, fin.strength)
        header = sub(_MCTF_HEADER, {
            "OUT_W": str(w), "OUT_H": str(h), "GW": str(gw), "GH": str(gh), "NB": str(nb),
            "N_VIEW": str(len(world_mats) if world_mats else 0),
            "VIEW_CURVED": "1" if curve > 0.0 else "0", "VIEW_CURVE": f"{max(0.0, curve):.6f}",
            "VIEW_DIR": VIEW_DIR_CL,
            "OFFS": ", ".join(str(k) for k in offs),
            "GAINS": ", ".join(f"{MCTF_FALLOFF ** (abs(k) - 1):.4f}f" for k in offs),
            "WM": _world_rows(world_mats) if world_mats else "",
        })
        nb_args = "".join(f", __read_only image2d_t n{i}" for i in range(nb))
        lo_args = "".join(f", __read_only image2d_t l{i}" for i in range(nb))
        flat = lambda pts: ", ".join(f"{x:.4f}f, {y:.4f}f" for x, y in pts)     # noqa: E731
        me3_path = td / "mctf_me3.cl"
        me3_path.write_text(header + sub(_MCTF_ME3, {
            "NB_ARGS": nb_args,
            "ME3_CASES": "\n".join(
                f"    case {i}: v = me3_block(cur, n{i}, b, (int)index, OFFS[{i}]); break;" for i in range(nb)),
        }))
        ref_path = td / "mctf_ref.cl"
        ref_path.write_text(header + sub(_MCTF_ME2, {
            "NB_ARGS": nb_args,
            "ME2_CASES": "\n".join(
                f"    case {i}: v = ref_block(cur, n{i}, mvp, b, {i}, (int)index, OFFS[{i}]); break;"
                for i in range(nb)),
        }))
        merge_path = td / "mctf_merge.cl"
        merge_path.write_text(head + header + sub(_MCTF_MERGE, {
            "H1": f"{MCTF_H_LUMA * k_s:.6f}f", "H0": f"{MCTF_H_LUMA * MCTF_H_PIXEL * k_s:.6f}f",
            "HC": f"{MCTF_H_CHROMA * k_s:.6f}f", "SHADOW": f"{MCTF_SHADOW:.4f}f",
            "NS": str(len(MCTF_SPATIAL)), "NT": str(len(MCTF_TEMPORAL)),
            "SP_OFF": flat(MCTF_SPATIAL), "TP_OFF": flat(MCTF_TEMPORAL),
            "DEBUG_W": "1" if os.environ.get("LOOK360_MCTF_DEBUG") == "weights" else "0",
            "NB_ARGS": nb_args, "LO_ARGS": lo_args,
            "Y_TAPS": "\n".join(
                f"    frame_y(n{i}, l{i}, mv, {i}, uv, dsz, (int)index, c.x, p0, ih1, ih0, fl, &acc, &wsum);"
                for i in range(nb)),
            "UV_TAPS": "\n".join(
                f"        frame_uv(n{i}, l{i}, mvc, {i}, uv, dsz, (int)index, p0, &acc, &wsum);"
                for i in range(nb)),
        }))
        labels = lambda p: "".join(f"[{p}{i}]" for i in range(nb))                                            # noqa: E731
        two = fin.guided
        lines.append(f"[{cur}]split={4 if two else 3}[mc_c][mc_n][mc_p]" + ("[mc_c2]" if two else ""))
        lines.append(f"{dn_first('mc_p', l1, 'nv_a')},split=2[mc_l1][mc_l1b]")
        lines.append(f"[mc_l1b]{dn(l2)},split=2[mc_l2][mc_l2b]")
        lines.append(f"[mc_l2b]{dn((gw, gh))},split={nb + 1 + (1 if need_low else 0)}[mc_l3c]{labels('mc_l3s')}"
                     + ("[mc_low]" if need_low else ""))
        # the half-size low-pass feeds both the motion refinement and the neighbourhood matching
        lines.append(f"[mc_l1]split={2 * nb + 2}[mc_l1c][mc_l1d]{labels('mc_l1s')}{labels('mc_l1t')}")
        lines.append(f"[mc_l2]split={nb + 1}[mc_l2c]{labels('mc_l2s')}")
        lines.append(f"[mc_n]split={nb}{labels('mc_fs')}")
        for i, k in enumerate(offs):
            lines.append(f"[mc_fs{i}]{shift(k)}" + (f",split=2[mc_f{i}][mc_e{i}]" if two else f"[mc_f{i}]"))
            lines.append(f"[mc_l1s{i}]{shift(k)}[mc_h{i}]")
            lines.append(f"[mc_l1t{i}]{shift(k)}[mc_p{i}]")
            lines.append(f"[mc_l2s{i}]{shift(k)}[mc_m{i}]")
            lines.append(f"[mc_l3s{i}]{shift(k)}[mc_g{i}]")
        mv_size = f"{2 * gw}x{nb * gh}"
        lines.append(f"[mc_l3c]{labels('mc_g')}program_opencl=source={me3_path}:kernel=mctf_me3"
                     f":inputs={nb + 1}:size={mv_size}[mc_mv3]")
        lines.append(f"[mc_l2c]{labels('mc_m')}[mc_mv3]program_opencl=source={ref_path}:kernel=mctf_ref"
                     f":inputs={nb + 2}:size={mv_size}[mc_mv2]")
        lines.append(f"[mc_l1c]{labels('mc_h')}[mc_mv2]program_opencl=source={ref_path}:kernel=mctf_ref"
                     f":inputs={nb + 2}:size={mv_size},split=2[mc_mv][mc_mvd]")
        # Plane bridge: the vectors live in a luma plane; the chroma pass can only read chroma
        # planes, so repack them (x -> U, y -> V) on the CPU -- the image is tiny.
        lines.append("[mc_mvd]hwdownload,format=nv12,extractplanes=y,split=3[mc_by][mc_bu][mc_bv]")
        lines.append(f"[mc_by]pad={2 * gw}:{2 * nb * gh}:0:0[mc_py]")
        lines.append(f"[mc_bu]crop={gw}:{nb * gh}:0:0[mc_pu]")
        lines.append(f"[mc_bv]crop={gw}:{nb * gh}:{gw}:0[mc_pv]")
        lines.append("[mc_py][mc_pu][mc_pv]mergeplanes=0x001020:yuv420p,format=nv12,hwupload"
                     + (",split=2[mc_mvc][mc_mvc2]" if two else "[mc_mvc]"))
        if two:
            assert lines[-6].endswith("split=2[mc_mv][mc_mvd]")
            lines[-6] = lines[-6].replace("split=2[mc_mv][mc_mvd]", "split=3[mc_mv][mc_mvd][mc_mv2nd]")
        lines.append(f"[mc_c]{labels('mc_f')}[mc_l1d]{labels('mc_p')}[mc_mv][mc_mvc]program_opencl="
                     f"source={merge_path}:kernel=mctf_merge:inputs={2 * nb + 4}:size={w}x{h}[mc_out]")
        cur = "mc_out"
        if two:
            # second pass: the first one's result tells which candidates show the same thing; what is
            # averaged are the pictures as they were shot
            g_path = td / "mctf_guided.cl"
            g_path.write_text(head + header + sub(_MCTF_MERGE.split("// Motion beyond")[0] + "// Motion beyond"
                                                  + _MCTF_MERGE.split("// Motion beyond")[1].split("// The pixel's neigh")[0]
                                                  + _MCTF_GUIDED, {
                "H1": f"{GUIDED_H * k_s:.6f}f", "H0": "0.0f", "HC": f"{GUIDED_HC * k_s:.6f}f",
                "SHADOW": f"{MCTF_SHADOW:.4f}f", "DEBUG_W": "0",
                "NS": str(len(GUIDED_SPATIAL)), "NT": str(len(GUIDED_TEMPORAL)),
                "SP_OFF": flat(GUIDED_SPATIAL), "TP_OFF": flat(GUIDED_TEMPORAL),
                "SPATIAL_W": f"{GUIDED_SPATIAL_W:.4f}f",
                "NB_ARGS": nb_args, "G_ARGS": "".join(f", __read_only image2d_t g{i}" for i in range(nb)),
                "Y_TAPS": "\n".join(f"    near_y(n{i}, g{i}, mv, {i}, uv, dsz, (int)index, p0, ih, &acc, &wsum);" for i in range(nb)),
                "UV_TAPS": "\n".join(f"        near_uv(n{i}, g{i}, mvc, {i}, uv, dsz, (int)index, p0, &acc, &wsum);"
                                     for i in range(nb)),
            }))
            lines[-1] = lines[-1][:-len("[mc_out]")] + f",split={nb + 1}[mc_g0c]{labels('mc_gs')}"
            for i, k in enumerate(offs):
                lines.append(f"[mc_gs{i}]{shift(k)}[mc_gd{i}]")
            lines.append(f"[mc_c2]{labels('mc_e')}[mc_g0c]{labels('mc_gd')}[mc_mv2nd][mc_mvc2]program_opencl="
                         f"source={g_path}:kernel=mctf_guided:inputs={2 * nb + 4}:size={w}x{h}[mc_out]")
        low_label = "mc_low" if need_low else None

    if fin.grades or (out_w, out_h) != (w, h):
        low_size = (gw, gh)
        if need_low and low_label is None:
            dn_path.write_text(_MCTF_DN)
            sizes = low_sizes(w, h)
            lines.append(f"[{cur}]split=2[fi_c][fi_p]")
            lines.append(",".join([dn_first("fi_p", sizes[0], "nv_b")] + [dn(sz) for sz in sizes[1:]]) + "[fi_low]")
            cur, low_label, low_size = "fi_c", "fi_low", sizes[-1]
        bright_exp = 2.0 ** (-fin.brightness)
        inv_gamma = 1.0 / max(0.1, fin.gamma)
        if fin.brightness != 0.0:
            inv_gamma *= bright_exp
        tone_common = sub(_TONE_COMMON, {
            "SHADOWS": f"{fin.shadows:.6f}f", "HIGHLIGHTS": f"{fin.highlights:.6f}f",
            "GAIN_SPAN": f"{TONE_GAIN_SPAN:.4f}f"})
        tone_label = None
        if fin.tone:
            # tone mask + chroma gain at the low-pass scale; the gain reaches the chroma pass through
            # the plane bridge (as the motion vectors of the clean-up do)
            lw, lh = low_size
            tone_path = td / "tone.cl"
            tone_path.write_text(sub(_TONE, {
                "TONE_COMMON": tone_common, "BLACK": f"{fin.black:.6f}f", "WHITE": f"{fin.white:.6f}f",
                "LW": str(lw), "LH": str(lh), "BRIGHT_EXP": f"{bright_exp:.6f}f",
                "RANGE": f"{TONE_RANGE:.4f}f", "FOLLOW": f"{TONE_CHROMA_FOLLOW:.4f}f"}))
            wide, sz = [], low_size
            for _ in range(TONE_WIDE_LEVELS):
                sz = (max(2, even(sz[0] // 2)), max(2, even(sz[1] // 2)))
                wide.append(dn(sz))
            lines.append(f"[{low_label}]split=3[fi_la][fi_lb][fi_lc]")
            lines.append(f"[fi_lc]{','.join(wide)}[fi_wide]")
            lines.append(f"[fi_lb][fi_wide]program_opencl=source={tone_path}:kernel=tone_map:inputs=2"
                         f":size={2 * lw}x{2 * lh},hwdownload,format=nv12,extractplanes=y,split=2[fi_ty][fi_tg]")
            lines.append(f"[fi_tg]crop={lw}:{lh}:{lw}:0,split=2[fi_tu][fi_tv]")
            lines.append("[fi_ty][fi_tu][fi_tv]mergeplanes=0x001020:yuv420p,format=nv12,hwupload[fi_tone]")
            low_label, tone_label = "fi_la", "fi_tone"
        fin_path = td / "finish.cl"
        fin_path.write_text(head + sub(_FINISH, {
            "OUT_W": str(out_w), "N_FRAMES": str(n_frames),
            "TONE": "1" if tone_label else "0", "TONE_COMMON": tone_common if tone_label else "",
            "TONE_ARG": ", __read_only image2d_t tone" if tone_label else "",
            "BLACK": f"{fin.black:.6f}f", "WHITE": f"{fin.white:.6f}f",
            "INV_GAMMA": f"{inv_gamma:.6f}f", "CONTRAST": f"{fin.contrast:.6f}f",
            "SATURATION": f"{fin.saturation:.6f}f",
            "VIBRANCE": sub(_VIBRANCE, {"FULL": f"{VIBRANCE_FULL:.4f}f", "VIB": f"({fin.vibrance:.6f}f)"}) if fin.vibrance else "",
            "SAT_CONST": "" if fin.vibrance else "const ",
            "TOE": _TOE.replace("@TOE@", f"({BLACKPOINT_TOE * fin.blackpoint:.6f}f)") if fin.blackpoint else "",
            # warmer = less blue (U down), more red (V up); tint + = magenta (U and V up)
            "OFF_U": f"{(-fin.warmth + 0.5 * fin.tint) / 255.0:.6f}f",
            "OFF_V": f"{(0.8 * fin.warmth + 0.5 * fin.tint) / 255.0:.6f}f",
            "CLARITY": f"{fin.clarity:.6f}f", "SHARPEN": f"{fin.sharpen:.6f}f",
            "FADE_IN": f"{fin.fade_in * fps:.3f}f", "FADE_OUT": f"{fin.fade_out * fps:.3f}f",
        }))
        if low_label is None:
            # the kernel signature wants a second image; feed it the picture itself (unused)
            lines.append(f"[{cur}]split=2[fi_a][fi_b]")
            cur, low_label = "fi_a", "fi_b"
        ins = f"[{cur}][{low_label}]" + (f"[{tone_label}]" if tone_label else "")
        lines.append(f"{ins}program_opencl=source={fin_path}:kernel=finish:inputs={3 if tone_label else 2}"
                     f":size={out_w}x{out_h}[{out}]")
    elif lines:
        # hand the last stage's output over under the requested label (a pass-through filter here
        # would stop a following reverse hwmap from supplying that stage's frames)
        assert lines[-1].endswith(f"[{cur}]")
        lines[-1] = lines[-1][: -len(cur) - 2] + f"[{out}]"
    else:
        lines.append(f"[{cur}]null[{out}]")
    return lines
