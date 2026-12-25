"""Lens guards of the X4, X4 Air, X5 and X6. Resolve once per source, before alignment, flow or pixel sampling."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

from .calib import DualCalib, _fields, _make_model_lens, seam_evidence
from .media import inspect
from .util import LookError

GUARD_MODES = ("auto", "bare", "standard", "premium", "mixed", "legacy")
_X4, _AIR, _X5, _X6 = "Insta360 X4", "Insta360 X4 Air", "Insta360 X5", "Insta360 X6"

# V6 lens family -> (bare lens type, xi, protected type -> mode). The two
# numbered fields come from DIFFERENT enums in Record 0x0101.
_FAMILY = {_X4: (71, 1.94817, {107: "standard", 106: "premium", 108: "mixed"}),
           _AIR: (131, 2.31494, {140: "standard"}),
           _X5: (113, 2.0, {115: "standard"}),
           _X6: (193, 2.45543, {197: "standard"})}
_STATE = {0: "bare", 4: "standard", 5: "premium", 6: "mixed"}     # offset_states, 68
_DETECTED = {1: "standard", 2: "premium", 3: "bare", 4: "mixed"}  # guard_detected_type, 104
# An ND filter on the X5 has the optics of its guard (the SDK gives both lens type 115). Its automatic choice
# wants both tags to name the same filter; on the X6 it keeps the bare lens whatever they say.
_X5_ND = {(7, 5): "ND16", (8, 6): "ND32", (9, 7): "ND64"}  # (68, 104)

# Measured on MediaSDK 3.2.0 by independently varying the focal length and k1..4.
# For each profile: radial coefficients (k1..4, on the X6 k5 as well) and weights for the focal conversion.
# f' = sqrt(fx*fy) * dot(weights, [1,k1,k2,k3,k4]). These are fits for
# the specified xi and lens family, not absolute focal lengths for one unit.
_PROFILES = {
    (_X4, "standard"): ((0.74734974, -2.69539022, 13.80481148, -27.48301506),
                       (0.92335365, 0.18207709, 0.04181024, 0.01033231, 0.00266684)),
    (_X4, "premium"): ((0.73777938, -2.77004290, 14.11492825, -28.16317558),
                      (0.92834428, 0.18306348, 0.04203629, 0.01038812, 0.00268125)),
    (_X4, "mixed"): ((0.74456936, -2.75789237, 14.14045238, -28.19504929),
                    (0.92559570, 0.18252069, 0.04191182, 0.01035738, 0.00267331)),
    (_AIR, "standard"): ((1.12133503, -4.04936361, 17.34099388, -35.07600784),
                        (0.92056173, 0.12892276, 0.02078680, 0.00358594, 0.00064380)),
    (_X5, "standard"): ((0.27012271, 1.21388960, 1.57266879, -10.02050400),
                       (0.93787666, 0.17598164, 0.03836906, 0.00899010, 0.00219800)),
    (_X6, "standard"): ((1.25227082, 4.33820200, -85.27257538, 578.84997559, -1330.51074219),
                       (0.84580815, 0.14028622, 0.02326820, 0.00385928, 0.00064010)),
}
_PROTECTED_XI = {_AIR: 2.314935, _X6: 2.455428}
_ONE_PROFILE = (_AIR, _X5, _X6)  # both guard settings of the SDK resolve to the same lens type


def guard_mode(value: str) -> str:
    if value not in GUARD_MODES:
        raise LookError(f"invalid lens_guard {value!r}, choose from {', '.join(GUARD_MODES)}")
    return value


def _v6(value) -> list[list[float]] | None:
    if not isinstance(value, bytes):
        return None
    parts = value.split(b"_")
    if len(parts) != 56 or parts[0] != b"2" or parts[-1] != b"394240":
        return None
    try:
        numbers = [float(s) for s in parts[1:-1]]
    except ValueError:
        return None
    if not all(math.isfinite(x) for x in numbers):
        return None
    return [numbers[:27], numbers[27:]]


def _optics(rows, crop, camera, old, mode, reason, *, converted=False):
    lenses = []
    for row, center in zip(rows, (0.25, 0.75)):
        v = row.copy()
        if mode != "bare" and not converted:
            radial, weights = _PROFILES[camera, mode]
            if v[1] <= 0 or v[2] <= 0:
                return None
            scale = weights[0] + sum(a * b for a, b in zip(weights[1:], v[11:15]))
            v[1] = v[2] = math.sqrt(v[1] * v[2]) * scale
            v[11:11 + len(radial)] = radial
            v[0] = _PROTECTED_XI.get(camera, v[0])
        lens = _make_model_lens(v, center, 5, 16, crop)
        if lens is None:
            return None
        lenses.append(lens)
    return DualCalib(lenses[1], lenses[0], abs(rows[1][10] - rows[0][10]), crop, camera, old, mode, reason)


def resolve(path: Path, data: bytes, crop: float | None, camera: str, old: DualCalib | None,
            requested: str) -> DualCalib | None:
    """None means keep the pre-guard calibration. A forced mode must never silently fall back."""
    auto = requested == "auto"

    def unsupported():
        if not auto:
            raise LookError(f"{path.name} has no supported X4/X4 Air/X5/X6 V6 calibration for {requested} lens guards")
        return None

    if camera not in _FAMILY or crop is None:
        return unsupported()
    try:
        fields = dict(_fields(data))
    except IndexError:
        return unsupported()
    family, xi, protected = _FAMILY[camera]
    current, original = _v6(fields.get(111)), _v6(fields.get(112))
    rows = current or original
    if not rows or rows[0][-1] != rows[1][-1]:
        return unsupported()
    already = protected.get(rows[0][-1])
    state, detected = fields.get(68), fields.get(104, 0)
    if auto:
        if already:
            return _optics(rows, crop, camera, old, already, "embedded guard calibration", converted=True)
        nd = _X5_ND.get((state, detected)) if camera == _X5 else None
        if not nd and (state not in (*_STATE, None) or detected not in (*_DETECTED, 0)):
            return None  # dive cases, other ND filters and unknown accessories
        mode = "standard" if nd else _DETECTED.get(detected) or _STATE.get(state)
        reason = f"{nd} filter" if nd else f"guard detection {detected}" if detected else f"offset state {state}"
        if mode is None:
            reason = "no guard tag"
        # Unknown material has its own intermediate profile in the SDK.
        mode = mode or "mixed"
    else:
        mode, reason = requested, "manual"
    if camera in _ONE_PROFILE and mode != "bare":
        mode = "standard"
    if already:
        if mode == already:
            return _optics(rows, crop, camera, old, mode, reason, converted=True) or unsupported()
        rows = original
    if not rows or any(v[-1] != family or abs(v[0] - xi) > 0.00001 for v in rows):
        return unsupported()
    candidate = _optics(rows, crop, camera, old, mode, reason)
    if candidate is None:
        return unsupported()
    if not auto or mode == "bare":
        return candidate
    # A close subject needs positive parallax. A large *negative* shift
    # repeated across frames means the proposed guard magnifies too much.
    # Use the same measurement the seam solver will need, never switch in-shot.
    shift, count, times = None, 0, 0
    photo = path.suffix.lower() == ".insp"
    if photo or path.suffix.lower() in (".insv", ".lrv"):
        try:
            info = inspect(path, kind="dfisheye" if photo else None)
            if info.kind in ("dfisheye", "dual2"):
                shift, count, times = seam_evidence(info, candidate)
        except (LookError, OSError):
            pass
    # A still has only one observation per direction, so demand broad spatial support.
    reliable = count >= 16 if photo else count >= 20 and times >= 3
    if shift is not None and reliable:
        deg = math.degrees(shift)
        reason += f", {deg:+.2f} deg with {mode} ({count} matches)"
        if deg < -0.8:
            return _optics(rows, crop, camera, old, "bare", reason)
        if state is None and not detected and abs(deg) > 0.6:
            return None  # only nearby subjects, cannot infer an untagged guard
    elif state is None and not detected:
        return None
    else:
        reason += ", insufficient seam evidence"
    return replace(candidate, guard_reason=reason)
