"""Small shared helpers: ffmpeg runners, ffprobe, time parsing, encoder detection."""
from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


class LookError(RuntimeError):
    """A user-facing error (bad input, unsupported file, ffmpeg failure)."""


def die(msg: str, code: int = 2):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


# What ffmpeg writes when a decoder gave frames up; it may still end with success, frames short or no file at all
# (or could not hand them to the kernels: then the two lenses go on with frames of different moments).
DECODE_ERRORS = ("Failed to sync surface", "Error while processing the decoded data",
                 "Error processing packet in decoder", "Decoder thread returned error",
                 "Failed to map frame", "Failed to acquire surface", "Failed to transfer data to output frame",
                 "Failed to inject frame", "Error while filtering")


def check_decoded(cmd: list, stderr: str, fail_on: tuple[str, ...] = DECODE_ERRORS) -> None:
    """Raise LookError when a command that ended with success says it lost frames."""
    if any(m in stderr for m in fail_on):
        raise LookError(f"frames were lost while decoding: {' '.join(str(c) for c in cmd)}\n{stderr.strip()[-2000:]}")


def run(cmd: list, capture: bool = True, quiet: bool = True, fail_on: tuple[str, ...] = ()) -> str:
    """Run a command, raising LookError with the stderr tail on failure."""
    p = subprocess.run(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE,
        text=True,
    )
    if p.returncode != 0:
        tail = (p.stderr or "").strip()[-2000:]
        raise LookError(f"command failed: {' '.join(str(c) for c in cmd)}\n{tail}")
    if fail_on:
        check_decoded(cmd, p.stderr or "", fail_on)
    return p.stdout or ""


_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _fmt_eta(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _render_bar(stage: str, frac: float | None, detail: str, spin_idx: int,
                cols: int = 100) -> str:
    bar_w = 20 if cols >= 96 else 14
    stage_w = 28 if cols >= 96 else 22
    label = stage if len(stage) <= stage_w else stage[: stage_w - 1] + "…"
    if frac is not None:
        f = max(0.0, min(1.0, frac))
        filled = int(round(f * bar_w))
        bar = "█" * filled + "░" * (bar_w - filled)
        pct = f"{f * 100:5.1f}%"
        return f"  {label:<{stage_w}s} [{bar}] {pct}  {detail}"
    sp = _SPINNER[spin_idx % len(_SPINNER)]
    return f"  {sp} {label:<{stage_w - 2}s} {detail}"


def _progress_steps() -> int:
    """How many progress lines a stage writes when its output is not a terminal (a log, a pipe): one
    per quarter by default; ``LOOK360_PROGRESS_STEPS`` asks for more (the editor follows a render
    through these lines and sets 50)."""
    try:
        return max(1, min(1000, int(os.environ.get("LOOK360_PROGRESS_STEPS", "4"))))
    except ValueError:
        return 4


@contextlib.contextmanager
def stage_progress(stage: str, *, show: bool = True, unit: str = ""):
    """Display a clean one-line status indicator for non-ffmpeg stages.

    The block is handed a function ``tell(done, total)``.  A stage that takes long and knows how far
    it is calls it (``unit`` names what is counted): the line then becomes the bar an ffmpeg stage
    has -- percentage, count, time left -- and, where the output is not a terminal, a line per step
    of progress.  A stage that never calls it stays the one line it was."""
    if not show:
        yield lambda done, total: None
        return
    is_tty = sys.stderr.isatty()
    t0 = time.monotonic()
    last = {"draw": 0.0, "step": -1, "spin": 0}
    label = stage.split(" (", 1)[0]             # the bar's label is short: without the file name in brackets

    def tell(done: float, total: float) -> None:
        if total <= 0:
            return
        now = time.monotonic()
        frac = max(0.0, min(0.999, done / total))
        detail = f"{int(done)}/{int(total)}{unit}"
        if frac >= 0.015:
            detail += f" · ETA {_fmt_eta((now - t0) * (1.0 - frac) / frac)}"
        if is_tty:
            if now - last["draw"] < 0.12:
                return
            last["draw"] = now
            last["spin"] += 1
            cols = shutil.get_terminal_size((100, 24)).columns
            line = _render_bar(label, frac, detail, last["spin"], cols=cols)
            sys.stderr.write(f"\r\x1b[K{line[: max(10, cols - 1)] if len(line) >= cols else line}")
        else:
            step = int(frac * _progress_steps())
            if step <= last["step"]:
                return
            last["step"] = step
            sys.stderr.write(_render_bar(label, frac, detail, 0) + "\n")
        sys.stderr.flush()

    if is_tty:
        sys.stderr.write(f"\r\x1b[K  ⠋ {stage}...")
        sys.stderr.flush()
    else:
        sys.stderr.write(f"  [stage] {stage}...\n")
        sys.stderr.flush()
    try:
        yield tell
    except Exception:
        if is_tty:
            sys.stderr.write("\n")
            sys.stderr.flush()
        raise
    dt = time.monotonic() - t0
    if is_tty:
        sys.stderr.write(f"\r\x1b[K  ✓ {stage:<34s} done ({dt:.1f}s)\n")
    else:
        sys.stderr.write(f"  [done]  {stage} ({dt:.1f}s)\n")
    sys.stderr.flush()


def software_decode(cmd: list) -> list:
    """An ffmpeg command without its hardware decoder options."""
    out, skip = [], False
    for a in cmd:
        if skip:
            skip = False
        elif str(a) in ("-hwaccel", "-hwaccel_device", "-hwaccel_output_format", "-extra_hw_frames"):
            skip = True
        else:
            out.append(a)
    return out


def run_progress(
    cmd: list,
    *,
    stage: str,
    total_s: float = 0.0,
    total_frames: int = 0,
    show: bool = True,
    fail_on: tuple[str, ...] = (),
) -> None:
    """Run an ffmpeg command with a live progress bar showing stage, %, fps, and ETA.  ``fail_on``:
    texts in its error output that make the run a failure whatever it returns (``DECODE_ERRORS``)."""
    if not show:
        run(cmd, fail_on=fail_on)
        return

    args = [str(c) for c in cmd]
    if args and Path(args[0]).name == "ffmpeg" and "-progress" not in args:
        args = [args[0], "-nostats", "-progress", "pipe:1"] + args[1:]

    is_tty = sys.stderr.isatty()
    t0 = time.monotonic()
    last_draw = 0.0
    last_milestone = -1
    spin_idx = 0
    frame = 0
    fps = 0.0
    out_s = 0.0
    speed = ""

    def emit(done: bool = False) -> None:
        nonlocal last_draw, last_milestone, spin_idx
        now = time.monotonic()
        dt = now - t0
        frac: float | None = None
        if done:
            frac = 1.0
        elif total_frames > 0 and frame > 0:
            frac = min(0.999, frame / total_frames)
        elif total_s > 0.0 and out_s > 0.0:
            frac = min(0.999, out_s / total_s)

        parts: list[str] = []
        if total_frames > 0:
            shown_f = total_frames if done else frame
            parts.append(f"{shown_f}/{total_frames}f")
        elif total_s > 0.0:
            shown_s = total_s if done else min(total_s, out_s)
            parts.append(f"{shown_s:.1f}/{total_s:.1f}s")
        elif frame > 0:
            parts.append(f"{frame}f")
        elif out_s > 0.0:
            parts.append(f"{out_s:.1f}s")

        if fps > 0.0:
            parts.append(f"{fps:.1f} fps")
        elif speed and speed != "N/A":
            parts.append(speed)

        if done:
            parts.append(f"{dt:.1f}s")
        elif frac is not None and frac >= 0.015:
            eta = dt * (1.0 - frac) / frac
            parts.append(f"ETA {_fmt_eta(eta)}")
        elif dt >= 1.0:
            parts.append(f"{dt:.0f}s")

        detail = " · ".join(parts)
        cols = shutil.get_terminal_size((100, 24)).columns if is_tty else 100
        line = _render_bar(stage, frac, detail, spin_idx, cols=cols)

        if is_tty:
            if not done and (now - last_draw) < 0.12:
                return
            last_draw = now
            spin_idx += 1
            if len(line) >= cols:
                line = line[: max(10, cols - 1)]
            end = "\n" if done else ""
            sys.stderr.write(f"\r\x1b[K{line}{end}")
            sys.stderr.flush()
        else:
            if done:
                sys.stderr.write(f"{line}\n")
                sys.stderr.flush()
            elif frac is not None:
                milestone = int(frac * _progress_steps())  # by default 0%, 25%, 50%, 75%
                if milestone > last_milestone:
                    last_milestone = milestone
                    sys.stderr.write(f"{line}\n")
                    sys.stderr.flush()
            elif last_milestone < 0:
                last_milestone = 0
                sys.stderr.write(f"  [stage] {stage}...\n")
                sys.stderr.flush()

    if is_tty:
        emit(done=False)

    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as err_f:
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=err_f,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            s = raw_line.strip()
            if "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip()
            if k == "frame" and v.isdigit():
                frame = int(v)
            elif k == "fps":
                try:
                    fps = float(v)
                except ValueError:
                    pass
            elif k in ("out_time_us", "out_time_ms"):
                try:
                    val = int(v)
                    if val >= 0:
                        out_s = val / 1_000_000.0
                except ValueError:
                    pass
            elif k == "speed":
                speed = v
            elif k == "progress":
                if v == "end":
                    break
                emit(done=False)

        rc = proc.wait()
        proc.stdout.close()
        if rc == 0 and fail_on:
            err_f.seek(0)
            check_decoded(args, err_f.read(), fail_on)
        if rc != 0:
            if is_tty:
                sys.stderr.write("\n")
                sys.stderr.flush()
            err_f.seek(0)
            tail = err_f.read().strip()[-2000:]
            raise LookError(f"command failed: {' '.join(args)}\n{tail}")
        emit(done=True)


def probe_ok(cmd: list) -> bool:
    try:
        return subprocess.run(
            [str(c) for c in cmd],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
    except OSError:
        return False


def ffprobe(path: Path) -> dict:
    out = run(["ffprobe", "-v", "error", "-print_format", "json",
               "-show_format", "-show_streams", str(path)])
    try:
        return json.loads(out)
    except json.JSONDecodeError as e:
        raise LookError(f"cannot read metadata from {path}: {e}") from e


def parse_fps(rate: str) -> float:
    try:
        num, den = rate.split("/")
        return float(num) / float(den)
    except Exception:
        try:
            return float(rate)
        except Exception:
            return 0.0


def parse_time(s) -> float:
    """'12' | '12.5' | '1:02' | '1:02:03' -> seconds."""
    t = 0.0
    for part in str(s).split(":"):
        t = t * 60 + float(part)
    return t


def fmt_ts(t: float) -> str:
    t = max(0.0, float(t))
    h = int(t // 3600)
    m = int(t % 3600 // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:06.3f}" if h else f"{m:02d}:{s:06.3f}"


def wrap_deg(v: float) -> float:
    """Wrap an angle into [-180, 180)."""
    return (float(v) + 180.0) % 360.0 - 180.0


def even(n: int) -> int:
    """Round down to an even number (encoders want even dimensions)."""
    n = int(n)
    return n - (n % 2)


def parse_aspect(spec: str) -> tuple[float, float]:
    """Parse an aspect ratio like ``'3:4'``, ``'16:9'``, ``'4:5'``, or ``'0.75'``."""
    s = str(spec).strip().lower().replace("x", ":")
    if ":" in s:
        a_s, b_s = s.split(":", 1)
        a, b = float(a_s), float(b_s)
    elif "/" in s:
        a_s, b_s = s.split("/", 1)
        a, b = float(a_s), float(b_s)
    else:
        a, b = float(s), 1.0
    if a <= 0 or b <= 0:
        raise LookError(f"invalid aspect ratio: '{spec}'")
    return a, b


def resolve_aspect_size(
    aspect: str | None,
    w: int | None = None,
    h: int | None = None,
    *,
    default_w: int = 3840,
    default_h: int = 2160,
    long_edge: int = 3840,
) -> tuple[int, int]:
    """Compute even ``(w, h)`` from optional ``--aspect`` and ``--w``/``--h`` overrides.

    When ``aspect`` is given without explicit ``w``/``h``, scales so the longer
    edge equals ``long_edge`` (e.g. ``16:9 -> 3840x2160``, ``3:4 -> 2880x3840``,
    ``9:16 -> 2160x3840``, ``4:3 -> 3840x2880``).
    """
    if not aspect:
        return even(w or default_w), even(h or default_h)
    a, b = parse_aspect(aspect)
    if w and h:
        return even(w), even(h)
    if w:
        return even(w), even(round(w * b / a))
    if h:
        return even(round(h * a / b)), even(h)
    if a >= b:
        return even(long_edge), even(round(long_edge * b / a))
    return even(round(long_edge * a / b)), even(long_edge)


def human_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}TB"


VAAPI_DEV = "/dev/dri/renderD128"


@functools.lru_cache(maxsize=1)
def has_vaapi() -> bool:
    """True if the iGPU can hardware-encode HEVC via VAAPI."""
    if not os.path.exists(VAAPI_DEV) or not shutil.which("ffmpeg"):
        return False
    return probe_ok([
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
        "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=10:duration=0.2",
        "-vf", "format=nv12,hwupload", "-c:v", "hevc_vaapi", "-f", "null", "-",
    ])


@functools.lru_cache(maxsize=1)
def has_opencl() -> bool:
    """True if zero-copy VAAPI <-> OpenCL program_opencl GPU filtering works."""
    if not has_vaapi():
        return False
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".cl", delete=True) as f:
        f.write(
            "__kernel void noop(__write_only image2d_t dst, unsigned int index, __read_only image2d_t src) {\n"
            "  int2 loc = (int2)(get_global_id(0), get_global_id(1));\n"
            "  if (loc.x >= get_image_dim(dst).x || loc.y >= get_image_dim(dst).y) return;\n"
            "  const sampler_t s = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;\n"
            "  write_imagef(dst, loc, read_imagef(src, s, loc));\n"
            "}\n"
        )
        f.flush()
        return probe_ok([
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-init_hw_device", f"vaapi=va:{VAAPI_DEV}",
            "-init_hw_device", "opencl=ocl@va",
            "-filter_hw_device", "ocl",
            "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=10:duration=0.1",
            "-vf", f"format=nv12,hwupload=derive_device=opencl,"
                   f"program_opencl=source={f.name}:kernel=noop:size=320x180,"
                   f"hwmap=derive_device=vaapi:reverse=1:extra_hw_frames=8",
            "-c:v", "h264_vaapi", "-f", "null", "-",
        ])


def hwaccel_input_args(use_vaapi: bool = True) -> list[str]:
    """Return ffmpeg input flags for VAAPI GPU hardware decoding when supported."""
    if use_vaapi and has_vaapi():
        return ["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV]
    return []


FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
]


def find_font() -> str | None:
    for f in FONT_CANDIDATES:
        if os.path.exists(f):
            return f
    return None
