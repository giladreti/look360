"""Classify camera files and describe their layout.

Insta360 X4 writes three kinds of footage that look similar but are packed
differently:

  .insv   one file per clip holding **two square video streams** (front lens,
          rear lens) plus audio.  Each stream is the raw fisheye sensor image.
  .lrv    low-resolution proxy: a **single 2:1 frame** with the two fisheye
          circles packed side by side (left = rear, right = front).
  .insp   still photo: a single 2:1 frame, same dual-fisheye packing.

Everything else (.mp4/.mov) is either an equirect export or flat footage.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .util import LookError, ffprobe, fmt_ts, human_size, parse_fps

# Field of view (degrees) each X4 square lens frame covers across its 2880x2880
# sensor width; the optical circle (~200 deg) overflows the square frame edges
# slightly so the active 90 deg hemisphere lies well inside the clean optics.
DEFAULT_LENS_FOV = 190.0

RAW_KINDS = ("dual2", "dfisheye")


@dataclass
class MediaInfo:
    path: Path
    kind: str = "unknown"   # dual2 | dfisheye | equirect | flat | image | unknown
    width: int = 0          # for dual2: one lens
    height: int = 0
    fps: float = 0.0
    duration: float = 0.0
    n_video: int = 0
    audio: bool = False
    note: str = ""
    lens_fov: float = DEFAULT_LENS_FOV

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def is_raw(self) -> bool:
        """True when the file needs projecting before it can be viewed flat."""
        return self.kind in RAW_KINDS

    def summary(self) -> str:
        try:
            size = human_size(self.path.stat().st_size)
        except OSError:
            size = "?"
        extra = f"x{self.n_video}" if self.n_video > 1 else ""
        return (f"{self.path.name}  [{self.kind}]  {self.width}x{self.height}{extra}"
                f"  {self.fps:.2f}fps  {fmt_ts(self.duration)}  {size}"
                + (f"  ({self.note})" if self.note else ""))


# Where a packed dual fisheye has no picture: the four corners of the frame, and the top and bottom
# of its middle (as fractions of the room a patch has to move in)
_CORNER_PATCHES = ((0, 0), (1, 0), (0, 1), (1, 1), (0.5, 0), (0.5, 1))
_CORNER_DARK = 26.0             # luma as stored; black is 0 in the camera's full-range files, 16 in others
_corners_seen: dict[tuple[str, int, int], bool] = {}


def _corner_levels(path: Path) -> list[float] | None:
    """Mean luma of the six patches in a file's first frame (``None`` if it cannot be read).

    One ffmpeg run cuts the patches (1/40 of the width, 1/20 of the height) out of the frame and
    hands their luma planes over side by side, as stored (``extractplanes``; ``-pix_fmt gray``
    would stretch limited-range video).  As a PGM picture, whose header says how large a patch
    came out: where exactly ``crop`` puts and rounds a patch is then nothing this code has to know.
    """
    cuts = ";".join(f"[c{i}]crop=iw/40:ih/20:{x}*(iw-iw/40):{y}*(ih-ih/20),extractplanes=y[y{i}]"
                    for i, (x, y) in enumerate(_CORNER_PATCHES))
    n = len(_CORNER_PATCHES)
    graph = (f"split={n}" + "".join(f"[c{i}]" for i in range(n)) + ";" + cuts + ";"
             + "".join(f"[y{i}]" for i in range(n)) + f"hstack=inputs={n}")
    run = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-vf", graph,
                          "-c:v", "pgm", "-f", "image2pipe", "-"], check=False, capture_output=True)
    head = re.match(rb"P5\s+(\d+)\s+(\d+)\s+(\d+)\s", run.stdout)
    if run.returncode != 0 or not head or int(head.group(3)) != 255:        # 8-bit pictures only
        return None
    w, h = int(head.group(1)), int(head.group(2))
    if w % n or w * h == 0 or len(run.stdout) - head.end() < w * h:
        return None
    luma = np.frombuffer(run.stdout, dtype=np.uint8, count=w * h, offset=head.end())
    return luma.reshape(h, n, w // n).mean(axis=(0, 2)).tolist()


def _corners_dark(path: Path) -> bool | None:
    """True if the frame is black where a packed dual fisheye has no picture.

    Two lens circles side by side leave the four frame corners and the two places where the
    circles' corners meet (top and bottom of the middle) black; an equirectangular export has
    picture there.  The patches are small (1/40 of the width, 1/20 of the height): a lens circle
    overflows its square (~1.1x its width on an X4), so a larger corner patch already contains
    picture -- with bright sky at the rim a patch of 1/8 averaged above the threshold and the
    camera's own preview file was taken for an equirect.

    The answer is kept per file (path, size, time) for as long as the process runs: a render asks
    for the layout of the camera's preview file once per shot (the seam solver reads its frames
    from it), and looking took 1-2 s each time when every patch was an ffmpeg run of its own
    writing a text file -- 0.2 s now, once.  Each patch used to be measured as ``scale=1:1`` of
    it, a weighted mean; the plain mean here is the same number where a patch is black (all 50
    preview files of one card: 0-1 either way) and up to 6 levels off where it holds picture (the
    card's camera files, 70-255: nowhere near the threshold, and the answer the same for all).
    """
    try:
        st = Path(path).stat()
        key = (str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
        if key not in _corners_seen:
            levels = _corner_levels(Path(path))
            if levels is None:
                return None
            if len(_corners_seen) > 1000:
                _corners_seen.clear()
            _corners_seen[key] = max(levels) < _CORNER_DARK
        return _corners_seen[key]
    except Exception:
        return None


_NAME_RE = re.compile(r"^(?:VID|IMG|LRV)_(\d{8}_\d{6})_\d{2}_(\d+(?:-trim)*)$", re.I)


def paired_proxy(path: Path) -> Path | None:
    """The .lrv proxy belonging to an .insv/.insp, if the camera wrote one.

    Insta360 names them by capture stamp plus a sequence number, e.g.
    ``VID_20181006_160646_00_011.insv`` <-> ``LRV_20181006_160646_01_011.lrv``.
    """
    same_stem = Path(path).with_suffix(".lrv")
    if Path(path).suffix.lower() == ".insv" and same_stem.is_file():
        return same_stem
    m = _NAME_RE.match(Path(path).stem)
    if not m:
        return None
    key = (m.group(1), m.group(2))
    try:
        siblings = Path(path).parent.iterdir()
    except OSError:
        return None
    for p in siblings:
        if p.suffix.lower() != ".lrv":
            continue
        mm = _NAME_RE.match(p.stem)
        if mm and (mm.group(1), mm.group(2)) == key:
            return p
    return None


def resolve_card_path(path: Path) -> tuple[Path, str]:
    """Redirect an SD-card ``MISC/`` thumbnail stub to its real ``DCIM/Camera*/`` media file."""
    path = Path(path)
    if path.is_dir():
        if path.name.upper() == "MISC":
            dcim = path.parent / "DCIM"
            if dcim.is_dir():
                cams = sorted(p for p in dcim.iterdir() if p.is_dir())
                if len(cams) == 1:
                    return cams[0], f"redirected SD-card MISC/ stub directory -> {cams[0]}"
                return dcim, f"redirected SD-card MISC/ stub directory -> {dcim}"
        return path, ""
    if path.parent.name.upper() == "MISC":
        dcim = path.parent.parent / "DCIM"
        if dcim.is_dir():
            for cam in sorted(p for p in dcim.iterdir() if p.is_dir()):
                cand = cam / path.name
                if cand.is_file():
                    return cand, f"redirected from MISC/ stub -> {cand}"
    return path, ""


def inspect(path: Path, kind: str | None = None) -> MediaInfo:
    """Probe a file and work out how it is packed.

    `kind` forces a layout ("dual2", "dfisheye", "equirect") when the guess
    would be wrong, for example for an equirect export with black letterboxing.
    """
    path = Path(path)
    if not path.exists():
        raise LookError(f"no such file: {path}")
    resolved, redirect_note = resolve_card_path(path)
    path = resolved
    d = ffprobe(path)
    vs = [s for s in d.get("streams", []) if s.get("codec_type") == "video"]
    fmt = d.get("format", {})
    m = MediaInfo(path=path)
    m.n_video = len(vs)
    m.audio = any(s.get("codec_type") == "audio" for s in d.get("streams", []))
    if vs:
        m.width = int(vs[0].get("width") or 0)
        m.height = int(vs[0].get("height") or 0)
        m.fps = parse_fps(vs[0].get("r_frame_rate", "0"))
        m.duration = float(fmt.get("duration") or vs[0].get("duration") or 0.0)

    if kind:
        m.kind = kind
        return m

    if len(vs) >= 2 and all(
        int(s.get("width") or 0) == int(s.get("height") or 0) for s in vs[:2]
    ):
        m.kind = "dual2"                      # two square lens streams (.insv)
        m.note = "front lens = stream 0, rear lens = stream 1"
    elif len(vs) == 1:
        w, h = m.width, m.height
        if h and w == 2 * h:
            m.kind = "dfisheye" if _corners_dark(path) else "equirect"
            if m.kind == "dfisheye":
                m.note = "packed dual fisheye (left = rear, right = front)"
        elif w and h and path.suffix.lower() in (".insp", ".jpg", ".png"):
            m.kind = "image"
        elif w and h:
            m.kind = "flat"
    if m.kind == "image":
        m.duration = 0.0
    if m.kind == "unknown":
        m.note = "unrecognised layout (use --from to force one)"
    return m
