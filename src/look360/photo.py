"""Photos (``.insp``): the camera's still pictures through the same stitch as its video.

An X4 photo is one JPEG of 5888x2944 with the two lens images side by side (rear left, front
right).  Measured on five photos by where the two lenses agree on the ring they both see: each
lens square is exactly the video's 2880x2880 lens frame with 32 px more on every side -- the same
scale on the sensor (crop ratio 1.064 of the calibration's canvas against the video's 1.043 =
2944 / 2880 of it) -- and the photo's trailer carries the same factory calibration (Record
0x0101; a photo chains its records instead of listing them, see ``calib._parse_calib_cached``).

So nothing new is built for the stitch.  The two lens frames are cut out of the photo and written
as a clip of a few identical frames that looks like the camera's own (two square streams, front
first, BT.709 full range), and :func:`look360.shots.sphere_still` stitches one frame of it with
the calibration, the seam solver and the multi-band blend of a video frame.  Run through the
CPU fallback stitch instead (190 degrees across the square, as for a video frame), a photo shows
both lens rims as arcs across the picture: its circle does not fill the square the same way.

The trailer also holds a few seconds of the motion sensor around the exposure (Record 0x0300, the
video's sample format); its accelerometer says which way is up, which levels the picture.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

from .calib import DEFAULT_CROP_RATIO, parse_insv_calibration
from .gyro import INSV_MAGIC
from .media import inspect
from .shots import sphere_still
from .util import VAAPI_DEV, LookError, has_opencl, has_vaapi, run

PHOTO_SIZE = (5888, 2944)       # the photos this was measured on (X4)
LENS = 2880                     # the video's lens frame inside a photo's lens square
MAX_LENS = 3840                 # larger lens squares (72 MP photos) are scaled down to this
CLIP_FRAMES = 12                # identical frames of the lens clip: enough for the seam solver's window


def _trailer_records(path: Path) -> dict[int, bytes]:
    """The records of a photo's trailer by id (they are chained backwards from the footer, each
    followed by ``<H id><I length>``)."""
    out: dict[int, bytes] = {}
    try:
        sz = path.stat().st_size
        with path.open("rb") as f:
            f.seek(sz - 72)
            footer = f.read(72)
            if len(footer) != 72 or footer[40:72] != INSV_MAGIC:
                return out
            extra = struct.unpack("<I", footer[32:36])[0]
            if extra < 78 or extra > sz:
                return out
            start, pos = sz - extra, sz - 72
            while pos - 6 > start:
                f.seek(pos - 6)
                rid, rlen = struct.unpack("<HI", f.read(6))
                if rlen <= 0 or pos - 6 - rlen < start:
                    break
                if rid != 0x0200:                       # 0x0200 is megabytes of something else
                    f.seek(pos - 6 - rlen)
                    out[rid] = f.read(rlen)
                pos -= 6 + rlen
    except OSError:
        pass
    return out


def photo_up(insp: Path) -> tuple[float, float, float] | None:
    """Which way is up in the camera's own sphere (x right, y up, z out of the front lens), from
    the accelerometer samples the photo carries -- the median of each axis, so a hand that shakes
    does not count.  ``None`` when the photo has none."""
    rec = _trailer_records(Path(insp)).get(0x0300, b"")
    n = len(rec) // 20
    if n < 20:
        return None
    acc = [struct.unpack_from("<Q6H", rec, i * 20)[1:4] for i in range(n)]
    ax, ay, az = (sorted(a[k] - 32768 for a in acc)[n // 2] for k in range(3))
    up = (float(az), float(-ax), float(ay))             # as for the video's samples (gyro.py)
    m = math.sqrt(sum(v * v for v in up))
    if m < 1.0:
        return None
    return (up[0] / m, up[1] / m, up[2] / m)


def level_rotation(up: tuple[float, float, float] | None) -> list[float]:
    """World -> camera rotation (row-major 3x3, as the editor's per-frame rotations) of a level
    world whose forward is where the front lens points: its second column is ``up``."""
    if up is None:
        return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    ux, uy, uz = up
    fx, fy, fz = -uz * ux, -uz * uy, 1.0 - uz * uz       # the front lens' direction, laid flat
    m = math.sqrt(fx * fx + fy * fy + fz * fz)
    if m < 1e-3:                                        # the lens points straight up or down: any heading will do
        fx, fy, fz, m = 1.0 - ux * ux, -ux * uy, -ux * uz, math.sqrt((1.0 - ux * ux) ** 2 + (ux * uy) ** 2 + (ux * uz) ** 2)
    fx, fy, fz = fx / m, fy / m, fz / m
    rx, ry, rz = uy * fz - uz * fy, uz * fx - ux * fz, ux * fy - uy * fx      # right = up x forward
    return [rx, ux, fx, ry, uy, fy, rz, uz, fz]


def photo_sphere(insp: Path, out: Path, *, kernel_dir: Path | None = None, lens_guard: str = "auto") -> Path:
    """The photo as one stitched sphere (equirect JPEG, 5760x2880, camera coordinates)."""
    insp = Path(insp)
    info = inspect(insp, kind="dfisheye")
    calib = parse_insv_calibration(insp, lens_guard)
    if calib is None:
        raise LookError(f"{insp.name}: no factory lens calibration in the photo")
    half = info.width // 2
    if calib.front.model and info.height == half:       # the file says itself which part of the sensor it holds
        edge, size = 0, half
    elif (info.width, info.height) == PHOTO_SIZE:
        calib = replace(calib, crop_ratio=DEFAULT_CROP_RATIO)
        edge, size = (info.height - LENS) // 2, LENS
    else:
        raise LookError(f"{insp.name}: {info.width}x{info.height} is a photo size the stitch has not been "
                        f"measured for (only {PHOTO_SIZE[0]}x{PHOTO_SIZE[1]})")
    if not (has_vaapi() and has_opencl()):
        raise LookError("photos are stitched on the GPU (VAAPI + OpenCL), which this machine does not offer")
    lens = min(size, MAX_LENS)
    fit = f",scale={lens}:{lens}:flags=lanczos" if lens != size else ""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="look360_photo_") as td:
        clip = Path(td) / "lenses.mp4"
        # the JPEG is BT.601 full range, the camera's video BT.709 full range
        graph = (f"[0:v]scale=in_color_matrix=bt601:in_range=pc:out_color_matrix=bt709:out_range=pc,format=nv12,"
                 f"loop=loop={CLIP_FRAMES - 1}:size=1:start=0,setpts=N/30/TB,split=2[a][b];"
                 f"[a]crop={size}:{size}:{half + edge}:{edge}{fit},hwupload[f];[b]crop={size}:{size}:{edge}:{edge}{fit},hwupload[r]")
        run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-vaapi_device", VAAPI_DEV, "-i", insp,
             "-filter_complex", graph, "-map", "[f]", "-map", "[r]", "-r", "30", "-c:v", "hevc_vaapi", "-qp", "8",
             "-color_range", "pc", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-tag:v", "hvc1", clip])
        tmp = out.with_name(out.stem + ".part.jpg")
        sphere_still(clip, (CLIP_FRAMES // 2) / 30.0, tmp, width=5760, quality=2, calib=calib, kernel_dir=kernel_dir)
        tmp.replace(out)
    return out


def photo_info(insp: Path) -> dict:
    """What a page needs to know about a photo besides its picture."""
    up = photo_up(insp)
    return {"up": up, "rotation": level_rotation(up)}


def write_photo_cache(insp: Path, folder: Path, *, kernel_dir: Path | None = None,
                      lens_guard: str = "auto") -> tuple[Path, dict]:
    """The stitched sphere of a photo and its orientation, made once and kept in ``folder``."""
    sphere, meta = folder / f"{insp.stem}.jpg", folder / f"{insp.stem}.json"
    try:
        info = json.loads(meta.read_text())
    except (OSError, ValueError):
        info = {}
    if (not sphere.is_file() or info.get("lens_guard", "legacy") != lens_guard
            or sphere.stat().st_mtime_ns < insp.stat().st_mtime_ns):
        photo_sphere(insp, sphere, kernel_dir=kernel_dir, lens_guard=lens_guard)
        info = {}
    if not info:
        info = dict(photo_info(insp), lens_guard=lens_guard)
        meta.write_text(json.dumps(info))
    return sphere, info


# ---------------------------------------------------------------------------------------------
# The photo editor: a page that shows the stitched photo through the editor's own preview shaders
# and writes the pictures itself.
#
# A film frame is rendered by the kernels; a picture from a photo is drawn by the page, at the
# output size, with the maths its preview shows (view, flattening, look) -- so what is seen is
# what is written, in any projection, with nothing to keep in step.  Drawn at twice the size in
# tiles and halved, which is what keeps a small world (the sphere shrunk to a third) from
# shimmering.  It has no sharpening and none of the corrections a video shot can have.

PHOTO_THUMBS = ((-40.0, False), (0.0, False), (40.0, False), (140.0, True), (180.0, True), (220.0, True))
PHOTO_LENS_FOV = 195.3          # degrees across a photo's 2944 px lens square (the video's 2880 px: 190)
_VIEW_LIMITS = {"yaw": (-36000.0, 36000.0), "pitch": (-90.0, 90.0), "fov": (10.0, 330.0), "curve": (0.0, 1.0), "roll": (-180.0, 180.0)}


def photo_thumb(insp: Path, out: Path, k: int, *, size: tuple[int, int] = (480, 270), fov: float = 90.0) -> Path:
    """A small picture out of a photo, ``k`` of six: 40 degrees left of, along and right of where
    the front lens points, then the same for the rear lens -- each cut from one lens alone (the
    mouse across a card of the folder page looks around the photo).  The horizon is level, but the
    view looks as far up or down as its lens does (up to 45 degrees): a level view from a camera
    that points down runs off the top of the lens image and shows its black rim."""
    from .gyro import world_to_v360
    from .stitch import v_fov
    from .util import wrap_deg
    info = inspect(insp, kind="dfisheye")
    half = info.width // 2
    r = level_rotation(photo_up(insp))
    yaw_w, rear = PHOTO_THUMBS[k % len(PHOTO_THUMBS)]
    rows = ((r[0], r[1], r[2]), (r[3], r[4], r[5]), (r[6], r[7], r[8]))
    if rear:                                # the rear lens' own frame: the camera's, turned half round about its upright
        rows = (tuple(-v for v in rows[0]), rows[1], tuple(-v for v in rows[2]))
    tilt = math.degrees(math.asin(max(-1.0, min(1.0, r[7])))) * (-1.0 if rear else 1.0)      # how far this lens looks up
    yaw, pitch, roll = world_to_v360((rows,), 0, yaw_w, max(-45.0, min(45.0, tilt)))
    w, h = size
    graph = (f"[0:v]crop={half}:{info.height}:{0 if rear else half}:0,v360=fisheye:flat:ih_fov={PHOTO_LENS_FOV}:"
             f"iv_fov={PHOTO_LENS_FOV}:yaw={wrap_deg(yaw):.4f}:pitch={pitch:.4f}:roll={roll:.4f}:h_fov={fov:g}:"
             f"v_fov={v_fov(fov, w, h):.4f}:w={w}:h={h}:interp=line[o]")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.jpg")
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", insp, "-filter_complex", graph, "-map", "[o]",
         "-frames:v", "1", "-q:v", "4", tmp])
    tmp.replace(out)
    return out


def sphere_thumb(sphere: Path, rotation: list[float], out: Path, k: int, *, size: tuple[int, int] = (480, 270),
                 fov: float = 100.0) -> Path:
    """The same for a photo that has been stitched: six level views around the horizon, 60 degrees
    apart, out of its sphere."""
    from .gyro import world_to_v360
    from .stitch import v_fov
    from .util import wrap_deg
    r = rotation or [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    rows = ((r[0], r[1], r[2]), (r[3], r[4], r[5]), (r[6], r[7], r[8]))
    yaw, pitch, roll = world_to_v360((rows,), 0, 60.0 * (k % 6), 0.0)
    w, h = size
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.jpg")
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", sphere,
         "-vf", f"scale=1920:960,v360=equirect:flat:yaw={wrap_deg(yaw):.4f}:pitch={pitch:.4f}:roll={roll:.4f}:"
                f"h_fov={fov:g}:v_fov={v_fov(fov, w, h):.4f}:w={w}:h={h}:interp=line", "-frames:v", "1", "-q:v", "4", tmp])
    tmp.replace(out)
    return out


def clean_views(value) -> list[dict]:
    """The views of a photo plan, as far as they are well-formed: where the picture looks (world
    yaw / pitch, field of view, flattening ``curve``, ``roll`` about the view), and its look."""
    from .mctf import GRADE_KEYS, LOOKS, grade_value, look_name
    out: list[dict] = []
    for v in value if isinstance(value, list) else []:
        if not isinstance(v, dict):
            continue
        item: dict = {"name": str(v.get("name") or f"View {len(out) + 1}")[:80]}
        try:
            for key, (lo, hi) in _VIEW_LIMITS.items():
                x = float(v.get(key, {"fov": 100.0}.get(key, 0.0)))
                item[key] = round(max(lo, min(hi, x)), 3) if math.isfinite(x) else 0.0
        except (TypeError, ValueError):
            continue
        try:
            look = look_name(v.get("look")) if v.get("look") else None
        except Exception:                                               # noqa: BLE001  (a look this version does not know)
            look = None
        if look and look != "original":
            item["look"] = look
        base = dict(LOOKS.get(look or "original", {}))
        grade = {}
        for key in GRADE_KEYS:
            if isinstance(v.get("grade"), dict) and key in v["grade"]:
                try:
                    val = grade_value(key, v["grade"][key])
                except Exception:                                       # noqa: BLE001
                    continue
                if abs(val - base.get(key, {"white": 1.0, "gamma": 1.0, "saturation": 1.0}.get(key, 0.0))) > 1e-6:
                    grade[key] = round(val, 4)
        if grade:
            item["grade"] = grade
        out.append(item)
    return out[:50]


class PhotoEditor:
    """One photo open in the editor: its stitched sphere, its plan (the views), its pictures."""

    def __init__(self, plan_path: Path, insp: Path, out_dir: Path, cache_dir: Path, kernel_dir: Path | None = None):
        self.plan_path, self.insp, self.out_dir = Path(plan_path), Path(insp), Path(out_dir)
        self.library = False
        self.draft: dict | None = None
        try:
            self.plan = json.loads(self.plan_path.read_text()) if self.plan_path.is_file() else {}
        except (OSError, ValueError):
            self.plan = {}
        if not isinstance(self.plan, dict) or not self.plan.get("photo"):
            self.plan = {"photo": str(self.insp), "lens_guard": "auto", "views": [{"name": "View 1", "yaw": 0.0, "pitch": 0.0, "fov": 100.0, "curve": 0.0}]}
        self.sphere, self.meta = write_photo_cache(self.insp, cache_dir, kernel_dir=kernel_dir,
                                                  lens_guard=self.plan.get("lens_guard", "legacy"))
        self._small: dict[int, Path] = {}
        self._backed_up = False

    def state(self) -> dict:
        from .mctf import GRADE_LIMITS, LOOK_TITLES, LOOKS, look_values
        from .util import parse_aspect
        aspect = str(self.plan.get("aspect") or "16:9")
        a, b = parse_aspect(aspect)
        views = []
        for v in clean_views(self.plan.get("views")) or clean_views([{}]):
            views.append({**v, "look": v.get("look", ""), "grade": {**look_values(v.get("look")), **v.get("grade", {})}})
        return {"kind": "photo", "plan_name": self.plan_path.name, "name": self.insp.name, "sphere": [5760, 2880],
                "rotation": self.meta.get("rotation"), "level": self.meta.get("up") is not None, "views": views,
                "aspect": a / b, "aspect_name": aspect, "out_dir": str(self.out_dir),
                "looks": {n: {"title": LOOK_TITLES.get(n, n), "values": look_values(n)} for n in LOOKS},
                "grade_limits": GRADE_LIMITS, "library": self.library, "draft": self.draft if self.library else None}

    def file_info(self) -> dict:
        """The Info section of the photo page: what the photo says about itself and the project's files for it."""
        from .metadata import info_sections
        secs = info_sections(self.insp)
        secs[0]["rows"].insert(1, ["Picture", f"both lenses in one picture of {PHOTO_SIZE[0]} x {PHOTO_SIZE[1]}; "
                                              f"the whole sphere 5760 x 2880"])
        secs[0]["rows"].insert(2, ["Level by", "the photo's own motion sensor" if self.meta.get("up") is not None
                                   else "nothing: the photo has no motion-sensor record"])
        sphere = Path(self.sphere)
        secs.append({"title": "In this project", "rows": [
            ["Plan", str(self.plan_path) + ("" if self.plan_path.is_file() else "  (not saved yet)")],
            ["Views", str(len(clean_views(self.plan.get("views")) or [1]))],
            ["Stitched photo", str(sphere) if sphere.is_file() else "not stitched yet"],
            ["Pictures go to", str(self.out_dir)]]})
        return {"sections": secs}

    def save(self, views, aspect: str | None = None) -> Path:
        from .util import parse_aspect
        plan = {k: v for k, v in self.plan.items() if k != "views"}
        plan["photo"] = str(self.insp)
        if aspect:
            parse_aspect(aspect)
            if "aspect" in plan or str(aspect).replace(" ", "") != "16:9":
                plan["aspect"] = str(aspect).replace(" ", "")
        plan["views"] = clean_views(views)
        if not plan["views"]:
            raise LookError("a photo plan needs at least one view")
        if self.plan_path.is_file() and not self._backed_up:
            backup = self.plan_path.with_name(self.plan_path.stem + ".before_edit.json")
            if not backup.exists():
                backup.write_text(self.plan_path.read_text())
            self._backed_up = True
        self.plan_path.parent.mkdir(parents=True, exist_ok=True)
        self.plan_path.write_text(json.dumps(plan, indent=1))
        self.plan = plan
        return self.plan_path

    def picture(self, name: str, data: bytes) -> Path:
        """Keep a picture the page has drawn (a JPEG) in the output folder."""
        import re
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.jpg$", name) or data[:2] != b"\xff\xd8":
            raise LookError("not a picture")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out = self.out_dir / name
        out.write_bytes(data)
        return out

    def enhance(self, data: bytes) -> dict:
        """The picture controls auto enhance would set for a view, from the page's plain picture of it (a JPEG)."""
        import numpy as np

        from .enhance import auto_grade
        if data[:2] != b"\xff\xd8":
            raise LookError("not a picture")
        w, h = 192, 108
        raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "mjpeg", "-i", "-", "-vf",
                              f"scale={w}:{h}:flags=area:out_color_matrix=bt709:out_range=full,format=yuv444p",
                              "-frames:v", "1", "-f", "rawvideo", "-"], input=data, capture_output=True).stdout
        if len(raw) != w * h * 3:
            raise LookError("the picture could not be read")
        return auto_grade(np.frombuffer(raw, np.uint8).reshape(3, h, w).transpose(1, 2, 0)[None] / 255.0)

    def sphere_file(self, width: int | None = None) -> Path:
        """The stitched sphere, or a smaller copy for a graphics card that cannot hold it."""
        if not width or width >= 5760:
            return self.sphere
        width = max(1024, int(width) // 2 * 2)
        if width not in self._small:
            small = self.sphere.with_name(f"{self.sphere.stem}_{width}.jpg")
            if not small.is_file() or small.stat().st_mtime_ns < self.sphere.stat().st_mtime_ns:
                run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", self.sphere,
                     "-vf", f"scale={width}:{width // 2}:flags=lanczos", "-q:v", "2", small])
            self._small[width] = small
        return self._small[width]

    def cancel(self) -> None:                                           # nothing runs in the background
        return


def photo_html() -> str:
    """The photo page.  Its preview shaders and its list of look controls are the editor's own,
    taken out of that page's text: one source for how a view and a look are drawn."""
    from .editor import EDITOR_HTML
    a, b = EDITOR_HTML.index("const VS = "), EDITOR_HTML.index("let prog = null, uni = {}")
    c, d = EDITOR_HTML.index("const GRADE_UI = ["), EDITOR_HTML.index("const lookBase = ")
    return _PHOTO_HTML.replace("/*SHADERS*/", EDITOR_HTML[a:b]).replace("/*GRADE_UI*/", EDITOR_HTML[c:d])


_PHOTO_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>look360 - photo</title>
<style>
:root{--bg:#14161a;--panel:#1d2026;--line:#30343d;--text:#e6e8ec;--dim:#9aa1ad;--acc:#4da3ff;--warn:#ffb454;--bad:#ff6b6b;--ok:#6fdc8c}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--text);font:13px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;display:flex;overflow:hidden}
#stage{flex:1;min-width:0;position:relative;display:flex;align-items:center;justify-content:center;background:#000}
#gl{display:block;cursor:grab;touch-action:none}
#gl.drag{cursor:grabbing}
#topleft{position:absolute;left:10px;top:8px;display:flex;gap:8px;align-items:flex-start;pointer-events:none;z-index:2}
#topleft button{pointer-events:auto;background:rgba(0,0,0,.6);white-space:nowrap}
#topleft button:hover{background:rgba(40,44,52,.9)}
#hud{background:rgba(0,0,0,.55);padding:3px 8px;border-radius:4px;font:12px ui-monospace,Menlo,monospace;white-space:pre;pointer-events:none}
#msg{position:absolute;left:50%;bottom:16px;transform:translateX(-50%);background:rgba(0,0,0,.8);border:1px solid var(--line);padding:6px 12px;border-radius:6px;display:none;max-width:80%}
#right{width:372px;border-left:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column}
#scroll{flex:1;overflow-y:auto;padding:12px 14px}
#bot{border-top:1px solid var(--line);padding:10px 14px}
h3{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim);margin:14px 0 6px}
h3:first-child{margin-top:0}
.row{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:5px 0}
button,select,input[type=text],input[type=number]{background:#2a2e36;border:1px solid var(--line);color:var(--text);border-radius:5px;padding:5px 9px;font:inherit}
button{cursor:pointer}
button:hover{border-color:var(--acc)}
button.pri{background:#1f5fa8;border-color:#2b74c7}
button.on{background:var(--acc);border-color:var(--acc);color:#06121f}
button:disabled{opacity:.5;cursor:default}
.dim{color:var(--dim)}
.vw{display:flex;gap:6px;align-items:center;margin:4px 0}
.vw input{flex:1;min-width:0}
.vw.sel input{border-color:var(--acc)}
.sl{display:grid;grid-template-columns:86px 1fr 46px;gap:8px;align-items:center;margin:3px 0}
.sl input[type=range]{width:100%}
.sl span:last-child{text-align:right;font-variant-numeric:tabular-nums;color:var(--dim)}
#outs a{display:block;color:var(--acc);margin-top:4px;word-break:break-all}
</style></head><body>
<div id="stage"><canvas id="gl"></canvas><div id="topleft"><button id="lib" style="display:none" title="Back to the folder. This photo stays as you leave it until you come back.">&#9664; All clips</button><div id="hud"></div></div><div id="msg"></div></div>
<div id="right">
 <div id="scroll">
  <h3 id="title">Photo</h3>
  <div class="row"><button id="save" class="pri" title="Ctrl+S">Save plan</button><span id="dirty" class="dim"></span></div>
  <h3>Views <span class="dim" style="text-transform:none;letter-spacing:0">(each becomes a picture)</span></h3>
  <div id="views"></div>
  <div class="row"><button id="vadd" title="Another view, starting from this one">Add a view</button></div>
  <h3>Flattening</h3>
  <div class="row" id="flat"></div>
  <div class="sl"><label for="curve">Curve</label><input type="range" id="curve" min="0" max="1" step="0.01"><span id="curven"></span></div>
  <div class="sl"><label for="fov">Field of view</label><input type="range" id="fov" min="20" max="330" step="0.5"><span id="fovn"></span></div>
  <div class="sl"><label for="roll" title="Turn the picture about its centre. The photo is level by the camera's own sense of down.">Roll</label><input type="range" id="roll" min="-45" max="45" step="0.1"><span id="rolln"></span></div>
  <h3>Look <span id="lookstate" class="dim" style="text-transform:none;letter-spacing:0"></span></h3>
  <div class="row" id="looks"></div>
  <div class="row"><button id="enh" title="Sets the controls below from what this view looks like: light, contrast, colour. They are ordinary settings afterwards.">Auto enhance</button><span id="enhstat" class="dim"></span></div>
  <div id="grade"></div>
  <details id="infobox" style="margin-top:12px"><summary style="cursor:pointer;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim)">Info</summary><div id="info" class="dim">...</div></details>
  <div class="dim" style="margin-top:12px">Drag the picture to aim, turn the wheel to change the field of view. The photo is stitched as a video frame is and levelled by the camera's sense of down. A picture is drawn by this page, at the size chosen below, exactly as shown here; it has no sharpening.</div>
 </div>
 <div id="bot">
  <div class="row"><b style="font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim)">Output size</b><select id="size" title="Shape and size of the picture. The shape is saved with the plan."></select></div>
  <div class="row"><button id="shot" class="pri">Save this picture</button><button id="shotall">All views</button></div>
  <div id="jstat" class="dim"></div><div id="outs"></div>
 </div>
</div>
<script>
'use strict';
const $ = id => document.getElementById(id), clamp = (x, a, b) => Math.min(b, Math.max(a, x)), D2R = Math.PI / 180;
/*SHADERS*/
/*GRADE_UI*/
let S = null, views = [], sel = 0, dirty = false, leaving = false, need = true, busy = false;
const cv = $('gl'), glOpt = {antialias: false, preserveDrawingBuffer: true};
const gl = cv.getContext('webgl2', glOpt) || cv.getContext('webgl', glOpt), gl2 = typeof WebGL2RenderingContext !== 'undefined' && gl instanceof WebGL2RenderingContext;
function say(text, ms) { const m = $('msg'); m.textContent = text; m.style.display = 'block'; clearTimeout(say.t); say.t = setTimeout(() => m.style.display = 'none', ms || 2800); }
async function api(path, body) {
  const r = await fetch(path, body ? {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Look360': '1'}, body: JSON.stringify(body)} : {});
  const j = await r.json().catch(() => ({error: 'bad answer from the server'}));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
// ---- the view (as in the editor page)
function halfWidth(fov, d) { const h = fov * D2R / 2; return d <= 0 ? Math.tan(h) : (d + 1) * Math.sin(h) / (d + Math.cos(h)); }
function maxFov(d) { return d <= 0 ? 150 : 150 + 180 * d; }
function v360(yaw, pitch) { const cy = Math.cos(yaw * D2R), sy = Math.sin(yaw * D2R), cp = Math.cos(pitch * D2R), sp = Math.sin(pitch * D2R); return [cy, -sy * sp, sy * cp, 0, cp, sp, -sy, -cy * sp, cy * cp]; }
function mul3(a, b) { const o = new Array(9); for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]; return o; }
const rollM = a => { const c = Math.cos(a * D2R), s = Math.sin(a * D2R); return [c, -s, 0, s, c, 0, 0, 0, 1]; };
const view = () => views[sel];
function setDirty(d) { dirty = d; $('dirty').textContent = d ? 'unsaved changes' : ''; document.title = (d ? '* ' : '') + S.name + ' - look360 photo'; }
function changed() { setDirty(true); need = true; sync(); }
// ---- WebGL
let prog = null, uni = {}, progDn = null, uniDn = {}, progTone = null, uniTone = {}, tex = null, tg = null, maxTex = 4096, loaded = false;
function mkProg(fs, names) {
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(o)); return o; };
  const pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, fs));
  gl.bindAttribLocation(pr, 0, 'p'); gl.linkProgram(pr);
  const u = {}; names.forEach(n => u[n] = gl.getUniformLocation(pr, n)); return [pr, u];
}
function mkTex(wrap) {
  const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrap || gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return t;
}
function mkTarget(w, h) {
  const t = mkTex(); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  return {tex: t, fb, w, h};
}
const dropTarget = q => { gl.deleteFramebuffer(q.fb); gl.deleteTexture(q.tex); };
function mkTargets() {                   // as in a 4K render: the low-pass picture is ~480 px on its long side
  if (tg) [tg.view, tg.low, tg.tone, ...tg.wide].forEach(dropTarget);
  const a = S.aspect, ev = n => Math.max(2, Math.floor(n) - Math.floor(n) % 2), half = z => [ev(z[0] / 2), ev(z[1] / 2)];
  let z = a >= 1 ? [960, ev(960 / a)] : [ev(960 * a), 960];
  const vw = mkTarget(z[0], z[1]); z = half(z); const low = mkTarget(z[0], z[1]); const wide = [];
  for (let i = 0; i < 3; i++) { z = half(z); wide.push(mkTarget(z[0], z[1])); }
  tg = {view: vw, low, wide, tone: mkTarget(low.w, low.h)};
}
function pass(target, w, h) { gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fb : null); gl.viewport(0, 0, target ? target.w : w, target ? target.h : h); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); }
function bindTex(unit, t) { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); }
// everything but the last pass: the view's matrix, and what its look needs of the picture's surroundings
function prepare(v) {
  const M = mul3(mul3(S.rotation, v360(v.yaw, v.pitch)), rollM(v.roll || 0)), hw = halfWidth(v.fov, v.curve), g = v.grade;
  const toneOn = g.brightness !== 0 || g.shadows !== 0 || g.highlights !== 0, lowOn = toneOn || g.clarity > 0;
  gl.useProgram(prog); bindTex(0, tex);
  gl.uniformMatrix3fv(uni.M, false, new Float32Array([M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]]));
  gl.uniform2f(uni.HW, hw, hw / S.aspect); gl.uniform1f(uni.D, v.curve); gl.uniform1i(uni.T, 0); gl.uniform1i(uni.LOW, 1); gl.uniform1i(uni.TON, 2);
  gl.uniformMatrix3fv(uni.CF, false, new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1])); gl.uniform1f(uni.G, 0);
  if (lowOn) {
    gl.uniform1f(uni.MODE, 1); gl.uniform4f(uni.GC, 0, 0, 0, 0); bindTex(1, null); bindTex(2, null); pass(tg.view);
    gl.useProgram(progDn); gl.uniform1i(uniDn.A, 0);
    let src = tg.view;
    for (const dst of [tg.low, ...(toneOn ? tg.wide : [])]) { bindTex(0, src.tex); gl.uniform2f(uniDn.SSZ, src.w, src.h); pass(dst); src = dst; }
    if (toneOn) {
      const wd = tg.wide[tg.wide.length - 1];
      gl.useProgram(progTone); bindTex(0, tg.low.tex); bindTex(1, wd.tex); gl.uniform1i(uniTone.LOW, 0); gl.uniform1i(uniTone.WIDE, 1);
      gl.uniform2f(uniTone.WSZ, wd.w, wd.h); gl.uniform4f(uniTone.P, g.black, g.white, Math.pow(2, -g.brightness), 0.12); gl.uniform2f(uniTone.SH, g.shadows, g.highlights);
      pass(tg.tone);
    }
    gl.useProgram(prog); bindTex(0, tex); bindTex(1, tg.low.tex); bindTex(2, toneOn ? tg.tone.tex : null); gl.activeTexture(gl.TEXTURE0);
    gl.uniform2f(uni.LSZ, tg.low.w, tg.low.h);
  }
  gl.uniform4f(uni.GA, g.black, g.white, Math.pow(2, -g.brightness) / Math.max(0.1, g.gamma), g.contrast);
  gl.uniform4f(uni.GB, g.saturation, (-g.warmth + 0.5 * g.tint) / 224, (0.8 * g.warmth + 0.5 * g.tint) / 224, lowOn ? g.clarity : 0);
  gl.uniform4f(uni.GC, g.shadows, g.highlights, toneOn && lowOn ? 1 : 0, 1); gl.uniform2f(uni.GD, g.vibrance, 0.12 * g.blackpoint);
  gl.uniform1f(uni.MODE, 0);
}
function fitCanvas() {
  const st = $('stage'), aw = st.clientWidth, ah = st.clientHeight, a = S ? S.aspect : 16 / 9;
  let w = aw, h = aw / a; if (h > ah) { h = ah; w = ah * a; }
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.style.width = Math.floor(w) + 'px'; cv.style.height = Math.floor(h) + 'px';
  cv.width = Math.max(2, Math.floor(w * dpr)); cv.height = Math.max(2, Math.floor(h * dpr)); need = true;
}
function draw() {
  requestAnimationFrame(draw);
  if (!S || !loaded || !need || busy) return;
  need = false; const v = view();
  prepare(v); pass(null, cv.width, cv.height);
  $('hud').textContent = `yaw ${v.yaw.toFixed(1)}   pitch ${v.pitch.toFixed(1)}   fov ${v.fov.toFixed(1)}` + (v.curve > 0.005 ? `   curve ${v.curve.toFixed(2)}` : '') + (Math.abs(v.roll) > 0.05 ? `   roll ${v.roll.toFixed(1)}` : '');
}
// ---- a picture: the view at the output size, drawn at twice that in tiles and halved
async function picture(v, W, H) {
  const ss = W * H <= 4096 * 2304 ? 2 : 1, TW = W * ss, TH = H * ss, tile = Math.min(4096, maxTex);
  const out = document.createElement('canvas'); out.width = W; out.height = H;
  const g2 = out.getContext('2d'); g2.imageSmoothingEnabled = true; g2.imageSmoothingQuality = 'high';
  const tmp = document.createElement('canvas'), t2 = tmp.getContext('2d');
  prepare(v);
  for (let ty = 0; ty < TH; ty += tile) for (let tx = 0; tx < TW; tx += tile) {
    const tw = Math.min(tile, TW - tx), th = Math.min(tile, TH - ty), fb = mkTarget(tw, th), px = new Uint8Array(tw * th * 4);
    gl.useProgram(prog); bindTex(0, tex); gl.bindFramebuffer(gl.FRAMEBUFFER, fb.fb);
    gl.viewport(-tx, -(TH - ty - th), TW, TH); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.readPixels(0, 0, tw, th, gl.RGBA, gl.UNSIGNED_BYTE, px); gl.bindFramebuffer(gl.FRAMEBUFFER, null); dropTarget(fb);
    tmp.width = tw; tmp.height = th; const im = t2.createImageData(tw, th);
    for (let y = 0; y < th; y++) im.data.set(px.subarray((th - 1 - y) * tw * 4, (th - y) * tw * 4), y * tw * 4);     // rows come bottom-up
    t2.putImageData(im, 0, 0);
    g2.drawImage(tmp, 0, 0, tw, th, tx / ss, ty / ss, tw / ss, th / ss);
    await new Promise(r => setTimeout(r, 0));
  }
  gl.viewport(0, 0, cv.width, cv.height);
  return new Promise(res => out.toBlob(res, 'image/jpeg', 0.95));
}
const safe = s => (s || 'view').replace(/[^A-Za-z0-9._-]+/g, '_').replace(/^[._-]+|[._-]+$/g, '') || 'view';
async function savePictures(list) {
  if (busy) return;
  const [W, H] = $('size').value.split('x').map(Number); busy = true; $('shot').disabled = $('shotall').disabled = true;
  try {
    for (const v of list) {
      $('jstat').textContent = `drawing "${v.name}" at ${W} x ${H} ...`; await new Promise(r => setTimeout(r, 30));
      const blob = await picture(v, W, H), name = `${safe(S.name.replace(/\.[^.]+$/, ''))}_${safe(v.name)}_${W}x${H}.jpg`;
      const r = await fetch('/api/picture?name=' + encodeURIComponent(name), {method: 'POST', headers: {'Content-Type': 'image/jpeg', 'X-Look360': '1'}, body: blob});
      const j = await r.json(); if (!r.ok || j.error) throw new Error(j.error || r.statusText);
      const a = document.createElement('a'); a.href = '/out/' + encodeURIComponent(j.name); a.target = '_blank'; a.textContent = 'open ' + j.name; $('outs').prepend(a);
      $('jstat').textContent = 'Saved in ' + S.out_dir;
    }
  } catch (e) { $('jstat').textContent = 'Not saved: ' + e.message; }
  busy = false; $('shot').disabled = $('shotall').disabled = false; need = true;
}
$('enh').onclick = async () => {
  if (busy || !loaded) return; const v = view(); $('enh').disabled = true; busy = true; $('enhstat').textContent = 'looking at the view ...';
  try {
    const blob = await picture({...v, grade: {...S.looks.original.values}}, S.aspect >= 1 ? 480 : Math.round(480 * S.aspect), S.aspect >= 1 ? Math.round(480 / S.aspect) : 480);
    const r = await fetch('/api/enhance', {method: 'POST', headers: {'Content-Type': 'image/jpeg', 'X-Look360': '1'}, body: blob}), j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || r.statusText);
    v.grade = {...S.looks[v.look || 'original'].values, ...j.grade}; changed();
    $('enhstat').textContent = Object.keys(j.grade).length ? 'set for this view' : 'nothing to change in this view';
  } catch (e) { $('enhstat').textContent = 'not possible: ' + e.message; }
  finally { busy = false; need = true; $('enh').disabled = false; }
};
$('shot').onclick = () => savePictures([view()]); $('shotall').onclick = () => savePictures(views);
// ---- aiming
let drag = null;
cv.addEventListener('pointerdown', e => { drag = {x: e.clientX, y: e.clientY}; cv.setPointerCapture(e.pointerId); cv.classList.add('drag'); });
cv.addEventListener('pointermove', e => {
  if (!drag) return; const v = view(), k = 2 * halfWidth(v.fov, v.curve) / cv.clientWidth / D2R, r = (v.roll || 0) * D2R;
  const dx = (e.clientX - drag.x) * k, dy = (e.clientY - drag.y) * k; drag = {x: e.clientX, y: e.clientY};
  v.yaw -= (dx * Math.cos(r) + dy * Math.sin(r)) / Math.max(0.2, Math.cos(v.pitch * D2R)); v.pitch = clamp(v.pitch + (dy * Math.cos(r) - dx * Math.sin(r)), -89.9, 89.9); changed();
});
const drop = () => { drag = null; cv.classList.remove('drag'); };
cv.addEventListener('pointerup', drop); cv.addEventListener('pointercancel', drop);
cv.addEventListener('wheel', e => { e.preventDefault(); const v = view(); v.fov = clamp(v.fov * (e.deltaY > 0 ? 1.03 : 1 / 1.03), 20, maxFov(v.curve)); changed(); }, {passive: false});
// ---- the panel
const FLAT = [['Flat', 'Straight lines stay straight, like a normal lens.', {curve: 0, fov: 95}], ['Wide', 'Very wide without stretched edges; straight lines away from the centre bend.', {curve: 1, fov: 140}],
              ['Small world', 'The ground as a planet in the middle of the picture.', {curve: 1, fov: 285, pitch: -89}], ['Tunnel', 'Looks straight up: the sky in the middle, the ground around it.', {curve: 1, fov: 290, pitch: 89}]];
FLAT.forEach(([label, tip, p]) => { const b = document.createElement('button'); b.textContent = label; b.title = tip; b.onclick = () => { Object.assign(view(), p); changed(); }; $('flat').append(b); });
const lookBase = v => S.looks[v.look || 'original'].values;
function buildLook() {
  const box = $('looks'); box.innerHTML = '';
  Object.keys(S.looks).forEach(n => { const b = document.createElement('button'); b.textContent = S.looks[n].title; b.dataset.look = n; b.onclick = () => { const v = view(); v.look = n === 'original' ? '' : n; v.grade = {...S.looks[n].values}; changed(); }; box.append(b); });
  const gr = $('grade'); gr.innerHTML = '';
  GRADE_UI.concat(GRADE_MORE).filter(q => q[0] !== 'sharpen').forEach(([key, label, lo, hi, step, tip]) => {
    const row = document.createElement('div'); row.className = 'sl'; row.title = tip;
    const l = document.createElement('label'); l.textContent = label; const inp = document.createElement('input'); inp.type = 'range'; inp.min = lo; inp.max = hi; inp.step = step; inp.dataset.key = key; l.htmlFor = inp.id = 'g_' + key;
    const n = document.createElement('span'); inp.oninput = () => { view().grade[key] = parseFloat(inp.value); changed(); };
    inp.ondblclick = () => { view().grade[key] = lookBase(view())[key]; changed(); };
    row.append(l, inp, n); gr.append(row);
  });
}
function buildViews() {
  const box = $('views'); box.innerHTML = '';
  views.forEach((v, i) => {
    const row = document.createElement('div'); row.className = 'vw' + (i === sel ? ' sel' : '');
    const nm = document.createElement('input'); nm.type = 'text'; nm.value = v.name; nm.setAttribute('aria-label', 'name of the view'); nm.onfocus = () => { if (sel !== i) { sel = i; need = true; buildViews(); sync(); } };
    nm.onchange = () => { v.name = nm.value.trim() || `View ${i + 1}`; setDirty(true); };
    const go = document.createElement('button'); go.textContent = 'show'; go.onclick = () => { sel = i; need = true; buildViews(); sync(); };
    const del = document.createElement('button'); del.textContent = 'x'; del.title = 'remove this view'; del.disabled = views.length < 2;
    del.onclick = () => { views.splice(i, 1); sel = clamp(sel, 0, views.length - 1); buildViews(); changed(); };
    row.append(nm, go, del); box.append(row);
  });
}
$('vadd').onclick = () => { const v = JSON.parse(JSON.stringify(view())); v.name = `View ${views.length + 1}`; views.push(v); sel = views.length - 1; buildViews(); changed(); };
function sync() {                        // the panel shows the selected view
  const v = view(), put = (id, val) => { if (document.activeElement !== $(id)) $(id).value = val; };
  $('fov').max = maxFov(v.curve); put('curve', v.curve); put('fov', v.fov); put('roll', v.roll || 0);
  $('curven').textContent = v.curve.toFixed(2); $('fovn').textContent = v.fov.toFixed(0); $('rolln').textContent = (v.roll || 0).toFixed(1);
  const base = lookBase(v), edited = Object.keys(base).some(k => Math.abs(v.grade[k] - base[k]) > 1e-6);
  $('lookstate').textContent = '(' + S.looks[v.look || 'original'].title + (edited ? ', adjusted' : '') + ')';
  [...$('looks').children].forEach(b => b.className = (b.dataset.look === (v.look || 'original') && !edited) ? 'on' : '');
  [...$('grade').querySelectorAll('input')].forEach(inp => { const k = inp.dataset.key; if (document.activeElement !== inp) inp.value = v.grade[k]; inp.nextSibling.textContent = (+v.grade[k]).toFixed(2); });
}
$('curve').oninput = () => { const v = view(); v.curve = parseFloat($('curve').value); v.fov = Math.min(v.fov, maxFov(v.curve)); changed(); };
$('fov').oninput = () => { view().fov = parseFloat($('fov').value); changed(); };
$('roll').oninput = () => { view().roll = parseFloat($('roll').value); changed(); };
$('roll').ondblclick = () => { view().roll = 0; changed(); };
// ---- output size (the editor's)
const SHAPES = [['16:9', 'Landscape 16:9'], ['9:16', 'Portrait 9:16'], ['1:1', 'Square'], ['4:3', 'Landscape 4:3'], ['3:4', 'Portrait 3:4'], ['4:5', 'Portrait 4:5']];
const LEVELS = [[2160, '4K'], [1080, '1080p'], [540, '540p']];
const shapeRatio = name => { const m = /^([\d.]+)\s*[:x/]\s*([\d.]+)$/.exec(name), a = m ? +m[1] / +m[2] : parseFloat(name); return a > 0 && isFinite(a) ? a : 16 / 9; };
const sizeOf = (ratio, level) => { const ev = x => Math.max(2, Math.round(x / 2) * 2); return ratio >= 1 ? [ev(level * ratio), level] : [level, ev(level / ratio)]; };
function buildSizes() {
  const box = $('size'), shapes = SHAPES.slice(); box.innerHTML = '';
  if (!shapes.some(q => Math.abs(shapeRatio(q[0]) - S.aspect) < 1e-3)) shapes.unshift([S.aspect_name, 'As in the plan (' + S.aspect_name + ')']);
  let level = 2160; try { level = parseInt(localStorage.getItem('look360.photolevel'), 10) || level; } catch (e) { /* private window */ }
  for (const [name, title] of shapes) {
    const g = document.createElement('optgroup'), ratio = shapeRatio(name); g.label = title;
    for (const [lv, tag] of LEVELS) { const [w, h] = sizeOf(ratio, lv), o = document.createElement('option'); o.value = w + 'x' + h; o.dataset.shape = name; o.dataset.level = lv;
      o.textContent = `${w} x ${h}` + ((name === '16:9' || name === '9:16') ? ` (${tag})` : ''); if (Math.abs(ratio - S.aspect) < 1e-3 && lv === level) o.selected = true; g.append(o); }
    box.append(g);
  }
}
$('size').onchange = () => {
  const o = $('size').selectedOptions[0]; if (!o) return;
  try { localStorage.setItem('look360.photolevel', o.dataset.level); } catch (e) { /* private window */ }
  if (Math.abs(shapeRatio(o.dataset.shape) - S.aspect) > 1e-3) { S.aspect_name = o.dataset.shape; S.aspect = shapeRatio(o.dataset.shape); mkTargets(); fitCanvas(); setDirty(true); }
};
// ---- saving, leaving
async function save() {
  try { const j = await api('/api/save', {views, aspect: S.aspect_name}); setDirty(false); say('Saved ' + j.saved); }
  catch (e) { say('Not saved: ' + e.message, 6000); }
}
$('save').onclick = save;
addEventListener('keydown', e => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); save(); } });
const draftBody = () => JSON.stringify({views, sel, aspect: S.aspect_name, dirty});
$('lib').onclick = async () => {
  try { await fetch('/api/draft', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Look360': '1'}, body: draftBody()}); } catch (e) { /* the editor is gone */ }
  leaving = true; location.href = '/library';
};
addEventListener('pagehide', () => { if (S && S.library && !leaving) fetch('/api/draft', {method: 'POST', keepalive: true, headers: {'Content-Type': 'application/json', 'X-Look360': '1'}, body: draftBody()}).catch(() => 0); });
addEventListener('beforeunload', e => { if (dirty && !leaving) { e.preventDefault(); e.returnValue = ''; } });
addEventListener('resize', () => { if (S) fitCanvas(); });
// Info: what the photo says about itself and which files of the project belong to it (read when it is opened).
$('infobox').ontoggle = async () => {
  if (!$('infobox').open) return;
  const box = $('info');
  try {
    const d = await api('/api/info'); box.className = ''; box.innerHTML = '';
    for (const sec of d.sections) {
      const h = document.createElement('h3'); h.textContent = sec.title;
      const g = document.createElement('div'); g.style.cssText = 'display:grid;grid-template-columns:max-content minmax(0,1fr);gap:3px 12px;font-size:12px';
      for (const [label, value] of sec.rows) {
        const a = document.createElement('span'), b = document.createElement('span'); a.className = 'dim'; a.textContent = label;
        b.textContent = value; b.style.cssText = 'overflow-wrap:anywhere;user-select:text'; g.append(a, b);
      }
      box.append(h, g);
    }
  } catch (e) { box.className = 'dim'; box.textContent = 'Could not read the file: ' + e.message; }
};
async function start() {
  S = await api('/api/state');
  const left = S.library && S.draft && Array.isArray(S.draft.views) && S.draft.views.length ? S.draft : null;
  if (left && left.aspect) { S.aspect_name = left.aspect; S.aspect = shapeRatio(left.aspect); }
  views = left ? left.views : S.views; sel = left ? clamp(left.sel | 0, 0, views.length - 1) : 0;
  views.forEach(v => { v.roll = v.roll || 0; });
  $('title').textContent = 'Photo: ' + S.name; $('lib').style.display = S.library ? '' : 'none';
  if (!gl) { say('WebGL is not available in this browser: no picture.', 60000); return; }
  [prog, uni] = mkProg(FS, ['T', 'LOW', 'TON', 'M', 'CF', 'HW', 'D', 'G', 'MODE', 'LSZ', 'GA', 'GB', 'GC', 'GD']);
  [progDn, uniDn] = mkProg(FS_DN, ['A', 'SSZ']); [progTone, uniTone] = mkProg(FS_TONE, ['LOW', 'WIDE', 'WSZ', 'P', 'SH']);
  const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  mkTargets(); buildSizes(); buildLook(); buildViews(); fitCanvas(); sync(); setDirty(left ? !!left.dirty : false);
  // the sphere wraps round: with WebGL 2 the texture does too, so that no line shows at the back of the picture
  tex = mkTex(gl2 ? gl.REPEAT : gl.CLAMP_TO_EDGE);
  const img = new Image();
  img.onload = () => { gl.bindTexture(gl.TEXTURE_2D, tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img); loaded = true; need = true; };
  img.onerror = () => say('The stitched photo could not be loaded.', 60000);
  img.src = '/photo.jpg' + (maxTex < S.sphere[0] ? '?w=4096' : '');
  draw();
}
start().catch(e => say('Could not open the photo: ' + e.message, 60000));
</script></body></html>
"""
