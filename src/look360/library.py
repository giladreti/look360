"""look360 edit FOLDER: every clip of a folder on one page, each a click away from the editor.

The page (``/library``) lists the camera files of the folder with small pictures of each clip --
six along its length, shown as the mouse moves across the card -- its length, and whether a plan
exists.  A click opens the clip in the editor (:mod:`look360.editor`), on the same address; the
editor's "All clips" leads back.  One clip is open at a time, but every clip that was opened
keeps its editor for the session: its preparation is not repeated, and the page's state when it
left (unsaved changes, the playhead) is handed back when the clip is opened again.

The pictures are cut from the camera's low-resolution ``.lrv`` where there is one (a seek and one
frame each, about a second), level with the horizon by the clip's own gyro track and looking
where the front lens points; they are kept under ``processed/proxies/thumbs``.  The preview video
the editor needs is stitched the first time a clip is opened, as ``look360 edit CLIP.insv`` does.
"""

from __future__ import annotations

import http.server
import json
import os
import math
import re
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

from .editor import Editor, _Handler, editor_proxy, open_target
from .gyro import build_flowstate_rotations, world_to_v360
from .media import inspect, paired_proxy
from .metadata import recording_date
from .photo import PhotoEditor, photo_html, photo_thumb, sphere_thumb
from .stitch import _lens_parts, _preview_size, dual_lens_graph, v_fov
from .util import LookError, run, wrap_deg

THUMBS = 6                                  # pictures per clip, evenly along its length
THUMB_SIZE = (480, 270)
_LENS_KINDS = ("dfisheye", "dual2", "equirect")
_STAMP = re.compile(r"^(?:VID|IMG)_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})_\d+_(\d+)$")
_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def clip_thumb(insv: Path, out: Path, frac: float, *, info=None, size: tuple[int, int] = THUMB_SIZE,
               fov: float = 110.0) -> Path:
    """A small flat picture of a clip at ``frac`` of its length: level with the horizon (the clip's
    gyro track) and looking where the camera's front lens points, from the camera's low-resolution
    file when there is one.  In camera coordinates such pictures lie on their side whenever the
    camera does (a chest mount on a zipline).

    The view looks along the front lens' heading and as far up or down as that lens does (up to
    45 degrees), so it is cut from that lens alone: one projection, a third of a second.  A level
    view from a camera that points down runs off the top of the lens image; stitching the two
    lenses for it took three seconds a picture (the stitch's seam mask and colour match are made
    for whole clips).  Only a lens that points more than 60 degrees up or down is stitched.
    ``info`` is what :func:`look360.media.inspect` says about the file the picture is cut from (the
    ``.lrv``, else the camera file): telling how the lenses are packed costs two seconds, so the
    caller keeps it."""
    if info is None:
        info = inspect(paired_proxy(insv) or insv)
    if info.kind not in _LENS_KINDS:
        raise LookError(f"{info.path.name}: no picture can be cut from this file ({info.kind})")
    src = info.path
    fps = float(info.fps or 30.0)
    f = max(0, int(round(frac * max(0.0, info.duration - 0.3) * fps)))
    yaw = pitch = roll = 0.0
    tilt = 0.0
    try:
        rot = build_flowstate_rotations(insv, horizon_lock=True)
    except Exception:                                                   # noqa: BLE001  (no gyro: camera coordinates)
        rot = None
    if rot:
        fi = min(len(rot) - 1, f)
        ahead = rot[fi][2]                  # the front lens' direction in the level world (rotations are world -> camera)
        tilt = math.degrees(math.asin(max(-1.0, min(1.0, ahead[1]))))
        yaw, pitch, roll = world_to_v360(rot, fi, math.degrees(math.atan2(ahead[0], ahead[2])),
                                         max(-45.0, min(45.0, tilt)) if abs(tilt) <= 60.0 else 0.0)
    w, h = size
    view = (f"flat:yaw={wrap_deg(yaw):.4f}:pitch={pitch:.4f}:roll={roll:.4f}:h_fov={fov:g}:"
            f"v_fov={v_fov(fov, w, h):.4f}:w={w}:h={h}:interp=line[o]")
    if info.kind == "equirect":                         # a preview file that is stitched already
        graph = f"[0:v]v360=equirect:{view}"
    elif abs(tilt) <= 60.0:
        lines, front, rear = _lens_parts(info, False)
        lens = info.lens_fov
        graph = ";".join(lines + [f"{front}v360=fisheye:ih_fov={lens:g}:iv_fov={lens:g}:{view[5:]}".replace("v360=fisheye:", "v360=fisheye:flat:", 1),
                                  f"{rear}nullsink"])
    else:
        pw, ph = _preview_size(w, fov)
        graph = dual_lens_graph(info, pw, ph, label="[eq]") + f";[eq]v360=equirect:{view}"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.jpg")
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, (f - 0.5) / fps):.5f}", "-i", src,
         "-filter_complex", graph, "-map", "[o]", "-frames:v", "1", "-q:v", "4", tmp])
    tmp.replace(out)
    return out


class Library:
    """The clips of a folder, and the editors of those that were opened in this session."""

    def __init__(self, root: Path):
        self.plan_files: dict[str, Path] = {}
        self.root = self._clip_folder(Path(root))
        self.lock = threading.Lock()
        self.thumb_lock = threading.Lock()
        self.info_lock = threading.Lock()
        self.editors: dict[str, Editor] = {}
        self.active: Editor | None = None
        self.active_key = ""
        self.opening = {"clip": "", "state": "idle", "stage": "", "started": 0.0, "error": ""}
        self.thumb_dir = Path.cwd() / "processed" / "proxies" / "thumbs"
        try:
            self.kinds = json.loads((self.thumb_dir / "kinds.json").read_text())
        except (OSError, ValueError):
            self.kinds = {}
        self.clips: dict[str, dict] = {}
        for p in sorted(self.root.iterdir()):
            if p.suffix.lower() == ".insv" and p.is_file() and _KEY.match(p.stem):
                m = _STAMP.match(p.stem)
                day, clock = self._when(p, m)
                self.clips[p.stem] = {
                    "key": p.stem, "path": p, "mb": round(p.stat().st_size / 1e6),
                    "date": day, "time": clock, "number": m.group(7) if m else "",
                    "duration": None,
                }
            elif p.suffix.lower() == ".insp" and p.is_file() and _KEY.match(p.stem):
                m = _STAMP.match(p.stem)
                day, clock = self._when(p, m)
                self.clips[p.stem] = {
                    "key": p.stem, "path": p, "mb": round(p.stat().st_size / 1e6), "photo": True,
                    "date": day, "time": clock, "number": m.group(7) if m else "",
                    "duration": 0.0,
                }
        if not self.clips:
            raise LookError(f"no camera files (.insv, .insp) in {self.root}")
        self.photo_dir = Path.cwd() / "processed" / "proxies" / "photos"
        self.kernel_dir = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "look360" / "kernels"
        threading.Thread(target=self._measure, daemon=True).start()

    @staticmethod
    def _clip_folder(root: Path) -> Path:
        """``root`` itself, or the card's ``DCIM/Camera*`` folder when ``root`` is the card."""
        if not root.is_dir():
            raise LookError(f"not a folder: {root}")
        ours = (".insv", ".insp")
        if any(p.suffix.lower() in ours for p in root.iterdir()):
            return root
        for sub in sorted(root.glob("DCIM/*")) + sorted(root.glob("*")):
            if sub.is_dir() and any(p.suffix.lower() in ours for p in sub.iterdir()):
                return sub
        return root

    def _info(self, c: dict):
        """What the clip's small file is: its length and how its lenses are packed.  Telling a packed
        dual fisheye from a stitched preview means looking at a frame (two seconds), so the answer
        is kept next to the pictures and asked for only when a clip's first picture is."""
        with self.info_lock:
            if c.get("info") is None:
                src = paired_proxy(c["path"]) or c["path"]
                tag = f"{src.name}:{src.stat().st_size}"
                known = self.kinds.get(c["key"])
                if isinstance(known, list) and len(known) == 3 and known[0] == tag:
                    c["info"] = inspect(c["path"].with_name(known[2]), kind=known[1])
                else:
                    info = inspect(src)
                    if info.kind not in _LENS_KINDS and src != c["path"]:        # a small file that cannot be read: the camera file itself
                        info = inspect(c["path"])
                    c["info"] = info
                    self.kinds[c["key"]] = [tag, info.kind, info.path.name]
                    try:
                        self.thumb_dir.mkdir(parents=True, exist_ok=True)
                        (self.thumb_dir / "kinds.json").write_text(json.dumps(self.kinds))
                    except OSError:
                        pass
            return c["info"]

    def _measure(self) -> None:
        """Lengths of the clips, in the background (a probe each, a tenth of a second)."""
        for c in list(self.clips.values()):
            if c.get("photo"):
                continue
            try:
                src = paired_proxy(c["path"]) or c["path"]
                c["duration"] = round(float(inspect(src, kind="dfisheye").duration), 1)       # the layout does not matter here
            except Exception:                                           # noqa: BLE001
                c["duration"] = 0.0

    @staticmethod
    def _when(path: Path, m) -> tuple[str, str]:
        """The day and time of a recording: what the file's metadata says (`look360 metadata set date`
        changes that and leaves the name alone), else what its name says."""
        try:
            when, source = recording_date(path)
        except (LookError, OSError):
            when, source = None, ""
        if when is not None and not (source == "file time" and m):
            return f"{when:%Y-%m-%d}", f"{when:%H:%M:%S}"
        return (f"{m.group(1)}-{m.group(2)}-{m.group(3)}", f"{m.group(4)}:{m.group(5)}:{m.group(6)}") if m else ("", "")

    def plan_path(self, key: str) -> Path:
        """Where a clip's or photo's plan is kept: ``plans/NAME.json``, unless the editor was started
        with another plan file for it."""
        return self.plan_files.get(key) or Path.cwd() / "plans" / f"{key}.json"

    # ---- what the page shows
    def listing(self) -> dict:
        out = []
        for c in self.clips.values():
            plan = self.plan_path(c["key"])
            shots = None
            if plan.is_file():
                try:
                    doc = json.loads(plan.read_text())
                    shots = len(doc.get("views" if c.get("photo") else "shots", []))
                except (OSError, ValueError, AttributeError):
                    shots = 0
            ed = self.editors.get(c["key"])
            out.append({"key": c["key"], "date": c["date"], "time": c["time"], "number": c["number"], "mb": c["mb"],
                        "duration": c["duration"], "shots": shots, "opened": ed is not None, "photo": bool(c.get("photo")),
                        "open": c["key"] == self.active_key,
                        "unsaved": bool(ed and ed.draft and ed.draft.get("dirty")),
                        "preview": (self.photo_dir / f"{c['key']}.jpg").is_file() if c.get("photo") else self._has_proxy(c["path"])})
        out.sort(key=lambda c: (c["date"], c["time"], c["key"]))         # by when it was recorded, which the name need not say
        return {"root": str(self.root), "clips": out, "thumbs": THUMBS, "opening": dict(self.opening)}

    @staticmethod
    def _has_proxy(insv: Path) -> bool:
        return any((d / "processed" / "proxies" / f"{insv.stem}.mp4").is_file() for d in (Path.cwd(), insv.parent))

    def thumb(self, key: str, k: int) -> Path:
        if key not in self.clips or not 0 <= k < THUMBS:
            raise LookError("no such picture")
        out = self.thumb_dir / f"{key}_{k}.jpg"
        if not out.is_file():
            with self.thumb_lock:                       # one at a time: the page asks for dozens at once
                if not out.is_file():
                    if self.clips[key].get("photo"):
                        sphere, meta = self.photo_dir / f"{key}.jpg", self.photo_dir / f"{key}.json"
                        if sphere.is_file() and meta.is_file():     # stitched already: level views all round
                            sphere_thumb(sphere, json.loads(meta.read_text()).get("rotation"), out, k)
                        else:
                            photo_thumb(self.clips[key]["path"], out, k)
                    else:
                        clip_thumb(self.clips[key]["path"], out, (k + 0.5) / THUMBS, info=self._info(self.clips[key]))
        return out

    # ---- opening a clip in the editor
    def open(self, key: str) -> dict:
        if key not in self.clips:
            raise LookError("no such clip")
        with self.lock:
            if key in self.editors:
                self.active, self.active_key = self.editors[key], key
                return {"ready": True}
            if self.opening["state"] == "running":
                if self.opening["clip"] != key:
                    raise LookError(f"{self.opening['clip']} is still being prepared")
                return {"ready": False}
            self.opening = {"clip": key, "state": "running", "stage": "reading the clip", "started": time.time(), "error": ""}
        threading.Thread(target=self._open, args=(key,), daemon=True).start()
        return {"ready": False}

    def _open(self, key: str) -> None:
        try:
            if self.clips[key].get("photo"):
                insp = self.clips[key]["path"]
                if not (self.photo_dir / f"{key}.jpg").is_file():
                    self.opening["stage"] = "stitching the photo (once)"
                fresh = not (self.photo_dir / f"{key}.jpg").is_file()
                ed = PhotoEditor(self.plan_path(key), insp, Path.cwd() / "clips" / key / "editor",
                                 self.photo_dir, kernel_dir=self.kernel_dir / "photo")
                if fresh:                               # its small pictures can now come from the sphere
                    for old in self.thumb_dir.glob(f"{key}_*.jpg"):
                        old.unlink(missing_ok=True)
                ed.library = True
                with self.lock:
                    self.editors[key] = ed
                    self.active, self.active_key = ed, key
                    self.opening = {"clip": key, "state": "ready", "stage": "", "started": 0.0, "error": ""}
                return
            plan_path, plan, insv = open_target(self.clips[key]["path"])
            if not self._has_proxy(insv) and not plan.get("source"):
                self.opening["stage"] = "stitching the preview video from the camera's small file (once per clip)"
            proxy = editor_proxy(plan, insv, show_progress=False)
            self.opening["stage"] = "reading the gyro track"
            ed = Editor(plan_path, plan, insv, proxy, Path.cwd() / "clips" / plan_path.stem / "editor")
            ed.library = True
            ed.prepare_stills()
            with self.lock:
                self.editors[key] = ed
                self.active, self.active_key = ed, key
                self.opening = {"clip": key, "state": "ready", "stage": "", "started": 0.0, "error": ""}
        except Exception as exc:                                        # noqa: BLE001
            self.opening = {"clip": key, "state": "failed", "stage": "", "started": 0.0, "error": str(exc)}

    def close(self) -> None:
        for ed in self.editors.values():
            getattr(ed, "close", ed.cancel)()           # (a photo's editor only has renders to stop)


class _LibHandler(_Handler):
    """The editor's handler with a folder in front of it: ``/library`` and what that page asks
    for are answered here, everything else goes to the editor of the clip that is open."""
    lib: Library

    @property
    def ed(self) -> Editor | None:                                      # type: ignore[override]
        return self.lib.active

    def do_GET(self):
        if not self._ok_host():
            return self._json({"error": "bad host"}, 403)
        path = self.path.split("?")[0]
        if path == "/library" or (path in ("/", "/index.html") and self.lib.active is None):
            return self._send(200, LIBRARY_HTML.encode(), "text/html; charset=utf-8")
        if path == "/api/lib":
            return self._json(self.lib.listing())
        m = re.match(r"^/lib/thumb/([^/]+)/(\d+)\.jpg$", path)
        if m:
            try:
                return self._file(self.lib.thumb(m.group(1), int(m.group(2))), "image/jpeg")
            except (LookError, OSError) as exc:
                return self._json({"error": str(exc)}, 404)
        if self.lib.active is None:
            return self._json({"error": "no clip is open"}, 409)
        if isinstance(self.lib.active, PhotoEditor):
            return self._photo_get(self.lib.active, path)
        return super().do_GET()

    def _photo_get(self, ph: PhotoEditor, path: str):
        if path in ("/", "/index.html"):
            return self._send(200, photo_html().encode(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self._json(ph.state())
        if path == "/api/info":
            try:
                return self._json(ph.file_info())
            except (LookError, OSError) as exc:
                return self._json({"error": str(exc)}, 500)
        if path == "/photo.jpg":
            m = re.search(r"[?&]w=(\d+)", self.path)
            try:
                return self._file(ph.sphere_file(int(m.group(1)) if m else None), "image/jpeg")
            except LookError as exc:
                return self._json({"error": str(exc)}, 500)
        if path.startswith("/out/"):
            name = path[5:]
            if re.match(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.jpg$", name) and (ph.out_dir / name).is_file():
                return self._file(ph.out_dir / name, "image/jpeg")
        return self._json({"error": "not found"}, 404)

    def _photo_post(self, ph: PhotoEditor):
        if not self._ok_host() or self.headers.get("X-Look360") != "1":
            return self._json({"error": "forbidden"}, 403)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 96_000_000:
                return self._json({"error": "too large"}, 400)
            raw = self.rfile.read(n)
            path = self.path.split("?")[0]
            if path == "/api/picture":
                q = re.search(r"[?&]name=([^&]+)", self.path)
                out = ph.picture(urllib.parse.unquote(q.group(1)) if q else "", raw)
                return self._json({"saved": str(out), "name": out.name})
            if path == "/api/enhance":
                return self._json({"grade": ph.enhance(raw)})
            body = json.loads(raw or b"{}")
            if path == "/api/save":
                return self._json({"saved": str(ph.save(body.get("views"), body.get("aspect")))})
            if path == "/api/draft":
                ph.draft = body if isinstance(body.get("views"), list) else None
                return self._json({"kept": ph.draft is not None})
        except (LookError, ValueError, KeyError, TypeError) as exc:
            return self._json({"error": str(exc)}, 400)
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path == "/api/lib/open":
            if not self._ok_host() or self.headers.get("X-Look360") != "1":
                return self._json({"error": "forbidden"}, 403)
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}") if n < 100_000 else {}
                return self._json(self.lib.open(str(body.get("clip", ""))))
            except (LookError, ValueError) as exc:
                return self._json({"error": str(exc)}, 400)
        if self.lib.active is None:
            return self._json({"error": "no clip is open"}, 409)
        if isinstance(self.lib.active, PhotoEditor):
            return self._photo_post(self.lib.active)
        return super().do_POST()


def serve_library(root: Path, *, port: int = 8124, open_browser: bool = True, first: str | None = None,
                  first_plan: Path | None = None) -> None:
    """Serve the clips and photos of ``root`` (a folder of camera files, or an SD card) and their
    editors; ``first`` names one to open right away."""
    lib = Library(root)
    if first and first_plan:                    # started with a plan file of its own: that is the one to read and write
        lib.plan_files[first] = Path(first_plan).resolve()
    if first:
        print(f"opening {first} ...")
        lib.open(first)
        while lib.opening["state"] == "running":
            time.sleep(0.3)
        if lib.opening["state"] == "failed":
            raise LookError(lib.opening["error"] or f"could not open {first}")
    handler = type("Handler", (_LibHandler,), {"lib": lib})
    http.server.ThreadingHTTPServer.allow_reuse_address = True
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        url = f"http://127.0.0.1:{port}/" + ("" if first else "library")
        n_photo = sum(1 for c in lib.clips.values() if c.get("photo"))
        print(f"{len(lib.clips) - n_photo} clips and {n_photo} photos in {lib.root}  ->  {url}   (Ctrl-C to stop)")
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:                                           # noqa: BLE001
                pass
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopping")
        finally:
            lib.close()


LIBRARY_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>look360 - clips</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#14161a;--panel:#1d2026;--line:#30343d;--text:#e6e8ec;--dim:#9aa1ad;--acc:#4da3ff;--warn:#ffb454;--bad:#ff6b6b;--ok:#6fdc8c}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header{position:sticky;top:0;z-index:2;display:flex;gap:14px;align-items:baseline;flex-wrap:wrap;padding:14px 20px;background:var(--bg);border-bottom:1px solid var(--line)}
h1{font-size:16px;margin:0;font-weight:600}
.dim{color:var(--dim)}
#filter{margin-left:auto;background:var(--panel);border:1px solid var(--line);color:var(--text);border-radius:5px;padding:6px 9px;min-width:180px}
#days{padding:6px 20px 40px}
h2{font-size:12px;font-weight:600;letter-spacing:.06em;text-transform:uppercase;color:var(--dim);margin:22px 0 10px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:14px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden;cursor:pointer;padding:0;color:inherit;font:inherit;text-align:left;display:block;width:100%}
.card:hover,.card:focus-visible{border-color:var(--acc);outline:none}
.card.now{border-color:var(--ok)}
.pic{position:relative;aspect-ratio:16/9;background:#0d0f12;overflow:hidden}
.pic img{width:100%;height:100%;object-fit:cover;display:block}
.pic .len{position:absolute;right:6px;bottom:6px;background:rgba(0,0,0,.72);border-radius:4px;padding:1px 6px;font-size:12px;font-variant-numeric:tabular-nums}
.pic .bar{position:absolute;left:0;bottom:0;height:3px;background:var(--acc);width:0;opacity:0;transition:opacity .15s}
.card:hover .bar{opacity:1}
.meta{padding:8px 10px 10px}
.meta b{font-weight:600}
.tags{display:flex;gap:6px;flex-wrap:wrap;margin-top:5px;min-height:20px}
.tag{font-size:11px;border:1px solid var(--line);border-radius:10px;padding:0 7px;color:var(--dim)}
.tag.plan{color:var(--acc);border-color:var(--acc)} .tag.warn{color:var(--warn);border-color:var(--warn)} .tag.ok{color:var(--ok);border-color:var(--ok)}
#wait{position:fixed;inset:0;background:rgba(10,11,13,.82);display:flex;align-items:center;justify-content:center;z-index:5}
#wait[hidden]{display:none}
#wait div{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:22px 26px;max-width:460px}
#wait p{margin:6px 0 0}
#wait button{margin-top:14px;background:#2a2e36;border:1px solid var(--line);color:var(--text);border-radius:5px;padding:5px 12px;cursor:pointer}
</style></head><body>
<header><h1>Clips and photos</h1><span id="where" class="dim"></span><span id="count" class="dim"></span><input id="filter" type="search" placeholder="filter: date, number, photo" aria-label="filter the clips"></header>
<div id="days"></div>
<div id="wait" hidden><div><b id="wname"></b><p id="wstage" class="dim"></p><p id="werr" style="color:var(--bad)"></p><button id="wclose" hidden>Close</button></div></div>
<script>
'use strict';
const $ = id => document.getElementById(id);
async function api(path, body) {
  const r = await fetch(path, body ? {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Look360': '1'}, body: JSON.stringify(body)} : {});
  const j = await r.json().catch(() => ({error: 'bad answer from the server'}));
  if (!r.ok || j.error) throw new Error(j.error || r.statusText);
  return j;
}
const clock = s => s == null ? '' : s >= 3600 ? `${Math.floor(s / 3600)}:${String(Math.floor(s / 60) % 60).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}` : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
let L = null, poll = null;
function card(c) {
  const b = document.createElement('button'); b.className = 'card' + (c.open ? ' now' : ''); b.dataset.key = c.key;
  b.title = 'open ' + c.key + ' in the editor';
  const pic = document.createElement('div'); pic.className = 'pic';
  const im = document.createElement('img'); im.alt = ''; im.loading = 'lazy'; im.src = `/lib/thumb/${c.key}/${Math.floor(L.thumbs / 3)}.jpg`;
  im.onerror = () => { im.style.visibility = 'hidden'; };       // a file no picture can be cut from: the card stays, dark
  const len = document.createElement('span'); len.className = 'len'; len.textContent = c.photo ? 'photo' : clock(c.duration);
  const bar = document.createElement('span'); bar.className = 'bar';
  pic.append(im, len, bar);
  // the mouse across the picture runs through the clip
  // (a clip: the mouse runs through its length; a photo: it looks around, front lens then rear)
  pic.onmousemove = e => { const r = pic.getBoundingClientRect(), u = Math.min(0.999, Math.max(0, (e.clientX - r.left) / r.width)), k = Math.floor(u * L.thumbs);
    bar.style.width = (100 * u) + '%'; if (im.dataset.k !== String(k)) { im.dataset.k = k; im.src = `/lib/thumb/${c.key}/${k}.jpg`; } };
  // The picture goes back to its own when the mouse leaves the card, not the picture: on the way to the title below
  // the bar stayed (it belongs to the card) while the picture jumped back, and the two no longer agreed.
  b.onmouseleave = () => { im.dataset.k = ''; im.src = `/lib/thumb/${c.key}/${Math.floor(L.thumbs / 3)}.jpg`; bar.style.width = '0'; };
  const meta = document.createElement('div'); meta.className = 'meta';
  const l1 = document.createElement('div'); l1.innerHTML = `<b></b> <span class="dim"></span>`;
  l1.firstChild.textContent = c.time || c.key; l1.lastChild.textContent = (c.number ? 'no. ' + c.number + ' · ' : '') + (c.mb >= 1000 ? (c.mb / 1000).toFixed(1) + ' GB' : c.mb + ' MB');
  const tags = document.createElement('div'); tags.className = 'tags';
  const tag = (text, cls, tip) => { const s = document.createElement('span'); s.className = 'tag ' + (cls || ''); s.textContent = text; if (tip) s.title = tip; tags.append(s); };
  if (c.open) tag('open in the editor', 'ok');
  if (c.unsaved) tag('unsaved changes', 'warn', 'kept until the editor is stopped: open the clip and save the plan');
  const unit = c.photo ? 'view' : 'shot';
  if (c.shots != null) tag(c.shots === 1 ? `plan: 1 ${unit}` : `plan: ${c.shots} ${unit}s`, 'plan');
  if (!c.preview && !c.photo) tag('first opening takes a while', '', 'the preview video is stitched from the camera\'s small file the first time');
  meta.append(l1, tags); b.append(pic, meta);
  b.onclick = () => openClip(c.key);
  return b;
}
function show() {
  const q = $('filter').value.trim().toLowerCase(), box = $('days'); box.innerHTML = '';
  const clips = L.clips.filter(c => !q || (c.key + ' ' + c.date + ' ' + c.time + ' ' + c.number + (c.photo ? ' photo' : ' clip video')).toLowerCase().includes(q));
  const nP = clips.filter(c => c.photo).length, all = `${clips.length - nP} clips, ${nP} photos`;
  $('where').textContent = L.root; $('count').textContent = clips.length === L.clips.length ? all : all + ` (of ${L.clips.length})`;
  let day = null, grid = null;
  for (const c of clips) {
    if (c.date !== day) { day = c.date; const h = document.createElement('h2'); h.textContent = day || 'clips'; grid = document.createElement('div'); grid.className = 'grid'; box.append(h, grid); }
    grid.append(card(c));
  }
  if (!clips.length) box.innerHTML = '<p class="dim">No clip matches.</p>';
}
async function load() { L = await api('/api/lib'); show(); if (L.clips.some(c => c.duration == null)) setTimeout(load, 1500); }
// (lengths come in one by one in the background; photos have none)
async function openClip(key) {
  $('wait').hidden = false; $('wname').textContent = key; $('wstage').textContent = 'opening ...'; $('werr').textContent = ''; $('wclose').hidden = true;
  clearInterval(poll);
  const fail = msg => { clearInterval(poll); $('wstage').textContent = ''; $('werr').textContent = msg; $('wclose').hidden = false; };
  try {
    const r = await api('/api/lib/open', {clip: key});
    if (r.ready) { location.href = '/'; return; }
  } catch (e) { fail(e.message); return; }
  poll = setInterval(async () => {
    try {
      const s = (await api('/api/lib')).opening;
      if (s.clip !== key) return;
      if (s.state === 'ready') { clearInterval(poll); location.href = '/'; }
      else if (s.state === 'failed') fail(s.error || 'could not open the clip');
      else $('wstage').textContent = s.stage + ' ... ' + clock(Math.max(0, Date.now() / 1000 - s.started));
    } catch (e) { fail('the editor does not answer: ' + e.message); }
  }, 1000);
}
$('wclose').onclick = () => { $('wait').hidden = true; };
$('filter').oninput = show;
load().catch(e => { $('days').innerHTML = '<p style="color:var(--bad)"></p>'; $('days').firstChild.textContent = 'Could not read the folder: ' + e.message; });
</script></body></html>
"""
