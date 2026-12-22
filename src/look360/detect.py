"""People, animals and vehicles in flat views of the sphere: the editor's finder.

The editor's page cuts flat views out of the sphere and used to look at every one of them with a
small detector that runs in the browser (EfficientDet-Lite2, 448 px).  This module looks at them
on the editor's side instead, with YOLOE-26n (Ultralytics' open-vocabulary YOLO, the nano
segmentation model: every box comes with the outline of the thing in it) through onnxruntime.  Measured on 23 test
views with 39 people, most of them far away (AGENTS.md, Section 2, item 16): found in a view of
60 degrees 29, in a view of their own 31-33 -- the browser's detector 14 in its wide view and 27
in a view of their own -- at 74 ms a view of 640 px and 40 ms at 448 px on four cores (the
browser's: 85 ms).  D-FINE-S found a few more (33 / 34) at four times the time; SAM 3, which was
asked for first, found everybody who was to be seen at 33-55 s and 5 GB a view.

The model answers to words, and the words are baked into it once: the first time the finder is
used, the weights (12 MB) and a text encoder (254 MB) are fetched, checked against the SHA-256 of
the files that were tested, and exported for onnxruntime with the list of names below (11 MB).
All three are kept in the cache folder, so another list of names needs an export, not a download.  That step needs the ``ultralytics`` package (AGPL-3.0; it brings
torch); running the finder afterwards needs only onnxruntime and numpy.  Where any of this is
missing the page falls back to the detector in the browser.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

FINDER_TITLE = "YOLOE-26n"
FINDER_SIZE = 640                 # px of a wide view; a narrow one is asked for at 448 px by the page
FINDER_FLOOR = 0.05               # boxes below this are not reported
# what the finder is asked for: the page's DET_LABELS, by the names the model was taught (COCO's)
FINDER_NAMES = ("person", "bicycle", "car", "motorcycle", "bus", "truck", "boat", "bird", "cat", "dog", "horse",
                "sheep", "cow", "elephant", "bear", "zebra", "giraffe") + (
    # Words for scenery, FINDER_LAND.  Not to be believed as names -- a sea stack is "person" at 0.36 in one frame and
    # "sea stack" at 0.32 in the next -- but with them the model draws a box and an outline around such things far
    # more often (a round rock in the sea: in 3 of 12 frames without them, 0.07-0.21; in 8 of 12 with, up to 0.41).
    # What the page does with those boxes is decided by how the thing stands apart from what is around it (``sep``).
                "sea stack", "rock in the sea", "island", "mountain peak")
FINDER_LAND = ("sea stack", "rock in the sea", "island", "mountain peak")
_WEIGHTS = ("yoloe-26n-seg.pt", "1741c1f8da3cea47e2c01829c334a50dc0b9bbd05e685b90a3ce84fae32c8c1b")
_TEXT = ("mobileclip2_b.ts", "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f")
_EXPORTED = "yoloe-26n-seg.look360.2.onnx"          # the weights with FINDER_NAMES baked in; beside it NAME.json says so

_EXPORT = r"""
import json, sys
from ultralytics import YOLOE, __version__
names = json.loads(sys.argv[2])
model = YOLOE(sys.argv[1])
model.set_classes(names, model.get_text_pe(names))
print("EXPORTED " + json.dumps({"onnx": str(model.export(format="onnx", imgsz=640, dynamic=True, simplify=False, verbose=False)), "ultralytics": __version__}))
"""


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for part in iter(lambda: fh.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def _exported(model_dir: Path) -> Path | None:
    """The exported model in ``model_dir`` (or in the user's own cache folder), if it is the one for these names."""
    for folder in (Path(model_dir), Path.home() / ".cache" / "look360" / "models"):
        onnx, note = folder / _EXPORTED, folder / (_EXPORTED + ".json")
        try:
            said = json.loads(note.read_text())
            if onnx.is_file() and said.get("names") == list(FINDER_NAMES) and said.get("weights") == _WEIGHTS[1]:
                return onnx
        except (OSError, ValueError):
            pass
    return None


def _kept(model_dir: Path, name: str) -> Path | None:
    """A file the export needs, if it was kept from an earlier one (only checked files are put there)."""
    for folder in (Path(model_dir), Path.home() / ".cache" / "look360" / "models"):
        if (folder / name).is_file():
            return folder / name
    return None


def downloaded(model_dir: Path) -> bool:
    """Whether the model can be prepared without the internet."""
    return all(_kept(model_dir, name) is not None for name, _ in (_WEIGHTS, _TEXT))


def why_not(model_dir: Path) -> str:
    """Empty if the finder can run (or can be made ready) here; else what is missing."""
    try:
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
    except Exception as exc:                                             # noqa: BLE001
        return f"onnxruntime and numpy are needed for it ({exc})"
    if _exported(model_dir) is None:
        import importlib.util
        if importlib.util.find_spec("ultralytics") is None:
            return ("its model has to be prepared once, and that needs the ultralytics package "
                    "(pip install 'look360[finder]', or uv sync --extra finder)")
    return ""


def ensure_model(model_dir: Path) -> Path:
    """The finder's model, exported on first use: fetches the weights and the text encoder (266 MB, once),
    refuses them if they are not the files that were tested, and keeps them beside the export (11 MB)."""
    have = _exported(model_dir)
    if have is not None:
        return have
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="finder_", dir=model_dir) as tmp:
        for name, sha in (_WEIGHTS, _TEXT):         # what an earlier export fetched is used again, if it is still whole
            kept = _kept(model_dir, name)
            if kept is not None and _sha(kept) == sha:
                (Path(tmp) / name).symlink_to(kept.resolve())
        # in a process of its own: torch stays out of the editor, and what ultralytics downloads lands in tmp
        # (YOLO_AUTOINSTALL: ultralytics would otherwise pip-install what it misses, from GitHub, without asking)
        env = dict(os.environ, YOLO_VERBOSE="false", YOLO_AUTOINSTALL="false")
        run = subprocess.run([sys.executable, "-c", _EXPORT, _WEIGHTS[0], json.dumps(list(FINDER_NAMES))],
                             cwd=tmp, env=env, capture_output=True, text=True, timeout=1800)
        good = set()
        for name, sha in (_WEIGHTS, _TEXT):         # kept even if the export failed: the next try need not fetch them
            got = Path(tmp) / name
            if got.is_file() and _sha(got) == sha:
                good.add(name)
                if not got.is_symlink():
                    os.replace(got, model_dir / name)
        said = next((json.loads(line[9:]) for line in run.stdout.splitlines() if line.startswith("EXPORTED ")), None)
        if run.returncode != 0 or said is None:
            tail = (run.stderr or run.stdout).strip().splitlines()[-1:] or ["no output"]
            raise RuntimeError(f"the finder's model could not be prepared ({tail[0][:200]}); it needs the internet once")
        for name, _ in (_WEIGHTS, _TEXT):
            if name not in good:
                raise RuntimeError(f"{name}: the download is not the file that was tested (checksum differs); not used")
        onnx = Path(said["onnx"])
        if not onnx.is_absolute():
            onnx = Path(tmp) / onnx
        target = model_dir / _EXPORTED
        shutil.move(str(onnx), str(target) + ".part")
        os.replace(str(target) + ".part", target)
        (model_dir / (_EXPORTED + ".json")).write_text(json.dumps(
            {"names": list(FINDER_NAMES), "weights": _WEIGHTS[1], "text": _TEXT[1], "ultralytics": said.get("ultralytics")}))
    return target


class Finder:
    """One loaded model; :meth:`find` may be called from several request threads (they take turns)."""

    def __init__(self, model: Path):
        import numpy as np
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.np = np
        self.session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.lock = threading.Lock()
        try:                                        # outlines are traced with OpenCV where it is there (it comes with ultralytics)
            import cv2
            self.cv2 = cv2
        except Exception:                                                # noqa: BLE001
            self.cv2 = None

    def _apart(self, coef, proto, small, x0: int, x1: int, y0: int, y1: int) -> float | None:
        """How a thing stands apart from what is around it: the distance between its mean colour and that of
        a ring around it, over how much the ring's own colours vary (``small``: the view at the size of
        the mask, as Lab or a stand-in for it).  A rock in the sea, a boat on a lake, a peak against the sky:
        3 and more; a rock among rocks, a house among houses: 1-2."""
        np = self.np
        mh, mw = proto.shape[1], proto.shape[2]
        pad = max(3, int(0.35 * max(x1 - x0, y1 - y0)))
        X0, X1, Y0, Y1 = max(0, x0 - pad), min(mw, x1 + pad), max(0, y0 - pad), min(mh, y1 + pad)
        m = np.zeros((Y1 - Y0, X1 - X0), dtype=bool)
        m[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = np.tensordot(coef, proto[:, y0:y1, x0:x1], axes=1) > 0
        n = int(m.sum())
        if n < 6:
            return None

        def grow(a, r):
            out = a.copy()
            for _ in range(r):
                b = out.copy()
                b[1:] |= out[:-1]; b[:-1] |= out[1:]; b[:, 1:] |= out[:, :-1]; b[:, :-1] |= out[:, 1:]
                out = b
            return out

        ring = grow(m, max(2, int(0.3 * n ** 0.5))) & ~grow(m, 1)
        if int(ring.sum()) < 8:
            return None
        px = small[Y0:Y1, X0:X1]
        inner, outer = px[m], px[ring]
        return round(float(np.linalg.norm(inner.mean(0) - outer.mean(0)) / (outer.std(0).mean() + 2.0)), 2)

    def _outline(self, coef, proto, cx: float, cy: float, w: float, h: float, size: int, small=None):
        """The outline of the thing in a box, as ``[[x, y], ...]`` in shares of the view: the model's mask
        for that box (its 32 numbers times the view's 32 prototype pictures, a quarter of the view's
        size), enlarged where the thing is small, and the border of its largest piece traced.  With
        ``small`` (the view at the mask's size) -> ``(outline, how it stands apart)``."""
        if small is not None:
            np = self.np
            mh, mw = proto.shape[1], proto.shape[2]
            k = mw / size
            x0, x1 = max(0, int(np.floor((cx - w / 2) * k)) - 1), min(mw, int(np.ceil((cx + w / 2) * k)) + 1)
            y0, y1 = max(0, int(np.floor((cy - h / 2) * k)) - 1), min(mh, int(np.ceil((cy + h / 2) * k)) + 1)
            line = self._outline(coef, proto, cx, cy, w, h, size)
            return line, (self._apart(coef, proto, small, x0, x1, y0, y1) if line is not None and x1 - x0 >= 2 and y1 - y0 >= 2 else None)
        np = self.np
        mh, mw = proto.shape[1], proto.shape[2]
        k = mw / size
        x0, x1 = max(0, int(np.floor((cx - w / 2) * k)) - 1), min(mw, int(np.ceil((cx + w / 2) * k)) + 1)
        y0, y1 = max(0, int(np.floor((cy - h / 2) * k)) - 1), min(mh, int(np.ceil((cy + h / 2) * k)) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        logit = np.tensordot(coef, proto[:, y0:y1, x0:x1], axes=1)
        if self.cv2 is not None:
            cv2, u = self.cv2, (4 if max(logit.shape) <= 48 else 2)
            big = cv2.resize(logit, (logit.shape[1] * u, logit.shape[0] * u), interpolation=cv2.INTER_LINEAR)
            found, _ = cv2.findContours((big > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not found:
                return None
            line = max(found, key=cv2.contourArea)
            if cv2.contourArea(line) < 6.0:
                return None
            eps, poly = 0.6, None
            while poly is None or len(poly) > 48:   # as many corners as the shape needs, at most 48
                poly = cv2.approxPolyDP(line, eps, True)
                eps *= 1.5
            return [[round((x0 + (float(px) + 0.5) / u) / mw, 4), round((y0 + (float(py) + 0.5) / u) / mh, 4)] for px, py in poly[:, 0, :]]
        # without OpenCV: the farthest mask cell in each of 32 directions from the mask's middle (bridges what is concave)
        ys, xs = np.nonzero(logit > 0)
        if len(xs) < 4:
            return None
        mx, my = xs.mean(), ys.mean()
        way = (((np.arctan2(ys - my, xs - mx) + np.pi) / (2 * np.pi)) * 32).astype(int) % 32
        far = np.hypot(xs - mx, ys - my)
        out = []
        for b in range(32):
            hit = np.nonzero(way == b)[0]
            if len(hit):
                j = hit[far[hit].argmax()]
                out.append([round((x0 + float(xs[j]) + 0.5) / mw, 4), round((y0 + float(ys[j]) + 0.5) / mh, 4)])
        return out if len(out) >= 6 else None

    def _small(self, view, mw: int, mh: int):
        """A view (RGBA, top row first) at the size of the model's masks, as Lab -- or, without OpenCV, as
        luma and two colour differences on about the same scale."""
        np = self.np
        f = view.shape[1] // mw
        rgb = view[:mh * f, :mw * f, :3].reshape(mh, f, mw, f, 3).mean(axis=(1, 3)).astype(np.float32)
        if self.cv2 is not None:
            return self.cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), self.cv2.COLOR_RGB2LAB).astype(np.float32)
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        return np.stack([0.299 * r + 0.587 * g + 0.114 * b, 0.5 * (r - g) + 128.0, 0.25 * (r + g) - 0.5 * b + 128.0], axis=-1)

    def find(self, pixels: bytes, n: int, size: int, *, flip: bool = False, floor: float = FINDER_FLOOR,
             outline: float = 0.2) -> list[list[list]]:
        """``n`` square views of ``size`` px (a multiple of 32) as RGBA bytes one after the other (``flip``:
        rows bottom first, as WebGL reads them) -> per view ``[[name, score, cx, cy, w, h, outline], ...]``
        with the box as shares of the view, surest first; ``outline`` (``[[x, y], ...]``, or ``None``) for the
        twelve surest boxes from ``outline`` (0.2) up, and behind it how the thing stands apart from its
        surroundings (:meth:`_apart`; ``None`` without an outline)."""
        np = self.np
        a = np.frombuffer(pixels, dtype=np.uint8)
        if n < 1 or size < 64 or size % 32 or a.size != n * size * size * 4:
            raise ValueError("the views do not have the size that was announced")
        a = a.reshape(n, size, size, 4)
        if flip:
            a = a[:, ::-1]
        x = np.ascontiguousarray(a[..., :3].transpose(0, 3, 1, 2), dtype=np.float32) * np.float32(1.0 / 255.0)
        nc, out = len(FINDER_NAMES), []
        with self.lock:
            for k in range(n):                      # one by one: a batch is no faster on a CPU
                # per anchor: the box (centre, size, in px of the view), a score per name, 32 numbers for its mask
                raw, proto = (o[0] for o in self.session.run(None, {self.input: x[k:k + 1]})[:2])
                small = None                        # the view at the mask's size, in Lab (or nearly), when a box asks for it
                scores = raw[4:4 + nc]
                cls = scores.argmax(axis=0)
                top = scores[cls, np.arange(scores.shape[1])]
                keep = np.nonzero(top >= floor)[0]
                keep = keep[np.argsort(-top[keep])][:400]
                box = raw[:4, keep].T
                x0, y0, x1, y1 = box[:, 0] - box[:, 2] / 2, box[:, 1] - box[:, 3] / 2, box[:, 0] + box[:, 2] / 2, box[:, 1] + box[:, 3] / 2
                area, c, s = (x1 - x0) * (y1 - y0), cls[keep], top[keep]
                alive, view = np.ones(len(keep), dtype=bool), []
                for i in range(len(keep)):          # the model gives a box per anchor: of those on one thing, the surest
                    if not alive[i]:
                        continue
                    shape = apart = None
                    if s[i] >= outline and len(view) < 12:
                        if small is None:
                            small = self._small(a[k], proto.shape[2], proto.shape[1])
                        shape, apart = self._outline(raw[4 + nc:, keep[i]], proto, *(float(v) for v in box[i]), size, small)
                    view.append([FINDER_NAMES[int(c[i])], round(float(s[i]), 4), round(float(box[i, 0]) / size, 5),
                                 round(float(box[i, 1]) / size, 5), round(float(box[i, 2]) / size, 5), round(float(box[i, 3]) / size, 5), shape, apart])
                    if len(view) >= 100:
                        break
                    iw = np.minimum(x1[i], x1) - np.maximum(x0[i], x0)
                    ih = np.minimum(y1[i], y1) - np.maximum(y0[i], y0)
                    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
                    alive &= ~((inter / (area[i] + area - inter + 1e-9) > 0.6) & (c == c[i]))
                out.append(view)
        return out


def cut(pixels: bytes, size: int, *, flip: bool = False, rect=None, rings=None, add=(), drop=()) -> list[list[list[float]]] | None:
    """Cut a thing out of a square view (RGBA bytes, ``size`` px) by its colours against what is around it
    (GrabCut): started from a rectangle around it (``rect``: x0, y0, x1, y1 as shares of the view) or
    from outlines it has (``rings``), with points that belong to it (``add``) and points that do not
    (``drop``).  -> its outlines ``[[[x, y], ...], ...]``, largest first, in shares of the view; ``None``
    without OpenCV or if nothing is left."""
    try:
        import cv2
        import numpy as np
    except Exception:                                                    # noqa: BLE001
        return None
    a = np.frombuffer(pixels, dtype=np.uint8)
    if size < 64 or a.size != size * size * 4:
        raise ValueError("the view does not have the size that was announced")
    a = a.reshape(size, size, 4)
    if flip:
        a = a[::-1]
    img = cv2.cvtColor(np.ascontiguousarray(a[..., :3]), cv2.COLOR_RGB2BGR)
    px = lambda q: (int(round(min(1.0, max(0.0, float(q[0]))) * (size - 1))), int(round(min(1.0, max(0.0, float(q[1]))) * (size - 1))))
    mask = np.full((size, size), cv2.GC_PR_BGD, np.uint8)
    dot = max(3, size // 110)
    if rings:
        inside = np.zeros((size, size), np.uint8)
        for ring in rings:
            if len(ring) >= 3:
                cv2.fillPoly(inside, [np.array([px(q) for q in ring], np.int32)], 1)
        if not inside.any():
            return None
        ys, xs = np.nonzero(inside)
        far = max(8, int(0.6 * max(xs.max() - xs.min(), ys.max() - ys.min())))
        reach = cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * far + 1, 2 * far + 1)))
        mask[reach == 0] = cv2.GC_BGD                     # far from the thing: not it, whatever its colour
        mask[inside > 0] = cv2.GC_PR_FGD
        core = cv2.erode(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dot + 1, 2 * dot + 1)), iterations=2)
        if not drop:                                      # (what was taken away by hand may lie in the middle of it)
            mask[core > 0] = cv2.GC_FGD
    elif rect is not None:
        x0, y0 = px(rect[:2]); x1, y1 = px(rect[2:])
        if x1 - x0 < 6 or y1 - y0 < 6:
            return None
        mask[:] = cv2.GC_BGD
        mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
    else:
        return None
    for q in add:
        cv2.circle(mask, px(q), dot, int(cv2.GC_FGD), -1)
    for q in drop:
        cv2.circle(mask, px(q), dot, int(cv2.GC_BGD), -1)
    if not ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).any():
        return None
    try:
        cv2.grabCut(img, mask, None, np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    got = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    got = cv2.morphologyEx(got, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    found, _ = cv2.findContours(got, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not found:
        return None
    found = sorted(found, key=cv2.contourArea, reverse=True)
    top = cv2.contourArea(found[0])
    marked = [px(q) for q in add]
    out = []
    for k, line in enumerate(found[:6]):
        area = cv2.contourArea(line)
        # the largest piece, and any other that was pointed at or is a good part of it
        if area < 12 or (k and area < 0.15 * top and not any(cv2.pointPolygonTest(line, (float(x), float(y)), False) >= 0 for x, y in marked)):
            continue
        eps, poly = 0.8, None
        while poly is None or len(poly) > 64:
            poly = cv2.approxPolyDP(line, eps, True)
            eps *= 1.5
        if len(poly) >= 3:
            out.append([[round((float(x) + 0.5) / size, 4), round((float(y) + 0.5) / size, 4)] for x, y in poly[:, 0, :]])
    return out or None

