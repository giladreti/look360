"""Metadata of camera files: ``look360 metadata get / set``.

``get`` reads what a camera file says about itself (when it was recorded, the name the camera gave
it, camera, firmware, serial number).  ``set date`` changes when it was recorded -- for a camera
whose clock was wrong -- **inside the file, in place and at the same length**: nothing is
re-encoded or written as a whole, and the file keeps its name.  A change is taken back by setting the date again: a shift
back, or the old year, restores the same bytes.

Where an Insta360 X4 file carries its date (measured on one card):

* metadata record 0x0101   field 7: the date-time as a decimal number (20181006223138, camera time);
                           fields 36, 98.3, 98.4: clock times in milliseconds (UTC)
* MP4 header               ``mvhd``, and ``tkhd`` / ``mdhd`` of every track: created and modified,
                           seconds since 1904 (UTC)
* photos                   three date texts in the JPEG header (EXIF, camera time)
* the file's modification time
* ``DCIM/fileinfo_list.list``   the card's index: per file a copy of its metadata record

The file name carries the date as well (``VID_YYYYMMDD_hhmmss_..``) and is stored once in the MP4
header and once in the metadata record.  Names are not metadata here: ``set`` leaves the file's
name and the names stored inside alone, so plans, caches and other programs keep finding the file.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import struct
from pathlib import Path

from .util import LookError

FIELDS = ("date", "name", "camera", "firmware", "serial")     # what `get` knows
SETTABLE = ("date",)                                          # what `set` changes
MP4_EPOCH = 2082844800                      # seconds from 1904 to 1970
TRAILER_MAGIC = b"8db42d694ccc418790edff439fe026bf"
UTC = dt.timezone.utc
CAMERA_NAME = re.compile(r"^(VID|LRV|IMG|PRO)_(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)(\d\d)(_\d\d_\d{3}\.\w+)$")
DATE_TEXT = re.compile(rb"(?<![0-9.])(\d{4})([:\-])(\d\d)\2(\d\d)([ T])(\d\d):(\d\d):(\d\d)(?![0-9])")
NEAR = 2 * 86400                            # a time inside a file is the recording's when it lies within two days of its date
META_STRINGS = {"1": "serial", "2": "camera", "3": "firmware", "26.3": "name"}
META_DECIMAL = {"7"}                        # the date-time written as a number
META_MS = {"36", "98.3", "98.4"}            # clock times in milliseconds
CACHE_DIRS = ("processed",)                 # of a look360 project: seam solutions are kept with the camera file's time
CACHE_TEXT_MAX = 64 << 20
CHUNK = 32 << 20


# ---------------------------------------------------------------------------------------- what is asked for
class DateChange:
    """The value of ``set date``: a year (same day, month and time), a day (same time), a day and
    time, or a shift (``+3h``, ``-1d12h``)."""

    def __init__(self, text: str):
        t = text.strip()
        t = t[6:] if t.startswith("shift:") else t
        self.text = t
        try:
            if re.fullmatch(r"\d{4}", t):
                self.kind, self.year = "year", int(t)
                if not 1971 <= self.year <= 2100:
                    raise ValueError
            elif re.fullmatch(r"\d{4}-\d\d-\d\d", t):
                self.kind, self.day = "day", dt.date.fromisoformat(t)
            elif re.fullmatch(r"\d{4}-\d\d-\d\d[ T]\d\d:\d\d(:\d\d)?", t):
                self.kind, self.moment = "moment", dt.datetime.fromisoformat(t.replace("T", " "))
            elif re.fullmatch(r"[+-](\d+[dhms])+", t):
                unit = {"d": 86400, "h": 3600, "m": 60, "s": 1}
                self.kind = "shift"
                self.seconds = sum(int(n) * unit[u] for n, u in re.findall(r"(\d+)([dhms])", t)) * (-1 if t[0] == "-" else 1)
            else:
                raise ValueError
        except ValueError:
            raise LookError(f"a date is a year (2026), a day (2026-10-06), a day and time (\"2026-10-06 22:31:38\") "
                            f"or a shift (+3h, -1d12h), not {text!r}") from None

    @property
    def absolute(self) -> bool:
        return self.kind in ("day", "moment")

    def delta(self, old: dt.datetime) -> int | None:
        """Seconds by which a recording of ``old`` moves; None for a 29 February the year does not have."""
        if self.kind == "shift":
            return self.seconds
        if self.kind == "year":
            try:
                new = old.replace(year=self.year)
            except ValueError:
                return None
        elif self.kind == "day":
            new = dt.datetime.combine(self.day, old.time())
        else:
            new = self.moment
        return round((new - old).total_seconds())


def name_date(name: str) -> dt.datetime | None:
    """The date and time in a camera file's name (camera time)."""
    m = CAMERA_NAME.match(name)
    if not m:
        return None
    try:
        return dt.datetime(*(int(m.group(i)) for i in range(2, 8)))
    except ValueError:
        return None


# ---------------------------------------------------------------------------------------- protobuf
def _varint(b: bytes, i: int) -> tuple[int, int]:
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return v, i
        if s > 63:
            raise ValueError("varint too long")


def _enc_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        c = v & 0x7F
        v >>= 7
        out.append(c | (0x80 if v else 0))
        if not v:
            return bytes(out)


def _parse(b: bytes) -> list[tuple[int, int, int, int, int]] | None:
    """The fields of a protobuf message as (field, wire type, offset of the value, value or length,
    length), or None when the bytes are not a message."""
    i, out = 0, []
    try:
        while i < len(b):
            key, i = _varint(b, i)
            fld, wt = key >> 3, key & 7
            if fld == 0 or fld > 4000:
                return None
            if wt == 0:
                v0 = i
                v, i = _varint(b, i)
                out.append((fld, wt, v0, v, i - v0))
            elif wt == 2:
                n, i = _varint(b, i)
                if i + n > len(b):
                    return None
                out.append((fld, wt, i, n, n))
                i += n
            elif wt in (1, 5):
                w = 8 if wt == 1 else 4
                if i + w > len(b):
                    return None
                out.append((fld, wt, i, int.from_bytes(b[i:i + w], "little"), w))
                i += w
            else:
                return None
    except (IndexError, ValueError):
        return None
    return out


def _decimal_date(v: int) -> dt.datetime | None:
    s = str(v)
    if len(s) != 14:
        return None
    try:
        return dt.datetime.strptime(s, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def _utc(sec: float) -> dt.datetime | None:
    try:
        return dt.datetime.fromtimestamp(sec, UTC).replace(tzinfo=None)
    except (OverflowError, OSError, ValueError):
        return None


# A place is one stored date: {"off", "old" (bytes), "enc", "when" (naive date-time), "utc" (bool), "where"}.
def _meta_places(b: bytes, base: int, where: str, places: list, strings: dict, path: str = "", depth: int = 0) -> bool:
    """The metadata record 0x0101, or a copy of it: its dates by field path, and the texts `get` shows."""
    fields = _parse(b)
    if fields is None:
        return False
    for fld, wt, v0, v, ln in fields:
        p = f"{path}.{fld}" if path else str(fld)
        if wt == 0:
            if p in META_DECIMAL and _decimal_date(v) is not None:
                places.append({"off": base + v0, "old": b[v0:v0 + ln], "enc": "decimal", "when": _decimal_date(v), "utc": False,
                               "where": f"{where}, field {p}"})
            elif p in META_MS and 0 < v < 1 << 42 and _utc(v / 1000) is not None:
                places.append({"off": base + v0, "old": b[v0:v0 + ln], "enc": "ms", "when": _utc(v / 1000), "utc": True, "raw": v,
                               "where": f"{where}, field {p}"})
        elif wt == 2:
            s = b[v0:v0 + ln]
            if p in META_STRINGS and p not in strings:
                strings[p] = s.decode("utf-8", "replace")
            if depth < 3 and ln >= 2 and not (ln > 8 and all(32 <= c < 127 for c in s)):
                _meta_places(s, base + v0, where, places, strings, p, depth + 1)
    return True


def _text_places(b: bytes, base: int, where: str, places: list) -> None:
    for m in DATE_TEXT.finditer(b):
        try:
            when = dt.datetime(*(int(m.group(i)) for i in (1, 3, 4, 6, 7, 8)))
        except ValueError:
            continue
        places.append({"off": base + m.start(), "old": m.group(), "enc": "text", "when": when, "utc": False, "where": where})


# ---------------------------------------------------------------------------------------- MP4, the camera's trailer, JPEG
def _boxes(f, start: int, end: int, path: str = ""):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        h = f.read(16)
        if len(h) < 8:
            return
        size, kind = struct.unpack(">I4s", h[:8])
        hl = 8
        if size == 1 and len(h) == 16:
            size, hl = struct.unpack(">Q", h[8:16])[0], 16
        elif size == 0:
            size = end - pos
        if size < hl or pos + size > end or not all(32 <= c < 127 for c in kind):
            return
        name = kind.decode("ascii")
        yield path + "/" + name, pos, size, hl
        if name in ("moov", "trak", "mdia"):
            yield from _boxes(f, pos + hl, pos + size, path + "/" + name)
        pos += size


def _mp4_places(f, limit: int, places: list) -> bool:
    found = False
    for path, off, _, hl in _boxes(f, 0, limit):
        leaf = path.rsplit("/", 1)[1]
        found = found or path == "/moov"
        if leaf not in ("mvhd", "tkhd", "mdhd"):
            continue
        f.seek(off + hl)
        b = f.read(20)
        w = 8 if b[0] == 1 else 4
        for k, what in ((0, "created"), (1, "modified")):
            old = b[4 + k * w:4 + (k + 1) * w]
            v = int.from_bytes(old, "big")
            when = _utc(v - MP4_EPOCH) if v else None
            if when is not None:
                places.append({"off": off + hl + 4 + k * w, "old": old, "enc": "mp4", "when": when, "utc": True, "raw": v,
                               "where": f"MP4 header, {path[1:]} {what}"})
    return found


def _trailer_start(f, size: int) -> int | None:
    if size < 78:
        return None
    f.seek(size - 40)
    tail = f.read(40)
    if tail[8:] != TRAILER_MAGIC:
        return None
    length = struct.unpack("<I", tail[:4])[0]
    return size - length if 78 <= length <= size else None


def _find_meta(f, size: int, start: int) -> tuple[int, int] | None:
    """The metadata record 0x0101: the last records are chained backwards from the footer, each
    followed by ``<H id><I length>`` (a video's directory record comes first, then this one)."""
    pos = size - 72
    for _ in range(8):
        if pos - 6 < start:
            return None
        f.seek(pos - 6)
        rid, rlen = struct.unpack("<HI", f.read(6))
        if rlen > pos - 6 - start:
            return None
        if rid == 0x0101:
            return pos - 6 - rlen, rlen
        pos -= 6 + rlen
    return None


def _jpeg_header(f):
    """The segments in front of a JPEG's picture data."""
    f.seek(0)
    if f.read(2) != b"\xff\xd8":
        return
    pos = 2
    while True:
        f.seek(pos)
        h = f.read(4)
        if len(h) < 4 or h[0] != 0xFF or h[1] == 0xDA:
            return
        n = struct.unpack(">H", h[2:])[0]
        if n < 2:
            return
        yield pos + 4, n - 2
        pos += 2 + n


def read_file(path: Path) -> dict:
    """What a file says about itself: ``kind``, the texts of its metadata record, and every place that
    stores a date (``places``; for the card's index ``entries``, one list of places per recording)."""
    path = Path(path)
    if not path.is_file():
        raise LookError(f"{path} is not a file" + (": `metadata` works on files, e.g. FOLDER/*" if path.is_dir() else ""))
    st = path.stat()
    out = {"path": path, "kind": "other", "strings": {}, "places": [], "entries": [], "notes": [],
           "size": st.st_size, "mtime_ns": st.st_mtime_ns, "atime_ns": st.st_atime_ns, "name_date": name_date(path.name)}
    with open(path, "rb") as f:
        head = f.read(12)
        start = _trailer_start(f, st.st_size)
        if start is not None:
            meta = _find_meta(f, st.st_size, start)
            if meta is None:
                out["notes"].append("a camera trailer without a metadata record")
            else:
                f.seek(meta[0])
                if not _meta_places(f.read(meta[1]), meta[0], "metadata record", out["places"], out["strings"]):
                    out["notes"].append("the metadata record could not be read")
        if head[4:8] == b"ftyp":
            out["kind"] = "video"
            if not _mp4_places(f, start if start is not None else st.st_size, out["places"]):
                out["notes"].append("no MP4 header (a recording that was cut short?)")
        elif head[:2] == b"\xff\xd8":
            out["kind"] = "photo"
            for off, n in _jpeg_header(f):
                f.seek(off)
                _text_places(f.read(n), off, "photo header (EXIF)", out["places"])
        elif path.name == "fileinfo_list.list":
            out["kind"] = "index"
            f.seek(0)
            b = f.read()
            top = _parse(b)
            if top is None:
                out["notes"].append("the card's index could not be read")
            for _, wt, v0, _, ln in top or []:
                if wt != 2:
                    continue
                entry = b[v0:v0 + ln]
                places, strings, name = [], {}, ""
                for f2, w2, o2, _, l2 in _parse(entry) or []:
                    if w2 == 2 and f2 == 1:
                        name = entry[o2:o2 + l2].decode("utf-8", "replace").rsplit("/", 1)[-1]
                    elif w2 == 2 and f2 == 2:
                        _meta_places(entry[o2:o2 + l2], v0 + o2, f"index entry {name}", places, strings)
                out["entries"].append({"name": name, "places": places})
        elif out["name_date"] is not None and start is None:
            out["kind"] = "thumbnail"
    return out


def recording_date(info: dict | Path) -> tuple[dt.datetime | None, str]:
    """When a file was recorded, and where that is taken from: the metadata record (camera time), else
    the photo header, else the MP4 header (UTC); a file with no date inside has its file time.  The
    name is not asked: `set` cannot change it.  Given a path, the metadata record is
    tried alone first: three small reads at the end of the file, where a list of many files would
    otherwise walk every MP4 and JPEG header."""
    if not isinstance(info, dict):
        path = Path(info)
        try:
            with open(path, "rb") as f:
                size = path.stat().st_size
                start = _trailer_start(f, size)
                meta = _find_meta(f, size, start) if start is not None else None
                if meta is not None:
                    f.seek(meta[0])
                    places: list = []
                    _meta_places(f.read(meta[1]), meta[0], "metadata record", places, {})
                    for p in places:
                        if p["enc"] == "decimal":
                            return p["when"], "metadata record"
        except OSError:
            pass
        info = read_file(path)
    for enc, source in (("decimal", "metadata record"), ("text", "photo header"), ("mp4", "MP4 header, UTC")):
        for p in info["places"]:
            if p["enc"] == enc:
                return p["when"], source
    return dt.datetime.fromtimestamp(info["mtime_ns"] // 10 ** 9), "file time"


def get_fields(path: Path) -> dict:
    """The fields of ``get`` for one file, and (``places``) every stored date as text."""
    info = read_file(path)
    when, source = recording_date(info)
    s = info["strings"]
    places = [(p["where"], f"{p['when']:%Y-%m-%d %H:%M:%S}" + (" UTC" if p["utc"] else "")) for p in info["places"]]
    seen, short = set(), []
    for where, text in places:                          # the tracks of a video all say the same
        key = (where.split(",")[0], text)
        if key not in seen:
            seen.add(key)
            short.append((where if where.startswith("metadata") else where.split(",")[0], text))
    short.append(("file time", f"{dt.datetime.fromtimestamp(info['mtime_ns'] // 10 ** 9):%Y-%m-%d %H:%M:%S}"))
    if info["name_date"] is not None:
        short.append(("file name", f"{info['name_date']:%Y-%m-%d %H:%M:%S}"))
    return {"kind": info["kind"], "date": when, "date_source": source, "name": s.get("26.3"), "camera": s.get("2"),
            "firmware": s.get("3"), "serial": s.get("1"), "places": short, "recordings": len(info["entries"]),
            "notes": info["notes"]}


def info_sections(path: Path) -> list[dict]:
    """What the editor's Info tab shows of a camera file: sections of ``[label, value]`` rows (the
    editor adds what it knows of the clip and of the project's files for it)."""
    path = Path(path)
    got = get_fields(path)
    size = path.stat().st_size
    rec = [["Recorded", f"{got['date']:%Y-%m-%d %H:%M:%S}" if got["date"] else "unknown"]]
    rec += [[label, got[key]] for label, key in (("Camera", "camera"), ("Firmware", "firmware"), ("Serial number", "serial")) if got[key]]
    unit = next(u for u in ((1e9, "GB"), (1e6, "MB"), (1e3, "KB"), (1, "bytes")) if size >= u[0] or u[0] == 1)
    file = [["Name", path.name], ["Folder", str(path.parent)], ["Size", f"{size / unit[0]:.{0 if unit[0] <= 1e3 else 1}f} {unit[1]}"]]
    if got["name"] and Path(got["name"]).name != path.name:
        file.append(["Name the camera gave it", Path(got["name"]).name])
    return [{"title": "Recording", "rows": rec}, {"title": "File", "rows": file},
            {"title": "Where the date is stored", "rows": [[where, text] for where, text in got["places"]],
             "note": "The day shown above is the one in the metadata record. A wrong camera clock is corrected with "
                     "`look360 metadata set date 2026 FILE` (or a day, a time, a shift like +3h); the file keeps its name."}]


# ---------------------------------------------------------------------------------------- the list of changes
def card_root(target: Path) -> Path:
    """The folder that holds ``DCIM`` and ``MISC`` when ``target`` is one of the folders inside."""
    target = target.resolve()
    if target.parent.name.upper() == "DCIM":
        return target.parent.parent
    if target.name.upper() in ("DCIM", "MISC"):
        return target.parent
    return target


def _moved(place: dict, d: int) -> bytes:
    """The bytes of a place after its date has moved by ``d`` seconds; always as long as before."""
    old, enc = place["old"], place["enc"]
    if enc == "decimal":
        new = _enc_varint(int((place["when"] + dt.timedelta(seconds=d)).strftime("%Y%m%d%H%M%S")))
    elif enc == "ms":
        new = _enc_varint(place["raw"] + d * 1000) if place["raw"] + d * 1000 > 0 else b""
    elif enc == "mp4":
        v = place["raw"] + d
        new = v.to_bytes(len(old), "big") if 0 < v < 1 << (8 * len(old)) else b""
    else:
        m = DATE_TEXT.fullmatch(old)
        t = place["when"] + dt.timedelta(seconds=d)
        new = b"%04d%s%02d%s%02d%s%02d:%02d:%02d" % (t.year, m.group(2), t.month, m.group(2), t.day, m.group(5), t.hour, t.minute, t.second)
    if len(new) != len(old):
        raise LookError(f"{place['where']}: the new date does not fit the place of the old one")
    return new


def _patches(places: list, ref: dt.datetime, d: int, seen: list) -> list:
    """The changes of the places that hold the recording's date (``ref``).  A time in UTC is compared
    with camera time as it stands: the camera's zone is not known, hence the two days."""
    out = []
    for p in places:
        if abs((p["when"] - ref).total_seconds()) > NEAR:
            seen.append([p["off"], f"{p['where']}: {p['when']:%Y-%m-%d %H:%M:%S} is not this recording's date; left alone"])
            continue
        new = _moved(p, d)
        if new != p["old"]:
            out.append([p["off"], p["old"].hex(), new.hex(), f"{p['where']}: {p['when']:%Y-%m-%d %H:%M:%S}" + (" UTC" if p["utc"] else "")])
    return out


def plan_file(path: Path, change: DateChange, with_files: dict | None = None) -> dict:
    """What ``set date`` would change in one file, without changing anything.

    A recording moves as a whole: every date inside it and its file time by the same number of
    seconds.  A file with no date inside (a thumbnail of the card) has its file time for a date.
    The card's index follows the files it is given with (``with_files``: name -> seconds): only
    their entries change; given alone, every recording in it does, each by its own date."""
    info = read_file(path)
    seen: list = []
    patches: list = []
    ref, source = recording_date(info)
    local = dt.datetime.fromtimestamp(info["mtime_ns"] // 10 ** 9)
    delta = None
    if info["kind"] == "index":
        if with_files is None and change.absolute:
            raise LookError(f"{path.name} alone holds the dates of {len(info['entries'])} recordings: give a year or a shift, "
                            f"or give it together with the files whose date is set")
        for e in info["entries"]:
            eref = next((p["when"] for p in e["places"] if p["enc"] == "decimal"), None)
            if eref is None:
                continue
            d = with_files.get(e["name"]) if with_files is not None else change.delta(eref)
            if d is None:
                if with_files is None:
                    seen.append([e["places"][0]["off"], f"index entry {e['name']}: no such day in that year; left alone"])
                continue
            patches += _patches(e["places"], eref, d, seen)
        ref = None
        time_d = 0 if change.absolute else (change.delta(local) or 0)
    else:
        delta = change.delta(ref)
        if delta is None:
            raise LookError(f"{path.name} is dated {ref:%d %B %Y}: no such day in {change.text}")
        patches = _patches(info["places"], ref, delta, seen)
        time_d = delta if source == "file time" or abs((local - ref).total_seconds()) <= NEAR else 0
    patches.sort()
    for (a, old, *_), (b2, *_) in zip(patches, patches[1:]):
        if a + len(old) // 2 > b2:
            raise LookError(f"{path.name}: two changes overlap at bytes {a} and {b2}")
    return {"path": str(path.resolve()), "size": info["size"], "kind": info["kind"], "mtime_ns_old": info["mtime_ns"],
            "mtime_ns_new": info["mtime_ns"] + time_d * 10 ** 9, "atime_ns": info["atime_ns"], "patches": patches,
            "seen": seen + [[0, n] for n in info["notes"]], "delta": delta,
            "date_old": ref.isoformat(sep=" ") if ref else None,
            "date_new": (ref + dt.timedelta(seconds=delta)).isoformat(sep=" ") if ref and delta else None}


def plan_changes(files: list[Path], change: DateChange, *, project: Path | None = None, progress=None) -> dict:
    """Everything ``set date`` would change in the files given, without changing anything."""
    paths = []
    for p in files:
        p = Path(p)
        if p.is_symlink():
            continue
        if p.resolve() not in paths:
            paths.append(p.resolve())
    if not paths:
        raise LookError("no files given")
    root = card_root(Path(os.path.commonpath([str(p.parent) for p in paths])))
    index = [p for p in paths if p.name == "fileinfo_list.list"]
    entries = {}
    for i, p in enumerate(p for p in paths if p not in index):
        entries[p] = plan_file(p, change)
        if progress:
            progress(i + 1)
    moved = {p.name: e["delta"] for p, e in entries.items() if e["kind"] in ("video", "photo")}
    for p in index:                                    # the index is kept in step with the files it comes with
        entries[p] = plan_file(p, change, moved if len(paths) > len(index) else None)
    out = []
    for p in paths:
        e = entries[p]
        e["path"] = os.path.relpath(e["path"], root)
        out.append(e)
    doc = {"what": f"set date {change.text}", "root": str(root), "files": out, "project": None}
    if project is not None:
        doc["project"] = _cache_changes(Path(project).resolve(), out)
    return doc


def _cache_changes(project: Path, files: list) -> dict | None:
    """A look360 project keeps a clip's seam solution together with the size and time of the camera file
    it was solved for (``calib.load_seam_flow``) and solves again, minutes per clip, when they differ:
    the time moves along."""
    times = {str(f["mtime_ns_old"]).encode(): str(f["mtime_ns_new"]).encode() for f in files
             if f["mtime_ns_new"] != f["mtime_ns_old"] and len(str(f["mtime_ns_old"])) == len(str(f["mtime_ns_new"]))}
    if not times:
        return None
    rx = re.compile(rb'"mtime_ns"\s*:\s*(\d{16,20})')
    texts = []
    for top in CACHE_DIRS:
        for d, sub, names in os.walk(project / top):
            sub.sort()
            for n in sorted(names):
                p = Path(d) / n
                if p.is_symlink() or p.suffix.lower() != ".json" or p.stat().st_size > CACHE_TEXT_MAX:
                    continue
                b = p.read_bytes()
                patches = [[m.start(1), m.group(1).hex(), times[m.group(1)].hex(), "the camera file's time, kept with a seam solution"]
                           for m in rx.finditer(b) if m.group(1) in times]
                if patches:
                    st = p.stat()
                    texts.append({"path": os.path.relpath(p, project), "size": st.st_size, "mtime_ns": st.st_mtime_ns,
                                  "atime_ns": st.st_atime_ns, "patches": patches})
    return {"root": str(project), "texts": texts} if texts else None


def totals(doc: dict) -> dict:
    files = doc["files"]
    return {"files": sum(bool(f["patches"]) or f["mtime_ns_new"] != f["mtime_ns_old"] for f in files),
            "times": sum(f["mtime_ns_new"] != f["mtime_ns_old"] for f in files),
            "places": sum(len(f["patches"]) for f in files), "patched": sum(bool(f["patches"]) for f in files),
            "bytes": sum(len(p[1]) // 2 for f in files for p in f["patches"])}


def summary_lines(doc: dict) -> list[str]:
    files = doc["files"]
    out = []
    if len(files) <= 12:
        for f in files:
            name = Path(f["path"]).name
            if not f["patches"] and f["mtime_ns_new"] == f["mtime_ns_old"]:
                out.append(f"  {name}: nothing to change")
                continue
            parts = [f"{len(f['patches'])} places inside"] if f["patches"] else []
            parts += ["the file time"] if f["mtime_ns_new"] != f["mtime_ns_old"] else []
            out.append(f"  {name}: " + (f"{f['date_old']} -> {f['date_new']}  " if f["date_new"] else "") + "(" + ", ".join(parts) + ")")
    else:
        groups: dict = {}
        for f in files:
            e = groups.setdefault((os.path.dirname(f["path"]) or ".", f["kind"], Path(f["path"]).suffix.lower()),
                                  {"n": 0, "time": 0, "places": 0, "files": 0})
            e["n"] += 1
            e["time"] += f["mtime_ns_new"] != f["mtime_ns_old"]
            e["places"] += len(f["patches"])
            e["files"] += bool(f["patches"])
        for (folder, kind, ext), e in sorted(groups.items()):
            out.append(f"  {folder + '/*' + ext:<28} {kind:<10} {e['n']:4d} files: {e['places']:5d} places inside {e['files']} of them, "
                       f"{e['time']:4d} file times")
    seen = [(f["path"], s) for f in files for s in f["seen"]]
    if seen:
        out.append(f"  left alone ({len(seen)}):")
        out += [f"      {Path(name).name}: {s[1]}" for name, s in seen[:12]]
        if len(seen) > 12:
            out.append(f"      ... and {len(seen) - 12} more")
    pr = doc.get("project")
    if pr:
        out.append(f"  in the project {pr['root']}: the camera file's time in {len(pr['texts'])} seam solutions")
    n = totals(doc)
    out.append(f"  total: {n['places']} places inside {n['patched']} files ({n['bytes']} bytes), {n['times']} file times; no file is renamed")
    return out


# ---------------------------------------------------------------------------------------- checksums, apply
def masked_digest(path: Path, patches: list) -> tuple[str, list]:
    """SHA-256 of a file with the bytes that are (to be) changed set to zero, and every other place in
    the file that holds one of the date texts being changed (a copy that no change covers)."""
    h = hashlib.sha256()
    spans = [(p[0], p[0] + len(p[1]) // 2) for p in patches]
    starts = {a for a, _ in spans}
    olds = {bytes.fromhex(p[1]) for p in patches if len(p[1]) >= 38}        # date texts; numbers cannot be searched for
    needles = olds - {bytes.fromhex(p[2]) for p in patches}
    stray, keep, pos = set(), b"", 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            buf = None
            for a, b in spans:
                if a < pos + len(chunk) and b > pos:
                    buf = buf if buf is not None else bytearray(chunk)
                    lo, hi = max(a, pos) - pos, min(b, pos + len(chunk)) - pos
                    buf[lo:hi] = bytes(hi - lo)
            h.update(buf if buf is not None else chunk)
            look = keep + chunk
            for needle in needles:
                i = look.find(needle)
                while i >= 0:
                    if pos - len(keep) + i not in starts:
                        stray.add((pos - len(keep) + i, needle.decode("latin1")))
                    i = look.find(needle, i + 1)
            keep = chunk[-64:]
            pos += len(chunk)
    return h.hexdigest(), [list(s) for s in sorted(stray)]


def checksum(doc: dict, when: str, progress=None) -> list[str]:
    """``when="before"`` stores each file's masked checksum in the list; ``"after"`` compares.  Returns
    what is wrong (an empty list when nothing is)."""
    root = Path(doc["root"])
    wrong, done = [], 0
    for f in doc["files"]:
        path = root / f["path"]
        digest, stray = masked_digest(path, f["patches"])
        if when == "before":
            f["masked_sha256"] = digest
            if stray:
                wrong.append(f"{path.name}: the date text {stray[0][1]!r} also stands at byte {stray[0][0]}, where no change is planned")
        else:
            if digest != f.get("masked_sha256") or path.stat().st_size != f["size"]:
                wrong.append(f"{path.name}: differs from before outside the changed places")
            if stray:
                wrong.append(f"{path.name}: still holds the old date text {stray[0][1]!r} at byte {stray[0][0]}")
        done += f["size"]
        if progress:
            progress(done)
    return wrong


def _write_patches(path: Path, patches: list) -> int:
    """Compare and swap: a file is only written when every place holds what is expected (the old
    bytes, or already the new ones)."""
    pairs = [(off, bytes.fromhex(old), bytes.fromhex(new)) for off, old, new, _ in patches]
    done = 0
    with open(path, "r+b") as f:
        for off, a, b in pairs:
            f.seek(off)
            cur = f.read(len(a))
            if cur not in (a, b):
                raise LookError(f"{path}: byte {off} holds {cur.hex()}, expected {a.hex()}; this file was not touched")
        for off, a, b in pairs:
            f.seek(off)
            if f.read(len(a)) == b:
                continue
            f.seek(off)
            f.write(b)
            done += 1
        f.flush()
        os.fsync(f.fileno())
    return done


def apply_changes(doc: dict, progress=None) -> dict:
    """Makes the changes of a list.  Every file is looked at before the first one is written."""
    root = Path(doc["root"])
    for f in doc["files"]:
        here = root / f["path"]
        if not here.is_file():
            raise LookError(f"{here} is not there any more; nothing was changed")
        if here.stat().st_size != f["size"] or here.stat().st_mtime_ns != f["mtime_ns_old"]:
            raise LookError(f"{here} has changed since it was read; nothing was changed")
    n = {"places": 0, "times": 0, "project": 0}
    for i, f in enumerate(doc["files"]):
        here = root / f["path"]
        if f["patches"]:
            n["places"] += _write_patches(here, f["patches"])
        if f["patches"] or f["mtime_ns_new"] != f["mtime_ns_old"]:
            os.utime(here, ns=(f["atime_ns"], f["mtime_ns_new"]))
            n["times"] += f["mtime_ns_new"] != f["mtime_ns_old"]
        if progress:
            progress(i + 1)
    pr = doc.get("project")
    for t in (pr or {}).get("texts", []):
        p = Path(pr["root"]) / t["path"]
        if p.is_file():                             # a cache that has gone since the list was made is no loss
            n["project"] += _write_patches(p, t["patches"])
            os.utime(p, ns=(t["atime_ns"], t["mtime_ns"]))
    return n
