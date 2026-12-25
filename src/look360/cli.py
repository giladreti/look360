"""look360 command line interface."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import __version__
from .calib import parse_insv_calibration
from .editor import serve_editor
from .lensguard import GUARD_MODES
from .fog import FOG_STRENGTH
from .enhance import enhance_plan
from .mctf import GRADE_KEYS, GRADE_LIMITS, LOOK_TITLES, LOOKS, Finish, look_name, look_values, parse_grade
from .media import MediaInfo, inspect, paired_proxy, resolve_card_path
from .metadata import FIELDS as METADATA_FIELDS, SETTABLE as METADATA_SETTABLE
from .plan import make_plan, summarise
from .render import sheet_png, still_png, view_png
from .shots import (ensure_plan_master, frame_picture, join_clips, load_plan, parse_shot, parse_span, plan_direct_insv,
                    plan_uses_guard, reframe, render_plan, save_plan, trim_plan, verify_stability)
from .stitch import (DEFAULT_DIVE_AIR_FOV, DEFAULT_DIVE_WATER_CUBIC,
                     DEFAULT_DIVE_WATER_FOV, MASTER_SIZE,
                     PROXY_SIZE, PROJECTION_NAMES, PROJECTIONS, stitch_one)
from .util import LookError, die, fmt_ts, parse_time, resolve_aspect_size
from .viewer import serve, write_viewer

VIDEO_EXTS = {".insv", ".lrv", ".mp4", ".mov"}
IMAGE_EXTS = {".insp", ".jpg", ".png"}
ALL_EXTS = VIDEO_EXTS | IMAGE_EXTS


def _collect(path: Path) -> list[Path]:
    resolved, note = resolve_card_path(path)
    if note:
        print(f"note: {note}")
    path = resolved
    if path.is_dir():
        return sorted(p for p in path.iterdir()
                      if p.suffix.lower() in ALL_EXTS and p.is_file())
    if not path.exists():
        die(f"no such file: {path}")
    return [path]


def _media(path: Path, kind: str | None = None) -> MediaInfo:
    m = inspect(path, kind=kind)
    if m.kind in ("error", "unknown", "flat"):
        die(f"cannot use {path.name}: {m.kind} {m.note}".strip())
    return m


def cmd_trim(args):
    from .trim import trim_insv
    start = parse_time(args.start)
    end = parse_time(args.end) if args.end is not None else None
    if args.duration is not None:
        end = start + parse_time(args.duration)
    try:
        files = trim_insv(Path(args.file), Path(args.out) if args.out else None, start=start, end=end,
                          keyframe=args.keyframe, with_lrv=not args.no_lrv)
    except OSError as e:
        raise LookError(str(e)) from e
    for path in files:
        print(f"wrote {path}")


def cmd_probe(args):
    files = _collect(Path(args.path))
    if not files:
        die(f"no media under {args.path}")
    total = 0.0
    counts: dict[str, int] = {}
    for f in files:
        try:
            m = inspect(f, kind=args.from_kind)
        except LookError as e:
            print(f"{f.name}  [error]  {e}")
            continue
        total += m.duration
        counts[m.kind] = counts.get(m.kind, 0) + 1
        print(m.summary())
    kinds = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
    print(f"-- {len(files)} files, {fmt_ts(total)} total ({kinds})")


def _out_dir(src: Path, quality: str, o: str | None) -> Path:
    if o:
        return Path(o)
    return src.parent / "processed" / ("proxies" if quality == "proxy" else "masters")


def _water_segments(specs: list[str]) -> list[tuple[float, float]]:
    out = []
    for s in specs or []:
        if "-" not in s:
            die(f"--water wants START-END, got {s!r}")
        a, b = s.split("-", 1)
        out.append((parse_time(a), parse_time(b)))
    return out


def cmd_guard(args):
    files = [p for p in _collect(Path(args.path)) if p.suffix.lower() in (".insv", ".insp", ".lrv")]
    paired = {paired_proxy(p) for p in files if p.suffix.lower() == ".insv"}
    files = [p for p in files if p not in paired]
    if not files:
        die("no camera files")
    for p in files:
        cal = parse_insv_calibration(p, args.lens_guard or "auto")
        if cal is None:
            print(f"{p.name}  no calibration")
            continue
        reason = cal.guard_reason or ("manual" if args.lens_guard == "legacy" else "no supported guard profile")
        print(f"{p.name}  {cal.lens_guard}  ({reason})")


def cmd_stitch(args):
    raw = [f for f in _collect(Path(args.path)) if f.suffix.lower() in (".insv", ".lrv")]
    if not raw:
        die("nothing to stitch (need .insv or .lrv)")
    # A proxy stitch reads the camera's own .lrv when one exists: same framing,
    # a twelfth of the pixels, so previewing a whole card stays quick.
    jobs: list[tuple[Path, str]] = []
    for f in raw:
        src, name = f, f.stem
        if args.quality == "proxy" and f.suffix.lower() == ".insv" and not args.no_lrv:
            lrv = paired_proxy(f)
            if lrv is not None:
                src = lrv
                print(f"proxy source: {lrv.name} (for {f.name})")
        jobs.append((src, name))
    out_dir = _out_dir(raw[0].parent, args.quality, args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = tuple(int(v) for v in args.size.split("x")) if args.size else None
    if size is None and args.quality == "proxy" and args.projection == "equirect" \
            and jobs[0][0].suffix.lower() == ".lrv":
        h = inspect(jobs[0][0]).height
        size = (h * 2, h)                 # native proxy size, no wasted upscale
    failed = 0
    for i, (src, name) in enumerate(jobs, 1):
        out = out_dir / f"{name}.mp4"
        prefix = f"[{i}/{len(jobs)}] " if len(jobs) > 1 else ""
        if out.exists() and not args.force:
            print(f"{prefix}skip (exists): {out.name}")
            continue
        print(f"{prefix}stitching {src.name} -> {args.projection}")
        try:
            stitch_one(src, out, quality=args.quality, fov=args.fov, lens_guard=args.lens_guard or "auto",
                       swap=args.swap, interp=args.interp, enc=args.enc,
                       crf=args.crf, size=size, force=args.force, gop=args.gop,
                       projection=args.projection, proj_fov=args.proj_fov,
                       proj_pitch=args.proj_pitch,
                       color_match=not args.no_color_match,
                       dive_case=args.dive_case,
                       water_segments=_water_segments(args.water),
                       air_fov=args.air_fov,
                       water_fov=args.water_fov,
                       water_cubic=args.water_cubic,
                       temporal_fill=args.temporal_fill,
                       quiet=args.quiet)
            print(f"wrote {out}")
        except LookError as e:
            failed += 1
            print(f"  !! {src.name}: {e}")
    if len(jobs) > 1:
        print(f"done: {len(jobs) - failed} ok, {failed} failed")


def cmd_sheet(args):
    m = _media(Path(args.file), kind=args.from_kind)
    base = Path(args.out)
    every = 0.0 if args.every in (None, "auto") else parse_time(args.every)
    written, index = sheet_png(
        m, base, yaws=args.yaws, pitch=args.pitch, tfov=args.tfov,
        tile=tuple(int(v) for v in args.tile.split("x")),
        every=every, rows=args.rows, pages=args.pages,
        fov=args.fov, swap=args.swap,
        index_path=base.parent / f"{base.name}.index.json")
    for w in written:
        print(f"wrote {w}")
    print(f"wrote {base.parent / (base.name + '.index.json')}  "
          f"({len(written)} pages, {index['rows']} rows, "
          f"every {index['every']}s)")


def cmd_view(args):
    m = _media(Path(args.file), kind=args.from_kind)
    out = Path(args.out)
    w, h = resolve_aspect_size(args.aspect, args.w, args.h,
                               default_w=1600, default_h=900, long_edge=1600)
    view_png(m, out, t=args.t, yaw=args.yaw, pitch=args.pitch, fov=args.fov,
             w=w, h=h, stream=args.stream,
             lens_fov=args.fov_lens, swap=args.swap)
    print(f"wrote {out}  ({w}x{h})")


def cmd_still(args):
    m = _media(Path(args.file), kind=args.from_kind)
    crop = None
    if args.crop:
        crop = tuple(int(v) for v in args.crop.split(","))
        if len(crop) != 4:
            die("--crop wants x,y,w,h")
    out = Path(args.out)
    still_png(m, out, t=args.t, eq=tuple(int(v) for v in args.eq.split("x")),
              crop=crop, out_w=args.w, fov=args.fov, swap=args.swap,
              projection=args.projection, proj_fov=args.proj_fov,
              proj_pitch=args.proj_pitch)
    print(f"wrote {out}")


def cmd_plan(args):
    m = _media(Path(args.file), kind=args.from_kind)
    if m.is_raw and not args.accept_raw:
        die(f"{m.path.name} is raw fisheye; plan on a stitched equirect video "
            f"(stitch --quality proxy first) or pass --accept-raw")
    plan = make_plan(m, clip=parse_time(args.clip),
                     yaws=tuple(float(v) for v in args.yaws.split(",") if v.strip()),
                     pitch=args.pitch, fov=args.fov, master=args.master,
                     min_len=args.min_len)
    if m.path.suffix.lower() == ".insv" and m.kind == "dual2":
        plan.update(insv=str(m.path.resolve()), lens_guard="auto")
    out = Path(args.out)
    save_plan(out, plan)
    print(f"wrote {out}  ({len(plan['shots'])} shots)")
    for s in plan["shots"]:
        print(f"  {s['name']:4s} {fmt_ts(s['start'])}-{fmt_ts(s['end'])}  "
              f"yaw {s['yaw'][0]:g}  score {s['score']:.2f}  {s.get('note', '')}")


def _denoise_arg(text: str):
    try:
        text = text.strip().lower()
        return text if text in ("auto", "iso") else int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected auto, iso or a number of frames") from None


def _render_input(args):
    plan = load_plan(Path(args.plan))
    if args.lens_guard:
        plan["lens_guard"] = args.lens_guard
        for shot in plan.get("shots", []):
            shot.pop("lens_guard", None)
    return plan


def cmd_frame(args):
    plan = _render_input(args)
    if args.insv:
        plan = {**plan, "insv": args.insv}
    t = parse_time(args.t)
    out = Path(args.out) if args.out else Path(args.plan).with_name(f"{Path(args.plan).stem}_{t:07.2f}s.jpg")
    look = look_name(args.look) if args.look else None
    grade = parse_grade(args.grade) if args.grade else None
    p = frame_picture(plan, t, out, shot=None if args.shot is None else args.shot - 1, out_w=args.w, out_h=args.h,
                      aspect=args.aspect, look=look, grade=grade, show_progress=not args.quiet)
    print(f"wrote {p}")


def _tell_grade(shot, got):
    print(f"  {shot.name or shot.label()}: " + (", ".join(f"{k} {v:g}" for k, v in got.items()) or "nothing to change"))


def cmd_enhance(args):
    path = Path(args.plan)
    plan = json.loads(path.read_text())
    load_plan(path)                              # the same checks a render makes
    got = enhance_plan(plan, strength=args.strength, tell=_tell_grade)
    if args.dry_run:
        return
    out = Path(args.out) if args.out else path
    if out == path:
        keep = path.with_name(path.stem + ".before_enhance.json")
        if not keep.exists():
            keep.write_text(path.read_text())
            print(f"kept the plan as it was: {keep}")
    out.write_text(json.dumps(got, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {out}")


def cmd_render(args):
    plan = _render_input(args)
    if args.insv:
        plan = {**plan, "insv": args.insv}
    show = not args.quiet
    if args.enhance is not None:
        plan = enhance_plan(plan, strength=args.enhance, tell=_tell_grade if show else None)
    over = {k: v for k, v in (("color_match", args.color_match), ("parallax", args.parallax),
                              ("deflicker", args.deflicker), ("bits", args.bits)) if v is not None}
    if args.parallax:
        over["parallax_asked"] = True
    if args.defringe is not None:
        over["defringe"] = min(1.0, max(0.0, args.defringe))
    if args.cut or args.keep:
        # trimming for this run: stretches left out of, or alone kept of, whatever shots they fall into
        plan, gone = trim_plan(plan, cuts=[parse_span(c) for c in args.cut or []],
                               keeps=[parse_span(k) for k in args.keep or []])
        if show:
            for name in gone:
                print(f"nothing is kept of '{name}': left out of this run")
    # A plan with an .insv renders straight from the lenses (one GPU pass, no equirect master):
    # always for dive-case footage, and for bare lenses when no master has been stitched --
    # unless the two-step master route is asked for.
    via_master = args.from_master or args.stitch_master or args.force_stitch
    direct = None if via_master else plan_direct_insv(plan)
    if direct is None and plan_uses_guard(plan):
        raise LookError("lens guard correction needs a direct render from the original insv, without master flags")
    if direct is None and (args.stitch_master or args.force_stitch):
        ensure_plan_master(plan, force=args.force_stitch, show_progress=show)
    master = plan.get("master")
    src_name = master if master and (Path(master).exists() or not plan.get("source")) else plan.get("source")
    if not src_name:
        if direct is None:
            raise LookError("the plan names no 'source' / 'master' to reframe (and no 'insv' to render from)")
        src_name = str(direct)                     # only names the default output folder
    src = Path(src_name)
    m = None
    if direct is None:
        m = _media(src, kind=args.from_kind)
    elif show:
        print(f"direct render from {direct.name} (lenses -> view in one pass; "
              f"--from-master reframes the stitched master instead)")
    out_dir = Path(args.out) if args.out else src.parent / "clips" / src.stem
    stab = False if args.no_stabilize else None
    look = look_name(args.look) if args.look else None
    grade = parse_grade(args.grade) if args.grade else None
    if show and (look or grade):
        print("look: " + ", ".join(([LOOK_TITLES[look]] if look else [])
                                   + [f"{k} {v:g}" for k, v in (grade or {}).items()]) + "  (overrides the plan)")
    results = render_plan(m, plan, out_dir, out_w=args.w, out_h=args.h,
                          aspect=args.aspect, crf=args.crf, preset=args.preset,
                          interp=args.interp, audio=not args.no_audio,
                          stabilize=stab, insv=args.insv, direct=direct is not None,
                          temporal_fill=args.temporal_fill, denoise=args.denoise, finish_over=over, defog=args.defog,
                          look=look, grade=grade, show_progress=show)
    for p, sh in results:
        st = verify_stability(p, show_progress=show)
        print(f"wrote {p}   ({sh.label()})  "
              f"[dx={st['flow_dx']:.2f} dy={st['flow_dy']:.2f} dr={st['flow_dr']:.3f} "
              f"edge_div={st['edge_div']:.2f} black={st['black_borders']} "
              f"jerk={st['mean_jerk']:.2f}]")
    if args.join and results:
        raw = plan.get("shots", [])
        fades = [(f.fade_in, f.fade_out) for f in
                 (Finish.from_plan(plan, raw[i] if i < len(raw) and isinstance(raw[i], dict) else None)
                  for i in range(len(results)))]
        film = join_clips([p for p, _ in results], Path(args.join), fades)
        print(f"joined {len(results)} shots -> {film}   (picture copied, not re-encoded)")
    if direct is not None:
        print(f"done: {len(results)} clips straight from {direct}")
    else:
        print(f"done: {len(results)} clips from {summarise(plan)}")


def cmd_reframe(args):
    m = _media(Path(args.file), kind=args.from_kind)
    shots = []
    for spec in args.shot:
        name = ""
        if "|" in spec:
            spec, name = spec.split("|", 1)
        sh = parse_shot(spec)
        sh.name = name
        sh.coord_frame = args.coord_frame
        shots.append(sh)
    out_dir = Path(args.out) if args.out else m.path.parent / "clips" / m.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    w, h = resolve_aspect_size(args.aspect, args.w, args.h)
    stab = False if args.no_stabilize else None
    show = not args.quiet
    for i, sh in enumerate(shots, 1):
        if show:
            print(f"[{i}/{len(shots)}] {sh.label()}  ({w}x{h})")
        out = out_dir / f"{i:02d}_{sh.safe_name}.mp4"
        reframe(m, sh, out, out_w=w, out_h=h, crf=args.crf,
                preset=args.preset, interp=args.interp, audio=not args.no_audio,
                stabilize=stab, insv=args.insv, show_progress=show)
        st = verify_stability(out, show_progress=show)
        print(f"wrote {out}   ({sh.label()})  "
              f"[dx={st['flow_dx']:.2f} dy={st['flow_dy']:.2f} dr={st['flow_dr']:.3f} "
              f"edge_div={st['edge_div']:.2f} black={st['black_borders']} "
              f"jerk={st['mean_jerk']:.2f}]")


def cmd_projections(args):
    print(f"{'name':13s} {'v360':12s} {'aspect':>6s}  default")
    for name in PROJECTION_NAMES:
        p = PROJECTIONS[name]
        extra = f"fov {p.h_fov:g}" if p.h_fov else "full sphere"
        if p.pitch:
            extra += f", pitch {p.pitch:g}"
        print(f"{name:13s} {p.proj:12s} {p.aspect:6.2f}  {extra}")
    print("\naliases: " + ", ".join(sorted(PROJECTIONS)))
    print("use: look360 stitch CLIP -p NAME [--proj-fov DEG] [--proj-pitch DEG]")


def cmd_looks(args):
    print("looks (plan or shot \"look\": NAME, or `look360 render plan.json --look NAME`):")
    for name, vals in LOOKS.items():
        desc = ", ".join(f"{k} {v:g}" for k, v in vals.items()) or "the picture as the camera recorded it"
        print(f"  {name:9s} {LOOK_TITLES.get(name, name):9s} {desc}")
    print("\ncontrols (plan or shot \"grade\": {NAME: VALUE, ...}, or `--grade NAME=VALUE,...`), set on top of the look:")
    notes = {
        "brightness": "mid-tone brightness, colour follows", "contrast": "S-curve around mid grey",
        "saturation": "0 = black and white, 1 = as shot", "warmth": "+ warmer, - cooler", "tint": "+ magenta, - green",
        "shadows": "+ opens up dark areas", "highlights": "- pulls bright sky and cloud down",
        "clarity": "local contrast", "sharpen": "unsharp mask", "black": "input level shown as black",
        "white": "input level shown as white", "vibrance": "colour for what has little of it; skin is held back",
        "blackpoint": "+ deepens the darkest tones, - lifts them", "gamma": "mid-tone gamma on the luma alone",
    }
    neutral = look_values()
    for k in GRADE_KEYS:
        lo, hi = GRADE_LIMITS[k]
        print(f"  {k:11s} {lo:g} .. {hi:g}   neutral {neutral[k]:g}   {notes.get(k, '')}")


def cmd_edit(args):
    target, _ = resolve_card_path(Path(args.target))
    if target.is_dir():                       # a folder of camera files: every clip on one page
        from .library import serve_library
        return serve_library(target, port=args.port, open_browser=not args.no_browser)
    photo_plan = None
    if target.suffix.lower() == ".json":      # the plan of a photo leads to the photo
        try:
            photo = json.loads(target.read_text()).get("photo")
        except (OSError, ValueError, AttributeError):
            photo = None
        if photo:
            photo_plan, target = target, Path(photo)
            if not target.is_file():
                raise LookError(f"{photo_plan} is the plan of the photo {target}, which is not there")
    if target.suffix.lower() == ".insp":      # a photo: its folder, with this photo open
        from .library import serve_library
        return serve_library(target.parent, port=args.port, open_browser=not args.no_browser, first=target.stem,
                             first_plan=photo_plan)
    serve_editor(target, port=args.port, out_dir=Path(args.out) if args.out else None,
                 proxy=Path(args.proxy) if args.proxy else None, open_browser=not args.no_browser,
                 sharp=args.sharp_preview)


def cmd_metadata(args):
    """What a camera file says about itself (`get`), and changing it inside the file (`set`)."""
    import time

    from . import metadata as md

    quiet = getattr(args, "quiet", False)

    def bar(label, total, unit=1.0, suffix=""):
        last = [0.0]

        def tick(done):
            now = time.monotonic()
            if quiet or total <= 0 or (now - last[0] < 0.5 and done < total):
                return
            last[0] = now
            end = "\n" if done >= total else ""
            print(f"\r  {label}: {done / unit:.1f} / {total / unit:.1f}{suffix}", end=end, file=sys.stderr, flush=True)
        return tick

    if args.action == "get":
        field = "all"
        files = list(args.args)
        if files[0] in md.FIELDS + ("all",):
            field = files.pop(0)
        if not files:
            raise LookError("give a file: look360 metadata get [" + " | ".join(md.FIELDS) + "] FILE ...")
        for f in files:
            got = md.get_fields(Path(f))
            if field != "all":
                v = got[field]
                text = "" if v is None else (f"{v:%Y-%m-%d %H:%M:%S}" if field == "date" else str(v))
                print(text if len(files) == 1 else f"{Path(f).name}\t{text}")
                continue
            print(f"{Path(f).name}  ({got['kind']})")
            for k in md.FIELDS:
                v = got[k]
                if v is None:
                    continue
                print(f"  {k:<10}" + (f"{v:%Y-%m-%d %H:%M:%S}   ({got['date_source']})" if k == "date" else str(v)))
            if got["recordings"]:
                print(f"  the card's index: the metadata of {got['recordings']} recordings")
            for where, text in got["places"]:
                print(f"      {where + ':':<32}{text}")
            for note in got["notes"]:
                print(f"      note: {note}")
        return

    # set
    if args.field != "date":
        raise LookError(f"only these can be set: {', '.join(md.SETTABLE)}")
    change = md.DateChange(args.value)
    files = [Path(f) for f in args.files]
    for f in files:
        if f.is_dir():
            raise LookError(f"{f} is a folder: `metadata set` works on files (give them, e.g. {f}/*)")
    project = None
    if not args.no_project:
        project = Path(args.project) if args.project else Path.cwd()
        if not any((project / d).is_dir() for d in md.CACHE_DIRS):
            if args.project:
                raise LookError(f"{project} has no {' / '.join(md.CACHE_DIRS)} folder: not a look360 project")
            project = None
    doc = md.plan_changes(files, change, project=project, progress=bar("reading", len(files)) if len(files) > 20 else None)
    n = md.totals(doc)
    print(f"set date {change.text}: {len(doc['files'])} file" + ("s" if len(doc["files"]) != 1 else "") + f" under {doc['root']}")
    print("\n".join(md.summary_lines(doc)))
    if args.list:
        for f in doc["files"]:
            if f["patches"] or f["mtime_ns_new"] != f["mtime_ns_old"]:
                print(f["path"])
                for off, old, new, what in f["patches"]:
                    print(f"    byte {off}: {old} -> {new}   {what}")
        for t in (doc.get("project") or {}).get("texts", []):
            print(f"project: {t['path']}: {len(t['patches'])} places")
    if not (n["places"] or n["times"]):
        print("nothing to change")
        return
    if args.dry_run:
        print("nothing was changed (-n).")
        return
    total = sum(f["size"] for f in doc["files"])
    if not args.no_verify:
        wrong = md.checksum(doc, "before", progress=bar("checksums before", total, 1e9, " GB"))
        if wrong:
            raise LookError("not started: " + "; ".join(wrong[:4]))
    n = md.apply_changes(doc, progress=bar("files", len(doc["files"])) if len(doc["files"]) > 20 else None)
    print(f"changed: {n['places']} places inside the files, {n['times']} file times"
          + (f", {n['project']} in the project's seam solutions" if doc.get("project") else ""))
    if not args.no_verify:
        wrong = md.checksum(doc, "after", progress=bar("checksums after", total, 1e9, " GB"))
        if wrong:
            raise LookError("CHECK FAILED: " + "; ".join(wrong[:6]))
        print("checked: every other byte of " + ("the file is" if len(doc["files"]) == 1 else f"the {len(doc['files'])} files is") + " as it was")


def cmd_viewer(args):
    video = Path(args.file)
    out = write_viewer(video, Path(args.out) if args.out else None)
    print(f"wrote {out}")
    if args.serve:
        serve(video.parent, args.port)
    else:
        print(f"to view:  cd {video.parent} && python3 -m http.server {args.port}")
        print(f"then open http://localhost:{args.port}/{out.name}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="look360", description=__doc__)
    ap.add_argument("--version", action="version", version=f"look360 {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def kind_opt(p):
        p.add_argument("--from", dest="from_kind", default=None,
                       choices=["dual2", "dfisheye", "equirect"],
                       help="force the input layout instead of guessing")

    def guard_opt(p):
        p.add_argument("--lens-guard", choices=GUARD_MODES,
                       help="lens guard calibration for this run (X4, X4 Air, X5, X6; auto checks the camera tags and seam alignment)")

    p = sub.add_parser("guard", help="show the lens guard profile and how it was chosen")
    p.add_argument("path")
    guard_opt(p)
    p.set_defaults(fn=cmd_guard)

    p = sub.add_parser("probe", help="list files, detect packing, total duration")
    p.add_argument("path")
    kind_opt(p)
    p.set_defaults(fn=cmd_probe)

    def trim_options(p):
        p.add_argument("file", help="source .insv (the matching .lrv follows it when present)")
        p.add_argument("-o", "--out", help="new .insv file (default: append -trim)")
        p.add_argument("--start", default="0", help="first frame, in seconds or H:MM:SS.s (default: 0)")
        stop = p.add_mutually_exclusive_group()
        stop.add_argument("--end", help="exclusive end time (default: end of clip)")
        stop.add_argument("--duration", help="length to keep from --start")
        p.add_argument("--keyframe", action="store_true",
                       help="start at the preceding keyframe to avoid re-encoding the lenses")
        p.add_argument("--no-lrv", action="store_true", help="skip the companion preview")
        p.set_defaults(fn=cmd_trim)

    trim_options(sub.add_parser("trim", help="trim a camera .insv with sound, gyro and lens metadata"))
    insv = sub.add_parser("insv", help="camera file operations")
    trim_options(insv.add_subparsers(required=True).add_parser("trim", help="same as look360 trim"))

    p = sub.add_parser("stitch", help="stitch .insv/.lrv dual fisheye -> equirect 360")
    guard_opt(p)
    p.add_argument("path")
    p.add_argument("-o", "--out", help="output file (single input) or directory")
    p.add_argument("--quality", choices=["master", "proxy"], default="master")
    p.add_argument("--size", help="output WxH "
                   f"(default {MASTER_SIZE[0]}x{MASTER_SIZE[1]} master, "
                   f"{PROXY_SIZE[0]}x{PROXY_SIZE[1]} proxy)")
    p.add_argument("--fov", type=float, default=190.0,
                   help="lens field of view in degrees across the frame width (default 190 for X4)")
    p.add_argument("-p", "--projection", default="equirect",
                   help="output flattening: " + ", ".join(PROJECTION_NAMES))
    p.add_argument("--proj-fov", type=float, default=None,
                   help="fov of the flattened frame (default: per projection)")
    p.add_argument("--proj-pitch", type=float, default=None,
                   help="pitch of the flattened frame (default: per projection)")
    p.add_argument("--swap", action="store_true", help="swap front/rear lens order")
    p.add_argument("--interp", default="line",
                   help="v360 interpolation: line|cube|lanc|sp16|mitchell")
    p.add_argument("--enc", default="auto", choices=["auto", "vaapi", "h264_vaapi", "x265", "x264"])
    p.add_argument("--crf", type=int, default=None, help="quality (vaapi: qp)")
    p.add_argument("--gop", type=int, default=None, metavar="N",
                   help="key-frame distance in frames (a short one, e.g. 15, makes the file quick to scrub through)")
    p.add_argument("--no-lrv", action="store_true",
                   help="proxy quality: stitch from the camera file itself even when a low-resolution .lrv exists "
                        "(with --size, a sharp proxy)")
    p.add_argument("--no-color-match", action="store_true",
                   help="disable automatic inter-lens exposure/white-balance matching")
    p.add_argument("--dive-case", default="off", choices=["on", "off"],
                   help="footage shot in an Invisible Dive Case: calibrated dome refraction (neutral in "
                        "air, magnifying inside --water segments) and a fill of the underwater blind "
                        "band between the lenses (default: off)")
    p.add_argument("--water", action="append", default=[], metavar="START-END",
                   help="underwater time range for --dive-case on (repeatable), e.g. --water 11.3-40.8")
    p.add_argument("--air-fov", type=float, default=DEFAULT_DIVE_AIR_FOV,
                   help=f"dive-case lens FOV scale in air (default {DEFAULT_DIVE_AIR_FOV:g}: seam-closing scale that "
                        "hides the case hardware; the optically true value is ~184.5)")
    p.add_argument("--water-fov", type=float, default=DEFAULT_DIVE_WATER_FOV,
                   help=f"dive-case paraxial FOV scale underwater: lens angle = true angle * 190 / FOV "
                        f"near the axis (default {DEFAULT_DIVE_WATER_FOV:g})")
    p.add_argument("--water-cubic", type=float, default=DEFAULT_DIVE_WATER_CUBIC,
                   help=f"dive-case underwater cubic refraction term (default {DEFAULT_DIVE_WATER_CUBIC:g})")
    p.add_argument("--temporal-fill", action=argparse.BooleanOptionalAction, default=False,
                   help="dive-case: also show objects inside the underwater blind band by borrowing them "
                        "from gyro-registered frames up to 1.5 s earlier / later -- real footage, but not "
                        "from that instant, and slower (default: off, the band is filled from the "
                        "current frame only)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--progress", action="store_true", help="show progress bar (enabled by default)")
    p.add_argument("-q", "--quiet", action="store_true", help="hide progress bars")
    p.set_defaults(fn=cmd_stitch)

    p = sub.add_parser("sheet", help="contact sheet: sampled times x yaw angles")
    p.add_argument("file")
    p.add_argument("-o", "--out", required=True, help="output base path (no ext)")
    p.add_argument("--yaws", default="0,60,120,180,240,300")
    p.add_argument("--pitch", type=float, default=0.0)
    p.add_argument("--tfov", type=float, default=100.0, help="tile horizontal fov")
    p.add_argument("--tile", default="512x288")
    p.add_argument("--every", default="auto", help="seconds between samples, or auto")
    p.add_argument("--rows", type=int, default=6)
    p.add_argument("--pages", type=int, default=6)
    p.add_argument("--fov", type=float, default=None, help="lens fov for raw input")
    p.add_argument("--swap", action="store_true")
    kind_opt(p)
    p.set_defaults(fn=cmd_sheet)

    p = sub.add_parser("view", help="flat perspective still at yaw/pitch/fov")
    p.add_argument("file")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--t", default="0")
    p.add_argument("--yaw", type=float, default=0.0)
    p.add_argument("--pitch", type=float, default=0.0)
    p.add_argument("--fov", type=float, default=90.0, help="horizontal fov of the view")
    p.add_argument("--w", type=int, default=None)
    p.add_argument("--h", type=int, default=None)
    p.add_argument("--aspect", default=None, help="aspect ratio e.g. 16:9, 3:4, 4:3, 9:16, 1:1")
    p.add_argument("--stream", type=int, default=None,
                   help="view one raw lens stream (0=front, 1=rear) of an .insv")
    p.add_argument("--fov-lens", type=float, default=None)
    p.add_argument("--swap", action="store_true")
    kind_opt(p)
    p.set_defaults(fn=cmd_view)

    p = sub.add_parser("still", help="one equirectangular frame, optional crop")
    p.add_argument("file")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--t", default="0")
    p.add_argument("--eq", default="2880x1440", help="equirect render size from raw")
    p.add_argument("--crop", help="x,y,w,h in equirect pixels")
    p.add_argument("--w", type=int, default=1600)
    p.add_argument("--fov", type=float, default=None)
    p.add_argument("--swap", action="store_true")
    p.add_argument("-p", "--projection", default="equirect",
                   help="output flattening: " + ", ".join(PROJECTION_NAMES))
    p.add_argument("--proj-fov", type=float, default=None)
    p.add_argument("--proj-pitch", type=float, default=None)
    kind_opt(p)
    p.set_defaults(fn=cmd_still)

    p = sub.add_parser("plan", help="propose shots by motion score (editable JSON)")
    p.add_argument("file", help="stitched equirect video (proxy is fine)")
    p.add_argument("-o", "--out", required=True, help="plan JSON to write")
    p.add_argument("--clip", default="6", help="target seconds per shot")
    p.add_argument("--yaws", default="0,60,120,180,240,300")
    p.add_argument("--pitch", type=float, default=0.0)
    p.add_argument("--fov", type=float, default=95.0)
    p.add_argument("--master", default=None,
                   help="master file to record in the plan for rendering")
    p.add_argument("--min-len", type=float, default=2.0, dest="min_len")
    p.add_argument("--accept-raw", action="store_true",
                   help="allow planning on raw fisheye (slow, less accurate)")
    kind_opt(p)
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("frame", help="one frame of a plan as a picture (JPEG / PNG), as a render shows it")
    guard_opt(p)
    p.add_argument("plan")
    p.add_argument("--t", required=True, help="time of the frame in the clip (seconds or m:ss)")
    p.add_argument("--shot", type=int, default=None, help="number of the shot (1 = first; default: the shot that holds the time)")
    p.add_argument("-o", "--out", help="picture to write (.jpg or .png; default next to the plan)")
    p.add_argument("--w", type=int, default=None, help="width (default 3840 or derived from --aspect / the plan)")
    p.add_argument("--h", type=int, default=None, help="height (default 2160 or derived from --aspect / the plan)")
    p.add_argument("--aspect", default=None, help="shape of the picture, e.g. 16:9, 9:16, 1:1 (default: the plan's)")
    p.add_argument("--look", default=None, metavar="NAME", help="colour filter instead of the plan's (see `look360 looks`)")
    p.add_argument("--grade", action="append", default=None, metavar="NAME=VALUE[,NAME=VALUE...]",
                   help="single picture controls on top of the look")
    p.add_argument("--insv", default=None, help="camera file to render from instead of the plan's")
    p.add_argument("-q", "--quiet", action="store_true", help="hide progress bars")
    p.set_defaults(fn=cmd_frame)

    p = sub.add_parser("render", help="render a plan JSON to flat clips (default 4K)")
    guard_opt(p)
    p.add_argument("plan")
    p.add_argument("-o", "--out", help="output directory")
    p.add_argument("--w", type=int, default=None, help="output width (default 3840 or derived from --aspect)")
    p.add_argument("--h", type=int, default=None, help="output height (default 2160 or derived from --aspect)")
    p.add_argument("--aspect", default=None,
                   help="output aspect ratio projected directly from 360° sphere (e.g. 16:9, 3:4, 4:3, 9:16, 4:5, 1:1)")
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--preset", default="medium")
    p.add_argument("--interp", default="cube", choices=["cube", "line"],
                   help="projection resampling filter (default: cube)")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--no-stabilize", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true", help="hide progress bars")
    p.add_argument("--insv", default=None, help="source .insv carrying IMU for 3D FlowState stabilization")
    p.add_argument("--from-master", action="store_true",
                   help="reframe the stitched master / proxy even when the plan could render straight from "
                        "plan['insv'] (the default for dive-case plans, and for bare-lens plans whose master "
                        "has not been stitched)")
    p.add_argument("--stitch-master", action="store_true",
                   help="stitch plan['master'] from plan['insv'] (using plan dive_case/water/air_fov/water_fov) "
                        "if missing, then reframe it (implies --from-master)")
    p.add_argument("--force-stitch", action="store_true",
                   help="force re-stitching plan['master'] before rendering (implies --from-master)")
    p.add_argument("--join", metavar="FILM.mp4",
                   help="also join the rendered shots into one film (picture stream-copied; sound faded "
                        "like each shot's own \"fade\")")
    p.add_argument("--cut", action="append", default=None, metavar="FROM-TO",
                   help="direct renders: leave this stretch of the clip out of whatever shot it falls into, for this "
                        "run (seconds or m:ss, e.g. --cut 12.5-20 --cut 1:02-1:30; may be repeated). A shot with "
                        "cuts is still one clip: its pieces are joined. Adds to the plan's own \"cuts\"")
    p.add_argument("--keep", action="append", default=None, metavar="FROM-TO",
                   help="direct renders: keep only these stretches of the clip (may be repeated); everything else "
                        "is cut out of the shots, and a shot nothing is kept of is left out")
    p.add_argument("--look", default=None, metavar="NAME",
                   help="direct renders: colour filter for every shot -- " + ", ".join(LOOKS) + " (original = as the "
                        "camera recorded it). Replaces the plan's \"look\" and \"grade\"; see `look360 looks`")
    p.add_argument("--grade", action="append", default=None, metavar="NAME=VALUE[,NAME=VALUE...]",
                   help="direct renders: set single picture controls by hand on top of the look in force, e.g. "
                        "--grade brightness=0.2,contrast=0.3 (names: " + ", ".join(GRADE_KEYS) + "; may be repeated)")
    p.add_argument("--enhance", type=float, nargs="?", const=1.0, default=None, metavar="STRENGTH",
                   help="direct renders: set the picture controls of every shot from what it looks like, for this run "
                        "(`look360 enhance` writes them into the plan instead)")
    p.add_argument("--bits", type=int, choices=(8, 10), default=None,
                   help="direct renders: bits per sample of the film; 10 = HEVC Main 10, smoother gradients under a "
                        "strong grade (default: the plan's \"bits\", else 8)")
    p.add_argument("--color-match", action=argparse.BooleanOptionalAction, default=None,
                   help="direct renders: bring the two lenses to one brightness and colour where they meet")
    p.add_argument("--parallax", action=argparse.BooleanOptionalAction, default=None,
                   help="direct renders: align the lenses for every degree along the seam, for things close to the camera (on by "
                        "default; --no-parallax for the older, quicker seam)")
    p.add_argument("--deflicker", action=argparse.BooleanOptionalAction, default=None,
                   help="direct renders: take out the flicker of 50 / 60 Hz lamps")
    p.add_argument("--defringe", type=float, nargs="?", const=1.0, default=None, metavar="STRENGTH",
                   help="direct renders: take the violet out of fringes beside burnt-out areas (0..1, default 1)")
    p.add_argument("--denoise", type=_denoise_arg, default=None, metavar="auto|iso|N",
                   help="direct renders: \"auto\" cleans in two passes, every place as strongly as its own noise asks "
                        "for; \"iso\" does it by the ISO the camera wrote down, the same everywhere; "
                        "a number cleans up the camera encoder's ripple / block / mush with a "
                        "motion-compensated filter over N frames on each side (2 is a good value, 0 = off); "
                        "the shot is stitched at 2/3 size, cleaned and enlarged. Overrides the plan's "
                        "\"denoise\" (plans can also carry \"grade\" and \"fade\")")
    p.add_argument("--defog", type=float, nargs="?", const=FOG_STRENGTH, default=None, metavar="STRENGTH",
                   help="direct renders: measure a fogged / smeared patch on each lens over the shot and take "
                        f"its veil off before stitching (default strength {FOG_STRENGTH:g}, 0 = off). Overrides "
                        "the plan's \"defog\"")
    p.add_argument("--temporal-fill", action=argparse.BooleanOptionalAction, default=False,
                   help="dive-case: also show objects inside the underwater blind band by borrowing them "
                        "from gyro-registered frames up to 1.5 s earlier / later -- real footage, but not "
                        "from that instant, and slower (default: off, the band is filled from the "
                        "current frame only)")
    kind_opt(p)
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("reframe", help="one-off: export flat clips at chosen angles (default 4K)")
    p.add_argument("file", help="equirect video (master or proxy)")
    p.add_argument("--shot", action="append", required=True,
                   help="START-END:YAW[:PITCH[:FOV]][|name]  (A>B = pan)")
    p.add_argument("-o", "--out", help="output directory")
    p.add_argument("--w", type=int, default=None, help="output width (default 3840 or derived from --aspect)")
    p.add_argument("--h", type=int, default=None, help="output height (default 2160 or derived from --aspect)")
    p.add_argument("--aspect", default=None,
                   help="output aspect ratio projected directly from 360° sphere (e.g. 16:9, 3:4, 4:3, 9:16, 4:5, 1:1)")
    p.add_argument("--crf", type=int, default=18)
    p.add_argument("--preset", default="medium")
    p.add_argument("--interp", default="cube", choices=["cube", "line"],
                   help="projection resampling filter (default: cube)")
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--no-stabilize", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true", help="hide progress bars")
    p.add_argument("--insv", default=None, help="source .insv carrying IMU for 3D FlowState stabilization")
    p.add_argument("--coord-frame", default="camera", choices=["camera", "world"],
                   help="interpret shot yaw/pitch in camera frame or gravity-leveled world frame")
    kind_opt(p)
    p.set_defaults(fn=cmd_reframe)

    p = sub.add_parser("projections", help="list the flattening strategies")
    p.set_defaults(fn=cmd_projections)

    p = sub.add_parser("enhance", help="set the picture controls of every shot of a plan from what it looks like")
    p.add_argument("plan")
    p.add_argument("--strength", type=float, default=1.0, help="0.5 = half of it, 1.5 = more (default 1)")
    p.add_argument("-o", "--out", help="plan to write (default: the plan itself; the first time it is kept as "
                                       "NAME.before_enhance.json)")
    p.add_argument("-n", "--dry-run", action="store_true", help="only print the values")
    p.set_defaults(fn=cmd_enhance)

    p = sub.add_parser("looks", help="list the colour filters and the picture controls of a plan / render")
    p.set_defaults(fn=cmd_looks)

    p = sub.add_parser("edit", help="web editor: aim the camera, edit keyframes, save the plan, render")
    p.add_argument("target", help="an edit plan (.json), a camera file (.insv) to start a new plan for, or a folder "
                                  "of camera files (an SD card): its clips on one page, each opened with a click")
    p.add_argument("-o", "--out", help="folder the editor's renders go to (default clips/<plan>/editor)")
    p.add_argument("--port", type=int, default=8124)
    p.add_argument("--proxy", help="equirect preview video to use instead of stitching / finding one")
    p.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    p.add_argument("--sharp-preview", action="store_true",
                   help="also stitch a 3840x1920 copy of the clip for sharper playback (once per clip, about as "
                        "long as a 4K render of the whole clip; it can also be started from the page). Paused "
                        "frames are shown at the camera's full resolution either way")
    p.set_defaults(fn=cmd_edit)

    p = sub.add_parser("metadata", help="what a camera file says about itself, and changing its date (get / set)",
                       description="Metadata of camera files (.insv, .lrv, .insp).  `get` reads it; `set date` changes when a "
                                   "file says it was recorded -- inside the file, in place, at the same length; the file "
                                   "keeps its name.  To take a change back, set the date again.")
    msub = p.add_subparsers(dest="action", required=True, metavar="{get,set}")
    g = msub.add_parser("get", help="show a file's metadata: " + ", ".join(METADATA_FIELDS) + " (default: all, with every place a date is stored)")
    g.add_argument("args", nargs="+", metavar="[FIELD] FILE", help="optionally one of: " + ", ".join(METADATA_FIELDS) + ", all; then the file(s)")
    s2 = msub.add_parser("set", help="change a file's metadata; FIELD is date",
                         description="set date VALUE FILE...: VALUE is a year (2026: same day, month and time), a day (2026-10-06: "
                                     "same time), a day and time (\"2026-10-06 22:31:38\") or a shift (+3h, -1d12h).  Changed: the "
                                     "camera's metadata record, the MP4 header, photo EXIF, the file's time; for the card's index "
                                     "(fileinfo_list.list) every recording in it.  Not changed: file names.")
    s2.add_argument("field", choices=METADATA_SETTABLE)
    s2.add_argument("value")
    s2.add_argument("files", nargs="+", metavar="FILE")
    s2.add_argument("-n", "--dry-run", action="store_true", help="only list what would change")
    s2.add_argument("--list", action="store_true", help="list every single change, byte by byte")
    s2.add_argument("--no-verify", action="store_true",
                    help="skip the checksums before and after (they read every file twice: ~4 min per 50 GB each)")
    s2.add_argument("--project", metavar="DIR", help="the look360 project whose seam solutions follow the file's time "
                                                     "(default: the current folder, when it has processed/)")
    s2.add_argument("--no-project", action="store_true", help="leave the project's caches alone")
    s2.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(fn=cmd_metadata)

    p = sub.add_parser("viewer", help="write an HTML 360 viewer next to a video")
    p.add_argument("file")
    p.add_argument("-o", "--out")
    p.add_argument("--port", type=int, default=8123)
    p.add_argument("--serve", action="store_true")
    p.set_defaults(fn=cmd_viewer)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:3] == ["metadata", "set", "date"] and len(argv) > 3 and re.fullmatch(r"-(\d+[dhms])+", argv[3]):
        argv[3] = "shift:" + argv[3]            # a shift back in time (-3h) would be taken for an option
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except LookError as e:
        die(str(e))
    except ValueError as e:
        die(str(e))
    return 0


if __name__ == "__main__":
    sys.exit(main())
