# The web editor

```bash
look360 edit plans/CLIP.json        # an existing plan
look360 edit /path/to/CLIP.insv     # starts a new plan for that clip
look360 edit plans/CLIP.json --port 8125 --no-browser
look360 edit /path/to/DCIM/Camera01 # a folder or the SD card: every clip and photo on one page
look360 edit /path/to/IMG_..._003.insp  # a photo: views instead of shots, each saved as a picture
```

It serves one page on `http://127.0.0.1:8124/`, reachable from this computer only,
and keeps running until stopped. A second clip needs another `--port`, unless a folder is open: then the person
switches between its clips on one page, and each keeps its unsaved state meanwhile. The first
start on a clip stitches a preview from the camera's `.lrv`: about a minute for a
short clip, longer for a long one. Start it in the background and tell the person
the address; you cannot see the page.

## What the person can do there

- **Aim.** Paused, dragging the picture aims the camera at the playhead and adds a
  keyframe; the wheel changes the field of view. While the video plays, dragging
  steers, and the path is written as keyframes when they let go. With "dragging
  sets keyframes" unchecked the mouse only looks around and nothing is edited.
- **Timeline tab.** Shots, and per keyframe a thumbnail and its numbers; between two
  keyframes a short line for the stretch from one to the next (the move, its speed,
  its length). A click on that line marks the stretch on the timeline and a click
  between two keyframes on the timeline marks the line.
- **Trimming.** The ends of the selected shot's bar on the timeline can be dragged
  (or start and end typed). To leave out a stretch in the middle: "from here" (`I`)
  at the first frame to go, "to here" (`O`) at the first frame that stays, then
  "Cut out" (`X`); "Keep only" makes the marked stretch the whole shot. Any number
  of cuts; each is a gap in the shot's bar with ends that can be dragged, and a
  line in the list with its times, "go" and "x" (put it back). The shot stays one
  shot and renders as one clip. Playing skips what is cut; playback started inside
  a cut plays it, so that it can be looked at.
- **Flattening tab.** Flat, Wide, Small world or Tunnel at the playhead, blended
  between keyframes. Small world turns and tilts itself to where the most sky
  surrounds the planet.
- **Objects tab.** Mark a thing by clicking it ("Mark one myself": its outline is
  drawn at once; a click on it adds what is missing, an Alt-click takes away what
  does not belong, "Done" ends that), then go to it, aim at it, follow it
  (the camera stays on it while the video plays and keyframes are written; for a
  person, animal or vehicle the page first looks through the shot for it, 15-20 s) or
  track it through the whole shot at once. "Suggest in this frame" finds people, animals
  and vehicles in the paused frame; "Find everyone in this shot" follows each of
  them through the shot and lists them with their whole paths, one object per
  person also when they are out of sight for some seconds (it takes about as long
  as the shot plays). Both also offer scenery that stands apart from what is around
  it as one shape -- a sea stack, a rock in the water -- and follow it by its
  outline. Objects are drawn in the picture with their outlines.
- **Color & effects, Corrections.** The look and its sliders; fog removal, rolling
  shutter, seam, clean-up and fades per shot.
- **Info.** What the camera file says about itself (when it was recorded, length,
  camera, firmware), the file, and the project's files for it (plan, preview video,
  where renders go). An agent gets the same from `look360 metadata get FILE`.
- **Save**, **Output size** and **Render** are always visible. The output size sets
  the shape of the picture (landscape, portrait, square; the preview shows it and
  the plan keeps it as `"aspect"`) and how large it is rendered. A render shows a
  progress bar and lands in `clips/<plan name>/editor/`, never over clips you
  rendered; "Picture of this frame" puts the frame on screen there as a JPEG.

A paused frame is shown at the camera's full resolution with the shot's fog removal
and seam setting. Sharpening, rolling-shutter correction, clean-up and fades only
appear in a render, so "it looks different in the editor" can be true for those.

## Working alongside it

- **Saving changes the plan's shape.** A saved plan is in world coordinates with
  explicit keyframes; `transitions` and `speeds` appear only where they differ within
  a shot, `cuts` only on a shot that has some. Keys the editor does not know are carried over untouched. The first save
  of a session keeps the previous file as `CLIP.before_edit.json`.
- **Read before you write.** If the person may have saved, load the plan again
  before editing it, and do not replace their keyframes with yours unless asked.
- **A running editor has the plan in memory.** If you change the file while it
  runs, their next save writes their version over yours. Ask them to reload the
  page after restarting the editor, or agree who edits.

## Leaving objects for the person

Objects are how you point things out: write them into the plan and they appear in
the Objects tab with a thumbnail and go / aim / follow buttons.

```json
"objects": [{"name": "Lighthouse", "note": "suggested by an agent",
             "points": [[41.0, 212.5, -6.0]]}]
```

A point is `[time, yaw, pitch]` in world coordinates, so a sheet reading is not
enough. To find one: make a half-second test shot with `"coord_frame": "world"`,
`"curve": 0`, fov 60, aimed where you think the thing is at that time; render it
small, look, and adjust until the thing is in the centre. One point is enough; the
person's "follow" or "track shot" takes it from there.

Following holds things that are compact and have a shape of their own. It slides
along roads, hops between identical things and gives up on faint things in mist,
so suggest landmarks, not lines. The page's own buttons recognise people, animals
and vehicles, and follow those well, also behind something for a few seconds. Of
scenery they only offer what stands apart from its surroundings as one shape (a
sea stack against the sea, once it is more than about 4 degrees across); for a
lighthouse, a house among houses or a peak among peaks they have a contrast
finder at best, so named objects from you are what points those out. The person
can then click the thing ("Mark one myself") to give it an outline, which "track
shot" follows.
