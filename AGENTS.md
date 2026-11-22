# AGENTS.md — `look360` Agentic 360° Video Guide

`look360` is a zero-dependency Python CLI and library for stitching Insta360 X4 dual-fisheye footage into seamless 360° or flattened videos, inspecting every direction over time via labeled contact sheets, and reframing virtual-camera shots.

Run the CLI via `.venv/bin/look360` (or `look360` when `.venv` is active).

---

## 1. End-to-End Agent Workflow ("Stitch → See → Plan → Decide → Render")

When asked to review, select angles, or edit Insta360 clips, follow this five-step loop:

### Step 1: Probe & Resolve SD-Card Paths
```bash
.venv/bin/look360 probe /path/to/sdcard/MISC
```
- **SD-Card `MISC/` auto-redirection**: Insta360 SD cards store 457 KB thumbnail/index stubs inside `MISC/` and the real dual-stream `.insv` / `.lrv` media inside sibling `DCIM/Camera01/`. `look360` automatically resolves `MISC/...` paths to `DCIM/Camera*/...`.
- **Paired `.lrv` discovery**: For every `VID_YYYYMMDD_HHMMSS_00_NNN.insv`, `look360` automatically pairs `LRV_YYYYMMDD_HHMMSS_01_NNN.lrv` for fast proxy stitching, contact sheets, and motion planning.

### Step 2: Look (Generate Labeled Contact Sheets)
```bash
.venv/bin/look360 sheet CLIP.insv -o review/CLIP --rows 6 --pages 2
```
- Produces `review/CLIP-01.png`, `review/CLIP-02.png`, ... and `review/CLIP.index.json`.
- **Rows** = timestamps from top to bottom (`t=HH:MM:SS.mmm` burned into each row).
- **Columns** = yaw angles from left to right (`yaw 0`, `yaw 60`, `yaw 120`, `yaw 180`, `yaw 240`, `yaw 300` burned into each tile).
- Always view the generated PNG contact sheets with your image-reading tool before choosing final camera angles.

### Step 3: Propose a Motion-Scored Edit Plan
```bash
.venv/bin/look360 stitch CLIP.insv --quality proxy -o processed/proxies
.venv/bin/look360 plan processed/proxies/CLIP.mp4 -o plans/CLIP.json \
  --master processed/masters/CLIP.mp4 --clip 5
```
- `look360 plan` runs a single-pass GPU-decoded motion analysis across all candidate yaws and time windows, writing an editable JSON plan.
- Motion score is a heuristic starting point (it finds activity, not necessarily the best subject).

### Step 4: Decide & Refine `plan.json` (or Spot-Check Stills)
- Inspect the contact sheets (`review/CLIP-01.png`) alongside `plans/CLIP.json`.
- To check a specific angle or framing at full detail before rendering:
  ```bash
  .venv/bin/look360 view CLIP.insv -o check.png --t 4.5 --yaw 135 --pitch -5 --fov 85
  ```
- Edit `plans/CLIP.json`:
  ```json
  {
    "source": "processed/proxies/CLIP.mp4",
    "master": "processed/masters/CLIP.mp4",
    "shots": [
      {
        "name": "lookout_pan",
        "start": 0.0,
        "end": 4.5,
        "yaw": [120, 180],
        "pitch": [-5, 0],
        "fov": 85
      }
    ]
  }
  ```
  - `yaw: [a, a]` holds a static angle; `yaw: [a, b]` performs a smooth per-frame linear pan.
  - Same for `pitch: [p0, p1]`.

### Step 5: Render Final Clips
```bash
# If rendering final master quality, stitch the master sphere first:
.venv/bin/look360 stitch CLIP.insv --quality master -o processed/masters
# Render all shots in the plan:
.venv/bin/look360 render plans/CLIP.json -o clips/CLIP
```
- Or render one-off shots directly without a plan file:
  ```bash
  .venv/bin/look360 reframe processed/proxies/CLIP.mp4 \
    --shot "0-4.5:120>180:-5:85|lookout_pan" \
    --shot "4.5-8.6:0:0:95|valley_view" \
    -o clips/CLIP
  ```

---

## 2. Flattening Strategies (`-p` / `--projection`)

Both `look360 stitch` (full video) and `look360 still` (single PNG frame) accept `-p NAME` (`--projection NAME`), `--proj-fov DEG`, and `--proj-pitch DEG`:

| Strategy (`-p`) | Aliases | `v360` Mode | Aspect | Default Framing |
| :--- | :--- | :--- | :---: | :--- |
| `equirect` | `panorama` | `equirect` | 2:1 | Full 360°×180° sphere |
| `littleplanet` | `smallworld`, `tinyplanet` | `ball` | 1:1 | Stereographic little planet (`pitch -90°`) |
| `dewarp` | `rectilinear`, `gnomonic`, `perspective` | `flat` | 16:9 | Rectilinear dewarped lens (`fov 100°`) |
| `pannini` | — | `pannini` | 2:1 | Wide architectural Pannini (`fov 120°`) |
| `cylindrical` | — | `cylindrical` | 2:1 | Panoramic cylinder |
| `mercator` | — | `mercator` | 2:1 | Mercator conformal map |
| `fisheye` | — | `fisheye` | 1:1 | Single 200° fisheye circle |
| `hammer` | — | `hammer` | 2:1 | Hammer equal-area globe |
| `sinusoidal` | — | `sinusoidal` | 2:1 | Sinusoidal equal-area |
| `cubemap` | — | `c3x2` | 3:2 | 3×2 cubemap faces |
| `eac` | — | `eac` | 4:3 | Equi-Angular Cubemap |

Examples:
```bash
.venv/bin/look360 still CLIP.insv --t 3 -p smallworld -o smallworld.png
.venv/bin/look360 stitch CLIP.insv -p dewarp --proj-fov 95 --size 1920x1080 -o flat.mp4
```

---

## 3. Stitching Architecture & Invariants (Do Not Break)

If you modify `src/look360/`, preserve these critical invariants discovered and verified on real Insta360 X4 footage:

1. **Per-Lens Projection (`DEFAULT_LENS_FOV = 190.0`)**:
   - Never use `v360=dfisheye:equirect`. `dfisheye` assumes each half-frame is a 180° circle and radially crushes a >180° fisheye.
   - Each X4 square stream (`2880×2880`) contains a circular fisheye whose optical rim (`~3170 px` diameter, `~200°` diagonal cone) slightly overflows the top/bottom/left/right edges of the `2880×2880` sensor (`~190°` edge-to-edge width). Projecting each lens independently at `ih_fov=190:iv_fov=190` minimizes cross-lens geometric seam error at the `90°` boundary.
2. **Great-Circle Seam Mask at `90°` (`_feather_mask`)**:
   - Blend weight is a function of angular distance `d` from the front lens optical axis (`cos(d) = sin(colat) * cos(yaw)`), cross-fading across an `8°` band centered strictly at `d = 90°` (`[86°, 94°]`).
   - Never push the blend boundary out to `fov / 2`: in the diagonal corners of the square sensor, angles `>94°` hit the physical black lens housing and blue chromatic-aberration ring.
3. **Chroma-Plane Mask Packing (`mergeplanes=0x001020:yuv420p`)**:
   - Never convert a grayscale `maskedmerge` mask with `format=gray,format=yuv420p`. That sets the `U` and `V` mask planes to constant `128` (`50%` chroma blend everywhere across the entire 360° sphere, desaturating the sky against the opposite lens's unmapped black background). Always pack `Y`, half-res `U`, and half-res `V` via `mergeplanes=0x001020:yuv420p`.
4. **1-Frame Mask Evaluation (`trim=end_frame=1`)**:
   - The seam mask is static. Always keep `trim=end_frame=1` before `geq` so `ffmpeg` evaluates the trigonometric expression on frame 0 only and `maskedmerge`'s `framesync` repeats that single mask frame for the rest of the clip (`~10×` faster).
   - Never feed an infinite `color` lavfi source into `maskedmerge` (stalls `framesync`).
5. **Factory Optical Calibration (`Record 0x0101`), 1D Epipolar Parallax Flow & Dynamic Seam Color Matching (`calib.py` + `stitch.py`)**:
   - When stitching `.insv`/`.lrv` footage on an OpenCL-capable GPU (`has_opencl()`), `calib.parse_insv_calibration()` parses the per-unit 34-field `132096` factory polynomial calibration from `Record 0x0101` (exact `(cx, cy, R, yaw, pitch, roll, c0..c3, tz)` — where block 0 left-half is Rear/stream 1 and block 1 right-half is Front/stream 0, scaled by `DEFAULT_CROP_RATIO = 6260/6000`).
   - `calib.solve_clip_seam_flow()` solves a spatio-temporally smooth 1D radial epipolar parallax shift `s(t, φ)` along the 90° seam ring (eliminating close-range double-vision ghosting from the 31.6 mm lens baseline) plus temporally smoothed per-frame YUV color/exposure gains, and `stitch._stitch_opencl_flow()` executes a 2-input OpenCL GPU Catmull-Rom stitcher with clean-rim (`r ≤ 1396 px`) and 6-o'clock nadir exclusion straight into `hevc_vaapi`.
   - When OpenCL or factory calibration is unavailable, `_calibrate_color_cached()` + CPU `v360` provides the fallback path.
6. **GPU Acceleration (`VAAPI` + Zero-Copy `OpenCL`) & 4K / Native Master Defaults**:
   - `util.has_vaapi()` checks `/dev/dri/renderD128` once (cached) and enables `-hwaccel vaapi` for GPU decoding plus `h264_vaapi` (proxies/4K reframing) and `hevc_vaapi` (5.7K/8K masters) for hardware encoding.
   - `stitch --quality master` defaults to full native sensor resolution (`5760×2880` for 5.7K X4, `7680×3840` for 8K X4), and `render` / `reframe` default to **4K UHD (`3840×2160`)** unless overridden with `--aspect` (e.g. `--aspect 3:4` → `2880×3840`, `9:16` → `2160×3840`, projecting full vertical FOV directly from the 360° sphere, never cropping 16:9) or `--w`/`--h`.
   - When `util.has_opencl()` succeeds, `shots._reframe_flowstate_opencl()` runs a GPU `OpenCL → VAAPI` 16-tap Catmull-Rom bicubic `SO(3)` shader (`program_opencl`, embedding per-frame 3×3 rotation matrices + `tan(hfov/2)`), delivering full 4K FlowState stabilization at **`~14 fps`** (`~28×` faster than CPU `v360` with `sendcmd` LUT rebuilds) and enabling dynamic per-frame FOV zoom at zero extra cost. Use `format=nv12,hwupload=derive_device=opencl` (not `-hwaccel_output_format vaapi` + `hwmap=derive_device=opencl`) to avoid Intel iHD's `vaExportSurfaceHandle` `-5` limit on clips longer than ~500 frames.
7. **3D `SO(3)` FlowState Gyro Stabilization & Horizon Lock (`gyro.py` + `shots.py`)**:
   - **Never use 2D `vidstab` on rectilinear reframes when `.insv` IMU data is available**: on a wide `90°–96°` rectilinear lens, perspective stretch scales as `1 / cos²(θ)` (`~2.2×` larger motion at the frame edges than the center), so 2D affine stabilization leaves edge shear/wobble or black border wedges.
   - Instead, `gyro.py` parses the X4 `.insv` trailer `Record 0x0000` directory → `Record 0x0003` (1000 Hz 6-axis IMU, `<Q6H` minus `32768`), `Record 0x0004` (per-frame hardware timestamps, `<Qd`), and `Record 0x0101` (`field 24` = exact `first_frame_timestamp` aligning video frame 0 into `Record 0x0004` to `0 µs`, plus `field 65.2` = `gyro_range / 32768` = `0.061035 deg/s/LSB`), integrates `R_all[f]` on `SO(3)` with `r_roll` sign `r_sgn = -1.0` matching `ffmpeg v360` (`rorder=ypr`, `reset_rot=1`), and computes a single gravity-leveled world basis `R_level2t0` from outlier-filtered accelerometer vectors `norm((+az, -ax, +ay))` rotated into the `t=0` frame.
   - **Never feed per-frame raw accelerometer angles into `v360`** (footstep linear acceleration corrupts it); use integrated gyro exclusively for frame-to-frame motion and whole-clip gravity averaging solely to level the world frame.
   - **Never use blind pre-input `-ss` with gyro-indexed frames**: `-ss` before `-i` snaps to keyframes and desyncs the gyro array. Always query exact `(pts, kf_pts)` via `ffprobe` `packet=pts_time,flags` (`video_frame_index`, exact and 170× faster than `frame=pts_time`), seek to the exact preceding keyframe (`kf_t - 0.5 ms`), apply `trim=start_frame={f_start - f_kf}:end_frame={f_end - f_kf},setpts=PTS-STARTPTS` + `-frames:v {n_out}`, and trim audio from a separate `-vn` input for guaranteed `0.000s` A/V sync.
   - Plans can set `"insv": "/path/to/VID.insv"` and `"coord_frame": "world"` (gravity-leveled world coordinates) or `"camera"` (automatically converted to continuous world coordinates at keyframes).
8. **Per-Scene / Per-Segment Dive-Case Air↔Underwater Refraction (`calib.py` + `stitch.py` + `shots.py`)**:
   - Inside an Insta360 X4 Invisible Dive Case, seawater (`n = 1.333`) index-matches the outer acrylic dome surface so underwater rays match factory calibration (`DEFAULT_DIVE_WATER_FOV = 190.0°`, `rad_scale = 1.0`, preserving subjects right up to the `90°` hemisphere edge). In air (`n = 1.0`), the dome diverges rays inward (`DEFAULT_DIVE_AIR_FOV = 209.0°`, `rad_scale ≈ 0.909`) and pixels outside `r ≈ 1269 px` hit the opaque dome flange/chromatic ring.
   - Refraction is declared **explicitly per scene/segment** (no automatic sea detection): set `"dive_case": true` and `"water": [[start, end], ...]` (or per-shot `"medium": "water"`) in the edit plan JSON (plus optional `"air_fov": 209.0`, `"water_fov": 190.0`), or pass `--dive-case on --water START-END` to `look360 stitch`. Boundaries cross-fade smoothly over `0.4 s` right inside the OpenCL `stitch_flow` GPU shader (`RAD_SCALES[k]` + `rim_max = 1396 * rad_scale`) while solving seam parallax and YUV color matching at each medium's true seam radius. Render end-to-end with `look360 render plan.json --stitch-master`.

---

## 4. Codebase Map

- [src/look360/cli.py](src/look360/cli.py) — CLI subcommands (`probe`, `stitch`, `sheet`, `view`, `still`, `plan`, `render`, `reframe`, `projections`, `viewer`).
- [src/look360/media.py](src/look360/media.py) — `inspect()`, layout detection (`dual2`, `dfisheye`, `equirect`, `image`, `flat`), `paired_proxy()`, and `resolve_card_path()` (`MISC/` → `DCIM/Camera*/`).
- [src/look360/calib.py](src/look360/calib.py) — Insta360 `.insv` `Record 0x0101` (`132096`) factory dual-lens polynomial calibration parser + spatio-temporally smooth 1D epipolar parallax flow & per-frame seam YUV color solver.
- [src/look360/stitch.py](src/look360/stitch.py) — GPU OpenCL factory-calibrated optical-flow stitcher (`_stitch_opencl_flow()`), CPU `dual_lens_graph()` fallback, `_feather_mask()`, `_calibrate_color_cached()`, `PROJECTIONS`, `stitch_one()`, and VAAPI/x265/x264 encoder selection.
- [src/look360/gyro.py](src/look360/gyro.py) — `.insv` v3 trailer IMU parser (`0x0003`/`0x0004`), 3D `SO(3)` FlowState rotation integrator, gravity horizon leveling (`cam_to_world`, `world_to_v360`), `.insv` discovery, and exact `packet=pts_time` reader.
- [src/look360/render.py](src/look360/render.py) — `sheet_png()`, `still_png()`, `view_png()` (pre-projection `fps` subsampling and paired `.lrv` acceleration).
- [src/look360/plan.py](src/look360/plan.py) — `make_plan()` and `_score_all_yaws()` (single-pass multi-yaw GPU-decoded motion scoring).
- [src/look360/shots.py](src/look360/shots.py) — `Shot`, `parse_shot()`, `reframe()` (single-pass 3D FlowState `SO(3)` via exact `trim` + `sendcmd` with `reset_rot=1` + `h264_vaapi`, with bounded-shift 2D fallback), `verify_stability()` (jerk, optical flow `dx/dy/dr`, `edge_div`, `black_borders`), `render_plan()`.
- [src/look360/viewer.py](src/look360/viewer.py) — Zero-dependency interactive WebGL 360° HTML player.
- [src/look360/util.py](src/look360/util.py) — `run()`, `ffprobe()`, `has_vaapi()`, `hwaccel_input_args()`, angle/time helpers.
