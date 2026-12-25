# X4 and X4 Air stitching in MediaSDK 3.2.0

DIS is the default for every plan that does not set `"parallax"`, where the clip is a dual-stream V6 recording of an X4 or X4 Air in air and its lens guard is known. Elsewhere such a plan gets the fine seam. `"parallax": "dis"` or `look360 render plan.json --dis` asks for it by name and fails where it cannot be used. `"parallax": true` or `--parallax` selects the fine seam, `false` or `--no-parallax` the basic seam. In the editor the switch is **Corrections → DIS stitching**.

The editor's preview follows the switch. Paused frames are stitched with DIS from the state a render has reached at that frame (`disflow.Track`). Until the background pass over the shot has got there, a frame far into it is solved from the 30 frames before it and replaced later. Playback uses a sphere stitched with DIS once per clip and guard (`shots.sphere_dis`, `processed/proxies/dis/`), whose filters start at the beginning of the clip and not of the shot. `look360 stitch CLIP.insv --dis` makes such a sphere by hand. Photos keep their existing stitch.

**What is reproduced.** Starting from the same finest-scale patch estimates, input luma and calibrated maps, the new code reproduced the SDK's temporal filtering, dense flow, two-way warp and final blend weights to floating-point tolerance on the measured frames. On the test captures, the largest coordinate error through those three stages was under 0.0023 sensor pixels at a lens width of 3840. That number describes a controlled replay. A render starts earlier and differs measurably because it estimates its own flow and projects its own calibrated rays.

## What was measured

The reference was the supplied Linux x86-64 `libMediaSDK.so` from MediaSDK 3.2.0, SHA-256 `5a76cf19e955313044af41e9b37389f7f22b469aebcc2829e6ce9a165fd6d959`. IDA Pro 9.5 and Hex-Rays identified the arithmetic and branch conditions. Debugger breakpoints on the running SDK established the actual calls, dimensions, flags and intermediate values. All hexadecimal addresses below are relative to the library image. The branch has no dependency on the SDK, its models or IDA.

I used the Air trim ending in `00_031-trim.insv` and the Madeira X4 clip ending in `00_080.insv`. The reference program exported 1024 × 512 PNG frames with `-stitch_type optflow -camera_accessory_type -1 -disable_flowstate -enable_soft_decode -enable_soft_encode -disable_cuda`. These tests isolate the camera-space stitch. The downhill movie separately enables stabilization. Other SDK modes, GPU kernels, dive cases, photos and AI stitching are outside this trace.

The log selected NV12_CPU, DISFLOW, resolution level 0, accuracy level 1, 200 × 100 maps, dynamic alpha and fisheye masks on, color adjustment off and flow expansion off. The executing solver was Insta360's `bcv::flow::FDSFlow`. An exported function name alone was insufficient evidence of use. The generic `flowPostProcess`, `getFilteredFlow`, a separate block-consistency pass and `extendFlow` were absent from these calls.

| Reference entry | Operation | Implementation |
|---|---|---|
| `0x5a0a4c0`, `0x5a2c6b0`, `0x61b99b0`, `0x69f5c50` | Set up, prepare the two overlap images and solve both directions | `disflow.Stitcher`, `Direction` |
| `0x69e2480`, `0x69e2e40`, `0x69ef230` | Temporal median and dense patch voting | `PatchMedian.apply`, `densify`, `_dis_native.c` |
| `0x61b1390`, `0x69ea020`, `0x61b9370` | Motion, history and shared row flags | `motion_mask`, `update_dense` |
| `0x5a0cde0`, `0x5a0b840`, `0x59f5b30`, `0x5a0c290` | Close the belt and construct warp coordinates and weights | `close_ring`, `belt`, `sphere` |
| `0x5a0d300`, `0x5a0d820`, `0x5a03f80`, `0x5a03590`, `0x59f38b0`, `0x59f3560` | Update left and right lens maps | `warp`, `sample` |
| `0x5a1ee40`, `0x5aeca10`, `0x5b0cf30`, `0x5b05e00`, `0x5b1de70`, `0x5aea7a0` | Template, masks, normalization and bottom cleanup | `template_alpha`, `lens_mask`, `refine_alpha`, `straighten_bottom` |
| `0x62b98f0` | V6 omnidirectional projection with extended distortion | `calib.LensCalib.v6`, `disflow._project`, `stitch._DIS_V6` |

## Inputs to step 3

“Left” means the rear lens, INSV video stream 1, LRV left half. “Right” means the front lens, stream 0, LRV right half. Each lens supplies a 60 × 1080 luma strip around the join. The long dimension spans −200° to +200°, including 40° of duplicated directions. In the SDK, `adjustIntensityOfInputImage` at `0x5a12f90` adjusts belt intensities using row regions before the solve. This is separate from final picture color matching. Each input is blurred with a 5 × 5 Gaussian, σ = 0.8.

| Recorded solver setting | Value |
|---|---|
| Algorithm ID, initial calls | 4, three solves on the first pair, then one per direction and frame |
| Pyramid, patch, stride | Levels 2 through 1, 8 × 8, stride 3, finest image 30 × 540, 8 × 178 patches |
| Inverse search | 12 gradient iterations, mean normalization and spatial propagation enabled |
| Variational refinement | 0 iterations. Stored coefficients 20, 10 and 5 are inactive |
| Disparity arguments | For `d = 400/1080`, pairs `(60, 0.7407/d)` and `(1.4814/d, 0.7407/d)`, approximately (60, 1.99989) and (3.99978, 1.99989). Direction changes their signs |
| Other flags | Temporal median level 1, static mask off, valid-region masks provided. X4 type 107 sets a local inverse-search interval of 5 in two full-width bands starting at 0.236H and 0.685H, each 0.083H tall. The bare Air trace had no such interval call |

**Boundary of the port.** The implementation uses OpenCV DIS with the recorded patch size, stride, finest level, iteration count and refinement flags. It samples the dense result at patch centers `(6i+7.5, 6j+7.5)` and halves the vectors. OpenCV does not expose FDSFlow's private patch proposals, exact scheduling, valid-region search or initialization logic. To approximate candidate rejection it keeps the prior seed, or zero at startup, if the horizontal bin coordinate is outside [0,159) or the absolute vertical shift reaches 0.4999725 half-resolution pixels. That vertical gate is an implementation choice based on captured proposals. Simply clipping estimates to the bounds increased erroneous movement at the lens edges.

A time-matched LRV accelerates estimation. The branch checks file pairing, lens layout and **all** presentation timestamps, including for the supplied `-trim` naming pattern. A missing, mismatched, incomplete or undecodable LRV falls back to two 1080-square reductions from the originals. Final colors always come from the original streams. The LRV lies `0.5 − 0.5·size/full` pixels right of and below the full picture, because the camera aligns the first pixels when it shrinks it. The belts are sampled with that offset (`corner_shift`). Without it the two lenses disagree by about half a belt pixel. Proxy compression, the upstream intensity correction, private search and exact edge sampling remain sources of difference.

## Step 3 · Filter and densify

1. Maintain a separate three-entry histogram history for each horizontal patch displacement and direction. In half-scale coordinates use `o = 0.99994504`, `s = −10` for left-to-right and negate both for right-to-left. Compute `b = trunc((x−o)×s)`. Valid indices are 0 through 158. Ignore an out-of-range sample for history and retain its value. Evict the oldest valid entry when full. Select the lower median **bin** when only two entries exist, then reconstruct `x = o + b/s`. Vertical offsets bypass this median. At the observed calls all 178 row-enable bits were set. The SDK ORs the directional row flags for subsequent search. The port processes every row.
2. At each half-scale pixel, collect the covering 8 × 8 patches in row-major order, holding the last valid patch at an uncovered far edge. For proposal `v`, bilinearly sample the target at `p+v` with coordinates clamped to [0,width−1.001] and [0,height−1.001]. Give it weight `1/max(1, |target(p+v)−source(p)|)`. Divide the weighted vector sum by the weight sum. The optional C loop accumulates in float32 in the measured order.
3. On the full belt, flag a pixel when **either** blurred lens differs from its preceding frame by at least 10 luma levels. Count flags in the rectangle bounded by x ± 6 and y ± 10, clipped at image edges. The lower bounds are excluded and upper bounds included. Mark 255 when the count reaches `floor(0.2×area)`, otherwise retain 0 or 1. Resize to 30 × 540 with bilinear interpolation. The distinction between 1 and 255 matters during this resize.
4. At nonzero motion use the new dense vector. At zero motion use `0.02×new + 0.98×previous`, with the preceding closed field resized to half scale and multiplied by 0.5. Upsample to 60 × 1080 and multiply both components by 2. History is causal and restarts for each independently rendered shot or cut segment.

A still region can retain a bad match for many frames. This filter detects temporal change. It does not establish object distance or enforce a rigid background. A depth gate or an extra forward/backward rejection pass would be a separate experiment.

## Step 4 · Move the sampling coordinates

Let `Δ = 400/1079` degrees and `K = 1/radians(Δ)`. Put the renderer ray into SDK coordinates with `(x,y,z) = (−dx,dy,−dz)`. The control grid uses 200 periodic longitudes and 100 latitudes including both poles. The tangent belt coordinate and geometric left weight are

```text
a   = asin(z) in degrees
phi = atan2(x,y) in degrees, wrapped to [−180,180)
q   = (29.5 − K tan(radians(a)), (phi+200)/Δ)
gL  = clamp(0.5 + a/16, 0, 1)
gR  = 1 − gL
```

Close the duplicated ends before warping. For integer rows `floor(19/Δ) ≤ i < floor(21/Δ)`, put `t=iΔ−200`, `j=floor((t+560)/Δ)`, `w=clamp(|t+181|/2,0,1)`. Write `w F[i]+(1−w) F[j]` into both rows. This is the active wrap correction. The optional extended-flow region was disabled.

For a lens with `0 < g < 1`, use the **incoming** flow. The rear map samples right-to-left flow, and the front map samples left-to-right flow. Compute `q′=q+(1−g)F_in(q)` and bilinearly sample **that lens's belt-to-sensor map** at `q′`. Use edge-clamped floating-point interpolation. Reject invalid horizontal support below 1e−8 or a resulting UV component at or below 1e−8 and keep the original projection. Outside ±8° the original coordinates remain fixed.

The projection uses the V6 file coefficients. In lens-local axes let `x=rx/(rz+ξ)`, `y=ry/(rz+ξ)`, `q=x²+y²`, `G=1+Σ kᵢqⁱ` for i from 1 to 5. Set `P=p1+p3q` and `Q=p2+p4q`. The distorted components are

```text
u = xG + P(q+2x²) + 2Qxy + s1 q + s3 q²
v = yG + Q(q+2y²) + 2Pxy + s2 q + s4 q²
```

Scale by the lens focal lengths and add the principal point. The port uses a half-pixel center adjustment and the active crop. The older projection omitted the additional terms and used the opposite tangential convention. On the Air's first frame, the maximum discrepancy in the active base-map UV components fell from 13.30 to 0.35 sensor pixels.

## Step 5 · Blend the two samples

The **6° intensity transition** is distinct from the 16° warp. From the first lens's yaw, pitch and roll set `a=yaw`, `b=pitch`, `t=roll−90°`, `x=−sin(b)cos(a)`, `y=−sin(a)`. The plane normal is `(x cos(t)+y sin(t), y cos(t)−x sin(t), cos(b)cos(a))`. For SDK ray `r`, compute `T=clamp(0.5+degrees(asin(r·n))/6,0,1)`. Copy the adjacent rows into the two poles.

Each lens has an 800 × 800 mask. In the rotated square the center is `(int(cy), int(size−cx))×800/size`. Let `P(a)=c1 a+c2 a²+c3 a³+c4 a⁴` using degrees. Scale it so that `P(half FOV)` equals the measured mask radius, derived from the mean focal length and V6 model at that angle. Draw the disk at the cutoff, trim it by the contour below, rotate clockwise, clear the rim and compute `min(distanceTransform(L2,5)/4.1,1)`.

| Camera and profile | Lens type | Half FOV | Cutoff | c1 | c2 | c3 | c4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| X4 bare | 71 | 100 | 98 | .02249 | −5.79e−5 | 1.932e−6 | −1.295e−8 |
| X4 standard | 107 | 95 | 96 | .02264 | −4.94e−5 | 1.811e−6 | −1.228e−8 |
| X4 premium | 106 | 95 | 96 | .02279 | −4.871e−5 | 1.795e−6 | −1.235e−8 |
| X4 mixed | 108 | 95 | 93 | .02270 | −4.905e−5 | 1.803e−6 | −1.232e−8 |
| X4 Air bare | 131 | 100 | 98 | .023200178479423714 | −2.6527512394617657e−5 | 1.2910990660481257e−6 | −1.0421589669384779e−8 |
| X4 Air guarded | 140 | 97.5 | 96 | .02347874251877121 | −2.7674053581301105e−5 | 1.3785975546613045e−6 | −1.1205771662550173e−8 |

For the lower edge, interpolate these (bearing, off-axis limit) points in degrees on the rotated mask. The port tests columns 401–799 within ±0.9396926 of the scaled radius vertically and returns to the circular cutoff beyond the last knot.

- Rear — (0,91.3), (13,91.3), (18,93.25), (24,94.5), (28,95.5), (37,96.5), (45,96.5), (53.5,96.5), (57,97.5), (61,98.5), (70,99.5).
- Front — (0,91.5), (10,91.5), (15,92), (18,93.5), (23,95.25), (30,97), (31,97.5).

In mask refinement mode 2, form the OR of each 2 × 2 footprint's lens flags. In these maps the flags were exactly `(T>0) + 2×(T<1)`, so every fractional cell already has both flags. For fractional cells sample visibility at the **warped** UVs multiplied by 800. Set `L=T mL`, `R=(1−T)mR`, and `alpha=L/(L+R)`. Preserve the template when both vanish. Keep fully selected pixels at the original endpoint. In rows strictly below 80% of the map height the cleanup fills intervening zero islands, keeps the outer one-valued spans contiguous and straightens fractional runs between opposite endpoints. This was verified on the observed bottom shapes. Blend as `(1−alpha)×front+alpha×rear`.

## Renderer changes and remaining differences

The new path replaces the one-dimensional seam solution, far-field alignment, texture equalization and multiband blend for the selected shot. `seam_steady` and `seam_blend` therefore have no effect in DIS mode. Requested color matching still uses the existing color estimator. A Legacy guard selection resolves as Auto. Use a manual guard setting when the recording metadata is wrong.

The CPU prepares corrections at 200 × 100. OpenCL projects the full-resolution camera ray, including rolling shutter if requested, adds interpolated UV offsets and samples only contributing lenses. This keeps full-resolution texture away from the join. The direct renderer uses its existing cubic luma and linear chroma sampling. The vendor's entire final image resampling and color pipeline have not been replicated. At small output sizes fine detail is visibly sharper and can alias. Close objects, occlusion, dark patches and line motion still need visual checks.

The five maps are rear alpha, rear Δu, rear Δv, front Δu and front Δv. Alpha uses 65535 units, offsets use `32768 + 262144×ΔUV`. An extra longitude repeats column 0. The raw 402 × 1000 NV12 data input carries the high and low bytes in separate luma columns and together in the chroma plane. Interpolate before reconstructing the 16-bit values. Each frame occupies 603,000 logical bytes, with a 201,000-byte sparse gap. Temporary disk use grows with shot length, roughly 12 MB/s at 30 fps on a sparse filesystem. The time base is reset on all three inputs before retiming. Audio uses its own input after the map stream.

## Verification on the two recordings

### Controlled replay of steps 3–5

For frames 42 and 43 of each recording I captured both directions, including the initial repeated solves. I supplied the SDK's patch proposals, half-scale luma, motion-detector inputs, base lens maps and belt-to-sensor maps. The replay regenerated the patch medians, dense fields, motion masks, history, wrap, grid geometry, warps, alpha templates and masks. This isolates errors introduced by steps 3–5 before OpenCL packing, interpolation and image reconstruction.

| Maximum absolute error over the captures | X4 Air bare | X4 standard |
|---|---:|---:|
| Horizontal patch median, motion mask, native patch voting | 0 | 0 |
| Final flow in belt pixels | 1.91e−6 | 2.86e−6 |
| Warp alone with SDK flow and grid, normalized UV | 1.79e−7 | 1.79e−7 |
| Warp after all preceding replay steps, normalized UV | 5.96e−7 | 5.96e−7 |
| Alpha refinement alone with SDK maps and template | 5.96e−8 | 5.96e−8 |
| Final alpha after all replay steps, range 0 to 1 | 5.66e−6 | 1.45e−5 |

I separately compared all twelve 800 × 800 visibility masks for the six camera and guard combinations in the table. All entries matched the SDK exactly. The SDK's footprint wraps to column 0 after the last column and clamps at the last row. For rows with index less than floor(0.9H) the SDK also reports a hole when a fully selected lens has zero mask coverage. The port preserves the observed alpha fallback and omits this diagnostic flag. The independent renderer derives the footprint flags directly from the template.

### Independent camera-space renders

I compared frames 30 through 89 at 1024 × 512 and 30000/1001 fps. The new renderer generated its own inputs from the files. The comparison uses decoded RGB samples before any comparison-video encoding, with no shift, registration, blur or color fitting. “Overlap” includes both joins and the poles within 8° of the ideal seam plane. At pixel centers x,y from the top left this is `abs(cos(πx/512) sin(πy/512)) < sin(8°)`. Each cell is the average across 60 frames. The p95 column averages each frame's 95th percentile of absolute channel errors in the overlap.

| Recording and estimator input | RGB MAE / 255 | Overlap MAE | Elsewhere MAE | Overlap p95 | Mean PSNR |
|---|---:|---:|---:|---:|---:|
| X4 Air, matched LRV | 2.53 | 3.26 | 2.29 | 10.15 | 34.47 dB |
| X4 Air, reduced originals | 2.54 | 3.30 | 2.29 | 10.60 | 34.46 dB |
| X4, matched LRV | 6.12 | 7.78 | 5.58 | 29.98 | 26.87 dB |
| X4, reduced originals | 6.00 | 7.27 | 5.58 | 27.67 | 27.10 dB |

The short independent pair starting at 42 gave overlap errors of 3.26 for Air and 5.99 for X4. It has different initial temporal state from a run starting at 30. In the 60-frame LRV comparisons the worst mean overlap errors were 4.24 on Air frame 30 and 11.46 on X4 frame 80. X4 increased from 6.96 in the first half to 8.60 in the second. The images differ outside the overlap too, especially in fine details on the water. These measurements describe agreement with the SDK and cannot by themselves distinguish genuine parallax error, resampling, color differences or a seam visible during playback.

Keeping the prior estimate on rejected patches reduced the first-pair mean absolute displacement error on captured SDK belts from 0.90 to 0.42 belt pixels on the Air and from 1.73 to 1.05 on the X4 compared with clipping. These figures and the tables above predate the LRV offset correction. With it, the mismatch left in a distant village on the Air clip is within 5% of the SDK's own (4.8 and 3.9 against 4.7 and 3.7 grey levels), so the intensity correction and the private FDS search matter little there. Increasing the history weight would also hold incorrect estimates for longer.

### Speed and regressions

The development machine has an i7-1165G7 and Iris Xe. Two runs on the same 80 predecoded 832-square Air proxy pairs with one OpenCV thread gave the following per-frame medians, including map packing. Running opposite directions in parallel uses one worker alongside the calling thread.

| Mode | Run 1 | Run 2 |
|---|---:|---:|
| NumPy, sequential | 27.32 ms | 24.39 ms |
| C, sequential | 16.32 ms | 17.10 ms |
| C, parallel | 14.63 ms | 13.29 ms |

With eight OpenCV threads the parallel medians were 13.69 and 14.54 ms. The full Air map pass, including LRV decoding and disk output, took 17.0 s for 784 frames, about 46.1 fps. The successful 1920 × 1080 OpenCL and H.264 pass took 95.9 s, or 8.2 fps. Total time including a failed VAAPI zero-copy attempt and retry was about 143 s. Both attempts shared the same maps. These are hardware-specific timings.

The 26.16 s downhill export used a fixed view aimed along the slope, yaw 50°, pitch −15° and horizontal FOV 88°. It also used a clip-specific orientation and slow drift fit, a 15.883 ms readout and a 1 ms offset. The fit is confined to the reproduction script. The separate TEO1 trim fix changes the Air gyro start from 1,632,183,527 to 1,854,406,950 microseconds. The old path started at the original video anchor and missed the 6,660-frame trim offset. All 784 video presentation times matched the source and the original AAC was copied intact.

The project's stability check measured mean absolute apparent rotation of 0.033° per analyzed step versus 0.048° in the previous downhill render. Mean change in the frame-difference signal stayed at 0.67, and its peak went from 3.71 to 3.79. The black-edge check flagged zero frames. Scene movement contributes to these statistics. They do not rule out local morphing, faint darkening, or every stabilization defect.

The 25 unit tests passed with the native module. With NumPy alone, 24 passed and the native comparison was skipped. I checked the editor selector in headless Chrome and rendered 8-bit and 10-bit video. Decoded video and available audio hashes matched the pre-change X4 baseline for plain, changing projection, defog with rolling shutter and HDR, denoise, speed and a sphere still. The trim-clock fix affects recordings with the relevant TEO1 offset even when DIS is disabled.

To build and check in a checkout with the project environment installed, run

```bash
.venv/bin/python setup.py build_ext --inplace
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
.venv/bin/look360 render plan.json --dis
```

The extension is optional. The renderer still requires the project's OpenCL-capable ffmpeg setup. No SDK binaries, debugger dumps, or recording-specific alignment matrices are required by the new stitcher.
