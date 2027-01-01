# Horizontal box thresholds · measurements for #1321

[Run the comparison](README.md) · [All 394 entries](cells.csv) · [7,960 raw blocks](blocks.csv) · [Input construction and checks](cases.py)

The first three timing tables compare `14a29e9dc1f02923bbb7620baffaff18165d89db` with `56321f3e1af98f9c4f09017e6562cfd0459c081e`. The other three compare its parent `53ef701d5e50504fd3936fc79502da3a42c14c7d` with the same candidate. Entries include 390 initial comparisons and four repeats. All six timing tables come from the original installed-wheel run. The [separate run of the portable command](README.md#portable-command-check) has its own raw data. The [driver](benchmark.py) recomputes each entry from the block timings before starting a fresh run.

Empty and single-box inputs isolate fixed costs. The 1,024-row cases check scaling. The grids cover both sides of the eight-row shortcut and the transition in how batches near a threshold are refined. Clipped and signed inputs probe what happens when an edge touches or crosses the frame. Image-only calls control for pipeline overhead.

## Measurement method and inputs for all tables

The original comparisons used installed wheels for `14a29e9d` (branch base), `53ef701d` (parent of the last commit) and `56321f3e` (PR). A worker outside the source checkout verified import paths. The merge preview was used only for correctness checks. The worker ran on Linux x86-64 on a Ryzen 7 5800X, pinned to CPU 3 after checking that its sibling was idle. Both sides used Python 3.11.15, NumPy 2.4.6, OpenCV headless 5.1.0.95, PyTorch 2.16.0+cpu, Albucore 0.3.17, NumKong 7.8.7 and StringZilla 5.3.2. Set `cv2.setNumThreads(0)` and use one thread for BLAS, OpenMP, NumExpr and both PyTorch thread pools.

1. Build inputs and pipelines before timing. Use `Compose([NoOp(p=1)], seed=137, telemetry=False)`, a zeroed uint8 RGB image, float64 boxes and label field `ids` starting at 1. Omit `bbox_params` for the image control. Direct calls use `filter_bboxes` with `bbox_type="hbb"`, the output shape and normalized corners with an ID column. Use float32 except for native normalized inputs, which use float64. For Pascal VOC, cast pixel corners to `float32`, divide by the image dimensions in `float64`, then store the normalized corners as `float32`. With the fractional origin below, this gives a width of 63.999992 pixels for the middle box. Dividing before the first cast gives 64.
2. Unless specified, use a 640×640 image, Pascal VOC boxes, `clip_bboxes_on_input=False` and `clip_after_transform=True`. The width and height minima are 64 px and the area minimum is 4096 px². **Joint** enables all three. Set each inactive minimum to zero. **Off** matches `BboxParams` defaults. Direct `filter_bboxes` defaults to side minima of 1, so set these explicitly.
3. Verify survivors, labels and input integrity outside timing. Warm each side with 20 calls. In one process time 10 pairs of 100-call blocks with `time.perf_counter_ns`, starting with the reference and alternating AB/BA. Discard outputs. Repeat matched cases above 5% with 20 fresh pairs. Report the repeat separately.

Each timing cell shows **reference → PR** median µs per call, **speedup** (reference median divided by PR median) and **time change** (median of paired PR/reference ratios minus one). A negative percentage means less time. Taking the median after division can give a different result from dividing the two medians. The 5% check uses the paired ratios.

For the inputs below, `u = 2⁻²⁷`, `v = 2⁻²⁹`, `c = 0.25` and `d = c − 2⁻¹²`.

| Input | Construction |
|---|---|
| Image, empty, single, dense | Image alone, zero boxes, the first box from #1321, or 256 repetitions of boxes 1, 3, 4 and `[384,384,447.999,447.999]` |
| Pixel boundary, signed boundary | Boxes 1, 3 and 4 plus `[384,384,z,z]` where `z = 448 − 2⁻¹⁵`. The signed case uses `[−z,−z,−384,−384]` for the last row with clipping off |
| Rounded pass, native pass | Pascal VOC `[2,2,66,66]` or normalized float64 `[0.6,0.6,0.7,0.7]` |
| COCO size | 64×64. Set `w = 1 + 6u`, `h = 1 − 5u`, `k = 1 − 2⁻¹²`. Use `[0,0,w,h]`, `[4u,2u,w,h]`, `[4u,2u,k,k]`. Limits are w, h and 1 |
| Pixel center, normalized center | On 64×64, use `cxcywh` at (0.75, 0.75) with square sides `t = c + 9u` and d. Limits are t, t and t². For YOLO, add 32u to the X center, divide the four fields by 64 and use an 80×64 image (width × height). Scale the width and area limits by 80/64 |
| Clipped COCO, prior COCO | 64×64. Start both boxes at (−12v, −12v) with square sides c + 23v and d + 12v. Enable input clipping. Only the first case clips again after the transform. Side limits are c + 11v and area is its square |
| Crop COCO | Use an image of height 128 and width 64. Crop to `(0,1,64,65)` with input clipping only. All three boxes start at X = −8v and have height 1.5. Their Y origins are 0.25, 2.25 and 0.25. Widths are c + 23v, c + 23v and d + 8v. Direct inputs are the post-crop corners. Limits are c + 15v, 1.5 and their product |
| Issue | Four boxes in #1321 in their original order |
| Fractional origin | At X = Y = 64 + 5 × 2⁻¹⁷ vary the tested side through 63.999, 64 and 64.001. Hold the other side at 64 and vary width for area |
| Rounded deficit, native deficit | On 64×64 use `[δ,0,64,64]`, `[0,δ,64,64]` and `[0,0,64,64]` with δ = 2⁻²⁰. For native float64 use δ = 2⁻³⁶ and divide coordinates by 64 |
| Overhang | Disable clipping. Start at (−32,384) with sizes (64,64), (63,64), (64,63) and (65,65). Swap axes for the width case |
| Grid | On S×S, row i starts at `(1 + i % (S−12), 1 + (103i + floor(i/(S−12))) % (S−12))` for i starting at zero. Side 8 and area minimum 64. See variants below |
| Frame | On 64×64 repeat `[0,0,32,32]`. For overhangs use a 96×64 source and `Crop(32,0,96,64)` with alternating source boxes `[32,0,64,32]` and `[0,0,64,32]`. Direct inputs use post-crop corners before clipping. Minima off. Test defaults, `min_visibility=0.75` and `max_accept_ratio=2` separately |
| Native unclipped | On 512×512 start both axes at `1 + i % 400`. Cycle sides 8, 9 and 7. Divide corners by 512 in float64. Area minimum 64 and clipping off |

For the grids, **unique** uses the formula above, **far** uses side 9, **same** starts every row at (11,17), **mixed** cycles sides 8, 7.999 and 8.001, **fractional** adds 0.375 to both origins and **some N** uses side 9 after the first N rows. **Repeat** uses a 64×64 box at (384,384) with an area minimum of 4096.

## Branch base → PR · 111 comparisons with matching outputs

| Input | Limit | Compose | Direct filter |
|---|---|---:|---:|
| Image | — | 5.115 → 5.048 · 1.01× · −2.10% | — |
| Empty | Off | 45.583 → 45.390 · 1.00× · −0.44% | 1.245 → 1.236 · 1.01× · +0.68% |
| Empty | width | 45.449 → 45.336 · 1.00× · −0.62% | 1.263 → 1.225 · 1.03× · −2.75% |
| Empty | height | 45.662 → 45.510 · 1.00× · −1.08% | 1.265 → 1.251 · 1.01× · −2.56% |
| Empty | area | 45.871 → 45.741 · 1.00× · −0.51% | 1.249 → 1.220 · 1.02× · −1.94% |
| Empty | joint | 46.160 → 45.695 · 1.01× · −1.36% | 1.245 → 1.229 · 1.01× · −1.09% |
| Single | Off | 118.681 → 86.242 · 1.38× · −27.24% | 13.879 → 2.398 · 5.79× · −82.67% |
| Single | width | 119.918 → 86.571 · 1.39× · −27.56% | 13.921 → 2.545 · 5.47× · −81.65% |
| Single | height | 118.464 → 85.811 · 1.38× · −27.12% | 13.964 → 2.532 · 5.51× · −82.07% |
| Single | area | 119.202 → 86.618 · 1.38× · −27.87% | 13.962 → 2.606 · 5.36× · −81.29% |
| Single | joint | 117.451 → 85.080 · 1.38× · −27.64% | 14.022 → 2.591 · 5.41× · −81.46% |
| Dense | Off | 281.732 → 274.530 · 1.03× · −2.49% | 28.838 → 29.761 · 0.97× · +2.82% |
| Dense | width | 266.756 → 250.829 · 1.06× · −5.92% | 36.020 → 26.118 · 1.38× · −28.26% |
| Dense | height | 265.042 → 249.858 · 1.06× · −5.93% | 36.044 → 27.087 · 1.33× · −24.69% |
| Dense | area | 263.599 → 248.015 · 1.06× · −5.62% | 36.166 → 26.197 · 1.38× · −27.90% |
| Dense | joint | 265.205 → 252.714 · 1.05× · −4.51% | 36.251 → 30.839 · 1.18× · −15.56% |
| Pixel boundary | width | 130.491 → 105.303 · 1.24× · −19.70% | 16.230 → 10.512 · 1.54× · −35.36% |
| Pixel boundary | height | 130.267 → 105.901 · 1.23× · −18.54% | 16.164 → 10.594 · 1.53× · −34.58% |
| Pixel boundary | area | 129.525 → 106.907 · 1.21× · −17.16% | 16.273 → 11.412 · 1.43× · −30.60% |
| Pixel boundary | joint | 129.718 → 106.439 · 1.22× · −17.82% | 16.362 → 11.514 · 1.42× · −30.63% |
| Signed boundary | width | 100.594 → 101.397 · 0.99× · +0.47% | 11.214 → 10.504 · 1.07× · −7.27% |
| Signed boundary | height | 100.331 → 101.915 · 0.98× · +0.87% | 11.145 → 10.301 · 1.08× · −7.17% |
| Signed boundary | area | 99.796 → 101.717 · 0.98× · +1.84% | 11.109 → 11.226 · 0.99× · +0.05% |
| Signed boundary | joint | 99.189 → 101.569 · 0.98× · +2.36% | 11.147 → 11.182 · 1.00× · +0.85% |
| Rounded pass | width | 119.058 → 94.063 · 1.27× · −21.29% | 14.070 → 5.366 · 2.62× · −61.69% |
| Rounded pass | height | 119.349 → 95.056 · 1.26× · −20.86% | 14.041 → 5.299 · 2.65× · −62.25% |
| Rounded pass | area | 118.251 → 95.244 · 1.24× · −20.16% | 14.099 → 5.721 · 2.46× · −59.73% |
| Rounded pass | joint | 118.274 → 95.599 · 1.24× · −19.66% | 14.057 → 6.032 · 2.33× · −57.44% |
| Native pass | width | 102.352 → 82.161 · 1.25× · −19.83% | 13.765 → 6.108 · 2.25× · −55.88% |
| Native pass | height | 103.336 → 82.905 · 1.25× · −19.53% | 13.963 → 6.276 · 2.22× · −55.17% |
| Native pass | area | 103.909 → 83.862 · 1.24× · −19.95% | 13.612 → 6.868 · 1.98× · −49.11% |
| Native pass | joint | 103.047 → 84.630 · 1.22× · −17.48% | 13.597 → 7.118 · 1.91× · −47.11% |
| COCO size | width | 129.209 → 103.861 · 1.24× · −19.60% | 16.106 → 10.046 · 1.60× · −37.34% |
| COCO size | height | 129.631 → 104.322 · 1.24× · −19.44% | 16.174 → 10.115 · 1.60× · −36.83% |
| COCO size | area | 128.963 → 108.526 · 1.19× · −15.99% | 16.256 → 14.732 · 1.10× · −9.22% |
| COCO size | joint | 129.928 → 110.213 · 1.18× · −14.95% | 16.164 → 15.121 · 1.07× · −5.61% |
| Pixel center | width | 134.631 → 107.130 · 1.26× · −20.49% | 15.992 → 8.228 · 1.94× · −48.08% |
| Pixel center | height | 134.428 → 107.500 · 1.25× · −19.64% | 16.000 → 8.264 · 1.94× · −48.03% |
| Pixel center | area | 133.775 → 107.672 · 1.24× · −19.51% | 16.001 → 9.314 · 1.72× · −41.00% |
| Pixel center | joint | 133.274 → 108.744 · 1.23× · −18.71% | 16.063 → 9.167 · 1.75× · −42.88% |
| Normalized center | width | 123.389 → 99.453 · 1.24× · −18.99% | 16.065 → 8.948 · 1.80× · −44.71% |
| Normalized center | height | 123.201 → 98.056 · 1.26× · −20.48% | 15.965 → 8.295 · 1.92× · −48.41% |
| Normalized center | area | 123.175 → 100.207 · 1.23× · −18.16% | 15.961 → 10.541 · 1.51× · −33.70% |
| Normalized center | joint | 123.037 → 100.710 · 1.22× · −18.16% | 16.193 → 11.003 · 1.47× · −31.38% |
| Clipped COCO | width | 132.287 → 101.861 · 1.30× · −22.76% | 16.075 → 5.887 · 2.73× · −63.09% |
| Clipped COCO | height | 132.113 → 101.014 · 1.31× · −23.00% | 15.952 → 5.680 · 2.81× · −64.47% |
| Clipped COCO | area | 132.041 → 103.088 · 1.28× · −22.09% | 15.985 → 6.341 · 2.52× · −60.73% |
| Clipped COCO | joint | 132.480 → 102.697 · 1.29× · −22.93% | 15.990 → 6.602 · 2.42× · −58.81% |
| Prior COCO | width | 104.349 → 98.612 · 1.06× · −5.72% | 11.054 → 6.275 · 1.76× · −44.64% |
| Prior COCO | height | 104.662 → 98.624 · 1.06× · −5.56% | 11.014 → 6.352 · 1.73× · −42.17% |
| Prior COCO | area | 103.801 → 98.776 · 1.05× · −4.76% | 11.065 → 6.590 · 1.68× · −40.57% |
| Prior COCO | joint | 103.778 → 98.826 · 1.05× · −4.84% | 11.055 → 6.648 · 1.66× · −40.16% |
| Crop COCO | width | 146.343 → 137.814 · 1.06× · −5.78% | 11.101 → 7.062 · 1.57× · −36.24% |
| Crop COCO | height | 145.785 → 128.455 · 1.13× · −11.95% | 11.090 → 3.804 · 2.92× · −65.70% |
| Crop COCO | area | 145.174 → 141.600 · 1.03× · −2.84% | 11.095 → 11.043 · 1.00× · −1.98% |
| Crop COCO | joint | 145.694 → 141.744 · 1.03× · −2.62% | 11.100 → 11.327 · 0.98× · +2.51% |

## Branch base → PR · 30 cases with different survivors

The timings below show µs per call only. For rounded deficit and area, the direct filter took 14.868 → 34.507 µs and retained IDs 1, 2, 3 → 3. Changes in output size make speedups hard to interpret. For the issue and fractional origin, the PR restores ID 2. The two deficit cases drop ID 1 for width, ID 2 for height and both for area. The unclipped overhang restores IDs 1 and 2 for either side and ID 1 for area.

| Input | Limit | Compose | Direct filter |
|---|---|---:|---:|
| Issue | width | 130.394 → 102.866 | 16.214 → 7.082 |
| Issue | height | 129.364 → 101.865 | 16.303 → 7.047 |
| Issue | area | 129.392 → 102.116 | 16.398 → 7.578 |
| Fractional origin | width | 127.294 → 107.024 | 16.191 → 12.276 |
| Fractional origin | height | 127.291 → 105.954 | 16.202 → 12.134 |
| Fractional origin | area | 127.957 → 107.596 | 16.230 → 12.924 |
| Rounded deficit | width | 125.020 → 121.410 | 14.972 → 26.816 |
| Rounded deficit | height | 124.724 → 122.711 | 14.866 → 26.676 |
| Rounded deficit | area | 124.653 → 128.759 | 14.868 → 34.507 |
| Native deficit | width | 110.104 → 87.963 | 14.421 → 7.146 |
| Native deficit | height | 111.110 → 88.246 | 14.478 → 7.223 |
| Native deficit | area | 110.160 → 86.579 | 14.600 → 7.249 |
| Overhang | width | 99.543 → 98.996 | 11.157 → 8.628 |
| Overhang | height | 98.665 → 98.707 | 11.325 → 8.029 |
| Overhang | area | 98.719 → 99.987 | 11.124 → 9.476 |

## Branch base → PR · 20 additional comparisons and one repeat

This separate control repeats the crop with area or all minima enabled and adds eight 512×512 grids on both routes. The repeat covers the flagged direct call.

| Input | Limit | Compose | Direct filter |
|---|---|---:|---:|
| Crop COCO | area | 149.491 → 144.177 · 1.04× · −3.77% | 11.255 → 11.383 · 0.99× · −0.01% |
| Crop COCO | joint | 147.186 → 141.778 · 1.04× · −3.91% | **11.169 → 11.700 · 0.95× · +5.50%** |
| Grid 512², 128 far | area | 148.461 → 145.937 · 1.02× · −1.90% | 16.796 → 13.118 · 1.28× · −22.76% |
| Grid 512², 128 same | area | 148.454 → 145.887 · 1.02× · −1.92% | 16.793 → 13.104 · 1.28× · −21.96% |
| Grid 512², 128 unique | area | 147.845 → 145.190 · 1.02× · −1.69% | 16.764 → 13.117 · 1.28× · −22.81% |
| Grid 512², 128 mixed | area | 151.809 → 153.272 · 0.99× · +1.07% | 19.532 → 19.460 · 1.00× · −2.21% |
| Grid 512², 8 unique | area | 128.541 → 98.524 · 1.30× · −23.07% | 14.977 → 5.453 · 2.75× · −63.55% |
| Grid 512², 9 unique | area | 127.928 → 127.133 · 1.01× · −0.56% | 15.097 → 12.241 · 1.23× · −19.43% |
| Grid 512², 128 some 1 | area | 149.235 → 146.821 · 1.02× · −1.71% | 16.778 → 13.303 · 1.26× · −19.33% |
| Grid 512², 128 some 8 | area | 149.031 → 146.159 · 1.02× · −1.03% | 16.849 → 13.144 · 1.28× · −23.17% |
| Crop COCO, repeat | joint | — | **11.145 → 11.684 · 0.95× · +5.57%** |

## Parent → PR · 141 comparisons and one repeat

These measurements isolate the last commit against its parent, `53ef701d`. All results match, including the 30 cases where the branch base differs. The repeat covers the direct YOLO height call.

| Input | Limit | Compose | Direct filter |
|---|---|---:|---:|
| Image | — | 5.206 → 5.110 · 1.02× · −3.90% | — |
| Empty | Off | 47.489 → 47.529 · 1.00× · −0.30% | 1.261 → 1.251 · 1.01× · −0.26% |
| Empty | width | 47.029 → 46.949 · 1.00× · −0.18% | 1.257 → 1.231 · 1.02× · −1.45% |
| Empty | height | 46.640 → 46.031 · 1.01× · −0.78% | 1.254 → 1.227 · 1.02× · −1.96% |
| Empty | area | 47.780 → 47.300 · 1.01× · −0.89% | 1.253 → 1.245 · 1.01× · −2.00% |
| Empty | joint | 46.672 → 46.524 · 1.00× · −0.79% | 1.259 → 1.243 · 1.01× · −0.94% |
| Single | Off | 87.121 → 87.496 · 1.00× · −0.07% | 2.374 → 2.383 · 1.00× · +2.15% |
| Single | width | 86.881 → 86.991 · 1.00× · −0.25% | 2.512 → 2.558 · 0.98× · +4.57% |
| Single | height | 87.277 → 87.524 · 1.00× · −0.39% | 2.498 → 2.519 · 0.99× · +1.22% |
| Single | area | 87.536 → 87.567 · 1.00× · −0.58% | 2.504 → 2.552 · 0.98× · +1.46% |
| Single | joint | 87.765 → 87.037 · 1.01× · −0.79% | 2.539 → 2.594 · 0.98× · +2.63% |
| Dense | Off | 287.666 → 287.278 · 1.00× · −0.21% | 30.197 → 30.362 · 0.99× · +0.43% |
| Dense | width | 250.243 → 249.772 · 1.00× · +0.01% | 26.757 → 26.867 · 1.00× · +0.88% |
| Dense | height | 250.035 → 252.056 · 0.99× · +0.60% | 27.828 → 28.235 · 0.99× · +0.93% |
| Dense | area | 249.646 → 250.149 · 1.00× · +0.15% | 27.040 → 27.307 · 0.99× · +0.73% |
| Dense | joint | 254.442 → 254.950 · 1.00× · +0.13% | 31.069 → 31.892 · 0.97× · +2.84% |
| Pixel boundary | width | 104.671 → 104.656 · 1.00× · −0.26% | 10.320 → 10.377 · 0.99× · +0.44% |
| Pixel boundary | height | 104.473 → 104.255 · 1.00× · +0.05% | 10.560 → 10.661 · 0.99× · −0.79% |
| Pixel boundary | area | 106.025 → 105.623 · 1.00× · +0.51% | 11.532 → 11.675 · 0.99× · +0.35% |
| Pixel boundary | joint | 106.188 → 106.551 · 1.00× · −0.18% | 11.662 → 11.632 · 1.00× · −0.09% |
| Signed boundary | width | 100.355 → 100.813 · 1.00× · +0.07% | 10.535 → 10.515 · 1.00× · −0.04% |
| Signed boundary | height | 100.612 → 100.752 · 1.00× · −0.27% | 10.580 → 10.848 · 0.98× · +1.58% |
| Signed boundary | area | 101.606 → 102.282 · 0.99× · +0.53% | 11.332 → 11.344 · 1.00× · −0.54% |
| Signed boundary | joint | 101.817 → 102.189 · 1.00× · +0.01% | 11.095 → 11.202 · 0.99× · +1.18% |
| Rounded pass | width | 95.686 → 95.422 · 1.00× · −0.11% | 5.414 → 5.269 · 1.03× · −0.09% |
| Rounded pass | height | 95.928 → 96.096 · 1.00× · −0.54% | 5.341 → 5.221 · 1.02× · −4.38% |
| Rounded pass | area | 95.395 → 95.406 · 1.00× · −1.12% | 5.683 → 5.523 · 1.03× · −2.97% |
| Rounded pass | joint | 95.989 → 96.070 · 1.00× · −0.63% | 6.044 → 6.027 · 1.00× · −2.86% |
| Native pass | width | 84.110 → 83.540 · 1.01× · −0.63% | 6.153 → 6.139 · 1.00× · +1.09% |
| Native pass | height | 84.112 → 83.573 · 1.01× · −0.70% | 6.213 → 6.000 · 1.04× · −4.36% |
| Native pass | area | 85.596 → 85.237 · 1.00× · −0.68% | 6.758 → 6.681 · 1.01× · −1.47% |
| Native pass | joint | 86.288 → 86.387 · 1.00× · −0.19% | 7.195 → 7.097 · 1.01× · −3.21% |
| COCO size | width | 103.695 → 103.818 · 1.00× · +0.02% | 9.851 → 10.173 · 0.97× · +1.81% |
| COCO size | height | 105.192 → 105.929 · 0.99× · −0.40% | 9.686 → 10.013 · 0.97× · +3.60% |
| COCO size | area | 110.831 → 109.936 · 1.01× · −0.71% | 14.722 → 14.977 · 0.98× · +1.00% |
| COCO size | joint | 109.795 → 109.940 · 1.00× · −0.13% | 15.261 → 15.637 · 0.98× · +2.10% |
| Pixel center | width | 107.440 → 109.098 · 0.98× · +1.71% | 8.298 → 8.157 · 1.02× · −1.77% |
| Pixel center | height | 106.763 → 108.515 · 0.98× · +1.21% | 8.353 → 8.383 · 1.00× · +2.02% |
| Pixel center | area | 107.724 → 110.304 · 0.98× · +1.98% | 8.955 → 8.858 · 1.01× · +0.54% |
| Pixel center | joint | 108.409 → 110.683 · 0.98× · +1.52% | 9.222 → 9.241 · 1.00× · −0.48% |
| Normalized center | width | 96.686 → 100.505 · 0.96× · +3.64% | 11.352 → 9.367 · 1.21× · −17.40% |
| Normalized center | height | 97.198 → 98.845 · 0.98× · +1.19% | **7.903 → 8.369 · 0.94× · +5.16%** |
| Normalized center | area | 99.727 → 101.275 · 0.98× · +1.78% | 10.387 → 10.457 · 0.99× · +0.20% |
| Normalized center | joint | 99.197 → 101.488 · 0.98× · +1.51% | 10.557 → 10.713 · 0.99× · +0.84% |
| Clipped COCO | width | 102.116 → 102.303 · 1.00× · −0.32% | 5.595 → 5.736 · 0.98× · +1.31% |
| Clipped COCO | height | 102.328 → 102.365 · 1.00× · −0.11% | 5.837 → 5.920 · 0.99× · +0.57% |
| Clipped COCO | area | 103.604 → 102.996 · 1.01× · −0.52% | 6.265 → 6.338 · 0.99× · +0.23% |
| Clipped COCO | joint | 103.251 → 104.013 · 0.99× · +0.17% | 6.483 → 6.592 · 0.98× · −1.61% |
| Prior COCO | width | 98.497 → 98.574 · 1.00× · +0.16% | 6.044 → 6.088 · 0.99× · +1.34% |
| Prior COCO | height | 98.302 → 98.732 · 1.00× · −0.11% | 6.168 → 6.270 · 0.98× · −0.50% |
| Prior COCO | area | 99.435 → 98.978 · 1.00× · −0.58% | 6.342 → 6.553 · 0.97× · +3.84% |
| Prior COCO | joint | 99.160 → 98.902 · 1.00× · −0.41% | 6.677 → 6.721 · 0.99× · +2.40% |
| Crop COCO | width | 138.938 → 138.927 · 1.00× · −0.09% | 7.098 → 7.315 · 0.97× · +3.82% |
| Crop COCO | height | 128.916 → 129.317 · 1.00× · −0.13% | 3.668 → 3.742 · 0.98× · +2.14% |
| Crop COCO | area | 141.328 → 142.199 · 0.99× · +0.00% | 10.639 → 11.000 · 0.97× · +3.39% |
| Crop COCO | joint | 141.570 → 142.205 · 1.00× · +0.24% | 11.229 → 11.474 · 0.98× · +1.50% |
| Issue | width | 101.553 → 101.806 · 1.00× · −0.13% | 6.942 → 7.005 · 0.99× · +1.24% |
| Issue | height | 101.806 → 102.258 · 1.00× · −0.37% | 6.828 → 6.935 · 0.98× · +0.00% |
| Issue | area | 102.728 → 102.940 · 1.00× · −0.39% | 7.508 → 7.394 · 1.02× · −2.48% |
| Fractional origin | width | 106.790 → 106.784 · 1.00× · −0.35% | 11.763 → 11.892 · 0.99× · −0.17% |
| Fractional origin | height | 106.393 → 107.693 · 0.99× · +0.25% | 11.845 → 11.955 · 0.99× · +1.35% |
| Fractional origin | area | 107.046 → 107.152 · 1.00× · −0.36% | 12.708 → 12.739 · 1.00× · +0.25% |
| Rounded deficit | width | 121.994 → 122.981 · 0.99× · +0.44% | 26.146 → 26.223 · 1.00× · +0.32% |
| Rounded deficit | height | 122.919 → 123.153 · 1.00× · −0.24% | 27.079 → 27.313 · 0.99× · +1.11% |
| Rounded deficit | area | 128.880 → 128.648 · 1.00× · −0.23% | 34.976 → 34.657 · 1.01× · −0.77% |
| Native deficit | width | 89.118 → 88.864 · 1.00× · −0.28% | 7.061 → 6.985 · 1.01× · −3.30% |
| Native deficit | height | 88.253 → 88.755 · 0.99× · +0.20% | 6.983 → 6.954 · 1.00× · −0.31% |
| Native deficit | area | 86.835 → 87.298 · 0.99× · −0.45% | 7.066 → 7.082 · 1.00× · −1.03% |
| Overhang | width | 98.003 → 98.327 · 1.00× · −0.62% | 8.116 → 8.312 · 0.98× · +2.68% |
| Overhang | height | 97.404 → 97.734 · 1.00× · −0.45% | 7.754 → 7.687 · 1.01× · −0.07% |
| Overhang | area | 100.456 → 100.411 · 1.00× · −0.10% | 9.306 → 9.414 · 0.99× · +0.06% |
| Normalized center, repeat | height | — | **8.095 → 8.344 · 0.97× · +5.08%** |

## Parent → PR · 86 additional comparisons

The extra crop run and the grids cover 40 calls. The frame checks cover 36 calls. The other 10 use native normalized float64 boxes with clipping off. All results match.

| Input | Limit | Compose | Direct filter |
|---|---|---:|---:|
| Crop COCO, extra | area | 141.380 → 140.784 · 1.00× · −0.26% | 10.388 → 10.695 · 0.97× · +2.70% |
| Crop COCO, extra | joint | 143.032 → 143.126 · 1.00× · −0.39% | 11.012 → 11.285 · 0.98× · +3.57% |
| Grid 512², 128 far | area | 144.057 → 143.764 · 1.00× · +0.13% | 12.770 → 12.734 · 1.00× · +0.02% |
| Grid 512², 128 same | area | 143.729 → 143.281 · 1.00× · −0.66% | 12.889 → 12.853 · 1.00× · −0.44% |
| Grid 512², 128 unique | area | 144.995 → 144.451 · 1.00× · −0.34% | 12.826 → 12.791 · 1.00× · −1.51% |
| Grid 512², 128 mixed | area | 151.673 → 152.000 · 1.00× · +0.37% | 18.481 → 18.980 · 0.97× · +3.01% |
| Grid 640², 128 unique | area | 169.721 → 169.868 · 1.00× · −0.34% | 32.349 → 32.665 · 0.99× · +1.13% |
| Grid 640², 128 mixed | area | 167.903 → 168.421 · 1.00× · +0.03% | 32.151 → 32.996 · 0.97× · +2.08% |
| Grid 640², 8 repeat | area | 113.334 → 113.066 · 1.00× · −0.69% | 14.919 → 14.997 · 0.99× · −0.05% |
| Grid 640², 9 repeat | area | 153.689 → 152.669 · 1.01× · −0.72% | 34.128 → 33.474 · 1.02× · −2.41% |
| Grid 640², 11 repeat | area | 156.752 → 155.641 · 1.01× · −0.72% | 36.225 → 35.617 · 1.02× · −1.28% |
| Grid 640², 12 repeat | area | 149.364 → 149.206 · 1.00× · −1.13% | 29.293 → 29.362 · 1.00× · −0.34% |
| Grid 640², 13 repeat | area | 150.587 → 149.727 · 1.01× · −0.43% | 29.773 → 29.831 · 1.00× · −0.02% |
| Grid 640², 24 repeat | area | 152.199 → 151.435 · 1.01× · −0.90% | 30.065 → 29.897 · 1.01× · −1.10% |
| Grid 640², 64 repeat | area | 159.253 → 159.077 · 1.00× · −0.56% | 31.587 → 31.564 · 1.00× · −0.40% |
| Grid 512², 8 unique | area | 98.029 → 97.824 · 1.00× · −0.46% | 5.188 → 5.372 · 0.97× · +4.26% |
| Grid 512², 9 unique | area | 126.857 → 126.193 · 1.01× · −0.74% | 12.046 → 12.022 · 1.00× · +0.77% |
| Grid 512², 128 some 1 | area | 145.498 → 145.356 · 1.00× · −0.35% | 12.806 → 12.723 · 1.01× · −1.53% |
| Grid 512², 128 some 8 | area | 146.027 → 144.600 · 1.01× · −0.53% | 12.801 → 12.848 · 1.00× · +0.14% |
| Grid 640², 128 fractional | area | 171.119 → 170.661 · 1.00× · −0.21% | 32.914 → 32.799 · 1.00× · −1.30% |
| Frame, 8 inside | Off | 96.655 → 97.123 · 1.00× · −0.10% | 4.651 → 4.744 · 0.98× · +1.15% |
| Frame, 8 inside | visibility | 108.952 → 108.738 · 1.00× · −0.37% | 15.016 → 14.915 · 1.01× · −1.19% |
| Frame, 8 inside | ratio | 113.140 → 113.290 · 1.00× · −0.44% | 18.455 → 18.203 · 1.01× · −1.56% |
| Frame, 8 overhang | Off | 150.093 → 150.264 · 1.00× · −0.35% | 17.633 → 17.573 · 1.00× · −0.77% |
| Frame, 8 overhang | visibility | 149.459 → 147.728 · 1.01× · −1.50% | 16.551 → 16.078 · 1.03× · −2.61% |
| Frame, 8 overhang | ratio | 148.825 → 148.690 · 1.00× · +0.23% | 18.314 → 18.207 · 1.01× · −0.13% |
| Frame, 9 inside | Off | 125.690 → 125.956 · 1.00× · +0.15% | 15.486 → 15.525 · 1.00× · +0.75% |
| Frame, 9 inside | visibility | 124.406 → 124.313 · 1.00× · −0.35% | 15.018 → 14.962 · 1.00× · −0.36% |
| Frame, 9 inside | ratio | 130.383 → 129.424 · 1.01× · −1.08% | 18.213 → 18.121 · 1.01× · −0.19% |
| Frame, 9 overhang | Off | 172.516 → 173.238 · 1.00× · +0.36% | 15.350 → 15.399 · 1.00× · +0.73% |
| Frame, 9 overhang | visibility | 164.732 → 164.796 · 1.00× · −0.11% | 16.688 → 16.196 · 1.03× · −3.94% |
| Frame, 9 overhang | ratio | 171.835 → 171.671 · 1.00× · −0.56% | 18.264 → 18.223 · 1.00× · −0.62% |
| Frame, 128 inside | Off | 145.057 → 144.393 · 1.00× · −0.44% | 17.455 → 17.363 · 1.01× · −1.21% |
| Frame, 128 inside | visibility | 146.078 → 145.507 · 1.00× · −0.19% | 16.891 → 16.796 · 1.01× · −0.16% |
| Frame, 128 inside | ratio | 148.930 → 148.576 · 1.00× · −0.40% | 20.556 → 20.479 · 1.00× · −0.92% |
| Frame, 128 overhang | Off | 191.946 → 192.367 · 1.00× · +0.11% | 17.448 → 17.407 · 1.00× · −0.89% |
| Frame, 128 overhang | visibility | 190.746 → 190.922 · 1.00× · −0.04% | 19.236 → 18.344 · 1.05× · −4.02% |
| Frame, 128 overhang | ratio | 195.545 → 195.873 · 1.00× · −0.36% | 20.196 → 20.252 · 1.00× · +0.24% |
| Native unclipped, 2 | area | 85.271 → 84.650 · 1.01× · −0.64% | 7.571 → 7.766 · 0.97× · +4.54% |
| Native unclipped, 8 | area | 96.596 → 96.841 · 1.00× · −0.28% | 17.317 → 17.655 · 0.98× · +1.79% |
| Native unclipped, 9 | area | 129.161 → 128.299 · 1.01× · −0.67% | 44.855 → 45.233 · 0.99× · +0.81% |
| Native unclipped, 128 | area | 271.877 → 271.509 · 1.00× · −0.30% | 173.840 → 173.282 · 1.00× · −0.28% |
| Native unclipped, 1024 | area | 1281.336 → 1272.063 · 1.01× · −0.70% | 1094.254 → 1079.299 · 1.01× · −1.30% |

## Parent → PR · row selection and memory

Selecting the rows took about 0.09–0.11 µs longer than on the parent commit. That explains part of the cost. The component timings cover only the last selection on the captured contiguous arrays and keep masks. Both versions use `compress`. The height mask is `[True, False]` and the joint mask is `[True, True, False]`. Each row includes the initial 10 pairs and 20 confirmation pairs.

| Mask from | Limit | Initial selection | Repeat selection |
|---|---|---:|---:|
| Normalized center | height | **0.699 → 0.788 · 0.89× · +12.74%** | **0.698 → 0.788 · 0.89× · +13.03%** |
| Crop COCO | joint | **0.692 → 0.793 · 0.87× · +14.54%** | **0.669 → 0.775 · 0.86× · +16.06%** |

For the allocation check, take every second column of an 8×131072 float32 array. Set the first four fields to `[0,0,0.25,1]` except for the first row, which uses `[0,0,0.75,1]`. Fill the payload with 137 and mark the view read-only. After warmup, measure one `filter_bboxes_with_mask` call at 64×64 with `min_width=32` and `min_height=0` using `tracemalloc`. Peak traced allocations fell from 2,359,848 to 265,688 bytes for a 262,144-byte output. At nine rows, both versions peak at 265,753 traced bytes. An overhang still requires a clipping copy.
