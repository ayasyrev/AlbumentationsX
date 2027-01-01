# Merged branch against upstream main

[All 162 entries](cells.csv) · [3,260 alternating blocks](blocks.csv) · [Commands](../README.md#comparison-with-main-after-integration) · [Input recipes](../measurements.md)

| Installed wheel | Commit |
|---|---|
| Upstream main | `b9d5c5d9b1fd8ed0c521f5606f6b3eae2c0ea181` |
| Merged PR | `9382151cba33c97b7ef49156a29af5883e7cf5fe` |

The 141 main cases include 56 matching Compose calls, 55 matching direct calls and 30 cases with different survivors. The 20 extra controls cover eight 512×512 grids and two COCO crop configurations on both routes. Each comparison stands alone. Cases with different results omit speedups and ratios.

- Among the 66 matched Compose measurements, the largest paired increase was 2.11%, for signed boundaries with an area minimum. One box with `min_width=64` took 125.545 → 91.115 µs.
- One of the 65 matched direct calls crossed 5% initially. On 1,024 boxes with all minima disabled it measured +5.15% and then +4.05% on 20 fresh pairs (29.128 → 30.319 µs). Its Compose counterpart measured −3.93%. This workload exercises selection and clipping with all rows retained. The PR checks whether it can reuse an owned buffer. No matched case remained above 5% on repeat.
- The rounded-deficit area case retained IDs `[1, 2, 3]` before the fix and `[3]` afterwards. The direct call took 15.186 → 35.700 µs. This input exercises the more expensive threshold calculation on boxes that the old arithmetic rounded up.

The driver built both wheels from their Git commits, verified source identity and checked results, masks and labels outside timing. All timings used Python 3.11.15 on Linux x86-64 with a Ryzen 7 5800X, CPU 3, sibling 11 checked idle, one compute thread and the [frozen dependencies](../environment.txt). Both sides ran in the same process. Each side warmed up for 20 calls. Ten alternating pairs of 100 calls per side started with upstream first. The direct repeat used 20 fresh pairs. All 161 initial results and the repeat remain separate in the CSV.

Each cell below gives median µs per call (main → PR), speedup (main median divided by PR median) and paired time change (median PR/main ratio minus one). Negative changes indicate shorter calls. `Off` sets all three minima to zero on both routes.

## Main matrix with matching outputs

| Input | Limit | Compose | Direct |
|---|---|---:|---:|
| image | Off | 5.093 → 5.022 · 1.01× · −2.47% | — |
| zero | Off | 49.356 → 49.068 · 1.01× · −1.04% | 1.252 → 1.254 · 1.00× · −1.48% |
| zero | width | 49.552 → 48.927 · 1.01× · −0.78% | 1.241 → 1.223 · 1.01× · −0.41% |
| zero | height | 48.332 → 48.298 · 1.00× · −0.51% | 1.250 → 1.241 · 1.01× · −0.53% |
| zero | area | 47.864 → 48.573 · 0.99× · +0.75% | 1.242 → 1.248 · 1.00× · −1.01% |
| zero | joint | 48.853 → 48.928 · 1.00× · −0.18% | 1.254 → 1.228 · 1.02× · −2.37% |
| one | Off | 124.448 → 91.129 · 1.37× · −26.52% | 14.098 → 2.374 · 5.94× · −83.46% |
| one | width | 125.545 → 91.115 · 1.38× · −27.27% | 14.087 → 2.531 · 5.57× · −82.41% |
| one | height | 125.688 → 92.814 · 1.35× · −26.93% | 14.315 → 2.558 · 5.60× · −82.21% |
| one | area | 125.360 → 91.701 · 1.37× · −26.82% | 14.843 → 2.718 · 5.46× · −81.43% |
| one | joint | 126.169 → 91.573 · 1.38× · −27.82% | 14.141 → 2.548 · 5.55× · −81.76% |
| dense | Off | 288.850 → 278.688 · 1.04× · −3.93% | 29.495 → 30.917 · 0.95× · +5.15% |
| dense | width | 275.760 → 259.587 · 1.06× · −6.40% | 36.780 → 26.622 · 1.38× · −27.99% |
| dense | height | 273.654 → 257.515 · 1.06× · −5.45% | 37.025 → 28.056 · 1.32× · −23.65% |
| dense | area | 271.100 → 255.958 · 1.06× · −5.70% | 36.668 → 27.065 · 1.35× · −25.73% |
| dense | joint | 272.265 → 260.650 · 1.04× · −4.25% | 36.765 → 31.340 · 1.17× · −15.18% |
| pixel-boundary | width | 135.096 → 108.764 · 1.24× · −19.08% | 16.655 → 10.371 · 1.61× · −37.26% |
| pixel-boundary | height | 134.516 → 109.103 · 1.23× · −19.19% | 16.494 → 10.459 · 1.58× · −36.65% |
| pixel-boundary | area | 134.205 → 109.794 · 1.22× · −17.98% | 16.662 → 11.504 · 1.45× · −31.29% |
| pixel-boundary | joint | 137.304 → 112.482 · 1.22× · −17.62% | 16.486 → 11.528 · 1.43× · −29.95% |
| signed-boundary | width | 103.745 → 103.094 · 1.01× · +0.06% | 11.424 → 10.743 · 1.06× · −7.05% |
| signed-boundary | height | 104.135 → 104.848 · 0.99× · +0.87% | 11.362 → 11.131 · 1.02× · −3.15% |
| signed-boundary | area | 103.824 → 106.800 · 0.97× · +2.11% | 11.235 → 11.687 · 0.96× · +2.84% |
| signed-boundary | joint | 103.953 → 105.739 · 0.98× · +1.96% | 11.346 → 11.370 · 1.00× · +0.93% |
| rounded-pass | width | 123.251 → 98.222 · 1.25× · −19.87% | 14.115 → 5.208 · 2.71× · −63.33% |
| rounded-pass | height | 124.316 → 99.537 · 1.25× · −20.07% | 14.099 → 5.189 · 2.72× · −62.82% |
| rounded-pass | area | 123.384 → 100.361 · 1.23× · −18.77% | 14.019 → 5.515 · 2.54× · −60.80% |
| rounded-pass | joint | 123.414 → 100.678 · 1.23× · −18.57% | 14.134 → 5.953 · 2.37× · −57.95% |
| native-pass | width | 106.699 → 87.562 · 1.22× · −18.38% | 13.672 → 5.926 · 2.31× · −56.43% |
| native-pass | height | 106.326 → 86.296 · 1.23× · −18.44% | 13.789 → 6.089 · 2.26× · −56.99% |
| native-pass | area | 107.700 → 89.521 · 1.20× · −17.42% | 13.630 → 6.677 · 2.04× · −50.75% |
| native-pass | joint | 107.311 → 89.361 · 1.20× · −16.30% | 13.743 → 7.023 · 1.96× · −48.91% |
| coco-size | width | 132.848 → 107.384 · 1.24× · −18.78% | 16.363 → 9.892 · 1.65× · −39.95% |
| coco-size | height | 133.050 → 107.135 · 1.24× · −19.21% | 16.377 → 9.993 · 1.64× · −39.52% |
| coco-size | area | 130.688 → 111.838 · 1.17× · −15.49% | 16.429 → 15.161 · 1.08× · −7.76% |
| coco-size | joint | 131.242 → 111.370 · 1.18× · −14.78% | 16.340 → 15.510 · 1.05× · −5.74% |
| pixel-center | width | 134.878 → 109.057 · 1.24× · −19.36% | 16.237 → 8.214 · 1.98× · −49.67% |
| pixel-center | height | 135.962 → 109.443 · 1.24× · −19.49% | 16.157 → 8.282 · 1.95× · −49.51% |
| pixel-center | area | 135.714 → 111.047 · 1.22× · −18.38% | 16.042 → 8.789 · 1.83× · −45.55% |
| pixel-center | joint | 134.619 → 110.491 · 1.22× · −17.71% | 16.106 → 9.018 · 1.79× · −43.41% |
| normalized-center | width | 124.927 → 101.963 · 1.23× · −19.29% | 16.106 → 9.205 · 1.75× · −42.93% |
| normalized-center | height | 126.092 → 100.846 · 1.25× · −19.94% | 16.428 → 8.560 · 1.92× · −47.45% |
| normalized-center | area | 125.538 → 103.490 · 1.21× · −17.72% | 16.228 → 10.870 · 1.49× · −34.33% |
| normalized-center | joint | 125.478 → 103.947 · 1.21× · −16.63% | 16.311 → 11.064 · 1.47× · −32.28% |
| clipped-coco | width | 137.737 → 106.076 · 1.30× · −22.89% | 16.193 → 5.795 · 2.79× · −64.33% |
| clipped-coco | height | 136.147 → 104.515 · 1.30× · −23.10% | 16.238 → 5.810 · 2.79× · −64.46% |
| clipped-coco | area | 134.850 → 105.495 · 1.28× · −22.61% | 16.008 → 6.189 · 2.59× · −61.83% |
| clipped-coco | joint | 134.933 → 105.411 · 1.28× · −22.82% | 15.982 → 6.572 · 2.43× · −58.57% |
| prior-coco | width | 106.468 → 101.557 · 1.05× · −5.21% | 11.214 → 6.022 · 1.86× · −46.06% |
| prior-coco | height | 106.196 → 100.802 · 1.05× · −6.15% | 11.160 → 6.243 · 1.79× · −43.49% |
| prior-coco | area | 107.421 → 101.811 · 1.06× · −4.98% | 11.319 → 6.603 · 1.71× · −42.44% |
| prior-coco | joint | 107.013 → 101.985 · 1.05× · −4.68% | 11.192 → 6.732 · 1.66× · −39.92% |
| crop-coco | width | 151.196 → 141.283 · 1.07× · −6.92% | 11.272 → 7.193 · 1.57× · −35.96% |
| crop-coco | height | 150.140 → 133.024 · 1.13× · −11.40% | 11.189 → 3.762 · 2.97× · −66.44% |
| crop-coco | area | 149.098 → 144.304 · 1.03× · −2.80% | 11.186 → 10.683 · 1.05× · −4.46% |
| crop-coco | joint | 150.223 → 145.998 · 1.03× · −2.99% | 11.157 → 11.068 · 1.01× · −1.17% |
| dense (repeat) | Off | — | 29.128 → 30.319 · 0.96× · +4.05% |

## Different survivors

| Input | Limit | Compose | Direct |
|---|---|---:|---:|
| issue | width | 131.319 → 104.715 | 16.352 → 7.285 |
| issue | height | 131.648 → 104.249 | 16.367 → 7.209 |
| issue | area | 131.623 → 104.700 | 16.306 → 7.475 |
| fractional-origin | width | 130.188 → 109.129 | 16.586 → 11.855 |
| fractional-origin | height | 130.613 → 109.299 | 16.277 → 12.044 |
| fractional-origin | area | 131.664 → 110.870 | 16.209 → 12.821 |
| rounded-deficit | width | 127.936 → 124.948 | 15.448 → 27.162 |
| rounded-deficit | height | 128.629 → 126.230 | 15.094 → 28.187 |
| rounded-deficit | area | 131.253 → 135.089 | 15.186 → 35.700 |
| native-deficit | width | 114.996 → 92.766 | 14.937 → 7.513 |
| native-deficit | height | 114.460 → 92.349 | 14.944 → 7.421 |
| native-deficit | area | 113.869 → 90.182 | 14.672 → 7.334 |
| overhang | width | 103.598 → 103.457 | 11.372 → 8.565 |
| overhang | height | 101.291 → 100.717 | 11.243 → 8.026 |
| overhang | area | 101.606 → 102.446 | 11.238 → 9.733 |

## Extra matched controls

| Input | Limit | Compose | Direct |
|---|---|---:|---:|
| crop-coco | area | 149.676 → 144.839 · 1.03× · −3.87% | 11.139 → 10.858 · 1.03× · −1.95% |
| crop-coco | joint | 150.095 → 145.585 · 1.03× · −3.53% | 11.321 → 11.490 · 0.99× · +0.72% |
| grid-512-128-far | area | 147.588 → 144.815 · 1.02× · −1.70% | 16.721 → 13.090 · 1.28× · −22.37% |
| grid-512-128-same | area | 149.221 → 146.148 · 1.02× · −1.45% | 16.507 → 13.038 · 1.27× · −21.07% |
| grid-512-128-unique | area | 148.749 → 146.038 · 1.02× · −1.96% | 16.481 → 13.193 · 1.25× · −19.60% |
| grid-512-128-mixed | area | 152.559 → 153.630 · 0.99× · +1.15% | 19.573 → 19.817 · 0.99× · +2.20% |
| grid-512-8-unique | area | 128.236 → 98.743 · 1.30× · −23.32% | 14.836 → 5.316 · 2.79× · −64.30% |
| grid-512-9-unique | area | 130.847 → 129.542 · 1.01× · −1.52% | 15.063 → 12.292 · 1.23× · −18.60% |
| grid-512-128-some1 | area | 149.470 → 145.779 · 1.03× · −2.25% | 16.576 → 13.040 · 1.27× · −22.02% |
| grid-512-128-some8 | area | 150.130 → 146.256 · 1.03× · −1.99% | 16.609 → 13.180 · 1.26× · −21.39% |
