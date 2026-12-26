| E0 run | imgsz | batch | last epoch train s | ms/img | val s | GPU mem peak / total GB |
|---|---|---|---|---|---|---|
| E0_timing | 416 | 64 | 23 | 2.30 | 19 | 6.39 / 23.66 |
| E0_timing_640 | 640 | 64 | 50 | 5.04 | 26 | 15.11 / 23.66 |

| step | run | images | epochs | imgsz | basis | min/epoch | hours | CU @ 1.54 |
|---|---|---|---|---|---|---|---|---|
| A2 | A2_imgsz416 | 15000 | 30 | 416 | measured | 0.9 | 0.45 | 0.69 |
| A2 | A2_imgsz512 | 15000 | 30 | 512 | interpolated | 1.2 | 0.60 | 0.92 |
| A2 | A2_imgsz640 | 15000 | 30 | 640 | measured | 1.7 | 0.85 | 1.30 |
| A1 | A1_subset_scratch | 15000 | 40 | 416 | measured | 0.9 | 0.60 | 0.92 |
| A1 | A1_subset_transfer | 15000 | 40 | 416 | measured | 0.9 | 0.60 | 0.92 |
| baseline_A | B_baselineA | 50646 | 100 | 416 | measured | 2.3 | 3.77 | 5.81 |
| improve_1 | assumed: full set, 50 ep | 50646 | 50 | 416 | measured | 2.3 | 1.88 | 2.90 |
| improve_2 | assumed: full set, 50 ep | 50646 | 50 | 416 | measured | 2.3 | 1.88 | 2.90 |
| final | assumed: full set, 150 ep | 50646 | 150 | 416 | measured | 2.3 | 5.65 | 8.71 |
| **total** | | | | | | | **16.28** | **25.07** |
