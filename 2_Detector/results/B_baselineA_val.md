# Class-masked evaluation: B_baselineA on val

Images 5677, imgsz 640, conf 0.001, NMS IoU 0.7. AP in %, COCO 101-point. raw = every prediction counts (Ultralytics-like); masked = predictions of a non-exhaustive class ignored unless they overlap a GT of that class at IoU >= 0.5 (same rule at every IoU threshold); clean = per-source AP on exhaustive pairs only, mean over sources with enough GT and no D44 biased stratum.

| score | classes | mAP50 | mAP50-95 |
|---|---:|---:|---:|
| raw | 34 | 49.0 | 35.0 |
| masked | 34 | 58.3 | 40.7 |
| clean | 30 | 54.1 | 37.5 |

## Per class (AP50-95)

| class | GT | raw | masked | masked-raw | clean | clean srcs (GT) | excluded sources |
|---|---:|---:|---:|---:|---:|---|---|
| person | 6181 | 41.7 | 49.3 | +7.6 | 52.3 | 2 (4474) |  |
| car | 1646 | 15.5 | 38.9 | +23.4 | 36.2 | 2 (1142) |  |
| bus | 173 | 31.3 | 52.3 | +21.0 | 62.9 | 1 (114) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| truck | 363 | 9.3 | 22.7 | +13.4 | 19.7 | 1 (139) | coco2017 (biased GT (D44 stratum)) |
| motorcycle | 203 | 22.8 | 34.8 | +12.1 | 42.9 | 1 (138) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| bicycle | 227 | 19.4 | 25.2 | +5.7 | 23.5 | 2 (195) | openimages_v7 (< 50 GT) |
| tuk_tuk | 603 | 64.1 | 68.0 | +3.9 | - | 0 (0) |  |
| dog | 147 | 45.3 | 45.9 | +0.6 | 44.3 | 1 (107) | objects365_v2 (biased GT (D44 stratum)), openimages_v7 (< 50 GT) |
| stairs | 493 | 46.2 | 47.4 | +1.2 | 47.4 | 1 (493) |  |
| pole | 1735 | 7.1 | 19.3 | +12.2 | - | 0 (0) | openimages_v7 (biased GT (D44 stratum)) |
| barrier | 201 | 27.1 | 41.0 | +13.9 | 36.6 | 1 (92) |  |
| hole | 601 | 14.8 | 17.0 | +2.1 | 17.0 | 1 (601) |  |
| door | 625 | 28.9 | 35.3 | +6.4 | 35.2 | 1 (622) |  |
| crosswalk | 153 | 24.4 | 27.0 | +2.5 | 27.0 | 1 (153) |  |
| traffic_light | 530 | 17.5 | 28.9 | +11.4 | 31.5 | 3 (501) |  |
| traffic_sign | 849 | 40.1 | 54.4 | +14.3 | 26.8 | 1 (96) |  |
| bench | 443 | 24.0 | 26.7 | +2.6 | 22.4 | 3 (430) |  |
| chair | 1093 | 21.5 | 24.5 | +3.0 | 25.5 | 3 (1001) |  |
| table | 667 | 23.5 | 37.9 | +14.4 | 34.3 | 1 (285) |  |
| sofa | 173 | 39.8 | 42.0 | +2.2 | 41.9 | 1 (127) | objects365_v2 (biased GT (D44 stratum)) |
| bed | 108 | 41.7 | 42.8 | +1.1 | 37.4 | 1 (79) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| trash_bin | 372 | 36.1 | 44.5 | +8.4 | 45.5 | 2 (302) |  |
| fire_hydrant | 93 | 72.9 | 74.4 | +1.5 | - | 0 (0) | coco2017 (< 50 GT), objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| cat | 133 | 63.8 | 64.6 | +0.9 | 62.9 | 1 (99) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| toilet | 164 | 71.3 | 71.4 | +0.1 | 71.8 | 2 (164) |  |
| sink | 335 | 36.1 | 36.3 | +0.2 | 35.2 | 2 (335) |  |
| refrigerator | 109 | 59.1 | 59.7 | +0.6 | 55.2 | 1 (61) | objects365_v2 (< 50 GT) |
| microwave | 69 | 59.6 | 59.7 | +0.1 | - | 0 (0) | coco2017 (< 50 GT), objects365_v2 (< 50 GT) |
| tv | 260 | 53.8 | 57.2 | +3.3 | 55.9 | 2 (244) | openimages_v7 (< 50 GT) |
| bottle | 697 | 21.1 | 22.6 | +1.6 | 22.8 | 2 (625) |  |
| cup | 658 | 28.8 | 29.5 | +0.7 | 29.0 | 2 (630) |  |
| cell_phone | 224 | 19.3 | 19.5 | +0.2 | 19.9 | 2 (221) |  |
| laptop | 192 | 50.4 | 50.8 | +0.3 | 50.9 | 2 (192) |  |
| bag | 726 | 10.8 | 12.8 | +2.0 | 12.2 | 2 (658) |  |

## Subsets (masked, cluster-bootstrap 95% CI)

| subset | images | groups | classes | mAP50 [95% CI] | mAP50-95 [95% CI] | note |
|---|---:|---:|---:|---|---|---|
| overall | 5677 | 5347 | 34 | 0.583 [0.568, 0.598] | 0.407 [0.396, 0.420] |  |
| source:cdset | 140 | 4 | 1 | 0.574 [0.290, 0.680] | 0.270 [0.118, 0.355] | do not conclude |
| source:coco2017 | 2384 | 2383 | 29 | 0.562 [0.546, 0.586] | 0.399 [0.385, 0.418] |  |
| source:objects365_v2 | 859 | 859 | 29 | 0.494 [0.464, 0.530] | 0.366 [0.342, 0.397] |  |
| source:openimages_v7 | 1588 | 1586 | 21 | 0.816 [0.794, 0.837] | 0.561 [0.535, 0.590] |  |
| source:rdd2022 | 320 | 303 | 1 | 0.401 [0.345, 0.439] | 0.170 [0.137, 0.194] |  |
| source:rf_autorickshaw_4gzak | 386 | 213 | 1 | 0.934 [0.914, 0.963] | 0.680 [0.654, 0.709] |  |
| scene:indoor | 1463 | 1462 | 23 | 0.589 [0.575, 0.609] | 0.431 [0.420, 0.451] |  |
| scene:outdoor | 1871 | 1550 | 24 | 0.472 [0.444, 0.515] | 0.304 [0.289, 0.337] |  |
| scene:unknown | 2343 | 2337 | 30 | 0.414 [0.372, 0.504] | 0.309 [0.267, 0.383] |  |
