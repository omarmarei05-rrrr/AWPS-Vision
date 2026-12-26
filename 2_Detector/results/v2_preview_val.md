# Class-masked evaluation: v2_preview on val

Images 6642, imgsz 640, conf 0.001, NMS IoU 0.7. AP in %, COCO 101-point. raw = every prediction counts (Ultralytics-like); masked = predictions of a non-exhaustive class ignored unless they overlap a GT of that class at IoU >= 0.5 (same rule at every IoU threshold); clean = per-source AP on exhaustive pairs only, mean over sources with enough GT and no D44 biased stratum.

| score | classes | mAP50 | mAP50-95 |
|---|---:|---:|---:|
| raw | 35 | 47.8 | 34.8 |
| masked | 35 | 59.2 | 41.9 |
| clean | 31 | 54.9 | 38.9 |

## Per class (AP50-95)

| class | GT | raw | masked | masked-raw | clean | clean srcs (GT) | excluded sources |
|---|---:|---:|---:|---:|---:|---|---|
| person | 6181 | 36.0 | 48.8 | +12.7 | 51.5 | 2 (4474) |  |
| car | 1646 | 14.4 | 38.7 | +24.3 | 35.8 | 2 (1142) |  |
| bus | 173 | 29.7 | 52.1 | +22.5 | 62.2 | 1 (114) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| truck | 363 | 8.1 | 22.5 | +14.3 | 19.8 | 1 (139) | coco2017 (biased GT (D44 stratum)) |
| motorcycle | 203 | 20.3 | 34.7 | +14.4 | 41.7 | 1 (138) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| bicycle | 227 | 17.5 | 24.1 | +6.6 | 22.2 | 2 (195) | openimages_v7 (< 50 GT) |
| tuk_tuk | 603 | 64.9 | 69.0 | +4.1 | - | 0 (0) |  |
| dog | 147 | 38.7 | 42.8 | +4.1 | 41.5 | 1 (107) | objects365_v2 (biased GT (D44 stratum)), openimages_v7 (< 50 GT) |
| stairs | 493 | 45.6 | 47.1 | +1.5 | 47.1 | 1 (493) |  |
| pole | 1735 | 6.7 | 19.0 | +12.3 | - | 0 (0) | openimages_v7 (biased GT (D44 stratum)) |
| barrier | 201 | 26.1 | 40.1 | +14.0 | 35.0 | 1 (92) |  |
| hole | 601 | 13.6 | 16.4 | +2.8 | 16.4 | 1 (601) |  |
| door | 625 | 27.7 | 34.6 | +7.0 | 34.6 | 1 (622) |  |
| crosswalk | 153 | 24.0 | 25.7 | +1.7 | 25.7 | 1 (153) |  |
| traffic_light | 530 | 15.7 | 28.5 | +12.8 | 31.1 | 3 (501) |  |
| traffic_sign | 849 | 39.7 | 54.3 | +14.6 | 25.8 | 1 (96) |  |
| bench | 443 | 22.8 | 26.0 | +3.2 | 22.4 | 3 (430) |  |
| chair | 1093 | 19.7 | 23.9 | +4.1 | 25.5 | 3 (1001) |  |
| table | 667 | 21.7 | 36.3 | +14.6 | 31.8 | 1 (285) |  |
| sofa | 173 | 37.4 | 41.7 | +4.3 | 41.7 | 1 (127) | objects365_v2 (biased GT (D44 stratum)) |
| bed | 108 | 34.8 | 42.9 | +8.1 | 38.1 | 1 (79) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| trash_bin | 372 | 35.9 | 44.2 | +8.4 | 45.4 | 2 (302) |  |
| fire_hydrant | 93 | 71.2 | 73.4 | +2.2 | - | 0 (0) | coco2017 (< 50 GT), objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| cat | 133 | 57.0 | 61.8 | +4.8 | 59.8 | 1 (99) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| toilet | 164 | 68.3 | 71.1 | +2.8 | 71.4 | 2 (164) |  |
| sink | 335 | 34.3 | 37.7 | +3.4 | 36.1 | 2 (335) |  |
| refrigerator | 109 | 58.0 | 59.1 | +1.1 | 54.3 | 1 (61) | objects365_v2 (< 50 GT) |
| microwave | 69 | 57.5 | 60.4 | +2.9 | - | 0 (0) | coco2017 (< 50 GT), objects365_v2 (< 50 GT) |
| tv | 260 | 49.4 | 56.9 | +7.5 | 55.9 | 2 (244) | openimages_v7 (< 50 GT) |
| bottle | 697 | 19.4 | 22.6 | +3.3 | 22.6 | 2 (625) |  |
| cup | 658 | 26.9 | 29.4 | +2.5 | 29.0 | 2 (630) |  |
| cell_phone | 224 | 18.4 | 19.3 | +0.9 | 20.3 | 2 (221) |  |
| laptop | 192 | 47.4 | 51.0 | +3.6 | 51.2 | 2 (192) |  |
| bag | 726 | 10.2 | 12.9 | +2.7 | 12.4 | 2 (658) |  |
| banknote | 965 | 97.8 | 97.8 | +0.0 | 97.8 | 1 (965) |  |

## Subsets (masked, cluster-bootstrap 95% CI)

| subset | images | groups | classes | mAP50 [95% CI] | mAP50-95 [95% CI] | note |
|---|---:|---:|---:|---|---|---|
| overall | 6642 | 6642 | 35 | 0.592 [0.582, 0.606] | 0.419 [0.411, 0.431] |  |
| source:cdset | 140 | 140 | 1 | 0.591 [0.525, 0.662] | 0.257 [0.215, 0.308] | do not conclude |
| source:coco2017 | 2384 | 2384 | 29 | 0.558 [0.542, 0.580] | 0.394 [0.382, 0.415] |  |
| source:objects365_v2 | 859 | 859 | 29 | 0.495 [0.466, 0.530] | 0.363 [0.338, 0.394] |  |
| source:openimages_v7 | 1588 | 1588 | 21 | 0.818 [0.794, 0.838] | 0.564 [0.539, 0.596] |  |
| source:rdd2022 | 320 | 320 | 1 | 0.396 [0.350, 0.444] | 0.164 [0.142, 0.191] |  |
| source:rf_autorickshaw_4gzak | 386 | 386 | 1 | 0.955 [0.935, 0.974] | 0.690 [0.669, 0.711] |  |
| source:rf_egp_currency | 965 | 965 | 1 | 0.990 [0.990, 1.000] | 0.978 [0.975, 0.985] |  |
| scene:indoor | 1463 | 1463 | 23 | 0.578 [0.562, 0.602] | 0.424 [0.411, 0.446] |  |
| scene:outdoor | 1871 | 1871 | 24 | 0.455 [0.432, 0.501] | 0.288 [0.274, 0.322] |  |
| scene:unknown | 3308 | 3308 | 31 | 0.445 [0.391, 0.530] | 0.343 [0.291, 0.422] |  |
