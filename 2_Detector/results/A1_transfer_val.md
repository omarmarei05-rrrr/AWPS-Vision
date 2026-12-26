# Class-masked evaluation: A1_transfer on val

Images 5677, imgsz 640, conf 0.001, NMS IoU 0.7. AP in %, COCO 101-point. raw = every prediction counts (Ultralytics-like); masked = predictions of a non-exhaustive class ignored unless they overlap a GT of that class at IoU >= 0.5 (same rule at every IoU threshold); clean = per-source AP on exhaustive pairs only, mean over sources with enough GT and no D44 biased stratum.

| score | classes | mAP50 | mAP50-95 |
|---|---:|---:|---:|
| raw | 34 | 46.6 | 33.0 |
| masked | 34 | 55.7 | 38.6 |
| clean | 30 | 51.8 | 35.6 |

## Per class (AP50-95)

| class | GT | raw | masked | masked-raw | clean | clean srcs (GT) | excluded sources |
|---|---:|---:|---:|---:|---:|---|---|
| person | 6181 | 42.0 | 49.2 | +7.2 | 51.5 | 2 (4474) |  |
| car | 1646 | 15.0 | 36.5 | +21.5 | 33.4 | 2 (1142) |  |
| bus | 173 | 27.9 | 48.7 | +20.8 | 61.2 | 1 (114) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| truck | 363 | 8.5 | 20.4 | +11.9 | 14.4 | 1 (139) | coco2017 (biased GT (D44 stratum)) |
| motorcycle | 203 | 22.0 | 35.6 | +13.6 | 42.5 | 1 (138) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| bicycle | 227 | 18.5 | 23.2 | +4.8 | 21.2 | 2 (195) | openimages_v7 (< 50 GT) |
| tuk_tuk | 603 | 58.7 | 63.2 | +4.5 | - | 0 (0) |  |
| dog | 147 | 52.3 | 53.0 | +0.7 | 51.7 | 1 (107) | objects365_v2 (biased GT (D44 stratum)), openimages_v7 (< 50 GT) |
| stairs | 493 | 36.9 | 38.1 | +1.2 | 38.1 | 1 (493) |  |
| pole | 1735 | 5.2 | 13.9 | +8.7 | - | 0 (0) | openimages_v7 (biased GT (D44 stratum)) |
| barrier | 201 | 23.2 | 36.5 | +13.3 | 31.6 | 1 (92) |  |
| hole | 601 | 9.5 | 10.8 | +1.3 | 10.8 | 1 (601) |  |
| door | 625 | 22.4 | 28.3 | +5.9 | 28.3 | 1 (622) |  |
| crosswalk | 153 | 21.4 | 23.5 | +2.1 | 23.5 | 1 (153) |  |
| traffic_light | 530 | 14.3 | 24.4 | +10.0 | 26.2 | 3 (501) |  |
| traffic_sign | 849 | 37.7 | 51.7 | +14.1 | 23.8 | 1 (96) |  |
| bench | 443 | 21.3 | 23.8 | +2.5 | 20.8 | 3 (430) |  |
| chair | 1093 | 20.8 | 23.9 | +3.0 | 24.5 | 3 (1001) |  |
| table | 667 | 22.4 | 35.4 | +13.0 | 29.7 | 1 (285) |  |
| sofa | 173 | 39.1 | 41.6 | +2.5 | 42.6 | 1 (127) | objects365_v2 (biased GT (D44 stratum)) |
| bed | 108 | 42.3 | 43.7 | +1.4 | 40.7 | 1 (79) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| trash_bin | 372 | 32.0 | 40.3 | +8.3 | 41.7 | 2 (302) |  |
| fire_hydrant | 93 | 69.6 | 72.0 | +2.4 | - | 0 (0) | coco2017 (< 50 GT), objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| cat | 133 | 64.8 | 65.1 | +0.3 | 62.0 | 1 (99) | objects365_v2 (< 50 GT), openimages_v7 (< 50 GT) |
| toilet | 164 | 66.7 | 66.9 | +0.2 | 67.1 | 2 (164) |  |
| sink | 335 | 36.0 | 36.4 | +0.3 | 35.4 | 2 (335) |  |
| refrigerator | 109 | 60.3 | 61.7 | +1.3 | 59.4 | 1 (61) | objects365_v2 (< 50 GT) |
| microwave | 69 | 55.1 | 55.2 | +0.1 | - | 0 (0) | coco2017 (< 50 GT), objects365_v2 (< 50 GT) |
| tv | 260 | 50.2 | 54.2 | +4.0 | 53.5 | 2 (244) | openimages_v7 (< 50 GT) |
| bottle | 697 | 19.5 | 21.4 | +1.8 | 21.4 | 2 (625) |  |
| cup | 658 | 28.8 | 29.8 | +0.9 | 29.8 | 2 (630) |  |
| cell_phone | 224 | 16.3 | 16.6 | +0.3 | 17.2 | 2 (221) |  |
| laptop | 192 | 51.1 | 51.5 | +0.5 | 52.2 | 2 (192) |  |
| bag | 726 | 11.6 | 14.3 | +2.7 | 13.0 | 2 (658) |  |

## Subsets (masked, cluster-bootstrap 95% CI)

| subset | images | groups | classes | mAP50 [95% CI] | mAP50-95 [95% CI] | note |
|---|---:|---:|---:|---|---|---|
| overall | 5677 | 5347 | 34 | 0.557 [0.540, 0.572] | 0.386 [0.375, 0.399] |  |
| source:cdset | 140 | 4 | 1 | 0.507 [0.104, 0.647] | 0.235 [0.044, 0.298] | do not conclude |
| source:coco2017 | 2384 | 2383 | 29 | 0.552 [0.536, 0.575] | 0.389 [0.375, 0.408] |  |
| source:objects365_v2 | 859 | 859 | 29 | 0.485 [0.462, 0.514] | 0.358 [0.340, 0.382] |  |
| source:openimages_v7 | 1588 | 1586 | 21 | 0.782 [0.751, 0.804] | 0.537 [0.512, 0.573] |  |
| source:rdd2022 | 320 | 303 | 1 | 0.286 [0.243, 0.334] | 0.108 [0.085, 0.131] |  |
| source:rf_autorickshaw_4gzak | 386 | 213 | 1 | 0.911 [0.878, 0.943] | 0.632 [0.602, 0.668] |  |
| scene:indoor | 1463 | 1462 | 23 | 0.562 [0.547, 0.587] | 0.409 [0.396, 0.432] |  |
| scene:outdoor | 1871 | 1550 | 24 | 0.460 [0.431, 0.498] | 0.296 [0.277, 0.329] |  |
| scene:unknown | 2343 | 2337 | 30 | 0.419 [0.375, 0.493] | 0.313 [0.266, 0.382] |  |
