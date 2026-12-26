# v2_preview - val evaluation (D57)

Val only (T1, T2, test, banknote-test, test_banknote_comp, test_text NOT used). Laptop RTX 5050, imgsz 640, conf 0.001, iou 0.7.
Weights `runs/v2_preview/weights/best.pt` (sha256 33b86e5b...). Full tables: `v2_preview_val.md` (6,642 images = v1 val 5,677 + 965 currency composites), `v2_preview_v1val_val.md` (the 5,677 v1 val images only).

## Headline (mAP over classes with GT)

| model | val set | classes | raw mAP50 | raw mAP50-95 | masked mAP50 | masked mAP50-95 [95% CI] |
|---|---|---|---|---|---|---|
| Baseline A | v1 val 5,677 | 34 | 0.490 | 0.350 | 0.583 | 0.407 [0.396, 0.420] |
| v2_preview | v1 val 5,677 | 34 | 0.485 | 0.345 | 0.580 | 0.403 [0.395, 0.415] |
| v2_preview | v2p val 6,642 | 35 | 0.478 | 0.348 | 0.592 | 0.419 [0.411, 0.431] |

## v1 classes: v2_preview vs Baseline A (same 5,677 images, masked AP50-95)

| class | n_gt | Baseline A | v2_preview | delta |
|---|---|---|---|---|
| person | 6181 | 0.493 | 0.488 | -0.006 |
| car | 1646 | 0.389 | 0.387 | -0.002 |
| bus | 173 | 0.523 | 0.521 | -0.002 |
| truck | 363 | 0.227 | 0.225 | -0.003 |
| motorcycle | 203 | 0.348 | 0.347 | -0.001 |
| bicycle | 227 | 0.252 | 0.241 | -0.011 |
| tuk_tuk | 603 | 0.680 | 0.690 | +0.010 |
| dog | 147 | 0.459 | 0.428 | -0.031 |
| stairs | 493 | 0.474 | 0.471 | -0.003 |
| pole | 1735 | 0.193 | 0.190 | -0.003 |
| barrier | 201 | 0.410 | 0.401 | -0.008 |
| hole | 601 | 0.170 | 0.164 | -0.005 |
| door | 625 | 0.353 | 0.346 | -0.006 |
| crosswalk | 153 | 0.270 | 0.257 | -0.013 |
| traffic_light | 530 | 0.289 | 0.285 | -0.004 |
| traffic_sign | 849 | 0.544 | 0.543 | -0.001 |
| bench | 443 | 0.267 | 0.260 | -0.007 |
| chair | 1093 | 0.245 | 0.239 | -0.006 |
| table | 667 | 0.379 | 0.363 | -0.016 |
| sofa | 173 | 0.420 | 0.417 | -0.003 |
| bed | 108 | 0.428 | 0.429 | +0.001 |
| trash_bin | 372 | 0.445 | 0.442 | -0.002 |
| fire_hydrant | 93 | 0.744 | 0.734 | -0.010 |
| cat | 133 | 0.646 | 0.618 | -0.028 |
| toilet | 164 | 0.714 | 0.711 | -0.003 |
| sink | 335 | 0.363 | 0.377 | +0.013 |
| refrigerator | 109 | 0.597 | 0.591 | -0.006 |
| microwave | 69 | 0.597 | 0.604 | +0.006 |
| tv | 260 | 0.572 | 0.569 | -0.003 |
| bottle | 697 | 0.226 | 0.226 | +0.000 |
| cup | 658 | 0.295 | 0.294 | -0.001 |
| cell_phone | 224 | 0.195 | 0.193 | -0.002 |
| laptop | 192 | 0.508 | 0.510 | +0.002 |
| bag | 726 | 0.128 | 0.129 | +0.002 |

Mean delta over 34 classes: -0.004; classes worse by > 0.02: 2; better by > 0.02: 0.

## banknote (val = rf_egp_currency composites only, 965 GT)

| metric | AP50 | AP50-95 |
|---|---|---|
| raw | 0.990 | 0.978 |
| masked | 0.990 | 0.978 |

banknote predictions on NON-currency val images (no banknote GT there; masked ignores them, raw counts them):

| source | images | imgs with banknote pred conf>=0.25 | preds conf>=0.25 | imgs conf>=0.10 |
|---|---|---|---|---|
| cdset | 140 | 0 (0.0%) | 0 | 0 (0.0%) |
| coco2017 | 2384 | 3 (0.1%) | 3 | 6 (0.3%) |
| objects365_v2 | 859 | 1 (0.1%) | 1 | 1 (0.1%) |
| openimages_v7 | 1588 | 2 (0.1%) | 2 | 6 (0.4%) |
| rdd2022 | 320 | 1 (0.3%) | 1 | 1 (0.3%) |
| rf_autorickshaw_4gzak | 386 | 0 (0.0%) | 0 | 0 (0.0%) |

These include real, unlabelled banknotes and paper-like objects; treat as an upper bound on FP rate (no GT to check).

## text

**No text GT in val by design** (D56: COCO-Text / EvArEST blocks only in train and the locked test_text). AP for text cannot be measured on val; the only text accuracy number will come from test_text, which is locked. Prediction rate as a sanity check:

| source | images | imgs with text pred conf>=0.25 | text preds conf>=0.25 |
|---|---|---|---|
| cdset | 140 | 0 (0.0%) | 0 |
| coco2017 | 2384 | 112 (4.7%) | 134 |
| objects365_v2 | 859 | 11 (1.3%) | 12 |
| openimages_v7 | 1588 | 11 (0.7%) | 11 |
| rdd2022 | 320 | 0 (0.0%) | 0 |
| rf_autorickshaw_4gzak | 386 | 0 (0.0%) | 0 |
| rf_egp_currency | 965 | 1 (0.1%) | 1 |

Reading: text fires on only 4.7% of COCO val images and on 1 of 965 banknote composites, although banknotes carry printed text. Likely cause (D56 known limit): text is labelled only on COCO-Text/EvArEST images, so every other train image (incl. all currency composites) teaches "text = background". Expect low text recall outside sign/document-like scenes until Phase 2b fills unlabelled text (PP-OCR teacher). Not measurable on val; do not use test_text to tune.

