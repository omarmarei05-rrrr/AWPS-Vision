# AWPS-Vision: object detector + OCR (Image Processing course)

Finds objects with our YOLO26n detector, reads the text on them in Arabic and English, and says for example:
**"I can see a bottle with text Dasani on its label"**.

## What is inside
| Folder | What it is |
|---|---|
| `1_App\desktop_app` | **The desktop program with the GUI.** Double-click `AWPS-Vision.bat`: live camera, photos, how it works, results. It runs on top of `live_app`. |
| `1_App\live_app` | The main app. It ran on the project laptop on Dec 21-22 with the real PaddleOCR models. Reads by itself when the detector sees text, and speaks with the Windows voices. |
| `1_App\press_space_app` | A second version: SPACE starts a reading, and it speaks with offline Piper voices. Not yet tried on a laptop with the real OCR models. |
| `2_Detector\model` | `best.pt` (YOLO26n v3, 47 classes), `best.onnx` (same model, ONNX, 640x640), `class_names.txt`, `thresholds_v3_final.json` (confidence per class) |
| `2_Detector\detector_demo.py` | Detector only, on a webcam, video or photo |
| `2_Detector\code` | `training`, `pipeline` (download, convert, clean, split), `tools` (building the v2 and v3 data, gates, tables), `evaluation`, `config`, `datasets` (dataset list and licences), `tests` |
| `2_Detector\results` | Accuracy tables: v3, plus the earlier runs it is compared with |
| `3_OCR\notebooks` | `AWPS_OCR_with_detector.ipynb`, the final Colab notebook: OCR study, then detector + OCR in section 9 |
| `3_OCR\colab_run_2026-12-25` | A real run of that notebook on 26 photos: executed copy, photos, results and `COLAB_TEST_REPORT.md` |
| `4_Report` | **`AWPS-Vision_Final_Report` (Word and PDF): the full report of what was built.** Also the earlier report v2 (partly a plan), its figures and script, and `final_report_source` (figures and script of the final report) |

`best.pt` is the file the notebook calls `awps_yolo26n_v3.pt`. When section 9 asks for the weights, choose `2_Detector\model\best.pt`.
There is one copy of the model. Both apps and the demo read it from `2_Detector\model`, so keep the folders together.

## Run the desktop program (Windows)
Do step 1 below once, then double-click `1_App\desktop_app\AWPS-Vision.bat`. Details: `1_App\desktop_app\README.md`.

## Run the main app (Windows)
1. Install Python 3.11. Double-click `1_App\live_app\setup.bat` once. It needs internet.
2. Double-click `run_photos.bat` (photos in `photos\`, results in `output\`) or `run_live.bat` (webcam, Q quits).

The PaddleOCR models download on the first run. After that it works offline. Arabic speech needs the Windows Arabic voice.
For the second version, see `1_App\press_space_app\README.md`.

## Detector numbers (v3, validation)
mAP50 0.458, mAP50-95 0.324. 7 of the 47 classes reach the full target. Details: `2_Detector\results\class_table_v3.md`.

## Detector code
It is here to read and explain. Training again needs the datasets (listed in `datasets\registry.yaml`, not included because of their size) and a GPU.
Some data-building scripts in `tools` keep the fixed paths of the computer they ran on.
Tests: in `2_Detector\code`, copy `.env.example` to `.env`, set `DATA_CACHE` to any folder, then run `python -m pytest tests`.
53 of 54 pass. The one that fails is `test_registry_entries_complete`: some dataset entries in the list have missing fields, as in the original.
