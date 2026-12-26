# AWPS objects + text

YOLO26n (v3 weights) finds objects, the PaddleOCR reader from `AWPS_OCR_photo_test.ipynb` reads text, and the app
says both: "I can see a bottle with text Dasani on its label".

- First time on a computer: double-click `setup.bat` (needs Python 3.11 and internet)
- Live camera: double-click `run_live.bat` (Q quits). Other camera: `run_live.bat --cam 1`
- Photos: put .jpg or .png files in `photos\`, then double-click `run_photos.bat` (annotated copies go to `output\`)
- Settings: `config.json`. Logic tests: `test_reader.py`

Text is spoken only at confidence 0.75 or more. Text outside every object is spoken as "I can see text: ...".
Live mode reads at a smaller size (`live_max_side`) and accepts softer frames (`live_sharpness_min` 8 instead of the
notebook's 60). BERT correction is not used. Live reading starts when the
detector sees text, and skips the Arabic pass when the English reading is already confident (`conf_prefer`). Voices are the offline Windows ones (Arabic = Hoda).
