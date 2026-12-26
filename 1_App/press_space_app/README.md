# AWPS-Vision: object detector + OCR on a laptop

Image Processing course project. Point the webcam at something, or give it a photo, and it says for example:
**"I can see a bottle with text Dasani on its label"**.

| File | What it is |
|---|---|
| `awps_vision.py` | the program: detector, joining, webcam, voice |
| `ocr_reader.py` | the OCR: reading logic from the team's OCR notebook, PaddleOCR Arabic + English |
| `..\..\2_Detector\model\best.pt` | our YOLO26n detector (v3, 47 classes) |
| `test_awps_vision.py` | 5 quick checks, no camera or internet needed |
| `voices/` | the two offline Piper voices go here |

## Install (once, needs internet)
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m piper_tts.download_voices en_US-lessac-medium ar_JO-kareem-medium --download-dir voices
```
Python 3.10 to 3.13 works. The OCR models download by themselves on the first run. After that everything is offline.

## Run
```
.venv\Scripts\python awps_vision.py --source 0            webcam: SPACE = read, Q = quit
.venv\Scripts\python awps_vision.py --source photo.jpg    one photo
.venv\Scripts\python awps_vision.py --source photos       a folder of photos
```
Pictures (green = object, orange = text) and `results.json` are saved in `results/`.
Options: `--fast` (smaller text finder, for a slow laptop), `--no-voice`, `--auto 10` (reads every 10 s), `--size 1920x1080`.

## How the two models work together
1. The 4K frame is shrunk with INTER_AREA for the detector, and the boxes are mapped back to 4K.
2. A blurry frame (variance of the Laplacian below 60) is refused before any reading.
3. Text is found on a smaller copy, but every line is cut from the full 4K frame and then read.
4. Each text goes to the smallest object that contains at least 70% of it. Other text is said on its own.
5. Each object's text is put in reading order (right to left for Arabic) and checked. Mean confidence below 0.75 is never spoken.

SPACE starts the reading because the detector's `text` class (recall 0.515, precision 0.559) is below the report's 0.70
gate. When it sees text, the screen only suggests pressing SPACE.

## NVIDIA GPU for the OCR (optional)
The OCR uses the processor by default. For the graphics card, replace `paddlepaddle` with:
`pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/`.
RTX 50-series cards are not fully supported by that package on Windows (PaddleOCR install page), so stay on the processor there.

## Known limits
- One language per object: on a sign with both Arabic and English, only the more confident language is spoken.
- Curved or decorative text is often read wrongly.
- The BERT / AraBERT correction is left out: the notebook's own benchmark found it slightly harmful on scene text.
- The notebook's CER figures belong to the notebook. They were not measured again with this program.

## Use another OCR
Write a class with `read(frame)` that returns `{"ar": r, "en": r}`, where `r` has `rec_texts`, `rec_scores` and `rec_polys`
(4 points in full-frame pixels), and use it instead of `PaddleReader` in `main()`.
