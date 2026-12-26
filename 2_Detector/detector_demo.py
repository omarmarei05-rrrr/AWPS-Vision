"""AWPS-Vision - object detector, laptop demo (Image Processing course).

Runs the trained YOLO26n detector (best.pt, version v3, 47 classes) on the
EMEET C960 4K webcam, a video file or a single image.

  python awps_vision_detector_demo.py --source 0            # webcam index 0
  python awps_vision_detector_demo.py --source street.jpg   # one image
  python awps_vision_detector_demo.py --source 0 --all      # draw all 47 classes

Needs: pip install ultralytics opencv-python   (PyTorch with CUDA for the GPU)

Image-processing steps (same as described in the report):
  1. Capture 3840x2160 MJPEG frames (the newest frame is kept).
  2. Anti-aliased down-scale (INTER_AREA) of the 4K frame to 1920x1080.
  3. Letterbox to 640x640 inside Ultralytics (aspect kept, grey padding).
  4. YOLO26n inference on the GPU (FP16 when CUDA is present).
  5. Per-class confidence thresholds chosen on the validation set.
  6. Boxes mapped back to the full 4K frame, so a crop for OCR can be cut
     from the full-resolution image.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent

# Per-class thresholds from the validation set (recall-first for hazards,
# best F1 for the rest). Classes not listed here are not drawn unless --all.
THRESHOLDS = {
    "person": 0.12, "car": 0.28, "bus": 0.20, "truck": 0.11, "motorcycle": 0.15,
    "bicycle": 0.16, "tuk_tuk": 0.25, "dog": 0.17, "stairs": 0.105, "pole": 0.695,
    "barrier": 0.215, "door": 0.055, "crosswalk": 0.135, "traffic_light": 0.135,
    "bench": 0.24, "chair": 0.145, "sofa": 0.31, "bed": 0.36, "trash_bin": 0.295,
    "fire_hydrant": 0.50, "cat": 0.55, "toilet": 0.575, "sink": 0.255,
    "refrigerator": 0.54, "microwave": 0.405, "tv": 0.265, "laptop": 0.35,
    "keyboard": 0.435, "clock": 0.325, "banknote": 0.105,
}
DEFAULT_CONF = 0.25          # used for every class with --all
SCENE_SIZE = (1920, 1080)    # down-scaled frame fed to the detector


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)          # DirectShow on Windows
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                   # keep only the newest frame
    return cap


def detect(model, frame_4k, show_all: bool, half: bool):
    """Return [(class, conf, (x1, y1, x2, y2) in full-resolution pixels)]."""
    h, w = frame_4k.shape[:2]
    scene = cv2.resize(frame_4k, SCENE_SIZE, interpolation=cv2.INTER_AREA)
    sx, sy = w / SCENE_SIZE[0], h / SCENE_SIZE[1]
    res = model.predict(scene, imgsz=640, conf=0.05, iou=0.7, half=half, verbose=False)[0]
    out = []
    for box, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
        name = model.names[int(k)]
        thr = DEFAULT_CONF if show_all else THRESHOLDS.get(name)
        if thr is None or c < thr:
            continue
        x1, y1, x2, y2 = box
        out.append((name, c, (int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy))))
    return out


def draw(frame, dets, fps=None):
    for name, c, (x1, y1, x2, y2) in dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 4)
        cv2.putText(frame, f"{name} {c:.2f}", (x1, max(30, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 200, 0), 3)
    if fps is not None:
        cv2.putText(frame, f"{fps:.1f} FPS", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(HERE / "model" / "best.pt"))
    ap.add_argument("--source", default="0", help="webcam index, video file or image")
    ap.add_argument("--all", action="store_true", help="draw all 47 classes at conf 0.25")
    a = ap.parse_args()

    model = YOLO(a.weights)
    import torch
    half = torch.cuda.is_available()

    src = Path(a.source)
    if src.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
        img = cv2.imread(str(src))
        dets = detect(model, img, a.all, half)
        for d in dets:
            print(f"{d[0]:<14} {d[1]:.2f}  box {d[2]}")
        out = src.with_name(src.stem + "_detected.jpg")
        cv2.imwrite(str(out), draw(img, dets))
        print("saved", out)
        return

    cap = open_camera(int(a.source)) if a.source.isdigit() else cv2.VideoCapture(a.source)
    t_prev = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = detect(model, frame, a.all, half)
        now = time.perf_counter(); fps = 1.0 / max(now - t_prev, 1e-6); t_prev = now
        view = cv2.resize(draw(frame, dets, fps), (1280, 720), interpolation=cv2.INTER_AREA)
        cv2.imshow("AWPS-Vision detector (q to quit)", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
