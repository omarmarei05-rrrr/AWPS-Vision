"""Runs in the awps-ocr venv. Loads the notebook's PaddleOCR engines once, then answers requests on stdin:
a JSON line {id, size, max_side, prefer} followed by `size` bytes of PNG -> one JSON line with both engines' raw results."""
import json
import os
import sys
import time

out = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)                                  # Paddle prints to stdout: keep the reply channel clean
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from paddleocr import PaddleOCR  # noqa: E402

# same engines as the notebook; oneDNN off because paddlepaddle 3.3.1 crashes with it on this laptop
engines = {k: PaddleOCR(lang=k, use_doc_orientation_classify=False, use_doc_unwarping=False,
                        use_textline_orientation=False, enable_mkldnn=False, cpu_threads=8) for k in ("en", "ar")}


def reply(d):
    out.write(json.dumps(d, ensure_ascii=False) + "\n")
    out.flush()


def run(lang, img, max_side, res):
    kw = {"text_det_limit_side_len": max_side, "text_det_limit_type": "max"} if max_side else {}
    try:
        r = engines[lang].predict(img, **kw)[0]
        res[lang] = {"rec_texts": list(r["rec_texts"]), "rec_scores": [float(s) for s in r["rec_scores"]],
                     "rec_polys": [np.asarray(p).tolist() for p in r["rec_polys"]]}
    except Exception as e:
        res["error"] = f"{lang}: {type(e).__name__}: {e}"


reply({"ready": True})
while True:
    line = sys.stdin.buffer.readline()
    if not line:
        break
    q = json.loads(line)
    img = cv2.imdecode(np.frombuffer(sys.stdin.buffer.read(q["size"]), np.uint8), cv2.IMREAD_COLOR)
    t, res = time.time(), {}
    for k in engines:                          # one after the other: running both at once crashed Paddle
        run(k, img, q["max_side"], res)
        s = [x for x in res.get(k, {}).get("rec_scores", []) if x >= 0.5]
        if k == "en" and q["prefer"] and s and np.mean(s) >= q["prefer"]:
            break                              # confident English: skip the slower Arabic pass (live mode)
    err = res.pop("error", None)
    reply({"id": q["id"], "ms": round((time.time() - t) * 1000), "error": err, "results": res})
