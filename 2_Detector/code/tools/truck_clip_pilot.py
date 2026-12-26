"""Phase 2b truck/car pilot (D60): CLIP crop classifier for the classes.yaml rule
(car = car/taxi/SUV/van/minivan; truck = pickup/lorry/trailer).

    <awps venv>/python -m tools.truck_clip_pilot --pilot C:/AWPS_cache/phase2b/pilot --device 0

Crops: tools/pilot_sample.py `truck` - 150 car-like + 150 truck-like COCO train boxes with an LVIS
fine label (IoU >= 0.7; COCO/LVIS disagreements first) = labelled set, and 200 COCO truck boxes
without an LVIS match (the relabel candidates). CLIP ViT-L/14, prompt ensemble per side, crop +10%
margin. Reports accuracy overall / at p >= 0.8 (coverage), on the disagreement subset, COCO's own
label accuracy on the same crops, and the predicted car share of the unmatched trucks.
Writes reports/pseudo/truck_pilot/truck_pilot.{md,json} and <pilot>/truck_clip_preds.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

PROMPTS = {"car": ["a car", "a sedan", "a taxi", "an SUV", "a van", "a minivan", "a jeep", "a police car"],
           "truck": ["a pickup truck", "a lorry", "a box truck", "a semi truck", "a trailer truck",
                     "a dump truck", "a garbage truck", "a tow truck"]}
THR = 0.8


def crop(path: str, b, margin=0.1):
    im = Image.open(path).convert("RGB")
    w, h = b[2] - b[0], b[3] - b[1]
    return im.crop((max(0, b[0] - margin * w), max(0, b[1] - margin * h),
                    min(im.width, b[2] + margin * w), min(im.height, b[3] + margin * h)))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", type=Path, default=Path("reports/pseudo/truck_pilot"))
    a = ap.parse_args(argv)
    import torch
    from transformers import CLIPModel, CLIPProcessor

    s = json.loads((a.pilot / "sample.json").read_text(encoding="utf-8"))["truck"]
    dev = f"cuda:{a.device}"
    name = "openai/clip-vit-large-patch14"
    model = CLIPModel.from_pretrained(name).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(name)
    texts = [f"a photo of {p}." for k in ("car", "truck") for p in PROMPTS[k]]
    n_car = len(PROMPTS["car"])
    with torch.no_grad():
        t = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True).to(dev))
        t = t / t.norm(dim=-1, keepdim=True)
    rows = []
    for group, lst in s.items():
        for r in lst:
            p = a.pilot / r["file"]
            if not p.exists():
                continue
            with torch.no_grad():
                f = model.get_image_features(**proc(images=crop(str(p), r["box"]), return_tensors="pt").to(dev))
                f = f / f.norm(dim=-1, keepdim=True)
                prob = (model.logit_scale.exp() * f @ t.T).softmax(-1)[0]
            pc = float(prob[:n_car].sum())
            rows.append({**r, "group": group, "p_car": round(pc, 4),
                         "pred": "car" if pc >= 0.5 else "truck", "conf": round(max(pc, 1 - pc), 4)})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.pilot / "truck_clip_preds.json").write_text(json.dumps(rows))

    def acc(sub, thr=0.0):
        sel = [r for r in sub if r["conf"] >= thr]
        ok = sum(r["pred"] == r["group"] for r in sel)
        return {"n": len(sub), "covered": len(sel), "acc": round(ok / len(sel), 3) if sel else None}

    lab = [r for r in rows if r["group"] in ("car", "truck")]
    dis = [r for r in lab if r["coco"] != r["group"]]
    agree = [r for r in lab if r["coco"] == r["group"]]
    um = [r for r in rows if r["group"] == "unmatched"]
    res = {"labelled_all": acc(lab), f"labelled_p>={THR}": acc(lab, THR),
           "disagreements_all": acc(dis), f"disagreements_p>={THR}": acc(dis, THR),
           "agreements_all": acc(agree), f"agreements_p>={THR}": acc(agree, THR),
           "coco_label_acc_on_labelled": round(sum(r["coco"] == r["group"] for r in lab) / max(1, len(lab)), 3),
           "per_side": {g: acc([r for r in lab if r["group"] == g], THR) for g in ("car", "truck")},
           "unmatched_trucks": {"n": len(um),
                                f"pred_car_p>={THR}": sum(r["pred"] == "car" and r["conf"] >= THR for r in um),
                                f"pred_truck_p>={THR}": sum(r["pred"] == "truck" and r["conf"] >= THR for r in um),
                                "uncertain": sum(r["conf"] < THR for r in um)}}
    (a.out / "truck_pilot.json").write_text(json.dumps(res, indent=1))
    u = res["unmatched_trucks"]
    L = ["# truck/car CLIP pilot (COCO train crops, laptop GPU, 0 CU)", "",
         "Truth = LVIS fine label matched at IoU >= 0.7, mapped by the classes.yaml rule. "
         f"Relabel only when CLIP agrees with p >= {THR}.", "",
         "| subset | crops | all: acc | p >= 0.8: covered | p >= 0.8: acc |", "|---|---:|---:|---:|---:|"]
    for k in ("labelled", "disagreements", "agreements"):
        A, B = res[f"{k}_all"], res[f"{k}_p>={THR}"]
        L.append(f"| {k} | {A['n']} | {A['acc']} | {B['covered']} | {B['acc']} |")
    for g, v in res["per_side"].items():
        L.append(f"| truth = {g} | {v['n']} | - | {v['covered']} | {v['acc']} |")
    L += ["", f"COCO's own label is right on {res['coco_label_acc_on_labelled']:.0%} of the labelled crops "
          "(sample is disagreement-heavy by design).", "",
          f"Unmatched COCO trucks ({u['n']} sampled of the train pool): CLIP car p >= {THR}: {u[f'pred_car_p>={THR}']}, "
          f"truck p >= {THR}: {u[f'pred_truck_p>={THR}']}, uncertain: {u['uncertain']}."]
    (a.out / "truck_pilot.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
