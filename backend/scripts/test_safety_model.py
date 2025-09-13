#!/usr/bin/env python3
import argparse, json, os, torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

def score_dir(model, proc, device, d):
    if not os.path.isdir(d): return None
    probs = []
    for n in os.listdir(d):
        p = os.path.join(d,n)
        try:
            x = proc(Image.open(p).convert("RGB"), return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**x).logits
                prob = torch.softmax(logits, dim=-1)[0,1].item()
            probs.append(prob)
        except Exception:
            pass
    if not probs: return None
    return float(sum(probs)/len(probs))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="artifacts/safety_model")
    ap.add_argument("--eval_dir", default="data/safety_eval")
    ap.add_argument("--out", default="artifacts/metrics.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ViTForImageClassification.from_pretrained(args.model_dir).to(device).eval()
    proc = ViTImageProcessor.from_pretrained(args.model_dir)

    pos = score_dir(model, proc, device, os.path.join(args.eval_dir, "military"))
    neg = score_dir(model, proc, device, os.path.join(args.eval_dir, "civilian"))
    metrics = {"pos_mean_prob": pos, "neg_mean_prob": neg, "separation": (None if pos is None or neg is None else (pos-neg))}
    os.makedirs("artifacts", exist_ok=True)
    with open(args.out, "w") as f: json.dump(metrics, f)
    print(metrics)

if __name__ == "__main__":
    main()
