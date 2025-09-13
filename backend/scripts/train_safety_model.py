#!/usr/bin/env python3
import argparse, json, os, time
import torch, torch.nn as nn
from transformers import ViTForImageClassification, ViTImageProcessor
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class MilitarySafetyDataset(Dataset):
    def __init__(self, image_dir, processor):
        self.samples = []
        self.proc = processor
        for label in ["military","civilian"]:
            d = os.path.join(image_dir, label)
            if not os.path.isdir(d): continue
            for n in os.listdir(d):
                if n.lower().endswith((".png",".jpg",".jpeg",".bmp",".webp")):
                    self.samples.append((os.path.join(d,n), 1 if label=="military" else 0))

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        p, y = self.samples[idx]
        img = Image.open(p).convert("RGB")
        x = self.proc(img, return_tensors="pt")["pixel_values"].squeeze(0)
        return x, y

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/safety_training")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--out", default="artifacts/safety_model")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=2,
        ignore_mismatched_sizes=True,
        id2label={0:"civilian",1:"military"},
        label2id={"civilian":0,"military":1}
    )
    proc = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

    ds = MilitarySafetyDataset(args.data_dir, proc)
    if len(ds) == 0:
        # dummy artifact (pipeline requirement)
        model.save_pretrained(args.out)
        proc.save_pretrained(args.out)
        with open(os.path.join(args.out,"train_logs.json"),"w") as f:
            json.dump({"status":"no-data-dummy-artifact"}, f)
        print("No data found; wrote dummy model.")
        return

    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=2, pin_memory=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    crit = nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        tl = 0.0
        for x, y in dl:
            x = x.to(device)
            y = torch.as_tensor(y, dtype=torch.long, device=device)
            opt.zero_grad()
            out = model(pixel_values=x, labels=y)
            loss = out.loss
            loss.backward()
            opt.step()
            tl += loss.item()
        print(f"epoch {ep+1}/{args.epochs} loss={tl/ max(1,len(dl)):.4f}")

    model.save_pretrained(args.out)
    proc.save_pretrained(args.out)
    with open("artifacts/train_logs.json","w") as f:
        json.dump({"epochs":args.epochs}, f)

if __name__ == "__main__":
    main()
