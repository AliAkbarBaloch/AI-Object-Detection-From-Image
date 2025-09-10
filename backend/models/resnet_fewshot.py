# models/resnet_fewshot.py
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
# resnet_fewshot.py
from .fewshot import DEFAULT_ROOT as FEWSHOT_ROOT


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _profile_dir(name: str) -> str:
    return os.path.join(FEWSHOT_ROOT, name)

def _checkpoint_path(name: str) -> str:
    # Trainer saves under adapters/resnet50_fewshot.pt
    return os.path.join(_profile_dir(name), "adapters", "resnet50_fewshot.pt")

@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 1e-3
    batch_size: int = 16
    weight_decay: float = 1e-4
    unfreeze_last_block: bool = False
    num_workers: int = 0  # >0 okay on Linux

class ExemplarDataset(Dataset):
    def __init__(self, label_to_paths: Dict[str, List[str]], image_size: int = 224):
        self.items: List[Tuple[str, str]] = []
        for lab, paths in (label_to_paths or {}).items():
            for p in (paths or []):
                self.items.append((p, lab))
        self.classes = sorted({lab for _, lab in self.items})
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        mean, std = _imagenet_mean_std()
        self.tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx: int):
        path, lab = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.tf(img), self.class_to_idx[lab]

def build_resnet(num_classes: int, unfreeze_last_block: bool = False) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    for p in model.parameters():
        p.requires_grad = False
    if unfreeze_last_block:
        for p in model.layer4.parameters():
            p.requires_grad = True
    in_dim = model.fc.in_features
    model.fc = nn.Linear(in_dim, num_classes)
    return model

def train_resnet_head(profile_name: str, label_to_paths: Dict[str, List[str]], cfg: TrainConfig) -> Optional[Dict]:
    """Optional trainer (used if you call this module directly)."""
    prof_dir = _profile_dir(profile_name)
    os.makedirs(os.path.join(prof_dir, "adapters"), exist_ok=True)

    ds = ExemplarDataset(label_to_paths)
    if len(ds) == 0 or len(ds.classes) < 2:
        return None  # need 2+ classes and images

    model = build_resnet(num_classes=len(ds.classes), unfreeze_last_block=cfg.unfreeze_last_block).to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    model.train()
    for ep in range(1, cfg.epochs + 1):
        total, correct, loss_sum, n = 0, 0, 0.0, 0
        for x, y in loader:
            x = x.to(DEVICE); y = y.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            with torch.no_grad():
                pred = torch.argmax(logits, dim=-1)
                total += y.numel()
                correct += (pred == y).sum().item()
                loss_sum += float(loss) * y.numel()
                n += y.numel()
        acc = correct / max(1, total)
        print(f"[train_resnet_head] epoch {ep}/{cfg.epochs} loss={loss_sum/max(1,n):.4f} acc={acc:.3f}")

    # Save with BOTH key styles for compatibility
    state = model.state_dict()
    ckpt = {
        "state": state,                # FewShotManager format
        "labels": ds.classes,          # FewShotManager format
        "state_dict": state,           # local/trainer format
        "classes": ds.classes,         # local/trainer format
        "cfg": dict(cfg.__dict__),
        "unfreeze_last_block": cfg.unfreeze_last_block,
    }
    torch.save(ckpt, _checkpoint_path(profile_name))
    return ckpt

def has_checkpoint(profile_name: str) -> bool:
    path = _checkpoint_path((profile_name or "").strip())
    return os.path.exists(path)

class ResNetFewShotInfer:
    def __init__(self, profile_name: str, device: Optional[str] = None):
        profile = (profile_name or "").strip()
        self.profile_name = profile
        self.device = device or DEVICE
        self.ckpt_path = _checkpoint_path(profile)
        if not os.path.exists(self.ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {self.ckpt_path}")

        ckpt = torch.load(self.ckpt_path, map_location=self.device)

        # Accept either format
        labels = ckpt.get("labels") or ckpt.get("classes")
        if labels is None:
            raise KeyError(f"Checkpoint missing labels/classes: {self.ckpt_path}")
        self.classes = list(labels)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        state = ckpt.get("state") or ckpt.get("state_dict")
        if state is None:
            raise KeyError(f"Checkpoint missing state/state_dict: {self.ckpt_path}")

        self.model = build_resnet(
            num_classes=len(self.classes),
            unfreeze_last_block=bool(ckpt.get("unfreeze_last_block", False)),
        )
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)
        mean, std = _imagenet_mean_std()
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

def _imagenet_mean_std():
    """Return ImageNet mean/std robustly across torchvision versions.
    Falls back to the canonical constants if weights.meta is unavailable.
    """
    try:
        weights = ResNet50_Weights.IMAGENET1K_V2
        meta = getattr(weights, "meta", None) or {}
        mean = meta.get("mean") or [0.485, 0.456, 0.406]
        std = meta.get("std") or [0.229, 0.224, 0.225]
        # Some versions may return tuples; ensure list/tuple accepted by Normalize
        return mean, std
    except Exception:
        return [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

    @torch.no_grad()
    def predict_proba(self, pil_images: List[Image.Image]) -> torch.Tensor:
        if not pil_images:
            return torch.empty(0, len(self.classes))
        batch = torch.stack([self.tf(img.convert("RGB")) for img in pil_images], dim=0).to(self.device)
        logits = self.model(batch)
        return torch.softmax(logits, dim=-1).cpu()

    @torch.no_grad()
    def predict_labels(self, pil_images: List[Image.Image]) -> List[Tuple[str, float]]:
        probs = self.predict_proba(pil_images)
        if probs.numel() == 0:
            return []
        conf, idx = torch.max(probs, dim=-1)
        return [(self.classes[int(i)], float(c)) for i, c in zip(idx, conf)]
