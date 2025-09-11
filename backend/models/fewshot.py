# models/fewshot.py
import os
import json
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
import torchvision.models as tvm
from PIL import Image


DEFAULT_ROOT = os.getenv(
    "FEWSHOT_ROOT",
    os.path.join(os.path.dirname(__file__), "..", "data", "fewshot")
)


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


class FewShotManager:
    """
    Lightweight manager for few-shot profiles.

    On disk layout:
      {root}/{profile}/
         config.json          # minimal settings (future-proof)
         exemplars.json       # {"label": ["/abs/path/img1.jpg", ...], ...}
         adapters/
           └─ resnet50_fewshot.pt  # saved head (and optionally last block) weights
    """
    def __init__(self, root: str = DEFAULT_ROOT):
        self.root = os.path.abspath(root)
        _ensure_dir(self.root)

    # -------- Path helpers --------
    def _profile_dir(self, name: str) -> str:
        return os.path.join(self.root, name)

    def _config_path(self, name: str) -> str:
        return os.path.join(self._profile_dir(name), "config.json")

    def _exemplars_path(self, name: str) -> str:
        return os.path.join(self._profile_dir(name), "exemplars.json")

    def _adapter_dir(self, name: str) -> str:
        return os.path.join(self._profile_dir(name), "adapters")

    def _ckpt_path(self, name: str) -> str:
        return os.path.join(self._adapter_dir(name), "resnet50_fewshot.pt")

    # -------- CRUD profiles --------
    def list_profiles(self) -> List[str]:
        if not os.path.exists(self.root):
            return []
        return sorted([d for d in os.listdir(self.root)
                       if os.path.isdir(self._profile_dir(d))])

    def create_profile(self, name: str) -> bool:
        pdir = self._profile_dir(name)
        _ensure_dir(pdir)
        # minimal config; extend later if you add knobs
        cfg = {"version": 1}
        with open(self._config_path(name), "w") as f:
            json.dump(cfg, f)
        if not os.path.exists(self._exemplars_path(name)):
            with open(self._exemplars_path(name), "w") as f:
                json.dump({}, f)
        _ensure_dir(self._adapter_dir(name))
        return True

    def delete_profile(self, name: str) -> None:
        import shutil
        shutil.rmtree(self._profile_dir(name), ignore_errors=True)

    # -------- Exemplars I/O --------
    def _load_exemplars(self, name: str) -> Dict[str, List[str]]:
        p = self._exemplars_path(name)
        if not os.path.exists(p):
            return {}
        with open(p, "r") as f:
            return json.load(f)

    def _save_exemplars(self, name: str, mapping: Dict[str, List[str]]) -> None:
        with open(self._exemplars_path(name), "w") as f:
            json.dump(mapping, f, indent=2)

    def add_exemplars(self, name: str, label: str, image_paths: List[str]) -> bool:
        """
        Store absolute exemplar paths under the label.
        """
        mapping = self._load_exemplars(name)
        cur = set(mapping.get(label, []))
        for p in image_paths:
            ap = os.path.abspath(p)
            if os.path.isfile(ap):
                cur.add(ap)
        mapping[label] = sorted(cur)
        self._save_exemplars(name, mapping)
        return True

    def get_exemplar_map(self, name: str) -> Dict[str, List[str]]:
        return self._load_exemplars(name)

    # -------- Checkpoint presence --------
    def has_resnet_checkpoint(self, name: str) -> bool:
        return os.path.exists(self._ckpt_path(name))

    # -------- ResNet-50 few-shot finetuning --------
    def train_resnet(
        self,
        name: str,
        epochs: int = 10,
        lr: float = 1e-3,
        batch_size: int = 16,
        weight_decay: float = 1e-4,
        unfreeze_last_block: bool = False,
        device: Optional[str] = None,
    ) -> dict:
        """
        Fine-tunes a ResNet-50 classifier on exemplars of this profile.
        Saves weights+labels to: {root}/{name}/adapters/resnet50_fewshot.pt

        Returns a payload with training stats & save path.
        """
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # 1) Load exemplars for this profile
        ex = self._load_exemplars(name)  # {label: [abs paths]}
        if not ex or not any(ex.values()):
            raise RuntimeError(f"No exemplars found for profile '{name}'. Add images before training.")

        # Flatten and validate
        items = []
        labels = sorted([k for k, v in ex.items() if v])
        if len(labels) < 2:
            raise RuntimeError(
                f"Need at least 2 labels to train a classifier; found {len(labels)} in '{name}'."
            )

        label_to_idx = {lab: i for i, lab in enumerate(labels)}
        for lab, paths in ex.items():
            for p in (paths or []):
                if os.path.exists(p):
                    items.append((p, label_to_idx[lab]))

        if len(items) < len(labels):
            raise RuntimeError("Not enough images to cover all classes.")

        # 2) Tiny dataset wrapper
        class ImgDS(Dataset):
            def __init__(self, samples, train=True):
                mean = [0.485, 0.456, 0.406]
                std  = [0.229, 0.224, 0.225]
                base = [
                    T.Resize(256),
                    T.CenterCrop(224),
                    T.ToTensor(),
                    T.Normalize(mean, std)
                ]
                augm = [
                    T.Resize(256),
                    T.RandomResizedCrop(224, scale=(0.8, 1.0)),
                    T.RandomHorizontalFlip(),
                    T.ToTensor(),
                    T.Normalize(mean, std)
                ]
                self.samples = samples
                self.tf = T.Compose(augm if train else base)

            def __len__(self):
                return len(self.samples)

            def __getitem__(self, i):
                p, y = self.samples[i]
                img = Image.open(p).convert("RGB")
                return self.tf(img), y

        # 3) Split train/val
        n_total = len(items)
        n_val = max(1, int(0.2 * n_total))
        n_train = n_total - n_val
        train_set, val_set = random_split(items, [n_train, n_val])
        ds_train = ImgDS(train_set, train=True)
        ds_val   = ImgDS(val_set,   train=False)
        dl_train = DataLoader(ds_train, batch_size=int(batch_size), shuffle=True,  num_workers=0)
        dl_val   = DataLoader(ds_val,   batch_size=int(batch_size), shuffle=False, num_workers=0)

        # 4) Model: ResNet-50 with ImageNet weights
        model = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        in_dim = model.fc.in_features
        model.fc = nn.Linear(in_dim, len(labels))  # replace head
        model.to(device)

        # Freeze everything by default; unfreeze last block optionally
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        if unfreeze_last_block:
            for p in model.layer4.parameters():
                p.requires_grad = True

        # Optimizer / loss
        params = [p for p in model.parameters() if p.requires_grad]
        opt = optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
        crit = nn.CrossEntropyLoss()

        # 5) Train loop (track best val loss)
        best_val = float("inf")
        best_state = None
        history = {"train_loss": [], "val_loss": []}

        for ep in range(1, max(1, int(epochs)) + 1):
            # train
            model.train()
            loss_sum, n = 0.0, 0
            for x, y in dl_train:
                x = x.to(device)
                y = torch.as_tensor(y, device=device, dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = crit(logits, y)
                loss.backward()
                opt.step()
                bs = y.shape[0]
                loss_sum += float(loss.item()) * bs
                n += bs
            train_loss = loss_sum / max(1, n)

            # val
            model.eval()
            vloss_sum, vn = 0.0, 0
            with torch.no_grad():
                for x, y in dl_val:
                    x = x.to(device)
                    y = torch.as_tensor(y, device=device, dtype=torch.long)
                    logits = model(x)
                    loss = crit(logits, y)
                    bs = y.shape[0]
                    vloss_sum += float(loss.item()) * bs
                    vn += bs
            val_loss = vloss_sum / max(1, vn)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        if best_state is None:
            # fallback to final state
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        # 6) Save checkpoint (cpu-safe tensors)
        save_dir = self._adapter_dir(name)
        _ensure_dir(save_dir)
        save_path = self._ckpt_path(name)
        torch.save({"state": best_state, "labels": labels}, save_path)

        return {
            "ok": True,
            "saved_to": os.path.abspath(save_path),
            "labels": labels,
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "unfreeze_last_block": bool(unfreeze_last_block),
            "history": history,
            "val_loss": float(best_val),
            "num_images": n_total,
            "num_classes": len(labels),
        }
