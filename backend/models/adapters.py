# models/adapters.py
import os
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .encoders import get_image_encoder


class LinearAdapter(nn.Module):
    """
    A tiny linear head over frozen encoder features.
    Uses cosine-ish similarity (normalize features & weights).
    """
    def __init__(self, in_dim: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # cosine-ish classifier: normalize both sides
        w = F.normalize(self.fc.weight, dim=-1)           # [C, D]
        x = F.normalize(x, dim=-1)                        # [B, D]
        return x @ w.T + self.fc.bias                     # [B, C]


def _abspath(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def train_adapter(
    profile_dir: str,
    label_to_paths: Dict[str, List[str]],
    encoder_name: str = "clip",
    epochs: int = 10,
    lr: float = 1e-3,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Optional[bool]:
    """
    Train a small linear head on top of frozen encoder features using the provided exemplars.

    Args:
        profile_dir: Directory for the few-shot profile; 'adapters/linear.pt' will be saved under it.
        label_to_paths: Dict[label] -> list of image paths (absolute or relative).
        encoder_name: Encoder to use ('clip' or ViT fallback via get_image_encoder).
        epochs: Number of optimization steps over the cached exemplar features.
        lr: Learning rate for AdamW.
        device: 'cuda' or 'cpu'. If None, auto-detects.
        verbose: If True, print progress & paths.

    Returns:
        True on success, None if no data / failed early. Raises if torch.save fails.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    profile_dir = _abspath(profile_dir)

    if verbose:
        print(f"[train_adapter] device       = {device}")
        print(f"[train_adapter] profile_dir  = {profile_dir}")
        print(f"[train_adapter] encoder_name = {encoder_name}")

    # Filter only labels with at least one path
    labels = sorted([lab for lab, paths in label_to_paths.items() if paths])
    if not labels:
        if verbose:
            print("[train_adapter] No labels with exemplars. Nothing to train.")
        return None

    if verbose:
        for lab in labels:
            print(f"[train_adapter] label '{lab}' → {len(label_to_paths.get(lab, []))} file(s)")

    # Load encoder
    enc = get_image_encoder(encoder_name, device=device)

    # Build feature/target tensors
    feats: List[torch.Tensor] = []
    targets: List[torch.Tensor] = []

    for yi, lab in enumerate(labels):
        for p in label_to_paths[lab]:
            try:
                img = Image.open(p).convert("RGB")
            except Exception as ex:
                if verbose:
                    print(f"[train_adapter] Failed to open image: {p} ({ex})")
                continue
            try:
                feat = enc.embed_image_masked(img, mask_tensor=None).to(device)  # (D,)
            except Exception as ex:
                if verbose:
                    print(f"[train_adapter] Failed to encode image: {p} ({ex})")
                continue
            feats.append(feat)
            targets.append(torch.tensor(yi, device=device, dtype=torch.long))

    if not feats:
        if verbose:
            print("[train_adapter] No features extracted. Check image paths/permissions.")
        return None

    X = torch.stack(feats, 0)  # [N, D]
    Y = torch.stack(targets, 0)  # [N]

    if verbose:
        print(f"[train_adapter] Feature matrix: {tuple(X.shape)}  (N,D)  |  classes: {len(labels)}")

    model = LinearAdapter(in_dim=X.shape[1], num_classes=len(labels)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    epochs = max(1, int(epochs))
    for ep in range(1, epochs + 1):
        opt.zero_grad(set_to_none=True)
        logits = model(X)
        loss = F.cross_entropy(logits, Y)
        loss.backward()
        opt.step()
        if verbose and (ep == 1 or ep == epochs or ep % max(1, epochs // 5) == 0):
            with torch.no_grad():
                pred = torch.argmax(logits, dim=-1)
                acc = (pred == Y).float().mean().item()
            print(f"[train_adapter] epoch {ep:>3}/{epochs}  loss={loss.item():.4f}  acc={acc:.3f}")

    # Ensure adapters directory exists
    adapters_dir = os.path.join(profile_dir, "adapters")
    os.makedirs(adapters_dir, exist_ok=True)

    # Save CPU-safe checkpoint (more portable)
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    ckpt = {"state": state_cpu, "labels": labels, "in_dim": int(X.shape[1])}
    save_path = _abspath(os.path.join(adapters_dir, "linear.pt"))

    if verbose:
        print(f"[train_adapter] Saving to: {save_path}")

    try:
        torch.save(ckpt, save_path)
    except Exception as e:
        print(f"[train_adapter] torch.save failed at {save_path}: {repr(e)}")
        raise

    if not os.path.exists(save_path):
        print(f"[train_adapter] WARNING: save reported success but file not found at {save_path}")
        return None

    if verbose:
        print(f"[train_adapter] Saved adapter to: {save_path}")
    return True


def load_adapter(
    profile_dir: str,
    device: Optional[str] = None,
    strict: bool = True,
    verbose: bool = True,
) -> Tuple[Optional[LinearAdapter], Optional[List[str]]]:
    """
    Load a previously trained linear adapter.

    Args:
        profile_dir: Profile directory that contains 'adapters/linear.pt'.
        device: 'cuda' or 'cpu'. If None, auto-detects.
        strict: Passed to state_dict load (kept for future extensibility).
        verbose: If True, prints what it loads.

    Returns:
        (head, labels) on success, (None, None) if file missing.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    profile_dir = _abspath(profile_dir)
    path = _abspath(os.path.join(profile_dir, "adapters", "linear.pt"))

    if not os.path.exists(path):
        if verbose:
            print(f"[load_adapter] Not found: {path}")
        return None, None

    if verbose:
        print(f"[load_adapter] Loading from: {path}  (device={device})")

    ckpt = torch.load(path, map_location=device)
    labels: List[str] = list(ckpt.get("labels", []))
    in_dim: int = int(ckpt.get("in_dim", 0))
    state = ckpt.get("state", {})

    if not labels or not in_dim or not state:
        raise RuntimeError(f"[load_adapter] Invalid checkpoint structure at {path}")

    head = LinearAdapter(in_dim, len(labels)).to(device)
    # state is already CPU tensors; loading to the current device is fine
    missing, unexpected = head.load_state_dict(state, strict=strict)
    if verbose and (missing or unexpected):
        print(f"[load_adapter] load_state_dict → missing={missing}  unexpected={unexpected}")

    head.eval()
    if verbose:
        print(f"[load_adapter] Loaded classes: {labels}")
    return head, labels
