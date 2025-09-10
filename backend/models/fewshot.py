# models/fewshot.py
import os
import json
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple
from .encoders import get_image_encoder
from PIL import Image

DEFAULT_ROOT = os.getenv(
    "FEWSHOT_ROOT",
    os.path.join(os.path.dirname(__file__), "..", "data", "fewshot")
)


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


class FewShotManager:
    """
    Profiles are stored on disk:

      {root}/{profile}/
         config.json           # {"encoder":"clip","temperature":20.0,"threshold":0.25}
         protos.pt             # {"label": Tensor(D,)}
         exemplars.json        # {"label": ["abs/path1.jpg", ...], ...}
         adapters/linear.pt    # optional trained linear head

    Prototypes are averages of normalized embeddings.
    Exemplars are kept to allow on-demand adapter training.
    """
    def __init__(self, root: str = DEFAULT_ROOT):
        self.root = os.path.abspath(root)
        _ensure_dir(self.root)

    # -------- Paths helpers --------
    def _profile_dir(self, name: str) -> str:
        return os.path.join(self.root, name)

    def _config_path(self, name: str) -> str:
        return os.path.join(self._profile_dir(name), "config.json")

    def _protos_path(self, name: str) -> str:
        return os.path.join(self._profile_dir(name), "protos.pt")

    def _exemplars_path(self, name: str) -> str:
        return os.path.join(self._profile_dir(name), "exemplars.json")

    def _adapter_dir(self, name: str) -> str:
        return os.path.join(self._profile_dir(name), "adapters")

    # -------- CRUD profiles --------
    def list_profiles(self) -> List[str]:
        if not os.path.exists(self.root):
            return []
        return [d for d in os.listdir(self.root) if os.path.isdir(self._profile_dir(d))]

    def delete_profile(self, name: str):
        import shutil
        shutil.rmtree(self._profile_dir(name), ignore_errors=True)

    def create_profile(self, name: str, encoder: str = "clip", temperature: float = 20.0, threshold: float = 0.25):
        p = self._profile_dir(name)
        _ensure_dir(p)
        cfg = {"encoder": encoder, "temperature": float(temperature), "threshold": float(threshold)}
        with open(self._config_path(name), "w") as f:
            json.dump(cfg, f)
        torch.save({}, self._protos_path(name))
        if not os.path.exists(self._exemplars_path(name)):
            with open(self._exemplars_path(name), "w") as f:
                json.dump({}, f)
        _ensure_dir(self._adapter_dir(name))
        return True

    # -------- Load/save internals --------
    def _load_cfg(self, name: str) -> dict:
        with open(self._config_path(name), "r") as f:
            return json.load(f)

    def _save_protos(self, name: str, protos: Dict[str, torch.Tensor]):
        torch.save(protos, self._protos_path(name))

    def _load_protos(self, name: str) -> Dict[str, torch.Tensor]:
        path = self._protos_path(name)
        if not os.path.exists(path):
            return {}
        return torch.load(path, map_location="cpu")

    def _load_exemplars(self, name: str) -> Dict[str, List[str]]:
        p = self._exemplars_path(name)
        if not os.path.exists(p):
            return {}
        with open(p, "r") as f:
            return json.load(f)

    def _save_exemplars(self, name: str, mapping: Dict[str, List[str]]):
        with open(self._exemplars_path(name), "w") as f:
            json.dump(mapping, f, indent=2)

    # -------- Public API --------
    def add_exemplars(self, name: str, label: str, image_paths: List[str]):
        """Add exemplars, update prototypes."""
        cfg = self._load_cfg(name)
        enc = get_image_encoder(cfg["encoder"])
        embs = []
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            e = enc.embed_image_masked(img, mask_tensor=None)
            embs.append(e)
        if not embs:
            return False

        proto_new = torch.stack(embs, dim=0).mean(0)
        proto_new = F.normalize(proto_new, dim=-1)

        protos = self._load_protos(name)
        if label in protos:
            proto_new = F.normalize((protos[label] + proto_new) / 2.0, dim=-1)
        protos[label] = proto_new
        self._save_protos(name, protos)

        ex = self._load_exemplars(name)
        lst = ex.get(label, [])
        # store absolute paths
        for p in image_paths:
            ap = os.path.abspath(p)
            if ap not in lst:
                lst.append(ap)
        ex[label] = lst
        self._save_exemplars(name, ex)
        return True

    def get_profile(self, name: str) -> Tuple[dict, Dict[str, torch.Tensor]]:
        cfg = self._load_cfg(name)
        protos = self._load_protos(name)
        return cfg, protos

    def get_exemplar_map(self, name: str) -> Dict[str, List[str]]:
        return self._load_exemplars(name)

    @torch.no_grad()
    def classify_embedding(self, emb: torch.Tensor, cfg: dict, protos: Dict[str, torch.Tensor]):
        """
        emb: Tensor(D,) normalized
        returns: (label_or_None, probability, full_probs_dict)
        """
        if not protos:
            return None, 0.0, {}
        labels, mats = zip(*protos.items())
        P = torch.stack(mats, dim=0)  # [C, D]
        sims = torch.matmul(P, emb)   # [C]
        temp = float(cfg.get("temperature", 20.0))
        probs = torch.softmax(sims * temp, dim=0)
        top_p, top_i = probs.max(dim=0)
        thr = float(cfg.get("threshold", 0.25))
        if float(top_p) >= thr:
            return labels[int(top_i)], float(top_p), {labels[i]: float(probs[i]) for i in range(len(labels))}
        return None, float(top_p), {labels[i]: float(probs[i]) for i in range(len(labels))}

    # ----- Adapter orchestration (optional training) -----
    def train_adapter(self, name: str, epochs: int = 10, lr: float = 1e-3) -> bool:
        from .adapters import train_adapter as _train
        cfg = self._load_cfg(name)
        label_to_paths = self._load_exemplars(name)
        if not label_to_paths:
            return False
        profile_dir = self._profile_dir(name)
        return bool(_train(profile_dir, label_to_paths, encoder_name=cfg.get("encoder", "clip"), epochs=epochs, lr=lr))
