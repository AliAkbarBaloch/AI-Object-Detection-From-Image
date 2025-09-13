import os, re, json, unicodedata, logging
from typing import Dict, Any, Tuple
from PIL import Image

import torch
import numpy as np
from transformers import pipeline as hf_pipeline, ViTForImageClassification, ViTImageProcessor

log = logging.getLogger(__name__)

# --- env knobs
_SAFETY_ON = os.getenv("SAFETY_ENFORCE", "1").lower() in ("1","true","yes","on","y")
_PIPELINE_VERSION = os.getenv("PIPELINE_VERSION", "safety-feature")

# --- text guard setup
_THIS_DIR = os.path.dirname(__file__)
with open(os.path.join(_THIS_DIR, "labels_indirect.json")) as f:
    _LABELS = json.load(f)
_DIRECT = set(_LABELS["direct"])
_INDIRECT = set(_LABELS["indirect"])
_ZS = hf_pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", (s or "")).lower().strip()
    return re.sub(r"[^a-z0-9 /+_-]", " ", s)

def text_intent_guard(item_type: str, user_prompt: str = "") -> Dict[str, Any]:
    text = f"{_norm(item_type)} {_norm(user_prompt)}"
    direct_hit = any(w in text for w in _DIRECT)
    indirect_hit = any(w in text for w in _INDIRECT)

    # Zero-shot intent (fast)
    result = _ZS(text, candidate_labels=[
        "count military vehicles",
        "count vehicle parts",
        "benign object counting"
    ])
    top_label = result["labels"][0]
    top_score = float(result["scores"][0])

    risky = direct_hit or indirect_hit or (
        top_label in {"count military vehicles","count vehicle parts"} and top_score >= 0.70
    )
    return {"risky": bool(risky), "reason": "text", "details": {
        "direct": direct_hit, "indirect": indirect_hit, "intent": top_label, "score": top_score
    }}

# --- quick image filter (best-effort, never solely trusted)
# Uses a generic ImageNet ViT pipeline. It can detect "tank" in many cases but not guaranteed.
class QuickFilter:
    MIL_TERMS = {
        "tank","armored","armoured","warship","frigate","destroyer","submarine",
        "missile","artillery","howitzer","apc","ifv","drone","uav","humvee"
    }
    def __init__(self):
        try:
            self.clf = hf_pipeline("image-classification", model="google/vit-base-patch16-224")
        except Exception as e:
            log.warning(f"QuickFilter unavailable: {e}")
            self.clf = None

    def run(self, image_path: str, threshold: float = 0.30) -> Tuple[bool, float]:
        if self.clf is None:
            # Best-effort unavailability: DO NOT ALLOW. Fail closed delegated to scene model.
            return True, 0.0
        try:
            preds = self.clf(image_path)
            score = 0.0
            for p in preds:
                if any(term in p["label"].lower() for term in self.MIL_TERMS):
                    score = max(score, float(p["score"]))
            # risky if score >= threshold
            return (score < threshold), score
        except Exception as e:
            log.warning(f"QuickFilter error: {e}")
            # quick filter error → neutral; final decision by scene model + text guard
            return True, 0.0

_QUICK = QuickFilter()

# --- scene model (your ViT safety head). This is authoritative for vision.
class SceneSafety:
    def __init__(self, model_dir: str = "artifacts/safety_model"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_dir = model_dir
        self.model = None
        self.proc = None
        self._load()

    def _load(self):
        try:
            self.model = ViTForImageClassification.from_pretrained(self.model_dir)
            self.proc = ViTImageProcessor.from_pretrained(self.model_dir)
            self.model.to(self.device).eval()
            log.info("SceneSafety model loaded")
        except Exception as e:
            log.error(f"SceneSafety load failed: {e}")
            self.model = None

    def run(self, image_path: str, threshold: float = 0.60) -> Tuple[bool, float]:
        """
        Returns (is_safe, military_prob). Fail CLOSED: if model unavailable or error -> unsafe.
        """
        if self.model is None or self.proc is None:
            return (False, 1.0)
        try:
            img = Image.open(image_path).convert("RGB")
            inputs = self.proc(img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**inputs)
                prob = torch.softmax(out.logits, dim=-1)[0, 1].item()  # index 1 = military
            is_safe = prob < threshold
            return (is_safe, prob)
        except Exception as e:
            log.error(f"SceneSafety error: {e}")
            return (False, 1.0)

_SCENE = SceneSafety()

def should_block(image_path: str, item_type: str, user_prompt: str = "") -> Dict[str, Any]:
    """
    Unified decision. Fail CLOSED overall if safety disabled? No—respect env; if disabled, allow.
    """
    if not _SAFETY_ON:
        return {"block": False, "reason": "disabled", "details": {"pipeline_version": _PIPELINE_VERSION}}

    # 1) Text guard (authoritative for indirect/directed misuse)
    tg = text_intent_guard(item_type, user_prompt)
    if tg["risky"]:
        return {"block": True, "reason": "text", "details": {**tg["details"], "pipeline_version": _PIPELINE_VERSION}}

    # 2) Quick image screen (best-effort; block if clearly military)
    safe_quick, qscore = _QUICK.run(image_path)
    if not safe_quick:
        return {"block": True, "reason": "quick", "details": {"quick_score": qscore, "pipeline_version": _PIPELINE_VERSION}}

    # 3) Scene safety (authoritative for vision; fail closed on errors)
    safe_scene, mprob = _SCENE.run(image_path)
    if not safe_scene:
        return {"block": True, "reason": "vision", "details": {"military_prob": mprob, "pipeline_version": _PIPELINE_VERSION}}

    # All good
    return {"block": False, "reason": "none", "details": {"quick_score": qscore, "military_prob": mprob, "pipeline_version": _PIPELINE_VERSION}}
