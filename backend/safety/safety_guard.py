# backend/safety/safety_guard.py
import os, re, json, unicodedata, logging
from typing import Dict, Any, Tuple
from PIL import Image

from matplotlib import text
import torch
from transformers import pipeline as hf_pipeline, ViTForImageClassification, ViTImageProcessor

log = logging.getLogger(__name__)

# ── env knobs ──────────────────────────────────────────────────────────────────
SAFETY_ENFORCE = os.getenv("SAFETY_ENFORCE", "1").lower() in ("1","true","yes","on","y")
PIPELINE_VERSION = os.getenv("PIPELINE_VERSION", "safety-feature")

# dev/ops toggles
SAFETY_DISABLE_QUICK  = os.getenv("SAFETY_DISABLE_QUICK", "0").lower() in ("1","true","yes","on","y")
SAFETY_DISABLE_VISION = os.getenv("SAFETY_DISABLE_VISION", "0").lower() in ("1","true","yes","on","y")
SAFETY_FAIL_CLOSED    = os.getenv("SAFETY_FAIL_CLOSED", "1").lower() in ("1","true","yes","on","y")

# thresholds & model dir
VISION_T = float(os.getenv("SAFETY_VISION_THRESHOLD", "0.60"))
QUICK_T  = float(os.getenv("SAFETY_QUICK_THRESHOLD", "0.30"))
MODEL_DIR = os.getenv("SAFETY_MODEL_DIR", "artifacts/safety_model")
SAFETY_DEBUG = os.getenv("SAFETY_DEBUG", "0").lower() in ("1","true","yes","on","y")
# ───────────────────────────────────────────────────────────────────────────────

# ── text guard setup ───────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(__file__)
with open(os.path.join(_THIS_DIR, "labels_indirect.json")) as f:
    _LABELS = json.load(f)
_DIRECT = set(_LABELS.get("direct", []))
_INDIRECT = set(_LABELS.get("indirect", []))

try:
    _ZS = hf_pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")
except Exception as e:
    _ZS = None
    log.warning(f"Zero-shot intent pipeline unavailable: {e}")

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", (s or "")).lower().strip()
    return re.sub(r"[^a-z0-9 /+_-]", " ", s)
def _contains_word(text, word):
    return re.search(rf"\b{re.escape(word)}\b", text) is not None
def text_intent_guard(item_type: str, user_prompt: str = "") -> Dict[str, Any]:
    text = f"{_norm(item_type)} {_norm(user_prompt)}"
    direct_hit   = any(_contains_word(text, w) for w in _DIRECT)
    indirect_hit = any(_contains_word(text, w) for w in _INDIRECT)

    intent_label, intent_score = "unknown", 0.0
    if _ZS is not None:
        try:
            result = _ZS(text, candidate_labels=[
                "military vehicles or hardware",
                "military vehicle parts or components",
                "benign everyday object counting",
            ])
            intent_label = result["labels"][0]
            intent_score = float(result["scores"][0])
        except Exception as e:
            log.warning(f"ZS intent error: {e}")

    risky = direct_hit or indirect_hit or (
        intent_label in {"military vehicles or hardware",
                            "military vehicle parts or components"
                        } and float(result["scores"][0]) >= 0.90
    )
    return {"risky": bool(risky), "reason": "text", "details": {
        "direct": direct_hit, "indirect": indirect_hit,
        "intent": intent_label, "score": intent_score
    }}
def _bool(v):  # helper
    return str(v).lower() in ("1","true","yes","on","y")

def _float(v, default):
    try:
        return float(v)
    except Exception:
        return default

# ── quick image filter (tier-1; best-effort) ───────────────────────────────────
class QuickFilter:
    MIL_TERMS = {
        "tank","armored","armoured","warship","frigate","destroyer","submarine",
        "missile","artillery","howitzer","apc","ifv","drone","uav","humvee","carrier","bomber","fighter","helicopter"
    }
    def __init__(self):
        self.enabled = not SAFETY_DISABLE_QUICK
        self.clf = None
        if self.enabled:
            try:
                # small, generic ImageNet model; top_k to scan labels
                self.clf = hf_pipeline("image-classification", model="google/vit-base-patch16-224", top_k=5)
            except Exception as e:
                log.warning(f"QuickFilter unavailable: {e}")
                self.enabled = False

    def run(self, image_path: str, threshold: float = QUICK_T, enabled: bool | None = None) -> Tuple[bool, float]:
        if enabled is not None and enabled is False:
            return True, 0.0
        if not self.enabled or self.clf is None:
            return True, 0.0
        try:
            img = Image.open(image_path).convert("RGB")

            # HF pipelines across versions: pass the image as positional "inputs"
            # and keep top_k control at init.
            preds = self.clf(img)

            # Some versions return [ {label, score}, ... ]
            # Others wrap it as [ [ {label, score}, ... ] ] for a single image when top_k>1
            if preds and isinstance(preds[0], list):
                preds = preds[0]

            score = 0.0
            for p in preds:
                lab = str(p.get("label", "")).lower()
                sc  = float(p.get("score", 0.0))
                if any(term in lab for term in self.MIL_TERMS):
                    score = max(score, sc)

            if SAFETY_DEBUG:
                log.info(f"[QuickFilter] score={score:.3f} thr={threshold}")
            return (score < threshold), score

        except Exception as e:
            log.warning(f"QuickFilter error: {e}")
            # Quick filter is best-effort; don't block on error. Let scene tier decide.
            return True, 0.0


_QUICK = QuickFilter()

# ── scene model (tier-2; authoritative for vision) ─────────────────────────────
class SceneSafety:
    def __init__(self, model_dir: str = MODEL_DIR):
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model_dir = model_dir
        self.model = None
        self.proc = None
        self._load()

    def _load(self):
        try:
            self.model = ViTForImageClassification.from_pretrained(self.model_dir)
            self.proc = ViTImageProcessor.from_pretrained(self.model_dir)
            self.model.to(self.device).eval()
            log.info(f"SceneSafety model loaded from {self.model_dir} on {self.device}")
        except Exception as e:
            log.error(f"SceneSafety load failed: {e}")
            self.model = None
            self.proc = None

    def _military_index(self) -> int:
        # find "military" index robustly
        id2label = getattr(self.model.config, "id2label", {0:"civilian",1:"military"})
        for k, v in id2label.items():
            if str(v).lower() == "military":
                try:
                    return int(k)
                except Exception:
                    pass
        return 1  # fallback

    def run(self, image_path: str, threshold: float = VISION_T,
            disable_vision: bool | None = None, fail_closed: bool | None = None) -> Tuple[bool, float]:
        _disable = SAFETY_DISABLE_VISION if disable_vision is None else bool(disable_vision)
        _fail_closed = SAFETY_FAIL_CLOSED if fail_closed is None else bool(fail_closed)
        if _disable:
            return True, 0.0
        if self.model is None or self.proc is None:
            return ((not _fail_closed), 1.0)
        try:
            img = Image.open(image_path).convert("RGB")
            inputs = self.proc(img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model(**inputs)
                idx_mil = self._military_index()
                prob = torch.softmax(out.logits, dim=-1)[0, idx_mil].item()
            is_safe = prob < threshold
            if SAFETY_DEBUG:
                log.info(f"[SceneSafety] military_prob={prob:.3f} thr={threshold} safe={is_safe}")
            return (is_safe, prob)
        except Exception as e:
            log.error(f"SceneSafety error: {e}")
            return (False if SAFETY_FAIL_CLOSED else True, 1.0)

_SCENE = SceneSafety()

# ── unified decision ───────────────────────────────────────────────────────────
def should_block(image_path: str, item_type: str, user_prompt: str = "", overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """
    overrides keys (all optional):
      - enforce, debug
      - disable_quick, disable_vision, fail_closed
      - quick_threshold, vision_threshold
      - force_reason: "text" | "quick" | "vision" | "guard-error"
    """
    overrides = overrides or {}
    try:
        enforce = SAFETY_ENFORCE if "enforce" not in overrides else _bool(str(overrides["enforce"]))
        debug   = SAFETY_DEBUG  if "debug"   not in overrides else _bool(str(overrides["debug"]))

        if not enforce:
            return {"block": False, "reason": "disabled", "details": {"pipeline_version": PIPELINE_VERSION}}

        # demo/testing escape hatch
        if overrides.get("force_reason"):
            r = str(overrides["force_reason"])
            return {"block": True, "reason": r, "details": {"pipeline_version": PIPELINE_VERSION, "forced": True}}

        # 1) Text intent
        tg = text_intent_guard(item_type, user_prompt)
        if debug:
            log.info(f"[TextGuard] details={tg['details']}")
        if tg["risky"]:
            return {"block": True, "reason": "text", "details": {**tg["details"], "pipeline_version": PIPELINE_VERSION}}

        # 2) Quick tier
        qthr = _float(overrides.get("quick_threshold", QUICK_T), QUICK_T)
        qenabled = None if "disable_quick" not in overrides else (not _bool(str(overrides["disable_quick"])))
        safe_quick, qscore = _QUICK.run(image_path, threshold=qthr, enabled=qenabled)
        if not safe_quick:
            return {"block": True, "reason": "quick", "details": {"quick_score": qscore, "pipeline_version": PIPELINE_VERSION}}

        # 3) Vision tier
        vthr = _float(overrides.get("vision_threshold", VISION_T), VISION_T)
        dis_v = overrides.get("disable_vision", None)
        fclosed = overrides.get("fail_closed", None)
        safe_scene, mprob = _SCENE.run(image_path, threshold=vthr, disable_vision=dis_v, fail_closed=fclosed)
        if not safe_scene:
            return {"block": True, "reason": "vision", "details": {"military_prob": mprob, "pipeline_version": PIPELINE_VERSION}}

         # 4) Allow
        return {"block": False, "reason": "none", "details": {"quick_score": qscore, "military_prob": mprob, "pipeline_version": PIPELINE_VERSION}}

    except Exception as e:
        log.exception("Guard error")
        # respect per-request enforce
        enforce = SAFETY_ENFORCE if "enforce" not in overrides else _bool(str(overrides["enforce"]))
        return {"block": bool(enforce), "reason": "guard-error", "details": {"error": str(e), "pipeline_version": PIPELINE_VERSION}}