# models/model.py
import os
import uuid
import urllib.request
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as tf

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

from .encoders import get_image_encoder
from .fewshot import FewShotManager

# -------------------------
# Global perf knobs (CPU friendly defaults)
# -------------------------
MAX_SIDE = int(os.getenv("OC_MAX_SIDE", "1024"))    # downscale long side if larger
TOP_N = int(os.getenv("OC_TOP_N", "10"))            # cap masks per image on CPU
LIKENESS_GATE = float(os.getenv("OC_LIKENESS_GATE", "0.05"))
RESNET_CONF_GATE = float(os.getenv("OC_RESNET_CONF_GATE", "0.20"))
TORCH_THREADS = int(os.getenv("TORCH_NUM_THREADS", "4"))
torch.set_num_threads(TORCH_THREADS)

# -------------------------
# Canonical aliases & normalization
# -------------------------
CANONICAL_ALIASES = {
    "cat": [
        "cat", "kitten", "kitty", "house cat", "domestic cat",
        "feline", "tabby", "calico", "tomcat", "persian cat",
        "maine coon", "siamese", "british shorthair", "ragdoll",
        "egyptian cat",
    ],
    "dog": [
        "dog", "puppy", "canine", "domestic dog", "hound",
        "labrador", "golden retriever", "german shepherd",
        "bulldog", "poodle",
    ],
    "car": [
        "car", "automobile", "vehicle", "sedan", "coupe",
        "sports car", "convertible", "race car",
    ],
    "person": ["person", "human", "man", "woman", "boy", "girl", "people"],
    "tree": ["tree", "pine tree", "oak tree", "palm tree", "conifer"],
    "building": ["building", "house", "skyscraper", "apartment", "office building"],
    "sky": ["sky", "clouds", "blue sky", "overcast sky"],
    "ground": ["ground", "floor", "dirt", "soil", "pavement"],
    "hardware": ["hardware", "tool", "screwdriver", "wrench", "pliers", "drill"],
    "furniture": [
        "furniture", "chair", "table", "sofa", "couch", "desk",
        "drawer", "cabinet", "wooden surface",
    ],
}

ALIAS_TO_CANONICAL = {
    a.lower(): canonical.lower()
    for canonical, aliases in CANONICAL_ALIASES.items()
    for a in aliases
}

def build_candidate_labels(item_type: str | None, max_per_class: int = 5, max_total: int = 64) -> list[str]:
    """Return positive aliases for the requested class + a small, balanced set of negatives."""
    def dedup(seq): return list(dict.fromkeys(seq))

    if item_type:
        it = item_type.lower().strip()
        if it in CANONICAL_ALIASES:
            positives = CANONICAL_ALIASES[it]
            negatives = []
            for cls, aliases in CANONICAL_ALIASES.items():
                if cls == it:
                    continue
                negatives.extend(aliases[:max_per_class])
            return dedup(positives + negatives)[:max_total]

    pooled = []
    for aliases in CANONICAL_ALIASES.values():
        pooled.extend(aliases[:max_per_class])
    return dedup(pooled)[:max_total]

def normalize_pred(label_text: str) -> str:
    k = (label_text or "").lower().strip()
    return ALIAS_TO_CANONICAL.get(k, k)

def _class_likeness(resnet_label: str, canonical: str) -> float:
    """
    Quick heuristic: if the ResNet label contains the canonical word
    (e.g., "Egyptian cat" contains "cat"), return 1.0 else 0.0.
    Also checks aliases.
    """
    rl = (resnet_label or "").lower()
    if canonical in rl:
        return 1.0
    for alias in CANONICAL_ALIASES.get(canonical, []):
        if alias in rl:
            return 1.0
    return 0.0

# -------------------------
# SAM loader (singleton)
# -------------------------
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_SAM_SINGLETON = None

def _load_sam(device: str):
    checkpoint_path = os.path.join(os.path.dirname(__file__), 'sam_vit_b_01ec64.pth')
    if not os.path.exists(checkpoint_path):
        url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        urllib.request.urlretrieve(url, checkpoint_path)
    sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
    sam.to(device)
    return sam

def _get_sam():
    global _SAM_SINGLETON
    if _SAM_SINGLETON is None:
        _SAM_SINGLETON = _load_sam(_DEVICE)
    return _SAM_SINGLETON

def _gen_masks(image_np: np.ndarray, sam, sam_params: dict | None):
    # CPU-friendly defaults unless overridden
    params = dict(
        points_per_side=8,
        pred_iou_thresh=0.8,
        stability_score_thresh=0.9,
        min_mask_region_area=1500,
    )
    if sam_params:
        for k in ("points_per_side", "pred_iou_thresh", "stability_score_thresh", "min_mask_region_area"):
            if k in sam_params and sam_params[k] is not None:
                params[k] = sam_params[k]
    mg = SamAutomaticMaskGenerator(model=sam, **params)
    masks = mg.generate(image_np)
    return sorted(masks, key=lambda x: x['area'], reverse=True)

def _make_panoptic(h: int, w: int, masks_sorted, top_n: int):
    pan = np.zeros((h, w), dtype=np.int32)
    for idx, m in enumerate(masks_sorted[:top_n]):
        pan[m['segmentation']] = idx + 1
    return pan

def _mask_bbox(binmask: torch.Tensor):
    idxs = torch.nonzero(binmask, as_tuple=False)
    if idxs.numel() == 0:
        return None
    ys = idxs[:, 0]; xs = idxs[:, 1]
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())

def _tensor_to_pil(img_chw_uint8: torch.Tensor) -> Image.Image:
    arr = img_chw_uint8.permute(1, 2, 0).contiguous().cpu().numpy()
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)

# -------------------------
# ResNet & BART singletons (safetensors)
# -------------------------
_RESNET_PROC = AutoImageProcessor.from_pretrained(
    "microsoft/resnet-50", use_safetensors=True, trust_remote_code=False
)
_RESNET = AutoModelForImageClassification.from_pretrained(
    "microsoft/resnet-50", use_safetensors=True, trust_remote_code=False
).eval()

_BART_TOK = AutoTokenizer.from_pretrained(
    "facebook/bart-large-mnli", use_safetensors=True, trust_remote_code=False
)
_BART = AutoModelForSequenceClassification.from_pretrained(
    "facebook/bart-large-mnli", use_safetensors=True, trust_remote_code=False
).eval()

# BART label index for "entailment"
_ENTAILMENT_IDX = _BART.config.label2id.get("ENTAILMENT", _BART.config.label2id.get("entailment", 2))

# -------------------------
# Main entry
# -------------------------
def count_objects(
    image_path: str,
    item_type: str,
    mode: str = "basic",
    sam_params: dict | None = None,
    few_shot_profile: str | None = None,
    encoder_name: str = "clip",
):
    image = Image.open(image_path).convert("RGB")

    # Downscale very large images to keep SAM reasonable on CPU
    if max(image.size) > MAX_SIDE:
        image = image.copy()
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

    H, W = image.size[1], image.size[0]
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    run_id = uuid.uuid4().hex[:8]

    sam = _get_sam()

    # --- SAM masks
    image_np = np.array(image).astype(np.float32)
    masks_sorted = _gen_masks(image_np, sam, sam_params)

    max_masks = TOP_N
    if mode == "advanced" and sam_params and sam_params.get("max_masks") is not None:
        try:
            max_masks = int(sam_params.get("max_masks"))
        except Exception:
            pass

    pan = _make_panoptic(H, W, masks_sorted, max_masks)

    # --- Visualization
    try:
        seg_filename = f"{base_name}_{run_id}_seg.png"
        seg_abs_path = os.path.join(os.path.dirname(image_path), seg_filename)
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1); plt.imshow(image); plt.title('Original Image'); plt.axis('off')
        plt.subplot(1, 2, 2); plt.imshow(pan, cmap='tab20', interpolation='nearest'); plt.title(f'SAM Segmentation ({int(pan.max())} segments)'); plt.axis('off')
        plt.tight_layout(); plt.savefig(seg_abs_path, bbox_inches='tight', dpi=150); plt.close()
    except Exception:
        seg_filename = None

    # --- Build crops
    pan_t = torch.from_numpy(pan)
    img_tensor = tf.PILToTensor()(image)  # [C,H,W] uint8

    segments, seg_crop_masks, seg_abs_bboxes = [], [], []
    for label in pan_t.unique():
        if int(label.item()) == 0:
            continue
        mask_full = (pan_t == label)
        bbox = _mask_bbox(mask_full)
        if bbox is None:
            continue
        y0, y1, x0, x1 = bbox
        cropped = img_tensor[:, y0:y1+1, x0:x1+1].clone()
        cropped_mask = mask_full[y0:y1+1, x0:x1+1]
        inv = ~cropped_mask
        for c in range(cropped.shape[0]):
            cropped[c][inv] = 188
        segments.append(cropped)
        seg_crop_masks.append(cropped_mask)
        seg_abs_bboxes.append((y0, y1, x0, x1))

    # Early exit if no segments
    if not segments:
        return {
            'count': 0,
            'count_confidence': 0.0,
            'labels': [],
            'segments': 0,
            'segment_sources': [],
            'inference_mode': 'zero-shot' if not few_shot_profile else 'few-shot',
            'few_shot_profile': None,
            'segmentation_filename': seg_filename,
            'matched_segment_filenames': [],
            'matched_segments': [],
            'matched_segments_merged_filename': None
        }

    # -------------------------------------------
    # Base classifier: microsoft/resnet-50 (batched)
    # -------------------------------------------
    pil_crops = [_tensor_to_pil(seg) for seg in segments]
    inputs = _RESNET_PROC(images=pil_crops, return_tensors="pt")
    with torch.no_grad():
        outputs = _RESNET(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        top_idx = probs.argmax(dim=-1)
    predicted_classes = [_RESNET.config.id2label[int(i)] for i in top_idx]
    predicted_class_confs = [float(probs[j, int(top_idx[j])]) for j in range(len(pil_crops))]

    # -------------------------------------------------------
    # Zero-shot candidates (text) & few-shot setup
    # -------------------------------------------------------
    candidate_labels = build_candidate_labels(item_type)
    canonical_item = normalize_pred(item_type)

    fs_used = False
    fs_mgr = None
    fs_cfg = None
    fs_protos = None
    encoder = None
    if few_shot_profile:
        try:
            fs_mgr = FewShotManager()
            fs_cfg, fs_protos = fs_mgr.get_profile(few_shot_profile)
            if fs_protos:
                encoder = get_image_encoder(fs_cfg.get("encoder", encoder_name))
                fs_used = True
        except Exception:
            fs_used = False

    final_labels: list[str] = []
    final_label_confs: list[float] = []
    segment_sources: list[str] = []

    # 1) Few-shot attempt per segment
    fs_results = [None] * len(segments)
    if fs_used and encoder is not None:
        for i in range(len(segments)):
            try:
                y0, y1, x0, x1 = seg_abs_bboxes[i]
                mask_crop = seg_crop_masks[i]
                crop = image.crop((x0, y0, x1 + 1, y1 + 1))
                emb = encoder.embed_image_masked(crop, mask_tensor=mask_crop)
                pred_label, pred_p, _ = fs_mgr.classify_embedding(emb, fs_cfg, fs_protos)
                if pred_label is not None:
                    fs_results[i] = (normalize_pred(pred_label), float(pred_p))
            except Exception:
                fs_results[i] = None

    # 2) Build batched premises/hypotheses for BART only where helpful
    premises = []
    hyp_labels = []
    seg_index_map = []  # index of the segment for each pair
    for i, (rname, rconf) in enumerate(zip(predicted_classes, predicted_class_confs)):
        if fs_results[i] is not None:
            continue  # few-shot already decided this one

        like = _class_likeness(rname, canonical_item)
        if like < LIKENESS_GATE and rconf < RESNET_CONF_GATE:
            # Likely unrelated -> we'll fall back to "coarse" later without BART cost
            continue

        # enqueue this segment for BART scoring against all candidates
        for c in candidate_labels:
            premises.append(rname)                         # premise: the coarse ResNet class name
            hyp_labels.append(f"This image is a {c}.")    # hypothesis template
            seg_index_map.append(i)

    zs_best_label = [None] * len(segments)
    zs_best_score = [0.0] * len(segments)

    if premises:
        enc = _BART_TOK(
            premises,
            hyp_labels,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        with torch.no_grad():
            logits = _BART(**enc).logits  # [Npairs, 3]
        entail = logits[:, _ENTAILMENT_IDX]

        # fold back per segment (blocks of len(candidate_labels))
        ptr = 0
        queued_segments = []
        i = 0
        while i < len(seg_index_map):
            seg_id = seg_index_map[i]
            queued_segments.append(seg_id)
            i += len(candidate_labels)

        for seg_id in queued_segments:
            slice_logits = entail[ptr:ptr + len(candidate_labels)]
            s = torch.softmax(slice_logits, dim=0)
            v, idx = torch.max(s, dim=0)
            zs_best_label[seg_id] = normalize_pred(candidate_labels[int(idx)])
            zs_best_score[seg_id] = float(v)
            ptr += len(candidate_labels)

    # 3) Compose final labels for each segment (prefer few-shot if available)
    for i, rname in enumerate(predicted_classes):
        if fs_results[i] is not None:
            lab, conf = fs_results[i]
            final_labels.append(lab)
            final_label_confs.append(conf)   # "label" confidence (few-shot prob)
            segment_sources.append("few-shot")
            continue

        if zs_best_label[i] is not None:
            final_labels.append(zs_best_label[i])
            final_label_confs.append(zs_best_score[i])  # BART entailment prob
            segment_sources.append("zero-shot")
        else:
            # was gated as "other" / or no BART result — fall back to normalized ResNet name
            final_labels.append(normalize_pred(rname))
            final_label_confs.append(0.0)
            segment_sources.append("coarse")

    # -----------------
    # Save matched crops (optional but useful)
    # -----------------
    matched_segment_filenames, matched_segments_meta = [], []
    merged_matches_filename = None
    try:
        for idx, (seg, lab, pclass, src) in enumerate(zip(segments, final_labels, predicted_classes, segment_sources)):
            if lab != canonical_item:
                continue
            seg_np = seg.detach().cpu().permute(1, 2, 0).numpy()
            seg_np = np.clip(seg_np, 0, 255).astype(np.uint8)
            seg_img = Image.fromarray(seg_np)
            match_filename = f"{base_name}_{run_id}_match_{idx}.png"
            match_abs_path = os.path.join(os.path.dirname(image_path), match_filename)
            seg_img.save(match_abs_path)
            matched_segment_filenames.append(match_filename)
            matched_segments_meta.append({
                'filename': match_filename,
                'label': lab,
                'predicted_class': pclass,
                'class_conf': predicted_class_confs[idx] if idx < len(predicted_class_confs) else None,
                'label_conf': final_label_confs[idx] if idx < len(final_label_confs) else None,
                'source': src,
            })
        # (Collage omitted for speed; you can add it back if desired)
    except Exception:
        matched_segment_filenames = []
        matched_segments_meta = []
        merged_matches_filename = None

    # --- Final count + confidence (probability of at least one correct detection)
    count = sum(1 for l in final_labels if l == canonical_item)
    try:
        # --- Calibrated confidence blending ---
        # Rationale:
        # 1. Raw ResNet probs (rc) are often overconfident; apply temperature (rc ** tau_rc).
        # 2. Few-shot / zero-shot label confidences (lc) may be lower scale; mild temperature.
        # 3. Source-specific weighting: few-shot > zero-shot > coarse fallback.
        # 4. Cap per-segment confidence to avoid aggregate saturation.
        # 5. Hybrid aggregate: 0.5 * mean(p_i) + 0.5 * (1 - ∏ (1 - p_i)).
        tau_rc = 1.3
        tau_lc = 1.1
        cap_per = 0.95

        def _segment_conf(src: str, rc: float, lc: float) -> float:
            rc_t = float(rc) ** tau_rc
            lc_t = float(lc) ** tau_lc if lc is not None else 0.0
            # Weights by source
            if src == 'few-shot':
                w_rc, w_lc = 0.4, 0.6
            elif src == 'zero-shot':
                w_rc, w_lc = 0.5, 0.5
            else:  # 'coarse'
                # Penalize coarse predictions a bit; reduce ResNet dominance
                w_rc, w_lc = 0.7, 0.3
            denom = w_rc + w_lc if (w_rc + w_lc) else 1.0
            blended = (w_rc * rc_t + w_lc * lc_t) / denom
            # Soft penalty if coarse & low lc
            if src == 'coarse' and lc_t == 0:
                blended *= 0.85
            return max(0.0, min(cap_per, blended))

        conf_values = []
        for l, lc, rc, src in zip(final_labels, final_label_confs, predicted_class_confs, segment_sources):
            if l == canonical_item:
                conf_values.append(_segment_conf(src, rc, lc))

        if conf_values:
            mean_conf = sum(conf_values) / len(conf_values)
            prod_term = 1.0
            for c in conf_values:
                prod_term *= (1.0 - c)
            atleast_one = 1.0 - prod_term
            # Hybrid to reduce saturation with many segments
            count_confidence = float(0.5 * mean_conf + 0.5 * atleast_one)
        else:
            count_confidence = 0.0
    except Exception:
        count_confidence = 0.0

    inference_mode = "few-shot" if few_shot_profile and fs_used else "zero-shot"

    return {
        'count': count,
        'count_confidence': count_confidence,
        'labels': final_labels,                          # final per-segment labels
        'segments': len(segments),
        'segment_sources': segment_sources,
        'inference_mode': inference_mode,
        'few_shot_profile': few_shot_profile if fs_used else None,

        'segmentation_filename': seg_filename,
        'matched_segment_filenames': matched_segment_filenames,
        'matched_segments': matched_segments_meta,
        'matched_segments_merged_filename': merged_matches_filename
    }
