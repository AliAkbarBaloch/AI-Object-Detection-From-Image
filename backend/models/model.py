# models/model.py
import os ,time
import uuid
import urllib.request
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as tf
import torchvision.models as tvm
from PIL import Image

from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    AutoTokenizer,
    AutoModelForSequenceClassification,
)

# NEW: finetuned ResNet-50 few-shot inference utilities
from .resnet_fewshot import ResNetFewShotInfer, has_checkpoint, _checkpoint_path as fs_ckpt_path
from .fewshot import FewShotManager

# -------------------------
# Global knobs
# -------------------------
MAX_SIDE = int(os.getenv("OC_MAX_SIDE", "1024"))
TOP_N = int(os.getenv("OC_TOP_N", "6"))
LIKENESS_GATE = float(os.getenv("OC_LIKENESS_GATE", "0.05"))
RESNET_CONF_GATE = float(os.getenv("OC_RESNET_CONF_GATE", "0.20"))
TORCH_THREADS = int(os.getenv("TORCH_NUM_THREADS", "4"))
torch.set_num_threads(TORCH_THREADS)
models_used = []
inference_times = {} 

# -------------------------
# Canonical aliases & normalization (for fallback zero-shot)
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
    def dedup(seq): return list(dict.fromkeys(seq))
    if item_type:
        it = item_type.lower().strip()
        if it in CANONICAL_ALIASES:
            positives = CANONICAL_ALIASES[it]
            negatives = []
            for cls, aliases in CANONICAL_ALIASES.items():
                if cls == it: continue
                negatives.extend(aliases[:max_per_class])
            return dedup(positives + negatives)[:max_total]
    # pooled if no/unknown item_type
    pooled = []
    for aliases in CANONICAL_ALIASES.values():
        pooled.extend(aliases[:max_per_class])
    return dedup(pooled)[:max_total]
def normalize_pred(label_text: str) -> str:
    k = (label_text or "").lower().strip()
    return ALIAS_TO_CANONICAL.get(k, k)
def _class_likeness(resnet_label: str, canonical: str) -> float:
    if not canonical:
        return 0.0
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
    models_used.append("SAM-vit_b")
    sam.to(device)
    return sam
def _get_sam():
    global _SAM_SINGLETON
    if _SAM_SINGLETON is None:
        _SAM_SINGLETON = _load_sam(_DEVICE)
    return _SAM_SINGLETON
def _gen_masks(image_np: np.ndarray, sam, sam_params: dict | None):
    params = dict(points_per_side=8, pred_iou_thresh=0.8, stability_score_thresh=0.9, min_mask_region_area=1500)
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
# ImageNet ResNet-50 backbone for prototype few-shot (no training)
# -------------------------
_IMAGENET_BACKBONE = None
_IMAGENET_TF = None
def _get_imagenet_backbone(device: str):
    global _IMAGENET_BACKBONE, _IMAGENET_TF
    if _IMAGENET_BACKBONE is None:
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2
        model = tvm.resnet50(weights=weights)
        # Remove the classification head; keep feature extractor up to avgpool
        backbone = torch.nn.Sequential(*(list(model.children())[:-1]))  # -> [N, 2048, 1, 1]
        backbone.eval().to(device)
        _IMAGENET_BACKBONE = backbone
        _IMAGENET_TF = weights.transforms()
    return _IMAGENET_BACKBONE, _IMAGENET_TF
@torch.no_grad()
def _embed_pil_images(pils: list[Image.Image], device: str) -> torch.Tensor:
    if not pils:
        return torch.empty(0, 2048)
    backbone, tfimg = _get_imagenet_backbone(device)
    batch = torch.stack([tfimg(img.convert("RGB")) for img in pils], dim=0).to(device)
    feats = backbone(batch)  # [N, 2048, 1, 1]
    feats = feats.view(feats.size(0), -1).detach().cpu()  # [N, 2048] on CPU for simplicity
    # L2 normalize
    feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats

# -------------------------
# Fallback models: ResNet & BART (zero-shot path)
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
):
    """
    If `mode=advanced` and a trained few-shot ResNet-50 checkpoint exists for `few_shot_profile`,
    run: SAM -> ResNet-50 (few-shot head).
    Otherwise, fallback to: SAM -> ResNet-50 -> BART zero-shot.
    """
    # Load & optionally downscale image
    image = Image.open(image_path).convert("RGB")
    if max(image.size) > MAX_SIDE:
        image = image.copy()
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

    H, W = image.size[1], image.size[0]
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    run_id = uuid.uuid4().hex[:8]
    start_time = time.time()
    sam = _get_sam()
    inference_times['sam_load'] = time.time() - start_time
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
    segments, seg_abs_bboxes, seg_crop_masks = [], [], []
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
        seg_abs_bboxes.append((y0, y1, x0, x1))
        seg_crop_masks.append(cropped_mask)

    # Pre-compute few-shot readiness for accurate reporting even on early-exit
    profile = (few_shot_profile or "").strip()
    ckpt_path = fs_ckpt_path(profile) if profile else None
    ckpt_exists = bool(ckpt_path and os.path.exists(ckpt_path))
    print(f"[INFO] count_objects: mode={mode}, profile='{profile}', ckpt_path='{ckpt_path}', ckpt_exists={ckpt_exists}, segments={len(segments)}")
    # Activate few-shot whenever a trained checkpoint exists for the profile,
    # regardless of the provided 'mode' value.
    use_fewshot = bool(profile and ckpt_exists)

    # Early exit if no segments
    if not segments:
        return {
            'count': 0,
            'count_confidence': 0.0,
            'labels': [],
            'segments': 0,
            'segment_sources': [],
            'inference_mode': 'few-shot-resnet' if use_fewshot else 'zero-shot',
            'few_shot_profile': profile if use_fewshot else None,
            'segmentation_filename': seg_filename,
            'matched_segment_filenames': [],
            'matched_segments': [],
            'matched_segments_merged_filename': None,
            'fs_debug': {
                'mode_received': mode,
                'profile_received': profile,
                'ckpt_path': ckpt_path,
                'ckpt_exists': ckpt_exists,
                'reason': 'no_segments_detected'
            }
        }

# ============================================================
# PATH A: ADVANCED + trained few-shot ResNet-50 (preferred)
# ============================================================

    if use_fewshot:
        try:
            infer = ResNetFewShotInfer(profile)
            models_used.append("ResNet-50_fewshot")
            pil_crops = [_tensor_to_pil(seg) for seg in segments]
            start_time = time.time()
            # Prefer predict_labels; fallback to predict_proba for compatibility
            if hasattr(infer, 'predict_labels') and callable(getattr(infer, 'predict_labels')):
                preds = infer.predict_labels(pil_crops)  # [(label, conf), ...]
                inference_times["ResNet-50_fewshot"] = time.time() - start_time
                final_labels = [lab for lab, _ in preds]
                final_confs  = [conf for _, conf in preds]
            else:
                # Try predict_proba if available; otherwise compute manually via model forward.
                if hasattr(infer, 'predict_proba') and callable(getattr(infer, 'predict_proba')):
                    start_time = time.time()
                    probs = infer.predict_proba(pil_crops)
                    inference_times["ResNet-50_fewshot"] = time.time() - start_time
                    if probs.numel() == 0:
                        final_labels, final_confs = [], []
                    else:
                        confs, idx = torch.max(probs, dim=-1)
                        final_labels = [infer.classes[int(i)] for i in idx]
                        final_confs  = [float(c) for c in confs]
                else:
                    # Manual path: use the loaded model and ImageNet transforms
                    weights = tvm.ResNet50_Weights.IMAGENET1K_V2
                    tfimg = weights.transforms()
                    device = getattr(infer, 'device', _DEVICE)
                    batch = torch.stack([tfimg(img.convert("RGB")) for img in pil_crops], dim=0).to(device)
                    with torch.no_grad():
                        start_time = time.time()
                        logits = infer.model(batch)
                        inference_times["ResNet-50_fewshot"] = time.time() - start_time
                        probs = torch.softmax(logits, dim=-1).cpu()
                    if probs.numel() == 0:
                        final_labels, final_confs = [], []
                    else:
                        confs, idx = torch.max(probs, dim=-1)
                        final_labels = [infer.classes[int(i)] for i in idx]
                        final_confs  = [float(c) for c in confs]

            # ---- two modes:
            if item_type:
                if item_type not in infer.classes:
                    target_label = item_type
                    target_count = 0
                    pos_confs = []
                else:
                    target_label = item_type
                    target_count = sum(1 for l in final_labels if l == target_label)
                    pos_confs = [c for l, c in zip(final_labels, final_confs) if l == target_label]
            else:
                from collections import Counter
                freq = Counter(final_labels)
                target_label, target_count = ("", 0)
                if freq:
                    target_label, target_count = max(freq.items(), key=lambda kv: kv[1])
                pos_confs = [c for l, c in zip(final_labels, final_confs) if l == target_label]

            if pos_confs:
                prod = 1.0
                for p in pos_confs:
                    prod *= (1.0 - max(0.0, min(0.99, float(p))))
                count_confidence = float(1.0 - prod)
            else:
                count_confidence = 0.0

            matched_segment_filenames, matched_segments_meta = [], []
            try:
                target_for_matches = target_label if target_label else None
                for idx, (seg, lab, conf) in enumerate(zip(segments, final_labels, final_confs)):
                    if target_for_matches and lab != target_for_matches:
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
                        'predicted_class': lab,
                        'class_conf': conf,
                        'label_conf': conf,
                        'source': 'few-shot-resnet',
                    })
            except Exception:
                matched_segment_filenames, matched_segments_meta = [], []

            counts_by_label = {lab: sum(1 for l in final_labels if l == lab) for lab in infer.classes}

            payload = {
                'count': int(target_count),
                'count_confidence': float(count_confidence),
                'labels': final_labels,
                'segments': len(segments),
                'segment_sources': ['few-shot-resnet'] * len(segments),
                'inference_mode': 'few-shot-resnet',
                'few_shot_profile': profile,
                'segmentation_filename': seg_filename,
                'matched_segment_filenames': matched_segment_filenames,
                'matched_segments': matched_segments_meta,
                'matched_segments_merged_filename': None,

                # DEBUG so you can see what path was used
                'fs_debug': {
                    'mode_received': mode,
                    'profile_received': profile,
                    'ckpt_path': ckpt_path,
                    'ckpt_exists': ckpt_exists,
                    'classes': getattr(infer, 'classes', None),
                }
            }
            if not item_type:
                payload['top_label'] = target_label or None
                payload['counts_by_label'] = counts_by_label
            return payload

        except Exception as e:
            # fall back to proto/zero-shot but keep debug and log
            use_fewshot = False
            few_shot_error = str(e)
            try:
                import traceback
                traceback.print_exc()
            except Exception:
                pass
    else:
        few_shot_error = None

    # ============================================================
    # PATH A2: Few-shot prototypes (no training checkpoint, but exemplars exist)
    # ============================================================
    if (profile and not use_fewshot):
        try:
            fs = FewShotManager()
            exmap = fs.get_exemplar_map(profile) or {}
            # Require at least 1 label with images
            valid = {lab: [p for p in (paths or []) if os.path.exists(p)] for lab, paths in exmap.items()}
            valid = {lab: paths for lab, paths in valid.items() if paths}
            if valid:
                # Build class prototypes
                proto_labels = sorted(valid.keys())
                proto_imgs = []
                proto_ptrs = []  # (label_idx, count)
                for i, lab in enumerate(proto_labels):
                    paths = valid[lab]
                    imgs = []
                    for p in paths:
                        try:
                            imgs.append(Image.open(p).convert("RGB"))
                        except Exception:
                            pass
                    if not imgs:
                        # drop empty label
                        continue
                    feats = _embed_pil_images(imgs, _DEVICE)
                    if feats.numel() == 0:
                        continue
                    proto = feats.mean(dim=0, keepdim=True)  # [1, 2048], already L2-normed inputs
                    proto = torch.nn.functional.normalize(proto, dim=-1)
                    proto_imgs.append(proto)
                    proto_ptrs.append(i)
                if proto_imgs:
                    prototypes = torch.cat(proto_imgs, dim=0)  # [C, 2048]
                    # Embed segments
                    pil_crops = [_tensor_to_pil(seg) for seg in segments]
                    seg_feats = _embed_pil_images(pil_crops, _DEVICE)  # [S, 2048]
                    sims = torch.matmul(seg_feats, prototypes.T)  # cosine sim
                    best_sim, best_idx = sims.max(dim=-1) if sims.numel() else (torch.tensor([]), torch.tensor([]))
                    final_labels = []
                    final_confs = []
                    segment_sources = []
                    for j in range(len(segments)):
                        if sims.numel() == 0:
                            lab = normalize_pred(predicted_classes[j]) if j < len(predicted_classes) else ""
                            conf = 0.0
                        else:
                            li = int(best_idx[j].item())
                            lab = proto_labels[li] if li < len(proto_labels) else ""
                            conf = float((best_sim[j].item() + 1.0) / 2.0)  # map [-1,1] -> [0,1]
                        final_labels.append(lab)
                        final_confs.append(conf)
                        segment_sources.append("few-shot-proto")

                    # Save matched crops for target class (if specified)
                    matched_segment_filenames, matched_segments_meta = [], []
                    canonical_item = normalize_pred(item_type)
                    try:
                        for idx, (seg, lab) in enumerate(zip(segments, final_labels)):
                            if item_type and lab != canonical_item:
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
                                'predicted_class': lab,
                                'class_conf': None,
                                'label_conf': final_confs[idx] if idx < len(final_confs) else None,
                                'source': 'few-shot-proto',
                            })
                    except Exception:
                        matched_segment_filenames, matched_segments_meta = [], []

                    # Count & confidence aggregation
                    canonical_item = normalize_pred(item_type)
                    count = sum(1 for l in final_labels if (not item_type) or l == canonical_item)
                    try:
                        conf_values = []
                        for l, lc in zip(final_labels, final_confs):
                            if (not item_type and l) or (item_type and l == canonical_item):
                                conf_values.append(max(0.0, min(0.99, float(lc))))
                        if conf_values:
                            mean_conf = sum(conf_values) / len(conf_values)
                            prod_term = 1.0
                            for c in conf_values:
                                prod_term *= (1.0 - c)
                            atleast_one = 1.0 - prod_term
                            count_confidence = float(0.5 * mean_conf + 0.5 * atleast_one)
                        else:
                            count_confidence = 0.0
                    except Exception:
                        count_confidence = 0.0

            return {
                        'count': count,
                        'count_confidence': count_confidence,
                        'labels': final_labels,
                        'segments': len(segments),
                        'segment_sources': segment_sources,
                        'inference_mode': 'few-shot-proto',
                        'few_shot_profile': profile,
                        'segmentation_filename': seg_filename,
                        'matched_segment_filenames': matched_segment_filenames,
                        'matched_segments': matched_segments_meta,
                        'matched_segments_merged_filename': None,
                        'fs_debug': {
                            'mode_received': mode,
                            'profile_received': profile,
                            'ckpt_path': ckpt_path,
                            'ckpt_exists': ckpt_exists,
                            'proto_labels': proto_labels,
                'exemplar_counts': {k: len(v) for k, v in valid.items()},
                'few_shot_error': few_shot_error,
                        }
                    }
        except Exception as e:
            few_shot_error = str(e)



    # ============================================================
    # PATH B: Fallback to previous pipeline (Zero-shot)
    # SAM → ResNet-50 → BART-MNLI label selection
    # ============================================================
    pil_crops = [_tensor_to_pil(seg) for seg in segments]
    inputs = _RESNET_PROC(images=pil_crops, return_tensors="pt")
    with torch.no_grad():
        start_time = time.time()
        outputs = _RESNET(**inputs)
        inference_times["ResNet-50"] = time.time() - start_time
        models_used.append("ResNet-50")
        probs = torch.softmax(outputs.logits, dim=-1)
        top_idx = probs.argmax(dim=-1)
    predicted_classes = [_RESNET.config.id2label[int(i)] for i in top_idx]
    predicted_class_confs = [float(probs[j, int(top_idx[j])]) for j in range(len(pil_crops))]

    candidate_labels = build_candidate_labels(item_type)
    canonical_item = normalize_pred(item_type)

    final_labels: list[str] = []
    final_label_confs: list[float] = []
    segment_sources: list[str] = []

    # build MNLI batch pairs for segments worth checking
    premises, hyp_labels, seg_index_map = [], [], []
    for i, (rname, rconf) in enumerate(zip(predicted_classes, predicted_class_confs)):
        like = _class_likeness(rname, canonical_item)
        if like < LIKENESS_GATE and rconf < RESNET_CONF_GATE:
            continue
        for c in candidate_labels:
            premises.append(rname)
            hyp_labels.append(f"This image is a {c}.")
            seg_index_map.append(i)

    zs_best_label = [None] * len(segments)
    zs_best_score = [0.0] * len(segments)

    if premises:
        enc = _BART_TOK(premises, hyp_labels, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            start_time = time.time()
            logits = _BART(**enc).logits
            inference_times["DistilBERT"] = time.time() - start_time
            models_used.append("DistilBERT")
        entail = logits[:, _ENTAILMENT_IDX]
        ptr, i = 0, 0
        queued_segments = []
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

    for i, rname in enumerate(predicted_classes):
        if zs_best_label[i] is not None:
            final_labels.append(zs_best_label[i])
            final_label_confs.append(zs_best_score[i])
            segment_sources.append("zero-shot")
        else:
            final_labels.append(normalize_pred(rname))
            final_label_confs.append(0.0)
            segment_sources.append("coarse")

    # Save matched crops for target class
    matched_segment_filenames, matched_segments_meta = [], []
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
    except Exception:
        matched_segment_filenames, matched_segments_meta = [], []

    # final count & a blended confidence
    count = sum(1 for l in final_labels if l == canonical_item)
    try:
        tau_rc, tau_lc, cap_per = 1.3, 1.1, 0.95
        def _segment_conf(src: str, rc: float, lc: float) -> float:
            rc_t = float(rc) ** tau_rc
            lc_t = float(lc) ** tau_lc if lc is not None else 0.0
            if src == 'zero-shot': w_rc, w_lc = 0.5, 0.5
            elif src == 'coarse':  w_rc, w_lc = 0.7, 0.3
            else:                  w_rc, w_lc = 0.5, 0.5
            blended = (w_rc * rc_t + w_lc * lc_t) / (w_rc + w_lc if (w_rc + w_lc) else 1.0)
            if src == 'coarse' and lc_t == 0: blended *= 0.85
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
            count_confidence = float(0.5 * mean_conf + 0.5 * atleast_one)
        else:
            count_confidence = 0.0
    except Exception:
        count_confidence = 0.0

    return {
        'count': count,
        'count_confidence': count_confidence,
        'labels': final_labels,
        'segments': len(segments),
        'segment_sources': segment_sources,
        'inference_mode': 'zero-shot',
        'few_shot_profile': None,
        'segmentation_filename': seg_filename,
        'matched_segment_filenames': matched_segment_filenames,
        'matched_segments': matched_segments_meta,
        'matched_segments_merged_filename': None,
        'inference_times': inference_times,
        'models_used': models_used,
        'fs_debug': {
            'mode_received': mode,
            'profile_received': profile,
            'ckpt_path': ckpt_path,
            'ckpt_exists': ckpt_exists,
            'few_shot_error': few_shot_error
        }

    }
