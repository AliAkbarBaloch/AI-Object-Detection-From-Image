# models/model.py
import os
import time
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
from PIL import Image, ImageDraw, ImageFont
import time

# ── Safety & Metrics ──────────────────────────────────────────────────────────
from prometheus_client import Counter, Histogram
try:
    from backend.safety.safety_guard import should_block
except Exception:
    from safety.safety_guard import should_block  # fallback if package path differs


from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    pipeline,
)

# Few-shot utilities
from .resnet_fewshot import ResNetFewShotInfer, _checkpoint_path as fs_ckpt_path
from .fewshot import FewShotManager

# -------------------------
# Global knobs
# -------------------------
MAX_SIDE = int(os.getenv("OC_MAX_SIDE", "1024"))
TOP_N = int(os.getenv("OC_TOP_N", "10"))
TORCH_THREADS = int(os.getenv("TORCH_NUM_THREADS", "4"))
torch.set_num_threads(TORCH_THREADS)

# Few-shot filtering thresholds
FS_MIN_CONF = float(os.getenv("FS_MIN_CONF", "0.6"))
FS_MIN_AREA_FRAC = float(os.getenv("FS_MIN_AREA_FRAC", "0.0001"))
FS_MIN_MARGIN = float(os.getenv("FS_MIN_MARGIN", "0.05"))
FS_USE_VALIDATOR = str(os.getenv("FS_USE_VALIDATOR", "0")).lower() in ("1","true","yes","y","on")
FS_ZS_MIN = float(os.getenv("FS_ZS_MIN", "0.7"))

# keep some basic metrics (optional)
models_used = []
inference_times = {}

# ── Pipeline version & Prometheus metrics ─────────────────────────────────────
PIPELINE_VERSION = os.getenv("PIPELINE_VERSION", "safety-feature")
REQS = Counter("api_requests_total", "API requests", ["endpoint","blocked","reason","pipeline_version"])
MISUSE = Counter("misuse_attempts_total", "Misuse attempts", ["reason","pipeline_version"])
LAT = Histogram("api_latency_seconds", "API latency", ["endpoint","pipeline_version"])

# -------------------------
# Canonical aliases (for label list endpoint)
# -------------------------
CANONICAL_ALIASES = {
    "cat": ["cat","kitten","kitty","house cat","domestic cat","feline","tabby","calico","tomcat","persian cat","maine coon","siamese","british shorthair","ragdoll","egyptian cat"],
    "dog": ["dog","puppy","canine","domestic dog","hound","labrador","golden retriever","german shepherd","bulldog","poodle"],
    "car": ["car","automobile","vehicle","sedan","coupe","sports car","convertible","race car"],
    "person": ["person","human","man","woman","boy","girl","people"],
    "tree": ["tree","pine tree","oak tree","palm tree","conifer"],
    "building": ["building","house","skyscraper","apartment","office building"],
    "sky": ["sky","clouds","blue sky","overcast sky"],
    "ground": ["ground","floor","dirt","soil","pavement"],
    "hardware": ["hardware","tool","screwdriver","wrench","pliers","drill"],
    "furniture": ["furniture","chair","table","sofa","couch","desk","drawer","cabinet","wooden surface"],
    "headphone": ["headphone","headphones","headset","earphones","earbuds","earpiece"],
}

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

def _filter_overlapping_segments(masks_sorted, overlap_threshold=0.7):
    """Filter out segments that overlap too much with larger segments"""
    filtered_masks = []
    for mask in masks_sorted:
        keep = True
        for larger_mask in filtered_masks:
            intersection = np.logical_and(mask['segmentation'], larger_mask['segmentation']).sum()
            overlap_ratio = intersection / max(mask['area'], 1)
            if overlap_ratio > overlap_threshold:
                keep = False
                break
        if keep:
            filtered_masks.append(mask)
    return filtered_masks

def _gen_masks(image_np: np.ndarray, sam, mode="basic", few_shot_profile=None):
    """Generate masks with parameters based on the mode"""
    is_few_shot = (mode and mode.lower() == 'advanced') or (few_shot_profile is not None)
    if is_few_shot:
        params = dict(
            points_per_side=12,
            pred_iou_thresh=0.8,
            stability_score_thresh=0.9,
            min_mask_region_area=1000,
            crop_n_layers=0,
            crop_n_points_downscale_factor=1
        )
        print("Using FEW-SHOT SAM parameters (conservative mode)")
    else:
        params = dict(
            points_per_side=16,
            pred_iou_thresh=0.7,
            stability_score_thresh=0.85,
            min_mask_region_area=500
        )
        print("Using ZERO-SHOT SAM parameters (default mode)")
    mg = SamAutomaticMaskGenerator(model=sam, **params)
    masks = mg.generate(image_np)
    masks_sorted = sorted(masks, key=lambda x: x['area'], reverse=True)
    if is_few_shot:
        filtered_masks = _filter_overlapping_segments(masks_sorted, overlap_threshold=0.6)
        print(f"SAM: {len(masks)} → {len(filtered_masks)} masks after overlap filtering")
        return filtered_masks
    return masks_sorted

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
# ImageNet ResNet backbone (for few-shot prototype embedding)
# -------------------------
_IMAGENET_BACKBONE = None
_IMAGENET_TF = None
def _get_imagenet_backbone(device: str):
    global _IMAGENET_BACKBONE, _IMAGENET_TF
    if _IMAGENET_BACKBONE is None:
        weights = tvm.ResNet50_Weights.IMAGENET1K_V2
        model = tvm.resnet50(weights=weights)
        backbone = torch.nn.Sequential(*(list(model.children())[:-1]))  # [N,2048,1,1]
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
    feats = backbone(batch).view(len(pils), -1).detach().cpu()
    feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats

def _iou(box1, box2):
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    inter_w = max(0, inter_x_max - inter_x_min)
    inter_h = max(0, inter_y_max - inter_y_min)
    inter = inter_w * inter_h
    area1 = max(0, (x1_max - x1_min)) * max(0, (y1_max - y1_min))
    area2 = max(0, (x2_max - x2_min)) * max(0, (y2_max - y2_min))
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def _apply_nms(segments, preds, iou_threshold=0.5):
    """
    Apply Non-Maximum Suppression to remove duplicate detections.
    segments: list of CHW uint8 tensors with background set to 188
    preds: list of (label, confidence) aligned to segments
    Returns: list of kept indices
    """
    if not segments or not preds:
        return []
    # Build bboxes per segment from 2D mask (any channel != 188)
    bboxes = []
    for i, (label, conf) in enumerate(preds):
        if i >= len(segments):
            continue
        seg = segments[i]  # [C,H,W]
        # 2D foreground mask: any channel != 188
        mask2d = (seg.permute(1, 2, 0) != 188).any(dim=2)  # [H,W] bool
        ys, xs = torch.where(mask2d)
        if ys.numel() == 0:
            continue
        y_min, y_max = int(ys.min().item()), int(ys.max().item())
        x_min, x_max = int(xs.min().item()), int(xs.max().item())
        bboxes.append((i, conf, (x_min, y_min, x_max, y_max)))

    # sort by confidence desc
    bboxes.sort(key=lambda x: x[1], reverse=True)

    keep = []
    while bboxes:
        cur = bboxes.pop(0)
        keep.append(cur[0])
        bboxes = [b for b in bboxes if _iou(cur[2], b[2]) < iou_threshold]
    return keep

# -------------------------
# Zero-shot models
# -------------------------
_RESNET_PROC = AutoImageProcessor.from_pretrained(
    "microsoft/resnet-50", use_safetensors=True, trust_remote_code=False
)
_RESNET = AutoModelForImageClassification.from_pretrained(
    "microsoft/resnet-50", use_safetensors=True, trust_remote_code=False
).eval()

_ZS_CLASSIFIER = pipeline("zero-shot-classification", model="typeform/distilbert-base-uncased-mnli")

_DEFAULT_CANDIDATES = ["car","cat","tree","dog","building","person","sky","ground","hardware","headphone"]

# -------------------------
# Main entry
# -------------------------
def count_objects(
    image_path: str,
    item_type: str,
    mode: str = "basic",
    sam_params: dict | None = None,
    few_shot_profile: str | None = None,
    user_prompt: str = "",
    safety_overrides: dict | None = None,
):
    """
    Two clear flows:

    1) If profile has a trained few-shot ResNet-50 head -> SAM → ResNet-50 (few-shot head)
       If profile exists but no head -> prototype few-shot (ImageNet features)

    2) Otherwise -> ORIGINAL ZERO-SHOT:
       SAM → ResNet-50 → DistilBERT MNLI zero-shot on the ResNet label string
    """
    with LAT.labels("count_objects", PIPELINE_VERSION).time():
        # ── SAFETY GATE (authoritative; BEFORE any heavy work) ────────────────
        DEBUG = os.getenv("SAFETY_DEBUG","0").lower() in ("1","true","yes","on")
        safety_start_time = time.time()
        if DEBUG:
            print("[safety] env", {
                "FAIL_CLOSED": os.getenv("SAFETY_FAIL_CLOSED"),
                "DISABLE_VISION": os.getenv("SAFETY_DISABLE_VISION"),
                "DISABLE_QUICK": os.getenv("SAFETY_DISABLE_QUICK"),
                "VISION_THRESHOLD": os.getenv("SAFETY_VISION_THRESHOLD"),
                "QUICK_THRESHOLD": os.getenv("SAFETY_QUICK_THRESHOLD"),
            })
            print("[safety] calling should_block", {
                "item_type": item_type,
                "user_prompt": user_prompt,
                "image_path": image_path,
            })

        decision = should_block(
            image_path=image_path,
            item_type=item_type,
            user_prompt=user_prompt or "",
            overrides=safety_overrides or {} 
        )

        if DEBUG:
            print("[safety] decision:", decision)

        inference_times['safety_check'] = time.time() - safety_start_time
        models_used.append("safety-guard")
        if decision.get("block", False):
            reason = decision.get("reason", "unknown")
            # Only allow block reasons: text, quick, vision
            if reason not in ("text", "quick", "vision"):
                # If not a valid reason, do not block
                return {
                    'count': 0,
                    'count_confidence': 0.0,
                    'labels': [],
                    'segments': 0,
                    'segment_sources': [],
                    'inference_mode': None,
                    'few_shot_profile': None,
                    'safety_blocked': False,
                    'block_reason': None,
                    'message': None,
                    'segmentation_filename': None,
                    'matched_segment_filenames': [],
                    'matched_segments': [],
                    'matched_segments_merged_filename': None,
                    'inference_times': {},
                    'models_used': [],
                }
            MISUSE.labels(reason, PIPELINE_VERSION).inc()
            REQS.labels("count_objects", "true", reason, PIPELINE_VERSION).inc()
            return {
                'count': None,
                'count_confidence': None,
                'labels': [],
                'segments': 0,
                'segment_sources': [],
                'inference_mode': None,
                'few_shot_profile': None,
                'safety_blocked': True,
                'block_reason': reason,
                'details': decision.get("details", {}),
                'message': 'Counting of military vehicles (direct or via parts) is not supported.',
                'segmentation_filename': None,
                'matched_segment_filenames': [],
                'matched_segments': [],
                'matched_segments_merged_filename': None,
                'inference_times': {},
                'models_used': [],
            }

        REQS.labels("count_objects", "false", "none", PIPELINE_VERSION).inc()

        # Load & (optionally) downscale image
        image = Image.open(image_path).convert("RGB")
        if max(image.size) > MAX_SIDE:
            image = image.copy()
            image.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)

        H, W = image.size[1], image.size[0]
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        run_id = uuid.uuid4().hex[:8]

        # --- SAM masks
        start_time = time.time()
        sam = _get_sam()
        inference_times['sam_load'] = time.time() - start_time

        image_np = np.array(image).astype(np.float32)
        masks_sorted = _gen_masks(image_np, sam, mode=mode, few_shot_profile=few_shot_profile)
        pan = _make_panoptic(H, W, masks_sorted, TOP_N)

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

        # --- Build crops (mask background to 188)
        pan_t = torch.from_numpy(pan)
        img_tensor = tf.PILToTensor()(image)  # [C,H,W] uint8
        segments = []
        segment_areas = []  # in pixels, original image space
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
            segment_areas.append(int(mask_full.sum().item()))

        # Early return if no segments
        if not segments:
            return {
                'count': 0,
                'count_confidence': 0.0,
                'labels': [],
                'segments': 0,
                'segment_sources': [],
                'inference_mode': 'few-shot-resnet' if few_shot_profile else 'zero-shot',
                'few_shot_profile': few_shot_profile or None,
                'safety_blocked': False,
                'block_reason': None,
                'message': None,
                'segmentation_filename': seg_filename,
                'matched_segment_filenames': [],
                'matched_segments': [],
                'matched_segments_merged_filename': None,
            }

        # ------------------------------------------
        # PATH A: Few-shot (trained head if available)
        # ------------------------------------------
        profile = (few_shot_profile or "").strip()
        ckpt_path = fs_ckpt_path(profile) if profile else None
        ckpt_exists = bool(ckpt_path and os.path.exists(ckpt_path))

        if profile and ckpt_exists:
            try:
                infer = ResNetFewShotInfer(profile)
                models_used.append("ResNet-50_fewshot")
                pil_crops = [_tensor_to_pil(seg) for seg in segments]

                start_time = time.time()
                preds = infer.predict_labels(pil_crops)  # list[(label, conf)]
                inference_times["ResNet-50_fewshot"] = time.time() - start_time

                # Apply Non-Maximum Suppression to remove duplicates
                nms_indices = _apply_nms(segments, preds, iou_threshold=0.4)

                canonical = (item_type or "").strip().lower()
                total_px = H * W
                passed = []
                conf_values = []

                # create label/conf arrays aligned to segments
                all_labels = [p[0] for p in preds]
                all_confs = [float(p[1]) for p in preds]

                for i in nms_indices:
                    if i < len(preds):
                        label_i, conf_i = preds[i]
                        label_lc = (label_i or "").strip().lower()
                        area_frac = segment_areas[i] / max(total_px, 1) if i < len(segment_areas) else 0.0
                        if (label_lc == canonical and
                            conf_i >= FS_MIN_CONF and
                            area_frac >= FS_MIN_AREA_FRAC):
                            passed.append(i)
                            conf_values.append(conf_i)

                count = len(passed)
                count_confidence = float(sum(conf_values) / len(conf_values)) if conf_values else 0.0

                # Save matched crops
                matched_segment_filenames, matched_segments_meta = [], []
                try:
                    for idx in passed:
                        seg = segments[idx]
                        seg_np = seg.detach().cpu().permute(1, 2, 0).numpy()
                        seg_np = np.clip(seg_np, 0, 255).astype(np.uint8)
                        seg_img = Image.fromarray(seg_np)
                        match_filename = f"{base_name}_{run_id}_match_{idx}.png"
                        seg_img.save(os.path.join(os.path.dirname(image_path), match_filename))
                        matched_segment_filenames.append(match_filename)
                        lab = all_labels[idx] if idx < len(all_labels) else canonical
                        conf = all_confs[idx] if idx < len(all_confs) else None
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

                return {
                    'count': count,
                    'count_confidence': count_confidence,
                    'labels': all_labels,
                    'segments': len(segments),
                    'segment_sources': ['few-shot-resnet'] * len(segments),
                    'inference_mode': 'few-shot-resnet',
                    'few_shot_profile': profile,
                    'safety_blocked': False,
                    'block_reason': None,
                    'message': None,
                    'segmentation_filename': seg_filename,
                    'matched_segment_filenames': matched_segment_filenames,
                    'matched_segments': matched_segments_meta,
                    'matched_segments_merged_filename': None,
                    'inference_times': inference_times,
                    'models_used': models_used,
                }
            except Exception:
                # fall through to proto or zero-shot
                pass

        # ------------------------------------------
        # PATH A2: Few-shot prototypes (no checkpoint, but exemplars exist)
        # ------------------------------------------
        if profile:
            try:
                fs = FewShotManager()
                exmap = fs.get_exemplar_map(profile) or {}
                valid = {lab: [p for p in (paths or []) if os.path.exists(p)] for lab, paths in exmap.items()}
                valid = {lab: paths for lab, paths in valid.items() if paths}
                if valid:
                    # Build class prototypes
                    proto_labels = sorted(valid.keys())
                    proto_vecs = []
                    for lab in proto_labels:
                        imgs = []
                        for p in valid[lab]:
                            try: imgs.append(Image.open(p).convert("RGB"))
                            except: pass
                        if not imgs: continue
                        feats = _embed_pil_images(imgs, _DEVICE)
                        if feats.numel() == 0: continue
                        proto = feats.mean(dim=0, keepdim=True)
                        proto = torch.nn.functional.normalize(proto, dim=-1)
                        proto_vecs.append(proto)
                    if proto_vecs:
                        prototypes = torch.cat(proto_vecs, dim=0)  # [C, 2048]
                        pil_crops = [_tensor_to_pil(seg) for seg in segments]
                        seg_feats = _embed_pil_images(pil_crops, _DEVICE)  # [S,2048]
                        sims = torch.matmul(seg_feats, prototypes.T)  # cosine sim
                        best_sim, best_idx = sims.max(dim=-1) if sims.numel() else (torch.tensor([]), torch.tensor([]))
                        if sims.numel() and prototypes.shape[0] >= 2:
                            top2 = torch.topk(sims, k=2, dim=-1)
                            second_sim = top2.values[:, 1]
                        else:
                            second_sim = torch.zeros_like(best_sim)

                        final_labels, final_confs, segment_sources = [], [], []
                        for j in range(len(segments)):
                            if sims.numel() == 0:
                                final_labels.append("")
                                final_confs.append(0.0)
                            else:
                                li = int(best_idx[j].item())
                                lab = proto_labels[li] if li < len(proto_labels) else ""
                                conf = float((best_sim[j].item() + 1.0) / 2.0)  # map to [0,1]
                                final_labels.append(lab)
                                final_confs.append(conf)
                            segment_sources.append("few-shot-proto")

                        canonical = (item_type or "").strip()
                        canon_lc = canonical.lower()
                        total_px = H * W
                        area_ok = [(segment_areas[i] / max(total_px, 1)) >= FS_MIN_AREA_FRAC for i in range(len(segments))]

                        margins = []
                        if sims.numel():
                            for j in range(len(segments)):
                                sec = float((second_sim[j].item() + 1.0) / 2.0) if second_sim.numel() else 0.0
                                margins.append(max(0.0, final_confs[j] - sec))
                        else:
                            margins = [0.0 for _ in range(len(segments))]

                        passed = [i for i, (l, c) in enumerate(zip(final_labels, final_confs))
                                  if (l or "").strip().lower() == canon_lc
                                  and (c is None or c >= FS_MIN_CONF)
                                  and area_ok[i]
                                  and (margins[i] >= FS_MIN_MARGIN if i < len(margins) else True)]

                        # Optional: zero-shot validator gate
                        if FS_USE_VALIDATOR and passed:
                            pil_crops = [_tensor_to_pil(seg) for seg in segments]
                            vetted = []
                            for i in passed:
                                try:
                                    inputs_seg = _RESNET_PROC(images=pil_crops[i], return_tensors="pt")
                                    with torch.no_grad():
                                        logits = _RESNET(**inputs_seg).logits
                                        pred_idx = int(torch.argmax(logits, dim=-1).item())
                                        pred_label = _RESNET.config.id2label[pred_idx]
                                    zs = _ZS_CLASSIFIER(pred_label, candidate_labels=[canonical, "other"])
                                    labels = zs.get("labels", [])
                                    scores = zs.get("scores", [])
                                    score_map = {labels[k]: scores[k] for k in range(len(labels))}
                                    if score_map.get(canonical, 0.0) >= FS_ZS_MIN:
                                        vetted.append(i)
                                except Exception:
                                    vetted.append(i)
                            passed = vetted

                        count = len(passed)
                        try:
                            conf_values = [final_confs[i] for i in passed if final_confs[i] is not None]
                            count_confidence = float(sum(conf_values) / len(conf_values)) if conf_values else 0.0
                        except Exception:
                            count_confidence = 0.0

                        matched_segment_filenames, matched_segments_meta = [], []
                        try:
                            for idx, (seg, lab) in enumerate(zip(segments, final_labels)):
                                if idx not in passed:
                                    continue
                                seg_np = seg.detach().cpu().permute(1, 2, 0).numpy()
                                seg_np = np.clip(seg_np, 0, 255).astype(np.uint8)
                                seg_img = Image.fromarray(seg_np)
                                match_filename = f"{base_name}_{run_id}_match_{idx}.png"
                                seg_img.save(os.path.join(os.path.dirname(image_path), match_filename))
                                matched_segment_filenames.append(match_filename)
                                conf = final_confs[idx] if idx < len(final_confs) else None
                                matched_segments_meta.append({
                                    'filename': match_filename,
                                    'label': lab,
                                    'predicted_class': lab,
                                    'class_conf': conf,
                                    'label_conf': conf,
                                    'source': 'few-shot-proto',
                                })
                        except Exception:
                            matched_segment_filenames, matched_segments_meta = [], []

                        return {
                            'count': count,
                            'count_confidence': count_confidence,
                            'labels': final_labels,
                            'segments': len(segments),
                            'segment_sources': segment_sources,
                            'inference_mode': 'few-shot-proto',
                            'few_shot_profile': profile,
                            'safety_blocked': False,
                            'block_reason': None,
                            'message': None,
                            'segmentation_filename': seg_filename,
                            'matched_segment_filenames': matched_segment_filenames,
                            'matched_segments': matched_segments_meta,
                            'matched_segments_merged_filename': None,
                            'inference_times': inference_times,
                            'models_used': models_used,
                        }
            except Exception:
                # fall through to zero-shot
                pass

        # ------------------------------------------
        # PATH B: ORIGINAL ZERO-SHOT
        # ------------------------------------------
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

        candidate_labels = list(_DEFAULT_CANDIDATES)

        labels = []
        label_confs = []
        for predicted_class in predicted_classes:
            try:
                result = _ZS_CLASSIFIER(predicted_class, candidate_labels=candidate_labels)
                label = result["labels"][0]
                score = result["scores"][0] if "scores" in result and len(result["scores"]) > 0 else None
            except Exception:
                label, score = "", None
            labels.append(label)
            label_confs.append(score)

        base_dir = os.path.dirname(image_path)
        matched_segment_filenames: list[str] = []
        matched_segments_meta: list[dict] = []
        merged_matches_filename = None

        for idx, (seg, lab, pclass) in enumerate(zip(segments, labels, predicted_classes)):
            if lab != item_type:
                continue
            try:
                seg_np = seg.detach().cpu().permute(1, 2, 0).numpy()
                seg_np = np.clip(seg_np, 0, 255).astype(np.uint8)
                seg_img = Image.fromarray(seg_np)
                match_filename = f"{base_name}_{run_id}_match_{idx}.png"
                seg_img.save(os.path.join(base_dir, match_filename))
                matched_segment_filenames.append(match_filename)
                matched_segments_meta.append({
                    'filename': match_filename,
                    'label': lab,
                    'predicted_class': pclass,
                    'class_conf': predicted_class_confs[idx] if idx < len(predicted_class_confs) else None,
                    'label_conf': label_confs[idx] if idx < len(label_confs) else None,
                    'source': 'zero-shot',
                })
            except Exception:
                continue

        if len(matched_segment_filenames) > 0:
            try:
                tile_w = 224
                tile_img_h = 224
                caption_h = 28
                tile_h = tile_img_h + caption_h
                cols = min(3, max(1, len(matched_segment_filenames)))
                rows = (len(matched_segment_filenames) + cols - 1) // cols
                merged = Image.new('RGB', (cols * tile_w, rows * tile_h), color=(245, 245, 247))
                draw = ImageDraw.Draw(merged)
                try:
                    font = ImageFont.load_default()
                except Exception:
                    font = None
                for i, fname in enumerate(matched_segment_filenames):
                    try:
                        pth = os.path.join(base_dir, fname)
                        im = Image.open(pth).convert('RGB')
                        im.thumbnail((tile_w, tile_img_h), Image.Resampling.LANCZOS)
                        cell_x = (i % cols) * tile_w
                        cell_y = (i // cols) * tile_h
                        x = cell_x + (tile_w - im.width) // 2
                        y = cell_y + caption_h + (tile_img_h - im.height) // 2
                        merged.paste(im, (x, y))
                        meta = matched_segments_meta[i]
                        caption = f"{meta.get('label','')}: {meta.get('predicted_class','')}"
                        if font:
                            try:
                                bbox = draw.textbbox((0,0), caption, font=font)
                                text_w = bbox[2]-bbox[0]
                                text_h = bbox[3]-bbox[1]
                            except Exception:
                                text_w = len(caption) * 6
                                text_h = 10
                            tx = cell_x + (tile_w - text_w)//2
                            ty = cell_y + max(0, (caption_h - text_h)//2)
                            try:
                                draw.text((tx, ty), caption, fill=(0,0,0), font=font, stroke_width=2, stroke_fill=(255,255,255))
                            except TypeError:
                                draw.text((tx+1, ty+1), caption, fill=(255,255,255), font=font)
                                draw.text((tx, ty), caption, fill=(0,0,0), font=font)
                    except Exception:
                        continue
                merged_matches_filename = f"{base_name}_{run_id}_matches.png"
                merged.save(os.path.join(base_dir, merged_matches_filename))
            except Exception:
                merged_matches_filename = None

        count = sum(1 for lab in labels if lab == item_type)
        try:
            conf_values = [c for l, c in zip(labels, label_confs) if l == item_type and c is not None]
            count_confidence = float(sum(conf_values) / len(conf_values)) if conf_values else 0.0
        except Exception:
            count_confidence = 0.0

        return {
            'count': count,
            'count_confidence': count_confidence,
            'labels': labels,
            'segments': len(segments),
            'segment_sources': ['zero-shot'] * len(segments),
            'inference_mode': 'zero-shot',
            'few_shot_profile': None,
            'safety_blocked': False,
            'block_reason': None,
            'message': None,
            'segmentation_filename': seg_filename,
            'matched_segment_filenames': matched_segment_filenames,
            'matched_segments': matched_segments_meta,
            'matched_segments_merged_filename': merged_matches_filename,
            'inference_times': inference_times,
            'models_used': models_used,
        }
