# routers.py
import os
import uuid
import time
# from app import app
from . import app
from flask import request, jsonify, send_from_directory
from flask_restx import Resource, fields, Namespace
from werkzeug.exceptions import BadRequest
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage
from models.model import count_objects ,REQS
from prometheus_client import Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
# Few-shot profile manager
from models.fewshot import FewShotManager
fs_mgr = FewShotManager()
# ResNet-50 few-shot trainer - FIX THIS IMPORT
from models.resnet_fewshot import train_resnet_head, TrainConfig, has_checkpoint
# Add this import at the top of routes.py with other imports
from PIL import Image


# Access Api via app.api
api = app.api

# ==== Namespaces ====
count_ns   = Namespace("Counting",  path="/Counting",  description="Endpoints for counting objects in images")
correct_ns = Namespace("Correction", path="/Correction", description="Endpoints for correcting object counts")
auth_ns    = Namespace("Auth",      path="/Auth",      description="User authentication and history endpoints")
fewshot_ns = Namespace("FewShot",   path="/FewShot",   description="Manage few-shot profiles")

api.add_namespace(count_ns)
api.add_namespace(correct_ns)
api.add_namespace(auth_ns)
api.add_namespace(fewshot_ns)

# ==== Uploads ====
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# ==== Model + DB ====
from models.model import count_objects
from models.db import (
    save_result,
    update_correction,
    create_user,
    verify_user,
    get_user_by_email,
    get_password_for_email,
    get_results_for_user,
    results_collection,
)



# -----------------
# Metrics
# -----------------
SAM_ACCURACY = Gauge("sam_model_accuracy", "Sam Model accuracy")
SAM_PRECISION = Gauge("sam_model_precision", "Sam Model precision")
SAM_RECALL = Gauge("sam_model_recall", "Sam Model recall")

SAFETY_MODEL_ACCURACY = Gauge("safety_model_accuracy", "Accuracy of Safety model from metrics.json")

ZERO_SHOT_ACCURACY = Gauge("zero_shot_model_accuracy", "Zero-Shot Model accuracy")
ZERO_SHOT_PRECISION = Gauge("zero_shot_model_precision", "Zero-Shot Model precision")
ZERO_SHOT_RECALL = Gauge("zero_shot_model_recall", "Zero-Shot Model recall")

RESNET_ACCURACY = Gauge("resnet_model_accuracy", "Resnet Model accuracy")
RESNET_PRECISION = Gauge("resnet_model_precision", "Resnet Model precision")
RESNET_RECALL = Gauge("resnet_model_recall", "Resnet Model recall")
PRECISION = Gauge("model_precision", "Model precision")

MODEL_CONFIDENCE = Gauge(
    "model_confidence",
    "Model confidence per predicted label",
    ["label"]
)

INFERENCE_TIME = Histogram(
    "model_inference_time_seconds",
    "Time taken for model inference",
    ["model"]
)

OVERALL_LATENCY = Histogram(
    "overall_response_time_seconds",
    "Overall API response time"
)

IMAGE_WIDTH  = Gauge("image_width_px",  "Width of processed images in pixels")
IMAGE_HEIGHT = Gauge("image_height_px", "Height of processed images in pixels")

OBJECT_TYPE = Gauge(
    "object_type_counted",
    "Number of objects counted by type",
    ["type"]
)

COUNT_RESULT = Gauge("predicted_object_count", "Count of objects determined by the app")
SEGMENTS_FOUND = Gauge("segments_found", "Number of segments found in the image")
DIFFERENT_OBJECT_TYPES = Gauge("different_object_types", "Number of different object types found")
AVG_SEGMENT_RES = Gauge("avg_segment_resolution", "Average segment resolution")

MODELS_USED = Gauge(
    "models_used_in_pipeline",
    "Types of models used in the pipeline",
    ["model"]
)

model_metrics = {
    "resnet50": {"accuracy": [], "precision": [], "recall": []},
    "sam": {"accuracy": [], "precision": [], "recall": []},
    "zero_shot": {"accuracy": [], "precision": [], "recall": []}
}

# -----------------
# Parsers
# -----------------
ALLOWED_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')

def _unique_filename(original_name: str) -> str:
    base = secure_filename(original_name or 'upload')
    name, ext = os.path.splitext(base)
    suffix = uuid.uuid4().hex[:8]
    return f"{name}_{suffix}{ext or ''}"

# Counting parsers
count_parser = count_ns.parser()
count_parser.add_argument('item_type', type=str, required=True, help='Type of item to count')
count_parser.add_argument('image', location='files', type=FileStorage, required=True, help='Image file')
count_parser.add_argument('mode', type=str, required=False, default='basic', help='basic or advanced')
count_parser.add_argument('user_prompt', type=str, required=False, help='Optional free-form text the user entered')
# NOTE: few_shot_profile is no longer required from client; backend derives from item_type if advanced
count_parser.add_argument('few_shot_profile', type=str, required=False, help='(optional) legacy - ignored if advanced and empty')
count_parser.add_argument('points_per_side', type=int, required=False)
count_parser.add_argument('pred_iou_thresh', type=float, required=False)
count_parser.add_argument('stability_score_thresh', type=float, required=False)
count_parser.add_argument('min_mask_region_area', type=int, required=False)
count_parser.add_argument('max_masks', type=int, required=False)

batch_count_parser = count_ns.parser()
batch_count_parser.add_argument('item_type', type=str, required=True, help='Type of item to count')
batch_count_parser.add_argument('images', location='files', type=FileStorage, required=True, action='append', help='Image files')
batch_count_parser.add_argument('mode', type=str, required=False, default='basic')
batch_count_parser.add_argument('user_prompt', type=str, required=False)
batch_count_parser.add_argument('few_shot_profile', type=str, required=False)
batch_count_parser.add_argument('points_per_side', type=int, required=False)
batch_count_parser.add_argument('pred_iou_thresh', type=float, required=False)
batch_count_parser.add_argument('stability_score_thresh', type=float, required=False)
batch_count_parser.add_argument('min_mask_region_area', type=int, required=False)
batch_count_parser.add_argument('max_masks', type=int, required=False)

# Few-shot parsers
create_parser = fewshot_ns.parser()
create_parser.add_argument('name', type=str, required=True, help='Profile name')

multi_add_parser = fewshot_ns.parser()
multi_add_parser.add_argument('name',  type=str, required=True, location='form', help='Profile name')
multi_add_parser.add_argument('label', type=str, required=True, location='form', help='Class label')
multi_add_parser.add_argument('image',  location='files', type=FileStorage, required=False, help='One exemplar image (repeatable)')
multi_add_parser.add_argument('images', location='files', type=FileStorage, required=False, action='append', help='Multiple exemplar images')

train_parser = fewshot_ns.parser()
train_parser.add_argument('name', type=str, required=True, help='Profile name to train')
train_parser.add_argument('epochs', type=int, required=False, default=10)
train_parser.add_argument('lr', type=float, required=False, default=1e-3)
train_parser.add_argument('batch_size', type=int, required=False, default=16)
train_parser.add_argument('weight_decay', type=float, required=False, default=1e-4)
train_parser.add_argument('unfreeze_last_block', type=str, required=False, default="false",
                          help="true/false (case-insensitive)")

del_parser = fewshot_ns.parser()
del_parser.add_argument('name', type=str, required=True, help='Profile name to delete')

ex_parser = fewshot_ns.parser()
ex_parser.add_argument("profile", type=str, required=True, help="Few-shot profile name")

# ----------------- For Security ------------------
# routes.py

# --- augment parsers ---
for P in (count_parser, batch_count_parser):
    P.add_argument('safety_preset', type=str, required=False,
                   help='One of: text | quick | vision | vision-fail-closed | allow')
    P.add_argument('safety_disable_vision', type=str, required=False)
    P.add_argument('safety_disable_quick', type=str, required=False)
    P.add_argument('safety_fail_closed', type=str, required=False)
    P.add_argument('safety_debug', type=str, required=False)
    P.add_argument('safety_quick_threshold', type=float, required=False)
    P.add_argument('safety_vision_threshold', type=float, required=False)
    P.add_argument('safety_force_reason', type=str, required=False)  # optional testing shortcut

def _to_bool(v):
    return str(v).lower() in ("1","true","yes","on","y")

def _derive_overrides(args):
    """
    Build a per-request overrides dict from query/form args, including presets.
    """
    preset = (args.get('safety_preset') or '').strip().lower()
    o = {}

    # Presets map exactly to the recipes you provided
    if preset == "text":
        o.update({
            "disable_vision": True,
            "disable_quick": True,
            "fail_closed": False,
            "debug": True,
        })
    elif preset == "quick":
        o.update({
            "disable_vision": True,
            "disable_quick": False,
            "quick_threshold": 0.05,
            "fail_closed": False,
            "debug": True,
        })
    elif preset == "vision":
        o.update({
            "disable_vision": False,
            "disable_quick": True,
            "vision_threshold": 0.20,
            "fail_closed": False,
            "debug": True,
        })
    elif preset in ("vision-fail-closed","fail-closed"):
        o.update({
            "disable_vision": False,
            "disable_quick": True,
            "fail_closed": True,
            "debug": True,
        })
    elif preset in ("allow","normal","pass"):
        o.update({
            "enforce": False, 
            "disable_vision": False,
            "disable_quick": False,
            "fail_closed": False,
            "vision_threshold": 0.99,
            "quick_threshold": 0.95,
            "debug": True,
        })

    # Raw overrides win if supplied
    if args.get('safety_disable_vision') is not None:
        o["disable_vision"] = _to_bool(args.get('safety_disable_vision'))
    if args.get('safety_disable_quick') is not None:
        o["disable_quick"] = _to_bool(args.get('safety_disable_quick'))
    if args.get('safety_fail_closed') is not None:
        o["fail_closed"] = _to_bool(args.get('safety_fail_closed'))
    if args.get('safety_debug') is not None:
        o["debug"] = _to_bool(args.get('safety_debug'))
    if args.get('safety_quick_threshold') is not None:
        o["quick_threshold"] = float(args.get('safety_quick_threshold'))
    if args.get('safety_vision_threshold') is not None:
        o["vision_threshold"] = float(args.get('safety_vision_threshold'))
    if args.get('safety_force_reason'):
        o["force_reason"] = str(args.get('safety_force_reason')).strip().lower()

    return o or None


# -----------------
# Helpers
# -----------------
def compute_average_metrics():
    """Calculate average accuracy, precision, and recall across all models."""
    avg = {"accuracy": 0, "precision": 0, "recall": 0}
    for metric in ["accuracy", "precision", "recall"]:
        total_sum = 0
        total_count = 0
        for model in model_metrics.values():
            values = model[metric]
            if values:
                total_sum += sum(values) / len(values)
                total_count += 1
        avg[metric] = round(total_sum / total_count, 4) if total_count > 0 else 0
    return avg

def _persist_result_fields(result_id, model_name, fs_profile, result_dict):
    """Add computed fields to the result doc (post-insert) for history filtering."""
    try:
        if results_collection is not None:
            results_collection.update_one(
                {'_id': result_id},
                {'$set': {
                    'result_id': str(result_id),
                    'model_name': model_name,
                    'few_shot_profile': fs_profile,
                    'labels': result_dict.get('labels'),
                    'segments': result_dict.get('segments'),
                    'segment_sources': result_dict.get('segment_sources'),
                    'count': result_dict.get('count'),
                    'count_confidence': result_dict.get('count_confidence'),
                }}
            )
    except Exception:
        pass

def _serialize_for_response(host, filename, seg_filename, matched_segment_image_paths, matched_segments_meta, merged_matches_path):
    image_url = f"{host}/uploads/{filename}"
    segmentation_url = f"{host}/uploads/{seg_filename}" if seg_filename else None
    matched_segment_urls = [f"{host}/{p}" for p in (matched_segment_image_paths or [])]
    matched_segments = [
        {
            'url': f"{host}/uploads/{m.get('filename')}",
            'label': m.get('label'),
            'predicted_class': m.get('predicted_class'),
            'label_conf': m.get('label_conf'),
            'class_conf': m.get('class_conf'),
            'source': m.get('source'),
            'path': f"uploads/{m.get('filename')}"
        }
        for m in (matched_segments_meta or [])
    ]
    merged_matches_url = f"{host}/{merged_matches_path}" if merged_matches_path else None
    return image_url, segmentation_url, matched_segment_urls, matched_segments, merged_matches_url
# Add these utility functions to routes.py

def check_profile_status(profile_name: str):
    """
    Check if a profile exists and is trained
    """
    
    profile_dir = os.path.join(fs_mgr.root, profile_name)
    
    exists = os.path.exists(profile_dir)
    trained = has_checkpoint(profile_name)
    has_images = False
    
    if exists:
        # Check if profile has images by looking at exemplar map
        exmap = fs_mgr.get_exemplar_map(profile_name) or {}
        has_images = any(len(paths) > 0 for paths in exmap.values())
    
    return {
        'profile_exists': exists,
        'has_images': has_images,
        'is_trained': trained,
        'profile_path': profile_dir
    }

def train_profile_from_images(profile_name: str):
    """
    Train a few-shot model from images in a profile folder
    """
    
    # Get the exemplar map from the profile
    exmap = fs_mgr.get_exemplar_map(profile_name) or {}
    
    if not exmap:
        raise ValueError(f"No exemplars found in profile: {profile_name}")
    
    # Count total images
    total_images = sum(len(paths) for paths in exmap.values())
    if total_images == 0:
        raise ValueError(f"No images found in profile: {profile_name}")
    
    # Train the model with optimized parameters
    cfg = TrainConfig(
        epochs=20,  # Increased for better fine-tuning
        lr=1e-4,    # Lower learning rate
        batch_size=8,
        unfreeze_last_block=True,  # Unfreeze last layers
        weight_decay=1e-4
    )
    
    result = train_resnet_head(profile_name, exmap, cfg)
    
    return result is not None
def _resolve_profile_from_item(item_type: str) -> str | None:
    """Return existing profile name that equals item_type (case-insensitive), or None."""
    try:
        it = (item_type or "").strip().lower()
        for name in fs_mgr.list_profiles() or []:
            if (name or "").strip().lower() == it:
                # Check if this profile has images and is trained
                status = check_profile_status(name)
                if status['has_images'] and status['is_trained']:
                    return name
                elif status['has_images'] and not status['is_trained']:
                    # Auto-train if images exist but no checkpoint
                    try:
                        if train_profile_from_images(name):
                            return name
                    except Exception:
                        pass
    except Exception:
        pass
    return None

def _profile_has_trained_checkpoint(name: str) -> bool:
    try:
        return fs_mgr.has_resnet_checkpoint(name)
    except Exception:
        return False

# -------------------------
# Counting: Batch endpoint
# -------------------------
@count_ns.route('/batch_count')
class BatchCountResource(Resource):
    @count_ns.expect(batch_count_parser)
    @count_ns.doc(description="Upload multiple images and get object counts for each")
    def post(self):
        try:
            try:
                args = batch_count_parser.parse_args()
            except BadRequest as e:
                return {'error': 'Input payload validation failed', 'message': str(e)}, 400

            item_type = args.get('item_type')
            image_files = request.files.getlist('images')
            user_id = request.form.get("user_id")

            sam_params = {
                'points_per_side': args.get('points_per_side'),
                'pred_iou_thresh': args.get('pred_iou_thresh'),
                'stability_score_thresh': args.get('stability_score_thresh'),
                'min_mask_region_area': args.get('min_mask_region_area'),
                'max_masks': args.get('max_masks'),
            }
            mode = args.get('mode') or 'basic'
            few_shot_profile = (args.get('few_shot_profile') or '').strip()

            if not image_files:
                return {'error': 'Missing item_type or images'}, 400

            # Advanced flow (NO profile required from client)
            if (mode or '').lower() == 'advanced':
                if not item_type:
                    return {'error': 'item_type is required in advanced mode'}, 400
                # If client didn't provide a profile, derive from item_type
                if not few_shot_profile:
                    resolved = _resolve_profile_from_item(item_type)
                    if not resolved or not _profile_has_trained_checkpoint(resolved):
                        return {
                            'ok': False,
                            'action': 'needs_profile_samples',
                            'message': "I'm not able to recognize this image yet. Please upload sample images for training.",
                            'profile': item_type,
                            'item_type': item_type,
                            'hold_ms': 10000
                        }, 428
                    few_shot_profile = resolved

            results = []
            for image_file in image_files:
                if not hasattr(image_file, 'filename') or not image_file.filename:
                    continue
                if not image_file.filename.lower().endswith(ALLOWED_EXTS):
                    continue

                filename = _unique_filename(image_file.filename)
                image_path_abs = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                try:
                    image_file.save(image_path_abs)
                except Exception as e:
                    results.append({'filename': filename, 'error': f'Failed to save image: {str(e)}'})
                    continue

                try:
                    result = count_objects(
                        image_path_abs,
                        item_type,
                        mode=mode,
                        sam_params=sam_params,
                        few_shot_profile=few_shot_profile or None,
                        user_prompt=(args.get('user_prompt') or request.form.get('user_prompt') or ""),
                        safety_overrides=_derive_overrides(args)
                    )
                except Exception as e:
                    results.append({'filename': filename, 'error': f'Model error: {str(e)}'})
                    continue
                if result.get('safety_blocked'):
                    # do NOT save to DB or compute metrics for this item
                    host = request.host_url.rstrip('/')
                    results.append({
                        'filename': filename,
                        'safety_blocked': True,
                        'block_reason': result.get('block_reason'),
                        'message': result.get('message') or 'Request blocked by safety policy.',
                        'item_type': item_type,
                        # give the UI something to show
                        'image_url': f"{host}/uploads/{filename}",
                        # optional: echo the user's prompt back
                        'user_prompt': (args.get('user_prompt') or request.form.get('user_prompt') or None),
                        'details': result.get('details', {}),
                    })
                    continue

                # for DB
                db_image_path = f"uploads/{filename}"
                seg_filename = result.get('segmentation_filename')
                seg_image_path = f"uploads/{seg_filename}" if seg_filename else None
                matched_segment_filenames = result.get('matched_segment_filenames') or []
                matched_segment_image_paths = [f"uploads/{fn}" for fn in matched_segment_filenames]
                matched_segments_meta = result.get('matched_segments') or []
                merged_matches_filename = result.get('matched_segments_merged_filename')
                merged_matches_path = f"uploads/{merged_matches_filename}" if merged_matches_filename else None

                model_name = result.get('inference_mode') or ('few-shot' if few_shot_profile else 'zero-shot')
                fs_profile = result.get('few_shot_profile')

                try:
                    result_id = save_result(
                        db_image_path,
                        item_type,
                        result['count'],
                        "",
                        user_id,
                        segmentation_image_path=seg_image_path,
                        matched_segment_image_paths=matched_segment_image_paths,
                        matched_segments=matched_segments_meta,
                        matched_segments_merged_path=merged_matches_path,
                        count_confidence=result.get('count_confidence'),
                    )
                except Exception as e:
                    results.append({'filename': filename, 'error': f'Database error: {str(e)}'})
                    continue

                _persist_result_fields(result_id, model_name, fs_profile, result)

                host = request.host_url.rstrip('/')
                image_url, segmentation_url, matched_segment_urls, matched_segments, merged_matches_url = _serialize_for_response(
                    host, filename, seg_filename, matched_segment_image_paths, matched_segments_meta, merged_matches_path
                )

                results.append({
                    'filename': filename,
                    'result_id': str(result_id),
                    'count': result['count'],
                    'count_confidence': result.get('count_confidence'),
                    'labels': result['labels'],
                    'segments': result['segments'],
                    'segment_sources': result.get('segment_sources'),
                    'inference_mode': result.get('inference_mode'),
                    'model_name': model_name,
                    'few_shot_profile': fs_profile,
                    'image_url': image_url,
                    'segmentation_url': segmentation_url,
                    'matched_segment_urls': matched_segment_urls,
                    'matched_segments': matched_segments,
                    'matched_segments_merged_url': merged_matches_url,
                    'fs_debug': result.get('fs_debug')
                })

            return {'results': results}, 200
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': f'Unexpected error: {str(e)}'}, 500

# -------------------------
# Counting: Single endpoint
# -------------------------
@count_ns.route('/count')
class CountResource(Resource):
    @count_ns.expect(count_parser)
    @count_ns.doc(description="Upload an image and get object count, labels, and segments")
    def post(self):
        start_time = time.time()
        try:
            try:
                args = count_parser.parse_args()
            except BadRequest as e:
                return {'error': 'Input payload validation failed', 'message': str(e)}, 400

            item_type = args.get('item_type')
            image_file = args.get('image')
            user_id = request.form.get("user_id")

            sam_params = {
                'points_per_side': args.get('points_per_side'),
                'pred_iou_thresh': args.get('pred_iou_thresh'),
                'stability_score_thresh': args.get('stability_score_thresh'),
                'min_mask_region_area': args.get('min_mask_region_area'),
                'max_masks': args.get('max_masks'),
            }
            mode = args.get('mode') or 'basic'
            few_shot_profile = (args.get('few_shot_profile') or '').strip()

            # Enforce required item_type
            if not item_type:
                return {'error': 'Missing item_type'}, 400

            # Advanced flow (NO profile required from client)
            if (mode or '').lower() == 'advanced':
                if not few_shot_profile:
                    resolved = _resolve_profile_from_item(item_type)
                    if not resolved or not _profile_has_trained_checkpoint(resolved):
                        return {
                            'ok': False,
                            'action': 'needs_profile_samples',
                            'message': "I'm not able to recognize this image yet. Please upload sample images for training.",
                            'profile': item_type,
                            'item_type': item_type,
                            'hold_ms': 10000
                        }, 428
                    few_shot_profile = resolved

            if not image_file or not getattr(image_file, 'filename', ''):
                return {'error': 'No image uploaded'}, 400
            if not image_file.filename.lower().endswith(ALLOWED_EXTS):
                return {'error': 'Invalid file type'}, 400

            filename = _unique_filename(image_file.filename)
            upload_dir_abs = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'uploads')
            os.makedirs(upload_dir_abs, exist_ok=True)
            image_path_abs = os.path.join(upload_dir_abs, filename)

            try:
                image_file.save(image_path_abs)
            except Exception as e:
                return {'error': f'Failed to save image: {str(e)}'}, 500

            try:
                
                result = count_objects(
                    image_path_abs,
                    item_type,
                    mode=mode,
                    sam_params=sam_params,
                    few_shot_profile=few_shot_profile or None,
                    user_prompt=(args.get('user_prompt') or request.form.get('user_prompt') or ""),
                    safety_overrides=_derive_overrides(args)
                )
                
            except Exception as e:
                return {'error': f'Model error: {str(e)}'}, 500
            # If safety blocked, return early with clear status & headers; do not save or emit model metrics
            if result.get('safety_blocked'):
                reason = result.get('block_reason', 'unknown')
                REQS.labels("count_objects", "true", reason, os.getenv("PIPELINE_VERSION", "safety-feature")).inc()
                payload = {
                    "safety_blocked": True,
                    "block_reason": reason,
                    "message": result.get("message") or "Request blocked by safety policy.",
                    "pipeline_version": os.getenv("PIPELINE_VERSION", "safety-feature"),
                    "item_type": item_type,
                    "details": result.get("details", {}),
                }
                up = args.get('user_prompt') or request.form.get('user_prompt')
                if up:
                    payload["user_prompt"] = up
                return payload, 403, {
                    "X-Safety-Blocked": "1",
                    "X-Block-Reason": reason,
                    "X-Pipeline-Version": payload["pipeline_version"]
                }
            REQS.labels(
                "count_objects", "false", "none", os.getenv("PIPELINE_VERSION", "safety-feature")
            ).inc()


            db_image_path = f"uploads/{filename}"
            seg_filename = result.get('segmentation_filename')
            seg_image_path = f"uploads/{seg_filename}" if seg_filename else None
            matched_segment_filenames = result.get('matched_segment_filenames') or []
            matched_segment_image_paths = [f"uploads/{fn}" for fn in matched_segment_filenames]
            matched_segments_meta = result.get('matched_segments') or []
            merged_matches_filename = result.get('matched_segments_merged_filename')
            merged_matches_path = f"uploads/{merged_matches_filename}" if merged_matches_filename else None

            model_name = result.get('inference_mode') or ('few-shot' if few_shot_profile else 'zero-shot')
            fs_profile = result.get('few_shot_profile')

            try:
                result_id = save_result(
                    db_image_path,
                    item_type,
                    result['count'],
                    "",
                    user_id,
                    segmentation_image_path=seg_image_path,
                    matched_segment_image_paths=matched_segment_image_paths,
                    matched_segments=matched_segments_meta,
                    matched_segments_merged_path=merged_matches_path,
                    count_confidence=result.get('count_confidence'),
                )
            except Exception as e:
                return {'error': f'Database error: {str(e)}'}, 500

            _persist_result_fields(result_id, model_name, fs_profile, result)

            host = request.host_url.rstrip('/')
            image_url, segmentation_url, matched_segment_urls, matched_segments, merged_matches_url = _serialize_for_response(
                host, filename, seg_filename, matched_segment_image_paths, matched_segments_meta, merged_matches_path
            )

            # Patch: Avoid NoneType crash for Prometheus metric
            conf_val = result.get("count_confidence", 0.0)
            try:
                conf_val = float(conf_val) if conf_val is not None else 0.0
            except Exception:
                conf_val = 0.0
            MODEL_CONFIDENCE.labels(label=item_type).set(conf_val)
            from PIL import Image as _PILImage
            with _PILImage.open(image_path_abs) as img:
                width, height = img.size
            IMAGE_WIDTH.set(width)
            IMAGE_HEIGHT.set(height)

            # Patch: Avoid NoneType crash for OBJECT_TYPE and COUNT_RESULT metrics
            count_val = result.get('count', 0)
            try:
                count_val = float(count_val) if count_val is not None else 0.0
            except Exception:
                count_val = 0.0
            OBJECT_TYPE.labels(type=item_type).set(count_val)
            COUNT_RESULT.set(count_val)
            SEGMENTS_FOUND.set(result.get("segments", 0))
            DIFFERENT_OBJECT_TYPES.set(len(result.get("labels", [])))
            AVG_SEGMENT_RES.set((width * height) / max(result.get("segments", 1), 1))
            models_used = result.get("models_used", [])
            for model in models_used:
                MODELS_USED.labels(model=model).set(1)

            for model, times in result.get("inference_times", {}).items():
                INFERENCE_TIME.labels(model=model).observe(times)

            latency = time.time() - start_time
            OVERALL_LATENCY.observe(latency)

            return {
                'result_id': str(result_id),
                'count': result['count'],
                'count_confidence': result.get('count_confidence'),
                'labels': result['labels'],
                'segments': result['segments'],
                'segment_sources': result.get('segment_sources'),
                'inference_mode': result.get('inference_mode'),
                'model_name': model_name,
                'few_shot_profile': fs_profile,
                'image_url': image_url,
                'segmentation_url': segmentation_url,
                'matched_segment_urls': matched_segment_urls,
                'matched_segments': matched_segments,
                'matched_segments_merged_url': merged_matches_url,
                'fs_debug': result.get('fs_debug'),
            }, 200
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': f'Unexpected error: {str(e)}'}, 500


def calculate_count_metrics(predicted, actual):
    """
    Compute count-based TP/FP/FN then precision/recall/accuracy (count-IoU style).
    Returns: (accuracy, precision, recall, f1, tp, fp, fn)
      - tp = min(pred, actual)
      - fp = max(pred - actual, 0)
      - fn = max(actual - pred, 0)
      - precision = tp / (tp + fp)  (if denom==0 -> 1.0 when both 0 else 0.0)
      - recall    = tp / (tp + fn)  (if denom==0 -> 1.0 when both 0 else 0.0)
      - accuracy  = tp / (tp + fp + fn)  (if denom==0 -> 1.0)
    This is the correct way to compute precision/recall from counts when only counts are available.
    """
    try:
        pred = int(predicted) if predicted is not None else 0
    except Exception:
        pred = 0
    try:
        act = int(actual) if actual is not None else 0
    except Exception:
        act = 0

    tp = min(pred, act)
    fp = max(pred - act, 0)
    fn = max(act - pred, 0)

    # Precision
    if (tp + fp) > 0:
        precision = tp / (tp + fp)
    else:
        # if both pred and act are zero -> perfect precision by convention
        precision = 1.0 if pred == 0 and act == 0 else 0.0

    # Recall
    if (tp + fn) > 0:
        recall = tp / (tp + fn)
        print("recall calc","tp :", tp, "fn ",fn, "recall ",recall)
    else:
        recall = 1.0 if pred == 0 and act == 0 else 0.0

    # Accuracy (count-IoU style): intersection / union = tp / (tp+fp+fn)
    denom = tp + fp + fn
    accuracy = (tp / denom) if denom > 0 else 1.0

    # F1 (handy)
    if (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 1.0 if precision == 1.0 and recall == 1.0 else 0.0

    return round(accuracy, 4), round(precision, 4), round(recall, 4), round(f1, 4), int(tp), int(fp), int(fn)


# -----------------------
# Correction endpoint
# -----------------------
correct_model = correct_ns.model('Correct', {
    'result_id': fields.String(required=True, description='ID of the result to correct'),
    'correct_count': fields.Integer(required=True, description='Corrected count'),
})

@correct_ns.route('/correct')
class CorrectResource(Resource):
    @correct_ns.expect(correct_model)
    @correct_ns.doc(description="Submit corrected count for a previous result")
    def post(self):
        try:
            data = request.get_json() or {}
            if not data or 'result_id' not in data or 'correct_count' not in data:
                return {"error": "Missing result_id or correct_count"}, 400
            from models.db import results_collection, update_correction
            result_id = data.get('result_id')
            try:
                correct_count = int(data.get('correct_count'))
            except (TypeError, ValueError):
                return {"error": "Invalid correct_count"}, 400
            if results_collection is None:
                return {"error": "Database error"}, 500

            original_result = results_collection.find_one({'result_id': result_id})
            if not original_result:
                return {'error': 'Result not found'}, 404

            detected_count = int(original_result.get('model_count', 0))
            count_confidence = original_result.get('count_confidence', 0.0)
            segments = len(original_result.get("matched_segments"))
            matched_segment_filenames = original_result.get('matched_segment_image_paths', [])
            labels = original_result.get('labels', [])
            segments_count = original_result.get('segments')

            try:
                update_correction(result_id, correct_count)
            except Exception as e:
                return {'error': f'Database error: {str(e)}'}, 500

            resnet_acc, resnet_prec, resnet_rec = calculate_count_metrics(detected_count, correct_count)[:3]
            model_metrics["resnet50"]["accuracy"].append(resnet_acc)
            model_metrics["resnet50"]["precision"].append(resnet_prec)
            model_metrics["resnet50"]["recall"].append(resnet_rec)
            print(resnet_acc, resnet_prec, resnet_rec)
            RESNET_ACCURACY.set(resnet_acc)
            RESNET_PRECISION.set(resnet_prec)
            RESNET_RECALL.set(resnet_rec)
            print(segments_count)
            sam_acc, sam_prec, sam_rec = calculate_count_metrics(segments_count, correct_count)[:3]
            sam_prec = min(1.0, len(matched_segment_filenames) / max(segments, 1))
            sam_rec = min(1.0, len(matched_segment_filenames) / max(len(labels), 1))
            SAM_ACCURACY.set(sam_acc)
            SAM_PRECISION.set(sam_prec)
            SAM_RECALL.set(sam_rec)
            model_metrics["sam"]["accuracy"].append(sam_acc)
            model_metrics["sam"]["precision"].append(round(sam_prec, 4))
            model_metrics["sam"]["recall"].append(round(sam_rec, 4))
            print(sam_acc, sam_prec, sam_rec)

            zs_acc, zs_prec, zs_rec = calculate_count_metrics(detected_count, correct_count)[:3]
            model_metrics["zero_shot"]["accuracy"].append(zs_acc)
            model_metrics["zero_shot"]["precision"].append(zs_prec)
            model_metrics["zero_shot"]["recall"].append(zs_rec)
            print(zs_acc, zs_prec, zs_rec)
            ZERO_SHOT_ACCURACY.set(zs_acc)
            ZERO_SHOT_PRECISION.set(zs_prec)
            ZERO_SHOT_RECALL.set(zs_rec)


            return {
                'message': 'Correction saved',
                'result_id': str(result_id),
                'detected_count': detected_count,
                'correct_count': correct_count,
                'average_metrics': model_metrics
            }, 200

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': f'Unexpected error: {str(e)}'}, 500

# -----------------------
# Auto test generator (single route)
# -----------------------
@fewshot_ns.route('/auto_generate_exemplars')
class FewShotAutoGenerate(Resource):
    def post(self):
        """
        Generate images via the image API, add them as exemplars to a profile, and optionally train.

        JSON body:
        - name (required), label (required)
        - count (default 5), instances_per_image (default 1)
        - background (default neutral), width/height (default 512)
        - rotate/blur/noise (optional; default False)
        - quality: "standard" | "high" | "ultra"
        - trainNow: bool (default true)
        """
        from auto_test_gen import generate_exemplars_for_label as _gen_exemplars
        try:
            if not os.getenv("AI_IMAGE_API_KEY"):
                return {"ok": False, "error": "Server missing AI_IMAGE_API_KEY. Ask admin to set it."}, 500

            payload = request.get_json(silent=True) or {}
            name = (payload.get('name') or '').strip()
            label = (payload.get('label') or '').strip()
            if not name or not label:
                return {"ok": False, "error": "'name' and 'label' are required"}, 400

            count = int(payload.get('count') or 5)
            instances_per_image = int(payload.get('instances_per_image') or 1)
            background = payload.get('background') or 'a neutral studio background'
            width = int(payload.get('width') or 512)
            height = int(payload.get('height') or 512)
            rotate = bool(payload.get('rotate') or False)
            blur   = bool(payload.get('blur')   or False)
            noise  = bool(payload.get('noise')  or False)

            blur_sigma = float(payload.get('blur_sigma') or 2.0)
            noise_level = int(payload.get('noise_level') or 30)
            quality = (payload.get('quality') or 'high').lower()

            train_now = payload.get('trainNow')
            train_now = True if train_now is None else bool(train_now)

            # Ensure profile exists
            try:
                fs_mgr.create_profile(name)
            except TypeError:
                fs_mgr.create_profile(name, encoder='resnet50', temperature=0.0, threshold=0.0)
            except Exception:
                pass

            # Generate
            try:
                saved_paths = _gen_exemplars(
                    profile=name,
                    label=label,
                    count=count,
                    background=background,
                    size=(width, height),
                    instances_per_image=instances_per_image,
                    rotate=rotate, blur=blur, noise=noise,
                    blur_sigma=blur_sigma, noise_level=noise_level,
                    quality=quality,
                )
            except Exception as gen_err:
                return {"ok": False, "error": f"Image generation failed: {gen_err}"}, 502

            ok = fs_mgr.add_exemplars(name, label, saved_paths)

            train_payload = None
            if train_now:
                try:
                    train_payload = fs_mgr.train_resnet(
                        name=name, epochs=10, lr=1e-3, batch_size=16, weight_decay=1e-4, unfreeze_last_block=False
                    )
                except Exception as train_err:
                    return {
                        'ok': bool(ok),
                        'profile': name,
                        'label': label,
                        'generated': _abs_list_to_urls(saved_paths),
                        'train': {'ok': False, 'error': str(train_err)}
                    }, 200

            return {
                'ok': bool(ok),
                'profile': name,
                'label': label,
                'generated': _abs_list_to_urls(saved_paths),
                **({'train': train_payload} if train_payload else {}),
            }, 200

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"ok": False, "error": str(e)}, 500

def _abs_list_to_urls(abs_paths):
    host = request.host_url.rstrip('/')
    out = []
    for p in (abs_paths or []):
        rel = _as_upload_url(p)
        if rel:
            out.append(host + rel)
    return out

# -----------------------
# Prometheus
# -----------------------
import json
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# BASE_DIR = group-2/
METRICS_PATH = os.path.join(BASE_DIR, "artifacts", "metrics.json")


def load_safety_metrics():
    """Load safety model metrics.json and update Prometheus gauges."""
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(base_dir, "artifacts", "metrics.json")
    print("path", path)
    if not os.path.exists(path):
        return
    try:
        with open(path) as f:
            data = json.load(f)
            print(data)
            if "accuracy" in data:
                SAFETY_MODEL_ACCURACY.set(data["accuracy"])
    except Exception as e:
        print(f"Error loading safety metrics: {e}")

load_safety_metrics()
@app.route("/metrics")
def metrics():
    return generate_latest(), 200, {"Content-Type": CONTENT_TYPE_LATEST}

# -----------------------
# Auth & user endpoints
# -----------------------
register_model = auth_ns.model('Register', {
    'email': fields.String(required=True, description='User email'),
    'password': fields.String(required=True, description='User password'),
})

login_model = auth_ns.model('Login', {
    'email': fields.String(required=True, description='User email'),
    'password': fields.String(required=True, description='User password'),
})

forgot_model = auth_ns.model('ForgotPassword', {
    'email': fields.String(required=True, description='User email'),
})

@auth_ns.route('/register')
class RegisterResource(Resource):
    @auth_ns.expect(register_model)
    def post(self):
        data = request.json or {}
        email = data.get('email')
        password = data.get('password')
        if not email or not password:
            return {'error': 'email and password are required'}, 400
        if get_user_by_email(email):
            return {'message': 'User already exists. Please login.'}, 200
        uid = create_user(email, password)
        if uid is None:
            return {'message': 'User already exists. Please login.'}, 200
        return {'message': 'Registered successfully', 'user_id': str(uid)}, 201

@auth_ns.route('/login')
class LoginResource(Resource):
    @auth_ns.expect(login_model)
    def post(self):
        data = request.json or {}
        email = data.get('email')
        password = data.get('password')
        if not email or not password:
            return {'error': 'email and password are required'}, 400
        user = verify_user(email, password)
        if not user:
            return {'error': 'Invalid credentials'}, 401
        return {'message': 'Login successful', 'user_id': str(user.get('_id')), 'email': user.get('email')}, 200

@auth_ns.route('/forgot-password')
class ForgotPasswordResource(Resource):
    @auth_ns.expect(forgot_model)
    def post(self):
        data = request.json or {}
        email = data.get('email')
        if not email:
            return {'error': 'email is required'}, 400
        password = get_password_for_email(email)
        if password is None:
            return {'error': 'Email not found'}, 404
        return {'email': email, 'password': password}, 200

@auth_ns.route('/previous-results')
class PreviousResultsResource(Resource):
    @auth_ns.doc(params={'user_id': 'The user id to fetch results for'}, description='Get previous results for the logged-in user')
    def get(self):
        user_id = request.args.get('user_id') or request.headers.get('X-User-Id')
        if not user_id:
            return {'error': 'user_id is required'}, 400
        results = get_results_for_user(user_id)
        def transform(doc):
            doc = dict(doc)
            if '_id' in doc:
                doc['_id'] = str(doc['_id'])
            return doc
        payload = [transform(r) for r in results]
        return {'results': payload}, 200

# -----------------------
# Few-shot endpoints
# -----------------------
@fewshot_ns.route('/create')
class FewShotCreate(Resource):
    @fewshot_ns.expect(create_parser)
    def post(self):
        args = create_parser.parse_args()
        name = args['name']
        try:
            fs_mgr.create_profile(name)
        except TypeError:
            fs_mgr.create_profile(name, encoder='resnet50', temperature=0.0, threshold=0.0)
        return {'created': True, 'profile': name}, 201

@fewshot_ns.route('/add_exemplar')
class FewShotAddOneOrMany(Resource):
    @fewshot_ns.expect(multi_add_parser)
    @fewshot_ns.doc(consumes=['multipart/form-data'])
    def post(self):
        name  = request.form.get('name')
        label = request.form.get('label')
        if not name or not label:
            return {'errors': {'fields': 'name and label are required'}}, 400

        files = []
        files += [f for f in request.files.getlist('image')  if f and getattr(f, 'filename', None)]
        files += [f for f in request.files.getlist('images') if f and getattr(f, 'filename', None)]
        files += [f for f in request.files.getlist('images[]') if f and getattr(f, 'filename', None)]

        if not files:
            return {'errors': {'images': 'No files received. Use "image" (repeatable) or "images".'}}, 400

        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

        saved_paths, saved_names = [], []
        for f in files:
            if not f.filename.lower().endswith(ALLOWED_EXTS):
                return {'errors': {'images': f'Unsupported or empty file: {f.filename}'}}, 400
            unique_name = _unique_filename(f.filename)
            dst = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
            f.save(dst)
            saved_paths.append(dst)
            saved_names.append(unique_name)

        ok = fs_mgr.add_exemplars(name, label, saved_paths)
        return {'ok': bool(ok), 'profile': name, 'label': label, 'num_added': len(saved_paths), 'saved': saved_names}, 200

# Backward-compat alias
@fewshot_ns.route('/add_exemplars')
class FewShotAddExemplars(Resource):
    @fewshot_ns.expect(multi_add_parser)
    @fewshot_ns.doc(consumes=['multipart/form-data'])
    def post(self):
        name  = request.form.get('name')
        label = request.form.get('label')
        if not name or not label:
            return {'errors': {'fields': 'name and label are required'}}, 400

        files = []
        files += [f for f in request.files.getlist('image')  if f and getattr(f, 'filename', None)]
        files += [f for f in request.files.getlist('images') if f and getattr(f, 'filename', None)]
        files += [f for f in request.files.getlist('images[]') if f and getattr(f, 'filename', None)]

        if not files:
            return {'errors': {'images': 'No files received. Use "image" (repeatable) or "images".'}}, 400

        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

        saved_paths, saved_names = [], []
        for f in files:
            if not f.filename.lower().endswith(ALLOWED_EXTS):
                return {'errors': {'images': f'Unsupported or empty file: {f.filename}'}}, 400
            unique_name = _unique_filename(f.filename)
            dst = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
            f.save(dst)
            saved_paths.append(dst)
            saved_names.append(unique_name)

        ok = fs_mgr.add_exemplars(name, label, saved_paths)
        return {'ok': bool(ok), 'profile': name, 'label': label, 'num_added': len(saved_paths), 'saved': saved_names}, 200

@fewshot_ns.route('/train_resnet')
class FewShotTrainResNet(Resource):
    @fewshot_ns.expect(train_parser)
    def post(self):
        try:
            args = train_parser.parse_args()
            name = (args.get('name') or '').strip()
            if not name:
                return {'error': "Missing 'name' parameter"}, 400

            # Check if profile exists and has images
            profile_status = check_profile_status(name)
            if not profile_status['profile_exists']:
                return {'error': f"Profile '{name}' does not exist"}, 404
            if not profile_status['has_images']:
                return {'error': f"Profile '{name}' has no training images"}, 400

            def _tobool(v: str) -> bool:
                return str(v).lower() in ("1", "true", "yes", "y", "on")

            # Get images from the profile
            exmap = fs_mgr.get_exemplar_map(name) or {}
            if not exmap:
                return {'error': f"No exemplars found for profile '{name}'"}, 400

            # Train the model
            success = train_profile_from_images(name)
            
            if success:
                return {
                    "ok": True, 
                    "message": f"Successfully trained profile '{name}'",
                    "profile": name,
                    "classes": list(exmap.keys()),
                    "image_count": sum(len(paths) for paths in exmap.values())
                }, 200
            else:
                return {"ok": False, "error": "Training failed"}, 400

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"ok": False, "error": str(e)}, 400

@fewshot_ns.route('/list')
class FewShotList(Resource):
    def get(self):
        return {'profiles': fs_mgr.list_profiles()}, 200

@fewshot_ns.route('/labels')
class FewShotLabels(Resource):
    def get(self):
        try:
            from models.model import CANONICAL_ALIASES
        except Exception:
            CANONICAL_ALIASES = {}
        builtin = sorted(list(CANONICAL_ALIASES.keys()))
        discovered = set()
        try:
            for name in fs_mgr.list_profiles() or []:
                exmap = fs_mgr.get_exemplar_map(name) or {}
                for lab in exmap.keys():
                    ln = (lab or '').strip()
                    if ln:
                        discovered.add(ln)
        except Exception:
            pass
        merged = sorted({*(l.lower() for l in builtin), *(l.lower() for l in discovered)})
        return {'labels': merged}, 200

@fewshot_ns.route('/delete')
class FewShotDelete(Resource):
    @fewshot_ns.expect(del_parser)
    def post(self):
        args = del_parser.parse_args()
        fs_mgr.delete_profile(args['name'])
        return {'deleted': args['name']}, 200

def _as_upload_url(abs_path: str) -> str | None:
    try:
        rel = os.path.relpath(os.path.abspath(abs_path), start=UPLOAD_FOLDER)
    except ValueError:
        return None
    if rel.startswith(".."):
        return None
    rel_url = rel.replace("\\", "/")
    return f"/uploads/{rel_url}"

@fewshot_ns.route("/exemplars")
class FewShotExemplars(Resource):
    @fewshot_ns.expect(ex_parser)
    def get(self):
        args = ex_parser.parse_args()
        name = (args.get("profile") or "").strip()
        if not name:
            return {"error": "Missing 'profile' query param"}, 400

        mapping = fs_mgr.get_exemplar_map(name) or {}
        items = []
        host = request.host_url.rstrip("/")
        for label, paths in mapping.items():
            for p in paths:
                url_path = _as_upload_url(p)
                if url_path:
                    items.append({"label": label, "url": f"{host}{url_path}"})
        return {"profile": name, "exemplars": items}, 200
@fewshot_ns.route('/status/<profile_name>')
class FewShotStatus(Resource):
    def get(self, profile_name):
        try:
            status = check_profile_status(profile_name)
            exemplars = fs_mgr.get_exemplar_map(profile_name) or {}
            
            # Count images per label
            label_counts = {}
            for label, paths in exemplars.items():
                label_counts[label] = len(paths)
            
            return {
                'profile': profile_name,
                'status': status,
                'label_counts': label_counts,
                'total_images': sum(label_counts.values())
            }, 200
        except Exception as e:
            return {'error': f'Failed to get status: {str(e)}'}, 500
        
@fewshot_ns.route('/test_inference/<profile_name>')
class FewShotTestInference(Resource):
    @fewshot_ns.doc(consumes=['multipart/form-data'])
    def post(self, profile_name):
        """Test inference on a sample image"""
        try:
            if 'image' not in request.files:
                return {'error': 'No image provided'}, 400
                
            image_file = request.files['image']
            if not image_file or not image_file.filename:
                return {'error': 'No valid image file'}, 400
                
            # Save the image
            filename = _unique_filename(image_file.filename)
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            image_file.save(image_path)
            
            # Run inference
            from models.model import count_objects ,REQS
            result = count_objects(
                image_path=image_path,
                item_type=profile_name,
                few_shot_profile=profile_name
            )
            
            # Clean up the temporary file
            try:
                os.remove(image_path)
            except:
                pass
            
            return {
                'profile': profile_name,
                'result': result
            }, 200
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': str(e)}, 500

@fewshot_ns.route('/debug_predictions/<profile_name>')
class FewShotDebugPredictions(Resource):
    def get(self, profile_name):
        """Get raw predictions from the model on training images"""
        try:
            from models.resnet_fewshot import ResNetFewShotInfer
            infer = ResNetFewShotInfer(profile_name)
            
            # Get some test images from the profile
            exmap = fs_mgr.get_exemplar_map(profile_name) or {}
            test_results = []
            
            for label, paths in exmap.items():
                if paths:
                    # Test the first few images for each label
                    for i, image_path in enumerate(paths[:3]):  # Test up to 3 images per label
                        try:
                            if not os.path.exists(image_path):
                                test_results.append({
                                    'image': os.path.basename(image_path),
                                    'error': 'File not found'
                                })
                                continue
                                
                            img = Image.open(image_path).convert("RGB")
                            predictions = infer.predict_labels([img])
                            
                            if predictions:
                                predicted_label, confidence = predictions[0]
                                test_results.append({
                                    'image': os.path.basename(image_path),
                                    'expected_label': label,
                                    'predicted_label': predicted_label,
                                    'confidence': confidence,
                                    'correct': (predicted_label.lower() == label.lower()),
                                    'path': image_path
                                })
                            else:
                                test_results.append({
                                    'image': os.path.basename(image_path),
                                    'error': 'No prediction returned'
                                })
                                
                        except Exception as e:
                            test_results.append({
                                'image': os.path.basename(image_path),
                                'error': f'Prediction failed: {str(e)}'
                            })
            
            # Calculate accuracy
            correct_predictions = [r for r in test_results if r.get('correct')]
            accuracy = len(correct_predictions) / len(test_results) if test_results else 0
            
            return {
                'profile': profile_name,
                'accuracy': accuracy,
                'total_tests': len(test_results),
                'correct_predictions': len(correct_predictions),
                'test_results': test_results
            }, 200
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': str(e)}, 500
        

safety_ns = Namespace("Safety", path="/Safety", description="Safety helpers")
api.add_namespace(safety_ns)

@safety_ns.route('/reasons')
class SafetyReasons(Resource):
    def get(self):
        return {
            "reasons": {
                "text":   "Your text suggests a prohibited intent (indirect or direct).",
                "quick":  "Quick filter detected restricted content.",
                "vision": "Scene safety flagged the image.",
            },
            "cta": "See the usage policy for allowed requests."
        }, 200


