# routers.py
import os
import uuid
import time
from app import app
from flask import request, jsonify, send_from_directory
from flask_restx import Resource, fields, Namespace
from werkzeug.exceptions import BadRequest
from werkzeug.utils import secure_filename
from werkzeug.datastructures import FileStorage
from prometheus_client import Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST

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

# Few-shot profile manager (stores exemplar paths)
from models.fewshot import FewShotManager
fs_mgr = FewShotManager()

# NEW: ResNet-50 few-shot trainer
from models.resnet_fewshot import train_resnet_head, TrainConfig

# -----------------
# Metrics
# -----------------
ACCURACY = Gauge("model_accuracy", "Model accuracy")
PRECISION = Gauge("model_precision", "Model precision")
RECALL = Gauge("model_recall", "Model recall")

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

# Feature flag: enforce strict profile-name alignment in advanced mode.
# Default is relaxed (0) for tests and local dev; set to 1 in production to enable 428 redirects.
STRICT_FS_ALIGNMENT = str(os.getenv("OC_STRICT_FS_ALIGNMENT", "0")).strip() in ("1", "true", "True", "yes", "on")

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
count_parser.add_argument('few_shot_profile', type=str, required=False, help='Few-shot profile name')
count_parser.add_argument('points_per_side', type=int, required=False)
count_parser.add_argument('pred_iou_thresh', type=float, required=False)
count_parser.add_argument('stability_score_thresh', type=float, required=False)
count_parser.add_argument('min_mask_region_area', type=int, required=False)
count_parser.add_argument('max_masks', type=int, required=False)

batch_count_parser = count_ns.parser()
batch_count_parser.add_argument('item_type', type=str, required=True, help='Type of item to count')
batch_count_parser.add_argument('images', location='files', type=FileStorage, required=True, action='append', help='Image files')
batch_count_parser.add_argument('mode', type=str, required=False, default='basic')
batch_count_parser.add_argument('few_shot_profile', type=str, required=False)
batch_count_parser.add_argument('points_per_side', type=int, required=False)
batch_count_parser.add_argument('pred_iou_thresh', type=float, required=False)
batch_count_parser.add_argument('stability_score_thresh', type=float, required=False)
batch_count_parser.add_argument('min_mask_region_area', type=int, required=False)
batch_count_parser.add_argument('max_masks', type=int, required=False)

# Few-shot parsers (ENCODER/CLIP REMOVED)
create_parser = fewshot_ns.parser()
create_parser.add_argument('name', type=str, required=True, help='Profile name')

multi_add_parser = fewshot_ns.parser()
multi_add_parser.add_argument('name',  type=str, required=True, location='form', help='Profile name')
multi_add_parser.add_argument('label', type=str, required=True, location='form', help='Class label')
multi_add_parser.add_argument('image',  location='files', type=FileStorage, required=False, help='One exemplar image (repeatable)')
multi_add_parser.add_argument('images', location='files', type=FileStorage, required=False, action='append', help='Multiple exemplar images')

# add near other fewshot endpoints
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

# (No auto-fallback helper: we enforce strict match between selected profile and item_type.)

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
            few_shot_profile = args.get('few_shot_profile')

            # In strict mode, advanced must include a few_shot_profile; otherwise relax and fallback to zero-shot
            if STRICT_FS_ALIGNMENT:
                if (mode or '').lower() == 'advanced' and not (few_shot_profile or '').strip():
                    return {'error': 'few_shot_profile is required when mode=advanced'}, 400

            if not image_files:
                return {'error': 'Missing item_type or images'}, 400

            # Advanced-mode guard: profile-name alignment.
            # If selected profile name doesn't match item_type, try to switch to a profile named item_type.
            # If none exists, return 428 so frontend redirects to create that profile.
            profile_auto_switched = False
            profile_switched_from = None
            profile_switched_to = None
            profile_switch_message = None

            if (mode or '').lower() == 'advanced' and few_shot_profile and item_type:
                prof_lc = (few_shot_profile or '').strip().lower()
                it_lc = (item_type or '').strip().lower()
                if prof_lc != it_lc:
                    try:
                        target = None
                        for name in fs_mgr.list_profiles() or []:
                            if (name or '').strip().lower() == it_lc:
                                target = name
                                break
                        if target:
                            profile_auto_switched = True
                            profile_switched_from = few_shot_profile
                            profile_switched_to = target
                            few_shot_profile = target
                            profile_switch_message = (
                                f"Selected profile '{profile_switched_from}' doesn't match item_type '{item_type}'. "
                                f"Switching to profile '{profile_switched_to}'."
                            )
                        else:
                            if STRICT_FS_ALIGNMENT:
                                return {
                                    'ok': False,
                                    'action': 'needs_profile_samples',
                                    'message': f'Profile for item "{item_type}" does not exist. Please create it and upload samples.',
                                    'profile': item_type,
                                    'item_type': item_type,
                                }, 428
                    except Exception:
                        # If fs_mgr fails, continue without guard
                        pass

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
                        few_shot_profile=few_shot_profile
                    )
                except Exception as e:
                    results.append({'filename': filename, 'error': f'Model error: {str(e)}'})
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

            return {
                'results': results,
                **({
                    'profile_auto_switched': profile_auto_switched,
                    'profile_switched_from': profile_switched_from,
                    'profile_switched_to': profile_switched_to,
                    'profile_switch_message': profile_switch_message,
                } if (mode or '').lower() == 'advanced' else {})
            }, 200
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
            few_shot_profile = args.get('few_shot_profile')

            # Enforce required item_type for this route
            if not item_type:
                return {'error': 'Missing item_type'}, 400

            # In strict mode, advanced must include a few_shot_profile; otherwise relax and fallback to zero-shot
            if STRICT_FS_ALIGNMENT:
                if (mode or '').lower() == 'advanced' and not (few_shot_profile or '').strip():
                    return {'error': 'few_shot_profile is required when mode=advanced'}, 400

            # Advanced-mode guard: profile-name alignment for single upload
            profile_auto_switched = False
            profile_switched_from = None
            profile_switched_to = None
            profile_switch_message = None

            if (mode or '').lower() == 'advanced' and few_shot_profile and item_type:
                prof_lc = (few_shot_profile or '').strip().lower()
                it_lc = (item_type or '').strip().lower()
                if prof_lc != it_lc:
                    try:
                        target = None
                        for name in fs_mgr.list_profiles() or []:
                            if (name or '').strip().lower() == it_lc:
                                target = name
                                break
                        if target:
                            profile_auto_switched = True
                            profile_switched_from = few_shot_profile
                            profile_switched_to = target
                            few_shot_profile = target
                            profile_switch_message = (
                                f"You selected wrong profile '{profile_switched_from}'. "
                                f"Your image contains the '{item_type}' profile, switching to '{profile_switched_to}'."
                            )
                        else:
                            if STRICT_FS_ALIGNMENT:
                                return {
                                    'ok': False,
                                    'action': 'needs_profile_samples',
                                    'message': f'Profile for item "{item_type}" does not exist. Please create it and upload samples.',
                                    'profile': item_type,
                                    'item_type': item_type,
                                }, 428
                    except Exception:
                        # If fs_mgr fails, continue without guard
                        pass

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
                inference_start = time.time()
                result = count_objects(
                    image_path_abs,
                    item_type,
                    mode=mode,
                    sam_params=sam_params,
                    few_shot_profile=few_shot_profile
                )
                inference_time = time.time() - inference_start
                INFERENCE_TIME.labels(model="ResNet50").observe(inference_time)
            except Exception as e:
                return {'error': f'Model error: {str(e)}'}, 500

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

            MODEL_CONFIDENCE.labels(label=item_type).set(result.get("count_confidence", 0.0))
            from PIL import Image as _PILImage
            with _PILImage.open(image_path_abs) as img:
                width, height = img.size
            IMAGE_WIDTH.set(width)
            IMAGE_HEIGHT.set(height)

            OBJECT_TYPE.labels(type=item_type).set(result['count'])
            COUNT_RESULT.set(result['count'])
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
                **({
                    'profile_auto_switched': profile_auto_switched,
                    'profile_switched_from': profile_switched_from,
                    'profile_switched_to': profile_switched_to,
                    'profile_switch_message': profile_switch_message,
                } if (mode or '').lower() == 'advanced' else {})
            }, 200
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': f'Unexpected error: {str(e)}'}, 500


def calculate_count_metrics(predicted, actual):
    accuracy = 1.0 - abs(predicted - actual) / max(actual, 1)
    precision = min(predicted / max(actual, 1), 1.0)
    recall = min(actual / max(predicted, 1), 1.0)
    return round(accuracy, 4), round(precision, 4), round(recall, 4)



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

            try:
                update_correction(result_id, correct_count)
            except Exception as e:
                return {'error': f'Database error: {str(e)}'}, 500

            # --- Compute model metrics based on correction ---


            resnet_acc, resnet_prec, resnet_rec = calculate_count_metrics(detected_count, correct_count)
            print(detected_count, correct_count)
            model_metrics["resnet50"]["accuracy"].append(resnet_acc)
            model_metrics["resnet50"]["precision"].append(resnet_prec)
            model_metrics["resnet50"]["recall"].append(resnet_rec)

            
            sam_acc, sam_prec, sam_rec = calculate_count_metrics(len(matched_segment_filenames), correct_count)
            sam_prec = min(1.0, len(matched_segment_filenames) / max(segments, 1))
            sam_rec = min(1.0, len(matched_segment_filenames) / max(len(labels), 1))
            model_metrics["sam"]["accuracy"].append(sam_acc)
            model_metrics["sam"]["precision"].append(round(sam_prec, 4))
            model_metrics["sam"]["recall"].append(round(sam_rec, 4))

            # Zero-shot classifier (count-based)
            zs_acc, zs_prec, zs_rec = calculate_count_metrics(detected_count, correct_count)
            model_metrics["zero_shot"]["accuracy"].append(zs_acc)
            model_metrics["zero_shot"]["precision"].append(zs_prec)
            model_metrics["zero_shot"]["recall"].append(zs_rec)
            print(zs_acc,sam_acc,resnet_acc)
            x = (zs_acc + sam_acc + resnet_acc) / 3

            # Compute average metrics
            averages = compute_average_metrics()

            # Update Prometheus gauges
            ACCURACY.set(averages["accuracy"])
            PRECISION.set(averages["precision"])
            RECALL.set(averages["recall"])

            return {
                'message': 'Correction saved',
                'result_id': str(result_id),
                'detected_count': detected_count,
                'correct_count': correct_count,
                'average_metrics': averages
            }, 200

        except Exception as e:
            import traceback
            traceback.print_exc()
            return {'error': f'Unexpected error: {str(e)}'}, 500


# -----------------------
# Auto test generator (single route)
# -----------------------
from flask import jsonify
from auto_test_gen import run_batch_tests

@count_ns.route('/auto_generate')
class AutoGenerateResource(Resource):
    def get(self):
        """Automatically generate images, run count_objects, save results, and return them."""
        try:
            user_id = request.args.get("user_id")
            host_url = request.host_url
            results = run_batch_tests(num_tests=5, max_objects=5, user_id=user_id, host_url=host_url)
            return {"results": results}, 200 
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"error": str(e)}, 500

# -----------------------
# Prometheus
# -----------------------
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
# Few-shot endpoints (ENCODER/CLIP REMOVED)
# -----------------------
@fewshot_ns.route('/create')
class FewShotCreate(Resource):
    @fewshot_ns.expect(create_parser)
    def post(self):
        args = create_parser.parse_args()
        name = args['name']
        # call with minimal args; if the manager requires old args, fall back with safe defaults
        try:
            fs_mgr.create_profile(name)
        except TypeError:
            # Backward-compat for older FewShotManager signature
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
        # same logic as /add_exemplar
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

            def _tobool(v: str) -> bool:
                return str(v).lower() in ("1", "true", "yes", "y", "on")

            payload = fs_mgr.train_resnet(
                name=name,
                epochs=int(args.get('epochs') or 10),
                lr=float(args.get('lr') or 1e-3),
                batch_size=int(args.get('batch_size') or 16),
                weight_decay=float(args.get('weight_decay') or 1e-4),
                unfreeze_last_block=_tobool(args.get('unfreeze_last_block', "false")),
            )
            return {"ok": True, **payload}, 200

        except Exception as e:
            # Make 500s actionable:
            import traceback
            traceback.print_exc()
            return {
                "ok": False,
                "error": str(e)
            }, 400


@fewshot_ns.route('/list')
class FewShotList(Resource):
    def get(self):
        return {'profiles': fs_mgr.list_profiles()}, 200

@fewshot_ns.route('/labels')
class FewShotLabels(Resource):
    def get(self):
        # Combine built-in canonical labels with any labels found across profiles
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
        # Merge and sort unique labels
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
    """Convert an absolute path under UPLOAD_FOLDER into '/uploads/relpath'."""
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
