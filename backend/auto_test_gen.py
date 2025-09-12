import os
import io
import base64
import random
import requests
from PIL import Image, ImageFilter
import numpy as np

# Optional: used by batch tests only
from models import model as model_module
from models.db import save_result

# -----------------------
# Config
# -----------------------

IMAGE_API_BASE = os.getenv("AI_IMAGE_API_BASE", "https://llm-web.aieng.fim.uni-passau.de").rstrip("/")
IMAGE_API_URL = f"{IMAGE_API_BASE}/v1/images/generations"
API_KEY = os.getenv("AI_IMAGE_API_KEY")  # required in backend env

# Configurable HTTP timeouts (seconds)
HTTP_CONNECT_TIMEOUT = float(os.getenv("AI_IMAGE_CONNECT_TIMEOUT", "10"))
HTTP_READ_TIMEOUT = float(os.getenv("AI_IMAGE_READ_TIMEOUT", "120"))
HTTP_TIMEOUT = (HTTP_CONNECT_TIMEOUT, HTTP_READ_TIMEOUT)

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

CANDIDATE_OBJECTS = ["dog","cat","car","tree","person","ball","chair","table"]

# Quality presets tuned for sharper outputs
QUALITY_PRESETS = {
    "standard": {
        "sampling_steps": 20,
        "cfg_scale": 3.5,        # keep modest to reduce over-saturation
        "sample_method": "euler",
        "negative_prompt": "",
        "unsharp": (0, 0, 0),    # radius, percent, threshold (disabled)
    },
    "high": {
        "sampling_steps": 32,
        "cfg_scale": 5.5,
        "sample_method": "euler",
        "negative_prompt": (
            "blurry, soft focus, out of focus, motion blur, low-res, low resolution, "
            "noise, grain, jpeg artifacts, overexposed, underexposed, washed out, "
            "deformed, distorted"
        ),
        "unsharp": (1.2, 150, 3),  # light crisping
    },
    "ultra": {
        "sampling_steps": 40,
        "cfg_scale": 6.5,
        "sample_method": "euler",
        "negative_prompt": (
            "blurry, soft focus, out of focus, motion blur, low-res, low resolution, "
            "noise, grain, jpeg artifacts, artifacts, overexposed, underexposed, "
            "flat lighting, oversharpened halos"
        ),
        "unsharp": (1.6, 170, 2),
    },
}

# Back-compat shim used by tests that patch auto_test_gen.generate_image
def generate_image(prompt: str, size=(512, 512), quality: str = "high") -> Image.Image:
    preset = QUALITY_PRESETS.get((quality or "high").lower(), QUALITY_PRESETS["high"])
    return _generate_image_via_api(prompt, size=size, preset=preset)

# -----------------------
# Public API
# -----------------------

def generate_exemplars_for_label(
    profile: str,
    label: str,
    count: int = 5,
    background: str = "a neutral studio background",
    size: tuple[int, int] = (512, 512),
    *,
    instances_per_image: int = 1,
    # IMPORTANT: disable degradations by default
    rotate: bool | None = False,
    blur: bool | None = False,
    noise: bool | None = False,
    blur_sigma: float = 2.0,
    noise_level: int = 30,
    rotate_angles: tuple[int, ...] = (0, 90, 180, 270),
    quality: str = "high",
) -> list[str]:
    """
    Generate 'count' exemplar images for a label with the requested background and
    exactly `instances_per_image` instances. Returns absolute paths under /uploads.
    """
    if not API_KEY:
        raise RuntimeError("AI_IMAGE_API_KEY is not set in backend environment")

    qp = QUALITY_PRESETS.get((quality or "high").lower(), QUALITY_PRESETS["high"])

    saved_paths: list[str] = []
    inst = max(1, int(instances_per_image))
    n = max(1, int(count))

    for i in range(n):
        prompt = (
            f"A photorealistic, high-detail DSLR photo with realistic lighting and textures. "
            f"Background: {background}. Objects: exactly {inst} {label}(s). "
            f"sharp focus, natural colors, high resolution"
        )
        img = _generate_image_via_api(
            prompt,
            size=size,
            preset=qp,
            max_retries=2,  # retry if blank/soft
        )

        # Optional transforms (default OFF now unless caller explicitly sets True)
        do_rotate = bool(rotate)
        do_blur = bool(blur)
        do_noise = bool(noise)
        img = transform_image(
            img,
            rotate=do_rotate,
            blur=do_blur,
            noise=do_noise,
            blur_sigma=blur_sigma,
            rotate_angles=rotate_angles,
            noise_level=noise_level,
        )

        # Light crisping per preset (after optional transforms)
        r, p, t = qp.get("unsharp", (0, 0, 0))
        if r and p:
            img = img.filter(ImageFilter.UnsharpMask(radius=r, percent=p, threshold=t))

        filename = f"{profile}_{label}_{i+1}.png".replace(" ", "_")
        save_path = os.path.join(UPLOAD_DIR, filename)
        img.save(save_path)
        saved_paths.append(os.path.abspath(save_path))

    return saved_paths

# -----------------------
# Image generation core
# -----------------------

def _generate_image_via_api(prompt: str, size=(512, 512), preset: dict | None = None, max_retries: int = 2) -> Image.Image:
    """
    Call the Passau GPUStack endpoint and return a PIL image.
    - Uses a quality preset for sharper outputs.
    - Retries if the image is uniform or very soft.
    """
    if not API_KEY:
        raise RuntimeError("AI_IMAGE_API_KEY is not set in backend environment")

    preset = preset or QUALITY_PRESETS["high"]
    w, h = int(size[0]), int(size[1])
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}",
    }

    base_payload = {
        "prompt": str(prompt),
        "n": 1,
        "size": f"{w}x{h}",
        "model": "flux.1-schnell-gguf",
        "sample_method": preset["sample_method"],
        "cfg_scale": preset["cfg_scale"],
        "sampling_steps": preset["sampling_steps"],
        "negative_prompt": preset.get("negative_prompt", ""),
        # leave out img2img-only params like strength
    }

    best_img = None
    best_score = -1.0

    for attempt in range(max_retries + 1):
        payload = dict(base_payload)
        if attempt > 0:
            # gentle prompt bump on retries
            payload["prompt"] += f", extremely detailed, crisp edges (retry {attempt})"
            # tiny step bump on retry
            payload["sampling_steps"] = min(preset["sampling_steps"] + 4 * attempt, 48)
            payload["cfg_scale"] = min(preset["cfg_scale"] + 0.5 * attempt, 7.5)

        try:
            r = requests.post(IMAGE_API_URL, headers=headers, json=payload, timeout=HTTP_TIMEOUT)
            r.raise_for_status()
        except requests.exceptions.ReadTimeout as rt:
            if attempt == max_retries:
                raise RuntimeError(f"Read timed out after {HTTP_READ_TIMEOUT}s at image API") from rt
            continue
        except requests.exceptions.ConnectTimeout as ct:
            if attempt == max_retries:
                raise RuntimeError(f"Connect timed out after {HTTP_CONNECT_TIMEOUT}s at image API") from ct
            continue
        except Exception as http_e:
            snippet = (getattr(http_e, 'response', None).text if getattr(http_e, 'response', None) else '')
            snippet = (snippet or '')[:400]
            if attempt == max_retries:
                raise RuntimeError(f"Image API HTTP error: {http_e}; body: {snippet}") from http_e
            continue

        try:
            j = r.json()
        except Exception as e:
            if attempt == max_retries:
                raise RuntimeError(f"Non-JSON response: {e}; body: {(r.text or '')[:400]}") from e
            continue

        b64 = (j.get("data") or [{}])[0].get("b64_json")
        if not b64:
            if attempt == max_retries:
                raise RuntimeError(f"Image API returned no 'b64_json'. Full body: {j}")
            continue

        img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        # reject blank or soft frames
        if _is_uniform(img):
            if attempt < max_retries:
                continue

        sharp = _edge_strength(img)
        if sharp > best_score:
            best_img, best_score = img, sharp

        # early exit if sharp enough
        if sharp >= 16.0:  # heuristic threshold for “crisp”
            return img

    # return the sharpest we saw
    return best_img if best_img is not None else Image.new("RGB", (w, h), (240, 240, 240))

# -----------------------
# Utilities
# -----------------------

def add_noise(img, noise_level=30):
    arr = np.array(img)
    noise = np.random.normal(0, noise_level, arr.shape).astype(np.int16)
    noisy_arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_arr)

def transform_image(img, rotate=False, blur=False, noise=False, *, blur_sigma=2, rotate_angles=(0, 90, 180, 270), noise_level=30):
    if rotate:
        angle = random.choice(list(rotate_angles) or [0])
        img = img.rotate(angle, expand=True)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur_sigma))
    if noise:
        img = add_noise(img, noise_level=noise_level)
    return img

def _is_uniform(img: Image.Image, tol: float = 1.5) -> bool:
    try:
        arr = np.asarray(img.convert("RGB"))
        return float(arr.std()) <= tol
    except Exception:
        return False

def _edge_strength(img: Image.Image) -> float:
    """
    Cheap sharpness proxy: stddev of FIND_EDGES on grayscale.
    ~10 = soft, 14+ = decent, 16+ = crisp (empirical).
    """
    g = img.convert("L").filter(ImageFilter.FIND_EDGES)
    return float(np.asarray(g).std())

# -----------------------
# Batch test harness (unchanged public signature)
# -----------------------

def build_prompt(background: str, objects: list[dict]) -> str:
    parts = [f"Background: {background}."]
    if objects:
        obj_phrases = [f"{o['count']} {o['type']}(s)" for o in objects]
        parts.append("Objects: " + ", ".join(obj_phrases) + ".")
    return " ".join(parts)

def count_via_api(image_path: str, item_type: str, api_base_url: str) -> dict:
    url = f"{api_base_url.rstrip('/')}/Counting/count"
    with open(image_path, "rb") as f:
        files = {"image": (os.path.basename(image_path), f, "image/png")}
        data = {"item_type": item_type}
        resp = requests.post(url, files=files, data=data, timeout=60)
        resp.raise_for_status()
        return resp.json()

def run_batch_tests(
    num_tests: int = 5,
    max_objects: int = 5,
    user_id: str | None = None,
    host_url: str = "http://localhost:5000",
    *,
    size: tuple[int, int] = (512, 512),
    backgrounds: list[str] | None = None,
    object_types: list[str] | None = None,
    min_types_per_image: int = 1,
    max_types_per_image: int = 3,
    rotate: bool | None = False,   # default OFF now
    blur: bool | None = False,     # default OFF now
    noise: bool | None = False,    # default OFF now
    blur_sigma: float = 2.0,
    noise_level: int = 30,
    rotate_angles: tuple[int, ...] = (0, 90, 180, 270),
    use_backend_api: bool = False,
) -> list[dict]:
    results = []
    backgrounds = backgrounds or ["a sunny beach","a snowy mountain","a classroom","a busy street","a forest"]
    object_types = object_types or CANDIDATE_OBJECTS

    for i in range(num_tests):
        background = random.choice(backgrounds)
        n_types = random.randint(min_types_per_image, max_types_per_image)
        chosen_types = random.sample(object_types, k=min(n_types, len(object_types)))
        objects = [{"type": t, "count": random.randint(1, max_objects)} for t in chosen_types]

        target = random.choice(objects)
        item_type = target["type"]
        expected_count = target["count"]

        prompt = build_prompt(background, objects)
        # img = _generate_image_via_api(prompt, size=size, preset=QUALITY_PRESETS["high"])
                # Use public generate_image so tests can patch it; fallback to blank on failures
        try:
            img = generate_image(prompt, size=size, quality="high")
        except Exception as e:
            print(f"[auto_test_gen] Image generation failed ({e}); using blank fallback.")
            img = Image.new('RGB', size, (240, 240, 240))

        img = transform_image(
            img,
            rotate=bool(rotate),
            blur=bool(blur),
            noise=bool(noise),
            blur_sigma=blur_sigma,
            rotate_angles=rotate_angles,
            noise_level=noise_level,
        )

        r, p, t = QUALITY_PRESETS["high"]["unsharp"]
        if r and p:
            img = img.filter(ImageFilter.UnsharpMask(radius=r, percent=p, threshold=t))

        filename = f"auto_test_{i+1}.png"
        save_path = os.path.join(UPLOAD_DIR, filename)
        img.save(save_path)

        if use_backend_api:
            try:
                resp = count_via_api(save_path, item_type, host_url)
                result = {
                    "count": resp.get("count", 0),
                    "segmentation_filename": (resp.get("segmentation_url") or "").split("/uploads/")[-1] or None,
                    "matched_segment_filenames": [(u or "").split("/uploads/")[-1] for u in (resp.get("matched_segment_urls") or []) if u],
                    "matched_segments": resp.get("matched_segments") or [],
                    "matched_segments_merged_filename": (resp.get("matched_segments_merged_url") or "").split("/uploads/")[-1] or None,
                    "count_confidence": resp.get("count_confidence"),
                }
            except Exception as e:
                print(f"[auto_test_gen] Backend API count failed, falling back to local: {e}")
                result = model_module.count_objects(save_path, item_type)
        else:
            try:
                result = model_module.count_objects(save_path, item_type)
            except Exception as e:
                print(f"[auto_test_gen] Local model count failed, using fallback. Reason: {e}")
                result = {"count": 0,"segmentation_filename": None,"matched_segment_filenames": [],"matched_segments": [],"matched_segments_merged_filename": None,"count_confidence": None}

        db_image_path = f"uploads/{filename}"
        seg_filename = result.get("segmentation_filename")
        seg_image_path = f"uploads/{seg_filename}" if seg_filename else None
        matched_segment_filenames = result.get("matched_segment_filenames") or []
        matched_segment_image_paths = [f"uploads/{fn}" for fn in matched_segment_filenames]
        matched_segments_meta = result.get("matched_segments") or []
        merged_matches_filename = result.get("matched_segments_merged_filename")
        merged_matches_path = f"uploads/{merged_matches_filename}" if merged_matches_filename else None

        result_id = save_result(
            db_image_path, item_type, result.get("count", 0), "", user_id,
            segmentation_image_path=seg_image_path,
            matched_segment_image_paths=matched_segment_image_paths,
            matched_segments=matched_segments_meta,
            matched_segments_merged_path=merged_matches_path,
            count_confidence=result.get("count_confidence"),
        )

        image_url = host_url.rstrip("/") + f"/uploads/{filename}"
        segmentation_url = host_url.rstrip("/") + f"/uploads/{seg_filename}" if seg_filename else None
        matched_segment_urls = [host_url.rstrip("/") + f"/{p}" for p in matched_segment_image_paths]
        matched_segments = [{
            "url": host_url.rstrip("/") + f"/uploads/{m.get('filename')}",
            "label": m.get("label"),
            "predicted_class": m.get("predicted_class"),
            "label_conf": m.get("label_conf"),
            "class_conf": m.get("class_conf"),
            "path": f"uploads/{m.get('filename')}",
        } for m in matched_segments_meta]
        merged_matches_url = host_url.rstrip("/") + f"/{merged_matches_path}" if merged_matches_path else None

        results.append({
            "filename": filename,
            "result_id": str(result_id),
            "expected_count": expected_count,
            "detected_count": result.get("count", 0),
            "count_confidence": result.get("count_confidence"),
            "item_type": item_type,
            "background": background,
            "image_url": image_url,
            "segmentation_url": segmentation_url,
            "matched_segment_urls": matched_segment_urls,
            "matched_segments": matched_segments,
            "matched_segments_merged_url": merged_matches_url,
        })

    return results
