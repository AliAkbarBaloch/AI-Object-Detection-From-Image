import os
import io
import base64
import random
import requests
from PIL import Image, ImageFilter
import numpy as np
from models import model as model_module
from models.db import save_result

# -----------------------
# Config and constants
# -----------------------

# AI image generation service
IMAGE_API_BASE = os.getenv("AI_IMAGE_API_BASE", "http://llm-web.aieng.fim.uni-passau.de")
IMAGE_API_URL = f"{IMAGE_API_BASE.rstrip('/')}/v1/images/generations"
API_KEY = os.getenv(
    "AI_IMAGE_API_KEY",
    "gpustack_57a56c1413d72797_f7e296ff29847df9923b3b3c3dac3e15",
)
IMAGE_API_HEADERS = {
    "Content-type": "application/json",
    "Authorization": f"Bearer {API_KEY}",
}

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

CANDIDATE_OBJECTS = [
    "dog",
    "cat",
    "car",
    "tree",
    "person",
    "ball",
    "chair",
    "table",
]


# -----------------------
# Image utilities
# -----------------------

def add_noise(img, noise_level=30):
    """Add Gaussian noise to an image."""
    arr = np.array(img)
    noise = np.random.normal(0, noise_level, arr.shape).astype(np.int16)
    noisy_arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_arr)


def transform_image(img, rotate=False, blur=False, noise=False, *, blur_sigma=2, rotate_angles=(0, 90, 180, 270), noise_level=30):
    """Apply optional transformations to vary clarity/background.

    - rotate: rotate by a random angle from rotate_angles
    - blur: Gaussian blur with sigma=blur_sigma
    - noise: Gaussian noise with std=noise_level
    """
    if rotate:
        angle = random.choice(list(rotate_angles) or [0])
        img = img.rotate(angle, expand=True)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur_sigma))
    if noise:
        img = add_noise(img, noise_level=noise_level)
    return img


def build_prompt(background: str, objects: list[dict]) -> str:
    """Compose a text prompt from a background and a list of objects.

    objects: list of {"type": str, "count": int}
    """
    parts = [f"Background: {background}."]
    if objects:
        obj_phrases = [f"{o['count']} {o['type']}(s)" for o in objects]
        parts.append("Objects: " + ", ".join(obj_phrases) + ".")
    return " ".join(parts)


def generate_image(prompt, size=(512, 512)):
    """Generate an image using the provided AI endpoint, with graceful fallback.

    This function keeps the same signature used in tests. If the API call fails,
    it returns a blank image to allow tests to proceed offline.
    """
    data = {
        "n": 1,
        "size": f"{size[0]}x{size[1]}",
        "seed": None,
        "sample_method": "euler",
        "cfg_scale": 1,
        "guidance": 3.5,
        "sampling_steps": 20,
        "negative_prompt": "",
        "strength": 0.75,
        "schedule_method": "discrete",
        "model": "flux.1-schnell-gguf",
        "prompt": prompt,
    }

    try:
        response = requests.post(IMAGE_API_URL, headers=IMAGE_API_HEADERS, json=data, timeout=60)
        response.raise_for_status()
        resp_json = response.json()
        if "data" not in resp_json or not resp_json["data"]:
            raise ValueError("No 'data' in image API response")
        b64_str = resp_json["data"][0].get("b64_json")
        if not b64_str:
            raise ValueError("No 'b64_json' in image API response")
        return Image.open(io.BytesIO(base64.b64decode(b64_str)))
    except Exception as e:
        # Fallback for offline/CI: return a simple blank image
        print(f"[auto_test_gen] Image API unavailable, using fallback image. Reason: {e}")
        return Image.new("RGB", size, color=(240, 240, 240))


def count_via_api(image_path: str, item_type: str, api_base_url: str) -> dict:
    """Send the image to the backend counting API and return its JSON.

    Returns a dict with at least: count, count_confidence, and optional filenames/paths.
    """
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
    # Generation/configuration knobs
    size: tuple[int, int] = (512, 512),
    backgrounds: list[str] | None = None,
    object_types: list[str] | None = None,
    min_types_per_image: int = 1,
    max_types_per_image: int = 3,
    # Clarity controls
    rotate: bool | None = None,
    blur: bool | None = None,
    noise: bool | None = None,
    blur_sigma: float = 2.0,
    noise_level: int = 30,
    rotate_angles: tuple[int, ...] = (0, 90, 180, 270),
    # Counting mode
    use_backend_api: bool = False,
) -> list[dict]:
    """Generate images and evaluate counting either via local model or API.

    - Supports multiple different object types per image; one target type is selected
      per image for evaluation and comparison.
    - Transform options control overall clarity (rotate/blur/noise).
    """
    results = []

    backgrounds = backgrounds or [
        "a sunny beach",
        "a snowy mountain",
        "a classroom",
        "a busy street",
        "a forest",
    ]
    object_types = object_types or CANDIDATE_OBJECTS

    for i in range(num_tests):
        background = random.choice(backgrounds)

        # Choose how many different object types to include in this image
        n_types = max(1, min(max_types_per_image, max(min_types_per_image, 1)))
        n_types = random.randint(min_types_per_image, max_types_per_image)
        chosen_types = random.sample(object_types, k=min(n_types, len(object_types)))
        objects = [
            {"type": t, "count": random.randint(1, max_objects)}
            for t in chosen_types
        ]

        # Choose a target type from the included ones for evaluation
        target = random.choice(objects)
        item_type = target["type"]
        expected_count = target["count"]

        # Compose prompt and generate image
        prompt = build_prompt(background, objects)
        img = generate_image(prompt, size=size)

        # Decide transforms per image if not explicitly specified
        do_rotate = rotate if rotate is not None else random.choice([True, False])
        do_blur = blur if blur is not None else random.choice([True, False])
        do_noise = noise if noise is not None else random.choice([True, False])
        img = transform_image(
            img,
            rotate=do_rotate,
            blur=do_blur,
            noise=do_noise,
            blur_sigma=blur_sigma,
            rotate_angles=rotate_angles,
            noise_level=noise_level,
        )

        # Save generated image
        filename = f"auto_test_{i+1}.png"
        save_path = os.path.join(UPLOAD_DIR, filename)
        img.save(save_path)

        # Obtain detection result (via API or local model)
        if use_backend_api:
            try:
                resp = count_via_api(save_path, item_type, host_url)
                result = {
                    "count": resp.get("count", 0),
                    "segmentation_filename": (resp.get("segmentation_url") or "").split("/uploads/")[-1] or None,
                    "matched_segment_filenames": [
                        (u or "").split("/uploads/")[-1]
                        for u in (resp.get("matched_segment_urls") or [])
                        if u
                    ],
                    "matched_segments": resp.get("matched_segments") or [],
                    "matched_segments_merged_filename": (resp.get("matched_segments_merged_url") or "").split("/uploads/")[-1] or None,
                    "count_confidence": resp.get("count_confidence"),
                }
            except Exception as e:
                # Fallback locally if API fails
                print(f"[auto_test_gen] Backend API count failed, falling back to local: {e}")
                result = model_module.count_objects(save_path, item_type)
        else:
            try:
                result = model_module.count_objects(save_path, item_type)
            except Exception as e:
                # CI/containers may lack libGL/cv2; fallback to a no-op detector
                print(f"[auto_test_gen] Local model count failed, using fallback. Reason: {e}")
                result = {
                    "count": 0,
                    "segmentation_filename": None,
                    "matched_segment_filenames": [],
                    "matched_segments": [],
                    "matched_segments_merged_filename": None,
                    "count_confidence": None,
                }

        # Prepare DB fields
        db_image_path = f"uploads/{filename}"
        seg_filename = result.get("segmentation_filename")
        seg_image_path = f"uploads/{seg_filename}" if seg_filename else None
        matched_segment_filenames = result.get("matched_segment_filenames") or []
        matched_segment_image_paths = [f"uploads/{fn}" for fn in matched_segment_filenames]
        matched_segments_meta = result.get("matched_segments") or []
        merged_matches_filename = result.get("matched_segments_merged_filename")
        merged_matches_path = f"uploads/{merged_matches_filename}" if merged_matches_filename else None

        # Save into DB
        result_id = save_result(
            db_image_path,
            item_type,
            result.get("count", 0),
            "",
            user_id,
            segmentation_image_path=seg_image_path,
            matched_segment_image_paths=matched_segment_image_paths,
            matched_segments=matched_segments_meta,
            matched_segments_merged_path=merged_matches_path,
            count_confidence=result.get("count_confidence"),
        )

        # Build response
        image_url = host_url.rstrip("/") + f"/uploads/{filename}"
        segmentation_url = host_url.rstrip("/") + f"/uploads/{seg_filename}" if seg_filename else None
        matched_segment_urls = [host_url.rstrip("/") + f"/{p}" for p in matched_segment_image_paths]
        matched_segments = [
            {
                "url": host_url.rstrip("/") + f"/uploads/{m.get('filename')}",
                "label": m.get("label"),
                "predicted_class": m.get("predicted_class"),
                "label_conf": m.get("label_conf"),
                "class_conf": m.get("class_conf"),
                "path": f"uploads/{m.get('filename')}",
            }
            for m in matched_segments_meta
        ]
        merged_matches_url = host_url.rstrip("/") + f"/{merged_matches_path}" if merged_matches_path else None

        results.append(
            {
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
            }
        )

    return results
