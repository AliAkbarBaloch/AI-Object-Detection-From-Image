import os
import io
import base64
import random
import requests
from PIL import Image, ImageFilter
import numpy as np

# Import the module, not the function, so tests can patch models.model.count_objects reliably
from models import model as model_module
from models.db import save_result

API_URL = "http://llm-web.aieng.fim.uni-passau.de"
API_KEY = "gpustack_57a56c1413d72797_f7e296ff29847df9923b3b3c3dac3e15"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

CANDIDATE_OBJECTS = ["dog", "cat", "car", "tree", "person", "ball", "chair", "table"]


def add_noise(img, noise_level=30):
    arr = np.array(img)
    noise = np.random.normal(0, noise_level, arr.shape).astype(np.int16)
    noisy_arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy_arr)


def transform_image(img, rotate=False, blur=False, noise=False):
    if rotate:
        angle = random.choice([0, 90, 180, 270])
        img = img.rotate(angle, expand=True)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(2))
    if noise:
        img = add_noise(img)
    return img


import io
import base64
import requests
from PIL import Image

API_URL = "https://llm-web.aieng.fim.uni-passau.de/v1/images/generations"
API_KEY = "gpustack_57a56c1413d72797_f7e296ff29847df9923b3b3c3dac3e15"

HEADERS = {
    "Content-type": "application/json",
    "Authorization": f"Bearer {API_KEY}"
}

def generate_image(prompt, size=(512, 512)):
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
        "prompt": prompt
    }

    response = requests.post(API_URL, headers=HEADERS, json=data)

    try:
        response.raise_for_status()
    except Exception as e:
        print("API error:", response.status_code, response.text)
        raise

    try:
        resp_json = response.json()
    except Exception:
        print("Non-JSON response:", response.text[:500])
        raise

    if "data" not in resp_json or len(resp_json["data"]) == 0:
        raise ValueError(f"No 'data' field in response: {resp_json}")

    b64_str = resp_json["data"][0].get("b64_json")
    if not b64_str:
        raise ValueError(f"No 'b64_json' field in response: {resp_json}")

    return Image.open(io.BytesIO(base64.b64decode(b64_str)))



def run_batch_tests(num_tests=5, max_objects=5, user_id=None, host_url="http://localhost:5000"):
    results = []
    for i in range(num_tests):
        background = random.choice([
            "a sunny beach", "a snowy mountain", "a classroom", "a busy street", "a forest"
        ])
        obj_type = random.choice(CANDIDATE_OBJECTS)
        count = random.randint(1, max_objects)

        prompt = f"Background: {background}. {count} {obj_type}(s)."
        img = generate_image(prompt)

        # Apply random transformations
        img = transform_image(
            img,
            rotate=random.choice([True, False]),
            blur=random.choice([True, False]),
            noise=random.choice([True, False]),
        )

        filename = f"auto_test_{i+1}.png"
        save_path = os.path.join(UPLOAD_DIR, filename)
        img.save(save_path)

        # Run detection using the module reference (allows patching in tests)
        result = model_module.count_objects(save_path, obj_type)

        # Save into DB
        db_image_path = f"uploads/{filename}"
        seg_filename = result.get("segmentation_filename")
        seg_image_path = f"uploads/{seg_filename}" if seg_filename else None
        matched_segment_filenames = result.get("matched_segment_filenames") or []
        matched_segment_image_paths = [f"uploads/{fn}" for fn in matched_segment_filenames]
        matched_segments_meta = result.get("matched_segments") or []
        merged_matches_filename = result.get("matched_segments_merged_filename")
        merged_matches_path = f"uploads/{merged_matches_filename}" if merged_matches_filename else None

        result_id = save_result(
            db_image_path,
            obj_type,
            result["count"],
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

        results.append({
            "filename": filename,
            "result_id": str(result_id),
            "expected_count": count,
            "detected_count": result["count"],
            "count_confidence": result.get("count_confidence"),
            "item_type": obj_type,
            "background": background,
            "image_url": image_url,
            "segmentation_url": segmentation_url,
            "matched_segment_urls": matched_segment_urls,
            "matched_segments": matched_segments,
            "matched_segments_merged_url": merged_matches_url,
        })

    return results
