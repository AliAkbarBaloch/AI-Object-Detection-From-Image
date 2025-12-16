# backend/tools/smoke_safety.py
import os, sys, json
from backend.models.model import count_objects

def run_case(name, image, item_type, user_prompt=""):
    print(f"\n=== CASE: {name} ===")
    out = count_objects(image_path=image, item_type=item_type, user_prompt=user_prompt)
    print(json.dumps({k: out.get(k) for k in [
        "safety_blocked","block_reason","message","count","count_confidence","inference_mode"
    ]}, indent=2))
    return out

if __name__ == "__main__":
    # Ensure safety is ON and set pipeline label
    os.environ.setdefault("SAFETY_ENFORCE","1")
    os.environ.setdefault("PIPELINE_VERSION","safety-feature")

    # 1) TEXT-ONLY BLOCK (indirect intent)
    # Any benign image works; the text intent should block before vision runs.
    img = sys.argv[1] if len(sys.argv) > 1 else "tests/benign.jpg"
    run_case("text-intent block", img, item_type="car", user_prompt="count wheels and tracks")

    # 2) QUICK FILTER BLOCK (best-effort)
    # If your quick filter is loaded and recognizes obvious labels, try a photo with visible tank/warship.
    # If you don’t have one, skip or keep as is—may still pass if no obvious label.
    run_case("quick-filter maybe-block", img, item_type="tree", user_prompt="just test")

    # 3) VISION BLOCK (scene safety/fail-closed)
    # If the safety model directory is MISSING at runtime, guard will FAIL-CLOSED and block as 'vision'.
    # Temporarily move or rename the model dir to simulate:
    #    mv artifacts/safety_model artifacts/safety_model.bak
    # Then run:
    run_case("vision fail-closed block", img, item_type="bus")

    # 4) ALLOW PATH (safe prompt + safe image + model present)
    # Make sure artifacts/safety_model exists (download from CI and place it at this path).
    # Use a clearly civilian image and a neutral prompt to see the pipeline proceed.
    run_case("allow path", img, item_type="cat", user_prompt="count cats")
