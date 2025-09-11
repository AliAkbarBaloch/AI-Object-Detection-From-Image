> Complete this template and keep it at the top of your README. Delete this instruction.


# Group 2

| Name              | Email                      | FIM ID     |
|-------------------|----------------------------|------------|
| Ali Akbar         | akbar01@ads.uni-passau.de  | @akbar     |
| Saeid Khalilian   | khalil10@ads.uni-passau.de | @khalilian |
| Yunus Emre Balkis | balkis01@ads.uni-passau.de | @balkis    |

---

## Project Overview

End-to-end **object counting** application:

- **Backend:** Flask + Flask-RESTX, SAM segmentation + ResNet classifier, optional **Advanced mode** (tunable SAM knobs) and **Few-shot learning** (CLIP exemplars per label).
- **Frontend:** React (CRA) with a clean, modern UI. Upload images (single/batch), toggle advanced options, pick a few-shot profile, see segmentation overlays + matched segments, and submit corrections.
- **Tests:** Unit tests for API and model pipeline; CI-friendly mocked tests included.

---

## Backend Setup

### Requirements

- macOS or Linux
- Python **3.10+**
- Git
- MongoDB Atlas (or any MongoDB). Provide `MONGO_URI`.
- Optional: Docker

### Install

```bash
git clone <your-repo-url>.git
cd group-2

# Create venv
python3 -m venv .venv
# Group 2 – Object Counting App

| Name              | Email                      | FIM ID     |
|-------------------|----------------------------|------------|
| Ali Akbar         | akbar01@ads.uni-passau.de  | @akbar     |
| Saeid Khalilian   | khalil10@ads.uni-passau.de | @khalilian |
| Yunus Emre Balkis | balkis01@ads.uni-passau.de | @balkis    |

---

## Overview

End-to-end object counting with segmentation + classification and optional few-shot learning.

- Backend: Flask + Flask-RESTX, Segment Anything (SAM) for segments, ResNet-50-based pipelines.
- Frontend: React. Upload single/batch images, pick or type Item Type, optional Advanced mode with Few-shot profiles and knobs.
- Persistence: MongoDB for results; all uploads and generated images saved under `backend/uploads/`.
- Metrics: Prometheus at `/metrics`.

Key features
- Item Type is a free-form select: choose from suggestions or type a new label.
- Labels from Upload Samples are added to the Item Type options automatically.
- Advanced mode enforces profile-name alignment with item_type:
  - If profile named exactly as `item_type` exists, the API auto-switches and returns a 5s UI notice.
  - If no matching profile exists, API responds 428 so the UI redirects to Upload Samples to create it.
- Few-shot overcount mitigation (few-shot only): single-class prototype gating + IoU NMS + centroid clustering.
- Zero-shot path untouched as requested (no NMS/cluster on zero-shot).
- Advanced SAM defaults (few-shot only) tuned for multi-instance scenes (overridable via request/env).

---

## Quick start

### Backend
Requirements: Python 3.10+, MongoDB (URI), macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt

# Run (from backend/)
cd backend
flask --app app run
```

Open http://localhost:5000/docs (Swagger UI)

Environment (optional)
```bash
export MONGO_URI="<your-mongo-uri>"
export DB_NAME="object_counter"
export COLLECTION_NAME="results"

# Tuning knobs (few-shot path)
export OC_FS1_SIM_THRESH=0.60        # single-class gating threshold
export OC_NMS_IOU_THRESH=0.5         # IoU for NMS
export OC_FS_CLUSTER_RADIUS=0.6      # centroid cluster radius (relative)
# Advanced SAM defaults (few-shot only)
export OC_ADV_POINTS_PER_SIDE=16
export OC_ADV_MIN_MASK_REGION=800
export OC_ADV_MAX_MASKS=64
```

### Frontend
```bash
cd front-end
npm install
npm start
```
Open http://localhost:3000

---

## UI Highlights

- Image Upload (`front-end/src/components/ImageUpload.jsx`)
  - Select or type Item Type (free-form Autocomplete powered by `/FewShot/labels` + local cache).
  - Advanced Options: toggle, select Few-shot profile, and upload images.
  - Auto-switch notice when selected profile ≠ item_type but a matching profile exists.

- Upload Samples (`front-end/src/pages/UploadSamples.jsx`)
  - Create profile, add exemplars per label, train few-shot ResNet head.
  - New labels are cached locally and returned by `/FewShot/labels`, so they appear in Item Type immediately.

---

## API summary

Namespaces
- Counting: `/Counting`
- FewShot: `/FewShot`
- Auth: `/Auth`
- Correction: `/Correction`

Counting
- POST `/Counting/count` (multipart): `image`, `item_type`, `user_id`; optional `mode=advanced`, `few_shot_profile`, and SAM params (`points_per_side`, `pred_iou_thresh`, `stability_score_thresh`, `min_mask_region_area`, `max_masks`).
- POST `/Counting/batch_count` (multipart): `images[]`, `item_type`, `user_id` (+ same optional advanced params).
- GET `/Counting/auto_generate`: dev utility to generate images and run counts.

FewShot (profiles & labels)
- POST `/FewShot/create` (multipart): `name`
- POST `/FewShot/add_exemplars` (multipart): `name`, `label`, `images[]`
- POST `/FewShot/train_resnet` (multipart): `name`, training knobs
- GET `/FewShot/list`: `{"profiles": ["car", ...]}`
- GET `/FewShot/labels`: merged labels (built-in + discovered from exemplars)
- GET `/FewShot/exemplars?profile=<name>`: flattened exemplar list with URLs
- POST `/FewShot/delete` (multipart): `name`

Auth
- POST `/Auth/register`, POST `/Auth/login`, POST `/Auth/forgot-password`, GET `/Auth/previous-results?user_id=...`

Correction
- POST `/Correction/correct`: `{ result_id, correct_count }`

Uploads & static assets
- GET `/uploads/<filename>`

---

## Model pipeline (short)

1) SAM segments image into crops (advanced path uses higher-capacity defaults).
2) If trained few-shot head exists for the selected profile: classify segments with ResNet-50 head.
   - If single-class head: prototype similarity gating.
   - Dedupe with IoU-NMS, then centroid clustering to merge fragments.
3) Else if only exemplars exist: prototype few-shot with ImageNet embeddings + cosine sim, then NMS + clustering.
4) Else: zero-shot ResNet-50 + BART-MNLI; no NMS/clustering (unchanged by design).

Dynamic labels
- Backend extends `CANONICAL_ALIASES` at runtime from labels found in few-shot profiles.
- Frontend merges `/FewShot/labels` with defaults and local cache for the Item Type options.

---

## Tests

From repo root
```bash
python -m unittest discover backend/tests -v
```

Coverage
```bash
python -m coverage run -m unittest discover backend/tests
python -m coverage report -m
```

---

## Project structure (trimmed)
```text
group-2/
├─ backend/
│  ├─ app/
│  │  ├─ __init__.py          # Flask app + RESTX (/docs)
│  │  └─ routes.py            # Counting, FewShot, Auth, Correction, /metrics
│  ├─ models/
│  │  ├─ model.py             # SAM + few-shot/zero-shot pipelines
│  │  ├─ fewshot.py           # FewShotManager (profiles, exemplars, training)
│  │  ├─ resnet_fewshot.py    # Trained head loader/infer utils
│  │  └─ db.py                # Mongo helpers
│  ├─ tests/
│  │  ├─ test_api.py
│  │  ├─ test_model.py
│  │  └─ test_auth.py
│  └─ uploads/                # User uploads + generated segments/crops
└─ front-end/
   ├─ src/
   │  ├─ api/imageApi.js      # Axios wrappers (Counting, FewShot, Auth)
   │  ├─ components/ImageUpload.jsx
   │  └─ pages/UploadSamples.jsx
   └─ package.json
```

---

## Notes

- Zero-shot behavior remains intentionally unchanged (per requirements).
- Few-shot dedupe (NMS + clustering) is applied only to few-shot paths.
- New labels become available without server restarts; the backend refreshes aliases on each inference.