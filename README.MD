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
source .venv/bin/activate

# Install deps
pip install --upgrade pip
pip install -r backend/requirements.txt

# CPU-only PyTorch (fastest to get started)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

### Environment Variables

The backend uses MongoDB; defaults are provided but you can override:
```bash
export MONGO_URI="YOUR_MONGODB_URI"  # default points to sample Atlas cluster in code
export DB_NAME="object_counter"
export COLLECTION_NAME="results"
```

### Run the Backend
# From the repo root (where the "backend" folder lives):
```bash
export FLASK_APP=backend.app:app
flask run --port 5000
```
- Open API docs: http://localhost:5000/docs
- The frontend assumes http://localhost:5000 for images/API by default.

## Frontend Setup
This project uses Create React App.
```bash
cd frontend/react-app
npm install
npm start
```

Open http://localhost:3000

The UI now includes:

- Advanced Options accordion (off by default).

- Few-shot profile picker + quick create (manage profiles; exemplar upload available via API if you add a page later).

- The same look/feel and layout as before.

If your API is not on http://localhost:5000, update your Axios base URL in frontend/react-app/src/api/axiosConfig.js.

## API Documentation

Swagger UI lives at /docs. Below are the key endpoints.

### Namespaces

- Counting (/Counting)

- Correction (/Correction)

- Auth (/Auth)

- FewShot (/FewShot) ← NEW

### Counting
POST /Counting/count

Upload a single image to count a specific item.

Content-Type: multipart/form-data

Form fields:

- item_type (string, required): target label (e.g., "cat").

- image (file, required): .png, .jpg, .jpeg, .bmp, .gif

- user_id (string, required): user identifier to associate result

Advanced (optional):

- mode: "advanced" to enable knobs (default is basic)

- few_shot_profile: name of a few-shot profile to use

- points_per_side (int)

- pred_iou_thresh (float)

- stability_score_thresh (float)

- min_mask_region_area (int)

- max_masks (int)


200 response (example):
```json
{
  "result_id": "66f5...abc",
  "count": 2,
  "count_confidence": 0.82,
  "labels": ["cat", "person", "..."],
  "segments": 7,
  "image_url": "http://localhost:5000/uploads/scene.jpg",
  "segmentation_url": "http://localhost:5000/uploads/scene_seg.png",
  "matched_segment_urls": [...],
  "matched_segments": [
    {
      "url": "http://localhost:5000/uploads/scene_match_2.png",
      "label": "cat",
      "predicted_class": "tabby, tiger cat",
      "label_conf": 0.78,
      "class_conf": 0.91,
      "path": "uploads/scene_match_2.png"
    }
  ],
  "matched_segments_merged_url": "http://localhost:5000/uploads/scene_matches.png"
}
```



Errors: 400 (bad input), 500 (model/db).

POST /Counting/batch_count

Upload multiple images at once.

Content-Type: multipart/form-data

Fields:

- images (file[], required)

- item_type (string, required)

- user_id (string, required)

(same Advanced params as /Counting/count are also supported)

200 response:
{ "results": [ { ...single result payload per image... } ] }


GET /Counting/auto_generate

Utility that creates synthetic tests, runs counting, and returns results (for dev/testing).

Query:

num_tests (int), max_objects (int), user_id (string)

### Correction
POST /Correction/correct

Submit a manual correction for a prior result.

JSON body: { "result_id": "<id>", "correct_count": <int> }

Responses: 200 OK, 400 missing fields, 500 db error.

### Auth
POST /Auth/register
{ "email": "user@example.com", "password": "pass123" }
201 on create, 200 with message if already exists.

POST /Auth/login
{ "email": "user@example.com", "password": "pass123" }
200 returns { "user_id": "...", "email": "..." }
Frontend saves user_id to localStorage.

POST /Auth/forgot-password
{ "email": "user@example.com" }
200 returns plaintext password if found; otherwise 404.


GET /Auth/previous-results?user_id=<id>
Returns the list of prior results for that user.

### FewShot (NEW)

Manage few-shot profiles and exemplars used by the Advanced pipeline.

POST /FewShot/create

multipart/form-data:

- name (string, required)

- encoder (string, default "clip")

- temperature (float, default 20.0)

- threshold (float, default 0.25)

GET /FewShot/list

Returns { "profiles": ["name1","name2", ...] }

POST /FewShot/delete

multipart/form-data: name (string)
POST /FewShot/add_exemplars

multipart/form-data:

- name (string, required): profile name

- label (string, required): label to associate (e.g., "wrench")

- images (file[], required): exemplar image files (close crops work best)

Use these to build a profile, then pass few_shot_profile=<name> when calling /Counting/count or /Counting/batch_count with mode=advanced.

## Frontend Highlights

- Image Upload (ImageUpload.jsx)

- Single or batch

- Item type selector
Advanced Options (accordion):

- Toggle on/off

- Choose Few-shot profile (and quick create)

- SAM tuning knobs: points_per_side, pred_iou_thresh, stability_score_thresh, min_mask_region_area, max_masks

- Detection Results (DetectionResult.jsx)

- Shows segmentation overlay OR original

- Shows merged matched segments (composite) or grid

- Model count, confidence, and Submit Correction

- Results List (ResultList.jsx)

- Paginated history for the logged-in user

- The overall look & feel (gradients, shadows, card styling) remain unchanged.

## Tests & Coverage
Run Tests
# From repo root:
```bash
python -m unittest discover backend/tests -v
```

Coverage
```bash
pip install coverage
coverage run -m unittest discover backend/tests
coverage report -m
coverage xml
```


Notes

Some tests are skipped in CI using CI=true to avoid heavy model downloads/compute.

Mocked tests verify API surface without GPUs or model weights.

New tests cover:

- Advanced parameter passthrough

- Few-shot profile CRUD and exemplar flow (mocked)

- Batch, auto-generate endpoints


Project Structure
```text
group-2/
├─ backend/
│  ├─ app/
│  │  ├─ __init__.py            # Flask app + RESTX
│  │  └─ routers.py             # Routes & namespaces
│  ├─ models/
│  │  ├─ model.py               # SAM + classifier, Advanced + Few-shot support
│  │  ├─ db.py                  # Mongo helpers
│  │  └─ fewshot.py             # FewShotManager (profiles, exemplars)  ← NEW
│  ├─ tests/
│  │  ├─ test_api.py
│  │  └─ test_model.py
│  └─ requirements.txt
├─ frontend/
│  └─ react-app/
│     ├─ src/
│     │  ├─ api/
│     │  │  └─ imageApi.jsx     # Advanced + Few-shot API calls  ← UPDATED
│     │  ├─ components/
│     │  │  ├─ ImageUpload.jsx  # Advanced UI + profile selector ← UPDATED
│     │  │  └─ DetectionResult.jsx
│     │  ├─ pages/
│     │  │  ├─ Home.jsx
│     │  │  ├─ ResultList.jsx
│     │  │  ├─ Login.jsx
│     │  │  └─ Register.jsx
│     │  ├─ routes.jsx
│     │  ├─ global.css
│     │  └─ app.css
│     └─ package.json
└─ README.md
```



## Jupyter Notebook: Few-shot Quickstart

You can prototype the few-shot flow directly in a notebook. A ready-to-run script is included in the conversation above; it covers:

Direct mode: import FewShotManager + count_objects and run in-process

HTTP mode: call /FewShot/* and /Counting/count from a running Flask server

Visualize segmentation overlays and matched segments

Put a few sample images in uploads/ (e.g., cat_1.jpg, cat_2.jpg, scene.jpg) and run the cells.


## CI/CD

Pipeline installs CPU PyTorch and runs unit tests.

Caches pip/venv for faster builds.

Publishes coverage.xml artifact.