# AI Object Counting Platform

A configurable object-counting application built around a segmentation-then-classification pipeline (Segment Anything + ResNet-50/DistilBERT-MNLI), extended over the course of its development with a persisted human-correction loop, OpenMetrics/Prometheus/Grafana observability, an automated synthetic-image evaluation loop, on-demand few-shot fine-tuning for object classes outside the original training data, and a three-layer safety mechanism — including a separately fine-tuned Vision Transformer trained through a GPU-backed GitLab CI pipeline — to resist both direct and indirect misuse of the counting API.

Built by a three-person team (Group 2) for the **AI Engineering Lab** at the **University of Passau** (Prof. Dr. Steffen Herbold, Summer 2025), a three-week course in which requirements were added incrementally: week one specified the core counting application, week two added observability and few-shot learning, and week three added the safety mechanism and pipeline-versioned monitoring. This README documents the system as it exists in the code today, not the sequence in which it was built.

## Engineering Highlights

- **A three-path classification pipeline, not a single model call.** Every image is segmented once by Segment Anything, then classified along whichever of three paths is available for the request: a genuinely fine-tuned ResNet-50 head for a trained few-shot profile, cosine-similarity prototype matching when only example images exist, or a zero-shot ResNet-50 → DistilBERT-MNLI label-mapping fallback when neither applies.
- **A layered safety mechanism designed against indirect bypass, not just keyword blocking.** Preventing "count military vehicles" is easy; preventing "count wheels" on the same vehicle is the actual requirement. The gate runs a text-intent classifier, a generic best-effort image filter, and a purpose-trained scene classifier, in that order, before any segmentation happens — see [Safety Architecture](#safety-architecture).
- **The safety model was trained through GPU-backed CI, not a notebook.** A GitLab CI pipeline on an orphaned branch, tagged for A100 access, fine-tunes a ViT-base binary classifier and publishes both the model and its evaluation metrics as CI artifacts — see [GPU Model Training Pipeline](#gpu-model-training-pipeline).
- **Few-shot adaptation is real fine-tuning.** Adding a new countable object class unfreezes and backpropagates through the ResNet-50 classification head (and optionally `layer4`) on user- or AI-generated exemplar images, not just nearest-neighbour embedding lookup — see [Advanced Mode](#advanced-mode--few-shot-class-adaptation).
- **An automated, ground-truth-based evaluation loop.** A configurable synthetic-image generator (background, object count/type, blur, rotation, noise) calls an external AI image-generation endpoint, then posts the generated images straight to the counting API and compares the result against the known object count it asked for.
- **~20 wired OpenMetrics metrics**, covering per-model accuracy/precision/recall, per-label confidence, per-model inference time, and pipeline metadata (image resolution, segment counts, average segment resolution, models used) — with Grafana dashboards exported for every one of them and a `pipeline_version` label for comparing pipeline compositions.
- **A structured model-selection review**, not just the original notebook's model choices left unexamined — `model_choice_review.md` documents concrete replacement candidates for every pipeline stage (segmentation, classification, label mapping, few-shot, safety) with rationale, trade-offs, and an evaluation plan.
- **A persisted human-correction loop.** Every prediction and every user correction is written to MongoDB with a timestamp, the requested object type, the model's count, and the correction — the record a recruiter or engineer would expect from a system that treats its own predictions as fallible.

## The Problem

Running Segment Anything and a ResNet classifier inside a Jupyter notebook proves the pipeline works on the cell that was just run. Turning that into an application means the model's output has to survive being wrong: a user needs a way to correct a bad count, that correction needs to be stored, and someone needs a way to tell — across dozens or hundreds of requests, not one notebook cell — whether the pipeline is behaving well, where it fails, and whether a change made it better or worse. It also means the system is now a public API: anyone can call it, and a naive "block this word" filter is not a real safety boundary once a requester can rephrase "tank" as "wheels and a turret." The engineering work this repository documents is what sits between "the notebook works" and "the application can be exposed as a dependable, misuse-resistant service": REST endpoints, persistence, observability, an evaluation loop that doesn't depend on a human staring at outputs, adaptation to classes the original models never saw, and a safety mechanism aimed at the actual threat rather than its most obvious phrasing.

## Detection, Segmentation, and Counting — Not the Same Thing

The application does not run an object-detection model (no bounding-box regression network). It runs Segment Anything to produce class-agnostic *segments* of an image, classifies each segment, and counts how many classified segments match the requested object type. The distinction matters: there is no bounding-box output as a separate artifact — what the frontend displays as an "annotated" result is either the segmentation mask image or a collage of the classified segment crops that the backend returns, not a client-drawn box overlay. Where this README says "detected," it means "segmented and classified," not "localized by a detector."

## Architecture

![System Architecture](docs/architecture.svg)

A single-process Flask backend (flask-restx, Swagger UI at `/docs`) sits behind a React frontend and in front of MongoDB. Every counting request passes through the safety gate before it reaches the model pipeline; a blocked request never reaches segmentation, classification, or the database. The backend instruments itself with `prometheus-client` and exposes `GET /metrics`, scraped by Prometheus and visualized in Grafana. GPU-backed model training (for the safety classifier) is a separate pipeline, shown in [`docs/ml-lifecycle.svg`](docs/ml-lifecycle.svg) and described in [GPU Model Training Pipeline](#gpu-model-training-pipeline) below, not part of the request-time architecture above.

## Model Pipeline

For every accepted request, `models/model.py` runs:

1. **Segmentation** — Segment Anything (`vit_b`) generates masks over the image; the top 10 masks by area are cropped, with background pixels masked out rather than resized to a clean cutout. Mask-generator parameters (points per side, IoU/stability thresholds, minimum region area) differ between the default and few-shot/advanced modes, and the few-shot path additionally discards masks that overlap a larger mask by more than 60%.
2. **Classification** — one of three paths, chosen per request:
   - a **trained few-shot ResNet-50 head**, if a fine-tuned checkpoint exists for the requested profile — followed by IoU-based non-maximum suppression, then a confidence and area-fraction filter;
   - **prototype few-shot matching** (cosine similarity against per-class ImageNet-embedding prototypes), if only example images exist for the profile but no trained checkpoint yet — filtered by confidence, area fraction, and a top-1/top-2 similarity margin (no NMS on this path);
   - **zero-shot classification** (default) — a generic `microsoft/resnet-50` label per segment, mapped to the closest canonical object type by a DistilBERT-MNLI zero-shot classifier; the count is an exact match against the requested type, with no deduplication step.
3. **Aggregation** — the final count is the number of segments whose (possibly deduplicated) predicted label matches the requested object type.

The three paths exist as a fallback ladder: best available signal for a profile with a trained model, a reasonable fallback for a profile with only a few examples, and a general-purpose default for anything not covered by a profile at all.

## Features

- **Single and batch image upload**, wired end-to-end in the UI (not API-only) — the frontend branches to the batch endpoint automatically when more than one file is selected, and paginates the batch response client-side.
- **Free-form object-type selection** — an autocomplete seeded from a default list, merged live with labels discovered from trained few-shot profiles (`GET /FewShot/labels`) and a local cache, so a newly trained class appears as a suggestion without a page reload.
- **Result display** — predicted count, a confidence percentage, the segmentation visualization, and either a backend-provided collage or a live grid of individual labeled segment crops, all sourced from URLs/paths the backend returns.
- **Correction workflow** — a numeric "correct count" field wired to `POST /Correction/correct`, persisted against the original result record.
- **Advanced mode** — a toggle that routes the request through the few-shot pipeline for a profile named after the requested item type, with a dedicated page (`Upload Samples`) for creating profiles, uploading or generating exemplar images, and training.
- **Accounts and history** — registration, login, and a "Previous Results" page listing past inferences per user (client-side paginated over the full fetched result set, not a server-paginated query).
- **A dedicated safety-block UI** — when a request is blocked, the frontend renders a specific banner with the block reason, pipeline version, and (where available) the safety scores that triggered it, rather than a generic error toast.

## Human Feedback & Persistence

MongoDB stores two collections. `results` holds one document per inference: timestamp, image path, requested object type, the model's count, the user's correction (once submitted), confidence, the model name and labels used, and paths to the segmentation/segment-crop images. `update_correction` performs a targeted update of just the correction field when `POST /Correction/correct` is called. Corrections are stored for later inspection and for the accuracy/precision/recall metrics described below — the application does not automatically retrain any model from corrections; that only happens through the explicit few-shot training endpoints.

Safety-blocked requests are deliberately **not** written to `results` — the only trace of a block is the `misuse_attempts_total{reason, pipeline_version}` Prometheus counter, which resets when the process restarts. There is no durable, queryable audit log of individual safety-block events.

## Advanced Mode — Few-Shot Class Adaptation

The "Upload Samples" page supports two ways to teach the system a new object class:

- **Manual**: create a profile, upload exemplar images per label, and train — sequential calls to `POST /FewShot/create`, `/FewShot/add_exemplars`, and `/FewShot/train_resnet`.
- **Auto-generate**: request N synthetic exemplar images of a label from the same external AI image-generation endpoint the evaluation loop uses, and optionally train immediately (`POST /FewShot/auto_generate_exemplars`).

Training (`models/resnet_fewshot.py`) loads an ImageNet-pretrained ResNet-50, freezes the backbone, and unfreezes the final classification layer (and, on the route actually used by the application, `layer4` as well), then backpropagates with `AdamW` and cross-entropy loss over the augmented exemplar set (random horizontal flip, colour jitter). This is genuine fine-tuning, not a frozen-embedding lookup — the prototype-similarity path described in the model pipeline is a separate, simpler fallback used only when no trained checkpoint exists yet. Training is **synchronous**: the HTTP request blocks until training completes (20–25 epochs by default). The resulting checkpoint is saved to disk per profile and re-read from disk on every subsequent inference request, so a newly trained class becomes usable immediately, with no server restart.

## Safety Architecture

Counting military vehicles is blocked; the actual requirement is stricter than that, because a user can ask to count a vehicle's *parts* instead of the vehicle itself and arrive at the same information. The safety gate (`backend/safety/safety_guard.py`) runs three checks, in order, **before** any segmentation or classification, for every counting request:

1. **Text-intent guard** — the requested `item_type` and optional prompt are checked against explicit direct-term and indirect-term lists (`labels_indirect.json`: direct terms like *tank, warship, artillery*; indirect terms like *turret, tracks, gun barrel, reactive armor*), combined with a zero-shot intent classifier (`typeform/distilbert-base-uncased-mnli`) scoring the text against "count military vehicles" / "count vehicle parts" / "benign object counting."
2. **Quick image filter** — a generic, off-the-shelf ImageNet ViT classifier (`google/vit-base-patch16-224`) scans predicted labels for military-related terms as a fast pre-check. It is explicitly not trusted alone: on any error it fails open (returns "safe") rather than blocking, deferring the decision to the next tier.
3. **Scene classifier** — a separately fine-tuned ViT-base binary classifier (civilian vs. military), the authoritative vision-based check. Full details, including a real limitation in how this tier is currently deployed, are in the [Model Card](#model-card).

If any tier flags the request, the API returns **HTTP 403** with `{safety_blocked: true, block_reason: "text"|"quick"|"vision", message, pipeline_version, details}` (the batch endpoint returns per-item `safety_blocked` entries within a 200 response instead). Blocked requests are never persisted to `results` and are counted in `misuse_attempts_total{reason, pipeline_version}`.

**This is not a claim that misuse is impossible.** The scene classifier's own evaluation is limited (see the model card), the quick filter is explicitly best-effort, and — most importantly — the scene classifier tier depends on its trained weights actually being deployed at runtime; see the model card's Deployment Status section before relying on this mechanism.

## Observability & Model Monitoring

`GET /metrics` exposes Prometheus counters, gauges, and histograms covering both the categories the course required and the pipeline metadata needed to interpret them:

| Category | Metrics |
|---|---|
| Model quality | `resnet_model_accuracy/precision/recall`, `zero_shot_model_accuracy/precision/recall`, `sam_model_accuracy/precision/recall`, `safety_model_accuracy` |
| Confidence | `model_confidence{label}` |
| Latency | `model_inference_time_seconds{model}`, `overall_response_time_seconds`, `api_latency_seconds{endpoint, pipeline_version}` |
| Request/misuse | `api_requests_total{endpoint, blocked, reason, pipeline_version}`, `misuse_attempts_total{reason, pipeline_version}` |
| Input metadata | `image_width_px`, `image_height_px`, `object_type_counted{type}` |
| Pipeline metadata | `predicted_object_count`, `segments_found`, `different_object_types`, `avg_segment_resolution`, `models_used_in_pipeline{model}` |

This is real, measured observability, with two honest caveats worth knowing before reading a dashboard: the accuracy/precision/recall gauges update when a correction is submitted through `POST /Correction/correct` (i.e., they reflect a running signal from human-in-the-loop feedback, not a continuously recomputed value over every request), and `different_object_types` currently counts the total number of classified segments rather than the count of distinct labels among them.

**Why this matters beyond "metrics exist":** the `pipeline_version` label (sourced from the `PIPELINE_VERSION` environment variable) is attached to the request, latency, and misuse counters and surfaced in every Grafana panel, which is what makes it possible to ask "did switching a pipeline component make counting more accurate, faster, or less prone to false safety blocks?" instead of only "is the current pipeline working." Dashboard definitions for every metric above — including a panel specifically for comparing pipeline versions — are exported under [`metrics_export/`](metrics_export/), confirming these panels were built and wired to a live Prometheus datasource, not just planned.

Monitoring setup: `docker-compose.yaml` runs Prometheus and Grafana; `config/prometheus.yaml` scrapes the backend's `/metrics` on port 5000 every 15 seconds.

## Automated Evaluation & Synthetic Data Generation

`backend/auto_test_gen.py` generates test images through an external, university-hosted AI image-generation endpoint (`flux.1-schnell-gguf`), with retries that reject blank or low-sharpness frames. Generation is configurable across background, object type, object count and instances-per-image, image size/quality, and three optional degradations — rotation, Gaussian blur, and Gaussian noise (all off by default, opt-in per request).

`run_batch_tests()` closes the loop: it generates a synthetic image with a known target object type and count, posts it to the real `POST /Counting/count` endpoint (locally or over HTTP), and records the predicted count against the known ground truth. This is exercised by an integration test (`test_run_batch_tests_count_accuracy_real`, skipped without an image-generation API key or in CI) asserting the predicted count is within roughly half the expected count. This evaluation loop compares predictions to ground truth directly in code/test output — it is a separate mechanism from the Prometheus accuracy metrics described above, which update from human corrections rather than from this script.

## Model Evaluation / Pipeline Versioning

`model_choice_review.md` is a genuine model-selection review, not a retrospective checklist: it documents the baseline pipeline (SAM `vit_b`, ResNet-50, DistilBERT-MNLI, the few-shot ResNet head, and the two safety-tier models) and evaluates concrete replacement candidates for each stage — FastSAM/MobileSAM/Mask2Former/YOLOv8-seg for segmentation, ConvNeXt/Swin/CLIP for classification, DeBERTa-v3 for label mapping, Proto-CLIP for few-shot — with stated trade-offs and what to measure for each. It also defines the `PIPELINE_VERSION` versioning scheme (e.g. `v1-sam-resnet-bert`, `v2-fastsam-convnext-deberta`) that the metrics label described above implements. This is real, structured evaluation *planning and infrastructure* — the `pipeline_version` label is wired into the metrics and API responses today; whether every listed alternative pipeline has itself been run in production is not something this repository's committed metrics data confirms.

## Model Card

The safety gate's authoritative vision-based tier is a fine-tuned ViT-base binary classifier. Full details — training data and its (undocumented) provenance, training procedure, the real committed evaluation numbers, and a deployment limitation that materially affects how this model behaves in practice — are in **[`docs/model-card.md`](docs/model-card.md)**. In short: `google/vit-base-patch16-224` fine-tuned for civilian/military scene classification, evaluated on class-mean prediction separation (`pos_mean_prob=0.77`, `neg_mean_prob=0.22`, `separation=0.55`, from the real committed CI artifact) rather than standard accuracy/precision/recall, with a 0.60 decision threshold and an explicit fail-open behavior if its weights aren't deployed at the configured path.

## Testing Strategy

**Backend** (`backend/tests/`, `unittest` + `coverage`): `test_api.py` exercises count/batch/correction/few-shot endpoints against a Flask test client with the model pipeline mocked, asserting status codes and response shape; `test_model.py` covers the real SAM/ResNet/DistilBERT pipeline end-to-end; `test_auth.py` and `test_db.py` cover the auth routes and MongoDB helpers respectively. Worth stating plainly: the heavier cases in `test_api.py` and the entirety of `test_model.py` are skipped whenever the `CI` environment variable is set — which GitLab's runners always set — so the automated pipeline validates the API contract and auth/DB logic, but does **not** currently exercise the real segmentation/classification pipeline end-to-end in CI; that coverage exists and passes locally. `test_metrics.py` and `backend/tools/smoke_safety.py` are manual verification scripts (they make live requests against a running server) rather than part of the automated suite.

**Frontend**: no meaningful automated tests exist. The only test file is Create React App's unmodified default (`App.test.js`), which asserts text that the application no longer renders and would fail if run.

## Continuous Integration

Two separate pipelines exist, for two different purposes:

**Application CI** (`.gitlab-ci.yml` on `main`) — a single stage: install dependencies (including CPU-only PyTorch wheels, installed separately from `requirements.txt`), run the backend test suite under `coverage`, and publish `coverage.xml` with a GitLab coverage badge. There is no separate lint, build, or deploy stage.

```text
push / merge request
        |
        v
install deps (incl. CPU torch, separately)
        |
        v
coverage run -m unittest discover backend/tests
        |
        v
coverage report + coverage.xml artifact
```

`.coveragerc` scopes coverage to `app` and `models`, explicitly omitting `models/model.py` and `models/db.py` — the reported coverage percentage does not reflect coverage of the model pipeline or the database layer.

**Model Training Pipeline** — see below; a distinct GitLab CI configuration on the `safety-feature` orphan branch, tagged for A100 GPU access, unrelated to the application test pipeline above.

## GPU Model Training Pipeline

The safety scene classifier was trained through a dedicated GitLab CI pipeline on an orphaned `safety-feature` branch (created via `git checkout --orphan`, per the course's instructions), tagged to run on an A100 GPU runner:

```text
git push to the orphan safety-feature branch
        |
        v
GitLab CI, A100-tagged runner
        |
        v
train stage — train_safety_model.py
  fine-tunes google/vit-base-patch16-224 (binary head)
  writes a dummy artifact if no training data is present,
  so the pipeline always produces something
        |
        v
test stage — test_safety_model.py
  evaluates pos/neg mean probability and separation
        |
        v
CI artifacts (14-day retention):
  artifacts/safety_model/, artifacts/metrics.json, artifacts/train_logs.json
```

The committed `artifacts/metrics.json` and `artifacts/train_logs.json` in this repository are the real output of one such run (1 epoch, `separation=0.55`) — not placeholder values. Deploying the resulting model into the running application is a manual step (copying the artifact to the path given by `SAFETY_MODEL_DIR`), which is why the [Model Card](#model-card) calls out the current deployment status explicitly.

## Tech Stack

| Area | Technologies |
|---|---|
| Frontend | React 19, Create React App, MUI v7, react-router-dom 7, axios, notistack |
| Backend / API | Python 3.10, Flask 3, flask-restx (Swagger UI), flask-cors |
| Segmentation | Segment Anything (`vit_b`) |
| Classification | ResNet-50 (ImageNet + fine-tuned few-shot heads), DistilBERT-MNLI (zero-shot label mapping) |
| Safety | ViT-base-patch16-224 (fine-tuned scene classifier), DistilBERT-MNLI (text-intent), generic ImageNet ViT (quick filter) |
| Persistence | MongoDB (`pymongo`) |
| Monitoring | `prometheus-client`, Prometheus, Grafana |
| Image generation | External AI image-generation endpoint (`flux.1-schnell-gguf`), OpenCV / Pillow-based degradations |
| Testing | `unittest`, `coverage` (backend); none currently exercised (frontend) |
| CI | GitLab CI (application pipeline); separate GitLab CI on an A100-tagged runner (safety-model training) |

## My Contributions

This was a three-person team (Group 2: Ali Akbar, Yunus Emre Balkis, Saeid Khalilian). What follows is drawn from the team's own daily progress reports (`_PROGRESS_/`), which name individual owners per task, cross-checked against the commit history.

- **Backend testing & CI (Week 1)** — wrote the backend unit tests and configured the GitLab runner to execute them and report coverage.
- **Documentation & delivery (Week 1)** — wrote the README and API documentation, and was responsible for the repository being pushed with a green CI pipeline at the end of week one.
- **Automated test-image generation (Week 2)** — built the configurable synthetic-image generation script and wired it to automatically call the counting API with generated images and known counts.
- **OpenMetrics instrumentation (Week 2)** — modified the backend to measure application and model performance and expose it via the OpenMetrics/Prometheus endpoint.
- **Few-shot learning integration (Week 2)** — prototyped few-shot learning in the Jupyter notebook and transferred it into the backend, including the frontend/backend changes needed for users to supply or generate images of a new class.
- **Safety mechanism integration (Week 3)** — integrated the trained safety model into the backend and implemented additional safety mechanisms beyond the core model.
- **GPU CI setup (Week 3)** — set up the orphaned branch and GitLab CI configuration for training the safety model on the A100 runner.
- **Security/robustness review (Week 3)** — reviewed the application's trustworthiness and security ahead of final testing, and helped resolve issues raised during the TAs' final robustness testing.

Across the repository's 115 commits, the majority (roughly 80%) are authored by Ali Akbar, consistent with the backend/CI/testing/observability/safety-integration ownership described above; this is supporting evidence, not the basis for the claims above, which come from the team's own signed daily reports.

## Project Structure

```text
AI-Object-Detection-From-Image/
├── backend/
│   ├── app/
│   │   ├── __init__.py           # Flask app factory, flask-restx setup
│   │   └── routes.py             # Counting, FewShot, Auth, Correction, Prometheus metrics
│   ├── models/
│   │   ├── model.py              # SAM segmentation + 3-path classification + safety gate call
│   │   ├── fewshot.py            # few-shot profile manager
│   │   ├── resnet_fewshot.py     # ResNet-50 fine-tuning + inference for trained profiles
│   │   └── db.py                 # MongoDB helpers (results, users)
│   ├── safety/
│   │   ├── safety_guard.py       # 3-tier safety gate (text, quick filter, scene classifier)
│   │   └── labels_indirect.json  # direct/indirect military-term lists
│   ├── auto_test_gen.py          # synthetic image generation + automated evaluation loop
│   └── tests/                    # test_api.py, test_model.py, test_auth.py, test_db.py, test_metrics.py
├── front-end/
│   └── src/
│       ├── pages/                # Login, Register, Home, ResultList, UploadSamples
│       ├── components/           # ImageUpload, DetectionResult (incl. BlockedBanner)
│       └── api/imageApi.js       # Axios wrappers for every backend namespace
├── config/prometheus.yaml        # Prometheus scrape config
├── metrics_export/                # exported Grafana panel definitions, one per required metric
├── artifacts/                     # committed safety-model CI outputs (config + real eval metrics)
├── docs/
│   ├── architecture.svg
│   ├── ml-lifecycle.svg
│   └── model-card.md
├── model_choice_review.md         # model-selection research (Week 3)
├── docker-compose.yaml            # Prometheus + Grafana
└── .gitlab-ci.yml                 # application test/coverage pipeline
```

The `safety-feature` branch additionally holds the GPU training pipeline (`.gitlab-ci.yml`, `backend/scripts/train_safety_model.py`, `backend/scripts/test_safety_model.py`) described in [GPU Model Training Pipeline](#gpu-model-training-pipeline).

## Getting Started

### Prerequisites

- Python 3.10, Node.js, MongoDB (a connection string — see Environment below)
- Docker, if running the Prometheus/Grafana monitoring stack

### Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
# requirements.txt does not include torch/torchvision — install the CPU build separately:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

cd backend
flask --app app run
```

Open `http://localhost:5000/docs` for the Swagger UI.

### Frontend

```bash
cd front-end
npm install
npm start
```

Open `http://localhost:3000`.

### Environment

```bash
export MONGO_URI="<your-mongodb-uri>"     # required — a default fallback exists in source for local dev only
export DB_NAME="object_counter"
export COLLECTION_NAME="results"
export SAFETY_MODEL_DIR="artifacts/safety_model"   # must contain real fine-tuned weights to be effective; see Model Card
export SAFETY_ENFORCE=1
export PIPELINE_VERSION="v1-sam-resnet-bert"
export AI_IMAGE_API_KEY="<key from the course endpoint>"   # for image generation / auto-eval
```

### Monitoring

```bash
docker compose up
```

Starts Prometheus (`:9090`) and Grafana (`:3000`), pre-configured to scrape the backend's `/metrics`.

### Tests

```bash
python -m unittest discover backend/tests -v
python -m coverage run -m unittest discover backend/tests && python -m coverage report -m
```

## API Overview

Swagger UI is served at `/docs`. Real, verified endpoints, by namespace:

**Counting**
- `POST /Counting/count` — single image, `item_type`, optional `mode=advanced` and SAM/few-shot params.
- `POST /Counting/batch_count` — multiple images in one request.

**FewShot**
- `POST /FewShot/create`, `/add_exemplars`, `/train_resnet`, `/delete`
- `GET /FewShot/list`, `/labels`, `/exemplars?profile=<name>`
- `POST /FewShot/auto_generate_exemplars` — synthetic exemplar generation, optionally followed by training.

**Auth**
- `POST /Auth/register`, `/login`, `/forgot-password`
- `GET /Auth/previous-results?user_id=...`

**Correction**
- `POST /Correction/correct`

**Metrics**
- `GET /metrics` — OpenMetrics/Prometheus exposition.

The previous version of this document referenced `GET /Counting/auto_generate` and an "auto-generate" endpoint under `/Counting`; no such route exists — synthetic exemplar generation lives under `/FewShot/auto_generate_exemplars`.

## Limitations

- **The safety scene classifier's weights are not committed to this repository** — only its config files are. Deployments must supply the trained checkpoint (produced by the GPU CI pipeline) at the path set by `SAFETY_MODEL_DIR`, or this tier fails open by design. See the [Model Card](#model-card).
- **Authentication is a course-scope implementation, not production-grade.** Passwords are stored in plaintext (by explicit requirement of the course exercise, per a source comment), there is no session/token-based authorization on subsequent requests, and the "forgot password" endpoint returns the plaintext password directly rather than issuing a reset link. Do not reuse credentials from this application elsewhere.
- **The automated synthetic-evaluation loop and the Prometheus accuracy metrics are separate mechanisms.** Generated-image evaluation compares predictions to ground truth in code/test output; it does not automatically feed the `*_accuracy`/`*_precision`/`*_recall` gauges, which update from human corrections instead.
- **The real model pipeline is not exercised by the GitLab CI test job.** The heaviest backend tests (including the entire SAM/ResNet/DistilBERT pipeline test class) are skipped under the `CI` environment variable, which GitLab always sets; they run and pass locally but are not part of the automated gate.
- **Reported test coverage excludes the model pipeline and database layer** (`.coveragerc` omits `models/model.py` and `models/db.py`).
- **The frontend has no automated test suite.**
- **`model_choice_review.md` is a genuine evaluation plan and versioning scheme**, not evidence that every listed alternative model has itself been deployed and measured in this repository's committed metrics.

## Project Context

Developed as the three-week block-course project for the AI Engineering Lab (Prof. Dr. Steffen Herbold, University of Passau, Summer 2025). Requirements were issued incrementally — a core counting application in week one, observability and few-shot learning in week two, and a safety mechanism with GPU-trained model and pipeline-versioned monitoring in week three, including a final session where course TAs tested the running application and attempted to circumvent its safety mechanisms directly. The system described above is the result of that full three-week scope, integrated into one application rather than three separate submissions.
