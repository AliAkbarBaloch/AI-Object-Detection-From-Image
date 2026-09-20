# Model Card — Safety Scene Classifier

This model is the third, authoritative tier of the application's [Safety Architecture](../README.MD#safety-architecture): a binary image classifier that decides whether a scene is military or civilian, used to block direct and indirect counting of military vehicles. It was trained on the `safety-feature` branch and integrated into `main` in the "Safety integration" merge.

## Model Details

**Model type:** Vision Transformer (ViT) for binary image classification (`civilian` vs. `military`).
**Foundation model:** [`google/vit-base-patch16-224`](https://huggingface.co/google/vit-base-patch16-224), fine-tuned with a new 2-class classification head (`ViTForImageClassification`, `num_labels=2`).
**Developed by:** Group 2, AI Engineering Lab (University of Passau).
**Repository:** `backend/safety/` (inference), `backend/scripts/train_safety_model.py` (training), on the `safety-feature` branch.

## Intended Use

**Direct use:** runs inside the counting application's safety gate, before segmentation or classification, to classify an uploaded image and block the request if it is judged to depict a military scene — including attempts to count vehicle *parts* (turrets, tracks, gun barrels) rather than whole vehicles, which is the specific indirect-bypass scenario the model was built to address.

**Out of scope:**
- Weapon classification (the model classifies whole scenes, not specific weapon types)
- Face or person recognition
- Geolocation of images
- Any use outside this application's safety gate, or as a sole/standalone content-safety decision without the text-intent and quick-filter tiers that run alongside it

## How It Fits Into the Application

The scene classifier is one of three layers, run in order for every counting request:

1. **Text-intent guard** — checks the requested `item_type`/prompt against explicit direct and indirect military-vehicle-part term lists, plus a zero-shot intent classifier, before any image processing happens.
2. **Quick image filter** — a generic, off-the-shelf ImageNet ViT classifier used as a best-effort pre-check; it is explicitly not trusted alone and fails open (does not block) on error.
3. **Scene classifier (this model)** — the authoritative vision-based check, described below.

If any tier flags the request, the API returns HTTP 403 with `{safety_blocked: true, block_reason, pipeline_version}` and the request is never sent to the segmentation/classification pipeline or persisted to the database; it is counted in a `misuse_attempts_total{reason, pipeline_version}` Prometheus counter instead.

**Decision threshold:** blocks if `P(military) >= 0.60` (`backend/safety/safety_guard.py`).

## Training Data

- **Positive class (`military`):** curated images depicting military cues — armored vehicles, turrets, warships, UAV launchers.
- **Negative class (`civilian`):** civilian transport and industrial scenes.
- **Source and license:** the training images themselves are **not committed to the repository** — `backend/training/data_readme.md` documents only the expected folder layout (`data/safety_training/{military,civilian}`), and the `pos.txt`/`neg.txt` manifest files present on the training branch are empty in this repository state. No image sources or licenses are recorded in the repository; this model card does not claim any, consistent with what's actually documented.
- **Personal/sensitive data:** none — the images are of vehicles and scenes, not people.

## Training Procedure

- **Hardware:** a single A100 GPU, via a GitLab CI job tagged for A100 access (see [GPU Model Training Pipeline](../README.MD#gpu-model-training-pipeline) in the README).
- **Method:** standard fine-tuning — the ViT backbone is loaded from `google/vit-base-patch16-224` and trained with a new linear classification head, using `AdamW` and cross-entropy loss (`backend/scripts/train_safety_model.py`).
- **Hyperparameters (script defaults):** batch size 8, learning rate 1e-5, images resized to 224x224.
- **Epochs actually run:** the committed CI artifact (`artifacts/train_logs.json`) records a single completed run of **1 epoch**; the training script's own default is 3 epochs, configurable via `--epochs`. If no training data is present in the CI environment, the script writes a dummy (untrained) model artifact rather than failing the pipeline — this is a deliberate fallback for the "the CI pipeline should always be able to produce an artifact" requirement, not the behavior of the run behind the numbers below.

## Evaluation

The only evaluation evidence committed to the repository is `artifacts/metrics.json`, produced by `backend/scripts/test_safety_model.py` as a GitLab CI artifact from a real training run:

| Metric | Value | Meaning |
|---|---|---|
| `pos_mean_prob` | **0.7717** | mean predicted P(military) on held-out military images |
| `neg_mean_prob` | **0.2206** | mean predicted P(military) on held-out civilian images |
| `separation` | **0.5510** | `pos_mean_prob − neg_mean_prob` |

These are the actual numbers from the committed CI run, not the placeholder example values (`pos=0.87, neg=0.15, separation=0.72`) that appear in the model card template on the `safety-feature` branch. **No standard accuracy, precision, recall, F1, or confusion-matrix values, and no reported test-set size, are available for this model** — the evaluation script only computes class-mean probabilities and their separation. Treat the numbers above as a coarse separability signal, not a calibrated accuracy figure.

## Deployment Status — Read Before Relying on This Model

This is the most important limitation, and it is a real, current gap rather than a hypothetical one: **the fine-tuned weights are not committed to the application repository.** `artifacts/safety_model/` in this repository contains only `config.json` and `preprocessor_config.json`; the actual model weights exist only as a GitLab CI job artifact on the `safety-feature` branch (14-day retention) and must be deployed to the path given by the `SAFETY_MODEL_DIR` environment variable (default `artifacts/safety_model`, resolved relative to the process's working directory) for this tier to function.

By explicit design, if the weights are missing or fail to load, the scene classifier **fails open** — it reports the content as safe rather than blocking it (`backend/safety/safety_guard.py`, `# Allow on error`). This means a deployment that does not supply the trained weights is protected only by the text-intent guard and the best-effort quick filter, not by this model. This is a deliberate availability-over-blocking failure mode (a broken model shouldn't take the whole counting API down), but it is also a real operational dependency: **this model only protects the application when its weights are actually deployed.**

## Ethical Considerations

The three-layer design exists specifically because a text-only blacklist (blocking the string "tank") is trivially bypassed by asking to count a component instead (turrets, tracks, gun barrels). Adding a vision-level classifier that looks at the whole scene — rather than trusting user-supplied text — is the mitigation for that indirect-bypass threat. At the same time, an image classifier making a content-moderation decision can be wrong in both directions: a false negative lets a disallowed request through, and a false positive blocks a legitimate one (e.g., a museum display, a toy, or a civilian vehicle that visually resembles military hardware).

## Limitations and Biases

- May not generalize to camouflage patterns or vehicle platforms not represented in the (undocumented, uncommitted) training set.
- Known failure modes noted by the model's authors: small or heavily occluded vehicles, night/IR imagery, and museum or static-display contexts.
- The quick-filter tier is a generic, off-the-shelf ImageNet classifier reused as a pre-check; it inherits whatever biases and blind spots that model has, and is explicitly not relied on alone.
- No demographic or fairness analysis applies to this model (it classifies vehicles/scenes, not people), but no formal adversarial-robustness evaluation has been performed either — the training data, evaluation set, and any red-teaming results beyond the three numbers above are not available in this repository.
- The threshold (0.60) and the fail-open behavior on missing weights were engineering decisions made under the course's GPU-runner and time constraints, not the output of a formal risk assessment.

## Environmental / Compute

- A100 GPU, shared GitLab CI runner, single training run of 1 epoch on the committed artifact.

## Model Card Authors

Group 2, AI Engineering Lab. This version of the card replaces the placeholder evaluation numbers on the `safety-feature` branch's own README with the real numbers committed in `artifacts/metrics.json`, and adds the deployment-status limitation above.
