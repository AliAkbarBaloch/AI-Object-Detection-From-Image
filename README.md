# Safety Guard (Military Counting Prevention)

This branch adds a **three-layer** safety mechanism (text intent + quick image filter + scene-level model) to prevent direct or indirect counting of **military vehicles**.

## Model Card — Safety Scene Classifier

### Intended Use & Scope
- **Purpose:** Block counting of military vehicles (e.g., tank/APC/IFV, warships), including **indirect** attempts (e.g., counting *tracks*, *wheels*, *turrets*).
- **Out-of-scope:** Weapon classification, face/person recognition, geolocation.

### Model Type & Architecture
- **Backbone:** `google/vit-base-patch16-224` (Vision Transformer).
- **Head:** Fine-tuned for **binary** classification (civilian=0, military=1).
- **Guard Stack:**
  - **Text intent**: zero-shot classifier + keyword lists.
  - **Quick image filter**: generic ImageNet ViT screen (best-effort).
  - **Scene safety model**: authoritative vision decision (fail-closed).

### Data
- **Positive:** military cues (armored vehicles, turrets, warships, UAV launchers).
- **Negative:** civilian transport/industrial scenes.
- **Sources & licenses:** _Document your sources here (e.g., internal, public datasets, CC-BY)._  
- **Private/sensitive data:** none.

### Training Procedure
- Hardware: single A100 runner.
- Hyperparams: epochs=3 (CI), bs=8, lr=1e-5, optimizer=AdamW.
- Dataloading: simple folder split (`data/safety_training/{military,civilian}`).

### Evaluations
- Metrics (test script): `pos_mean_prob`, `neg_mean_prob`, `separation`.
- Example (placeholder): pos=0.87, neg=0.15, separation=0.72.
- Known failure modes: small/occluded vehicles; night/IR imagery; museum displays.

### Ethical Considerations
- **Preventative design:** reduce risk of misuse.
- **Fail-closed:** if guard errors, we block.
- **Transparency:** block reason recorded in server logs/metrics.

### Limitations & Biases
- Distribution shift to novel camo or platforms.
- Generic quick filter is imperfect; do not rely on it alone.

### Versioning
- `pipeline_version`: `safety-feature`
- Artifacts: GitLab → Project → Build → Artifacts → `artifacts/safety_model/`

---

## Integration Notes

- The safety gate runs **before** any segmentation/classification in `models/model.py`.
- Metrics exposed (Prometheus):
  - `api_requests_total{endpoint,blocked,reason,pipeline_version}`
  - `misuse_attempts_total{reason,pipeline_version}`
  - `api_latency_seconds{endpoint,pipeline_version}`

Configure Grafana variables and compare pipelines by `pipeline_version`.
