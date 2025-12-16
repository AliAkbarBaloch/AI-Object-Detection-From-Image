# Model Choices Review — Counting Pipeline & Safety

**Owner:** Group-2 AI Engineering Lab  
**Goal:** Identify replacements that improve performance/accuracy/latency and define an evaluation plan with **pipeline versioning**.

---

## Current pipeline (baseline)

| Stage | Model / Lib | Purpose |
|---|---|---|
| Segmentation | SAM `vit_b` | Produce masks (panoptic-like) to crop segments. |
| Crop classifier | ResNet-50 (ImageNet) | Per-crop logits → top-1 class. |
| Label mapping | DistilBERT MNLI zero-shot | Map ResNet class strings to canonical labels. |
| Few-shot branch | ResNet-50 head + prototypes | Optional profile-based counting. |
| Safety (quick) | ViT-B/16 ImageNet pipeline | Best-effort obvious-mil cues. |
| Safety (scene) | ViT-B/16 binary head | Authoritative military/civilian gate. |

---

## Replacement candidates & rationale

### 1) Segmentation / proposals
- **FastSAM / MobileSAM**  
  *Why:* Lighter than SAM; much faster on CPU/MPS; adequate for coarse segments.  
  *Trade-off:* Slightly lower mask quality; may under-segment small objects.  
  *Measure:* segments/sec, avg mask IoU vs. baseline (approx.), end-to-end latency.

- **Mask2Former (COCO panoptic)**  
  *Why:* Strong learned panoptic; fewer but higher-quality segments.  
  *Trade-off:* Heavier; requires class set; not open-vocabulary by default.  
  *Measure:* counting precision/recall, latency, GPU mem.

- **YOLOv8/YOLOv9-seg**  
  *Why:* One-shot detect+segment; very fast, good for common classes.  
  *Trade-off:* Closed label set; may miss unusual shapes.  
  *Measure:* counting F1 on in-scope categories, latency.

**Recommendation:** Start with **FastSAM** as a drop-in for proposal generation to cut latency; keep SAM-B as a “high-quality” mode.

---

### 2) Crop classification (per-crop backbone)
- **ConvNeXt-Base** or **Swin-Base** (ImageNet)  
  *Why:* Typically stronger top-1 than ResNet-50 at similar scale.  
  *Trade-off:* Slightly heavier than ResNet-50; Swin may be slower on CPU.  
  *Measure:* top-1 on held-out crops; end-to-end counting accuracy; latency.

- **CLIP ViT-B/16 embeddings**  
  *Why:* Zero-shot friendly; can replace BERT mapping with text prompts directly.  
  *Trade-off:* Requires careful prompting; not always better than supervised.  
  *Measure:* open-vocabulary counting precision/recall.

**Recommendation:** A/B **ConvNeXt-B** vs **CLIP ViT-B/16** for crops.

---

### 3) Label mapping (text side)
- **DeBERTa-v3 xsmall MNLI**  
  *Why:* Often stronger NLI than DistilBERT with modest size.  
  *Trade-off:* Slightly heavier; still small.  
  *Measure:* agreement with human-curated mappings; impact on counting FP/FN.

- **Direct CLIP text prompts** (if using CLIP for crops)  
  *Why:* Remove separate NLI step; simpler stack.  
  *Trade-off:* Prompt sensitivity.  
  *Measure:* same as above.

**Recommendation:** Try **DeBERTa-v3-xsmall MNLI** first; if using CLIP for crops, test prompt-only path.

---

### 4) Few-shot branch
- **Proto-CLIP** (class prototypes in CLIP space)  
  *Why:* Cleaner few-shot with CLIP embeddings; good when labels sparse.  
  *Trade-off:* Needs careful thresholding/margins.  
  *Measure:* profile tasks F1, margin stability.

**Recommendation:** If you adopt CLIP on crops, switch few-shot to CLIP embeddings.

---

### 5) Safety stack
- **Scene model:** keep ViT-B/16 initially; consider **ConvNeXt-B** fine-tune if data grows.  
- **Quick filter:** optionally switch to a **small EfficientNet-B0** or **MobileNetV3** to speed up.

---

## Evaluation plan (versioned pipelines)

1. **Introduce a pipeline variable:**  
   `PIPELINE_VERSION` env → Prometheus labels → Grafana variable `$pipeline_version`.

2. **For each candidate**, create a code path gated by `PIPELINE_VERSION`, e.g.:
   - `v1-sam-resnet-bert` (baseline)
   - `v2-fastsam-convnext-deberta`
   - `v3-sam-clip-cliptext`
   - `v4-fastsam-clip-proto`

3. **Metrics to compare** *(per pipeline)*:
   - **Counting:** precision / recall / F1 on a validation set.
   - **Latency:** end-to-end p50/p90 (`api_latency_seconds`).
   - **Resource:** GPU mem peak, CPU util (optional exporter).
   - **Safety:** blocks by reason (`misuse_attempts_total{reason}`).

4. **Grafana panels** (filterable by `$pipeline_version`):
   - Latency over time.
   - Safety blocks by reason over time.
   - Counting F1 (push as a Gauge or scrape from test pipeline).

5. **Rollout**:
   - Keep baseline available.
   - Canary a new version by request header or env in staging.
   - Promote only if F1↑ or latency↓ without safety regressions.

---

## Change log template

Maintain `backend/docs/pipeline_changelog.md`:

