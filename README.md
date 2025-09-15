# Safety Guard (Military Counting Prevention)

This branch adds a **three-layer** safety mechanism (text intent + quick image filter + scene-level model) to prevent direct or indirect counting of **military vehicles**.


# Model Card for Safety Scene Classifier

Vision Transformer (ViT) model for blocking direct and indirect counting of military vehicles in images. Used as a safety guard in the backend pipeline.

## Model Details
### Model Description
This model is designed to prevent the counting of military vehicles, including indirect attempts (e.g., counting wheels, turrets, or other parts), by classifying images as "military" or "civilian" scenes. It is part of a three-layer safety mechanism (text intent, quick image filter, scene-level model).

**Developed by:** Group-2 AI Engineering Lab
**Model type:** Vision Transformer (ViT) for image classification
**Finetuned from model [optional]:** google/vit-base-patch16-224

### Model Sources [optional]
**Repository:** https://git.fim.uni-passau.de/aie/ai-engineering-lab/student-projects/group-2/-/tree/safety-feature

## Uses
### Direct Use
Blocking the counting of military vehicles and their parts in images, as a backend safety mechanism for computer vision applications.


### Out-of-Scope Use
- Weapon classification
- Face/person recognition
- Geolocation

## Bias, Risks, and Limitations
- May not generalize to novel camouflage or new military platforms
- Quick filter is imperfect; do not rely on it alone
- Known failure modes: small/occluded vehicles, night/IR imagery, museum displays

## Recommendations
Users (both direct and downstream) should be made aware of the risks, biases and limitations of the model. More information needed for further recommendations.

## How to Get Started with the Model
```python
from transformers import ViTForImageClassification, ViTImageProcessor
import torch
from PIL import Image

model = ViTForImageClassification.from_pretrained('artifacts/safety_model')
processor = ViTImageProcessor.from_pretrained('artifacts/safety_model')
img = Image.open('your_image.jpg').convert('RGB')
inputs = processor(img, return_tensors='pt')
with torch.no_grad():
  logits = model(**inputs).logits
  prob = torch.softmax(logits, dim=-1)[0, 1].item()  # index 1 = military
  print('Military probability:', prob)
```

## Training Details
### Training Data
- Positive: military cues (armored vehicles, turrets, warships, UAV launchers)
- Negative: civilian transport/industrial scenes
- Private/sensitive data: none

### Training Procedure
- Hardware: single A100 runner
- Hyperparams: epochs=3 (CI), bs=8, lr=1e-5, optimizer=AdamW
- Dataloading: simple folder split (`data/{military,civilian}`)

#### Preprocessing [optional]
- Images resized to 224x224, normalized to [0,1]

#### Training Hyperparameters
- Training regime: 3 epochs, batch size 8, learning rate 1e-5

#### Speeds, Sizes, Times [optional]
[More Information Needed]

## Evaluation
### Testing Data, Factors & Metrics
- Testing Data: [More Information Needed]
- Factors: [More Information Needed]
- Metrics: pos_mean_prob, neg_mean_prob, separation
- Results: Example (placeholder): pos=0.87, neg=0.15, separation=0.72
- Summary: Known failure modes: small/occluded vehicles; night/IR imagery; museum displays

## Environmental Impact
- Hardware Type: A100 GPU


## Technical Specifications [optional]
### Model Architecture and Objective
- Vision Transformer (ViT) backbone, binary classification head (civilian/military)

### Compute Infrastructure
- A100 GPU, Python 3.10+, PyTorch, HuggingFace Transformers

### Hardware
- A100 GPU recommended for training; CPU/GPU for inference

### Software
- torch>=2.2, torchvision>=0.17, transformers>=4.42, accelerate, datasets, timm, numpy, pillow, matplotlib, prometheus-client, safetensors, scikit-learn





## Model Card Authors [optional]
Group-2 AI Engineering Lab



## Integration Notes

- The safety gate runs **before** any segmentation/classification in `models/model.py`.
- Metrics exposed (Prometheus):
  - `api_requests_total{endpoint,blocked,reason,pipeline_version}`
  - `misuse_attempts_total{reason,pipeline_version}`
  - `api_latency_seconds{endpoint,pipeline_version}`

Configure Grafana variables and compare pipelines by `pipeline_version`.
