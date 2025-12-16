# backend/safety/train_scene_model.py
import os, numpy as np
from datasets import load_dataset
from transformers import ViTForImageClassification, ViTImageProcessor, TrainingArguments, Trainer
import evaluate
import transformers as tfv
from prometheus_client import Gauge ,start_http_server

VAL_ACCURACY  = Gauge("safety_model_val_accuracy",  "Validation accuracy of Safety model")
VAL_PRECISION = Gauge("safety_model_val_precision", "Validation precision of Safety model")
VAL_RECALL    = Gauge("safety_model_val_recall",    "Validation recall of Safety model")

labels   = {"civilian": 0, "military": 1}
id2label = {v: k for k, v in labels.items()}
label2id = labels

DATA_DIR = os.environ.get("SAFETY_DATA_DIR", "data")  # group-2/data by default

# --- Load dataset (supports both data/train/... + data/val/... OR data/<label> only) ---
if os.path.isdir(os.path.join(DATA_DIR, "train")):
    ds = load_dataset("imagefolder", data_dir=DATA_DIR)  # expects train/ and val/ or validation/
    train_ds = ds["train"]
    val_ds = ds.get("val") or ds.get("validation")
else:
    base = load_dataset("imagefolder", data_dir=DATA_DIR, split="train")
    split = base.train_test_split(test_size=0.2, seed=42, stratify_by_column="label")
    train_ds, val_ds = split["train"], split["test"]

# Preprocess
proc = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")

def tf(example):
    imgs = [x.convert("RGB") for x in example["image"]]
    x = proc(imgs, return_tensors="pt")
    x["labels"] = [label2id[l] for l in example["label"]]
    return x

train_ds = train_ds.with_transform(tf)
val_ds   = val_ds.with_transform(tf) if val_ds is not None else None

# Model
model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=2,
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True
)

# Training args — be compatible with older transformers
common_kwargs = dict(
    output_dir="tmp_out",
    per_device_train_batch_size=int(os.environ.get("BATCH", "8")),
    per_device_eval_batch_size=int(os.environ.get("BATCH_EVAL", "8")),
    num_train_epochs=int(os.environ.get("EPOCHS", "3")),
    learning_rate=float(os.environ.get("LR", "5e-5")),
    logging_steps=int(os.environ.get("LOG_STEPS", "20")),
    save_steps=int(os.environ.get("SAVE_STEPS", "500")),
)

# Try to use newer APIs if available
extra = {}
try:
    # available in >= 4.4-ish
    extra.update(dict(
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
    ))
    _ = TrainingArguments(**{**common_kwargs, **extra})
except TypeError:
    # fall back silently for old versions (no auto-eval during train)
    extra = {}

args = TrainingArguments(**{**common_kwargs, **extra})

metric = evaluate.load("accuracy")
metric_prec = evaluate.load("precision")
metric_rec = evaluate.load("recall")
def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return metric.compute(predictions=preds, references=p.label_ids)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=proc,            # ok to keep; ignored by older versions
    compute_metrics=compute_metrics
)



trainer.train()
if val_ds is not None:
    try:
        trainer.evaluate()
        val_metrics = trainer.evaluate()
        if "eval_accuracy" in val_metrics:
            VAL_ACCURACY.set(val_metrics["eval_accuracy"])
            print("Validation accuracy:", val_metrics["eval_accuracy"])
        if "eval_precision" in val_metrics:
            VAL_PRECISION.set(val_metrics["eval_precision"])
            print("Validation precision:", val_metrics["eval_precision"])
        if "eval_recall" in val_metrics:
            VAL_RECALL.set(val_metrics["eval_recall"])
            print("Validation recall:", val_metrics["eval_recall"])
    except Exception:
        pass
start_http_server(5000)
save_dir = os.environ.get("SAFETY_MODEL_DIR", "artifacts/safety_model")
os.makedirs(save_dir, exist_ok=True)
model.save_pretrained(save_dir)
proc.save_pretrained(save_dir)
print("Saved safety scene model to:", os.path.abspath(save_dir))
print("transformers version:", tfv.__version__)
