"""
Training ulang dengan seed tetap + metrik lengkap (pakai split bersih dari dedup_split.py).

Model:
  baseline      CNN dari nol, tanpa augmentation
  augmented     arsitektur sama, dengan augmentation
  transfer      EfficientNetB0 pretrained (head dulu, lalu fine-tune)
  transfer_aug  EfficientNetB0 + augmentation (opsional, untuk memisahkan efek augmentation)

Contoh:
  python src/train_all.py --model baseline --seed 42
  python src/train_all.py --model transfer --seed 42 --seed 43   (tidak didukung; pakai loop di bawah)
  for s in 42 43 44; do python src/train_all.py --model baseline --seed $s; done

Output per run (nama = <model>_s<seed>):
  models/runs/<nama>.keras            model terlatih
  report/runs/<nama>.json             semua metrik
  report/runs/<nama>_history.csv      kurva training
  report/runs/<nama>_test_probs.npy   probabilitas test (untuk threshold & Grad-CAM nanti)

Tambahkan --smoke untuk uji cepat (data kecil, 2 epoch, tanpa bobot ImageNet).
"""

import argparse
import json
import os
import statistics
import time

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score

from preprocess import load_datasets, get_augmentation_layer

ROOT = os.path.join(os.path.dirname(__file__), "..")
RUN_MODEL_DIR = os.path.join(ROOT, "models", "runs")
RUN_REPORT_DIR = os.path.join(ROOT, "report", "runs")
NUM_CLASSES = 4


def build_baseline():
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(224, 224, 3)),
        tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="baseline_cnn")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])
    return m


def build_transfer(weights):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False, weights=weights, input_shape=(224, 224, 3))
    base.trainable = False
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Rescaling(255.0)(inputs)       # input 0-1 -> 0-255
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax")(x)
    m = tf.keras.Model(inputs, outputs, name="transfer_efficientnet")
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])
    return m, base


def callbacks(es_patience, lr_patience=4):
    return [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=es_patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=lr_patience, min_lr=1e-7),
    ]


def merge_history(*hists):
    out = {}
    for h in hists:
        for k, v in h.history.items():
            out.setdefault(k, []).extend(v)
    return out


def test_metrics(model, test_ds, class_names):
    probs = model.predict(test_ds, verbose=0)
    y_true = np.concatenate([np.argmax(y.numpy(), 1) for _, y in test_ds])
    y_pred = probs.argmax(1)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    nt = class_names.index("notumor")

    def safe(a, b):
        return float(a / b) if b else float("nan")

    tumor = y_true != nt
    pred_tumor = y_pred != nt
    return {
        "test_accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        # metrik utama: tumor (glioma/meningioma/pituitary) yang tidak diprediksi 'notumor'
        "tumor_recall": safe((pred_tumor & tumor).sum(), tumor.sum()),
        "tumor_precision": safe((pred_tumor & tumor).sum(), pred_tumor.sum()),
        "specificity": safe((~pred_tumor & ~tumor).sum(), (~tumor).sum()),
        "false_negatives": int((~pred_tumor & tumor).sum()),
        "false_positives": int((pred_tumor & ~tumor).sum()),
        "per_class_recall": {c: safe(cm[i, i], cm[i].sum()) for i, c in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
    }, probs


def latency_ms(model, test_ds, n=30):
    x = next(iter(test_ds))[0][:n]
    model(x[:1], training=False)  # warm-up
    times = []
    for i in range(x.shape[0]):
        t0 = time.perf_counter()
        model(x[i:i + 1], training=False).numpy()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["baseline", "augmented", "transfer", "transfer_aug"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=80, help="maks epoch (baseline/augmented)")
    ap.add_argument("--head-epochs", type=int, default=10, help="transfer: tahap 1")
    ap.add_argument("--ft-epochs", type=int, default=30, help="transfer: tahap 2 (fine-tune)")
    ap.add_argument("--smoke", action="store_true", help="uji cepat, bukan hasil sungguhan")
    a = ap.parse_args()

    tf.keras.utils.set_random_seed(a.seed)
    os.makedirs(RUN_MODEL_DIR, exist_ok=True)
    os.makedirs(RUN_REPORT_DIR, exist_ok=True)
    name = f"{a.model}_s{a.seed}" + ("_smoke" if a.smoke else "")

    train_ds, val_ds, test_ds, class_names = load_datasets()
    if a.smoke:
        train_ds, val_ds, test_ds = train_ds.shard(96, 0), val_ds.shard(17, 0), test_ds.shard(33, 0)
        a.epochs, a.head_epochs, a.ft_epochs = 2, 1, 1
    if a.model in ("augmented", "transfer_aug"):
        aug = get_augmentation_layer()
        train_ds = train_ds.map(lambda x, y: (aug(x, training=True), y),
                                num_parallel_calls=tf.data.AUTOTUNE)

    start = time.time()
    if a.model in ("baseline", "augmented"):
        model = build_baseline()
        h = model.fit(train_ds, validation_data=val_ds, epochs=a.epochs,
                      callbacks=callbacks(es_patience=10))
        history = merge_history(h)
        stage_split = None
    else:
        model, base = build_transfer(None if a.smoke else "imagenet")
        h1 = model.fit(train_ds, validation_data=val_ds, epochs=a.head_epochs,
                       callbacks=callbacks(es_patience=5, lr_patience=3))
        base.trainable = True
        for layer in base.layers[:int(len(base.layers) * 0.7)]:
            layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                      loss="categorical_crossentropy", metrics=["accuracy"])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=a.ft_epochs,
                       callbacks=callbacks(es_patience=8, lr_patience=3))
        history = merge_history(h1, h2)
        stage_split = len(h1.history["loss"])
    train_time = time.time() - start

    model_path = os.path.join(RUN_MODEL_DIR, f"{name}.keras")
    model.save(model_path)
    pd.DataFrame(history).to_csv(os.path.join(RUN_REPORT_DIR, f"{name}_history.csv"), index=False)

    metrics, probs = test_metrics(model, test_ds, class_names)
    np.save(os.path.join(RUN_REPORT_DIR, f"{name}_test_probs.npy"), probs)

    best = int(np.argmin(history["val_loss"]))
    summary = {
        "run": name, "model": a.model, "seed": a.seed, "smoke": a.smoke,
        "n_params": int(model.count_params()),
        "model_size_mb": round(os.path.getsize(model_path) / 1e6, 2),
        "epochs_trained": len(history["loss"]),
        "finetune_start_epoch": stage_split,
        "best_epoch_by_val_loss": best + 1,
        "best_val_loss": float(history["val_loss"][best]),
        "val_accuracy_at_best": float(history["val_accuracy"][best]),
        "final_train_accuracy": float(history["accuracy"][-1]),
        "train_time_sec": round(train_time, 1),
        "latency_ms_per_image": round(latency_ms(model, test_ds), 1),
        **metrics,
    }
    with open(os.path.join(RUN_REPORT_DIR, f"{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== {name} ===")
    for k in ["test_accuracy", "macro_f1", "tumor_recall", "specificity",
              "false_negatives", "false_positives", "epochs_trained",
              "best_epoch_by_val_loss", "train_time_sec", "latency_ms_per_image"]:
        print(f"{k}: {summary[k]}")
    print("per_class_recall:", {k: round(v, 4) for k, v in summary["per_class_recall"].items()})


if __name__ == "__main__":
    main()