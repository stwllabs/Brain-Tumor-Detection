"""
Resep training v2 untuk transfer learning (EfficientNet) pada split BERSIH yang sama
(report/split_manifest.csv). TIDAK mengubah preprocess.py, dedup_split.py, atau manifest,
jadi hasilnya tetap sebanding dengan run lama di report/runs/.

Kenapa v2 (masalah di resep `transfer` di train_all.py):
  1. Fine-tune hanya 30% layer teratas dengan LR 1e-5 -> terlalu konservatif; backbone
     ImageNet hampir tidak beradaptasi ke domain MRI.
  2. Early stopping memakai val_loss, padahal val diambil dari Training yang mungkin
     berisi slice berdekatan dari pasien yang sama dengan train (near-duplicate) -> val
     terlalu optimis dan memilih epoch yang overfit ke pasien train. Selisih val vs test
     besar (lihat handoff) adalah gejalanya. v2 memakai jadwal LR tetap (cosine) dan
     bobot EPOCH TERAKHIR, bukan "terbaik menurut val".
  3. Augmentation lama memakai fill_mode default 'reflect' (membuat otak "terpantul" di
     tepi saat rotasi/zoom) dan tanpa translasi/brightness. v2 memakai fill hitam
     (latar MRI memang hitam).
  4. Tidak ada label smoothing / weight decay -> logit terlalu percaya diri.
  5. Tidak ada val_probs yang disimpan, jadi threshold tidak bisa dipilih di validation.
     v2 menyimpan val_probs dan test_probs (juga versi TTA) untuk src/analyze.py.

Contoh (GPU, mis. Google Colab):
  python src/train_v2.py --seed 42 --mixed-precision
  python src/train_v2.py --seed 42 --backbone efficientnetv2s --img-size 288 --mixed-precision
  for s in 42 43 44; do python src/train_v2.py --seed $s --mixed-precision; done

Ablasi (ubah SATU hal per run supaya efeknya bisa dipisahkan):
  --no-augment         matikan augmentation
  --label-smoothing 0  matikan label smoothing
  --head-epochs 0      lewati tahap head (langsung fine-tune penuh)
  --unfreeze-fraction 0.3   fine-tune hanya 30% layer teratas (seperti resep lama)
  --ft-lr 1e-5         LR fine-tune lama
  (beri --tag berbeda per ablasi, mis. --tag v2_noaug, supaya aggregate_runs.py memisahkannya)

Output per run (nama = <tag>_s<seed>, default tag = transfer_v2):
  models/runs/<nama>.keras
  report/runs/<nama>.json                  metrik (format sama dengan train_all.py)
  report/runs/<nama>_history.csv
  report/runs/<nama>_test_probs.npy        probabilitas test (1 kali forward)
  report/runs/<nama>_val_probs.npy         probabilitas val  (1 kali forward)
  report/runs/<nama>_test_probs_tta.npy    rata-rata asli + flip horizontal
  report/runs/<nama>_val_probs_tta.npy

--smoke: uji cepat (data kecil, 1+1 epoch, tanpa bobot ImageNet). Bukan hasil sungguhan.
"""

import argparse
import csv
import json
import math
import os
import statistics
import time

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, f1_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
NUM_CLASSES = 4

for _gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(_gpu, True)


# --------------------------------------------------------------------------- data
def read_manifest(path):
    splits = {"train": [], "val": [], "test": []}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            splits[row["split"]].append((row["path"], row["label"]))
    class_names = sorted({label for items in splits.values() for _, label in items})
    return splits, class_names


def make_ds(items, class_names, data_dir, img_size, batch_size, shuffle, seed):
    """Sama dengan src/preprocess.py (resize bilinear, cache uint8, input 0-1), tapi
    ukuran gambar bisa diatur. Urutan val/test = urutan manifest (tidak di-shuffle)."""
    paths = [os.path.join(data_dir, p) for p, _ in items]
    idx = {c: i for i, c in enumerate(class_names)}
    labels = [idx[l] for _, l in items]
    n = len(class_names)

    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, (img_size, img_size))  # bilinear
        img = tf.cast(tf.round(img), tf.uint8)
        img.set_shape((img_size, img_size, 3))
        return img, tf.one_hot(label, n)

    def normalize(x, y):
        return tf.cast(x, tf.float32) / 255.0, y

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(min(8192, len(paths)), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size).map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE), np.array(labels)


# -------------------------------------------------------------------------- model
def build_augmentation():
    """Dipasang di dalam model (hanya aktif saat training). Input sudah skala 0-255.
    fill_mode='constant' + fill_value=0: sudut yang kosong jadi hitam seperti latar MRI."""
    L = tf.keras.layers
    return tf.keras.Sequential([
        L.RandomFlip("horizontal"),
        L.RandomRotation(0.05, fill_mode="constant", fill_value=0.0),            # +-18 derajat
        L.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0),
        L.RandomZoom((-0.15, 0.10), fill_mode="constant", fill_value=0.0),
        L.RandomContrast(0.15),
        L.RandomBrightness(0.15, value_range=(0, 255)),
    ], name="augmentation")


def build_backbone(name, img_size, weights):
    A = tf.keras.applications
    shape = (img_size, img_size, 3)
    if name == "efficientnetb0":
        return A.EfficientNetB0(include_top=False, weights=weights, input_shape=shape)
    if name == "efficientnetv2s":
        return A.EfficientNetV2S(include_top=False, weights=weights, input_shape=shape)
    raise ValueError(name)


def build_model(backbone, img_size, weights, augment, dropout):
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))       # 0-1, sama seperti model lama
    x = tf.keras.layers.Rescaling(255.0)(inputs)                  # -> 0-255 (EfficientNet menormalisasi sendiri)
    if augment:
        x = build_augmentation()(x)
    base = build_backbone(backbone, img_size, weights)
    x = base(x, training=False)                                   # BN selalu mode inference
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(NUM_CLASSES, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, outputs, name=f"transfer_v2_{backbone}"), base


def compile_model(model, lr, weight_decay, label_smoothing):
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"],
    )


def cosine_with_warmup(peak, floor, warmup, total):
    def fn(epoch):
        if warmup and epoch < warmup:
            return peak * (epoch + 1) / warmup
        t = (epoch - warmup) / max(1, total - warmup)
        return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * min(1.0, t)))
    return fn


# ----------------------------------------------------------------------- evaluation
def predict_probs(model, ds, tta):
    p = model.predict(ds, verbose=0)
    if not tta:
        return p
    flipped = ds.map(lambda x, y: (tf.image.flip_left_right(x), y))
    return (p + model.predict(flipped, verbose=0)) / 2.0


def metrics_from_probs(y_true, probs, class_names):
    y_pred = probs.argmax(1)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    nt = class_names.index("notumor")
    tumor, pred_tumor = y_true != nt, y_pred != nt

    def safe(a, b):
        return float(a / b) if b else float("nan")

    return {
        "test_accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "tumor_recall": safe((pred_tumor & tumor).sum(), tumor.sum()),
        "tumor_precision": safe((pred_tumor & tumor).sum(), pred_tumor.sum()),
        "specificity": safe((~pred_tumor & ~tumor).sum(), (~tumor).sum()),
        "false_negatives": int((~pred_tumor & tumor).sum()),
        "false_positives": int((pred_tumor & ~tumor).sum()),
        "per_class_recall": {c: safe(cm[i, i], cm[i].sum()) for i, c in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
    }


def latency_ms(model, ds, n=30):
    x = next(iter(ds))[0][:n]
    model(x[:1], training=False)
    times = []
    for i in range(x.shape[0]):
        t0 = time.perf_counter()
        model(x[i:i + 1], training=False).numpy()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def latency_ms_compiled(model, ds, n=30):
    """Latensi 1 gambar lewat tf.function (graph, bukan eager). Ini yang mewakili inference
    sebenarnya; angka eager (latency_ms) jauh lebih lambat dan tidak sebanding antar model."""
    x = next(iter(ds))[0][:n]
    fn = tf.function(lambda t: model(t, training=False))
    fn(x[:1])
    fn(x[:1])
    times = []
    for i in range(x.shape[0]):
        t0 = time.perf_counter()
        fn(x[i:i + 1]).numpy()
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def environment_info():
    """Dicatat di JSON supaya waktu training/latensi bisa ditafsirkan (hardware ikut menentukan)."""
    import platform
    import sys
    gpus = []
    for g in tf.config.list_physical_devices("GPU"):
        try:
            gpus.append(tf.config.experimental.get_device_details(g).get("device_name", "GPU"))
        except Exception:
            gpus.append("GPU")
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "tensorflow": tf.__version__, "keras": tf.keras.__version__, "gpus": gpus,
            "cpu_count": os.cpu_count(), "dtype_policy": tf.keras.mixed_precision.global_policy().name}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="transfer_v2", help="nama model di tabel agregat")
    ap.add_argument("--backbone", default="efficientnetb0", choices=["efficientnetb0", "efficientnetv2s"])
    ap.add_argument("--img-size", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--head-epochs", type=int, default=5, help="tahap 1: hanya head (backbone beku)")
    ap.add_argument("--ft-epochs", type=int, default=25, help="tahap 2: fine-tune seluruh backbone")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--ft-lr", type=float, default=1e-4, help="LR puncak tahap 2 (cosine)")
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--unfreeze-fraction", type=float, default=1.0,
                    help="fraksi layer backbone paling atas yang ikut di-fine-tune (1.0 = semua; "
                         "0.3 = seperti resep `transfer` lama); untuk ablasi satu-faktor")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--no-tta", action="store_true", help="matikan TTA flip (otomatis mati jika --no-augment)")
    ap.add_argument("--restore-best", action="store_true",
                    help="pakai bobot terbaik menurut val_loss (default: bobot epoch terakhir)")
    ap.add_argument("--mixed-precision", action="store_true", help="GPU: float16, ~2x lebih cepat")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--manifest", default=os.path.join(ROOT, "report", "split_manifest.csv"))
    ap.add_argument("--model-dir", default=os.path.join(ROOT, "models", "runs"))
    ap.add_argument("--report-dir", default=os.path.join(ROOT, "report", "runs"))
    ap.add_argument("--smoke", action="store_true", help="uji cepat, bukan hasil sungguhan")
    ap.add_argument("--no-pretrained", action="store_true", help="tanpa bobot ImageNet (hanya untuk uji kode)")
    ap.add_argument("--train-subsample", type=int, default=1,
                    help="pakai tiap K-th gambar train (hanya untuk uji cepat; val/test tetap penuh)")
    a = ap.parse_args()

    tf.keras.utils.set_random_seed(a.seed)
    if a.mixed_precision:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    # TTA flip hanya valid kalau model dilatih dengan flip; tanpa augmentation justru bisa merusak.
    if a.no_augment and not a.no_tta:
        print("Catatan: --no-augment -> TTA dimatikan (model tidak dilatih invarian terhadap flip).")
        a.no_tta = True
    os.makedirs(a.model_dir, exist_ok=True)
    os.makedirs(a.report_dir, exist_ok=True)
    name = f"{a.tag}_s{a.seed}" + ("_smoke" if a.smoke else "")

    splits, class_names = read_manifest(a.manifest)
    assert class_names == ["glioma", "meningioma", "notumor", "pituitary"], class_names
    if a.smoke:
        splits = {k: v[::max(1, len(v) // 48)] for k, v in splits.items()}
        a.head_epochs, a.ft_epochs, a.warmup_epochs, a.batch_size = 1, 1, 0, 8
    if a.train_subsample > 1:
        splits["train"] = splits["train"][::a.train_subsample]
    print({k: len(v) for k, v in splits.items()}, "kelas:", class_names)

    train_ds, _ = make_ds(splits["train"], class_names, a.data_dir, a.img_size, a.batch_size, True, a.seed)
    val_ds, y_val = make_ds(splits["val"], class_names, a.data_dir, a.img_size, a.batch_size, False, a.seed)
    test_ds, y_test = make_ds(splits["test"], class_names, a.data_dir, a.img_size, a.batch_size, False, a.seed)

    weights = None if (a.smoke or a.no_pretrained) else "imagenet"
    model, base = build_model(a.backbone, a.img_size, weights, not a.no_augment, a.dropout)

    start = time.time()
    hists = []
    # Tahap 1: latih head saja.
    if a.head_epochs > 0:
        base.trainable = False
        compile_model(model, a.head_lr, a.weight_decay, a.label_smoothing)
        hists.append(model.fit(train_ds, validation_data=val_ds, epochs=a.head_epochs))
    # Tahap 2: fine-tune SELURUH backbone, kecuali BatchNorm (tetap beku, stabil di batch kecil).
    base.trainable = True
    n_frozen = int(len(base.layers) * (1.0 - a.unfreeze_fraction))
    for layer in base.layers[:n_frozen]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, a.ft_lr, a.weight_decay, a.label_smoothing)
    cbs = [tf.keras.callbacks.LearningRateScheduler(
        cosine_with_warmup(a.ft_lr, a.ft_lr / 100, a.warmup_epochs, a.ft_epochs))]
    best = {"val_loss": float("inf"), "weights": None, "epoch": None}
    if a.restore_best:
        class Keep(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if logs["val_loss"] < best["val_loss"]:
                    best.update(val_loss=logs["val_loss"], weights=self.model.get_weights(), epoch=epoch)
        cbs.append(Keep())
    hists.append(model.fit(train_ds, validation_data=val_ds, epochs=a.ft_epochs, callbacks=cbs))
    if a.restore_best and best["weights"] is not None:
        model.set_weights(best["weights"])
    train_time = time.time() - start

    # Tahap 2 punya kolom tambahan (learning_rate); gabung per-epoch supaya panjangnya sama.
    records = []
    stage_ids = ([1] if a.head_epochs > 0 else []) + [2]   # 1 = head, 2 = fine-tune
    for stage_id, h in zip(stage_ids, hists):
        for e in range(len(h.history["loss"])):
            records.append({"stage": stage_id, **{k: v[e] for k, v in h.history.items()}})
    hist_df = pd.DataFrame(records)
    hist_df.to_csv(os.path.join(a.report_dir, f"{name}_history.csv"), index=False)
    history = hist_df.to_dict("list")

    model_path = os.path.join(a.model_dir, f"{name}.keras")
    model.save(model_path)

    out = {}
    for split, ds in (("val", val_ds), ("test", test_ds)):
        out[split] = predict_probs(model, ds, tta=False)
        np.save(os.path.join(a.report_dir, f"{name}_{split}_probs.npy"), out[split])
        if not a.no_tta:
            out[split + "_tta"] = predict_probs(model, ds, tta=True)
            np.save(os.path.join(a.report_dir, f"{name}_{split}_probs_tta.npy"), out[split + "_tta"])

    metrics = metrics_from_probs(y_test, out["test"], class_names)
    val_metrics = metrics_from_probs(y_val, out["val"], class_names)
    last = len(history["loss"]) - 1
    summary = {
        "run": name, "model": a.tag, "seed": a.seed, "smoke": a.smoke,
        "recipe": {k: v for k, v in vars(a).items() if k not in ("data_dir", "manifest", "model_dir", "report_dir")},
        "n_params": int(model.count_params()),
        "model_size_mb": round(os.path.getsize(model_path) / 1e6, 2),
        "epochs_trained": len(history["loss"]),
        "finetune_start_epoch": a.head_epochs,
        "weights_used": "best_val_loss" if a.restore_best else "last_epoch",
        "final_val_loss": float(history["val_loss"][last]),
        "val_accuracy_final": float(history["val_accuracy"][last]),
        "final_train_accuracy": float(history["accuracy"][last]),
        "val_accuracy_probs": val_metrics["test_accuracy"],   # val, dari probs yang disimpan
        "train_time_sec": round(train_time, 1),
        "latency_ms_per_image": round(latency_ms(model, test_ds), 1),       # eager, 1 gambar
        "latency_ms_compiled": round(latency_ms_compiled(model, test_ds), 1),  # graph, 1 gambar
        "environment": environment_info(),
        **metrics,
    }
    if not a.no_tta:
        summary["tta"] = metrics_from_probs(y_test, out["test_tta"], class_names)
    with open(os.path.join(a.report_dir, f"{name}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== {name} ===")
    for k in ["test_accuracy", "macro_f1", "tumor_recall", "specificity", "false_negatives",
              "false_positives", "epochs_trained", "val_accuracy_probs", "train_time_sec"]:
        print(f"{k}: {summary[k]}")
    print("per_class_recall:", {k: round(v, 4) for k, v in summary["per_class_recall"].items()})
    if "tta" in summary:
        t = summary["tta"]
        print(f"TTA -> acc {t['test_accuracy']:.4f}  tumor_recall {t['tumor_recall']:.4f}  FN {t['false_negatives']}")


if __name__ == "__main__":
    main()
