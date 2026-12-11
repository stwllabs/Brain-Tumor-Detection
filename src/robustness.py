"""
Uji robustness: ukur performa test saat gambar diganggu secara terkontrol.

Gangguan (diterapkan pada gambar test yang sudah di-resize, skala 0-1, lalu di-clip):
  noise      Gaussian noise, sigma 0.02 / 0.05 / 0.10
  blur       Gaussian blur, sigma 1 / 2 / 3 piksel
  brightness perkalian 0.6 / 0.8 / 1.25 / 1.5
  contrast   (x - mean) * f + mean, f = 0.5 / 0.75 / 1.5
  rotation   rotasi 10 / 20 / 30 derajat, sudut kosong hitam
  jpeg       kompresi JPEG kualitas 50 / 20 / 10

Tiap kondisi dihitung: accuracy, macro F1, tumor recall (argmax), FN, FP, dan juga tumor recall /
FN / FP memakai aturan threshold dari report/threshold.json (jika ada), karena itulah aturan yang
dipakai app. Catatan: gangguan ini sintetis; ia memberi gambaran sensitivitas, bukan jaminan untuk
MRI dari scanner/rumah sakit lain (itu butuh data eksternal).

Output: report/robustness_<run>.csv dan report/figures/robustness_<run>.png

Contoh:
  python src/robustness.py --run transfer_v2_s42
  python src/robustness.py --run transfer_v2_s42 --max-per-class 100   # cepat (CPU)
"""

import argparse
import json
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score

from model_io import CLASSES, ROOT, find_model, labels_to_idx, load_image_u8, load_model, model_input_size, read_split

NT = CLASSES.index("notumor")

CONDITIONS = [
    ("noise", [0.02, 0.05, 0.10]),
    ("blur", [1.0, 2.0, 3.0]),
    ("brightness", [0.6, 0.8, 1.25, 1.5]),
    ("contrast", [0.5, 0.75, 1.5]),
    ("rotation", [10, 20, 30]),
    ("jpeg", [50, 20, 10]),
]


def gaussian_blur(x, sigma):
    r = int(np.ceil(3 * sigma))
    t = np.arange(-r, r + 1, dtype="float32")
    k1 = np.exp(-(t ** 2) / (2 * sigma ** 2))
    k1 /= k1.sum()
    k = tf.constant(np.tile(np.outer(k1, k1)[:, :, None, None], (1, 1, 3, 1)), tf.float32)  # (kh, kw, 3, 1)
    x = tf.pad(x, [[0, 0], [r, r], [r, r], [0, 0]], "SYMMETRIC")
    return tf.nn.depthwise_conv2d(x, k, [1, 1, 1, 1], "VALID")


def perturb(x, kind, level, rng_seed=0):
    """x: float32 (N,H,W,3) dalam 0-1 -> float32 0-1."""
    if kind == "noise":
        tf.random.set_seed(rng_seed)
        x = x + tf.random.normal(tf.shape(x), stddev=level)
    elif kind == "blur":
        x = gaussian_blur(x, level)
    elif kind == "brightness":
        x = x * level
    elif kind == "contrast":
        m = tf.reduce_mean(x, axis=(1, 2, 3), keepdims=True)
        x = (x - m) * level + m
    elif kind == "rotation":
        rot = tf.keras.layers.RandomRotation((level / 360.0, level / 360.0), fill_mode="constant", fill_value=0.0)
        x = rot(x, training=True)
    elif kind == "jpeg":
        x = tf.map_fn(lambda im: tf.image.adjust_jpeg_quality(im, int(level)), x)
    else:
        raise ValueError(kind)
    return tf.clip_by_value(tf.cast(x, tf.float32), 0.0, 1.0)


def evaluate(model, images_u8, y, thr, batch=32, kind=None, level=None):
    probs = []
    for i in range(0, len(images_u8), batch):
        x = tf.cast(images_u8[i:i + batch], tf.float32) / 255.0
        if kind:
            x = perturb(x, kind, level)
        probs.append(model.predict(x, verbose=0))
    p = np.concatenate(probs)
    pred = p.argmax(1)
    tumor = y != NT

    def stats(pred_tumor):
        return {
            "tumor_recall": float((pred_tumor & tumor).sum() / tumor.sum()),
            "FN": int((~pred_tumor & tumor).sum()),
            "FP": int((pred_tumor & ~tumor).sum()),
        }
    out = {"accuracy": float((pred == y).mean()),
           "macro_f1": float(f1_score(y, pred, average="macro", labels=range(4), zero_division=0))}
    out.update(stats(pred != NT))
    if thr is not None:
        out.update({f"{k}_thr": v for k, v in stats(1.0 - p[:, NT] >= thr).items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-per-class", type=int, default=0, help="batasi gambar per kelas (0 = semua)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--manifest", default=os.path.join(ROOT, "report", "split_manifest.csv"))
    ap.add_argument("--threshold-json", default=os.path.join(ROOT, "report", "threshold.json"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "report"))
    a = ap.parse_args()

    tf.keras.utils.set_random_seed(0)
    model = load_model(find_model(a.run, a.model_dir))
    size = model_input_size(model)
    rows = read_split(a.manifest, "test")
    if a.max_per_class:
        kept, seen = [], {c: 0 for c in CLASSES}
        for r in rows:
            if seen[r[1]] < a.max_per_class:
                kept.append(r)
                seen[r[1]] += 1
        rows = kept
    y = labels_to_idx(rows)
    print(f"{len(rows)} gambar test, input {size}")
    images = np.stack([load_image_u8(os.path.join(a.data_dir, p), size) for p, _ in rows])

    thr = None
    if os.path.exists(a.threshold_json):
        thr = float(json.load(open(a.threshold_json))["threshold"])
        print(f"Threshold app (report/threshold.json): P(tumor) >= {thr}")

    results = [{"condition": "clean", "level": 0, **evaluate(model, images, y, thr, a.batch_size)}]
    print(results[0])
    for kind, levels in CONDITIONS:
        for lv in levels:
            r = {"condition": kind, "level": lv, **evaluate(model, images, y, thr, a.batch_size, kind, lv)}
            results.append(r)
            print(f"{kind:<10} {lv:<6} acc={r['accuracy']:.4f} tumorRecall={r['tumor_recall']:.4f} FN={r['FN']} FP={r['FP']}")
    df = pd.DataFrame(results)
    csv_path = os.path.join(a.out_dir, f"robustness_{a.run}.csv")
    df.to_csv(csv_path, index=False)

    clean = df[df.condition == "clean"].iloc[0]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True)
    for ax, (kind, _) in zip(axes.ravel(), CONDITIONS):
        d = df[df.condition == kind]
        x = [str(v) for v in d.level]
        ax.plot(x, d.accuracy, "o-", color="#257de0", lw=2, label="accuracy")
        ax.plot(x, d.tumor_recall, "s-", color="#f47230", lw=2, label="tumor recall (argmax)")
        ax.axhline(clean.accuracy, color="#257de0", lw=0.8, ls=":")
        ax.axhline(clean.tumor_recall, color="#f47230", lw=0.8, ls=":")
        ax.set_title(kind, loc="left", fontsize=10)
        ax.set_ylim(0, 1.02)
        ax.grid(True, color="#e6e6e6")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle(f"Robustness {a.run}: garis titik = gambar bersih", x=0.01, ha="left", fontsize=10, color="#666666")
    fig_path = os.path.join(a.out_dir, "figures", f"robustness_{a.run}.png")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    fig.savefig(fig_path, dpi=150)
    print(f"\nSaved: {csv_path}\nSaved: {fig_path}")


if __name__ == "__main__":
    main()
