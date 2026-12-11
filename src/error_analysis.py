"""
Error analysis untuk satu run: pola kesalahan + Grad-CAM.

Memakai probabilitas test yang sudah tersimpan (report/runs/<run>_test_probs.npy), jadi
statistik kesalahan tidak butuh model. Model hanya dibutuhkan untuk Grad-CAM; kalau file model
tidak ada, bagian Grad-CAM dilewati (pakai --no-gradcam untuk melewatinya dengan sengaja).

Output (report/error_analysis/<run>/):
  errors.csv               semua kesalahan: path, label benar, prediksi, probabilitas, ukuran asli, kecerahan
  confusion_pairs.csv      pasangan (benar -> prediksi) berurut jumlah
  error_vs_correct.csv     perbandingan sifat gambar (ukuran, kecerahan, confidence) benar vs salah
  gradcam_<benar>_to_<prediksi>.png   contoh kesalahan paling "yakin" + Grad-CAM kelas yang diprediksi
  gradcam_correct_examples.png        pembanding: Grad-CAM pada prediksi yang benar

Grad-CAM menjawab "bagian gambar mana yang mendorong prediksi ini". Ini alat bantu untuk
mengecek apakah model melihat lesi atau hal lain (mis. tepi/latar); ia bukan bukti kausal.

Contoh:
  python src/error_analysis.py --run transfer_v2_s42
"""

import argparse
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from model_io import CLASSES, ROOT, find_model, labels_to_idx, load_image_u8, load_model, model_input_size, read_split

NT = CLASSES.index("notumor")


def make_gradcam(model):
    """Grad-CAM pada aktivasi terakhir backbone EfficientNet; head = GAP -> Dropout -> Dense."""
    import tensorflow as tf
    base = next((l for l in model.layers
                 if isinstance(l, tf.keras.Model) and "efficientnet" in l.name.lower()), None)
    if base is None:
        raise RuntimeError("Backbone EfficientNet tidak ditemukan di model ini.")
    head = model.layers[model.layers.index(base) + 1:]

    def cam(x01, class_idx):
        x = tf.convert_to_tensor(x01[None], tf.float32) * 255.0      # model memakai Rescaling(255)
        with tf.GradientTape() as tape:
            fmap = base(x, training=False)
            tape.watch(fmap)
            h = fmap
            for layer in head:
                h = layer(h, training=False)
            score = h[:, class_idx]
        grads = tape.gradient(score, fmap)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        heat = tf.nn.relu(tf.reduce_sum(weights * fmap, axis=-1))[0].numpy()
        heat = heat / (heat.max() + 1e-8)
        h_img, w_img = x01.shape[0], x01.shape[1]
        return np.array(Image.fromarray((heat * 255).astype("uint8")).resize((w_img, h_img), Image.BILINEAR)) / 255.0
    return cam


def overlay(ax, img_u8, heat, title):
    ax.imshow(img_u8)
    if heat is not None:
        ax.imshow(heat, cmap="magma", alpha=0.45)
    ax.set_title(title, fontsize=7)
    ax.axis("off")


def image_stats(path):
    with Image.open(path) as im:
        w, h = im.size
        mean = float(np.asarray(im.convert("L"), dtype="float32").mean() / 255.0)
    return w, h, mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="mis. transfer_v2_s42")
    ap.add_argument("--n", type=int, default=6, help="contoh per pasangan kesalahan")
    ap.add_argument("--top-pairs", type=int, default=3, help="jumlah pasangan kesalahan teratas yang digambar")
    ap.add_argument("--no-gradcam", action="store_true")
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--manifest", default=os.path.join(ROOT, "report", "split_manifest.csv"))
    ap.add_argument("--runs-dir", default=os.path.join(ROOT, "report", "runs"))
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "error_analysis"))
    a = ap.parse_args()

    out = os.path.join(a.out, a.run)
    os.makedirs(out, exist_ok=True)
    rows = read_split(a.manifest, "test")
    y = labels_to_idx(rows)
    probs = np.load(os.path.join(a.runs_dir, f"{a.run}_test_probs.npy"))
    assert len(probs) == len(rows), "jumlah probs tidak cocok dengan manifest"
    pred = probs.argmax(1)

    recs = []
    for i, (path, label) in enumerate(rows):
        w, h, mean = image_stats(os.path.join(a.data_dir, path))
        recs.append({
            "path": path, "true": label, "pred": CLASSES[pred[i]], "correct": bool(pred[i] == y[i]),
            "p_true": probs[i, y[i]], "p_pred": probs[i, pred[i]], "p_tumor": 1 - probs[i, NT],
            "width": w, "height": h, "mean_intensity": mean, "is_aug_file": "aug" in path.lower(),
        })
    df = pd.DataFrame(recs)
    df[~df.correct].to_csv(os.path.join(out, "errors.csv"), index=False)

    pairs = (df[~df.correct].groupby(["true", "pred"]).size().sort_values(ascending=False)
             .rename("count").reset_index())
    pairs.to_csv(os.path.join(out, "confusion_pairs.csv"), index=False)
    print(f"Run {a.run}: {int((~df.correct).sum())} kesalahan dari {len(df)} gambar test\n")
    print(pairs.to_string(index=False))

    df["square"] = df.width == df.height
    stats = (df.groupby(["true", "correct"])
             .agg(n=("path", "size"), median_conf=("p_pred", "median"), median_width=("width", "median"),
                  median_height=("height", "median"), share_square=("square", "mean"),
                  mean_intensity=("mean_intensity", "mean"), share_aug_file=("is_aug_file", "mean"))
             .round(3).reset_index())
    stats.to_csv(os.path.join(out, "error_vs_correct.csv"), index=False)
    print("\nSifat gambar: benar vs salah per kelas (bandingkan baris correct=True dan False)")
    print(stats.to_string(index=False))

    # Kesalahan paling berbahaya: tumor diprediksi notumor
    fn = df[(df.true != "notumor") & (df.pred == "notumor")]
    print(f"\nFalse negative (tumor -> notumor): {len(fn)}; median P(notumor) = {fn.p_pred.median():.3f}" if len(fn) else
          "\nTidak ada false negative.")

    if a.no_gradcam:
        return
    try:
        model = load_model(find_model(a.run, a.model_dir))
    except FileNotFoundError as e:
        print(f"\nGrad-CAM dilewati: {e}")
        return
    size = model_input_size(model)
    cam = make_gradcam(model)

    for (t, p), _ in list(pairs.set_index(["true", "pred"])["count"].items())[:a.top_pairs]:
        sel = df[(df.true == t) & (df.pred == p)].sort_values("p_pred", ascending=False).head(a.n)
        fig, axes = plt.subplots(2, len(sel), figsize=(2.1 * len(sel), 4.6), squeeze=False)
        for j, (_, r) in enumerate(sel.iterrows()):
            img = load_image_u8(os.path.join(a.data_dir, r.path), size)
            heat = cam(img.astype("float32") / 255.0, CLASSES.index(p))
            overlay(axes[0, j], img, None, os.path.basename(r.path))
            overlay(axes[1, j], img, heat, f"CAM '{p}' p={r.p_pred:.2f}")
        fig.suptitle(f"Benar: {t}  ->  prediksi: {p} (kesalahan paling yakin; atas = gambar, bawah = Grad-CAM)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"gradcam_{t}_to_{p}.png"), dpi=150)
        plt.close(fig)

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(4, a.n, figsize=(2.1 * a.n, 8.6), squeeze=False)
    for ci, c in enumerate(CLASSES):
        ok = df[(df.true == c) & df.correct]
        sel = ok.iloc[rng.choice(len(ok), min(a.n, len(ok)), replace=False)]
        for j in range(a.n):
            axes[ci, j].axis("off")
        for j, (_, r) in enumerate(sel.iterrows()):
            img = load_image_u8(os.path.join(a.data_dir, r.path), size)
            heat = cam(img.astype("float32") / 255.0, CLASSES.index(c))
            overlay(axes[ci, j], img, heat, f"{c} p={r.p_pred:.2f}")
    fig.suptitle("Pembanding: Grad-CAM pada prediksi yang BENAR (sampel acak, seed 0)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gradcam_correct_examples.png"), dpi=150)
    plt.close(fig)
    print(f"\nFigur Grad-CAM tersimpan di {out}")


if __name__ == "__main__":
    main()
