"""
Figur laporan dari run yang BENAR-BENAR dijalankan (report/runs/*.json dan *_history.csv).
Tidak butuh TensorFlow; cukup pandas + matplotlib. Tidak ada angka yang dibuat di sini:
semuanya dibaca dari file hasil run.

Output (report/figures/):
  clean_training_curves_<model>.png   loss & accuracy train vs val per epoch
  clean_confusion_matrices.png        confusion matrix test (argmax), run seed pertama tiap model
  clean_per_class_recall.png          recall per kelas (mean antar seed; titik = tiap seed)

Jalankan: python src/plot_results.py
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "report", "runs")
FIG = os.path.join(ROOT, "report", "figures")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"        # slot 1 / slot 2 palet kategorikal
SEQ = ["#eaf2fc", "#b9d6f6", "#7fb2ec", "#257de0", "#154d8c"]   # sekuensial satu hue (biru)

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})


def load_runs():
    """{model: [(seed, summary_dict, history_df), ...]} untuk run non-smoke."""
    out = {}
    for f in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        d = json.load(open(f))
        if d.get("smoke"):
            continue
        h = os.path.join(RUNS, f"{d['run']}_history.csv")
        if not os.path.exists(h):
            continue
        out.setdefault(d["model"], []).append((d["seed"], d, pd.read_csv(h)))
    return out


def curves(model, runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")):
        for i, (seed, d, h) in enumerate(runs):
            alpha, lw = (1.0, 2.0) if i == 0 else (0.45, 1.2)
            x = np.arange(1, len(h) + 1)
            ax.plot(x, h[key], color=BLUE, lw=lw, alpha=alpha, label="train" if i == 0 else None)
            ax.plot(x, h["val_" + key], color=ORANGE, lw=lw, alpha=alpha, label="validation" if i == 0 else None)
        ft = runs[0][1].get("finetune_start_epoch")
        if ft:
            ax.axvline(ft + 0.5, color=MUTED, lw=1, ls=":")
            ax.text(ft + 0.8, ax.get_ylim()[0], "fine-tune penuh dimulai", color=MUTED, fontsize=8, va="bottom")
        ax.set_xlabel("epoch")
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, loc="best")
    seeds = ", ".join(str(s) for s, _, _ in runs)
    note = "  (loss memakai label smoothing 0,1)" if model.startswith("transfer_v2") else ""
    fig.suptitle(f"{model}: kurva training, seed {seeds} (seed pertama tebal){note}", x=0.01, ha="left", fontsize=10, color=MUTED)
    path = os.path.join(FIG, f"clean_training_curves_{model}.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def confusion(models):
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (model, runs) in zip(axes, models):
        seed, d, _ = runs[0]
        cm = np.array(d["confusion_matrix"])
        norm = cm / cm.sum(1, keepdims=True)
        ax.grid(False)
        im = ax.imshow(norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ), vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=10,
                        color="white" if norm[i, j] > 0.55 else INK)
        ax.set_xticks(range(4), CLASSES, rotation=25)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("prediksi")
        ax.set_ylabel("label benar")
        ax.set_title(f"{model} (seed {seed}), akurasi {d['test_accuracy']:.3f}", loc="left", fontsize=10, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle("Confusion matrix test (argmax); angka = jumlah gambar, warna = proporsi per baris", x=0.01, ha="left", fontsize=9, color=MUTED)
    path = os.path.join(FIG, "clean_confusion_matrices.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def per_class_recall(models):
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    n = len(models)
    w = 0.8 / n
    palette = [BLUE, ORANGE, "#00b894", "#f2a600"]
    for k, (model, runs) in enumerate(models):
        vals = np.array([[d["per_class_recall"][c] for c in CLASSES] for _, d, _ in runs])
        x = np.arange(4) + (k - (n - 1) / 2) * w
        ax.bar(x, vals.mean(0), width=w * 0.88, color=palette[k % 4], label=f"{model} (n={len(runs)} seed)")
        if len(runs) > 1:
            for r in vals:
                ax.plot(x, r, "o", color=INK, ms=2.5, alpha=0.7)
        for xi, v in zip(x, vals.mean(0)):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(4), CLASSES)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("recall (test)")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Recall per kelas pada test set (batang = mean, titik = tiap seed)", loc="left", fontsize=10, color=INK)
    path = os.path.join(FIG, "clean_per_class_recall.png")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main():
    os.makedirs(FIG, exist_ok=True)
    runs = load_runs()
    if not runs:
        print("Belum ada run di report/runs/.")
        return
    models = sorted(runs.items())
    for model, r in models:
        print("Saved:", curves(model, sorted(r, key=lambda t: t[0])))
    models = [(m, sorted(r, key=lambda t: t[0])) for m, r in models]
    print("Saved:", confusion(models))
    print("Saved:", per_class_recall(models))


if __name__ == "__main__":
    main()
