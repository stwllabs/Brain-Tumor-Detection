"""
Ensemble seed + threshold tuning dari probabilitas yang disimpan train_v2.py.

Tidak butuh TensorFlow/GPU, cukup numpy + scikit-learn. Cepat dijalankan di laptop.

Alur:
  1. Rata-rata probabilitas beberapa run (ensemble seed).
  2. Skor tumor = 1 - P(notumor).
  3. Threshold dipilih di VALIDATION (default --rule fp_budget): threshold TERENDAH yang
     masih menghasilkan false positive di validation <= --fp-budget (default 5% dari
     kasus notumor di validation). Threshold rendah = lebih banyak scan ditandai tumor =
     false negative turun. Aturan lama (--rule recall) memilih threshold TERTINGGI yang
     masih memenuhi --target-recall; itu meminimalkan false positive, bukan false negative,
     dan di test justru memperburuk hasil (threshold 0,91-0,92 -> FN 54-59 vs 21 pada argmax).
  4. Threshold itu diterapkan ke TEST (test tidak dipakai untuk memilih apa pun).
     Kalau skor tumor >= threshold -> kelas = argmax di antara 3 kelas tumor, selain itu notumor.

Catatan jujur: val diambil dari Training dan dapat berisi near-duplicate dari train,
jadi val cenderung lebih optimis daripada test. Threshold dari val bisa kurang agresif
dibanding yang dibutuhkan di test; bandingkan "recall val" dan "recall test" di output.

Threshold terpilih juga ditulis ke report/threshold.json (dibaca app sebagai nilai awal slider).
Untuk app yang memakai SATU model tanpa TTA, jalankan dengan --runs model itu saja tanpa --tta.

Contoh:
  python src/analyze.py --runs transfer_v2_s42 transfer_v2_s43 transfer_v2_s44 --tta
  python src/analyze.py --runs transfer_v2_s42 --fp-budget 0.05
  python src/analyze.py --runs transfer_v2_s42 --rule recall --target-recall 0.99   # aturan lama
"""

import argparse
import csv
import json
import os

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RUNS = os.path.join(ROOT, "report", "runs")
MANIFEST = os.path.join(ROOT, "report", "split_manifest.csv")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
NT = CLASSES.index("notumor")


def labels_for(split, manifest=MANIFEST):
    with open(manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return np.array([CLASSES.index(r["label"]) for r in rows])


def load_probs(runs, split, tta, runs_dir=RUNS):
    suffix = "_tta" if tta else ""
    arrs = [np.load(os.path.join(runs_dir, f"{r}_{split}_probs{suffix}.npy")) for r in runs]
    return np.mean(arrs, axis=0)


def predict(probs, thr=None):
    """thr=None -> argmax biasa. Selain itu: tumor jika 1-P(notumor) >= thr."""
    if thr is None:
        return probs.argmax(1)
    tumor_scores = probs.copy()
    tumor_scores[:, NT] = -1.0
    pred = tumor_scores.argmax(1)
    return np.where(1.0 - probs[:, NT] >= thr, pred, NT)


def report(y, pred):
    tumor, pt = y != NT, pred != NT
    cm = confusion_matrix(y, pred, labels=range(4))
    return {
        "accuracy": (y == pred).mean(),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "tumor_recall": (pt & tumor).sum() / tumor.sum(),
        "specificity": (~pt & ~tumor).sum() / (~tumor).sum(),
        "FN": int((~pt & tumor).sum()),
        "FP": int((pt & ~tumor).sum()),
        "per_class": {c: cm[i, i] / cm[i].sum() for i, c in enumerate(CLASSES)},
        "cm": cm,
    }


def line(tag, r):
    pc = " ".join(f"{c[:4]}={v:.3f}" for c, v in r["per_class"].items())
    return (f"{tag:<26} acc={r['accuracy']:.4f} f1={r['macro_f1']:.4f} "
            f"tumorRecall={r['tumor_recall']:.4f} spec={r['specificity']:.4f} "
            f"FN={r['FN']:<4} FP={r['FP']:<4} | {pc}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="nama run, mis. transfer_v2_s42")
    ap.add_argument("--tta", action="store_true", help="pakai probabilitas TTA (flip)")
    ap.add_argument("--rule", choices=["fp_budget", "recall"], default="fp_budget",
                    help="fp_budget: threshold terendah dengan FP validation <= anggaran (default); "
                         "recall: threshold tertinggi dengan tumor recall validation >= target (aturan lama)")
    ap.add_argument("--fp-budget", type=float, default=0.05,
                    help="anggaran false positive di validation, sebagai fraksi dari kasus notumor (default 0.05)")
    ap.add_argument("--target-recall", type=float, default=0.99,
                    help="hanya untuk --rule recall: tumor recall minimum di validation")
    ap.add_argument("--threshold-json", default=os.path.join(ROOT, "report", "threshold.json"),
                    help="file keluaran threshold terpilih (dibaca app); isi 'none' untuk tidak menulis")
    ap.add_argument("--out", default=None, help="CSV sweep (default report/threshold_sweep.csv)")
    ap.add_argument("--runs-dir", default=RUNS)
    ap.add_argument("--manifest", default=MANIFEST)
    a = ap.parse_args()

    yv, yt = labels_for("val", a.manifest), labels_for("test", a.manifest)
    pv, pt = load_probs(a.runs, "val", a.tta, a.runs_dir), load_probs(a.runs, "test", a.tta, a.runs_dir)
    assert len(pv) == len(yv) and len(pt) == len(yt), "jumlah probs tidak cocok dengan manifest"

    print(f"Runs: {a.runs}  (ensemble {len(a.runs)} model, TTA={a.tta})\n")
    print(line("VAL  argmax", report(yv, predict(pv))))
    print(line("TEST argmax", report(yt, predict(pt))))

    # Sweep threshold; pemilihan HANYA memakai validation.
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    n_neg_val = int((yv == NT).sum())
    fp_limit = int(np.floor(a.fp_budget * n_neg_val))
    rows, chosen = [], None
    for t in grid:
        rv, rt = report(yv, predict(pv, t)), report(yt, predict(pt, t))
        rows.append([t, rv["tumor_recall"], rv["FP"], rt["tumor_recall"], rt["FN"], rt["FP"], rt["accuracy"]])
        if a.rule == "fp_budget":
            if chosen is None and rv["FP"] <= fp_limit:
                chosen = t  # grid naik -> yang pertama memenuhi = threshold terendah
        elif rv["tumor_recall"] >= a.target_recall:
            chosen = t  # aturan lama: yang terakhir memenuhi = threshold tertinggi
    out = a.out or os.path.join(ROOT, "report", "threshold_sweep.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "val_tumor_recall", "val_FP", "test_tumor_recall", "test_FN", "test_FP", "test_accuracy"])
        w.writerows(rows)

    print()
    if chosen is None:
        print(f"Tidak ada threshold yang memenuhi aturan '{a.rule}' di validation. "
              f"Longgarkan --fp-budget / --target-recall. Sweep tersimpan di {out}")
        return
    if a.rule == "fp_budget":
        print(f"Threshold terpilih di VAL (FP val <= {fp_limit} dari {n_neg_val} notumor, "
              f"anggaran {a.fp_budget:.0%}): P(tumor) >= {chosen}")
    else:
        print(f"Threshold terpilih di VAL (target tumor recall >= {a.target_recall}): P(tumor) >= {chosen}")
    print(line(f"VAL  thr={chosen}", report(yv, predict(pv, chosen))))
    rt = report(yt, predict(pt, chosen))
    print(line(f"TEST thr={chosen}", rt))
    print("\nConfusion matrix TEST (baris=benar, kolom=prediksi; urutan", CLASSES, ")")
    print(rt["cm"])
    print(f"\nSweep lengkap: {out}")
    if a.threshold_json.lower() != "none":
        rvc = report(yv, predict(pv, chosen))
        with open(a.threshold_json, "w") as f:
            json.dump({"threshold": float(chosen), "rule": a.rule,
                       "fp_budget": a.fp_budget if a.rule == "fp_budget" else None,
                       "target_recall": a.target_recall if a.rule == "recall" else None,
                       "runs": a.runs, "tta": bool(a.tta),
                       "val_tumor_recall": float(rvc["tumor_recall"]), "val_FP": rvc["FP"]}, f, indent=2)
        print(f"Threshold ditulis ke {a.threshold_json}")


if __name__ == "__main__":
    main()
