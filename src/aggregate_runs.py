"""
Gabungkan semua report/runs/*.json (non-smoke) jadi tabel mean ± std per model.
Jalankan setelah semua seed selesai: python src/aggregate_runs.py
Output: report/model_comparison_v2.csv dan tabel di terminal.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RUNS = os.path.join(ROOT, "report", "runs")
COLS = ["test_accuracy", "macro_f1", "tumor_recall", "specificity",
        "false_negatives", "latency_ms_per_image", "train_time_sec",
        "epochs_trained", "n_params", "model_size_mb"]


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(RUNS, "*.json"))):
        d = json.load(open(f))
        if d.get("smoke"):
            continue
        d["glioma_recall"] = d["per_class_recall"]["glioma"]
        rows.append(d)
    if not rows:
        print("Belum ada run (non-smoke) di report/runs/.")
        return
    df = pd.DataFrame(rows)
    cols = COLS + ["glioma_recall"]
    out = []
    for model, g in df.groupby("model"):
        row = {"model": model, "n_seeds": len(g)}
        for c in cols:
            m, s = g[c].mean(), g[c].std(ddof=1) if len(g) > 1 else 0.0
            row[c] = f"{m:.4f} ± {s:.4f}" if c in ("test_accuracy", "macro_f1", "tumor_recall",
                                                    "specificity", "glioma_recall") else f"{m:.1f} ± {s:.1f}"
        out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(ROOT, "report", "model_comparison_v2.csv"), index=False)
    print(res.T.to_string(header=False))
    print("\nSaved: report/model_comparison_v2.csv")


if __name__ == "__main__":
    main()