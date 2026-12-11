"""
Benchmark latensi + ukuran model dengan KONDISI SAMA untuk semua model (hardware yang sama,
mode graph yang sama), supaya perbandingan biaya komputasi (bagian 15 requirement) adil.

Kenapa perlu: angka `latency_ms_per_image` di report/runs/*.json diukur dengan pemanggilan eager
dan di mesin yang berbeda per run (baseline di laptop CPU, transfer_v2 di GPU), jadi tidak
sebanding. Jalankan skrip ini SEKALI di mesin target (mis. laptop yang dipakai demo) untuk
semua model yang ingin dibandingkan.

Contoh:
  python src/benchmark_latency.py --models models/transfer_v2_s42.keras models/runs/baseline_s42.keras
  python src/benchmark_latency.py --models models/transfer_v2_s42.keras --device cpu --n 100

Output: tabel di terminal + report/latency_benchmark.csv (termasuk info mesin).
"""

import argparse
import csv
import os
import platform
import statistics
import time

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf

from model_io import ROOT, load_model, model_input_size


def du_mb(path):
    if os.path.isfile(path):
        return os.path.getsize(path) / 1e6
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e6


def time_calls(call, x, n, warmup=5):
    for _ in range(warmup):
        call(x).numpy()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        call(x).numpy()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), float(np.percentile(ts, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--device", choices=["cpu", "gpu", "both"], default="both")
    ap.add_argument("--n", type=int, default=50, help="jumlah pengukuran per kondisi")
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "latency_benchmark.csv"))
    a = ap.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    devices = [d for d in (["cpu", "gpu"] if a.device == "both" else [a.device]) if d == "cpu" or gpus]
    gpu_name = ""
    if gpus:
        try:
            gpu_name = tf.config.experimental.get_device_details(gpus[0]).get("device_name", "GPU")
        except Exception:
            gpu_name = "GPU"
    machine = f"{platform.platform()} | cpu_count={os.cpu_count()} | gpu={gpu_name or 'none'} | TF {tf.__version__}"
    print(machine, "\n")

    rows = []
    for path in a.models:
        model = load_model(path)
        h, w = model_input_size(model)
        x = tf.constant(np.random.default_rng(0).random((1, h, w, 3), dtype="float32"))
        for dev in devices:
            with tf.device("/CPU:0" if dev == "cpu" else "/GPU:0"):
                fn = tf.function(lambda t: model(t, training=False))
                med, p95 = time_calls(fn, x, a.n)
            rows.append({"model": os.path.basename(path.rstrip("/\\")), "device": dev, "input": f"{h}x{w}",
                         "params": model.count_params(), "size_mb": round(du_mb(path), 2),
                         "latency_ms_median": round(med, 2), "latency_ms_p95": round(p95, 2), "machine": machine})
            r = rows[-1]
            print(f"{r['model']:<34} {dev:<4} {r['input']:<8} params={r['params']:>9,} size={r['size_mb']:>7} MB  "
                  f"median={r['latency_ms_median']:>8} ms  p95={r['latency_ms_p95']:>8} ms")
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nSaved: {a.out}")


if __name__ == "__main__":
    main()
