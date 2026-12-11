"""
Dedup + split ulang dataset (jalankan SEKALI sebelum training ulang).

Yang dilakukan:
1. Hash (MD5) semua gambar di data/Training dan data/Testing.
2. Duplikat persis dibuang: 1 copy dipertahankan per grup hash.
   - Grup dengan label berbeda (konflik) dibuang seluruhnya.
   - Jika sebuah gambar ada di Training DAN Testing, copy di Training dibuang.
3. Training (setelah dedup) di-split 85% train / 15% val, STRATIFIED per kelas, seed tetap.
4. Hasil: report/split_manifest.csv (path, label, split) + report/dedup_report.csv.

Catatan: ini hanya menangani duplikat persis. Near-duplicate (slice berdekatan
dari pasien yang sama) tetap mungkin ada karena dataset tidak punya ID pasien;
tulis sebagai keterbatasan di report.

Jalankan: python src/dedup_split.py
"""

import csv
import hashlib
import os
import random
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(ROOT, "data")
REPORT_DIR = os.path.join(ROOT, "report")
SEED = 42
VAL_FRACTION = 0.15
EXTS = (".jpg", ".jpeg", ".png")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def collect():
    """Return list of (rel_path, split_dir, label, hash), diurutkan supaya deterministik."""
    rows = []
    for split_dir in ("Training", "Testing"):
        base = os.path.join(DATA_DIR, split_dir)
        for label in sorted(os.listdir(base)):
            cls_dir = os.path.join(base, label)
            if not os.path.isdir(cls_dir):
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith(EXTS):
                    rel = f"{split_dir}/{label}/{fname}"
                    rows.append((rel, split_dir, label, md5(os.path.join(DATA_DIR, rel))))
    return rows


def main():
    os.makedirs(REPORT_DIR, exist_ok=True)
    rows = collect()
    print(f"Total file ditemukan: {len(rows)}")

    groups = defaultdict(list)
    for r in rows:
        groups[r[3]].append(r)

    keep, removed = [], []  # removed: (rel_path, alasan, hash)
    for h, members in groups.items():
        labels = {m[2] for m in members}
        splits = {m[1] for m in members}
        if len(labels) > 1:  # label konflik -> buang semua
            removed += [(m[0], "label_conflict", h) for m in members]
            continue
        if "Testing" in splits:
            # utamakan Testing: buang semua copy Training, simpan 1 copy Testing
            test_members = [m for m in members if m[1] == "Testing"]
            removed += [(m[0], "also_in_testing", h) for m in members if m[1] == "Training"]
            keep.append(test_members[0])
            removed += [(m[0], "duplicate_in_testing", h) for m in test_members[1:]]
        else:
            keep.append(members[0])
            removed += [(m[0], "duplicate_in_training", h) for m in members[1:]]

    keep.sort(key=lambda r: r[0])

    # Split stratified: Training -> train/val; Testing -> test
    rng = random.Random(SEED)
    by_class = defaultdict(list)
    manifest = []
    for rel, split_dir, label, _ in keep:
        if split_dir == "Testing":
            manifest.append((rel, label, "test"))
        else:
            by_class[label].append(rel)
    for label in sorted(by_class):
        files = by_class[label]
        rng.shuffle(files)
        n_val = round(len(files) * VAL_FRACTION)
        for i, rel in enumerate(files):
            manifest.append((rel, label, "val" if i < n_val else "train"))
    manifest.sort(key=lambda r: (r[2], r[0]))

    with open(os.path.join(REPORT_DIR, "split_manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        w.writerows(manifest)
    with open(os.path.join(REPORT_DIR, "dedup_report.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "reason", "md5"])
        w.writerows(sorted(removed))

    # Ringkasan
    print(f"Dibuang: {len(removed)} file")
    reasons = defaultdict(int)
    for _, reason, _ in removed:
        reasons[reason] += 1
    for k, v in sorted(reasons.items()):
        print(f"  {k}: {v}")
    print("\nJumlah per split & kelas:")
    counts = defaultdict(int)
    for _, label, split in manifest:
        counts[(split, label)] += 1
    for split in ("train", "val", "test"):
        tot = sum(v for (s, _), v in counts.items() if s == split)
        detail = ", ".join(f"{l}={counts[(split, l)]}" for l in sorted({l for _, l in counts}))
        print(f"  {split}: {tot} ({detail})")
    print("\nSaved: report/split_manifest.csv, report/dedup_report.csv")


if __name__ == "__main__":
    main()