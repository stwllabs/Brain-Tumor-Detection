"""
Cek near-duplicate lintas split, terutama untuk file bernama "aug" (203 gambar meningioma:
100 di Training, 103 di Testing; asal tidak terdokumentasi). Dedup MD5 hanya menangkap salinan
PERSIS; salinan hasil flip/rotasi/resize/kompresi lolos.

Metode: perceptual hash (dHash 16x16 = 256 bit) dari versi grayscale. Gambar "aug" dicocokkan ke
semua gambar non-aug dengan 8 transformasi dihedral (4 rotasi 90 derajat x flip), jadi flip dan
rotasi kelipatan 90 tertangkap. Rotasi sembarang sudut / crop besar TIDAK tertangkap, dan
dHash bisa memberi kecocokan palsu untuk slice MRI yang memang mirip. Karena itu skrip ini
menyimpan pasangan teratas sebagai gambar agar bisa diperiksa dengan mata; jangan menyimpulkan
dari angka saja. Ambang (--max-dist, bit) hanya titik awal; lihat distribusi jarak di output.

Mode --all: hitung juga berapa gambar test yang punya near-duplicate di train/val (tanpa
transformasi), sebagai batas bawah kebocoran antar split.

Output (report/near_duplicates/):
  aug_matches.csv        tiap file aug: kecocokan terdekat (path, split, jarak, transformasi)
  aug_match_examples.png pasangan teratas (kiri = aug, kanan = kecocokan)
  cross_split_pairs.csv  (--all) pasangan test <-> train/val di bawah ambang

Contoh:
  python src/check_near_duplicates.py
  python src/check_near_duplicates.py --all --max-dist 20
"""

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HASH = 16
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash_bits(img):
    g = img.convert("L").resize((HASH + 1, HASH), Image.BILINEAR)
    a = np.asarray(g, dtype="int16")
    return (a[:, 1:] > a[:, :-1]).astype(np.uint8).ravel()         # 256 bit


def pack(bits):
    return np.packbits(bits)


def dihedral(img):
    out = []
    for flip in (False, True):
        base = img.transpose(Image.FLIP_LEFT_RIGHT) if flip else img
        for k in range(4):
            out.append((f"{'flip+' if flip else ''}rot{90 * k}", base.rotate(90 * k, expand=True)))
    return out


def hamming(query_packed, db_packed):
    """query: (B,), db: (N, B) uint8 -> jarak (N,)"""
    return POP[np.bitwise_xor(db_packed, query_packed)].sum(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=os.path.join(ROOT, "report", "split_manifest.csv"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out", default=os.path.join(ROOT, "report", "near_duplicates"))
    ap.add_argument("--max-dist", type=int, default=20, help="ambang jarak Hamming (dari 256 bit)")
    ap.add_argument("--all", action="store_true", help="juga cek test vs train/val untuk semua gambar")
    ap.add_argument("--n-examples", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(a.manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    paths = [r["path"] for r in rows]
    hashes, imgs_aug = [], {}
    for i, r in enumerate(rows):
        with Image.open(os.path.join(a.data_dir, r["path"])) as im:
            im = im.convert("L")
            hashes.append(pack(dhash_bits(im)))
            if "aug" in r["path"].lower():
                imgs_aug[i] = im.copy()
    H = np.stack(hashes)
    is_aug = np.array(["aug" in p.lower() for p in paths])
    split = np.array([r["split"] for r in rows])
    label = np.array([r["label"] for r in rows])
    print(f"{len(rows)} gambar; {int(is_aug.sum())} bernama 'aug' "
          f"({', '.join(f'{s}={int(((split == s) & is_aug).sum())}' for s in ('train', 'val', 'test'))})")

    cand = np.where(~is_aug)[0]
    out_rows = []
    for i in np.where(is_aug)[0]:
        best = (999, None, None)
        for name, v in dihedral(imgs_aug[i]):
            d = hamming(pack(dhash_bits(v)), H[cand])
            j = int(d.argmin())
            if d[j] < best[0]:
                best = (int(d[j]), int(cand[j]), name)
        dist, j, tr = best
        out_rows.append({"aug_path": paths[i], "aug_split": split[i], "match_path": paths[j],
                         "match_split": split[j], "match_label": label[j], "distance": dist, "transform": tr})
    with open(os.path.join(a.out, "aug_matches.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    d = np.array([r["distance"] for r in out_rows])
    print(f"\nJarak Hamming (256 bit) aug -> gambar non-aug terdekat: "
          f"min {d.min()}, p10 {np.percentile(d, 10):.0f}, median {np.median(d):.0f}, p90 {np.percentile(d, 90):.0f}")
    close = [r for r in out_rows if r["distance"] <= a.max_dist]
    print(f"Di bawah ambang ({a.max_dist} bit): {len(close)} dari {len(out_rows)} file aug")
    if close:
        tab = {}
        for r in close:
            tab[(r["aug_split"], r["match_split"])] = tab.get((r["aug_split"], r["match_split"]), 0) + 1
        for (s1, s2), n in sorted(tab.items()):
            flag = "  <-- aug di TEST, sumber di TRAIN/VAL (potensi kebocoran)" if s1 == "test" and s2 != "test" else ""
            print(f"  aug[{s1}] mirip gambar [{s2}]: {n}{flag}")
        same_label = sum(r["match_label"] == "meningioma" for r in close)
        print(f"  dari kecocokan itu, label sumber = meningioma: {same_label}/{len(close)}")

    top = sorted(out_rows, key=lambda r: r["distance"])[:a.n_examples]
    fig, axes = plt.subplots(2, len(top), figsize=(2.0 * len(top), 4.4), squeeze=False)
    for j, r in enumerate(top):
        for k, (p, t) in enumerate(((r["aug_path"], f"aug [{r['aug_split']}]"),
                                    (r["match_path"], f"cocok [{r['match_split']}] d={r['distance']}"))):
            axes[k, j].imshow(Image.open(os.path.join(a.data_dir, p)).convert("L"), cmap="gray")
            axes[k, j].set_title(t, fontsize=7)
            axes[k, j].axis("off")
    fig.suptitle("Pasangan terdekat (atas = file aug, bawah = gambar non-aug terdekat)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "aug_match_examples.png"), dpi=150)
    plt.close(fig)

    if a.all:
        te, tv = np.where(split == "test")[0], np.where(split != "test")[0]
        pairs, n_with = [], 0
        for i in te:
            d_all = hamming(H[i], H[tv])
            j = int(d_all.argmin())
            if d_all[j] <= a.max_dist:
                n_with += 1
                pairs.append({"test_path": paths[i], "other_path": paths[tv[j]], "other_split": split[tv[j]],
                              "distance": int(d_all[j]), "same_label": label[i] == label[tv[j]]})
        with open(os.path.join(a.out, "cross_split_pairs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["test_path", "other_path", "other_split", "distance", "same_label"])
            w.writeheader()
            w.writerows(pairs)
        print(f"\nGambar test dengan near-duplicate (<= {a.max_dist} bit, tanpa transformasi) di train/val: "
              f"{n_with} dari {len(te)} ({n_with / len(te):.1%})")
    print(f"\nHasil di {a.out}. Periksa aug_match_examples.png dengan mata sebelum menyimpulkan.")


if __name__ == "__main__":
    main()
