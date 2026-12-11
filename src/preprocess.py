"""
Preprocessing pipeline: load dataset dari report/split_manifest.csv
(dibuat oleh src/dedup_split.py) jadi tf.data.Dataset siap training.

Perubahan dari versi sebelumnya:
- Split train/val/test dibaca dari manifest (sudah dedup, stratified, seed tetap).
- Shuffle dilakukan SETELAH cache dan di-reshuffle tiap epoch. Versi lama:
  image_dataset_from_directory(shuffle=True) lalu .cache() pada dataset ber-batch,
  sehingga komposisi batch membeku setelah epoch pertama.
- Resize bilinear lewat tf.image.resize (sama dengan versi lama); cache disimpan
  sebagai uint8 (hemat RAM ~1 GB, bukan ~4 GB), dinormalisasi 0-1 setelah cache. Di app.py pakai
  Image.BILINEAR supaya konsisten.
- Label one-hot, urutan kelas alfabetis: glioma=0, meningioma=1, notumor=2, pituitary=3.

Signature load_datasets() sama, jadi script training tidak perlu diubah.
"""

import csv
import os

import tensorflow as tf

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(ROOT, "data")
MANIFEST = os.path.join(ROOT, "report", "split_manifest.csv")
IMG_SIZE = (224, 224)
# Lower batch size for CPU-only Windows runs; the transfer model fine-tuning
# was hitting oneDNN memory-allocation errors with the default 32-image batches.
BATCH_SIZE = 16
SEED = 42
SHUFFLE_BUFFER = 8192


def _read_manifest():
    if not os.path.exists(MANIFEST):
        raise FileNotFoundError(
            f"{MANIFEST} tidak ditemukan. Jalankan dulu: python src/dedup_split.py"
        )
    splits = {"train": [], "val": [], "test": []}
    with open(MANIFEST, newline="") as f:
        for row in csv.DictReader(f):
            splits[row["split"]].append((row["path"], row["label"]))
    class_names = sorted({label for items in splits.values() for _, label in items})
    return splits, class_names


def _make_ds(items, class_names, shuffle):
    paths = [os.path.join(DATA_DIR, p) for p, _ in items]
    idx = {c: i for i, c in enumerate(class_names)}
    labels = [idx[l] for _, l in items]
    n = len(class_names)

    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)  # bilinear
        # simpan uint8 di cache (4x lebih hemat RAM daripada float32)
        img = tf.cast(tf.round(img), tf.uint8)
        img.set_shape((*IMG_SIZE, 3))
        return img, tf.one_hot(label, n)

    def normalize(x, y):
        return tf.cast(x, tf.float32) / 255.0, y  # normalisasi 0-1

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if shuffle:
        ds = ds.shuffle(min(SHUFFLE_BUFFER, len(paths)), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH_SIZE).map(normalize, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def load_datasets():
    splits, class_names = _read_manifest()
    print(f"Kelas (urutan label): {class_names}")
    for k, v in splits.items():
        print(f"  {k}: {len(v)} gambar")
    train_ds = _make_ds(splits["train"], class_names, shuffle=True)
    val_ds = _make_ds(splits["val"], class_names, shuffle=False)
    # test: urutan tetap (sudah terurut di manifest) -> dipakai untuk confusion matrix
    test_ds = _make_ds(splits["test"], class_names, shuffle=False)
    return train_ds, val_ds, test_ds, class_names


def get_augmentation_layer():
    """Dipakai untuk eksperimen 'dengan augmentation' (bukan default)."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.05),
        tf.keras.layers.RandomZoom(0.1),
        tf.keras.layers.RandomContrast(0.1),
    ])


if __name__ == "__main__":
    train_ds, val_ds, test_ds, class_names = load_datasets()
    for images, labels in train_ds.take(1):
        print("Images:", images.shape, "Labels:", labels.shape,
              "min/max:", float(tf.reduce_min(images)), float(tf.reduce_max(images)))
    print("Batch -> train:", tf.data.experimental.cardinality(train_ds).numpy(),
          "val:", tf.data.experimental.cardinality(val_ds).numpy(),
          "test:", tf.data.experimental.cardinality(test_ds).numpy())