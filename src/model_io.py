"""Utilitas bersama untuk skrip analisis: muat model tersimpan dan gambar dengan cara yang
SAMA seperti training (tf.io.decode_image -> tf.image.resize bilinear -> round uint8 -> /255)."""

import json
import os

import numpy as np
import tensorflow as tf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def find_model(run, model_dir=None):
    """Cari models/<run>.keras atau models/runs/<run>.keras (file zip atau folder)."""
    dirs = [model_dir] if model_dir else [os.path.join(ROOT, "models"), os.path.join(ROOT, "models", "runs")]
    for d in dirs:
        p = os.path.join(d, f"{run}.keras")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Model '{run}.keras' tidak ditemukan di {dirs}. File model tidak ikut Git (kecuali "
        "transfer_v2_s42); salin dari komputer yang melatihnya.")


def load_model(path):
    """Mendukung format folder (config.json + model.weights.h5) dan file .keras biasa."""
    if os.path.isdir(path):
        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            model = tf.keras.models.model_from_json(json.dumps(json.load(f)))
        model.load_weights(os.path.join(path, "model.weights.h5"))
        return model
    return tf.keras.models.load_model(path)


def model_input_size(model):
    shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    return int(shape[1]), int(shape[2])


def load_image_u8(path, size):
    """uint8 (H, W, 3), identik dengan preprocessing training."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, size)
    return tf.cast(tf.round(img), tf.uint8).numpy()


def read_split(manifest, split):
    import csv
    with open(manifest, newline="") as f:
        return [(r["path"], r["label"]) for r in csv.DictReader(f) if r["split"] == split]


def labels_to_idx(rows):
    return np.array([CLASSES.index(l) for _, l in rows])
