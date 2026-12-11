# Brain Tumor MRI Classifier

A deep-learning prototype for classifying brain MRI images into four categories: glioma, meningioma, no tumor, and pituitary.

> This is an academic prototype, not a medical diagnostic tool. Do not use its predictions to make clinical decisions.

## Run Locally

Install the dependencies and start the Streamlit app from the project root:

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

The trained model artifacts are stored in `models/`. The MRI dataset in `data/` is only needed for training and is not required to run inference.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub, including the contents of `models/`. The `.gitignore` rules exclude the dataset but allow the model artifacts required by the app.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and select **Create app**.
3. Choose this repository and branch, then set the app entry point to `app/app.py`.
4. Select **Deploy**. Streamlit Cloud installs the dependencies from `requirements.txt` and builds the app.

The model is saved as a folder, e.g. `models/transfer_v2_s42.keras/` containing `config.json`, `metadata.json` and `model.weights.h5` (about 81 MB; GitHub warns above 50 MB and rejects files above 100 MB). If the GitHub repository has not received the latest changes yet, push them before creating the app. Do not commit the MRI dataset.

## Dataset

The project uses the [Brain Tumor MRI Dataset](https://doi.org/10.21227/1jny-g144), mirrored on Kaggle as `masoudnickparvar/brain-tumor-mri-dataset`. The original download has 7,200 files in `Training/` and `Testing/`; after removing 187 exact duplicates (`src/dedup_split.py`) 7,013 images remain, split into train 4,615 / val 814 / test 1,584 (`report/split_manifest.csv`). Near-duplicate slices from the same patient can still exist, because the dataset has no patient IDs; this is a known limitation.

## Training

Place the dataset so that `data/Training/...` and `data/Testing/...` exist (not `data/data/...`), then:

```bash
python src/dedup_split.py          # must reproduce train 4615 / val 814 / test 1584 and leave report/split_manifest.csv unchanged
python src/train_v2.py --seed 42 --mixed-precision        # recommended recipe (GPU strongly advised)
for s in 43 44; do python src/train_v2.py --seed $s --mixed-precision; done
python src/analyze.py --runs transfer_v2_s42 transfer_v2_s43 transfer_v2_s44 --tta   # seed ensemble + threshold chosen on validation
python src/aggregate_runs.py                              # mean +- std per model -> report/model_comparison_v2.csv
```

`src/train_all.py` keeps the earlier recipes (`baseline`, `augmented`, `transfer`, `transfer_aug`) for comparison. All runs use the same split, so they are comparable.

`src/train_v2.py` differs from the old `transfer` recipe as follows: the whole backbone is fine-tuned (BatchNorm frozen) with a cosine learning-rate schedule instead of only the top 30% at 1e-5; the final-epoch weights are used instead of the best epoch by validation loss (validation may share patients with train); augmentation fills with black instead of reflecting the image; label smoothing and weight decay are added; validation and test probabilities are saved so that thresholds are chosen on validation only. Each of these can be switched off for an ablation (`--no-augment`, `--label-smoothing 0`, `--head-epochs 0`). Its measured results on the clean split are in the table below. Note that v2 changes several things at once (256 px input, full fine-tuning, label smoothing, weight decay, augmentation, mixed precision), so it is not a one-factor comparison with the baseline or the old `transfer` recipe.

## Results (clean split)

| Model | Seeds run | Test accuracy | Macro F1 | Tumor recall | Glioma recall |
| --- | --- | --- | --- | --- | --- |
| baseline CNN | 42 only | 0.865 | 0.862 | 0.907 | 0.715 |
| transfer_v2 (EfficientNetB0, 256 px, argmax) | 42, 43, 44 | 0.958 ± 0.001 | 0.957 ± 0.001 | 0.982 ± 0.001 | 0.858 ± 0.003 |

Only runs that were actually executed are listed (mean ± std over seeds).

### Tumor-flag threshold

Plain argmax misses 20-23 tumors on the 1,584-image test set, almost all of them gliomas predicted as no tumor. `src/analyze.py` therefore flags a scan as tumor when P(tumor) = 1 - P(no tumor) is at or above a threshold. The threshold is the lowest one whose false positives on the validation set stay within 5% of the validation no-tumor cases; the test set is not used to choose it. The older rule (highest threshold reaching a validation recall target) picked 0.91-0.92, which on the test set gave 54-59 missed tumors, worse than argmax.

| Setting | Threshold | Missed tumors (FN) | False alarms (FP) | Tumor recall | Accuracy |
| --- | --- | --- | --- | --- | --- |
| transfer_v2 seed 42, argmax | - | 23 | 1 | 0.981 | 0.957 |
| transfer_v2 seed 42, threshold | 0.19 | 6 | 3 | 0.995 | 0.958 |
| transfer_v2 3-seed ensemble, argmax | - | 21 | 1 | 0.982 | 0.959 |
| transfer_v2 3-seed ensemble, threshold | 0.17 | 4 | 6 | 0.997 | 0.958 |

The app reads its default slider value from `report/threshold.json`, which is written by `python src/analyze.py --runs transfer_v2_s42` (single model, no TTA, matching what the app runs). Validation may share patients with train, so these test numbers are the ones to report, and the threshold is not calibrated for other data.

Glioma recall is still the weak point (about 0.86): roughly 30-40 gliomas are labelled meningioma, which the threshold does not fix. Older results (before deduplication) are archived in `report/legacy_leaky_split/` and are not comparable; do not cite them.

Figures from the clean runs (`python src/plot_results.py`): `report/figures/clean_training_curves_*.png`, `clean_confusion_matrices.png`, `clean_per_class_recall.png`. The aggregate table is `report/model_comparison_v2.csv` (`python src/aggregate_runs.py`). In the v2 curves, training accuracy reaches about 1.00 while validation stays near 0.98 and test accuracy is 0.958; the val-to-test gap is consistent with validation sharing patients with train, which has not been tested directly.

## Experiments

`run_experiments.sh` runs the structured experiments and skips runs whose JSON already exists (Linux/WSL2/Colab with a GPU; native Windows TensorFlow does not use the GPU).

| Group | Run | What changes | Status |
| --- | --- | --- | --- |
| core | `baseline` | reference: 3-block CNN from scratch, no augmentation | seed 42 run; seeds 43, 44 not run |
| core | `augmented` | augmentation only (vs baseline) | not run on the clean split |
| core | `transfer` | EfficientNetB0 ImageNet, head then top 30% fine-tuned (vs baseline) | not run on the clean split |
| v2 | `transfer_v2` | full recipe (see Training) | seeds 42, 43, 44 run |
| ablation | `v2_noaug` / `v2_nols` / `v2_top30` / `v2_lr1e5` | one factor of `transfer_v2` switched off (augmentation, label smoothing, fine-tune depth, fine-tune LR) | not run |

Until the "not run" rows are executed, the only valid comparison is baseline vs `transfer_v2`, and that comparison changes several things at once.

## Analysis scripts

| Script | Purpose | Needs |
| --- | --- | --- |
| `src/error_analysis.py --run transfer_v2_s42` | confusion pairs, error vs correct image properties, Grad-CAM on the most confident errors | `data/`, model file |
| `src/robustness.py --run transfer_v2_s42` | accuracy / tumor recall under noise, blur, brightness, contrast, rotation, JPEG | `data/`, model file |
| `src/check_near_duplicates.py [--all]` | perceptual-hash search for near-duplicates across splits, focused on the `aug` files | `data/` |
| `src/benchmark_latency.py --models ...` | latency and size of several models under identical conditions | model files |
| `src/analyze.py` | seed ensemble and threshold chosen on validation | saved probabilities |

These scripts were tested on synthetic images for correctness of the code only; no result from them is reported here. Run them on the real data to obtain results.

## Data notes and limitations

- **`aug` files.** 203 files have `aug` in their name, all meningioma: 100 in `Training/` (85 train + 15 val after the split) and 103 in `Testing/`. Their origin is not documented in the dataset. Exact-duplicate removal cannot detect augmented copies. Checked on saved test predictions: for `transfer_v2` (seeds 42/43/44) meningioma recall on the 103 test `aug` files is 0.971 vs 0.976 / 0.980 / 0.980 on the other 295 meningioma images, and test accuracy without the `aug` files is 0.9561 / 0.9568 / 0.9575 vs 0.9571 / 0.9577 / 0.9583 with them. So these files do not visibly inflate the test numbers. This does not prove there is no leakage; `src/check_near_duplicates.py` is provided to search for it.
- **No patient IDs.** Adjacent slices of the same patient can sit in different splits; exact deduplication does not remove them.
- **Computational cost.** `report/runs/*.json` record training time and latency measured on different machines: the baseline on a CPU laptop (7.6 h for one seed), the `transfer_v2` runs on a GPU (NVIDIA GeForce RTX 5070 Ti, Python 3.14, per `report/runs/logs/transfer_v2_s42.log`; 532-589 s per run). The old `latency_ms_per_image` is an eager single-image call and is not comparable across models; new runs also record `latency_ms_compiled` and the environment. For a fair comparison run `src/benchmark_latency.py` on one machine for all models.
- **User testing.** No user testing has been done yet; a protocol and blank forms are in `docs/user_testing_protocol.md`.

