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

Glioma recall is still the weak point (about 0.86): roughly 30-40 gliomas are labelled meningioma, which the threshold does not fix. Older numbers in `report/model_comparison.csv` come from the previous, leaky split and are not comparable.
