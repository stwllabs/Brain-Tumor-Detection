#!/usr/bin/env bash
# Menjalankan eksperimen terstruktur untuk final project
# Aman diulang: run yang JSON-nya sudah ada di report/runs/ dilewati.
# Untuk Linux/WSL2/Colab dengan GPU (TensorFlow di Windows native tidak memakai GPU).
#
# Pemakaian:
#   bash run_experiments.sh core       # baseline + E3 (augmentation) + E6 (transfer), 3 seed
#   bash run_experiments.sh v2         # transfer_v2 seed 42 43 44 (sudah ada di repo; dilewati)
#   bash run_experiments.sh ablation   # ablasi satu-faktor dari transfer_v2 (seed 42)
#   bash run_experiments.sh all
#   MP=--mixed-precision bash run_experiments.sh ablation    # pakai mixed precision di GPU
#
# Desain eksperimen (tiap baris = satu variabel yang berubah dari pembanding-nya):
#
#   Kelompok CORE (train_all.py, resep awal proyek; pembanding = baseline)
#     baseline   CNN 3 blok dari nol, tanpa augmentation              <- titik pembanding
#     augmented  baseline + augmentation                              E3: HANYA augmentation yang berubah
#     transfer   EfficientNetB0 ImageNet, head lalu fine-tune 30% atas E6: arsitektur + pretrained berubah
#
#   Kelompok V2 (train_v2.py; pembanding = transfer_v2)
#     transfer_v2   resep lengkap (fine-tune penuh, augmentation fill hitam, label smoothing 0.1)
#
#   Kelompok ABLATION (train_v2.py, SATU hal dimatikan dari transfer_v2, seed 42)
#     v2_noaug     --no-augment                  efek augmentation pada model besar
#     v2_nols      --label-smoothing 0           efek label smoothing
#     v2_top30     --unfreeze-fraction 0.3       efek kedalaman fine-tune (seperti resep lama)
#     v2_lr1e5     --ft-lr 1e-5                  efek learning rate fine-tune
#
# Setelah selesai:
#   python src/aggregate_runs.py     # tabel mean +- std per model -> report/model_comparison_v2.csv
#   python src/plot_results.py       # kurva training, confusion matrix, recall per kelas
set -u
cd "$(dirname "$0")"
MP="${MP:-}"
SEEDS="42 43 44"

done_run() { [ -f "report/runs/$1.json" ]; }

all_run() {   # all_run <nama_run> <perintah...>
  local name="$1"; shift
  if done_run "$name"; then echo "[skip] $name sudah ada"; return 0; fi
  echo "[run ] $name :: $*"
  "$@" || { echo "[FAIL] $name"; return 1; }
}

core() {
  for s in $SEEDS; do
    all_run "baseline_s$s"  python src/train_all.py --model baseline  --seed "$s"
    all_run "augmented_s$s" python src/train_all.py --model augmented --seed "$s"
    all_run "transfer_s$s"  python src/train_all.py --model transfer  --seed "$s"
  done
}

v2() {
  for s in $SEEDS; do
    all_run "transfer_v2_s$s" python src/train_v2.py --seed "$s" $MP
  done
}

ablation() {
  all_run "v2_noaug_s42" python src/train_v2.py --seed 42 --tag v2_noaug --no-augment $MP
  all_run "v2_nols_s42"  python src/train_v2.py --seed 42 --tag v2_nols  --label-smoothing 0 $MP
  all_run "v2_top30_s42" python src/train_v2.py --seed 42 --tag v2_top30 --unfreeze-fraction 0.3 $MP
  all_run "v2_lr1e5_s42" python src/train_v2.py --seed 42 --tag v2_lr1e5 --ft-lr 1e-5 $MP
}

case "${1:-}" in
  core) core ;;
  v2) v2 ;;
  ablation) ablation ;;
  all) core; v2; ablation ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
python src/aggregate_runs.py || true
