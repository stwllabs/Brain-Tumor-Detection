# Hasil lama (JANGAN dikutip di laporan)

File di folder ini dihasilkan oleh `src/train_baseline.py`, `train_augmented.py`, `train_transfer.py`
pada split lama sebelum `src/dedup_split.py`. Split lama memuat duplikat persis antara Training dan
Testing, sehingga akurasi test (mis. transfer 0,933) terlalu optimis dan tidak sebanding dengan hasil
di `report/runs/` (split bersih: train 4.615 / val 814 / test 1.584).

Model-model itu juga dilatih dengan jumlah epoch berbeda dan belum konvergen, jadi kesimpulan lama
seperti "augmentation tidak membantu" tidak valid.

Dipertahankan hanya sebagai arsip. Hasil yang valid: `report/runs/*.json`, `report/model_comparison_v2.csv`.
Catatan: skrip lama di `src/` (train_baseline.py dll.) masih menulis ke `report/` bila dijalankan ulang;
gunakan `src/train_all.py` atau `src/train_v2.py` untuk run baru.
