# Protokol user testing (template)

Dokumen ini hanya kerangka. Semua hasil harus berasal dari sesi yang benar-benar dilakukan; jangan
mengisi tabel dengan data rekaan (requirement bagian 21). Jika user testing langsung dengan target
pengguna tidak memungkinkan, mintalah persetujuan dosen untuk metode alternatif (bagian 17) dan catat
persetujuannya di sini.

## 1. Tujuan dan target pengguna
- Pengguna yang dievaluasi: (isi, mis. mahasiswa kedokteran / radiografer / dokter umum; sebutkan siapa dan berapa orang)
- Pertanyaan yang ingin dijawab: apakah antarmuka mudah dipakai, apakah P(tumor) dan flag threshold dipahami,
  apakah peringatan keterbatasan dibaca, apakah hasil terasa berguna sebagai alat bantu skrining.
- Bukan klaim klinis: sistem ini prototipe akademik.

## 2. Persiapan
- Versi aplikasi / commit: ...
- Model: transfer_v2_s42, threshold dari report/threshold.json
- Gambar uji: pilih N gambar dari TEST set yang tidak dipakai menyetel apa pun, campuran benar dan salah
  prediksi (catat daftar path-nya). Tentukan N sebelum sesi, bukan setelah melihat hasil.
- Persetujuan: peserta diberi tahu tujuan, data yang dicatat, dan boleh berhenti kapan saja. Tidak ada data pribadi/pasien nyata.

## 3. Tugas
1. Unggah satu gambar MRI dan baca hasilnya.
2. Jelaskan dengan kata sendiri arti "P(tumor)" dan "Flagged".
3. Ubah slider threshold dan jelaskan apa yang berubah.
4. Unggah gambar non-MRI (mis. foto biasa) dan komentari hasilnya.
5. Putuskan: untuk gambar ini, apakah Anda akan meminta pemeriksaan lanjut? Mengapa?

## 4. Pengamatan per peserta
| Peserta | Peran / pengalaman | Tugas selesai (1-5) | Waktu per tugas | Kesalahan / kebingungan yang teramati | Kutipan |
| --- | --- | --- | --- | --- | --- |
| P1 | | | | | |

## 5. Kuesioner (skala 1 = sangat tidak setuju ... 5 = sangat setuju)
1. Antarmuka mudah digunakan.
2. Saya paham arti probabilitas yang ditampilkan.
3. Saya paham mengapa sebuah gambar diberi tanda "Flagged".
4. Peringatan keterbatasan jelas.
5. Alat ini berguna sebagai pendukung skrining awal (bukan pengganti dokter).
6. Saya akan mempercayai prediksi "No tumor" tanpa pemeriksaan lanjut. (item terbalik: skor rendah = baik)
7. Saran perbaikan (isian bebas).

| Peserta | 1 | 2 | 3 | 4 | 5 | 6 | 7 (ringkas) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | | | | | | | |

## 6. Analisis (isi setelah data ada)
- Ringkasan skor (laporkan n dan sebaran, bukan hanya rata-rata): ...
- Temuan usability dan salah paham yang berulang: ...
- Perubahan pada aplikasi yang dilakukan karena hasil ini: ...
- Keterbatasan evaluasi (jumlah peserta, bias pemilihan, gambar dari dataset publik): ...
