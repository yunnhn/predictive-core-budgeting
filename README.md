# Predictive Core Budgeting — kode eksperimen Kelompok 8

Kode ini menjalankan semua eksperimen di **Bab III (Methodology)** paper (versi `Kelompok8_Paper_3Chapter`) *Predictive Core Budgeting: Splitting CPU Cores Between Data Loading and Computation in CPU-Only Training*.
Tujuannya: membagi N core fisik antara **worker DataLoader (n_p)** dan **thread komputasi (n_t)** dengan `n_p + n_t = N`.

> Status: semua bagian kode sudah lolos smoke test dengan data sintetis. Hasil asli yang sudah ada baru **mini-pilot beban ringan** (`configs/p0_mini_light.yaml`, 1 ulangan, 20 Nov 2026, log di `results/raw_mini/`). Pilot lengkap dan E1–E4 belum dijalankan. Semua pengaturan bertanda `[proposed]` di config masih usulan.

> **V3 (Desember 2026, setelah review V2):** anggota menjalankan `configs/e1_v3.yaml` (5 ulangan) dan `configs/e2_v3.yaml` (PCB vs default, short sweep, Plumber-style); lihat [PANDUAN_SUPER_MUDAH.md](PANDUAN_SUPER_MUDAH.md) atau [PANDUAN_ANGGOTA.md](PANDUAN_ANGGOTA.md). Laptop pilot juga menjalankan ablation grid-only, uji efek thread dan diagnosa sesi lambat; lihat [PANDUAN_NANDANA.md](PANDUAN_NANDANA.md). Hasil paper V2 ada di `results/raw_v2/`.

## 1. Instalasi

```bash
pip install -r requirements.txt
```

PyTorch CPU sudah cukup, tidak perlu GPU. Versi torchvision harus cocok dengan versi torch (contoh: torch 2.13.0 ↔ torchvision 0.28.0).

## 2. Urutan kerja

| Langkah | Perintah | Bagian paper | Perkiraan waktu |
| --- | --- | --- | --- |
| 0. Cek kode jalan | `python scripts/run_experiment.py --config configs/smoke.yaml --quick` | — | beberapa menit |
| 1. Catat lingkungan | `python scripts/env_record.py --machine laptop-nandana` | III-B, Tabel II | 10 detik |
| 2. Siapkan data | `python data/prepare.py --dataset organamnist --subset 12800` | III-C | sekali saja; file 224×224 sekitar 2–3 GB, ekspor JPEG beberapa menit |
| 2b. Mini-pilot (opsional) | `... --config configs/p0_mini_light.yaml` | III-O | sekitar 8 menit, hanya beban ringan |
| 3. **Pilot** | `python scripts/run_experiment.py --config configs/p0_pilot.yaml --machine laptop-nandana` | III-O, Output 6 | sekitar 3 jam di Windows (lebih cepat di Linux) |
| 4. E1 sapuan semua split | `... --config configs/e1_sweep.yaml` | III-L, RQ1 + oracle | sekitar 1,5 jam per mesin |
| 5. E2 perbandingan metode | `... --config configs/e2_methods.yaml` | III-L, III-M, RQ2 | sekitar 4 jam per mesin |
| 6. E3b adaptasi online (opsional, *future work* di paper) | `... --config configs/e3b_online.yaml` | III-K, RQ3 | sekitar 1 jam (2 mesin) |
| 7. E3c anggaran kalibrasi | `... --config configs/e3c_budget.yaml` | III-F, RQ3 | sekitar 1 jam (2 mesin) |
| 8. E4 cek akurasi (opsional, bukan RQ di paper) | `... --config configs/e4_correctness.yaml` | III-N | sekitar 2 jam (1 mesin) |
| 9. Analisis | `python analysis/stats.py` lalu `python analysis/plots.py --machine laptop-nandana` | III-N, III-P | menit |

Gunakan **nama `--machine` yang sama** untuk satu laptop di semua eksperimen. Analisis memakai nama itu untuk mencocokkan E2 dengan oracle dari E1.

Sebelum menjalankan eksperimen sungguhan:

- Colok charger dan pilih mode daya performa tertinggi.
- Tutup aplikasi lain.
- Diamkan laptop 2 menit.

## 3. Isi folder

```
pcb/            metode: session.py (probe & pengukuran), fit.py (kurva Amdahl/interpolasi),
                calibrate.py (Algorithm 1), adapt.py (aturan online), train.py (training per epoch),
                affinity.py (pinning & batas thread), topology.py (anggaran core B), monitor.py, envinfo.py
baselines/      default, equal, manual, plumber_style, autotune_style, intel_style, proposed (pcb)
configs/        satu YAML per eksperimen (P0, E1, E2, E3b, E3c, E4) + smoke test
data/           prepare.py (unduh MedMNIST + ekspor JPEG 224×224)
scripts/        run_experiment.py, env_record.py
analysis/       stats.py (regret, Wilcoxon + Holm, effect size, MAPE, Kendall τ), plots.py (Fig. 1)
notebooks/      kaggle_run.ipynb, colab_run.ipynb
results/raw/    log JSONL (jangan diedit), results/processed/ CSV, results/figures/
```

## 4. Hal teknis yang perlu dipahami

- **Anggaran core B.** Satu CPU logis per core fisik, sehingga hyper-thread tidak dipakai. Di Linux topologinya dibaca dari sysfs. Di Windows dipakai heuristik: SMT sibling dianggap berpasangan (0,1), (2,3), …, dan P-core ada di depan. **Cek output `env_record.py`.** Kalau salah, tulis daftar CPU manual di config: `budget: {cpus: [0, 2, 4, 6, 8, 9, 10, 11, 12, 13, 14, 15]}`.
- **Mode affinity.** Paper memakai **`count` (tanpa pinning)** untuk semua split; diatur lewat `affinity:` di config (default `count`). Mode lain tersedia untuk eksperimen tambahan.

  | Mode | Perilaku |
  | --- | --- |
  | `pinned` | Thread komputasi dipasang ke B_t (core pertama), tiap worker ke satu core di B_p |
  | `count` | Hanya jumlah thread dan worker yang diatur |
  | `none` | Default PyTorch |

  Persamaan `n_p + n_t = N` membatasi jumlah thread, **bukan** menjamin core eksklusif.
- **Worker.** Tiap worker dibatasi 1 thread (torch + BLAS/OpenMP lewat threadpoolctl). Nilainya dicatat di `results/raw/workers.jsonl` untuk membuktikan batas itu benar-benar berlaku.
- **Beban berat (H).** JPEG 224×224 → RandomRotation ±15° → RandomResizedCrop 112×112 → ColorJitter (brightness, contrast 0,2) → GaussianBlur (kernel 5) → normalisasi (paper III-B).
- **E2.** Throughput split pilihan tiap metode **dibaca dari tabel E1** (paper III-F). Hanya konfigurasi yang tidak ada di E1 (AUTOTUNE-style, karena thread komputasinya default) yang diukur langsung.
- **CV > 0,25.** Run diulang sekali dan kedua run disimpan (paper III-G).
- **n_p = 0.** Tidak memakai rumus min(P,T), dan selalu diukur langsung saat kalibrasi.
- **η** dicatat apa adanya di log kalibrasi, termasuk jika nilainya > 1. η **tidak** dipakai untuk memilih split, karena split dipilih dari throughput terukur.
- **Windows.** Worker memakai metode spawn; di laptop i5-12500H start-up worker terukur 4–45 detik (makin banyak worker makin lama). Warm-up dihitung **sejak batch pertama**, jadi start-up tidak masuk jendela ukur, tetapi tetap dicatat sebagai `startup_s` dan masuk waktu kalibrasi `t_cal`. Akibatnya kalibrasi di Windows jauh lebih lama dari perkiraan ~1,5 menit di paper; di Linux (WSL2, Kaggle) worker memakai fork dan jauh lebih cepat.
- **Kaggle/Colab.** CPU bisa berbeda di tiap sesi. Jalankan `env_record.py` di **setiap** sesi dan pakai nama mesin per sesi, misalnya `kaggle-s1`.

## 5. Yang belum divalidasi

- Kalibrasi, adaptasi online, dan semua baseline baru diuji dengan data sintetis dan model kecil (smoke test). Jalankan pilot dulu sebelum eksperimen besar.
- Baseline manual memakai anggaran waktu wall-clock yang sama dengan `pcb` (termasuk start-up worker). Di Windows ini berarti hanya 2–3 probe yang muat; itu perilaku yang disengaja, bukan bug.
- Plumber-style dan AUTOTUNE-style adalah **adaptasi prinsip**, bukan sistem asli. Penjelasannya ada di docstring masing-masing file.
- Heuristik topologi di Windows belum diuji di semua laptop.
