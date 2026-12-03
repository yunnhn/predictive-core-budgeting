# Run V3 di laptop pilot (laptop-nandana)

Laptop ini menjalankan semua yang dijalankan anggota lain **plus** tiga eksperimen tambahan dari review V2.
Python, library dan dataset sudah terpasang. Hasil lama (paper V2) sudah dipindah ke `results/raw_v2/`.

| Config | Isi | Lama (perkiraan) | Komentar V2 |
| --- | --- | --- | --- |
| `e3_diag.yaml` | Cek penyebab sesi E2 lambat: split acuan sebelum/sesudah kalibrasi dan probe urutan terbalik, plus kondisi mesin (frekuensi, power plan, worker tertinggal, beban) | ±45 menit | [25] |
| `e1_v3.yaml` | Semua split, 5 ulangan (sama dengan anggota lain) | ±3 jam | [17] |
| `e3_threads.yaml` | Uji efek thread: n_p = 0 dan 1 dengan n_t = 2, 4, 8 (core sisa menganggur) + split penuh sebagai acuan | ±50 menit | [20] |
| `e2_v3_pilot.yaml` | E2 anggota lain + ablation grid-only, satu sesi, urutan acak | ±3,5–4 jam | [18], [19] |

Total ±8 jam, jadi bagi **dua malam**.

## Sebelum tiap malam

Colok charger, Best performance, pause Windows Update, tutup semua aplikasi (termasuk Claude Desktop, browser, WhatsApp), diamkan 2 menit, laptop terbuka di permukaan keras.
Jalankan dari folder `predictive-core-budgeting`.

## Malam 1 (±4,5 jam): diagnosa dulu, lalu E1, lalu uji thread

```
python scripts/env_record.py --machine laptop-nandana
python scripts/run_experiment.py --config configs/e3_diag.yaml --machine laptop-nandana && python scripts/run_experiment.py --config configs/e1_v3.yaml --machine laptop-nandana && python scripts/run_experiment.py --config configs/e3_threads.yaml --machine laptop-nandana
```

Paginya, cek hasil diagnosa:
```
python analysis/extra.py
```
Buka `results/processed/diag_refs.csv`. Kolom `ratio_to_A` di fase C dan E harus mendekati 1,0. Kalau turun jauh (misalnya 0,6), sesi memang melambat. Kolom `children`, `perf_pct`, `load_pct` dan `plugged` menunjukkan kemungkinan sebabnya. Kirim file itu ke Claude sebelum malam 2.

## Malam 2 (±4 jam): E2

```
python scripts/run_experiment.py --config configs/e2_v3_pilot.yaml --machine laptop-nandana
```

## Analisis (setelah semua selesai, termasuk file dari anggota lain di `results/raw/`)

```
python analysis/stats.py --raw results/raw --out results/processed
python analysis/extra.py --raw results/raw --out results/processed
python analysis/fig_e1.py --machine laptop-nandana
```

Angka paper V2 tetap bisa dibuat ulang dari `results/raw_v2/`:
`python analysis/stats.py --raw results/raw_v2 --out results/processed_v2`.
