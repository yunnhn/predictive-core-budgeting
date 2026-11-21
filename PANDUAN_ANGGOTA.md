# Panduan menjalankan eksperimen (untuk tiap anggota)

Setiap anggota menjalankan **E1** dan **E2** di laptopnya sendiri, lalu mengirim log hasilnya ke Nandana.
Paper (Bab III-B) memakai 4 laptop + 1 sesi Kaggle, jadi setiap laptop dibutuhkan.
Total waktu sekitar **3–5 jam** per laptop. Selama berjalan, laptop tidak boleh dipakai untuk pekerjaan berat.

## Sebelum mulai

- Colok charger dan pilih mode daya **Best performance**.
- Matikan sleep saat dicolok, dan atur *closing the lid* ke **Do nothing** (Control Panel → Power Options).
- Tutup aplikasi lain (browser, game, Zoom, sinkronisasi cloud).
- Butuh sekitar 3 GB ruang disk kosong.

## Langkah

Ganti `laptop-NAMA` dengan nama kamu, misalnya `laptop-azra`. Pakai nama yang **sama** di semua langkah.

| No | Perintah | Lama |
| --- | --- | --- |
| 1 | `pip install -r requirements.txt` | beberapa menit |
| 2 | `python data/prepare.py --dataset organamnist --subset 12800` | 10–40 menit (unduh 1,8 GB) |
| 3 | `python scripts/env_record.py --machine laptop-NAMA` | 10 detik |
| 4 | `python scripts/run_experiment.py --config configs/e1_sweep.yaml --machine laptop-NAMA` | sekitar 2 jam |
| 5 | `python scripts/run_experiment.py --config configs/e2_methods.yaml --machine laptop-NAMA` | 1–3 jam |

Semua perintah dijalankan dari dalam folder `predictive-core-budgeting`.

**Kalau langkah 2 gagal** ("Automatic download failed"): unduh manual
`https://zenodo.org/records/10519652/files/organamnist_224.npz?download=1`,
simpan sebagai `datasets/organamnist_224.npz`, lalu jalankan langkah 2 lagi.

**Cek langkah 3:** angka `physical=` harus sama dengan jumlah core fisik laptopmu
(lihat Task Manager → Performance → CPU → *Cores*). Kalau beda, kabari Nandana sebelum lanjut.

## Yang dikirim ke Nandana

Seluruh isi folder `results/raw/` (file `.jsonl`), dizip. Jangan mengedit file di dalamnya.

## Kalau ada masalah

- Laptop sempat tidur atau dipakai berat di tengah run: catat jamnya dan kabari. Run yang terganggu cukup diulang.
- Error di terminal: kirim tangkapan layar 20 baris terakhirnya.
- Perintah yang terhenti bisa dijalankan ulang, tetapi hasil lama ikut tersimpan di file yang sama. Kabari dulu sebelum mengulang supaya datanya tidak dobel.
