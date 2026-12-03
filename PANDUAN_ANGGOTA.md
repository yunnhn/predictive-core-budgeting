# Panduan menjalankan eksperimen V3 (untuk tiap anggota)

Arahan dosen (asistensi 3 Des): metode kita diuji di **banyak jenis CPU**, jadi setiap laptop anggota dibutuhkan.
Setiap anggota menjalankan **E1** (coba semua pembagian core, 5 ulangan) dan **E2** (metode kita vs pembanding).
Waktu total sekitar **6 jam** per laptop: E1 ±3 jam, E2 ±3 jam. Boleh dijalankan di dua hari berbeda.
Selama berjalan, laptop **tidak boleh dipakai** sama sekali.

## A. Persiapan (sekali saja)

1. **Install Python 3.10–3.12** (python.org). Saat install di Windows, centang *Add Python to PATH*.
2. **Ambil kode** dari Nandana (file zip `predictive-core-budgeting_v3.zip`, atau link GitHub kalau sudah ada).
   Ekstrak ke folder yang path-nya tidak terlalu panjang, misalnya `C:\FP\predictive-core-budgeting`.
3. Buka terminal **di dalam folder itu**:
   - Windows: buka folder di File Explorer, klik address bar, ketik `cmd`, Enter.
   - Mac: Terminal, lalu `cd ` (spasi), seret folder ke jendela Terminal, Enter.
4. Install library (beberapa menit):
   - Windows: `pip install -r requirements.txt`
   - Mac: `pip3 install -r requirements.txt`
5. Siapkan data: unduh **data_organamnist_v3.zip** (±191 MB) dari GDrive Nandana, ekstrak ke folder
   `predictive-core-budgeting` (hasilnya `datasets/organamnist.npz` dan `datasets/organamnist_224_jpeg/train_12800/`),
   lalu cek dengan `python data/prepare.py --dataset organamnist --subset 12800`. Harus selesai dalam beberapa detik
   tanpa mengunduh apa pun.

> Di Mac, ganti semua `python` dengan `python3`.

## B. Sebelum setiap run

- **Colok charger** (wajib, jangan pakai baterai).
- Mode daya tertinggi:
  - Windows: Settings → System → Power → Power mode → **Best performance**.
  - Mac: System Settings → Battery → matikan *Low Power Mode*.
- Matikan sleep saat dicolok. Windows: Control Panel → Power Options → *closing the lid* = **Do nothing**.
  Mac: jalankan run dengan `caffeinate -i` di depan perintah (lihat langkah C).
- **Tutup semua aplikasi lain** (browser, WhatsApp Desktop, Zoom, game, OneDrive/Google Drive sync).
- Diamkan laptop 2 menit sebelum mulai.

## C. Langkah run

Ganti `laptop-NAMA` dengan nama kamu, misalnya `laptop-azra`, `laptop-farras`, `laptop-kasih`.
Pakai nama yang **sama persis** di semua langkah.

| No | Perintah | Lama |
| --- | --- | --- |
| 1 | `python scripts/env_record.py --machine laptop-NAMA` | 10 detik |
| 2 | `python scripts/run_experiment.py --config configs/e1_v3.yaml --machine laptop-NAMA` | ±3 jam |
| 3 | `python scripts/run_experiment.py --config configs/e2_v3.yaml --machine laptop-NAMA` | ±3 jam |

- Langkah 3 **harus setelah** langkah 2 selesai (E2 memakai hasil E1 laptop yang sama).
- Di Mac, tambahkan `caffeinate -i` di depan langkah 2 dan 3, contoh:
  `caffeinate -i python3 scripts/run_experiment.py --config configs/e1_v3.yaml --machine laptop-NAMA`

**Cek langkah 1 sebelum lanjut.** Foto/screenshot output-nya dan kirim ke grup. Angka `physical=` harus sama dengan
jumlah core fisik laptopmu:
- Windows: Task Manager → Performance → CPU → *Cores*.
- Mac: Apple menu → About This Mac → System Report → Hardware → *Total Number of Cores*.
Kalau beda, kabari Nandana dulu.

**Run selesai** kalau terminal kembali ke prompt tanpa tulisan `Error`/`Traceback`.

## D. Yang dikirim ke Nandana

1. Seluruh isi folder `results/raw/` (file `.jsonl`), **dizip**. Jangan mengedit file di dalamnya.
2. Screenshot output langkah 1.
3. Catatan singkat: tipe laptop, tanggal & jam run, dan apakah ada gangguan.

## E. Kalau ada masalah

- **Error di terminal:** screenshot 20 baris terakhir, kirim ke grup. Jangan ulang dulu.
- **Laptop sempat tidur, baterai lepas, atau dipakai** di tengah run: catat jamnya dan kabari. Jangan langsung mengulang,
  karena hasil lama ikut tersimpan di file yang sama dan datanya bisa dobel.
- **Terlalu lama** (lebih dari 2× perkiraan): kabari, jangan dimatikan dulu.
