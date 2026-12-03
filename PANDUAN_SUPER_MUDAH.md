# Panduan Super Mudah (Windows, Intel maupun AMD)

Ikuti **satu per satu, berurutan**. Jangan loncat. Kalau bingung atau ada tulisan merah/`Error`, **berhenti dan screenshot**, kirim ke grup.

---

## Yang perlu disiapkan
- Laptop + **charger** (harus dicolok terus).
- Internet (mengunduh ±200 MB data dari GDrive + bahan Python).
- Ruang kosong di disk C minimal **3 GB**.
- Waktu kosong **±6 jam** (boleh dibagi 2 hari). Selama itu laptop **tidak boleh dipakai**.
- File **predictive-core-budgeting_v3.zip** dan link GDrive **data_organamnist_v3.zip** dari Nandana.

---

## BAGIAN 1 — Install Python (sekali saja, ±10 menit)

1. Buka browser, ke **python.org/downloads/windows**
2. Cari tulisan **Python 3.12.x** (angka x bebas). Di bawahnya klik **Download Windows installer (64-bit)**.
3. Buka file yang terunduh.
4. ⚠️ **PENTING:** di jendela pertama, di bagian bawah, **centang kotak "Add python.exe to PATH"**.
5. Klik **Install Now**. Tunggu sampai selesai, klik **Close**.
6. Cek: tekan tombol **Windows** di keyboard, ketik `cmd`, tekan **Enter**. Muncul jendela hitam.
7. Di jendela hitam itu ketik:
   ```
   python --version
   ```
   lalu **Enter**. Harus muncul tulisan `Python 3.12....` ✅
   Kalau muncul tulisan lain / error → screenshot, kirim ke grup.
8. Tutup jendela hitam.

---

## BAGIAN 2 — Taruh file kode (±2 menit)

1. Klik kanan file **predictive-core-budgeting_v3.zip** → **Extract All...**
2. Di kotak tujuan, hapus isinya, ketik: `C:\FP` → klik **Extract**.
3. Sekarang ada folder **C:\FP\predictive-core-budgeting**. Buka folder itu.
4. Klik **address bar** di atas (tulisan `C:\FP\predictive-core-budgeting`), hapus, ketik `cmd`, tekan **Enter**.
5. Muncul jendela hitam yang diawali tulisan:
   `C:\FP\predictive-core-budgeting>`
   ✅ Semua perintah di bawah diketik **di jendela ini**.

**Cara memasukkan perintah:** copy perintah dari panduan ini → klik di jendela hitam → tekan **Ctrl + V** (atau klik kanan) → tekan **Enter**.

**Cara tahu perintah sudah selesai:** muncul lagi tulisan `C:\FP\predictive-core-budgeting>` di baris paling bawah dan kamu bisa mengetik lagi.

---

## BAGIAN 3 — Install bahan-bahan (sekali saja, ±5–15 menit)

Masukkan perintah ini, tunggu sampai selesai:
```
pip install -r requirements.txt
```
Akan muncul banyak tulisan berjalan. Itu normal. Tunggu sampai selesai.
Tulisan kuning `WARNING` boleh diabaikan. Tulisan merah `ERROR` → screenshot ke grup.

---

## BAGIAN 4 — Taruh data dari GDrive (sekali saja, ±10 menit)

**Langkah 4.1 — Download**
1. Buka link GDrive dari Nandana, klik file **data_organamnist_v3.zip**.
2. Klik tombol **Download** (panah ke bawah) di kanan atas. Kalau muncul "Google Drive can't scan this file for viruses", klik **Download anyway**.
3. Tunggu selesai. File ada di folder **Downloads** (±191 MB).

**Langkah 4.2 — Ekstrak ke tempat yang benar** ⚠️ paling penting
1. Klik kanan **data_organamnist_v3.zip** → **Extract All...**
2. Di kotak tujuan, **hapus semua tulisannya**, ketik persis: `C:\FP\predictive-core-budgeting`
3. Klik **Extract**, tunggu 1–3 menit. Kalau ditanya *Replace or skip*, pilih **Replace**.

**Langkah 4.3 — Cek folder**
Buka `C:\FP\predictive-core-budgeting\datasets`. Harus ada:
```
datasets
├── organamnist.npz
└── organamnist_224_jpeg
    └── train_12800      ← isinya 000000.jpg ... 012799.jpg + labels.npy
```
Kalau jadi `datasets\datasets\...` atau ada folder `data_organamnist_v3` di tengah → salah tempat. Hapus hasil ekstrak itu, ulangi Langkah 4.2.

**Langkah 4.4 — Tes data terbaca**
Di jendela hitam (BAGIAN 2 langkah 3–5), ketik:
```
python data/prepare.py --dataset organamnist --subset 12800
```
✅ Benar kalau dalam beberapa detik muncul:
```
train 28x28: 12800 images ready
train 224x224 JPEG -> datasets\organamnist_224_jpeg	rain_12800
```
❌ Kalau muncul `Downloading` atau `Automatic download failed` → file tidak di tempat yang benar. Screenshot, kirim ke grup.

---

## BAGIAN 5 — Atur laptop biar tidak tidur (sekali saja)

1. Tekan tombol **Windows**, ketik `Control Panel`, Enter.
2. Klik **Hardware and Sound** → **Power Options** → **Choose what closing the lid does** (di kiri).
3. Di kolom **Plugged in**, ubah semuanya menjadi **Do nothing**. Klik **Save changes**.
4. Tekan tombol **Windows**, ketik `Power, sleep`, Enter. Di bagian **When plugged in**, ubah **Sleep** dan **Turn off screen** menjadi **Never**.
5. Masih di Settings → **Power mode** → pilih **Best performance**.

---

## BAGIAN 6 — Sebelum mulai run (setiap kali mau run)

- ✅ Charger **dicolok**.
- ✅ Tutup **semua** aplikasi lain: browser, WhatsApp Desktop, Zoom, Spotify, game, Google Drive/OneDrive.
  (Lihat pojok kanan bawah dekat jam; klik kanan ikon aplikasi → Exit/Quit.)
- ✅ Diamkan laptop 2 menit.

---

## BAGIAN 7 — RUN! 🚀

**Namamu** (pakai persis seperti ini, huruf kecil semua):
- Azra → `laptop-azra`
- Farras → `laptop-farras`
- Kasih → `laptop-kasih`

Di perintah bawah, ganti `laptop-NAMA` dengan namamu di atas.

### Langkah 7.1 — Catat data laptop (10 detik)
```
python scripts/env_record.py --machine laptop-NAMA
```
📸 **Screenshot hasilnya, kirim ke grup, lalu TUNGGU Nandana bilang "oke lanjut".**

### Langkah 7.2 — Eksperimen pertama (±3 jam)
```
python scripts/run_experiment.py --config configs/e1_v3.yaml --machine laptop-NAMA
```
- Tulisan akan muncul pelan-pelan. Itu normal.
- **Jangan tutup jendela hitam. Jangan pakai laptop. Jangan cabut charger.**
- Selesai kalau muncul lagi `C:\FP\predictive-core-budgeting>`.

### Langkah 7.3 — Eksperimen kedua (±3 jam)
Boleh langsung, atau besoknya (ulangi BAGIAN 6 dulu, lalu buka jendela hitam seperti BAGIAN 2 langkah 3–5).
```
python scripts/run_experiment.py --config configs/e2_v3.yaml --machine laptop-NAMA
```
Sama: jangan dipakai, tunggu sampai selesai.

---

## BAGIAN 8 — Kirim hasil ke Nandana

1. Buka folder **C:\FP\predictive-core-budgeting\results**.
2. Klik kanan folder **raw** → **Send to** → **Compressed (zipped) folder**.
3. Kirim file **raw.zip** ke Nandana, plus tulis:
   - merek & tipe laptop (contoh: ASUS Vivobook, AMD Ryzen 5 5600H),
   - tanggal dan jam mulai run,
   - ada gangguan atau tidak.

🎉 **Selesai!**

---

## Kalau ada masalah

| Masalah | Yang dilakukan |
| --- | --- |
| Muncul tulisan `Error` / `Traceback` | Screenshot jendela hitam, kirim ke grup. **Jangan diulang dulu.** |
| `'python' is not recognized` | Python belum dicentang PATH. Install ulang Python, **centang "Add python.exe to PATH"**. |
| Laptop tertidur / mati / charger lepas di tengah run | Catat jamnya, kabari grup. **Jangan diulang sendiri.** |
| Sudah lebih dari 6 jam belum selesai | Kabari grup, **jangan ditutup**. |
| Tidak sengaja menutup jendela hitam | Kabari grup. |

> Pakai Mac? Bilang ke Nandana, langkahnya sedikit berbeda.
