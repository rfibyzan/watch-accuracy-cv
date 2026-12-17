# Pengukuran Akurasi Jam Tangan Analog

Aplikasi ini mengukur seberapa tepat jam tangan analog dibandingkan dengan waktu NTP, yaitu waktu internet yang bersumber dari jam atomik. Anda merekam jam dengan HP di samping layar laptop, lalu mengunggah videonya.

Hasilnya dua angka:

- Selisih, misalnya +12,4 detik: jam lebih cepat 12,4 detik dari NTP saat direkam. Cukup satu rekaman 1 menit.
- Laju, misalnya +6,2 s/d: jam bertambah cepat 6,2 detik per hari. Perlu dua rekaman berjarak beberapa jam.

Ini prototipe tahap pertama untuk proyek capstone. Pengujian sejauh ini memakai video sintetis dan rekaman layar, belum memakai kamera HP dan jam asli.

## Instalasi

Perlu Windows, Python 3.12, dan koneksi internet. Jalankan di folder proyek:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run src/app.py
```

Browser akan membuka `http://localhost:8501`. Tekan Ctrl+C di terminal untuk menutup aplikasi.

## Mencoba tanpa jam

Buat dua video jam sintetis. Keduanya menggambarkan jam yang sama, berlaju +8 s/d, dengan jarak 6 jam:

```powershell
.venv\Scripts\python tools/synthetic_watch.py --out data/samples/pagi.mp4 --rate 8
.venv\Scripts\python tools/synthetic_watch.py --out data/samples/siang.mp4 --rate 8 --after-hours 6
```

Unggah keduanya satu per satu di halaman Ukur dan simpan dengan nama jam yang sama. Halaman Hasil akan menampilkan laju sekitar +8,0 s/d.

## Mengukur jam asli

1. Di laptop yang menjalankan aplikasi, buka halaman Kode Waktu, lalu tekan Layar penuh. Jangan membukanya di perangkat lain, karena koreksi NTP dihitung untuk jam laptop itu. Pola kotak di layar memuat waktu NTP dan berganti 10 kali per detik.
2. Letakkan jam di samping pola itu, dengan angka 12 kira-kira di atas.
3. Pasang HP pada penyangga dan rekam jam beserta polanya selama 1 menit, dengan setelan 1080p 30 fps.
4. Unggah videonya di halaman Ukur. Periksa apakah lingkaran mengikuti tepi dial dan garisnya mengarah ke angka 12, lalu tekan Ukur jam ini.
5. Isi nama jam dan simpan sesi.
6. Ulangi 6 sampai 12 jam kemudian, lalu buka halaman Hasil.

Halaman Ukur juga bisa merekam langsung dari kamera laptop. Pada mode ini laptop mencatat waktu NTP tiap frame, jadi pola di layar tidak diperlukan.

## Memeriksa ketelitian dengan kamera HP

Halaman Kode Waktu bisa menampilkan jam simulasi dengan laju yang Anda tentukan. Rekam layar itu dengan HP, tunggu minimal 30 menit, lalu rekam lagi. Laju di halaman Hasil harus mendekati laju yang Anda isi, dan selisihnya bisa dicocokkan dengan angka di bawah jam simulasi.

## Cara kerja

```mermaid
flowchart LR
    NTP[Server NTP] --> Layar[Kode waktu di layar laptop]
    Layar --> Video[Video HP]
    Jam[Jam analog] --> Video
    Video --> Waktu[Waktu NTP tiap frame]
    Video --> Jarum[Sudut jarum detik]
    Waktu --> Regresi[Regresi linear]
    Jarum --> Regresi
    Regresi --> Selisih[Selisih per sesi]
    Selisih -->|dua sesi| Laju[Laju s/d]
```

Waktu acuan ikut terekam di dalam video, sehingga hasilnya tidak bergantung pada jam di HP. Video slow-mo juga bisa dipakai.

Satu rekaman pendek tidak cukup untuk menghitung laju. Dalam satu menit, jam berlaju +5 s/d hanya bergeser 0,0035 detik. Dalam 6 jam pergeserannya 1,25 detik, dan itu mudah diukur.

## Ketelitian

Pengujian dengan laju yang sudah diketahui:

| Uji | Laju asli | Hasil ukur |
|---|---|---|
| Video sintetis, dua sesi berjarak 6 jam | +5 s/d | +5,0 ± 0,6 s/d |
| Rekaman layar jam simulasi, dua sesi berjarak 17 menit | +240 s/d | +239,6 ± 13,7 s/d |

Ketidakpastian laju (2 sigma) mengecil saat jarak rekaman bertambah:

| Rekaman | Ketidakpastian laju |
|---|---|
| Satu rekaman 1 menit | sekitar ±40 sampai ±50 s/d |
| Dua rekaman berjarak 3 jam | ±1,3 s/d |
| Dua rekaman berjarak 6 jam | ±0,6 s/d |
| Dua rekaman berjarak 12 jam | ±0,3 s/d |

Angka untuk dua rekaman mengasumsikan galat selisih 0,05 detik per rekaman. Asumsi ini masih harus diperiksa dengan kamera HP.

## Batasan

- Jam harus memiliki jarum detik di tengah dial. Jarum detik kecil di sub-dial belum didukung.
- Tanpa model AI, aplikasi hanya membaca jarum detik, jadi selisih yang tampil selalu antara -30 dan +30 detik.
- Tanpa model AI, jarak dua rekaman sebaiknya tidak lebih dari 12 jam. Di atas itu, pergeseran lebih dari 30 detik tidak bisa dibedakan.
- Jam mekanikal terbaca 0,05 sampai 0,1 detik lebih lambat karena jarumnya melompat per detak. Nilainya sama di tiap rekaman, jadi lajunya tetap benar.
- Laju jam mekanikal berubah menurut posisi dan sisa tenaga pegas. Simpan jam pada posisi yang sama di antara dua rekaman.
- Jika HP atau jam bergeser selama rekaman, hasilnya bisa salah. Aplikasi menampilkan peringatan saat mendeteksinya.
- Video tanpa kode waktu hanya menghasilkan perkiraan laju menurut jam kamera.

## Menjalankan test

```powershell
.venv\Scripts\python -m pytest -q
```

Test membuat video sintetisnya sendiri dan tidak memakai internet. Prosesnya sekitar 8 menit.

## Model AI keypoint (opsional)

Model YOLO-pose menandai pusat jam, arah angka 12, dan ujung jarum jam, menit, dan detik. Aplikasi memakainya untuk menemukan dial pada posisi dan putaran apa pun, serta membaca jarum jam dan menit sehingga selisih di atas 30 detik ikut terukur. Jarum detik tetap dilacak dengan metode klasik karena lebih teliti.

Letakkan file `watch_keypoints.onnx` di folder `models/`. Tanpa file itu, aplikasi berjalan seperti biasa. Dataset sintetis, konversi dataset publik, training di Colab, dan evaluasi dijelaskan di [docs/ai_keypoints.md](docs/ai_keypoints.md).

## Rencana berikutnya

LED pada ESP32 yang tersinkron NTP akan menggantikan kode waktu di layar, sehingga pengukuran tidak lagi memerlukan laptop di samping jam. Sumber waktu baru cukup mengikuti interface `TimeReference` di `src/reference/base.py`. Tahap setelahnya mencakup ring light, koneksi BLE, dan aplikasi mobile dengan riwayat pengukuran di cloud.
