# Model AI keypoint jam

Dokumen ini menjelaskan bagian AI: model YOLO-pose yang menemukan jam di citra dan menandai lima titik penting. Model ini melengkapi metode klasik, tidak menggantikannya.

## Pembagian tugas AI dan metode klasik

| Tugas | Sebelumnya | Sekarang |
|---|---|---|
| Menemukan dial | HoughCircles, gagal jika dial tidak bulat jelas | Model AI, lalu tepi dial dihaluskan secara klasik |
| Arah angka 12 | Indeks jam, hanya jika 12 kira-kira di atas (±15°) | Model AI di sudut berapa pun, lalu dirapatkan ke indeks jam |
| Jarum detik | Pelacak gerak klasik | Tetap klasik, karena galatnya di bawah 0,1 derajat |
| Jarum jam dan menit | Tidak dibaca | Model AI untuk sudut kasar, jarum menit dirapatkan secara klasik |

Membaca jarum jam dan menit menghapus batas lama. Dulu selisih hanya terbaca dalam rentang ±30 detik dan jarak dua sesi paling lama 12 jam. Sekarang jarum detik memberi bagian halus, jarum menit memberi kelipatan menitnya. Selisih lengkap hanya dipakai jika bacaan jarum menit berada dalam 20 detik dari kelipatan menit yang dipilih. Jika tidak, aplikasi kembali ke cara lama. Untuk laju, selisih lengkap baru dipakai jika jarak dua sesi lebih dari 12 jam.

Model ini opsional. Tanpa file `models/watch_keypoints.onnx`, aplikasi berjalan seperti sebelumnya. Lokasi model juga bisa diatur lewat variabel lingkungan `WATCH_KEYPOINT_MODEL`. Model dibaca oleh OpenCV (`cv2.dnn`), jadi aplikasi tidak memerlukan PyTorch.

## Keypoint

Satu kelas objek (`watch`, kotak casing) dengan lima keypoint:

| Indeks | Nama | Arti |
|---|---|---|
| 0 | center | poros jarum |
| 1 | twelve | titik pada arah angka 12, 0,9 kali radius dial |
| 2 | hour | ujung jarum jam |
| 3 | minute | ujung jarum menit |
| 4 | second | ujung jarum detik (visibilitas 0 jika jam tidak punya jarum detik) |

Waktu dibaca dari sudut jarum relatif terhadap arah 12. Jarum menit memberi menit dan detik dalam satu jam, lalu jarum jam dibulatkan ke jam terdekat setelah dikurangi kontribusi menit.

## Data

### Sintetis (`ai/synth.py`)

Label dihitung dari geometri gambar, jadi selalu tepat. Variasi yang diacak:

- dial terang atau gelap, warna, efek sunburst
- indeks: bar, titik, angka Arab, angka Romawi, campuran, atau tanpa indeks; tanda 12 ganda atau segitiga
- jarum: garis, sword, baton, leaf, dengan atau tanpa lume; jarum detik dengan pemberat ekor; 7% tanpa jarum detik
- logo, jendela tanggal, tali jam, casing logam dengan gradasi
- bayangan jarum dan bayangan jam di latar
- posisi dan ukuran di citra, rotasi (70% dalam ±35°, sisanya bebas), kemiringan kamera hingga 35°
- pantulan kaca, kecerahan, white balance, blur, motion blur, noise, kompresi JPEG
- latar acak, atau foto latar sendiri lewat `--backgrounds`

Flip horizontal dimatikan saat training, karena jam yang dicerminkan berputar terbalik.

### Dataset publik

| Dataset | Isi | Lisensi | Status |
|---|---|---|---|
| [WatchHands](https://universe.roboflow.com/crashdebug/watchhands) (Roboflow Universe) | 169 citra jam tangan, kotak jarum hour/minute/second | CC BY 4.0 | bisa dipakai, sebutkan sumber |
| [Analog-Clock-Reader](https://universe.roboflow.com/huy-v4lfd/analog-clock-reader-uv0hp) (Roboflow Universe) | 237 citra, titik pusat, angka 12, ujung jarum jam dan menit | CC BY 4.0 | bisa dipakai, sebutkan sumber |
| [It's About Time](https://charigyang.github.io/abouttime) (Yang dkk., CVPR 2022) | 4.472 citra jam dari COCO, OpenImages, film The Clock, label jam:menit | repositori tanpa lisensi | hanya untuk pembanding di laporan, jangan disebarkan |

Server Roboflow tidak bisa diakses dari lingkungan pengembangan ini, jadi kedua dataset Roboflow belum diunduh dan nama kelasnya belum diperiksa langsung. Notebook Colab mencetak `data.yaml` setiap dataset supaya pemetaannya bisa dicek sebelum konversi.

`ai/convert.py` mengubah ekspor Roboflow format YOLO ke format proyek ini:

- kotak kecil di sekitar sebuah titik menjadi keypoint di pusat kotak
- kotak yang membungkus satu jarum utuh menjadi dua titik: poros di sudut kotak yang sama untuk semua jarum, ujung jarum di sudut seberangnya
- keypoint yang tidak ada di dataset diberi visibilitas 0, sehingga tidak ikut dihitung dalam loss

## Cara menjalankan

Training sebaiknya di Google Colab dengan GPU: buka `ai/train_colab.ipynb`. Langkah yang sama dari terminal:

```powershell
pip install ultralytics onnx onnxslim
python -m ai.make_dataset --out data/keypoints/synth --count 10000 --workers 4
python -m ai.train --data data/keypoints/synth/dataset.yaml --epochs 100 --device 0
python -m ai.evaluate --data data/keypoints/synth --model models/watch_keypoints.onnx --classical
```

Ultralytics berlisensi AGPL-3.0. Untuk tugas akhir ini aman, tetapi perlu disebutkan. Paket ini tidak masuk `requirements.txt`, karena aplikasi hanya membaca file ONNX.

## Evaluasi

`ai/evaluate.py` mengukur, untuk tiap citra validasi:

- galat pusat, sebagai pecahan radius dial
- galat arah 12 dan arah tiap jarum, dalam derajat di citra
- galat waktu jam:menit hasil baca model, dalam menit
- pembanding: deteksi dial klasik (HoughCircles dan indeks jam), dengan galat arah 12 dihitung untuk semua citra dan untuk citra yang angka 12-nya dalam ±15° dari atas

Untuk membaca selisih lengkap, galat jarum menit harus di bawah sekitar 2 derajat (20 detik). Aplikasi membaca 9 frame: model memberi sudut kasar jarum jam dan menit (median 9 frame), lalu sudut jarum menit dirapatkan pada median ke-9 frame itu. Di citra median, jarum detik hilang karena terus berputar, sedangkan jarum menit hampir diam.

### Hasil uji latih singkat

Model `yolo11n-pose`, 3.600 citra sintetis 416 px, 12 epoch di CPU (sekitar 75 menit). Ini hanya uji jalannya alur, bukan model akhir. Diuji pada 300 citra sintetis baru (seed lain, tidak dipakai saat training):

| Ukuran | Model AI | Klasik (Hough + indeks) |
|---|---|---|
| Jam terdeteksi | 100% | 96,3% |
| Galat pusat, median (pecahan radius) | 0,12 | 0,05 |
| Galat arah 12, median, semua putaran | 15,0° | 26,3° |
| Galat arah 12, median, angka 12 dalam ±15° dari atas | 7,8° | 4,9° |
| Galat jarum jam, median | 11,0° | tidak dibaca |
| Galat jarum menit, median | 8,8° | tidak dibaca |
| Galat jarum detik, median | 7,1° | (pelacak gerak, di video) |
| Jam:menit tepat dalam 1 menit | 14% | tidak dibaca |

Jarum menit dari model lalu dirapatkan secara klasik (`refine_hand`). Jika pusat dial dan arah 12 tepat, perapatan ini menurunkan galat jarum menit dari median 8,2° menjadi 0,18°, dan 89% bacaan masuk dalam 2° (150 citra uji). Dengan pusat dan arah 12 dari model 12 epoch ini, hasilnya baru 19% dalam 2°, karena galat pusat dan arah 12 model masih besar.

Kesimpulan sementara:

1. Alurnya sudah jalan dari data sintetis sampai ONNX di aplikasi.
2. Model AI sudah lebih baik dari metode klasik untuk menemukan jam pada putaran bebas, tetapi kalah teliti saat angka 12 di atas. Karena itu arah 12 dari model selalu dirapatkan ke indeks jam.
3. Untuk membaca selisih lengkap, galat pusat dan arah 12 harus turun jauh. Langkahnya: training di GPU (100 epoch, 10.000+ citra, 640 px), menambah data publik, lalu menguji pada foto jam asli.

Karena itu selisih lengkap dari AI hanya dipakai untuk laju bila jarak dua sesi lebih dari 12 jam, disertai peringatan. Di bawah 12 jam, laju tetap dihitung dari jarum detik saja.

### Hasil training GPU (`watchhands_v1`)

Model `yolo11n-pose`, 640 px, 80 epoch di GPU Colab, data campuran citra sintetis dan WatchHands (119 foto latih, 25 validasi, 25 uji). File ekspornya `watch_keypoints_watchhands_v1.onnx` (11 MB), dipakai dengan nama `models/watch_keypoints.onnx`. mAP50-95 pose pada set validasi naik dari 0,31 (epoch 1) ke 0,976 (epoch 75), lalu mendatar sampai epoch 80. Inferensi lewat `cv2.dnn` sekitar 37 ms per frame 1280×720 di CPU laptop.

Uji pada 300 citra sintetis baru dan 25 foto jam asli WatchHands yang tidak dipakai saat training:

| Ukuran | Sintetis, v1 | Sintetis, klasik | WatchHands, v1 | WatchHands, klasik |
|---|---|---|---|---|
| Jam terdeteksi | 100% | 99,7% | 96% | 92% |
| Galat pusat, median (pecahan radius) | 0,041 | 0,057 | 0,059 | 0,198 |
| Galat arah 12, median, semua putaran | 3,2° | 24,7° | tidak berlabel | tidak berlabel |
| Galat arah 12, median, angka 12 dalam ±15° dari atas | 2,8° | 2,9° | tidak berlabel | tidak berlabel |
| Galat arah 12 setelah dirapatkan ke indeks, median | 1,6° | | | |
| Galat jarum jam, median | 3,2° | tidak dibaca | 9,0° | tidak dibaca |
| Galat jarum menit, median | 3,0° | tidak dibaca | 5,9° | tidak dibaca |
| Galat jarum menit, p90 | 8,4° | | 141° | |
| Galat jarum menit setelah dirapatkan, median | 1,6° | | 3,8° | |
| Jarum menit dirapatkan dalam 2° | 59% | | 7 dari 15 | |
| Jam:menit tepat dalam 1 menit | 55% | tidak dibaca | | |
| Jam:menit tepat dalam 5 menit | 90% | tidak dibaca | | |

Dibanding model uji CPU, galat pusat turun dari 0,12 ke 0,041 dan galat arah 12 dari 15° ke 3,2°. Pada foto asli, mediannya sudah dekat dengan hasil sintetis, tetapi ekornya panjang: 3 dari 22 foto meleset 148–177° pada jarum menit. Model kadang menukar jarum atau membaca ekor jarum sebagai ujungnya. Pemeriksaan selisih lengkap (bacaan menit harus dalam 20 detik dari kelipatan menit) hanya menolak sekitar sepertiga bacaan seperti ini, karena bacaan yang salah acak tetap jatuh dalam ±20 detik dengan peluang 40/60. Bacaan yang lolos membuat selisih lengkap salah beberapa menit. Karena itu selisih lengkap tetap hanya dipakai untuk laju bila jarak dua sesi lebih dari 12 jam, disertai peringatan. Angka WatchHands berasal dari 25 foto saja, jadi masih kasar.

### Perbaikan pencocokan dial setelah memakai model asli

Model v1 diuji juga pada video sintetis `tools/synthetic_watch.py`. Hasilnya, laju dua sesi terbaca 29,5 s/d, padahal yang diatur +5 s/d. Ada dua penyebab di `dial_from_keypoints`:

1. Radius dial dihitung dari jarak titik 12 ke pusat. Pada video itu, indeks angka 12 sama dengan indeks jam lain, sehingga model menaruh titik 12 di dekat poros. Radius jadi 67 px (seharusnya 258 px) dan arah 12 meleset 38–46°, di luar jangkauan perapatan ke indeks.
2. Galat pusat model sekitar 0,04 r sudah cukup untuk membuat perapatan tepi tersangkut pada lingkaran yang mencampur tepi dial dan tepi luar casing.

Perbaikannya:

- Radius awal diambil dari kotak casing. Titik 12 hanya dipakai untuk arah, dan hanya jika jaraknya dari pusat antara 0,75 dan 1,25 kali jarak yang diharapkan. Jika tidak, arah 12 dianggap kira-kira di atas, sama seperti metode klasik.
- Tepi dial dirapatkan dari dua titik awal: pusat model dan lingkaran Hough di dalam kotak casing. Hasil yang dipakai adalah lingkaran dengan tepi paling tegas tepat di garisnya. Lingkaran campuran melewati celah di antara dua tepi, sehingga nilainya lebih rendah (19–20 berbanding 24–27 pada video uji).

Setelah perbaikan, video uji terbaca sama dengan metode klasik: selisih 9,925 detik dan laju dua sesi +5 s/d. Test `test_real_model_two_sessions_error_below_one_second_per_day` memeriksanya setiap kali file model ada. Pada 40 pola noise, pusat model yang digeser 0,04–0,05 r masih berakhir pada tepi casing (r 8% terlalu besar) pada 1 pola. Ambiguitas tepi dial dan tepi casing ini juga ada pada metode klasik.

## Batasan

- Sudut dibaca langsung di citra. Pada kamera yang sangat miring, sudut di citra berbeda dari sudut di dial. Metode klasik untuk jarum detik sudah mengoreksinya lewat harmonik di regresi, tetapi bacaan jarum jam dan menit belum.
- Jarum detik pada sub-dial belum didukung.
- Model baru diuji pada 25 foto jam asli. Uji pada video jam tangan asli yang direkam dengan aplikasi ini belum dilakukan.
- Video sintetis menggambar jarum jam dan menit dalam UTC, sedangkan aplikasi menganggap jam menunjukkan waktu lokal laptop. Dengan model aktif, video contoh menampilkan selisih lengkap sekitar 5 jam di laptop WIB (−7 jam dalam putaran 12 jam). Selisih halus dan laju tidak terpengaruh.
