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

## Batasan

- Sudut dibaca langsung di citra. Pada kamera yang sangat miring, sudut di citra berbeda dari sudut di dial. Metode klasik untuk jarum detik sudah mengoreksinya lewat harmonik di regresi, tetapi bacaan jarum jam dan menit belum.
- Jarum detik pada sub-dial belum didukung.
- Model belum diuji pada foto jam asli. Itu langkah berikutnya, bersama dataset publik.
