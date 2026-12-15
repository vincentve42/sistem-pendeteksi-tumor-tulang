# PANDUAN PENGGUNAAN BoneCancerDetection

### 1. Unduh Aplikasi
1. Buka file README.md, cari bagian Aplikasi
2. Pilih paket aplikasi sesuai dengan perangkat yang digunakan:
- CUDA (Nvdia): Gunakan paket ini apabila komputer memiliki GPU Nvdia yang mendukung CUDA
- CPU: Gunakan paket ini apabila komputer tidak memiliki GPU Nvdia yang mendukung CUDA
##### Catatan: Cukup pilih salah satu paket yang sesuai dengan perangkat yang digunakan.
3. Tunggu hingga proses pengunduhan selesai
4. Ekstrak file hasil unduhan

### 2. Menjalankan Aplikasi
1. Buka folder hasil ekstraksi
2. Cari dan jalankan aplikasi bernama BoneCancerDetection
3. Pada bagian 'Input Gambar X-Ray', klik tombol 'Browse...' 
4. Pilih file gambar X-ray tulang yang ingin dianalisis. Format file yang didukung: .jpg, .jpeg, .png, .bmp, .tif, .tiff, .webp
5. Setelah gambar berhasil diunggah, gambarakan muncul pada panel 'Gambar Asli'
6. Klik tombol 'Prediksi' untuk memulai prediksi
7. Tunggu hingga proses prediksi selesai. Waktu pemrosesan dapat berbeda bergantung pada spesifikasi perangkat yang digunakan.
8. Setelah proses selesai, hasil yang ditampilkan:
- Heatmap Grad-CAM: Visualisasi area pada gambar yang menjadi perhatian model ketika melakukan prediksi. Area yang ditandai dengan warna merah atau kuning menunjuukan bagian yang mendapat perhatian lebih besar dari model.
- Hasil Prediksi: Kelas hasil prediksi model, yaitu Normal, Benign, atau Malignant, beserta presentase skor untuk setiap kelas.

### 3. Menyimpan Heatmap dan Membaca Hasil
1. Klik tombol 'Simpan Heatmap' untuk menyimpan hasil heatmap.
2. Hasil prediksi ditampikan pada bagian 'Hasil Prediksi'. Kelas yang ditampilkan sebagai hasil utama merupakan kelas dengan skor prediksi tertinggi dari model. Heatmap Grad-CAM berfungsi sebagai visualisasi untuk membantu melihat bagian gambar yang paling diperhatikan model.


### Catatan Penting
- Headmap bukan penanda diagnosis dan tidak dapat digunakan sendiri untuk memastikan keberadaan tumor.
- Hasil aplikasi merupakan prediksi model berbasis AI, bukan diagnosis medis. 
- Jangan mengambil keputusan medis hanya berdasar hasil prediksi atau heatmap dari aplikasi ini. 
