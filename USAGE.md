# PANDUAN PENGGUNAAN DAN COMMAND LINE: Sistem Pendeteksi Tumor Tulang (BoneCancerDetection)
1. Persiapan Lingkungan dan Dataset
   1. Buka terminal, seperti: CommandPrompt/PowerShell di windows atau terminal di Linux/MacOS
   2. Clone repository dari GitHub dan masuk ke folder proyek:
       git clone https://github.com/vincentve42/sistem-pendeteksi-tumor-tulang.git
       cd sistem-pendeteksi-tumor-tulang
   3. Buat dan aktifkan virtual environment Python:
      - Windows:
      python -m venv .venv
      .venv\Scripts\Activate.ps1
      - Linux/MacOS:
      python -m venv .venv
      source .venv/bin/activate
   4. Pasang seluruh pustaka yang diperlukan:
      pip install -r requirements.txt
   5. Jalankan skrip persiapan dataset, sesuaikan dengan argumen/flag jika ada dengan mengecek:
      python prepare_btxrd.py
2. Training Model
   1. Jalankan skrip pelatihan model melalui terminal:
      python train.py
   2. Jika ingin menyesuaikan parameter pelatihan (seperti jumlah epoch, batch size, atau lokasi dataset), cek opsi yang tersedia dahulu dengan perintah
      python train.py --help
   3. Tunggu hingga proses pelatihan selesai. Lama waktu pemrosesan dapat berbeda bergantung pada spesifikasi perangkat (CPU atau GPU NVIDIA) yang digunakan.
   4. Setelah selesai, pastikan file bobot/checkpoint model sudah tersimpan di folder output yang ditentukan.
3. Evaluasi Model
   1. Jalankan skrip evaluasi untuk menguji performa model terhadap data uji/validasi:
      python evaluate.py
   2. Cek opsi argumen tambahan (seperti path file model atau dataset uji) bila diperlukan:
      python evaluate.py --help
   3. Setelah proses selesai, periksa hasil evaluasi yang ditampilkan di terminal atau disimpan pada folder output.
4. Testing dan Prediksi via Command Line
   1. Untuk menguji prediksi gambar X-ray tulang langsung dari terminal, jalankan:
      python predict.py
   2. Cek opsi input gambar dan path model yang didukung dengan:
      python predict.py --help
   3. Format gambar X-ray yang didukung (umum): .jpg, .jpeg, .png, .bmp, .tif, .tiff, .webp.
5. Menjalankan Aplikasi (Desktop / GUI)
   1. Buka file README.md, lalu cari bagian Aplikasi.
   2. Pilih paket aplikasi sesuai dengan perangkat yang digunakan:
      - CUDA (NVIDIA): Gunakan paket ini apabila komputer memiliki GPU NVIDIA yang mendukung CUDA.
      - CPU: Gunakan paket ini apabila komputer tidak memiliki GPU NVIDIA yang mendukung CUDA.
   3. Tunggu hingga proses pengunduhan selesai, lalu ekstrak file hasil unduhan.
   4. Buka folder hasil ekstraksi, cari dan jalankan aplikasi bernama BoneCancerDetection.
   5. Pada bagian Input Gambar X-Ray, klik tombol Browse... dan pilih file gambar X-ray tulang yang ingin dianalisis (.jpg, .jpeg, .png, .bmp, .tif, .tiff, .webp).
   6. Setelah gambar berhasil diunggah, gambar akan muncul pada panel Gambar Asli.
   7. Klik tombol Prediksi untuk memulai prediksi dan tunggu hingga proses selesai. Waktu pemrosesan dapat berbeda bergantung pada spesifikasi perangkat yang digunakan.
   8. Setelah proses selesai, hasil yang ditampilkan meliputi:
      - Heatmap Grad-CAM: Visualisasi area pada gambar yang menjadi perhatian model ketika melakukan prediksi. Area yang ditandai dengan warna merah atau kuning menunjukkan bagian yang mendapat perhatian lebih besar dari model.
      - Hasil Prediksi: Kelas hasil prediksi model, yaitu Normal, Benign, atau Malignant, beserta persentase skor untuk setiap kelas.
6. Menyimpan Heatmap dan Membaca Hasil
   1. Klik tombol Simpan Heatmap untuk menyimpan hasil heatmap ke perangkat.
   2. Hasil prediksi ditampilkan pada bagian Hasil Prediksi. Kelas yang ditampilkan sebagai hasil utama merupakan kelas dengan skor prediksi tertinggi dari model.
   3. Heatmap Grad-CAM berfungsi sebagai visualisasi untuk membantu melihat bagian gambar yang paling diperhatikan model.
   
