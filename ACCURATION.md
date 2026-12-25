Evaluasi model dilakukan menggunakan data test yang terpisah dari proses pelatihan untuk mengukur kemampuan model dalam mengklasifikasikan citra sinar X ke dalam tiga kategori, yaitu normal, benign, dan malignant. 
Evaluasi mencakup confusion matrix untuk melihat ketepatan prediksi setiap kelas serta kurva Receiver Operating Characteristic (ROC) untuk mengukur kemampuan model dalam membedakan masing-masing kelas.

Confusion Matrix
Berdasarkan hasil pengujian terhadap 535 citra, model berhasil mengklasifikasikan 463 citra dengan benar dan menghasilkan akurasi keseluruhan sebesar 86,54%. Rincian hasil klasifikasi setiap kelas adalah sebagai berikut:

Normal: Dari 269 citra normal, sebanyak 238 citra berhasil diklasifikasikan dengan benar (88%). Sebanyak 29 citra salah diklasifikasikan sebagai benign dan 2 citra sebagai malignant.

Benign: Dari 217 citra benign, sebanyak 190 citra berhasil diklasifikasikan dengan benar (88%). Sebanyak 24 citra salah diklasifikasikan sebagai normal dan 3 citra sebagai malignant.

Malignant: Dari 49 citra malignant, sebanyak 35 citra berhasil diklasifikasikan dengan benar (71%). Sebanyak 3 citra salah diklasifikasikan sebagai normal dan 11 citra sebagai benign.

Hasil tersebut menunjukkan bahwa model memiliki kemampuan klasifikasi yang cukup baik pada kelas normal dan benign, masing-masing dengan tingkat keberhasilan 88%. Sementara itu, kelas malignant memperoleh tingkat keberhasilan 71%. Kesalahan klasifikasi terbesar pada kelas malignant terjadi ketika citra diprediksi sebagai benign, yaitu sebanyak 11 citra.

ROC Curve dan AUC
Evaluasi menggunakan kurva Receiver Operating Characteristic (ROC) dilakukan dengan pendekatan One-vs-Rest, yaitu mengukur kemampuan model dalam membedakan satu kelas terhadap gabungan kelas lainnya. Kinerja tersebut diukur menggunakan Area Under the Curve (AUC), dengan nilai yang semakin mendekati 1 menunjukkan kemampuan diskriminasi model yang semakin baik.
Berdasarkan hasil pengujian, diperoleh nilai AUC sebagai berikut:

Normal vs Rest: 0,936

Benign vs Rest: 0,926

Malignant vs Rest: 0,903

Ketiga kelas memperoleh nilai AUC di atas 0,90, yang menunjukkan bahwa model memiliki kemampuan diskriminasi yang baik dalam membedakan setiap kategori. Kelas normal memperoleh nilai AUC tertinggi sebesar 0,936, diikuti kelas benign sebesar 0,926 dan kelas malignant sebesar 0,903.
Garis diagonal putus-putus pada grafik menunjukkan garis acuan dengan kemampuan klasifikasi setara tebakan acak. Ketiga kurva ROC berada di atas garis tersebut, yang menunjukkan bahwa model memiliki kemampuan membedakan kelas lebih baik dibandingkan tebakan acak.

Berdasarkan hasil evaluasi, model memperoleh akurasi keseluruhan sebesar 86,54% dengan nilai AUC di atas 0,90 pada seluruh kelas. 
Model menunjukkan performa klasifikasi yang baik pada kelas normal dan benign, tetapi masih memiliki ruang peningkatan dalam mengidentifikasi kelas malignant. 
Hal ini terlihat dari tingkat keberhasilan klasifikasi kelas malignant sebesar 71%, dengan sebagian kesalahan prediksi terjadi karena citra malignant diklasifikasikan sebagai benign. 
Hasil evaluasi ini menunjukkan bahwa model memiliki kemampuan yang baik dalam membedakan ketiga kategori pada dataset pengujian, tetapi hasil prediksinya tetap memerlukan validasi lebih lanjut dan tidak dapat digunakan sebagai pengganti diagnosis tenaga medis.
