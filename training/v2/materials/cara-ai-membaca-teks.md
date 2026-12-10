# Velnex Learning Material: Cara AI Membaca Teks

**Status:** materi pembelajaran dari pengguna; belum menjadi bukti bahwa model telah mempelajarinya.

## Tujuan

Memahami alur dasar model bahasa: tokenisasi, prediksi token berikutnya, pemisahan data, dan evaluasi yang jujur.

## 1. Tokenisasi

Dengan aturan sederhana bahwa setiap kata dan tanda baca menjadi satu token:

`Saya suka belajar AI, tapi sulit.`

Hasil: `Saya | suka | belajar | AI | , | tapi | sulit | .` — 8 token.

Tokenizer nyata tidak harus memakai satu token per kata. Tokenizer subword memecah teks menjadi unit yang sering muncul. Karena itu, 100 kata tidak selalu menjadi 100 token; jumlahnya bergantung pada tokenizer dan teks.

## 2. Prediksi token berikutnya

Model bahasa memprediksi distribusi token berikutnya berdasarkan konteks. Contoh pelengkapan:
- "Ibu kota Indonesia adalah ..." → "Jakarta" (jawaban mengikuti konteks dan pengetahuan yang tersedia).
- "Hasil dari 2 + 3 × 4 adalah ..." → "14" (perkalian dikerjakan sebelum penjumlahan).
- "Jika hujan turun, jalan akan ..." → "basah" (kelanjutan bahasa yang lazim).

Kelancaran bahasa tidak sama dengan kebenaran. Kalimat tentang cuaca dapat dilengkapi lewat pola bahasa; pertanyaan fakta memerlukan pengetahuan; matematika memerlukan aturan dan perhitungan. Fakta yang berubah harus diperiksa terhadap sumber mutakhir. Data lama dapat menghasilkan jawaban usang.

## 3. Data latih, validasi, dan uji

Contoh pembagian 1.000 contoh:
- 800 data latih: memperbarui bobot model.
- 100 data validasi: memantau proses dan memilih konfigurasi.
- 100 data uji: evaluasi akhir yang tidak dipakai untuk pelatihan atau pemilihan model.

Normalisasi dapat mengungkap duplikat yang berbeda format. Contoh:
- "Berapa 5 x 6?" → "30"
- "berapa 5x6 ?" → "30"

Keduanya setara secara makna dan sebaiknya tidak tersebar ke split berbeda. Soal uji yang sudah muncul di data latih tidak mengukur generalisasi karena model mungkin hanya menghafalnya.

## 4. Evaluasi dan ketidakpastian

Jika model menjawab benar 45 dari 60 soal:
`45 / 60 × 100% = 75%`.

Untuk pertanyaan prediksi masa depan seperti jumlah penduduk pada 2030, model sebaiknya menyatakan ketidakpastian dan menjelaskan keterbatasan, bukan mengarang angka pasti.

Contoh penalaran deduktif:
1. Semua buku di rak A berwarna merah. Buku B berada di rak A. Maka, berdasarkan premis, buku B berwarna merah.
2. Semua bilangan genap habis dibagi 2. Bilangan 14 genap. Maka 14 habis dibagi 2.
3. Semua kendaraan dalam himpunan X memiliki roda. Objek Y adalah anggota himpunan X. Maka, berdasarkan premis, objek Y memiliki roda.

Penting: dari "jika saklar ditekan maka lampu menyala" dan "lampu tidak menyala", kita tidak dapat menyimpulkan secara pasti bahwa saklar tidak ditekan; lampu mungkin rusak. Ini menghindari kekeliruan membalik implikasi.

## 5. Hafalan dan generalisasi

Model yang menghafal cenderung berhasil pada contoh yang sama atau sangat mirip dengan data latih. Model yang mempelajari pola dapat menerapkan aturan pada contoh baru. Uji generalisasi harus memakai pertanyaan baru yang tidak bocor ke data latih, tetapi menguji konsep yang sama.

## 6. Prinsip kualitas data

Data latihan harus benar, beragam, tidak duplikat, memiliki sumber dan status verifikasi, serta dipisahkan dari data evaluasi. Jawaban yang tidak pasti harus ditandai, bukan dipaksakan menjadi fakta.

## Catatan penggunaan

Materi ini disimpan sebagai bahan kurikulum dan referensi untuk menyusun contoh terverifikasi. Materi ini **belum** otomatis dimasukkan ke dataset training v2 dan **belum** melatih checkpoint Velnex. Pipeline v2 membutuhkan sedikitnya 2.000 contoh JSONL yang ditinjau dan memenuhi distribusi kategori serta aturan verifikasi.
