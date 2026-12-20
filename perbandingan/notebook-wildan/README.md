# Perbandingan dengan notebook-wildan

Pembanding: [`notebook-wildan`](https://github.com/muchammadwr/capstone-project-bejoban/tree/main/notebook-wildan)
di repo tim DS, yaitu LightGBM pooled dengan tiga model kuantil (P10, P50, P90). WAPE yang dilaporkan di sana 46,4%.

Datanya sama persis. SHA-256 keempat berkas di `data-clean/` repo DS identik dengan data yang dipakai layanan ini.

Semua angka di bawah dihitung di Google Colab dengan `eksperimen_wildan.py`. Log lengkapnya ada di
[`hasil_colab.txt`](hasil_colab.txt).

## Ringkasan

1. **Angka 46,4% berasal dari ramalan 1 minggu ke depan.** Fitur `lag_1`, `lag_2`, `roll_mean_4`, dan
   `roll_mean_8` di data uji dihitung dari penjualan aktual minggu sebelumnya. Layanan harus meramal 12 minggu
   sekaligus tanpa tahu penjualan aktual di tengah jalan, jadi angka ini tidak bisa dibandingkan langsung dengan
   backtest 12 minggu.
2. **Dengan cara uji yang sama (1 minggu ke depan), Poisson musiman lebih baik:** 45,4 lawan 46,4, dengan bias
   −0,2% lawan −19,2%.
3. **P50 adalah median.** Untuk ban yang laku kurang dari 1 per minggu, mediannya 0. Menebak 0 menurunkan WAPE
   mingguan tetapi membuat total kebutuhan kurang. Poisson musiman yang dipaksa menebak median juga "membaik" ke
   41,9 (1 minggu) dan 43,9 (12 minggu), tetapi biasnya menjadi −11%.
4. **Pada pemakaian yang sebenarnya (12 minggu, rekursif, 5 titik waktu), LightGBM P50 kalah dari Poisson
   musiman,** dan untuk total 12 minggu kalah juga dari rata-rata 4 minggu. Ramalannya turun tiap minggu karena
   median dimasukkan lagi sebagai lag, dari 82% penjualan aktual di minggu ke-1 sampai 63% di minggu ke-12.

## Cara uji 1: protokol notebook-wildan

Latih sampai minggu ke-39, lalu uji minggu ke-40 sampai 51. Setiap minggu diramal 1 minggu ke depan, dengan lag
dari data aktual.

| Model | WAPE | WAPE total | Bias | MAPE |
|---|---|---|---|---|
| Rata-rata 4 minggu bergulir (baseline notebook) | 49,87 | 8,59 | −5,39 | 55,44 |
| LightGBM P50 (notebook-wildan) | 46,38 | 20,00 | −19,20 | 55,05 |
| LightGBM, objektif Poisson (rata-rata) | 49,27 | 14,08 | −7,14 | 50,54 |
| **Poisson musiman** | **45,37** | 12,31 | **−0,21** | **50,11** |
| Poisson musiman, ditebak median | 41,92 | 18,01 | −10,92 | 54,19 |

Angka LightGBM P50 dan baseline sama persis dengan notebook (46,38 dan 49,87), jadi tiruannya setia. Cakupan
P10–P90 juga sama, 87,4%.

## Cara uji 2: protokol backtest layanan

Ada 5 titik waktu (minggu ke-24, 28, 32, 36, 40). Dari setiap titik diramal 12 minggu ke depan. LightGBM dilatih
ulang di setiap titik hanya dari data sebelum titik itu, lalu meramal secara rekursif seperti di notebook. Rentang
95% dihitung dengan bootstrap per produk terhadap Poisson musiman. Nilai positif berarti lebih buruk.

| Model | WAPE | WAPE total | Bias | MAPE | Rentang 95% selisih |
|---|---|---|---|---|---|
| **Poisson musiman** | **47,68** | **15,91** | **+0,56** | **51,49** | – |
| LightGBM P50 rekursif (notebook-wildan) | 50,02 | 33,38 | −27,24 | 57,40 | 0,84 sampai 3,53 |
| LightGBM P50 + cadangan per ring untuk deret nol | 50,48 | 33,82 | −26,72 | 57,39 | 1,43 sampai 3,96 |
| Rata-rata 4 minggu (baseline) | 51,76 | 27,37 | −2,66 | 56,70 | 3,61 sampai 4,64 |
| LightGBM objektif Poisson rekursif | 52,16 | 24,12 | −4,62 | 52,06 | 3,99 sampai 5,08 |
| *Poisson musiman, ditebak median (bukan kandidat)* | *43,90* | *22,25* | *−10,68* | *55,68* | *−4,86 sampai −2,96* |

Baris terakhir sengaja ditampilkan. Kalau hanya WAPE mingguan yang dilihat, model yang menebak median selalu
tampak menang, padahal jumlah pesanannya kurang. Karena itu WAPE perlu dibaca bersama bias dan WAPE total.

Rasio ramalan terhadap aktual per minggu ke depan, dirata-rata dari 5 titik:

| Minggu ke- | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM P50 | 0,82 | 0,83 | 0,80 | 0,78 | 0,75 | 0,77 | 0,71 | 0,70 | 0,67 | 0,69 | 0,63 | 0,63 |
| Poisson musiman | 0,98 | 1,02 | 1,01 | 1,00 | 0,99 | 1,03 | 1,01 | 1,01 | 0,98 | 1,04 | 1,00 | 1,00 |

Pada ramalan 12 minggu, 51% nilai P50 tepat 0. Berkas `prediksi_mingguan_ban.csv` di repo DS menunjukkan pola
yang sama: total ramalan turun dari 1.310 ban per minggu (14 Des 2026) ke 1.105 (1 Mar 2027), padahal rata-rata
musim hujan di data 1.412 ban per minggu.

## Catatan tentang data

Seperti yang ditulis di README notebook-wildan, pola mingguan di data ini hasil simulasi. Pemeriksaan di Colab
mendukungnya:

- Data mentah di `raw-data/` hanya berisi total terjual per barang, tanpa tanggal dan tanpa cabang.
- Total penjualan semua ban hampir tetap: sekitar 1.410 per minggu di musim hujan dan 1.125 di musim kemarau.
  Koefisien variasinya hanya 3,7% dan 2,6%.
- Rasio musim hujan terhadap kemarau 1,256. Ini tangga yang rata, bukan pola musim yang naik turun.
- Setelah musim dikeluarkan, ragam dibagi rata-rata sama dengan 0,975, sedangkan Poisson murni bernilai 1.
  Autokorelasi lag-1 rata-rata −0,02.

Akibatnya:

- Kalau laju setiap deret diketahui persis, ditaksir dari seluruh 52 minggu termasuk minggu uji, WAPE 12 minggu
  masih sekitar 46,7. Tidak ada model yang bisa jauh di bawah angka ini pada data ini.
- Poisson musiman cocok karena bentuk datanya memang Poisson dengan pengali musim. Hasil ini belum membuktikan
  hal yang sama untuk penjualan toko yang sebenarnya. Perbandingan perlu diulang setelah aplikasi mengumpulkan
  data asli.

## Menjalankan ulang

```bash
cd ai
uv sync
uv run python -u ../perbandingan/notebook-wildan/eksperimen_wildan.py /path/ke/data-clean
```

`/path/ke/data-clean` adalah folder `data-clean/` dari repo DS. Di Colab CPU seluruhnya selesai kurang dari satu
menit.
