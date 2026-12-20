# Hasil pemilihan model

Dibuat otomatis oleh `asah_ai/backtest.py`. Data: 666 deret, 52 minggu.

**Pemenang menurut aturan: DS: Prophet total + porsi**

**Dipasang di layanan: Poisson musiman** (berbeda dari pemenang aturan; alasannya ada di README, bagian Perbandingan model)

Aturan: WAPE mingguan terendah. Kalau rentang 95% selisihnya memuat nol, model paling sederhana yang dipilih.
Kalau masih seri, yang WAPE total periodenya terendah (dasar menghitung jumlah pesanan).

## Backtest utama (5 titik waktu, 12 minggu ke depan)

| Model | WAPE mingguan (%) | WAPE total periode (%) | Bias (%) | Selisih dari WAPE terendah, batas bawah | batas atas | Waktu (detik) |
|---|---|---|---|---|---|---|
| DS: Prophet total + porsi | 47,5 | 15,9 | -0,7 | 0,0 | 0,0 | 1,4 |
| DS: rata-rata 3 model + porsi | 47,6 | 16,0 | -0,5 | 0,0 | 0,1 | 1,6 |
| DS: SARIMA total + porsi | 47,6 | 15,9 | 0,6 | 0,0 | 0,2 | 0,7 |
| SBA + musim | 47,6 | 16,2 | -1,5 | 0,0 | 0,2 | 0,3 |
| Poisson musiman | 47,7 | 15,9 | 0,6 | 0,1 | 0,2 | 0,0 |
| LightGBM koreksi Poisson | 47,8 | 15,9 | 0,6 | 0,2 | 0,4 | 16,0 |
| DS: LightGBM total + porsi | 48,0 | 16,6 | -1,3 | 0,4 | 0,7 | 0,2 |
| LightGBM | 48,4 | 17,3 | -0,1 | 0,6 | 1,4 | 139,6 |
| Rata-rata 13 minggu | 49,2 | 20,1 | -0,5 | 1,5 | 2,1 | 0,0 |
| Rata-rata 4 minggu (baseline) | 51,8 | 27,4 | -2,7 | 3,8 | 4,8 | 0,0 |

## Awal musim ramai (2 Nov, 6 minggu)

| Model | WAPE mingguan (%) | WAPE total periode (%) | Bias (%) |
|---|---|---|---|
| DS: Prophet total + porsi | 43,2 | 18,8 | -4,0 |
| DS: rata-rata 3 model + porsi | 43,2 | 18,4 | -2,1 |
| DS: SARIMA total + porsi | 43,3 | 18,4 | -1,4 |
| Poisson musiman | 43,3 | 18,4 | -1,4 |
| DS: LightGBM total + porsi | 43,3 | 18,4 | -0,9 |
| LightGBM koreksi Poisson | 43,4 | 18,4 | -1,6 |
| SBA + musim | 43,5 | 18,8 | -2,8 |
| LightGBM | 43,9 | 19,9 | -3,4 |
| Rata-rata 13 minggu | 47,5 | 29,3 | -21,8 |
| Rata-rata 4 minggu (baseline) | 50,8 | 35,1 | -22,5 |

## Uji ketahanan (WAPE mingguan, %)

Data tiruan yang sengaja dibuat berbeda dari data penjualan. Satu simulasi per skenario, dan semuanya tetap memakai musim Nov-Mar.

| Model | Data penjualan | Penjualan lebih bergejolak | Tren naik/turun per ban | Musim berbeda tiap ban | Stok sering kosong | Rata-rata |
|---|---|---|---|---|---|---|
| DS: Prophet total + porsi | 47,5 | 66,1 | 49,4 | 49,8 | 57,9 | 54,2 |
| DS: rata-rata 3 model + porsi | 47,6 | 66,3 | 49,5 | 49,8 | 57,6 | 54,2 |
| DS: SARIMA total + porsi | 47,6 | 66,4 | 49,5 | 49,8 | 57,6 | 54,2 |
| SBA + musim | 47,6 | 66,3 | 48,2 | 48,9 | 57,5 | 53,7 |
| Poisson musiman | 47,7 | 66,4 | 47,6 | 49,7 | 57,6 | 53,8 |
| LightGBM koreksi Poisson | 47,8 | 66,7 | 48,9 | 49,7 | 57,6 | 54,1 |
| DS: LightGBM total + porsi | 48,0 | 66,4 | 49,8 | 49,7 | 57,6 | 54,3 |
| LightGBM | 48,4 | 66,7 | 49,2 | 49,7 | 58,5 | 54,5 |
| Rata-rata 13 minggu | 49,2 | 68,1 | 47,8 | 50,2 | 59,3 | 54,9 |
| Rata-rata 4 minggu (baseline) | 51,8 | 71,4 | 48,9 | 52,1 | 62,2 | 57,3 |

## Pengaruh asumsi musim (Poisson, semua minggu sama berat)

| Model | WAPE mingguan (%) | WAPE total periode (%) | Bias (%) |
|---|---|---|---|
| Nov-Mar (dipakai) | 47,7 | 15,9 | 0,6 |
| Okt-Mar | 49,0 | 17,0 | 4,4 |
| Nov-Apr | 47,7 | 15,9 | 0,0 |
| Tanpa musim | 50,1 | 20,0 | 10,0 |

## Penyetelan Poisson musiman

Setelan dipilih otomatis dengan menyembunyikan 8 minggu terakhir dari riwayat yang tersedia di setiap titik.

| Setelan | WAPE mingguan (%) | WAPE total periode (%) | Bias (%) |
|---|---|---|---|
| Dipilih otomatis per titik | 47,7 | 15,9 | 0,6 |
| Semua minggu sama berat (dipakai layanan) | 47,7 | 15,9 | 0,6 |
| Waktu paruh 26 minggu | 47,8 | 16,0 | 0,5 |
| Waktu paruh 13 minggu | 47,9 | 16,3 | 0,5 |
| Waktu paruh 6 minggu | 48,5 | 17,7 | 0,3 |
| Tanpa penyusutan ke rata-rata | 47,6 | 15,9 | 0,6 |

## Penyusutan pada produk baru

30% deret dipilih acak dan riwayatnya disembunyikan kecuali k minggu terakhir, lalu galatnya diukur pada deret itu saja.

| Uji | WAPE mingguan (%) | WAPE total periode (%) | Bias (%) |
|---|---|---|---|
| Riwayat 1 minggu, dengan penyusutan | 58,7 | 41,0 | -1,1 |
| Riwayat 1 minggu, tanpa penyusutan | 57,6 | 46,1 | 0,8 |
| Riwayat 2 minggu, dengan penyusutan | 52,1 | 31,5 | -1,2 |
| Riwayat 2 minggu, tanpa penyusutan | 51,0 | 33,1 | -0,2 |
| Riwayat 4 minggu, dengan penyusutan | 49,0 | 25,7 | 0,4 |
| Riwayat 4 minggu, tanpa penyusutan | 48,5 | 26,3 | 0,9 |
| Riwayat 8 minggu, dengan penyusutan | 46,7 | 20,2 | 0,5 |
| Riwayat 8 minggu, tanpa penyusutan | 46,4 | 20,3 | 0,7 |
| Riwayat 13 minggu, dengan penyusutan | 45,6 | 17,4 | -0,2 |
| Riwayat 13 minggu, tanpa penyusutan | 45,4 | 17,4 | -0,1 |

## Setelan terpilih per titik waktu

| Model | Minggu ke-24 | Minggu ke-28 | Minggu ke-32 | Minggu ke-36 | Minggu ke-40 |
|---|---|---|---|---|---|
| Rata-rata 4 minggu (baseline) | k=4 | k=4 | k=4 | k=4 | k=4 |
| Rata-rata 13 minggu | k=13 | k=13 | k=13 | k=13 | k=13 |
| Poisson musiman | waktu_paruh=None | waktu_paruh=None | waktu_paruh=None | waktu_paruh=None | waktu_paruh=None |
| SBA + musim | alfa=0.05 | alfa=0.05 | alfa=0.03 | alfa=0.05 | alfa=0.05 |
| LightGBM | daun=63, pohon=800 | daun=31, pohon=800 | daun=31, pohon=800 | daun=31, pohon=800 | daun=31, pohon=800 |
| LightGBM koreksi Poisson | sisa=True, daun=4, pohon=30 | sisa=True, daun=4, pohon=30 | sisa=True, daun=4, pohon=30 | sisa=True, daun=4, pohon=30 | sisa=True, daun=4, pohon=30 |
| DS: SARIMA total + porsi | algoritma=sarima | algoritma=sarima | algoritma=sarima | algoritma=sarima | algoritma=sarima |
| DS: Prophet total + porsi | algoritma=prophet | algoritma=prophet | algoritma=prophet | algoritma=prophet | algoritma=prophet |
| DS: LightGBM total + porsi | algoritma=lgbm | algoritma=lgbm | algoritma=lgbm | algoritma=lgbm | algoritma=lgbm |
| DS: rata-rata 3 model + porsi | algoritma=rata3 | algoritma=rata3 | algoritma=rata3 | algoritma=rata3 | algoritma=rata3 |

## Cakupan rentang 80% untuk model terpasang

| Kelompok | Sebelum kalibrasi (%) | Sesudah kalibrasi (%) |
|---|---|---|
| Laku < 2 per minggu | 94,7 | 81,0 |
| Laku >= 2 per minggu | 88,1 | 81,4 |

## Batasan

- Penjualan per minggu hampir acak murni: ragam kira-kira sama dengan rata-rata dan minggu ini tidak memberi
  petunjuk untuk minggu depan. Pada pola seperti ini model sederhana sulit dikalahkan. Kalau polanya berubah,
  jalankan ulang backtest ini.
- Riwayat baru 52 minggu. Musim ramai Nov-Mar ditentukan setelah melihat data dan baru terlihat satu siklus.
- Penjualan yang hilang karena stok kosong tidak tercatat di data.
