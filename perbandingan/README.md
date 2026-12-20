# Perbandingan dengan model tim DS

Semua model diuji dengan cara yang sama dengan pemakaian di layanan: dari 5 titik waktu (minggu ke-24, 28, 32,
36, 40), diramal 12 minggu ke depan hanya dari data sebelum titik itu. Datanya `data-clean/` dari repo DS.

| Model | WAPE mingguan | WAPE total 12 minggu | Bias | Rincian |
|---|---|---|---|---|
| Metode DS `model_output`: Prophet total + porsi | 47,5 | 15,9 | −0,7% | [`ai/laporan/`](../ai/laporan/hasil_backtest.md) |
| **Poisson musiman (layanan)** | **47,7** | **15,9** | **+0,6%** | [`ai/README.md`](../ai/README.md) |
| Dayat: LightGBM global Tweedie | 49,1 | 20,2 | −6,4% | [`notebook-dayat/`](notebook-dayat/) |
| Dayat: hibrida Prophet + Croston | 49,6 | 18,6 | +3,6% | [`notebook-dayat/`](notebook-dayat/) |
| Dayat: Croston/SBA | 49,7 | 21,2 | −9,5% | [`notebook-dayat/`](notebook-dayat/) |
| Wildan: LightGBM pooled P50 | 50,0 | 33,4 | −27,2% | [`notebook-wildan/`](notebook-wildan/) |
| Rata-rata 4 minggu (baseline) | 51,8 | 27,4 | −2,7% | – |
| Batas kira-kira di data ini (laju sebenarnya diketahui) | ≈46,7 | ≈12,1 | – | [`notebook-wildan/`](notebook-wildan/) |

Notebook `model_prediksi_stok_hybrid-v2` (Dayat) hanya meramal 1 minggu ke depan. Dengan protokolnya sendiri,
hasilnya 46,3 dan Poisson musiman 42,6 (lihat [`notebook-dayat/`](notebook-dayat/)).

## Kesimpulan

- Poisson musiman dan metode top-down DS seimbang. Selisih WAPE mingguannya 0,17 poin, dan WAPE totalnya sama.
  Poisson dipakai di layanan karena lebih tahan ketika tren tiap ban berbeda (47,6 lawan 49,4 pada uji
  ketahanan), bisa langsung menangani produk baru, dan memberi rentang dari sebarannya sendiri. Alasannya
  ditulis di `ai/README.md`.
- Model DS lain lebih buruk dengan selisih yang meyakinkan. Untuk total 12 minggu, yang dipakai menghitung
  jumlah pesanan, selisihnya 2,7 sampai 17,5 poin.
- **WAPE mingguan perlu dibaca bersama bias.** Model yang sering meramal terlalu rendah (median, atau SBA dengan
  koreksi berlebih) tampak bagus di WAPE mingguan tetapi membuat pesanan kurang.
- Pola mingguan di data ini hasil simulasi (lihat [`notebook-wildan/`](notebook-wildan/)). Perbandingan perlu
  diulang setelah aplikasi mengumpulkan penjualan asli.
