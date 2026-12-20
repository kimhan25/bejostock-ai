# BejoStock AI: model prediksi penjualan dan pembandingnya

Repo ini berisi model prediksi penjualan mingguan ban untuk aplikasi BejoStock (Bejo Ban, cabang BTU dan KRG),
beserta perbandingannya dengan model dari tim Data Science capstone A26-CS233.

| Folder | Isi |
|---|---|
| [`ai/`](ai/) | Layanan FastAPI dan model Poisson musiman, backtest semua kandidat, tes. Penjelasan lengkap di [`ai/README.md`](ai/README.md). |
| [`ai/laporan/`](ai/laporan/) | Hasil backtest terakhir: 10 kandidat, 5 titik waktu × 12 minggu. |
| [`perbandingan/`](perbandingan/) | Ringkasan perbandingan dengan semua model tim DS. |
| [`perbandingan/notebook-wildan/`](perbandingan/notebook-wildan/) | LightGBM pooled kuantil (Wildan): skrip, hasil, catatan data. |
| [`perbandingan/notebook-dayat/`](perbandingan/notebook-dayat/) | Hibrida Croston/SBA + Prophet + LightGBM dan hybrid-v2 (Dayat): skrip dan hasil. |

## Data

Data tidak disimpan di repo ini. Gunakan folder `data-clean/` dari repo DS
[`muchammadwr/capstone-project-bejoban`](https://github.com/muchammadwr/capstone-project-bejoban/tree/main/data-clean).
Keempat berkasnya identik (SHA-256 sama) dengan data yang dipakai di sini.

## Menjalankan backtest

```bash
cd ai
uv sync
uv run pytest -q
uv run python -m asah_ai.backtest --data /path/ke/data-clean --keluar laporan
```

Backtest lengkap butuh 5 sampai 11 menit di CPU. Semua angka di repo ini dihasilkan di Google Colab.
