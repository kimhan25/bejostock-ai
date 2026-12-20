# Perbandingan dengan notebook Dayat

Dua notebook Dayat dibandingkan dengan Poisson musiman:

| Notebook | Isi | Hasil yang dilaporkan notebook |
|---|---|---|
| `prediksi_stok.ipynb` (versi data 52 minggu) | Croston/SBA, LightGBM global Tweedie (direct multi-horizon), Prophet per deret. Model final: hibrida, yaitu Prophet untuk segmen smooth, Croston untuk intermittent, LightGBM untuk deret tanpa riwayat. | Backtest 2 titik × 12 minggu. WAPE mingguan 48,7, WAPE total 12 minggu 17,6. |
| `model_prediksi_stok_hybrid-v2.ipynb` | Segmentasi SBC, lalu pencampuran tetap: smooth = 0,6 Prophet + 0,4 LightGBM, lainnya = 0,7 LightGBM + 0,3 SBA. | Uji 2 minggu terakhir, ramal 1 minggu ke depan. WAPE 46,4, baseline 47,2. |

Notebook-nya tidak disalin ke repo ini. Skrip di folder ini menjalankan sel kode notebook apa adanya. Yang
diganti hanya folder data, dan untuk uji 5 titik, daftar titik asal backtest. Setelah itu hasilnya diukur
dengan metrik yang sama dengan backtest layanan.

Log lengkap: [`hasil_colab_dayat.txt`](hasil_colab_dayat.txt) dan
[`hasil_colab_hybrid_v2.txt`](hasil_colab_hybrid_v2.txt). Semuanya dijalankan di Google Colab.

## Hasil: ramal 12 minggu ke depan

Titik waktu backtest layanan adalah minggu ke-24, 28, 32, 36, dan 40. Rentang 95% dihitung dengan bootstrap
per produk terhadap Poisson musiman; nilai positif berarti lebih buruk.

| Model | WAPE | WAPE total 12 minggu | Bias | Galat total toko per minggu | Rentang 95% selisih |
|---|---|---|---|---|---|
| **Poisson musiman** | **47,68** | **15,91** | **+0,56** | **2,24** | – |
| Dayat: LightGBM global Tweedie | 49,08 | 20,18 | −6,42 | 6,96 | 0,82 sampai 2,02 |
| Dayat: hibrida Prophet + Croston (final) | 49,61 | 18,55 | +3,63 | 5,87 | 1,60 sampai 2,26 |
| Dayat: Croston/SBA | 49,72 | 21,18 | −9,50 | 9,50 | 1,58 sampai 2,62 |
| Rata-rata 4 minggu (baseline) | 51,76 | 27,37 | −2,66 | 5,05 | 3,61 sampai 4,64 |

Dengan konfigurasi asli notebook (titik 28 dan 40), urutannya sama: Poisson 47,10, hibrida 48,79, Croston 48,82,
LightGBM 49,07, baseline 51,41. Angka hibrida, Croston, LightGBM, dan baseline di konfigurasi ini sama dengan
yang dilaporkan notebook.

Per segmen Dayat, 5 titik (mingguan / total 12 minggu):

| Model | Smooth | Intermittent |
|---|---|---|
| Hibrida Dayat | 37,07 / 14,26 | 106,73 / 37,92 |
| LightGBM Dayat | 36,74 / 15,98 | 105,44 / 39,44 |
| Poisson musiman | **34,92 / 11,57** | 105,82 / **35,32** |

Cakupan rentang 80%: hibrida Dayat 81,6%. Poisson q10–q90 tanpa kalibrasi 92,9%. Di layanan, ekor rentang
Poisson dikalibrasi sehingga cakupannya sekitar 81% (lihat `ai/laporan/hasil_backtest.md`).

## Hasil: hybrid-v2 dengan protokolnya sendiri

Notebook ini hanya meramal 1 minggu ke depan, jadi tidak bisa diuji 12 minggu. Dengan protokolnya sendiri
(latih sampai minggu ke-49, uji minggu ke-50 dan 51 dengan lag dari data aktual):

| Model | WAPE | Bias |
|---|---|---|
| MA-4 bergulir (baseline notebook) | 47,18 | −5,35 |
| SBA alfa 0,15 | 47,31 | −24,72 |
| LightGBM global | 48,94 | −1,28 |
| Hibrida blending (final) | 46,34 | −9,08 |
| **Poisson musiman** | **42,59** | −5,28 |

Uji 2 minggu sangat dipengaruhi kebetulan. Pada jendela 2 minggu lain (minggu ke-28 sampai 51), WAPE Poisson
1 minggu ke depan berkisar 42,2 sampai 50,4, dan selalu lebih baik dari MA-4.

## Catatan untuk perbaikan

Notebook `prediksi_stok.ipynb`:

- **Musim hujan diset Oktober–Maret.** Di data, Oktober termasuk musim sepi (sekitar 1.106 ban per minggu,
  sedangkan November–Maret sekitar 1.410). Akibatnya Prophet kelebihan 5–12% di minggu yang memuat Oktober.
  November–Maret lebih sesuai dengan data.
- **Croston meramal datar tanpa musim,** sehingga kurang sampai 15% saat masuk musim hujan. Mengalikannya dengan
  faktor musim menutup selisih ini.
- **Alfa Croston dan jenis tren Prophet dipilih dari periode uji itu sendiri.** Notebook sudah menyebut ini
  membuat hasilnya sedikit optimistis. Memilihnya dari minggu-minggu sebelum titik uji menghilangkan masalah itu.
- **Deret yang tidak pernah laku diberi ramalan positif oleh LightGBM** (WAPE 148 di segmen ini).
- **Kelebihan yang patut ditiru:** backtest 12 minggu dari beberapa titik, evaluasi per segmen dan per horizon,
  uji produk baru, dan rentang 80% yang cakupannya tepat.

Notebook hybrid-v2:

- **Hanya meramal minggu depan,** sedangkan kontrak API meminta `horizon_minggu` = 12.
- **Uji 2 minggu terlalu pendek** untuk membedakan model (lihat kisaran di atas).
- **SBA memakai `p_eff = max(p_hat, nol_di_akhir + 1)`,** sehingga ramalannya kurang 25%.
- **Bobot pencampuran 0,6/0,4 dan 0,7/0,3 tidak diuji.**
- **Segmen SBC dihitung dari seluruh data,** termasuk minggu uji.

## Menjalankan ulang

```bash
cd ai
uv sync
# notebook prediksi_stok.ipynb, konfigurasi asli lalu 5 titik
uv run python -u ../perbandingan/notebook-dayat/eksperimen_dayat.py /path/prediksi_stok.ipynb /path/ke/data-clean
uv run python -u ../perbandingan/notebook-dayat/eksperimen_dayat.py /path/prediksi_stok.ipynb /path/ke/data-clean 24,28,32,36,40
# notebook hybrid-v2
uv run python -u ../perbandingan/notebook-dayat/eksperimen_hybrid_v2.py /path/model_prediksi_stok_hybrid-v2.ipynb /path/ke/data-clean
```

Prophet butuh `MPLBACKEND=Agg` di Colab; skrip sudah mengaturnya sendiri.
