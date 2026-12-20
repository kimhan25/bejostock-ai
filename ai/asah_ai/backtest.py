"""Mengadu semua kandidat model dan menulis laporan.

Jalankan: uv run python -m asah_ai.backtest --data ../data --keluar laporan
"""
import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

from .data import Panel, baca_panel
from .info_model import BERKAS as BERKAS_INFO
from .model import BULAN_RAMAI, KANDIDAT, faktor_musim, pilih_setelan, poisson_musiman

HORIZON = 12
TITIK_UTAMA = (24, 28, 32, 36, 40)  # minggu ke- saat prediksi dibuat, masing-masing 12 minggu ke depan
TITIK_MUSIM = 46                    # 2 Nov 2026: musim ramai baru mulai, sisa 6 minggu
WIB = timezone(timedelta(hours=7))


def metrik(aktual, prediksi):
    jumlah = aktual.sum()
    return {
        "wape": 100 * np.abs(aktual - prediksi).sum() / jumlah,
        "wape_total": 100 * np.abs(aktual.sum(1) - prediksi.sum(1)).sum() / jumlah,
        "bias": 100 * (prediksi.sum() / jumlah - 1),
        # MAPE tidak terdefinisi untuk minggu tanpa penjualan, jadi hanya dihitung pada minggu yang laku.
        "mape": 100 * (np.abs(aktual - prediksi)[aktual > 0] / aktual[aktual > 0]).mean(),
    }


def selisih_bootstrap(pasangan, produk, ulang=2000):
    """Rentang 95% selisih WAPE (model B - model A). Produk yang diacak, bukan baris."""
    _, grup = np.unique(produk, return_inverse=True)
    galat_a, galat_b, jual = (np.bincount(grup, sum(f(a, x, z).sum(1) for a, x, z in pasangan)) for f in (
        lambda a, x, z: np.abs(a - x), lambda a, x, z: np.abs(a - z), lambda a, x, z: a))
    pilih = np.random.default_rng(0).integers(0, len(jual), (ulang, len(jual)))
    selisih = 100 * (galat_b - galat_a)[pilih].sum(1) / jual[pilih].sum(1)
    return tuple(np.percentile(selisih, [2.5, 97.5]))


def uji(panel: Panel, titik, nama_model=KANDIDAT):
    """Prediksi semua model di setiap titik. Setelan dipilih ulang hanya dari riwayat sebelum titik itu."""
    hasil = {}
    for nama in nama_model:
        mulai, prediksi, setelan = time.time(), [], []
        for o in titik:
            y, m, depan = panel.y[:, :o], panel.minggu[:o], panel.minggu[o:o + HORIZON]
            s = pilih_setelan(nama, y, m, panel.atribut)
            prediksi.append(KANDIDAT[nama][0](y, m, depan, panel.atribut, **s))
            setelan.append(s)
        hasil[nama] = {"prediksi": prediksi, "setelan": setelan, "detik": time.time() - mulai}
    return hasil


def tabel_skor(panel, titik, hasil):
    aktual = [panel.y[:, o:o + HORIZON] for o in titik]
    baris = {n: pd.DataFrame([metrik(a, p) for a, p in zip(aktual, h["prediksi"])]).mean() for n, h in hasil.items()}
    tabel = pd.DataFrame(baris).T
    terbaik = tabel.wape.idxmin()
    for n, h in hasil.items():
        rentang = selisih_bootstrap(list(zip(aktual, hasil[terbaik]["prediksi"], h["prediksi"])), panel.produk)
        tabel.loc[n, ["ci_bawah", "ci_atas"]] = rentang
    tabel["detik"] = [h["detik"] for h in hasil.values()]
    return tabel.sort_values("wape")


# Model yang dipasang di layanan. Bisa berbeda dari pemenang aturan; alasannya ditulis di README (Perbandingan model).
MODEL_TERPASANG = "Poisson musiman"


def tentukan_pemenang(tabel):
    """WAPE terendah; kalau selisihnya tidak meyakinkan (rentang 95% memuat 0), pilih yang paling sederhana.

    Kalau masih seri, pilih WAPE total periode terendah, karena jumlah pesanan dihitung dari total kebutuhan
    beberapa minggu, bukan dari minggu per minggu.
    """
    seri = tabel[tabel.ci_bawah <= 0]
    tingkat = pd.Series({n: KANDIDAT[n][2] for n in seri.index})
    return seri.loc[tingkat[tingkat == tingkat.min()].index].wape_total.idxmin()


def skenario(panel: Panel, benih=0):
    """Data tiruan yang sengaja menyimpang dari data penjualan, untuk menguji ketahanan model."""
    rng = np.random.default_rng(benih)
    s, _ = faktor_musim(panel.y, panel.minggu, panel.minggu[:1])
    laju = (panel.y.sum(1) / s.sum())[:, None] * s[None]
    n, t = laju.shape
    boros = np.maximum(laju, 1e-9) / 1.5  # ragam = 2,5 x rata-rata
    tren = np.exp(np.cumsum(rng.normal(0, 0.08, (n, t)), axis=1))
    musim_sendiri = np.where(s > 1, np.exp(rng.normal(0, 0.3, (n, 1))), 1.0)
    ada_stok = np.ones((n, t))
    for i, j in zip(*np.nonzero(rng.random((n, t)) < 0.035)):
        ada_stok[i, j:j + 3] = 0
    return {
        "Penjualan lebih bergejolak": rng.negative_binomial(boros, boros / (boros + laju + 1e-12)),
        "Tren naik/turun per ban": rng.poisson(laju * tren),
        "Musim berbeda tiap ban": rng.poisson(laju * musim_sendiri),
        "Stok sering kosong": rng.poisson(laju) * ada_stok,
    }


def rentang(prediksi, ekor):
    return poisson.ppf(ekor, prediksi), poisson.ppf(1 - ekor, prediksi)


def cakupan(aktual, prediksi, ekor):
    bawah, atas = rentang(prediksi, ekor)
    return 100 * ((aktual >= bawah) & (aktual <= atas)).mean()


def uji_rentang(panel, titik, hasil_model, nama):
    """Cakupan rentang sebelum dan sesudah kalibrasi.

    Ekor dikalibrasi dari 8 minggu terakhir sebelum titik, terpisah untuk ban laris dan jarang laku:
    satu ekor untuk semua membuat rentang ban laris terlalu sempit.
    """
    baris, pilihan = [], np.arange(0.02, 0.31, 0.01)
    for o, p, s in zip(titik, hasil_model["prediksi"], hasil_model["setelan"]):
        y, m, v = panel.y[:, :o], panel.minggu[:o], o - 8
        pv = KANDIDAT[nama][0](y[:, :v], m[:v], m[v:], panel.atribut, **s)
        aktual, laris = panel.y[:, o:o + HORIZON], y[:, :v].mean(1) >= 2
        for grup, g in {"Laku >= 2 per minggu": laris, "Laku < 2 per minggu": ~laris}.items():
            ekor = pilihan[np.argmin([abs(cakupan(y[g, v:], pv[g], e) - 80) for e in pilihan])]
            baris.append({"grup": grup, "ekor": ekor, "sebelum": cakupan(aktual[g], p[g], 0.1),
                          "sesudah": cakupan(aktual[g], p[g], ekor)})
    return pd.DataFrame(baris).groupby("grup").mean()


def uji_setelan(panel, titik, hasil):
    """Pengaruh setiap setelan Poisson musiman, dibanding setelan yang dipilih otomatis."""
    varian = {"Semua minggu sama berat (dipakai layanan)": {}}
    varian |= {f"Waktu paruh {w} minggu": {"waktu_paruh": w} for w in (26, 13, 6)}
    varian["Tanpa penyusutan ke rata-rata"] = {"susut": False}
    aktual = [panel.y[:, o:o + HORIZON] for o in titik]
    baris = {"Dipilih otomatis per titik": pd.DataFrame(
        [metrik(a, p) for a, p in zip(aktual, hasil["Poisson musiman"]["prediksi"])]).mean()}
    for nama, s in varian.items():
        baris[nama] = pd.DataFrame([metrik(a, poisson_musiman(panel.y[:, :o], panel.minggu[:o],
                                   panel.minggu[o:o + HORIZON], None, **s)) for a, o in zip(aktual, titik)]).mean()
    return pd.DataFrame(baris).T


def uji_riwayat_pendek(panel, titik, panjang=(1, 2, 4, 8, 13), porsi=0.3):
    """Pengaruh penyusutan pada produk baru: 30% deret disembunyikan riwayatnya kecuali k minggu terakhir."""
    baris = {}
    for k in panjang:
        for susut in (True, False):
            rng, skor = np.random.default_rng(0), []  # deret yang sama untuk kedua varian
            for o in titik:
                baru = rng.random(len(panel.y)) < porsi
                y = panel.y[:, :o].copy()
                y[baru, :o - k] = np.nan
                p = poisson_musiman(y, panel.minggu[:o], panel.minggu[o:o + HORIZON], None, susut=susut)
                skor.append(metrik(panel.y[baru, o:o + HORIZON], p[baru]))
            baris[f"Riwayat {k} minggu, {'dengan' if susut else 'tanpa'} penyusutan"] = pd.DataFrame(skor).mean()
    return pd.DataFrame(baris).T


def tulis_setelan(hasil, titik):
    baris = ["| Model | " + " | ".join(f"Minggu ke-{o}" for o in titik) + " |", "|---" * (len(titik) + 1) + "|"]
    for n, h in hasil.items():
        sel = [", ".join(f"{k}={v}" for k, v in s.items()) or "-" for s in h["setelan"]]
        baris.append(f"| {n} | " + " | ".join(sel) + " |")
    return "\n".join(baris)


def tulis_info_model(panel, utama, berkas=BERKAS_INFO):
    """Versi dan metrik model terpasang untuk GET /v1/model. Ikut masuk image bersama kode."""
    sekarang = datetime.now(timezone.utc)
    poisson, dasar = utama.loc[MODEL_TERPASANG], utama.loc["Rata-rata 4 minggu (baseline)"]
    info = {
        "versi_model": f"poisson-{sekarang.astimezone(WIB):%Y%m%d}",
        "dilatih_pada": sekarang.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "horizon_minggu": HORIZON,
        "interval": 0.8,
        "metrik": {"wape": round(float(poisson.wape), 2), "mape": round(float(poisson.mape), 2),
                   "wape_baseline": round(float(dasar.wape), 2)},
        "catatan": (f"Poisson musiman. Metrik dari backtest pada data penjualan Bejo Ban ({panel.y.shape[0]} pasangan "
                    f"produk-cabang, {panel.y.shape[1]} minggu, {len(TITIK_UTAMA)} titik x {HORIZON} minggu). "
                    f"Galat total {HORIZON} minggu {poisson.wape_total:.1f}%. Model dihitung ulang dari riwayat "
                    "terbaru di setiap prediksi."),
    }
    berkas.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return info


def md(tabel, kolom):
    baris = ["| Model | " + " | ".join(kolom.values()) + " |", "|---" * (len(kolom) + 1) + "|"]
    for n, r in tabel.iterrows():
        baris.append(f"| {n} | " + " | ".join(f"{r[k]:.1f}".replace(".", ",") for k in kolom) + " |")
    return "\n".join(baris)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--data", default="../data")
    arg.add_argument("--keluar", default="laporan")
    arg = arg.parse_args()
    panel, keluar = baca_panel(arg.data), Path(arg.keluar)
    keluar.mkdir(exist_ok=True)

    hasil = uji(panel, TITIK_UTAMA)
    utama = tabel_skor(panel, TITIK_UTAMA, hasil)
    pemenang = tentukan_pemenang(utama)
    print(utama.round(2).to_string(), "\nPEMENANG:", pemenang)
    print({n: h["setelan"] for n, h in hasil.items()})
    musim = tabel_skor(panel, (TITIK_MUSIM,), uji(panel, (TITIK_MUSIM,)))
    print("\nAwal musim ramai\n", musim.round(2).to_string())

    stres = {"Data penjualan": utama.wape}
    for nama, y in skenario(panel).items():
        tiruan = panel.ganti_y(y.astype(float))
        stres[nama] = tabel_skor(tiruan, TITIK_UTAMA, uji(tiruan, TITIK_UTAMA)).wape
        print("\n" + nama + "\n", stres[nama].round(2).to_string(), flush=True)
    stres = pd.DataFrame(stres).loc[utama.index]
    stres["rata"] = stres.mean(axis=1)

    asumsi = {}
    for nama, bulan in {"Nov-Mar (dipakai)": BULAN_RAMAI, "Okt-Mar": (10, *BULAN_RAMAI),
                        "Nov-Apr": (*BULAN_RAMAI, 4), "Tanpa musim": ()}.items():
        asumsi[nama] = pd.DataFrame([metrik(panel.y[:, o:o + HORIZON], poisson_musiman(
            panel.y[:, :o], panel.minggu[:o], panel.minggu[o:o + HORIZON], None, bulan_ramai=bulan))
            for o in TITIK_UTAMA]).mean()
    asumsi = pd.DataFrame(asumsi).T
    kal = uji_rentang(panel, TITIK_UTAMA, hasil[MODEL_TERPASANG], MODEL_TERPASANG)
    setelan = uji_setelan(panel, TITIK_UTAMA, hasil)
    pendek = uji_riwayat_pendek(panel, TITIK_UTAMA)
    print("\n", pendek.round(2).to_string())
    print("\n", asumsi.round(2).to_string(), "\n", kal.round(2).to_string(), "\n", setelan.round(2).to_string())

    utama.join(stres.drop(columns=["Data penjualan"])).to_csv(keluar / "hasil_backtest.csv", index_label="model")
    print("\nModel terpasang:", tulis_info_model(panel, utama))
    skor = {"wape": "WAPE mingguan (%)", "wape_total": "WAPE total periode (%)", "bias": "Bias (%)"}
    (keluar / "hasil_backtest.md").write_text(f"""# Hasil pemilihan model

Dibuat otomatis oleh `asah_ai/backtest.py`. Data: {panel.y.shape[0]} deret, {panel.y.shape[1]} minggu.

**Pemenang menurut aturan: {pemenang}**

**Dipasang di layanan: {MODEL_TERPASANG}**{"" if pemenang == MODEL_TERPASANG else
" (berbeda dari pemenang aturan; alasannya ada di README, bagian Perbandingan model)"}

Aturan: WAPE mingguan terendah. Kalau rentang 95% selisihnya memuat nol, model paling sederhana yang dipilih.
Kalau masih seri, yang WAPE total periodenya terendah (dasar menghitung jumlah pesanan).

## Backtest utama ({len(TITIK_UTAMA)} titik waktu, {HORIZON} minggu ke depan)

{md(utama, skor | {"ci_bawah": "Selisih dari WAPE terendah, batas bawah", "ci_atas": "batas atas", "detik": "Waktu (detik)"})}

## Awal musim ramai (2 Nov, 6 minggu)

{md(musim, skor)}

## Uji ketahanan (WAPE mingguan, %)

Data tiruan yang sengaja dibuat berbeda dari data penjualan. Satu simulasi per skenario, dan semuanya tetap memakai musim Nov-Mar.

{md(stres, {k: k for k in stres.columns if k != "rata"} | {"rata": "Rata-rata"})}

## Pengaruh asumsi musim (Poisson, semua minggu sama berat)

{md(asumsi, skor)}

## Penyetelan Poisson musiman

Setelan dipilih otomatis dengan menyembunyikan 8 minggu terakhir dari riwayat yang tersedia di setiap titik.

{md(setelan, skor).replace("| Model |", "| Setelan |", 1)}

## Penyusutan pada produk baru

30% deret dipilih acak dan riwayatnya disembunyikan kecuali k minggu terakhir, lalu galatnya diukur pada deret itu saja.

{md(pendek, skor).replace("| Model |", "| Uji |", 1)}

## Setelan terpilih per titik waktu

{tulis_setelan(hasil, TITIK_UTAMA)}

## Cakupan rentang 80% untuk model terpasang

{md(kal, {"sebelum": "Sebelum kalibrasi (%)", "sesudah": "Sesudah kalibrasi (%)"}).replace("| Model |", "| Kelompok |", 1)}

## Batasan

- Penjualan per minggu hampir acak murni: ragam kira-kira sama dengan rata-rata dan minggu ini tidak memberi
  petunjuk untuk minggu depan. Pada pola seperti ini model sederhana sulit dikalahkan. Kalau polanya berubah,
  jalankan ulang backtest ini.
- Riwayat baru 52 minggu. Musim ramai Nov-Mar ditentukan setelah melihat data dan baru terlihat satu siklus.
- Penjualan yang hilang karena stok kosong tidak tercatat di data.
""")


if __name__ == "__main__":
    main()
