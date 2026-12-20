"""Bandingkan metode notebook-wildan (LightGBM pooled kuantil) dengan Poisson musiman.

Jalankan dari folder ai/ (CSV data DS ada di FOLDER_DATA):
    uv sync
    uv run python -u ../perbandingan/notebook-wildan/eksperimen_wildan.py FOLDER_DATA
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ai"))

import numpy as np
import pandas as pd
from scipy.stats import poisson

from asah_ai.backtest import HORIZON, TITIK_UTAMA, metrik, selisih_bootstrap
from asah_ai.data import baca_panel
from asah_ai.model import poisson_musiman

DATA = sys.argv[1]
panel = baca_panel(DATA)
Y, M = panel.y, panel.minggu
n, T = Y.shape
HUJAN = (11, 12, 1, 2, 3)

# ---------- atribut persis seperti notebook Wildan ----------
produk = pd.read_csv(f"{DATA}/produk_master_ban.csv", keep_default_na=False)
produk["merek_bersih"] = produk.merek.str.lower().str.strip()
top = produk.merek_bersih.value_counts().head(8).index
produk["merek_grup"] = produk.merek_bersih.where(produk.merek_bersih.isin(top), "lainnya")
POLA = [re.compile(r"^(\d+)\s*/\s*([\d,\.]+)\s*[Rr_]\s*(\d+)"), re.compile(r"^(\d+)[xX]\s*([\d,\.]+)\s*[Rr]\s*(\d+)"),
        re.compile(r"^(\d+)\s*[Rr]\s*(\d+)$")]


def parse(u):
    for p in POLA[:2]:
        m = p.match(u or "")
        if m:
            return [float(x.replace(",", ".")) for x in m.groups()]
    m = POLA[2].match(u or "")
    return [float(m.group(1)), np.nan, float(m.group(2))] if m else [np.nan] * 3


produk[["lebar", "profil", "ring"]] = produk.ukuran.apply(lambda u: pd.Series(parse(u)))
p = produk.set_index("kode").reindex(panel.produk)
KAT_MEREK = sorted(produk.merek_grup.unique())
STATIS = pd.DataFrame({
    "cabang_kode": pd.Categorical(panel.cabang, categories=["BTU", "KRG"]),
    "merek_grup": pd.Categorical(p.merek_grup.to_numpy(), categories=KAT_MEREK),
    "kategori": pd.Categorical(p.kategori.to_numpy(), categories=["Ban"]),
    "lebar": p.lebar.to_numpy(), "profil": p.profil.to_numpy(), "ring": p.ring.to_numpy(),
})
FITUR = ["lag_1", "lag_2", "roll_mean_4", "roll_mean_8", "bulan", "minggu_ke", "is_musim_hujan",
         "cabang_kode", "merek_grup", "kategori", "lebar", "profil", "ring"]
PARAM = dict(n_estimators=300, max_depth=5, learning_rate=0.05, num_leaves=31, min_child_samples=20,
             random_state=42, verbosity=-1)


def baris(hist, t, tanggal):
    """Fitur untuk minggu ke-t dari matriks riwayat hist (kolom < t dipakai)."""
    def rata(k):
        if t < k:
            return np.full(n, np.nan)
        return hist[:, t - k:t].mean(1)
    d = STATIS.copy()
    d["lag_1"] = hist[:, t - 1] if t >= 1 else np.nan
    d["lag_2"] = hist[:, t - 2] if t >= 2 else np.nan
    d["roll_mean_4"], d["roll_mean_8"] = rata(4), rata(8)
    d["bulan"] = tanggal.month
    d["minggu_ke"] = int(tanggal.isocalendar()[1])
    d["is_musim_hujan"] = int(tanggal.month in HUJAN)
    return d[FITUR]


def latih(o, alpha=0.5, objektif="quantile"):
    import lightgbm as lgb
    X = pd.concat([baris(Y, t, M[t]) for t in range(1, o)], ignore_index=True)
    y = np.concatenate([Y[:, t] for t in range(1, o)])
    kw = dict(objective=objektif, **PARAM)
    if objektif == "quantile":
        kw["alpha"] = alpha
    return lgb.LGBMRegressor(**kw).fit(X, y)


def rekursif(model, o, h=HORIZON):
    hist = np.concatenate([Y[:, :o], np.zeros((n, h))], 1)
    tanggal = M.append(pd.date_range(M[-1] + pd.Timedelta(weeks=1), periods=h, freq="W-MON"))
    for t in range(o, o + h):
        hist[:, t] = np.maximum(model.predict(baris(hist, t, tanggal[t])), 0)
    return hist[:, o:o + h]


def satu_langkah(model, awal, akhir):
    return np.column_stack([np.maximum(model.predict(baris(Y, t, M[t])), 0) for t in range(awal, akhir)])


def cetak(judul, tabel):
    print(f"\n### {judul}\n")
    print(tabel.round(2).to_string())
    sys.stdout.flush()


# ---------- 0. Cek data ----------
mingguan = pd.Series(Y.sum(0), index=M)
per_bulan = mingguan.groupby(M.to_period("M")).agg(["sum", "count", "mean"])
cetak("Rata-rata penjualan per minggu tiap bulan (semua ban)", per_bulan.rename(
    columns={"sum": "total", "count": "jumlah_minggu", "mean": "rata_per_minggu"}))
hujan = np.isin(M.month, HUJAN)
laju = Y.sum(1, keepdims=True) / Y.shape[1]
print(f"\nRasio musim hujan/kemarau: {Y[:, hujan].mean() / Y[:, ~hujan].mean():.3f}")
dalam_musim = [mingguan[hujan].std() / mingguan[hujan].mean(), mingguan[~hujan].std() / mingguan[~hujan].mean()]
print(f"Koefisien variasi total mingguan di dalam musim: hujan {dalam_musim[0]:.3f}, kemarau {dalam_musim[1]:.3f}")
s = np.where(hujan, Y[:, hujan].mean() / Y[:, ~hujan].mean(), 1.0)
lam = Y.sum(1, keepdims=True) / s.sum() * s[None]
sisa = (Y - lam) / np.sqrt(np.maximum(lam, 1e-9))
print(f"Rasio ragam/rata-rata setelah musim dikeluarkan (Poisson murni = 1): {np.nanmean(sisa[lam > 0.2] ** 2):.3f}")
ac = [np.corrcoef(sisa[i, 1:], sisa[i, :-1])[0, 1] for i in range(n) if Y[i].sum() > 20]
print(f"Autokorelasi lag-1 sisa per deret (rata-rata, deret laku > 20): {np.nanmean(ac):.3f}")
sys.stdout.flush()

# ---------- 1. Protokol Wildan: satu split, ramal 1 minggu ke depan ----------
uji_awal = T - HORIZON
mulai = time.time()
m50 = latih(uji_awal)
m10, m90 = latih(uji_awal, 0.1), latih(uji_awal, 0.9)
mpois = latih(uji_awal, objektif="poisson")
aktual = Y[:, uji_awal:]
p50 = satu_langkah(m50, uji_awal, T)
p10 = np.minimum(satu_langkah(m10, uji_awal, T), p50)
p90 = np.maximum(satu_langkah(m90, uji_awal, T), p50)
ma4 = np.column_stack([Y[:, t - 4:t].mean(1) for t in range(uji_awal, T)])
pois1 = np.column_stack([poisson_musiman(Y[:, :t], M[:t], M[t:t + 1], None)[:, 0] for t in range(uji_awal, T)])
lgbm_mean1 = satu_langkah(mpois, uji_awal, T)
satu = pd.DataFrame({
    "MA-4 bergulir (baseline Wildan)": metrik(aktual, ma4),
    "Wildan LightGBM P50": metrik(aktual, p50),
    "Wildan LightGBM objektif Poisson (rata-rata)": metrik(aktual, lgbm_mean1),
    "Poisson musiman (kita)": metrik(aktual, pois1),
    "Poisson musiman, ditebak median": metrik(aktual, poisson.median(pois1)),
}).T[["wape", "wape_total", "bias", "mape"]]
cetak("Protokol Wildan: latih s.d. minggu ke-39, ramal 1 minggu ke depan (lag dari data aktual)", satu)
print(f"Cakupan P10-P90 Wildan (1 langkah): {100 * ((aktual >= p10) & (aktual <= p90)).mean():.1f}%")
print(f"Porsi prediksi P50 = 0: {(p50 < 0.005).mean() * 100:.1f}%  (aktual nol: {(aktual == 0).mean() * 100:.1f}%)")
print(f"waktu: {time.time() - mulai:.0f} detik")

# ---------- 2. Protokol kita: 5 titik x 12 minggu, rekursif (cara layanan dipakai) ----------
hasil = {k: [] for k in ["Rata-rata 4 minggu (baseline)", "Poisson musiman (kita)", "Poisson musiman, ditebak median",
                         "Wildan LightGBM P50 rekursif", "Wildan LightGBM objektif Poisson rekursif",
                         "Wildan P50, fallback ring utk deret nol"]}
cakup = {"Wildan P10-P90 rekursif": [], "Poisson q10-q90": []}
mulai = time.time()
for o in TITIK_UTAMA:
    y, m, depan = Y[:, :o], M[:o], M[o:o + HORIZON]
    a = Y[:, o:o + HORIZON]
    pm = poisson_musiman(y, m, depan, None)
    hasil["Rata-rata 4 minggu (baseline)"].append(np.repeat(y[:, -4:].mean(1, keepdims=True), HORIZON, 1))
    hasil["Poisson musiman (kita)"].append(pm)
    hasil["Poisson musiman, ditebak median"].append(poisson.median(pm))
    w50, w10, w90 = latih(o), latih(o, 0.1), latih(o, 0.9)
    r50 = rekursif(w50, o)
    r10, r90 = np.minimum(rekursif(w10, o), r50), np.maximum(rekursif(w90, o), r50)
    hasil["Wildan LightGBM P50 rekursif"].append(r50)
    hasil["Wildan LightGBM objektif Poisson rekursif"].append(rekursif(latih(o, objektif="poisson"), o))
    # fallback Wildan: deret yang riwayatnya nol semua diganti rata-rata ramalan produk se-ring yang pernah laku
    fb = r50.copy()
    nol = y.sum(1) == 0
    for i in np.flatnonzero(nol):
        sama = (STATIS.ring.to_numpy() == STATIS.ring[i]) & ~nol & (np.arange(n) != i)
        fb[i] = r50[sama].mean(0) if sama.any() else 0
    hasil["Wildan P50, fallback ring utk deret nol"].append(fb)
    cakup["Wildan P10-P90 rekursif"].append(100 * ((a >= r10) & (a <= r90)).mean())
    cakup["Poisson q10-q90"].append(100 * ((a >= poisson.ppf(0.1, pm)) & (a <= poisson.ppf(0.9, pm))).mean())
    print(f"titik {o} selesai ({time.time() - mulai:.0f} detik)")
    sys.stdout.flush()

akt = [Y[:, o:o + HORIZON] for o in TITIK_UTAMA]
tabel = pd.DataFrame({k: pd.DataFrame([metrik(a, q) for a, q in zip(akt, v)]).mean() for k, v in hasil.items()}).T
acuan = hasil["Poisson musiman (kita)"]
for k, v in hasil.items():
    tabel.loc[k, ["ci_bawah_vs_poisson", "ci_atas_vs_poisson"]] = selisih_bootstrap(
        list(zip(akt, acuan, v)), panel.produk)
cetak("Protokol kita: 5 titik x 12 minggu, rekursif (positif = lebih buruk dari Poisson)",
      tabel[["wape", "wape_total", "bias", "mape", "ci_bawah_vs_poisson", "ci_atas_vs_poisson"]].sort_values("wape"))
print("\nCakupan rentang 80% (12 minggu):", {k: round(float(np.mean(v)), 1) for k, v in cakup.items()})
r = hasil["Wildan LightGBM P50 rekursif"]
print("Porsi prediksi P50 rekursif = 0:", round(100 * np.mean([(q < 0.005).mean() for q in r]), 1), "%")
per_h = np.mean([q.sum(0) / a.sum(0) for q, a in zip(r, akt)], 0)
print("Rasio ramalan/aktual Wildan per minggu ke-1..12:", np.round(per_h, 3).tolist())
per_h = np.mean([q.sum(0) / a.sum(0) for q, a in zip(acuan, akt)], 0)
print("Rasio ramalan/aktual Poisson per minggu ke-1..12:", np.round(per_h, 3).tolist())

# ---------- 3. Batas bawah kira-kira: laju 'sebenarnya' ditaksir dari seluruh 52 minggu ----------
oracle = [lam[:, o:o + HORIZON] for o in TITIK_UTAMA]
orc = pd.DataFrame([metrik(a, q) for a, q in zip(akt, oracle)]).mean()
print(f"\nBatas kira-kira (laju x musim dari seluruh 52 minggu, termasuk minggu uji = curang): "
      f"WAPE {orc.wape:.2f}, total {orc.wape_total:.2f}, bias {orc.bias:.2f}")
print("SELESAI")
