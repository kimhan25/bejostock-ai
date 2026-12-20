"""Kandidat model.

Setiap model adalah fungsi (y, minggu, minggu_depan, atribut, **param) -> prediksi.
Model hanya menerima riwayat sampai titik prediksi, jadi data masa depan tidak bisa bocor.
"""
import numpy as np
import pandas as pd

# Asumsi musim ramai. Baru terlihat satu siklus di data, perlu dipastikan ke pemilik toko.
BULAN_RAMAI = (11, 12, 1, 2, 3)
# Rasio penjualan musim ramai terhadap sepi di data DS (Des 2025 sampai Des 2026). Dipakai selama
# riwayat yang dikirim belum memuat kedua musim, misalnya setelah aplikasi baru mulai mencatat penjualan.
RASIO_MUSIM_BAWAAN = 1.26
MINGGU_MIN_MUSIM = 4


def faktor_musim(y, minggu, minggu_depan, bulan_ramai=BULAN_RAMAI):
    """Pengali musim untuk riwayat dan masa depan, ditaksir dari deret yang riwayatnya lengkap.

    Minggu yang belum ada datanya sama sekali diabaikan. Kalau musim ramai atau sepi belum terlihat
    minimal MINGGU_MIN_MUSIM minggu, dipakai RASIO_MUSIM_BAWAAN dari data penjualan DS.
    """
    lalu = np.isin(minggu.month, bulan_ramai)
    depan = np.isin(minggu_depan.month, bulan_ramai)
    if not len(bulan_ramai):
        return np.ones(len(lalu)), np.ones(len(depan))
    kolom = ~np.isnan(y).all(0)
    deret, ramai = y[:, kolom], lalu[kolom]
    deret = deret[~np.isnan(deret).any(1)]
    cukup = min(ramai.sum(), (~ramai).sum()) >= MINGGU_MIN_MUSIM
    if cukup and deret[:, ramai].any() and deret[:, ~ramai].any():
        rasio = deret[:, ramai].mean() / deret[:, ~ramai].mean()
    else:
        rasio = RASIO_MUSIM_BAWAAN
    return np.where(lalu, rasio, 1.0), np.where(depan, rasio, 1.0)


def rata_bergerak(y, minggu, minggu_depan, atribut, k=4):
    return np.repeat(y[:, -k:].mean(1, keepdims=True), len(minggu_depan), axis=1)


def poisson_musiman(y, minggu, minggu_depan, atribut, waktu_paruh=None, bulan_ramai=BULAN_RAMAI, susut=True):
    """Laju jual per deret (Gamma-Poisson empiris) dikali faktor musim.

    Deret yang datanya sedikit ditarik ke rata-rata semua deret; `susut=False` mematikannya
    (hanya untuk membandingkan di backtest). `waktu_paruh` (minggu) membuat data lama makin kecil
    bobotnya; None berarti semua minggu sama berat.
    Minggu yang belum ada datanya (produk baru) berisi NaN dan tidak ikut dihitung.
    """
    s_lalu, s_depan = faktor_musim(y, minggu, minggu_depan, bulan_ramai)
    umur = np.arange(y.shape[1])[::-1]
    bobot = np.ones(y.shape[1]) if waktu_paruh is None else 0.5 ** (umur / waktu_paruh)
    ada = ~np.isnan(y)
    jumlah, paparan = np.where(ada, y, 0.0) @ bobot, ada @ (bobot * s_lalu)
    if not susut:
        laju_mentah = np.divide(jumlah, paparan, out=np.zeros(len(y)), where=paparan > 0)
        return laju_mentah[:, None] * s_depan[None]

    acuan = ada.sum(1) >= min(8, ada.any(0).sum())  # deret yang cukup panjang untuk menaksir sebaran laju
    laju = jumlah[acuan] / paparan[acuan]
    rata = laju.mean() if acuan.any() else 0.0
    if rata == 0:
        return np.zeros((len(y), len(minggu_depan)))
    derau = (rata * (ada[acuan] @ (bobot**2 * s_lalu)) / paparan[acuan] ** 2).mean()
    beta = rata / max(laju.var() - derau, 1e-6)
    return ((jumlah + rata * beta) / (paparan + beta))[:, None] * s_depan[None]


def sba_musiman(y, minggu, minggu_depan, atribut, alfa=0.1, bulan_ramai=BULAN_RAMAI):
    """Croston dengan koreksi Syntetos-Boylan, dihitung pada data yang musimnya sudah dikeluarkan."""
    s_lalu, s_depan = faktor_musim(y, minggu, minggu_depan, bulan_ramai)
    hasil = np.zeros(len(y))
    for i, deret in enumerate(y / s_lalu):
        laku = np.flatnonzero(deret)
        if len(laku) == 0:
            continue
        ukuran, jarak, jeda = deret[laku].mean(), len(deret) / len(laku), 1
        for nilai in deret[laku[0] + 1:]:
            if nilai > 0:
                ukuran += alfa * (nilai - ukuran)
                jarak += alfa * (jeda - jarak)
                jeda = 1
            else:
                jeda += 1
        hasil[i] = (1 - alfa / 2) * ukuran / jarak
    return hasil[:, None] * s_depan[None]


def _fitur(y, minggu, minggu_depan, atribut, bulan_ramai):
    """Fitur per (deret, minggu depan) dan prediksi Poisson sebagai titik awal."""
    s_lalu, s_depan = faktor_musim(y, minggu, minggu_depan, bulan_ramai)
    bersih = y / s_lalu
    dasar = poisson_musiman(y, minggu, minggu_depan, atribut, bulan_ramai=bulan_ramai)
    per_deret = np.column_stack(
        [bersih[:, -1]] + [bersih[:, -k:].mean(1) for k in (4, 8, 13)]
        + [bersih.mean(1), (y > 0).mean(1), atribut]
    )
    ramai = np.isin(minggu_depan.month, bulan_ramai)
    X = np.vstack([np.column_stack([per_deret, np.full(len(y), h), np.full(len(y), ramai[h]), dasar[:, h]])
                   for h in range(len(minggu_depan))])
    return X, dasar.T.ravel()


def lgbm(y, minggu, minggu_depan, atribut, daun=15, pohon=200, sisa=False,
         bulan_ramai=BULAN_RAMAI, riwayat_min=8):
    """Satu LightGBM untuk semua deret. `sisa=True`: hanya belajar koreksi atas model Poisson."""
    import lightgbm as lgb

    hz, X, t, awal = len(minggu_depan), [], [], []
    for o in range(riwayat_min, y.shape[1]):
        akhir = min(o + hz, y.shape[1])
        x, d = _fitur(y[:, :o], minggu[:o], minggu[o:akhir], atribut, bulan_ramai)
        X.append(x), awal.append(d), t.append(y[:, o:akhir].T.ravel())
    model = lgb.LGBMRegressor(objective="poisson", n_estimators=pohon, num_leaves=daun, learning_rate=0.03,
                              min_child_samples=100, random_state=0, verbose=-1)
    log_awal = np.log(np.maximum(np.concatenate(awal), 1e-3))
    model.fit(np.vstack(X), np.concatenate(t), init_score=log_awal if sisa else None)
    x, d = _fitur(y, minggu, minggu_depan, atribut, bulan_ramai)
    if sisa:  # predict() tidak memasukkan init_score, jadi ditambahkan sendiri
        prediksi = np.exp(model.predict(x, raw_score=True) + np.log(np.maximum(d, 1e-3)))
    else:
        prediksi = model.predict(x)
    return prediksi.reshape(hz, len(y)).T


# ---- Metode notebook DS (repo capstone-project-bejoban, model_output) ----
# DS meramal total penjualan kategori Ban dengan SARIMA, Prophet, dan LightGBM (plus regresor musim hujan
# Nov-Mar), lalu membagi ramalan itu ke tiap SKU menurut porsi penjualan historisnya. Di DS datanya harian
# (musiman 7 hari); di sini datanya mingguan, jadi musiman mingguan diganti regresor musim hujan saja.
MUSIM_HUJAN = (11, 12, 1, 2, 3)


def _hujan(minggu):
    return np.isin(minggu.month, MUSIM_HUJAN).astype(float)


def _total_sarima(total, minggu, minggu_depan):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    exog = _hujan(minggu)
    pakai = exog.min() != exog.max()
    hasil = SARIMAX(total, exog=exog[:, None] if pakai else None, order=(1, 1, 1),
                    enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    return hasil.forecast(len(minggu_depan), exog=_hujan(minggu_depan)[:, None] if pakai else None)


def _total_prophet(total, minggu, minggu_depan):
    import logging

    from prophet import Prophet
    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

    latih = pd.DataFrame({"ds": minggu, "y": total, "hujan": _hujan(minggu)})
    model = Prophet(weekly_seasonality=False, yearly_seasonality=False, daily_seasonality=False)
    if latih.hujan.nunique() > 1:  # regresor yang nilainya tetap tidak bisa dipelajari
        model.add_regressor("hujan")
    model.fit(latih)
    return model.predict(pd.DataFrame({"ds": minggu_depan, "hujan": _hujan(minggu_depan)}))["yhat"].to_numpy()


def _total_lgbm(total, minggu, minggu_depan):
    """LightGBM rekursif seperti DS: fitur lag, rata-rata bergerak, dan musim hujan."""
    import lightgbm as lgb

    def fitur(deret, i, tanggal):
        return [deret[i - 1], deret[i - 2], deret[i - 4], np.mean(deret[i - 4:i]), _hujan(tanggal[i:i + 1])[0]]

    X = [fitur(total, i, minggu) for i in range(4, len(total))]
    model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=3,
                              random_state=0, verbose=-1)
    model.fit(np.array(X), total[4:])
    deret, tanggal = list(total), minggu.append(minggu_depan)
    for i in range(len(total), len(tanggal)):
        deret.append(float(model.predict(np.array([fitur(deret, i, tanggal)]))[0]))
    return np.array(deret[len(total):])


RAMALAN_TOTAL = {"sarima": _total_sarima, "prophet": _total_prophet, "lgbm": _total_lgbm}


def metode_ds(y, minggu, minggu_depan, atribut, algoritma="rata3"):
    """Ramal total semua deret, lalu bagi menurut porsi historis tiap deret (alokasi top-down DS)."""
    total = np.nansum(y, 0)
    jumlah = np.nansum(y, 1)
    porsi = jumlah / jumlah.sum() if jumlah.sum() > 0 else np.full(len(y), 1 / len(y))
    if algoritma == "rata3":
        ramalan = np.mean([f(total, minggu, minggu_depan) for f in RAMALAN_TOTAL.values()], axis=0)
    else:
        ramalan = RAMALAN_TOTAL[algoritma](total, minggu, minggu_depan)
    return porsi[:, None] * np.maximum(np.asarray(ramalan, float), 0)[None]


# nama -> (fungsi, daftar setelan yang dicoba, tingkat kerumitan untuk memutus seri)
KANDIDAT = {
    "Rata-rata 4 minggu (baseline)": (rata_bergerak, [{"k": 4}], 0),
    "Rata-rata 13 minggu": (rata_bergerak, [{"k": 13}], 0),
    "Poisson musiman": (poisson_musiman, [{"waktu_paruh": w} for w in (None, 26, 13, 6)], 1),
    "SBA + musim": (sba_musiman, [{"alfa": a} for a in (0.03, 0.05, 0.1, 0.2)], 1),
    "LightGBM": (lgbm, [{"daun": d, "pohon": p} for d, p in ((7, 300), (31, 300), (31, 800), (63, 800))], 2),
    "LightGBM koreksi Poisson": (lgbm, [{"sisa": True, "daun": d, "pohon": p}
                                         for d, p in ((4, 30), (7, 60), (7, 150), (15, 200))], 3),
    "DS: SARIMA total + porsi": (metode_ds, [{"algoritma": "sarima"}], 2),
    "DS: Prophet total + porsi": (metode_ds, [{"algoritma": "prophet"}], 2),
    "DS: LightGBM total + porsi": (metode_ds, [{"algoritma": "lgbm"}], 2),
    "DS: rata-rata 3 model + porsi": (metode_ds, [{"algoritma": "rata3"}], 3),
}


def pilih_setelan(nama, y, minggu, atribut, validasi=8):
    """Memilih setelan dengan menyembunyikan beberapa minggu terakhir dari riwayat yang tersedia."""
    fungsi, setelan, _ = KANDIDAT[nama]
    if len(setelan) == 1:
        return setelan[0]
    o = y.shape[1] - validasi
    galat = [np.abs(y[:, o:] - fungsi(y[:, :o], minggu[:o], minggu[o:], atribut, **s)).sum() for s in setelan]
    return setelan[int(np.argmin(galat))]
