import numpy as np
import pandas as pd
import pytest

from asah_ai.backtest import metrik, selisih_bootstrap
from asah_ai.model import KANDIDAT, faktor_musim, poisson_musiman, sba_musiman

MINGGU = pd.date_range("2025-12-15", periods=52, freq="7D")
DEPAN = pd.date_range("2026-12-14", periods=12, freq="7D")


@pytest.fixture
def y():
    laju = np.r_[0.0, np.geomspace(0.1, 30, 39)]
    return np.random.default_rng(0).poisson(laju[:, None], (40, 52)).astype(float)


@pytest.mark.parametrize("nama", KANDIDAT)
def test_bentuk_dan_nilai_prediksi(nama, y):
    if "LightGBM" in nama or "rata-rata 3" in nama:
        pytest.importorskip("lightgbm", exc_type=OSError)
    if "SARIMA" in nama or "rata-rata 3" in nama:
        pytest.importorskip("statsmodels")
    if "Prophet" in nama or "rata-rata 3" in nama:
        pytest.importorskip("prophet")
    fungsi, setelan, _ = KANDIDAT[nama]
    hasil = fungsi(y, MINGGU, DEPAN, np.zeros((40, 3)), **setelan[0])
    assert hasil.shape == (40, 12)
    assert np.isfinite(hasil).all() and (hasil >= 0).all()


def test_faktor_musim_menemukan_rasio():
    ramai = np.isin(MINGGU.month, (11, 12, 1, 2, 3))
    lalu, depan = faktor_musim(np.where(ramai, 13.0, 10.0)[None], MINGGU, DEPAN)
    assert lalu[ramai] == pytest.approx(1.3)
    assert depan == pytest.approx(1.3)


def test_faktor_musim_memakai_rasio_bawaan_kalau_baru_satu_musim_terlihat():
    lalu, depan = faktor_musim(np.ones((2, 8)), MINGGU[:8], MINGGU[8:20])
    ramai = np.isin(MINGGU[8:20].month, (11, 12, 1, 2, 3))
    assert set(np.round(lalu, 2)) <= {1.0, 1.26}
    assert depan[ramai] == pytest.approx(1.26) and depan[~ramai] == pytest.approx(1.0)


def test_faktor_musim_mengabaikan_minggu_sebelum_data_ada():
    ramai = np.isin(MINGGU.month, (11, 12, 1, 2, 3))
    y = np.where(ramai, 13.0, 10.0)[None].repeat(3, 0)
    y[:, :10] = np.nan  # toko belum mencatat penjualan
    lalu, _ = faktor_musim(y, MINGGU, DEPAN)
    assert lalu[ramai].max() == pytest.approx(1.3)


def test_faktor_musim_netral_kalau_tanpa_musim():
    lalu, depan = faktor_musim(np.ones((2, 8)), MINGGU[:8], MINGGU[8:20], bulan_ramai=())
    assert (lalu == 1).all() and (depan == 1).all()


def test_poisson_menarik_deret_kosong_ke_atas_nol_dan_deret_ramai_tetap(y):
    hasil = poisson_musiman(y, MINGGU, DEPAN, None, bulan_ramai=())
    assert 0 < hasil[0, 0] < 0.2
    assert hasil[-1, 0] == pytest.approx(y[-1].mean(), rel=0.05)


def test_waktu_paruh_mengikuti_perubahan_laju():
    y = np.vstack([np.r_[np.full(40, 2.0), np.full(12, 10.0)], np.full(52, 2.0)])
    lambat = poisson_musiman(y, MINGGU, DEPAN, None, bulan_ramai=())[0, 0]
    cepat = poisson_musiman(y, MINGGU, DEPAN, None, waktu_paruh=6, bulan_ramai=())[0, 0]
    assert lambat < cepat < 10


def test_sba_pada_deret_teratur():
    y = np.tile([0.0, 4.0], 26)[None]
    assert sba_musiman(y, MINGGU, DEPAN, None, alfa=0.1, bulan_ramai=())[0, 0] == pytest.approx(0.95 * 2)


def test_metrik():
    aktual, prediksi = np.array([[2.0, 0.0], [1.0, 1.0]]), np.array([[1.0, 1.0], [1.0, 1.0]])
    m = metrik(aktual, prediksi)
    assert m["wape"] == pytest.approx(50)
    assert m["wape_total"] == pytest.approx(0)
    assert m["bias"] == pytest.approx(0)


def test_bootstrap_nol_untuk_model_sama(y):
    bawah, atas = selisih_bootstrap([(y, y + 1, y + 1)], np.arange(40))
    assert bawah == atas == 0


def test_metode_ds_membagi_total_menurut_porsi_historis(y):
    from asah_ai.model import metode_ds
    pytest.importorskip("statsmodels")
    hasil = metode_ds(y, MINGGU, DEPAN, None, algoritma="sarima")
    porsi = y.sum(1) / y.sum()
    assert np.allclose(hasil / hasil.sum(0, keepdims=True), porsi[:, None])
