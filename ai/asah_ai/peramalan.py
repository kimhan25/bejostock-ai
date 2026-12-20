"""Prediksi mingguan dan rentang 80 persen dari riwayat yang dikirim back-end."""
import numpy as np
from scipy.stats import nbinom, poisson

from .model import poisson_musiman

DERET_MIN_PER_KATEGORI = 20
LARIS = 2.0  # pcs per minggu, batas kelompok kalibrasi


def prediksi_per_kategori(y, minggu, minggu_depan, kategori):
    """Musim dan laju acuan ditaksir per kategori. Kategori kecil memakai acuan semua produk."""
    hasil = poisson_musiman(y, minggu, minggu_depan, None)
    for k in np.unique(kategori):
        g = kategori == k
        if g.sum() >= DERET_MIN_PER_KATEGORI and not g.all():
            hasil[g] = poisson_musiman(y[g], minggu, minggu_depan, None)
    return hasil


def gejolak(y, dugaan):
    """Ragam dibagi rata-rata. 1 berarti seacak Poisson, lebih besar berarti lebih bergejolak."""
    ada = ~np.isnan(y)
    if dugaan[ada].sum() == 0:
        return 1.0
    return max(1.0, ((y - dugaan)[ada] ** 2).sum() / dugaan[ada].sum())


def kuantil(q, rata, phi):
    rata = np.maximum(rata, 1e-9)
    if phi <= 1.05:
        return poisson.ppf(q, rata)
    return nbinom.ppf(q, rata / (phi - 1), 1 / phi)


def ekor_terkalibrasi(y, minggu, kategori, phi, validasi=8, target=0.8):
    """Ekor rentang per kelompok (laris, jarang laku) supaya cakupannya mendekati 80 persen.

    Jumlah penjualan selalu bulat, jadi kuantil 10 dan 90 persen mencakup lebih dari 80 persen.
    """
    ekor = {True: 0.1, False: 0.1}
    kolom = ~np.isnan(y).all(0)  # minggu sebelum toko mulai mencatat penjualan tidak dipakai
    y, minggu = y[:, kolom], minggu[kolom]
    o = y.shape[1] - validasi
    if o < 12:
        return ekor
    lengkap = ~np.isnan(y).any(1)
    dugaan = prediksi_per_kategori(y[:, :o], minggu[:o], minggu[o:], kategori)
    pilihan = np.arange(0.02, 0.31, 0.01)
    for laris in (True, False):
        g = lengkap & ((dugaan.mean(1) >= LARIS) == laris)
        if g.sum() >= 10:
            a, d = y[g, o:], dugaan[g]
            cakupan = [((a >= kuantil(e, d, phi)) & (a <= kuantil(1 - e, d, phi))).mean() for e in pilihan]
            ekor[laris] = pilihan[int(np.argmin(np.abs(np.array(cakupan) - target)))]
    return ekor


def rentang(prediksi, phi, ekor):
    e = np.where(prediksi.mean(1, keepdims=True) >= LARIS, ekor[True], ekor[False])
    bawah, atas = kuantil(e, prediksi, phi), kuantil(1 - e, prediksi, phi)
    return np.minimum(bawah, prediksi), np.maximum(atas, prediksi)
