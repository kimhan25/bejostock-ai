"""Rekomendasi restock dan penjelasannya."""
from datetime import date, timedelta
from math import ceil

import numpy as np

from .peramalan import kuantil

TINGKAT_LAYANAN = 0.95  # peluang stok cukup, untuk menentukan jumlah pesan
TINGKAT_TENGGAT = 0.80  # lebih longgar, untuk menentukan tenggat. Dengan 0,95 hampir semua barang jadi mendesak
JEDA_HITUNG = 7         # hari antar-perhitungan (job mingguan)
BULAN = "Jan Feb Mar Apr Mei Jun Jul Agu Sep Okt Nov Des".split()


def minggu_dibutuhkan(horizon, lead_maks):
    """Minggu prediksi yang harus dihitung supaya lead time terpanjang tetap tertutup."""
    return max(horizon, ceil((lead_maks + JEDA_HITUNG + 6) / 7))


def hitung_restock(prediksi, phi, stok, batas_minimum, lead, mulai: date, hari_ini: date):
    """Satu hasil per deret.

    target   = stok yang cukup (95%) selama lead time + satu minggu sampai perhitungan berikutnya
    saran    = kebutuhan selama lead time + safety stock - stok, dengan safety stock = target - kebutuhan
    tanggal  = hari terakhir memesan supaya stok masih cukup (80%) sampai kiriman datang
    """
    harian = np.repeat(prediksi / 7, 7, axis=1)[:, (hari_ini - mulai).days:]
    kumulatif = np.concatenate([np.zeros((len(prediksi), 1)), np.cumsum(harian, axis=1)], axis=1)
    # Tanpa batas minimum, barang yang sangat jarang laku boleh kosong tanpa dianggap mendesak.
    batas = batas_minimum[:, None]
    minimum = np.where(batas > 0, np.ceil(kumulatif - 1e-9) + batas, 0)
    target_per_hari = np.maximum(kuantil(TINGKAT_LAYANAN, kumulatif, phi), minimum)
    tenggat_per_hari = np.maximum(kuantil(TINGKAT_TENGGAT, kumulatif, phi), minimum)

    hasil = []
    for i, (s, l) in enumerate(zip(stok, lead)):
        target = int(target_per_hari[i, l + JEDA_HITUNG])
        kebutuhan = min(ceil(kumulatif[i, l] - 1e-9), target)
        cukup = int((tenggat_per_hari[i, l:] <= s).sum())  # deretnya tidak pernah turun
        habis = np.flatnonzero(kumulatif[i] >= s)
        hasil.append({
            "prediksi_kebutuhan": kebutuhan,
            "safety_stock": target - kebutuhan,
            "saran_jumlah": max(0, target - int(s)),
            "saran_tanggal": hari_ini + timedelta(days=max(0, cukup - 1)),
            "habis": hari_ini + timedelta(days=int(habis[0])) if len(habis) else None,
        })
    return hasil


def _tanggal(t: date) -> str:
    return f"{t.day} {BULAN[t.month - 1]}"


def jelaskan(r, laju, stok, lead, hari_ini: date, minggu_riwayat: int) -> str:
    if laju >= 0.7:
        laku = f"Diperkirakan laku sekitar {laju:.1f}".replace(".", ",").replace(",0", "") + " pcs per minggu."
    elif laju >= 0.02:
        laku = f"Jarang laku, sekitar 1 pcs tiap {round(1 / laju)} minggu."
    else:
        laku = "Hampir tidak pernah laku."
    if stok == 0:
        sisa = "Stok kosong."
    elif r["habis"]:
        sisa = f"Stok {stok} pcs diperkirakan habis sekitar {_tanggal(r['habis'])}."
    else:
        sisa = f"Stok {stok} pcs cukup untuk beberapa bulan."
    if r["saran_jumlah"] == 0:
        saran = "Belum perlu pesan."
    else:
        kapan = "hari ini" if r["saran_tanggal"] <= hari_ini else f"paling lambat {_tanggal(r['saran_tanggal'])}"
        saran = f"Pesan {r['saran_jumlah']} pcs {kapan}, karena kiriman butuh sekitar {lead} hari."
    baru = f" Riwayat baru {minggu_riwayat} minggu, jadi angka ini masih kasar." if minggu_riwayat < 8 else ""
    return f"{laku} {sisa} {saran}{baru}"[:300]
