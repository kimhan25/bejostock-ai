"""Mengolah satu permintaan prediksi sesuai KONTRAK-API-AI.md."""
from datetime import date, datetime, timedelta, timezone
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from .peramalan import ekor_terkalibrasi, gejolak, prediksi_per_kategori, rentang
from .restock import hitung_restock, jelaskan, minggu_dibutuhkan

WIB = timezone(timedelta(hours=7))
LEAD_BAWAAN = {"ban": 5, "velg": 5}
LEAD_BAWAAN_LAIN = 3
RIWAYAT_PENDEK = 8
LEAD_MAKS = 180           # hari; nilai lebih besar dipangkas supaya satu data salah tidak menggagalkan semua
RIWAYAT_MAKS_MINGGU = 156  # 3 tahun; riwayat lebih lama diabaikan supaya matriks tidak membengkak

Kode = Annotated[str, Field(min_length=1, max_length=60)]
Teks = Annotated[str, Field(max_length=200)]
Jumlah = Annotated[int, Field(ge=0, le=2_147_483_647)]


class Produk(BaseModel):
    kode: Kode
    kategori: Teks
    merek: Teks | None = None
    ukuran: Teks | None = None


class Riwayat(BaseModel):
    produk_kode: Kode
    cabang_kode: Kode
    minggu: date
    terjual: Jumlah


class Stok(BaseModel):
    produk_kode: Kode
    cabang_kode: Kode
    jumlah: Jumlah
    batas_minimum: Jumlah = 0
    lead_time_hari: Jumlah | None = None


CONTOH = {
    "minggu_mulai": "2026-12-14",
    "horizon_minggu": 12,
    "produk": [{"kode": "BAN-CONTOH-1", "kategori": "Ban", "merek": "Contoh", "ukuran": "80/90-14"}],
    "riwayat": [{"produk_kode": "BAN-CONTOH-1", "cabang_kode": "BTU", "minggu": m, "terjual": t}
                for m, t in zip(("2026-11-16", "2026-11-23", "2026-11-30", "2026-12-07"), (3, 1, 4, 2))],
    "stok": [{"produk_kode": "BAN-CONTOH-1", "cabang_kode": "BTU", "jumlah": 2, "batas_minimum": 1,
              "lead_time_hari": 5}],
}


class Permintaan(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [CONTOH]})

    minggu_mulai: date
    horizon_minggu: Annotated[int, Field(ge=1, le=26)] = 12
    # Batas atas jauh di atas kebutuhan toko (sekitar 1.000 produk x 2 cabang x 52 minggu), hanya pengaman memori.
    produk: Annotated[list[Produk], Field(max_length=20_000)]
    riwayat: Annotated[list[Riwayat], Field(max_length=2_000_000)]
    stok: Annotated[list[Stok], Field(max_length=40_000)]


class DataTidakBisaDiproses(ValueError):
    def __init__(self, kode: str, pesan: str):
        super().__init__(pesan)
        self.kode = kode


def _ringkas(kode) -> str:
    kode = sorted(kode)
    return ", ".join(kode[:10]) + (f", dan {len(kode) - 10} lainnya" if len(kode) > 10 else "")


def _susun_panel(p: Permintaan, kategori: dict[str, str], peringatan: list[str]):
    """Menyusun riwayat menjadi matriks (pasangan, minggu). Minggu tanpa baris berisi NaN."""
    kunci_stok = [(s.produk_kode, s.cabang_kode) for s in p.stok]
    if len(set(kunci_stok)) < len(kunci_stok):
        raise DataTidakBisaDiproses("stok_ganda", "Ada pasangan produk dan cabang yang muncul lebih dari sekali di stok.")

    terlalu_baru = sum(r.minggu >= p.minggu_mulai for r in p.riwayat)
    if terlalu_baru:
        peringatan.append(f"{terlalu_baru} baris riwayat pada atau sesudah minggu_mulai tidak dipakai.")
    paling_lama = p.minggu_mulai - timedelta(weeks=RIWAYAT_MAKS_MINGGU)
    terlalu_lama = sum(r.minggu < paling_lama for r in p.riwayat)
    if terlalu_lama:
        peringatan.append(f"{terlalu_lama} baris riwayat lebih tua dari {RIWAYAT_MAKS_MINGGU} minggu tidak dipakai.")
    baris = [(r.produk_kode, r.cabang_kode, r.minggu, r.terjual) for r in p.riwayat
             if paling_lama <= r.minggu < p.minggu_mulai and r.produk_kode in kategori]
    if not baris:
        raise DataTidakBisaDiproses("riwayat_kosong", "Tidak ada riwayat penjualan yang bisa dipakai.")
    data = pd.DataFrame(baris, columns=["produk", "cabang", "minggu", "terjual"])
    if data.duplicated(["produk", "cabang", "minggu"]).any():
        raise DataTidakBisaDiproses("riwayat_ganda", "Ada minggu yang muncul lebih dari sekali untuk produk dan cabang yang sama.")
    if any(m.weekday() != 0 for m in data.minggu.unique()):
        raise DataTidakBisaDiproses("bukan_senin", "Semua nilai minggu di riwayat harus hari Senin.")

    minggu = pd.date_range(data.minggu.min(), p.minggu_mulai - timedelta(days=7), freq="7D")
    tabel = data.assign(minggu=pd.to_datetime(data.minggu)).pivot(
        index=["produk", "cabang"], columns="minggu", values="terjual").reindex(columns=minggu)
    # Pasangan di stok harus ada semua; pasangan tanpa stok tetap dipakai untuk belajar.
    urutan = kunci_stok + [k for k in tabel.index if k not in set(kunci_stok)]
    tabel = tabel.reindex(pd.MultiIndex.from_tuples(urutan))
    y = tabel.to_numpy(float, copy=True)
    # Back-end mengisi minggu kosong dengan 0. Minggu ketika seluruh toko belum mencatat satu penjualan pun
    # berarti aplikasi belum dipakai, jadi dianggap belum ada data, bukan "tidak laku".
    ada_jual = np.nansum(y, 0) > 0
    if not ada_jual.any():
        raise DataTidakBisaDiproses("belum_ada_penjualan", "Belum ada penjualan yang tercatat, jadi prediksi belum bisa dibuat.")
    y[:, :ada_jual.argmax()] = np.nan
    return y, minggu, np.array([kategori[k] for k, _ in urutan])


def proses(p: Permintaan, versi: str, sekarang: datetime | None = None) -> dict:
    """Jawaban POST /v1/prediksi. `versi` adalah versi model terpasang (lihat info_model.py)."""
    sekarang = sekarang or datetime.now(timezone.utc)
    if p.minggu_mulai.weekday() != 0:
        raise DataTidakBisaDiproses("bukan_senin", "minggu_mulai harus hari Senin.")

    peringatan: list[str] = []
    kategori = {x.kode: x.kategori for x in p.produk}
    asing = {x.produk_kode for x in [*p.stok, *p.riwayat]} - kategori.keys()
    if asing:
        peringatan.append(f"Dilewati karena tidak ada di daftar produk: {_ringkas(asing)}.")
        p = p.model_copy(update={"stok": [s for s in p.stok if s.produk_kode in kategori]})
    if not p.stok:
        raise DataTidakBisaDiproses("stok_kosong", "Tidak ada pasangan produk dan cabang di stok yang bisa diproses.")

    y, minggu, kat = _susun_panel(p, kategori, peringatan)
    n, hz = len(p.stok), p.horizon_minggu
    panjang = (~np.isnan(y)).sum(1)
    pendek = [f"{s.produk_kode} ({s.cabang_kode})" for s, j in zip(p.stok, panjang) if j < RIWAYAT_PENDEK]
    minggu_tercatat = int((~np.isnan(y)).any(0).sum())
    if minggu_tercatat < RIWAYAT_PENDEK:
        peringatan.append(f"Penjualan baru tercatat {minggu_tercatat} minggu, jadi semua prediksi masih kasar.")
    elif pendek:
        peringatan.append(f"Riwayat kurang dari {RIWAYAT_PENDEK} minggu, prediksi masih kasar: {_ringkas(pendek)}.")

    lead = [s.lead_time_hari if s.lead_time_hari is not None
            else LEAD_BAWAAN.get(kategori[s.produk_kode].strip().lower(), LEAD_BAWAAN_LAIN) for s in p.stok]
    panjang_lead = [f"{s.produk_kode} ({s.cabang_kode})" for s, l in zip(p.stok, lead) if l > LEAD_MAKS]
    if panjang_lead:
        peringatan.append(f"Lead time lebih dari {LEAD_MAKS} hari dianggap {LEAD_MAKS} hari: {_ringkas(panjang_lead)}.")
        lead = [min(l, LEAD_MAKS) for l in lead]
    depan = pd.date_range(p.minggu_mulai, periods=minggu_dibutuhkan(hz, max(lead)), freq="7D")
    semua = prediksi_per_kategori(y, minggu, minggu.append(depan), kat)  # riwayat + masa depan
    phi = gejolak(y, semua[:, :len(minggu)])
    prediksi = semua[:n, len(minggu):]
    bawah, atas = rentang(prediksi[:, :hz], phi, ekor_terkalibrasi(y, minggu, kat, phi))

    hari_ini = sekarang.astimezone(WIB).date()
    if not 0 <= (hari_ini - p.minggu_mulai).days < 7:
        hari_ini = p.minggu_mulai
    restock = hitung_restock(prediksi, phi, np.array([s.jumlah for s in p.stok]),
                             np.array([s.batas_minimum for s in p.stok]), lead, p.minggu_mulai, hari_ini)

    tanggal = [d.date().isoformat() for d in depan[:hz]]
    jawaban = {"versi_model": versi, "prediksi": [], "rekomendasi": [], "peringatan": peringatan}
    for i, (s, r) in enumerate(zip(p.stok, restock)):
        kunci = {"produk_kode": s.produk_kode, "cabang_kode": s.cabang_kode}
        jawaban["prediksi"] += [
            {**kunci, "minggu": t, "prediksi": round(float(a), 2), "batas_bawah": round(float(b), 2),
             "batas_atas": round(float(c), 2)}
            for t, a, b, c in zip(tanggal, prediksi[i], bawah[i], atas[i])]
        terakhir = y[i][~np.isnan(y[i])][-4:]
        jawaban["rekomendasi"].append({
            **kunci,
            "prediksi_kebutuhan": r["prediksi_kebutuhan"],
            "saran_jumlah": r["saran_jumlah"],
            "saran_tanggal": r["saran_tanggal"].isoformat(),
            "rata_mingguan": round(float(terakhir.mean()), 2) if len(terakhir) else 0.0,
            "lead_time_hari": lead[i],
            "safety_stock": r["safety_stock"],
            "penjelasan": jelaskan(r, float(prediksi[i, 0]), s.jumlah, lead[i], hari_ini, int(panjang[i])),
        })

    return jawaban
