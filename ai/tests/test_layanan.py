from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient

from asah_ai.api import buat_app
from asah_ai.info_model import baca_info
from asah_ai.layanan import Permintaan, proses
from asah_ai.peramalan import kuantil
from asah_ai.restock import hitung_restock, minggu_dibutuhkan

MULAI = date(2026, 12, 14)
SENIN_0200_WIB = datetime(2026, 12, 13, 19, 0, 3, tzinfo=timezone.utc)
KUNCI = {"X-Api-Key": "rahasia"}
VERSI = "poisson-20261218"
INFO = {"versi_model": VERSI, "dilatih_pada": "2026-12-18T03:00:00Z", "horizon_minggu": 12, "interval": 0.8,
        "metrik": {"wape": 47.7, "mape": 51.5, "wape_baseline": 51.8}, "catatan": "Uji."}


def permintaan(laju=(0.2, 1, 3, 8), minggu=52, **ubah):
    acak = np.random.default_rng(0)
    isi = {"minggu_mulai": MULAI.isoformat(), "horizon_minggu": 12, "produk": [], "riwayat": [], "stok": []}
    for i, l in enumerate(laju):
        kode = f"BAN-{i:03}"
        isi["produk"].append({"kode": kode, "kategori": "Ban", "merek": "Dunlop", "ukuran": "185/65 R15"})
        for cabang in ("BTU", "KRG"):
            isi["stok"].append({"produk_kode": kode, "cabang_kode": cabang, "jumlah": 4, "batas_minimum": 0, "lead_time_hari": None})
            isi["riwayat"] += [
                {"produk_kode": kode, "cabang_kode": cabang, "minggu": (MULAI - timedelta(weeks=w)).isoformat(),
                 "terjual": int(acak.poisson(l))} for w in range(minggu, 0, -1)]
    return isi | ubah


@pytest.fixture
def klien():
    return TestClient(buat_app("rahasia", INFO), raise_server_exceptions=False)


def hitung(isi):
    return proses(Permintaan.model_validate(isi), VERSI, SENIN_0200_WIB)


def test_jawaban_sesuai_kontrak(klien):
    isi = permintaan()
    r = klien.post("/v1/prediksi", json=isi, headers=KUNCI)
    assert r.status_code == 200
    j = r.json()
    assert set(j) == {"versi_model", "prediksi", "rekomendasi", "peringatan"}
    pasangan = [(s["produk_kode"], s["cabang_kode"]) for s in isi["stok"]]
    senin = {(MULAI + timedelta(weeks=w)).isoformat() for w in range(12)}
    for k in pasangan:
        assert {b["minggu"] for b in j["prediksi"] if (b["produk_kode"], b["cabang_kode"]) == k} == senin
    assert len(j["prediksi"]) == 12 * len(pasangan)
    assert [(b["produk_kode"], b["cabang_kode"]) for b in j["rekomendasi"]] == pasangan
    assert all(0 <= b["batas_bawah"] <= b["prediksi"] <= b["batas_atas"] for b in j["prediksi"])
    for b in j["rekomendasi"]:
        assert set(b) == {"produk_kode", "cabang_kode", "prediksi_kebutuhan", "saran_jumlah", "saran_tanggal",
                          "rata_mingguan", "lead_time_hari", "safety_stock", "penjelasan"}
        assert 0 < len(b["penjelasan"]) <= 300
        assert b["lead_time_hari"] == 5
        assert b["saran_jumlah"] == max(0, b["prediksi_kebutuhan"] + b["safety_stock"] - 4)


def test_urutan_back_end_kesehatan_model_prediksi_memakai_versi_sama(klien):
    # Back-end memanggil kesehatan dan model sebelum prediksi, termasuk saat container baru menyala.
    k = klien.get("/v1/kesehatan", headers=KUNCI).json()
    m = klien.get("/v1/model", headers=KUNCI).json()
    j = klien.post("/v1/prediksi", json=permintaan(), headers=KUNCI).json()
    assert k == {"status": "ok", "versi_model": VERSI}
    assert m == INFO
    assert j["versi_model"] == VERSI
    assert klien.post("/v1/prediksi", json=permintaan(), headers=KUNCI).json()["versi_model"] == VERSI


def test_info_model_terpasang_lengkap():
    info = baca_info()
    assert set(info) == {"versi_model", "dilatih_pada", "horizon_minggu", "interval", "metrik", "catatan"}
    assert all(isinstance(v, float) and 0 <= v < 1000 for v in info["metrik"].values())  # Decimal(5,2) di DB
    assert len(info["versi_model"]) <= 40 and info["dilatih_pada"].endswith("Z")
    assert (info["horizon_minggu"], info["interval"]) == (12, 0.8)


def test_info_model_rusak_ditolak(tmp_path):
    berkas = tmp_path / "info.json"
    berkas.write_text('{"versi_model": "x", "metrik": {"wape": null}}')
    with pytest.raises(RuntimeError):
        baca_info(berkas)


@pytest.mark.parametrize("header", [{}, {"X-Api-Key": "salah"}])
@pytest.mark.parametrize("cara,alamat", [("get", "/v1/kesehatan"), ("get", "/v1/model"), ("post", "/v1/prediksi")])
def test_tanpa_kunci_ditolak(klien, cara, alamat, header):
    r = getattr(klien, cara)(alamat, headers=header)
    assert r.status_code == 401 and r.json()["galat"]["kode"] == "kunci_salah"


def test_layanan_menolak_jalan_tanpa_kunci(monkeypatch):
    monkeypatch.delenv("AI_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        buat_app()


def test_format_salah_400(klien):
    for isi in ({}, permintaan(minggu_mulai="besok"), permintaan(horizon_minggu=0)):
        r = klien.post("/v1/prediksi", json=isi, headers=KUNCI)
        assert r.status_code == 400 and r.json()["galat"]["kode"] == "format_salah"


def test_data_tidak_bisa_diproses_422(klien):
    ganda = permintaan()
    ganda["riwayat"].append(ganda["riwayat"][0])
    stok_ganda = permintaan()
    stok_ganda["stok"].append(stok_ganda["stok"][0])
    kasus = {"bukan_senin": permintaan(minggu_mulai="2026-12-15"), "riwayat_kosong": permintaan(riwayat=[]),
             "stok_kosong": permintaan(stok=[]), "riwayat_ganda": ganda, "stok_ganda": stok_ganda}
    for kode, isi in kasus.items():
        r = klien.post("/v1/prediksi", json=isi, headers=KUNCI)
        assert (r.status_code, r.json()["galat"]["kode"]) == (422, kode)


def test_galat_tak_terduga_500(klien, monkeypatch):
    monkeypatch.setattr("asah_ai.api.proses", lambda *_: 1 / 0)
    r = klien.post("/v1/prediksi", json=permintaan(), headers=KUNCI)
    assert r.status_code == 500 and r.json()["galat"]["kode"] == "galat_layanan"


def test_produk_baru_dan_tanpa_riwayat_tetap_diprediksi():
    isi = permintaan()
    batas = (MULAI - timedelta(weeks=3)).isoformat()
    isi["riwayat"] = [r for r in isi["riwayat"]
                      if not (r["produk_kode"] == "BAN-002" and r["cabang_kode"] == "BTU" and r["minggu"] < batas)
                      and not (r["produk_kode"] == "BAN-003" and r["cabang_kode"] == "KRG")]
    j = hitung(isi)
    assert len(j["prediksi"]) == 12 * 8
    assert "BAN-002 (BTU)" in j["peringatan"][0] and "BAN-003 (KRG)" in j["peringatan"][0]
    assert all(b["prediksi"] > 0 for b in j["prediksi"] if b["produk_kode"] in ("BAN-002", "BAN-003"))
    assert "masih kasar" in next(b for b in j["rekomendasi"] if b["produk_kode"] == "BAN-002")["penjelasan"]


def test_produk_asing_dilewati_dan_riwayat_minggu_berjalan_diabaikan():
    isi = permintaan()
    isi["stok"].append({"produk_kode": "XXX-1", "cabang_kode": "BTU", "jumlah": 1})
    isi["riwayat"].append({"produk_kode": "BAN-000", "cabang_kode": "BTU", "minggu": MULAI.isoformat(), "terjual": 500})
    j = hitung(isi)
    assert len(j["rekomendasi"]) == 8 and "XXX-1" in j["peringatan"][0]
    assert max(b["prediksi"] for b in j["prediksi"] if b["produk_kode"] == "BAN-000") < 2


def test_riwayat_sangat_pendek_tidak_gagal():
    j = hitung(permintaan(minggu=2))
    assert len(j["prediksi"]) == 96
    assert "baru tercatat 2 minggu" in j["peringatan"][0]


def test_aplikasi_baru_dipakai_minggu_nol_di_awal_tidak_dianggap_tidak_laku():
    # Data dimulai dari nol: back-end tetap mengirim 52 minggu, tetapi hanya 3 minggu terakhir yang tercatat.
    lengkap, mulai_dari_nol = permintaan(laju=(1, 3, 8)), permintaan(laju=(1, 3, 8))
    batas = (MULAI - timedelta(weeks=3)).isoformat()
    for r in mulai_dari_nol["riwayat"]:
        if r["minggu"] < batas:
            r["terjual"] = 0
    j, acuan = hitung(mulai_dari_nol), hitung(lengkap)
    total = lambda x: sum(b["prediksi"] for b in x["prediksi"])
    assert 0.5 < total(j) / total(acuan) < 1.6  # tanpa penanganan ini hasilnya sekitar 0,1
    assert "baru tercatat 3 minggu" in j["peringatan"][0]
    assert "masih kasar" in j["rekomendasi"][0]["penjelasan"]


def test_belum_ada_penjualan_sama_sekali_422(klien):
    isi = permintaan()
    for r in isi["riwayat"]:
        r["terjual"] = 0
    r = klien.post("/v1/prediksi", json=isi, headers=KUNCI)
    assert (r.status_code, r.json()["galat"]["kode"]) == (422, "belum_ada_penjualan")


def test_lead_time_bawaan_per_kategori():
    isi = permintaan()
    isi["produk"][0]["kategori"] = "Oli"
    j = hitung(isi)
    assert [b["lead_time_hari"] for b in j["rekomendasi"][:4]] == [3, 3, 5, 5]


def restock(stok, laju=7.0, lead=5, batas=0, hari_ini=MULAI):
    p = np.full((1, minggu_dibutuhkan(12, lead)), laju)
    return hitung_restock(p, 1.0, np.array([stok]), np.array([batas]), [lead], MULAI, hari_ini)[0]


def test_restock_target_lead_time_tambah_satu_minggu():
    target = kuantil(0.95, 12.0, 1.0)  # 1 pcs per hari, 5 + 7 hari
    r = restock(0)
    assert r["prediksi_kebutuhan"] == 5 and r["prediksi_kebutuhan"] + r["safety_stock"] == target
    assert r["saran_jumlah"] == target and r["saran_tanggal"] == MULAI


def test_restock_tanggal_mundur_kalau_stok_masih_cukup():
    target = int(kuantil(0.95, 12.0, 1.0))
    sedang, cukup = restock(10), restock(target)
    assert sedang["saran_jumlah"] == target - 10 and 0 < (sedang["saran_tanggal"] - MULAI).days < 7
    assert cukup["saran_jumlah"] == 0 and (cukup["saran_tanggal"] - MULAI).days >= 7


def test_restock_barang_jarang_laku_tidak_mendesak_kecuali_ada_batas_minimum():
    assert restock(0, laju=0.2)["saran_tanggal"] > MULAI
    assert restock(0, laju=0.2, batas=1)["saran_tanggal"] == MULAI


def test_restock_menghormati_batas_minimum_dan_lead_time_panjang():
    assert restock(0, laju=0.0)["saran_jumlah"] == 0
    assert restock(0, laju=0.0, batas=4)["saran_jumlah"] == 4
    assert restock(0, lead=120)["prediksi_kebutuhan"] == 120
    assert restock(0, lead=120, hari_ini=MULAI + timedelta(days=6))["prediksi_kebutuhan"] == 120


def test_kuantil_bergejolak_lebih_lebar():
    assert kuantil(0.95, 10.0, 3.0) > kuantil(0.95, 10.0, 1.0)


def test_dokumentasi_swagger_bisa_dibuka_dan_meminta_kunci(klien):
    assert klien.get("/docs").status_code == 200
    skema = klien.get("/openapi.json").json()
    assert skema["components"]["securitySchemes"]["APIKeyHeader"]["name"] == "X-Api-Key"
    assert "examples" in skema["components"]["schemas"]["Permintaan"]


def test_contoh_di_swagger_bisa_dihitung(klien):
    from asah_ai.layanan import CONTOH
    r = klien.post("/v1/prediksi", json=CONTOH, headers=KUNCI)
    assert r.status_code == 200, r.text
    assert len(r.json()["rekomendasi"]) == 1


def test_lead_time_sangat_panjang_dipangkas_bukan_menggagalkan_semua():
    isi = permintaan()
    isi["stok"][0]["lead_time_hari"] = 400
    j = hitung(isi)
    assert j["rekomendasi"][0]["lead_time_hari"] == 180 and len(j["rekomendasi"]) == 8
    assert any("dianggap 180 hari" in t and "BAN-000 (BTU)" in t for t in j["peringatan"])


def test_riwayat_sangat_lama_diabaikan_supaya_memori_aman():
    isi = permintaan()
    isi["riwayat"].append({"produk_kode": "BAN-000", "cabang_kode": "BTU", "minggu": "1900-01-01", "terjual": 3})
    j = hitung(isi)
    assert len(j["prediksi"]) == 96
    assert any("lebih tua dari 156 minggu" in t for t in j["peringatan"])


def test_teks_terlalu_panjang_400(klien):
    isi = permintaan()
    isi["produk"][0]["merek"] = "x" * 201
    r = klien.post("/v1/prediksi", json=isi, headers=KUNCI)
    assert r.status_code == 400
