"""Identitas model yang terpasang untuk GET /v1/model dan GET /v1/kesehatan.

Isinya ditulis asah_ai/backtest.py ke model_terpasang.json, jadi versi dan metrik selalu berasal dari
evaluasi terakhir. Model tetap dihitung ulang dari riwayat terbaru di setiap POST /v1/prediksi;
versi hanya berubah saat model dievaluasi dan dirilis ulang.
"""
import json
from pathlib import Path

BERKAS = Path(__file__).with_name("model_terpasang.json")
KOLOM = {"versi_model", "dilatih_pada", "horizon_minggu", "interval", "metrik", "catatan"}
METRIK = {"wape", "mape", "wape_baseline"}


def baca_info(berkas: Path = BERKAS) -> dict:
    info = json.loads(berkas.read_text(encoding="utf-8"))
    if set(info) != KOLOM or set(info["metrik"]) != METRIK or not all(
            isinstance(v, (int, float)) for v in info["metrik"].values()):
        raise RuntimeError(f"Isi {berkas.name} tidak lengkap. Jalankan ulang asah_ai.backtest.")
    return info
