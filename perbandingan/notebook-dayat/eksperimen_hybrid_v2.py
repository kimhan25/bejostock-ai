"""Uji notebook model_prediksi_stok_hybrid-v2 dengan protokolnya sendiri, lalu bandingkan dengan Poisson musiman.

Protokol notebook: latih sampai minggu ke-49, ramal minggu ke-50 dan 51 masing-masing 1 minggu ke depan
(lag dari data aktual). Sel kode dijalankan apa adanya sampai evaluasi; yang diganti hanya pemuatan data
(folder data-revise di GitHub sudah tidak ada, diganti CSV lokal yang isinya identik).

Jalankan dari folder ai/:
    uv run python -u ../perbandingan/notebook-dayat/eksperimen_hybrid_v2.py NOTEBOOK.ipynb FOLDER_DATA
"""
import json
import os
import sys

os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from asah_ai.backtest import metrik  # noqa: E402
from asah_ai.data import baca_panel  # noqa: E402
from asah_ai.model import poisson_musiman  # noqa: E402

NOTEBOOK, DATA = sys.argv[1], sys.argv[2]
sel = ["".join(c["source"]) for c in json.load(open(NOTEBOOK))["cells"] if c["cell_type"] == "code"]
ns = {}
pengganti = (
    "def load_data_from_github(api_url: str):\n"
    f"    return {{n: pd.read_csv(os.path.join({DATA!r}, n)) for n in "
    "['produk_master_ban.csv', 'riwayat_mingguan_ban.csv', 'stok_ban.csv']}\n"
)
for i, kode in enumerate(sel):
    if "Refit" in kode or "next_week" in kode:  # bagian setelah evaluasi tidak dibutuhkan
        break
    if "def load_data_from_github" in kode:
        awal = kode.index("def load_data_from_github")
        akhir = kode.index("# Ekstraksi ukuran Ring")
        kode = "import os\n" + kode[:awal] + pengganti + kode[akhir:]
    exec(compile(kode, f"sel_{i}", "exec"), ns)
print(ns["eval_table"].to_string())

val = ns["val_df"].sort_values(["produk_kode", "cabang_kode", "minggu"])
panel = baca_panel(DATA)
T = panel.y.shape[1]
aktual = panel.y[:, T - 2:]
assert np.array_equal(val.qty.to_numpy().reshape(-1, 2), aktual)

pois = np.column_stack([poisson_musiman(panel.y[:, :t], panel.minggu[:t], panel.minggu[t:t + 1], None)[:, 0]
                        for t in (T - 2, T - 1)])
hasil = {
    "MA-4 bergulir (baseline notebook)": val.pred_baseline_ma4,
    "SBA alfa 0,15 (notebook)": val.pred_sba,
    "LightGBM global (notebook)": val.pred_global_gbdt,
    "Hibrida blending (notebook, final)": val.pred_hybrid,
}
tabel = pd.DataFrame({k: metrik(aktual, v.to_numpy().reshape(-1, 2)) for k, v in hasil.items()} |
                     {"Poisson musiman (kita)": metrik(aktual, pois)}).T
print("\n### Protokol hybrid-v2: 2 minggu terakhir, ramal 1 minggu ke depan\n")
print(tabel[["wape", "wape_total", "bias", "mape"]].round(2).to_string())

# Seberapa besar kebetulan dari jendela 2 minggu: WAPE Poisson 1 minggu ke depan di setiap pasangan 2 minggu
skor = []
for t in range(28, T - 1):
    p = np.column_stack([poisson_musiman(panel.y[:, :s], panel.minggu[:s], panel.minggu[s:s + 1], None)[:, 0]
                         for s in (t, t + 1)])
    m4 = np.column_stack([panel.y[:, s - 4:s].mean(1) for s in (t, t + 1)])
    a = panel.y[:, t:t + 2]
    skor.append((metrik(a, p)["wape"], metrik(a, m4)["wape"]))
skor = np.array(skor)
print(f"\nJendela 2 minggu lain (minggu 28 s.d. 51): WAPE Poisson {skor[:, 0].min():.1f} sampai {skor[:, 0].max():.1f}, "
      f"MA-4 {skor[:, 1].min():.1f} sampai {skor[:, 1].max():.1f}; Poisson lebih baik dari MA-4 di "
      f"{(skor[:, 0] < skor[:, 1]).mean() * 100:.0f}% jendela")
print("SELESAI")
