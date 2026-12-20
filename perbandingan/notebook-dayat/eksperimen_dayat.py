"""Bandingkan notebook Dayat (hibrida Croston/SBA + Prophet + LightGBM global) dengan Poisson musiman.

Sel kode notebook dijalankan apa adanya (sel 1 sampai evaluasi interval). Yang diubah hanya folder data dan,
kalau diminta, daftar titik asal backtest. Lalu hasil backtest-nya diukur dengan metrik yang sama dengan
backtest layanan.

Jalankan dari folder ai/:
    uv run python -u ../perbandingan/notebook-dayat/eksperimen_dayat.py NOTEBOOK.ipynb FOLDER_DATA [titik,titik,...]
"""
import json
import os
import sys
import time

os.environ["MPLBACKEND"] = "Agg"
import numpy as np
import pandas as pd
from scipy.stats import poisson

sys.path.insert(0, os.getcwd())
from asah_ai.backtest import HORIZON, metrik, selisih_bootstrap  # noqa: E402
from asah_ai.data import baca_panel  # noqa: E402
from asah_ai.model import poisson_musiman  # noqa: E402

NOTEBOOK, DATA = sys.argv[1], sys.argv[2]
TITIK = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else None

sel = [("".join(c["source"])) for c in json.load(open(NOTEBOOK))["cells"] if c["cell_type"] == "code"]
ns = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
mulai = time.time()
for i, kode in enumerate(sel):
    if "feature_importance" in kode:  # setelah evaluasi interval: tidak dibutuhkan untuk perbandingan
        break
    kode = kode.replace("DATA_DIR = 'data-revise'", f"DATA_DIR = {DATA!r}")
    if TITIK:
        kode = kode.replace("origins = [T - HORIZON * k for k in range(N_ORIGINS, 0, -1)]", f"origins = {TITIK}")
    kode = "\n".join(baris for baris in kode.splitlines() if not baris.strip().startswith("!"))
    exec(compile(kode, f"sel_{i}", "exec"), ns)
    sys.stdout.flush()
print(f"\nNotebook Dayat selesai dijalankan dalam {time.time() - mulai:.0f} detik. Titik asal: {ns['origins']}")

bt, Yd = ns["bt"], ns["Y"]
panel = baca_panel(DATA)
seri_panel = [f"{p}|{c}" for p, c in zip(panel.produk, panel.cabang)]
assert list(Yd.index) == seri_panel, "urutan deret berbeda"
assert np.array_equal(Yd.values, panel.y), "data berbeda"

KOLOM = {"Rata-rata 4 minggu (baseline)": "ma4", "Croston/SBA (Dayat)": "croston_sba",
         "LightGBM global Tweedie (Dayat)": "lgbm", "Hibrida Prophet + Croston (Dayat, final)": "hibrida"}
titik = sorted(bt.origin.unique())
akt, pred = [], {k: [] for k in KOLOM}
pred["Poisson musiman (kita)"] = []
segmen = []
for o in titik:
    g = bt[bt.origin == o].sort_values(["idx", "h"])
    a = g.y.to_numpy().reshape(-1, HORIZON)
    assert np.array_equal(a, panel.y[:, o:o + HORIZON])
    akt.append(a)
    segmen.append(g.segmen.to_numpy().reshape(-1, HORIZON)[:, 0])
    for nama, k in KOLOM.items():
        pred[nama].append(g[k].to_numpy().reshape(-1, HORIZON))
    pred["Poisson musiman (kita)"].append(poisson_musiman(panel.y[:, :o], panel.minggu[:o],
                                                          panel.minggu[o:o + HORIZON], None))

tabel = pd.DataFrame({k: pd.DataFrame([metrik(a, q) for a, q in zip(akt, v)]).mean() for k, v in pred.items()}).T
acuan = pred["Poisson musiman (kita)"]
for k, v in pred.items():
    tabel.loc[k, ["ci_bawah", "ci_atas"]] = selisih_bootstrap(list(zip(akt, acuan, v)), panel.produk)
agregat = {k: 100 * np.mean([np.abs(a.sum(0) - q.sum(0)).sum() / a.sum() for a, q in zip(akt, v)])
           for k, v in pred.items()}
tabel["wape_total_toko"] = pd.Series(agregat)
print(f"\n### Metrik backtest layanan, titik {titik} x {HORIZON} minggu "
      f"(ci = rentang 95% selisih WAPE vs Poisson; positif = lebih buruk)\n")
print(tabel[["wape", "wape_total", "bias", "mape", "wape_total_toko", "ci_bawah", "ci_atas"]]
      .sort_values("wape").round(2).to_string())

print("\n### WAPE mingguan per segmen Dayat (segmen dihitung dari data sebelum titik)\n")
baris = {}
for s in ["smooth", "intermittent", "tanpa_riwayat"]:
    baris[s] = {}
    for k, v in pred.items():
        a = np.concatenate([x[sg == s] for x, sg in zip(akt, segmen)])
        q = np.concatenate([x[sg == s] for x, sg in zip(v, segmen)])
        baris[s][k] = 100 * np.abs(a - q).sum() / a.sum() if a.sum() else np.nan
        baris[s][k + " | total"] = 100 * np.abs(a.sum(1) - q.sum(1)).sum() / a.sum() if a.sum() else np.nan
print(pd.DataFrame(baris).round(2).to_string())

print("\n### Rasio ramalan/aktual per minggu ke-1..12 (rata-rata titik)\n")
for k, v in pred.items():
    print(f"{k:45s}", np.round(np.mean([q.sum(0) / a.sum(0) for q, a in zip(v, akt)], 0), 3).tolist())

lo = [bt[bt.origin == o].sort_values(["idx", "h"]) for o in titik]
cak_d = 100 * np.mean([((g.y >= np.where(g.model_terpilih == "prophet", g.prophet_lo, g.lgbm_lo)) &
                        (g.y <= np.where(g.model_terpilih == "prophet", g.prophet_hi, g.lgbm_hi))).mean() for g in lo])
cak_p = 100 * np.mean([((a >= poisson.ppf(0.1, q)) & (a <= poisson.ppf(0.9, q))).mean() for a, q in zip(akt, acuan)])
print(f"\nCakupan rentang 80%: hibrida Dayat {cak_d:.1f}%, Poisson q10-q90 tanpa kalibrasi {cak_p:.1f}%")
print("SELESAI")
