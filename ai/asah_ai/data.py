"""Membaca data mingguan menjadi panel (deret produk x cabang, minggu)."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Panel:
    y: np.ndarray            # terjual, bentuk (n_deret, n_minggu)
    minggu: pd.DatetimeIndex  # Senin tiap minggu
    produk: np.ndarray       # kode produk per deret
    cabang: np.ndarray       # kode cabang per deret
    atribut: np.ndarray      # merek, ring, cabang (angka), bentuk (n_deret, 3)

    def ganti_y(self, y: np.ndarray) -> "Panel":
        return replace(self, y=y)


def baca_panel(folder: str | Path) -> Panel:
    folder = Path(folder)
    riwayat = pd.read_csv(folder / "riwayat_mingguan_ban.csv")
    produk = pd.read_csv(folder / "produk_master_ban.csv").set_index("kode")
    tabel = riwayat.pivot(index=["produk_kode", "cabang_kode"], columns="minggu", values="terjual")
    minggu = pd.to_datetime(tabel.columns)
    if tabel.isna().any().any() or not (np.diff(minggu) == np.timedelta64(7, "D")).all():
        raise ValueError("Riwayat bolong: setiap deret harus punya nilai di setiap minggu.")

    kode = tabel.index.get_level_values(0)
    cabang = tabel.index.get_level_values(1)
    merek = produk.merek.fillna("?").astype("category").cat.codes.reindex(kode).to_numpy(float)
    ring = produk.ukuran.fillna("").str.extract(r"R\s*(\d+)")[0].astype(float).reindex(kode).to_numpy()
    atribut = np.column_stack([merek, ring, pd.Categorical(cabang).codes])
    return Panel(tabel.to_numpy(float), pd.DatetimeIndex(minggu), kode.to_numpy(), cabang.to_numpy(), atribut)
