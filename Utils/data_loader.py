"""Hourly natural frequencies and temperatures: the two bridges of the paper and a numerical example.

KW51 (Data/KW51_before_retrofit.csv): steel bowstring railway bridge, Leuven, Belgium (Maes & Lombaert, 2021).
    Period before retrofitting (2018-10-01 – 2019-05-15, 5,448 h), 7 of the 14 tracked modes, air temperature.
    Extracted from trackedmodes.mat of https://doi.org/10.5281/zenodo.3745914 (CC BY-NC-SA 4.0).
Z24 (Data/Z24/Z24.mat, not included): prestressed concrete box-girder bridge, Switzerland (Peeters & De Roeck, 2001).
    Undamaged period (first 4,845 h), 4 modes, temperatures TP and TS. Obtained from KU Leuven on request.
Example (Data/Example_shear3.csv): numerical example, not in the paper. 3-story shear building whose story stiffness
    follows the air temperature (Seoul, 2024-12-01 – 2025-03-31, 2,904 h); 3 modes with 60 dB identification noise.
    f*_true: noise-free natural frequencies.

load_dataset() returns the raw values: frequencies in Hz (NaN = mode not identified), temperatures in °C.
"""
from __future__ import annotations

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KW51_CSV = os.path.join(ROOT, "Data", "KW51_before_retrofit.csv")
EXAMPLE_CSV = os.path.join(ROOT, "Data", "Example_shear3.csv")
Z24_MAT = os.path.join(ROOT, "Data", "Z24", "Z24.mat")

KW51_MODES = ["f3", "f4", "f6", "f9", "f10", "f12", "f13"]
KW51_TEMPS = ["T_air"]
Z24_MODES = ["Z24_f1", "Z24_f2", "Z24_f3", "Z24_f4"]
Z24_TEMPS = ["Z24_TP", "Z24_TS"]
Z24_Q = 4845                     # undamaged period (the damage tests start at index 4845)
EXAMPLE_MODES = ["f1", "f2", "f3"]


def load_dataset(dataset: str) -> dict:
    """Raw data of one bridge.

    Returns dict:
        datenum : (q,)   time stamps (MATLAB serial date numbers, hourly), used for the plots
        t       : (q,)   time used as GP input (datenum for the bridges, hour index for the example)
        F       : (q, p) natural frequencies [Hz], NaN where the mode was not identified
        temp    : (q, k) temperatures [°C] (fully observed), used as GP input "with temperature"
        modes, temps : names of the columns of F and temp
        F_true  : (q, p) noise-free frequencies (example only)
    """
    if dataset == "kw51":
        import pandas as pd
        df = pd.read_csv(KW51_CSV, float_precision="round_trip")
        t = df["datenum"].to_numpy(np.float64)
        return dict(datenum=t, t=t,
                    F=df[KW51_MODES].to_numpy(np.float64),
                    temp=df[KW51_TEMPS].to_numpy(np.float64),
                    modes=list(KW51_MODES), temps=list(KW51_TEMPS))
    if dataset == "z24":
        if not os.path.exists(Z24_MAT):
            raise FileNotFoundError(
                f"{Z24_MAT} not found. The Z24 data are not included in this repository (obtained from KU Leuven "
                "on request). Save them there as MATLAB v7.3 with the variables Z24_time, Z24_f1-Z24_f4, Z24_TP, "
                "Z24_TS.")
        import h5py
        with h5py.File(Z24_MAT, "r") as f:
            raw = {k: np.array(f[k]).flatten().astype(np.float64) for k in f.keys()}
        return dict(datenum=raw["Z24_time"][:Z24_Q], t=raw["Z24_time"][:Z24_Q],
                    F=np.stack([raw[c] for c in Z24_MODES], axis=1)[:Z24_Q],
                    temp=np.stack([raw[c] for c in Z24_TEMPS], axis=1)[:Z24_Q],
                    modes=list(Z24_MODES), temps=list(Z24_TEMPS))
    if dataset == "example":
        import pandas as pd
        df = pd.read_csv(EXAMPLE_CSV, float_precision="round_trip")
        ts = pd.to_datetime(df["time"])
        datenum = (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy() / 86400.0 + 719529.0
        return dict(datenum=datenum, t=df["t"].to_numpy(np.float64),
                    F=df[EXAMPLE_MODES].to_numpy(np.float64),
                    temp=df[["T_air"]].to_numpy(np.float64),
                    modes=list(EXAMPLE_MODES), temps=["T_air"],
                    F_true=df[[m + "_true" for m in EXAMPLE_MODES]].to_numpy(np.float64))
    raise ValueError(f"dataset must be 'kw51', 'z24' or 'example', got {dataset!r}")
