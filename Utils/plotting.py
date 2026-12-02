"""Plot settings shared by the figures, and the imputation figure of one combination."""
from __future__ import annotations

import numpy as np

# method order and colors of the paper figures
ORDER = ["LKGP-CKL", "LKGP", "SVGP-CKL", "SVGP", "SingleGP-CKL", "SingleGP", "SAITS", "BRITS",
         "MICE", "MissForest", "XGB-MICE", "SVR-MICE", "KNN-5", "Mean"]
COL = {"Mean": "#9e9e9e", "KNN-5": "#607d8b", "MICE": "#03a9f4", "MissForest": "#4caf50", "XGB-MICE": "#cddc39",
       "SVR-MICE": "#8bc34a", "SingleGP": "#ff6d01", "SingleGP-CKL": "#ff9800", "SAITS": "#795548", "BRITS": "#673ab7",
       "SVGP": "#00acc1", "SVGP-CKL": "#00838f", "LKGP": "#42a5f5", "LKGP-CKL": "#0d47a1"}

EXP_LABEL = {"exp1a": "exp1a: 30-day gap in one mode", "exp1a_p30": "exp1a + p30%",
             "exp1b": "exp1b: 30-day gap in every mode", "exp1b_p30": "exp1b + p30%",
             "exp2_r12": "exp2: random 24 h gaps, 12%", "exp2_r33": "exp2: random 24 h gaps, 33%",
             "exp2_r52": "exp2: random 24 h gaps, 52%", "exp2_r73": "exp2: random 24 h gaps, 73%"}
BASE_LABEL = {"freq_only": "without temperature", "freq_temp": "with temperature"}
DS_LABEL = {"kw51": "KW51", "z24": "Z24", "example": "Example (3-story shear building)"}
STYLE = {"LKGP-CKL": dict(color="#0d3c8c", lw=1.1, ls="-", zorder=5),
         "LKGP": dict(color="#f57c00", lw=1.0, ls="--", zorder=4)}
BAND_COLOR = "#7fa6e0"


def _dates(datenum):
    """MATLAB serial date numbers → numpy datetime64."""
    ms = np.round((np.asarray(datenum) - 719529.0) * 86400e3).astype("int64")
    return np.datetime64("1970-01-01T00:00") + ms.astype("timedelta64[ms]")


def _break_gaps(t, datenum, *ys, max_gap_h=1.5):
    """Insert NaN where consecutive rows are more than max_gap_h apart, so that lines are not drawn across
    periods without records (the Z24 time axis has such gaps)."""
    gap = np.where(np.diff(np.asarray(datenum)) * 24.0 > max_gap_h)[0] + 1
    if gap.size == 0:
        return (t, *ys)
    t = np.insert(t.astype("datetime64[ms]"), gap, np.datetime64("NaT"))
    return (t, *[np.insert(np.asarray(y, float), gap, np.nan) for y in ys])


def plot_case(d: dict, preds: dict, path: str, metrics: dict = None, margin_days: float = 10.0):
    """Save the imputation figure of one combination.

    d       : output of missing_scenarios.prepare_combination
    preds   : {method: (mean, std or None)} in standardized units, shape (q, p); the first method gets the 95 % band
    metrics : {method: dict(rmse=...)} for the legend (optional)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    ev, tr = d["mask_eval"], np.asarray(d["mask_train"].cpu() if hasattr(d["mask_train"], "cpu") else d["mask_train"])
    chans = [j for j in range(d["p"]) if ev[:, j].any()]
    t = _dates(d["datenum"])
    hz = lambda y, j: d["mean"][j] + d["std"][j] * y  # noqa: E731
    block = d["exp"].startswith("exp1")

    fig, axs = plt.subplots(len(chans), 1, figsize=(9, (1.9 if block else 1.45) * len(chans) + 0.9),
                            squeeze=False, sharex=not block)
    for r, j in enumerate(chans):
        ax = axs[r, 0]
        idx = np.where(ev[:, j])[0]
        lo, hi = (idx.min(), idx.max()) if block else (0, d["q"] - 1)
        pad = int(margin_days * 24) if block else 0
        w = slice(max(lo - pad, 0), min(hi + pad, d["q"] - 1) + 1)
        tw = t[w]
        y_tr = np.where(tr[w, j], hz(d["Y_true"][w, j], j), np.nan)
        y_ev = np.where(ev[w, j], hz(d["Y_true"][w, j], j), np.nan)
        ax.plot(tw, y_tr, ".", ms=1.6, color="0.55", label="Observed (training)", zorder=2)
        ax.plot(tw, y_ev, ".", ms=2.2, color="k", label="Removed (true value)", zorder=3)
        if d.get("Y_noise_free") is not None:
            ax.plot(tw, hz(d["Y_noise_free"][w, j], j), color="#2e7d32", lw=0.7, alpha=0.8,
                    label="Noise-free frequency", zorder=2)
        dn = np.asarray(d["datenum"])[w]
        for k, (name, (mu, sd)) in enumerate(preds.items()):
            m_ev = np.where(ev[w, j], hz(mu[w, j], j), np.nan)
            lab = name if not metrics or name not in metrics else f"{name} (RMSE {metrics[name]['rmse']:.2f})"
            if k == 0 and sd is not None:
                half = 1.959963984540054 * d["std"][j] * sd[w, j]
                tb, lo_b, hi_b = _break_gaps(tw, dn, m_ev - half, m_ev + half)
                ax.fill_between(tb, lo_b, hi_b, color=BAND_COLOR, alpha=0.35, lw=0,
                                label=f"{name} 95% interval", zorder=1)
            tb, m_b = _break_gaps(tw, dn, m_ev)
            ax.plot(tb, m_b, label=lab, **STYLE.get(name, dict(lw=0.9)))
        ax.set_ylabel(f"{d['modes'][j]} (Hz)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(lw=0.3, alpha=0.5)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    title = (f"{DS_LABEL.get(d['dataset'], d['dataset'])}  //  {EXP_LABEL.get(d['exp'], d['exp'])}  //  "
             f"{BASE_LABEL.get(d['base'], d['base'])}  //  seed {d['seed']}")
    axs[0, 0].set_title(title, fontsize=9, fontweight="bold")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(len(lab), 5), fontsize=7, frameon=False, markerscale=3)
    fig.tight_layout(rect=(0, 0.06 if len(chans) > 1 else 0.12, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
