"""Figures of the results.

  Result/Figures/        Fig. 6–12 of the paper, from Result/metrics_all_methods.csv and Result/selected_kernels.csv
  Result/KW51, Z24, Example/  imputation figures (seed 0, LKGP-CKL vs LKGP), from saved predictions

Usage:
  python Main_Plot_results.py                                      # Fig. 6–12
  python Main_Plot_results.py --npz Output/predictions --dataset kw51
        # + imputation figures from pred_<method>_<input>_<scenario>_seed0.npz → Result/KW51
        #   (the npz files are saved by Main_Run_LKGP_CKL.py)
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import wilcoxon

from Utils.plotting import COL, ORDER, plot_case

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "Result")
DS_LABEL = {"z24": "Z24", "kw51": "KW51"}
INPUTS = [("freq_only", "Without temperature"), ("freq_temp", "With temperature")]
GP = ["LKGP-CKL", "LKGP", "SVGP-CKL", "SVGP", "SingleGP-CKL", "SingleGP"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})

M = pd.read_csv(os.path.join(RES, "metrics_all_methods.csv"))
K = pd.read_csv(os.path.join(RES, "selected_kernels.csv"))
OK = M[~M.failed]                                   # 4 failed runs (KW51, SVGP-CKL, with temperature) are excluded


# horizontal box plots: "orientation" from Matplotlib 3.10 on, "vert" before
HORIZONTAL = ({"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 10)
              else {"vert": False})


def tint(c, a):
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * a)


def cond_means(ds, metric):
    """Mean over the successful seeds of each condition (scenario × input) → DataFrame (condition × method)."""
    d = OK[OK.dataset == ds]
    return d.groupby(["scenario", "input", "method"])[metric].mean().unstack("method")


def red_label(labels, name="LKGP-CKL"):
    for t in labels:
        if t.get_text() == name:
            t.set_color("#d32f2f")


# ───────────────────────────── Fig. 6: box plots, continuous missingness ─────────────────────────────
def fig06(out):
    scen = ["exp1a", "exp1a_p30", "exp1b", "exp1b_p30"]
    stitle = ["exp1a", "exp1a + p30%", "exp1b", "exp1b + p30%"]
    XL, H, LIGHT = (0, 2.0), 0.42, 0.55
    fig, axs = plt.subplots(2, 4, figsize=(7.5, 6.2), sharey=True, sharex=True)
    for r, ds in enumerate(["z24", "kw51"]):
        d = OK[OK.dataset == ds]
        for ci, s in enumerate(scen):
            ax = axs[r, ci]
            sub = d[d.scenario == s]
            for i, m in enumerate(ORDER):
                y, c = len(ORDER) - 1 - i, COL[m]
                if m == "LKGP-CKL":
                    ax.axhspan(y - .5, y + .5, color="#e8eef8", zorder=0, lw=0)
                for b, side, fc in [("freq_only", 1, tint(c, LIGHT)), ("freq_temp", -1, c)]:
                    v = sub[(sub.method == m) & (sub.input == b)].rmse.values
                    yc = y + side * H * 0.5
                    nc = int((v > XL[1]).sum())
                    if nc > 0:                                  # points beyond the axis: count at the right edge
                        ax.text(XL[1] - 0.01 * (XL[1] - XL[0]), yc, f"{nc}▸", ha="right", va="center",
                                fontsize=4.6, color="0.25", zorder=7,
                                bbox=dict(fc="white", ec="none", pad=0.15, alpha=.85))
                    if len(v) == 0:
                        continue
                    ax.boxplot(v, positions=[yc], **HORIZONTAL, widths=H * 0.8, whis=1.5,
                               patch_artist=True, showfliers=True, manage_ticks=False, zorder=3,
                               boxprops=dict(facecolor=fc, edgecolor=c, lw=.6), medianprops=dict(color="k", lw=.8),
                               whiskerprops=dict(color=c, lw=.6), capprops=dict(color=c, lw=.6),
                               flierprops=dict(marker="o", ms=1.8, mfc=c, mec="none", alpha=.8))
                    ax.plot(v.mean(), yc, marker="D", ms=2.4, mfc="white", mec="k", mew=.5, zorder=5)
            ax.set_xlim(*XL)
            ax.set_ylim(-.6, len(ORDER) - .4)
            ax.grid(axis="x", lw=.3, alpha=.5, zorder=0)
            if r == 0:
                ax.set_title(stitle[ci], fontsize=7.5, fontweight="bold")
            if r == 1:
                ax.set_xlabel("RMSE (standardized)")
        axs[r, 0].set_yticks(range(len(ORDER)))
        axs[r, 0].set_yticklabels(ORDER[::-1])
        red_label(axs[r, 0].get_yticklabels())
        axs[r, 0].set_ylabel(DS_LABEL[ds], fontsize=8.5, fontweight="bold")
    h = [Patch(fc=tint("#555555", LIGHT), ec="#555555", lw=.4, label="Without temperature (upper box, light)"),
         Patch(fc="#555555", ec="#555555", lw=.4, label="With temperature (lower box, full color)"),
         Line2D([], [], color="k", lw=.9, label="Median"),
         Line2D([], [], marker="D", ls="none", ms=3.5, mfc="white", mec="k", mew=.6,
                label="Mean of successful iterations"),
         Line2D([], [], ls="none", label="n▸  Iterations beyond the axis (count)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=6.5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.065, 1, 1), h_pad=.8, w_pad=.5)
    fig.savefig(os.path.join(out, "Fig06_exp1_rmse_boxplot.png"), dpi=300)
    plt.close(fig)


# ───────────────────────────── Fig. 7: RMSE vs missing rate (exp2) ─────────────────────────────
def fig07(out):
    fam = {**{m: "GP" for m in GP}, **{m: "NN" for m in ["SAITS", "BRITS"]},
           **{m: "CE" for m in ["MICE", "MissForest", "XGB-MICE", "SVR-MICE"]}, **{m: "OT" for m in ["KNN-5", "Mean"]}}
    sty = {"GP": ("o", "-"), "NN": ("s", ":"), "CE": ("x", "--"), "OT": ("^", "-.")}
    hero = {"LKGP-CKL", "LKGP", "SVGP-CKL"}
    exps = ["exp2_r12", "exp2_r33", "exp2_r52", "exp2_r73"]
    bins = {"kw51": (5448, [28, 74, 119, 165]), "z24": (4845, [25, 66, 106, 146])}
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.6), sharex=True, sharey="row")
    for r, ds in enumerate(["z24", "kw51"]):
        q, b = bins[ds]
        rates = [100 * n * 24 / q for n in b]
        d = OK[(OK.dataset == ds) & OK.scenario.isin(exps)]
        for c, (bs, tt) in enumerate(INPUTS):
            ax = axs[r, c]
            for m in ORDER:
                ys = [d[(d.method == m) & (d.input == bs) & (d.scenario == e)].rmse.mean() for e in exps]
                mk, ls = sty[fam[m]]
                ax.plot(rates, ys, ls=ls, marker=mk, color=COL[m], lw=2.0 if m in hero else 1.0,
                        ms=3.6 if m in hero else 3.2, mew=1.1 if mk == "x" else 0.8, zorder=6 if m in hero else 3,
                        alpha=.95 if m in hero else .85)
            ax.set_xticks([round(x) for x in rates])
            ax.grid(alpha=.3, lw=.4)
            if r == 0:
                ax.set_title(tt, fontsize=8.5, fontweight="bold")
            if r == 1:
                ax.set_xlabel("Missing rate (%)")
            if c == 0:
                ax.set_ylabel("RMSE (standardized)")
        axs[r, 0].annotate(DS_LABEL[ds], xy=(0, .5), xycoords="axes fraction", xytext=(-52, 0),
                           textcoords="offset points", rotation=90, ha="center", va="center", fontsize=8.5,
                           fontweight="bold")
    h = []
    for m in ORDER:
        mk, ls = sty[fam[m]]
        h.append(Line2D([], [], color=COL[m], ls=ls, lw=2.0 if m in hero else 1.0, marker=mk, ms=3.6,
                        mew=1.1 if mk == "x" else .8, label=m))
    fig.legend(handles=h, loc="lower center", ncol=7, frameon=False, fontsize=6.5, columnspacing=1.0,
               handlelength=2.6)
    fig.tight_layout(rect=(0.04, 0.08, 1, 1), h_pad=.8, w_pad=.8)
    fig.savefig(os.path.join(out, "Fig07_exp2_rmse_vs_missing_rate.png"), dpi=300)
    plt.close(fig)


# ───────────────────────────── Fig. 8: RMSE vs MaxAE ─────────────────────────────
def fig08(out):
    lim = {"z24": ((0.29, 1.12), (2.1, 5.0)), "kw51": ((0.62, 1.13), (4.5, 9.0))}
    off = {"z24": {"LKGP-CKL": (8, -5, "left"), "LKGP": (-8, -6, "right"), "SVGP-CKL": (-9, 5, "right"),
                   "SingleGP-CKL": (12, -9, "left"), "SAITS": (-9, 6, "right"), "SVGP": (12, -2, "left"),
                   "BRITS": (12, 3, "left"), "SingleGP": (9, 0, "left"), "MissForest": (-9, -7, "right"),
                   "XGB-MICE": (-9, 7, "right"), "MICE": (12, -9, "left"), "KNN-5": (14, 2, "left"),
                   "SVR-MICE": (4, 12, "left"), "Mean": (-9, 4, "right")},
           "kw51": {"LKGP-CKL": (8, -4, "left"), "LKGP": (8, -4, "left"), "BRITS": (-8, 2, "right"),
                    "SAITS": (-8, 6, "right"), "MICE": (-6, -11, "right"), "MissForest": (8, -10, "left"),
                    "XGB-MICE": (10, 0, "left"), "SVGP-CKL": (-10, 4, "right"), "SVGP": (-2, 12, "center"),
                    "SingleGP-CKL": (10, -6, "left"), "SingleGP": (-10, 2, "right"), "KNN-5": (10, -6, "left"),
                    "SVR-MICE": (-10, 6, "right"), "Mean": (-10, 4, "right")}}
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.6))
    for ax, ds in zip(axs, ["z24", "kw51"]):
        R, X = cond_means(ds, "rmse"), cond_means(ds, "maxae")
        (xl, yl) = lim[ds]
        for m in R.columns:
            x, y = R[m].mean(), X[m].mean()
            hero = m == "LKGP-CKL"
            ax.scatter(x, y, s=80 if hero else 30, marker="*" if hero else "o", fc=COL[m], ec="k" if hero else "none",
                       lw=.5, zorder=5 if hero else 4)
            dx, dy, ha = off[ds][m]
            dx, dy = dx * 1.3, dy * 1.3
            rel = (0, 0.5) if ha == "left" else (1, 0.5) if ha == "right" else ((0.5, 1) if dy < 0 else (0.5, 0))
            ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", color="0.55", lw=0.6, shrinkA=0, shrinkB=2.5, relpos=rel),
                        fontsize=7 if hero else 6.5, color="#d32f2f" if hero else "0.15",
                        fontweight="bold" if hero else "normal")
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.grid(lw=.3, alpha=.5)
        ax.set_title(DS_LABEL[ds], fontsize=8.5, fontweight="bold")
        ax.set_xlabel("RMSE (standardized)")
        ax.set_ylabel("MaxAE (standardized)")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(out, "Fig08_rmse_vs_maxae.png"), dpi=300)
    plt.close(fig)


# ───────────────────────────── Fig. 9: effect of temperature (LKGP vs LKGP-CKL) ─────────────────────────────
def fig09(out):
    light, dark, met = "#90caf9", "#1565c0", ["LKGP", "LKGP-CKL"]
    with plt.rc_context({"font.size": 9}):
        fig, axs = plt.subplots(1, 4, figsize=(7.5, 2.7))
        for k, ds in enumerate(["kw51", "z24"]):
            for j, (name, metric) in enumerate([("RMSE", "rmse"), ("MaxAE", "maxae")]):
                X = cond_means(ds, metric)
                ax, w, gx = axs[2 * k + j], 0.42, [0, 1.1]
                mu = {m: X[m].unstack("input")[["freq_only", "freq_temp"]].mean() for m in met}
                for i, m in enumerate(met):
                    for s, (b, c) in enumerate([("freq_only", light), ("freq_temp", dark)]):
                        v = mu[m][b]
                        x = gx[i] + (s - .5) * 0.45
                        ax.bar(x, v, w, color=c, zorder=3)
                        bold = (m == "LKGP" and b == "freq_temp") or (m == "LKGP-CKL" and b == "freq_only")
                        ax.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, zorder=6,
                                fontweight="bold" if bold else "normal",
                                bbox=dict(fc="white", ec="none", pad=0.05, alpha=0.85))
                ax.axhline(mu["LKGP"]["freq_temp"], color="#d32f2f", ls="--", lw=1.0, zorder=5)
                ax.set_ylim(0, max(max(mu[m]) for m in met) * 1.17)
                ax.set_xlim(-.47, 1.57)
                ax.set_xticks(gx)
                ax.set_xticklabels(met, fontsize=8, fontweight="bold")
                red_label(ax.get_xticklabels())
                ax.set_ylabel(f"{name} (standardized)", fontsize=8.5)
                ax.tick_params(axis="y", labelsize=8)
                ax.spines[["top", "right"]].set_visible(False)
                ax.grid(axis="y", lw=.3, alpha=.5, zorder=0)
            axs[2 * k].annotate(DS_LABEL[ds], xy=(1.17, 1.1), xycoords="axes fraction", ha="center", fontsize=10.5,
                                fontweight="bold")
        h = [Patch(fc=light, label="Without temperature"), Patch(fc=dark, label="With temperature"),
             Line2D([], [], color="#d32f2f", ls="--", lw=1.0, label="LKGP with temperature")]
        fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5)
        fig.subplots_adjust(left=0.065, right=0.982, bottom=0.2, top=0.8, wspace=0.42)
        fig.savefig(os.path.join(out, "Fig09_temperature_effect.png"), dpi=300)
        plt.close(fig)


# ───────────────────────────── Fig. 10: Wilcoxon signed-rank tests ─────────────────────────────
def wilcoxon_table():
    """LKGP-CKL vs each baseline over the 16 condition means (paired by condition), Holm-adjusted per row."""
    rows = []
    for ds in ["kw51", "z24"]:
        for name, metric in [("RMSE", "rmse"), ("MaxAE", "maxae")]:
            X = cond_means(ds, metric)
            res = []
            for m in ORDER[1:]:
                res.append(dict(dataset=DS_LABEL[ds], metric=name, method=m,
                                wins=int((X["LKGP-CKL"] < X[m]).sum()), p=float(wilcoxon(X["LKGP-CKL"], X[m]).pvalue)))
            order = np.argsort([r["p"] for r in res])            # Holm step-down adjustment
            adj, run = np.empty(len(res)), 0.0
            for rank, i in enumerate(order):
                run = max(run, min(1.0, (len(res) - rank) * res[i]["p"]))
                adj[i] = run
            for r, a in zip(res, adj):
                r["p_holm"] = a
            rows += res
    return pd.DataFrame(rows)


def fig10(out):
    T = wilcoxon_table()
    base = ORDER[1:]
    rows = [("Z24", "RMSE"), ("Z24", "MaxAE"), ("KW51", "RMSE"), ("KW51", "MaxAE")]
    st = lambda p: "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < .05 else "n.s."  # noqa: E731
    get = lambda a, b, m: T[(T.dataset == a) & (T.metric == b) & (T.method == m)].iloc[0]  # noqa: E731
    cmap = LinearSegmentedColormap.from_list("blue", ["#9cc3e6", "#5b9bd5", "#2e6db0", "#0d3c78"])
    with plt.rc_context({"font.size": 8}):
        fig, ax = plt.subplots(figsize=(7.5, 2.6))
        V = np.array([[get(a, b, m).wins for m in base] for a, b in rows])
        im = ax.imshow(V, cmap=cmap, norm=plt.Normalize(8, 16), aspect="auto")
        for i, (a, b) in enumerate(rows):
            for j, m in enumerate(base):
                r = get(a, b, m)
                tc = "white"
                if r.p_holm >= .05:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc="#eeeeee", ec="none", zorder=2))
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="////", ec="#c8c8c8", lw=0,
                                               zorder=3))
                    tc = "black"
                ax.text(j, i - .16, f"{r.wins}/16", ha="center", va="center", fontsize=8.4, color=tc,
                        fontweight="bold", zorder=4)
                s = st(r.p_holm)
                ax.text(j, i + .24, s, ha="center", va="center", fontsize=11 if s != "n.s." else 8, color=tc,
                        fontweight="bold" if s != "n.s." else "normal", zorder=4)
        ax.set_xticks(range(len(base)))
        ax.set_xticklabels(base, rotation=35, ha="right", fontsize=8.5)
        ax.set_yticks(range(4))
        ax.set_yticklabels([f"{a} {b}" for a, b in rows], fontweight="bold", fontsize=8.5)
        ax.set_xticks(np.arange(-.5, len(base)), minor=True)
        ax.set_yticks(np.arange(-.5, 4), minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="both", length=0)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.axhline(1.5, color="k", lw=1.0)
        cb = fig.colorbar(im, ax=ax, fraction=.03, pad=.015)
        cb.set_label("Conditions in which\nLKGP-CKL is better (/16)", fontsize=9)
        cb.ax.tick_params(labelsize=8.5)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "Fig10_wilcoxon_tests.png"), dpi=300)
        plt.close(fig)


# ───────────────────────────── Fig. 11: predictive uncertainty (GP methods) ─────────────────────────────
def fig11(out):
    d = OK[OK.method.isin(GP)]
    c = d.groupby(["dataset", "input", "scenario", "method"])[["crps", "coverage95"]].mean().reset_index()
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(GP))[::-1]
    for r, ds in enumerate(["z24", "kw51"]):
        cc = c[c.dataset == ds]
        ax = axs[r, 0]
        for yi, m in zip(y, GP):
            for b, offy in [("freq_only", 0.19), ("freq_temp", -0.19)]:
                v = cc[(cc.method == m) & (cc.input == b)].crps.mean()
                ax.barh(yi + offy, v, height=0.36, color=tint(COL[m], 0.55) if b == "freq_only" else COL[m],
                        ec="k" if m == "LKGP-CKL" else "none", lw=0.5, zorder=3)
                ax.text(v + 0.006, yi + offy, f"{v:.2f}", va="center", fontsize=6,
                        color="#d32f2f" if m == "LKGP-CKL" else "0.15",
                        fontweight="bold" if m == "LKGP-CKL" else "normal")
        ax.set_xlim(0, 0.6 if ds == "kw51" else 0.52)
        ax.set_xlabel("CRPS (standardized)")
        ax2 = axs[r, 1]
        for yi, m in zip(y, GP):
            v = cc[cc.method == m].coverage95
            ax2.plot([v.min(), v.max()], [yi, yi], color=COL[m], lw=1.6, zorder=3, solid_capstyle="round")
            ax2.scatter(v.mean(), yi, s=42 if m == "LKGP-CKL" else 26, marker="*" if m == "LKGP-CKL" else "o",
                        fc=COL[m], ec="k", lw=0.5, zorder=4)
        ax2.axvline(0.95, color="#d32f2f", ls="--", lw=1.0, zorder=2)
        ax2.set_xlim(0.88, 0.98)
        ax2.set_xlabel("Coverage of the 95% prediction interval")
        for a in (ax, ax2):
            a.set_yticks(y)
            a.set_yticklabels(GP if a is ax else [])
            a.grid(axis="x", lw=0.3, alpha=0.6, zorder=0)
            a.spines[["top", "right"]].set_visible(False)
        for t in ax.get_yticklabels():
            if t.get_text() == "LKGP-CKL":
                t.set_color("#d32f2f")
                t.set_fontweight("bold")
        ax.set_ylabel(DS_LABEL[ds], fontsize=9, fontweight="bold", labelpad=8)
    axs[0, 0].set_title("CRPS", fontsize=8.5, fontweight="bold")
    axs[0, 1].set_title("95% coverage", fontsize=8.5, fontweight="bold")
    h = [Patch(fc="0.80", label="Without temperature"), Patch(fc="0.45", label="With temperature"),
         Line2D([], [], color="0.3", marker="o", ms=4, lw=1.6, label="Mean and range over the 16 conditions"),
         Line2D([], [], color="#d32f2f", ls="--", lw=1.0, label="Nominal level (0.95)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.2, w_pad=1.5)
    fig.savefig(os.path.join(out, "Fig11_uncertainty.png"), dpi=300)
    plt.close(fig)


# ───────────────────────────── Fig. 12: computation time ─────────────────────────────
def fig12(out):
    gpu = {"LKGP-CKL", "LKGP", "SVGP-CKL", "SVGP", "SingleGP-CKL", "SingleGP", "SAITS", "BRITS"}
    fig, AX = plt.subplots(2, 2, figsize=(7.5, 5.0), gridspec_kw={"height_ratios": [1.0, 4.0]})
    for ax, ds in zip(AX[0], ["z24", "kw51"]):                 # search cost relative to SingleGP-CKL
        k = K[K.dataset == ds]
        srch, rk, ref = k.search_sec.mean(), k.rank_sec.mean(), k.singlegp_ckl_search_sec.mean()
        ax.barh(1, 1.0, color=COL["SingleGP-CKL"], height=0.6, zorder=3)
        ax.barh(0, srch / ref, color=COL["LKGP-CKL"], height=0.6, zorder=3, ec="k", lw=0.6)
        ax.barh(0, rk / ref, left=srch / ref, color="#7ea6e0", height=0.6, zorder=3, ec="k", lw=0.6)
        ax.text(1.03, 1, f"1.00 ({ref:,.0f} s)", va="center", fontsize=6.3, color="0.15")
        ax.text((srch + rk) / ref + 0.03, 0, f"{(srch + rk) / ref:.2f} ({srch + rk:,.0f} s)", va="center",
                fontsize=6.3, color="#d32f2f", fontweight="bold")
        ax.set_xlim(0, 2.5)
        ax.set_ylim(-0.6, 1.6)
        ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
        ax.set_yticks([1, 0])
        ax.set_yticklabels(["SingleGP-CKL", "LKGP-CKL"] if ds == "z24" else [])
        ax.grid(axis="x", lw=0.3, alpha=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(DS_LABEL[ds], fontsize=8.5, fontweight="bold")
        ax.set_xlabel("Kernel search time relative to SingleGP-CKL", fontsize=6.8)
    for t in AX[0][0].get_yticklabels():
        if t.get_text() == "LKGP-CKL":
            t.set_color("#d32f2f")
            t.set_fontweight("bold")
    AX[0][1].legend(handles=[Patch(fc=COL["LKGP-CKL"], ec="k", lw=0.6, label="Kernel search"),
                             Patch(fc="#7ea6e0", ec="k", lw=0.6, label="Rank selection")],
                    loc="upper right", bbox_to_anchor=(1.0, 1.08), fontsize=6, frameon=False)
    for ax, ds in zip(AX[1], ["z24", "kw51"]):                 # final fit + imputation time per run
        t = M[M.dataset == ds].groupby("method").time_sec
        med, lo, hi = t.median(), t.min(), t.max()
        y = list(range(len(ORDER)))[::-1]
        for yi, m in zip(y, ORDER):
            ax.barh(yi, max(med[m], 0.01), color=COL[m], height=0.7, zorder=3,
                    ec="k" if m == "LKGP-CKL" else "none", lw=0.6)
            ax.plot([max(lo[m], 0.01), hi[m]], [yi, yi], color="0.25", lw=0.7, zorder=4)
            v = med[m]
            lab = f"{v:.2f}" if v < 1 else f"{v:.1f}" if v < 10 else f"{v:.0f}"
            ax.text(hi[m] * 1.35, yi, lab + (" ★" if m in gpu else ""), va="center", ha="left", fontsize=6.3,
                    color="#d32f2f" if m == "LKGP-CKL" else "0.15", fontweight="bold" if m == "LKGP-CKL" else "normal")
        ax.set_xscale("log")
        ax.set_xlim(0.01, 3000)
        ax.set_xticks([0.01, 0.1, 1, 10, 100, 1000])
        ax.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1000"])
        ax.minorticks_off()
        ax.grid(axis="x", lw=0.3, alpha=0.6, zorder=0)
        ax.set_xlabel("Final fit and imputation time per run (s)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(y)
        ax.set_yticklabels(ORDER if ds == "z24" else [])
    red_label(AX[1][0].get_yticklabels())
    AX[1][1].text(0.98, 0.03, "★  Run on GPU", transform=AX[1][1].transAxes, ha="right", va="bottom", fontsize=6.3,
                  bbox=dict(fc="white", ec="0.6", lw=0.5, pad=3))
    fig.tight_layout(w_pad=2.0, h_pad=1.0)
    fig.savefig(os.path.join(out, "Fig12_computation_time.png"), dpi=300)
    plt.close(fig)


# ───────────────────────────── imputation figures (KW51, seed 0) ─────────────────────────────
FOLDER = {"kw51": "KW51", "z24": "Z24", "example": "Example"}


def load_prediction(path, d):
    """Standardized (mean, std) from pred_<...>.npz (pred_mean/pred_std) or pred_hz_<...>.npz (mean_hz/std_hz)."""
    z = np.load(path)
    if "pred_mean" in z:
        return z["pred_mean"].astype(float), (z["pred_std"].astype(float) if "pred_std" in z else None)
    return (z["mean_hz"] - d["mean"]) / d["std"], z["std_hz"] / d["std"]


def imputation_figures(npz_dir, out, dataset="kw51", seed=0, methods=("LKGP-CKL", "LKGP")):
    from Utils.missing_scenarios import EXPS, BASES, prepare_combination, evaluate
    for exp in EXPS:
        for base in BASES:
            preds, met, d = {}, {}, None
            for m in methods:
                for pre in ("pred", "pred_hz"):
                    f = os.path.join(npz_dir, f"{pre}_{m}_{base}_{exp}_seed{seed}.npz")
                    if os.path.exists(f):
                        d = d or prepare_combination(dataset, exp, base, seed)
                        preds[m] = load_prediction(f, d)
                        met[m] = evaluate(d, *preds[m])
                        break
            if preds:
                name = f"{FOLDER[dataset]}_{exp}_{base}_seed{seed}.png"
                plot_case(d, preds, os.path.join(out, name), met)
                print("  " + name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(RES, "Figures"))
    ap.add_argument("--npz", default=None, help="folder with pred_*.npz → imputation figures")
    ap.add_argument("--dataset", default="kw51", help="dataset of the npz files: kw51 | z24 | example")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in (fig06, fig07, fig08, fig09, fig10, fig11, fig12):
        f(a.out)
        print("  " + f.__name__)
    if a.npz:
        out = os.path.join(RES, FOLDER[a.dataset])
        os.makedirs(out, exist_ok=True)
        imputation_figures(a.npz, out, dataset=a.dataset)
