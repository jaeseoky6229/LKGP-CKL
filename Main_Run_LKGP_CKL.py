"""Run LKGP-CKL on the combinations of the paper (dataset × missing scenario × input × seed).

For every combination (Fig. 4 of the paper):
  data and removed cells (Utils/missing_scenarios.py)
  → kernel and rank: selected in the paper (Result/selected_kernels.csv) or a new CKL search (--search)
  → final fit and imputation (Utils/lkgp_ckl.py)
  → Output/metrics.csv, Output/predictions/*.npz, Output/figures/*.png

Examples
  python Main_Run_LKGP_CKL.py                                   # KW51, exp1a, without temperature, seed 0
  python Main_Run_LKGP_CKL.py --exp exp1b --input freq_temp
  python Main_Run_LKGP_CKL.py --dataset example --exp exp2_r33   # numerical example (fast)
  python Main_Run_LKGP_CKL.py --search                          # new CKL search instead of the paper's kernel
  python Main_Run_LKGP_CKL.py --dataset all --exp all --input all --seed 0-19   # all 640 combinations
Finished combinations (already in Output/metrics.csv) are skipped.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

# ───── VALUES which should be specified by user (defaults; the command-line options override them) ─────
DATASET = "kw51"        # kw51 | z24 (the Z24 data are not included, see README) | example (numerical example)
EXP = "exp1a"           # exp1a, exp1a_p30, exp1b, exp1b_p30, exp2_r12, exp2_r33, exp2_r52, exp2_r73
INPUT = "freq_only"     # freq_only (without temperature) | freq_temp (with temperature)
SEED = "0"              # 0, …, 19 (e.g. "0-19")
DEVICE = "cuda"         # cuda | cpu (cpu works, but is much slower)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "Output")


def _list(v, allowed):
    return list(allowed) if v == "all" else [x.strip() for x in v.split(",")]


def _seeds(v):
    if v == "all":
        return list(range(20))
    out = []
    for part in v.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main():
    from Utils import missing_scenarios as MS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DATASET, help="kw51 | z24 | example | all (= kw51, z24)")
    ap.add_argument("--exp", default=EXP, help="missing scenario(s), comma list or all")
    ap.add_argument("--input", default=INPUT, help="freq_only | freq_temp | all")
    ap.add_argument("--seed", default=SEED, help="e.g. 0, 0-19, all")
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--search", action="store_true", help="run the CKL search and rank selection (≈ 1 h per "
                                                          "combination on a GPU) instead of the paper's kernel")
    a = ap.parse_args()

    import torch
    from Utils.lkgp_ckl import setup_torch, kernel_from_name, search_kernel_and_rank, fit_predict
    from Utils.plotting import plot_case
    dtype = setup_torch(a.device)

    paper_k = pd.read_csv(os.path.join(ROOT, "Result", "selected_kernels.csv"))
    paper_m = pd.read_csv(os.path.join(ROOT, "Result", "metrics_all_methods.csv"))
    paper_m = paper_m[paper_m.method == "LKGP-CKL"]
    os.makedirs(os.path.join(OUT, "predictions"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    metrics_csv = os.path.join(OUT, "metrics.csv")
    done = pd.read_csv(metrics_csv) if os.path.exists(metrics_csv) else None

    combos = [(ds, e, b, s) for ds in _list(a.dataset, MS.DATASETS) for e in _list(a.exp, MS.EXPS)
              for b in _list(a.input, MS.BASES) for s in _seeds(a.seed)]
    print(f"{len(combos)} combination(s) on {a.device}; kernel: {'new CKL search' if a.search else 'paper'}")
    for ds, exp, base, seed in combos:
        tag = f"{ds} | {exp} | {base} | seed {seed}"
        if done is not None and ((done.dataset == ds) & (done.scenario == exp) & (done.input == base)
                                 & (done.seed == seed) & (done.search == a.search)).any():
            print(f"{tag}: already in Output/metrics.csv, skipped")
            continue
        d = MS.prepare_combination(ds, exp, base, seed, device=a.device, dtype=dtype)
        t0 = time.monotonic()
        if a.search:
            sel = search_kernel_and_rank(d["X"], d["Y"], d["T"], d["mask_train"], seed=seed, device=a.device,
                                         dtype=dtype, verbose=True)
            kernel, rank = sel["kernel"], sel["rank"]
        else:
            row = paper_k[(paper_k.dataset == ds) & (paper_k.scenario == exp) & (paper_k.input == base)
                          & (paper_k.seed == seed)]
            if row.empty:
                print(f"{tag}: no stored kernel in Result/selected_kernels.csv → run with --search")
                continue
            kernel, rank = kernel_from_name(row.iloc[0].kernel, d["input_dim"]), int(row.iloc[0]["rank"])
        t1 = time.monotonic()
        mean, std = fit_predict(d["X"], d["Y"], d["T"], d["mask_train"], kernel, rank, seed=seed,
                                device=a.device, dtype=dtype)
        t2 = time.monotonic()
        r = MS.evaluate(d, mean, std)
        ref = paper_m[(paper_m.dataset == ds) & (paper_m.scenario == exp) & (paper_m.input == base)
                      & (paper_m.seed == seed)].rmse
        ref_txt = f" (paper {ref.iloc[0]:.4f})" if len(ref) else ""
        print(f"{tag}: kernel {kernel.name}, rank {rank} | RMSE {r['rmse']:.4f}{ref_txt}, "
              f"MaxAE {r['maxae']:.3f}, CRPS {r['crps']:.3f}, coverage {r['coverage95']:.3f} | "
              f"search {t1 - t0:.0f} s, fit {t2 - t1:.0f} s")

        name = f"{exp}_{base}_seed{seed}"
        np.savez(os.path.join(OUT, "predictions", f"pred_LKGP-CKL_{base}_{exp}_seed{seed}.npz"),
                 pred_mean=mean.astype(np.float32), pred_std=std.astype(np.float32), used_q=d["q"])
        plot_case(d, {"LKGP-CKL": (mean, std)}, os.path.join(OUT, "figures", f"{ds}_{name}.png"),
                  {"LKGP-CKL": r})
        rec = dict(dataset=ds, scenario=exp, input=base, seed=seed, search=a.search, kernel=kernel.name, rank=rank,
                   **r, search_sec=round(t1 - t0, 1), fit_sec=round(t2 - t1, 1), device=str(a.device))
        pd.concat([done, pd.DataFrame([rec])] if done is not None else [pd.DataFrame([rec])]).to_csv(
            metrics_csv, index=False)
        done = pd.read_csv(metrics_csv)
        if a.device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
