# **[Release source code: Tutorial using Python]**

## **[Python code (Jupyter notebook)](./00_Tutorial_LKGP-CKL.ipynb) (Uploaded on 2026.12.01)**

----

# LKGP-CKL: Imputation of Missing Natural Frequencies in Structural Health Monitoring

Multi-output Gaussian process (GP) imputation of missing natural frequencies using the latent Kronecker GP (LKGP) [1] with compositional kernel learning (CKL) [2] based on the best-first tree search of Jin [3].
The time kernel is built from seven base kernels by a tree search scored by the Bayesian information criterion (BIC) at full rank, and the rank of the mode-correlation matrix is then selected by BIC with the selected kernel fixed.

The source codes in this repository are uploaded for the replication of the results section.
- J.S. Jung and S.S. Jin*, Multi-output Gaussian process regression with compositional kernel learning for missing data imputation in structural health monitoring (submitted).

All source codes were developed by Jaeseok Jung under the supervision of Prof. Seung-Seop Jin.

The LKGP model class is taken from the official implementation of Lin et al. [1] (MIT License, one line changed). The results of the 13 baseline methods of the paper are provided in Result/metrics_all_methods.csv.

The tutorial uses a numerical example (3-story shear building) by default, which is not part of the paper; the KW51 data of the paper can be selected in the first code cell.

**[Source code]**

LKGP-CKL can be run with the following Python files
- Main_Run_LKGP_CKL.py: LKGP-CKL for the combinations of the paper (dataset, missing scenario, input, seed), with the kernel selected in the paper or with a new CKL search (--search)
- Main_Plot_results.py: figures of the results section (Fig. 6–12) and the imputation figures in the folder "Result"

```bash
python Main_Run_LKGP_CKL.py                                       # KW51, exp1a, without temperature, seed 0
python Main_Run_LKGP_CKL.py --exp exp1b --input freq_temp --search
python Main_Run_LKGP_CKL.py --dataset example --exp exp2_r33          # numerical example
python Main_Plot_results.py
```

New results are written to the folder "Output" (metrics, predictions, and imputation figures).

The algorithm is in the folder "Utils" (Fig. 4 of the paper)
- lkgp_ckl.py: overall procedure (CKL search → rank selection → final fit → imputation), and impute() for your own data
- ckl_search.py: base kernels and CKL tree search
- rank_selector.py, bic_eval.py: rank selection of the mode-correlation matrix, and BIC
- lkgp_fit.py, lkgp_permode.py: LKGP fit with one noise variance per mode
- missing_scenarios.py, data_loader.py: missing-data scenarios and data loading
- plotting.py: imputation figure
- Latent-Kronecker-GPs: LKGP code of Lin et al. [1]

**[Data]**

Hourly natural frequencies and temperatures of two bridges are used in the paper; a numerical example is added for the tutorial.
- Data/KW51_before_retrofit.csv: KW51 railway bridge [4], natural frequencies of 7 modes (Hz) and air temperature (°C), 5,448 h before retrofitting. Extracted from the KW51 monitoring data set (https://doi.org/10.5281/zenodo.3745914, CC BY-NC-SA 4.0); this file is shared under the same license.
- Z24 bridge [5]: not included. The identified natural frequencies were obtained from KU Leuven on request and cannot be shared. Save them as Data/Z24/Z24.mat (variables Z24_time, Z24_f1-Z24_f4, Z24_TP, Z24_TS) to run the Z24 experiments.
- Data/Example_shear3.csv: numerical example, not in the paper. 3-story shear building (story mass 10 t, story stiffness 30, 24, 18 MN/m at 20 °C) whose story stiffness follows the air temperature through a temperature-dependent elastic modulus; all stories at the air temperature of Seoul (KMA ASOS station 108, 2024-12-01 – 2025-03-31, 2,904 h). Natural frequencies of 3 modes (f1–f3) with 60 dB identification noise, the noise-free frequencies (f1_true–f3_true), and the air temperature (T_air).

Eight missing-data scenarios are defined
- exp1a, exp1b: one 30-day (720 h) block removed in one mode (first mode; second mode in the example) / in every mode
- exp1a_p30, exp1b_p30: the same blocks, with 30% of the remaining observations removed at random
- exp2_r12, exp2_r33, exp2_r52, exp2_r73: 24 h segments removed at random (12, 33, 52, 73% missing)

Each scenario is run without temperature (freq_only) and with temperature (freq_temp) for 20 seeds.

**[Result]**

All results are in the folder "Result" as follows
- KW51, Z24: imputation of each scenario (seed 0); removed values, LKGP-CKL with its 95% interval, and LKGP
- Example: imputation of the numerical example (exp1a and exp2_r33, seed 0), with the noise-free frequency
- Figures: Fig. 6–12 of the paper
- metrics_all_methods.csv: RMSE, MaxAE, CRPS, coverage, and computation time of the 14 methods in all 640 combinations of the paper
- selected_kernels.csv: kernel and rank selected by LKGP-CKL in each combination (paper, with the search time; and the four example runs)

If you have any questions, please feel free to contact me: jaeseoky@sju.ac.kr (Jaeseok Jung).

Note) These source codes are developed in Python 3.12 with PyTorch 2.6.0 (CUDA 12.4) and GPyTorch 1.15.2. All results were obtained in float64 on NVIDIA RTX 6000 Ada GPUs; the selected kernel may differ on other GPU models, because the BIC is computed with random probe vectors.

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

[1] Latent Kronecker Gaussian process
- J.A. Lin, S. Ament, M. Balandat, D. Eriksson, J.M. Hernández-Lobato, E. Bakshy, Scalable Gaussian processes with latent Kronecker structure, Proceedings of the 42nd International Conference on Machine Learning (ICML), PMLR 267 (2025) 37730-37744.

[2] Compositional kernel learning
- D. Duvenaud, J.R. Lloyd, R. Grosse, J.B. Tenenbaum, Z. Ghahramani, Structure discovery in nonparametric regression through compositional kernel search, Proceedings of the 30th International Conference on Machine Learning (ICML), PMLR 28 (3) (2013) 1166-1174.

[3] Best-first tree search of compositional kernel learning (used in this repository)
- S.S. Jin, Accelerating Gaussian process surrogate modeling using compositional kernel learning and multi-stage sampling framework, Applied Soft Computing 104 (2021) 106909.

[4] KW51 bridge data
- K. Maes, G. Lombaert, Monitoring railway bridge KW51 before, during, and after retrofitting, Journal of Bridge Engineering 26 (3) (2021) 04721001. Data: https://doi.org/10.5281/zenodo.3745914

[5] Z24 bridge data
- B. Peeters, G. De Roeck, One-year monitoring of the Z24-Bridge: environmental effects versus damage events, Earthquake Engineering and Structural Dynamics 30 (2) (2001) 149-171.
