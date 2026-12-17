# A Two-Phase Explainability Assessment for Motor Insurance Lapse Prediction and Time-to-Event Risk Analysis

Code, results and figures for the paper:

> P. Surydhwaj, M. K. Pandey, S. Sanyam, K. Yadav, Neeraj Kumar, R. Perry, Mayank.
> **A Two-Phase Explainability Assessment for Motor Insurance Lapse Prediction and Time-to-Event Risk Analysis.**
> Accepted in the 8th International Conference on Soft Computing and its Engineering Applications from 8-10 December 2026, at Singapore (icSoftComp 2026). <!-- TODO: add proceedings volume, pages and DOI once published -->

The framework answers three questions for each policyholder: **who** is likely to lapse (Phase I – classification),
**when** the lapse may occur (Phase II – survival analysis), and **why** (SHAP-based explainability in both phases).

![Methodological framework](paper/paper_figures/fig1_methodology_framework.png)

## Repository structure

```
motor-insurance-lapse-xai/
├── README.md
├── CITATION.cff
├── requirements.txt
├── .gitignore
│
├── classification_xai/                   # Phase I: lapse classification + explainability
│   ├── classification_xai.py
│   └── results/
│       ├── tables/
│       └── figures/
│
├── survival_xai/                         # Phase II: time-to-lapse analysis + explainability
│   ├── 00_prepare_survival_cohort.py     # cohort construction + out-of-time split
│   ├── 01_survival_models_xai.py         # Cox PH, RSF, DeepHit, SurvTRACE; evaluation; horizon SHAP
│   └── results/
│       ├── tables/
│       └── figures/
│           ├── shap_3_month/             # one SHAP beeswarm per model:
│           ├── shap_6_month/             #   cox_ph, rsf, deephit, survtrace
│           └── shap_12_month/
│
└── paper/
    ├── paper_figures/                    # figures exactly as they appear in the paper
    └── paper_pdf/                        # paper PDF (added after publication)
```

## Data

Both phases use only the open-access **Dataset of an actual motor vehicle insurance portfolio**, Version 2
(J. Segura-Gisbert, J. Lledó, J. M. Pavía), Mendeley Data:
https://data.mendeley.com/datasets/5cxyb5fp4f/2 (DOI: [10.17632/5cxyb5fp4f.2](https://doi.org/10.17632/5cxyb5fp4f.2)).

Download `Motor vehicle insurance data.csv` and place it in the repository root. All cleaning, feature engineering and modelling are done by the code.

## Setup

```bash
git clone https://github.com/<your-username>/motor-insurance-lapse-xai.git
cd motor-insurance-lapse-xai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
# Phase I – classification with explainability
python classification_xai/classification_xai.py

# Phase II – survival analysis with explainability
python survival_xai/00_prepare_survival_cohort.py
python survival_xai/01_survival_models_xai.py            # add --quick for a ~1 min smoke test
```

Each script writes to the `results/` folder next to it. A CUDA GPU is used for the deep models when available.
Run diagnostics (predictions, calibration, training histories, the cohort file) go to `survival_xai/results/details/`,
which is git-ignored.

## Method summary

**Features (both phases).** 52 leakage-safe features engineered from each policy record: tenure, renewal
interval and calendar terms; driver, licence and vehicle age; claim frequency, severity, claim-to-premium ratio and
claims-history rate; policy/product utilisation, premium per policy and value-to-premium ratio; interactions
between premium, claims, seniority, vehicle value and age; and log transforms of skewed variables.
`ID`, `Lapse` and `Date_lapse` are never used as predictors.

**Phase I – classification.** Target `Lapse > 0`; customer-grouped 80/20 split and five-fold grouped
cross-validation. Models: Logistic Regression, LightGBM, XGBoost, Neural Network (MLP), Stacked Ensemble,
Tabular Transformer. Decision thresholds tuned on validation data. SHAP for the supported models; permutation importance for the Tabular Transformer.

Explanation: Permutation SHAP plots shows features importance for the predicted classification model separately.

**Phase II – survival analysis.**

| Item | Definition |
|---|---|
| Unit | customer (`ID`), covariates from the baseline record |
| Baseline | first observed `Date_last_renewal` |
| Event | customer ever has `Lapse > 0` with an exact `Date_lapse` on/after baseline |
| Censoring | last observed `Date_next_renewal` for never-lapsed customers |
| Excluded | lapsed customers with no `Date_lapse` (2,255) or lapsing before baseline (9) → 51,238 customers |
| Split | out-of-time: baseline before 2018-01-22 → train (40,967), otherwise → test (10,271) |
| Models | Cox PH, Random Survival Forest, DeepHit, SurvTRACE-style Transformer (single event) |
| Metrics | Harrell's C-index (risk = predicted 12-month lapse probability), time-dependent AUC at 90 and 180 days and their mean, IBS over 90–180 days, 95 % bootstrap CIs |
| Explanation | permutation SHAP of the predicted lapse probability at 3, 6 and 12 months (90, 180, 365 days) |

All model settings are in the `CFG` dictionary at the top of `01_survival_models_xai.py`.


## Citation

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)).

## License

<!-- TODO: choose a license for the code (e.g. MIT). -->
