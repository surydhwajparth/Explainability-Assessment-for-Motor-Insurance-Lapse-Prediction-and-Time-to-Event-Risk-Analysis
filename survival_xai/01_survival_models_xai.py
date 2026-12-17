"""
Phase II - Step 1: Survival models, evaluation and horizon-specific SHAP
=======================================================================
Trains and compares four time-to-lapse models on the customer-level cohort
built by 00_prepare_survival_cohort.py, then explains each model's predicted
lapse probability at 3, 6 and 12 months with model-agnostic permutation SHAP.

Pipeline (paper Sections 3.2 and 3.4-3.6)
-----------------------------------------
  1. Cohort      : one row per customer; baseline = first Date_last_renewal;
                   out-of-time split (baseline < 2018-01-22 -> train, else test).
  2. Features    : 52 leakage-safe engineered features from the baseline record
                   (same feature set as Phase I); median imputation + scaling for
                   numeric, one-hot for categorical; fitted on the training cohort.
  3. Models      : Cox PH (scikit-survival, ridge-penalised)
                   Random Survival Forest (scikit-survival)
                   DeepHit (single event; PyTorch; likelihood + ranking loss)
                   SurvTRACE-style Transformer (single event; feature tokens ->
                   Transformer encoder -> discrete-time hazards; PyTorch)
  4. Evaluation  : on the test cohort, censoring distribution from the training cohort
                   - Harrell's C-index (risk = predicted 12-month lapse probability)
                   - Uno's IPCW C-index
                   - time-dependent AUC at 90 and 180 days and their
                     survival-weighted mean
                   - Integrated Brier Score over 90-180 days
                   - 95% bootstrap CIs (B resamples of the test cohort)
  5. Explanation : permutation SHAP of F(t|x) = 1 - S(t|x) at 90, 180, 365 days.

Input
-----
  Motor vehicle insurance data.csv  (repository root)

Outputs (survival_xai/results/)
-------
  tables/table4_survival_model_comparison.csv            Table 4
  tables/table5_shap_horizon_importance_all_models.csv   Table 5 (all models)
  figures/shap_{3,6,12}_month/<model>.png                Fig. 4 panels
  details/   (git-ignored) test predictions, calibration deciles,
             training histories, per-model SHAP importance

Run
---
  python survival_xai/01_survival_models_xai.py            # full run
  python survival_xai/01_survival_models_xai.py --quick    # fast smoke test

A CUDA GPU is used for DeepHit and SurvTRACE when available.
"""

import argparse
import importlib.util
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (concordance_index_censored, concordance_index_ipcw,
                            cumulative_dynamic_auc, integrated_brier_score)
from sksurv.util import Surv

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Paths and configuration
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parent
OUT_DIR = BASE_DIR / "results"
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
DET_DIR = OUT_DIR / "details"

SEED = 42

HORIZONS = {"3_month": 90, "6_month": 180, "12_month": 365}   # prediction / SHAP
EVAL_TIMES = [90, 180]            # evaluable horizons (test follow-up <= 365 days)
IBS_RANGE = (90, 180)

CATEGORICAL = ["Distribution_channel", "Payment", "Type_risk", "Area",
               "Second_driver", "N_doors", "Type_fuel"]
NUMERIC = [
    "Seniority", "Policies_in_force", "Max_policies", "Max_products", "Premium",
    "Cost_claims_year", "N_claims_year", "N_claims_history", "R_Claims_history",
    "Year_matriculation", "Power", "Cylinder_capacity", "Value_vehicle", "Length",
    "Weight", "contract_year", "contract_month", "contract_quarter", "renewal_dow",
    "customer_tenure_days", "days_to_next_renewal", "driver_age", "licence_age",
    "vehicle_age", "policy_utilization", "product_utilization", "claim_frequency",
    "claim_severity", "claim_ratio_premium", "claims_history_rate",
    "premium_per_policy", "value_to_premium", "log1p_Premium",
    "log1p_Cost_claims_year", "log1p_N_claims_year", "log1p_N_claims_history",
    "log1p_R_Claims_history", "log1p_Value_vehicle", "log1p_Power",
    "log1p_Cylinder_capacity", "log1p_Weight", "log1p_customer_tenure_days",
    "premium_claim_interaction", "seniority_claim_interaction",
    "vehicle_value_age_interaction",
]

CFG = {
    "cox_alpha": 0.1,
    "rsf_n_estimators": 100, "rsf_min_samples_split": 100,
    "rsf_min_samples_leaf": 50, "rsf_max_features": "sqrt",
    "n_time_bins": 50,                      # discrete-time grid for deep models
    "val_fraction": 0.15,                   # validation customers from training cohort
    "batch_size": 256, "max_epochs": 100, "patience": 10,
    "lr": 1e-3, "weight_decay": 1e-4,
    "deephit_hidden": [128, 64], "deephit_dropout": 0.2,
    "deephit_alpha": 0.2, "deephit_sigma": 0.1,
    "trace_d_model": 32, "trace_heads": 4, "trace_layers": 2, "trace_dropout": 0.1,
    "n_bootstrap": 1000,
    "shap_n_explain": 200, "shap_n_background": 50,
}

MODEL_KEYS = {  # display name -> (folder/file key, table-5 key)
    "Cox PH": ("cox_ph", "Cox_PH"),
    "Random Survival Forest": ("rsf", "RSF"),
    "DeepHit": ("deephit", "DeepHit"),
    "SurvTRACE": ("survtrace", "SurvTRACE"),
}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# 1. Cohort (re-uses step 00)
# ----------------------------------------------------------------------------
def load_step00():
    spec = importlib.util.spec_from_file_location(
        "prepare_cohort", BASE_DIR / "00_prepare_survival_cohort.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------
# 2. Feature engineering (baseline record; same definitions as Phase I)
# ----------------------------------------------------------------------------
def safe_div(a, b):
    b = np.asarray(b, dtype=float)
    return np.divide(np.asarray(a, dtype=float), np.where(np.abs(b) < 1e-9, np.nan, b))


def engineer_features(c: pd.DataFrame) -> pd.DataFrame:
    df = c.copy()
    last = df["Date_last_renewal"]
    df["contract_year"] = last.dt.year
    df["contract_month"] = last.dt.month
    df["contract_quarter"] = last.dt.quarter
    df["renewal_dow"] = last.dt.dayofweek
    df["customer_tenure_days"] = (last - df["Date_start_contract"]).dt.days
    df["days_to_next_renewal"] = (df["Date_next_renewal"] - last).dt.days
    df["driver_age"] = (last - df["Date_birth"]).dt.days / 365.25
    df["licence_age"] = (last - df["Date_driving_licence"]).dt.days / 365.25
    df["vehicle_age"] = last.dt.year - df["Year_matriculation"]

    df["policy_utilization"] = safe_div(df["Policies_in_force"], df["Max_policies"])
    df["product_utilization"] = safe_div(df["Max_products"], df["Policies_in_force"])
    df["claim_frequency"] = safe_div(df["N_claims_year"], df["customer_tenure_days"] / 365.25)
    df["claim_severity"] = safe_div(df["Cost_claims_year"], df["N_claims_year"])
    df["claim_ratio_premium"] = safe_div(df["Cost_claims_year"], df["Premium"])
    df["claims_history_rate"] = safe_div(df["N_claims_history"], df["Seniority"])
    df["premium_per_policy"] = safe_div(df["Premium"], df["Policies_in_force"])
    df["value_to_premium"] = safe_div(df["Value_vehicle"], df["Premium"])

    for col in ["Premium", "Cost_claims_year", "N_claims_year", "N_claims_history",
                "R_Claims_history", "Value_vehicle", "Power", "Cylinder_capacity",
                "Weight", "customer_tenure_days"]:
        df[f"log1p_{col}"] = np.log1p(pd.to_numeric(df[col], errors="coerce").clip(lower=0))

    df["premium_claim_interaction"] = df["Premium"] * (1 + df["N_claims_year"])
    df["seniority_claim_interaction"] = df["Seniority"] * (1 + df["N_claims_history"])
    df["vehicle_value_age_interaction"] = df["Value_vehicle"] * (1 + df["vehicle_age"].clip(lower=0))

    X = df[NUMERIC + CATEGORICAL].copy()
    X[NUMERIC] = X[NUMERIC].astype(float).replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL:
        X[col] = X[col].map(lambda v: np.nan if pd.isna(v)
                            else str(int(v)) if isinstance(v, (int, float, np.integer, np.floating))
                            else str(v)).astype(object)
    return X


def build_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), CATEGORICAL),
    ])


# ----------------------------------------------------------------------------
# 3a. scikit-survival models
# ----------------------------------------------------------------------------
def step_at(fn_times, surv, times):
    """Evaluate right-continuous step survival curves at `times`."""
    idx = np.searchsorted(fn_times, times, side="right") - 1
    out = np.ones((surv.shape[0], len(times)))
    ok = idx >= 0
    out[:, ok] = surv[:, idx[ok]]
    return out


class SksurvWrapper:
    def __init__(self, model):
        self.model = model

    def fit(self, X, y, **_):
        self.model.fit(X, y)
        return self

    def survival(self, X, times, chunk=5000):
        times = np.asarray(times, dtype=float)
        out = []
        for s in range(0, len(X), chunk):
            surv = self.model.predict_survival_function(X[s:s + chunk], return_array=True)
            out.append(step_at(self.model.unique_times_, surv, times))
        return np.vstack(out)


# ----------------------------------------------------------------------------
# 3b. Deep discrete-time models (PyTorch)
# ----------------------------------------------------------------------------
def make_cuts(t_train, e_train, n_bins):
    """Grid c_0=0 < c_1 < ... from quantiles of training event times."""
    q = np.quantile(t_train[e_train == 1], np.linspace(0, 1, n_bins))
    cuts = np.unique(np.concatenate([[0.0], q, [t_train.max()]]))
    return cuts


def to_bin(t, cuts):
    """Bin j covers (c_{j-1}, c_j]; t = 0 falls in bin 0."""
    return np.clip(np.searchsorted(cuts, t, side="left"), 0, len(cuts) - 1)


class MLP(nn.Module):
    def __init__(self, d_in, hidden, d_out, dropout):
        super().__init__()
        layers, prev = [], d_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class SurvTraceNet(nn.Module):
    """Single-event SurvTRACE-style network: each feature is a token,
    a [CLS] token summarises them, and a head outputs discrete hazards."""

    def __init__(self, n_features, n_bins, d_model, n_heads, n_layers, dropout):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.b = nn.Parameter(torch.zeros(n_features, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model),
                                  nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, n_bins))

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.w + self.b                      # [B, F, D]
        h = torch.cat([self.cls.expand(len(x), -1, -1), tok], dim=1)
        return self.head(self.encoder(h)[:, 0])                       # hazard logits


def deephit_loss(logits, idx, event, alpha, sigma):
    """DeepHit single-event loss: likelihood + pairwise ranking."""
    pmf = torch.softmax(logits, dim=1)                # last column = mass beyond grid
    cdf = torch.cumsum(pmf, dim=1)
    rows = torch.arange(len(idx), device=logits.device)
    ll_event = torch.log(pmf[rows, idx].clamp_min(1e-8))
    ll_cens = torch.log((1 - cdf[rows, idx]).clamp_min(1e-8))
    nll = -torch.where(event > 0.5, ll_event, ll_cens).mean()

    F_at = cdf[:, idx]                                # F_at[j, i] = F_j(T_i)
    diag = F_at.diagonal()
    # comparable[i, j]: customer i lapsed and T_i < T_j
    comparable = (event > 0.5).unsqueeze(1) & (idx.unsqueeze(1) < idx.unsqueeze(0))
    if comparable.any():
        diff = diag.unsqueeze(1) - F_at.T             # F_i(T_i) - F_j(T_i)
        rank = torch.exp(-diff / sigma)[comparable].mean()
    else:
        rank = torch.zeros((), device=logits.device)
    return nll + alpha * rank


def hazard_nll(logits, idx, event):
    """Discrete-time hazard likelihood (censored: survive through bin idx)."""
    log_h = torch.nn.functional.logsigmoid(logits)
    log_1mh = torch.nn.functional.logsigmoid(-logits)
    cum = torch.cumsum(log_1mh, dim=1)
    rows = torch.arange(len(idx), device=logits.device)
    prev = torch.where(idx > 0, cum[rows, (idx - 1).clamp_min(0)], torch.zeros_like(idx, dtype=cum.dtype))
    ll_event = prev + log_h[rows, idx]
    ll_cens = cum[rows, idx]
    return -torch.where(event > 0.5, ll_event, ll_cens).mean()


class DeepDiscreteModel:
    def __init__(self, kind, n_features, cuts, device, cfg):
        self.kind, self.cuts, self.device, self.cfg = kind, cuts, device, cfg
        K = len(cuts)
        if kind == "deephit":
            self.net = MLP(n_features, cfg["deephit_hidden"], K + 1, cfg["deephit_dropout"])
        else:
            self.net = SurvTraceNet(n_features, K, cfg["trace_d_model"], cfg["trace_heads"],
                                    cfg["trace_layers"], cfg["trace_dropout"])
        self.net.to(device)
        self.history = []

    def _loss(self, logits, idx, ev):
        if self.kind == "deephit":
            return deephit_loss(logits, idx, ev, self.cfg["deephit_alpha"], self.cfg["deephit_sigma"])
        return hazard_nll(logits, idx, ev)

    def fit(self, X, y, X_val=None, y_val=None):
        cfg, dev = self.cfg, self.device
        def tensors(X_, y_):
            return (torch.tensor(X_, dtype=torch.float32),
                    torch.tensor(to_bin(y_["time"], self.cuts), dtype=torch.long),
                    torch.tensor(y_["event"].astype(float), dtype=torch.float32))
        Xt, it, et = tensors(X, y)
        Xv, iv, ev = tensors(X_val, y_val)
        opt = torch.optim.Adam(self.net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        best, best_state, wait = np.inf, None, 0
        g = torch.Generator().manual_seed(SEED)
        for epoch in range(1, cfg["max_epochs"] + 1):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=g)
            tot, n = 0.0, 0
            for s in range(0, len(perm), cfg["batch_size"]):
                b = perm[s:s + cfg["batch_size"]]
                if len(b) < 2:
                    continue
                loss = self._loss(self.net(Xt[b].to(dev)), it[b].to(dev), et[b].to(dev))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(b); n += len(b)
            val = self._val_loss(Xv, iv, ev)
            self.history.append({"epoch": epoch, "train_loss": tot / n, "val_loss": val})
            if val < best - 1e-4:
                best, wait = val, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= cfg["patience"]:
                    break
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _val_loss(self, Xv, iv, ev):
        self.net.eval()
        tot, n = 0.0, 0
        for s in range(0, len(Xv), 4096):
            sl = slice(s, s + 4096)
            tot += self._loss(self.net(Xv[sl].to(self.device)), iv[sl].to(self.device),
                              ev[sl].to(self.device)).item() * len(Xv[sl])
            n += len(Xv[sl])
        return tot / n

    @torch.no_grad()
    def survival(self, X, times, chunk=8192):
        self.net.eval()
        times = np.asarray(times, dtype=float)
        out = []
        for s in range(0, len(X), chunk):
            logits = self.net(torch.tensor(X[s:s + chunk], dtype=torch.float32, device=self.device))
            if self.kind == "deephit":
                surv = 1 - torch.cumsum(torch.softmax(logits, 1), 1)[:, :len(self.cuts)]
            else:
                surv = torch.cumprod(1 - torch.sigmoid(logits), 1)
            out.append(step_at(self.cuts, surv.clamp(0, 1).cpu().numpy(), times))
        return np.vstack(out)


# ----------------------------------------------------------------------------
# 4. Evaluation
# ----------------------------------------------------------------------------
def evaluate(model, X_te, y_tr, y_te):
    F = 1 - model.survival(X_te, [HORIZONS["12_month"]] + EVAL_TIMES)
    risk12, F_eval = F[:, 0], F[:, 1:]
    grid = np.arange(IBS_RANGE[0], IBS_RANGE[1] + 1, dtype=float)
    S_grid = model.survival(X_te, grid)
    return risk12, F_eval, S_grid, grid


def metric_row(risk12, F_eval, S_grid, grid, y_tr, y_te):
    c = concordance_index_censored(y_te["event"], y_te["time"], risk12)[0]
    c_uno = concordance_index_ipcw(y_tr, y_te, risk12)[0]
    aucs, mean_auc = cumulative_dynamic_auc(y_tr, y_te, F_eval, EVAL_TIMES)
    ibs = integrated_brier_score(y_tr, y_te, S_grid, grid)
    return {"C_index": c, "Uno_C_index": c_uno, "Mean_dynamic_AUC": mean_auc,
            "AUC_90d": aucs[0], "AUC_180d": aucs[1], "Integrated_Brier_Score": ibs}


def bootstrap_ci(risk12, F_eval, y_tr, y_te, B, rng):
    cs, aucs = [], []
    n = len(y_te)
    for _ in range(B):
        b = rng.integers(0, n, n)
        yb = y_te[b]
        try:
            cs.append(concordance_index_censored(yb["event"], yb["time"], risk12[b])[0])
            aucs.append(cumulative_dynamic_auc(y_tr, yb, F_eval[b], EVAL_TIMES)[1])
        except Exception:
            continue
    q = lambda v: np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
    (c_lo, c_hi), (a_lo, a_hi) = q(cs), q(aucs)
    return {"C_index_CI_low": c_lo, "C_index_CI_high": c_hi,
            "Mean_dynamic_AUC_CI_low": a_lo, "Mean_dynamic_AUC_CI_high": a_hi}


def calibration_table(F_h, y_te, t, model_name, h_name):
    obs = ((y_te["event"]) & (y_te["time"] <= t)).astype(float)
    d = pd.DataFrame({"pred": F_h, "obs": obs})
    d["decile"] = pd.qcut(d["pred"].rank(method="first"), 10, labels=False)
    g = d.groupby("decile").agg(mean_predicted=("pred", "mean"),
                                observed_rate=("obs", "mean"), n=("obs", "size")).reset_index()
    g.insert(0, "horizon", h_name); g.insert(0, "model", model_name)
    return g


# ----------------------------------------------------------------------------
# 5. Horizon-specific permutation SHAP
# ----------------------------------------------------------------------------
def explain(model, X_bg, X_ex, feature_names):
    times = list(HORIZONS.values())
    f = lambda X: 1 - model.survival(np.asarray(X, dtype=float), times)
    masker = shap.maskers.Independent(X_bg, max_samples=len(X_bg))
    explainer = shap.PermutationExplainer(f, masker, seed=SEED)
    sv = explainer(X_ex, max_evals=2 * X_ex.shape[1] + 1, silent=True)
    return sv.values, sv.base_values          # [n, p, 3], [n, 3]


def beeswarm(values, base, X_ex, feature_names, title, path):
    exp = shap.Explanation(values=values, base_values=base, data=X_ex,
                           feature_names=feature_names)
    plt.figure()
    shap.plots.beeswarm(exp, max_display=16, show=False)
    plt.title(title, fontsize=9)
    plt.gcf().savefig(path, dpi=200, bbox_inches="tight")
    plt.close("all")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="small smoke test (subsampled training, few epochs/trees)")
    ap.add_argument("--no-shap", action="store_true")
    ap.add_argument("--n-bootstrap", type=int, default=None)
    ap.add_argument("--models", nargs="+", default=list(MODEL_KEYS),
                    choices=list(MODEL_KEYS))
    args = ap.parse_args()

    cfg = dict(CFG)
    if args.quick:
        cfg.update(rsf_n_estimators=10, max_epochs=3, patience=2, n_bootstrap=20,
                   shap_n_explain=10, shap_n_background=5)
    if args.n_bootstrap is not None:
        cfg["n_bootstrap"] = args.n_bootstrap

    set_seed()
    for d in (TAB_DIR, DET_DIR, *[FIG_DIR / f"shap_{h}" for h in HORIZONS]):
        d.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. cohort -----------------------------------------------------------
    step00 = load_step00()
    cohort, _ = step00.build_cohort(step00.load_raw(step00.RAW_PATH))
    train_c = cohort[cohort["split"] == "train"].reset_index(drop=True)
    test_c = cohort[cohort["split"] == "test"].reset_index(drop=True)
    if args.quick:
        train_c = train_c.sample(6000, random_state=SEED).reset_index(drop=True)
    print(f"Train customers: {len(train_c):,} (events {train_c.event.sum():,}) | "
          f"Test customers: {len(test_c):,} (events {test_c.event.sum():,})")

    # 2. features ---------------------------------------------------------
    pre = build_preprocessor()
    X_tr = pre.fit_transform(engineer_features(train_c))
    X_te = pre.transform(engineer_features(test_c))
    feature_names = list(pre.get_feature_names_out())
    y_tr = Surv.from_arrays(train_c["event"].astype(bool), train_c["duration_days"].astype(float))
    y_te = Surv.from_arrays(test_c["event"].astype(bool), test_c["duration_days"].astype(float))
    print(f"Features after encoding: {len(feature_names)}")

    # validation customers for early stopping of the deep models
    rng = np.random.default_rng(SEED)
    val_mask = rng.random(len(X_tr)) < cfg["val_fraction"]
    cuts = make_cuts(y_tr["time"][~val_mask], y_tr["event"][~val_mask], cfg["n_time_bins"])

    builders = {
        "Cox PH": lambda: SksurvWrapper(CoxPHSurvivalAnalysis(alpha=cfg["cox_alpha"], ties="efron")),
        "Random Survival Forest": lambda: SksurvWrapper(RandomSurvivalForest(
            n_estimators=cfg["rsf_n_estimators"], min_samples_split=cfg["rsf_min_samples_split"],
            min_samples_leaf=cfg["rsf_min_samples_leaf"], max_features=cfg["rsf_max_features"],
            n_jobs=-1, random_state=SEED)),
        "DeepHit": lambda: DeepDiscreteModel("deephit", X_tr.shape[1], cuts, device, cfg),
        "SurvTRACE": lambda: DeepDiscreteModel("survtrace", X_tr.shape[1], cuts, device, cfg),
    }

    # 3-4. train and evaluate -----------------------------------------------
    rows, preds, calib, models = [], {"event": y_te["event"].astype(int),
                                      "duration_days": y_te["time"]}, [], {}
    boot_rng = np.random.default_rng(SEED)
    for name in args.models:
        key, tkey = MODEL_KEYS[name]
        print(f"\n== {name} ==")
        t0 = time.time()
        m = builders[name]()
        if isinstance(m, DeepDiscreteModel):
            set_seed()
            m.fit(X_tr[~val_mask], y_tr[~val_mask], X_tr[val_mask], y_tr[val_mask])
            pd.DataFrame(m.history).to_csv(DET_DIR / f"training_history_{key}.csv", index=False)
        else:
            m.fit(X_tr, y_tr)
        print(f"  trained in {time.time() - t0:.1f}s")
        models[name] = m

        risk12, F_eval, S_grid, grid = evaluate(m, X_te, y_tr, y_te)
        row = {"Model": name, **metric_row(risk12, F_eval, S_grid, grid, y_tr, y_te)}
        row.update(bootstrap_ci(risk12, F_eval, y_tr, y_te, cfg["n_bootstrap"], boot_rng))
        rows.append(row)
        print("  " + "  ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "Model"))

        F_h = 1 - m.survival(X_te, list(HORIZONS.values()))
        for j, h in enumerate(HORIZONS):
            preds[f"{tkey}_lapse_prob_{h}"] = F_h[:, j]
            calib.append(calibration_table(F_h[:, j], y_te, HORIZONS[h], name, h))

    cols = ["Model", "C_index", "C_index_CI_low", "C_index_CI_high", "Mean_dynamic_AUC",
            "Mean_dynamic_AUC_CI_low", "Mean_dynamic_AUC_CI_high", "AUC_90d", "AUC_180d",
            "Integrated_Brier_Score", "Uno_C_index"]
    table4 = pd.DataFrame(rows)[cols]
    table4.to_csv(TAB_DIR / "table4_survival_model_comparison.csv", index=False)
    pd.DataFrame(preds).to_csv(DET_DIR / "test_lapse_predictions.csv", index=False)
    pd.concat(calib).to_csv(DET_DIR / "calibration_deciles.csv", index=False)
    print("\n" + table4.round(4).to_string(index=False))

    # 5. SHAP ------------------------------------------------------------
    if not args.no_shap:
        rng = np.random.default_rng(SEED)
        X_bg = X_tr[rng.choice(len(X_tr), cfg["shap_n_background"], replace=False)]
        X_ex = X_te[rng.choice(len(X_te), min(cfg["shap_n_explain"], len(X_te)), replace=False)]
        table5 = []
        for name, m in models.items():
            key, tkey = MODEL_KEYS[name]
            t0 = time.time()
            values, base = explain(m, X_bg, X_ex, feature_names)
            print(f"SHAP {name}: {time.time() - t0:.1f}s")
            imp = pd.DataFrame({"feature": feature_names})
            for j, h in enumerate(HORIZONS):
                imp[f"SHAP_{h}"] = np.abs(values[:, :, j]).mean(axis=0)
                beeswarm(values[:, :, j], base[:, j], X_ex, feature_names,
                         f"{name} — SHAP beeswarm — lapse probability by {h.replace('_', ' ')}",
                         FIG_DIR / f"shap_{h}" / f"{key}.png")
            imp.to_csv(DET_DIR / f"shap_importance_{key}.csv", index=False)
            imp["model"] = tkey
            table5.append(imp)
        pd.concat(table5).to_csv(TAB_DIR / "table5_shap_horizon_importance_all_models.csv", index=False)

    with open(DET_DIR / "run_config.json", "w") as fh:
        json.dump({"config": cfg, "quick": args.quick, "device": str(device),
                   "horizons_days": HORIZONS, "eval_times": EVAL_TIMES,
                   "ibs_range": IBS_RANGE, "n_time_bins_used": int(len(cuts))}, fh, indent=2)
    print(f"\nOutputs written to {OUT_DIR}")


if __name__ == "__main__":
    main()
