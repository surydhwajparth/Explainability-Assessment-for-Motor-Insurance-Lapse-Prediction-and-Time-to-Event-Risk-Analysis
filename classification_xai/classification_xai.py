
"""
Motor Insurance Lapse Classification — Phase 1
================================================
End-to-end pipeline for:
  1. Leakage-safe preprocessing + feature engineering
  2. Customer-level stratified train/test split
  3. StratifiedGroupKFold CV
  4. LogReg, LightGBM, XGBoost, Stacked Ensemble, MLP, Tabular Transformer
  5. SMOTE/class weighting where appropriate
  6. Threshold tuning against an explicit ROI/cost model
  7. Classification reports + ROC/PR/ROI/confusion/feature-importance plots
  8. SHAP where supported; permutation importance as a model-agnostic fallback

IMPORTANT:
- Target is binary: Lapse > 0 = 1 (any lapse).
- ID is excluded from predictors and is used only for grouped splitting.
- Date_lapse is excluded because it is an outcome/post-outcome field.
- The pipeline keeps all observations from a customer in only one split/fold.
"""

from pathlib import Path
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score, recall_score,
    f1_score, accuracy_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
REPO_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_DIR / "Motor vehicle insurance data.csv"   # place the Mendeley file in the repository root
OUT_DIR = Path(__file__).resolve().parent / "results"
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
for _d in (TAB_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------- Configuration -----------------------------

N_SPLITS = 5
TEST_FOLD = 0
N_JOBS = 4

# ROI / cost model.
# These are explicit assumptions, not claims about the insurer's true economics.
# TP = correctly identified lapse prevented through retention action.
# FP = unnecessary retention action.
# FN = missed lapse / lost contribution.
TP_VALUE = 250.0
FP_COST = 15.0
FN_COST = 180.0
TN_VALUE = 0.0

# SMOTE is applied to linear/MLP models. For tree models, class weighting is used
# because synthetic observations can be less useful for tree splits.
USE_SMOTE = True

# Transformer training controls.
TRANSFORMER_EPOCHS = 12
TRANSFORMER_BATCH_SIZE = 1024
TRANSFORMER_LR = 1e-3
TRANSFORMER_D_MODEL = 64
TRANSFORMER_HEADS = 4
TRANSFORMER_LAYERS = 2
TRANSFORMER_DROPOUT = 0.15
TRANSFORMER_PATIENCE = 3

# Explainability controls.
EXPLAIN_SAMPLE = 1500
PERM_REPEATS = 5

# ----------------------------- Utilities -----------------------------

def save_json(obj, path):
    def convert(x):
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        return x
    path.write_text(json.dumps(obj, indent=2, default=convert), encoding="utf-8")


def safe_div(a, b):
    b = np.asarray(b)
    return np.divide(a, np.where(np.abs(b) < 1e-9, np.nan, b))


def normalize_binary_target(y):
    # Any positive Lapse value is treated as a lapse event.
    return (pd.to_numeric(y, errors="coerce").fillna(0) > 0).astype(int)


# ----------------------------- Feature Engineering -----------------------------

def engineer_features(raw):
    df = raw.copy()

    date_cols = [
        "Date_start_contract", "Date_last_renewal", "Date_next_renewal",
        "Date_birth", "Date_driving_licence", "Date_lapse"
    ]
    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], dayfirst=True, errors="coerce")

    # Target and identifiers
    df["target_lapse"] = normalize_binary_target(df["Lapse"])

    # Leakage controls: ID is only for grouping; Date_lapse is outcome/post-outcome.
    group_id = df["ID"].copy()

    # Calendar / tenure features available at prediction time.
    df["contract_year"] = df["Date_last_renewal"].dt.year
    df["contract_month"] = df["Date_last_renewal"].dt.month
    df["contract_quarter"] = df["Date_last_renewal"].dt.quarter
    df["renewal_dow"] = df["Date_last_renewal"].dt.dayofweek

    df["customer_tenure_days"] = (
        df["Date_last_renewal"] - df["Date_start_contract"]
    ).dt.days
    df["days_to_next_renewal"] = (
        df["Date_next_renewal"] - df["Date_last_renewal"]
    ).dt.days

    df["driver_age"] = (
        df["Date_last_renewal"] - df["Date_birth"]
    ).dt.days / 365.25
    df["licence_age"] = (
        df["Date_last_renewal"] - df["Date_driving_licence"]
    ).dt.days / 365.25
    df["vehicle_age"] = (
        df["Date_last_renewal"].dt.year - df["Year_matriculation"]
    )

    # Insurance / claims ratios.
    df["policy_utilization"] = safe_div(
        df["Policies_in_force"], df["Max_policies"]
    )
    df["product_utilization"] = safe_div(
        df["Max_products"], df["Policies_in_force"]
    )
    df["claim_frequency"] = safe_div(
        df["N_claims_year"], df["customer_tenure_days"] / 365.25
    )
    df["claim_severity"] = safe_div(
        df["Cost_claims_year"], df["N_claims_year"]
    )
    df["claim_ratio_premium"] = safe_div(
        df["Cost_claims_year"], df["Premium"]
    )
    df["claims_history_rate"] = safe_div(
        df["N_claims_history"], df["Seniority"]
    )
    df["premium_per_policy"] = safe_div(
        df["Premium"], df["Policies_in_force"]
    )
    df["value_to_premium"] = safe_div(
        df["Value_vehicle"], df["Premium"]
    )

    # Log transforms for highly skewed monetary/count variables.
    for c in [
        "Premium", "Cost_claims_year", "N_claims_year", "N_claims_history",
        "R_Claims_history", "Value_vehicle", "Power", "Cylinder_capacity",
        "Weight", "customer_tenure_days"
    ]:
        if c in df.columns:
            df[f"log1p_{c}"] = np.log1p(pd.to_numeric(df[c], errors="coerce").clip(lower=0))

    # Interactions that are meaningful for retention risk.
    df["premium_claim_interaction"] = df["Premium"] * (1 + df["N_claims_year"])
    df["seniority_claim_interaction"] = df["Seniority"] * (1 + df["N_claims_history"])
    df["vehicle_value_age_interaction"] = df["Value_vehicle"] * (1 + df["vehicle_age"].clip(lower=0))

    # Remove raw date objects and leakage/identifier fields.
    drop_cols = [
        "ID", "Lapse", "Date_lapse", "target_lapse",
        "Date_start_contract", "Date_last_renewal",
        "Date_next_renewal", "Date_birth", "Date_driving_licence"
    ]
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])
    feature_df = feature_df.replace([np.inf, -np.inf], np.nan)

    return feature_df, df["target_lapse"], group_id


# ----------------------------- Preprocessing -----------------------------

def build_preprocessor(X):
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numerical = [c for c in X.columns if c not in categorical]

    try:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SkPipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numerical),
            ("cat", SkPipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", ohe)
            ]), categorical)
        ],
        remainder="drop"
    )
    return preprocessor, numerical, categorical


# ----------------------------- ROI / threshold tuning -----------------------------

def roi_from_predictions(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    roi = (
        tp * TP_VALUE
        + tn * TN_VALUE
        - fp * FP_COST
        - fn * FN_COST
    )
    total_cost = fp * FP_COST + fn * FN_COST
    return {
        "threshold": float(threshold),
        "roi": float(roi),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "total_cost": float(total_cost)
    }


def tune_threshold(y_true, proba):
    thresholds = np.linspace(0.05, 0.95, 181)
    rows = [roi_from_predictions(y_true, proba, t) for t in thresholds]
    table = pd.DataFrame(rows)
    best = table.loc[table["roi"].idxmax()].to_dict()
    return float(best["threshold"]), table


def evaluate_binary(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "AUC": roc_auc_score(y_true, proba),
        "PR_AUC": average_precision_score(y_true, proba),
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1": f1_score(y_true, pred, zero_division=0),
        "ROI": roi_from_predictions(y_true, proba, threshold)["roi"],
        "Threshold": threshold
    }


# ----------------------------- Model definitions -----------------------------

def make_models(pos_weight):
    models = {}

    lr_base = LogisticRegression(
        max_iter=1000, class_weight="balanced",
        solver="liblinear", random_state=RANDOM_STATE
    )
    if USE_SMOTE:
        models["Logistic Regression"] = ImbPipeline([
            ("preprocess", None),  # replaced after split
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", lr_base)
        ])
    else:
        models["Logistic Regression"] = ImbPipeline([
            ("preprocess", None),
            ("model", lr_base)
        ])

    models["LightGBM"] = SkPipeline([
        ("preprocess", None),
        ("model", LGBMClassifier(
            n_estimators=500, learning_rate=0.04, num_leaves=31,
            subsample=0.85, colsample_bytree=0.85,
            reg_alpha=0.2, reg_lambda=1.0,
            scale_pos_weight=pos_weight,
            random_state=RANDOM_STATE, n_jobs=N_JOBS,
            verbosity=-1
        ))
    ])

    models["XGBoost"] = SkPipeline([
        ("preprocess", None),
        ("model", XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85,
            min_child_weight=3, reg_lambda=1.0,
            objective="binary:logistic", eval_metric="logloss",
            scale_pos_weight=pos_weight,
            random_state=RANDOM_STATE, n_jobs=N_JOBS
        ))
    ])

    if USE_SMOTE:
        models["Neural Network"] = ImbPipeline([
            ("preprocess", None),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", MLPClassifier(
                hidden_layer_sizes=(256, 128), activation="relu",
                alpha=1e-4, batch_size=1024, learning_rate_init=1e-3,
                max_iter=60, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=6, random_state=RANDOM_STATE
            ))
        ])
    else:
        models["Neural Network"] = SkPipeline([
            ("preprocess", None),
            ("model", MLPClassifier(
                hidden_layer_sizes=(256, 128), activation="relu",
                alpha=1e-4, batch_size=1024, learning_rate_init=1e-3,
                max_iter=60, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=6, random_state=RANDOM_STATE
            ))
        ])

    return models


# ----------------------------- Tabular Transformer -----------------------------

def train_transformer(X_train, y_train, X_val, y_val, feature_names):
    import torch
    import torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    device = "cuda" if torch.cuda.is_available() else "cpu"

    class TabTransformer(nn.Module):
        def __init__(self, n_features, d_model, nhead, layers, dropout):
            super().__init__()
            self.feature_proj = nn.Linear(1, d_model)
            self.feature_embedding = nn.Parameter(torch.randn(1, n_features, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dropout=dropout,
                batch_first=True, activation="gelu", norm_first=True
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Sequential(
                nn.Linear(d_model, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1)
            )

        def forward(self, x):
            # x: [batch, features]
            z = self.feature_proj(x.unsqueeze(-1))
            z = z + self.feature_embedding[:, :x.shape[1], :]
            z = self.encoder(z)
            z = self.norm(z.mean(dim=1))
            return self.head(z).squeeze(-1)

    torch.manual_seed(RANDOM_STATE)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(RANDOM_STATE)

    model = TabTransformer(
        X_train.shape[1], TRANSFORMER_D_MODEL, TRANSFORMER_HEADS,
        TRANSFORMER_LAYERS, TRANSFORMER_DROPOUT
    ).to(device)

    # Class weighting rather than synthetic SMOTE for transformer.
    pos = max(float(y_train.sum()), 1.0)
    neg = max(float(len(y_train) - y_train.sum()), 1.0)
    pos_weight = torch.tensor([neg / pos], device=device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRANSFORMER_LR, weight_decay=1e-4)

    tr_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train.values, dtype=torch.float32)
    )
    va_x = torch.tensor(X_val, dtype=torch.float32).to(device)
    va_y = torch.tensor(y_val.values, dtype=torch.float32).to(device)
    loader = DataLoader(tr_ds, batch_size=TRANSFORMER_BATCH_SIZE, shuffle=True)

    best_state = None
    best_val = np.inf
    bad_epochs = 0
    history = []

    for epoch in range(TRANSFORMER_EPOCHS):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_logits = model(va_x)
            val_loss = criterion(val_logits, va_y).item()

        history.append({"epoch": epoch + 1, "train_loss": np.mean(losses), "val_loss": val_loss})

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= TRANSFORMER_PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()

    def predict_proba(X):
        xx = torch.tensor(X, dtype=torch.float32).to(device)
        with torch.no_grad():
            logits = model(xx)
            return torch.sigmoid(logits).detach().cpu().numpy()

    return model, predict_proba, pd.DataFrame(history)


# ----------------------------- Explainability -----------------------------

def get_feature_names(preprocessor):
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return [f"feature_{i}" for i in range(preprocessor.transform(
            pd.DataFrame([{}])
        ).shape[1])]


def save_permutation_importance(model, X, y, feature_names, model_name):
    n = min(EXPLAIN_SAMPLE, len(X))
    idx = np.random.RandomState(RANDOM_STATE).choice(len(X), n, replace=False)
    Xs = X[idx]
    ys = np.asarray(y)[idx]

    try:
        result = permutation_importance(
            model, Xs, ys, scoring="roc_auc",
            n_repeats=PERM_REPEATS, random_state=RANDOM_STATE,
            n_jobs=N_JOBS
        )
        imp = pd.DataFrame({
            "feature": feature_names,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std
        }).sort_values("importance_mean", ascending=False)
        imp.to_csv(
            TAB_DIR / f"{model_name.lower().replace(' ', '_')}_permutation_importance.csv",
            index=False
        )
        return imp
    except Exception as e:
        print(f"[Explainability] permutation importance failed for {model_name}: {e}")
        return None


def save_shap_for_model(fitted_pipeline, X_raw, model_name):
    """
    SHAP is attempted for Logistic Regression, LightGBM and XGBoost.
    If SHAP cannot be calculated in the current environment/version,
    the pipeline still completes and permutation importance is retained.
    """
    try:
        import shap
        prep = fitted_pipeline.named_steps["preprocess"]
        model = fitted_pipeline.named_steps["model"]

        n = min(EXPLAIN_SAMPLE, len(X_raw))
        Xs_raw = X_raw.sample(n=n, random_state=RANDOM_STATE)
        Xs = prep.transform(Xs_raw)
        names = get_feature_names(prep)

        if model_name == "Logistic Regression":
            explainer = shap.LinearExplainer(model, Xs)
            values = explainer.shap_values(Xs)
            if isinstance(values, list):
                values = values[-1]
        elif model_name in ["LightGBM", "XGBoost"]:
            explainer = shap.TreeExplainer(model)
            values = explainer.shap_values(Xs)
            if isinstance(values, list):
                values = values[-1]
            elif np.ndim(values) == 3:
                values = values[:, :, -1]
        else:
            return

        mean_abs = np.abs(values).mean(axis=0)
        shap_df = pd.DataFrame({
            "feature": names,
            "mean_abs_shap": mean_abs
        }).sort_values("mean_abs_shap", ascending=False)
        shap_df.to_csv(
            TAB_DIR / f"{model_name.lower().replace(' ', '_')}_shap_importance.csv",
            index=False
        )

        top = shap_df.head(20).iloc[::-1]
        plt.figure(figsize=(9, 7))
        plt.barh(top["feature"], top["mean_abs_shap"])
        plt.title(f"SHAP importance — {model_name}")
        plt.xlabel("Mean |SHAP value|")
        plt.tight_layout()
        plt.savefig(
            FIG_DIR / f"{model_name.lower().replace(' ', '_')}_shap.png",
            dpi=180
        )
        plt.close()

    except Exception as e:
        print(f"[Explainability] SHAP failed for {model_name}: {e}")


# ----------------------------- Plots -----------------------------

def plot_target_distribution(y):
    counts = pd.Series(y).value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(["No lapse", "Lapse"], counts.values)
    plt.title("Target distribution")
    plt.ylabel("Rows")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_target_distribution.png", dpi=180)
    plt.close()


def plot_roc_pr(results, y_test, probas):
    plt.figure(figsize=(8, 6))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test,p):.3f})")
    plt.plot([0,1], [0,1], "--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curves — held-out test set")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_test_roc_curves.png", dpi=180)
    plt.close()

    plt.figure(figsize=(8, 6))
    for name, p in probas.items():
        precision, recall, _ = precision_recall_curve(y_test, p)
        plt.plot(recall, precision, label=f"{name} (AP={average_precision_score(y_test,p):.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–Recall curves — held-out test set")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_test_pr_curves.png", dpi=180)
    plt.close()


def plot_metric_comparison(results_df):
    metrics = ["AUC", "PR_AUC", "Precision", "Recall", "F1"]
    for metric in metrics:
        plt.figure(figsize=(9, 5))
        d = results_df.sort_values(metric, ascending=False)
        plt.bar(d["Model"], d[metric])
        plt.xticks(rotation=30, ha="right")
        plt.ylabel(metric)
        plt.title(f"Model comparison — {metric}")
        plt.tight_layout()
        plt.savefig(FIG_DIR / f"04_compare_{metric.lower()}.png", dpi=180)
        plt.close()

    plt.figure(figsize=(9, 5))
    d = results_df.sort_values("ROI", ascending=False)
    plt.bar(d["Model"], d["ROI"])
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("ROI")
    plt.title("Model comparison — test ROI")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_compare_roi.png", dpi=180)
    plt.close()


def plot_confusion_matrices(results, y_test):
    for name, r in results.items():
        cm = confusion_matrix(y_test, (r["proba"] >= r["threshold"]).astype(int), labels=[0,1])
        plt.figure(figsize=(5, 4))
        plt.imshow(cm)
        plt.title(f"Confusion matrix — {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.xticks([0,1], ["No lapse", "Lapse"])
        plt.yticks([0,1], ["No lapse", "Lapse"])
        for i in range(2):
            for j in range(2):
                plt.text(j, i, cm[i,j], ha="center", va="center")
        plt.tight_layout()
        plt.savefig(
            FIG_DIR / f"05_cm_{name.lower().replace(' ', '_')}.png",
            dpi=180
        )
        plt.close()


def plot_roi_curves(roi_tables):
    plt.figure(figsize=(9, 6))
    for name, table in roi_tables.items():
        plt.plot(table["threshold"], table["roi"], label=name)
    plt.xlabel("Decision threshold")
    plt.ylabel("ROI")
    plt.title("ROI as a function of decision threshold")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_roi_threshold_curves.png", dpi=180)
    plt.close()


# ----------------------------- Main pipeline -----------------------------

def main():
    print("=" * 80)
    print("MOTOR INSURANCE PHASE 1 — CLASSIFICATION")
    print("=" * 80)

    # Load semicolon-separated source.
    raw = pd.read_csv(DATA_PATH, sep=";")
    print(f"Raw shape: {raw.shape}")

    X_all, y_all, groups = engineer_features(raw)

    print(f"Engineered feature matrix: {X_all.shape}")
    print(f"Positive rate (Lapse > 0): {y_all.mean():.4f}")
    print(f"Unique customers: {groups.nunique()}")

    # Save a compact feature dictionary.
    save_json({
        "target": "target_lapse = 1 if Lapse > 0 else 0",
        "grouping": "ID",
        "excluded_from_features": ["ID", "Lapse", "Date_lapse"],
        "engineered_features": [c for c in X_all.columns if c not in raw.columns],
        "raw_predictor_columns": [c for c in raw.columns if c not in ["ID","Lapse","Date_lapse"]]
    }, TAB_DIR / "feature_dictionary.json")

    plot_target_distribution(y_all)

    # Outer held-out test: one stratified-group fold.
    outer = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    splits = list(outer.split(X_all, y_all, groups))
    train_idx, test_idx = splits[TEST_FOLD]

    X_train = X_all.iloc[train_idx].reset_index(drop=True)
    y_train = y_all.iloc[train_idx].reset_index(drop=True)
    g_train = groups.iloc[train_idx].reset_index(drop=True)

    X_test = X_all.iloc[test_idx].reset_index(drop=True)
    y_test = y_all.iloc[test_idx].reset_index(drop=True)

    print(f"Train rows: {len(X_train):,}")
    print(f"Test rows : {len(X_test):,}")
    print(f"Train positive rate: {y_train.mean():.4f}")
    print(f"Test positive rate : {y_test.mean():.4f}")

    # Preprocessor fitted only inside each CV/model fit.
    preprocessor_template, numerical, categorical = build_preprocessor(X_train)
    pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)

    models = make_models(pos_weight)

    # CV predictions and scores.
    cv = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    cv_summary = []
    oof_predictions = {}
    fitted_models = {}

    for model_name, model in models.items():
        print("\n" + "-" * 80)
        print(f"MODEL: {model_name}")
        print("-" * 80)

        fold_rows = []
        oof = np.zeros(len(X_train), dtype=float)

        for fold, (tr_idx, va_idx) in enumerate(cv.split(X_train, y_train, g_train), start=1):
            Xtr, Xva = X_train.iloc[tr_idx], X_train.iloc[va_idx]
            ytr, yva = y_train.iloc[tr_idx], y_train.iloc[va_idx]

            prep, _, _ = build_preprocessor(Xtr)
            fitted = clone(model)
            fitted.set_params(preprocess=prep)
            fitted.fit(Xtr, ytr)
            pva = fitted.predict_proba(Xva)[:, 1]
            oof[va_idx] = pva

            threshold, roi_table = tune_threshold(yva, pva)
            metrics = evaluate_binary(yva, pva, threshold)
            metrics["Fold"] = fold
            fold_rows.append(metrics)

        fold_df = pd.DataFrame(fold_rows)
        fold_df.to_csv(
            TAB_DIR / f"{model_name.lower().replace(' ', '_')}_cv_folds.csv",
            index=False
        )

        cv_summary.append({
            "Model": model_name,
            **{m: fold_df[m].mean() for m in
               ["AUC", "PR_AUC", "Precision", "Recall", "F1", "ROI"]},
            **{f"{m}_SD": fold_df[m].std() for m in
               ["AUC", "PR_AUC", "Precision", "Recall", "F1", "ROI"]}
        })

        oof_predictions[model_name] = oof

        # Fit final model on the entire training set.
        prep, _, _ = build_preprocessor(X_train)
        final_model = clone(model)
        final_model.set_params(preprocess=prep)
        final_model.fit(X_train, y_train)
        fitted_models[model_name] = final_model

        # Explainability for final fitted model.
        save_shap_for_model(final_model, X_test, model_name)

        print(
            f"CV AUC={fold_df.AUC.mean():.4f} | "
            f"CV F1={fold_df.F1.mean():.4f} | "
            f"CV ROI={fold_df.ROI.mean():.2f}"
        )

    # Stacked ensemble using OOF base probabilities.
    base_names = ["Logistic Regression", "LightGBM", "XGBoost"]
    meta_X = np.column_stack([oof_predictions[n] for n in base_names])
    meta_model = LogisticRegression(class_weight="balanced", max_iter=1000)
    meta_model.fit(meta_X, y_train)

    # Final base models predict test; meta model predicts stack test.
    base_test_probs = {}
    for name in base_names:
        base_test_probs[name] = fitted_models[name].predict_proba(X_test)[:, 1]

    test_meta_X = np.column_stack([base_test_probs[n] for n in base_names])
    stack_test_proba = meta_model.predict_proba(test_meta_X)[:, 1]

    # Tune stack threshold on OOF base predictions.
    oof_meta_X = np.column_stack([oof_predictions[n] for n in base_names])
    stack_oof_proba = meta_model.predict_proba(oof_meta_X)[:, 1]
    stack_threshold, stack_roi_table = tune_threshold(y_train, stack_oof_proba)

    # ---------------- Neural-network test evaluation already fitted above ----------------
    test_probas = {
        name: fitted_models[name].predict_proba(X_test)[:, 1]
        for name in fitted_models
    }
    test_probas["Stacked Ensemble"] = stack_test_proba

    # Threshold tuning for every model on training OOF predictions.
    thresholds = {}
    roi_tables = {}
    for name in ["Logistic Regression", "LightGBM", "XGBoost", "Neural Network"]:
        threshold, table = tune_threshold(y_train, oof_predictions[name])
        thresholds[name] = threshold
        roi_tables[name] = table
    thresholds["Stacked Ensemble"] = stack_threshold
    roi_tables["Stacked Ensemble"] = stack_roi_table

    # Test evaluation.
    test_results = {}
    reports = []

    for name, proba in test_probas.items():
        threshold = thresholds[name]
        metrics = evaluate_binary(y_test, proba, threshold)
        test_results[name] = {
            "proba": proba,
            "threshold": threshold,
            **metrics
        }

        pred = (proba >= threshold).astype(int)
        report = classification_report(
            y_test, pred, target_names=["No lapse", "Lapse"],
            output_dict=True, zero_division=0
        )
        report_df = pd.DataFrame(report).T
        report_df.to_csv(
            TAB_DIR / f"{name.lower().replace(' ', '_')}_classification_report.csv"
        )

        reports.append({"Model": name, **metrics})

        print(
            f"{name:20s} | AUC={metrics['AUC']:.4f} | "
            f"PR-AUC={metrics['PR_AUC']:.4f} | "
            f"Precision={metrics['Precision']:.4f} | "
            f"Recall={metrics['Recall']:.4f} | "
            f"F1={metrics['F1']:.4f} | "
            f"ROI={metrics['ROI']:.2f} | "
            f"Threshold={threshold:.3f}"
        )

    # Transformer uses the same fitted preprocessing standard.
    # The transformer gets a genuine 5-fold customer-grouped OOF evaluation.
    transformer_prep, _, _ = build_preprocessor(X_train)
    Xt = np.asarray(transformer_prep.fit_transform(X_train), dtype=np.float32)
    Xtest_t = np.asarray(transformer_prep.transform(X_test), dtype=np.float32)
    transformer_feature_names = get_feature_names(transformer_prep)

    transformer_oof = np.zeros(len(X_train), dtype=float)
    transformer_cv_rows = []
    transformer_histories = []

    for fold, (tr_i, va_i) in enumerate(
        cv.split(X_train, y_train, g_train), start=1
    ):
        print(f"Transformer fold {fold}/{N_SPLITS}")
        _, transformer_predict_fold, history = train_transformer(
            Xt[tr_i], y_train.iloc[tr_i],
            Xt[va_i], y_train.iloc[va_i],
            transformer_feature_names
        )
        transformer_oof[va_i] = transformer_predict_fold(Xt[va_i])
        transformer_histories.append(history.assign(fold=fold))

        fold_threshold, _ = tune_threshold(y_train.iloc[va_i], transformer_oof[va_i])
        transformer_cv_rows.append({
            "Fold": fold,
            **evaluate_binary(y_train.iloc[va_i], transformer_oof[va_i], fold_threshold)
        })

    transformer_cv_df = pd.DataFrame(transformer_cv_rows)
    transformer_cv_df.to_csv(
        TAB_DIR / "tabular_transformer_cv_folds.csv", index=False
    )
    pd.concat(transformer_histories, ignore_index=True).to_csv(
        TAB_DIR / "transformer_training_history.csv", index=False
    )

    transformer_threshold, transformer_roi = tune_threshold(y_train, transformer_oof)
    roi_tables["Tabular Transformer"] = transformer_roi

    # Final transformer fit. We keep a customer-grouped internal validation fold
    # for early stopping, while preprocessing remains fit on training data only.
    final_tr_i, final_va_i = next(cv.split(X_train, y_train, g_train))
    transformer_model_full, transformer_predict_full, transformer_history_full = train_transformer(
        Xt[final_tr_i], y_train.iloc[final_tr_i],
        Xt[final_va_i], y_train.iloc[final_va_i],
        transformer_feature_names
    )
    transformer_history_full.to_csv(
        TAB_DIR / "transformer_final_training_history.csv", index=False
    )

    transformer_test_proba = transformer_predict_full(Xtest_t)
    transformer_metrics = evaluate_binary(
        y_test, transformer_test_proba, transformer_threshold
    )
    test_results["Tabular Transformer"] = {
        "proba": transformer_test_proba,
        "threshold": transformer_threshold,
        **transformer_metrics
    }

    pred = (transformer_test_proba >= transformer_threshold).astype(int)
    pd.DataFrame(
        classification_report(
            y_test, pred, target_names=["No lapse", "Lapse"],
            output_dict=True, zero_division=0
        )
    ).T.to_csv(TAB_DIR / "tabular_transformer_classification_report.csv")

    # Model-agnostic permutation importance for the transformer.
    def transformer_score(X):
        return transformer_predict_full(X)

    n_exp = min(EXPLAIN_SAMPLE, len(Xtest_t))
    exp_idx = np.random.RandomState(RANDOM_STATE).choice(
        len(Xtest_t), n_exp, replace=False
    )
    Xexp = Xtest_t[exp_idx]
    yexp = y_test.iloc[exp_idx].to_numpy()

    base_auc = roc_auc_score(yexp, transformer_score(Xexp))
    rows = []
    rng = np.random.RandomState(RANDOM_STATE)

    for j, fname in enumerate(transformer_feature_names):
        vals = []
        for _ in range(PERM_REPEATS):
            xp = Xexp.copy()
            rng.shuffle(xp[:, j])
            vals.append(
                base_auc - roc_auc_score(yexp, transformer_score(xp))
            )
        rows.append({
            "feature": fname,
            "importance_mean": np.mean(vals),
            "importance_std": np.std(vals)
        })

    transformer_imp = pd.DataFrame(rows).sort_values(
        "importance_mean", ascending=False
    )
    transformer_imp.to_csv(
        TAB_DIR / "tabular_transformer_permutation_importance.csv",
        index=False
    )

    top_t = transformer_imp.head(20).iloc[::-1]
    plt.figure(figsize=(9, 7))
    plt.barh(top_t["feature"], top_t["importance_mean"])
    plt.title("Permutation importance — Tabular Transformer")
    plt.xlabel("Decrease in ROC-AUC after permutation")
    plt.tight_layout()
    plt.savefig(
        FIG_DIR / "tabular_transformer_permutation_importance.png",
        dpi=180
    )
    plt.close()

# Add transformer to summary.
    reports.append({"Model": "Tabular Transformer", **transformer_metrics})

    # Plot everything.
    results_df = pd.DataFrame(reports)
    results_df.to_csv(TAB_DIR / "test_model_comparison.csv", index=False)

    cv_df = pd.DataFrame(cv_summary)
    cv_df.to_csv(TAB_DIR / "cv_model_comparison.csv", index=False)

    plot_roc_pr(results_df, y_test, {k: v["proba"] for k,v in test_results.items()})
    plot_metric_comparison(results_df)
    plot_confusion_matrices(test_results, y_test)
    plot_roi_curves(roi_tables)

    # Save thresholds and ROI assumptions.
    save_json({
        "ROI_assumptions": {
            "TP_VALUE": TP_VALUE,
            "FP_COST": FP_COST,
            "FN_COST": FN_COST,
            "TN_VALUE": TN_VALUE
        },
        "optimal_thresholds": thresholds
    }, TAB_DIR / "thresholds_and_roi_assumptions.json")

    print("\n" + "=" * 80)
    print("FINAL TEST COMPARISON")
    print("=" * 80)
    print(
        results_df[
            ["Model", "AUC", "PR_AUC", "Precision", "Recall", "F1", "ROI", "Threshold"]
        ].sort_values("AUC", ascending=False).to_string(index=False)
    )

    print("\nOutputs saved to:", OUT_DIR.resolve())
    print("\nImportant methodological note:")
    print("The current test split is customer-grouped and stratified to prevent the same")
    print("customer appearing in train and test. Date_lapse and ID are excluded from features.")
    print("For publication-grade deployment validation, add a strictly temporal hold-out")
    print("after this baseline comparison.")


if __name__ == "__main__":
    main()
