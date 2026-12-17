"""
Phase II - Step 0: Survival cohort preparation
==============================================
Builds the customer-level time-to-lapse cohort used by the survival models
directly from the raw Mendeley file (no separately prepared dataset is needed).

Definitions (as in the paper)
-----------------------------
  baseline   : first observed Date_last_renewal per customer ID
  event      : customer ever has Lapse > 0 with an exact Date_lapse on/after baseline
  censoring  : last observed Date_next_renewal for never-lapsed customers
  excluded   : lapsed customers with no Date_lapse, or with Date_lapse before baseline
  split      : out-of-time; baseline < 2018-01-22 -> train, otherwise -> test
  covariates : the customer's record at baseline (first renewal row)

Input
-----
  Motor vehicle insurance data.csv   (repository root; semicolon-separated)

Outputs
-------
  survival_xai/results/details/survival_cohort.csv        customer-level cohort: dates, event,
                                                          duration, split + baseline covariates (git-ignored)
  survival_xai/results/tables/survival_cohort_audit.csv   cohort construction counts
  survival_xai/results/tables/table3_temporal_split_summary.csv train/test size, events, baseline dates (Table 3)
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR.parent / "Motor vehicle insurance data.csv"   # place the Mendeley file in the repository root
PROC_DIR = BASE_DIR / "results" / "details"
TAB_DIR = BASE_DIR / "results" / "tables"
for _d in (PROC_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TEST_CUTOFF = pd.Timestamp("2018-01-22")
DATE_COLS = ["Date_start_contract", "Date_last_renewal", "Date_next_renewal",
             "Date_birth", "Date_driving_licence", "Date_lapse"]


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", na_values=["NA", ""])
    for c in DATE_COLS:
        df[c] = pd.to_datetime(df[c], format="%d/%m/%Y", errors="coerce")
    return df


def build_cohort(raw: pd.DataFrame):
    raw = raw.sort_values(["ID", "Date_last_renewal"]).reset_index(drop=True)
    g = raw.groupby("ID")

    cust = pd.DataFrame({
        "baseline_date": g["Date_last_renewal"].min(),
        "censor_date": g["Date_next_renewal"].max(),
        "ever_lapse": g["Lapse"].max() > 0,
    })
    # earliest exact lapse date among the customer's lapse records
    lapse_dates = (raw.loc[raw["Lapse"] > 0]
                      .groupby("ID")["Date_lapse"].min())
    cust["event_date"] = lapse_dates.reindex(cust.index)

    cust["lapse_missing_event_date"] = cust["ever_lapse"] & cust["event_date"].isna()
    cust["lapse_before_baseline"] = (cust["ever_lapse"] & cust["event_date"].notna()
                                     & (cust["event_date"] < cust["baseline_date"]))
    cust["event"] = (cust["ever_lapse"] & ~cust["lapse_missing_event_date"]
                     & ~cust["lapse_before_baseline"]).astype(int)

    end = np.where(cust["event"] == 1, cust["event_date"], cust["censor_date"])
    cust["duration_days"] = (pd.to_datetime(end) - cust["baseline_date"]).dt.days.astype(float)

    keep = ~cust["lapse_missing_event_date"] & ~cust["lapse_before_baseline"]
    cohort = cust.loc[keep].copy()

    audit = pd.DataFrame([{
        "raw_rows": len(raw),
        "unique_customers": len(cust),
        "customers_ever_lapse": int(cust["ever_lapse"].sum()),
        "lapsed_missing_event_date": int(cust["lapse_missing_event_date"].sum()),
        "lapsed_before_baseline": int(cust["lapse_before_baseline"].sum()),
        "primary_survival_customers": len(cohort),
        "primary_events": int(cohort["event"].sum()),
        "primary_event_rate": cohort["event"].mean(),
    }])

    # covariates from the baseline record (first renewal row of each customer)
    base_rows = (raw.drop_duplicates("ID", keep="first")
                    .set_index("ID")
                    .drop(columns=["Lapse", "Date_lapse"]))
    cohort = cohort.join(base_rows)
    cohort["split"] = np.where(cohort["baseline_date"] < TEST_CUTOFF, "train", "test")
    return cohort.reset_index(), audit


def split_summary(cohort: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ["train", "test"]:
        d = cohort[cohort["split"] == name]
        rows.append({"split": name, "n": len(d), "events": int(d["event"].sum()),
                     "event_rate": d["event"].mean(),
                     "baseline_min": d["baseline_date"].min().date(),
                     "baseline_max": d["baseline_date"].max().date()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raw = load_raw(RAW_PATH)
    cohort, audit = build_cohort(raw)
    split = split_summary(cohort)

    cohort.to_csv(PROC_DIR / "survival_cohort.csv", index=False)
    audit.to_csv(TAB_DIR / "survival_cohort_audit.csv", index=False)
    split.to_csv(TAB_DIR / "table3_temporal_split_summary.csv", index=False)

    print(audit.T.to_string(header=False))
    print(split.to_string(index=False))
