"""
================================================================================
Job Volume Prediction — ML Training Dataset Builder
================================================================================
Principal Data Engineer / ML Engineer / Forecasting Architect
Inputs : branch_master  (xlsx)
         machine_master (csv)
         job_history    (xlsx)
         machine_types  (csv)
Output : job_volume_training_dataset.csv
================================================================================
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import warnings
import sys
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  CONFIGURABLE PATHS
# ─────────────────────────────────────────────────────────────────────────────
ASSET_DIR = Path("workload_forecast_demand_assets")

BRANCH_MASTER_PATH   = ASSET_DIR / "Branchmaster.xlsx"
MACHINE_MASTER_PATH  = ASSET_DIR / "machine_master(in).csv"
JOB_HISTORY_PATH     = ASSET_DIR / "job_history_clean (2).xlsx"
MACHINE_TYPES_PATH   = ASSET_DIR / "machine_types_category(Sheet1).csv"
OUTPUT_PATH          = Path("job_volume_training_dataset.csv")

REFERENCE_DATE       = datetime(2026, 7, 1)   # "today" for age / SMU calcs

# ─────────────────────────────────────────────────────────────────────────────
# 1.  LOAD RAW FILES
# ─────────────────────────────────────────────────────────────────────────────
print("📂  Loading source files …")

bm_raw = pd.read_excel(BRANCH_MASTER_PATH)
mm_raw = pd.read_csv(MACHINE_MASTER_PATH)
jh_raw = pd.read_excel(JOB_HISTORY_PATH)
mt_raw = pd.read_csv(MACHINE_TYPES_PATH)

print(f"   Branch Master   : {len(bm_raw):>4} rows")
print(f"   Machine Master  : {len(mm_raw):>4} rows")
print(f"   Job History     : {len(jh_raw):>4} rows")
print(f"   Machine Types   : {len(mt_raw):>4} rows")

# ─────────────────────────────────────────────────────────────────────────────
# 2.  CLEAN & STANDARDISE BRANCH MASTER
# ─────────────────────────────────────────────────────────────────────────────
print("\n🔧  Cleaning Branch Master …")

bm = bm_raw.copy()
bm.columns = [c.strip().replace("\xa0", "").lower() for c in bm.columns]

bm["branch_id"] = bm["branch_id"].astype(str).str.strip().str.upper()
bm["branch_name"] = bm["branch_name"].astype(str).str.strip().str.title()
bm["workshop_specialization"] = bm["workshop_specialization"].astype(str).str.strip().str.title()
bm["branch_type"] = bm["branch_type"].astype(str).str.strip().str.title()
bm["total_bays"] = pd.to_numeric(bm["total_bays"], errors="coerce").fillna(0).astype(int)
bm["shift_count"] = pd.to_numeric(bm["shift_count"], errors="coerce").fillna(1).astype(int)
bm["operating_hours_per_day"] = pd.to_numeric(bm["operating_hours_per_day"], errors="coerce").fillna(8.0)
bm["total_technicians"] = pd.to_numeric(bm.get("total_technicians", 0), errors="coerce").fillna(0).astype(int)

# Keep only active branches
if "is_active" in bm.columns:
    bm = bm[bm["is_active"].astype(str).str.strip().str.lower().isin(["true","1","yes"])].copy()

bm = bm.drop_duplicates(subset=["branch_id"])

BRANCH_COLS = ["branch_id","branch_name","total_bays","shift_count",
               "total_technicians",
               "operating_hours_per_day","workshop_specialization","branch_type"]
bm = bm[BRANCH_COLS].reset_index(drop=True)
print(f"   Active branches : {len(bm)}")

# ─────────────────────────────────────────────────────────────────────────────
# 3.  CLEAN MACHINE TYPES
# ─────────────────────────────────────────────────────────────────────────────
print("🔧  Cleaning Machine Types …")

mt = mt_raw.copy()
mt.columns = [c.strip().lower() for c in mt.columns]

mt["machine_type_id"] = (
    mt["machine_type_id"].astype(str)
    .str.strip().str.upper()
    .str.replace(r"\s+", " ", regex=True)
)
mt["machine_category_name"] = mt["machine_category_name"].astype(str).str.strip().str.title()

def parse_maintenance_days(val):
    """Extract integer days from strings like '90 Days', '180 Days'."""
    try:
        return int(str(val).strip().split()[0])
    except Exception:
        return 90   # sensible default

mt["scheduled_maintenance_days"] = mt["scheduled_maintainence_period"].apply(parse_maintenance_days)

mt = mt[["machine_type_id","machine_category_name","scheduled_maintenance_days"]].drop_duplicates(subset=["machine_type_id"])
print(f"   Machine types   : {len(mt)}")

# ─────────────────────────────────────────────────────────────────────────────
# 4.  CLEAN MACHINE MASTER
# ─────────────────────────────────────────────────────────────────────────────
print("🔧  Cleaning Machine Master …")

mm = mm_raw.copy()
mm.columns = [c.strip().lower() for c in mm.columns]

mm["machine_id"]       = mm["machine_id"].astype(str).str.strip().str.upper()
mm["serial_no"]        = mm["serial_no"].astype(str).str.strip().str.upper()
mm["home_branch_id"]   = mm["home_branch_id"].astype(str).str.strip().str.upper()
mm["machine_type_id"]  = (
    mm["machine_type_id"].astype(str)
    .str.strip().str.upper()
    .str.replace(r"\s+", " ", regex=True)
)

# ── Parse engine hours (handles "3.7k hrs", "7345.4 hrs", "16270") ──────────
def parse_hours(val):
    s = str(val).strip().lower().replace(" hrs", "").replace(" hr", "")
    if s.endswith("k"):
        try:
            return float(s[:-1]) * 1000
        except Exception:
            return np.nan
    try:
        return float(s)
    except Exception:
        return np.nan

mm["engine_hours"] = mm["enginee_hours"].apply(parse_hours)

# ── Manufacturing year → machine age ─────────────────────────────────────────
mm["mfg_year"] = pd.to_numeric(mm["mfg_year"], errors="coerce")
valid_mfg_year = mm["mfg_year"].between(1990, REFERENCE_DATE.year)
fallback_mfg_year = int(mm.loc[valid_mfg_year, "mfg_year"].median()) if valid_mfg_year.any() else 2018
mm.loc[~valid_mfg_year, "mfg_year"] = fallback_mfg_year
mm["mfg_year"] = mm["mfg_year"].fillna(fallback_mfg_year).astype(int)
mm["machine_age_years"] = REFERENCE_DATE.year - mm["mfg_year"]

# ── Last service date ─────────────────────────────────────────────────────────
mm["last_service_date"] = pd.to_datetime(mm["last_service_date"].astype(str).str.strip(), errors="coerce")

# ── Remove machines not belonging to any known branch ────────────────────────
valid_branches = set(bm["branch_id"])
mm = mm[mm["home_branch_id"].isin(valid_branches)].copy()

# ── Drop duplicate machine_id ─────────────────────────────────────────────────
mm = mm.drop_duplicates(subset=["machine_id"]).reset_index(drop=True)

# ── Join machine types ─────────────────────────────────────────────────────────
mm = mm.merge(mt, on="machine_type_id", how="left")
mm["scheduled_maintenance_days"] = mm["scheduled_maintenance_days"].fillna(90).astype(int)
mm["machine_category_name"] = mm["machine_category_name"].fillna("Unknown")

print(f"   Valid machines  : {len(mm)}")
print(f"   Branches in MM  : {sorted(mm['home_branch_id'].unique())}")

# ─────────────────────────────────────────────────────────────────────────────
# 5.  CLEAN JOB HISTORY
# ─────────────────────────────────────────────────────────────────────────────
print("🔧  Cleaning Job History …")

jh = jh_raw.copy()
# Normalise column names → snake_case
jh.columns = (
    jh.columns
    .str.strip()
    .str.lower()
    .str.replace(r"\s+", "_", regex=True)
)

# ── Rename to schema keys ─────────────────────────────────────────────────────
jh = jh.rename(columns={
    "job_id":               "job_id",
    "branch_id":            "branch_id",
    "machine_serial_no":    "serial_no",
    "job_type":             "job_type",
    "component_category":   "component_category",
    "job_status":           "job_status",
    "job_priority":         "job_priority",
    "overhaul_flag":        "overhaul_flag",
    "failure_severity":     "failure_severity",
    "actual_labor_hours":   "actual_labor_hours",
    "technician_count":     "technician_count",
    "overtime_hours":       "overtime_hours",
    "receipt_date":         "receipt_date",
    "completion_date":      "completion_date",
    "bay_id":               "bay_id",
    "bay_in_timestamp":     "bay_in_timestamp",
    "bay_out_timestamp":    "bay_out_timestamp",
})

# ── ID standardisation ────────────────────────────────────────────────────────
jh["job_id"]    = jh["job_id"].astype(str).str.strip().str.upper()
jh["branch_id"] = jh["branch_id"].astype(str).str.strip().str.upper()
jh["serial_no"] = jh["serial_no"].astype(str).str.strip().str.upper()

# ── Parse dates ───────────────────────────────────────────────────────────────
jh["receipt_date"]    = pd.to_datetime(jh["receipt_date"],    errors="coerce")
jh["completion_date"] = pd.to_datetime(jh["completion_date"], errors="coerce")
jh["bay_in_timestamp"] = pd.to_datetime(jh.get("bay_in_timestamp"), errors="coerce")
jh["bay_out_timestamp"] = pd.to_datetime(jh.get("bay_out_timestamp"), errors="coerce")

# ── Data quality removals ─────────────────────────────────────────────────────
before = len(jh)
jh = jh[jh["branch_id"].notna() & (jh["branch_id"] != "")]
jh = jh[jh["serial_no"].notna()  & (jh["serial_no"]  != "")]
jh = jh[jh["receipt_date"].notna()]
jh = jh.drop_duplicates(subset=["job_id"])

# ── Referential integrity ──────────────────────────────────────────────────────
jh = jh[jh["branch_id"].isin(valid_branches)].copy()

valid_serials = set(mm["serial_no"].str.strip().str.upper())
jh = jh[jh["serial_no"].isin(valid_serials)].copy()

# ── Remove Cancelled jobs from training (they don't count as demand) ──────────
jh = jh[jh["job_status"].str.strip().str.lower() != "cancelled"].copy()

# ── Join machine_id from machine master (serial_no → machine_id) ──────────────
jh = jh.merge(
    mm[["serial_no","machine_id","home_branch_id"]].rename(columns={"home_branch_id":"machine_home_branch"}),
    on="serial_no", how="left"
)

# ── Normalise text fields ─────────────────────────────────────────────────────
for col in ["job_type","component_category","job_status","job_priority","failure_severity"]:
    if col in jh.columns:
        jh[col] = jh[col].astype(str).str.strip().str.title()

# ── Fill nulls for numeric cols ───────────────────────────────────────────────
jh["actual_labor_hours"]  = pd.to_numeric(jh["actual_labor_hours"],  errors="coerce").fillna(0.0)
jh["technician_count"]    = pd.to_numeric(jh["technician_count"],    errors="coerce").fillna(1.0)
jh["overtime_hours"]      = pd.to_numeric(jh["overtime_hours"],      errors="coerce").fillna(0.0)
# Clamp negatives (data-entry noise)
jh["overtime_hours"]      = jh["overtime_hours"].clip(lower=0.0)
jh["actual_labor_hours"]  = jh["actual_labor_hours"].clip(lower=0.0)
jh["job_duration_days"] = (
    (jh["completion_date"].fillna(jh["receipt_date"]) - jh["receipt_date"]).dt.total_seconds() / 86400
).clip(lower=0).fillna(0.0)

# ── Overhaul flag ─────────────────────────────────────────────────────────────
if "overhaul_flag" in jh.columns:
    jh["overhaul_flag"] = jh["overhaul_flag"].map(
        lambda x: True if str(x).strip().lower() in ("true","1","yes") else False
    )
else:
    jh["overhaul_flag"] = False

# ── Adhoc flag: Emergency Repair = unplanned / adhoc ─────────────────────────
jh["adhoc_flag"] = jh["job_type"].str.lower().str.contains("emergency|breakdown|adhoc|unplanned", na=False)

after = len(jh)
print(f"   Jobs after cleaning : {after:,}  (removed {before - after:,})")

# ─────────────────────────────────────────────────────────────────────────────
# 6.  CREATE DAILY SPINE — one row per (forecast_date × branch_id)
# ─────────────────────────────────────────────────────────────────────────────
print("📅  Building daily spine …")

date_min = jh["receipt_date"].min().normalize()
date_max = jh["receipt_date"].max().normalize()

all_dates    = pd.date_range(date_min, date_max, freq="D")
all_branches = bm["branch_id"].tolist()

spine = pd.MultiIndex.from_product(
    [all_dates, all_branches], names=["forecast_date","branch_id"]
).to_frame(index=False)

print(f"   Spine rows : {len(spine):,}  ({len(all_dates)} days × {len(all_branches)} branches)")

# ─────────────────────────────────────────────────────────────────────────────
# 7.  DAILY JOB AGGREGATION  (per branch × date)
# ─────────────────────────────────────────────────────────────────────────────
print("🔢  Aggregating daily job features …")

jh["date"] = jh["receipt_date"].dt.normalize()

def safe_bool_count(series, value=True):
    return (series == value).sum()

daily = (
    jh.groupby(["date","branch_id"])
    .agg(
        jobs_received            = ("job_id", "count"),
        # job type
        breakdown_jobs           = ("job_type", lambda s: s.str.lower().str.contains("emergency|breakdown").sum()),
        overhaul_jobs            = ("overhaul_flag", lambda s: s.sum()),
        # component category
        engine_jobs              = ("component_category", lambda s: (s.str.lower() == "engine").sum()),
        hydraulic_jobs           = ("component_category", lambda s: (s.str.lower() == "hydraulics").sum()),
        transmission_jobs        = ("component_category", lambda s: (s.str.lower() == "transmission").sum()),
        electrical_jobs          = ("component_category", lambda s: (s.str.lower() == "electrical").sum()),
        # failure severity
        critical_failure_jobs    = ("failure_severity", lambda s: (s.str.lower() == "critical").sum()),
        high_failure_jobs        = ("failure_severity", lambda s: (s.str.lower() == "high").sum()),
        medium_failure_jobs      = ("failure_severity", lambda s: (s.str.lower() == "medium").sum()),
        low_failure_jobs         = ("failure_severity", lambda s: (s.str.lower() == "low").sum()),
        # priority
        critical_priority_jobs   = ("job_priority", lambda s: (s.str.lower() == "critical").sum()),
        high_priority_jobs       = ("job_priority", lambda s: (s.str.lower() == "high").sum()),
        medium_priority_jobs     = ("job_priority", lambda s: (s.str.lower() == "medium").sum()),
        low_priority_jobs        = ("job_priority", lambda s: (s.str.lower() == "low").sum()),
        # workforce
        total_labor_hours        = ("actual_labor_hours", "sum"),
        avg_labor_hours          = ("actual_labor_hours", "mean"),
        avg_technician_count     = ("technician_count", "mean"),
        total_overtime_hours     = ("overtime_hours", "sum"),
        avg_job_duration_days    = ("job_duration_days", "mean"),
        # adhoc
        adhoc_jobs_count         = ("adhoc_flag", "sum"),
    )
    .reset_index()
    .rename(columns={"date":"forecast_date"})
)

# ─────────────────────────────────────────────────────────────────────────────
# 8.  MERGE SPINE WITH DAILY AGGREGATION
# ─────────────────────────────────────────────────────────────────────────────
df = spine.merge(daily, on=["forecast_date","branch_id"], how="left")

# Fill zero for all job-count cols on days with no jobs
count_cols = [
    "jobs_received","breakdown_jobs","overhaul_jobs",
    "engine_jobs","hydraulic_jobs","transmission_jobs","electrical_jobs",
    "critical_failure_jobs","high_failure_jobs","medium_failure_jobs","low_failure_jobs",
    "critical_priority_jobs","high_priority_jobs","medium_priority_jobs","low_priority_jobs",
    "total_labor_hours","total_overtime_hours","adhoc_jobs_count",
]
for c in count_cols:
    df[c] = df[c].fillna(0.0)

df["avg_labor_hours"]       = df["avg_labor_hours"].fillna(0.0)
df["avg_technician_count"]  = df["avg_technician_count"].fillna(0.0)
df["avg_job_duration_days"] = df["avg_job_duration_days"].fillna(0.0)

# ─────────────────────────────────────────────────────────────────────────────
# 9.  ROLLING WORKLOAD FEATURES (no data leakage — shift by 1 day)
# ─────────────────────────────────────────────────────────────────────────────
print("📊  Computing rolling workload features …")

df = df.sort_values(["branch_id","forecast_date"]).reset_index(drop=True)

for branch, grp in df.groupby("branch_id", sort=False):
    idx = grp.index
    jobs = grp["jobs_received"]
    # shift(1) → today's rolling window excludes today (pure history)
    df.loc[idx, "jobs_lag_1"]  = jobs.shift(1).values
    df.loc[idx, "jobs_lag_7"]  = jobs.shift(7).values
    df.loc[idx, "jobs_lag_14"] = jobs.shift(14).values
    df.loc[idx, "jobs_lag_30"] = jobs.shift(30).values
    df.loc[idx, "jobs_last_7_days"]  = jobs.shift(1).rolling(7,  min_periods=1).sum().values
    df.loc[idx, "jobs_last_30_days"] = jobs.shift(1).rolling(30, min_periods=1).sum().values
    df.loc[idx, "jobs_last_90_days"] = jobs.shift(1).rolling(90, min_periods=1).sum().values

    df.loc[idx, "avg_job_duration_days_7d"] = (
        grp["avg_job_duration_days"].shift(1).rolling(7, min_periods=1).mean().values
    )
    df.loc[idx, "avg_job_duration_days_30d"] = (
        grp["avg_job_duration_days"].shift(1).rolling(30, min_periods=1).mean().values
    )
    df.loc[idx, "overtime_hours_7d"] = (
        grp["total_overtime_hours"].shift(1).rolling(7, min_periods=1).sum().values
    )
    df.loc[idx, "overtime_hours_30d"] = (
        grp["total_overtime_hours"].shift(1).rolling(30, min_periods=1).sum().values
    )
    for source_col, prefix in [
        ("critical_failure_jobs", "critical_failures"),
        ("high_failure_jobs", "high_failures"),
        ("critical_priority_jobs", "critical_priority_jobs"),
        ("high_priority_jobs", "high_priority_jobs"),
    ]:
        df.loc[idx, f"{prefix}_7d"] = (
            grp[source_col].shift(1).rolling(7, min_periods=1).sum().values
        )
        df.loc[idx, f"{prefix}_30d"] = (
            grp[source_col].shift(1).rolling(30, min_periods=1).sum().values
        )

rolling_fill_cols = [
    "jobs_lag_1", "jobs_lag_7", "jobs_lag_14", "jobs_lag_30",
    "jobs_last_7_days", "jobs_last_30_days", "jobs_last_90_days",
    "avg_job_duration_days_7d", "avg_job_duration_days_30d",
    "overtime_hours_7d", "overtime_hours_30d",
    "critical_failures_7d", "critical_failures_30d",
    "high_failures_7d", "high_failures_30d",
    "critical_priority_jobs_7d", "critical_priority_jobs_30d",
    "high_priority_jobs_7d", "high_priority_jobs_30d",
]
for c in rolling_fill_cols:
    df[c] = df[c].fillna(0.0)

# ─────────────────────────────────────────────────────────────────────────────
# 10. BRANCH FEATURES
# ─────────────────────────────────────────────────────────────────────────────
df = df.merge(bm, on="branch_id", how="left")

print("🏗️  Computing backlog, bay occupancy, and technician utilization …")

open_records = []
bay_records = []
for _, row in df[["forecast_date", "branch_id", "total_bays"]].drop_duplicates().iterrows():
    fdt = pd.Timestamp(row["forecast_date"])
    day_start = fdt
    day_end = fdt + timedelta(days=1)
    branch_jobs = jh[jh["branch_id"] == row["branch_id"]]

    open_mask = (
        (branch_jobs["receipt_date"] <= day_end) &
        (
            branch_jobs["completion_date"].isna() |
            (branch_jobs["completion_date"] > day_end) |
            (branch_jobs["job_status"].str.lower().eq("in progress"))
        )
    )
    open_records.append((fdt, row["branch_id"], int(open_mask.sum())))

    bay_in = branch_jobs["bay_in_timestamp"].fillna(branch_jobs["receipt_date"])
    bay_out = branch_jobs["bay_out_timestamp"].fillna(branch_jobs["completion_date"]).fillna(day_end)
    occupied_mask = (bay_in < day_end) & (bay_out >= day_start)
    occupied_bays = branch_jobs.loc[occupied_mask, "bay_id"].dropna().nunique()
    total_bays = max(int(row["total_bays"] or 0), 1)
    bay_records.append((fdt, row["branch_id"], round(min(occupied_bays / total_bays, 1.0), 4)))

open_df = pd.DataFrame(open_records, columns=["forecast_date", "branch_id", "open_jobs_count"])
bay_df = pd.DataFrame(bay_records, columns=["forecast_date", "branch_id", "bay_utilization_pct"])
df = df.merge(open_df, on=["forecast_date", "branch_id"], how="left")
df = df.merge(bay_df, on=["forecast_date", "branch_id"], how="left")
df["open_jobs_count"] = df["open_jobs_count"].fillna(0).astype(int)
df["bay_utilization_pct"] = df["bay_utilization_pct"].fillna(0.0)

available_technician_hours = (
    df["total_technicians"].fillna(0) *
    df["operating_hours_per_day"].fillna(0) *
    df["shift_count"].fillna(1)
).replace(0, np.nan)
df["technician_utilization_pct"] = (
    df["total_labor_hours"] / available_technician_hours
).replace([np.inf, -np.inf], 0).fillna(0).clip(lower=0, upper=1).round(4)

# ─────────────────────────────────────────────────────────────────────────────
# 11. FLEET FEATURES  (static per branch × date snapshot)
# ─────────────────────────────────────────────────────────────────────────────
print("🚜  Computing fleet features …")

# All machines are valid in the MM — treat as active throughout the dataset period
# (would be refined with commission/decommission dates if available)
machine_service_branch = (
    jh.groupby(["machine_id", "branch_id"])
    .size()
    .reset_index(name="_job_count")
    .sort_values(["machine_id", "_job_count"], ascending=[True, False])
    .drop_duplicates("machine_id")
    [["machine_id", "branch_id"]]
    .rename(columns={"branch_id": "service_branch_id"})
)
mm = mm.merge(machine_service_branch, on="machine_id", how="left")
mm["service_branch_id"] = mm["service_branch_id"].fillna(mm["home_branch_id"])

fleet_branch = (
    mm.groupby("service_branch_id")
    .agg(
        active_machine_count      = ("machine_id", "count"),
        machines_age_gt_5_years   = ("machine_age_years", lambda s: (s > 5).sum()),
        machines_age_gt_10_years  = ("machine_age_years", lambda s: (s > 10).sum()),
        machines_age_gt_15_years  = ("machine_age_years", lambda s: (s > 15).sum()),
        machines_smu_gt_10000     = ("engine_hours", lambda s: (pd.to_numeric(s, errors="coerce") > 10000).sum()),
        machines_smu_gt_20000     = ("engine_hours", lambda s: (pd.to_numeric(s, errors="coerce") > 20000).sum()),
        machines_smu_gt_30000     = ("engine_hours", lambda s: (pd.to_numeric(s, errors="coerce") > 30000).sum()),
        avg_machine_age           = ("machine_age_years", "mean"),
        avg_smu_hours             = ("engine_hours", "mean"),
        avg_scheduled_maintenance_period_days = ("scheduled_maintenance_days", "mean"),
    )
    .reset_index()
    .rename(columns={"service_branch_id":"branch_id"})
)

# Branches NOT in machine master get zero fleet (data gap — not synthetic)
df = df.merge(fleet_branch, on="branch_id", how="left")
fleet_fill_cols = [
    "active_machine_count","machines_age_gt_5_years","machines_age_gt_10_years",
    "machines_age_gt_15_years","machines_smu_gt_10000","machines_smu_gt_20000",
    "machines_smu_gt_30000","avg_machine_age","avg_smu_hours",
    "avg_scheduled_maintenance_period_days"
]
for c in fleet_fill_cols:
    df[c] = df[c].fillna(0.0)

# ─────────────────────────────────────────────────────────────────────────────
# 12. SCHEDULED MAINTENANCE FEATURES
# ─────────────────────────────────────────────────────────────────────────────
print("🔩  Computing maintenance due features …")

# Determine last service date per machine:
# Priority: job completion_date (most recent) > mm.last_service_date
job_completions = (
    jh[jh["completion_date"].notna()][["machine_id","completion_date"]]
    .groupby("machine_id")["completion_date"]
    .max()
    .reset_index()
    .rename(columns={"completion_date":"latest_job_completion"})
)

mm_svc = mm.merge(job_completions, on="machine_id", how="left")
mm_svc["effective_last_service"] = mm_svc["latest_job_completion"].combine_first(mm_svc["last_service_date"])
# Final fallback: manufactured date if nothing else
mm_svc["effective_last_service"] = mm_svc["effective_last_service"].fillna(
    pd.to_datetime(mm_svc["mfg_year"].astype(str) + "-01-01")
)

def maintenance_counts_for_branch_date(branch_id, forecast_date):
    """
    For a given branch and date, calculate how many of its machines
    are (a) overdue, (b) due in next 30/60/90 days.
    """
    machines = mm_svc[mm_svc["service_branch_id"] == branch_id]
    if machines.empty:
        return 0, 0, 0, 0

    days_since = (forecast_date - machines["effective_last_service"]).dt.days
    days_since = days_since.clip(lower=0)
    interval   = machines["scheduled_maintenance_days"]

    overdue      = (days_since >= interval).sum()

    next_service_in = interval - days_since   # negative = already overdue
    due_30 = ((next_service_in >= 0) & (next_service_in <= 30)).sum()
    due_60 = ((next_service_in >= 0) & (next_service_in <= 60)).sum()
    due_90 = ((next_service_in >= 0) & (next_service_in <= 90)).sum()

    return int(overdue), int(due_30), int(due_60), int(due_90)


# Vectorised approach: compute per (branch × date) in one pass
# Build a lookup: branch → array of (effective_last_service, scheduled_maintenance_days)

branch_machine_info = {}
for br_id, grp in mm_svc.groupby("service_branch_id"):
    branch_machine_info[br_id] = {
        "last_svc"  : grp["effective_last_service"].values.astype("datetime64[D]"),
        "interval"  : grp["scheduled_maintenance_days"].values,
    }

maint_records = []
for _, row in df[["forecast_date","branch_id"]].drop_duplicates().iterrows():
    br   = row["branch_id"]
    fdt  = np.datetime64(row["forecast_date"], "D")

    if br not in branch_machine_info:
        maint_records.append((row["forecast_date"], br, 0, 0, 0, 0))
        continue

    info      = branch_machine_info[br]
    days_since = (fdt - info["last_svc"]).astype(int)
    days_since = np.clip(days_since, 0, None)
    interval   = info["interval"]

    overdue     = int((days_since >= interval).sum())
    nxt         = interval.astype(float) - days_since.astype(float)
    due_30 = int(((nxt >= 0) & (nxt <= 30)).sum())
    due_60 = int(((nxt >= 0) & (nxt <= 60)).sum())
    due_90 = int(((nxt >= 0) & (nxt <= 90)).sum())

    maint_records.append((row["forecast_date"], br, overdue, due_30, due_60, due_90))

maint_df = pd.DataFrame(maint_records, columns=[
    "forecast_date","branch_id",
    "machines_due_for_maintenance_count",
    "machines_due_next_30_days",
    "machines_due_next_60_days",
    "machines_due_next_90_days",
])

df = df.merge(maint_df, on=["forecast_date","branch_id"], how="left")
for c in ["machines_due_for_maintenance_count","machines_due_next_30_days",
          "machines_due_next_60_days","machines_due_next_90_days"]:
    df[c] = df[c].fillna(0).astype(int)
df["machines_due_for_service_30d"] = df["machines_due_next_30_days"]
df["machines_due_for_service_60d"] = df["machines_due_next_60_days"]
df["machines_due_for_service_90d"] = df["machines_due_next_90_days"]

# ─────────────────────────────────────────────────────────────────────────────
# 13. TARGET VARIABLES  (future job counts — no leakage)
# ─────────────────────────────────────────────────────────────────────────────
print("🎯  Computing target variables …")

# Build branch-date total jobs lookup
future_lookup = (
    jh.groupby(["branch_id","date"])["job_id"]
    .count()
    .reset_index()
    .rename(columns={"job_id":"jobs_count"})
)

def compute_target(branch_id, forecast_date, horizon_days):
    """Sum jobs in (forecast_date+1 .. forecast_date+horizon_days) — no leakage."""
    start = forecast_date + timedelta(days=1)
    end   = forecast_date + timedelta(days=horizon_days)
    mask  = (
        (future_lookup["branch_id"] == branch_id) &
        (future_lookup["date"] >= pd.Timestamp(start)) &
        (future_lookup["date"] <= pd.Timestamp(end))
    )
    return int(future_lookup.loc[mask, "jobs_count"].sum())


# Vectorised with groupby-merge approach for efficiency
all_dates_arr    = sorted(df["forecast_date"].unique())
all_branches_arr = sorted(df["branch_id"].unique())

target_records = []
for br in all_branches_arr:
    br_future = future_lookup[future_lookup["branch_id"] == br].set_index("date")["jobs_count"]
    for fdt in all_dates_arr:
        start  = pd.Timestamp(fdt) + timedelta(days=1)
        end30  = pd.Timestamp(fdt) + timedelta(days=30)
        end60  = pd.Timestamp(fdt) + timedelta(days=60)
        end90  = pd.Timestamp(fdt) + timedelta(days=90)

        t30 = int(br_future.loc[start:end30].sum()) if not br_future.empty else 0
        t60 = int(br_future.loc[start:end60].sum()) if not br_future.empty else 0
        t90 = int(br_future.loc[start:end90].sum()) if not br_future.empty else 0

        target_records.append((fdt, br, t30, t60, t90))

target_df = pd.DataFrame(target_records, columns=[
    "forecast_date","branch_id","target_30d","target_60d","target_90d"
])

df = df.merge(target_df, on=["forecast_date","branch_id"], how="left")
df["target_30d"] = df["target_30d"].fillna(0).astype(int)
df["target_60d"] = df["target_60d"].fillna(0).astype(int)
df["target_90d"] = df["target_90d"].fillna(0).astype(int)

# ─────────────────────────────────────────────────────────────────────────────
# 14. FINAL COLUMN ORDERING & TYPE CLEANUP
# ─────────────────────────────────────────────────────────────────────────────
FINAL_COLS = [
    "forecast_date",
    "branch_id", "branch_name",
    "total_bays", "shift_count", "total_technicians", "operating_hours_per_day",
    "branch_type",
    "jobs_received",
    "jobs_lag_1", "jobs_lag_7", "jobs_lag_14", "jobs_lag_30",
    "jobs_last_7_days", "jobs_last_30_days", "jobs_last_90_days",
    "open_jobs_count",
    "bay_utilization_pct",
    "technician_utilization_pct",
    "avg_job_duration_days_7d", "avg_job_duration_days_30d",
    "overtime_hours_7d", "overtime_hours_30d",
    "breakdown_jobs", "overhaul_jobs",
    "engine_jobs", "hydraulic_jobs", "transmission_jobs", "electrical_jobs",
    "critical_failure_jobs", "high_failure_jobs", "medium_failure_jobs", "low_failure_jobs",
    "critical_failures_7d", "critical_failures_30d",
    "high_failures_7d", "high_failures_30d",
    "critical_priority_jobs", "high_priority_jobs", "medium_priority_jobs", "low_priority_jobs",
    "critical_priority_jobs_7d", "critical_priority_jobs_30d",
    "high_priority_jobs_7d", "high_priority_jobs_30d",
    "total_labor_hours", "avg_labor_hours",
    "avg_technician_count",
    "total_overtime_hours",
    "active_machine_count",
    "avg_machine_age", "avg_smu_hours",
    "avg_scheduled_maintenance_period_days",
    "machines_due_for_maintenance_count",
    "machines_due_for_service_30d", "machines_due_for_service_60d", "machines_due_for_service_90d",
    "adhoc_jobs_count",
    "target_30d", "target_60d", "target_90d",
]

df = df[FINAL_COLS].copy()

# Integer type enforcement for count columns
int_cols = [
    "total_bays","shift_count","total_technicians",
    "jobs_received","breakdown_jobs","overhaul_jobs",
    "engine_jobs","hydraulic_jobs","transmission_jobs","electrical_jobs",
    "critical_failure_jobs","high_failure_jobs","medium_failure_jobs","low_failure_jobs",
    "critical_priority_jobs","high_priority_jobs","medium_priority_jobs","low_priority_jobs",
    "critical_failures_7d","critical_failures_30d","high_failures_7d","high_failures_30d",
    "critical_priority_jobs_7d","critical_priority_jobs_30d",
    "high_priority_jobs_7d","high_priority_jobs_30d",
    "adhoc_jobs_count","active_machine_count","open_jobs_count",
    "machines_due_for_maintenance_count",
    "machines_due_for_service_30d","machines_due_for_service_60d","machines_due_for_service_90d",
    "target_30d","target_60d","target_90d",
    "jobs_lag_1","jobs_lag_7","jobs_lag_14","jobs_lag_30",
    "jobs_last_7_days","jobs_last_30_days","jobs_last_90_days",
]
for c in int_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

float_cols = [
    "operating_hours_per_day","total_labor_hours","avg_labor_hours",
    "avg_technician_count","total_overtime_hours",
    "avg_scheduled_maintenance_period_days",
    "bay_utilization_pct","technician_utilization_pct",
    "avg_job_duration_days_7d","avg_job_duration_days_30d",
    "overtime_hours_7d","overtime_hours_30d",
    "avg_machine_age","avg_smu_hours",
]
for c in float_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0).round(2)

df["branch_name"] = df["branch_name"].fillna("Unknown")
df["branch_type"] = df["branch_type"].fillna("Branch")
df["forecast_date"] = pd.to_datetime(df["forecast_date"]).dt.strftime("%Y-%m-%d")

df = df.sort_values(["forecast_date","branch_id"]).reset_index(drop=True)

# ─────────────────────────────────────────────────────────────────────────────
# 15. VALIDATION REPORT
# ─────────────────────────────────────────────────────────────────────────────
print("\n🔍  Validation report")
print("─" * 60)
print(f"  Final shape        : {df.shape[0]:,} rows × {df.shape[1]} cols")
print(f"  Branches covered   : {df['branch_id'].nunique()}")
print(f"  Date range         : {df['forecast_date'].min()} → {df['forecast_date'].max()}")
print(f"  Null values total  : {df.isna().sum().sum()}")
print(f"  Rows with jobs>0   : {(df['jobs_received']>0).sum():,}")
print(f"  Avg jobs/day/branch: {df['jobs_received'].mean():.2f}")

status_dist = {
    "target_30d>0": (df["target_30d"]>0).sum(),
    "target_60d>0": (df["target_60d"]>0).sum(),
    "target_90d>0": (df["target_90d"]>0).sum(),
}
for k,v in status_dist.items():
    print(f"  {k:<22s}: {v:,}")

print(f"\n  Sample feature ranges:")
for c in ["jobs_received","total_labor_hours","machines_due_for_maintenance_count","target_30d"]:
    print(f"    {c:<42s} min={df[c].min():.1f}  max={df[c].max():.1f}  mean={df[c].mean():.2f}")

# ─────────────────────────────────────────────────────────────────────────────
# 16. EXPORT
# ─────────────────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
from pathlib import Path as _P
size_kb = _P(OUTPUT_PATH).stat().st_size / 1024
print(f"\n✅  Saved → {OUTPUT_PATH}  ({size_kb:.1f} KB)")
