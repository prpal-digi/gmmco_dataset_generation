import re
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta


# Resolve assets relative to this script, not the caller's current directory.
# This keeps the script runnable from an IDE, terminal, or scheduled task.
BASE_DIR = Path(__file__).resolve().parent / "job_volume_model_assets"

BRANCH_MASTER_PATH = BASE_DIR / "Branchmaster.xlsx"
MACHINE_MASTER_PATH = BASE_DIR / "machine_master_extended.csv"
JOB_HISTORY_PATH = BASE_DIR / "job_history_generated.csv"
MACHINE_TYPES_PATH = BASE_DIR / "machine_types_category(Sheet1).csv"
OUTPUT_PATH = BASE_DIR / "job_volume_training_dataset.csv"

# =====================================================================
# WHY THIS VERSION IS DIFFERENT FROM THE ORIGINAL BUILD
# =====================================================================
# 1. job_history is no longer the ~13-month, ~2,000-row real extract — it's
#    the 3.5-year, 111k-row generated history with a genuine growth trend,
#    weekly/monsoon seasonality, and full 10-branch coverage.
# 2. machine_master is no longer limited to 2 branches — it's the extended
#    430-machine fleet covering all 10 branches, so fleet/maintenance
#    features are now meaningful everywhere, not just B1001/B2001.
# 3. NO artificial ~20,000-row padding target. The previous version
#    stretched each branch's calendar out to ~2,000 days (mostly synthetic
#    zero-job days) purely to hit a row-count target. That padding is
#    exactly what was starving the downstream model of signal and pushing
#    predictions toward near-zero. This version uses the real generated
#    calendar as-is (10 branches x ~1,277 days = ~12,770 rows) with no
#    invented zero-padding.
# 4. RIGHT-CENSORING TRIM: rows whose forward 90-day window would run past
#    the end of available history are dropped. Without this, the last ~90
#    days of the dataset would show artificially low target_30d/60d/90d
#    values (because "the future" is missing, not because demand dropped),
#    which is exactly the kind of artifact that can make horizon targets
#    look non-monotonic. This trim removes that failure mode at the source.
# 5. target_30d/60d/90d are all forward sums of the SAME daily jobs_received
#    series over nested windows (30 days subset of 60 days subset of 90
#    days). That makes target_90d >= target_60d >= target_30d TRUE BY
#    CONSTRUCTION on every remaining row. If your trained model still
#    produces non-monotonic predictions, the data is no longer the cause —
#    it's how the model/serving layer combines the three horizons (see the
#    separate note on serving-time monotonicity).

TARGET_RECORDS = None  # no artificial row-count target; use real generated calendar as-is

# =====================================================================
# GENERIC HELPERS
# =====================================================================

def clean_text(series):
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
        .str.upper()
    )


def parse_dates(series):
    """job_history_generated.csv and machine_master_extended.csv are already
    clean ISO-ish dates, but this stays defensive in case of manual edits."""
    raw = series.astype(str).str.strip()
    raw = raw.replace({"nan": np.nan, "NaT": np.nan, "": np.nan})
    parsed = pd.to_datetime(raw, errors="coerce")
    still_missing = parsed.isna() & raw.notna()
    if still_missing.any():
        parsed.loc[still_missing] = pd.to_datetime(raw[still_missing], errors="coerce", dayfirst=True)
    return parsed


def parse_maintenance_period_days(series):
    raw = series.astype(str).str.strip()
    extracted = raw.str.extract(r"(\d+)")[0]
    return pd.to_numeric(extracted, errors="coerce")


# =====================================================================
# LOAD SOURCE FILES
# =====================================================================

branch_master = pd.read_excel(BRANCH_MASTER_PATH)
branch_master.columns = [c.strip() for c in branch_master.columns]

machine_master = pd.read_csv(MACHINE_MASTER_PATH)
machine_master.columns = [c.strip() for c in machine_master.columns]

job_history = pd.read_csv(JOB_HISTORY_PATH)
job_history.columns = [c.strip() for c in job_history.columns]

machine_types = pd.read_csv(MACHINE_TYPES_PATH)
machine_types.columns = [c.strip() for c in machine_types.columns]

# =====================================================================
# CLEAN BRANCH MASTER
# =====================================================================

branch_master["branch_id"] = clean_text(branch_master["branch_id"])
branch_master = branch_master.drop_duplicates(subset=["branch_id"]).copy()
branch_master["is_active"] = branch_master["is_active"].astype(bool)
branch_master = branch_master[branch_master["is_active"]].copy()

branch_cols = [
    "branch_id",
    "branch_name",
    "total_bays",
    "shift_count",
    "operating_hours_per_day",
    "workshop_specialization",
    "branch_type",
]
branch_master = branch_master[branch_cols].copy()

# =====================================================================
# CLEAN MACHINE TYPES DATASET
# =====================================================================

machine_types["Machine_type_id"] = clean_text(machine_types["Machine_type_id"])
machine_types["Machine_Category_Name"] = machine_types["Machine_Category_Name"].astype(str).str.strip()
machine_types["scheduled_maintenance_period_days"] = parse_maintenance_period_days(
    machine_types["Scheduled_Maintainence_Period"]
)
machine_types = machine_types[
    ["Machine_type_id", "Machine_Category_Name", "scheduled_maintenance_period_days", "Part_id"]
].drop_duplicates(subset=["Machine_type_id"])

# =====================================================================
# CLEAN MACHINE MASTER (extended, full 10-branch fleet)
# =====================================================================

machine_master["machine_id"] = machine_master["machine_id"].astype(str).str.strip()
machine_master["serial_key"] = clean_text(machine_master["serial_no"])
machine_master["machine_type_id"] = clean_text(machine_master["machine_type_id"])
machine_master["home_branch_id"] = clean_text(machine_master["home_branch_id"])

machine_master["commission_date"] = parse_dates(machine_master["commission_date"])
machine_master["last_service_date"] = parse_dates(machine_master["last_service_date"])
machine_master["smu_hours"] = pd.to_numeric(machine_master["enginee_hours"], errors="coerce")

# only keep machines that belong to a valid, active branch (referential integrity)
machine_master = machine_master[machine_master["home_branch_id"].isin(branch_master["branch_id"])].copy()

# join machine type reference data fresh from machine_types_dataset (source of truth,
# rather than trusting the scheduled_maintenance_days already carried on the extended CSV)
machine_master = machine_master.merge(
    machine_types,
    left_on="machine_type_id",
    right_on="Machine_type_id",
    how="left",
)

machine_master = machine_master.dropna(subset=["commission_date"]).copy()

fleet_cols = [
    "machine_id",
    "home_branch_id",
    "commission_date",
    "last_service_date",
    "smu_hours",
    "scheduled_maintenance_period_days",
]
fleet = machine_master[fleet_cols].copy()
fleet["has_service_history"] = fleet["last_service_date"].notna()
fleet["scheduled_maintenance_period_days"] = fleet["scheduled_maintenance_period_days"].fillna(
    fleet["scheduled_maintenance_period_days"].median()
)

# =====================================================================
# CLEAN JOB HISTORY (generated: full 10-branch coverage, 2023-01-01 to
# 2026-06-30, already clean — normalization kept defensive only)
# =====================================================================

job_history["Branch Id"] = clean_text(job_history["Branch Id"])
job_history = job_history[job_history["Branch Id"].isin(branch_master["branch_id"])].copy()

job_history["Receipt Date"] = pd.to_datetime(job_history["Receipt Date"], errors="coerce")
job_history = job_history.dropna(subset=["Receipt Date"]).copy()
job_history["forecast_date"] = job_history["Receipt Date"].dt.normalize()

job_history["Job Type"] = job_history["Job Type"].astype(str).str.strip()
job_history["Component Category"] = job_history["Component Category"].astype(str).str.strip()
job_history["Job Priority"] = job_history["Job Priority"].astype(str).str.strip()
job_history["Overhaul Flag"] = job_history["Overhaul Flag"].astype(bool)

# Exclude Cancelled jobs from demand counts (they never consumed workshop capacity)
job_history = job_history[job_history["Job Status"].astype(str).str.strip().str.lower() != "cancelled"].copy()

# Direct field mappings now available from the generated data:
#   - overhaul_jobs uses the real "Overhaul Flag" column (no more skill-category proxy)
#   - warranty_contract_jobs / breakdown / pm / scheduled_maintenance / inspection
#     still map from "Job Type" — the underlying job type taxonomy is the same
# Still not present in source (documented gap, not fabricated):
#   - service_contract_type (AMC / CSA / Time & Material) -> amc/csa/time_material kept at 0
#   - adhoc_maintenance_flag -> proxied via Job Priority == "Critical"

job_history["is_pm"] = job_history["Job Type"].eq("Scheduled Maintenance")
job_history["is_scheduled_maintenance"] = job_history["Job Type"].eq("Scheduled Maintenance")
job_history["is_breakdown"] = job_history["Job Type"].eq("Emergency Repair")
job_history["is_inspection"] = job_history["Job Type"].eq("Inspection")
job_history["is_overhaul"] = job_history["Overhaul Flag"]
job_history["is_warranty"] = job_history["Job Type"].eq("Warranty Repair")
job_history["is_adhoc"] = job_history["Job Priority"].eq("Critical")

job_history["is_engine"] = job_history["Component Category"].eq("Engine")
job_history["is_hydraulic"] = job_history["Component Category"].eq("Hydraulics")
job_history["is_transmission"] = job_history["Component Category"].eq("Transmission")
job_history["is_electrical"] = job_history["Component Category"].eq("Electrical")

daily_branch_jobs = (
    job_history.groupby(["Branch Id", "forecast_date"])
    .agg(
        jobs_received=("Job Id", "count"),
        pm_jobs=("is_pm", "sum"),
        scheduled_maintenance_jobs=("is_scheduled_maintenance", "sum"),
        breakdown_jobs=("is_breakdown", "sum"),
        inspection_jobs=("is_inspection", "sum"),
        overhaul_jobs=("is_overhaul", "sum"),
        warranty_contract_jobs=("is_warranty", "sum"),
        adhoc_jobs_count=("is_adhoc", "sum"),
        engine_jobs=("is_engine", "sum"),
        hydraulic_jobs=("is_hydraulic", "sum"),
        transmission_jobs=("is_transmission", "sum"),
        electrical_jobs=("is_electrical", "sum"),
    )
    .reset_index()
    .rename(columns={"Branch Id": "branch_id"})
)

# =====================================================================
# BUILD DAILY BRANCH CALENDAR — real generated history, no synthetic
# zero-padding to hit an arbitrary row-count target
# =====================================================================

branch_ids = branch_master["branch_id"].tolist()
n_branches = len(branch_ids)

history_start = job_history["forecast_date"].min()
history_end = job_history["forecast_date"].max()

calendar_dates = pd.date_range(history_start, history_end, freq="D")

calendar = pd.MultiIndex.from_product(
    [branch_ids, calendar_dates], names=["branch_id", "forecast_date"]
).to_frame(index=False)

df = calendar.merge(daily_branch_jobs, on=["branch_id", "forecast_date"], how="left")

job_feature_cols = [
    "jobs_received",
    "pm_jobs",
    "scheduled_maintenance_jobs",
    "breakdown_jobs",
    "inspection_jobs",
    "overhaul_jobs",
    "warranty_contract_jobs",
    "adhoc_jobs_count",
    "engine_jobs",
    "hydraulic_jobs",
    "transmission_jobs",
    "electrical_jobs",
]
df[job_feature_cols] = df[job_feature_cols].fillna(0).astype(int)

# amc/csa/time & material -> not derivable from source data, kept at 0
df["amc_jobs"] = 0
df["csa_jobs"] = 0
df["time_material_jobs"] = 0

df = df.sort_values(["branch_id", "forecast_date"]).reset_index(drop=True)

# =====================================================================
# ROLLING JOB VOLUME FEATURES (backward-looking, no leakage)
# =====================================================================

df["jobs_last_7_days"] = (
    df.groupby("branch_id")["jobs_received"]
    .apply(lambda s: s.rolling(window=7, min_periods=1).sum())
    .reset_index(level=0, drop=True)
)
df["jobs_last_30_days"] = (
    df.groupby("branch_id")["jobs_received"]
    .apply(lambda s: s.rolling(window=30, min_periods=1).sum())
    .reset_index(level=0, drop=True)
)
df["jobs_last_90_days"] = (
    df.groupby("branch_id")["jobs_received"]
    .apply(lambda s: s.rolling(window=90, min_periods=1).sum())
    .reset_index(level=0, drop=True)
)

for c in ["jobs_last_7_days", "jobs_last_30_days", "jobs_last_90_days"]:
    df[c] = df[c].fillna(0).astype(int)

# =====================================================================
# FORWARD-LOOKING TARGETS (next 30 / 60 / 90 calendar days, excluding
# the current day). Because all three are forward sums of the SAME daily
# jobs_received series over nested windows, target_90d >= target_60d >=
# target_30d holds true by construction on every row that survives the
# right-censoring trim below.
# =====================================================================

def forward_rolling_sum(series, window):
    reversed_series = series[::-1]
    shifted = reversed_series.shift(1).fillna(0)
    forward_sum = shifted.rolling(window=window, min_periods=1).sum()
    return forward_sum[::-1]


df["target_30d"] = (
    df.groupby("branch_id")["jobs_received"]
    .apply(lambda s: forward_rolling_sum(s, 30))
    .reset_index(level=0, drop=True)
)
df["target_60d"] = (
    df.groupby("branch_id")["jobs_received"]
    .apply(lambda s: forward_rolling_sum(s, 60))
    .reset_index(level=0, drop=True)
)
df["target_90d"] = (
    df.groupby("branch_id")["jobs_received"]
    .apply(lambda s: forward_rolling_sum(s, 90))
    .reset_index(level=0, drop=True)
)

for c in ["target_30d", "target_60d", "target_90d"]:
    df[c] = df[c].fillna(0).astype(int)

# ── RIGHT-CENSORING TRIM ──────────────────────────────────────────────
# Drop rows whose 90-day forward window runs past the last date we actually
# have job history for — those rows' targets would be artificially low
# (missing future, not missing demand), which is exactly the kind of
# artifact that produces "impossible" non-monotonic-looking training rows.
max_complete_forecast_date = history_end - timedelta(days=90)
before_trim = len(df)
df = df[df["forecast_date"] <= max_complete_forecast_date].copy()
after_trim = len(df)
print(f"Right-censoring trim: removed {before_trim - after_trim:,} rows "
      f"(kept rows with forecast_date <= {max_complete_forecast_date.date()})")

# Sanity check: nested-window monotonicity should now hold on every row
violations = (df["target_30d"] > df["target_60d"]) | (df["target_60d"] > df["target_90d"])
print(f"Monotonicity check (target_30d <= target_60d <= target_90d): "
      f"{violations.sum()} violations out of {len(df):,} rows")

# =====================================================================
# BRANCH ATTRIBUTES
# =====================================================================

df = df.merge(branch_master, on="branch_id", how="left")

# =====================================================================
# FLEET / SMU / MAINTENANCE FEATURES (per branch, per forecast_date)
# =====================================================================

fleet_by_branch = {bid: g.reset_index(drop=True) for bid, g in fleet.groupby("home_branch_id")}

fleet_feature_rows = []

for branch_id in branch_ids:
    branch_dates = calendar_dates.values.astype("datetime64[D]")
    branch_fleet = fleet_by_branch.get(branch_id)

    if branch_fleet is None or branch_fleet.empty:
        fleet_feature_rows.append(
            pd.DataFrame(
                {
                    "branch_id": branch_id,
                    "forecast_date": calendar_dates,
                    "active_machine_count": 0,
                    "machines_age_gt_5_years": 0,
                    "machines_age_gt_10_years": 0,
                    "machines_age_gt_15_years": 0,
                    "machines_smu_gt_10000": 0,
                    "machines_smu_gt_20000": 0,
                    "machines_smu_gt_30000": 0,
                    "avg_scheduled_maintenance_period_days": 0.0,
                    "machines_due_for_maintenance_count": 0,
                    "machines_due_next_30_days": 0,
                    "machines_due_next_60_days": 0,
                    "machines_due_next_90_days": 0,
                }
            )
        )
        continue

    n_machines = len(branch_fleet)
    active_machine_count = n_machines

    commission = branch_fleet["commission_date"].values.astype("datetime64[D]")
    age_days = (branch_dates[:, None] - commission[None, :]).astype("timedelta64[D]").astype(int)
    age_years = age_days / 365.25

    machines_age_gt_5 = (age_years > 5).sum(axis=1)
    machines_age_gt_10 = (age_years > 10).sum(axis=1)
    machines_age_gt_15 = (age_years > 15).sum(axis=1)

    smu = branch_fleet["smu_hours"].fillna(0).values
    machines_smu_gt_10000 = int((smu > 10000).sum())
    machines_smu_gt_20000 = int((smu > 20000).sum())
    machines_smu_gt_30000 = int((smu > 30000).sum())

    maint_period = branch_fleet["scheduled_maintenance_period_days"].values
    avg_maint_period = float(np.nanmean(maint_period)) if n_machines else 0.0

    has_history = branch_fleet["has_service_history"].values
    last_service = branch_fleet["last_service_date"].fillna(pd.Timestamp("2100-01-01")).values.astype(
        "datetime64[D]"
    )

    days_since_service = (branch_dates[:, None] - last_service[None, :]).astype("timedelta64[D]").astype(int)
    overdue_mask = (days_since_service >= maint_period[None, :]) & has_history[None, :]
    machines_due_for_maintenance_count = overdue_mask.sum(axis=1)

    days_until_due = (maint_period[None, :] - days_since_service)
    due_valid = has_history[None, :] & (days_until_due > 0)

    machines_due_next_30 = ((days_until_due <= 30) & due_valid).sum(axis=1)
    machines_due_next_60 = ((days_until_due <= 60) & due_valid).sum(axis=1)
    machines_due_next_90 = ((days_until_due <= 90) & due_valid).sum(axis=1)

    fleet_feature_rows.append(
        pd.DataFrame(
            {
                "branch_id": branch_id,
                "forecast_date": calendar_dates,
                "active_machine_count": active_machine_count,
                "machines_age_gt_5_years": machines_age_gt_5,
                "machines_age_gt_10_years": machines_age_gt_10,
                "machines_age_gt_15_years": machines_age_gt_15,
                "machines_smu_gt_10000": machines_smu_gt_10000,
                "machines_smu_gt_20000": machines_smu_gt_20000,
                "machines_smu_gt_30000": machines_smu_gt_30000,
                "avg_scheduled_maintenance_period_days": avg_maint_period,
                "machines_due_for_maintenance_count": machines_due_for_maintenance_count,
                "machines_due_next_30_days": machines_due_next_30,
                "machines_due_next_60_days": machines_due_next_60,
                "machines_due_next_90_days": machines_due_next_90,
            }
        )
    )

fleet_features = pd.concat(fleet_feature_rows, ignore_index=True)

df = df.merge(fleet_features, on=["branch_id", "forecast_date"], how="left")

# =====================================================================
# FINAL SCHEMA, TYPES, NULL HANDLING
# =====================================================================

output_schema = [
    "forecast_date",
    "branch_id",
    "branch_name",
    "total_bays",
    "shift_count",
    "operating_hours_per_day",
    "workshop_specialization",
    "branch_type",
    "jobs_received",
    "jobs_last_7_days",
    "jobs_last_30_days",
    "jobs_last_90_days",
    "pm_jobs",
    "scheduled_maintenance_jobs",
    "breakdown_jobs",
    "inspection_jobs",
    "overhaul_jobs",
    "amc_jobs",
    "csa_jobs",
    "warranty_contract_jobs",
    "time_material_jobs",
    "active_machine_count",
    "machines_age_gt_5_years",
    "machines_age_gt_10_years",
    "machines_age_gt_15_years",
    "machines_smu_gt_10000",
    "machines_smu_gt_20000",
    "machines_smu_gt_30000",
    "avg_scheduled_maintenance_period_days",
    "machines_due_for_maintenance_count",
    "machines_due_next_30_days",
    "machines_due_next_60_days",
    "machines_due_next_90_days",
    "adhoc_jobs_count",
    "engine_jobs",
    "hydraulic_jobs",
    "transmission_jobs",
    "electrical_jobs",
    "target_30d",
    "target_60d",
    "target_90d",
]

df["forecast_date"] = pd.to_datetime(df["forecast_date"]).dt.strftime("%Y-%m-%d")

integer_cols = [
    "total_bays",
    "shift_count",
    "operating_hours_per_day",
    "jobs_received",
    "jobs_last_7_days",
    "jobs_last_30_days",
    "jobs_last_90_days",
    "pm_jobs",
    "scheduled_maintenance_jobs",
    "breakdown_jobs",
    "inspection_jobs",
    "overhaul_jobs",
    "amc_jobs",
    "csa_jobs",
    "warranty_contract_jobs",
    "time_material_jobs",
    "active_machine_count",
    "machines_age_gt_5_years",
    "machines_age_gt_10_years",
    "machines_age_gt_15_years",
    "machines_smu_gt_10000",
    "machines_smu_gt_20000",
    "machines_smu_gt_30000",
    "machines_due_for_maintenance_count",
    "machines_due_next_30_days",
    "machines_due_next_60_days",
    "machines_due_next_90_days",
    "adhoc_jobs_count",
    "engine_jobs",
    "hydraulic_jobs",
    "transmission_jobs",
    "electrical_jobs",
    "target_30d",
    "target_60d",
    "target_90d",
]

for c in integer_cols:
    df[c] = df[c].fillna(0).astype(int)

df["avg_scheduled_maintenance_period_days"] = (
    df["avg_scheduled_maintenance_period_days"].fillna(0).round(2)
)

categorical_cols = ["branch_name", "workshop_specialization", "branch_type"]
for c in categorical_cols:
    df[c] = df[c].fillna("Unknown").astype(str)

final_df = df[output_schema].copy()
final_df = final_df.dropna()

# =====================================================================
# SAVE OUTPUT
# =====================================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
final_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

print(f"\nFinal dataset: {len(final_df):,} rows x {len(final_df.columns)} cols")
print(f"Branches: {final_df['branch_id'].nunique()}  "
      f"Date range: {final_df['forecast_date'].min()} -> {final_df['forecast_date'].max()}")
print(f"Null values: {final_df.isna().sum().sum()}")
print(f"target_30d mean/median: {final_df['target_30d'].mean():.1f} / {final_df['target_30d'].median():.1f}")
print(f"target_60d mean/median: {final_df['target_60d'].mean():.1f} / {final_df['target_60d'].median():.1f}")
print(f"target_90d mean/median: {final_df['target_90d'].mean():.1f} / {final_df['target_90d'].median():.1f}")
