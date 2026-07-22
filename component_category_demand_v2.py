import re
from pathlib import Path

import numpy as np
import pandas as pd

ASSET_DIR = Path("workload_forecast_demand_assets")

BRANCH_MASTER_PATH = ASSET_DIR / "Branchmaster.xlsx"
MACHINE_MASTER_PATH = ASSET_DIR / "machine_master(in).csv"
JOB_HISTORY_PATH = ASSET_DIR / "job_history_clean (2).xlsx"
COMPONENT_CONSUMPTION_PATH = Path("parts_consumption.csv")
MACHINE_TYPES_PATH = ASSET_DIR / "machine_types_category(Sheet1).csv"
OUTPUT_PATH = Path("component_category_demand_training_dataset_v2.csv")
REFERENCE_DATE = pd.Timestamp("2026-07-01")

CANONICAL_CATEGORIES = {
    "ENGINE": "Engine",
    "HYDRAULIC": "Hydraulic",
    "TRANSMISSION": "Transmission",
    "ELECTRICAL": "Electrical",
    "COOLING SYSTEM": "Cooling System",
    "FUEL SYSTEM": "Fuel System",
    "UNDERCARRIAGE": "Undercarriage",
}

PM_TOKENS = {"PM", "PREVENTIVE MAINTENANCE"}
SCHEDULED_TOKENS = {"SCHEDULED MAINTENANCE"}
BREAKDOWN_TOKENS = {"BREAKDOWN"}
OVERHAUL_TOKENS = {"ENGINE OVERHAUL", "HYDRAULIC REPAIR", "TRANSMISSION REBUILD"}

TRUE_TOKENS = {"TRUE", "T", "Y", "YES", "1"}


def clean_spacing(value) -> str:
    return re.sub(r"\s+", " ", str(value).strip())


def norm_upper(value) -> str:
    return clean_spacing(value).upper()


def norm_title(value) -> str:
    return clean_spacing(value).title()


def is_true_flag(value) -> bool:
    return norm_upper(value) in TRUE_TOKENS


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def read_source(path: Path, **kwargs) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, **kwargs)
    return pd.read_csv(path, **kwargs)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace("\xa0", " ", regex=False)
        .str.lower()
        .str.replace(r"[^0-9a-zA-Z]+", "_", regex=True)
        .str.strip("_")
    )
    return df


def parse_hours(value) -> float:
    text = str(value).strip().lower().replace("hrs", "").replace("hr", "").strip()
    if text.endswith("k"):
        return pd.to_numeric(text[:-1], errors="coerce") * 1000
    return pd.to_numeric(text, errors="coerce")


def load_branch_master(path: Path) -> pd.DataFrame:
    df = normalize_columns(read_source(path, dtype=str, keep_default_na=False))
    df["branch_id"] = df["branch_id"].map(clean_spacing)
    df = df.drop_duplicates(subset=["branch_id"]).reset_index(drop=True)

    for col in ["branch_name", "city", "state", "branch_type"]:
        if col in df.columns:
            df[col] = df[col].map(clean_spacing)
        else:
            df[col] = ""

    df["workshop_specialization"] = (
        df["workshop_specialization"].map(norm_title) if "workshop_specialization" in df.columns else "General"
    )
    df["workshop_specialization"] = df["workshop_specialization"].replace("", "General")

    for col in ["total_bays", "shift_count", "operating_hours_per_day"]:
        if col in df.columns:
            df[col] = to_numeric(df[col])
        else:
            df[col] = np.nan

    return df


def load_machine_master(path: Path, valid_branch_ids: set) -> pd.DataFrame:
    df = normalize_columns(read_source(path, dtype=str, keep_default_na=False))
    df["machine_id"] = df["machine_id"].map(clean_spacing)
    if "branch_id" not in df.columns and "home_branch_id" in df.columns:
        df["branch_id"] = df["home_branch_id"]
    df["branch_id"] = df["branch_id"].map(clean_spacing)
    df = df.drop_duplicates(subset=["machine_id"]).reset_index(drop=True)

    df = df[df["branch_id"].isin(valid_branch_ids)]

    if "machine_type" not in df.columns and "machine_type_id" in df.columns:
        df["machine_type"] = df["machine_type_id"]
    df["machine_type"] = df.get("machine_type", pd.Series("", index=df.index)).map(norm_upper)

    if "machine_age_years" in df.columns:
        df["machine_age_years"] = to_numeric(df["machine_age_years"])
    elif "mfg_year" in df.columns:
        df["machine_age_years"] = REFERENCE_DATE.year - to_numeric(df["mfg_year"])
    else:
        df["machine_age_years"] = np.nan

    if "smu_hours" in df.columns:
        df["smu_hours"] = to_numeric(df["smu_hours"])
    elif "enginee_hours" in df.columns:
        df["smu_hours"] = df["enginee_hours"].map(parse_hours)
    else:
        df["smu_hours"] = np.nan

    df["machine_status"] = df.get("machine_status", pd.Series("ACTIVE", index=df.index)).map(norm_upper)
    df["_is_active"] = df["machine_status"].isin({"", "ACTIVE", "IN SERVICE", "OPERATIONAL"})

    return df.reset_index(drop=True)


def load_machine_types(path: Path) -> set:
    try:
        df = normalize_columns(read_source(path, dtype=str, keep_default_na=False))
    except Exception:
        return set()
    return set(df["machine_type_id"].map(norm_upper)) if "machine_type_id" in df.columns else set()


def load_job_history(path: Path, valid_branch_ids: set, valid_machine_ids: set, machine_branch_map: dict) -> pd.DataFrame:
    df = normalize_columns(read_source(path, dtype=str, keep_default_na=False))
    df = df.drop_duplicates().reset_index(drop=True)

    df["job_id"] = df["job_id"].map(clean_spacing)
    df["branch_id"] = df["branch_id"].map(clean_spacing)
    if "machine_id" not in df.columns and "machine_serial_no" in df.columns:
        serial_to_machine = {serial: machine_id for machine_id, serial in machine_branch_map.get("_serials", [])}
        df["machine_id"] = df["machine_serial_no"].map(clean_spacing).str.upper().map(serial_to_machine)
    df["machine_id"] = df["machine_id"].map(clean_spacing)
    df["job_type"] = df.get("job_type", pd.Series("", index=df.index)).map(norm_upper)
    df["failure_severity"] = df.get("failure_severity", pd.Series("", index=df.index)).map(norm_upper)
    df["adhoc_maintenance_flag"] = df.get("adhoc_maintenance_flag", pd.Series(False, index=df.index)).map(is_true_flag)
    df["receipt_date"] = pd.to_datetime(df.get("receipt_date"), errors="coerce")

    df = df[df["job_id"] != ""]
    df = df[df["branch_id"].isin(valid_branch_ids)]
    df = df[df["machine_id"].isin(valid_machine_ids)]
    df = df[df["receipt_date"].notna()]

    df = df.drop_duplicates(subset=["job_id"]).reset_index(drop=True)
    return df


def load_component_consumption(
    path: Path,
    valid_branch_ids: set,
    valid_machine_ids: set,
    valid_job_ids: set,
    machine_branch_map: dict,
    job_context: pd.DataFrame,
) -> pd.DataFrame:
    df = normalize_columns(read_source(path, dtype=str, keep_default_na=False))
    df = df.drop_duplicates().reset_index(drop=True)

    df["job_id"] = df["job_id"].map(clean_spacing)
    df = df.merge(job_context[["job_id", "machine_id"]], on="job_id", how="left")
    df["branch_id"] = df["branch_id"].map(clean_spacing)
    df["machine_id"] = df["machine_id"].map(clean_spacing)
    df["component_category"] = df.get("component_category", "").map(norm_upper).map(
        lambda v: CANONICAL_CATEGORIES.get(v, "")
    )
    df["qty_consumed"] = to_numeric(df.get("qty_consumed"))
    df["consumption_date"] = pd.to_datetime(df.get("consumption_date"), errors="coerce")

    df = df[df["job_id"].isin(valid_job_ids)]
    df = df[df["branch_id"].isin(valid_branch_ids)]
    df = df[df["machine_id"].isin(valid_machine_ids)]

    df = df[df["component_category"] != ""]
    df = df[df["consumption_date"].notna()]
    df = df[df["qty_consumed"].notna() & (df["qty_consumed"] > 0)]

    return df.reset_index(drop=True)


def build_job_features(job_df: pd.DataFrame) -> pd.DataFrame:
    df = job_df.copy()

    base = (
        df.groupby(["receipt_date", "branch_id"])
        .size()
        .reset_index(name="jobs_received")
        .rename(columns={"receipt_date": "forecast_date"})
    )

    df["_breakdown"] = df["job_type"].isin(BREAKDOWN_TOKENS)
    df["_pm"] = df["job_type"].isin(PM_TOKENS)
    df["_scheduled"] = df["job_type"].isin(SCHEDULED_TOKENS)
    df["_overhaul"] = df["job_type"].isin(OVERHAUL_TOKENS)
    df["_critical"] = df["failure_severity"] == "CRITICAL"
    df["_high"] = df["failure_severity"] == "HIGH"

    agg = (
        df.groupby(["receipt_date", "branch_id"])
        .agg(
            breakdown_jobs=("_breakdown", "sum"),
            pm_jobs=("_pm", "sum"),
            scheduled_maintenance_jobs=("_scheduled", "sum"),
            overhaul_jobs=("_overhaul", "sum"),
            critical_failure_jobs=("_critical", "sum"),
            high_failure_jobs=("_high", "sum"),
            adhoc_jobs_count=("adhoc_maintenance_flag", "sum"),
        )
        .reset_index()
        .rename(columns={"receipt_date": "forecast_date"})
    )

    result = base.merge(agg, on=["forecast_date", "branch_id"], how="left")
    count_cols = [c for c in result.columns if c not in ("forecast_date", "branch_id")]
    result[count_cols] = result[count_cols].fillna(0).astype(int)
    return result


def build_fleet_features(machine_df: pd.DataFrame, branch_ids: list) -> pd.DataFrame:
    rows = []
    for branch_id in branch_ids:
        subset = machine_df[(machine_df["branch_id"] == branch_id) & machine_df["_is_active"]]
        age = subset["machine_age_years"]
        smu = subset["smu_hours"]
        rows.append({
            "branch_id": branch_id,
            "active_machine_count": len(subset),
            "machines_age_gt_10_years": int((age > 10).sum()),
            "machines_smu_gt_20000": int((smu > 20000).sum()),
        })
    return pd.DataFrame(rows)


def get_active_branch_category_combos(consumption_df: pd.DataFrame) -> pd.DataFrame:
    """
    Option 1: only branch+component_category combinations with at least one
    unit of real historical consumption carry a learnable demand signal.
    Combinations with zero all-time consumption (e.g. a branch that has never
    once consumed a given category) are dropped from the spine entirely,
    rather than being kept as permanent all-zero rows.
    """
    totals = (
        consumption_df.groupby(["branch_id", "component_category"])["qty_consumed"]
        .sum()
        .reset_index(name="_total_qty")
    )
    return totals[totals["_total_qty"] > 0][["branch_id", "component_category"]].reset_index(drop=True)


def build_date_spine(start_date: pd.Timestamp, end_date: pd.Timestamp, active_combos: pd.DataFrame) -> pd.DataFrame:
    dates = pd.DataFrame({"forecast_date": pd.date_range(start=start_date, end=end_date, freq="D")})
    dates["_key"] = 1
    combos = active_combos.copy()
    combos["_key"] = 1
    spine = dates.merge(combos, on="_key").drop(columns="_key")
    return spine


NO_PRIOR_CONSUMPTION_SENTINEL_DAYS = 9999


def add_demand_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Option 2: intermittent-demand recency/frequency features. These give the
    model a stable, non-zero signal to lean on even on days where
    components_consumed is 0, e.g. "this category is typically consumed
    every 3-4 days" instead of a bare string of zeros.
    """
    grp = df.groupby(["branch_id", "component_category"])["components_consumed"]

    df["avg_daily_consumption_30d"] = grp.rolling(window=30, min_periods=1).mean().reset_index(drop=True)
    df["avg_daily_consumption_90d"] = grp.rolling(window=90, min_periods=1).mean().reset_index(drop=True)

    had_consumption = (df["components_consumed"] > 0).astype(int)
    active_days_30d = had_consumption.groupby([df["branch_id"], df["component_category"]]).rolling(
        window=30, min_periods=1
    ).sum().reset_index(drop=True)
    active_days_90d = had_consumption.groupby([df["branch_id"], df["component_category"]]).rolling(
        window=90, min_periods=1
    ).sum().reset_index(drop=True)
    df["consumption_frequency_30d"] = (active_days_30d / 30).round(4)
    df["consumption_frequency_90d"] = (active_days_90d / 90).round(4)

    last_consumption_date = df["forecast_date"].where(df["components_consumed"] > 0)
    last_consumption_date = last_consumption_date.groupby([df["branch_id"], df["component_category"]]).ffill()
    days_since = (df["forecast_date"] - last_consumption_date).dt.days
    df["days_since_last_consumption"] = days_since.fillna(NO_PRIOR_CONSUMPTION_SENTINEL_DAYS).astype(int)

    return df


def add_rolling_and_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["branch_id", "component_category", "forecast_date"]).reset_index(drop=True)
    grp = df.groupby(["branch_id", "component_category"])["components_consumed"]

    df["components_last_7_days"] = grp.rolling(window=7, min_periods=1).sum().reset_index(drop=True)
    df["components_last_30_days"] = grp.rolling(window=30, min_periods=1).sum().reset_index(drop=True)
    df["components_last_90_days"] = grp.rolling(window=90, min_periods=1).sum().reset_index(drop=True)

    df = add_demand_history_features(df)

    df["_cum"] = df.groupby(["branch_id", "component_category"])["components_consumed"].cumsum()
    cum_grp = df.groupby(["branch_id", "component_category"])["_cum"]

    for horizon in (30, 60, 90):
        shifted = cum_grp.shift(-horizon)
        df[f"target_{horizon}d"] = shifted - df["_cum"]

    df = df.dropna(subset=["target_30d", "target_60d", "target_90d"]).reset_index(drop=True)
    df = df.drop(columns=["_cum"])
    return df


OUTPUT_COLUMNS = [
    "forecast_date", "branch_id", "component_category",
    "jobs_received", "breakdown_jobs", "pm_jobs", "scheduled_maintenance_jobs", "overhaul_jobs",
    "critical_failure_jobs", "high_failure_jobs",
    "adhoc_jobs_count",
    "active_machine_count", "machines_age_gt_10_years", "machines_smu_gt_20000",
    "workshop_specialization",
    "components_consumed", "components_last_7_days", "components_last_30_days", "components_last_90_days",
    "days_since_last_consumption",
    "avg_daily_consumption_30d", "avg_daily_consumption_90d",
    "consumption_frequency_30d", "consumption_frequency_90d",
    "target_30d", "target_60d", "target_90d",
]


def main() -> None:
    branch_df = load_branch_master(BRANCH_MASTER_PATH)
    valid_branch_ids = set(branch_df["branch_id"])

    machine_df = load_machine_master(MACHINE_MASTER_PATH, valid_branch_ids)
    valid_machine_ids = set(machine_df["machine_id"])
    machine_branch_map = dict(zip(machine_df["machine_id"], machine_df["branch_id"]))
    if "serial_no" in machine_df.columns:
        machine_branch_map["_serials"] = list(
            zip(machine_df["machine_id"], machine_df["serial_no"].map(clean_spacing).str.upper())
        )

    _ = load_machine_types(MACHINE_TYPES_PATH)

    job_df = load_job_history(JOB_HISTORY_PATH, valid_branch_ids, valid_machine_ids, machine_branch_map)
    valid_job_ids = set(job_df["job_id"])

    consumption_df = load_component_consumption(
        COMPONENT_CONSUMPTION_PATH, valid_branch_ids, valid_machine_ids, valid_job_ids, machine_branch_map, job_df
    )

    branch_ids = sorted(valid_branch_ids)

    start_date = consumption_df["consumption_date"].min()
    end_date = consumption_df["consumption_date"].max()

    active_combos = get_active_branch_category_combos(consumption_df)
    spine = build_date_spine(start_date, end_date, active_combos)

    job_features = build_job_features(job_df)
    df = spine.merge(job_features, on=["forecast_date", "branch_id"], how="left")
    job_cols = [c for c in job_features.columns if c not in ("forecast_date", "branch_id")]
    df[job_cols] = df[job_cols].fillna(0).astype(int)

    fleet_features = build_fleet_features(machine_df, branch_ids)
    df = df.merge(fleet_features, on="branch_id", how="left")

    df = df.merge(branch_df[["branch_id", "workshop_specialization"]], on="branch_id", how="left")

    consumption_agg = (
        consumption_df.groupby(["consumption_date", "branch_id", "component_category"])["qty_consumed"]
        .sum()
        .reset_index()
        .rename(columns={"consumption_date": "forecast_date", "qty_consumed": "components_consumed"})
    )
    df = df.merge(consumption_agg, on=["forecast_date", "branch_id", "component_category"], how="left")
    df["components_consumed"] = df["components_consumed"].fillna(0)

    df = add_rolling_and_targets(df)

    df = df[OUTPUT_COLUMNS]

    assert df.isna().sum().sum() == 0, "Final dataset contains null values."
    assert not df.duplicated(subset=["forecast_date", "branch_id", "component_category"]).any()

    df.to_csv(OUTPUT_PATH, index=False, header=True, encoding="utf-8")


if __name__ == "__main__":
    main()