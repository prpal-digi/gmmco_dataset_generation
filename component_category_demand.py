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
OUTPUT_PATH = Path("component_category_demand_training_dataset.csv")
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


def parse_maintenance_days(value) -> int:
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else 90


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


def load_machine_master(path: Path, valid_branch_ids: set, machine_type_df: pd.DataFrame) -> pd.DataFrame:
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
    if "machine_type_id" in df.columns:
        df["machine_type_id"] = df["machine_type_id"].map(norm_upper)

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
    df["smu_hours"] = df["smu_hours"].fillna(df["smu_hours"].median()).fillna(0.0)

    if "mfg_year" in df.columns:
        df["mfg_year"] = to_numeric(df["mfg_year"])
    else:
        df["mfg_year"] = REFERENCE_DATE.year - df["machine_age_years"]

    if "last_service_date" in df.columns:
        df["last_service_date"] = pd.to_datetime(df["last_service_date"], errors="coerce", dayfirst=True)
    else:
        df["last_service_date"] = pd.NaT
    df["last_service_date"] = df["last_service_date"].fillna(REFERENCE_DATE - pd.Timedelta(days=90))

    if not machine_type_df.empty and "machine_type_id" in df.columns:
        df = df.merge(machine_type_df, on="machine_type_id", how="left")
    df["scheduled_maintenance_days"] = (
        to_numeric(df.get("scheduled_maintenance_days", pd.Series(90, index=df.index)))
        .fillna(90)
        .astype(int)
        .clip(lower=1)
    )

    df["machine_status"] = df.get("machine_status", pd.Series("ACTIVE", index=df.index)).map(norm_upper)
    df["_is_active"] = df["machine_status"].isin({"", "ACTIVE", "IN SERVICE", "OPERATIONAL"})

    return df.reset_index(drop=True)


def load_machine_types(path: Path) -> pd.DataFrame:
    try:
        df = normalize_columns(read_source(path, dtype=str, keep_default_na=False))
    except Exception:
        return pd.DataFrame(columns=["machine_type_id", "scheduled_maintenance_days"])
    if "machine_type_id" not in df.columns:
        return pd.DataFrame(columns=["machine_type_id", "scheduled_maintenance_days"])
    df["machine_type_id"] = df["machine_type_id"].map(norm_upper)
    if "scheduled_maintainence_period" in df.columns:
        source_col = "scheduled_maintainence_period"
    elif "scheduled_maintenance_period" in df.columns:
        source_col = "scheduled_maintenance_period"
    else:
        source_col = None
    df["scheduled_maintenance_days"] = (
        df[source_col].map(parse_maintenance_days) if source_col else 90
    )
    return df[["machine_type_id", "scheduled_maintenance_days"]].drop_duplicates("machine_type_id")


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
    return dates.merge(combos, on="_key").drop(columns="_key")


def build_dynamic_fleet_features(machine_df: pd.DataFrame, dates: pd.Series, branch_ids: list) -> pd.DataFrame:
    active = machine_df[machine_df["_is_active"]].copy()
    rows = []
    for branch_id in branch_ids:
        subset = active[active["branch_id"] == branch_id]
        if subset.empty:
            for forecast_date in dates:
                rows.append({
                    "forecast_date": forecast_date,
                    "branch_id": branch_id,
                    "active_machine_count": 0,
                    "machines_age_gt_10_years": 0,
                    "machines_smu_gt_20000": 0,
                    "high_risk_machine_count": 0,
                    "avg_machine_age": 0.0,
                    "avg_smu_hours": 0.0,
                    "machines_due_for_service_30d": 0,
                    "machines_due_for_service_60d": 0,
                    "machines_due_for_service_90d": 0,
                })
            continue

        mfg_year = subset["mfg_year"].fillna(REFERENCE_DATE.year - subset["machine_age_years"]).to_numpy(dtype=float)
        smu = subset["smu_hours"].fillna(0.0).to_numpy(dtype=float)
        last_service = pd.to_datetime(subset["last_service_date"], errors="coerce").fillna(REFERENCE_DATE - pd.Timedelta(days=90))
        last_service_values = last_service.to_numpy(dtype="datetime64[D]")
        service_days = subset["scheduled_maintenance_days"].fillna(90).clip(lower=1).to_numpy(dtype=int)

        for forecast_date in dates:
            current = np.datetime64(pd.Timestamp(forecast_date).date())
            current_year = pd.Timestamp(forecast_date).year
            age = np.maximum(current_year - mfg_year, 0)

            days_since = (current - last_service_values).astype("timedelta64[D]").astype(int)
            days_until_next = np.where(
                days_since >= 0,
                service_days - (days_since % service_days),
                -days_since + service_days,
            )

            rows.append({
                "forecast_date": forecast_date,
                "branch_id": branch_id,
                "active_machine_count": len(subset),
                "machines_age_gt_10_years": int((age > 10).sum()),
                "machines_smu_gt_20000": int((smu > 20000).sum()),
                "high_risk_machine_count": int(((age > 6) | (smu > 20000)).sum()),
                "avg_machine_age": round(float(np.mean(age)), 4),
                "avg_smu_hours": round(float(np.mean(smu)), 2),
                "machines_due_for_service_30d": int((days_until_next <= 30).sum()),
                "machines_due_for_service_60d": int((days_until_next <= 60).sum()),
                "machines_due_for_service_90d": int((days_until_next <= 90).sum()),
            })
    return pd.DataFrame(rows)


def assign_service_branch_to_machines(machine_df: pd.DataFrame, job_df: pd.DataFrame) -> pd.DataFrame:
    service_branch = (
        job_df.groupby(["machine_id", "branch_id"])
        .size()
        .reset_index(name="_job_count")
        .sort_values(["machine_id", "_job_count"], ascending=[True, False])
        .drop_duplicates("machine_id")
        [["machine_id", "branch_id"]]
        .rename(columns={"branch_id": "service_branch_id"})
    )
    df = machine_df.merge(service_branch, on="machine_id", how="left")
    df["branch_id"] = df["service_branch_id"].fillna(df["branch_id"])
    return df.drop(columns=["service_branch_id"])


NO_PRIOR_CONSUMPTION_SENTINEL_DAYS = 9999


def add_rolling_and_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["branch_id", "component_category", "forecast_date"]).reset_index(drop=True)
    grp = df.groupby(["branch_id", "component_category"])["components_consumed"]

    df["components_last_7_days"] = grp.rolling(window=7, min_periods=1).sum().reset_index(drop=True)
    df["components_last_30_days"] = grp.rolling(window=30, min_periods=1).sum().reset_index(drop=True)
    df["components_last_90_days"] = grp.rolling(window=90, min_periods=1).sum().reset_index(drop=True)
    df["avg_daily_consumption_7d"] = grp.rolling(window=7, min_periods=1).mean().reset_index(drop=True)
    df["avg_daily_consumption_30d"] = grp.rolling(window=30, min_periods=1).mean().reset_index(drop=True)
    df["avg_daily_consumption_90d"] = grp.rolling(window=90, min_periods=1).mean().reset_index(drop=True)

    for lag_days in (1, 7, 14, 30):
        df[f"components_lag_{lag_days}d"] = grp.shift(lag_days).fillna(0)

    previous_30d = grp.rolling(window=30, min_periods=1).sum().reset_index(drop=True).groupby(
        [df["branch_id"], df["component_category"]]
    ).shift(30)
    previous_90d = grp.rolling(window=90, min_periods=1).sum().reset_index(drop=True).groupby(
        [df["branch_id"], df["component_category"]]
    ).shift(90)
    df["consumption_growth_30d"] = (
        (df["components_last_30_days"] - previous_30d) / previous_30d.replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0).round(4)
    df["consumption_growth_90d"] = (
        (df["components_last_90_days"] - previous_90d) / previous_90d.replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0).round(4)

    last_consumption_date = df["forecast_date"].where(df["components_consumed"] > 0)
    last_consumption_date = last_consumption_date.groupby([df["branch_id"], df["component_category"]]).ffill()
    days_since = (df["forecast_date"] - last_consumption_date).dt.days
    df["days_since_last_consumption"] = days_since.fillna(NO_PRIOR_CONSUMPTION_SENTINEL_DAYS).astype(int)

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
    "active_machine_count", "machines_age_gt_10_years", "machines_smu_gt_20000", "high_risk_machine_count",
    "avg_machine_age", "avg_smu_hours",
    "machines_due_for_service_30d", "machines_due_for_service_60d", "machines_due_for_service_90d",
    "components_consumed", "components_last_7_days", "components_last_30_days", "components_last_90_days",
    "avg_daily_consumption_7d", "avg_daily_consumption_30d", "avg_daily_consumption_90d",
    "components_lag_1d", "components_lag_7d", "components_lag_14d", "components_lag_30d",
    "consumption_growth_30d", "consumption_growth_90d", "days_since_last_consumption",
    "target_30d", "target_60d", "target_90d",
]


def main() -> None:
    branch_df = load_branch_master(BRANCH_MASTER_PATH)
    valid_branch_ids = set(branch_df["branch_id"])

    machine_type_df = load_machine_types(MACHINE_TYPES_PATH)
    machine_df = load_machine_master(MACHINE_MASTER_PATH, valid_branch_ids, machine_type_df)
    valid_machine_ids = set(machine_df["machine_id"])
    machine_branch_map = dict(zip(machine_df["machine_id"], machine_df["branch_id"]))
    if "serial_no" in machine_df.columns:
        machine_branch_map["_serials"] = list(
            zip(machine_df["machine_id"], machine_df["serial_no"].map(clean_spacing).str.upper())
        )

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

    service_machine_df = assign_service_branch_to_machines(machine_df, job_df)
    fleet_features = build_dynamic_fleet_features(service_machine_df, pd.Series(sorted(spine["forecast_date"].unique())), branch_ids)
    df = df.merge(fleet_features, on=["forecast_date", "branch_id"], how="left")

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
