"""
================================================================================
generate_job_volume_training_dataset.py
================================================================================
Senior Data Engineer — GMMCO Workload Forecasting Engine
Generates : job_volume_training_dataset_v1.csv

Source files (place in workload_forecast_demand_assets/ or configure paths below):
  job_history(in).csv                 → completed/historical workshop job records
  service_jobs_bronze(in).csv         → service requests: breakdown calls, PM
                                         requests, field service, warranty service
  work_order(in).csv                  → work order execution details
  machine_master_in_.csv              → machine SMU, age, branch
  machine_types_category_Sheet1_.csv  → machine category / scheduled maintenance
  Branchmaster.xlsx                   → branch capacity and specialization
  bay_feature_engineered_dataset.csv  → (optional) pre-engineered bay features,
                                         merged in as-is if present

--------------------------------------------------------------------------------
WHY THREE JOB SOURCES INSTEAD OF ONE
--------------------------------------------------------------------------------
In a real GMMCO workshop, "a job" doesn't start life as a job_history row. It
starts as a service request (a customer calls in a breakdown, or a PM comes
due), which may or may not be converted into an actual workshop job with a
work order. Training a workload forecasting model on job_history alone
under-counts real demand: it only sees requests that were successfully
converted and completed, and it misses execution detail (planned vs actual
labour, technician assignment) that only work_order carries.

This script therefore builds a unified "Job Universe" in three stages:
  1. Historical jobs   — job_history rows, treated as ground truth completed jobs.
  2. Service requests   — service_jobs_bronze rows are the demand signal. Where a
     request was converted into a workshop job (linked via a job id), it enriches
     the existing job_history row instead of being counted twice. Where a request
     was NOT converted (still open, or handled without ever getting a formal job
     id), it is promoted into a synthetic job row — because for a *volume*
     forecasting model, an unconverted breakdown call is still demand that
     happened, and dropping it would understate the workshop's real workload.
  3. Work orders        — work_order rows are joined on top to backfill execution
     detail (technician count, labour hours, planned vs actual timing) wherever
     job_history/service rows are missing it.

--------------------------------------------------------------------------------
SCHEMA ASSUMPTIONS FOR THE TWO NEW SOURCES (IMPORTANT — READ BEFORE RUNNING)
--------------------------------------------------------------------------------
I was not given actual column headers for service_jobs_bronze(in).csv or
work_order(in).csv, so the loaders below assume a reasonable schema and are
written defensively: every column is looked up via `_first_present_col()`
with fallback names, and anything genuinely missing is filled with a sensible
default and logged as a warning rather than raising. If your real files use
different header names, add them to the alias lists near the top of
`load_service_jobs()` / `load_work_orders()` — you do not need to touch the
join or feature-engineering logic below that point.

Assumed service_jobs_bronze(in).csv columns (post-normalisation):
  service_request_id, branch_id, machine_serial_no, request_type
    (Breakdown Call / Preventive Maintenance Request / Field Service Request /
     Warranty Service Request), request_date, status (Open/Converted/Closed/
     Cancelled), converted_job_id (blank if never converted), technician_id,
     priority

Assumed work_order(in).csv columns (post-normalisation):
  work_order_id, job_id, service_request_id, machine_serial_no, branch_id,
  order_type, planned_start_date, planned_end_date, actual_start_date,
  actual_end_date, assigned_technician_id, technician_count, labor_hours,
  status

Note on prompt source files vs available files (unchanged from earlier note):
  The prompt lists:  job_history.csv, service_jobs_bronze.csv, work_order.csv,
                     bay_feature_engineered_dataset.csv
  job_history_clean__2_.xlsx / job_history(in).csv already contains all bay
  timestamps, failure codes, technician IDs, and most other fields those files
  would contribute for jobs that originated and completed inside the workshop.
  service_jobs_bronze and work_order are additive — they extend the universe
  with demand that job_history alone doesn't capture (see above), not a
  replacement for it.
================================================================================
"""

import os
import sys
import logging
import warnings
import numpy  as np
import pandas as pd
from pathlib   import Path
from datetime  import datetime, date

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0.  LOGGING
# ─────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("job_volume_etl")

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CONFIGURABLE FILE PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path("job_volume_model_assets")

# Primary source — job history (accept both naming conventions)
JOB_HISTORY_PATHS = [
    BASE_DIR / "job_history(in).csv",
]

# NEW — service requests (demand signal: breakdown / PM / field / warranty)
SERVICE_JOBS_PATHS = [
    BASE_DIR / "service_jobs_bronze(in).csv",
]

# NEW — work order execution detail
WORK_ORDER_PATHS = [
    BASE_DIR / "work_order(in).csv",
]

MACHINE_MASTER_PATHS = [
    BASE_DIR / "machine_master.csv",
]

MACHINE_TYPES_PATHS = [
    BASE_DIR / "machine_types_category(Sheet1).csv",
]

BRANCH_MASTER_PATHS = [
    BASE_DIR / "Branchmaster.xlsx",
]

# NEW — optional pre-engineered bay features (merged in as-is on job_id if present)
BAY_FEATURES_PATHS = [
    BASE_DIR / "bay_feature_engineered_dataset.csv",
]

OUTPUT_PATH = BASE_DIR / "job_volume_training_dataset_v1.csv"

# ─────────────────────────────────────────────────────────────────────────────
# 2.  REFERENCE TABLES (hardcoded business rules)
# ─────────────────────────────────────────────────────────────────────────────

# Component category → Required skill category
SKILL_MAP = {
    "engine":        "Engine Technician",
    "hydraulics":    "Hydraulic Specialist",
    "hydraulic":     "Hydraulic Specialist",
    "transmission":  "Transmission Specialist",
    "electrical":    "Electrical Technician",
    "undercarriage": "Undercarriage Technician",
    "drivetrain":    "Transmission Specialist",
    "cooling":       "Engine Technician",
    "fuel system":   "Engine Technician",
    "filters":       "General Maintenance Technician",
    "seals":         "General Maintenance Technician",
    "structural":    "General Maintenance Technician",
    "unknown":       "General Maintenance Technician",
}

# Job type normalisation map (raw value → canonical)
JOB_TYPE_MAP = {
    "overhaul":              "Overhaul",
    "component replacement": "Repair",
    "scheduled maintenance": "Preventive Maintenance",
    "express service":       "Preventive Maintenance",
    "emergency repair":      "Breakdown",
    "pdi":                   "PDI",
    "inspection":            "Inspection",
    "warranty repair":       "Warranty",
    "diagnostic":            "Inspection",
    "breakdown":             "Breakdown",
    "repair":                "Repair",
    "preventive maintenance":"Preventive Maintenance",
    "pm":                    "Preventive Maintenance",
}

# NEW — service request type → canonical job type (used when promoting an
# unconverted service request into a synthetic job row)
SERVICE_TYPE_MAP = {
    "breakdown call":                 "Breakdown",
    "breakdown":                      "Breakdown",
    "preventive maintenance request": "Preventive Maintenance",
    "pm request":                     "Preventive Maintenance",
    "field service request":         "Repair",
    "field service":                  "Repair",
    "warranty service request":      "Warranty",
    "warranty":                       "Warranty",
    "warranty service":               "Warranty",
}

# Overhaul category normalisation
OVH_CAT_MAP = {
    "minor overhaul":         "Engine Overhaul",
    "major overhaul":         "Full Machine Rebuild",
    "intermediate overhaul":  "Hydraulic Rebuild",
    "component overhaul":     "Transmission Rebuild",
    "engine overhaul":        "Engine Overhaul",
    "full machine rebuild":   "Full Machine Rebuild",
    "hydraulic rebuild":      "Hydraulic Rebuild",
    "transmission rebuild":   "Transmission Rebuild",
}

# Failure code → severity (FC001-005=Critical, 006-010=Major, 011-015=Moderate, 016-019=Minor)
def _fc_to_severity(fc: str) -> str:
    try:
        n = int(str(fc).strip().upper().replace("FC", ""))
        if n <= 5:  return "Critical"
        if n <= 10: return "Major"
        if n <= 15: return "Moderate"
        return "Minor"
    except Exception:
        return "Unknown"

# Industry season flag by month
SEASON_MAP = {
    1: "Construction Peak Season",
    2: "Construction Peak Season",
    3: "Harvest Season",
    4: "Harvest Season",
    5: "Normal",
    6: "Monsoon Season",
    7: "Monsoon Season",
    8: "Monsoon Season",
    9: "Monsoon Season",
    10: "Festival Slowdown",
    11: "Mining Peak Season",
    12: "Mining Peak Season",
}

# Indian public holidays (static calendar)
INDIA_HOLIDAYS = {
    date(2025, 1, 26),   # Republic Day
    date(2025, 8, 15),   # Independence Day
    date(2025, 10, 2),   # Gandhi Jayanti
    date(2025, 10, 20),  # Diwali
    date(2025, 12, 25),  # Christmas
    date(2026, 1, 26),   # Republic Day
    date(2026, 8, 15),   # Independence Day
    date(2026, 10, 2),   # Gandhi Jayanti
    date(2026, 10, 9),   # Diwali (approx)
    date(2026, 12, 25),  # Christmas
}

# Completed / closed statuses to KEEP from job_history
VALID_STATUSES = {"completed", "closed", "delivered"}

# NEW — service request statuses that count as "happened" demand even when
# never converted into a formal job_history row. Cancelled/duplicate requests
# are excluded since they never consumed workshop capacity.
VALID_SERVICE_STATUSES = {"open", "converted", "closed", "in progress", "scheduled"}
EXCLUDED_SERVICE_STATUSES = {"cancelled", "canceled", "duplicate", "rejected"}

# ─────────────────────────────────────────────────────────────────────────────
# 3.  UTILITY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_path(candidates: list) -> Path:
    """Return first path that exists from a list of candidates."""
    for p in candidates:
        if Path(p).exists():
            return Path(p)
    return None


def _load_file(path: Path) -> pd.DataFrame:
    """Load CSV or Excel based on suffix."""
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    return pd.read_csv(path)


def _normalise_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Strip, lowercase, underscore all column names."""
    df.columns = (
        df.columns
        .str.strip()
        .str.replace(r"\xa0", "", regex=False)
        .str.lower()
        .str.replace(r"[\s\-\/]+", "_", regex=True)
    )
    return df


def _first_present_col(df: pd.DataFrame, candidates: list, default=None):
    """
    Return the first column name from `candidates` that exists in df, else None.
    Used throughout the new loaders so that if the real file uses a slightly
    different header than assumed, only this alias list needs updating.
    """
    for c in candidates:
        if c in df.columns:
            return c
    return default


def _parse_engine_hours(val) -> float:
    """Handle mixed formats: '3.7k hrs', '7345.4 hrs', '16270', 3.7 → float."""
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


def _safe_date(val) -> pd.Timestamp:
    try:
        return pd.to_datetime(val, errors="coerce")
    except Exception:
        return pd.NaT


# ─────────────────────────────────────────────────────────────────────────────
# 4.  LOAD & CLEAN EACH SOURCE
# ─────────────────────────────────────────────────────────────────────────────

def load_job_history() -> pd.DataFrame:
    log.info("Loading job history …")
    path = _resolve_path(JOB_HISTORY_PATHS)
    if path is None:
        raise FileNotFoundError(
            f"Job history file not found. Tried: {[str(p) for p in JOB_HISTORY_PATHS]}"
        )
    df = _load_file(path)
    log.info("  Loaded %d raw rows from %s", len(df), path.name)

    # ── normalise column names ────────────────────────────────────────────────
    df = _normalise_cols(df)

    # ── canonical column renames ──────────────────────────────────────────────
    rename = {
        "job_id":                 "job_id",
        "branch_id":              "branch_id",
        "technician_id":          "technician_id",
        "machine_serial_no":      "serial_no",
        "job_type":               "job_type",
        "component_category":     "component_category",
        "job_status":             "job_status",
        "job_priority":           "job_priority",
        "overhaul_category":      "overhaul_category",
        "overhaul_flag":          "overhaul_flag",
        "required_skill_category":"required_skill_category",
        "receipt_date":           "receipt_date",
        "completion_date":        "completion_date",
        "bay_id":                 "bay_id",
        "bay_in_timestamp":       "bay_in_timestamp",
        "bay_out_timestamp":      "bay_out_timestamp",
        "smu_hours_at_receipt":   "smu_hours_at_receipt",
        "usage_intensity":        "usage_intensity",
        "failure_code":           "failure_code",
        "failure_severity":       "failure_severity",
        "actual_labor_hours":     "actual_labor_hours",
        "technician_count":       "technician_count",
        "overtime_hours":         "overtime_hours",
        "month":                  "month",
        "quarter":                "quarter",
        "is_public_holiday":      "is_public_holiday",
        "industry_season_flag":   "industry_season_flag",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # ── ID standardisation ────────────────────────────────────────────────────
    df["job_id"]    = df["job_id"].astype(str).str.strip().str.upper()
    df["branch_id"] = df["branch_id"].astype(str).str.strip().str.upper()
    df["serial_no"] = df["serial_no"].astype(str).str.strip().str.upper()

    # ── parse dates ───────────────────────────────────────────────────────────
    df["receipt_date"]    = pd.to_datetime(df["receipt_date"],    errors="coerce")
    df["completion_date"] = pd.to_datetime(df["completion_date"], errors="coerce")
    df["bay_in_timestamp"]  = pd.to_datetime(df["bay_in_timestamp"],  errors="coerce")
    df["bay_out_timestamp"] = pd.to_datetime(df["bay_out_timestamp"], errors="coerce")

    # ── numeric fields ────────────────────────────────────────────────────────
    df["smu_hours_at_receipt"] = pd.to_numeric(df["smu_hours_at_receipt"], errors="coerce")
    df["actual_labor_hours"]   = pd.to_numeric(df["actual_labor_hours"],   errors="coerce")
    df["technician_count"]     = pd.to_numeric(df["technician_count"],     errors="coerce")
    df["overtime_hours"]       = pd.to_numeric(df["overtime_hours"],       errors="coerce")

    # NEW — lineage columns so the final output can show where each row came from
    df["job_source"]         = "Historical Job"
    df["service_request_id"] = "NONE"
    df["work_order_id"]      = "NONE"

    log.info("  Job history loaded: %d rows", len(df))
    return df


def load_service_jobs() -> pd.DataFrame:
    """
    NEW — Load service_jobs_bronze(in).csv: breakdown calls, PM requests,
    field service requests, warranty service requests. See the module
    docstring's SCHEMA ASSUMPTIONS section for the expected columns; every
    lookup below is defensive so a missing/renamed column degrades gracefully
    with a logged warning instead of crashing the pipeline.
    """
    log.info("Loading service jobs (bronze) …")
    path = _resolve_path(SERVICE_JOBS_PATHS)
    if path is None:
        log.warning(
            "  service_jobs_bronze not found (tried: %s) — proceeding with "
            "job_history only. Job volume will be understated relative to real "
            "demand if service requests exist upstream.",
            [str(p) for p in SERVICE_JOBS_PATHS],
        )
        return pd.DataFrame()

    df = _load_file(path)
    df = _normalise_cols(df)
    log.info("  Loaded %d raw service-request rows from %s", len(df), path.name)

    # ── resolve columns defensively (see alias lists — edit here if your real
    #     file uses different headers) ────────────────────────────────────────
    col_req_id   = _first_present_col(df, ["service_request_id", "request_id", "sr_id"])
    col_branch   = _first_present_col(df, ["branch_id"])
    col_serial   = _first_present_col(df, ["machine_serial_no", "serial_no"])
    col_req_type = _first_present_col(df, ["request_type", "service_type", "job_type"])
    col_req_date = _first_present_col(df, ["request_date", "created_date", "logged_date"])
    col_status   = _first_present_col(df, ["status", "request_status"])
    col_conv_job = _first_present_col(df, ["converted_job_id", "job_id", "linked_job_id"])
    col_tech     = _first_present_col(df, ["technician_id"])
    col_priority = _first_present_col(df, ["priority", "job_priority"])

    if col_req_id is None:
        log.warning("  service_jobs_bronze: no request-id column found — "
                     "generating a positional id (SVC-ROW-<n>).")
        df["service_request_id"] = ["SVC-ROW-" + str(i) for i in range(len(df))]
    else:
        df["service_request_id"] = df[col_req_id].astype(str).str.strip().str.upper()

    df["branch_id"] = (
        df[col_branch].astype(str).str.strip().str.upper()
        if col_branch else "UNKNOWN"
    )
    df["serial_no"] = (
        df[col_serial].astype(str).str.strip().str.upper()
        if col_serial else "UNKNOWN"
    )
    df["_request_type_raw"] = (
        df[col_req_type].astype(str).str.strip().str.lower()
        if col_req_type else "unknown"
    )
    df["request_date"] = (
        pd.to_datetime(df[col_req_date], errors="coerce")
        if col_req_date else pd.NaT
    )
    df["_status_norm"] = (
        df[col_status].astype(str).str.strip().str.lower()
        if col_status else "open"
    )
    df["converted_job_id"] = (
        df[col_conv_job].astype(str).str.strip().str.upper()
        if col_conv_job else "NONE"
    )
    # A request only counts as "converted" if it actually links to a non-empty id
    df.loc[df["converted_job_id"].isin(["", "NAN", "NONE"]), "converted_job_id"] = "NONE"

    df["technician_id"] = (
        df[col_tech].astype(str).str.strip() if col_tech else "UNKNOWN_TECH"
    )
    df["job_priority"] = (
        df[col_priority].astype(str).str.strip().str.title() if col_priority else "Medium"
    )

    log.info("  Service jobs loaded: %d rows (%d already linked to a job_id)",
              len(df), (df["converted_job_id"] != "NONE").sum())
    return df


def load_work_orders() -> pd.DataFrame:
    """
    NEW — Load work_order(in).csv: planned/actual execution detail for jobs.
    See module docstring's SCHEMA ASSUMPTIONS section. Defensive column
    lookup, same pattern as load_service_jobs().
    """
    log.info("Loading work orders …")
    path = _resolve_path(WORK_ORDER_PATHS)
    if path is None:
        log.warning(
            "  work_order file not found (tried: %s) — proceeding without "
            "work-order enrichment (technician/labour detail will rely on "
            "job_history alone).",
            [str(p) for p in WORK_ORDER_PATHS],
        )
        return pd.DataFrame()

    df = _load_file(path)
    df = _normalise_cols(df)
    log.info("  Loaded %d raw work-order rows from %s", len(df), path.name)

    col_wo_id      = _first_present_col(df, ["work_order_id", "wo_id"])
    col_job_id     = _first_present_col(df, ["job_id"])
    col_req_id     = _first_present_col(df, ["service_request_id", "request_id"])
    col_serial     = _first_present_col(df, ["machine_serial_no", "serial_no"])
    col_branch     = _first_present_col(df, ["branch_id"])
    col_tech_count = _first_present_col(df, ["technician_count", "assigned_technician_count"])
    col_labor_hrs  = _first_present_col(df, ["labor_hours", "actual_labor_hours", "labour_hours"])
    col_plan_start = _first_present_col(df, ["planned_start_date"])
    col_plan_end   = _first_present_col(df, ["planned_end_date"])
    col_act_start  = _first_present_col(df, ["actual_start_date", "bay_in_timestamp"])
    col_act_end    = _first_present_col(df, ["actual_end_date", "bay_out_timestamp"])
    col_status     = _first_present_col(df, ["status", "work_order_status"])

    if col_wo_id is None:
        log.warning("  work_order: no work-order-id column found — "
                     "generating a positional id (WO-ROW-<n>).")
        df["work_order_id"] = ["WO-ROW-" + str(i) for i in range(len(df))]
    else:
        df["work_order_id"] = df[col_wo_id].astype(str).str.strip().str.upper()

    df["job_id"] = (
        df[col_job_id].astype(str).str.strip().str.upper() if col_job_id else "NONE"
    )
    df.loc[df["job_id"].isin(["", "NAN", "NONE"]), "job_id"] = "NONE"

    df["service_request_id"] = (
        df[col_req_id].astype(str).str.strip().str.upper() if col_req_id else "NONE"
    )
    df.loc[df["service_request_id"].isin(["", "NAN", "NONE"]), "service_request_id"] = "NONE"

    df["serial_no"] = (
        df[col_serial].astype(str).str.strip().str.upper() if col_serial else "UNKNOWN"
    )
    df["branch_id"] = (
        df[col_branch].astype(str).str.strip().str.upper() if col_branch else "UNKNOWN"
    )
    df["wo_technician_count"] = (
        pd.to_numeric(df[col_tech_count], errors="coerce") if col_tech_count else np.nan
    )
    df["wo_labor_hours"] = (
        pd.to_numeric(df[col_labor_hrs], errors="coerce") if col_labor_hrs else np.nan
    )
    df["wo_planned_start"] = pd.to_datetime(df[col_plan_start], errors="coerce") if col_plan_start else pd.NaT
    df["wo_planned_end"]   = pd.to_datetime(df[col_plan_end],   errors="coerce") if col_plan_end   else pd.NaT
    df["wo_actual_start"]  = pd.to_datetime(df[col_act_start],  errors="coerce") if col_act_start  else pd.NaT
    df["wo_actual_end"]    = pd.to_datetime(df[col_act_end],    errors="coerce") if col_act_end    else pd.NaT
    df["wo_status"] = (
        df[col_status].astype(str).str.strip().str.title() if col_status else "Unknown"
    )

    keep_cols = [
        "work_order_id", "job_id", "service_request_id", "serial_no", "branch_id",
        "wo_technician_count", "wo_labor_hours", "wo_planned_start", "wo_planned_end",
        "wo_actual_start", "wo_actual_end", "wo_status",
    ]
    df = df[keep_cols]

    log.info("  Work orders loaded: %d rows (%d linked via job_id, %d linked via service_request_id only)",
              len(df),
              (df["job_id"] != "NONE").sum(),
              ((df["job_id"] == "NONE") & (df["service_request_id"] != "NONE")).sum())
    return df


def load_machine_master() -> pd.DataFrame:
    log.info("Loading machine master …")
    path = _resolve_path(MACHINE_MASTER_PATHS)
    if path is None:
        log.warning("  Machine master not found — skipping enrichment")
        return pd.DataFrame()
    df = _load_file(path)
    df = _normalise_cols(df)

    # Normalise known column aliases
    col_aliases = {
        "enginee_hours": "engine_hours",
        "engine_hours":  "engine_hours",
        "mfg_year":      "mfg_year",
    }
    df = df.rename(columns={k: v for k, v in col_aliases.items() if k in df.columns})

    df["serial_no"]      = df["serial_no"].astype(str).str.strip().str.upper()
    df["home_branch_id"] = df["home_branch_id"].astype(str).str.strip().str.upper()
    df["engine_hours"]   = df["engine_hours"].apply(_parse_engine_hours)
    df["mfg_year"]       = pd.to_numeric(df["mfg_year"], errors="coerce").fillna(2015).astype(int)
    df["machine_age_years"] = datetime.now().year - df["mfg_year"]
    df = df.drop_duplicates(subset=["serial_no"])

    log.info("  Machine master loaded: %d rows", len(df))
    return df


def load_machine_types() -> pd.DataFrame:
    log.info("Loading machine types …")
    path = _resolve_path(MACHINE_TYPES_PATHS)
    if path is None:
        log.warning("  Machine types file not found — skipping")
        return pd.DataFrame()
    df = _load_file(path)
    df = _normalise_cols(df)

    # Normalise column names from actual file
    rename = {
        "machine_type_id":              "machine_type_id",
        "machine_category_name":        "machine_category_name",
        "scheduled_maintainence_period":"scheduled_maintenance_period",
        "part_id":                      "part_id",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    df["machine_type_id"] = (
        df["machine_type_id"].astype(str).str.strip().str.upper()
        .str.replace(r"\s+", " ", regex=True)
    )
    # Parse "90 Days" → 90
    df["maintenance_days"] = (
        df["scheduled_maintenance_period"]
        .astype(str).str.extract(r"(\d+)")[0]
        .astype(float).fillna(90)
    )
    log.info("  Machine types loaded: %d rows", len(df))
    return df


def load_branch_master() -> pd.DataFrame:
    log.info("Loading branch master …")
    path = _resolve_path(BRANCH_MASTER_PATHS)
    if path is None:
        log.warning("  Branch master not found — skipping enrichment")
        return pd.DataFrame()
    df = _load_file(path)
    df = _normalise_cols(df)
    df["branch_id"] = df["branch_id"].astype(str).str.strip().str.upper()
    df = df.drop_duplicates(subset=["branch_id"])

    # Select only needed branch columns
    keep = [c for c in ["branch_id","branch_name","city","state",
                         "total_bays","shift_count","operating_hours_per_day",
                         "workshop_specialization","branch_type","is_active"]
            if c in df.columns]
    df = df[keep]
    log.info("  Branch master loaded: %d rows", len(df))
    return df


def load_bay_features() -> pd.DataFrame:
    """
    NEW — Optional pre-engineered bay features file. Merged on job_id, as-is,
    late in the pipeline (does not participate in the job-universe build).
    """
    log.info("Loading bay feature engineered dataset (optional) …")
    path = _resolve_path(BAY_FEATURES_PATHS)
    if path is None:
        log.info("  bay_feature_engineered_dataset.csv not found — skipping (optional)")
        return pd.DataFrame()
    df = _load_file(path)
    df = _normalise_cols(df)
    if "job_id" not in df.columns:
        log.warning("  bay_feature_engineered_dataset.csv has no job_id column — cannot merge, skipping")
        return pd.DataFrame()
    df["job_id"] = df["job_id"].astype(str).str.strip().str.upper()
    df = df.drop_duplicates(subset=["job_id"])
    log.info("  Bay features loaded: %d rows, %d columns", len(df), len(df.columns))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4b. NEW — BUILD UNIFIED JOB UNIVERSE (job_history + service_jobs + work_order)
# ─────────────────────────────────────────────────────────────────────────────

def clean_and_filter_service_jobs(svc: pd.DataFrame) -> tuple:
    """
    Apply data-quality filters to service_jobs_bronze, mirroring
    clean_and_filter() for job_history but with its own status vocabulary.
    Returns (df, metrics).
    """
    metrics = {"service_total_input": len(svc)}
    if svc.empty:
        metrics["service_excluded_status"] = 0
        metrics["service_missing_key_removed"] = 0
        return svc, metrics

    before = len(svc)
    svc = svc[~svc["_status_norm"].isin(EXCLUDED_SERVICE_STATUSES)].copy()
    metrics["service_excluded_status"] = before - len(svc)
    log.info("  Service requests excluded (cancelled/duplicate/rejected): %d",
             metrics["service_excluded_status"])

    before = len(svc)
    svc = svc[
        svc["service_request_id"].notna() & (svc["service_request_id"] != "") &
        svc["branch_id"].notna() & (svc["branch_id"] != "") & (svc["branch_id"] != "NAN")
    ]
    metrics["service_missing_key_removed"] = before - len(svc)

    svc = svc.drop_duplicates(subset=["service_request_id"], keep="first")
    return svc, metrics


def build_job_universe(jh: pd.DataFrame, svc: pd.DataFrame) -> tuple:
    """
    Merge historical jobs with service requests into one unified job universe.

    Logic:
      - Every job_history row is kept as-is (job_source = "Historical Job").
      - A service request whose converted_job_id matches an existing
        job_history job_id is NOT appended as a new row — instead it enriches
        the matching job_history row (service_request_id backfilled, plus a
        request→completion lag feature) since that demand is already
        represented by the job_history row.
      - A service request that was never converted (or whose converted_job_id
        doesn't match any known job_history row) is promoted into a synthetic
        job row with job_source = "Service Request (Unconverted)", a
        synthetic job_id (SVC-<service_request_id>), job_status defaulted to
        its own status, and job_type derived from SERVICE_TYPE_MAP. This is
        what prevents the training set from under-counting real demand.

    Returns (unified_df, metrics).
    """
    metrics = {}
    jh = jh.copy()

    if svc.empty:
        metrics["service_jobs_merged_into_history"] = 0
        metrics["service_jobs_promoted_to_synthetic"] = 0
        return jh, metrics

    known_job_ids = set(jh["job_id"])

    is_linked = svc["converted_job_id"].isin(known_job_ids)
    linked_svc     = svc[is_linked].copy()
    unconverted    = svc[~is_linked].copy()

    # ── Enrich existing job_history rows with the linked service_request_id ──
    if not linked_svc.empty:
        link_map = linked_svc.drop_duplicates(subset=["converted_job_id"]).set_index("converted_job_id")["service_request_id"]
        mask = jh["job_id"].isin(link_map.index)
        jh.loc[mask, "service_request_id"] = jh.loc[mask, "job_id"].map(link_map)
    metrics["service_jobs_merged_into_history"] = len(linked_svc)
    log.info("  Service requests merged into existing job_history rows: %d", len(linked_svc))

    # ── Promote unconverted requests to synthetic job rows ───────────────────
    synth = pd.DataFrame()
    if not unconverted.empty:
        synth = pd.DataFrame({
            "job_id":              "SVC-" + unconverted["service_request_id"].astype(str),
            "branch_id":           unconverted["branch_id"],
            "technician_id":       unconverted["technician_id"],
            "serial_no":           unconverted["serial_no"],
            "job_type":            unconverted["_request_type_raw"].map(SERVICE_TYPE_MAP).fillna("Repair"),
            "component_category":  "Unknown",
            "job_status":          unconverted["_status_norm"].map(
                                        lambda s: "Completed" if s == "closed" else "Open"
                                    ),
            "job_priority":        unconverted["job_priority"],
            "overhaul_category":   np.nan,
            "overhaul_flag":       False,
            "required_skill_category": np.nan,
            "receipt_date":        unconverted["request_date"],
            "completion_date":     pd.NaT,   # unconverted → never completed in-workshop
            "bay_id":              np.nan,
            "bay_in_timestamp":     pd.NaT,
            "bay_out_timestamp":    pd.NaT,
            "smu_hours_at_receipt": np.nan,
            "usage_intensity":     np.nan,
            "failure_code":        "UNKNOWN",
            "failure_severity":    np.nan,
            "actual_labor_hours":  np.nan,
            "technician_count":    np.nan,
            "overtime_hours":      np.nan,
            "month":               np.nan,
            "quarter":             np.nan,
            "is_public_holiday":   np.nan,
            "industry_season_flag":np.nan,
            "job_source":          "Service Request (Unconverted)",
            "service_request_id": unconverted["service_request_id"],
            "work_order_id":      "NONE",
        })
    metrics["service_jobs_promoted_to_synthetic"] = len(synth)
    log.info("  Service requests promoted to synthetic job rows: %d", len(synth))

    unified = pd.concat([jh, synth], ignore_index=True, sort=False) if not synth.empty else jh
    return unified, metrics


def enrich_with_work_orders(df: pd.DataFrame, wo: pd.DataFrame) -> tuple:
    """
    NEW — Join work_order execution detail onto the unified job universe.

    Join priority (first match wins per row):
      1. job_id  (most reliable — direct link to a workshop job)
      2. service_request_id  (covers synthetic job rows promoted from an
         unconverted service request, where a work order was still raised
         directly off the request)

    Where job_history/synthetic rows are missing technician_count or
    actual_labor_hours, the work-order figures backfill them rather than
    overwriting real job_history data that already exists.
    """
    metrics = {"work_orders_matched_by_job_id": 0, "work_orders_matched_by_service_request_id": 0}
    if wo.empty:
        return df, metrics

    df = df.copy()

    # ── Match 1: job_id ────────────────────────────────────────────────────
    wo_by_job = wo[wo["job_id"] != "NONE"].drop_duplicates(subset=["job_id"], keep="last")
    matched_mask = df["job_id"].isin(wo_by_job["job_id"])
    metrics["work_orders_matched_by_job_id"] = int(matched_mask.sum())

    df = df.merge(
        wo_by_job.rename(columns={"work_order_id": "_wo_id_by_job"})
                  .drop(columns=["service_request_id", "serial_no", "branch_id"]),
        on="job_id", how="left",
    )

    # ── Match 2: service_request_id (fills only rows still unmatched) ────────
    still_unmatched = df["_wo_id_by_job"].isna()
    wo_by_svc = wo[wo["service_request_id"] != "NONE"].drop_duplicates(subset=["service_request_id"], keep="last")
    svc_join_cols = ["service_request_id", "work_order_id", "wo_technician_count", "wo_labor_hours",
                     "wo_planned_start", "wo_planned_end", "wo_actual_start", "wo_actual_end", "wo_status"]
    wo_by_svc = wo_by_svc[svc_join_cols].rename(columns={
        "work_order_id":      "_wo_id_by_svc",
        "wo_technician_count":"_wo_tc_by_svc",
        "wo_labor_hours":     "_wo_lh_by_svc",
        "wo_planned_start":   "_wo_ps_by_svc",
        "wo_planned_end":     "_wo_pe_by_svc",
        "wo_actual_start":    "_wo_as_by_svc",
        "wo_actual_end":      "_wo_ae_by_svc",
        "wo_status":          "_wo_st_by_svc",
    })
    df = df.merge(wo_by_svc, on="service_request_id", how="left")

    metrics["work_orders_matched_by_service_request_id"] = int(
        (still_unmatched & df["_wo_id_by_svc"].notna()).sum()
    )

    # ── Coalesce the two match paths into single working columns ─────────────
    df["work_order_id"]     = df["_wo_id_by_job"].fillna(df["_wo_id_by_svc"]).fillna(df["work_order_id"])
    df["_wo_technician_ct"] = df["wo_technician_count"].fillna(df["_wo_tc_by_svc"]) if "wo_technician_count" in df.columns else df["_wo_tc_by_svc"]
    df["_wo_labor_hrs"]     = df["wo_labor_hours"].fillna(df["_wo_lh_by_svc"])       if "wo_labor_hours"     in df.columns else df["_wo_lh_by_svc"]
    df["_wo_actual_start"]  = df["wo_actual_start"].fillna(df["_wo_as_by_svc"])      if "wo_actual_start"    in df.columns else df["_wo_as_by_svc"]
    df["_wo_actual_end"]    = df["wo_actual_end"].fillna(df["_wo_ae_by_svc"])        if "wo_actual_end"      in df.columns else df["_wo_ae_by_svc"]

    # ── Backfill job-level gaps from work-order detail (never overwrite real data) ──
    tc_missing = df["technician_count"].isna()
    df.loc[tc_missing, "technician_count"] = df.loc[tc_missing, "_wo_technician_ct"]

    labor_missing = df["actual_labor_hours"].isna()
    df.loc[labor_missing, "actual_labor_hours"] = df.loc[labor_missing, "_wo_labor_hrs"]

    bay_in_missing = df["bay_in_timestamp"].isna()
    df.loc[bay_in_missing, "bay_in_timestamp"] = df.loc[bay_in_missing, "_wo_actual_start"]

    bay_out_missing = df["bay_out_timestamp"].isna()
    df.loc[bay_out_missing, "bay_out_timestamp"] = df.loc[bay_out_missing, "_wo_actual_end"]

    completion_missing = df["completion_date"].isna()
    df.loc[completion_missing, "completion_date"] = df.loc[completion_missing, "_wo_actual_end"]

    # ── Drop helper columns ───────────────────────────────────────────────────
    drop_cols = [c for c in df.columns if c.startswith("_wo_") or c in (
        "_wo_id_by_job", "_wo_id_by_svc", "wo_technician_count", "wo_labor_hours",
        "wo_planned_start", "wo_planned_end", "wo_actual_start", "wo_actual_end", "wo_status",
        "_wo_ps_by_svc", "_wo_pe_by_svc", "_wo_st_by_svc",
    )]
    df = df.drop(columns=drop_cols, errors="ignore")

    log.info("  Work orders matched — by job_id: %d, by service_request_id only: %d",
              metrics["work_orders_matched_by_job_id"],
              metrics["work_orders_matched_by_service_request_id"])
    return df, metrics


# ─────────────────────────────────────────────────────────────────────────────
# 5.  DATA QUALITY — FILTER & CLEAN (job_history-specific rules, run BEFORE
#     the job universe is built, i.e. only on job_history rows)
# ─────────────────────────────────────────────────────────────────────────────

def clean_and_filter(df: pd.DataFrame) -> tuple:
    """Apply all business rules and data quality filters. Returns (df, metrics)."""
    metrics = {}
    metrics["total_input_records"] = len(df)

    # ── 5a. Remove duplicates on job_id ──────────────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["job_id"], keep="first")
    metrics["duplicates_removed"] = before - len(df)
    log.info("  Duplicates removed: %d", metrics["duplicates_removed"])

    # ── 5b. Keep only valid job statuses ─────────────────────────────────────
    before = len(df)
    df["_status_norm"] = df["job_status"].astype(str).str.strip().str.lower()
    df = df[df["_status_norm"].isin(VALID_STATUSES)].copy()
    metrics["invalid_status_removed"] = before - len(df)
    log.info("  Invalid-status jobs removed: %d  (kept: Completed/Closed/Delivered)",
             metrics["invalid_status_removed"])

    # ── 5c. Remove missing branch_id or serial_no ────────────────────────────
    before = len(df)
    df = df[
        df["branch_id"].notna() & (df["branch_id"] != "") & (df["branch_id"] != "NAN") &
        df["serial_no"].notna()  & (df["serial_no"] != "")
    ]
    metrics["missing_key_removed"] = before - len(df)

    # ── 5d. Remove invalid receipt dates ─────────────────────────────────────
    before = len(df)
    df = df[df["receipt_date"].notna()]
    metrics["invalid_date_removed"] = before - len(df)

    # ── 5e. Remove where completion_date < receipt_date ──────────────────────
    before = len(df)
    mask = df["completion_date"].notna() & (df["completion_date"] < df["receipt_date"])
    df = df[~mask]
    metrics["date_inversion_removed"] = before - len(df)
    log.info("  Date-inversion records removed: %d", metrics["date_inversion_removed"])

    return df, metrics


# ─────────────────────────────────────────────────────────────────────────────
# 6.  FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Engineering features …")

    # ── 6a. Job type normalisation ────────────────────────────────────────────
    df["job_type"] = (
        df["job_type"].astype(str).str.strip().str.lower()
        .map(JOB_TYPE_MAP)
        .fillna(df["job_type"])          # keep already-canonical values (e.g. from synthetic rows)
    )
    df["job_type"] = df["job_type"].replace({"nan": "Repair"}).fillna("Repair")

    # ── 6b. Component category normalisation ──────────────────────────────────
    df["component_category"] = (
        df["component_category"].astype(str).str.strip().str.title()
        .replace({"Hydraulics": "Hydraulic", "Drivetrain": "Transmission",
                  "Filters": "Fuel System", "Seals": "Fuel System",
                  "Structural": "Undercarriage"})
    )

    # ── 6c. Required skill category (re-derive from cleaned component cat) ────
    df["required_skill_category"] = (
        df["component_category"].astype(str).str.strip().str.lower()
        .map(SKILL_MAP)
        .fillna("General Maintenance Technician")
    )

    # ── 6d. Job priority normalisation ───────────────────────────────────────
    prio_map = {
        "low": "Low", "medium": "Medium", "high": "High", "critical": "Critical"
    }
    df["job_priority"] = (
        df["job_priority"].astype(str).str.strip().str.lower()
        .map(prio_map).fillna("Medium")
    )

    # ── 6e. Overhaul flag & category ─────────────────────────────────────────
    df["overhaul_flag"] = df["job_type"].astype(str).str.lower().eq("overhaul")
    df["overhaul_category"] = df["overhaul_category"].astype(str).str.strip().str.lower()
    df["overhaul_category"] = df["overhaul_category"].map(OVH_CAT_MAP)
    # For non-overhaul jobs, category must be None
    df.loc[~df["overhaul_flag"], "overhaul_category"] = "None"
    df["overhaul_category"] = df["overhaul_category"].fillna("Engine Overhaul")

    # ── 6f. Failure code & severity ──────────────────────────────────────────
    df["failure_code"] = df["failure_code"].astype(str).str.strip().str.upper()
    df.loc[df["failure_code"].isin(["NAN", "NONE", ""]), "failure_code"] = "UNKNOWN"

    # Re-derive severity from code (overrides source if source is null)
    df["failure_severity"] = df.apply(
        lambda r: (
            _fc_to_severity(r["failure_code"])
            if pd.isna(r["failure_severity"]) or str(r["failure_severity"]).strip().lower() in ("nan","")
            else str(r["failure_severity"]).strip().title()
        ),
        axis=1
    )

    # ── 6g. SMU hours & usage intensity ──────────────────────────────────────
    df["smu_hours_at_receipt"] = pd.to_numeric(df["smu_hours_at_receipt"], errors="coerce")
    df["smu_hours_at_receipt"] = df["smu_hours_at_receipt"].fillna(
        df["smu_hours_at_receipt"].median()
    )
    df["usage_intensity"] = pd.cut(
        df["smu_hours_at_receipt"],
        bins=[-1, 3000, 7000, float("inf")],
        labels=["Low", "Medium", "High"]
    ).astype(str)

    # ── 6h. Internal: job duration ────────────────────────────────────────────
    df["_job_duration_days"] = (
        (df["completion_date"] - df["receipt_date"])
        .dt.total_seconds() / 86400
    ).clip(lower=0)
    df["_job_duration_hours"] = df["_job_duration_days"] * 24

    # ── 6i. Actual labor hours — fill missing from duration ───────────────────
    missing_labor = df["actual_labor_hours"].isna() | (df["actual_labor_hours"] <= 0)
    df.loc[missing_labor, "actual_labor_hours"] = (
        df.loc[missing_labor, "_job_duration_hours"].clip(lower=0.5)
    )
    # Final fallback to median
    labor_median = df["actual_labor_hours"].median()
    df["actual_labor_hours"] = (
        df["actual_labor_hours"]
        .fillna(labor_median)
        .clip(lower=0.5)          # remove zero / negative values
        .round(2)
    )

    # ── 6j. Technician count clamp 1–8 ───────────────────────────────────────
    df["technician_count"] = (
        pd.to_numeric(df["technician_count"], errors="coerce")
        .fillna(1).clip(1, 8).astype(int)
    )

    # ── 6k. Overtime hours ────────────────────────────────────────────────────
    df["overtime_hours"] = (
        pd.to_numeric(df["overtime_hours"], errors="coerce")
        .fillna(0.0)
    )
    # Also re-compute as max(labor - 8h, 0) for missing values
    ot_missing = df["overtime_hours"].isna() | (df["overtime_hours"] < 0)
    df.loc[ot_missing, "overtime_hours"] = (df.loc[ot_missing, "actual_labor_hours"] - 8).clip(lower=0)
    df["overtime_hours"] = df["overtime_hours"].clip(lower=0).round(2)

    # ── 6l. Bay turnaround (internal) ─────────────────────────────────────────
    df["_bay_turnaround_hours"] = (
        (df["bay_out_timestamp"] - df["bay_in_timestamp"])
        .dt.total_seconds() / 3600
    ).clip(lower=0)

    # ── 6m. Calendar features ─────────────────────────────────────────────────
    df["month"]   = df["receipt_date"].dt.month
    df["quarter"] = "Q" + df["receipt_date"].dt.quarter.astype(str)

    # Public holiday
    receipt_dates = df["receipt_date"].dt.date
    df["is_public_holiday"] = receipt_dates.apply(
        lambda d: 1 if d in INDIA_HOLIDAYS else 0
    )

    # Industry season flag
    df["industry_season_flag"] = df["month"].map(SEASON_MAP).fillna("Normal")

    # ── 6n. Machine age bucket (internal) ─────────────────────────────────────
    # Will be filled after machine master join

    # ── 6o. Technician Id — fill UNKNOWN ─────────────────────────────────────
    df["technician_id"] = df["technician_id"].astype(str).str.strip()
    df.loc[df["technician_id"].isin(["nan","","None","NAN"]), "technician_id"] = "UNKNOWN_TECH"

    # ── 6p. Remaining categoricals fill UNKNOWN ───────────────────────────────
    cat_cols = ["bay_id","failure_code","failure_severity","job_type",
                "component_category","job_priority","overhaul_category",
                "required_skill_category","usage_intensity","industry_season_flag"]
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype(str).str.strip()
            df.loc[df[c].isin(["nan","","None","NAN"]), c] = "UNKNOWN"

    log.info("  Feature engineering complete")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 7.  JOIN MACHINE MASTER + MACHINE TYPES
# ─────────────────────────────────────────────────────────────────────────────

def enrich_with_machines(
    df: pd.DataFrame,
    mm: pd.DataFrame,
    mt: pd.DataFrame,
) -> pd.DataFrame:
    if mm.empty:
        log.warning("Machine master empty — skipping machine enrichment")
        return df

    log.info("Joining machine master (%d rows) …", len(mm))

    # Join on serial_no (already uppercase in both)
    mm_cols = ["serial_no","engine_hours","machine_age_years","machine_type_id","home_branch_id"]
    mm_sel  = mm[[c for c in mm_cols if c in mm.columns]].copy()

    if not mt.empty and "machine_type_id" in mm_sel.columns:
        # Normalise machine_type_id for join
        mm_sel["machine_type_id"] = (
            mm_sel["machine_type_id"].astype(str).str.strip().str.upper()
            .str.replace(r"\s+", " ", regex=True)
        )
        mt_sel = mt[["machine_type_id","machine_category_name","maintenance_days"]].copy()
        mt_sel["machine_type_id"] = (
            mt_sel["machine_type_id"].astype(str).str.strip().str.upper()
            .str.replace(r"\s+", " ", regex=True)
        )
        mm_sel = mm_sel.merge(mt_sel, on="machine_type_id", how="left")

    df = df.merge(mm_sel, on="serial_no", how="left")

    # Fill SMU from machine master if missing in job history
    if "engine_hours" in df.columns:
        missing_smu = df["smu_hours_at_receipt"].isna()
        df.loc[missing_smu, "smu_hours_at_receipt"] = df.loc[missing_smu, "engine_hours"]
        df["smu_hours_at_receipt"] = df["smu_hours_at_receipt"].fillna(
            df["smu_hours_at_receipt"].median()
        ).round(2)

    # Re-derive usage intensity after SMU fill
    df["usage_intensity"] = pd.cut(
        df["smu_hours_at_receipt"],
        bins=[-1, 3000, 7000, float("inf")],
        labels=["Low", "Medium", "High"]
    ).astype(str).replace("nan", "UNKNOWN")

    # Machine age bucket (internal helper — not in final output)
    if "machine_age_years" in df.columns:
        df["_machine_age_bucket"] = pd.cut(
            df["machine_age_years"],
            bins=[-1, 2, 5, 10, float("inf")],
            labels=["New (0-2y)", "Young (3-5y)", "Mid (6-10y)", "Old (10y+)"]
        ).astype(str)

    log.info("  Machine enrichment done — SMU coverage: %d%%",
             int(df["smu_hours_at_receipt"].notna().mean() * 100))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 8.  JOIN BRANCH MASTER
# ─────────────────────────────────────────────────────────────────────────────

def enrich_with_branches(df: pd.DataFrame, bm: pd.DataFrame) -> pd.DataFrame:
    if bm.empty:
        log.warning("Branch master empty — skipping branch enrichment")
        return df

    log.info("Joining branch master (%d rows) …", len(bm))

    bm_sel = bm.copy()
    # Only keep columns that don't already exist in df (avoid _x/_y suffix)
    exclude = set(df.columns) - {"branch_id"}
    bm_sel  = bm_sel[[c for c in bm_sel.columns if c not in exclude or c == "branch_id"]]

    df = df.merge(bm_sel, on="branch_id", how="left")
    log.info("  Branch enrichment done")
    return df


def enrich_with_bay_features(df: pd.DataFrame, bf: pd.DataFrame) -> pd.DataFrame:
    """NEW — optional merge of pre-engineered bay features on job_id."""
    if bf.empty:
        return df
    log.info("Joining bay feature engineered dataset (%d rows) …", len(bf))
    exclude = set(df.columns) - {"job_id"}
    bf_sel = bf[[c for c in bf.columns if c not in exclude or c == "job_id"]]
    df = df.merge(bf_sel, on="job_id", how="left")
    log.info("  Bay feature enrichment done")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 9.  FINAL COLUMN SELECTION & TYPE ENFORCEMENT
# ─────────────────────────────────────────────────────────────────────────────

FINAL_COLUMNS = [
    "Job Id",
    "Job Source",              # NEW — Historical Job / Service Request (Unconverted)
    "Service Request Id",      # NEW — traceability back to service_jobs_bronze
    "Work Order Id",           # NEW — traceability back to work_order
    "Branch Id",
    "Technician Id",
    "Machine Serial No",
    "Job Type",
    "Component Category",
    "Job Status",
    "Job Priority",
    "Overhaul Category",
    "Overhaul Flag",
    "Required Skill Category",
    "Receipt Date",
    "Completion Date",
    "Bay Id",
    "Bay In Timestamp",
    "Bay Out Timestamp",
    "Smu Hours At Receipt",
    "Usage Intensity",
    "Failure Code",
    "Failure Severity",
    "Actual Labor Hours",
    "Technician Count",
    "Overtime Hours",
    "Month",
    "Quarter",
    "Is Public Holiday",
    "Industry Season Flag",
]

# Internal snake_case → Final Title Case mapping
INTERNAL_TO_FINAL = {
    "job_id":                  "Job Id",
    "job_source":              "Job Source",
    "service_request_id":      "Service Request Id",
    "work_order_id":           "Work Order Id",
    "branch_id":               "Branch Id",
    "technician_id":           "Technician Id",
    "serial_no":               "Machine Serial No",
    "job_type":                "Job Type",
    "component_category":      "Component Category",
    "job_status":              "Job Status",
    "job_priority":            "Job Priority",
    "overhaul_category":       "Overhaul Category",
    "overhaul_flag":           "Overhaul Flag",
    "required_skill_category": "Required Skill Category",
    "receipt_date":            "Receipt Date",
    "completion_date":         "Completion Date",
    "bay_id":                  "Bay Id",
    "bay_in_timestamp":        "Bay In Timestamp",
    "bay_out_timestamp":       "Bay Out Timestamp",
    "smu_hours_at_receipt":    "Smu Hours At Receipt",
    "usage_intensity":         "Usage Intensity",
    "failure_code":            "Failure Code",
    "failure_severity":        "Failure Severity",
    "actual_labor_hours":      "Actual Labor Hours",
    "technician_count":        "Technician Count",
    "overtime_hours":          "Overtime Hours",
    "month":                   "Month",
    "quarter":                 "Quarter",
    "is_public_holiday":       "Is Public Holiday",
    "industry_season_flag":    "Industry Season Flag",
}


def build_final_output(df: pd.DataFrame) -> pd.DataFrame:
    log.info("Building final output schema …")

    # Rename internal → final
    df = df.rename(columns=INTERNAL_TO_FINAL)

    # Ensure all final columns exist (fill missing with UNKNOWN / 0)
    for col in FINAL_COLUMNS:
        if col not in df.columns:
            if col in ("Actual Labor Hours", "Technician Count", "Overtime Hours",
                       "Smu Hours At Receipt", "Month", "Is Public Holiday"):
                df[col] = 0
            else:
                df[col] = "UNKNOWN"

    df = df[FINAL_COLUMNS].copy()

    # ── Type enforcement ──────────────────────────────────────────────────────
    df["Receipt Date"]        = pd.to_datetime(df["Receipt Date"],     errors="coerce").dt.strftime("%Y-%m-%d")
    df["Completion Date"]     = pd.to_datetime(df["Completion Date"],  errors="coerce").dt.strftime("%Y-%m-%d")
    df["Bay In Timestamp"]    = pd.to_datetime(df["Bay In Timestamp"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    df["Bay Out Timestamp"]   = pd.to_datetime(df["Bay Out Timestamp"],errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
    df["Smu Hours At Receipt"]= pd.to_numeric(df["Smu Hours At Receipt"], errors="coerce").fillna(0).round(2)
    df["Actual Labor Hours"]  = pd.to_numeric(df["Actual Labor Hours"],   errors="coerce").fillna(0).round(2)
    df["Technician Count"]    = pd.to_numeric(df["Technician Count"],     errors="coerce").fillna(1).clip(1, 8).astype(int)
    df["Overtime Hours"]      = pd.to_numeric(df["Overtime Hours"],       errors="coerce").fillna(0).round(2)
    df["Month"]               = pd.to_numeric(df["Month"],               errors="coerce").fillna(1).astype(int)
    df["Is Public Holiday"]   = pd.to_numeric(df["Is Public Holiday"],   errors="coerce").fillna(0).astype(int)
    df["Overhaul Flag"]       = df["Overhaul Flag"].astype(str).str.strip().str.lower().isin(["true","1","y","yes"])

    log.info("  Final schema: %d rows × %d cols", len(df), len(df.columns))
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 10. QUALITY REPORT
# ─────────────────────────────────────────────────────────────────────────────

def print_quality_report(df: pd.DataFrame, metrics: dict):
    log.info("=" * 60)
    log.info("QUALITY REPORT")
    log.info("=" * 60)
    log.info("Total Input Records (job_history)  : %d", metrics.get("total_input_records", 0))
    log.info("Duplicates Removed                 : %d", metrics.get("duplicates_removed", 0))
    log.info("Invalid Status Removed             : %d", metrics.get("invalid_status_removed", 0))
    log.info("Date Inversion Removed              : %d", metrics.get("date_inversion_removed", 0))
    log.info("")
    log.info("Service Requests — Total Input      : %d", metrics.get("service_total_input", 0))
    log.info("Service Requests — Excluded (status) : %d", metrics.get("service_excluded_status", 0))
    log.info("Service Requests — Merged into History: %d", metrics.get("service_jobs_merged_into_history", 0))
    log.info("Service Requests — Promoted to Synthetic Jobs: %d", metrics.get("service_jobs_promoted_to_synthetic", 0))
    log.info("")
    log.info("Work Orders — Matched by Job Id      : %d", metrics.get("work_orders_matched_by_job_id", 0))
    log.info("Work Orders — Matched by Service Req Id only: %d", metrics.get("work_orders_matched_by_service_request_id", 0))
    log.info("")
    log.info("Total Output Records (unified universe): %d", len(df))
    log.info("")

    nulls = df.isnull().sum().sum()
    log.info("Null Values in Output     : %d", nulls)
    log.info("")

    log.info("Jobs Per Source:")
    for src, c in df["Job Source"].value_counts().items():
        log.info("  %-35s  %d", src, c)
    log.info("")

    log.info("Jobs Per Branch:")
    branch_counts = df["Branch Id"].value_counts()
    for b, c in branch_counts.items():
        log.info("  %-30s  %d", b, c)
    log.info("")

    log.info("Jobs Per Month:")
    month_counts = df["Month"].value_counts().sort_index()
    for m, c in month_counts.items():
        log.info("  Month %02d  %d", m, c)
    log.info("")

    log.info("Jobs Per Component Category:")
    cat_counts = df["Component Category"].value_counts()
    for cat, c in cat_counts.items():
        log.info("  %-30s  %d", cat, c)
    log.info("")

    log.info("Jobs Per Job Type:")
    jt_counts = df["Job Type"].value_counts()
    for jt, c in jt_counts.items():
        log.info("  %-30s  %d", jt, c)
    log.info("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 11. MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    log.info("=" * 60)
    log.info("GMMCO Job Volume Training Dataset Generator")
    log.info("=" * 60)

    try:
        # ── Load all sources ──────────────────────────────────────────────────
        jh  = load_job_history()
        svc = load_service_jobs()
        wo  = load_work_orders()
        mm  = load_machine_master()
        mt  = load_machine_types()
        bm  = load_branch_master()
        bf  = load_bay_features()

        # ── Clean & filter each source independently ─────────────────────────
        log.info("Applying data quality filters …")
        jh, jh_metrics   = clean_and_filter(jh)
        svc, svc_metrics = clean_and_filter_service_jobs(svc)

        # ── Build unified Job Universe (historical + service requests) ───────
        log.info("Building unified Job Universe …")
        unified, universe_metrics = build_job_universe(jh, svc)

        # ── Join work order execution detail ──────────────────────────────────
        unified, wo_metrics = enrich_with_work_orders(unified, wo)

        metrics = {**jh_metrics, **svc_metrics, **universe_metrics, **wo_metrics}

        # ── Feature engineering (runs on the unified universe) ───────────────
        unified = engineer_features(unified)

        # ── Enrich from machine, branch, and optional bay-feature sources ────
        unified = enrich_with_machines(unified, mm, mt)
        unified = enrich_with_branches(unified, bm)
        unified = enrich_with_bay_features(unified, bf)

        # ── Final output schema ───────────────────────────────────────────────
        final = build_final_output(unified)

        # ── Quality report ────────────────────────────────────────────────────
        print_quality_report(final, metrics)

        # ── Save ──────────────────────────────────────────────────────────────
        final.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
        size_kb = OUTPUT_PATH.stat().st_size / 1024
        log.info("✅  Saved → %s  (%d rows × %d cols | %.1f KB)",
                 OUTPUT_PATH, len(final), len(final.columns), size_kb)

    except FileNotFoundError as e:
        log.error("FILE NOT FOUND: %s", e)
        sys.exit(1)
    except Exception as e:
        log.error("UNEXPECTED ERROR: %s", e, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()