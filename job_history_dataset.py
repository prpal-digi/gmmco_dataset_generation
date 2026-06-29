"""
==============================================================================
Job History Synthetic Dataset Generator
==============================================================================
Module      : generate_job_history.py
Purpose     : Generates a synthetic, production-grade Job History (work
              order) dataset for a heavy equipment overhaul & workshop
              operations company. This is the FACT/EVENT table that the
              downstream Workload Forecasting Model is trained on -- every
              other master table (Branch, Customer, Machine, Technician)
              feeds into this one via referential integrity.

Author      : Senior ML Engineer (generated)
Reproducible: Yes -- fixed random seed (42) across random and NumPy.

------------------------------------------------------------------------------
ARCHITECTURE / CAUSAL DESIGN
------------------------------------------------------------------------------
A naive generator would assign every column independently at random and
then "patch" business rules on top. That produces a dataset where the
correlations a forecasting model needs to learn (age -> breakdown risk,
SMU -> overhaul risk, severity -> labor hours, segment -> job size) are
either absent or only weakly present. Instead, this script builds each
job record through an explicit CAUSAL CHAIN, so business rules are baked
into the generative process itself rather than bolted on afterward:

    1. Sample a MACHINE (weighted so higher-usage/older machines are
       sampled more often -- they generate more service events over a
       multi-year window). Inherit customer_id, machine_family, and
       manufacture_year from the Machine Master.
    2. Sample a RECEIPT DATE within [2022-01-01, 2025-12-31], weighted by
       a seasonal utilization curve (industry high-season months get more
       jobs -- "seasonal spikes during high equipment utilization").
    3. Compute the machine's AGE-AT-RECEIPT and SMU-AT-RECEIPT as of that
       specific receipt_date (NOT the static current_smu_hours from
       machine_master, which reflects "today"). This is essential -- a
       job logged in 2022 must not show 2026-level SMU.
    4. Derive JOB_TYPE probabilities conditioned on (age_at_receipt,
       smu_at_receipt, warranty_status):
           - Older machines  -> higher P(Breakdown)
           - High-SMU machines -> higher P(Overhaul)
           - Active warranty -> higher P(Warranty) jobs
    5. Derive COMPONENT_CATEGORY, FAILURE_CODE, FAILURE_SEVERITY jointly,
       and REQUIRED_SKILL_CATEGORY to match component_category (an Engine
       job needs an Engine technician, etc.)
    6. Derive JOB DURATION (1-30 days) conditioned on job_type + severity
       + customer_segment:
           - Overhaul jobs       -> longest duration band
           - Critical severity   -> longer duration / more labor
           - Mining customers    -> larger jobs (more labor hours,
             more technicians, longer duration) than other segments
    7. Derive ACTUAL_LABOR_HOURS, TECHNICIAN_COUNT, OVERTIME_HOURS from
       duration + severity + job_type + customer_segment, with realistic
       noise layered on top of the structural relationship (not pure
       noise).
    8. Derive all calendar/time-context columns (month, quarter,
       is_public_holiday, industry_season_flag) deterministically FROM
       receipt_date, so they are always internally consistent.
    9. Derive BRANCH_ID by routing the job to a branch located in (or
       nearest to) the customer's home state, falling back to a random
       valid branch -- preserving referential integrity while keeping
       branch assignment geographically realistic.

Referential integrity is enforced against:
    - branch_master.csv   (branch_id)
    - customer_master.csv (customer_id, customer_segment, state)
    - machine_master.csv  (machine_serial_no, machine_family,
                            manufacture_year, customer_id, usage_intensity,
                            current_smu_hours, warranty_status)
If any of these files are not found in the working directory, this script
falls back to internally-consistent synthetic master pools so it remains
independently runnable -- but a WARNING is logged, since production runs
should always use the real upstream master files.

All randomness is seeded for full reproducibility. Schema is explicitly
typed and validated (including referential-integrity and business-rule
checks) before export.
==============================================================================
"""

import os
import random
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------
# Logging setup
# ------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("job_history_generator")

# ------------------------------------------------------------------------
# Global configuration / constants
# ------------------------------------------------------------------------
RANDOM_SEED = 42
OUTPUT_PATH = "job_history.csv"

BRANCH_MASTER_PATH = "branch_master.csv"
CUSTOMER_MASTER_PATH = "customer_master.csv"
MACHINE_MASTER_PATH = "machine_master.csv"

NUM_JOBS = 100_000
DATE_RANGE_START = datetime(2022, 1, 1)
DATE_RANGE_END = datetime(2025, 12, 31)

JOB_TYPES = ["Breakdown", "Preventive Maintenance", "Corrective Maintenance", "Overhaul", "Warranty"]
COMPONENT_CATEGORIES = ["Engine", "Hydraulic", "Transmission", "Electrical"]
JOB_STATUSES = ["Completed", "In Progress", "Cancelled", "On Hold"]
JOB_PRIORITIES = ["Low", "Medium", "High", "Critical"]
FAILURE_SEVERITIES = ["Low", "Medium", "High", "Critical"]
SKILL_CATEGORIES = ["Engine", "Hydraulic", "Transmission", "Electrical", "Diagnostics"]

JOB_DURATION_MIN_DAYS, JOB_DURATION_MAX_DAYS = 1, 30
LABOR_HOURS_PER_DAY_BAND = (4.0, 10.0)   # realistic technician-hours/day worked on a job
TECHNICIAN_COUNT_MIN, TECHNICIAN_COUNT_MAX = 1, 6

# component_category -> matching required_skill_category (deterministic
# mapping; "Diagnostics" is reserved for Electrical-leaning diagnostic-
# heavy jobs and assigned probabilistically rather than via a fixed map).
COMPONENT_TO_SKILL_MAP = {
    "Engine": "Engine",
    "Hydraulic": "Hydraulic",
    "Transmission": "Transmission",
    "Electrical": "Electrical",
}

# component_category -> plausible failure_code prefixes (illustrative,
# OEM-style fault codes).
FAILURE_CODES_BY_COMPONENT = {
    "Engine": ["ENG-101", "ENG-204", "ENG-317", "ENG-450", "ENG-512"],
    "Hydraulic": ["HYD-110", "HYD-225", "HYD-330", "HYD-441", "HYD-509"],
    "Transmission": ["TRN-120", "TRN-238", "TRN-345", "TRN-462"],
    "Electrical": ["ELC-105", "ELC-219", "ELC-326", "ELC-410", "ELC-501"],
}

# Fixed-date major Indian national holidays observed company-wide
# (deliberately limited to fixed-date holidays for deterministic,
# dependency-free computation -- avoids requiring the `holidays` package
# or lunar-calendar calculations for reproducibility across environments).
FIXED_DATE_HOLIDAYS_MMDD = {
    (1, 26): "Republic Day",
    (8, 15): "Independence Day",
    (10, 2): "Gandhi Jayanti",
    (5, 1): "Labour Day",
    (12, 25): "Christmas",
}

# Seasonal utilization weighting by calendar month (1=Jan ... 12=Dec).
# Heavy-equipment utilization (and therefore service job volume) peaks
# in the pre-monsoon construction/mining push (Mar-May) and the post-
# monsoon infra/agriculture push (Oct-Dec); dips during peak monsoon
# (Jun-Sep) when many sites slow down. This directly implements
# "seasonal spikes occur during high equipment utilization periods."
MONTH_SEASONAL_WEIGHTS = {
    1: 1.00, 2: 1.05, 3: 1.20, 4: 1.25, 5: 1.20,
    6: 0.80, 7: 0.70, 8: 0.75, 9: 0.85,
    10: 1.15, 11: 1.20, 12: 1.10,
}

NUM_FALLBACK_BRANCHES = {"B1": 15, "B2": 10, "B3": 10}
NUM_FALLBACK_CUSTOMERS = 1000
NUM_FALLBACK_MACHINES = 5000


# ==========================================================================
# SECTION 1 -- Seeding
# ==========================================================================
def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Seeds random and NumPy for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    logger.info("Global random seed set to %s (random, numpy)", seed)


# ==========================================================================
# SECTION 2 -- Loading upstream master data (referential integrity)
# ==========================================================================
def load_branch_master() -> pd.DataFrame:
    """
    Loads branch_master.csv (branch_id, city, state at minimum). Falls
    back to a synthetic branch pool matching the standard B1/B2/B3
    numbering convention (with plausible state mapping) if not found.
    """
    if os.path.exists(BRANCH_MASTER_PATH):
        df = pd.read_csv(BRANCH_MASTER_PATH)
        required_cols = {"branch_id", "state"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{BRANCH_MASTER_PATH} is missing required column(s): {missing}")
        logger.info("Loaded %d branches from %s.", len(df), BRANCH_MASTER_PATH)
        return df[["branch_id", "city", "state"]] if "city" in df.columns else df[["branch_id", "state"]]

    logger.warning(
        "%s not found. Falling back to synthetic branch pool. Run "
        "generate_branch_master.py first for referential integrity.",
        BRANCH_MASTER_PATH,
    )
    state_map = {"B1": "Maharashtra", "B2": "Tamil Nadu", "B3": "Karnataka"}
    rows = []
    for prefix, count in NUM_FALLBACK_BRANCHES.items():
        for seq in range(1, count + 1):
            rows.append({"branch_id": f"{prefix}{seq:03d}", "state": state_map[prefix]})
    return pd.DataFrame(rows)


def load_customer_master() -> pd.DataFrame:
    """
    Loads customer_master.csv (customer_id, customer_segment, state at
    minimum). Falls back to a synthetic customer pool if not found.
    """
    if os.path.exists(CUSTOMER_MASTER_PATH):
        df = pd.read_csv(CUSTOMER_MASTER_PATH)
        required_cols = {"customer_id", "customer_segment", "state"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{CUSTOMER_MASTER_PATH} is missing required column(s): {missing}")
        logger.info("Loaded %d customers from %s.", len(df), CUSTOMER_MASTER_PATH)
        return df[["customer_id", "customer_segment", "state"]]

    logger.warning(
        "%s not found. Falling back to synthetic customer pool. Run "
        "generate_customer_master.py first for referential integrity.",
        CUSTOMER_MASTER_PATH,
    )
    segments = ["Mining", "Construction", "Infrastructure", "Agriculture", "Government"]
    states = ["Maharashtra", "Tamil Nadu", "Karnataka", "Gujarat", "Odisha"]
    rows = [
        {
            "customer_id": f"C{i + 1:05d}",
            "customer_segment": random.choice(segments),
            "state": random.choice(states),
        }
        for i in range(NUM_FALLBACK_CUSTOMERS)
    ]
    return pd.DataFrame(rows)


def load_machine_master() -> pd.DataFrame:
    """
    Loads machine_master.csv (machine_serial_no, machine_family,
    manufacture_year, customer_id, usage_intensity, current_smu_hours,
    warranty_status at minimum). Falls back to a synthetic machine pool
    if not found.
    """
    if os.path.exists(MACHINE_MASTER_PATH):
        df = pd.read_csv(MACHINE_MASTER_PATH)
        required_cols = {
            "machine_serial_no", "machine_family", "manufacture_year",
            "customer_id", "usage_intensity", "current_smu_hours", "warranty_status",
        }
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"{MACHINE_MASTER_PATH} is missing required column(s): {missing}")
        logger.info("Loaded %d machines from %s.", len(df), MACHINE_MASTER_PATH)
        return df[list(required_cols)]

    logger.warning(
        "%s not found. Falling back to synthetic machine pool. Run "
        "generate_machine_master.py first for referential integrity.",
        MACHINE_MASTER_PATH,
    )
    families = ["Excavator", "Dozer", "Wheel Loader", "Motor Grader", "Dump Truck"]
    customer_ids = [f"C{i + 1:05d}" for i in range(NUM_FALLBACK_CUSTOMERS)]
    rows = []
    for i in range(NUM_FALLBACK_MACHINES):
        age = int(np.clip(round(np.random.triangular(0, 5, 15)), 0, 15))
        usage = round(float(np.clip(np.random.normal(10, 4), 2, 20)), 2)
        smu = int(np.clip(age * 365 * usage * 0.6, 100, 50000))
        rows.append({
            "machine_serial_no": f"FALLBACK{i + 1:07d}",
            "machine_family": random.choice(families),
            "manufacture_year": datetime.today().year - age,
            "customer_id": random.choice(customer_ids),
            "usage_intensity": usage,
            "current_smu_hours": smu,
            "warranty_status": "Active" if age <= 1 else "Expired",
        })
    return pd.DataFrame(rows)


def link_branches_to_customer_states(customer_df: pd.DataFrame, branch_df: pd.DataFrame) -> dict:
    """
    Builds a {state: [branch_id, ...]} lookup so jobs can be routed to a
    branch located in the customer's own state where possible (a realistic
    dispatch pattern), falling back to the full branch list for states
    with no local branch coverage.
    """
    state_to_branches = branch_df.groupby("state")["branch_id"].apply(list).to_dict()
    all_branch_ids = branch_df["branch_id"].tolist()
    return {"by_state": state_to_branches, "all": all_branch_ids}


# ==========================================================================
# SECTION 3 -- Machine sampling (weighted toward higher-usage/older units)
# ==========================================================================
def build_machine_sampling_weights(machine_df: pd.DataFrame) -> np.ndarray:
    """
    Computes per-machine sampling weights so that machines with higher
    usage_intensity and higher current_smu_hours are sampled more often
    when generating jobs -- realistically, a heavily-used machine
    generates more service events over a multi-year window than a
    lightly-used one. Weight = normalized blend of usage_intensity and
    current_smu_hours (log-scaled to avoid extreme machines dominating).
    """
    usage_component = machine_df["usage_intensity"].to_numpy()
    smu_component = np.log1p(machine_df["current_smu_hours"].to_numpy())

    usage_norm = (usage_component - usage_component.min()) / (usage_component.max() - usage_component.min() + 1e-9)
    smu_norm = (smu_component - smu_component.min()) / (smu_component.max() - smu_component.min() + 1e-9)

    weight = 0.5 + 0.6 * usage_norm + 0.6 * smu_norm  # floor of 0.5 so every machine has a chance
    return weight / weight.sum()


# ==========================================================================
# SECTION 4 -- Date / seasonality
# ==========================================================================
def build_date_sampling_pool() -> tuple:
    """
    Builds the full list of candidate dates in [2022-01-01, 2025-12-31]
    and a matching seasonal-weight array (derived from MONTH_SEASONAL_WEIGHTS),
    so receipt_date can be sampled with realistic seasonal spikes.
    """
    all_dates = pd.date_range(DATE_RANGE_START, DATE_RANGE_END, freq="D")
    weights = np.array([MONTH_SEASONAL_WEIGHTS[d.month] for d in all_dates], dtype=float)
    weights = weights / weights.sum()
    return all_dates, weights


def is_public_holiday(date: pd.Timestamp) -> bool:
    """Checks if a date falls on one of the fixed-date national holidays."""
    return (date.month, date.day) in FIXED_DATE_HOLIDAYS_MMDD


def industry_season_flag(month: int) -> str:
    """
    Classifies a calendar month into a coarse industry-season label based
    on the same seasonal utilization curve used for date sampling:
        High season   : weight >= 1.15  (peak utilization -> peak workload)
        Low season    : weight <= 0.85  (monsoon slowdown)
        Normal season : everything in between
    """
    w = MONTH_SEASONAL_WEIGHTS[month]
    if w >= 1.15:
        return "High"
    if w <= 0.85:
        return "Low"
    return "Normal"


# ==========================================================================
# SECTION 5 -- Per-job causal generation
# ==========================================================================
def compute_age_and_smu_at_receipt(manufacture_year: int, usage_intensity: float,
                                    current_smu_hours: int, receipt_date: pd.Timestamp) -> tuple:
    """
    Back-calculates the machine's age and SMU hours AS OF receipt_date,
    rather than using machine_master's static "current" snapshot (which
    reflects today). This keeps every job's machine context temporally
    consistent with when the job actually happened.

    age_at_receipt = receipt_year - manufacture_year (floored at 0)
    smu_at_receipt = current_smu_hours scaled back by the number of days
                     between receipt_date and today, at the machine's
                     known usage_intensity (with a utilization discount
                     consistent with how current_smu_hours was built).
    """
    age_at_receipt = max(receipt_date.year - manufacture_year, 0)

    days_before_today = (datetime.today() - receipt_date.to_pydatetime()).days
    days_before_today = max(days_before_today, 0)

    # Roll back SMU using the machine's own usage_intensity at a typical
    # utilization factor consistent with machine_master's generation logic.
    smu_rollback = days_before_today * usage_intensity * 0.6
    smu_at_receipt = max(current_smu_hours - smu_rollback, 0)
    smu_at_receipt = int(round(smu_at_receipt))

    return age_at_receipt, smu_at_receipt


def determine_job_type_probabilities(age_at_receipt: int, smu_at_receipt: int,
                                      warranty_status: str) -> dict:
    """
    Derives job_type probabilities conditioned on machine context:
        - Older machines (age_at_receipt)      -> higher P(Breakdown)
        - Higher SMU (smu_at_receipt)            -> higher P(Overhaul)
        - Active warranty                        -> higher P(Warranty)
    Base distribution is adjusted multiplicatively by normalized age and
    SMU signals, then renormalized to sum to 1.
    """
    base = {
        "Breakdown": 0.28,
        "Preventive Maintenance": 0.30,
        "Corrective Maintenance": 0.22,
        "Overhaul": 0.10,
        "Warranty": 0.10,
    }

    age_signal = min(age_at_receipt / 15.0, 1.0)       # 0..1
    smu_signal = min(smu_at_receipt / 40000.0, 1.0)     # 0..1

    base["Breakdown"] *= (1.0 + 1.4 * age_signal)
    base["Overhaul"] *= (1.0 + 2.2 * smu_signal)
    base["Preventive Maintenance"] *= (1.0 - 0.4 * age_signal)  # newer machines lean PM
    if warranty_status == "Active":
        base["Warranty"] *= 2.5
        base["Breakdown"] *= 0.7
        base["Overhaul"] *= 0.3  # overhauls are rare under active warranty

    total = sum(base.values())
    return {k: v / total for k, v in base.items()}


def assign_component_and_failure(job_type: str) -> tuple:
    """
    Assigns component_category, failure_code, and failure_severity jointly.
    Overhaul/Breakdown jobs skew toward Engine/Hydraulic (the most
    capital-intensive, highest-failure-impact components); PM jobs are
    spread evenly across components. failure_severity is then sampled
    conditioned on job_type (Breakdown/Overhaul skew toward higher severity).
    """
    if job_type in ("Overhaul", "Breakdown"):
        component_weights = {"Engine": 0.38, "Hydraulic": 0.30, "Transmission": 0.20, "Electrical": 0.12}
    elif job_type == "Warranty":
        component_weights = {"Engine": 0.25, "Hydraulic": 0.25, "Transmission": 0.20, "Electrical": 0.30}
    else:  # Preventive / Corrective Maintenance
        component_weights = {"Engine": 0.25, "Hydraulic": 0.25, "Transmission": 0.25, "Electrical": 0.25}

    component_category = np.random.choice(
        list(component_weights.keys()), p=list(component_weights.values())
    )
    failure_code = random.choice(FAILURE_CODES_BY_COMPONENT[component_category])

    if job_type in ("Overhaul", "Breakdown"):
        severity_weights = {"Low": 0.10, "Medium": 0.25, "High": 0.35, "Critical": 0.30}
    elif job_type == "Corrective Maintenance":
        severity_weights = {"Low": 0.20, "Medium": 0.40, "High": 0.30, "Critical": 0.10}
    elif job_type == "Warranty":
        severity_weights = {"Low": 0.30, "Medium": 0.35, "High": 0.25, "Critical": 0.10}
    else:  # Preventive Maintenance -> mostly low/medium severity by design
        severity_weights = {"Low": 0.55, "Medium": 0.35, "High": 0.08, "Critical": 0.02}

    failure_severity = np.random.choice(
        list(severity_weights.keys()), p=list(severity_weights.values())
    )
    return component_category, failure_code, failure_severity


def assign_required_skill_category(component_category: str) -> str:
    """
    Maps component_category to required_skill_category. 90% of the time
    this is a direct match (Engine job -> Engine technician); 10% of the
    time it's routed to Diagnostics (representing complex/ambiguous
    fault-finding jobs that get triaged to a diagnostics specialist
    regardless of the eventual component).
    """
    if np.random.random() < 0.10:
        return "Diagnostics"
    return COMPONENT_TO_SKILL_MAP[component_category]


def determine_job_duration_days(job_type: str, failure_severity: str, customer_segment: str) -> int:
    """
    Derives job duration (1-30 days) conditioned on job_type, severity,
    and customer_segment:
        - Overhaul        -> longest duration band (business rule)
        - Critical severity -> adds duration on top of the job_type band
        - Mining customers -> larger jobs -> duration multiplier > 1
    Implemented as a base duration band per job_type, sampled, then
    scaled by severity and segment multipliers, then clipped to bounds.
    """
    duration_band_by_type = {
        "Preventive Maintenance": (1, 4),
        "Warranty": (1, 6),
        "Corrective Maintenance": (2, 10),
        "Breakdown": (1, 12),
        "Overhaul": (10, 30),   # longest durations, per business rule
    }
    low, high = duration_band_by_type[job_type]
    base_duration = np.random.uniform(low, high)

    severity_multiplier = {"Low": 0.85, "Medium": 1.0, "High": 1.25, "Critical": 1.5}[failure_severity]

    # Mining customers create larger (longer) jobs than other segments.
    segment_multiplier = {
        "Mining": 1.35,
        "Infrastructure": 1.10,
        "Government": 1.05,
        "Construction": 1.0,
        "Agriculture": 0.90,
    }.get(customer_segment, 1.0)

    duration = base_duration * severity_multiplier * segment_multiplier
    return int(np.clip(round(duration), JOB_DURATION_MIN_DAYS, JOB_DURATION_MAX_DAYS))


def determine_labor_and_crew(duration_days: int, job_type: str, failure_severity: str,
                              customer_segment: str) -> tuple:
    """
    Derives actual_labor_hours, technician_count, and overtime_hours from
    duration + severity + job_type + customer_segment:
        - Critical jobs consume more labor hours (business rule)
        - Overhaul jobs are the most labor-intensive job type
        - Mining customers create larger jobs (more labor + larger crews)
    actual_labor_hours = duration_days * technician_count * avg_hours_per_day,
    scaled by severity/job_type/segment multipliers, with random noise.
    """
    severity_hours_multiplier = {"Low": 0.85, "Medium": 1.0, "High": 1.3, "Critical": 1.6}[failure_severity]
    job_type_hours_multiplier = {
        "Preventive Maintenance": 0.8,
        "Warranty": 0.85,
        "Corrective Maintenance": 1.0,
        "Breakdown": 1.1,
        "Overhaul": 1.5,   # most labor-intensive job type
    }[job_type]
    segment_crew_multiplier = {
        "Mining": 1.4,
        "Infrastructure": 1.15,
        "Government": 1.05,
        "Construction": 1.0,
        "Agriculture": 0.9,
    }.get(customer_segment, 1.0)

    base_crew_size = 1 + (duration_days / 30.0) * 3  # scales 1..4 with duration
    technician_count = int(np.clip(
        round(base_crew_size * segment_crew_multiplier * np.random.uniform(0.8, 1.2)),
        TECHNICIAN_COUNT_MIN, TECHNICIAN_COUNT_MAX,
    ))

    hours_per_day = np.random.uniform(*LABOR_HOURS_PER_DAY_BAND)
    raw_labor_hours = (
        duration_days * technician_count * hours_per_day
        * severity_hours_multiplier * job_type_hours_multiplier
        * np.random.uniform(0.85, 1.15)
    )
    actual_labor_hours = round(max(raw_labor_hours, 0.5), 2)

    # Overtime grows with severity and job size; capped at a realistic
    # fraction of total labor hours.
    overtime_fraction = np.clip(
        np.random.normal(0.08 + 0.10 * (severity_hours_multiplier - 0.85), 0.03), 0.0, 0.35
    )
    overtime_hours = round(actual_labor_hours * overtime_fraction, 2)

    return actual_labor_hours, technician_count, overtime_hours


def determine_job_status(receipt_date: pd.Timestamp, completion_date: pd.Timestamp) -> str:
    """
    Assigns job_status. Jobs completing before "today" are mostly
    Completed (with a small Cancelled share representing real-world
    cancellations); jobs whose completion_date would fall after "today"
    are In Progress or On Hold.
    """
    today = pd.Timestamp(datetime.today().date())
    if completion_date <= today:
        return np.random.choice(["Completed", "Cancelled"], p=[0.94, 0.06])
    return np.random.choice(["In Progress", "On Hold"], p=[0.8, 0.2])


def determine_job_priority(failure_severity: str, job_type: str) -> str:
    """
    Derives job_priority primarily from failure_severity (high severity
    -> high priority), with Breakdown jobs getting an extra priority bump
    (unplanned downtime is operationally urgent regardless of severity).
    """
    severity_to_priority_weights = {
        "Low": {"Low": 0.55, "Medium": 0.35, "High": 0.08, "Critical": 0.02},
        "Medium": {"Low": 0.20, "Medium": 0.50, "High": 0.25, "Critical": 0.05},
        "High": {"Low": 0.05, "Medium": 0.25, "High": 0.50, "Critical": 0.20},
        "Critical": {"Low": 0.02, "Medium": 0.08, "High": 0.30, "Critical": 0.60},
    }
    weights = dict(severity_to_priority_weights[failure_severity])
    if job_type == "Breakdown":
        weights["High"] *= 1.3
        weights["Critical"] *= 1.3
    total = sum(weights.values())
    norm_weights = [w / total for w in weights.values()]
    return np.random.choice(list(weights.keys()), p=norm_weights)


def assign_branch_id(customer_state: str, branch_lookup: dict) -> str:
    """
    Routes the job to a branch located in the customer's own state where
    coverage exists; otherwise falls back to a random branch from the
    full network (referential integrity preserved either way).
    """
    candidates = branch_lookup["by_state"].get(customer_state)
    if candidates:
        return random.choice(candidates)
    return random.choice(branch_lookup["all"])


# ==========================================================================
# SECTION 6 -- Main build
# ==========================================================================
def build_job_history_dataframe() -> pd.DataFrame:
    """Orchestrates generation of the full 100,000-row Job History DataFrame."""
    set_global_seed(RANDOM_SEED)

    branch_df = load_branch_master()
    customer_df = load_customer_master()
    machine_df = load_machine_master()
    branch_lookup = link_branches_to_customer_states(customer_df, branch_df)

    # Pre-index customer attributes for O(1) lookup per job.
    customer_lookup = customer_df.set_index("customer_id")[["customer_segment", "state"]].to_dict("index")

    machine_weights = build_machine_sampling_weights(machine_df)
    machine_indices = np.random.choice(len(machine_df), size=NUM_JOBS, p=machine_weights, replace=True)

    date_pool, date_weights = build_date_sampling_pool()
    sampled_dates = np.random.choice(date_pool, size=NUM_JOBS, p=date_weights)

    machine_records = machine_df.iloc[machine_indices].reset_index(drop=True)

    records = []
    for i in range(NUM_JOBS):
        job_id = f"JOB{i + 1:07d}"

        machine_row = machine_records.iloc[i]
        machine_serial_no = machine_row["machine_serial_no"]
        manufacture_year = int(machine_row["manufacture_year"])
        usage_intensity = float(machine_row["usage_intensity"])
        current_smu_hours = int(machine_row["current_smu_hours"])
        warranty_status = machine_row["warranty_status"]
        customer_id = machine_row["customer_id"]

        customer_info = customer_lookup.get(customer_id, {"customer_segment": "Construction", "state": "Maharashtra"})
        customer_segment = customer_info["customer_segment"]
        customer_state = customer_info["state"]

        receipt_date = pd.Timestamp(sampled_dates[i])

        age_at_receipt, smu_at_receipt = compute_age_and_smu_at_receipt(
            manufacture_year, usage_intensity, current_smu_hours, receipt_date
        )

        job_type_probs = determine_job_type_probabilities(age_at_receipt, smu_at_receipt, warranty_status)
        job_type = np.random.choice(list(job_type_probs.keys()), p=list(job_type_probs.values()))

        overhaul_flag = bool(job_type == "Overhaul")

        component_category, failure_code, failure_severity = assign_component_and_failure(job_type)
        required_skill_category = assign_required_skill_category(component_category)

        duration_days = determine_job_duration_days(job_type, failure_severity, customer_segment)
        completion_date = receipt_date + timedelta(days=duration_days)

        actual_labor_hours, technician_count, overtime_hours = determine_labor_and_crew(
            duration_days, job_type, failure_severity, customer_segment
        )

        job_status = determine_job_status(receipt_date, completion_date)
        job_priority = determine_job_priority(failure_severity, job_type)

        branch_id = assign_branch_id(customer_state, branch_lookup)
        bay_id = f"{branch_id}-BAY{np.random.randint(1, 41):02d}"

        # Bay-in / bay-out timestamps anchored to receipt_date / completion_date,
        # with a randomized intra-day check-in hour and a duration-consistent
        # check-out timestamp.
        bay_in_hour = np.random.randint(6, 18)
        bay_in_timestamp = receipt_date + timedelta(hours=int(bay_in_hour), minutes=int(np.random.randint(0, 60)))
        bay_out_timestamp = bay_in_timestamp + timedelta(
            days=duration_days, hours=float(np.random.uniform(-2, 2))
        )

        month = receipt_date.month
        quarter = (month - 1) // 3 + 1
        public_holiday_flag = is_public_holiday(receipt_date)
        season_flag = industry_season_flag(month)

        records.append({
            "job_id": job_id,
            "branch_id": branch_id,
            "customer_id": customer_id,
            "machine_serial_no": machine_serial_no,
            "job_type": job_type,
            "component_category": component_category,
            "job_status": job_status,
            "job_priority": job_priority,
            "overhaul_flag": overhaul_flag,
            "required_skill_category": required_skill_category,
            "receipt_date": receipt_date.strftime("%Y-%m-%d"),
            "completion_date": completion_date.strftime("%Y-%m-%d"),
            "bay_id": bay_id,
            "bay_in_timestamp": bay_in_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "bay_out_timestamp": bay_out_timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "smu_hours_at_receipt": smu_at_receipt,
            "usage_intensity": usage_intensity,
            "failure_code": failure_code,
            "failure_severity": failure_severity,
            "actual_labor_hours": actual_labor_hours,
            "technician_count": technician_count,
            "overtime_hours": overtime_hours,
            "month": month,
            "quarter": quarter,
            "is_public_holiday": public_holiday_flag,
            "industry_season_flag": season_flag,
        })

        if (i + 1) % 20_000 == 0:
            logger.info("Generated %d / %d job records...", i + 1, NUM_JOBS)

    column_order = [
        "job_id", "branch_id", "customer_id", "machine_serial_no",
        "job_type", "component_category", "job_status", "job_priority",
        "overhaul_flag", "required_skill_category",
        "receipt_date", "completion_date",
        "bay_id", "bay_in_timestamp", "bay_out_timestamp",
        "smu_hours_at_receipt", "usage_intensity",
        "failure_code", "failure_severity",
        "actual_labor_hours", "technician_count", "overtime_hours",
        "month", "quarter", "is_public_holiday", "industry_season_flag",
    ]
    df = pd.DataFrame(records, columns=column_order)
    logger.info("Generated %d job records.", len(df))
    return df, branch_df, customer_df, machine_df


# ==========================================================================
# SECTION 7 -- Dtype enforcement
# ==========================================================================
def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Explicitly casts each column to its production schema dtype."""
    dtype_map = {
        "job_id": "string",
        "branch_id": "string",
        "customer_id": "string",
        "machine_serial_no": "string",
        "job_type": "string",
        "component_category": "string",
        "job_status": "string",
        "job_priority": "string",
        "overhaul_flag": "bool",
        "required_skill_category": "string",
        "receipt_date": "string",
        "completion_date": "string",
        "bay_id": "string",
        "bay_in_timestamp": "string",
        "bay_out_timestamp": "string",
        "smu_hours_at_receipt": "int64",
        "usage_intensity": "float64",
        "failure_code": "string",
        "failure_severity": "string",
        "actual_labor_hours": "float64",
        "technician_count": "int64",
        "overtime_hours": "float64",
        "month": "int64",
        "quarter": "int64",
        "is_public_holiday": "bool",
        "industry_season_flag": "string",
    }
    for col, dtype in dtype_map.items():
        df[col] = df[col].astype(dtype)
    return df


# ==========================================================================
# SECTION 8 -- Validation
# ==========================================================================
def validate_job_history(df: pd.DataFrame, branch_df: pd.DataFrame,
                          customer_df: pd.DataFrame, machine_df: pd.DataFrame) -> None:
    """
    Runs data-quality, referential-integrity, and business-rule assertions
    before export. Fails loudly (raises) rather than silently exporting
    bad data into the forecasting pipeline.
    """
    errors = []

    if len(df) != NUM_JOBS:
        errors.append(f"Expected exactly {NUM_JOBS} job records, found {len(df)}.")

    if df["job_id"].duplicated().any():
        errors.append("Duplicate job_id values detected.")

    # --- Referential integrity ---
    invalid_branches = set(df["branch_id"]) - set(branch_df["branch_id"])
    if invalid_branches:
        errors.append(f"{len(invalid_branches)} branch_id value(s) fail referential integrity.")

    invalid_customers = set(df["customer_id"]) - set(customer_df["customer_id"])
    if invalid_customers:
        errors.append(f"{len(invalid_customers)} customer_id value(s) fail referential integrity.")

    invalid_machines = set(df["machine_serial_no"]) - set(machine_df["machine_serial_no"])
    if invalid_machines:
        errors.append(f"{len(invalid_machines)} machine_serial_no value(s) fail referential integrity.")

    # --- Domain checks ---
    if not df["job_type"].isin(JOB_TYPES).all():
        errors.append(f"job_type contains values outside {JOB_TYPES}.")
    if not df["component_category"].isin(COMPONENT_CATEGORIES).all():
        errors.append(f"component_category contains values outside {COMPONENT_CATEGORIES}.")
    if not df["job_status"].isin(JOB_STATUSES).all():
        errors.append(f"job_status contains values outside {JOB_STATUSES}.")
    if not df["job_priority"].isin(JOB_PRIORITIES).all():
        errors.append(f"job_priority contains values outside {JOB_PRIORITIES}.")
    if not df["failure_severity"].isin(FAILURE_SEVERITIES).all():
        errors.append(f"failure_severity contains values outside {FAILURE_SEVERITIES}.")
    if not df["required_skill_category"].isin(SKILL_CATEGORIES).all():
        errors.append(f"required_skill_category contains values outside {SKILL_CATEGORIES}.")

    # --- Date range / consistency checks ---
    receipt_dates = pd.to_datetime(df["receipt_date"])
    completion_dates = pd.to_datetime(df["completion_date"])
    if (receipt_dates < DATE_RANGE_START).any() or (receipt_dates > DATE_RANGE_END).any():
        errors.append(f"receipt_date outside expected range [{DATE_RANGE_START.date()}, {DATE_RANGE_END.date()}].")
    if (completion_dates < receipt_dates).any():
        errors.append("completion_date occurs before receipt_date for one or more rows.")

    duration_days = (completion_dates - receipt_dates).dt.days
    if not duration_days.between(JOB_DURATION_MIN_DAYS, JOB_DURATION_MAX_DAYS).all():
        errors.append(f"job duration out of bounds [{JOB_DURATION_MIN_DAYS}, {JOB_DURATION_MAX_DAYS}] days.")

    # --- month / quarter consistency with receipt_date ---
    if not (df["month"] == receipt_dates.dt.month).all():
        errors.append("month column is inconsistent with receipt_date.")
    expected_quarter = ((receipt_dates.dt.month - 1) // 3 + 1)
    if not (df["quarter"] == expected_quarter).all():
        errors.append("quarter column is inconsistent with receipt_date.")

    # --- numeric bounds ---
    if (df["smu_hours_at_receipt"] < 0).any():
        errors.append("smu_hours_at_receipt contains negative values.")
    if not df["technician_count"].between(TECHNICIAN_COUNT_MIN, TECHNICIAN_COUNT_MAX).all():
        errors.append(f"technician_count out of bounds [{TECHNICIAN_COUNT_MIN}, {TECHNICIAN_COUNT_MAX}].")
    if (df["actual_labor_hours"] <= 0).any():
        errors.append("actual_labor_hours must be strictly positive.")
    if (df["overtime_hours"] < 0).any():
        errors.append("overtime_hours contains negative values.")
    if (df["overtime_hours"] > df["actual_labor_hours"]).any():
        errors.append("overtime_hours exceeds actual_labor_hours for one or more rows (logically invalid).")

    # --- overhaul_flag consistency with job_type ---
    if not (df["overhaul_flag"] == (df["job_type"] == "Overhaul")).all():
        errors.append("overhaul_flag is inconsistent with job_type == 'Overhaul'.")

    # --- Business rule: Overhaul jobs have the longest durations ---
    mean_duration_by_type = duration_days.groupby(df["job_type"]).mean()
    if mean_duration_by_type.idxmax() != "Overhaul":
        errors.append(
            f"Business rule violated: Overhaul should have the longest mean duration. "
            f"Got: {mean_duration_by_type.to_dict()}."
        )

    # --- Business rule: Critical jobs consume more labor hours ---
    mean_labor_by_severity = df.groupby("failure_severity")["actual_labor_hours"].mean()
    severity_order = ["Low", "Medium", "High", "Critical"]
    mean_labor_sequence = [mean_labor_by_severity.get(s, np.nan) for s in severity_order]
    if not (mean_labor_sequence[-1] == max(mean_labor_sequence)):
        errors.append(
            f"Business rule violated: Critical severity should have the highest mean "
            f"actual_labor_hours. Got: {dict(zip(severity_order, mean_labor_sequence))}."
        )

    # --- Business rule: Mining customers create larger jobs (labor hours) ---
    customer_segment_map = customer_df.set_index("customer_id")["customer_segment"]
    df_segment = df["customer_id"].map(customer_segment_map)
    mean_labor_by_segment = df.groupby(df_segment)["actual_labor_hours"].mean()
    if "Mining" in mean_labor_by_segment.index:
        if mean_labor_by_segment["Mining"] != mean_labor_by_segment.max():
            errors.append(
                f"Business rule violated: Mining customers should have the highest mean "
                f"actual_labor_hours among segments. Got: {mean_labor_by_segment.to_dict()}."
            )

    # --- Business rule: Older machines generate more breakdown jobs
    #     (proxy check: among jobs, mean smu_hours_at_receipt for Breakdown
    #     should exceed mean smu_hours_at_receipt for Preventive Maintenance) ---
    mean_smu_by_type = df.groupby("job_type")["smu_hours_at_receipt"].mean()
    if "Breakdown" in mean_smu_by_type.index and "Preventive Maintenance" in mean_smu_by_type.index:
        if mean_smu_by_type["Breakdown"] <= mean_smu_by_type["Preventive Maintenance"]:
            errors.append(
                "Business rule violated: Breakdown jobs should show higher mean "
                "smu_hours_at_receipt than Preventive Maintenance jobs (proxy for "
                "older/higher-usage machines generating more breakdowns). Got: "
                f"{mean_smu_by_type.to_dict()}."
            )

    # --- Business rule: High-SMU machines generate more overhaul jobs ---
    if "Overhaul" in mean_smu_by_type.index and "Preventive Maintenance" in mean_smu_by_type.index:
        if mean_smu_by_type["Overhaul"] <= mean_smu_by_type["Preventive Maintenance"]:
            errors.append(
                "Business rule violated: Overhaul jobs should show higher mean "
                "smu_hours_at_receipt than Preventive Maintenance jobs. Got: "
                f"{mean_smu_by_type.to_dict()}."
            )

    # --- Skill/component consistency: required_skill_category should
    #     match component_category in the large majority of rows (90%
    #     direct-match by design, 10% routed to Diagnostics) ---
    direct_match_rate = (df["required_skill_category"] == df["component_category"]).mean()
    if direct_match_rate < 0.80:
        errors.append(
            f"required_skill_category vs component_category direct-match rate "
            f"({direct_match_rate:.2%}) is lower than expected (>= 80%)."
        )

    if errors:
        for err in errors:
            logger.error("VALIDATION FAILED: %s", err)
        raise ValueError(
            f"Job History validation failed with {len(errors)} error(s). "
            f"See log output above."
        )

    logger.info("All validation checks passed (%d rows, %d columns).",
                df.shape[0], df.shape[1])


# ==========================================================================
# SECTION 9 -- Export & summary
# ==========================================================================
def export_to_csv(df: pd.DataFrame, output_path: str = OUTPUT_PATH) -> None:
    """Exports the validated DataFrame to CSV (index=False)."""
    df.to_csv(output_path, index=False)
    logger.info("Job History dataset exported -> %s", output_path)


def print_summary(df: pd.DataFrame, customer_df: pd.DataFrame) -> None:
    """Prints a quick distribution summary for sanity-checking the output."""
    print("\nJob count per job_type:")
    print(df["job_type"].value_counts().to_string())

    print("\nMean job duration (days) by job_type:")
    duration_days = (pd.to_datetime(df["completion_date"]) - pd.to_datetime(df["receipt_date"])).dt.days
    print(duration_days.groupby(df["job_type"]).mean().round(2).sort_values(ascending=False).to_string())

    print("\nMean actual_labor_hours by failure_severity:")
    severity_order = ["Low", "Medium", "High", "Critical"]
    print(df.groupby("failure_severity")["actual_labor_hours"].mean().reindex(severity_order).round(2).to_string())

    print("\nMean actual_labor_hours by customer_segment:")
    seg_map = customer_df.set_index("customer_id")["customer_segment"]
    print(df.groupby(df["customer_id"].map(seg_map))["actual_labor_hours"].mean().round(2)
          .sort_values(ascending=False).to_string())

    print("\nMean smu_hours_at_receipt by job_type:")
    print(df.groupby("job_type")["smu_hours_at_receipt"].mean().round(0).sort_values(ascending=False).to_string())

    print("\nJobs per year:")
    print(pd.to_datetime(df["receipt_date"]).dt.year.value_counts().sort_index().to_string())

    print("\nJobs per industry_season_flag:")
    print(df["industry_season_flag"].value_counts().to_string())

    print("\nJob status breakdown:")
    print(df["job_status"].value_counts().to_string())


def main() -> pd.DataFrame:
    logger.info("=== Job History Generation Started (%d jobs) ===", NUM_JOBS)
    df, branch_df, customer_df, machine_df = build_job_history_dataframe()
    df = enforce_dtypes(df)
    validate_job_history(df, branch_df, customer_df, machine_df)
    export_to_csv(df, OUTPUT_PATH)
    logger.info("=== Job History Generation Completed Successfully ===")
    return df, customer_df


if __name__ == "__main__":
    final_df, customer_df = main()
    print("\nPreview of generated Job History dataset (first 5 rows):\n")
    print(final_df.head(5).to_string(index=False))
    print_summary(final_df, customer_df)