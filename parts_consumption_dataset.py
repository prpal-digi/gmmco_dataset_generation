"""
==============================================================================
Parts Consumption Synthetic Dataset Generator
==============================================================================
Module      : generate_parts_consumption.py
Purpose     : Generates a synthetic, production-grade Parts Consumption
              dataset for a heavy equipment overhaul & workshop operations
              company. This is a CHILD FACT table of Job History -- every
              job in job_history.csv consumes one or more spare-part line
              items, and this table captures those line items for the
              downstream Workload Forecasting Model (parts demand is a key
              forecasting signal alongside labor/technician workload).

Author      : Senior ML Engineer (generated)
Reproducible: Yes -- fixed random seed (42) across random, NumPy, and Faker.

------------------------------------------------------------------------------
ARCHITECTURE / CAUSAL DESIGN
------------------------------------------------------------------------------
Unlike the master tables, this is a ONE-TO-MANY fact table: each job in
job_history.csv generates a variable number of parts-consumption line
items (a job rarely consumes just one part). The generative process is:

    1. Load job_history.csv (required -- this table cannot exist without
       its parent jobs) and pull the columns needed to drive part
       selection and quantity: job_id, branch_id, job_type,
       component_category, failure_severity, receipt_date,
       completion_date.
    2. For EACH job, determine the NUMBER OF PART LINE-ITEMS it generates,
       conditioned on job_type and failure_severity:
           - Overhaul jobs            -> significantly more line items
             (business rule: "Overhaul jobs consume significantly more
             parts")
           - Critical failure_severity -> more line items on top of the
             job_type baseline (business rule: "Critical failures consume
             more parts")
           - Routine PM/Warranty jobs  -> few line items
       Per-job item counts are calibrated so the TOTAL across ~100,000
       jobs lands at approximately 300,000 records, as requested.
    3. For EACH line item, the COMPONENT_ID is drawn from a part catalog
       that is matched to the job's component_category in the large
       majority of cases (business rules: "Engine jobs consume engine
       parts", "Hydraulic jobs consume hydraulic parts" -- generalized to
       all 4 categories), with a small cross-category "general consumable"
       leakage rate (gaskets, fasteners, seals, lubricants are not always
       category-locked in real workshops).
    4. QTY_CONSUMED (1-50) is derived from job_type + failure_severity +
       a part-level base-quantity profile (e.g. fasteners/seals are
       naturally higher-quantity than a single named engine assembly),
       then clipped to bounds.
    5. CONSUMPTION_DATE is sampled between the job's receipt_date and
       completion_date (parts are drawn DURING the job, never before it
       starts or after it's marked complete).
    6. BRANCH_ID is inherited directly from the parent job (parts are
       consumed at the branch performing the job) -- this guarantees
       referential integrity by construction, not by post-hoc lookup.

A reusable PARTS CATALOG (component_id, component_category, part_name,
base_qty_profile) is built once at generation time using Faker for
realistic part naming, then sampled from repeatedly -- this keeps
component_id values consistent and reusable across jobs (a real parts
catalog is finite and shared across the whole workshop network), rather
than inventing a new part for every line item.

Referential integrity is enforced against:
    - job_history.csv (job_id, branch_id -- branch_id is inherited
      directly from the parent job, so this is structurally guaranteed)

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
from faker import Faker

# ------------------------------------------------------------------------
# Logging setup
# ------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("parts_consumption_generator")

# ------------------------------------------------------------------------
# Global configuration / constants
# ------------------------------------------------------------------------
RANDOM_SEED = 42
OUTPUT_PATH = "parts_consumption.csv"
JOB_HISTORY_PATH = "workload_forecast_demand_assets\\job_history_clean.xlsx"

TARGET_RECORD_COUNT = 300_000   # "approximately 300,000 records"

QTY_CONSUMED_MIN, QTY_CONSUMED_MAX = 1, 50

COMPONENT_CATEGORIES = ["Engine", "Hydraulic", "Transmission", "Electrical"]

# Number of distinct catalog parts generated per component_category.
# A finite, reusable catalog (not a new part invented per row) -- mirrors
# a real spare-parts master list.
PARTS_PER_CATEGORY = 40

# Realistic part-name templates per category, combined with a Faker-
# generated descriptor/material word for variety. Keeps part names
# plausible and category-consistent (e.g. Engine parts sound like engine
# parts) without depending on a fixed enumerated list that would repeat
# identically across categories.
PART_NAME_TEMPLATES = {
    "Engine": [
        "Piston Ring Set", "Cylinder Liner", "Fuel Injector", "Turbocharger Assembly",
        "Engine Gasket Kit", "Crankshaft", "Camshaft", "Oil Filter", "Fuel Filter",
        "Air Filter Element", "Cylinder Head", "Connecting Rod", "Valve Spring",
        "Water Pump", "Engine Mount", "Glow Plug", "Oil Cooler", "Exhaust Manifold",
    ],
    "Hydraulic": [
        "Hydraulic Pump", "Hydraulic Cylinder", "Hydraulic Hose Assembly", "Control Valve",
        "Hydraulic Filter", "Seal Kit", "O-Ring Set", "Hydraulic Motor", "Relief Valve",
        "Hydraulic Tank Cap", "Piston Seal", "Rod Seal", "Hydraulic Fitting", "Flow Divider",
        "Boom Cylinder", "Bucket Cylinder", "Hydraulic Coupler", "Accumulator",
    ],
    "Transmission": [
        "Transmission Gear Set", "Clutch Plate", "Torque Converter", "Transmission Filter",
        "Drive Shaft", "Differential Gear", "Transmission Seal Kit", "Synchronizer Ring",
        "Final Drive Assembly", "Transmission Mount", "Output Shaft", "Input Shaft",
        "Transmission Pump", "Brake Band", "Planetary Gear Set", "Transmission Cooler",
    ],
    "Electrical": [
        "Alternator", "Starter Motor", "Battery", "Wiring Harness", "ECU Module",
        "Sensor Kit", "Relay Switch", "Fuse Box", "Ignition Coil", "Solenoid Valve",
        "Headlamp Assembly", "Control Panel", "Voltage Regulator", "Circuit Breaker",
        "Connector Kit", "Charging Module",
    ],
}

# Base quantity profile per part-name keyword: small-quantity discrete
# assemblies (e.g. "Alternator") vs higher-quantity consumables (e.g.
# "O-Ring Set", "Seal Kit", "Filter"). Used to make qty_consumed vary
# realistically by part type, not just by job context.
HIGH_QTY_KEYWORDS = ("Seal", "Ring", "Filter", "Gasket", "Kit", "O-Ring", "Fitting", "Connector")

# Per-job-type baseline number of part line-items (mean of a Poisson-like
# draw). Overhaul is deliberately set far higher than every other type
# (business rule: "Overhaul jobs consume significantly more parts").
#
# Calibration note: these means (and the severity bump below) were tuned
# against the actual job_type / failure_severity distribution found in
# job_history.csv (100,000 jobs) so that the EXPECTED total record count
# lands at approximately TARGET_RECORD_COUNT (300,000), while preserving
# the relative ratios between job types and severities -- i.e. Overhaul
# still generates ~4-5x the line items of routine job types, and Critical
# still generates the most line items of any severity. If job_history.csv
# is regenerated with a materially different job_type/severity mix, the
# exact 300K total may drift slightly, but the relative business-rule
# ordering (Overhaul highest, Critical highest) will still hold.
JOB_TYPE_ITEM_COUNT_MEAN = {
    "Preventive Maintenance": 1.26,
    "Warranty": 1.42,
    "Corrective Maintenance": 2.05,
    "Breakdown": 2.37,
    "Overhaul": 5.91,
}

# Additive bump to the item-count mean by failure_severity (business
# rule: "Critical failures consume more parts").
SEVERITY_ITEM_COUNT_BUMP = {
    "Low": 0.0,
    "Medium": 0.32,
    "High": 0.79,
    "Critical": 1.73,
}

# qty_consumed multiplier by job_type (Overhaul/Critical consume more
# units per part as well as more distinct parts).
JOB_TYPE_QTY_MULTIPLIER = {
    "Preventive Maintenance": 0.8,
    "Warranty": 0.85,
    "Corrective Maintenance": 1.0,
    "Breakdown": 1.15,
    "Overhaul": 1.6,
}

SEVERITY_QTY_MULTIPLIER = {
    "Low": 0.85,
    "Medium": 1.0,
    "High": 1.3,
    "Critical": 1.7,
}

# Probability that a line item's component is drawn from the job's OWN
# component_category vs. a "general consumable" cross-category part
# (gaskets/seals/fasteners are not always category-locked in real
# workshops). 88% in-category keeps the business rule dominant while
# allowing realistic leakage.
IN_CATEGORY_MATCH_PROBABILITY = 0.88


# ==========================================================================
# SECTION 1 -- Seeding
# ==========================================================================
def set_global_seed(seed: int = RANDOM_SEED) -> Faker:
    """Seeds random, NumPy, and Faker for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    fake = Faker("en_IN")
    Faker.seed(seed)
    logger.info("Global random seed set to %s (random, numpy, Faker)", seed)
    return fake


# ==========================================================================
# SECTION 2 -- Loading job_history.csv (parent fact table)
# ==========================================================================
def load_job_history() -> pd.DataFrame:
    """
    Loads job_history.csv and selects only the columns needed to drive
    parts-consumption generation. This file is REQUIRED -- unlike the
    master-table generators, there is no meaningful synthetic fallback
    for a child fact table with no parent, so a missing file raises
    immediately with a clear, actionable error message.
    """
    if not os.path.exists(JOB_HISTORY_PATH):
        raise FileNotFoundError(
            f"{JOB_HISTORY_PATH} not found in the working directory. "
            f"Parts Consumption is a child table of Job History and cannot "
            f"be generated without it. Run generate_job_history.py first."
        )

    required_cols = [
        "job_id", "branch_id", "job_type", "component_category",
        "failure_severity", "receipt_date", "completion_date",
    ]
    source_extension = os.path.splitext(JOB_HISTORY_PATH)[1].lower()
    if source_extension in {".xlsx", ".xlsm", ".xls"}:
        df = pd.read_excel(JOB_HISTORY_PATH)
    else:
        df = pd.read_csv(JOB_HISTORY_PATH)

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^0-9a-zA-Z]+", "_", regex=True)
        .str.strip("_")
    )

    missing = set(required_cols) - set(df.columns)
    if missing:
        raise ValueError(f"{JOB_HISTORY_PATH} is missing required column(s): {missing}")

    df = df[required_cols].copy()

    job_type_map = {
        "Scheduled Maintenance": "Preventive Maintenance",
        "Inspection": "Preventive Maintenance",
        "Diagnostic": "Preventive Maintenance",
        "PDI": "Preventive Maintenance",
        "Express Service": "Preventive Maintenance",
        "Warranty Repair": "Warranty",
        "Emergency Repair": "Breakdown",
        "Component Replacement": "Corrective Maintenance",
    }
    component_category_map = {
        "Hydraulics": "Hydraulic",
        "Drivetrain": "Transmission",
        "Filters": "Engine",
        "Seals": "Hydraulic",
        "Undercarriage": "Transmission",
        "Structural": "Transmission",
    }
    df["job_type"] = df["job_type"].replace(job_type_map)
    df["component_category"] = df["component_category"].replace(component_category_map)
    df["failure_severity"] = df["failure_severity"].fillna("Low")

    df["receipt_date"] = pd.to_datetime(df["receipt_date"])
    df["completion_date"] = pd.to_datetime(df["completion_date"])
    df["completion_date"] = df["completion_date"].fillna(df["receipt_date"])

    unknown_job_types = set(df["job_type"].dropna()) - set(JOB_TYPE_ITEM_COUNT_MEAN)
    unknown_categories = set(df["component_category"].dropna()) - set(COMPONENT_CATEGORIES)
    unknown_severities = set(df["failure_severity"].dropna()) - set(SEVERITY_ITEM_COUNT_BUMP)
    if unknown_job_types:
        raise ValueError(f"{JOB_HISTORY_PATH} has unsupported job_type value(s): {unknown_job_types}")
    if unknown_categories:
        raise ValueError(f"{JOB_HISTORY_PATH} has unsupported component_category value(s): {unknown_categories}")
    if unknown_severities:
        raise ValueError(f"{JOB_HISTORY_PATH} has unsupported failure_severity value(s): {unknown_severities}")

    logger.info("Loaded %d jobs from %s.", len(df), JOB_HISTORY_PATH)
    return df


# ==========================================================================
# SECTION 3 -- Parts catalog construction
# ==========================================================================
def build_parts_catalog(fake: Faker) -> pd.DataFrame:
    """
    Builds a finite, reusable parts catalog: PARTS_PER_CATEGORY parts per
    component_category, each with a unique component_id, a realistic part
    name (template name + Faker-generated material/spec descriptor for
    variety), and a high_qty_flag (True for consumable-type parts that
    naturally get consumed in larger quantities -- seals, filters,
    gaskets, kits -- vs discrete assemblies consumed in small quantities).

    component_id convention: <CATEGORY_PREFIX>-PART-#### (e.g. ENG-PART-0001),
    mirroring a real spare-parts master numbering scheme.
    """
    category_prefix_map = {
        "Engine": "ENG", "Hydraulic": "HYD", "Transmission": "TRN", "Electrical": "ELC",
    }
    descriptors = ["Heavy Duty", "OEM", "Reinforced", "Standard", "Premium", "High Temp", "Industrial Grade"]

    rows = []
    part_counter = 1
    for category in COMPONENT_CATEGORIES:
        prefix = category_prefix_map[category]
        name_pool = PART_NAME_TEMPLATES[category]
        for i in range(PARTS_PER_CATEGORY):
            base_name = name_pool[i % len(name_pool)]
            descriptor = random.choice(descriptors)
            # Faker adds a short alphanumeric spec code for catalog realism
            # without inventing a whole new fictitious part name.
            spec_code = fake.bothify(text="??-###").upper()
            part_name = f"{base_name} ({descriptor}, {spec_code})"

            high_qty_flag = any(keyword in base_name for keyword in HIGH_QTY_KEYWORDS)

            rows.append({
                "component_id": f"{prefix}-PART-{part_counter:04d}",
                "component_category": category,
                "part_name": part_name,
                "high_qty_flag": high_qty_flag,
            })
            part_counter += 1

    catalog_df = pd.DataFrame(rows)
    logger.info("Built parts catalog with %d parts across %d categories.",
                len(catalog_df), len(COMPONENT_CATEGORIES))
    return catalog_df


# ==========================================================================
# SECTION 4 -- Per-job line-item count
# ==========================================================================
def determine_item_count(job_type: str, failure_severity: str) -> int:
    """
    Determines how many parts-consumption line items a single job
    generates, conditioned on job_type (baseline mean) and
    failure_severity (additive bump), sampled from a Poisson distribution
    for realistic discrete count variation. Floored at 1 -- every job
    consumes at least one part line item.
    """
    mean_items = JOB_TYPE_ITEM_COUNT_MEAN[job_type] + SEVERITY_ITEM_COUNT_BUMP[failure_severity]
    count = np.random.poisson(lam=mean_items)
    return max(int(count), 1)


# ==========================================================================
# SECTION 5 -- Per-line-item component & quantity
# ==========================================================================
def select_component(job_component_category: str, catalog_by_category: dict,
                      full_catalog: pd.DataFrame) -> pd.Series:
    """
    Selects a single catalog row (component) for a line item. With
    probability IN_CATEGORY_MATCH_PROBABILITY, the component is drawn from
    the job's own component_category (business rule: Engine jobs consume
    engine parts, Hydraulic jobs consume hydraulic parts, generalized to
    all categories). Otherwise, a cross-category "general consumable"
    component is drawn from the full catalog, representing realistic
    leakage (a hydraulic job might still consume a generic gasket/fastener
    classified under another category).
    """
    if np.random.random() < IN_CATEGORY_MATCH_PROBABILITY:
        candidates = catalog_by_category[job_component_category]
    else:
        candidates = full_catalog
    return candidates.iloc[np.random.randint(len(candidates))]


def determine_qty_consumed(job_type: str, failure_severity: str, high_qty_flag: bool) -> int:
    """
    Derives qty_consumed (1-50) from:
        - job_type multiplier      (Overhaul consumes more units per part)
        - failure_severity multiplier (Critical consumes more units per part)
        - part-level base quantity (consumable-type parts -- seals,
          filters, gaskets, kits -- naturally have higher base quantities
          than discrete assemblies like an alternator or a pump)
    base_qty is sampled from a part-type-appropriate range, then scaled
    by the job_type and severity multipliers, then clipped to bounds.
    """
    if high_qty_flag:
        base_qty = np.random.uniform(4, 20)
    else:
        base_qty = np.random.uniform(1, 6)

    job_multiplier = JOB_TYPE_QTY_MULTIPLIER[job_type]
    severity_multiplier = SEVERITY_QTY_MULTIPLIER[failure_severity]
    noise = np.random.uniform(0.85, 1.15)

    raw_qty = base_qty * job_multiplier * severity_multiplier * noise
    return int(np.clip(round(raw_qty), QTY_CONSUMED_MIN, QTY_CONSUMED_MAX))


def determine_consumption_date(receipt_date: pd.Timestamp, completion_date: pd.Timestamp) -> pd.Timestamp:
    """
    Samples a consumption_date uniformly between the job's receipt_date
    and completion_date (inclusive) -- parts are drawn DURING the job,
    never before it starts or after it's marked complete. For same-day
    jobs (receipt_date == completion_date), the consumption_date is that
    same day.
    """
    span_days = (completion_date - receipt_date).days
    if span_days <= 0:
        return receipt_date
    offset_days = np.random.randint(0, span_days + 1)
    return receipt_date + timedelta(days=int(offset_days))


# ==========================================================================
# SECTION 6 -- Main build
# ==========================================================================
def build_parts_consumption_dataframe() -> tuple:
    """
    Orchestrates generation of the full Parts Consumption DataFrame:
    one or more line items per job in job_history.csv, generated via the
    causal chain described in the module docstring.
    """
    fake = set_global_seed(RANDOM_SEED)

    job_df = load_job_history()
    catalog_df = build_parts_catalog(fake)
    catalog_by_category = {
        cat: catalog_df[catalog_df["component_category"] == cat].reset_index(drop=True)
        for cat in COMPONENT_CATEGORIES
    }

    records = []
    consumption_counter = 1
    total_jobs = len(job_df)

    for idx, job in enumerate(job_df.itertuples(index=False), start=1):
        job_id = job.job_id
        branch_id = job.branch_id
        job_type = job.job_type
        job_component_category = job.component_category
        failure_severity = job.failure_severity
        receipt_date = job.receipt_date
        completion_date = job.completion_date

        item_count = determine_item_count(job_type, failure_severity)

        for _ in range(item_count):
            component_row = select_component(job_component_category, catalog_by_category, catalog_df)
            component_id = component_row["component_id"]
            component_category = component_row["component_category"]
            high_qty_flag = component_row["high_qty_flag"]

            qty_consumed = determine_qty_consumed(job_type, failure_severity, high_qty_flag)
            consumption_date = determine_consumption_date(receipt_date, completion_date)

            records.append({
                "consumption_id": f"PC{consumption_counter:08d}",
                "job_id": job_id,
                "component_id": component_id,
                "component_category": component_category,
                "qty_consumed": qty_consumed,
                "consumption_date": consumption_date.strftime("%Y-%m-%d"),
                "branch_id": branch_id,
            })
            consumption_counter += 1

        if idx % 20_000 == 0:
            logger.info("Processed %d / %d jobs -> %d consumption records so far...",
                        idx, total_jobs, len(records))

    column_order = [
        "consumption_id", "job_id", "component_id", "component_category",
        "qty_consumed", "consumption_date", "branch_id",
    ]
    df = pd.DataFrame(records, columns=column_order)
    logger.info("Generated %d parts-consumption records from %d jobs (avg %.2f items/job).",
                len(df), total_jobs, len(df) / total_jobs)
    return df, job_df, catalog_df


# ==========================================================================
# SECTION 7 -- Dtype enforcement
# ==========================================================================
def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Explicitly casts each column to its production schema dtype."""
    dtype_map = {
        "consumption_id": "string",
        "job_id": "string",
        "component_id": "string",
        "component_category": "string",
        "qty_consumed": "int64",
        "consumption_date": "string",
        "branch_id": "string",
    }
    for col, dtype in dtype_map.items():
        df[col] = df[col].astype(dtype)
    return df


# ==========================================================================
# SECTION 8 -- Validation
# ==========================================================================
def validate_parts_consumption(df: pd.DataFrame, job_df: pd.DataFrame, catalog_df: pd.DataFrame) -> None:
    """
    Runs data-quality, referential-integrity, and business-rule assertions
    before export. Fails loudly (raises) rather than silently exporting
    bad data into the forecasting pipeline.
    """
    errors = []

    # --- Row count sanity (approximate target, not exact -- Poisson-driven) ---
    # TARGET_RECORD_COUNT was calibrated for the original 100K-job parent table.
    # Scale the sanity check when a smaller/larger job_history extract is used.
    expected_parent_job_count = 100_000
    expected_record_count = TARGET_RECORD_COUNT * (len(job_df) / expected_parent_job_count)
    lower_bound, upper_bound = expected_record_count * 0.80, expected_record_count * 1.20
    if not (lower_bound <= len(df) <= upper_bound):
        errors.append(
            f"Record count {len(df)} is outside the expected approximate range "
            f"[{lower_bound:.0f}, {upper_bound:.0f}] scaled from target "
            f"{TARGET_RECORD_COUNT} for {len(job_df)} parent jobs."
        )

    if df["consumption_id"].duplicated().any():
        errors.append("Duplicate consumption_id values detected.")

    # --- Referential integrity ---
    invalid_jobs = set(df["job_id"]) - set(job_df["job_id"])
    if invalid_jobs:
        errors.append(f"{len(invalid_jobs)} job_id value(s) fail referential integrity with job_history.csv.")

    invalid_components = set(df["component_id"]) - set(catalog_df["component_id"])
    if invalid_components:
        errors.append(f"{len(invalid_components)} component_id value(s) fail referential integrity with the parts catalog.")

    # --- branch_id must match the parent job's branch_id exactly ---
    merged = df.merge(job_df[["job_id", "branch_id"]], on="job_id", suffixes=("", "_job"))
    branch_mismatches = (merged["branch_id"] != merged["branch_id_job"]).sum()
    if branch_mismatches > 0:
        errors.append(
            f"{branch_mismatches} row(s) have branch_id inconsistent with their "
            f"parent job's branch_id in job_history.csv."
        )

    # --- Every job must have at least one line item ---
    jobs_with_items = set(df["job_id"])
    jobs_without_items = set(job_df["job_id"]) - jobs_with_items
    if jobs_without_items:
        errors.append(f"{len(jobs_without_items)} job(s) have zero parts-consumption line items.")

    # --- Domain checks ---
    if not df["component_category"].isin(COMPONENT_CATEGORIES).all():
        errors.append(f"component_category contains values outside {COMPONENT_CATEGORIES}.")
    if not df["qty_consumed"].between(QTY_CONSUMED_MIN, QTY_CONSUMED_MAX).all():
        errors.append(f"qty_consumed out of bounds [{QTY_CONSUMED_MIN}, {QTY_CONSUMED_MAX}].")

    # --- consumption_date must fall within parent job's receipt/completion window ---
    merged_dates = df.merge(
        job_df[["job_id", "receipt_date", "completion_date"]], on="job_id"
    )
    consumption_dates = pd.to_datetime(merged_dates["consumption_date"])
    out_of_window = (
        (consumption_dates < merged_dates["receipt_date"]) |
        (consumption_dates > merged_dates["completion_date"])
    ).sum()
    if out_of_window > 0:
        errors.append(
            f"{out_of_window} row(s) have consumption_date outside their parent "
            f"job's [receipt_date, completion_date] window."
        )

    # --- Business rule: Overhaul jobs consume significantly more parts (item count per job) ---
    items_per_job = df.groupby("job_id").size()
    job_type_map = job_df.set_index("job_id")["job_type"]
    items_per_job_by_type = items_per_job.groupby(job_type_map).mean()
    if "Overhaul" in items_per_job_by_type.index:
        non_overhaul_max = items_per_job_by_type.drop("Overhaul").max()
        if items_per_job_by_type["Overhaul"] <= non_overhaul_max * 1.5:
            errors.append(
                f"Business rule violated: Overhaul jobs should consume significantly "
                f"more parts (mean items/job) than other job types. Got: "
                f"{items_per_job_by_type.to_dict()}."
            )

    # --- Business rule: Critical failures consume more parts (item count per job) ---
    severity_map = job_df.set_index("job_id")["failure_severity"]
    items_per_job_by_severity = items_per_job.groupby(severity_map).mean()
    severity_order = ["Low", "Medium", "High", "Critical"]
    severity_sequence = [items_per_job_by_severity.get(s, np.nan) for s in severity_order]
    if not (severity_sequence[-1] == max(severity_sequence)):
        errors.append(
            f"Business rule violated: Critical failure_severity should have the "
            f"highest mean items/job. Got: {dict(zip(severity_order, severity_sequence))}."
        )

    # --- Business rule: Engine jobs consume engine parts (and same for Hydraulic) ---
    df_with_job_category = df.merge(
        job_df[["job_id", "component_category"]].rename(columns={"component_category": "job_component_category"}),
        on="job_id",
    )
    for category in ["Engine", "Hydraulic"]:
        subset = df_with_job_category[df_with_job_category["job_component_category"] == category]
        if len(subset) > 0:
            match_rate = (subset["component_category"] == category).mean()
            if match_rate < 0.75:
                errors.append(
                    f"Business rule violated: {category} jobs should predominantly "
                    f"consume {category} parts (got match rate {match_rate:.2%}, expected >= 75%)."
                )

    # --- Business rule: qty_consumed scales up with severity ---
    mean_qty_by_severity = df.merge(severity_map.rename("failure_severity"), on="job_id") \
        .groupby("failure_severity")["qty_consumed"].mean()
    mean_qty_sequence = [mean_qty_by_severity.get(s, np.nan) for s in severity_order]
    if not (mean_qty_sequence[-1] == max(mean_qty_sequence)):
        errors.append(
            f"Business rule violated: Critical failure_severity should have the "
            f"highest mean qty_consumed. Got: {dict(zip(severity_order, mean_qty_sequence))}."
        )

    if errors:
        for err in errors:
            logger.error("VALIDATION FAILED: %s", err)
        raise ValueError(
            f"Parts Consumption validation failed with {len(errors)} error(s). "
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
    logger.info("Parts Consumption dataset exported -> %s", output_path)


def print_summary(df: pd.DataFrame, job_df: pd.DataFrame) -> None:
    """Prints a quick distribution summary for sanity-checking the output."""
    items_per_job = df.groupby("job_id").size()
    job_type_map = job_df.set_index("job_id")["job_type"]
    severity_map = job_df.set_index("job_id")["failure_severity"]

    print("\nTotal records generated:", len(df))
    print("Total parent jobs:", len(job_df))
    print("Average items per job: {:.2f}".format(len(df) / len(job_df)))

    print("\nMean items per job by job_type:")
    print(items_per_job.groupby(job_type_map).mean().round(2).sort_values(ascending=False).to_string())

    print("\nMean items per job by failure_severity:")
    severity_order = ["Low", "Medium", "High", "Critical"]
    print(items_per_job.groupby(severity_map).mean().reindex(severity_order).round(2).to_string())

    print("\nMean qty_consumed by failure_severity:")
    qty_by_severity = df.merge(severity_map.rename("failure_severity"), on="job_id") \
        .groupby("failure_severity")["qty_consumed"].mean()
    print(qty_by_severity.reindex(severity_order).round(2).to_string())

    print("\ncomponent_category distribution (parts consumed):")
    print(df["component_category"].value_counts().to_string())

    print("\nRecords per branch_id (top 5):")
    print(df["branch_id"].value_counts().head(5).to_string())


def main() -> tuple:
    logger.info("=== Parts Consumption Generation Started (target ~%d records) ===", TARGET_RECORD_COUNT)
    df, job_df, catalog_df = build_parts_consumption_dataframe()
    df = enforce_dtypes(df)
    validate_parts_consumption(df, job_df, catalog_df)
    export_to_csv(df, OUTPUT_PATH)
    logger.info("=== Parts Consumption Generation Completed Successfully ===")
    return df, job_df


if __name__ == "__main__":
    final_df, job_df = main()
    print("\nPreview of generated Parts Consumption dataset (first 5 rows):\n")
    print(final_df.head(5).to_string(index=False))
    print_summary(final_df, job_df)
