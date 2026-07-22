#!/usr/bin/env python3
"""
generate_component_consumption.py

Generates a synthetic Bronze-layer Component Consumption dataset for a
service branch network, referentially linked to branch_master.csv,
machine_master.csv, and job_history.csv, for training a Component Category
Demand Forecasting model (30/60/90-day horizons).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

RANDOM_SEED = 42
TARGET_TOTAL_RECORDS = 500_000
CLEAN_RECORD_TARGET = int(TARGET_TOTAL_RECORDS * 0.985)
DEFAULT_START_DATE = pd.Timestamp("2019-01-01")

MONSOON_MONTHS = {6, 7, 8, 9}
SUMMER_MONTHS = {3, 4, 5}
YEAR_END_MONTHS = {11, 12}
QUARTER_END_MONTHS = {3, 6, 9, 12}

CATEGORIES = [
    "Engine", "Hydraulic", "Transmission", "Electrical",
    "Cooling System", "Fuel System", "Undercarriage",
]
CATEGORY_CODE = {
    "Engine": "ENG", "Hydraulic": "HYD", "Transmission": "TRN",
    "Electrical": "ELE", "Cooling System": "COOL", "Fuel System": "FUEL",
    "Undercarriage": "UC",
}
BASE_CATEGORY_WEIGHTS = np.array([0.30, 0.25, 0.15, 0.10, 0.08, 0.07, 0.05])

# component_name -> is_pm_typical (filters / seals / fluids)
COMPONENT_CATALOG = {
    "Engine": [
        ("Piston Kit", False), ("Injector", False), ("Cylinder Head", False),
        ("Turbocharger", False), ("Gasket Kit", True), ("Crankshaft Bearing", False),
        ("Engine Oil Filter", True), ("Air Filter", True), ("Engine Oil", True),
    ],
    "Hydraulic": [
        ("Hydraulic Pump", False), ("Hydraulic Hose", False), ("Hydraulic Cylinder", False),
        ("Seal Kit", True), ("Control Valve", False), ("Hydraulic Filter", True),
        ("Hydraulic Oil", True),
    ],
    "Transmission": [
        ("Gear Assembly", False), ("Clutch Plate", False), ("Torque Converter", False),
        ("Bearing Set", False), ("Transmission Filter", True), ("Transmission Fluid", True),
    ],
    "Electrical": [
        ("Alternator", False), ("Starter Motor", False), ("Wiring Harness", False),
        ("Sensor", False),
    ],
    "Cooling System": [
        ("Radiator", False), ("Coolant Pump", False), ("Thermostat", False),
        ("Coolant Fluid", True),
    ],
    "Fuel System": [
        ("Fuel Pump", False), ("Fuel Injector", False), ("Fuel Filter", True),
    ],
    "Undercarriage": [
        ("Track Chain", False), ("Roller", False), ("Idler", False), ("Sprocket", False),
    ],
}

FAILURE_PREFIX_TO_CATEGORY = {
    "ENG": "Engine", "HYD": "Hydraulic", "TRANS": "Transmission",
    "ELEC": "Electrical", "COOL": "Cooling System", "FUEL": "Fuel System",
    "UC": "Undercarriage", "UNDER": "Undercarriage",
}

SEVERITY_MULTIPLIER = {"Low": 0.5, "Medium": 0.8, "High": 1.1, "Critical": 1.5}

JOB_TYPE_QTY_RANGE = {
    "PM": (1, 5), "Breakdown": (1, 20), "Overhaul": (10, 200), "Inspection": (0, 2),
}

NULL_TOKENS = ["NULL", "null", "N/A", "NA", "Unknown", ""]
INVALID_CATEGORY_TOKENS = ["Enginee", "Hydralic", "MISC", "UNKNOWN_CAT", "xxxxx"]
INVALID_UOM_TOKENS = ["PCS!!", "??", "unit", "Ea.", "###"]
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d-%b-%Y"]

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"
logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
logger = logging.getLogger("component_consumption_generator")


# --------------------------------------------------------------------------- #
# Loading & Referential Integrity
# --------------------------------------------------------------------------- #

def load_branch_master(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"branch_master file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    if "branch_id" not in df.columns:
        raise ValueError("branch_master.csv must contain 'branch_id'.")
    df = df.drop_duplicates(subset=["branch_id"]).reset_index(drop=True)
    logger.info("Loaded branch_master.csv with %d branches.", len(df))
    return df


def load_machine_master(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"machine_master file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    required = ["machine_id", "branch_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"machine_master.csv is missing required columns: {missing}")

    for col in ["machine_type", "machine_family"]:
        if col not in df.columns:
            df[col] = "General"

    df["machine_age_years"] = pd.to_numeric(
        df["machine_age_years"], errors="coerce"
    ) if "machine_age_years" in df.columns else np.nan
    df["smu_hours"] = pd.to_numeric(
        df["smu_hours"], errors="coerce"
    ) if "smu_hours" in df.columns else np.nan

    df["machine_age_years"] = df["machine_age_years"].fillna(df["machine_age_years"].median())
    df["smu_hours"] = df["smu_hours"].fillna(df["smu_hours"].median())

    df = df.drop_duplicates(subset=["machine_id"]).reset_index(drop=True)
    logger.info("Loaded machine_master.csv with %d machines.", len(df))
    return df


def load_job_history(path: Path, machine_df: pd.DataFrame) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"job_history file not found: {path}")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    required = ["job_id", "branch_id"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"job_history.csv is missing required columns: {missing}")

    # Resolve machine_id: use directly if present, otherwise map via machine_serial_no.
    if "machine_id" not in df.columns:
        if "machine_serial_no" not in df.columns:
            raise ValueError(
                "job_history.csv must contain either 'machine_id' or 'machine_serial_no' "
                "to resolve a machine linkage."
            )
        serial_to_machine = machine_df.set_index("machine_serial_no")["machine_id"].to_dict()
        df["machine_id"] = df["machine_serial_no"].map(serial_to_machine)
        logger.info("Resolved machine_id via machine_serial_no lookup against machine_master.csv.")

    for col in ["job_type", "overhaul_flag", "failure_code", "failure_severity",
                "component_category", "smu_hours_at_receipt", "receipt_date", "completion_date"]:
        if col not in df.columns:
            df[col] = ""

    df["receipt_date"] = pd.to_datetime(df["receipt_date"], errors="coerce")
    fallback_dates = df["completion_date"].pipe(pd.to_datetime, errors="coerce")
    df["receipt_date"] = df["receipt_date"].fillna(fallback_dates)

    days_span = (pd.Timestamp.today() - DEFAULT_START_DATE).days
    n_missing = df["receipt_date"].isna().sum()
    if n_missing:
        rng = np.random.default_rng(RANDOM_SEED)
        random_offsets = rng.integers(0, days_span, size=n_missing)
        df.loc[df["receipt_date"].isna(), "receipt_date"] = (
            DEFAULT_START_DATE + pd.to_timedelta(random_offsets, unit="D")
        )

    # --- Referential integrity enforcement ---
    valid_branches = set(machine_df["branch_id"]).union(set())
    before = len(df)
    df = df[df["branch_id"].isin(valid_branches) | df["branch_id"].isin(machine_df["branch_id"])]
    df = df[df["machine_id"].notna() & df["machine_id"].isin(machine_df["machine_id"])]
    dropped = before - len(df)
    if dropped:
        logger.warning(
            "Dropped %d job_history record(s) with branch_id/machine_id not found "
            "in the reference masters.", dropped,
        )

    df = df.reset_index(drop=True)
    logger.info("Loaded job_history.csv with %d usable, referentially-valid job records.", len(df))
    if len(df) == 0:
        raise ValueError("No job_history records remain after referential-integrity filtering.")
    return df


def enforce_branch_referential_integrity(job_df: pd.DataFrame, branch_df: pd.DataFrame) -> pd.DataFrame:
    valid_branch_ids = set(branch_df["branch_id"])
    before = len(job_df)
    job_df = job_df[job_df["branch_id"].isin(valid_branch_ids)].reset_index(drop=True)
    dropped = before - len(job_df)
    if dropped:
        logger.warning(
            "Dropped %d job_history record(s) whose branch_id is not present in branch_master.csv.",
            dropped,
        )
    if len(job_df) == 0:
        raise ValueError("No job_history records remain after branch_master referential-integrity filtering.")
    return job_df


# --------------------------------------------------------------------------- #
# Component Catalog
# --------------------------------------------------------------------------- #

def build_component_id_map() -> dict:
    """Assigns a stable component_id to every (category, component_name) pair."""
    id_map = {}
    for category, items in COMPONENT_CATALOG.items():
        code = CATEGORY_CODE[category]
        for seq, (name, _is_pm) in enumerate(items, start=1):
            id_map[(category, name)] = f"CMP-{code}-{seq:03d}"
    return id_map


def uom_for_component(name: str) -> str:
    lname = name.lower()
    if "oil" in lname or "fluid" in lname or "coolant" in lname:
        return "LTR"
    if "kit" in lname or "set" in lname or "assembly" in lname:
        return "SET"
    return "EA"


# --------------------------------------------------------------------------- #
# Draw-Level Attribute Preparation
# --------------------------------------------------------------------------- #

def prepare_draw_pool(job_df: pd.DataFrame, machine_df: pd.DataFrame) -> dict:
    """
    Joins job_history with machine_master and returns a dict of aligned numpy
    arrays -- one entry per job record -- used as the sampling pool for
    consumption-record generation.
    """
    machine_lookup = machine_df.set_index("machine_id")
    merged = job_df.join(
        machine_lookup[["machine_type", "machine_family", "machine_age_years", "smu_hours"]],
        on="machine_id", how="left", rsuffix="_mach",
    )

    merged["machine_age_years"] = merged["machine_age_years"].fillna(merged["machine_age_years"].median())
    merged["smu_hours"] = merged["smu_hours"].fillna(merged["smu_hours"].median())

    smu_receipt = pd.to_numeric(merged["smu_hours_at_receipt"], errors="coerce")
    merged["smu_hours_at_receipt_clean"] = smu_receipt.fillna(merged["smu_hours"])

    job_type_norm = merged["job_type"].str.strip().str.title()
    job_type_norm = job_type_norm.where(
        job_type_norm.isin(["Pm", "Breakdown", "Overhaul", "Inspection"]), "Breakdown"
    ).replace({"Pm": "PM"})

    overhaul_flag_norm = merged["overhaul_flag"].str.strip().str.upper().isin(["Y", "YES", "TRUE", "1"])
    overhaul_flag_norm = overhaul_flag_norm | (job_type_norm == "Overhaul")

    failure_code_norm = merged["failure_code"].str.strip().str.upper()
    severity_norm = merged["failure_severity"].str.strip().str.title()
    severity_norm = severity_norm.where(severity_norm.isin(list(SEVERITY_MULTIPLIER)), "Medium")

    category_hint_norm = merged["component_category"].str.strip().str.title()
    category_hint_norm = category_hint_norm.where(category_hint_norm.isin(CATEGORIES), "")

    receipt_date = pd.to_datetime(merged["receipt_date"], errors="coerce")
    receipt_date = receipt_date.fillna(DEFAULT_START_DATE)

    return {
        "job_id": merged["job_id"].to_numpy(),
        "branch_id": merged["branch_id"].to_numpy(),
        "machine_id": merged["machine_id"].to_numpy(),
        "machine_type": merged["machine_type"].fillna("General").to_numpy(),
        "machine_family": merged["machine_family"].fillna("General").to_numpy(),
        "machine_age_years": merged["machine_age_years"].to_numpy(dtype=float),
        "smu_hours_at_receipt": merged["smu_hours_at_receipt_clean"].to_numpy(dtype=float),
        "job_type": job_type_norm.to_numpy(),
        "overhaul_flag": overhaul_flag_norm.to_numpy(),
        "failure_code": failure_code_norm.to_numpy(),
        "failure_severity": severity_norm.to_numpy(),
        "category_hint": category_hint_norm.to_numpy(),
        "receipt_date": receipt_date.to_numpy(),
        "month": receipt_date.dt.month.to_numpy(),
    }


# --------------------------------------------------------------------------- #
# Vectorized Generation
# --------------------------------------------------------------------------- #

def compute_category_weight_matrix(pool: dict, n_draws: int, draw_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Builds an (n_draws x n_categories) weight matrix combining base category
    mix, failure-code signal, machine-type/family keyword signal, seasonal
    signal, and the job_history component_category hint.
    """
    w = np.tile(BASE_CATEGORY_WEIGHTS, (n_draws, 1)).astype(float)
    cat_index = {c: i for i, c in enumerate(CATEGORIES)}

    failure_codes = pool["failure_code"][draw_idx]
    for prefix, category in FAILURE_PREFIX_TO_CATEGORY.items():
        mask = np.char.startswith(failure_codes.astype(str), prefix)
        w[mask, cat_index[category]] *= 3.0

    machine_text = np.char.add(
        pool["machine_type"][draw_idx].astype(str), pool["machine_family"][draw_idx].astype(str)
    )
    machine_text_lower = np.char.lower(machine_text)
    hydraulic_mask = np.char.find(machine_text_lower, "hydraulic") >= 0
    w[hydraulic_mask, cat_index["Hydraulic"]] *= 1.6
    engine_mask = np.char.find(machine_text_lower, "engine") >= 0
    w[engine_mask, cat_index["Engine"]] *= 1.4

    months = pool["month"][draw_idx]
    monsoon_mask = np.isin(months, list(MONSOON_MONTHS))
    w[monsoon_mask, cat_index["Hydraulic"]] *= 1.4
    summer_mask = np.isin(months, list(SUMMER_MONTHS))
    w[summer_mask, cat_index["Cooling System"]] *= 1.5

    hints = pool["category_hint"][draw_idx]
    for category, idx in cat_index.items():
        hint_mask = hints == category
        w[hint_mask, idx] *= 2.5

    w = w / w.sum(axis=1, keepdims=True)
    return w


def weighted_category_choice(weight_matrix: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized weighted-random category selection given a per-row probability matrix."""
    cum = np.cumsum(weight_matrix, axis=1)
    r = rng.random(size=(weight_matrix.shape[0], 1))
    category_idx = (cum < r).sum(axis=1)
    category_idx = np.clip(category_idx, 0, weight_matrix.shape[1] - 1)
    return category_idx


def compute_num_records(pool: dict, draw_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized number-of-consumption-records assignment per drawn job."""
    n = len(draw_idx)
    job_type = pool["job_type"][draw_idx]
    months = pool["month"][draw_idx]

    counts = np.ones(n, dtype=int)

    pm_mask = job_type == "PM"
    counts[pm_mask] = rng.integers(1, 4, size=pm_mask.sum())

    breakdown_mask = job_type == "Breakdown"
    counts[breakdown_mask] = rng.integers(1, 4, size=breakdown_mask.sum())

    overhaul_mask = job_type == "Overhaul"
    counts[overhaul_mask] = rng.integers(4, 9, size=overhaul_mask.sum())

    inspection_mask = job_type == "Inspection"
    inspection_zero = rng.random(size=inspection_mask.sum()) < 0.2
    inspection_counts = np.ones(inspection_mask.sum(), dtype=int)
    inspection_counts[inspection_zero] = 0
    counts[inspection_mask] = inspection_counts

    quarter_end_boost = np.isin(months, list(QUARTER_END_MONTHS)) & pm_mask
    counts[quarter_end_boost] += (rng.random(size=quarter_end_boost.sum()) < 0.3).astype(int)

    year_end_boost = np.isin(months, list(YEAR_END_MONTHS)) & overhaul_mask
    counts[year_end_boost] += (rng.random(size=year_end_boost.sum()) < 0.4).astype(int)

    return counts


def generate_clean_records(pool: dict, target: int, rng: np.random.Generator) -> pd.DataFrame:
    """
    Draws job records (with replacement) from the pool and expands them into
    row-level component consumption records until approximately `target`
    rows have been generated, using fully vectorized numpy operations.
    """
    n_jobs = len(pool["job_id"])
    id_map = build_component_id_map()
    cat_index = {c: i for i, c in enumerate(CATEGORIES)}

    chunks: list[pd.DataFrame] = []
    total_rows = 0
    batch_draws = max(int(target / 2.5), 1000)

    while total_rows < target:
        draw_idx = rng.integers(0, n_jobs, size=batch_draws)
        counts = compute_num_records(pool, draw_idx, rng)
        counts = np.maximum(counts, 0)

        row_job_idx = np.repeat(draw_idx, counts)
        n_rows = len(row_job_idx)
        if n_rows == 0:
            continue

        # --- Category assignment (vectorized) ---
        weight_matrix = compute_category_weight_matrix(pool, len(draw_idx), draw_idx, rng)
        row_weight_matrix = weight_matrix[np.repeat(np.arange(len(draw_idx)), counts)]
        category_idx = weighted_category_choice(row_weight_matrix, rng)
        category_names = np.array(CATEGORIES)[category_idx]

        # --- Row-level gathered attributes ---
        job_id = pool["job_id"][row_job_idx]
        branch_id = pool["branch_id"][row_job_idx]
        machine_id = pool["machine_id"][row_job_idx]
        machine_type = pool["machine_type"][row_job_idx]
        machine_age = pool["machine_age_years"][row_job_idx]
        smu_hours = pool["smu_hours_at_receipt"][row_job_idx]
        job_type = pool["job_type"][row_job_idx]
        overhaul_flag = pool["overhaul_flag"][row_job_idx]
        failure_code = pool["failure_code"][row_job_idx]
        failure_severity = pool["failure_severity"][row_job_idx]
        receipt_date = pool["receipt_date"][row_job_idx]

        # --- Component name selection (loop over 7 categories only) ---
        component_name = np.empty(n_rows, dtype=object)
        component_id = np.empty(n_rows, dtype=object)
        for category in CATEGORIES:
            mask = category_names == category
            if not mask.any():
                continue
            items = COMPONENT_CATALOG[category]
            names = np.array([n for n, _ in items])
            is_pm = np.array([p for _, p in items])

            pm_job_mask = mask & (job_type == "PM")
            other_mask = mask & ~pm_job_mask

            if pm_job_mask.any():
                pm_weights = np.where(is_pm, 3.0, 1.0)
                pm_weights = pm_weights / pm_weights.sum()
                chosen = rng.choice(names, size=pm_job_mask.sum(), p=pm_weights)
                component_name[pm_job_mask] = chosen

            if other_mask.any():
                chosen = rng.choice(names, size=other_mask.sum())
                component_name[other_mask] = chosen

            for name in names:
                item_mask = mask & (component_name == name)
                component_id[item_mask] = id_map[(category, name)]

        uom = np.array([uom_for_component(n) for n in component_name])

        # --- Quantity computation (vectorized) ---
        low = np.array([JOB_TYPE_QTY_RANGE[jt][0] for jt in job_type], dtype=float)
        high = np.array([JOB_TYPE_QTY_RANGE[jt][1] for jt in job_type], dtype=float)
        base_qty = rng.uniform(low, np.maximum(high, low + 1e-6))

        severity_mult = np.array([SEVERITY_MULTIPLIER.get(s, 1.0) for s in failure_severity])
        age_factor = 1.0 + (machine_age / 25.0)
        smu_factor = 1.0 + (smu_hours / 50_000.0)

        qty = base_qty * severity_mult * age_factor * smu_factor
        qty = np.clip(np.round(qty), 0, high * 2.0).astype(int)

        # --- Consumption date (receipt date + small random offset) ---
        offset_days = rng.integers(0, 4, size=n_rows)
        consumption_date = pd.to_datetime(receipt_date) + pd.to_timedelta(offset_days, unit="D")

        chunk = pd.DataFrame({
            "job_id": job_id,
            "branch_id": branch_id,
            "machine_id": machine_id,
            "machine_type": machine_type,
            "component_id": component_id,
            "component_name": component_name,
            "component_category": category_names,
            "qty_consumed": qty,
            "uom": uom,
            "job_type": job_type,
            "overhaul_flag": np.where(overhaul_flag, "Y", "N"),
            "machine_age_years": np.round(machine_age, 2),
            "smu_hours_at_receipt": np.round(smu_hours, 1),
            "failure_code": failure_code,
            "failure_severity": failure_severity,
            "consumption_date": consumption_date,
        })
        chunks.append(chunk)
        total_rows += n_rows

    df = pd.concat(chunks, ignore_index=True)
    if len(df) > target:
        df = df.sample(n=target, random_state=int(rng.integers(0, 1_000_000))).reset_index(drop=True)

    df["month"] = df["consumption_date"].dt.month
    df["quarter"] = df["consumption_date"].dt.quarter
    df["year"] = df["consumption_date"].dt.year
    df["consumption_id"] = [f"CC{i:08d}" for i in range(len(df))]

    ordered_cols = [
        "consumption_id", "job_id", "branch_id", "machine_id", "machine_type",
        "component_id", "component_name", "component_category", "qty_consumed", "uom",
        "job_type", "overhaul_flag", "machine_age_years", "smu_hours_at_receipt",
        "failure_code", "failure_severity", "consumption_date", "month", "quarter", "year",
    ]
    return df[ordered_cols]


# --------------------------------------------------------------------------- #
# Bronze-Layer Data Quality Noise
# --------------------------------------------------------------------------- #

def format_mixed_dates(dates: pd.Series, rng: np.random.Generator) -> pd.Series:
    fmt_choices = rng.choice(len(DATE_FORMATS), size=len(dates))

    def fmt(dt, choice_idx):
        if pd.isna(dt):
            return ""
        return dt.strftime(DATE_FORMATS[choice_idx])

    return pd.Series(
        [fmt(dt, idx) for dt, idx in zip(dates, fmt_choices)],
        index=dates.index,
    )


def inject_dq_noise(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """
    Layers Bronze-layer data-quality issues onto the clean dataset. Never
    touches job_id, branch_id, machine_id, or consumption_id individually
    (beyond whole-row duplication) so referential integrity to the master
    files is preserved.
    """
    df = df.copy()
    n = len(df)

    # --- Missing / NULL-like tokens in descriptive text columns ---
    text_cols = ["machine_type", "component_name", "component_category", "failure_code",
                 "failure_severity", "uom"]
    for col in text_cols:
        frac = 0.01
        idx = rng.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = rng.choice(NULL_TOKENS, size=len(idx))

    # --- Whitespace issues ---
    for col in text_cols:
        frac = 0.015
        idx = rng.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = df.loc[idx, col].astype(str).map(lambda v: f"  {v}   ")

    # --- Mixed casing ---
    for col in ["component_name", "component_category", "machine_type"]:
        frac = 0.02
        idx = rng.choice(n, size=int(n * frac), replace=False)
        choice = rng.integers(0, 2, size=len(idx))
        df.loc[idx, col] = [
            v.upper() if c == 0 else v.lower()
            for v, c in zip(df.loc[idx, col].astype(str), choice)
        ]

    # --- Typographical errors (adjacent char swap) ---
    def introduce_typo(value: str) -> str:
        value = str(value)
        if len(value) < 4:
            return value
        pos = rng.integers(1, len(value) - 2)
        chars = list(value)
        chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
        return "".join(chars)

    for col in ["component_name", "component_category"]:
        frac = 0.01
        idx = rng.choice(n, size=int(n * frac), replace=False)
        df.loc[idx, col] = df.loc[idx, col].map(introduce_typo)

    # --- Special characters ---
    special_chars = ["#", "@", "*", "%", "!!"]
    frac = 0.005
    idx = rng.choice(n, size=int(n * frac), replace=False)
    df.loc[idx, "component_name"] = df.loc[idx, "component_name"].astype(str) + rng.choice(
        special_chars, size=len(idx)
    )

    # --- Invalid categorical / UOM values ---
    frac = 0.004
    idx = rng.choice(n, size=int(n * frac), replace=False)
    df.loc[idx, "component_category"] = rng.choice(INVALID_CATEGORY_TOKENS, size=len(idx))

    frac = 0.004
    idx = rng.choice(n, size=int(n * frac), replace=False)
    df.loc[idx, "uom"] = rng.choice(INVALID_UOM_TOKENS, size=len(idx))

    # --- Invalid quantities: negative and unrealistically large ---
    frac = 0.003
    idx = rng.choice(n, size=int(n * frac), replace=False)
    df.loc[idx, "qty_consumed"] = -(df.loc[idx, "qty_consumed"].abs() + 1)

    frac = 0.002
    idx = rng.choice(n, size=int(n * frac), replace=False)
    df.loc[idx, "qty_consumed"] = df.loc[idx, "qty_consumed"] * rng.integers(50, 200, size=len(idx))

    # --- Business-rule violations (small %): e.g. PM job with heavy-overhaul quantity ---
    frac = 0.002
    idx = rng.choice(n, size=int(n * frac), replace=False)
    df.loc[idx, "qty_consumed"] = rng.integers(100, 300, size=len(idx))

    # --- Mixed date formats on consumption_date ---
    consumption_dates = pd.to_datetime(df["consumption_date"], errors="coerce")
    df["consumption_date"] = format_mixed_dates(consumption_dates, rng)

    # --- Exact duplicate rows ---
    dup_frac = 0.005
    dup_idx = rng.choice(n, size=int(n * dup_frac), replace=False)
    exact_dupes = df.iloc[dup_idx].copy()

    # --- Near-duplicate rows (minor qty drift, same keys) ---
    near_dup_frac = 0.005
    near_dup_idx = rng.choice(n, size=int(n * near_dup_frac), replace=False)
    near_dupes = df.iloc[near_dup_idx].copy()
    jitter = rng.integers(-1, 2, size=len(near_dupes))
    numeric_qty = pd.to_numeric(near_dupes["qty_consumed"], errors="coerce").fillna(0)
    near_dupes["qty_consumed"] = (numeric_qty + jitter).clip(lower=0).astype(int)

    combined = pd.concat([df, exact_dupes, near_dupes], ignore_index=True)
    combined = combined.sample(
        frac=1.0, random_state=int(rng.integers(0, 1_000_000))
    ).reset_index(drop=True)

    logger.info(
        "Injected DQ noise: %d exact duplicates, %d near-duplicates added (total rows now %d).",
        len(exact_dupes), len(near_dupes), len(combined),
    )
    return combined


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def validate_referential_integrity(
    df: pd.DataFrame, branch_df: pd.DataFrame, machine_df: pd.DataFrame, job_df: pd.DataFrame
) -> None:
    """
    Confirms every job_id/branch_id/machine_id appearing in the generated
    output can be traced back to its respective master file. This check runs
    on the un-noised generation pool identifiers, since ID columns are never
    corrupted during noise injection.
    """
    valid_job_ids = set(job_df["job_id"])
    valid_branch_ids = set(branch_df["branch_id"])
    valid_machine_ids = set(machine_df["machine_id"])

    bad_jobs = set(df["job_id"].unique()) - valid_job_ids
    bad_branches = set(df["branch_id"].unique()) - valid_branch_ids
    bad_machines = set(df["machine_id"].unique()) - valid_machine_ids

    if bad_jobs or bad_branches or bad_machines:
        raise AssertionError(
            f"Referential integrity violation -- unknown job_id: {len(bad_jobs)}, "
            f"unknown branch_id: {len(bad_branches)}, unknown machine_id: {len(bad_machines)}"
        )
    logger.info("Validation passed: all job_id/branch_id/machine_id values trace back to their master files.")


# --------------------------------------------------------------------------- #
# Main Orchestration
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic Component Consumption dataset.")
    parser.add_argument("--branch-master", type=Path, default=Path("branch_master.csv"))
    parser.add_argument("--machine-master", type=Path, default=Path("machine_master.csv"))
    parser.add_argument("--job-history", type=Path, default=Path("job_history.csv"))
    parser.add_argument("--output", type=Path, default=Path("component_consumption.csv"))
    parser.add_argument("--target-records", type=int, default=TARGET_TOTAL_RECORDS)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = args.output
    rng = np.random.default_rng(args.seed)

    try:
        branch_df = load_branch_master(args.branch_master)
        machine_df = load_machine_master(args.machine_master)
        job_df = load_job_history(args.job_history, machine_df)
        job_df = enforce_branch_referential_integrity(job_df, branch_df)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Input validation failed: %s", exc)
        return 1

    pool = prepare_draw_pool(job_df, machine_df)

    clean_target = min(int(args.target_records * 0.985), max(args.target_records - 1, 1))
    clean_df = generate_clean_records(pool, clean_target, rng)

    try:
        validate_referential_integrity(clean_df, branch_df, machine_df, job_df)
    except AssertionError as exc:
        logger.error("Referential integrity validation failed: %s", exc)
        return 1

    noisy_df = inject_dq_noise(clean_df, rng)

    noisy_df.to_csv(output_path, index=False, header=True, encoding="utf-8")
    logger.info("Component consumption dataset written to: %s (%d rows).", output_path, len(noisy_df))

    return 0


if __name__ == "__main__":
    sys.exit(main())