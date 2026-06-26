"""
==============================================================================
Machine Master Data Generator
==============================================================================
Module      : generate_machine_master.py
Purpose     : Generates a synthetic, production-style Machine Master dataset
              for a heavy equipment overhaul & workshop operations company.
              Feeds the Asset/Machine dimension for the Workload Forecasting
              Model use case (machine usage/age drives service workload).
 
Reproducible: Yes -- fixed random seed (42) across random, NumPy, and Faker.
 
Design Notes
------------
- 5000 machines across 5 families (Excavator, Dozer, Wheel Loader,
  Motor Grader, Dump Truck), each with realistic CAT-style model names.
- machine_age_years in [0, 15]; manufacture_year derived from age relative
  to current year (so the two columns stay internally consistent).
- usage_intensity (hours/day) in [2, 20], sampled per-machine and held
  fixed -- represents the machine's typical daily operating intensity.
- current_smu_hours in [100, 50000], generated as:
      current_smu_hours = age_years * 365 * usage_intensity * utilization_factor
  then clipped to bounds. This directly enforces "older machines have
  higher SMU hours" as a structural relationship (not just correlation),
  since SMU is literally built from age * daily usage, with a realistic
  utilization_factor (<1.0) to account for downtime/non-operating days.
- Every machine is assigned a customer_id pulled from customer_master.csv
  if present (preferred -- keeps referential integrity with the real
  Customer Master); otherwise falls back to a self-generated pool of
  synthetic customer IDs so this script can still run standalone.
- warranty_status is derived from machine_age_years (new machines are
  more likely "Active"; rule: typical OEM warranty is ~1-3 years), with
  controlled randomness so it isn't a hard cutoff.
- All randomness is seeded for full reproducibility.
- Schema is explicitly typed and validated before export.
==============================================================================
"""
 
import os
import random
import logging
from datetime import datetime
 
import numpy as np
import pandas as pd
 
# ------------------------------------------------------------------------
# Logging setup
# ------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("machine_master_generator")
 
# ------------------------------------------------------------------------
# Global configuration / constants
# ------------------------------------------------------------------------
RANDOM_SEED = 42
OUTPUT_PATH = "machine_master.csv"
CUSTOMER_MASTER_PATH = "customer_master.csv"
NUM_MACHINES = 5000
NUM_FALLBACK_CUSTOMERS = 1000  # used only if customer_master.csv is not found
 
CURRENT_YEAR = datetime.today().year
 
MACHINE_AGE_MIN, MACHINE_AGE_MAX = 0, 15
SMU_HOURS_MIN, SMU_HOURS_MAX = 100, 50000
USAGE_INTENSITY_MIN, USAGE_INTENSITY_MAX = 2.0, 20.0
 
WARRANTY_STATUSES = ["Active", "Expired"]
 
MACHINE_FAMILIES = ["Excavator", "Dozer", "Wheel Loader", "Motor Grader", "Dump Truck"]
 
# Realistic CAT-style model lineup per family. machine_model is sampled
# from the family-appropriate list so model and family stay consistent.
MACHINE_MODELS_BY_FAMILY = {
    "Excavator": ["CAT 320", "CAT 336", "CAT 312", "CAT 349", "CAT 374"],
    "Dozer": ["CAT D8T", "CAT D6T", "CAT D9T", "CAT D5K2", "CAT D11T"],
    "Wheel Loader": ["CAT 950GC", "CAT 966M", "CAT 980M", "CAT 938M", "CAT 924K"],
    "Motor Grader": ["CAT 140K", "CAT 120K2", "CAT 160M", "CAT 130M", "CAT 150K"],
    "Dump Truck": ["CAT 745", "CAT 773", "CAT 777", "CAT 730C2", "CAT 740GC"],
}
 
# Fleet composition weights (Excavators and Dump Trucks are typically the
# most numerous asset classes in a heavy-equipment fleet; Motor Graders
# the least, reflecting real-world fleet mix).
FAMILY_WEIGHTS = {
    "Excavator": 0.30,
    "Dump Truck": 0.25,
    "Wheel Loader": 0.20,
    "Dozer": 0.15,
    "Motor Grader": 0.10,
}
 
 
def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Seeds random and NumPy for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    logger.info("Global random seed set to %s (random, numpy)", seed)
 
 
def load_customer_ids() -> list[str]:
    """
    Loads valid customer_id values from customer_master.csv if it exists
    in the working directory (preferred -- preserves referential integrity
    with the real Customer Master dataset). If not found, generates a
    fallback pool of synthetic customer IDs (C00001..C0{N}) so this script
    remains independently runnable.
    """
    if os.path.exists(CUSTOMER_MASTER_PATH):
        customer_df = pd.read_csv(CUSTOMER_MASTER_PATH, usecols=["customer_id"])
        customer_ids = customer_df["customer_id"].dropna().unique().tolist()
        if len(customer_ids) == 0:
            raise ValueError(f"{CUSTOMER_MASTER_PATH} contains no valid customer_id values.")
        logger.info("Loaded %d customer_id values from %s.",
                    len(customer_ids), CUSTOMER_MASTER_PATH)
        return customer_ids
 
    logger.warning(
        "%s not found. Falling back to %d synthetic customer_id values "
        "(C00001..C%05d). Run generate_customer_master.py first for "
        "referential integrity with the real Customer Master.",
        CUSTOMER_MASTER_PATH, NUM_FALLBACK_CUSTOMERS, NUM_FALLBACK_CUSTOMERS,
    )
    return [f"C{i + 1:05d}" for i in range(NUM_FALLBACK_CUSTOMERS)]
 
 
def generate_machine_serial_no(index: int, family: str) -> str:
    """
    Generates a unique machine_serial_no using a family-prefix + zero-padded
    sequence convention, e.g. EXC0000001, DOZ0000002, mirroring real OEM
    serial-number style identifiers.
    """
    family_prefix_map = {
        "Excavator": "EXC",
        "Dozer": "DOZ",
        "Wheel Loader": "WLD",
        "Motor Grader": "MGR",
        "Dump Truck": "DPT",
    }
    prefix = family_prefix_map[family]
    return f"{prefix}{index:07d}"
 
 
def generate_machine_age_years() -> int:
    """
    Samples machine_age_years in [0, 15]. Weighted slightly toward younger
    machines (realistic fleet age pyramid: more recent purchases than very
    old machines still in service), using a triangular distribution peaked
    near age 5.
    """
    raw = np.random.triangular(left=MACHINE_AGE_MIN, mode=5, right=MACHINE_AGE_MAX)
    return int(round(np.clip(raw, MACHINE_AGE_MIN, MACHINE_AGE_MAX)))
 
 
def generate_usage_intensity() -> float:
    """
    Samples usage_intensity (hours/day) in [2, 20] using a normal
    distribution centered around a typical ~10 hrs/day operating profile,
    clipped to bounds for realistic spread without extreme outliers
    dominating.
    """
    raw = np.random.normal(loc=10.0, scale=4.0)
    return round(float(np.clip(raw, USAGE_INTENSITY_MIN, USAGE_INTENSITY_MAX)), 2)
 
 
def generate_current_smu_hours(machine_age_years: int, usage_intensity: float) -> int:
    """
    Generates current_smu_hours such that older machines structurally have
    higher SMU hours:
        smu_hours = age_years * 365 * usage_intensity * utilization_factor
    utilization_factor (~0.45-0.75) accounts for non-operating days
    (maintenance downtime, seasonal idling, weather, etc.) so machines
    don't run every single day at full usage_intensity.
    For age_years == 0 (brand-new machine), a small positive SMU floor is
    used (commissioning/test hours) rather than zero.
    """
    utilization_factor = np.random.uniform(0.45, 0.75)
 
    if machine_age_years == 0:
        # Brand-new machine: only commissioning/early break-in hours.
        raw_smu = usage_intensity * np.random.uniform(5, 60)
    else:
        raw_smu = machine_age_years * 365 * usage_intensity * utilization_factor
 
    smu_hours = int(np.clip(round(raw_smu), SMU_HOURS_MIN, SMU_HOURS_MAX))
    return smu_hours
 
 
def generate_warranty_status(machine_age_years: int) -> str:
    """
    Derives warranty_status from machine_age_years using a probabilistic
    rule (typical OEM warranty horizon ~1-3 years), rather than a hard
    cutoff, so the boundary has realistic noise (extended warranties,
    early claims/voids, etc.):
        age 0-1 years  -> 95% Active
        age 2 years    -> 60% Active
        age 3 years    -> 20% Active
        age 4+ years   -> 3% Active
    """
    if machine_age_years <= 1:
        p_active = 0.95
    elif machine_age_years == 2:
        p_active = 0.60
    elif machine_age_years == 3:
        p_active = 0.20
    else:
        p_active = 0.03
 
    return "Active" if np.random.random() < p_active else "Expired"
 
 
def build_machine_master_dataframe() -> pd.DataFrame:
    """Builds the full 5000-row Machine Master DataFrame."""
    set_global_seed(RANDOM_SEED)
 
    customer_ids = load_customer_ids()
 
    families = list(FAMILY_WEIGHTS.keys())
    weights = list(FAMILY_WEIGHTS.values())
    assigned_families = np.random.choice(families, size=NUM_MACHINES, p=weights)
 
    # Sample customer_id per machine (with replacement -- a customer can
    # own multiple machines, which is realistic for fleet operators).
    assigned_customers = np.random.choice(customer_ids, size=NUM_MACHINES, replace=True)
 
    records = []
    for i in range(NUM_MACHINES):
        family = assigned_families[i]
        machine_serial_no = generate_machine_serial_no(i + 1, family)
        machine_model = random.choice(MACHINE_MODELS_BY_FAMILY[family])
 
        machine_age_years = generate_machine_age_years()
        manufacture_year = CURRENT_YEAR - machine_age_years
 
        usage_intensity = generate_usage_intensity()
        current_smu_hours = generate_current_smu_hours(machine_age_years, usage_intensity)
        warranty_status = generate_warranty_status(machine_age_years)
 
        records.append(
            {
                "machine_serial_no": machine_serial_no,
                "machine_model": machine_model,
                "machine_family": family,
                "manufacture_year": manufacture_year,
                "machine_age_years": machine_age_years,
                "customer_id": assigned_customers[i],
                "current_smu_hours": current_smu_hours,
                "usage_intensity": usage_intensity,
                "warranty_status": warranty_status,
            }
        )
 
    column_order = [
        "machine_serial_no",
        "machine_model",
        "machine_family",
        "manufacture_year",
        "machine_age_years",
        "customer_id",
        "current_smu_hours",
        "usage_intensity",
        "warranty_status",
    ]
    df = pd.DataFrame(records, columns=column_order)
    logger.info("Generated %d machine records across %d families.",
                len(df), len(MACHINE_FAMILIES))
    return df
 
 
def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Explicitly casts each column to its production schema dtype."""
    dtype_map = {
        "machine_serial_no": "string",
        "machine_model": "string",
        "machine_family": "string",
        "manufacture_year": "int64",
        "machine_age_years": "int64",
        "customer_id": "string",
        "current_smu_hours": "int64",
        "usage_intensity": "float64",
        "warranty_status": "string",
    }
    for col, dtype in dtype_map.items():
        df[col] = df[col].astype(dtype)
    return df
 
 
def validate_machine_master(df: pd.DataFrame, valid_customer_ids: list[str]) -> None:
    """Runs data-quality assertions against business rules before export."""
    errors = []
 
    if len(df) != NUM_MACHINES:
        errors.append(f"Expected exactly {NUM_MACHINES} machine records, found {len(df)}.")
 
    if df["machine_serial_no"].duplicated().any():
        errors.append("Duplicate machine_serial_no values detected.")
 
    if not df["machine_family"].isin(MACHINE_FAMILIES).all():
        errors.append(f"machine_family contains values outside {MACHINE_FAMILIES}.")
 
    # --- machine_model must be valid for its family ---
    invalid_model_rows = df[
        ~df.apply(lambda r: r["machine_model"] in MACHINE_MODELS_BY_FAMILY[r["machine_family"]], axis=1)
    ]
    if len(invalid_model_rows) > 0:
        errors.append(
            f"{len(invalid_model_rows)} rows have machine_model inconsistent with machine_family."
        )
 
    if not df["machine_age_years"].between(MACHINE_AGE_MIN, MACHINE_AGE_MAX).all():
        errors.append(f"machine_age_years out of bounds [{MACHINE_AGE_MIN}, {MACHINE_AGE_MAX}].")
 
    if not df["current_smu_hours"].between(SMU_HOURS_MIN, SMU_HOURS_MAX).all():
        errors.append(f"current_smu_hours out of bounds [{SMU_HOURS_MIN}, {SMU_HOURS_MAX}].")
 
    if not df["usage_intensity"].between(USAGE_INTENSITY_MIN, USAGE_INTENSITY_MAX).all():
        errors.append(f"usage_intensity out of bounds [{USAGE_INTENSITY_MIN}, {USAGE_INTENSITY_MAX}].")
 
    if not df["warranty_status"].isin(WARRANTY_STATUSES).all():
        errors.append(f"warranty_status contains values outside {WARRANTY_STATUSES}.")
 
    # --- manufacture_year / machine_age_years consistency ---
    expected_age = CURRENT_YEAR - df["manufacture_year"]
    if not (expected_age == df["machine_age_years"]).all():
        errors.append("machine_age_years is inconsistent with manufacture_year (current_year - manufacture_year).")
 
    if (df["manufacture_year"] > CURRENT_YEAR).any():
        errors.append("manufacture_year contains future years.")
 
    # --- Referential integrity: every customer_id must exist in the loaded pool ---
    invalid_customers = set(df["customer_id"]) - set(valid_customer_ids)
    if invalid_customers:
        errors.append(
            f"{len(invalid_customers)} customer_id value(s) not found in customer pool "
            f"(referential integrity violation): {list(invalid_customers)[:5]} ..."
        )
 
    if df["customer_id"].isna().any():
        errors.append("customer_id contains null values -- every machine must belong to a customer.")
 
    # --- Business rule: older machines have higher SMU hours (correlation check) ---
    corr = df["machine_age_years"].corr(df["current_smu_hours"])
    if corr < 0.5:
        errors.append(
            f"current_smu_hours does not show expected positive correlation with "
            f"machine_age_years (correlation={corr:.3f}, expected >= 0.5)."
        )
 
    # --- Monotonic check: mean SMU hours should increase with age bucket ---
    age_bucket_means = df.groupby("machine_age_years")["current_smu_hours"].mean().sort_index()
    if len(age_bucket_means) > 1:
        diffs = age_bucket_means.diff().dropna()
        pct_increasing = (diffs >= 0).mean()
        if pct_increasing < 0.7:
            errors.append(
                f"Mean current_smu_hours is not consistently increasing with "
                f"machine_age_years across age buckets (only {pct_increasing:.0%} of "
                f"consecutive buckets increase; expected >= 70%)."
            )
 
    if errors:
        for err in errors:
            logger.error("VALIDATION FAILED: %s", err)
        raise ValueError(
            f"Machine Master validation failed with {len(errors)} error(s). "
            f"See log output above."
        )
 
    logger.info("All validation checks passed (%d rows, %d columns).",
                df.shape[0], df.shape[1])
 
 
def export_to_csv(df: pd.DataFrame, output_path: str = OUTPUT_PATH) -> None:
    """Exports the validated DataFrame to CSV (index=False)."""
    df.to_csv(output_path, index=False)
    logger.info("Machine Master dataset exported -> %s", output_path)
 
 
def print_summary(df: pd.DataFrame) -> None:
    """Prints a quick distribution summary for sanity-checking the output."""
    print("\nMachine count per family:")
    print(df["machine_family"].value_counts().to_string())
 
    print("\nWarranty status breakdown:")
    print(df["warranty_status"].value_counts().to_string())
 
    print("\nMean current_smu_hours by machine_age_years (first 10 ages):")
    print(df.groupby("machine_age_years")["current_smu_hours"].mean().round(0).head(10).to_string())
 
    print("\nmachine_age_years vs current_smu_hours correlation: {:.3f}".format(
        df["machine_age_years"].corr(df["current_smu_hours"])
    ))
 
    print("\nUnique customers with machines: {} / {} total machines".format(
        df["customer_id"].nunique(), len(df)
    ))
 
 
def main() -> pd.DataFrame:
    logger.info("=== Machine Master Generation Started ===")
    customer_ids = load_customer_ids()
    df = build_machine_master_dataframe()
    df = enforce_dtypes(df)
    validate_machine_master(df, customer_ids)
    export_to_csv(df, OUTPUT_PATH)
    logger.info("=== Machine Master Generation Completed Successfully ===")
    return df
 
 
if __name__ == "__main__":
    final_df = main()
    print("\nPreview of generated Machine Master dataset (first 5 rows):\n")
    print(final_df.head(5).to_string(index=False))
    print_summary(final_df)