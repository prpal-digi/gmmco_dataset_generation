"""
==============================================================================
Technician Master Data Generator
==============================================================================
Module      : generate_technician_master.py
Purpose     : Generates a synthetic, production-style Technician Master
              dataset for a heavy equipment overhaul & workshop operations
              company. Feeds the Technician/Workforce dimension for the
              Workload Forecasting Model use case (technician capacity and
              skill-mix drive achievable service throughput per branch).

Reproducible: Yes -- fixed random seed (42) across random and NumPy.

Design Notes
------------
- 500 technicians distributed across valid branches loaded from
  branch_master.csv (referential integrity with the Branch Master). Falls
  back to a synthetic pool of branch IDs if that file isn't present, so
  this script remains independently runnable.
- experience_years in years, sampled first; certification_level is then
  derived FROM experience (not assigned independently), enforcing the
  business rules structurally rather than statistically:
      Master Technician  -> experience_years > 10  (strictly)
      CAT Certified       -> experience_years > 5   (strictly)
      Level 3 / Level 2 / Level 1 -> remaining experience bands
  This guarantees the business rule holds for every single row, not just
  on average.
- skill_category is assigned independently with realistic workshop
  staffing weights (Engine/Hydraulic technicians are typically more
  numerous than Diagnostics specialists in an overhaul business).
- productivity_score in [60, 100], modeled as a function of experience
  and certification (more experienced/certified technicians trend toward
  higher productivity) plus random noise, so it's realistic rather than
  pure noise.
- availability_status reflects realistic workforce attendance patterns
  (most technicians "Available" on a given day, with smaller shares on
  leave, deployed, or in training).
- All randomness is seeded for full reproducibility.
- Schema is explicitly typed and validated before export.
==============================================================================
"""

import os
import random
import logging

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------
# Logging setup
# ------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("technician_master_generator")

# ------------------------------------------------------------------------
# Global configuration / constants
# ------------------------------------------------------------------------
RANDOM_SEED = 42
OUTPUT_PATH = "technician_master.csv"
BRANCH_MASTER_PATH = "branch_master.csv"
NUM_TECHNICIANS = 500

# Fallback branch pool (mirrors the 35-branch network convention) used
# only if branch_master.csv is not found in the working directory.
FALLBACK_BRANCH_PREFIXES = {"B1": 15, "B2": 10, "B3": 10}

SKILL_CATEGORIES = ["Engine", "Hydraulic", "Transmission", "Electrical", "Diagnostics"]
CERTIFICATION_LEVELS = ["Level 1", "Level 2", "Level 3", "CAT Certified", "Master Technician"]
AVAILABILITY_STATUSES = ["Available", "On Leave", "Deployed", "In Training"]

EXPERIENCE_MIN, EXPERIENCE_MAX = 0, 30
PRODUCTIVITY_MIN, PRODUCTIVITY_MAX = 60, 100

# Realistic workshop staffing mix -- Engine and Hydraulic roles are
# typically the most numerous in a heavy-equipment overhaul business;
# Diagnostics specialists are the smallest, most specialized group.
SKILL_CATEGORY_WEIGHTS = {
    "Engine": 0.28,
    "Hydraulic": 0.24,
    "Transmission": 0.18,
    "Electrical": 0.18,
    "Diagnostics": 0.12,
}

# Realistic day-to-day availability mix.
AVAILABILITY_WEIGHTS = {
    "Available": 0.72,
    "Deployed": 0.15,
    "On Leave": 0.08,
    "In Training": 0.05,
}

INDIAN_FIRST_NAMES = [
    "Rahul", "Amit", "Suresh", "Vijay", "Manoj", "Ravi", "Sanjay", "Deepak",
    "Anil", "Rajesh", "Vikram", "Arun", "Karthik", "Senthil", "Murugan",
    "Praveen", "Naveen", "Ganesh", "Mahesh", "Suresh", "Venkatesh", "Siva",
    "Ramesh", "Prakash", "Ashok", "Sunil", "Dinesh", "Kiran", "Gopal",
    "Manjunath", "Nagaraj", "Shivkumar", "Basavaraj", "Chandru", "Vinod",
]
INDIAN_LAST_NAMES = [
    "Kumar", "Sharma", "Reddy", "Patil", "Naidu", "Iyer", "Nair", "Gowda",
    "Rao", "Pillai", "Verma", "Singh", "Yadav", "Joshi", "Desai", "Kulkarni",
    "Shetty", "Menon", "Subramaniam", "Krishnan", "Patel", "Bhosale", "Pawar",
]


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Seeds random and NumPy for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    logger.info("Global random seed set to %s (random, numpy)", seed)


def load_branch_ids() -> list[str]:
    """
    Loads valid branch_id values from branch_master.csv if it exists in
    the working directory (preferred -- preserves referential integrity
    with the real Branch Master dataset). If not found, regenerates the
    same 35-branch ID convention (B1001..B1015, B2001..B2010, B3001..B3010)
    as a fallback so this script remains independently runnable.
    """
    if os.path.exists(BRANCH_MASTER_PATH):
        branch_df = pd.read_csv(BRANCH_MASTER_PATH, usecols=["branch_id"])
        branch_ids = branch_df["branch_id"].dropna().unique().tolist()
        if len(branch_ids) == 0:
            raise ValueError(f"{BRANCH_MASTER_PATH} contains no valid branch_id values.")
        logger.info("Loaded %d branch_id values from %s.",
                    len(branch_ids), BRANCH_MASTER_PATH)
        return branch_ids

    fallback_ids = [
        f"{prefix}{seq:03d}"
        for prefix, count in FALLBACK_BRANCH_PREFIXES.items()
        for seq in range(1, count + 1)
    ]
    logger.warning(
        "%s not found. Falling back to %d synthetic branch_id values "
        "matching the standard B1/B2/B3 numbering convention. Run "
        "generate_branch_master.py first for referential integrity with "
        "the real Branch Master.",
        BRANCH_MASTER_PATH, len(fallback_ids),
    )
    return fallback_ids


def generate_technician_name() -> str:
    """Generates a realistic Indian technician full name."""
    return f"{random.choice(INDIAN_FIRST_NAMES)} {random.choice(INDIAN_LAST_NAMES)}"


def generate_experience_years() -> int:
    """
    Samples experience_years in [0, 30] using a right-skewed distribution
    (most technicians are early/mid-career, fewer are veterans), via an
    exponential-like draw clipped to bounds.
    """
    raw = np.random.exponential(scale=7.0)
    return int(np.clip(round(raw), EXPERIENCE_MIN, EXPERIENCE_MAX))


def assign_certification_level(experience_years: int) -> str:
    """
    Derives certification_level FROM experience_years, strictly enforcing:
        Master Technician  -> experience_years > 10
        CAT Certified       -> experience_years > 5
    For technicians within each eligible experience band, certification is
    awarded probabilistically (not every senior technician auto-promotes),
    falling back to the next lower level if not awarded -- this keeps the
    distribution realistic while the strict experience floors are never
    violated.
    """
    if experience_years > 10:
        # Eligible for Master Technician; most senior techs earn it, but
        # some remain at CAT Certified or Level 3 despite tenure.
        return np.random.choice(
            ["Master Technician", "CAT Certified", "Level 3"],
            p=[0.55, 0.30, 0.15],
        )

    if experience_years > 5:
        # Eligible for CAT Certified (but NOT Master Technician, since
        # that requires > 10 years). Mix of CAT Certified / Level 3 / Level 2.
        return np.random.choice(
            ["CAT Certified", "Level 3", "Level 2"],
            p=[0.45, 0.35, 0.20],
        )

    if experience_years > 2:
        # Mid-junior band: Level 2 or Level 3.
        return np.random.choice(["Level 2", "Level 3"], p=[0.65, 0.35])

    # Entry-level (0-2 years): Level 1, occasionally fast-tracked to Level 2.
    return np.random.choice(["Level 1", "Level 2"], p=[0.80, 0.20])


def generate_skill_category() -> str:
    """Assigns skill_category using realistic workshop staffing weights."""
    categories = list(SKILL_CATEGORY_WEIGHTS.keys())
    weights = list(SKILL_CATEGORY_WEIGHTS.values())
    return np.random.choice(categories, p=weights)


def generate_availability_status() -> str:
    """Assigns availability_status using realistic day-to-day attendance weights."""
    statuses = list(AVAILABILITY_WEIGHTS.keys())
    weights = list(AVAILABILITY_WEIGHTS.values())
    return np.random.choice(statuses, p=weights)


def generate_productivity_score(experience_years: int, certification_level: str) -> float:
    """
    Computes productivity_score in [60, 100] as a function of experience
    and certification level plus random noise, so that more experienced /
    higher-certified technicians trend toward higher productivity without
    it being a deterministic lookup:
        base = 60 + experience_contribution + certification_bonus + noise
    Experience contribution saturates (diminishing returns) using a capped
    linear term; certification adds a fixed bonus per level.
    """
    cert_bonus_map = {
        "Level 1": 0,
        "Level 2": 3,
        "Level 3": 6,
        "CAT Certified": 10,
        "Master Technician": 14,
    }
    experience_contribution = min(experience_years, 15) * 1.2  # caps around +18
    cert_bonus = cert_bonus_map[certification_level]
    noise = np.random.normal(0, 4)

    raw_score = 60 + experience_contribution + cert_bonus + noise
    return round(float(np.clip(raw_score, PRODUCTIVITY_MIN, PRODUCTIVITY_MAX)), 2)


def build_technician_master_dataframe() -> pd.DataFrame:
    """Builds the full 500-row Technician Master DataFrame."""
    set_global_seed(RANDOM_SEED)

    branch_ids = load_branch_ids()
    assigned_branches = np.random.choice(branch_ids, size=NUM_TECHNICIANS, replace=True)

    records = []
    for i in range(NUM_TECHNICIANS):
        technician_id = f"T{i + 1:05d}"
        technician_name = generate_technician_name()
        branch_id = assigned_branches[i]
        skill_category = generate_skill_category()

        experience_years = generate_experience_years()
        certification_level = assign_certification_level(experience_years)

        availability_status = generate_availability_status()
        productivity_score = generate_productivity_score(experience_years, certification_level)

        records.append(
            {
                "technician_id": technician_id,
                "technician_name": technician_name,
                "branch_id": branch_id,
                "skill_category": skill_category,
                "certification_level": certification_level,
                "experience_years": experience_years,
                "availability_status": availability_status,
                "productivity_score": productivity_score,
            }
        )

    column_order = [
        "technician_id",
        "technician_name",
        "branch_id",
        "skill_category",
        "certification_level",
        "experience_years",
        "availability_status",
        "productivity_score",
    ]
    df = pd.DataFrame(records, columns=column_order)
    logger.info("Generated %d technician records across %d branches.",
                len(df), df["branch_id"].nunique())
    return df


def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Explicitly casts each column to its production schema dtype."""
    dtype_map = {
        "technician_id": "string",
        "technician_name": "string",
        "branch_id": "string",
        "skill_category": "string",
        "certification_level": "string",
        "experience_years": "int64",
        "availability_status": "string",
        "productivity_score": "float64",
    }
    for col, dtype in dtype_map.items():
        df[col] = df[col].astype(dtype)
    return df


def validate_technician_master(df: pd.DataFrame, valid_branch_ids: list[str]) -> None:
    """Runs data-quality assertions against business rules before export."""
    errors = []

    if len(df) != NUM_TECHNICIANS:
        errors.append(f"Expected exactly {NUM_TECHNICIANS} technician records, found {len(df)}.")

    if df["technician_id"].duplicated().any():
        errors.append("Duplicate technician_id values detected.")

    if not df["skill_category"].isin(SKILL_CATEGORIES).all():
        errors.append(f"skill_category contains values outside {SKILL_CATEGORIES}.")

    if not df["certification_level"].isin(CERTIFICATION_LEVELS).all():
        errors.append(f"certification_level contains values outside {CERTIFICATION_LEVELS}.")

    if not df["availability_status"].isin(AVAILABILITY_STATUSES).all():
        errors.append(f"availability_status contains values outside {AVAILABILITY_STATUSES}.")

    if not df["experience_years"].between(EXPERIENCE_MIN, EXPERIENCE_MAX).all():
        errors.append(f"experience_years out of bounds [{EXPERIENCE_MIN}, {EXPERIENCE_MAX}].")

    if not df["productivity_score"].between(PRODUCTIVITY_MIN, PRODUCTIVITY_MAX).all():
        errors.append(f"productivity_score out of bounds [{PRODUCTIVITY_MIN}, {PRODUCTIVITY_MAX}].")

    # --- Hard business rules: certification floors on experience_years ---
    master_violations = df[
        (df["certification_level"] == "Master Technician") & (df["experience_years"] <= 10)
    ]
    if len(master_violations) > 0:
        errors.append(
            f"{len(master_violations)} 'Master Technician' row(s) have "
            f"experience_years <= 10 (rule: must be > 10)."
        )

    cat_violations = df[
        (df["certification_level"] == "CAT Certified") & (df["experience_years"] <= 5)
    ]
    if len(cat_violations) > 0:
        errors.append(
            f"{len(cat_violations)} 'CAT Certified' row(s) have "
            f"experience_years <= 5 (rule: must be > 5)."
        )

    # --- Referential integrity: every branch_id must exist in the loaded pool ---
    invalid_branches = set(df["branch_id"]) - set(valid_branch_ids)
    if invalid_branches:
        errors.append(
            f"{len(invalid_branches)} branch_id value(s) not found in branch pool "
            f"(referential integrity violation): {list(invalid_branches)[:5]} ..."
        )

    if df["branch_id"].isna().any():
        errors.append("branch_id contains null values -- every technician must be assigned to a branch.")

    if df["technician_name"].isna().any() or (df["technician_name"].str.len() == 0).any():
        errors.append("technician_name contains null/empty values.")

    # --- Sanity check: certification level should trend with mean experience ---
    cert_order = ["Level 1", "Level 2", "Level 3", "CAT Certified", "Master Technician"]
    mean_exp_by_cert = df.groupby("certification_level")["experience_years"].mean()
    mean_exp_sequence = [mean_exp_by_cert.get(c, np.nan) for c in cert_order]
    if not all(x <= y for x, y in zip(mean_exp_sequence, mean_exp_sequence[1:])):
        errors.append(
            f"Mean experience_years is not non-decreasing across certification_level "
            f"order {cert_order}: {dict(zip(cert_order, mean_exp_sequence))}."
        )

    if errors:
        for err in errors:
            logger.error("VALIDATION FAILED: %s", err)
        raise ValueError(
            f"Technician Master validation failed with {len(errors)} error(s). "
            f"See log output above."
        )

    logger.info("All validation checks passed (%d rows, %d columns).",
                df.shape[0], df.shape[1])


def export_to_csv(df: pd.DataFrame, output_path: str = OUTPUT_PATH) -> None:
    """Exports the validated DataFrame to CSV (index=False)."""
    df.to_csv(output_path, index=False)
    logger.info("Technician Master dataset exported -> %s", output_path)


def print_summary(df: pd.DataFrame) -> None:
    """Prints a quick distribution summary for sanity-checking the output."""
    print("\nTechnician count per skill_category:")
    print(df["skill_category"].value_counts().to_string())

    print("\nCertification level breakdown:")
    cert_order = ["Level 1", "Level 2", "Level 3", "CAT Certified", "Master Technician"]
    print(df["certification_level"].value_counts().reindex(cert_order).to_string())

    print("\nMean experience_years by certification_level:")
    print(df.groupby("certification_level")["experience_years"].mean().reindex(cert_order).round(2).to_string())

    print("\nAvailability status breakdown:")
    print(df["availability_status"].value_counts().to_string())

    print("\nMean productivity_score by certification_level:")
    print(df.groupby("certification_level")["productivity_score"].mean().reindex(cert_order).round(2).to_string())

    print("\nTechnicians distributed across {} unique branches.".format(df["branch_id"].nunique()))


def main() -> pd.DataFrame:
    logger.info("=== Technician Master Generation Started ===")
    branch_ids = load_branch_ids()
    df = build_technician_master_dataframe()
    df = enforce_dtypes(df)
    validate_technician_master(df, branch_ids)
    export_to_csv(df, OUTPUT_PATH)
    logger.info("=== Technician Master Generation Completed Successfully ===")
    return df


if __name__ == "__main__":
    final_df = main()
    print("\nPreview of generated Technician Master dataset (first 5 rows):\n")
    print(final_df.head(5).to_string(index=False))
    print_summary(final_df)