"""
==============================================================================
Branch Master Data Generator (v2 -- Multi-Branch City Clusters)
==============================================================================
Module      : generate_branch_master.py
Purpose     : Generates a synthetic, production-style Branch Master dataset
              for a heavy equipment overhaul & workshop operations company
              (GMMCO-like profile). This is a foundational dimension table
              for the downstream Workload Forecasting Model use case.

Reproducible: Yes -- fixed random seed (42) across random, NumPy, and Faker.

Design Notes
------------
- 35-branch network across 3 city clusters (Nagpur=15, Chennai=10, Mysore=10).
- branch_id / branch_name follow a deterministic numbering convention:
      Nagpur  -> B1001..B1015 / "Butibori Workshop - 01".."- 15"
      Chennai -> B2001..B2010 / "Chennai Workshop - 01".."- 10"
      Mysore  -> B3001..B3010 / "Mysore Workshop - 01".."- 10"
- Within each city cluster, exactly ONE branch (suffix "-01") is the
  "Main Workshop" (flagship); all others are "Regional Hub" satellites.
- capacity_rating is proportional to total_bays (validated via correlation).
- All randomness is seeded for full reproducibility.
- Schema is explicitly typed and validated before export.
==============================================================================
"""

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
logger = logging.getLogger("branch_master_generator")

# ------------------------------------------------------------------------
# Global configuration / constants
# ------------------------------------------------------------------------
RANDOM_SEED = 42
OUTPUT_PATH = "branch_master.csv"

BRANCH_TYPES = ["Main Workshop", "Regional Hub"]
SPECIALIZATIONS = [
    "Engine Overhaul",
    "Hydraulic Repair",
    "Transmission Rebuild",
    "General Service",
]

TOTAL_BAYS_MIN, TOTAL_BAYS_MAX = 15, 40
SHIFT_COUNT_MIN, SHIFT_COUNT_MAX = 1, 3
OPERATING_HOURS_MIN, OPERATING_HOURS_MAX = 8, 24

CAPACITY_UNITS_PER_BAY_MIN = 3.0   # min job-equivalent units per bay/day
CAPACITY_UNITS_PER_BAY_MAX = 5.0   # max job-equivalent units per bay/day

CITY_CLUSTERS = [
    {
        "prefix": "B1",
        "city": "Nagpur",
        "state": "Maharashtra",
        "base_name": "Butibori Workshop",
        "branch_count": 15,
    },
    {
        "prefix": "B2",
        "city": "Chennai",
        "state": "Tamil Nadu",
        "base_name": "Chennai Workshop",
        "branch_count": 10,
    },
    {
        "prefix": "B3",
        "city": "Mysore",
        "state": "Karnataka",
        "base_name": "Mysore Workshop",
        "branch_count": 10,
    },
]

TOTAL_EXPECTED_BRANCHES = sum(c["branch_count"] for c in CITY_CLUSTERS)  # 35


def set_global_seed(seed: int = RANDOM_SEED) -> Faker:
    """Seeds random, NumPy, and Faker for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    fake = Faker("en_IN")
    Faker.seed(seed)
    logger.info("Global random seed set to %s (random, numpy, Faker)", seed)
    return fake


def generate_branch_identities() -> list[dict]:
    """
    Expands CITY_CLUSTERS into 35 branch identity records following the
    numbering convention: B1001..B1015, B2001..B2010, B3001..B3010.
    The "-01" branch in each cluster is flagged as the flagship.
    """
    identities = []
    for cluster in CITY_CLUSTERS:
        for seq in range(1, cluster["branch_count"] + 1):
            branch_id = f"{cluster['prefix']}{seq:03d}"
            branch_name = f"{cluster['base_name']} - {seq:02d}"
            identities.append(
                {
                    "branch_id": branch_id,
                    "branch_name": branch_name,
                    "city": cluster["city"],
                    "state": cluster["state"],
                    "is_flagship": seq == 1,
                }
            )
    return identities


def generate_operational_attributes(is_flagship: bool) -> dict:
    """
    Generates total_bays, shift_count, operating_hours_per_day, and
    capacity_rating (proportional to total_bays) within business bounds.
    Flagship branches sample bays from the upper range [28, 40].
    """
    if is_flagship:
        total_bays = int(np.random.randint(28, TOTAL_BAYS_MAX + 1))
    else:
        total_bays = int(np.random.randint(TOTAL_BAYS_MIN, TOTAL_BAYS_MAX + 1))

    shift_count = int(np.random.randint(SHIFT_COUNT_MIN, SHIFT_COUNT_MAX + 1))

    shift_hours_band = {
        1: (8, 10),
        2: (12, 16),
        3: (18, 24),
    }
    low, high = shift_hours_band[shift_count]
    operating_hours_per_day = int(np.random.randint(low, high + 1))
    operating_hours_per_day = int(
        np.clip(operating_hours_per_day, OPERATING_HOURS_MIN, OPERATING_HOURS_MAX)
    )

    per_bay_throughput = np.random.uniform(
        CAPACITY_UNITS_PER_BAY_MIN, CAPACITY_UNITS_PER_BAY_MAX
    )
    shift_multiplier = 1.0 + 0.5 * (shift_count - 1)  # 1.0, 1.5, 2.0
    capacity_rating = round(total_bays * per_bay_throughput * shift_multiplier, 2)

    return {
        "total_bays": total_bays,
        "shift_count": shift_count,
        "operating_hours_per_day": operating_hours_per_day,
        "capacity_rating": capacity_rating,
    }


def assign_branch_type_and_specialization(is_flagship: bool) -> dict:
    """Flagship -> Main Workshop / Engine Overhaul. Others -> Regional Hub."""
    if is_flagship:
        return {
            "branch_type": "Main Workshop",
            "workshop_specialization": "Engine Overhaul",
        }

    return {
        "branch_type": "Regional Hub",
        "workshop_specialization": random.choice(SPECIALIZATIONS),
    }


def generate_created_date(fake: Faker) -> str:
    """Generates an ISO 8601 branch creation date, 1-12 years in the past."""
    start_date = datetime.today() - timedelta(days=365 * 12)
    end_date = datetime.today() - timedelta(days=365 * 1)
    created = fake.date_between(start_date=start_date, end_date=end_date)
    return created.strftime("%Y-%m-%d")


def build_branch_master_dataframe() -> pd.DataFrame:
    """Builds the full 35-row Branch Master DataFrame."""
    fake = set_global_seed(RANDOM_SEED)

    identities = generate_branch_identities()
    records = []

    for identity in identities:
        ops_attrs = generate_operational_attributes(identity["is_flagship"])
        type_spec_attrs = assign_branch_type_and_specialization(identity["is_flagship"])
        created_date = generate_created_date(fake)

        record = {
            "branch_id": identity["branch_id"],
            "branch_name": identity["branch_name"],
            "city": identity["city"],
            "state": identity["state"],
            "total_bays": ops_attrs["total_bays"],
            "shift_count": ops_attrs["shift_count"],
            "operating_hours_per_day": ops_attrs["operating_hours_per_day"],
            "capacity_rating": ops_attrs["capacity_rating"],
            "workshop_specialization": type_spec_attrs["workshop_specialization"],
            "branch_type": type_spec_attrs["branch_type"],
            "is_active": True,
            "created_date": created_date,
        }
        records.append(record)

    logger.info("Generated %d branch records across %d city clusters.",
                len(records), len(CITY_CLUSTERS))

    column_order = [
        "branch_id",
        "branch_name",
        "city",
        "state",
        "total_bays",
        "shift_count",
        "operating_hours_per_day",
        "capacity_rating",
        "workshop_specialization",
        "branch_type",
        "is_active",
        "created_date",
    ]
    df = pd.DataFrame(records, columns=column_order)
    return df


def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Explicitly casts each column to its production schema dtype."""
    dtype_map = {
        "branch_id": "string",
        "branch_name": "string",
        "city": "string",
        "state": "string",
        "total_bays": "int64",
        "shift_count": "int64",
        "operating_hours_per_day": "int64",
        "capacity_rating": "float64",
        "workshop_specialization": "string",
        "branch_type": "string",
        "is_active": "bool",
        "created_date": "string",
    }
    for col, dtype in dtype_map.items():
        df[col] = df[col].astype(dtype)
    return df


def validate_branch_master(df: pd.DataFrame) -> None:
    """Runs data-quality assertions against business rules before export."""
    errors = []

    if len(df) != TOTAL_EXPECTED_BRANCHES:
        errors.append(
            f"Expected exactly {TOTAL_EXPECTED_BRANCHES} branch records, "
            f"found {len(df)}."
        )

    if df["branch_id"].duplicated().any():
        errors.append("Duplicate branch_id values detected.")

    if df["branch_name"].duplicated().any():
        errors.append("Duplicate branch_name values detected.")

    for cluster in CITY_CLUSTERS:
        actual_count = (df["city"] == cluster["city"]).sum()
        if actual_count != cluster["branch_count"]:
            errors.append(
                f"City '{cluster['city']}' expected {cluster['branch_count']} "
                f"branches, found {actual_count}."
            )

    for cluster in CITY_CLUSTERS:
        expected_ids = {
            f"{cluster['prefix']}{seq:03d}"
            for seq in range(1, cluster["branch_count"] + 1)
        }
        actual_ids = set(df.loc[df["city"] == cluster["city"], "branch_id"])
        if actual_ids != expected_ids:
            errors.append(
                f"branch_id set mismatch for {cluster['city']}. "
                f"Expected {sorted(expected_ids)}, got {sorted(actual_ids)}."
            )

    if not df["total_bays"].between(TOTAL_BAYS_MIN, TOTAL_BAYS_MAX).all():
        errors.append(f"total_bays out of bounds [{TOTAL_BAYS_MIN}, {TOTAL_BAYS_MAX}].")

    if not df["shift_count"].between(SHIFT_COUNT_MIN, SHIFT_COUNT_MAX).all():
        errors.append(f"shift_count out of bounds [{SHIFT_COUNT_MIN}, {SHIFT_COUNT_MAX}].")

    if not df["operating_hours_per_day"].between(
        OPERATING_HOURS_MIN, OPERATING_HOURS_MAX
    ).all():
        errors.append(
            f"operating_hours_per_day out of bounds "
            f"[{OPERATING_HOURS_MIN}, {OPERATING_HOURS_MAX}]."
        )

    if (df["capacity_rating"] <= 0).any():
        errors.append("capacity_rating must be strictly positive.")

    cap_per_bay = df["capacity_rating"] / df["total_bays"]
    if (cap_per_bay <= 0).any():
        errors.append("capacity_rating is not proportional to total_bays (non-positive ratio).")

    corr = df["total_bays"].corr(df["capacity_rating"])
    if corr < 0.5:
        errors.append(
            f"capacity_rating does not show expected positive proportionality "
            f"with total_bays (correlation={corr:.3f}, expected >= 0.5)."
        )

    if not df["branch_type"].isin(BRANCH_TYPES).all():
        errors.append(f"branch_type contains values outside {BRANCH_TYPES}.")

    if not df["workshop_specialization"].isin(SPECIALIZATIONS).all():
        errors.append(f"workshop_specialization contains values outside {SPECIALIZATIONS}.")

    main_counts = df.loc[df["branch_type"] == "Main Workshop", "city"].value_counts()
    for cluster in CITY_CLUSTERS:
        count = main_counts.get(cluster["city"], 0)
        if count != 1:
            errors.append(
                f"Expected exactly 1 'Main Workshop' in {cluster['city']}, found {count}."
            )

    if not (df["is_active"] == True).all():  # noqa: E712
        errors.append("is_active must be True for all branches.")

    if df["branch_name"].isna().any() or (df["branch_name"].str.len() == 0).any():
        errors.append("branch_name contains null/empty values.")

    parsed_dates = pd.to_datetime(df["created_date"], format="%Y-%m-%d", errors="coerce")
    if parsed_dates.isna().any():
        errors.append("created_date contains unparseable values.")
    if (parsed_dates >= pd.Timestamp.today()).any():
        errors.append("created_date contains future-dated values.")

    if errors:
        for err in errors:
            logger.error("VALIDATION FAILED: %s", err)
        raise ValueError(
            f"Branch Master validation failed with {len(errors)} error(s). "
            f"See log output above."
        )

    logger.info("All validation checks passed (%d rows, %d columns).",
                df.shape[0], df.shape[1])


def export_to_csv(df: pd.DataFrame, output_path: str = OUTPUT_PATH) -> None:
    """Exports the validated DataFrame to CSV (index=False)."""
    df.to_csv(output_path, index=False)
    logger.info("Branch Master dataset exported -> %s", output_path)


def print_summary(df: pd.DataFrame) -> None:
    """Prints a quick distribution summary for sanity-checking the output."""
    print("\nBranch count per city:")
    print(df["city"].value_counts().to_string())

    print("\nBranch type breakdown:")
    print(df["branch_type"].value_counts().to_string())

    print("\ncapacity_rating vs total_bays correlation: {:.3f}".format(
        df["total_bays"].corr(df["capacity_rating"])
    ))

    print("\ntotal_bays summary stats:")
    print(df["total_bays"].describe().to_string())


def main() -> pd.DataFrame:
    logger.info("=== Branch Master Generation Started ===")
    df = build_branch_master_dataframe()
    df = enforce_dtypes(df)
    validate_branch_master(df)
    export_to_csv(df, OUTPUT_PATH)
    logger.info("=== Branch Master Generation Completed Successfully ===")
    return df


if __name__ == "__main__":
    final_df = main()
    print("\nPreview of generated Branch Master dataset (first 5 + last 5 rows):\n")
    print(pd.concat([final_df.head(5), final_df.tail(5)]).to_string(index=False))
    print_summary(final_df)