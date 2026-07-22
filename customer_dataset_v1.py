"""
==============================================================================
Customer Master Data Generator
==============================================================================
Module      : generate_customer_master.py
Purpose     : Generates a synthetic, production-style Customer Master dataset
              for a heavy equipment overhaul & workshop operations company.
              Feeds the Customer dimension for the Workload Forecasting Model.

Reproducible: Yes -- fixed random seed (42) across random, NumPy, and Faker.

Design Notes
------------
- 1000 customers across 5 segments (Mining, Construction, Infrastructure,
  Agriculture, Government), with segment-specific fleet_size distributions:
    Mining          -> largest fleets   (heavy skew toward upper range)
    Government      -> medium fleets
    Infrastructure  -> medium-large fleets
    Construction     -> small-medium fleets
    Agriculture      -> smallest fleets
- fleet_size in [1, 500], sampled from a log-normal-like distribution per
  segment so most customers are small/mid-size with a realistic long tail
  of large fleet operators (mirrors real B2B fleet distributions).
- annual_service_spend is proportional to fleet_size, with a per-unit spend
  rate that varies by contract_type (AMC/CSA cover more, so cost more per
  unit) plus random noise, so spend isn't a pure deterministic multiple.
- customer_tier is derived from annual_service_spend percentile rank, so
  tier assignment is internally consistent with spend rather than random
  (Platinum = top spenders, Bronze = bottom), which is what a forecasting
  model needs to learn a believable tier->spend relationship.
- customer_since is an ISO date, biased so larger/higher-tier customers
  skew toward longer tenure (more realistic than uniform random).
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
logger = logging.getLogger("customer_master_generator")

# ------------------------------------------------------------------------
# Global configuration / constants
# ------------------------------------------------------------------------
RANDOM_SEED = 42
OUTPUT_PATH = "customer_master.csv"
NUM_CUSTOMERS = 1000

CUSTOMER_SEGMENTS = ["Mining", "Construction", "Infrastructure", "Agriculture", "Government"]
SERVICE_CONTRACT_TYPES = ["AMC", "CSA", "PM Only", "Time & Material", "Warranty"]
CUSTOMER_TIERS = ["Bronze", "Silver", "Gold", "Platinum"]

FLEET_SIZE_MIN, FLEET_SIZE_MAX = 1, 500

# Realistic market-share weighting across segments (heavy equipment overhaul
# business: Mining/Construction dominate customer count, Government smaller).
SEGMENT_WEIGHTS = {
    "Mining": 0.18,
    "Construction": 0.32,
    "Infrastructure": 0.20,
    "Agriculture": 0.20,
    "Government": 0.10,
}

# Per-segment fleet_size profile: (lognormal mean (mu), lognormal sigma)
# applied on log-scale, then clipped to [FLEET_SIZE_MIN, FLEET_SIZE_MAX].
# Mining has the highest mu (largest fleets), Agriculture the lowest.
# Government sits in the middle, per business rule.
SEGMENT_FLEET_PROFILE = {
    "Mining":          {"mu": 4.6, "sigma": 0.55},  # large fleets, long tail
    "Government":      {"mu": 3.6, "sigma": 0.50},  # medium fleets
    "Infrastructure":  {"mu": 3.3, "sigma": 0.55},  # medium-small/medium
    "Construction":    {"mu": 3.0, "sigma": 0.60},  # small-medium
    "Agriculture":      {"mu": 2.4, "sigma": 0.55},  # smallest fleets
}

# Annual spend per fleet unit (currency unit, e.g. INR thousands), varying
# by contract_type since fuller-coverage contracts cost more per asset.
CONTRACT_SPEND_PER_UNIT = {
    "AMC": (90, 140),               # Annual Maintenance Contract: full coverage, costliest
    "CSA": (70, 110),               # Comprehensive Service Agreement
    "PM Only": (30, 50),            # Preventive Maintenance only
    "Time & Material": (15, 40),    # Pay-per-use, highly variable
    "Warranty": (5, 15),            # Mostly covered, low incremental spend
}

# Contract type distribution weights (AMC/CSA more common among larger
# fleets in a real overhaul business; weights apply uniformly here and
# are lightly biased by segment below).
CONTRACT_TYPE_WEIGHTS = {
    "AMC": 0.30,
    "CSA": 0.25,
    "PM Only": 0.20,
    "Time & Material": 0.15,
    "Warranty": 0.10,
}

INDIAN_STATES = [
    "Maharashtra", "Tamil Nadu", "Karnataka", "Gujarat", "Rajasthan",
    "Odisha", "Chhattisgarh", "Jharkhand", "West Bengal", "Madhya Pradesh",
    "Andhra Pradesh", "Telangana", "Uttar Pradesh", "Punjab", "Haryana",
    "Kerala", "Bihar", "Assam",
]

CUSTOMER_NAME_SUFFIX_BY_SEGMENT = {
    "Mining": ["Mining Corp", "Minerals Ltd", "Mines & Ores Pvt Ltd", "Mining Industries"],
    "Construction": ["Constructions Pvt Ltd", "Builders Ltd", "Infraworks", "Construction Co"],
    "Infrastructure": ["Infrastructure Ltd", "Infra Projects Pvt Ltd", "Infraventures", "InfraCorp"],
    "Agriculture": ["Agro Industries", "Farms Pvt Ltd", "AgriTech Ltd", "Agro Equipment Co"],
    "Government": ["Public Works Dept", "State Corporation", "Municipal Corporation", "Govt Undertaking"],
}


def set_global_seed(seed: int = RANDOM_SEED) -> Faker:
    """Seeds random, NumPy, and Faker for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    fake = Faker("en_IN")
    Faker.seed(seed)
    logger.info("Global random seed set to %s (random, numpy, Faker)", seed)
    return fake


def generate_customer_segments(n: int) -> np.ndarray:
    """Assigns customer_segment to n customers using realistic market-share weights."""
    segments = list(SEGMENT_WEIGHTS.keys())
    weights = list(SEGMENT_WEIGHTS.values())
    return np.random.choice(segments, size=n, p=weights)


def generate_fleet_size(segment: str) -> int:
    """
    Samples a realistic fleet_size for a given segment using a log-normal
    distribution, parameterized per segment so that:
        Mining > Government > Infrastructure > Construction > Agriculture
    in terms of typical (median) fleet size. Result is clipped to
    [FLEET_SIZE_MIN, FLEET_SIZE_MAX].
    """
    profile = SEGMENT_FLEET_PROFILE[segment]
    raw = np.random.lognormal(mean=profile["mu"], sigma=profile["sigma"])
    fleet_size = int(np.clip(round(raw), FLEET_SIZE_MIN, FLEET_SIZE_MAX))
    return fleet_size


def generate_service_contract_type(segment: str) -> str:
    """
    Assigns service_contract_type using base weights, lightly biased by
    segment realism: Mining/Infrastructure skew toward AMC/CSA (full
    coverage on expensive fleets); Agriculture skews toward PM Only /
    Time & Material (lower-cost, lighter-touch contracts).
    """
    weights = dict(CONTRACT_TYPE_WEIGHTS)

    if segment in ("Mining", "Infrastructure"):
        weights["AMC"] *= 1.4
        weights["CSA"] *= 1.3
        weights["Time & Material"] *= 0.6
    elif segment == "Agriculture":
        weights["AMC"] *= 0.5
        weights["CSA"] *= 0.6
        weights["PM Only"] *= 1.3
        weights["Time & Material"] *= 1.4
    elif segment == "Government":
        weights["AMC"] *= 1.2
        weights["Warranty"] *= 1.3

    total = sum(weights.values())
    norm_weights = [w / total for w in weights.values()]
    return np.random.choice(list(weights.keys()), p=norm_weights)


def generate_annual_service_spend(fleet_size: int, contract_type: str) -> float:
    """
    Computes annual_service_spend proportional to fleet_size:
        spend = fleet_size * per_unit_rate * noise_factor
    per_unit_rate is sampled from a contract-type-specific band (fuller
    coverage contracts cost more per fleet unit). A multiplicative noise
    factor (~N(1.0, 0.08), clipped) adds realistic variance so spend is
    not a pure deterministic function of fleet_size alone.
    """
    low, high = CONTRACT_SPEND_PER_UNIT[contract_type]
    per_unit_rate = np.random.uniform(low, high)
    noise_factor = float(np.clip(np.random.normal(1.0, 0.08), 0.75, 1.25))
    spend = fleet_size * per_unit_rate * noise_factor
    return round(spend, 2)


def assign_customer_tier(df: pd.DataFrame) -> pd.Series:
    """
    Derives customer_tier from annual_service_spend percentile rank within
    the full customer base, using fixed percentile cutoffs:
        Bottom 40%        -> Bronze
        40th-75th pct     -> Silver
        75th-93rd pct     -> Gold
        Top 7%            -> Platinum
    This keeps tier internally consistent with spend (a forecasting model
    should be able to learn tier <-> spend relationships), rather than
    assigning tier independently at random.
    """
    pct_rank = df["annual_service_spend"].rank(pct=True)
    conditions = [
        pct_rank <= 0.40,
        (pct_rank > 0.40) & (pct_rank <= 0.75),
        (pct_rank > 0.75) & (pct_rank <= 0.93),
        pct_rank > 0.93,
    ]
    choices = ["Bronze", "Silver", "Gold", "Platinum"]
    return pd.Series(np.select(conditions, choices, default="Bronze"), index=df.index)


def generate_customer_since(fake: Faker, customer_tier: str) -> str:
    """
    Generates an ISO 8601 customer_since date. Higher-tier customers skew
    toward longer tenure (older customer_since date), which is realistic --
    long-standing customers accumulate higher lifetime spend and tier.
    """
    tenure_years_band = {
        "Platinum": (8, 20),
        "Gold": (5, 15),
        "Silver": (2, 10),
        "Bronze": (0, 6),
    }
    min_years, max_years = tenure_years_band[customer_tier]
    min_years = max(min_years, 0)

    start_date = datetime.today() - timedelta(days=365 * max(max_years, 1))
    end_date = datetime.today() - timedelta(days=365 * min_years)
    if start_date > end_date:
        start_date, end_date = end_date, start_date

    since_date = fake.date_between(start_date=start_date, end_date=end_date)
    return since_date.strftime("%Y-%m-%d")


def generate_customer_name(fake: Faker, segment: str) -> str:
    """
    Generates a realistic-looking company/customer name using a city/word
    base plus a segment-appropriate suffix (e.g. "X Mining Corp").
    """
    base = fake.company().split(" ")[0].rstrip(",")
    suffix = random.choice(CUSTOMER_NAME_SUFFIX_BY_SEGMENT[segment])
    return f"{base} {suffix}"


def build_customer_master_dataframe() -> pd.DataFrame:
    """Builds the full 1000-row Customer Master DataFrame."""
    fake = set_global_seed(RANDOM_SEED)

    segments = generate_customer_segments(NUM_CUSTOMERS)
    records = []

    for i in range(NUM_CUSTOMERS):
        segment = segments[i]
        customer_id = f"C{i + 1:05d}"
        customer_name = generate_customer_name(fake, segment)
        fleet_size = generate_fleet_size(segment)
        service_contract_type = generate_service_contract_type(segment)
        annual_service_spend = generate_annual_service_spend(fleet_size, service_contract_type)
        state = random.choice(INDIAN_STATES)

        records.append(
            {
                "customer_id": customer_id,
                "customer_name": customer_name,
                "customer_segment": segment,
                "fleet_size": fleet_size,
                "service_contract_type": service_contract_type,
                "annual_service_spend": annual_service_spend,
                "state": state,
            }
        )

    df = pd.DataFrame(records)

    # customer_tier derived from spend percentile rank (vectorized, post-hoc)
    df["customer_tier"] = assign_customer_tier(df)

    # customer_since depends on the derived tier -> generated after tier assignment
    df["customer_since"] = [
        generate_customer_since(fake, tier) for tier in df["customer_tier"]
    ]

    column_order = [
        "customer_id",
        "customer_name",
        "customer_segment",
        "fleet_size",
        "service_contract_type",
        "customer_tier",
        "annual_service_spend",
        "customer_since",
        "state",
    ]
    df = df[column_order]
    logger.info("Generated %d customer records across %d segments.",
                len(df), len(CUSTOMER_SEGMENTS))
    return df


def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Explicitly casts each column to its production schema dtype."""
    dtype_map = {
        "customer_id": "string",
        "customer_name": "string",
        "customer_segment": "string",
        "fleet_size": "int64",
        "service_contract_type": "string",
        "customer_tier": "string",
        "annual_service_spend": "float64",
        "customer_since": "string",
        "state": "string",
    }
    for col, dtype in dtype_map.items():
        df[col] = df[col].astype(dtype)
    return df


def validate_customer_master(df: pd.DataFrame) -> None:
    """Runs data-quality assertions against business rules before export."""
    errors = []

    if len(df) != NUM_CUSTOMERS:
        errors.append(f"Expected exactly {NUM_CUSTOMERS} customer records, found {len(df)}.")

    if df["customer_id"].duplicated().any():
        errors.append("Duplicate customer_id values detected.")

    if not df["fleet_size"].between(FLEET_SIZE_MIN, FLEET_SIZE_MAX).all():
        errors.append(f"fleet_size out of bounds [{FLEET_SIZE_MIN}, {FLEET_SIZE_MAX}].")

    if (df["annual_service_spend"] <= 0).any():
        errors.append("annual_service_spend must be strictly positive.")

    if not df["customer_segment"].isin(CUSTOMER_SEGMENTS).all():
        errors.append(f"customer_segment contains values outside {CUSTOMER_SEGMENTS}.")

    if not df["service_contract_type"].isin(SERVICE_CONTRACT_TYPES).all():
        errors.append(f"service_contract_type contains values outside {SERVICE_CONTRACT_TYPES}.")

    if not df["customer_tier"].isin(CUSTOMER_TIERS).all():
        errors.append(f"customer_tier contains values outside {CUSTOMER_TIERS}.")

    # --- Business rule: Mining median fleet_size should exceed Government,
    #     and Government median should exceed Construction/Agriculture ---
    median_by_segment = df.groupby("customer_segment")["fleet_size"].median()
    if median_by_segment["Mining"] <= median_by_segment["Government"]:
        errors.append(
            f"Mining median fleet_size ({median_by_segment['Mining']}) should exceed "
            f"Government median fleet_size ({median_by_segment['Government']})."
        )
    if median_by_segment["Government"] <= median_by_segment["Agriculture"]:
        errors.append(
            f"Government median fleet_size ({median_by_segment['Government']}) should "
            f"exceed Agriculture median fleet_size ({median_by_segment['Agriculture']})."
        )

    # --- Proportionality check: spend should correlate positively with fleet_size ---
    corr = df["fleet_size"].corr(df["annual_service_spend"])
    if corr < 0.5:
        errors.append(
            f"annual_service_spend does not show expected positive proportionality "
            f"with fleet_size (correlation={corr:.3f}, expected >= 0.5)."
        )

    # --- Tier ordering check: mean spend must increase Bronze -> Platinum ---
    tier_order = ["Bronze", "Silver", "Gold", "Platinum"]
    mean_spend_by_tier = df.groupby("customer_tier")["annual_service_spend"].mean()
    mean_spend_sequence = [mean_spend_by_tier[t] for t in tier_order]
    if not all(x < y for x, y in zip(mean_spend_sequence, mean_spend_sequence[1:])):
        errors.append(
            f"customer_tier mean annual_service_spend is not monotonically "
            f"increasing Bronze->Platinum: {dict(zip(tier_order, mean_spend_sequence))}."
        )

    # --- Date sanity check ---
    parsed_dates = pd.to_datetime(df["customer_since"], format="%Y-%m-%d", errors="coerce")
    if parsed_dates.isna().any():
        errors.append("customer_since contains unparseable values.")
    if (parsed_dates >= pd.Timestamp.today()).any():
        errors.append("customer_since contains future-dated values.")

    if df["customer_name"].isna().any() or (df["customer_name"].str.len() == 0).any():
        errors.append("customer_name contains null/empty values.")

    if errors:
        for err in errors:
            logger.error("VALIDATION FAILED: %s", err)
        raise ValueError(
            f"Customer Master validation failed with {len(errors)} error(s). "
            f"See log output above."
        )

    logger.info("All validation checks passed (%d rows, %d columns).",
                df.shape[0], df.shape[1])


def export_to_csv(df: pd.DataFrame, output_path: str = OUTPUT_PATH) -> None:
    """Exports the validated DataFrame to CSV (index=False)."""
    df.to_csv(output_path, index=False)
    logger.info("Customer Master dataset exported -> %s", output_path)


def print_summary(df: pd.DataFrame) -> None:
    """Prints a quick distribution summary for sanity-checking the output."""
    print("\nCustomer count per segment:")
    print(df["customer_segment"].value_counts().to_string())

    print("\nMedian fleet_size by segment:")
    print(df.groupby("customer_segment")["fleet_size"].median().sort_values(ascending=False).to_string())

    print("\nCustomer tier breakdown:")
    print(df["customer_tier"].value_counts().reindex(CUSTOMER_TIERS).to_string())

    print("\nMean annual_service_spend by tier:")
    print(df.groupby("customer_tier")["annual_service_spend"].mean().reindex(CUSTOMER_TIERS).round(2).to_string())

    print("\nfleet_size vs annual_service_spend correlation: {:.3f}".format(
        df["fleet_size"].corr(df["annual_service_spend"])
    ))


def main() -> pd.DataFrame:
    logger.info("=== Customer Master Generation Started ===")
    df = build_customer_master_dataframe()
    df = enforce_dtypes(df)
    validate_customer_master(df)
    export_to_csv(df, OUTPUT_PATH)
    logger.info("=== Customer Master Generation Completed Successfully ===")
    return df


if __name__ == "__main__":
    final_df = main()
    print("\nPreview of generated Customer Master dataset (first 5 rows):\n")
    print(final_df.head(5).to_string(index=False))
    print_summary(final_df)
