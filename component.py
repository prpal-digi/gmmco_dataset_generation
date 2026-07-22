#!/usr/bin/env python3
"""
generate_component_bronze.py

Bronze-layer (raw ingestion) generator for the Component Master dataset
used by the workshop / heavy-equipment overhaul operations domain.

Reads the reference Part Master extract (part_master_raw.xlsx) and produces
a deliberately "dirty" component.csv that mimics an unprocessed source-system
dump: mixed casing, inconsistent date/number formats, missing values,
near-duplicates, typos, and invalid entries. component_id is properly
allocated against real part_no values pulled from the Part Master file
(with a small, controlled fraction of intentionally corrupted part_no
values to simulate real-world ingestion defects).

Usage:
    python generate_component_bronze.py \
        --input /mnt/user-data/uploads/part_master_raw.xlsx \
        --output /mnt/user-data/outputs/component.csv \
        --n-records 500 \
        --seed 42
"""

from __future__ import annotations

import argparse
import logging
import random
import string
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger("component_bronze_generator")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class GenConfig:
    n_records: int = 500
    seed: int = 42
    null_prob: float = 0.06
    space_noise_prob: float = 0.14
    case_noise_prob: float = 0.30
    typo_prob: float = 0.06
    invalid_part_no_prob: float = 0.04
    near_duplicate_ratio: float = 0.05
    source_systems: tuple[str, ...] = (
        "SAP_ECC", "Oracle_EBS", "Legacy_AS400", "Excel_Manual_Upload", "GMMCO_DMS",
    )
    null_variants: tuple[str, ...] = (
        "", "N/A", "NULL", "Unknown", "unknown", "n/a", "NA", "--", "None",
    )
    date_formats: tuple[str, ...] = (
        "%m/%d/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%m-%d-%y",
    )


CONFIG = GenConfig()


# --------------------------------------------------------------------------- #
# Noise-injection helpers
# --------------------------------------------------------------------------- #

class NoiseInjector:
    """Deterministic (seeded) noise helpers used to simulate raw source-system defects."""

    def __init__(self, rng: random.Random, np_rng: np.random.Generator, config: GenConfig):
        self.rng = rng
        self.np_rng = np_rng
        self.cfg = config

    def maybe_null(self, value: Any, prob: float | None = None) -> Any:
        p = self.cfg.null_prob if prob is None else prob
        if self.rng.random() < p:
            return self.rng.choice(self.cfg.null_variants)
        return value

    def pad_spaces(self, value: Any, prob: float | None = None) -> Any:
        if value is None:
            return value
        p = self.cfg.space_noise_prob if prob is None else prob
        if self.rng.random() < p:
            style = self.rng.choice(["lead", "trail", "both"])
            s = str(value)
            if style == "lead":
                return "  " + s
            if style == "trail":
                return s + "  "
            return " " + s + " "
        return value

    def mixed_case(self, value: str, prob: float | None = None) -> str:
        p = self.cfg.case_noise_prob if prob is None else prob
        if not isinstance(value, str):
            return value
        if self.rng.random() < p:
            style = self.rng.choice(["upper", "lower", "title"])
            if style == "upper":
                return value.upper()
            if style == "lower":
                return value.lower()
            return value.title()
        return value

    def typo(self, value: str, prob: float | None = None) -> str:
        p = self.cfg.typo_prob if prob is None else prob
        if not isinstance(value, str) or len(value) < 4:
            return value
        if self.rng.random() < p:
            idx = self.rng.randint(1, len(value) - 2)
            chars = list(value)
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
            return "".join(chars)
        return value

    def corrupt_part_no(self, part_no: str) -> str:
        """Simulate common raw-extract corruption of alphanumeric part numbers."""
        choice = self.rng.choice(["scientific_notation", "blank", "truncated", "typo"])
        if choice == "scientific_notation":
            return "0.00E+00"
        if choice == "blank":
            return ""
        if choice == "truncated":
            return part_no[: max(2, len(part_no) - 2)]
        return self.typo(part_no, prob=1.0)

    def random_date_string(self, start_days_ago: int = 900, end_days_ago: int = 0) -> str:
        delta_days = self.rng.randint(end_days_ago, start_days_ago)
        dt = datetime.now() - timedelta(days=delta_days)
        fmt = self.rng.choice(self.cfg.date_formats)
        return dt.strftime(fmt)

    def messy_currency(self, amount: float) -> Any:
        if amount is None or (isinstance(amount, float) and np.isnan(amount)):
            return self.rng.choice(self.cfg.null_variants)
        style = self.rng.choice(["plain", "comma", "rupee_symbol", "rs_prefix", "inr_suffix"])
        if style == "plain":
            return round(amount, 2)
        if style == "comma":
            return f"{amount:,.2f}"
        if style == "rupee_symbol":
            return f"\u20b9{amount:,.2f}"
        if style == "rs_prefix":
            return f"Rs. {amount:,.2f}"
        return f"{amount:,.2f} INR"

    def messy_lead_time(self, days: int) -> Any:
        style = self.rng.choice(["plain", "days_suffix", "d_suffix", "weeks"])
        if style == "plain":
            return days
        if style == "days_suffix":
            return f"{days} days"
        if style == "d_suffix":
            return f"{days}d"
        return f"{round(days / 7, 1)} wks"

    def messy_bool(self, value: bool) -> Any:
        pool_true = ["TRUE", "True", "true", "1", "Y", "Yes"]
        pool_false = ["FALSE", "False", "false", "0", "N", "No"]
        if self.rng.random() < 0.05:
            return self.rng.choice(["Unknown", "unknown", "N/A", ""])
        return self.rng.choice(pool_true if value else pool_false)

    def messy_machine_list(self, raw: str) -> str:
        if not raw:
            return self.rng.choice(self.cfg.null_variants)
        models = [m.strip() for m in raw.split("|") if m.strip()]
        if not models:
            return self.rng.choice(self.cfg.null_variants)
        # occasionally drop or duplicate a model to mimic dirty joins
        if self.rng.random() < 0.10 and len(models) > 1:
            models = models[:-1]
        if self.rng.random() < 0.08:
            models.append(self.rng.choice(models))
        sep = self.rng.choice([",", ";", ", ", " ,", "|"])
        joined = sep.join(models)
        return self.pad_spaces(joined, prob=0.10)

    def messy_reorder_level(self, base: int) -> Any:
        r = self.rng.random()
        if r < 0.05:
            return self.rng.choice(["unknown", "Unknown", "N/A"])
        if r < 0.08:
            return -abs(base)  # invalid negative stock threshold
        if r < 0.10:
            return ""
        return base


# --------------------------------------------------------------------------- #
# Part master loading
# --------------------------------------------------------------------------- #

def load_part_master(path: Path) -> pd.DataFrame:
    logger.info("Loading part master reference file: %s", path)
    df = pd.read_excel(path)
    required_cols = {
        "part_number", "part_description", "part_category",
        "component_sub_category", "fitment_machine_models", "std_lead_time_days",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"part_master_raw.xlsx is missing expected columns: {missing}")
    logger.info("Loaded %d part master rows", len(df))
    return df


# --------------------------------------------------------------------------- #
# Component record generation
# --------------------------------------------------------------------------- #

def allocate_parts_to_components(
    part_master: pd.DataFrame, n_records: int, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Allocate part_no values from the master file to n_records components.
    Sampling is weighted so higher-turnover ('A' class) parts are mapped to
    more components -- mirroring how fast-moving parts get split across
    multiple component/kit definitions in real workshop systems.
    """
    weights = part_master["abc_class"].map({"A": 3.0, "B": 2.0, "C": 1.0}).fillna(1.0)
    weights = weights / weights.sum()
    sampled_idx = rng.choice(part_master.index.values, size=n_records, replace=True, p=weights.values)
    allocated = part_master.loc[sampled_idx].reset_index(drop=True)
    return allocated


def build_component_records(
    part_master: pd.DataFrame, config: GenConfig
) -> pd.DataFrame:
    rng_py = random.Random(config.seed)
    rng_np = np.random.default_rng(config.seed)
    faker = Faker("en_IN")
    Faker.seed(config.seed)

    noise = NoiseInjector(rng_py, rng_np, config)

    allocated = allocate_parts_to_components(part_master, config.n_records, rng_np)

    records: list[dict[str, Any]] = []

    for i in range(config.n_records):
        row = allocated.iloc[i]
        component_id = f"CMP-{i + 1:04d}"

        part_no_raw = str(row["part_number"])
        if rng_py.random() < config.invalid_part_no_prob:
            part_no = noise.corrupt_part_no(part_no_raw)
        else:
            part_no = noise.pad_spaces(noise.mixed_case(part_no_raw, prob=0.08))

        part_name = noise.typo(noise.mixed_case(str(row["part_description"])))
        part_name = noise.pad_spaces(part_name)

        category = noise.mixed_case(str(row["part_category"]))
        sub_category = str(row["component_sub_category"])
        sub_category = noise.maybe_null(noise.mixed_case(sub_category), prob=0.08)

        unit_cost = noise.messy_currency(float(row["std_lead_time_days"]) * 0 + _synthetic_unit_cost(rng_py, row))
        lead_time_days_val = int(row["std_lead_time_days"]) if not pd.isna(row["std_lead_time_days"]) else rng_py.randint(3, 45)
        lead_time_days = noise.maybe_null(noise.messy_lead_time(lead_time_days_val), prob=0.05)

        reorder_base = rng_py.choice([10, 15, 20, 25, 50, 60, 100])
        reorder_level = noise.messy_reorder_level(reorder_base)

        compatible_machine_types = noise.messy_machine_list(str(row["fitment_machine_models"]))

        is_active_val = rng_py.random() < 0.85
        is_active = noise.messy_bool(is_active_val)

        last_updated_dt = noise.maybe_null(noise.random_date_string(), prob=0.08)

        source_system = noise.pad_spaces(rng_py.choice(config.source_systems), prob=0.05)
        data_steward = noise.mixed_case(faker.name(), prob=0.10)
        data_steward = noise.maybe_null(data_steward, prob=0.10)

        records.append(
            {
                "component_id": component_id,
                "part_no": part_no,
                "part_name": part_name,
                "category": category,
                "sub_category": sub_category,
                "unit_cost": unit_cost,
                "lead_time_days": lead_time_days,
                "reorder_level": reorder_level,
                "compatible_machine_types": compatible_machine_types,
                "is_active": is_active,
                "last_updated_dt": last_updated_dt,
                "source_system": source_system,
                "data_steward": data_steward,
            }
        )

    df = pd.DataFrame.from_records(records)
    df = inject_near_duplicates(df, noise, config, rng_py)
    df = df.iloc[: config.n_records].reset_index(drop=True)
    return df


def _synthetic_unit_cost(rng_py: random.Random, row: pd.Series) -> float:
    """Derive a plausible unit cost using part weight and ABC class as proxies."""
    base = float(row.get("unit_weight_kg", 10.0) or 10.0)
    class_multiplier = {"A": 45.0, "B": 25.0, "C": 12.0}.get(row.get("abc_class", "C"), 12.0)
    noise_factor = rng_py.uniform(0.85, 1.25)
    return round(base * class_multiplier * noise_factor, 2)


def inject_near_duplicates(
    df: pd.DataFrame, noise: NoiseInjector, config: GenConfig, rng_py: random.Random
) -> pd.DataFrame:
    """
    Replace a small, controlled fraction of rows with near-duplicates of
    earlier rows (same part_no / part_name, differing case or a mutated
    numeric field) -- mirroring duplicate ingestion from re-run ETL jobs.
    """
    n_dupes = int(len(df) * config.near_duplicate_ratio)
    if n_dupes == 0:
        return df

    dupe_rows = []
    source_positions = rng_py.sample(range(len(df)), k=min(n_dupes, len(df)))

    for pos in source_positions:
        src = df.iloc[pos].to_dict()
        dupe = dict(src)
        dupe["component_id"] = f"CMP-{len(df) + len(dupe_rows) + 1:04d}"
        if isinstance(dupe["part_name"], str):
            dupe["part_name"] = noise.mixed_case(dupe["part_name"], prob=1.0)
        dupe["last_updated_dt"] = noise.random_date_string()
        dupe_rows.append(dupe)

    dupe_df = pd.DataFrame.from_records(dupe_rows)
    combined = pd.concat([df, dupe_df], ignore_index=True)
    return combined


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Bronze-layer component.csv")
    parser.add_argument(
        "--input", type=Path,
        default=Path("D:\gmmco data generation\part_master_raw.xlsx"),
        help="Path to part_master_raw.xlsx",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("component.csv"),
        help="Output path for component.csv",
    )
    parser.add_argument("--n-records", type=int, default=CONFIG.n_records)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = GenConfig(n_records=args.n_records, seed=args.seed)

    part_master = load_part_master(args.input)
    logger.info("Generating %d Bronze-layer component records...", config.n_records)
    component_df = build_component_records(part_master, config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    component_df.to_csv(args.output, index=False)
    logger.info("Wrote %d rows to %s", len(component_df), args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        logger.error("Generation failed: %s", exc)
        sys.exit(1)