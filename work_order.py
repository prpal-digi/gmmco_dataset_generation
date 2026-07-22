#!/usr/bin/env python3
"""
generate_workorder_bronze.py

Bronze-layer (raw ingestion) generator for the Work Order dataset used by
the workshop / heavy-equipment overhaul operations domain.

Reads job_history.csv (the system-of-record job ledger) and fans each
selected job out into 3-5 related work orders (diagnosis, parts-pending,
rework, warranty follow-up, etc.) -- mirroring how a single job commonly
spawns multiple WO tickets in a live workshop-management system.
job_id, machine_id (sourced from machine_serial_no), branch_id, and
workshop_id (derived 1:1 from branch_id) are propagated consistently from
the parent job to every work order beneath it, then deliberately corrupted
on a small fraction of rows to simulate raw source-system defects.

Usage:
    python generate_workorder_bronze.py \
        --input /mnt/user-data/uploads/job_history.csv \
        --output /mnt/user-data/outputs/work_order.csv \
        --n-records 6000 \
        --seed 42
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from dataclasses import dataclass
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
logger = logging.getLogger("workorder_bronze_generator")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class GenConfig:
    n_records: int = 6000
    seed: int = 42
    min_wo_per_job: int = 3
    max_wo_per_job: int = 5
    null_prob: float = 0.06
    space_noise_prob: float = 0.14
    case_noise_prob: float = 0.28
    typo_prob: float = 0.05
    invalid_fk_prob: float = 0.03
    near_duplicate_ratio: float = 0.04
    null_variants: tuple[str, ...] = (
        "", "N/A", "NULL", "Unknown", "unknown", "n/a", "NA", "--", "None",
    )
    date_formats: tuple[str, ...] = (
        "%m/%d/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%m-%d-%y",
    )
    job_type_map: dict[str, str] = None  # set in __post_init__ substitute below
    priority_values: tuple[str, ...] = ("Critical", "High", "Medium", "Low")
    status_values: tuple[str, ...] = (
        "Open", "In-Progress", "Pending-Parts", "Closed", "Cancelled",
    )
    wo_job_types: tuple[str, ...] = (
        "Breakdown", "PM", "PDI", "Overhaul", "Warranty", "AMC",
    )
    sla_by_priority: dict[str, int] = None


CONFIG = GenConfig(
    job_type_map={
        "Breakdown": "Breakdown",
        "Overhaul": "Overhaul",
        "Preventive Maintenance": "PM",
        "Warranty": "Warranty",
        "Corrective Maintenance": "Breakdown",
    },
    sla_by_priority={"Critical": 24, "High": 48, "Medium": 72, "Low": 120},
)

COMPLAINT_TEMPLATES: dict[str, list[str]] = {
    "Hydraulic": [
        "Hydraulic arm not lifting",
        "Hydraulic pump leaking oil",
        "Slow response on boom cylinder",
        "Hydraulic pressure drop under load",
        "Bucket cylinder seal failure",
    ],
    "Engine": [
        "Engine overheating during operation",
        "Excessive smoke from exhaust",
        "Engine fails to start",
        "Loss of power under load",
        "Unusual knocking noise from engine bay",
    ],
    "Electrical": [
        "Dashboard warning lights not functioning",
        "Battery not holding charge",
        "Starter motor intermittent fault",
        "Wiring harness short circuit",
        "Alternator not charging",
    ],
    "Transmission": [
        "Gear shifting delay",
        "Transmission fluid leak",
        "Unusual noise while shifting gears",
        "Clutch slipping under load",
        "Transmission overheating",
    ],
}


# --------------------------------------------------------------------------- #
# Noise-injection helpers
# --------------------------------------------------------------------------- #

class NoiseInjector:
    def __init__(self, rng: random.Random, config: GenConfig):
        self.rng = rng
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

    def corrupt_fk(self, value: str) -> str:
        choice = self.rng.choice(["truncate", "typo", "blank", "case"])
        if choice == "truncate":
            return value[: max(2, len(value) - 3)]
        if choice == "typo":
            return self.typo(value, prob=1.0)
        if choice == "blank":
            return ""
        return value.lower()

    def messy_date_string(self, dt: datetime) -> str:
        fmt = self.rng.choice(self.cfg.date_formats)
        return dt.strftime(fmt)

    def messy_bool_like(self, value: bool) -> Any:
        pool_true = ["TRUE", "True", "true", "1", "Y", "Yes"]
        pool_false = ["FALSE", "False", "false", "0", "N", "No"]
        if self.rng.random() < 0.04:
            return self.rng.choice(["Unknown", "unknown", "N/A", ""])
        return self.rng.choice(pool_true if value else pool_false)


# --------------------------------------------------------------------------- #
# Job history loading & job selection
# --------------------------------------------------------------------------- #

def load_job_history(path: Path) -> pd.DataFrame:
    logger.info("Loading job history reference file: %s", path)
    df = pd.read_csv(path)
    required = {
        "job_id", "branch_id", "machine_serial_no", "job_type", "job_priority",
        "job_status", "component_category", "receipt_date", "completion_date",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"job_history.csv is missing expected columns: {missing}")
    df["receipt_date"] = pd.to_datetime(
        df["receipt_date"], format="mixed", errors="coerce"
    )
    df["completion_date"] = pd.to_datetime(
        df["completion_date"], format="mixed", errors="coerce"
    )
    if df["receipt_date"].isna().any():
        bad_values = df.loc[df["receipt_date"].isna(), "receipt_date"].drop_duplicates().astype(str).tolist()
        raise ValueError(
            f"Unable to parse receipt_date values: {bad_values[:10]}"
        )
    logger.info("Loaded %d job history rows", len(df))
    return df


def determine_work_order_counts(n_jobs: int, config: GenConfig, rng: np.random.Generator) -> np.ndarray:
    """Assign each selected job a work-order count in [min,max] such that the
    counts sum exactly to config.n_records."""
    counts = rng.integers(config.min_wo_per_job, config.max_wo_per_job + 1, size=n_jobs)
    target = config.n_records
    diff = target - counts.sum()

    idx_order = rng.permutation(n_jobs)
    i = 0
    while diff != 0 and i < len(idx_order) * 10:
        j = idx_order[i % len(idx_order)]
        if diff > 0 and counts[j] < config.max_wo_per_job:
            counts[j] += 1
            diff -= 1
        elif diff < 0 and counts[j] > config.min_wo_per_job:
            counts[j] -= 1
            diff += 1
        i += 1
    if diff != 0:
        raise RuntimeError("Unable to balance work-order counts to target n_records.")
    return counts


def select_jobs(
    job_history: pd.DataFrame, base_target: int, config: GenConfig, rng: np.random.Generator
) -> pd.DataFrame:
    max_possible_jobs = base_target // config.min_wo_per_job
    n_jobs = min(max_possible_jobs, len(job_history))
    sampled = job_history.sample(n=n_jobs, random_state=int(rng.integers(0, 1_000_000)))
    sampled = sampled.reset_index(drop=True)

    base_config = GenConfig(
        n_records=base_target,
        min_wo_per_job=config.min_wo_per_job,
        max_wo_per_job=config.max_wo_per_job,
    )
    counts = determine_work_order_counts(len(sampled), base_config, rng)
    sampled["_wo_count"] = counts
    return sampled


# --------------------------------------------------------------------------- #
# Work order record generation
# --------------------------------------------------------------------------- #

def build_work_order_records(job_history: pd.DataFrame, config: GenConfig) -> pd.DataFrame:
    rng_py = random.Random(config.seed)
    rng_np = np.random.default_rng(config.seed)
    faker = Faker("en_IN")
    Faker.seed(config.seed)

    noise = NoiseInjector(rng_py, config)

    n_dupes = int(config.n_records * config.near_duplicate_ratio)
    base_target = config.n_records - n_dupes

    selected_jobs = select_jobs(job_history, base_target, config, rng_np)
    logger.info(
        "Selected %d jobs from job_history to fan out into %d base work orders "
        "(+%d near-duplicate rows added on top = %d total)",
        len(selected_jobs), base_target, n_dupes, config.n_records,
    )

    records: list[dict[str, Any]] = []
    wo_seq = 1

    for _, job in selected_jobs.iterrows():
        job_id = str(job["job_id"])
        machine_id = str(job["machine_serial_no"])
        branch_id = str(job["branch_id"])
        workshop_id = f"WS-{branch_id}"
        component_cat = job["component_category"]
        mapped_job_type = config.job_type_map.get(job["job_type"], "Breakdown")
        priority = job["job_priority"]
        receipt_dt = job["receipt_date"]
        completion_dt = job["completion_date"]
        if pd.isna(completion_dt):
            completion_dt = receipt_dt + timedelta(days=1)
        span_days = max(int((completion_dt - receipt_dt).days), 1)

        n_wo = int(job["_wo_count"])

        for k in range(n_wo):
            wo_id_core = f"WO-{receipt_dt.year}-{branch_id}-{wo_seq:05d}"
            wo_seq += 1

            offset_days = rng_py.randint(0, span_days)
            wo_date_dt = receipt_dt + timedelta(days=offset_days)

            # first WO usually matches the parent job's type; follow-ups vary
            if k == 0:
                job_type_val = mapped_job_type
            else:
                job_type_val = rng_py.choice(
                    [mapped_job_type] + list(config.wo_job_types)
                )

            status_val = rng_py.choices(
                config.status_values, weights=[15, 20, 15, 40, 10], k=1
            )[0]
            if job["job_status"] == "Cancelled" and rng_py.random() < 0.5:
                status_val = "Cancelled"

            complaint_pool = COMPLAINT_TEMPLATES.get(component_cat, ["General inspection required"])
            complaint = rng_py.choice(complaint_pool)

            amc_id = None
            if job_type_val == "AMC" or rng_py.random() < 0.08:
                amc_id = f"AMC-{rng_py.randint(1000, 9999)}"

            opened_dt = datetime.combine(wo_date_dt.date(), datetime.min.time()) + timedelta(
                hours=rng_py.randint(6, 18), minutes=rng_py.randint(0, 59)
            )
            closed_dt = None
            if status_val == "Closed":
                closed_dt = opened_dt + timedelta(
                    hours=rng_py.randint(4, 96), minutes=rng_py.randint(0, 59)
                )

            sla_target = config.sla_by_priority.get(priority, 72)

            created_by = f"EMP-{rng_py.randint(1, 999):05d}"

            # ---- apply FK corruption occasionally (simulating broken raw joins) ----
            out_job_id = job_id
            out_machine_id = machine_id
            out_branch_id = branch_id
            out_workshop_id = workshop_id

            if rng_py.random() < config.invalid_fk_prob:
                out_job_id = noise.corrupt_fk(job_id)
            if rng_py.random() < config.invalid_fk_prob:
                out_machine_id = noise.corrupt_fk(machine_id)
            if rng_py.random() < config.invalid_fk_prob:
                out_branch_id = noise.corrupt_fk(branch_id)
            if rng_py.random() < config.invalid_fk_prob:
                out_workshop_id = noise.corrupt_fk(workshop_id)

            record = {
                "wo_id": noise.pad_spaces(noise.mixed_case(wo_id_core, prob=0.05)),
                "Job_id": noise.pad_spaces(out_job_id, prob=0.08),
                "machine_id": noise.pad_spaces(noise.mixed_case(out_machine_id, prob=0.06)),
                "workshop_id": noise.pad_spaces(noise.mixed_case(out_workshop_id, prob=0.08)),
                "branch_id": noise.pad_spaces(out_branch_id, prob=0.08),
                "wo_date": noise.maybe_null(noise.messy_date_string(wo_date_dt), prob=0.04),
                "job_type": noise.mixed_case(job_type_val, prob=0.25),
                "priority": noise.mixed_case(priority, prob=0.2),
                "status": noise.mixed_case(status_val, prob=0.2),
                "complaint_desc": noise.maybe_null(
                    noise.typo(noise.pad_spaces(complaint, prob=0.1)), prob=0.05
                ),
                "amc_id": amc_id if amc_id else rng_py.choice(config.null_variants),
                "wo_opened_dt": noise.maybe_null(opened_dt.strftime("%Y-%m-%d %H:%M:%S"), prob=0.04),
                "wo_closed_dt": (
                    closed_dt.strftime("%Y-%m-%d %H:%M:%S")
                    if closed_dt
                    else rng_py.choice(config.null_variants)
                ),
                "sla_target_hrs": noise.maybe_null(sla_target, prob=0.05),
                "created_by": noise.pad_spaces(created_by, prob=0.06),
            }
            records.append(record)

    df = pd.DataFrame.from_records(records)
    df = inject_near_duplicates(df, noise, config, rng_py, n_dupes)
    assert len(df) == config.n_records, f"Row count drift: got {len(df)}, expected {config.n_records}"
    return df


def inject_near_duplicates(
    df: pd.DataFrame, noise: NoiseInjector, config: GenConfig, rng_py: random.Random,
    n_dupes: int,
) -> pd.DataFrame:
    """Append near-duplicates of randomly chosen existing rows (re-ingested WO
    tickets with a mutated status/casing) ON TOP of the base rows, so every
    job's original work-order count is preserved intact."""
    if n_dupes <= 0:
        return df

    dupe_rows = []
    source_positions = rng_py.sample(range(len(df)), k=min(n_dupes, len(df)))
    for idx, pos in enumerate(source_positions):
        src = df.iloc[pos].to_dict()
        dupe = dict(src)
        dupe["wo_id"] = str(dupe["wo_id"]).strip() + f"-D{idx}"
        if isinstance(dupe["status"], str):
            dupe["status"] = noise.mixed_case(dupe["status"], prob=1.0)
        dupe_rows.append(dupe)

    dupe_df = pd.DataFrame.from_records(dupe_rows)
    combined = pd.concat([df, dupe_df], ignore_index=True)
    return combined


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Bronze-layer work_order.csv")
    parser.add_argument(
        "--input", type=Path,
        default=Path(r"D:\gmmco data generation\job_history.csv"),
        help="Path to job_history.csv",
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path(r"D:\gmmco data generation\work_order.csv"),
        help="Output path for work_order.csv",
    )
    parser.add_argument("--n-records", type=int, default=CONFIG.n_records)
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = GenConfig(
        n_records=args.n_records,
        seed=args.seed,
        job_type_map=CONFIG.job_type_map,
        sla_by_priority=CONFIG.sla_by_priority,
    )

    job_history = load_job_history(args.input)
    logger.info("Generating %d Bronze-layer work order records...", config.n_records)
    wo_df = build_work_order_records(job_history, config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    wo_df.to_csv(args.output, index=False)
    logger.info("Wrote %d rows to %s", len(wo_df), args.output)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        logger.error("Generation failed: %s", exc)
        sys.exit(1)
