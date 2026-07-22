#!/usr/bin/env python3
"""
enrich_job_history.py

Enriches job_history.csv with a validated `machine_id` column sourced from
bronze_layer_machine_fleet.csv. The source machine_serial_no is used only for
matching and is replaced by machine_id in the enriched output.

Matching Strategy
------------------
1. Exact match on normalized machine_serial_no against the Machine Fleet.
2. Fallback (missing/invalid serial): match on branch_id, preferring the same
   machine_type when multiple candidates exist in that branch, then randomly
   selecting among the remaining candidates.
3. If no machine exists for the branch at all, machine_id is set to NULL and
   the record is logged to an exception report.

Referential Integrity
----------------------
Every non-null machine_id assigned:
  - Exists in bronze_layer_machine_fleet.csv
  - Belongs to the same branch_id as the job record

Outputs
-------
- job_history_enriched.csv   : Job History columns with machine_serial_no replaced by machine_id
- unmatched_exceptions.csv   : job_id rows that could not receive a machine_id
- Console/log summary of match statistics

Usage
-----
    python enrich_job_history.py \
        --job-history job_history.csv \
        --machine-fleet bronze_layer_machine_fleet.xlsx \
        --branch branch_bronze.csv \
        --output job_history_enriched.csv
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

RANDOM_SEED = 42
ASSET_DIR = Path("workload_forecast_demand_assets")

# Tokens that should be treated as "missing" once normalized (upper, stripped)
NULL_TOKENS = {
    "", "NULL", "NAN", "NA", "N/A", "NONE", "UNKNOWN", "NIL", "-", "--",
}

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(message)s"

logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
logger = logging.getLogger("job_history_enricher")


# --------------------------------------------------------------------------- #
# Utility / Normalization Functions
# --------------------------------------------------------------------------- #

def normalize_token(value) -> Optional[str]:
    """
    Normalize a raw string value for matching purposes.

    - Strips leading/trailing whitespace.
    - Collapses common null-like tokens (NULL, null, N/A, NA, Unknown, blank,
      etc.) to None.
    - Preserves original casing of legitimate values (only used for equality
      comparisons via an uppercased key internally).

    Returns None if the value should be treated as missing/invalid.
    """
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None

    text = str(value).strip()
    if text.upper() in NULL_TOKENS:
        return None
    return text


def is_missing(value) -> bool:
    """
    True if a (possibly already-normalized) value should be treated as
    missing. Handles Python None, the empty-string sentinel used by
    normalize_series, and any stray NaN floats pandas may introduce.
    """
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value == "":
        return True
    return False


def normalize_series(series: pd.Series) -> pd.Series:
    """
    Apply normalize_token across a pandas Series.

    NOTE: pandas' Series.map silently upcasts a returned Python None to
    np.nan (a float) for object-dtype columns, which then breaks any
    downstream `.upper()` / string calls. To avoid that coercion entirely,
    normalize_token's None result is remapped here to the empty string "",
    which is treated as missing by all consuming logic via `is_missing`.
    """
    return series.map(lambda v: normalize_token(v) or "")


def resolve_input_path(path: Path) -> Path:
    """
    Resolve an input path, allowing the default .csv argument to use a
    same-named Excel workbook when that is the file present in the workspace.
    """
    if path.exists():
        return path

    if path.suffix.lower() == ".csv":
        for suffix in (".xlsx", ".xls"):
            alternate_path = path.with_suffix(suffix)
            if alternate_path.exists():
                logger.warning(
                    "Input file '%s' not found; using '%s' instead.",
                    path, alternate_path,
                )
                return alternate_path

    raise FileNotFoundError(f"Required input file not found: {path}")


def load_table(
    path: Path,
    required_columns: list[str],
    column_aliases: Optional[dict[str, str]] = None,
) -> pd.DataFrame:
    """Load a CSV/Excel file and validate that required columns are present."""
    resolved_path = resolve_input_path(path)

    if resolved_path.suffix.lower() == ".csv":
        df = pd.read_csv(resolved_path, dtype=str, keep_default_na=False, encoding="utf-8")
    elif resolved_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(resolved_path, dtype=str, keep_default_na=False)
    else:
        raise ValueError(f"Unsupported input file type for '{resolved_path}'. Use CSV, XLSX, or XLS.")

    if column_aliases:
        rename_map = {
            source: target
            for source, target in column_aliases.items()
            if source in df.columns and target not in df.columns
        }
        df = df.rename(columns=rename_map)

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"'{resolved_path.name}' is missing required columns: {missing}")

    logger.info("Loaded '%s' with %d rows, %d columns.", resolved_path.name, len(df), len(df.columns))
    return df


# --------------------------------------------------------------------------- #
# Core Enrichment Logic
# --------------------------------------------------------------------------- #

class MachineFleetIndex:
    """
    Builds lookup structures over the Machine Fleet dataset to support:
      - O(1) exact serial-number matching
      - Branch-level candidate retrieval (optionally filtered by machine_type)
    """

    def __init__(self, fleet_df: pd.DataFrame):
        self.fleet_df = fleet_df.copy()

        # Normalized helper columns (do not mutate original data columns)
        self.fleet_df["_norm_serial"] = normalize_series(self.fleet_df["machine_serial_no"])
        self.fleet_df["_norm_branch"] = normalize_series(self.fleet_df["branch_id"])
        self.fleet_df["_norm_type"] = normalize_series(self.fleet_df["machine_type"])

        # Exact serial -> machine_id (case-insensitive key)
        self._serial_to_machine: dict[str, dict] = {}
        for _, row in self.fleet_df.iterrows():
            serial = row["_norm_serial"]
            if not is_missing(serial):
                key = serial.upper()
                # First occurrence wins; duplicates are logged, not overwritten.
                if key not in self._serial_to_machine:
                    self._serial_to_machine[key] = {
                        "machine_id": row["machine_id"],
                        "branch_id": row["_norm_branch"],
                    }
                else:
                    logger.warning(
                        "Duplicate machine_serial_no '%s' found in Machine Fleet; "
                        "keeping first occurrence (machine_id=%s).",
                        serial, self._serial_to_machine[key]["machine_id"],
                    )

        # branch_id -> list of machine records (as dicts) for fallback matching
        self._branch_to_machines: dict[str, list[dict]] = {}
        for _, row in self.fleet_df.iterrows():
            branch = row["_norm_branch"]
            if is_missing(branch):
                continue
            self._branch_to_machines.setdefault(branch.upper(), []).append({
                "machine_id": row["machine_id"],
                "machine_type": row["_norm_type"],
            })

        self.valid_machine_ids = set(self.fleet_df["machine_id"])

    def match_by_serial(self, serial: Optional[str]) -> Optional[dict]:
        if is_missing(serial):
            return None
        return self._serial_to_machine.get(serial.upper())

    def candidates_for_branch(self, branch_id: Optional[str], machine_type: Optional[str]) -> list[dict]:
        if is_missing(branch_id):
            return []
        candidates = self._branch_to_machines.get(branch_id.upper(), [])
        if not candidates:
            return []

        if not is_missing(machine_type):
            same_type = [
                c for c in candidates
                if not is_missing(c["machine_type"]) and c["machine_type"].upper() == machine_type.upper()
            ]
            if same_type:
                return same_type

        return candidates


class EnrichmentStats:
    """Tracks summary counters for the enrichment run."""

    def __init__(self):
        self.exact_matches = 0
        self.branch_type_matches = 0
        self.branch_matches = 0
        self.unmatched = 0
        self.total = 0

    def as_dict(self) -> dict:
        return {
            "total_records": self.total,
            "exact_serial_matches": self.exact_matches,
            "branch_level_matches (type-preferred + generic)": self.branch_type_matches + self.branch_matches,
            "branch_level_matches_same_type": self.branch_type_matches,
            "branch_level_matches_generic": self.branch_matches,
            "unmatched_records": self.unmatched,
        }

    def log_summary(self):
        logger.info("=" * 60)
        logger.info("ENRICHMENT SUMMARY")
        logger.info("=" * 60)
        for key, value in self.as_dict().items():
            logger.info("%-45s : %d", key, value)
        logger.info("=" * 60)


def assign_machine_ids(
    job_df: pd.DataFrame,
    fleet_index: MachineFleetIndex,
    rng: random.Random,
) -> tuple[pd.DataFrame, EnrichmentStats, pd.DataFrame]:
    """
    Iterates over job_history records and assigns a machine_id per the
    documented business rules. Returns the enriched dataframe, run
    statistics, and a dataframe of exception (unmatched) records.
    """
    stats = EnrichmentStats()
    machine_ids: list[Optional[str]] = []
    exceptions: list[dict] = []

    # Precompute normalized job-level fields without mutating originals
    norm_serials = normalize_series(job_df["machine_serial_no"])
    norm_branches = normalize_series(job_df["branch_id"])
    has_machine_type_col = "machine_type" in job_df.columns
    norm_job_types = normalize_series(job_df["machine_type"]) if has_machine_type_col else pd.Series([""] * len(job_df))

    for idx in range(len(job_df)):
        stats.total += 1
        job_id = job_df.iloc[idx]["job_id"] if "job_id" in job_df.columns else idx
        serial = norm_serials.iloc[idx]
        branch = norm_branches.iloc[idx]
        job_machine_type = norm_job_types.iloc[idx]

        assigned_id: Optional[str] = None

        # --- Primary matching: exact serial number ---
        match = fleet_index.match_by_serial(serial)
        if match is not None:
            # Enforce referential integrity: branch must agree when both known
            if is_missing(branch) or is_missing(match["branch_id"]) or match["branch_id"].upper() == branch.upper():
                assigned_id = match["machine_id"]
                stats.exact_matches += 1
            else:
                logger.warning(
                    "job_id=%s: serial matched machine_id=%s but branch mismatch "
                    "(job branch=%s, machine branch=%s). Falling back to branch match.",
                    job_id, match["machine_id"], branch, match["branch_id"],
                )

        # --- Secondary matching: branch-level fallback ---
        if assigned_id is None:
            candidates = fleet_index.candidates_for_branch(branch, job_machine_type)
            if candidates:
                chosen = rng.choice(candidates)
                assigned_id = chosen["machine_id"]
                if not is_missing(job_machine_type) and not is_missing(chosen["machine_type"]) \
                        and chosen["machine_type"].upper() == job_machine_type.upper():
                    stats.branch_type_matches += 1
                else:
                    stats.branch_matches += 1
            else:
                # --- No machines available in branch: unmatched ---
                stats.unmatched += 1
                exceptions.append({
                    "job_id": job_id,
                    "branch_id": branch,
                    "machine_serial_no": job_df.iloc[idx]["machine_serial_no"],
                    "reason": "No machines available for branch in Machine Fleet",
                })

        machine_ids.append(assigned_id)

    enriched_df = job_df.copy()
    enriched_df["machine_id"] = machine_ids
    enriched_df = enriched_df.drop(columns=["machine_serial_no"])

    exceptions_df = pd.DataFrame(exceptions, columns=["job_id", "branch_id", "machine_serial_no", "reason"])

    return enriched_df, stats, exceptions_df


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #

def validate_enrichment(
    original_job_df: pd.DataFrame,
    enriched_df: pd.DataFrame,
    fleet_index: MachineFleetIndex,
) -> None:
    """
    Runs post-enrichment validation checks and raises AssertionError on
    any violation of the required invariants.
    """
    # Row count preserved
    if len(enriched_df) != len(original_job_df):
        raise AssertionError(
            f"Row count mismatch after enrichment: original={len(original_job_df)}, "
            f"enriched={len(enriched_df)}"
        )

    # All original columns except machine_serial_no are preserved
    expected_original_cols = set(original_job_df.columns) - {"machine_serial_no"}
    missing_cols = expected_original_cols - set(enriched_df.columns)
    if missing_cols:
        raise AssertionError(f"Original columns missing after enrichment: {missing_cols}")

    if "machine_serial_no" in enriched_df.columns:
        raise AssertionError("machine_serial_no should not be present in enriched output.")

    # machine_serial_no is replaced by machine_id
    added_cols = set(enriched_df.columns) - expected_original_cols
    if added_cols != {"machine_id"}:
        raise AssertionError(f"Unexpected columns added beyond machine_id: {added_cols}")

    # Referential integrity: every non-null machine_id must exist in fleet
    non_null = enriched_df["machine_id"].dropna()
    invalid_ids = set(non_null) - fleet_index.valid_machine_ids
    if invalid_ids:
        raise AssertionError(f"machine_id values not present in Machine Fleet: {invalid_ids}")

    # Branch alignment check for exact/branch matches
    fleet_branch_map = fleet_index.fleet_df.set_index("machine_id")["_norm_branch"].to_dict()
    mismatches = []
    for _, row in enriched_df.iterrows():
        mid = row["machine_id"]
        if pd.isna(mid) or mid is None or mid == "":
            continue
        job_branch = normalize_token(row["branch_id"])
        fleet_branch = fleet_branch_map.get(mid)
        if job_branch is not None and fleet_branch is not None and job_branch.upper() != fleet_branch.upper():
            mismatches.append((row.get("job_id", "?"), mid, job_branch, fleet_branch))

    if mismatches:
        raise AssertionError(f"Branch mismatch detected for {len(mismatches)} records: {mismatches[:5]} ...")

    logger.info("Validation passed: row count, columns, referential integrity, and branch alignment OK.")


# --------------------------------------------------------------------------- #
# Main Orchestration
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich Job History with validated machine_id.")
    parser.add_argument("--job-history", type=Path, default=ASSET_DIR / "job_history.csv")
    parser.add_argument("--machine-fleet", type=Path, default=ASSET_DIR / "bronze_layer_machine_fleet.xlsx")
    parser.add_argument("--branch", type=Path, default=ASSET_DIR / "branch_bronze.csv")
    parser.add_argument("--output", type=Path, default=Path("job_history_enriched.csv"))
    parser.add_argument("--exceptions-output", type=Path, default=Path("unmatched_exceptions.csv"))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rng = random.Random(args.seed)

    try:
        job_df = load_table(
            args.job_history,
            required_columns=["job_id", "branch_id", "machine_serial_no"],
        )
        fleet_df = load_table(
            args.machine_fleet,
            required_columns=["machine_id", "machine_serial_no", "branch_id", "machine_type"],
            column_aliases={
                "serial_no": "machine_serial_no",
                "home_branch_id": "branch_id",
            },
        )
        # branch_bronze.csv is loaded for completeness/context validation,
        # though branch matching itself relies on branch_id already present
        # in both Job History and Machine Fleet.
        _branch_df = load_table(args.branch, required_columns=["branch_id"])

    except (FileNotFoundError, ValueError) as exc:
        logger.error("Input validation failed: %s", exc)
        return 1

    fleet_index = MachineFleetIndex(fleet_df)

    enriched_df, stats, exceptions_df = assign_machine_ids(job_df, fleet_index, rng)

    try:
        validate_enrichment(job_df, enriched_df, fleet_index)
    except AssertionError as exc:
        logger.error("Post-enrichment validation FAILED: %s", exc)
        return 1

    # Persist outputs
    enriched_df.to_csv(args.output, index=False, header=True, encoding="utf-8")

    if not exceptions_df.empty:
        exceptions_df.to_csv(args.exceptions_output, index=False, header=True, encoding="utf-8")
        logger.warning(
            "%d unmatched record(s) written to exception report: %s",
            len(exceptions_df), args.exceptions_output,
        )
    else:
        logger.info("No unmatched records. No exception report generated.")

    stats.log_summary()
    logger.info("Enriched dataset written to: %s", args.output)

    return 0


if __name__ == "__main__":
    sys.exit(main())
