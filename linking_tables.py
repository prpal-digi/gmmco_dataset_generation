"""
Generates three derived datasets from your existing masters:
  1. part_component_link.csv        (component_id -> part_number)
  2. machine_component_link.csv     (machine_id -> component_id)
  3. component_consumption_data.csv (simulated usage/replacement events)

INPUT (edit these paths):
  part_master.csv       - part_number, part_description, part_category,
                           component_sub_category, fitment_machine_models,
                           std_lead_time_days, moq, abc_class,
                           vendor_id_primary, unit_weight_kg,
                           avg_life_smu_hours, is_consumable, superseded_by
  machine_master.csv    - machine_id, serial_no, machine_type_id,
                           home_branch_id, Mfg_year, commission_date,
                           machine_complexity_rating, enginee_hours,
                           avg_repair_complexity_score, last_service_date,
                           warranty_date, contact_phone, service_technician,
                           fuel_type, odometer_unit
  component_master.csv  - component_id, part_no, part_name, category,
                           sub_category, unit_cost, lead_time_days,
                           reorder_level, compatible_machine_types,
                           is_active, last_updated_dt, source_system,
                           data_steward

OUTPUT (written to ./output/):
  part_component_link.csv
  machine_component_link.csv
  component_consumption_data.csv
  data_quality_report.txt   <- READ THIS FIRST if row counts look off

Run:
  pip install pandas numpy --break-system-packages
  python generate_linking_and_consumption_data.py
"""

import random
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

# =====================================================================
# CONFIG - edit these to match your real file locations
# =====================================================================
PART_MASTER_PATH = "part_master_raw.csv"
MACHINE_MASTER_PATH = "machine_master.csv"
COMPONENT_MASTER_PATH = "component.csv"

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

CONSUMPTION_HISTORY_MONTHS = 12  # how far back to simulate consumption events
QA_LOG = []  # collects data-quality notes, written to data_quality_report.txt


def _log(msg: str):
    print(msg)
    QA_LOG.append(msg)


# =====================================================================
# CLEANING HELPERS
# =====================================================================

def clean_currency(val):
    """'Rs. 5,232.58' / '5,326.02 INR' / 1688.69 -> 1688.69 (float)"""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val)
    s = re.sub(r"[^\d.]", "", s)  # strip Rs./INR/commas/spaces
    try:
        return float(s) if s else np.nan
    except ValueError:
        return np.nan


def clean_days(val):
    """'10 days' / '45 days' / '60d' / 14 -> 60 (int)"""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return int(val)
    match = re.search(r"(\d+)", str(val))
    return int(match.group(1)) if match else np.nan


def clean_engine_hours(val):
    """'16270' / '5396.2' / '3.7k hrs' / '7345.4 hrs' -> float hours"""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip().lower().replace("hrs", "").replace("hr", "").strip()
    multiplier = 1000.0 if s.endswith("k") else 1.0
    s = s.rstrip("k").strip()
    try:
        return float(s) * multiplier
    except ValueError:
        return np.nan


def clean_id(val):
    """Strip whitespace, uppercase - used for all *_id / part_no fields."""
    if pd.isna(val):
        return None
    return str(val).strip().upper()


def normalize_machine_type(val):
    """'CAT 320' -> '320' ; 'C9' -> 'C9' ; strips CAT prefix + whitespace,
    uppercases, so it can be matched against compatible_machine_types
    tokens like '795F', 'C9', '14M'."""
    if pd.isna(val):
        return None
    s = str(val).strip().upper()
    s = re.sub(r"^CAT\s+", "", s)
    return s


def split_machine_types(val):
    """'795F,D9T,773F,390F' or 'C9;980H;C15' -> ['795F','D9T','773F','390F']"""
    if pd.isna(val):
        return []
    tokens = re.split(r"[;,]", str(val))
    return [normalize_machine_type(t) for t in tokens if t.strip()]


def parse_flexible_date(val):
    """Handles '23-01-2026', '1/16/2026', '10/22/2025', '  10/9/2024',
    '3/1/2021 0:00' etc. Returns pandas Timestamp or NaT."""
    if pd.isna(val):
        return pd.NaT
    s = str(val).strip()
    for fmt in ("%d-%m-%Y", "%m/%d/%Y %H:%M", "%m/%d/%Y", "%d/%m/%Y",
                "%Y-%m-%d", "%d/%m/%Y %H:%M"):
        try:
            return pd.to_datetime(s, format=fmt)
        except (ValueError, TypeError):
            continue
    # last resort - let pandas guess, but flag it
    parsed = pd.to_datetime(s, errors="coerce", dayfirst=False)
    return parsed


def clean_bool(val):
    if pd.isna(val):
        return False
    return str(val).strip().upper() == "TRUE"


# =====================================================================
# LOAD + CLEAN MASTERS
# =====================================================================

def load_part_master(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]

    df["part_number"] = df["part_number"].apply(clean_id)
    df["unit_weight_kg"] = pd.to_numeric(df["unit_weight_kg"], errors="coerce")
    df["avg_life_smu_hours"] = pd.to_numeric(df["avg_life_smu_hours"], errors="coerce")
    df["std_lead_time_days"] = df["std_lead_time_days"].apply(clean_days)
    df["moq"] = pd.to_numeric(df["moq"], errors="coerce").fillna(1).astype(int)
    df["is_consumable"] = df["is_consumable"].apply(clean_bool)
    df["fitment_machine_models_list"] = df["fitment_machine_models"].apply(
        lambda v: [normalize_machine_type(x) for x in str(v).split("|")] if pd.notna(v) else []
    )

    before = len(df)
    df = df.drop_duplicates(subset=["part_number"]).reset_index(drop=True)
    if len(df) < before:
        _log(f"[part_master] dropped {before - len(df)} duplicate part_number rows")

    missing_life = df["avg_life_smu_hours"].isna().sum()
    if missing_life:
        _log(f"[part_master] {missing_life} parts missing avg_life_smu_hours "
             f"(likely non-wear parts, e.g. seals) - consumption sim will use a category-level default for these")

    return df


def load_machine_master(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]

    df["machine_id"] = df["machine_id"].apply(clean_id)

    before = len(df)
    df = df.drop_duplicates(subset=["machine_id"]).reset_index(drop=True)
    if len(df) < before:
        _log(f"[machine_master] dropped {before - len(df)} duplicate machine_id rows "
             f"(source file had repeated IDs, e.g. M-00010, M-00031, M-00043...)")

    df["machine_type_norm"] = df["machine_type_id"].apply(normalize_machine_type)
    df["engine_hours_clean"] = df["enginee_hours"].apply(clean_engine_hours)
    df["commission_date"] = df["commission_date"].apply(parse_flexible_date)
    df["last_service_date"] = df["last_service_date"].apply(parse_flexible_date)
    df["warranty_date"] = df["warranty_date"].apply(parse_flexible_date)
    df["odometer_unit_norm"] = df["odometer_unit"].str.strip().str.lower().replace(
        {"kms": "km", "hrs": "hrs", "hr": "hrs"}
    )

    missing_hours = df["engine_hours_clean"].isna().sum()
    if missing_hours:
        _log(f"[machine_master] {missing_hours} machines have unparseable enginee_hours - "
             f"these will be excluded from consumption simulation until fixed")

    return df


def load_component_master(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]

    df["component_id"] = df["component_id"].apply(clean_id)
    df["part_no_clean"] = df["part_no"].apply(clean_id)
    df["unit_cost_clean"] = df["unit_cost"].apply(clean_currency)
    df["lead_time_days_clean"] = df["lead_time_days"].apply(clean_days)
    df["reorder_level"] = pd.to_numeric(df["reorder_level"], errors="coerce").fillna(0).astype(int)
    df["is_active"] = df["is_active"].apply(clean_bool)
    df["last_updated_dt"] = df["last_updated_dt"].apply(parse_flexible_date)
    df["compatible_machine_types_list"] = df["compatible_machine_types"].apply(split_machine_types)

    before = len(df)
    df = df.drop_duplicates(subset=["component_id"]).reset_index(drop=True)
    if len(df) < before:
        _log(f"[component_master] dropped {before - len(df)} duplicate component_id rows")

    missing_cost = df["unit_cost_clean"].isna().sum()
    if missing_cost:
        _log(f"[component_master] {missing_cost} components have unparseable unit_cost")

    return df


# =====================================================================
# 1. PART <-> COMPONENT LINK
# =====================================================================

def build_part_component_link(component_df: pd.DataFrame, part_df: pd.DataFrame) -> pd.DataFrame:
    link = component_df.merge(
        part_df[["part_number", "avg_life_smu_hours", "is_consumable",
                 "std_lead_time_days", "abc_class"]],
        left_on="part_no_clean", right_on="part_number", how="left",
        indicator=True,
    )

    unmatched = link[link["_merge"] == "left_only"]
    if len(unmatched):
        _log(f"[part_component_link] {len(unmatched)} components reference a part_no not found "
             f"in part_master (sample: {unmatched['part_no'].head(5).tolist()}) - "
             f"these rows are still included with part_number = NaN so you can review/fix source data, "
             f"but they won't be usable for consumption simulation until resolved")

    out = link[[
        "component_id", "part_no_clean", "unit_cost_clean", "avg_life_smu_hours",
        "is_consumable", "std_lead_time_days", "abc_class",
    ]].rename(columns={"part_no_clean": "part_number", "unit_cost_clean": "unit_cost"})

    return out


# =====================================================================
# 2. MACHINE <-> COMPONENT LINK
# =====================================================================

def build_machine_component_link(machine_df: pd.DataFrame, component_df: pd.DataFrame) -> pd.DataFrame:
    # explode component compatible types into one row per (component_id, machine_type)
    exploded = component_df[["component_id", "compatible_machine_types_list"]].explode(
        "compatible_machine_types_list"
    ).rename(columns={"compatible_machine_types_list": "machine_type_norm"})
    exploded = exploded.dropna(subset=["machine_type_norm"])

    link = exploded.merge(
        machine_df[["machine_id", "machine_type_norm", "home_branch_id"]],
        on="machine_type_norm", how="inner",
    )

    # QA: component machine-types that matched NO machine at all
    matched_types = set(link["machine_type_norm"].unique())
    all_component_types = set(exploded["machine_type_norm"].unique())
    unmatched_types = all_component_types - matched_types
    if unmatched_types:
        _log(f"[machine_component_link] {len(unmatched_types)} machine-type codes referenced by "
             f"components never matched any machine_type_id in machine_master: "
             f"{sorted(unmatched_types)[:15]}{'...' if len(unmatched_types) > 15 else ''} "
             f"- check that machine_master.machine_type_id follows the same 'CAT <code>' convention, "
             f"or extend normalize_machine_type() if not")

    machines_with_types = set(machine_df["machine_type_norm"].dropna().unique())
    machine_types_with_no_component = machines_with_types - matched_types
    if machine_types_with_no_component:
        _log(f"[machine_component_link] {len(machine_types_with_no_component)} machine types have "
             f"no compatible component at all: {sorted(machine_types_with_no_component)}")

    return link[["machine_id", "component_id", "home_branch_id"]].drop_duplicates()


# =====================================================================
# 3. COMPONENT CONSUMPTION SIMULATION
# =====================================================================

# fallback expected life (hours) by category, used only when
# avg_life_smu_hours is missing on the linked part (e.g. seals in the sample)
CATEGORY_DEFAULT_LIFE_HOURS = {
    "filters": 500,
    "seals": 4000,
    "hydraulics": 6000,
    "structural": 8000,
    "electrical": 6000,
}


def simulate_consumption(
    machine_component_df: pd.DataFrame,
    machine_df: pd.DataFrame,
    part_component_df: pd.DataFrame,
    component_df: pd.DataFrame,
    history_months: int = CONSUMPTION_HISTORY_MONTHS,
) -> pd.DataFrame:
    df = machine_component_df.merge(
        machine_df[["machine_id", "engine_hours_clean", "commission_date"]], on="machine_id", how="left"
    ).merge(
        part_component_df[["component_id", "part_number", "unit_cost", "avg_life_smu_hours",
                            "is_consumable"]],
        on="component_id", how="left",
    ).merge(
        component_df[["component_id", "category", "reorder_level"]], on="component_id", how="left"
    )

    df = df.dropna(subset=["engine_hours_clean"])  # can't simulate without engine hours

    rows = []
    run_date = datetime(2026, 7, 15)
    window_start = run_date - timedelta(days=history_months * 30)

    for _, r in df.iterrows():
        life_hours = r["avg_life_smu_hours"]
        if pd.isna(life_hours) or life_hours <= 0:
            life_hours = CATEGORY_DEFAULT_LIFE_HOURS.get(str(r["category"]).strip().lower(), 5000)

        engine_hours = r["engine_hours_clean"]
        # expected number of replacement/consumption events over the machine's
        # life so far, capped to the trailing history window via a simple
        # hours-per-day operating assumption (~8 hrs/day)
        hours_per_day = 8.0
        window_operating_hours = min(engine_hours, history_months * 30 * hours_per_day)
        expected_events = max(0, int(round(window_operating_hours / life_hours)))

        # consumables get topped up more frequently / in small multi-unit
        # quantities; durable components are replaced 1 unit at a time
        is_consumable = bool(r["is_consumable"]) if pd.notna(r["is_consumable"]) else False

        for _ in range(expected_events):
            event_date = window_start + timedelta(
                days=random.randint(0, max(1, history_months * 30))
            )
            qty = random.randint(2, 6) if is_consumable else 1
            unit_cost = r["unit_cost"] if pd.notna(r["unit_cost"]) else np.nan
            cost_variance = np.random.uniform(0.95, 1.08)  # small real-world price variance
            total_cost = round(unit_cost * qty * cost_variance, 2) if pd.notna(unit_cost) else np.nan

            rows.append({
                "consumption_id": f"CONS-{len(rows) + 1:06d}",
                "machine_id": r["machine_id"],
                "component_id": r["component_id"],
                "part_number": r["part_number"],
                "home_branch_id": r["home_branch_id"],
                "consumption_date": event_date.strftime("%Y-%m-%d"),
                "quantity": qty,
                "unit_cost": unit_cost,
                "total_cost": total_cost,
                "consumption_type": "CONSUMABLE_TOPUP" if is_consumable else "REPLACEMENT",
                "engine_hours_at_event": round(engine_hours, 1),
                "expected_life_hours": round(life_hours, 1),
            })

    out = pd.DataFrame(rows)
    if out.empty:
        _log("[component_consumption] no consumption events generated - check that "
             "machine_component_link and engine_hours are populated correctly")
        return out

    out = out.sort_values(["machine_id", "consumption_date"]).reset_index(drop=True)
    _log(f"[component_consumption] generated {len(out)} events across "
         f"{out['machine_id'].nunique()} machines and {out['component_id'].nunique()} components")
    return out


# =====================================================================
# MAIN
# =====================================================================

def main():
    part_df = load_part_master(PART_MASTER_PATH)
    machine_df = load_machine_master(MACHINE_MASTER_PATH)
    component_df = load_component_master(COMPONENT_MASTER_PATH)

    part_component_link = build_part_component_link(component_df, part_df)
    part_component_link.to_csv(OUTPUT_DIR / "part_component_link.csv", index=False)

    machine_component_link = build_machine_component_link(machine_df, component_df)
    machine_component_link.to_csv(OUTPUT_DIR / "machine_component_link.csv", index=False)

    consumption = simulate_consumption(
        machine_component_link, machine_df, part_component_link, component_df
    )
    consumption.to_csv(OUTPUT_DIR / "component_consumption_data.csv", index=False)

    (OUTPUT_DIR / "data_quality_report.txt").write_text("\n".join(QA_LOG))

    print("\nDone. Outputs written to ./output/:")
    print(f"  part_component_link.csv        ({len(part_component_link)} rows)")
    print(f"  machine_component_link.csv     ({len(machine_component_link)} rows)")
    print(f"  component_consumption_data.csv ({len(consumption)} rows)")
    print(f"  data_quality_report.txt        ({len(QA_LOG)} notes - READ THIS)")


if __name__ == "__main__":
    main()