"""
Generator: vendor_master_raw.xlsx
RAW TABLE R5 -- SAP MM Vendor Master (XK03)
Grain: One row = one vendor
~400 records -- the fixed 18 vendors referenced by part_master /
purchase_orders ALWAYS appear (consistent FK), padded with additional
inactive/long-tail vendors to reach 400 rows.

v2 changes:
- vendor_id values now match shared_reference.VENDOR_IDS exactly for the
  core 18 vendors used elsewhere; remaining rows are plausible but inactive
  vendors (never referenced elsewhere -- this is realistic, most SAP
  vendor masters have far more vendors than are actively used)
- Noise: blank optional fields, inconsistent city casing, occasional
  duplicate-looking vendor name variants
"""

import random
import numpy as np
import pandas as pd
from faker import Faker
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from shared_reference import (
    RANDOM_SEED, VENDOR_IDS, VENDOR_NAMES, VENDOR_LEAD_TIME_PROFILE,
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

OUTPUT_PATH = "vendor_master_raw.xlsx"
NUM_RECORDS = 400

INDIAN_CITIES = [
    "Mumbai", "Delhi", "Bengaluru", "Chennai", "Hyderabad", "Pune", "Kolkata",
    "Ahmedabad", "Jaipur", "Surat", "Lucknow", "Kanpur", "Nagpur", "Coimbatore",
    "Vadodara", "Indore", "Bhopal", "Patna", "Ludhiana", "Agra", "Nashik",
    "Madurai", "Faridabad", "Meerut", "Rajkot", "Varanasi", "Aurangabad",
    "Amritsar", "Visakhapatnam", "Chandigarh", "Hosur", "Tumkur",
]

CITY_CASE_NOISE = lambda c: random.choice([c, c.upper(), c.lower()])

PART_CATEGORIES_SUPPLIED = [
    "Engine", "Undercarriage", "Hydraulics", "Electrical", "Filters",
    "Seals", "Drivetrain", "Structural",
]

EXTRA_VENDOR_PREFIXES = [
    "EngineMax", "MetalWorks", "TechSupply", "FleetParts", "IndoParts",
    "ShreeParts", "JayaAuto", "VijayAuto", "PrabhuAuto", "SunriseAuto",
    "StarParts", "EagleParts", "ApexAuto", "PinnacleAuto", "ZenithParts",
    "PrimeMax", "TopGear", "SuperParts", "MegaParts", "TurboParts",
    "UltraParts", "HyperParts", "OmniParts", "GlobalParts", "UniParts",
    "MultiParts", "AllParts", "BestParts", "NovaParts", "DynaAuto",
    "AceParts", "RoyalAuto", "NationalParts", "ContinentalAuto",
]

EXTRA_VENDOR_SUFFIXES = [
    "Industries", "Supplies", "Trading Co", "Pvt Ltd", "Ltd",
    "Enterprises", "Parts Co", "Auto Parts", "Engineering Works",
    "Components", "Solutions", "Distributors", "Manufacturers",
]


def generate_extra_vendor_name(used):
    while True:
        name = f"{random.choice(EXTRA_VENDOR_PREFIXES)} {random.choice(EXTRA_VENDOR_SUFFIXES)}"
        if name not in used:
            return name


def generate_parts_supplied():
    count = random.randint(1, 4)
    cats = random.sample(PART_CATEGORIES_SUPPLIED, min(count, len(PART_CATEGORIES_SUPPLIED)))
    sep = random.choice([", ", ",", " | "])
    return sep.join(cats)


def build_vendor_record(vendor_id, vendor_name, fixed_lead_time=None):
    avg_lead = fixed_lead_time if fixed_lead_time is not None else round(random.uniform(5.0, 45.0), 1)
    lead_std = round(random.uniform(0.5, 8.0), 2)
    p90_lead = round(avg_lead + lead_std * 1.3, 1)
    on_time_pct = round(random.uniform(60.0, 99.0), 2)
    reject_pct = round(random.uniform(0.1, 5.5), 2)
    is_preferred = random.random() < 0.35
    has_emergency = random.random() < 0.22
    min_order_val = round(random.choice([5000, 10000, 15000, 20000, 25000, 50000, 75000, 100000]), 2)
    parts_supplied = generate_parts_supplied()
    city = CITY_CASE_NOISE(random.choice(INDIAN_CITIES))

    # Noise: occasionally missing optional fields
    min_order_val_out = min_order_val if random.random() > 0.05 else None
    reject_pct_out = reject_pct if random.random() > 0.03 else None

    return {
        "vendor_id": vendor_id,
        "vendor_name": vendor_name,
        "vendor_city": city,
        "avg_lead_time_days": avg_lead,
        "lead_time_std_dev": lead_std,
        "p90_lead_time_days": p90_lead,
        "on_time_delivery_pct": on_time_pct,
        "quality_reject_pct": reject_pct_out,
        "parts_supplied": parts_supplied,
        "is_preferred_vendor": is_preferred,
        "min_order_value_inr": min_order_val_out,
        "has_emergency_supply": has_emergency,
    }


def generate_records(n):
    records = []
    used_names = set(VENDOR_NAMES.values())

    # 1. Core vendors that MUST match part_master / purchase_orders exactly
    for vid in VENDOR_IDS:
        records.append(build_vendor_record(vid, VENDOR_NAMES[vid], VENDOR_LEAD_TIME_PROFILE[vid]))

    # 2. Pad with additional long-tail / inactive vendors to reach n
    next_id = 1000
    while len(records) < n:
        vendor_id = f"V-{next_id:04d}"
        if vendor_id in VENDOR_IDS:
            next_id += 1
            continue
        name = generate_extra_vendor_name(used_names)
        used_names.add(name)
        records.append(build_vendor_record(vendor_id, name))
        next_id += 1

    random.shuffle(records)
    return records[:n]


def apply_formatting(ws, df):
    header_fill = PatternFill("solid", start_color="1F4E79")
    header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    alt_fill = PatternFill("solid", start_color="D6E4F0")
    normal_fill = PatternFill("solid", start_color="FFFFFF")
    preferred_fill = PatternFill("solid", start_color="E2EFDA")
    border = Border(
        left=Side(style="thin", color="BFBFBF"),
        right=Side(style="thin", color="BFBFBF"),
        top=Side(style="thin", color="BFBFBF"),
        bottom=Side(style="thin", color="BFBFBF"),
    )
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")

    preferred_col = list(df.columns).index("is_preferred_vendor") + 1

    for col_idx, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = border

    for row_idx in range(2, len(df) + 2):
        is_pref = ws.cell(row=row_idx, column=preferred_col).value
        if is_pref is True or str(is_pref).lower() == "true":
            row_fill = preferred_fill
        else:
            row_fill = alt_fill if row_idx % 2 == 0 else normal_fill

        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = row_fill
            cell.border = border
            cell.font = Font(name="Arial", size=9)
            cell.alignment = left

    col_widths = {
        "vendor_id": 13, "vendor_name": 32, "vendor_city": 16,
        "avg_lead_time_days": 19, "lead_time_std_dev": 18,
        "p90_lead_time_days": 18, "on_time_delivery_pct": 20,
        "quality_reject_pct": 18, "parts_supplied": 30,
        "is_preferred_vendor": 20, "min_order_value_inr": 20,
        "has_emergency_supply": 20,
    }
    for col_idx, col_name in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 15)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main():
    records = generate_records(NUM_RECORDS)
    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_PATH, index=False, sheet_name="vendor_master_raw")
    wb = load_workbook(OUTPUT_PATH)
    ws = wb.active
    ws.title = "vendor_master_raw"
    apply_formatting(ws, df)
    wb.save(OUTPUT_PATH)
    print(f"Generated {OUTPUT_PATH} with {len(df)} records.")


if __name__ == "__main__":
    main()