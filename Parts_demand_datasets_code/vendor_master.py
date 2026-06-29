"""
Generator: vendor_master_raw.xlsx
RAW TABLE R5 — SAP MM Vendor Master (XK03)
Grain: One row = one vendor
~400 records (expanded vendor universe)
"""

import random
import numpy as np
import pandas as pd
from faker import Faker
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

RANDOM_SEED = 42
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

PART_CATEGORIES_SUPPLIED = [
    "Engine", "Undercarriage", "Hydraulics", "Electrical", "Filters",
    "Seals", "Drivetrain", "Structural",
]

VENDOR_NAME_SUFFIXES = [
    "Industries", "Supplies", "Trading Co", "Pvt Ltd", "Ltd",
    "Enterprises", "Parts Co", "Auto Parts", "Engineering Works",
    "Components", "Solutions", "Distributors", "Manufacturers",
    "Engineering Pvt Ltd", "Parts Pvt Ltd", "Auto Pvt Ltd",
]

VENDOR_NAME_PREFIXES = [
    "TrackTech", "FilterPro", "HydroSeal", "CatParts", "EngineMax",
    "PowerDrive", "SealMaster", "AutoParts", "HeavyDuty", "MetalWorks",
    "PrimeAuto", "TechSupply", "FleetParts", "IndoParts", "BharatAuto",
    "RajAuto", "ShivShakti", "Maruthi", "Ganesh", "VenkataParts",
    "SriVenkatesh", "RamParts", "KrishnaAuto", "SaiAuto", "AmritAuto",
    "HarAuto", "ShreeParts", "JayaAuto", "VijayAuto", "PrabhuAuto",
    "SunriseAuto", "StarParts", "EagleParts", "ApexAuto", "PinnacleAuto",
    "ZenithParts", "PrimeMax", "TopGear", "SuperParts", "MegaParts",
    "TurboParts", "UltraParts", "HyperParts", "OmniParts", "GlobalParts",
    "UniParts", "MultiParts", "AllParts", "BestParts", "NovaParts",
]


def generate_vendor_name(idx):
    prefix = random.choice(VENDOR_NAME_PREFIXES)
    suffix = random.choice(VENDOR_NAME_SUFFIXES)
    return f"{prefix} {suffix}"


def generate_parts_supplied():
    count = random.randint(1, 4)
    cats = random.sample(PART_CATEGORIES_SUPPLIED, min(count, len(PART_CATEGORIES_SUPPLIED)))
    return ", ".join(cats)


def compute_risk_tier(on_time_pct, lead_time_std):
    if on_time_pct >= 92 and lead_time_std <= 2.0:
        return "LOW"
    elif on_time_pct >= 80 and lead_time_std <= 4.5:
        return "MEDIUM"
    else:
        return "HIGH"


def generate_records(n):
    records = []
    used_names = set()

    for i in range(n):
        vendor_id = f"V-{1000 + i:04d}"

        while True:
            name = generate_vendor_name(i)
            if name not in used_names:
                used_names.add(name)
                break

        city = random.choice(INDIAN_CITIES)
        avg_lead = round(random.uniform(5.0, 45.0), 1)
        lead_std = round(random.uniform(0.5, 8.0), 2)
        p90_lead = round(avg_lead + lead_std * 1.3, 1)
        on_time_pct = round(random.uniform(65.0, 99.0), 2)
        reject_pct = round(random.uniform(0.1, 4.5), 2)
        is_preferred = random.random() < 0.40
        has_emergency = random.random() < 0.25
        min_order_val = round(random.choice([5000, 10000, 15000, 20000, 25000, 50000, 75000, 100000]), 2)
        parts_supplied = generate_parts_supplied()

        records.append({
            "vendor_id": vendor_id,
            "vendor_name": name,
            "vendor_city": city,
            "avg_lead_time_days": avg_lead,
            "lead_time_std_dev": lead_std,
            "p90_lead_time_days": p90_lead,
            "on_time_delivery_pct": on_time_pct,
            "quality_reject_pct": reject_pct,
            "parts_supplied": parts_supplied,
            "is_preferred_vendor": is_preferred,
            "min_order_value_inr": min_order_val,
            "has_emergency_supply": has_emergency,
        })
    return records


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