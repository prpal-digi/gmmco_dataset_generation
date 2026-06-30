"""
Generator: part_master_raw.xlsx
RAW TABLE R2 -- CAT SIS / SAP Material Master
Grain: One row = one unique part number (catalogue record)
~400 records (fixed catalogue of 34 real parts + synthetic long-tail parts,
all consistently using shared vendor_id pool)

v2 changes:
- vendor_id_primary drawn ONLY from shared_reference.VENDOR_IDS so it
  matches vendor_master_raw exactly
- Added noise: missing optional fields, inconsistent casing in category text,
  occasional duplicate-looking entries (supersession chains)
"""

import random
import numpy as np
import pandas as pd
from faker import Faker
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from shared_reference import (
    RANDOM_SEED, VENDOR_IDS, PART_CATEGORIES, SUB_CATEGORIES,
    PART_CATALOGUE, PART_NUMBERS,
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

OUTPUT_PATH = "part_master_raw.xlsx"
NUM_RECORDS = 400

MACHINE_MODELS = ["336D", "349E", "352F", "374F", "320D", "330D", "390F", "345C", "365C",
                   "D9T", "D8T", "D6T", "14M", "16M", "24M", "980H", "966H", "950H",
                   "740B", "745C", "773F", "777F", "785D", "793F", "795F", "R1700G",
                   "C9", "C15", "C18", "3406"]

ABC_CLASSES = ["A", "A", "A", "B", "B", "C"]

PART_DESC_TEMPLATES = {
    "Engine": ["Engine Oil Filter", "Fuel Injection Pump", "Water Pump Assembly", "Turbocharger Assembly",
               "Piston Ring Set", "Cylinder Liner", "Connecting Rod Bearing", "Engine Valve Cover Gasket",
               "Crankshaft Main Bearing", "Timing Chain Kit", "Camshaft Assembly", "Oil Cooler Core"],
    "Undercarriage": ["Track Link Assembly", "Track Roller Assembly", "Front Idler Assembly", "Drive Sprocket",
                       "Carrier Roller", "Track Chain Assembly", "Idler Cushion", "Recoil Spring",
                       "Track Bolt Kit", "Undercarriage Bolt Set", "Track Shoe Assembly", "Master Link"],
    "Hydraulics": ["Hydraulic Seal Kit", "Boom Cylinder Seal", "Swing Motor Seal Kit", "Hydraulic Pump Seal",
                   "Arm Cylinder Seal", "Bucket Cylinder Seal", "Control Valve Assembly", "Main Hydraulic Filter",
                   "Travel Motor Seal Kit", "Hydraulic Hose Assembly", "Pilot Pump Assembly", "Relief Valve"],
    "Electrical": ["Alternator Assembly", "Starter Motor Assembly", "Engine Speed Sensor", "Pressure Sensor",
                   "Temperature Sensor", "Wiring Harness", "Main ECM Controller", "Throttle Position Sensor",
                   "Battery Cable Kit", "Relay Module", "Fuse Block Assembly", "Solenoid Valve"],
    "Filters": ["Engine Oil Filter Primary", "Fuel Filter Assembly", "Air Filter Primary", "Air Filter Secondary",
                "Hydraulic Return Filter", "Fuel Water Separator", "Transmission Filter", "Bypass Oil Filter",
                "Breather Filter Assembly", "Case Drain Filter", "Pilot Line Filter", "Tank Breather"],
    "Seals": ["O-Ring Kit", "Comprehensive Seal Kit", "Engine Gasket Set", "Front Crankshaft Seal",
              "Rear Main Seal", "Valve Cover Gasket", "Coolant Hose Assembly", "Turbo Intake Seal",
              "Hydraulic Fitting O-Ring", "Track Adjuster Seal", "Drive Shaft Seal", "Differential Seal Kit"],
    "Drivetrain": ["Final Drive Assembly", "Swing Bearing Assembly", "Travel Gearbox Seal Kit",
                   "Drive Coupling Assembly", "Sprocket Hub Assembly", "Differential Assembly",
                   "Transfer Gear Set", "Planetary Gear Kit", "Sun Gear Assembly", "Ring Gear"],
    "Structural": ["Boom Foot Pin", "Bucket Adapter Assembly", "Tooth Adapter", "Side Cutter Wear Plate",
                   "Cutting Edge Centre", "Sidebar Protector", "Bucket Lip Shroud", "GET Assembly Kit",
                   "Wear Button Kit", "Bucket Side Protector"],
}


def generate_fitment(category):
    count = random.randint(1, 6)
    return "|".join(random.sample(MACHINE_MODELS, min(count, len(MACHINE_MODELS))))


def generate_synthetic_part_number(used):
    prefix_chars = "0123456789"
    letter_chars = "ABCDEFGHJKLMNPRSTUVWXYZ"
    while True:
        num = "".join(random.choices(prefix_chars, k=1)) + random.choice(letter_chars)
        digits = "".join(random.choices(prefix_chars, k=4))
        pn = f"{num}-{digits}"
        if pn not in used:
            return pn


def generate_records(n):
    records = []
    used_parts = set()

    # First, include the fixed catalogue parts (so they exist in master data)
    for pn, (category, vendor_id, base_cost, desc) in PART_CATALOGUE.items():
        used_parts.add(pn)
        sub_cat = random.choice(SUB_CATEGORIES[category])
        records.append(_build_part_record(pn, category, sub_cat, vendor_id, desc))

    # Fill remaining with synthetic parts (still using shared vendor pool)
    remaining = n - len(records)
    for _ in range(remaining):
        pn = generate_synthetic_part_number(used_parts)
        used_parts.add(pn)
        category = random.choice(PART_CATEGORIES)
        sub_cat = random.choice(SUB_CATEGORIES[category])
        desc_list = PART_DESC_TEMPLATES.get(category, ["Generic Part Assembly"])
        description = random.choice(desc_list)
        vendor_id = random.choice(VENDOR_IDS)
        records.append(_build_part_record(pn, category, sub_cat, vendor_id, description))

    random.shuffle(records)
    return records[:n]


def _build_part_record(pn, category, sub_cat, vendor_id, description):
    abc = random.choice(ABC_CLASSES)
    lead_time = random.choice([7, 10, 14, 21, 28, 30, 45, 60])
    moq = random.choice([1, 1, 1, 2, 3, 4, 6, 12])
    weight = round(random.uniform(0.2, 250.0), 3)
    avg_life = random.choice([500, 1000, 2000, 4000, 6000, 8000, 10000, 12000, None])
    is_consumable = True if category in ("Filters", "Seals") else random.choice([True, False])

    # Noise: superseded chain occasionally points to a fictitious newer part
    superseded = None
    if random.random() < 0.05:
        superseded = f"NEW-{random.randint(1000,9999)}"

    # Noise: category text inconsistent casing (raw SAP material group text)
    category_raw = category
    cat_roll = random.random()
    if cat_roll < 0.08:
        category_raw = category.upper()
    elif cat_roll < 0.13:
        category_raw = category.lower()

    # Noise: occasionally missing weight or lead time (data entry gaps)
    weight_val = weight if random.random() > 0.04 else None
    lead_time_val = lead_time if random.random() > 0.03 else None

    return {
        "part_number": pn,
        "part_description": description,
        "part_category": category_raw,
        "component_sub_category": sub_cat,
        "fitment_machine_models": generate_fitment(category),
        "std_lead_time_days": lead_time_val,
        "moq": moq,
        "abc_class": abc,
        "vendor_id_primary": vendor_id,
        "unit_weight_kg": weight_val,
        "avg_life_smu_hours": avg_life,
        "is_consumable": is_consumable,
        "superseded_by": superseded,
    }


def apply_formatting(ws, df):
    header_fill = PatternFill("solid", start_color="1F4E79")
    header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    alt_fill = PatternFill("solid", start_color="D6E4F0")
    normal_fill = PatternFill("solid", start_color="FFFFFF")
    border = Border(
        left=Side(style="thin", color="BFBFBF"),
        right=Side(style="thin", color="BFBFBF"),
        top=Side(style="thin", color="BFBFBF"),
        bottom=Side(style="thin", color="BFBFBF"),
    )
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")

    for col_idx, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = border

    for row_idx in range(2, len(df) + 2):
        fill = alt_fill if row_idx % 2 == 0 else normal_fill
        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = fill
            cell.border = border
            cell.font = Font(name="Arial", size=9)
            cell.alignment = left

    col_widths = {
        "part_number": 14, "part_description": 32, "part_category": 16,
        "component_sub_category": 22, "fitment_machine_models": 32,
        "std_lead_time_days": 18, "moq": 7, "abc_class": 10,
        "vendor_id_primary": 17, "unit_weight_kg": 15,
        "avg_life_smu_hours": 18, "is_consumable": 14, "superseded_by": 16,
    }
    for col_idx, col_name in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 15)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main():
    records = generate_records(NUM_RECORDS)
    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_PATH, index=False, sheet_name="part_master_raw")
    wb = load_workbook(OUTPUT_PATH)
    ws = wb.active
    ws.title = "part_master_raw"
    apply_formatting(ws, df)
    wb.save(OUTPUT_PATH)
    print(f"Generated {OUTPUT_PATH} with {len(df)} records.")


if __name__ == "__main__":
    main()