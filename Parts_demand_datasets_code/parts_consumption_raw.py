"""
Generator: parts_consumption_raw.xlsx
RAW TABLE R1 — SAP MM Goods Issue Records (Movement Type 261/201)
Grain: One row = one goods-issue line item (one part issued against one job)
~400 records
"""

import random
import numpy as np
import pandas as pd
from datetime import date, timedelta
from faker import Faker
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

OUTPUT_PATH = "parts_consumption_raw.xlsx"
NUM_RECORDS = 400

PART_NUMBERS = [
    "4T-1234", "1R-0750", "7X-2200", "9X-4410", "3S-0220", "6I-6561",
    "2W-8810", "5P-0712", "8T-4121", "1K-6649", "4C-4038", "0R-8782",
    "6V-2150", "3G-4153", "9U-7991", "1W-0555", "5M-2894", "8J-6710",
    "2P-5765", "7C-9829", "4B-3440", "1S-3520", "6K-0762", "3T-8811",
    "9J-2041", "5R-4590", "2V-8830", "8P-1243", "4W-3311", "1U-6620"
]

PART_DESC_RAW = {
    "4T-1234": ["trk link asy", "TRACK LINK ASSY", "Track Link Assembly", "trk link assembly"],
    "1R-0750": ["Eng Oil Filter", "ENG OIL FILTER", "engine oil filter", "Oil Filter-Engine"],
    "7X-2200": ["Hyd Seal Kit", "HYD SEAL KIT", "hydraulic seal kit", "HYDRAULIC SEAL KIT"],
    "9X-4410": ["Specialty Idler Seal", "spec idler seal", "SPECIALTY IDLER SEAL", "Idler Seal Assy"],
    "3S-0220": ["Fuel Filter Assy", "FUEL FILTER", "fuel filter assembly", "Fuel Fltr Asy"],
    "6I-6561": ["coolant hose", "COOLANT HOSE", "Coolant Hose Assy", "clnt hse asy"],
    "2W-8810": ["Swing Motor Seal", "swing mtr seal", "SWING MOTOR SEAL", "Swng Mtr Seal Kit"],
    "5P-0712": ["Final Drive Sprocket", "FINAL DRV SPROCKET", "fin drv sprocket", "Final Drive Spkt"],
    "8T-4121": ["Hydraulic Pump Seal", "hyd pump seal", "HYD PUMP SEAL KIT", "Hydr Pump Seal"],
    "1K-6649": ["Air Filter Primary", "AIR FILTER PRI", "air fltr primary", "Air Fltr Prim"],
    "4C-4038": ["Alternator Belt", "ALT BELT", "alternator belt", "Altr Belt"],
    "0R-8782": ["Turbocharger Assy", "turbo assy", "TURBOCHARGER ASSY", "Turbo Charger"],
    "6V-2150": ["Track Roller", "track roller", "TRACK ROLLER", "Trk Roller Assy"],
    "3G-4153": ["Front Idler Assy", "FRONT IDLER ASSY", "front idler assembly", "Frnt Idlr Asy"],
    "9U-7991": ["Bucket Pin", "BUCKET PIN", "bucket pin assy", "Bkt Pin"],
    "1W-0555": ["Boom Cylinder Seal", "BOOM CYL SEAL", "boom cyl seal kit", "Bm Cyl Seal"],
    "5M-2894": ["Fuel Injection Pump", "FUEL INJ PUMP", "fuel inj pump assy", "Fuel Inj Pump"],
    "8J-6710": ["Water Pump Assy", "water pump assy", "WATER PUMP ASSY", "Wtr Pump Asy"],
    "2P-5765": ["Radiator Core", "RADIATOR CORE", "radiator core assy", "Rad Core"],
    "7C-9829": ["Boom Tooth Adapter", "BOOM TOOTH ADPTR", "boom tooth adapter", "Tooth Adapter"],
    "4B-3440": ["Control Valve Kit", "CTRL VALVE KIT", "ctrl valve kit", "Control Vlv Kit"],
    "1S-3520": ["Swing Bearing", "SWING BEARING", "swing bearing assy", "Swng Brng"],
    "6K-0762": ["Connecting Rod Bearing", "CONN ROD BEARING", "conn rod brng", "Con Rod Brg"],
    "3T-8811": ["Piston Ring Set", "PISTON RING SET", "piston ring set", "Pist Ring Set"],
    "9J-2041": ["Undercarriage Bolt Kit", "UC BOLT KIT", "uc bolt kit", "U/C Bolt Kit"],
    "5R-4590": ["Main Hydraulic Filter", "MAIN HYD FILTER", "main hyd fltr", "Main Hyd Filtr"],
    "2V-8830": ["Cylinder Liner", "CYLINDER LINER", "cyl liner", "Cylinder Linr"],
    "8P-1243": ["Bucket Adapter", "BUCKET ADAPTER", "bucket adptr", "Bkt Adapter"],
    "4W-3311": ["Engine Valve Cover Gasket", "ENG VLV CVR GSKT", "eng vlv cvr gask", "Vlave Cvr Gsk"],
    "1U-6620": ["Track Chain Assembly", "TRACK CHAIN ASSY", "track chain assy", "Trk Chn Asy"],
}

BRANCHES = ["HSR", "hsr", "BLR", "blr", "DEL", "del", "HYD", "hyd", "CHN", "chn", "MUM", "mum"]
CANONICAL_BRANCHES = ["HSR", "BLR", "DEL", "HYD", "CHN", "MUM"]
MOVEMENT_TYPES = ["261", "261", "261", "261", "201", "551"]
UOMS = ["EA", "ea", "Ea", "KG", "L"]


def random_date(start_date, end_date):
    delta = end_date - start_date
    return start_date + timedelta(days=random.randint(0, delta.days))


def generate_records(n):
    records = []
    start_date = date(2025, 1, 1)
    end_date = date(2026, 3, 31)

    job_pool = [f"WO-{random.randint(80000, 99999)}" for _ in range(100)]
    job_pool_raw = [j.lower() if random.random() < 0.05 else j for j in job_pool]

    for i in range(n):
        part_num = random.choice(PART_NUMBERS)
        part_num_raw = part_num + ("  " if random.random() < 0.04 else "")
        branch_raw = random.choice(BRANCHES)
        branch_canonical = branch_raw.upper()
        issue_date = random_date(start_date, end_date)
        movement_type = random.choice(MOVEMENT_TYPES)

        if movement_type == "261":
            qty = round(random.uniform(1, 12), 0)
        elif movement_type == "201":
            qty = round(random.uniform(1, 5), 0)
        else:
            qty = round(random.uniform(1, 3), 0)

        uom = random.choice(UOMS)
        job_id = random.choice(job_pool_raw)
        unit_cost = round(random.uniform(300, 25000), 2)

        records.append({
            "txn_id": f"GI-{440000 + i + 1}",
            "job_id": job_id,
            "part_number": part_num_raw,
            "part_desc_raw": random.choice(PART_DESC_RAW[part_num]),
            "qty_issued": int(qty),
            "uom": uom,
            "issue_date": issue_date.strftime("%Y-%m-%d"),
            "branch_cd": branch_raw,
            "plant_cd": f"P{canonical_plant(branch_canonical)}",
            "unit_cost_inr": unit_cost,
            "movement_type": movement_type,
            "issued_by_user_id": f"USR{random.randint(1000, 9999)}",
            "job_stage": random.choice(["DISASSEMBLY", "INSPECTION", "REASSEMBLY", "TESTING", "CLEANING"]),
        })
    return records


def canonical_plant(branch):
    mapping = {"HSR": "1001", "BLR": "1002", "DEL": "1003", "HYD": "1004", "CHN": "1005", "MUM": "1006"}
    return mapping.get(branch, "1001")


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
        "txn_id": 14, "job_id": 13, "part_number": 14, "part_desc_raw": 28,
        "qty_issued": 11, "uom": 7, "issue_date": 13, "branch_cd": 11,
        "plant_cd": 10, "unit_cost_inr": 15, "movement_type": 14,
        "issued_by_user_id": 17, "job_stage": 16,
    }
    for col_idx, col_name in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 14)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main():
    records = generate_records(NUM_RECORDS)
    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_PATH, index=False, sheet_name="parts_consumption_raw")
    wb = load_workbook(OUTPUT_PATH)
    ws = wb.active
    ws.title = "parts_consumption_raw"
    apply_formatting(ws, df)
    wb.save(OUTPUT_PATH)
    print(f"Generated {OUTPUT_PATH} with {len(df)} records.")


if __name__ == "__main__":
    main()