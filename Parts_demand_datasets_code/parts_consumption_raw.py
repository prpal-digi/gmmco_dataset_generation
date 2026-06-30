"""
Generator: parts_consumption_raw.xlsx
RAW TABLE R1 -- SAP MM Goods Issue Records (Movement Type 261/201)
Grain: One row = one goods-issue line item (one part issued against one job)
~400 records

v2 changes:
- Branches restricted to NGP (Nagpur) / CHN (Chennai) only
- part_number references pulled from shared_reference (consistent FKs)
- Heavier, realistic data noise: blanks, typos, duplicate txns,
  inconsistent date formats, stray whitespace, occasional bad qty values
"""

import random
import numpy as np
import pandas as pd
from datetime import date, timedelta
from faker import Faker
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from shared_reference import (
    RANDOM_SEED, CANONICAL_BRANCHES, BRANCH_RAW_VARIANTS, PLANT_CODE_MAP,
    PART_NUMBERS, PART_DESC_RAW_VARIANTS,
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

OUTPUT_PATH = "parts_consumption_raw.xlsx"
NUM_RECORDS = 400

MOVEMENT_TYPES = ["261", "261", "261", "261", "201", "551"]
UOMS = ["EA", "ea", "Ea", "KG", "L", "NOS", "PCS"]
DATE_FORMATS = ["%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"]


def random_date(start_date, end_date):
    delta = end_date - start_date
    return start_date + timedelta(days=random.randint(0, delta.days))


def branch_for(canonical):
    candidates = [b for b in BRANCH_RAW_VARIANTS if
                  (canonical == "NGP" and ("NGP" in b.upper() or "NAG" in b.upper())) or
                  (canonical == "CHN" and ("CHN" in b.upper() or "CHE" in b.upper()))]
    return random.choice(candidates) if candidates else canonical


def generate_records(n):
    records = []
    start_date = date(2025, 1, 1)
    end_date = date(2026, 3, 31)

    job_pool = [f"WO-{random.randint(80000, 99999)}" for _ in range(110)]
    job_pool_raw = []
    for j in job_pool:
        roll = random.random()
        if roll < 0.06:
            job_pool_raw.append(j.lower())
        elif roll < 0.09:
            job_pool_raw.append(" " + j + " ")
        else:
            job_pool_raw.append(j)

    txn_counter = 440000
    seen_txn_ids = set()

    for i in range(n):
        canonical_branch = random.choice(CANONICAL_BRANCHES)
        part_num = random.choice(PART_NUMBERS)

        noise_roll = random.random()
        if noise_roll < 0.05:
            part_num_raw = part_num + "  "
        elif noise_roll < 0.08:
            part_num_raw = " " + part_num
        elif noise_roll < 0.10:
            part_num_raw = part_num.lower()
        else:
            part_num_raw = part_num

        branch_raw = branch_for(canonical_branch)
        issue_date = random_date(start_date, end_date)

        movement_type = random.choice(MOVEMENT_TYPES)
        if movement_type == "261":
            qty = random.randint(1, 12)
        elif movement_type == "201":
            qty = random.randint(1, 5)
        else:
            qty = random.randint(1, 3)

        qty_roll = random.random()
        if qty_roll < 0.015:
            qty = 0
        elif qty_roll < 0.025:
            qty = -abs(qty)

        uom = random.choice(UOMS)
        job_id = random.choice(job_pool_raw)

        unit_cost = round(random.uniform(300, 32000), 2)
        cost_roll = random.random()
        if cost_roll < 0.03:
            unit_cost_val = f"Rs.{unit_cost:,.2f}"
        elif cost_roll < 0.045:
            unit_cost_val = None
        else:
            unit_cost_val = unit_cost

        fmt = random.choices(DATE_FORMATS, weights=[0.75, 0.10, 0.08, 0.07])[0]
        issue_date_str = issue_date.strftime(fmt)

        desc_pool = PART_DESC_RAW_VARIANTS.get(part_num, ["Generic Part"])
        part_desc = random.choice(desc_pool) if random.random() > 0.02 else None

        txn_id = f"GI-{txn_counter}"
        txn_counter += random.randint(1, 3)

        if random.random() < 0.01 and seen_txn_ids:
            txn_id = random.choice(list(seen_txn_ids))
        else:
            seen_txn_ids.add(txn_id)

        issued_by = f"USR{random.randint(1000, 9999)}" if random.random() > 0.04 else None
        job_stage = random.choice(["DISASSEMBLY", "INSPECTION", "REASSEMBLY", "TESTING", "CLEANING", None])

        plant_cd = PLANT_CODE_MAP.get(canonical_branch, "1001")
        if random.random() < 0.02:
            plant_cd = plant_cd[:-1] + str(random.randint(0, 9))

        records.append({
            "txn_id": txn_id,
            "job_id": job_id,
            "part_number": part_num_raw,
            "part_desc_raw": part_desc,
            "qty_issued": qty,
            "uom": uom,
            "issue_date": issue_date_str,
            "branch_cd": branch_raw,
            "plant_cd": plant_cd,
            "unit_cost_inr": unit_cost_val,
            "movement_type": movement_type,
            "issued_by_user_id": issued_by,
            "job_stage": job_stage,
        })
    return records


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