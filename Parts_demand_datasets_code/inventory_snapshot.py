"""
Generator: inventory_snapshot_raw.xlsx
RAW TABLE R3 -- SAP WM/MM Daily Stock Extract (midnight snapshot)
Grain: One row = one part x one branch x one snapshot date
~400 records

v2 changes:
- Branches restricted to NGP / CHN only
- part_number consistent with shared catalogue
- Noise: occasional negative reserved_qty quirks, blank stock_value,
  inconsistent branch casing, a few duplicate-looking snapshot rows
"""

import random
import numpy as np
import pandas as pd
from datetime import date, timedelta, datetime
from faker import Faker
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from shared_reference import (
    RANDOM_SEED, CANONICAL_BRANCHES, BRANCH_RAW_VARIANTS,
    PART_NUMBERS, PART_CATALOGUE,
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

OUTPUT_PATH = "inventory_snapshot_raw.xlsx"
NUM_RECORDS = 400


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
    snapshot_dates = [
        date(2026, 3, 14), date(2026, 3, 7), date(2026, 2, 28), date(2026, 2, 14),
        date(2026, 2, 7), date(2026, 1, 31), date(2026, 1, 24),
    ]
    last_movement_pool_start = date(2025, 9, 1)

    used_combos = set()
    attempts = 0
    while len(records) < n and attempts < n * 25:
        attempts += 1
        part_num = random.choice(PART_NUMBERS)
        canonical_branch = random.choice(CANONICAL_BRANCHES)
        snapshot_date = random.choice(snapshot_dates)
        key = (part_num, canonical_branch, snapshot_date)
        if key in used_combos:
            continue
        used_combos.add(key)

        on_hand = random.randint(0, 80)
        safety_stock = random.randint(2, 25)
        reserved = random.randint(0, min(on_hand, 10)) if on_hand > 0 else 0

        # Noise: occasionally reserved exceeds on_hand (real SAP data anomaly)
        if random.random() < 0.03:
            reserved = on_hand + random.randint(1, 5)

        open_po = random.choice([0, 0, 0, 6, 12, 24, 36])
        in_transit = random.choice([0, 0, 0, 6, 12]) if open_po > 0 else 0

        is_dead = random.random() < 0.08
        if is_dead:
            last_move = random_date(last_movement_pool_start, date(2025, 12, 31))
            on_hand = random.randint(1, 20)
        else:
            last_move = random_date(date(2026, 1, 1), snapshot_date)

        unit_cost = PART_CATALOGUE.get(part_num, (None, None, round(random.uniform(500, 20000), 2), None))[2]
        stock_value = round(on_hand * unit_cost, 2)

        # Noise: occasional blank/missing stock_value_inr
        stock_value_val = stock_value if random.random() > 0.03 else None

        has_expiry = random.random() < 0.12
        expiry = random_date(date(2026, 4, 1), date(2027, 12, 31)) if has_expiry else None

        branch_raw = branch_for(canonical_branch)

        # Noise: occasional missing last_movement_date for brand-new parts
        last_move_val = last_move.strftime("%Y-%m-%d") if random.random() > 0.02 else None

        records.append({
            "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
            "part_number": part_num,
            "branch_cd": branch_raw,
            "stock_on_hand": on_hand,
            "safety_stock_qty": safety_stock,
            "open_po_qty": open_po,
            "in_transit_qty": in_transit,
            "reserved_qty": reserved,
            "stock_value_inr": stock_value_val,
            "last_movement_date": last_move_val,
            "expiry_date": expiry.strftime("%Y-%m-%d") if expiry else None,
        })

    return records


def apply_formatting(ws, df):
    header_fill = PatternFill("solid", start_color="1F4E79")
    header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    alt_fill = PatternFill("solid", start_color="D6E4F0")
    normal_fill = PatternFill("solid", start_color="FFFFFF")
    dead_fill = PatternFill("solid", start_color="FFE0E0")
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

    last_move_col = list(df.columns).index("last_movement_date") + 1
    snapshot_col = list(df.columns).index("snapshot_date") + 1

    for row_idx in range(2, len(df) + 2):
        try:
            snapshot = datetime.strptime(str(ws.cell(row=row_idx, column=snapshot_col).value), "%Y-%m-%d").date()
            lm_val = ws.cell(row=row_idx, column=last_move_col).value
            last_move = datetime.strptime(str(lm_val), "%Y-%m-%d").date() if lm_val else None
            is_dead = last_move is not None and (snapshot - last_move).days > 180
        except Exception:
            is_dead = False

        fill = dead_fill if is_dead else (alt_fill if row_idx % 2 == 0 else normal_fill)
        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = fill
            cell.border = border
            cell.font = Font(name="Arial", size=9)
            cell.alignment = left

    col_widths = {
        "snapshot_date": 14, "part_number": 14, "branch_cd": 11,
        "stock_on_hand": 14, "safety_stock_qty": 17, "open_po_qty": 13,
        "in_transit_qty": 15, "reserved_qty": 14, "stock_value_inr": 16,
        "last_movement_date": 18, "expiry_date": 14,
    }
    for col_idx, col_name in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 14)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main():
    records = generate_records(NUM_RECORDS)
    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_PATH, index=False, sheet_name="inventory_snapshot_raw")
    wb = load_workbook(OUTPUT_PATH)
    ws = wb.active
    ws.title = "inventory_snapshot_raw"
    apply_formatting(ws, df)
    wb.save(OUTPUT_PATH)
    print(f"Generated {OUTPUT_PATH} with {len(df)} records.")


if __name__ == "__main__":
    main()