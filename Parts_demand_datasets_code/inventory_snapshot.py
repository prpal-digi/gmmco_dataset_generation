"""
Generator: inventory_snapshot_raw.xlsx
RAW TABLE R3 — SAP WM/MM Daily Stock Extract (midnight snapshot)
Grain: One row = one part x one branch x one snapshot date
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

OUTPUT_PATH = "inventory_snapshot_raw.xlsx"
NUM_RECORDS = 400

BRANCHES = ["HSR", "BLR", "DEL", "HYD", "CHN", "MUM"]

PART_NUMBERS = [
    "4T-1234", "1R-0750", "7X-2200", "9X-4410", "3S-0220", "6I-6561",
    "2W-8810", "5P-0712", "8T-4121", "1K-6649", "4C-4038", "0R-8782",
    "6V-2150", "3G-4153", "9U-7991", "1W-0555", "5M-2894", "8J-6710",
    "2P-5765", "7C-9829", "4B-3440", "1S-3520", "6K-0762", "3T-8811",
    "9J-2041", "5R-4590", "2V-8830", "8P-1243", "4W-3311", "1U-6620",
    "5X-3310", "2K-8841", "7T-2299", "1B-4490", "3V-6612",
]

UNIT_COSTS = {
    "4T-1234": 18450, "1R-0750": 640, "7X-2200": 1240, "9X-4410": 12400,
    "3S-0220": 890, "6I-6561": 800, "2W-8810": 4500, "5P-0712": 9200,
    "8T-4121": 5600, "1K-6649": 450, "4C-4038": 320, "0R-8782": 32000,
    "6V-2150": 6800, "3G-4153": 11000, "9U-7991": 2200, "1W-0555": 3800,
    "5M-2894": 28000, "8J-6710": 7400, "2P-5765": 15000, "7C-9829": 1800,
    "4B-3440": 8500, "1S-3520": 22000, "6K-0762": 1900, "3T-8811": 2800,
    "9J-2041": 550, "5R-4590": 780, "2V-8830": 14000, "8P-1243": 3100,
    "4W-3311": 420, "1U-6620": 19500, "5X-3310": 5200, "2K-8841": 6100,
    "7T-2299": 9800, "1B-4490": 3500, "3V-6612": 7200,
}


def random_date(start_date, end_date):
    delta = end_date - start_date
    return start_date + timedelta(days=random.randint(0, delta.days))


def generate_records(n):
    records = []
    snapshot_dates = [date(2026, 3, 14), date(2026, 3, 7), date(2026, 2, 28), date(2026, 2, 14)]
    last_movement_pool_start = date(2025, 9, 1)

    used_combos = set()
    attempts = 0
    while len(records) < n and attempts < n * 20:
        attempts += 1
        part_num = random.choice(PART_NUMBERS)
        branch = random.choice(BRANCHES)
        snapshot_date = random.choice(snapshot_dates)
        key = (part_num, branch, snapshot_date)
        if key in used_combos:
            continue
        used_combos.add(key)

        on_hand = random.randint(0, 80)
        safety_stock = random.randint(2, 25)
        reserved = random.randint(0, min(on_hand, 10)) if on_hand > 0 else 0
        open_po = random.choice([0, 0, 0, 6, 12, 24, 36])
        in_transit = random.choice([0, 0, 0, 6, 12]) if open_po > 0 else 0

        # Dead stock: last movement very old
        is_dead = random.random() < 0.08
        if is_dead:
            last_move = random_date(last_movement_pool_start, date(2025, 12, 31))
            on_hand = random.randint(1, 20)
        else:
            last_move = random_date(date(2026, 1, 1), snapshot_date)

        unit_cost = UNIT_COSTS.get(part_num, round(random.uniform(500, 20000), 2))
        stock_value = round(on_hand * unit_cost, 2)

        # Some items: expiry date (oils/chemicals)
        has_expiry = random.random() < 0.12
        expiry = random_date(date(2026, 4, 1), date(2027, 12, 31)) if has_expiry else None

        records.append({
            "snapshot_date": snapshot_date.strftime("%Y-%m-%d"),
            "part_number": part_num,
            "branch_cd": branch,
            "stock_on_hand": on_hand,
            "safety_stock_qty": safety_stock,
            "open_po_qty": open_po,
            "in_transit_qty": in_transit,
            "reserved_qty": reserved,
            "stock_value_inr": stock_value,
            "last_movement_date": last_move.strftime("%Y-%m-%d"),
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
        # Detect dead stock (last movement > 180 days before snapshot)
        try:
            from datetime import datetime
            snapshot = datetime.strptime(str(ws.cell(row=row_idx, column=snapshot_col).value), "%Y-%m-%d").date()
            last_move = datetime.strptime(str(ws.cell(row=row_idx, column=last_move_col).value), "%Y-%m-%d").date()
            is_dead = (snapshot - last_move).days > 180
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