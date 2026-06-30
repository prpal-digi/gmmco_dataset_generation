"""
Generator: purchase_orders_raw.xlsx
RAW TABLE R4 -- SAP MM Purchase Order History (ME2M)
Grain: One row = one PO line item
~400 records

v2 changes:
- Branches restricted to NGP / CHN only
- vendor_id / part_number consistent with shared_reference catalogue
- Noise: occasional missing promised_delivery_date, price typos,
  inconsistent status casing, duplicate-ish PO lines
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
    RANDOM_SEED, CANONICAL_BRANCHES, BRANCH_RAW_VARIANTS,
    PART_NUMBERS, PART_CATALOGUE, VENDOR_IDS, VENDOR_LEAD_TIME_PROFILE,
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

OUTPUT_PATH = "purchase_orders_raw.xlsx"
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
    po_counter = 55000

    for i in range(n):
        po_counter += random.randint(1, 5)
        part_num = random.choice(PART_NUMBERS)

        # vendor should usually be the part's primary vendor, but sometimes
        # procurement uses an alternate vendor (realistic variance)
        primary_vendor = PART_CATALOGUE.get(part_num, (None, random.choice(VENDOR_IDS), None, None))[1]
        vendor_id = primary_vendor if random.random() > 0.15 else random.choice(VENDOR_IDS)

        canonical_branch = random.choice(CANONICAL_BRANCHES)
        branch_raw = branch_for(canonical_branch)
        po_date = random_date(date(2025, 4, 1), date(2026, 3, 10))

        lead_time = VENDOR_LEAD_TIME_PROFILE.get(vendor_id, 14)
        variance = random.randint(-3, 9)
        promised_days = int(lead_time) + random.randint(-2, 3)
        actual_days = int(lead_time) + variance

        promised_delivery = po_date + timedelta(days=max(promised_days, 3))
        # Noise: occasionally promised_delivery_date missing
        promised_delivery_val = promised_delivery.strftime("%Y-%m-%d") if random.random() > 0.04 else None

        status_roll = random.random()
        if po_date > date(2026, 2, 20):
            status = random.choice(["OPEN", "OPEN", "PARTIALLY_DELIVERED"])
        elif status_roll < 0.62:
            status = "CLOSED"
        elif status_roll < 0.78:
            status = "PARTIALLY_DELIVERED"
        elif status_roll < 0.91:
            status = "OPEN"
        else:
            status = "CANCELLED"

        # Noise: inconsistent status casing
        if random.random() < 0.06:
            status = status.lower()
        elif random.random() < 0.10:
            status = status.title()

        qty_ordered = random.choice([1, 2, 4, 6, 10, 12, 20, 24, 36, 48, 60])

        if status.upper() == "CLOSED":
            qty_received = qty_ordered
            actual_delivery = po_date + timedelta(days=max(actual_days, 1))
            lead_time_actual = actual_days
        elif status.upper() == "PARTIALLY_DELIVERED":
            qty_received = random.randint(1, max(1, qty_ordered - 1))
            actual_delivery = po_date + timedelta(days=max(actual_days, 1))
            lead_time_actual = actual_days
        elif status.upper() in ("OPEN", "CANCELLED"):
            qty_received = None
            actual_delivery = None
            lead_time_actual = None
        else:
            qty_received = qty_ordered
            actual_delivery = po_date + timedelta(days=max(actual_days, 1))
            lead_time_actual = actual_days

        base_cost = PART_CATALOGUE.get(part_num, (None, None, round(random.uniform(500, 20000), 2), None))[2]
        unit_price = round(base_cost * random.uniform(0.92, 1.15), 2)

        # Noise: occasional currency-symbol-formatted price (string)
        if random.random() < 0.04:
            unit_price_val = f"INR {unit_price:,.2f}"
        else:
            unit_price_val = unit_price

        is_expedited = random.random() < 0.07

        # Noise: occasional duplicate po_line within same po_id (data error)
        po_line = random.randint(1, 5)

        records.append({
            "po_id": f"PO-{po_counter}",
            "po_line": po_line,
            "part_number": part_num,
            "vendor_id": vendor_id,
            "branch_cd": branch_raw,
            "qty_ordered": qty_ordered,
            "qty_received": qty_received,
            "po_date": po_date.strftime("%Y-%m-%d"),
            "promised_delivery_date": promised_delivery_val,
            "actual_delivery_date": actual_delivery.strftime("%Y-%m-%d") if actual_delivery else None,
            "unit_price_inr": unit_price_val,
            "status": status,
            "lead_time_actual_days": lead_time_actual,
            "expedite_flag": is_expedited,
        })
    return records


def apply_formatting(ws, df):
    header_fill = PatternFill("solid", start_color="1F4E79")
    header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    alt_fill = PatternFill("solid", start_color="D6E4F0")
    normal_fill = PatternFill("solid", start_color="FFFFFF")
    open_fill = PatternFill("solid", start_color="FFF2CC")
    cancelled_fill = PatternFill("solid", start_color="FFE0E0")
    border = Border(
        left=Side(style="thin", color="BFBFBF"),
        right=Side(style="thin", color="BFBFBF"),
        top=Side(style="thin", color="BFBFBF"),
        bottom=Side(style="thin", color="BFBFBF"),
    )
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")

    status_col = list(df.columns).index("status") + 1

    for col_idx, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = border

    for row_idx in range(2, len(df) + 2):
        status_val = str(ws.cell(row=row_idx, column=status_col).value or "").upper()
        if status_val == "OPEN":
            row_fill = open_fill
        elif status_val == "CANCELLED":
            row_fill = cancelled_fill
        else:
            row_fill = alt_fill if row_idx % 2 == 0 else normal_fill

        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = row_fill
            cell.border = border
            cell.font = Font(name="Arial", size=9)
            cell.alignment = left

    col_widths = {
        "po_id": 13, "po_line": 9, "part_number": 14, "vendor_id": 11,
        "branch_cd": 11, "qty_ordered": 13, "qty_received": 13,
        "po_date": 12, "promised_delivery_date": 22, "actual_delivery_date": 22,
        "unit_price_inr": 17, "status": 22, "lead_time_actual_days": 22,
        "expedite_flag": 14,
    }
    for col_idx, col_name in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 14)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main():
    records = generate_records(NUM_RECORDS)
    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_PATH, index=False, sheet_name="purchase_orders_raw")
    wb = load_workbook(OUTPUT_PATH)
    ws = wb.active
    ws.title = "purchase_orders_raw"
    apply_formatting(ws, df)
    wb.save(OUTPUT_PATH)
    print(f"Generated {OUTPUT_PATH} with {len(df)} records.")


if __name__ == "__main__":
    main()