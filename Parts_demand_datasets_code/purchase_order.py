"""
Generator: purchase_orders_raw.xlsx
RAW TABLE R4 — SAP MM Purchase Order History (ME2M)
Grain: One row = one PO line item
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

OUTPUT_PATH = "purchase_orders_raw.xlsx"
NUM_RECORDS = 400

PART_NUMBERS = [
    "4T-1234", "1R-0750", "7X-2200", "9X-4410", "3S-0220", "6I-6561",
    "2W-8810", "5P-0712", "8T-4121", "1K-6649", "4C-4038", "0R-8782",
    "6V-2150", "3G-4153", "9U-7991", "1W-0555", "5M-2894", "8J-6710",
    "2P-5765", "7C-9829", "4B-3440", "1S-3520", "6K-0762", "3T-8811",
    "9J-2041", "5R-4590", "2V-8830", "8P-1243", "4W-3311", "1U-6620",
]

VENDOR_IDS = ["V-0231", "V-0118", "V-0309", "V-0445", "V-0512", "V-0089", "V-0654",
              "V-0321", "V-0178", "V-0743", "V-0890", "V-0267"]

BRANCHES = ["HSR", "BLR", "DEL", "HYD", "CHN", "MUM"]

VENDOR_LEAD_TIMES = {
    "V-0231": 23, "V-0118": 6, "V-0309": 17, "V-0445": 9, "V-0512": 14,
    "V-0089": 30, "V-0654": 20, "V-0321": 12, "V-0178": 8, "V-0743": 25,
    "V-0890": 18, "V-0267": 11,
}

UNIT_COSTS = {
    "4T-1234": 18450, "1R-0750": 640, "7X-2200": 1240, "9X-4410": 12400,
    "3S-0220": 890, "6I-6561": 800, "2W-8810": 4500, "5P-0712": 9200,
    "8T-4121": 5600, "1K-6649": 450, "4C-4038": 320, "0R-8782": 32000,
    "6V-2150": 6800, "3G-4153": 11000, "9U-7991": 2200, "1W-0555": 3800,
    "5M-2894": 28000, "8J-6710": 7400, "2P-5765": 15000, "7C-9829": 1800,
    "4B-3440": 8500, "1S-3520": 22000, "6K-0762": 1900, "3T-8811": 2800,
    "9J-2041": 550, "5R-4590": 780, "2V-8830": 14000, "8P-1243": 3100,
    "4W-3311": 420, "1U-6620": 19500,
}


def random_date(start_date, end_date):
    delta = end_date - start_date
    return start_date + timedelta(days=random.randint(0, delta.days))


def generate_records(n):
    records = []
    po_counter = 55000

    for i in range(n):
        po_counter += random.randint(1, 5)
        part_num = random.choice(PART_NUMBERS)
        vendor_id = random.choice(VENDOR_IDS)
        branch = random.choice(BRANCHES)
        po_date = random_date(date(2025, 4, 1), date(2026, 3, 10))

        lead_time = VENDOR_LEAD_TIMES.get(vendor_id, 14)
        variance = random.randint(-3, 8)
        promised_days = lead_time + random.randint(-2, 3)
        actual_days = lead_time + variance

        promised_delivery = po_date + timedelta(days=max(promised_days, 3))

        status_roll = random.random()
        if po_date > date(2026, 2, 20):
            status = random.choice(["OPEN", "OPEN", "PARTIALLY_DELIVERED"])
        elif status_roll < 0.65:
            status = "CLOSED"
        elif status_roll < 0.80:
            status = "PARTIALLY_DELIVERED"
        elif status_roll < 0.92:
            status = "OPEN"
        else:
            status = "CANCELLED"

        qty_ordered = random.choice([1, 2, 4, 6, 10, 12, 20, 24, 36, 48, 60])

        if status == "CLOSED":
            qty_received = qty_ordered
            actual_delivery = po_date + timedelta(days=max(actual_days, 1))
            lead_time_actual = actual_days
        elif status == "PARTIALLY_DELIVERED":
            qty_received = random.randint(1, max(1, qty_ordered - 1))
            actual_delivery = po_date + timedelta(days=max(actual_days, 1))
            lead_time_actual = actual_days
        elif status in ("OPEN", "CANCELLED"):
            qty_received = None
            actual_delivery = None
            lead_time_actual = None
        else:
            qty_received = qty_ordered
            actual_delivery = po_date + timedelta(days=max(actual_days, 1))
            lead_time_actual = actual_days

        base_cost = UNIT_COSTS.get(part_num, round(random.uniform(500, 20000), 2))
        unit_price = round(base_cost * random.uniform(0.95, 1.10), 2)

        is_expedited = random.random() < 0.06

        records.append({
            "po_id": f"PO-{po_counter}",
            "po_line": random.randint(1, 5),
            "part_number": part_num,
            "vendor_id": vendor_id,
            "branch_cd": branch,
            "qty_ordered": qty_ordered,
            "qty_received": qty_received,
            "po_date": po_date.strftime("%Y-%m-%d"),
            "promised_delivery_date": promised_delivery.strftime("%Y-%m-%d"),
            "actual_delivery_date": actual_delivery.strftime("%Y-%m-%d") if actual_delivery else None,
            "unit_price_inr": unit_price,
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
        status_val = str(ws.cell(row=row_idx, column=status_col).value or "")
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
        "unit_price_inr": 15, "status": 22, "lead_time_actual_days": 22,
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