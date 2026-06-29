"""
Generator: machine_smu_raw.xlsx
RAW TABLE R7 — VisionLink Telematics Daily SMU Reading Per Machine
Grain: One row = one machine x one reading date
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

OUTPUT_PATH = "machine_smu_raw.xlsx"
NUM_RECORDS = 400

BRANCHES = ["HSR", "BLR", "DEL", "HYD", "CHN", "MUM", "NGP", "VZG", "JAI", "AMD"]

MACHINE_MODELS = [
    "336D", "349E", "352F", "374F", "320D", "330D", "390F", "345C", "365C",
    "D9T", "D8T", "D6T", "14M", "16M", "24M", "980H", "966H", "950H",
    "740B", "745C", "773F", "777F", "785D", "793F", "795F",
    "336E", "349F", "352", "374", "395",
]

WARRANTY_STATUSES = ["ACTIVE", "EXPIRED", "CVA"]

FLEET_ASSIGNMENTS = ["Mining", "Construction", "Quarrying", "Infrastructure", "Agriculture", "Government"]

CUSTOMER_IDS = [f"CUST-{100 + i}" for i in range(1, 120)]

SERVICE_INTERVALS = {
    "336D": 500, "349E": 500, "352F": 500, "374F": 500, "320D": 500,
    "330D": 500, "390F": 500, "345C": 500, "365C": 500,
    "D9T": 500, "D8T": 500, "D6T": 500,
    "14M": 500, "16M": 500, "24M": 500,
    "980H": 500, "966H": 500, "950H": 500,
    "740B": 500, "745C": 500, "773F": 500, "777F": 500,
    "785D": 500, "793F": 500, "795F": 500,
    "336E": 500, "349F": 500, "352": 500, "374": 500, "395": 500,
}

MODEL_DAILY_SMU = {
    "336D": (5.5, 8.5), "349E": (6.0, 9.5), "352F": (6.5, 10.0), "374F": (7.0, 11.0),
    "320D": (4.5, 7.5), "330D": (5.0, 8.0), "390F": (7.5, 11.5), "345C": (6.0, 9.0),
    "365C": (7.0, 10.5), "D9T": (8.0, 14.0), "D8T": (7.5, 13.0), "D6T": (6.5, 11.0),
    "14M": (7.0, 12.0), "16M": (8.0, 13.0), "24M": (9.0, 15.0),
    "980H": (6.0, 10.0), "966H": (5.5, 9.0), "950H": (5.0, 8.5),
    "740B": (8.0, 13.0), "745C": (8.5, 14.0), "773F": (9.0, 15.0),
    "777F": (9.5, 16.0), "785D": (10.0, 17.0), "793F": (11.0, 18.0), "795F": (12.0, 20.0),
    "336E": (5.5, 8.5), "349F": (6.0, 9.5), "352": (6.5, 10.0), "374": (7.0, 11.0), "395": (7.5, 12.0),
}


def generate_records(n):
    records = []
    machine_pool_size = 120
    machines = []
    for i in range(machine_pool_size):
        model = random.choice(MACHINE_MODELS)
        min_r, max_r = MODEL_DAILY_SMU.get(model, (5.0, 9.0))
        daily_rate = round(random.uniform(min_r, max_r), 2)
        machines.append({
            "machine_id": f"M-{70000 + i + 1}",
            "customer_id": random.choice(CUSTOMER_IDS),
            "machine_model": model,
            "base_smu": random.randint(500, 22000),
            "daily_rate": daily_rate,
            "branch_cd": random.choice(BRANCHES),
            "fleet_assignment": random.choice(FLEET_ASSIGNMENTS),
            "warranty_status": random.choices(
                WARRANTY_STATUSES, weights=[0.25, 0.60, 0.15]
            )[0],
        })

    reading_dates = [date(2026, 3, 14) - timedelta(days=i) for i in range(7)]
    used_combos = set()

    while len(records) < n:
        machine = random.choice(machines)
        reading_date = random.choice(reading_dates)
        key = (machine["machine_id"], reading_date)
        if key in used_combos:
            continue
        used_combos.add(key)

        days_offset = (date(2026, 3, 14) - reading_date).days
        current_smu = int(machine["base_smu"] + machine["daily_rate"] * (30 - days_offset))

        svc_interval = SERVICE_INTERVALS.get(machine["machine_model"], 500)
        smu_mod = current_smu % svc_interval
        next_service_smu = current_smu + (svc_interval - smu_mod)

        # Randomly make some overdue
        if random.random() < 0.10:
            next_service_smu = current_smu - random.randint(10, 150)

        warranty_status = machine["warranty_status"]
        if current_smu > 12000 and warranty_status == "ACTIVE":
            warranty_status = "EXPIRED"

        records.append({
            "machine_id": machine["machine_id"],
            "customer_id": machine["customer_id"],
            "machine_model": machine["machine_model"],
            "current_smu_hours": current_smu,
            "smu_reading_date": reading_date.strftime("%Y-%m-%d"),
            "branch_cd": machine["branch_cd"],
            "warranty_status": warranty_status,
            "next_service_smu": next_service_smu,
            "avg_daily_smu_rate": machine["daily_rate"],
            "fleet_assignment": machine["fleet_assignment"],
        })

    return records[:n]


def apply_formatting(ws, df):
    header_fill = PatternFill("solid", start_color="1F4E79")
    header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    alt_fill = PatternFill("solid", start_color="D6E4F0")
    normal_fill = PatternFill("solid", start_color="FFFFFF")
    overdue_fill = PatternFill("solid", start_color="FFE0E0")
    due_soon_fill = PatternFill("solid", start_color="FFF2CC")
    border = Border(
        left=Side(style="thin", color="BFBFBF"),
        right=Side(style="thin", color="BFBFBF"),
        top=Side(style="thin", color="BFBFBF"),
        bottom=Side(style="thin", color="BFBFBF"),
    )
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")

    smu_col = list(df.columns).index("current_smu_hours") + 1
    next_smu_col = list(df.columns).index("next_service_smu") + 1

    for col_idx, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = border

    for row_idx in range(2, len(df) + 2):
        try:
            curr = int(ws.cell(row=row_idx, column=smu_col).value or 0)
            next_s = int(ws.cell(row=row_idx, column=next_smu_col).value or 0)
            gap = next_s - curr
            if gap < 0:
                row_fill = overdue_fill
            elif gap <= 100:
                row_fill = due_soon_fill
            else:
                row_fill = alt_fill if row_idx % 2 == 0 else normal_fill
        except Exception:
            row_fill = alt_fill if row_idx % 2 == 0 else normal_fill

        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = row_fill
            cell.border = border
            cell.font = Font(name="Arial", size=9)
            cell.alignment = left

    col_widths = {
        "machine_id": 14, "customer_id": 14, "machine_model": 15,
        "current_smu_hours": 18, "smu_reading_date": 18,
        "branch_cd": 11, "warranty_status": 17, "next_service_smu": 18,
        "avg_daily_smu_rate": 20, "fleet_assignment": 18,
    }
    for col_idx, col_name in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 15)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main():
    records = generate_records(NUM_RECORDS)
    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_PATH, index=False, sheet_name="machine_smu_raw")
    wb = load_workbook(OUTPUT_PATH)
    ws = wb.active
    ws.title = "machine_smu_raw"
    apply_formatting(ws, df)
    wb.save(OUTPUT_PATH)
    print(f"Generated {OUTPUT_PATH} with {len(df)} records.")


if __name__ == "__main__":
    main()