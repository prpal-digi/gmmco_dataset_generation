"""
Generator: machine_smu_raw.xlsx
RAW TABLE R7 -- VisionLink Telematics Daily SMU Reading Per Machine
Grain: One row = one machine x one reading date
~400 records

v2 changes:
- Single customer (CAT/Gmmco internal fleet) -- customer_id column REMOVED
- Branches restricted to NGP / CHN
- Added engine_serial_number and chassis_serial_number columns (linked,
  consistent per machine via shared_reference.build_machine_pool)
- Noise: occasional missing SMU reading, inconsistent branch casing,
  out-of-order/duplicate reading dates, blank fleet_assignment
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
    RANDOM_SEED, CANONICAL_BRANCHES, BRANCH_RAW_VARIANTS, build_machine_pool,
)

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

OUTPUT_PATH = "machine_smu_raw.xlsx"
NUM_RECORDS = 400

WARRANTY_STATUSES = ["ACTIVE", "EXPIRED", "CVA"]
FLEET_ASSIGNMENTS = ["Mining", "Construction", "Quarrying", "Infrastructure"]

SERVICE_INTERVAL = 500

MODEL_DAILY_SMU = {
    "336D": (5.5, 8.5), "349E": (6.0, 9.5), "352F": (6.5, 10.0), "374F": (7.0, 11.0),
    "320D": (4.5, 7.5), "330D": (5.0, 8.0), "390F": (7.5, 11.5), "345C": (6.0, 9.0),
    "365C": (7.0, 10.5), "D9T": (8.0, 14.0), "D8T": (7.5, 13.0), "D6T": (6.5, 11.0),
    "14M": (7.0, 12.0), "16M": (8.0, 13.0), "24M": (9.0, 15.0),
    "980H": (6.0, 10.0), "966H": (5.5, 9.0), "950H": (5.0, 8.5),
    "740B": (8.0, 13.0), "745C": (8.5, 14.0), "773F": (9.0, 15.0),
    "777F": (9.5, 16.0), "785D": (10.0, 17.0), "793F": (11.0, 18.0), "795F": (12.0, 20.0),
}


def branch_for(canonical):
    candidates = [b for b in BRANCH_RAW_VARIANTS if
                  (canonical == "NGP" and ("NGP" in b.upper() or "NAG" in b.upper())) or
                  (canonical == "CHN" and ("CHN" in b.upper() or "CHE" in b.upper()))]
    return random.choice(candidates) if candidates else canonical


def generate_records(n):
    records = []
    machine_pool = build_machine_pool(pool_size=120)

    # Force pool branches to canonical NGP/CHN only (shared pool already
    # uses CANONICAL_BRANCHES but reassert for safety)
    for m in machine_pool:
        if m["branch_cd"] not in CANONICAL_BRANCHES:
            m["branch_cd"] = random.choice(CANONICAL_BRANCHES)

    machine_state = {}
    for m in machine_pool:
        min_r, max_r = MODEL_DAILY_SMU.get(m["machine_model"], (5.0, 9.0))
        daily_rate = round(random.uniform(min_r, max_r), 2)
        machine_state[m["machine_id"]] = {
            **m,
            "base_smu": random.randint(500, 22000),
            "daily_rate": daily_rate,
            "warranty_status": random.choices(WARRANTY_STATUSES, weights=[0.25, 0.60, 0.15])[0],
            "fleet_assignment": random.choice(FLEET_ASSIGNMENTS),
        }

    reading_dates = [date(2026, 3, 14) - timedelta(days=i) for i in range(7)]
    used_combos = set()

    while len(records) < n:
        machine_id = random.choice(list(machine_state.keys()))
        machine = machine_state[machine_id]
        reading_date = random.choice(reading_dates)
        key = (machine_id, reading_date)

        # Noise: small chance of allowing a duplicate reading (sensor resend)
        if key in used_combos and random.random() > 0.02:
            continue
        used_combos.add(key)

        days_offset = (date(2026, 3, 14) - reading_date).days
        current_smu = int(machine["base_smu"] + machine["daily_rate"] * (30 - days_offset))

        # Noise: occasional sensor glitch -- SMU reading missing or stale (0)
        smu_roll = random.random()
        if smu_roll < 0.02:
            current_smu_val = None
        elif smu_roll < 0.03:
            current_smu_val = 0
        else:
            current_smu_val = current_smu

        smu_mod = current_smu % SERVICE_INTERVAL
        next_service_smu = current_smu + (SERVICE_INTERVAL - smu_mod)
        if random.random() < 0.10:
            next_service_smu = current_smu - random.randint(10, 150)

        warranty_status = machine["warranty_status"]
        if current_smu > 12000 and warranty_status == "ACTIVE":
            warranty_status = "EXPIRED"

        # Noise: inconsistent warranty status casing
        if random.random() < 0.05:
            warranty_status = warranty_status.lower()

        branch_raw = branch_for(machine["branch_cd"])

        # Noise: occasional blank fleet_assignment
        fleet_val = machine["fleet_assignment"] if random.random() > 0.04 else None

        # Noise: occasional missing chassis or engine serial (legacy machine
        # not yet fully registered in CAT SIS)
        chassis_val = machine["chassis_serial_number"] if random.random() > 0.03 else None
        engine_val = machine["engine_serial_number"] if random.random() > 0.04 else None

        records.append({
            "machine_id": machine_id,
            "chassis_serial_number": chassis_val,
            "engine_serial_number": engine_val,
            "machine_model": machine["machine_model"],
            "current_smu_hours": current_smu_val,
            "smu_reading_date": reading_date.strftime("%Y-%m-%d"),
            "branch_cd": branch_raw,
            "warranty_status": warranty_status,
            "next_service_smu": next_service_smu,
            "avg_daily_smu_rate": machine["daily_rate"],
            "fleet_assignment": fleet_val,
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
            curr_val = ws.cell(row=row_idx, column=smu_col).value
            curr = int(curr_val) if curr_val not in (None, "") else None
            next_s = int(ws.cell(row=row_idx, column=next_smu_col).value or 0)
            if curr is None:
                row_fill = alt_fill if row_idx % 2 == 0 else normal_fill
            else:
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
        "machine_id": 14, "chassis_serial_number": 22, "engine_serial_number": 20,
        "machine_model": 15, "current_smu_hours": 18, "smu_reading_date": 18,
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