"""
Generator: afa_failure_raw.xlsx
RAW TABLE R6 -- CAT SIS / Workshop Job Lifecycle -- Applied Failure Analysis Records
Grain: One row = one failure analysis event linked to one job
~400 records

v2 changes:
- machine_id now paired with engine_serial_number / chassis_serial_number
  via the SAME shared machine pool as machine_smu_raw (consistent FKs)
- Single customer context (no customer_id column needed, per Gmmco's
  single-customer internal demo fleet)
- Noise: occasional missing probable_cause_raw, inconsistent failure_code
  casing, duplicate-ish afa_id collisions, blank smu_at_failure
"""

import random
import numpy as np
import pandas as pd
from datetime import date, timedelta
from faker import Faker
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

from shared_reference import RANDOM_SEED, build_machine_pool

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
fake = Faker("en_IN")
Faker.seed(RANDOM_SEED)

OUTPUT_PATH = "afa_failure_raw.xlsx"
NUM_RECORDS = 400

COMPONENT_CATEGORIES = ["Engine", "Undercarriage", "Hydraulics", "Electrical", "Drivetrain", "Structural"]

FAILURE_CODES = {
    "Engine": ["ENG-001", "ENG-008", "ENG-015", "ENG-022", "ENG-031", "ENG-045", "ENG-060", "ENG-077"],
    "Undercarriage": ["UCA-001", "UCA-011", "UCA-019", "UCA-023", "UCA-030", "UCA-042", "UCA-055"],
    "Hydraulics": ["HYD-010", "HYD-021", "HYD-033", "HYD-041", "HYD-055", "HYD-062", "HYD-079"],
    "Electrical": ["ELC-005", "ELC-012", "ELC-023", "ELC-034", "ELC-041", "ELC-056"],
    "Drivetrain": ["DRV-007", "DRV-015", "DRV-028", "DRV-041", "DRV-053", "DRV-066"],
    "Structural": ["STR-003", "STR-018", "STR-027", "STR-039", "STR-051"],
}

PROBABLE_CAUSES = {
    "Engine": [
        "oil filter bypass - extended PM interval",
        "fuel contamination - water ingress",
        "overheating - coolant leak",
        "piston ring wear - high SMU operation",
        "turbocharger failure - oil starvation",
        "crankshaft bearing wear - lubrication failure",
        "valve train wear - extended oil change interval",
        "injector failure - fuel quality issue",
        "cylinder liner wear - abrasive ingestion",
        "head gasket failure - thermal cycling",
    ],
    "Undercarriage": [
        "track wear excessive - high SMU",
        "Track Link Fatigue Crack",
        "idler wear - abrasive terrain operation",
        "sprocket wear - track misalignment",
        "carrier roller seal failure - water contamination",
        "track roller flat spot - impact damage",
        "bushing wear - inadequate lubrication",
        "recoil spring failure - debris impact",
        "track shoe cracking - overloading",
        "master link failure - fatigue",
    ],
    "Hydraulics": [
        "seal leak - contamination entry",
        "pump cavitation - low oil level",
        "control valve spool sticking - contaminated oil",
        "cylinder rod scoring - seal failure",
        "hose burst - pressure spike",
        "filter bypass - blocked element",
        "travel motor seal failure - overheating",
        "swing motor noise - bearing wear",
        "relief valve malfunction - pressure setting drift",
        "pilot circuit failure - contaminated oil",
    ],
    "Electrical": [
        "sensor failure - water ingress",
        "wiring harness chafing - vibration damage",
        "alternator failure - bearing wear",
        "starter motor failure - overheating",
        "ECM fault - voltage spike",
        "solenoid valve coil burnout",
        "battery drain - parasitic load",
        "CAN bus communication error",
        "fuel level sensor fault",
        "throttle sensor drift",
    ],
    "Drivetrain": [
        "final drive seal failure - contamination",
        "swing bearing wear - lubrication failure",
        "travel gearbox noise - gear tooth wear",
        "drive coupling failure - misalignment",
        "planet gear wear - overloading",
        "ring gear crack - impact load",
        "sun gear failure - lubrication starvation",
        "differential bearing failure - contamination",
        "transfer gear wear - extended service interval",
        "sprocket hub crack - impact damage",
    ],
    "Structural": [
        "boom pin wear - bushing failure",
        "bucket adapter crack - overloading",
        "tooth adapter wear - abrasive material",
        "wear plate cracking - impact damage",
        "cutting edge wear - abrasive terrain",
        "sidebar protector damage - rock impact",
        "bucket lip shroud failure - impact",
        "GET wear - extended service interval",
        "wear button loss - abrasion",
        "bucket crack - overloading",
    ],
}

REPAIR_CATEGORIES = ["PLANNED_PM", "FAILURE_REPAIR", "WARRANTY_REPAIR", "REWORK"]


def random_date(start_date, end_date):
    delta = end_date - start_date
    return start_date + timedelta(days=random.randint(0, delta.days))


def generate_records(n):
    records = []
    start_date = date(2025, 1, 1)
    end_date = date(2026, 3, 31)

    machine_pool = build_machine_pool(pool_size=120)
    job_pool = [f"WO-{random.randint(80000, 99999)}" for _ in range(200)]

    afa_counter = 8800
    recent_failures = {}
    seen_afa_ids = set()

    for i in range(n):
        afa_counter += random.randint(1, 4)
        component_cat = random.choice(COMPONENT_CATEGORIES)
        failure_code = random.choice(FAILURE_CODES[component_cat])

        # Noise: inconsistent failure_code casing
        if random.random() < 0.06:
            failure_code = failure_code.lower()

        cause = random.choice(PROBABLE_CAUSES[component_cat])
        # Noise: occasionally blank probable_cause_raw (analyst hasn't filled it yet)
        cause_val = cause if random.random() > 0.04 else None

        machine = random.choice(machine_pool)
        job_id = random.choice(job_pool)
        afa_date = random_date(start_date, end_date)

        smu = random.randint(1000, 18000)
        # Noise: occasionally missing smu_at_failure (telematics gap)
        smu_val = smu if random.random() > 0.03 else None

        parts_replaced = random.random() < 0.85

        repair_cat_weights = {
            "PLANNED_PM": 0.20, "FAILURE_REPAIR": 0.55,
            "WARRANTY_REPAIR": 0.15, "REWORK": 0.10,
        }
        repair_cat = random.choices(
            list(repair_cat_weights.keys()), weights=list(repair_cat_weights.values())
        )[0]

        key = (machine["machine_id"], failure_code.upper())
        if key in recent_failures:
            recurrence = (afa_date - recent_failures[key]).days <= 90
        else:
            recurrence = False
        recent_failures[key] = afa_date

        afa_id = f"AFA-{afa_counter}"
        # Noise: small chance of duplicate afa_id (system resubmission)
        if random.random() < 0.008 and seen_afa_ids:
            afa_id = random.choice(list(seen_afa_ids))
        else:
            seen_afa_ids.add(afa_id)

        # Noise: occasionally missing chassis/engine serial (legacy record)
        chassis_val = machine["chassis_serial_number"] if random.random() > 0.05 else None
        engine_val = machine["engine_serial_number"] if random.random() > 0.06 else None

        records.append({
            "afa_id": afa_id,
            "job_id": job_id,
            "machine_id": machine["machine_id"],
            "chassis_serial_number": chassis_val,
            "engine_serial_number": engine_val,
            "component_category": component_cat,
            "failure_code": failure_code,
            "probable_cause_raw": cause_val,
            "afa_date": afa_date.strftime("%Y-%m-%d"),
            "smu_at_failure": smu_val,
            "parts_replaced_flag": parts_replaced,
            "repair_category": repair_cat,
            "recurrence_flag": recurrence,
        })
    return records


def apply_formatting(ws, df):
    header_fill = PatternFill("solid", start_color="1F4E79")
    header_font = Font(bold=True, color="FFFFFF", name="Arial", size=10)
    alt_fill = PatternFill("solid", start_color="D6E4F0")
    normal_fill = PatternFill("solid", start_color="FFFFFF")
    recurrence_fill = PatternFill("solid", start_color="FFD9B3")
    border = Border(
        left=Side(style="thin", color="BFBFBF"),
        right=Side(style="thin", color="BFBFBF"),
        top=Side(style="thin", color="BFBFBF"),
        bottom=Side(style="thin", color="BFBFBF"),
    )
    center = Alignment(horizontal="center", vertical="center")
    left = Alignment(horizontal="left", vertical="center")

    recurrence_col = list(df.columns).index("recurrence_flag") + 1

    for col_idx, col_name in enumerate(df.columns, 1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = center
        cell.border = border

    for row_idx in range(2, len(df) + 2):
        is_recur = ws.cell(row=row_idx, column=recurrence_col).value
        if is_recur is True or str(is_recur).lower() == "true":
            row_fill = recurrence_fill
        else:
            row_fill = alt_fill if row_idx % 2 == 0 else normal_fill

        for col_idx in range(1, len(df.columns) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.fill = row_fill
            cell.border = border
            cell.font = Font(name="Arial", size=9)
            cell.alignment = left

    col_widths = {
        "afa_id": 13, "job_id": 13, "machine_id": 13,
        "chassis_serial_number": 22, "engine_serial_number": 20,
        "component_category": 20, "failure_code": 14,
        "probable_cause_raw": 40, "afa_date": 13,
        "smu_at_failure": 15, "parts_replaced_flag": 20,
        "repair_category": 18, "recurrence_flag": 16,
    }
    for col_idx, col_name in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(col_idx)].width = col_widths.get(col_name, 15)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def main():
    records = generate_records(NUM_RECORDS)
    df = pd.DataFrame(records)
    df.to_excel(OUTPUT_PATH, index=False, sheet_name="afa_failure_raw")
    wb = load_workbook(OUTPUT_PATH)
    ws = wb.active
    ws.title = "afa_failure_raw"
    apply_formatting(ws, df)
    wb.save(OUTPUT_PATH)
    print(f"Generated {OUTPUT_PATH} with {len(df)} records.")


if __name__ == "__main__":
    main()