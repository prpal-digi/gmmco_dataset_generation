import random
import string
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

JOB_HISTORY_PATH = "D:\\gmmco data generation\\job_history.csv"
WORK_ORDER_PATH = "D:\\gmmco data generation\\work_order.csv"
TECHNICIANS_PATH = "D:\\gmmco data generation\\bronze_layer_technicians.csv"
BAY_MASTER_PATH = "D:\\gmmco data generation\\Bay_master.xlsx"

output_path = "D:\\gmmco data generation\\service_jobs_bronze.csv"

N_RECORDS = 5000
SEED = 42
NEAR_DUPLICATE_RATIO = 0.04
RULE_VIOLATION_RATIO = 0.03

random.seed(SEED)
np.random.seed(SEED)

VALID_BRANCHES = ["B1001", "B1002", "B1003", "B1004", "B1005", "B1006",
                   "B2001", "B2002", "B2003", "B2004"]

INVALID_BRANCH_POOL = ["B3001", "B3010", "B9999", "B1099", "BLR001", "b1001"]

NULL_VARIANTS = ["", "N/A", "NA", "NULL", "null", "Null", "Unknown", "unknown", "--", None]

JOB_OPS = [
    ("Engine Overhaul", "ENG-OH"),
    ("Hydraulic Repair", "HYD-RPR"),
    ("Transmission Rebuild", "TRN-RBL"),
    ("Component Assembly", "CMP-ASM"),
    ("Preventive Maintenance", "PM"),
    ("Electrical Diagnostics", "ELEC-DIAG"),
    ("Quality Inspection", "QC-INSP"),
]

JOB_CODE_ALIASES = {
    "PM": ["PM", "Preventive Maint.", "PREVENTIVE MAINTENANCE", "pm", "Pm"],
    "ENG-OH": ["ENG-OH", "Eng Overhaul", "ENGINE OVERHAUL", "eng-oh"],
    "HYD-RPR": ["HYD-RPR", "Hyd Repair", "HYDRAULIC REPAIR", "hyd-rpr"],
    "TRN-RBL": ["TRN-RBL", "Trans Rebuild", "TRANSMISSION REBUILD", "trn-rbl"],
    "CMP-ASM": ["CMP-ASM", "Comp Assembly", "COMPONENT ASSEMBLY", "cmp-asm"],
    "ELEC-DIAG": ["ELEC-DIAG", "Elec Diagnostics", "ELECTRICAL DIAGNOSTICS", "elec-diag"],
    "QC-INSP": ["QC-INSP", "Quality Insp.", "QUALITY INSPECTION", "qc-insp"],
}

STATUS_VARIANTS = {
    "Open": ["Open", "OPEN", "open"],
    "In-Progress": ["In-Progress", "IN PROGRESS", "in-progress", "In Progress", "INPROGRESS"],
    "On-Hold": ["On-Hold", "ON HOLD", "on-hold", "Hold"],
    "Completed": ["Completed", "COMPLETE", "Complete", "Done", "DONE", "Closed", "CLOSED", "completed"],
    "Cancelled": ["Cancelled", "CANCELLED", "cancelled", "Canceled", "CANCELED"],
}

PRIORITY_VALUES = ["Critical", "High", "Medium", "Low"]

DATE_FORMATS = ["%m/%d/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%b %d, %Y", "%m-%d-%y"]
TIMESTAMP_FORMATS = ["%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M", "%d-%m-%Y %I:%M %p", "%Y/%m/%d %H:%M:%S"]

SPECIAL_CHAR_NOISE = ["#", "@", "$", "%", "*", "~", "!!"]


def load_reference_data():
    job_history = pd.read_csv(JOB_HISTORY_PATH)
    work_order = pd.read_csv(WORK_ORDER_PATH)
    technicians = pd.read_csv(TECHNICIANS_PATH)
    bay_master = pd.read_excel(BAY_MASTER_PATH)

    job_history["branch_id"] = job_history["branch_id"].astype(str).str.strip()
    work_order["branch_id"] = work_order["branch_id"].astype(str).str.strip()
    technicians["branch_id"] = technicians["branch_id"].astype(str).str.strip()
    bay_master["branch_id"] = bay_master["branch_id"].astype(str).str.strip()
    work_order["wo_id"] = work_order["wo_id"].astype(str).str.strip()
    technicians["tech_id"] = technicians["tech_id"].astype(str).str.strip()
    bay_master["bay_id"] = bay_master["bay_id"].astype(str).str.strip()
    bay_master["workshop_id"] = bay_master["workshop_id"].astype(str).str.strip()

    job_history_pool = {
        b: job_history[job_history["branch_id"] == b].to_dict("records")
        for b in VALID_BRANCHES
    }
    work_order_pool = {
        b: work_order[work_order["branch_id"] == b].to_dict("records")
        for b in VALID_BRANCHES
    }
    technician_pool = {
        b: technicians[technicians["branch_id"] == b].to_dict("records")
        for b in VALID_BRANCHES
    }
    bay_pool = {
        b: bay_master[bay_master["branch_id"] == b].to_dict("records")
        for b in VALID_BRANCHES
    }

    all_job_rows = job_history.to_dict("records")
    all_wo_rows = work_order.to_dict("records")
    all_tech_rows = technicians.to_dict("records")

    return {
        "job_history_pool": job_history_pool,
        "work_order_pool": work_order_pool,
        "technician_pool": technician_pool,
        "bay_pool": bay_pool,
        "all_job_rows": all_job_rows,
        "all_wo_rows": all_wo_rows,
        "all_tech_rows": all_tech_rows,
    }


def maybe_null(value, prob=0.06):
    if random.random() < prob:
        return random.choice(NULL_VARIANTS)
    return value


def pad_spaces(value, prob=0.14):
    if value is None:
        return value
    if random.random() < prob:
        style = random.choice(["lead", "trail", "both"])
        s = str(value)
        if style == "lead":
            return "  " + s
        if style == "trail":
            return s + "  "
        return " " + s + " "
    return value


def mixed_case(value, prob=0.25):
    if not isinstance(value, str):
        return value
    if random.random() < prob:
        style = random.choice(["upper", "lower", "title"])
        if style == "upper":
            return value.upper()
        if style == "lower":
            return value.lower()
        return value.title()
    return value


def typo(value, prob=0.05):
    if not isinstance(value, str) or len(value) < 4:
        return value
    if random.random() < prob:
        idx = random.randint(1, len(value) - 2)
        chars = list(value)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)
    return value


def inject_special_chars(value, prob=0.04):
    if not isinstance(value, str):
        return value
    if random.random() < prob:
        return value + " " + random.choice(SPECIAL_CHAR_NOISE)
    return value


def random_date_string(start_year=2022, end_year=2025):
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = (end - start).days
    dt = start + timedelta(days=random.randint(0, max(delta, 1)))
    fmt = random.choice(DATE_FORMATS)
    return dt, dt.strftime(fmt)


def random_timestamp_string(base_dt, max_offset_days=5):
    offset = random.randint(0, max_offset_days)
    ts = base_dt + timedelta(days=offset, hours=random.randint(0, 23), minutes=random.randint(0, 59))
    fmt = random.choice(TIMESTAMP_FORMATS)
    return ts, ts.strftime(fmt)


def messy_phone():
    n = "".join(str(random.randint(0, 9)) for _ in range(10))
    style = random.choice([
        f"+91-{n[:5]}-{n[5:]}",
        f"0{n}",
        f"({n[:3]}) {n[3:6]}-{n[6:]}",
        f"{n[:5]} {n[5:]}",
        f"+91{n}",
        n,
    ])
    return style


def messy_numeric(value, negative_prob=0.03, outlier_prob=0.03, outlier_multiplier=8):
    r = random.random()
    if r < negative_prob:
        return -abs(round(value, 2))
    if r < negative_prob + outlier_prob:
        return round(value * outlier_multiplier, 2)
    return round(value, 2)


def pick_status_variant():
    canonical = random.choices(
        list(STATUS_VARIANTS.keys()), weights=[15, 20, 10, 45, 10], k=1
    )[0]
    return random.choice(STATUS_VARIANTS[canonical])


def build_row(idx, ref, use_violation):
    if use_violation:
        branch_id = random.choice(INVALID_BRANCH_POOL)
        job_row = random.choice(ref["all_job_rows"]) if ref["all_job_rows"] else {}
        wo_row = random.choice(ref["all_wo_rows"]) if ref["all_wo_rows"] else {}
        tech_row = random.choice(ref["all_tech_rows"]) if ref["all_tech_rows"] else {}
        bay_row = {}
    else:
        branch_id = random.choice(VALID_BRANCHES)
        job_pool = ref["job_history_pool"].get(branch_id) or ref["all_job_rows"]
        wo_pool = ref["work_order_pool"].get(branch_id) or ref["all_wo_rows"]
        tech_pool = ref["technician_pool"].get(branch_id) or ref["all_tech_rows"]
        bay_pool_branch = ref["bay_pool"].get(branch_id) or []
        job_row = random.choice(job_pool) if job_pool else {}
        wo_row = random.choice(wo_pool) if wo_pool else {}
        tech_row = random.choice(tech_pool) if tech_pool else {}
        bay_row = random.choice(bay_pool_branch) if bay_pool_branch else {}

    job_id = str(job_row.get("job_id", f"JOB{random.randint(1, 99999):07d}"))
    wo_id = str(wo_row.get("wo_id", f"WO-{random.randint(1, 99999):05d}"))
    tech_id = str(tech_row.get("tech_id", f"T-{random.randint(1, 9999):04d}"))
    bay_id = str(bay_row.get("bay_id", "")) if bay_row else ""
    workshop_id = str(bay_row.get("workshop_id", "")) if bay_row else f"WS-{branch_id}"
    machine_id = str(job_row.get("machine_serial_no", f"MCH{random.randint(1, 9999):05d}"))
    customer_id = str(job_row.get("customer_id", f"C{random.randint(1, 999):05d}"))

    op_name, op_code = random.choice(JOB_OPS)
    job_code_display = random.choice(JOB_CODE_ALIASES.get(op_code, [op_code]))

    created_dt, created_dt_str = random_date_string()
    planned_start_dt, planned_start_str = random_timestamp_string(created_dt, max_offset_days=3)
    planned_duration_days = random.randint(1, 10)
    planned_end_dt = planned_start_dt + timedelta(days=planned_duration_days)
    planned_end_str = planned_end_dt.strftime(random.choice(TIMESTAMP_FORMATS))

    actual_start_dt = planned_start_dt + timedelta(days=random.randint(-1, 3))
    actual_start_str = actual_start_dt.strftime(random.choice(TIMESTAMP_FORMATS))
    actual_duration_days = max(planned_duration_days + random.randint(-2, 4), 0)
    actual_end_dt = actual_start_dt + timedelta(days=actual_duration_days)
    actual_end_str = actual_end_dt.strftime(random.choice(TIMESTAMP_FORMATS))

    base_hrs = random.uniform(4, 120)
    estimated_hrs = messy_numeric(base_hrs, negative_prob=0.02, outlier_prob=0.02)
    actual_hrs = messy_numeric(base_hrs * random.uniform(0.7, 1.6), negative_prob=0.03, outlier_prob=0.03)

    base_cost = base_hrs * random.uniform(350, 900)
    estimated_cost = messy_numeric(base_cost, negative_prob=0.02, outlier_prob=0.03, outlier_multiplier=6)
    actual_cost = messy_numeric(base_cost * random.uniform(0.8, 1.7), negative_prob=0.03, outlier_prob=0.04, outlier_multiplier=6)

    priority = mixed_case(random.choice(PRIORITY_VALUES), prob=0.2)
    status = pick_status_variant()

    description = f"{op_name} - {random.choice(['scheduled service', 'customer complaint', 'inspection follow-up', 'unscheduled repair'])}"
    description = inject_special_chars(typo(description, prob=0.06))

    row = {
        "service_job_id": f"SVC-{planned_start_dt.year}-{idx:06d}",
        "job_id": pad_spaces(job_id, prob=0.08),
        "wo_id": pad_spaces(wo_id, prob=0.08),
        "tech_id": pad_spaces(maybe_null(tech_id, prob=0.05), prob=0.08),
        "bay_id": maybe_null(pad_spaces(bay_id, prob=0.08), prob=0.10) if bay_id else random.choice(NULL_VARIANTS),
        "job_code": pad_spaces(job_code_display, prob=0.08),
        "job_description": pad_spaces(maybe_null(description, prob=0.03), prob=0.06),
        "planned_start_dt": maybe_null(planned_start_str, prob=0.04),
        "planned_end_dt": maybe_null(planned_end_str, prob=0.05),
        "actual_start_dt": maybe_null(actual_start_str, prob=0.06),
        "actual_end_dt": actual_end_str if status.lower().replace(" ", "") in ("completed", "complete", "done", "closed") else random.choice(NULL_VARIANTS),
        "estimated_hrs": maybe_null(estimated_hrs, prob=0.03),
        "actual_hrs": maybe_null(actual_hrs, prob=0.05),
        "job_status": pad_spaces(status, prob=0.06),
        "priority": pad_spaces(priority, prob=0.06),
        "created_dt": maybe_null(created_dt_str, prob=0.03),
        "branch_id": pad_spaces(branch_id, prob=0.06),
        "workshop_id": pad_spaces(workshop_id, prob=0.06),
        "machine_id": pad_spaces(mixed_case(machine_id, prob=0.12), prob=0.06),
        "customer_id": pad_spaces(maybe_null(customer_id, prob=0.05), prob=0.06),
        "customer_contact_no": maybe_null(messy_phone(), prob=0.07),
        "estimated_cost": maybe_null(estimated_cost, prob=0.04),
        "actual_cost": maybe_null(actual_cost, prob=0.06),
    }
    return row


def generate_service_jobs(n_records=N_RECORDS):
    ref = load_reference_data()
    n_dupes = int(n_records * NEAR_DUPLICATE_RATIO)
    n_violations = int(n_records * RULE_VIOLATION_RATIO)
    base_target = n_records - n_dupes

    rows = []
    for i in range(1, base_target + 1):
        use_violation = i <= n_violations
        rows.append(build_row(i, ref, use_violation))

    for j in range(n_dupes):
        src = dict(random.choice(rows))
        src["service_job_id"] = str(src["service_job_id"]).strip() + f"-D{j}"
        if isinstance(src.get("job_status"), str):
            src["job_status"] = mixed_case(src["job_status"], prob=1.0)
        rows.append(src)

    random.shuffle(rows)
    df = pd.DataFrame(rows[:n_records])
    return df


def main():
    df = generate_service_jobs(N_RECORDS)
    df.to_csv(output_path, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()