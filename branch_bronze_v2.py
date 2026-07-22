import pandas as pd
import numpy as np
from faker import Faker
import random
import os
from datetime import datetime, timedelta

fake = Faker('en_IN')
random.seed(42)
np.random.seed(42)
Faker.seed(42)

output_path = "branch_master.csv"

# ── Domain pools ──────────────────────────────────────────────────────────────
NAGPUR_NAMES = [
    "Butibori Workshop", "Butibori Workshp", "Butibori  Workshop",
    "BUTIBORI WORKSHOP", "butibori workshop", "Butibori WorkShop",
    "Regional Service Center", "Main Workshop", "Nagpur Central Workshop",
    "Nagpur Service Hub", "NAGPUR SERVICE HUB", "nagpur service hub",
]
CHENNAI_NAMES = [
    "Chennai Workshop", "Channai Workshop", "CHENNAI WORKSHOP",
    "chennai workshop", "Chennai  Workshop", "Chennai Workshp",
    "Regional Service Center", "Main Workshop", "Chennai Central Hub",
    "Chennai Service Center", "CHENNAI SERVICE CENTER",
]
SPECIALIZATIONS_VALID = [
    "Engine Overhaul", "Hydraulic Repair", "Transmission Rebuild",
    "Component Assembly", "Preventive Maintenance",
    "Electrical Diagnostics", "Quality Inspection",
]
SPECIALIZATIONS_INVALID = [
    "Engne Overhaul", "HYDRAULIC REPAIR", "hydraulic repair",
    "Transmision Rebuild", "component assembly", "QUALITY INSPECTION",
    "Brake Service", "Tyre Fitment", "Painting & Body",
    "AC Repair", "N/A", "Unknown",
]
BRANCH_TYPES = ["Main Workshop", "Regional Hub", "Service Center"]
BRANCH_TYPES_NOISY = [
    "Main Workshop", "MAIN WORKSHOP", "main workshop",
    "Regional Hub", "REGIONAL HUB", "regional hub", "Reginol Hub",
    "Service Center", "SERVICE CENTER", "service center", "Sevice Center",
    "N/A", "Unknown", "",
]
NULL_VARIANTS = ["NULL", "null", "N/A", "NA", "Unknown", "", " "]
DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y"]

def random_null():
    return random.choice(NULL_VARIANTS)

def noisy_string(s):
    roll = random.random()
    if roll < 0.10:
        return s.upper()
    elif roll < 0.20:
        return s.lower()
    elif roll < 0.28:
        return "  " + s + "  "
    elif roll < 0.35:
        return s + " "
    elif roll < 0.42:
        return " " + s
    elif roll < 0.46:
        return s + "@#"
    return s

def random_date(start_year=2010, end_year=2024):
    start = datetime(start_year, 1, 1)
    end   = datetime(end_year, 12, 31)
    dt    = start + timedelta(days=random.randint(0, (end - start).days))
    fmt   = random.choice(DATE_FORMATS)
    if random.random() < 0.07:
        # DD-Mon-YYYY
        return dt.strftime("%d-") + dt.strftime("%b") + dt.strftime("-%Y")
    return dt.strftime(fmt)

def make_branch_id(prefix_num, seq):
    base = f"B{prefix_num}{seq:03d}"
    if random.random() < 0.04:
        return base.lower()
    if random.random() < 0.03:
        return base + " "
    return base

def total_bays_value():
    r = random.random()
    if r < 0.04:
        return random.randint(-10, -1)       # negative outlier
    if r < 0.06:
        return random.randint(500, 999)      # extreme outlier
    return random.randint(5, 60)

def max_jobs_value():
    r = random.random()
    if r < 0.04:
        return random.randint(-50, -1)       # negative outlier
    if r < 0.07:
        return random.randint(5000, 9999)    # extreme outlier
    return random.randint(50, 600)

def operating_hours_value():
    r = random.random()
    if r < 0.03:
        return random.choice([-8, 0, 99])
    return random.randint(8, 24)

def shift_count_value():
    if random.random() < 0.03:
        return random.choice([-1, 0, 10])
    return random.randint(1, 3)

# ── Base records: 25 Nagpur + 20 Chennai + 5 rule-violators ──────────────────
records = []

# Nagpur block  ── B1001..B1025
for i in range(1, 26):
    seq = i
    bid  = make_branch_id(1, seq)
    base = random.choice(NAGPUR_NAMES)
    suffix = f" - {seq:02d}"
    bname = noisy_string(base + suffix) if random.random() > 0.15 else base + suffix

    miss = random.random()
    spec = (random_null()                          if miss < 0.07 else
            random.choice(SPECIALIZATIONS_INVALID) if miss < 0.12 else
            noisy_string(random.choice(SPECIALIZATIONS_VALID)))

    btype = (random_null()                    if random.random() < 0.06 else
             random.choice(BRANCH_TYPES_NOISY))

    is_active_val = (random_null()              if random.random() < 0.06 else
                     random.choice(["True","TRUE","true","1","False","FALSE","0"]))

    records.append({
        "branch_id"              : bid,
        "branch_name"            : bname,
        "city"                   : random_null() if random.random() < 0.05 else noisy_string("Nagpur"),
        "state"                  : random_null() if random.random() < 0.05 else noisy_string("Maharashtra"),
        "total_bays"             : random_null() if random.random() < 0.06 else total_bays_value(),
        "shift_count"            : random_null() if random.random() < 0.05 else shift_count_value(),
        "operating_hours_per_day": random_null() if random.random() < 0.05 else operating_hours_value(),
        "max_jobs_per_month"     : random_null() if random.random() < 0.06 else max_jobs_value(),
        "workshop_specialization": spec,
        "branch_type"            : btype,
        "is_active"              : is_active_val,
        "created_date"           : random_null() if random.random() < 0.05 else random_date(),
    })

# Chennai block ── B2001..B2020
for i in range(1, 21):
    seq = i
    bid  = make_branch_id(2, seq)
    base = random.choice(CHENNAI_NAMES)
    suffix = f" - {seq:02d}"
    bname = noisy_string(base + suffix) if random.random() > 0.15 else base + suffix

    miss = random.random()
    spec = (random_null()                          if miss < 0.07 else
            random.choice(SPECIALIZATIONS_INVALID) if miss < 0.12 else
            noisy_string(random.choice(SPECIALIZATIONS_VALID)))

    btype = (random_null()                    if random.random() < 0.06 else
             random.choice(BRANCH_TYPES_NOISY))

    is_active_val = (random_null()              if random.random() < 0.06 else
                     random.choice(["True","TRUE","true","1","False","FALSE","0"]))

    records.append({
        "branch_id"              : bid,
        "branch_name"            : bname,
        "city"                   : random_null() if random.random() < 0.05 else noisy_string("Chennai"),
        "state"                  : random_null() if random.random() < 0.05 else noisy_string("Tamil Nadu"),
        "total_bays"             : random_null() if random.random() < 0.06 else total_bays_value(),
        "shift_count"            : random_null() if random.random() < 0.05 else shift_count_value(),
        "operating_hours_per_day": random_null() if random.random() < 0.05 else operating_hours_value(),
        "max_jobs_per_month"     : random_null() if random.random() < 0.06 else max_jobs_value(),
        "workshop_specialization": spec,
        "branch_type"            : btype,
        "is_active"              : is_active_val,
        "created_date"           : random_null() if random.random() < 0.05 else random_date(),
    })

# ── 5 rule-violating records (wrong city/state, garbage IDs, future dates) ───
rule_violations = [
    {
        "branch_id": "BXXXX",
        "branch_name": "Mumbai Workshop - 01",
        "city": "Mumbai",
        "state": "Maharashtra",
        "total_bays": 20,
        "shift_count": 2,
        "operating_hours_per_day": 16,
        "max_jobs_per_month": 200,
        "workshop_specialization": "Engine Overhaul",
        "branch_type": "Regional Hub",
        "is_active": "True",
        "created_date": "2099-01-01",
    },
    {
        "branch_id": "B9999",
        "branch_name": "Coimbatore@Service",
        "city": "Coimbatore",
        "state": "Tamil Nadu",
        "total_bays": -5,
        "shift_count": 0,
        "operating_hours_per_day": 0,
        "max_jobs_per_month": -100,
        "workshop_specialization": "Tyre Fitment",
        "branch_type": "N/A",
        "is_active": "Unknown",
        "created_date": "32/13/2023",
    },
    {
        "branch_id": "b1001",
        "branch_name": " Butibori Workshop - 01 ",
        "city": " Nagpur ",
        "state": "MAHARASHTRA",
        "total_bays": 9999,
        "shift_count": 3,
        "operating_hours_per_day": 24,
        "max_jobs_per_month": 9999,
        "workshop_specialization": "ENGINE OVERHAUL",
        "branch_type": "Main Workshop",
        "is_active": "1",
        "created_date": "13/07/2021",
    },
    {
        "branch_id": "B1001",
        "branch_name": "Butibori Workshop - 01",
        "city": "Nagpur",
        "state": "Maharashtra",
        "total_bays": 34,
        "shift_count": 1,
        "operating_hours_per_day": 10,
        "max_jobs_per_month": 151,
        "workshop_specialization": "Engine Overhaul",
        "branch_type": "Main Workshop",
        "is_active": "True",
        "created_date": "2021-07-13",
    },
    {
        "branch_id": "B2001",
        "branch_name": "Chennai Workshop-01",
        "city": "chennai",
        "state": "tamil nadu",
        "total_bays": None,
        "shift_count": None,
        "operating_hours_per_day": None,
        "max_jobs_per_month": None,
        "workshop_specialization": None,
        "branch_type": None,
        "is_active": None,
        "created_date": None,
    },
]
records.extend(rule_violations)

# ── Build DataFrame ───────────────────────────────────────────────────────────
df = pd.DataFrame(records, columns=[
    "branch_id", "branch_name", "city", "state",
    "total_bays", "shift_count", "operating_hours_per_day", "max_jobs_per_month",
    "workshop_specialization", "branch_type", "is_active", "created_date",
])

# ── Save ──────────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True) if os.path.dirname(output_path) else None
df.to_csv(output_path, index=False, encoding="utf-8")