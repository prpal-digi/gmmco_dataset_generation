"""
================================================================================
GMMCO-Style Heavy Equipment Workshop — Job History Generator  v2.0
================================================================================
Senior Data Engineer / AI-ML Architect | Production Script
Generates : job_history.csv  (2,000 records, June 2025 – June 2026)

Features
  ✔ Reads master tables from Excel (Branch / Machine / Technician / Bay)
  ✔ Proper cross-master FK mapping per branch
  ✔ Status split  : 70 % Completed | 20 % In Progress | 10 % Cancelled
  ✔ Realistic noise injected on ~15 % of rows:
        - Mixed-case / typo job_type / job_status strings
        - Swapped date formats (DD-MM-YYYY, MM/DD/YYYY)
        - Extra whitespace around IDs
        - Occasional duplicate job_id suffix collision
        - Missing / NULL values in nullable fields
        - SMU hours entered as "12345 hrs" string
        - Overtime entered as negative (data-entry error)
        - Inconsistent boolean representations (True/1/yes/TRUE)
        - Failure code left as "N/A" instead of NULL
  ✔ Standalone — just: python generate_job_history_v2.py

Dependencies : pip install pandas numpy faker openpyxl
================================================================================
"""

import os, sys, json, re, random, warnings
from datetime import datetime, timedelta

import numpy  as np
import pandas as pd
from faker import Faker

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────────────────────────────────────
EXCEL_PATH   = "workload_forecast_dataset_generation.xlsx"
OUTPUT_CSV   = "job_history.csv"
TOTAL_JOBS   = 2000
SEED         = 42
START_DATE   = datetime(2025, 6,  1)
END_DATE     = datetime(2026, 6, 30)
NOISE_RATE   = 0.15          # fraction of rows that get dirty-data injections

STATUS_DIST  = {"Completed": 0.70, "In Progress": 0.20, "Cancelled": 0.10}

fake = Faker("en_IN")
Faker.seed(SEED);  np.random.seed(SEED);  random.seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & CLEAN MASTER TABLES
# ─────────────────────────────────────────────────────────────────────────────
def _strip(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip().replace("\xa0", "") for c in df.columns]
    return df

print("📂  Loading master tables …")
if not os.path.exists(EXCEL_PATH):
    sys.exit(f"[ERROR] Cannot find '{EXCEL_PATH}'.  "
             "Place the Excel file in the same folder and re-run.")

xl = pd.ExcelFile(EXCEL_PATH)

# ── Branch ───────────────────────────────────────────────────────────────────
br = _strip(xl.parse("Branch Master"))
br["branch_id"] = br["branch_id"].astype(str).str.strip()
br = br[br["branch_id"].str.match(r"^B\d{4}$")].copy()
BRANCH_IDS = br["branch_id"].tolist()

# ── Technician ───────────────────────────────────────────────────────────────
te = _strip(xl.parse("technician master"))
te["tech_id"]   = te["tech_id"].astype(str).str.strip()
te["branch_id"] = (te["branch_id"].astype(str).str.strip().str.upper()
                     .str.replace(r"B1OO1|B1oo1","B1001", regex=True))
te["status"]    = te["status"].astype(str).str.strip().str.lower()
te["specialization"] = te["specialization"].astype(str).str.strip().str.title()
te = te[
    te["branch_id"].isin(BRANCH_IDS) &
    te["tech_id"].str.match(r"^T-\d{4}$") &
    te["status"].isin(["active","on leave"])
].copy()

# ── Machine ───────────────────────────────────────────────────────────────────
ma = _strip(xl.parse("Machine Master"))
ma["serial_no"]      = ma["serial_no"].astype(str).str.strip()
ma["home_branch_id"] = ma["home_branch_id"].astype(str).str.strip()
ma["machine_category"] = ma["machine_category"].astype(str).str.strip().str.title()
ma = (ma.drop_duplicates(subset=["serial_no"])
        .loc[ma["home_branch_id"].isin(BRANCH_IDS)].copy())

# ── Bay ───────────────────────────────────────────────────────────────────────
ba = _strip(xl.parse("bay master"))
ba["bay_id"]    = ba["bay_id"].astype(str).str.strip()
ba["branch_id"] = ba["branch_id"].astype(str).str.strip()
ba["status"]    = ba["status"].astype(str).str.strip().str.lower()
ba["bay_type"]  = ba["bay_type"].astype(str).str.strip().str.title()
ba = ba[
    ba["status"].str.startswith("operational") &
    ba["branch_id"].isin(BRANCH_IDS)
].copy()

print(f"   Branches  : {len(BRANCH_IDS)} | "
      f"Technicians: {len(te)} | "
      f"Machines: {len(ma)} | "
      f"Bays: {len(ba)}")

# ── Lookup dicts ──────────────────────────────────────────────────────────────
b_techs  = te.groupby("branch_id")["tech_id"].apply(list).to_dict()
b_bays   = ba.groupby("branch_id")["bay_id"].apply(list).to_dict()
b_mach   = ma.groupby("home_branch_id")["serial_no"].apply(list).to_dict()
ALL_TECH = te["tech_id"].tolist()
ALL_BAY  = ba["bay_id"].tolist()
ALL_MACH = ma["serial_no"].tolist()


# ─────────────────────────────────────────────────────────────────────────────
# 2. DOMAIN VOCABULARY
# ─────────────────────────────────────────────────────────────────────────────
JOB_TYPES = [
    "Scheduled Maintenance","Emergency Repair","Overhaul",
    "Inspection","Component Replacement","Diagnostic",
    "Warranty Repair","PDI","Express Service",
]
JOB_TYPE_W = [0.20,0.18,0.12,0.12,0.15,0.08,0.05,0.05,0.05]

COMP_CATS = [
    "Engine","Hydraulics","Transmission","Undercarriage",
    "Electrical","Drivetrain","Filters","Seals","Structural",
]

PRIORITIES   = ["Low","Medium","High","Critical"]
PRIORITY_W   = [0.15,0.40,0.30,0.15]

OVH_CATS = ["Minor Overhaul","Major Overhaul","Intermediate Overhaul",
            "Component Overhaul","N/A"]

FAIL_CODES = [f"FC{i:03d}" for i in range(1, 20)]
FAIL_SEV   = ["Low","Medium","High","Critical"]
USAGE_INT  = ["Low","Medium","High","Very High"]
SEASON_F   = ["Peak","Off-Peak","Normal"]

COMP_SKILL = {
    "Engine":"Engine Overhaul","Hydraulics":"Hydraulic Repair",
    "Transmission":"Transmission Rebuild","Undercarriage":"Undercarriage Repair",
    "Electrical":"Electrical Systems","Drivetrain":"Transmission Rebuild",
    "Filters":"General Maintenance","Seals":"General Maintenance",
    "Structural":"General Maintenance",
}

IN_HOLIDAYS = {
    datetime(2025,6,7),datetime(2025,8,15),datetime(2025,8,27),
    datetime(2025,10,2),datetime(2025,10,20),datetime(2025,10,21),
    datetime(2025,11,5),datetime(2025,12,25),
    datetime(2026,1,1),datetime(2026,1,14),datetime(2026,1,26),
    datetime(2026,2,26),datetime(2026,3,3),datetime(2026,3,30),
    datetime(2026,4,3),datetime(2026,4,14),datetime(2026,5,23),
}


# ─────────────────────────────────────────────────────────────────────────────
# 3. NOISE HELPERS  — realistic dirty-data patterns
# ─────────────────────────────────────────────────────────────────────────────

def _noisy_str(val: str) -> str:
    """Randomly mangle string: case, extra spaces, slash variants."""
    ops = [
        lambda s: s.upper(),
        lambda s: s.lower(),
        lambda s: s.title(),
        lambda s: "  " + s,
        lambda s: s + "  ",
        lambda s: s.replace(" ","_"),
        lambda s: s,   # identity — keep clean
    ]
    return random.choice(ops)(val)

def _noisy_date(dt: datetime) -> str:
    """Return date as one of several messy string formats."""
    fmts = [
        "%Y-%m-%d",          # clean ISO
        "%d-%m-%Y",          # Indian style
        "%m/%d/%Y",          # US style
        "%d/%m/%Y",          # UK / ambiguous
        "%Y%m%d",            # no separator
        f"{dt.day}-{dt.strftime('%b-%Y')}",   # 14-Jun-2025
    ]
    return dt.strftime(random.choice(fmts))

def _noisy_smu(val: float) -> str:
    """Sometimes SMU is stored as 'XXXXX hrs' string."""
    fmt = random.choice(["clean","hrs_str","k_str"])
    if fmt == "hrs_str":
        return f"{val:.1f} hrs"
    if fmt == "k_str":
        return f"{val/1000:.1f}k hrs"
    return str(round(val, 2))

def _noisy_bool(val: bool) -> str:
    """Boolean encoded many ways."""
    true_variants  = ["True","TRUE","true","1","yes","Yes","Y"]
    false_variants = ["False","FALSE","false","0","no","No","N"]
    return random.choice(true_variants if val else false_variants)

def _noisy_fc(fc: str) -> str:
    """Failure code sometimes entered as N/A or blank."""
    return random.choice([fc, "N/A", "", "  "+fc])

def _noisy_ot(val: float) -> float | str:
    """Overtime sometimes negative (data-entry error) or text."""
    r = random.random()
    if r < 0.3:  return -abs(val)          # negative entry
    if r < 0.5:  return f"{val} hrs"       # typed as string
    return val

def _noisy_job_id(jid: str) -> str:
    """Duplicate suffix or extra zero."""
    r = random.random()
    if r < 0.4: return jid + "-DUP"
    if r < 0.7: return jid.replace("JOB-","JOB-0")
    return "  " + jid


# ─────────────────────────────────────────────────────────────────────────────
# 4. CORE GENERATION HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def rand_dt(s=START_DATE, e=END_DATE) -> datetime:
    return s + timedelta(days=random.randint(0,(e-s).days))

def comp_date(rcpt: datetime, status: str, prio: str):
    if status in ("In Progress","Cancelled"): return None
    days = {"Low":(5,20),"Medium":(3,14),"High":(1,7),"Critical":(1,3)
            }.get(prio,(2,10))
    return min(rcpt + timedelta(days=random.randint(*days)), END_DATE)

def bay_ts(rcpt: datetime, comp, status: str):
    if status == "Cancelled": return None, None
    bi = rcpt + timedelta(hours=round(random.uniform(0,4),2))
    if status == "In Progress": return bi, None
    bo = comp - timedelta(hours=round(random.uniform(0,2),2)) if comp else None
    if bo and bo <= bi: bo = bi + timedelta(hours=round(random.uniform(1,6),2))
    return bi, bo

def labor_hrs(status, jtype, bay_in, bay_out):
    if status == "Cancelled": return None
    if status == "In Progress": return round(random.uniform(1,20),2)
    if bay_in and bay_out:
        raw = (bay_out-bay_in).total_seconds()/3600
        return round(max(1.0, min(raw*random.uniform(0.7,1.0), 200)),2)
    base = {"Scheduled Maintenance":8,"Emergency Repair":12,"Overhaul":40,
            "Inspection":4,"Component Replacement":6,"Diagnostic":3,
            "Warranty Repair":6,"PDI":5,"Express Service":2}
    return round(base.get(jtype,8)*random.uniform(0.8,1.5),2)

def tech_count(status, jtype) -> int:
    if status == "Cancelled": return 0
    base = {"Overhaul":(3,5),"Emergency Repair":(2,4),
            "Component Replacement":(2,3),"Scheduled Maintenance":(1,3),
            "Diagnostic":(1,2),"PDI":(1,2),"Express Service":(1,2),
            "Inspection":(1,2),"Warranty Repair":(2,3)}
    lo,hi = base.get(jtype,(1,2))
    return random.randint(lo,hi)

def pick_techs(branch_id, n) -> list:
    pool = b_techs.get(branch_id, ALL_TECH)
    return random.sample(pool, min(n, len(pool)))

def ot_hrs(labor, status, prio):
    if labor is None or status == "Cancelled": return None
    if prio in ("High","Critical") and random.random() < 0.35:
        return round(random.uniform(1, min(labor*0.4,12)),2)
    return 0.0

def season(dt: datetime) -> str:
    m = dt.month
    if m in (10,11,12,1): return "Peak"
    if m in (6,7,8,9):    return "Off-Peak"
    return "Normal"

def is_holiday(dt: datetime) -> bool:
    return dt.replace(hour=0,minute=0,second=0,microsecond=0) in IN_HOLIDAYS


# ─────────────────────────────────────────────────────────────────────────────
# 5. GENERATE RECORDS
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n⚙️   Generating {TOTAL_JOBS:,} records "
      f"(noise injected on ~{int(NOISE_RATE*100)}% of rows) …")

statuses = random.choices(
    list(STATUS_DIST.keys()), weights=list(STATUS_DIST.values()), k=TOTAL_JOBS
)

rows = []
for i in range(TOTAL_JOBS):
    noisy_row = random.random() < NOISE_RATE   # flag for this row

    branch    = random.choice(BRANCH_IDS)
    rcpt      = rand_dt()
    status    = statuses[i]
    jtype     = random.choices(JOB_TYPES, weights=JOB_TYPE_W)[0]
    prio      = random.choices(PRIORITIES, weights=PRIORITY_W)[0]
    comp_cat  = random.choice(COMP_CATS)
    req_skill = COMP_SKILL[comp_cat]

    is_ovh   = (jtype == "Overhaul")
    ovh_flag = is_ovh
    ovh_cat  = random.choice(OVH_CATS[:-1]) if is_ovh else "N/A"

    # machine
    m_pool  = b_mach.get(branch, ALL_MACH)
    mserial = random.choice(m_pool) if m_pool else "UNKNOWN"

    # technicians
    tc   = tech_count(status, jtype)
    tech = pick_techs(branch, tc)
    if not tech and tc > 0:
        tech = random.sample(ALL_TECH, min(tc, len(ALL_TECH)))

    # bay
    b_pool = b_bays.get(branch, ALL_BAY)
    bay    = random.choice(b_pool) if b_pool and status != "Cancelled" else None

    # dates
    comp  = comp_date(rcpt, status, prio)
    bi,bo = bay_ts(rcpt, comp, status)

    # metrics
    smu    = round(random.uniform(500, 35000), 2)
    usage  = random.choice(USAGE_INT)
    fc     = random.choice(FAIL_CODES) if status != "Cancelled" else None
    fsev   = random.choice(FAIL_SEV)   if fc else None
    lh     = labor_hrs(status, jtype, bi, bo)
    ot     = ot_hrs(lh, status, prio)

    # ── calendar ──────────────────────────────────────────────────────────────
    month   = rcpt.month
    quarter = f"Q{(month-1)//3+1}"
    hol     = is_holiday(rcpt)
    seas    = season(rcpt)

    # ── format timestamps ─────────────────────────────────────────────────────
    rcpt_str = rcpt.strftime("%Y-%m-%d")
    comp_str = comp.strftime("%Y-%m-%d") if comp else None
    bi_str   = bi.strftime("%Y-%m-%d %H:%M:%S") if bi else None
    bo_str   = bo.strftime("%Y-%m-%d %H:%M:%S") if bo else None
    job_id   = f"JOB-{i+1:06d}"

    # ── NOISE INJECTION ───────────────────────────────────────────────────────
    if noisy_row:
        noise_type = random.choice([
            "case_mangle","date_format","smu_str","bool_variant",
            "fc_na","ot_neg","whitespace_id","job_id_dup","null_optional"
        ])

        if noise_type == "case_mangle":
            jtype    = _noisy_str(jtype)
            status   = _noisy_str(status)
            comp_cat = _noisy_str(comp_cat)

        elif noise_type == "date_format":
            rcpt_str = _noisy_date(rcpt)
            if comp: comp_str = _noisy_date(comp)

        elif noise_type == "smu_str":
            smu = _noisy_smu(smu)       # becomes a string like "12345.6 hrs"

        elif noise_type == "bool_variant":
            ovh_flag = _noisy_bool(is_ovh)
            hol      = _noisy_bool(hol)

        elif noise_type == "fc_na" and fc:
            fc = _noisy_fc(fc)

        elif noise_type == "ot_neg" and ot is not None and ot > 0:
            ot = _noisy_ot(ot)

        elif noise_type == "whitespace_id":
            branch  = "  " + branch + "  "
            mserial = mserial + "  "
            if bay: bay = "  " + bay

        elif noise_type == "job_id_dup":
            job_id = _noisy_job_id(job_id)

        elif noise_type == "null_optional":
            # randomly blank out one nullable field
            target = random.choice(["bay_id","failure_code","failure_severity",
                                    "completion_date","overtime_hours"])
            if target == "bay_id":             bay      = None; bi_str = None; bo_str = None
            elif target == "failure_code":     fc       = None; fsev   = None
            elif target == "failure_severity": fsev     = None
            elif target == "completion_date":  comp_str = None; bo_str = None
            elif target == "overtime_hours":   ot       = None

    # ── assemble ──────────────────────────────────────────────────────────────
    rows.append({
        "job_id":                  job_id,
        "branch_id":               branch,
        "technician_id":           json.dumps(tech),
        "machine_serial_no":       mserial,
        "job_type":                jtype,
        "component_category":      comp_cat,
        "job_status":              status,
        "job_priority":            prio,
        "overhaul_category":       ovh_cat,
        "overhaul_flag":           ovh_flag,
        "required_skill_category": req_skill,
        "receipt_date":            rcpt_str,
        "completion_date":         comp_str,
        "bay_id":                  bay,
        "bay_in_timestamp":        bi_str,
        "bay_out_timestamp":       bo_str,
        "smu_hours_at_receipt":    smu,
        "usage_intensity":         usage,
        "failure_code":            fc,
        "failure_severity":        fsev,
        "actual_labor_hours":      lh,
        "technician_count":        tc,
        "overtime_hours":          ot,
        "month":                   month,
        "quarter":                 quarter,
        "is_public_holiday":       hol,
        "industry_season_flag":    seas,
    })

    if (i+1) % 400 == 0:
        print(f"   … {i+1:,} / {TOTAL_JOBS:,}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. BUILD DATAFRAME
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame(rows)

# ─────────────────────────────────────────────────────────────────────────────
# 7. VALIDATION REPORT
# ─────────────────────────────────────────────────────────────────────────────
print("\n🔍  Validation report")
print("─" * 52)

# status distribution (on clean rows only)
clean_status = df["job_status"].astype(str).str.strip().str.title()
dist = clean_status.value_counts(normalize=True).round(3)
print("\n  Job-Status distribution (all rows):")
for s,p in dist.items():
    exp   = STATUS_DIST.get(s, 0)
    flag  = "✅" if abs(p-exp)<0.04 else "⚠️ "
    bar   = "█" * int(p*40)
    print(f"    {flag} {s:<15s} {p*100:5.1f}%  {bar}")

print(f"\n  Total rows          : {len(df):,}")
print(f"  Unique branches     : {df['branch_id'].str.strip().nunique()}")
print(f"  Unique machines     : {df['machine_serial_no'].str.strip().nunique()}")
print(f"  Date range          : {df['receipt_date'].min()} → {df['receipt_date'].max()}")

null_comp = df["completion_date"].isna().sum()
print(f"  Null completion_date: {null_comp:,}  (In-Progress + Cancelled + noisy nulls)")

noisy_smu = df["smu_hours_at_receipt"].astype(str).str.contains("hrs|k", na=False).sum()
print(f"  Noisy SMU strings   : {noisy_smu:,}  (e.g. '12345.6 hrs')")

noisy_fc  = df["failure_code"].astype(str).str.strip().isin(["N/A",""]).sum()
print(f"  Dirty failure_codes : {noisy_fc:,}  (N/A or blank)")

neg_ot = df["overtime_hours"].astype(str).str.strip().str.startswith("-").sum()
print(f"  Negative OT rows    : {neg_ot:,}  (data-entry errors)")

dup_sfx = df["job_id"].astype(str).str.contains("DUP").sum()
print(f"  Duplicate-suffix IDs: {dup_sfx:,}")

ws_ids  = df["branch_id"].astype(str).str.startswith("  ").sum()
print(f"  Whitespace branch_id: {ws_ids:,}")

print(f"\n  Noise rows injected : ~{int(NOISE_RATE*TOTAL_JOBS):,}  "
      f"({NOISE_RATE*100:.0f}% of total)")

print("\n  Columns:")
for c in df.columns:
    nn = df[c].notna().sum()
    print(f"    {c:<30s} non-null={nn:>5,}  dtype={df[c].dtype}")

# ─────────────────────────────────────────────────────────────────────────────
# 8. EXPORT
# ─────────────────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT_CSV, index=False)
size_kb = os.path.getsize(OUTPUT_CSV) / 1024
print(f"\n✅  Saved → {OUTPUT_CSV}  "
      f"({len(df):,} rows × {len(df.columns)} cols | {size_kb:.1f} KB)")