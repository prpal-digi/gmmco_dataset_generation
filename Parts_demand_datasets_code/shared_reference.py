"""
shared_reference.py
====================
Common reference data shared across all raw table generators so that
foreign keys (part_number, vendor_id, machine_id, branch_cd) are
CONSISTENT across tables -- exactly like a real linked SAP/CAT SIS system.

Import this module in every generator script instead of redefining
part numbers / vendor IDs locally.
"""

import random

RANDOM_SEED = 42

# ----------------------------------------------------------------------
# BRANCHES -- only 2 branches per business requirement
# ----------------------------------------------------------------------
CANONICAL_BRANCHES = ["NGP", "CHN"]  # Nagpur, Chennai
BRANCH_NAME_MAP = {"NGP": "Nagpur", "CHN": "Chennai"}

# Messy/raw variants used in RAW tables (case issues, common typos)
BRANCH_RAW_VARIANTS = [
    "NGP", "ngp", "Ngp", "NAGPUR", "nagpur",
    "CHN", "chn", "Chn", "CHENNAI", "chennai", "CHEN",
]

PLANT_CODE_MAP = {"NGP": "1001", "CHN": "1002"}

# ----------------------------------------------------------------------
# VENDORS -- fixed set, used IDENTICALLY in vendor_master, part_master,
# purchase_orders, parts_consumption (✦ vendor reference)
# ----------------------------------------------------------------------
VENDOR_IDS = [
    "V-0231", "V-0118", "V-0309", "V-0445", "V-0512", "V-0089",
    "V-0654", "V-0321", "V-0178", "V-0743", "V-0890", "V-0267",
    "V-0356", "V-0498", "V-0612", "V-0734", "V-0825", "V-0917",
]

VENDOR_NAMES = {
    "V-0231": "TrackTech Industries",
    "V-0118": "FilterPro Supplies",
    "V-0309": "HydroSeal Co",
    "V-0445": "CatParts Direct",
    "V-0512": "PowerDrive Engineering Pvt Ltd",
    "V-0089": "SealMaster Auto Parts",
    "V-0654": "HeavyDuty MetalWorks",
    "V-0321": "PrimeAuto Components",
    "V-0178": "TechSupply Distributors",
    "V-0743": "FleetParts Manufacturers",
    "V-0890": "IndoParts Engineering Works",
    "V-0267": "BharatAuto Solutions",
    "V-0356": "RajAuto Trading Co",
    "V-0498": "ShivShakti Enterprises",
    "V-0612": "Maruthi Auto Pvt Ltd",
    "V-0734": "Ganesh Parts Co",
    "V-0825": "VenkataParts Ltd",
    "V-0917": "SriVenkatesh Industries",
}

# Per-vendor lead time profile (used consistently in vendor_master AND
# to derive realistic purchase_orders / consumption lead times)
VENDOR_LEAD_TIME_PROFILE = {
    "V-0231": 23.4, "V-0118": 6.1, "V-0309": 16.8, "V-0445": 9.2,
    "V-0512": 14.5, "V-0089": 30.2, "V-0654": 19.8, "V-0321": 11.7,
    "V-0178": 8.3, "V-0743": 25.6, "V-0890": 17.9, "V-0267": 12.4,
    "V-0356": 21.0, "V-0498": 7.5, "V-0612": 15.3, "V-0734": 28.1,
    "V-0825": 10.6, "V-0917": 13.9,
}

# ----------------------------------------------------------------------
# PARTS -- fixed catalogue, used IDENTICALLY across part_master,
# parts_consumption, inventory_snapshot, purchase_orders
# ----------------------------------------------------------------------
PART_CATEGORIES = ["Engine", "Undercarriage", "Hydraulics", "Electrical", "Filters", "Seals", "Drivetrain", "Structural"]

SUB_CATEGORIES = {
    "Engine": ["Lubrication", "Fuel System", "Cooling", "Valve Train", "Crankshaft", "Turbocharger"],
    "Undercarriage": ["Track Chain", "Track Roller", "Idler", "Sprocket", "Track Link", "Carrier Roller"],
    "Hydraulics": ["Cylinder Seals", "Pump Assembly", "Control Valve", "Hydraulic Hose", "Swing Motor", "Travel Motor"],
    "Electrical": ["Alternator", "Starter Motor", "Sensors", "Harness", "Battery", "ECM"],
    "Filters": ["Engine Oil", "Fuel Primary", "Fuel Secondary", "Air Primary", "Air Secondary", "Hydraulic"],
    "Seals": ["O-Ring Kit", "Seal Kit", "Gasket Set", "Lip Seal", "Wiper Seal", "Dust Seal"],
    "Drivetrain": ["Final Drive", "Swing Bearing", "Travel Gearbox", "Coupling", "Sprocket Hub"],
    "Structural": ["Boom Pin", "Bucket Adapter", "Tooth Adapter", "Wear Plate", "Cutting Edge"],
}

# part_number -> (category, vendor_id, base_unit_cost, description)
PART_CATALOGUE = {
    "4T-1234": ("Undercarriage", "V-0231", 18450.00, "Track Link Assembly"),
    "1R-0750": ("Engine",        "V-0118",   640.00, "Engine Oil Filter"),
    "7X-2200": ("Hydraulics",    "V-0309",  1240.00, "Hydraulic Seal Kit"),
    "9X-4410": ("Undercarriage", "V-0231", 12400.00, "Specialty Idler Seal"),
    "3S-0220": ("Filters",       "V-0118",   890.00, "Fuel Filter Assembly"),
    "6I-6561": ("Engine",        "V-0445",   800.00, "Coolant Hose Assembly"),
    "2W-8810": ("Hydraulics",    "V-0309",  4500.00, "Swing Motor Seal Kit"),
    "5P-0712": ("Drivetrain",    "V-0512",  9200.00, "Final Drive Sprocket"),
    "8T-4121": ("Hydraulics",    "V-0309",  5600.00, "Hydraulic Pump Seal"),
    "1K-6649": ("Filters",       "V-0118",   450.00, "Air Filter Primary"),
    "4C-4038": ("Engine",        "V-0445",   320.00, "Alternator Belt"),
    "0R-8782": ("Engine",        "V-0654", 32000.00, "Turbocharger Assembly"),
    "6V-2150": ("Undercarriage", "V-0231",  6800.00, "Track Roller"),
    "3G-4153": ("Undercarriage", "V-0231", 11000.00, "Front Idler Assembly"),
    "9U-7991": ("Structural",    "V-0743",  2200.00, "Bucket Pin"),
    "1W-0555": ("Hydraulics",    "V-0309",  3800.00, "Boom Cylinder Seal"),
    "5M-2894": ("Engine",        "V-0654", 28000.00, "Fuel Injection Pump"),
    "8J-6710": ("Engine",        "V-0445",  7400.00, "Water Pump Assembly"),
    "2P-5765": ("Engine",        "V-0445", 15000.00, "Radiator Core"),
    "7C-9829": ("Structural",    "V-0743",  1800.00, "Boom Tooth Adapter"),
    "4B-3440": ("Hydraulics",    "V-0309",  8500.00, "Control Valve Kit"),
    "1S-3520": ("Drivetrain",    "V-0512", 22000.00, "Swing Bearing"),
    "6K-0762": ("Engine",        "V-0654",  1900.00, "Connecting Rod Bearing"),
    "3T-8811": ("Engine",        "V-0654",  2800.00, "Piston Ring Set"),
    "9J-2041": ("Undercarriage", "V-0231",   550.00, "Undercarriage Bolt Kit"),
    "5R-4590": ("Filters",       "V-0118",   780.00, "Main Hydraulic Filter"),
    "2V-8830": ("Engine",        "V-0654", 14000.00, "Cylinder Liner"),
    "8P-1243": ("Structural",    "V-0743",  3100.00, "Bucket Adapter"),
    "4W-3311": ("Seals",         "V-0089",   420.00, "Engine Valve Cover Gasket"),
    "1U-6620": ("Undercarriage", "V-0231", 19500.00, "Track Chain Assembly"),
    "5X-3310": ("Electrical",    "V-0178",  5200.00, "Alternator Assembly"),
    "2K-8841": ("Electrical",    "V-0178",  6100.00, "Starter Motor Assembly"),
    "7T-2299": ("Drivetrain",    "V-0512",  9800.00, "Travel Gearbox Seal Kit"),
    "1B-4490": ("Seals",         "V-0089",  3500.00, "Comprehensive Seal Kit"),
    "3V-6612": ("Structural",    "V-0743",  7200.00, "Cutting Edge Centre"),
}

PART_NUMBERS = list(PART_CATALOGUE.keys())

PART_DESC_RAW_VARIANTS = {
    "4T-1234": ["trk link asy", "TRACK LINK ASSY", "Track Link Assembly", "trk link assembly", "TRK LINK ASY "],
    "1R-0750": ["Eng Oil Filter", "ENG OIL FILTER", "engine oil filter", "Oil Filter-Engine", "eng oil fltr"],
    "7X-2200": ["Hyd Seal Kit", "HYD SEAL KIT", "hydraulic seal kit", "HYDRAULIC SEAL KIT", "hyd seal kt"],
    "9X-4410": ["Specialty Idler Seal", "spec idler seal", "SPECIALTY IDLER SEAL", "Idler Seal Assy", "spcl idlr seal"],
    "3S-0220": ["Fuel Filter Assy", "FUEL FILTER", "fuel filter assembly", "Fuel Fltr Asy", "fl filter"],
    "6I-6561": ["coolant hose", "COOLANT HOSE", "Coolant Hose Assy", "clnt hse asy", "cooolant hose"],
    "2W-8810": ["Swing Motor Seal", "swing mtr seal", "SWING MOTOR SEAL", "Swng Mtr Seal Kit", "swing motor seal kt"],
    "5P-0712": ["Final Drive Sprocket", "FINAL DRV SPROCKET", "fin drv sprocket", "Final Drive Spkt", "fnl drive sprkt"],
    "8T-4121": ["Hydraulic Pump Seal", "hyd pump seal", "HYD PUMP SEAL KIT", "Hydr Pump Seal", "hyd. pump seal"],
    "1K-6649": ["Air Filter Primary", "AIR FILTER PRI", "air fltr primary", "Air Fltr Prim", "airfilter pri"],
    "4C-4038": ["Alternator Belt", "ALT BELT", "alternator belt", "Altr Belt", "alt. belt"],
    "0R-8782": ["Turbocharger Assy", "turbo assy", "TURBOCHARGER ASSY", "Turbo Charger", "trbo chrgr asy"],
    "6V-2150": ["Track Roller", "track roller", "TRACK ROLLER", "Trk Roller Assy", "trck rollr"],
    "3G-4153": ["Front Idler Assy", "FRONT IDLER ASSY", "front idler assembly", "Frnt Idlr Asy", "fr idler asy"],
    "9U-7991": ["Bucket Pin", "BUCKET PIN", "bucket pin assy", "Bkt Pin", "bckt pin"],
    "1W-0555": ["Boom Cylinder Seal", "BOOM CYL SEAL", "boom cyl seal kit", "Bm Cyl Seal", "boom cyl. seal"],
    "5M-2894": ["Fuel Injection Pump", "FUEL INJ PUMP", "fuel inj pump assy", "Fuel Inj Pump", "fl inj pmp"],
    "8J-6710": ["Water Pump Assy", "water pump assy", "WATER PUMP ASSY", "Wtr Pump Asy", "wtr pmp asy "],
    "2P-5765": ["Radiator Core", "RADIATOR CORE", "radiator core assy", "Rad Core", "radtr core"],
    "7C-9829": ["Boom Tooth Adapter", "BOOM TOOTH ADPTR", "boom tooth adapter", "Tooth Adapter", "tooth adptr"],
    "4B-3440": ["Control Valve Kit", "CTRL VALVE KIT", "ctrl valve kit", "Control Vlv Kit", "ctrl vlv kt"],
    "1S-3520": ["Swing Bearing", "SWING BEARING", "swing bearing assy", "Swng Brng", "swing brg"],
    "6K-0762": ["Connecting Rod Bearing", "CONN ROD BEARING", "conn rod brng", "Con Rod Brg", "c/rod bearing"],
    "3T-8811": ["Piston Ring Set", "PISTON RING SET", "piston ring set", "Pist Ring Set", "pstn ring st"],
    "9J-2041": ["Undercarriage Bolt Kit", "UC BOLT KIT", "uc bolt kit", "U/C Bolt Kit", "u c bolt kit"],
    "5R-4590": ["Main Hydraulic Filter", "MAIN HYD FILTER", "main hyd fltr", "Main Hyd Filtr", "mn hyd filter"],
    "2V-8830": ["Cylinder Liner", "CYLINDER LINER", "cyl liner", "Cylinder Linr", "cyl. liner"],
    "8P-1243": ["Bucket Adapter", "BUCKET ADAPTER", "bucket adptr", "Bkt Adapter", "bkt adpt"],
    "4W-3311": ["Engine Valve Cover Gasket", "ENG VLV CVR GSKT", "eng vlv cvr gask", "Vlave Cvr Gsk", "valve cover gskt"],
    "1U-6620": ["Track Chain Assembly", "TRACK CHAIN ASSY", "track chain assy", "Trk Chn Asy", "trk chain asmbly"],
    "5X-3310": ["Alternator Assembly", "ALTERNATOR ASSY", "alternator assy", "Altr Assy", "altrntr assy"],
    "2K-8841": ["Starter Motor Assembly", "STARTER MTR ASSY", "starter motor assy", "Strtr Mtr Asy", "starter assy"],
    "7T-2299": ["Travel Gearbox Seal Kit", "TRVL GBOX SEAL KIT", "travel gbox seal kit", "Trvl Gbx Seal", "travel g/box seal"],
    "1B-4490": ["Comprehensive Seal Kit", "COMP SEAL KIT", "comp seal kit", "Compr Seal Kt", "comprehensive seal kt"],
    "3V-6612": ["Cutting Edge Centre", "CUT EDGE CTR", "cutting edge ctr", "Ctng Edge Cntr", "cuting edge centre"],
}

# ----------------------------------------------------------------------
# MACHINES -- single customer (CAT/Gmmco owned demo fleet), each machine
# has BOTH an internal machine_id AND a CAT engine_serial_number /
# chassis_serial_number, consistent across machine_smu and afa_failure.
# ----------------------------------------------------------------------
SINGLE_CUSTOMER_ID = "CUST-001"
SINGLE_CUSTOMER_NAME = "Gmmco Limited (Internal Demo Fleet)"

MACHINE_MODELS = [
    "336D", "349E", "352F", "374F", "320D", "330D", "390F", "345C", "365C",
    "D9T", "D8T", "D6T", "14M", "16M", "24M", "980H", "966H", "950H",
    "740B", "745C", "773F", "777F", "785D", "793F", "795F",
]


def _gen_chassis_serial(model: str, idx: int) -> str:
    """CAT-style chassis/PIN serial, e.g. CAT0336DPABC01234"""
    suffix_letters = "ABCDEFGHJKLMN"
    letter_block = "".join(random.choices(suffix_letters, k=3))
    return f"CAT0{model}P{letter_block}{idx:05d}"


def _gen_engine_serial(idx: int) -> str:
    """CAT-style engine serial number, e.g. KAL12345"""
    prefixes = ["KAL", "MBR", "PXQ", "RJT", "WLD", "ZNB", "HFC"]
    return f"{random.choice(prefixes)}{10000 + idx}"


def build_machine_pool(pool_size=140, seed=RANDOM_SEED):
    """Builds a fixed pool of machines with engine/chassis numbers,
    shared by machine_smu_raw and afa_failure_raw generators."""
    rnd = random.Random(seed)
    pool = []
    for i in range(1, pool_size + 1):
        model = rnd.choice(MACHINE_MODELS)
        pool.append({
            "machine_id": f"M-{70000 + i}",
            "chassis_serial_number": _gen_chassis_serial(model, i),
            "engine_serial_number": _gen_engine_serial(i),
            "machine_model": model,
            "branch_cd": rnd.choice(CANONICAL_BRANCHES),
        })
    return pool