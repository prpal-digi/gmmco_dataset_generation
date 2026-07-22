import pandas as pd

data = [
    {
        "bay_type": "General",
        "avg_dwell_hours": 6,
        "job_share_pct": 40,
        "near_capacity_threshold": 90,
        "critical_capacity_threshold": 95,
        "overflow_risk_multiplier": 1.0,
        "default_shift_hours": 16
    },
    {
        "bay_type": "Hydraulic",
        "avg_dwell_hours": 14,
        "job_share_pct": 20,
        "near_capacity_threshold": 90,
        "critical_capacity_threshold": 95,
        "overflow_risk_multiplier": 1.5,
        "default_shift_hours": 16
    },
    {
        "bay_type": "Overhaul",
        "avg_dwell_hours": 28,
        "job_share_pct": 15,
        "near_capacity_threshold": 90,
        "critical_capacity_threshold": 95,
        "overflow_risk_multiplier": 1.4,
        "default_shift_hours": 16
    },
    {
        "bay_type": "Express",
        "avg_dwell_hours": 4,
        "job_share_pct": 15,
        "near_capacity_threshold": 90,
        "critical_capacity_threshold": 95,
        "overflow_risk_multiplier": 0.8,
        "default_shift_hours": 16
    },
    {
        "bay_type": "PDI",
        "avg_dwell_hours": 6,
        "job_share_pct": 10,
        "near_capacity_threshold": 90,
        "critical_capacity_threshold": 95,
        "overflow_risk_multiplier": 0.5,
        "default_shift_hours": 16
    }
]

df = pd.DataFrame(data)

df.to_csv(
    "bay_type_rules.csv",
    index=False
)

print("bay_type_rules.csv generated successfully")