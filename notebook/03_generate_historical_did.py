
import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 20261129
rng = np.random.default_rng(SEED)

OUTLETS = [f"OUT{i:02d}" for i in range(1, 23)]

N_WEEKS = 40
INTERVENTION_WEEK = 20

weeks = pd.date_range(
    start="2025-10-06",
    periods=N_WEEKS,
    freq="W-MON"
)

# ============================================================
# 2. RANDOMLY ASSIGN TREATMENT OUTLETS
# ============================================================

# Randomly select 11 of 22 outlets
treatment_outlets = set(
    rng.choice(
        OUTLETS,
        size=11,
        replace=False
    )
)

print("Treatment outlets:")
print(sorted(treatment_outlets))

# ============================================================
# 3. OUTLET-SPECIFIC CHARACTERISTICS
# ============================================================

outlet_effects = {}

for outlet in OUTLETS:

    outlet_effects[outlet] = {
        "retention": rng.normal(0, 2.0),
        "revenue": rng.normal(0, 70),
        "no_show": rng.normal(0, 0.8)
    }

# ============================================================
# 4. GENERATE WEEKLY OBSERVATIONS
# ============================================================

records = []

for outlet in OUTLETS:

    treated = int(
        outlet in treatment_outlets
    )

    effects = outlet_effects[outlet]

    for t, week in enumerate(weeks):

        # Pre/post intervention indicator
        post = int(
            t >= INTERVENTION_WEEK
        )

        treated_post = treated * post

        # ----------------------------------------------------
        # COMMON TIME TREND
        # ----------------------------------------------------

        trend = t * 0.15

        # Seasonal variation
        seasonal = 2.0 * np.sin(
            2 * np.pi * t / 13
        )

        # Common market shocks
        market_shock = rng.normal(0, 0.5)

        # ----------------------------------------------------
        # RETENTION RATE
        # ----------------------------------------------------

        retention = (
            55
            + effects["retention"]
            + trend
            + seasonal
            + market_shock
            + 5.0 * treated_post
            + rng.normal(0, 1.0)
        )

        # ----------------------------------------------------
        # REVENUE PER VISIT
        # ----------------------------------------------------

        revenue = (
            1100
            + effects["revenue"]
            + 3.0 * t
            + 25 * seasonal
            + 8 * market_shock
            + 40 * treated_post
            + rng.normal(0, 25)
        )

        # ----------------------------------------------------
        # NO-SHOW RATE
        # ----------------------------------------------------

        no_show = (
            12
            + effects["no_show"]
            - 0.025 * t
            + 0.12 * seasonal
            + 0.10 * market_shock
            - 1.5 * treated_post
            + rng.normal(0, 0.35)
        )

        # ----------------------------------------------------
        # STORE RECORD
        # ----------------------------------------------------

        records.append({

            "outlet_id": outlet,

            "week": week,

            "week_number": t + 1,

            "region": (
                "Treatment" if treated
                else "Control"
            ),

            "treatment": treated,

            "post": post,

            "treated_post": treated_post,

            "retention_rate": np.clip(
                retention, 0, 100
            ),

            "revenue_per_visit": max(
                0, revenue
            ),

            "no_show_rate": np.clip(
                no_show, 0, 100
            )

        })

# ============================================================
# 5. CREATE DATAFRAME
# ============================================================

historical = pd.DataFrame(records)

# Round numeric outcome variables
outcome_columns = [
    "retention_rate",
    "revenue_per_visit",
    "no_show_rate"
]

historical[outcome_columns] = (
    historical[outcome_columns].round(2)
)

# ============================================================
# 6. SAVE DATASET
# ============================================================

filename = "historical_did_40_weeks.csv"

historical.to_csv(
    filename,
    index=False
)

# ============================================================
# 7. VALIDATION
# ============================================================

print("=" * 55)
print("HISTORICAL DID DATASET GENERATED")
print("=" * 55)

print("Shape:", historical.shape)

print("\nUnique outlets:")
print(historical["outlet_id"].nunique())

print("\nRegion distribution:")
print(
    historical.groupby("region")["outlet_id"].nunique()
)

print("\nPre/Post distribution:")
print(
    historical.groupby("post")["week_number"].agg(
        ["min", "max", "count"]
    )
)

print("\nTreatment effect built into data:")
print("Retention: +5 percentage points")
print("Revenue: +₹40 per visit")
print("No-show rate: -1.5 percentage points")

print("\nAverage outcomes by group and period:")

print(
    historical.groupby(
        ["region", "post"]
    )[outcome_columns].mean().round(2)
)

print("\nMissing values:")
print(historical.isnull().sum())

print("\nSaved:", filename)
