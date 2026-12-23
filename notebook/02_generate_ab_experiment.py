
import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 20261128
rng = np.random.default_rng(SEED)

N = 12000

OUTLETS = [f"OUT{i:02d}" for i in range(1, 23)]

# ============================================================
# 2. CUSTOMER INFORMATION
# ============================================================

customer_ids = [
    f"EXP{i:06d}" for i in range(1, N + 1)
]

# Customer segments
segments = rng.choice(
    ["New", "Regular", "Loyal", "High_Value"],
    size=N,
    p=[0.25, 0.35, 0.30, 0.10]
)

# Assign customers to outlets
outlet_ids = rng.choice(OUTLETS, N)

# ============================================================
# 3. RANDOMIZED GROUP ASSIGNMENT
# ============================================================

# Exactly 50% treatment and 50% control
treatment = np.repeat([0, 1], N // 2)

rng.shuffle(treatment)

group = np.where(
    treatment == 1,
    "Treatment",
    "Control"
)

# ============================================================
# 4. BASELINE CUSTOMER BEHAVIOUR
# ============================================================

# Historical average revenue per visit
baseline_revenue = rng.normal(
    1100, 300, N
).clip(150)

# Historical visit frequency
baseline_visits = rng.poisson(
    3, N
)

# Historical retention
baseline_retention_prob = np.select(
    [
        segments == "New",
        segments == "Regular",
        segments == "Loyal",
        segments == "High_Value"
    ],
    [0.35, 0.55, 0.72, 0.78]
)

baseline_retained = rng.binomial(
    1,
    baseline_retention_prob
)

# Historical no-show probability
baseline_no_show_prob = np.select(
    [
        segments == "New",
        segments == "Regular",
        segments == "Loyal",
        segments == "High_Value"
    ],
    [0.17, 0.12, 0.08, 0.07]
)

baseline_no_show = rng.binomial(
    1,
    baseline_no_show_prob
)

# ============================================================
# 5. EXPERIMENT OUTCOME: 90-DAY RETENTION
# ============================================================

# Base retention probabilities
retention_prob = np.select(
    [
        segments == "New",
        segments == "Regular",
        segments == "Loyal",
        segments == "High_Value"
    ],
    [0.35, 0.55, 0.72, 0.78]
).astype(float)

# Treatment effect: +5 percentage points
retention_prob += 0.05 * treatment

retention_prob = np.clip(
    retention_prob, 0, 1
)

retained_90d = rng.binomial(
    1,
    retention_prob
)

# ============================================================
# 6. EXPERIMENT OUTCOME: REVENUE PER VISIT
# ============================================================

# Treatment effect: +₹40
revenue_mean = (
    1100
    + 40 * treatment
    + 0.40 * (baseline_revenue - 1100)
)

# Customer segment spending differences
revenue_mean += np.select(
    [
        segments == "New",
        segments == "Regular",
        segments == "Loyal",
        segments == "High_Value"
    ],
    [-80, 0, 100, 220]
)

revenue_per_visit = rng.normal(
    revenue_mean,
    300,
    N
).clip(150)

revenue_per_visit = np.round(
    revenue_per_visit, 2
)

# ============================================================
# 7. EXPERIMENT OUTCOME: NO-SHOW RATE
# ============================================================

no_show_prob = baseline_no_show_prob.copy()

# Treatment reduces no-show probability by 3 percentage points
no_show_prob -= 0.03 * treatment

no_show_prob = np.clip(
    no_show_prob, 0.01, 0.99
)

no_show = rng.binomial(
    1,
    no_show_prob
)

# ============================================================
# 8. CREATE EXPERIMENT DATAFRAME
# ============================================================

experiment = pd.DataFrame({

    "customer_id": customer_ids,

    "group": group,

    "treatment": treatment,

    "customer_segment": segments,

    "outlet_id": outlet_ids,

    # Baseline variables
    "baseline_revenue": np.round(
        baseline_revenue, 2
    ),

    "baseline_visits": baseline_visits,

    "baseline_retained_90d": baseline_retained,

    "baseline_no_show": baseline_no_show,

    # Experiment outcomes
    "retained_90d": retained_90d,

    "revenue_per_visit": revenue_per_visit,

    "no_show": no_show

})

# ============================================================
# 9. SAVE DATASET
# ============================================================

filename = "ab_experiment_12000.csv"

experiment.to_csv(
    filename,
    index=False
)

# ============================================================
# 10. VALIDATION
# ============================================================

print("=" * 55)
print("A/B EXPERIMENT DATASET GENERATED")
print("=" * 55)

print("Shape:", experiment.shape)

print("\nGroup distribution:")
print(experiment["group"].value_counts())

print("\nRetention by group:")
print(
    experiment.groupby("group")["retained_90d"].mean()
)

print("\nRevenue per visit by group:")
print(
    experiment.groupby("group")["revenue_per_visit"].mean()
)

print("\nNo-show rate by group:")
print(
    experiment.groupby("group")["no_show"].mean()
)

print("\nBaseline balance:")
print(
    experiment.groupby("group")[
        [
            "baseline_revenue",
            "baseline_visits",
            "baseline_retained_90d",
            "baseline_no_show"
        ]
    ].mean()
)

print("\nMissing values:")
print(experiment.isnull().sum())

print("\nSaved:", filename)
