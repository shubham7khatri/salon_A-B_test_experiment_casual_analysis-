
import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 20261127
rng = np.random.default_rng(SEED)

N = 300000

OUTLETS = [f"OUT{i:02d}" for i in range(1, 23)]

# Assign outlets to two regions
outlet_region = {
    outlet: ("Treatment" if i < 11 else "Control")
    for i, outlet in enumerate(OUTLETS)
}

# Different outlet sizes
outlet_weights = rng.dirichlet(np.ones(22) * 3)

# Service prices
service_prices = {
    "Haircut": 500,
    "Hair Spa": 1400,
    "Facial": 1800,
    "Manicure": 700,
    "Pedicure": 850,
    "Massage": 2200
}

services = list(service_prices.keys())

service_probabilities = [
    0.30,  # Haircut
    0.17,  # Hair Spa
    0.19,  # Facial
    0.12,  # Manicure
    0.12,  # Pedicure
    0.10   # Massage
]

service_aliases = {
    "Haircut": ["Haircut", "Hair Cut", "haircut", "Hair Cut "],
    "Hair Spa": ["Hair Spa", "Hair Treatment", "hair spa"],
    "Facial": ["Facial", "Skin Facial", "facial", "Face Treatment"],
    "Manicure": ["Manicure", "Mani Cure", "manicure"],
    "Pedicure": ["Pedicure", "Pedi Cure", "pedicure"],
    "Massage": ["Massage", "Body Massage", "massage"]
}

# ============================================================
# 2. CUSTOMER AND OUTLET INFORMATION
# ============================================================

customer_pool = [
    f"C{i:06d}" for i in range(1, 8001)
]

# Repeat customers with different visit frequencies
customer_weights = rng.pareto(2.0, len(customer_pool)) + 1
customer_weights /= customer_weights.sum()

client_ids = rng.choice(
    customer_pool,
    size=N,
    p=customer_weights
).astype(object)

outlet = rng.choice(
    OUTLETS,
    size=N,
    p=outlet_weights
)

region = np.array([
    outlet_region[x] for x in outlet
])

# ============================================================
# 3. APPOINTMENT DATES
# ============================================================

start_date = pd.Timestamp("2025-01-01")
end_date = pd.Timestamp("2026-10-31")

date_range = pd.date_range(
    start_date,
    end_date,
    freq="D"
)

# Slightly higher booking volume on weekends
day_weights = np.array([
    0.85 if d.weekday() < 5 else 1.35
    for d in date_range
], dtype=float)

# Add mild monthly variation
month_weights = np.array([
    1.15 if d.month in [10, 11, 12] else
    1.08 if d.month in [3, 4, 5] else 1.0
    for d in date_range
])

date_weights = day_weights * month_weights
date_weights /= date_weights.sum()

appointment_dates = rng.choice(
    date_range,
    size=N,
    p=date_weights
)

# ============================================================
# 4. WALK-IN CUSTOMERS
# ============================================================

walk_in = rng.binomial(1, 0.17, N)

# Walk-ins generally do not have registered customer IDs
client_ids[walk_in == 1] = None

# A small number of appointment customers also have missing IDs
missing_client = (
    (walk_in == 0) &
    (rng.random(N) < 0.015)
)

client_ids[missing_client] = None

# ============================================================
# 5. SERVICES AND STYLISTS
# ============================================================

service = rng.choice(
    services,
    size=N,
    p=service_probabilities
)

service_raw = np.array([
    rng.choice(service_aliases[s])
    for s in service
], dtype=object)

# Each outlet has its own stylist pool
outlet_stylists = {
    o: [
        f"ST{i:03d}"
        for i in range(
            (j * 5) + 1,
            (j * 5) + rng.integers(6, 9)
        )
    ]
    for j, o in enumerate(OUTLETS)
}

stylist_id = np.array([
    rng.choice(outlet_stylists[o])
    for o in outlet
], dtype=object)

# Some appointments have missing stylist records
missing_stylist = rng.random(N) < 0.01
stylist_id[missing_stylist] = None

# ============================================================
# 6. APPOINTMENT STATUS
# ============================================================

# Status depends slightly on walk-in vs appointment
actual_status = []

for is_walkin in walk_in:

    if is_walkin:
        probabilities = [0.94, 0.04, 0.02]
    else:
        probabilities = [0.79, 0.11, 0.10]

    actual_status.append(
        rng.choice(
            ["Completed", "Cancelled", "No-show"],
            p=probabilities
        )
    )

actual_status = np.array(actual_status)

# Deliberately misclassify some no-shows as cancellations
recorded_status = actual_status.copy()

misclassified = (
    (actual_status == "No-show") &
    (rng.random(N) < 0.55)
)

recorded_status[misclassified] = "Cancelled"

# ============================================================
# 7. REVENUE GENERATION
# ============================================================

base_price = np.array([
    service_prices[s] for s in service
])

# Discounts and pricing variation
discount_factor = rng.uniform(0.85, 1.10, N)

# Service revenue only for completed appointments
service_revenue = np.where(
    actual_status == "Completed",
    base_price * discount_factor,
    0
)

service_revenue = np.round(service_revenue, 2)

# Product sales
product_values = [0, 150, 250, 400, 600, 900, 1200]

product_probabilities = [
    0.35, 0.15, 0.18, 0.15, 0.10, 0.05, 0.02
]

product_sales = np.where(
    actual_status == "Completed",
    rng.choice(
        product_values,
        size=N,
        p=product_probabilities
    ),
    0
)

product_sales = product_sales.astype(float)

total_revenue = service_revenue + product_sales

# ============================================================
# 8. CREATE DATAFRAME
# ============================================================

df = pd.DataFrame({
    "appointment_id": [
        f"APT{i:07d}" for i in range(1, N + 1)
    ],
    "client_id": client_ids,
    "outlet_id": outlet,
    "region": region,
    "appointment_date": appointment_dates,
    "service_raw": service_raw,
    "stylist_id": stylist_id,
    "walk_in": walk_in,
    "appointment_status": recorded_status,
    "service_revenue": service_revenue,
    "product_sales": product_sales,
    "total_revenue": total_revenue
})

# ============================================================
# 9. INTRODUCE REALISTIC MISSING VALUES
# ============================================================

# A few missing service names
mask = rng.random(N) < 0.003
df.loc[mask, "service_raw"] = None

# Some missing product sales records
mask = rng.random(N) < 0.005
df.loc[mask, "product_sales"] = np.nan

# Some missing service revenue records
mask = rng.random(N) < 0.002
df.loc[mask, "service_revenue"] = np.nan

# Some missing appointment dates
mask = rng.random(N) < 0.001
df.loc[mask, "appointment_date"] = pd.NaT

# Recalculate total revenue with missing values preserved
df["total_revenue"] = (
    df["service_revenue"] + df["product_sales"]
)

# ============================================================
# 10. INTRODUCE DUPLICATE RECORDS
# ============================================================

duplicate_count = int(N * 0.005)

duplicates = df.sample(
    n=duplicate_count,
    random_state=SEED
)

df = pd.concat(
    [df, duplicates],
    ignore_index=True
)

# Shuffle final records
df = df.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# ============================================================
# 11. SAVE DATASET
# ============================================================

filename = "salon_operational_30k.csv"

df.to_csv(filename, index=False)

# ============================================================
# 12. VALIDATION
# ============================================================

print("=" * 55)
print("OPERATIONAL DATASET GENERATED")
print("=" * 55)

print("Shape:", df.shape)
print("Unique outlets:", df["outlet_id"].nunique())
print("Unique customers:", df["client_id"].nunique())
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate appointment IDs:",
      df["appointment_id"].duplicated().sum())

print("\nMissing values:")
print(df.isnull().sum())

print("\nAppointment status:")
print(df["appointment_status"].value_counts())

print("\nWalk-in distribution:")
print(df["walk_in"].value_counts(normalize=True))

print("\nRevenue summary:")
print(df[[
    "service_revenue",
    "product_sales",
    "total_revenue"
]].describe())

print("\nSaved:", filename)
