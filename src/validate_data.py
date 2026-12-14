
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# 1. Define directories
ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
IMAGES_DIR = ROOT / "images"

for folder in [PROCESSED_DIR, REPORTS_DIR, IMAGES_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# 2. Load datasets
claims = pd.read_csv(
    RAW_DIR / "insurance_claims.csv"
)

premiums = pd.read_csv(
    RAW_DIR / "insurance_premiums.csv"
)

# 3. Standardize column names and insurance classes
claims.columns = claims.columns.str.strip()
premiums.columns = premiums.columns.str.strip()

claims["Insurance_Class"] = (
    claims["Insurance_Class"].str.strip().str.title()
)

premiums["Insurance_Class"] = (
    premiums["Insurance_Class"].str.strip().str.title()
)

# 4. Sort claims records
group_keys = ["Insurance_Class", "Accident_Year"]

claims = claims.sort_values(
    group_keys + ["Development_Year"]
).reset_index(drop=True)

# 5. Initialize validation results
checks = {}

checks["Claims missing values"] = (
    claims.isna().sum().sum()
)

checks["Premium missing values"] = (
    premiums.isna().sum().sum()
)

checks["Duplicate claims records"] = (
    claims.duplicated(
        subset=group_keys + ["Development_Year"]
    ).sum()
)

checks["Duplicate premium records"] = (
    premiums.duplicated(
        subset=group_keys
    ).sum()
)

# 6. Check numerical claim values
amount_columns = [
    "Incremental_Paid",
    "Cumulative_Paid",
    "Incremental_Reported",
    "Cumulative_Reported",
    "Case_Reserve"
]

checks["Negative claim amounts"] = (
    (claims[amount_columns] < 0).sum().sum()
)

checks["Non-finite claim amounts"] = (
    (~np.isfinite(claims[amount_columns])).sum().sum()
)

checks["Invalid earned premiums"] = (
    (premiums["Earned_Premium"] <= 0).sum()
)

checks["Invalid expected loss ratios"] = (
    ~premiums["Expected_Loss_Ratio"].between(0, 1)
).sum()

# 7. Validate development dates
checks["Invalid accident years"] = (
    ~claims["Accident_Year"].between(2016, 2025)
).sum()

checks["Invalid development years"] = (
    ~claims["Development_Year"].between(1, 10)
).sum()

checks["Invalid development months"] = (
    claims["Development_Month"]
    != claims["Development_Year"] * 12
).sum()

checks["Incorrect calendar years"] = (
    claims["Calendar_Year"]
    != claims["Accident_Year"]
    + claims["Development_Year"] - 1
).sum()

checks["Future development records"] = (
    claims["Calendar_Year"] > 2025
).sum()

# 8. Validate reported claims and case reserves
checks["Reported claims below paid claims"] = (
    claims["Cumulative_Reported"]
    < claims["Cumulative_Paid"]
).sum()

checks["Incorrect case reserves"] = (
    claims["Case_Reserve"]
    != claims["Cumulative_Reported"]
    - claims["Cumulative_Paid"]
).sum()

# 9. Validate cumulative claim calculations
calculated_paid = (
    claims.groupby(group_keys)["Incremental_Paid"]
    .cumsum()
)

calculated_reported = (
    claims.groupby(group_keys)["Incremental_Reported"]
    .cumsum()
)

checks["Incorrect cumulative paid claims"] = (
    calculated_paid != claims["Cumulative_Paid"]
).sum()

checks["Incorrect cumulative reported claims"] = (
    calculated_reported != claims["Cumulative_Reported"]
).sum()

# 10. Validate expected development records
expected_claim_keys = {
    (insurance_class, year, development)
    for insurance_class in ["Motor", "Property", "Liability"]
    for year in range(2016, 2026)
    for development in range(1, 2025 - year + 2)
}

actual_claim_keys = set(
    claims[
        group_keys + ["Development_Year"]
    ].itertuples(index=False, name=None)
)

checks["Missing development records"] = len(
    expected_claim_keys - actual_claim_keys
)

checks["Unexpected development records"] = len(
    actual_claim_keys - expected_claim_keys
)

expected_premium_keys = {
    (insurance_class, year)
    for insurance_class in ["Motor", "Property", "Liability"]
    for year in range(2016, 2026)
}

actual_premium_keys = set(
    premiums[group_keys].itertuples(
        index=False, name=None
    )
)

checks["Missing premium records"] = len(
    expected_premium_keys - actual_premium_keys
)

checks["Unexpected premium records"] = len(
    actual_premium_keys - expected_premium_keys
)

# 11. Generate validation report
validation_report = pd.DataFrame({
    "Validation_Check": list(checks.keys()),
    "Issues_Found": list(checks.values())
})

validation_report["Status"] = np.where(
    validation_report["Issues_Found"] == 0,
    "PASS",
    "FAIL"
)

print("\nDATA VALIDATION REPORT")
print(validation_report.to_string(index=False))

validation_report.to_csv(
    REPORTS_DIR / "data_validation_report.csv",
    index=False
)

# Stop if any validation check fails
if validation_report["Issues_Found"].sum() > 0:
    raise ValueError(
        "Data validation failed. Review the validation report."
    )

# 12. Export validated datasets
claims.to_csv(
    PROCESSED_DIR / "cleaned_claims.csv",
    index=False
)

premiums.to_csv(
    PROCESSED_DIR / "cleaned_premiums.csv",
    index=False
)

# 13. Obtain the latest claim position
latest_claims = claims.groupby(
    group_keys, as_index=False
).tail(1)

# Merge claims with their annual premium
portfolio = latest_claims.merge(
    premiums,
    on=group_keys,
    how="left",
    validate="one_to_one"
)

# 14. Create insurance class summary
summary = portfolio.groupby(
    "Insurance_Class", as_index=False
).agg({
    "Earned_Premium": "sum",
    "Cumulative_Paid": "sum",
    "Cumulative_Reported": "sum",
    "Case_Reserve": "sum"
})

summary["Paid_Loss_Ratio"] = (
    summary["Cumulative_Paid"]
    / summary["Earned_Premium"]
)

summary["Reported_Loss_Ratio"] = (
    summary["Cumulative_Reported"]
    / summary["Earned_Premium"]
)

summary.to_csv(
    PROCESSED_DIR / "portfolio_summary.csv",
    index=False
)

print("\nPORTFOLIO SUMMARY")
print(summary.to_string(index=False))

# 15. Create exploratory visualization
chart_data = summary.set_index("Insurance_Class")[
    ["Cumulative_Paid", "Case_Reserve"]
] / 1_000_000

ax = chart_data.plot(
    kind="bar",
    stacked=True,
    color=["#21496d", "#169b94"],
    figsize=(9, 5)
)

ax.set_title("Reported Claims Composition by Insurance Class")
ax.set_ylabel("Claims Amount (LKR Millions)")
ax.set_xlabel("Insurance Class")

ax.legend(
    ["Paid Claims", "Case Reserves"],
    frameon=False
)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    IMAGES_DIR / "reported_claims_analysis.png",
    dpi=300
)

plt.close()

print("\nAll validation checks passed!")
print("Cleaned datasets exported successfully.")
print("Exploratory analysis completed.")
