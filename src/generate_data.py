
import numpy as np
import pandas as pd
from pathlib import Path

# 1. Reproducible random numbers
rng = np.random.default_rng(42)

# 2. Project settings
START_YEAR = 2016
VALUATION_YEAR = 2025

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "raw"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 3. Insurance class assumptions
insurance_classes = {
    "Motor": {
        "base_premium": 50000000,
        "expected_loss_ratio": 0.70,
        "payment_pattern": [
            0.50, 0.22, 0.11, 0.065, 0.04,
            0.025, 0.015, 0.01, 0.008, 0.007
        ]
    },
    "Property": {
        "base_premium": 35000000,
        "expected_loss_ratio": 0.60,
        "payment_pattern": [
            0.40, 0.26, 0.14, 0.08, 0.045,
            0.03, 0.02, 0.012, 0.008, 0.005
        ]
    },
    "Liability": {
        "base_premium": 25000000,
        "expected_loss_ratio": 0.75,
        "payment_pattern": [
            0.20, 0.20, 0.16, 0.13, 0.10,
            0.07, 0.05, 0.04, 0.03, 0.02
        ]
    }
}

claims_records = []
premium_records = []

# 4. Simulate historical insurance claims
for insurance_class, assumptions in insurance_classes.items():

    for accident_year in range(START_YEAR, VALUATION_YEAR + 1):

        # Simulate annual premium growth
        growth_factor = 1.05 ** (accident_year - START_YEAR)

        earned_premium = round(
            assumptions["base_premium"]
            * growth_factor
            * rng.uniform(0.90, 1.10)
        )

        expected_loss_ratio = assumptions["expected_loss_ratio"]

        # Simulate the actual ultimate loss ratio
        ultimate_loss_ratio = np.clip(
            rng.normal(expected_loss_ratio, 0.07),
            0.35,
            1.20
        )

        ultimate_claims = round(
            earned_premium * ultimate_loss_ratio
        )

        # Randomize the claims payment pattern
        base_pattern = np.array(
            assumptions["payment_pattern"]
        )

        payment_pattern = rng.dirichlet(
            base_pattern * 300
        )

        cumulative_paid_fraction = np.cumsum(
            payment_pattern
        )

        # Reporting is generally faster than payment
        recognition = np.linspace(0.45, 1.0, 10)

        cumulative_reported_fraction = (
            cumulative_paid_fraction
            + (1 - cumulative_paid_fraction)
            * recognition
        )

        # Convert development fractions into amounts
        cumulative_paid = np.rint(
            ultimate_claims * cumulative_paid_fraction
        ).astype(int)

        cumulative_reported = np.rint(
            ultimate_claims * cumulative_reported_fraction
        ).astype(int)

        # Calculate incremental amounts
        incremental_paid = np.diff(
            cumulative_paid,
            prepend=0
        )

        incremental_reported = np.diff(
            cumulative_reported,
            prepend=0
        )

        # Store annual premium information separately
        premium_records.append({
            "Accident_Year": accident_year,
            "Insurance_Class": insurance_class,
            "Earned_Premium": earned_premium,
            "Expected_Loss_Ratio": expected_loss_ratio
        })

        # Restrict data to the valuation date
        observed_years = VALUATION_YEAR - accident_year + 1

        for i in range(observed_years):

            claims_records.append({
                "Accident_Year": accident_year,
                "Development_Year": i + 1,
                "Development_Month": (i + 1) * 12,
                "Calendar_Year": accident_year + i,
                "Insurance_Class": insurance_class,
                "Incremental_Paid": incremental_paid[i],
                "Cumulative_Paid": cumulative_paid[i],
                "Incremental_Reported": incremental_reported[i],
                "Cumulative_Reported": cumulative_reported[i],
                "Case_Reserve": (
                    cumulative_reported[i]
                    - cumulative_paid[i]
                )
            })

# 5. Convert records into DataFrames
claims_df = pd.DataFrame(claims_records)
premium_df = pd.DataFrame(premium_records)

# 6. Export CSV files
claims_df.to_csv(
    OUTPUT_DIR / "insurance_claims.csv",
    index=False
)

premium_df.to_csv(
    OUTPUT_DIR / "insurance_premiums.csv",
    index=False
)

# 7. Display results
print("ReserveIQ dataset generated successfully!")
print(f"Claims development records: {len(claims_df)}")
print(f"Annual premium records: {len(premium_df)}")

print("\nClaims Dataset Preview:")
print(claims_df.head())

print("\nPremium Dataset Preview:")
print(premium_df.head())
