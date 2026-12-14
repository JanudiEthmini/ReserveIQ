
import pandas as pd
import numpy as np
from pathlib import Path

# 1. Define project directories
ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
VALIDATION_DIR = ROOT / "validation"

VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load Chain Ladder results
cl = pd.read_csv(
    PROCESSED_DIR / "chain_ladder_reserves.csv"
)

# 3. Load annual premiums
premiums = pd.read_csv(
    PROCESSED_DIR / "cleaned_premiums.csv"
)

# 4. Combine actuarial and premium data
df = cl.merge(
    premiums,
    on=["Insurance_Class", "Accident_Year"],
    how="left",
    validate="one_to_one"
)

# 5. Validate model inputs
required_columns = [
    "Earned_Premium",
    "Expected_Loss_Ratio",
    "Paid_CDF",
    "Reported_CDF"
]

if df[required_columns].isna().any().any():
    raise ValueError("Missing BF model inputs.")

if (df["Earned_Premium"] <= 0).any():
    raise ValueError("Invalid earned premiums.")

if (
    (df["Paid_CDF"] < 1).any()
    or (df["Reported_CDF"] < 1).any()
):
    raise ValueError("Invalid development factors.")

# 6. Calculate expected ultimate claims
df["Expected_Ultimate"] = (
    df["Earned_Premium"]
    * df["Expected_Loss_Ratio"]
)

# 7. Calculate development percentages
df["Percentage_Paid"] = (
    1 / df["Paid_CDF"]
)

df["Percentage_Unpaid"] = (
    1 - df["Percentage_Paid"]
)

df["Percentage_Reported"] = (
    1 / df["Reported_CDF"]
)

df["Percentage_Unreported"] = (
    1 - df["Percentage_Reported"]
)

# 8. Paid Bornhuetter-Ferguson model
df["Paid_Unpaid_Reserve_BF"] = (
    df["Expected_Ultimate"]
    * df["Percentage_Unpaid"]
)

df["Paid_Ultimate_BF"] = (
    df["Paid_Claims"]
    + df["Paid_Unpaid_Reserve_BF"]
)

# 9. Reported Bornhuetter-Ferguson model
df["Reported_IBNR_BF"] = (
    df["Expected_Ultimate"]
    * df["Percentage_Unreported"]
)

df["Reported_Ultimate_BF"] = (
    df["Reported_Claims"]
    + df["Reported_IBNR_BF"]
)

df["Reported_Unpaid_Reserve_BF"] = (
    df["Reported_Ultimate_BF"]
    - df["Paid_Claims"]
)

# 10. Calculate ultimate loss ratios
df["Paid_Ultimate_Loss_Ratio_CL"] = (
    df["Paid_Ultimate_CL"]
    / df["Earned_Premium"]
)

df["Paid_Ultimate_Loss_Ratio_BF"] = (
    df["Paid_Ultimate_BF"]
    / df["Earned_Premium"]
)

df["Reported_Ultimate_Loss_Ratio_CL"] = (
    df["Reported_Ultimate_CL"]
    / df["Earned_Premium"]
)

df["Reported_Ultimate_Loss_Ratio_BF"] = (
    df["Reported_Ultimate_BF"]
    / df["Earned_Premium"]
)

# 11. Compare Chain Ladder with BF
df["Paid_Reserve_Difference"] = (
    df["Paid_Unpaid_Reserve_BF"]
    - df["Paid_Unpaid_Reserve_CL"]
)

df["IBNR_Difference"] = (
    df["Reported_IBNR_BF"]
    - df["Reported_IBNR_CL"]
)

df["Reported_Reserve_Difference"] = (
    df["Reported_Unpaid_Reserve_BF"]
    - df["Reported_Unpaid_Reserve_CL"]
)

# 12. Validate reserve calculations
np.testing.assert_allclose(
    df["Reported_Unpaid_Reserve_BF"],
    df["Case_Reserve"] + df["Reported_IBNR_BF"]
)

np.testing.assert_allclose(
    df["Paid_Ultimate_BF"],
    df["Paid_Claims"] + df["Paid_Unpaid_Reserve_BF"]
)

# Fully developed claims should have zero reserves
# under the project's no-tail assumption
mature = df["Latest_Development_Month"] == 120

np.testing.assert_allclose(
    df.loc[mature, "Paid_Unpaid_Reserve_BF"],
    0
)

np.testing.assert_allclose(
    df.loc[mature, "Reported_IBNR_BF"],
    0
)

# 13. Prepare model comparison data for Power BI
comparison_records = []

for _, row in df.iterrows():

    for method in ["CL", "BF"]:

        for basis in ["Paid", "Reported"]:

            comparison_records.append({
                "Insurance_Class": row["Insurance_Class"],
                "Accident_Year": row["Accident_Year"],
                "Method": (
                    "Chain Ladder"
                    if method == "CL"
                    else "Bornhuetter-Ferguson"
                ),
                "Claims_Basis": basis,
                "Ultimate_Claims": row[
                    f"{basis}_Ultimate_{method}"
                ],
                "Total_Unpaid_Reserve": row[
                    f"{basis}_Unpaid_Reserve_{method}"
                ],
                "IBNR": (
                    row[f"Reported_IBNR_{method}"]
                    if basis == "Reported"
                    else np.nan
                )
            })

comparison = pd.DataFrame(comparison_records)

# 14. Create insurance class summary
summary = df.groupby(
    "Insurance_Class",
    as_index=False
)[[
    "Earned_Premium",
    "Expected_Ultimate",
    "Paid_Unpaid_Reserve_CL",
    "Paid_Unpaid_Reserve_BF",
    "Reported_IBNR_CL",
    "Reported_IBNR_BF",
    "Reported_Unpaid_Reserve_CL",
    "Reported_Unpaid_Reserve_BF"
]].sum()

# 15. Export datasets
df.to_csv(
    PROCESSED_DIR / "bf_reserves.csv",
    index=False
)

comparison.to_csv(
    PROCESSED_DIR / "reserve_model_comparison.csv",
    index=False
)

summary.to_csv(
    PROCESSED_DIR / "bf_class_summary.csv",
    index=False
)

# 16. Export Excel validation workbook
with pd.ExcelWriter(
    VALIDATION_DIR / "bf_model_results.xlsx",
    engine="openpyxl"
) as writer:

    df.to_excel(
        writer,
        sheet_name="BF_Calculations",
        index=False
    )

    comparison.to_excel(
        writer,
        sheet_name="Model_Comparison",
        index=False
    )

    summary.to_excel(
        writer,
        sheet_name="Class_Summary",
        index=False
    )

# 17. Display results
print("\nBORNHUETTER-FERGUSON MODEL SUMMARY")
print(summary.round(2).to_string(index=False))

print("\nBF modelling completed successfully!")
print(f"Reserve records: {len(df)}")
print(f"Model comparison records: {len(comparison)}")
print("All mathematical validation checks passed.")
