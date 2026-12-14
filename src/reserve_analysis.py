
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Define project directories
ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
IMAGES_DIR = ROOT / "images"
VALIDATION_DIR = ROOT / "validation"

for folder in [
    REPORTS_DIR,
    IMAGES_DIR,
    VALIDATION_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

# 2. Load actuarial modelling results
df = pd.read_csv(
    PROCESSED_DIR / "bf_reserves.csv"
)

# 3. Safe division function
def safe_divide(numerator, denominator):

    return numerator.div(
        denominator.replace(0, np.nan)
    )


# 4. Calculate portfolio-level metrics
df["Paid_Loss_Ratio"] = safe_divide(
    df["Paid_Claims"],
    df["Earned_Premium"]
)

df["Reported_Loss_Ratio"] = safe_divide(
    df["Reported_Claims"],
    df["Earned_Premium"]
)

# 5. Calculate model-specific actuarial KPIs
for method in ["CL", "BF"]:

    df[f"Ultimate_Loss_Ratio_{method}"] = safe_divide(
        df[f"Reported_Ultimate_{method}"],
        df["Earned_Premium"]
    )

    df[f"Reserve_to_Premium_{method}"] = safe_divide(
        df[f"Reported_Unpaid_Reserve_{method}"],
        df["Earned_Premium"]
    )

    df[f"IBNR_Proportion_{method}"] = safe_divide(
        df[f"Reported_IBNR_{method}"],
        df[f"Reported_Unpaid_Reserve_{method}"]
    )

# 6. Calculate model differences
df["Reserve_Difference"] = (
    df["Reported_Unpaid_Reserve_BF"]
    - df["Reported_Unpaid_Reserve_CL"]
)

df["Reserve_Difference_Pct"] = safe_divide(
    df["Reserve_Difference"],
    df["Reported_Unpaid_Reserve_CL"]
)

# 7. Classify model differences
# Educational screening threshold: 10%
df["Model_Review_Status"] = np.select(
    [
        df["Reserve_Difference_Pct"].abs() > 0.10,

        df["Reported_Unpaid_Reserve_CL"].eq(0)
        & df["Reported_Unpaid_Reserve_BF"].ne(0),

        df["Reported_Unpaid_Reserve_CL"].eq(0)
        & df["Reported_Unpaid_Reserve_BF"].eq(0)
    ],
    [
        "Review Required",
        "Review Required",
        "No Outstanding Reserve"
    ],
    default="Within Threshold"
)

# 8. Validate reserve reconciliation
for method in ["CL", "BF"]:

    np.testing.assert_allclose(
        df[f"Reported_Ultimate_{method}"],
        df["Paid_Claims"]
        + df["Case_Reserve"]
        + df[f"Reported_IBNR_{method}"]
    )

# 9. Define additive financial measures
financial_columns = [
    "Earned_Premium",
    "Paid_Claims",
    "Reported_Claims",
    "Case_Reserve",
    "Expected_Ultimate",
    "Reported_Ultimate_CL",
    "Reported_Ultimate_BF",
    "Reported_IBNR_CL",
    "Reported_IBNR_BF",
    "Reported_Unpaid_Reserve_CL",
    "Reported_Unpaid_Reserve_BF",
    "Reserve_Difference"
]

# 10. Summary by insurance class
class_summary = df.groupby(
    "Insurance_Class",
    as_index=False
)[financial_columns].sum()

# 11. Summary by accident year
year_summary = df.groupby(
    "Accident_Year",
    as_index=False
)[financial_columns].sum()

# 12. Total portfolio summary
portfolio_summary = pd.DataFrame([
    df[financial_columns].sum()
])

portfolio_summary["Portfolio"] = "Total"

# 13. Calculate weighted aggregate ratios
for summary in [
    class_summary,
    year_summary,
    portfolio_summary
]:

    for method in ["CL", "BF"]:

        summary[f"Ultimate_Loss_Ratio_{method}"] = (
            safe_divide(
                summary[f"Reported_Ultimate_{method}"],
                summary["Earned_Premium"]
            )
        )

        summary[f"Reserve_to_Premium_{method}"] = (
            safe_divide(
                summary[f"Reported_Unpaid_Reserve_{method}"],
                summary["Earned_Premium"]
            )
        )

        summary[f"IBNR_Proportion_{method}"] = (
            safe_divide(
                summary[f"Reported_IBNR_{method}"],
                summary[f"Reported_Unpaid_Reserve_{method}"]
            )
        )

    summary["Reserve_Difference_Pct"] = safe_divide(
        summary["Reserve_Difference"],
        summary["Reported_Unpaid_Reserve_CL"]
    )

# 14. Identify records that require review
review_records = df[
    df["Model_Review_Status"] == "Review Required"
]

# 15. Export datasets for Power BI
df.to_csv(
    PROCESSED_DIR / "actuarial_reserve_analysis.csv",
    index=False
)

class_summary.to_csv(
    PROCESSED_DIR / "reserve_class_summary.csv",
    index=False
)

year_summary.to_csv(
    PROCESSED_DIR / "reserve_year_summary.csv",
    index=False
)

portfolio_summary.to_csv(
    PROCESSED_DIR / "portfolio_kpis.csv",
    index=False
)

review_records.to_csv(
    REPORTS_DIR / "model_review_records.csv",
    index=False
)

# 16. Create actuarial analysis workbook
with pd.ExcelWriter(
    VALIDATION_DIR / "reserve_analysis.xlsx",
    engine="openpyxl"
) as writer:

    df.to_excel(
        writer,
        sheet_name="Detailed_Analysis",
        index=False
    )

    class_summary.to_excel(
        writer,
        sheet_name="Class_Summary",
        index=False
    )

    year_summary.to_excel(
        writer,
        sheet_name="Accident_Year",
        index=False
    )

    portfolio_summary.to_excel(
        writer,
        sheet_name="Portfolio_KPIs",
        index=False
    )

    review_records.to_excel(
        writer,
        sheet_name="Review_Required",
        index=False
    )

# 17. Model comparison visualization
NAVY = "#21496d"
TEAL = "#169b94"
GOLD = "#d99129"

comparison = class_summary.set_index(
    "Insurance_Class"
)[[
    "Reported_Unpaid_Reserve_CL",
    "Reported_Unpaid_Reserve_BF"
]] / 1_000_000

ax = comparison.plot(
    kind="bar",
    color=[NAVY, TEAL],
    figsize=(9, 5)
)

ax.set_title("Total Unpaid Reserve - Model Comparison")
ax.set_ylabel("Reserve (LKR Millions)")
ax.set_xlabel("Insurance Class")

ax.legend(
    ["Chain Ladder", "Bornhuetter-Ferguson"],
    frameon=False
)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    IMAGES_DIR / "reserve_model_comparison.png",
    dpi=300
)

plt.close()

# 18. IBNR by accident year
plt.figure(figsize=(10, 5))

plt.plot(
    year_summary["Accident_Year"],
    year_summary["Reported_IBNR_CL"] / 1_000_000,
    color=NAVY,
    marker="o",
    label="Chain Ladder"
)

plt.plot(
    year_summary["Accident_Year"],
    year_summary["Reported_IBNR_BF"] / 1_000_000,
    color=TEAL,
    marker="o",
    label="Bornhuetter-Ferguson"
)

plt.title("IBNR Reserves by Accident Year")
plt.xlabel("Accident Year")
plt.ylabel("IBNR (LKR Millions)")
plt.xticks(year_summary["Accident_Year"])
plt.legend(frameon=False)
plt.grid(axis="y", alpha=0.2)
plt.tight_layout()

plt.savefig(
    IMAGES_DIR / "ibnr_by_accident_year.png",
    dpi=300
)

plt.close()

# 19. Reserve composition - BF estimate
composition = class_summary.set_index(
    "Insurance_Class"
)[[
    "Case_Reserve",
    "Reported_IBNR_BF"
]] / 1_000_000

ax = composition.plot(
    kind="bar",
    stacked=True,
    color=[TEAL, GOLD],
    figsize=(9, 5)
)

ax.set_title("BF Total Unpaid Reserve Composition")
ax.set_ylabel("Reserve (LKR Millions)")
ax.set_xlabel("Insurance Class")

ax.legend(
    ["Case Reserve", "IBNR"],
    frameon=False
)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    IMAGES_DIR / "reserve_composition.png",
    dpi=300
)

plt.close()

# 20. Display final results
print("\nRESERVЕ ANALYSIS SUMMARY")
print(class_summary.round(2).to_string(index=False))

print("\nAnalysis completed successfully!")
print(f"Detailed reserve records: {len(df)}")
print(f"Insurance class summaries: {len(class_summary)}")
print(f"Accident year summaries: {len(year_summary)}")
print(f"Records requiring review: {len(review_records)}")
print("All reserve reconciliation checks passed.")
