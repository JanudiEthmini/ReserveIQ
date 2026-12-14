
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Define directories
ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
IMAGES_DIR = ROOT / "images"

# 2. Load historical claims and premium data
claims = pd.read_csv(
    PROCESSED_DIR / "cleaned_claims.csv"
)

premiums = pd.read_csv(
    PROCESSED_DIR / "cleaned_premiums.csv"
)

# 3. Independent development pattern assumptions
# These are the original simulation assumptions,
# not development estimates fitted to future data.

payment_patterns = {
    "Motor": [
        0.50, 0.22, 0.11, 0.065, 0.04,
        0.025, 0.015, 0.01, 0.008, 0.007
    ],
    "Property": [
        0.40, 0.26, 0.14, 0.08, 0.045,
        0.03, 0.02, 0.012, 0.008, 0.005
    ],
    "Liability": [
        0.20, 0.20, 0.16, 0.13, 0.10,
        0.07, 0.05, 0.04, 0.03, 0.02
    ]
}

records = []

# 4. Perform rolling historical backtesting
for cutoff_year in range(2021, 2025):

    for insurance_class, pattern in payment_patterns.items():

        class_data = claims[
            claims["Insurance_Class"] == insurance_class
        ]

        # Only information available at the valuation date
        historical = class_data[
            class_data["Calendar_Year"] <= cutoff_year
        ]

        triangle = historical.pivot(
            index="Accident_Year",
            columns="Development_Month",
            values="Cumulative_Reported"
        ).sort_index(axis=1)

        months = list(triangle.columns)

        # 5. Estimate historical development factors
        ldf = {}

        for i in range(len(months) - 1):

            current = months[i]
            following = months[i + 1]

            pairs = triangle[
                [current, following]
            ].dropna()

            if pairs[current].sum() > 0:

                ldf[current] = (
                    pairs[following].sum()
                    / pairs[current].sum()
                )

        # 6. Set an independent tail assumption
        paid_pattern = np.cumsum(pattern)

        recognition = np.linspace(0.45, 1, 10)

        reported_pattern = (
            paid_pattern
            + (1 - paid_pattern) * recognition
        )

        last_age = months[-1]

        # Historical triangle does not reach full maturity.
        # Use the independent prior pattern for the tail.
        cdf = {
            last_age: 1 / reported_pattern[
                last_age // 12 - 1
            ]
        }

        for month in reversed(months[:-1]):

            if month in ldf:

                cdf[month] = (
                    ldf[month] * cdf[month + 12]
                )

        # 7. Forecast next year's claims development
        for accident_year in triangle.index:

            known = triangle.loc[
                accident_year
            ].dropna()

            latest_month = known.index[-1]

            latest_reported = known.iloc[-1]

            next_month = latest_month + 12

            # Skip ages without estimable historical factors
            if latest_month not in ldf:
                continue

            actual_next = class_data[
                (class_data["Accident_Year"] == accident_year)
                & (
                    class_data["Development_Month"]
                    == next_month
                )
                & (
                    class_data["Calendar_Year"]
                    == cutoff_year + 1
                )
            ]

            if actual_next.empty:
                continue

            actual_increment = (
                actual_next["Cumulative_Reported"].iloc[0]
                - latest_reported
            )

            premium = premiums[
                (premiums["Accident_Year"] == accident_year)
                & (
                    premiums["Insurance_Class"]
                    == insurance_class
                )
            ].iloc[0]

            expected_ultimate = (
                premium["Earned_Premium"]
                * premium["Expected_Loss_Ratio"]
            )

            # 8. Chain Ladder next-year prediction
            cl_prediction = latest_reported * (
                ldf[latest_month] - 1
            )

            # 9. BF next-year prediction
            bf_prediction = expected_ultimate * (
                1 / cdf[next_month]
                - 1 / cdf[latest_month]
            )

            # 10. Store actual and predicted amounts
            for method, prediction in [
                ("Chain Ladder", cl_prediction),
                ("Bornhuetter-Ferguson", bf_prediction)
            ]:

                error = prediction - actual_increment

                records.append({
                    "Valuation_Year": cutoff_year,
                    "Forecast_Year": cutoff_year + 1,
                    "Insurance_Class": insurance_class,
                    "Accident_Year": accident_year,
                    "Development_Month": latest_month,
                    "Method": method,
                    "Actual_Increment": actual_increment,
                    "Predicted_Increment": prediction,
                    "Forecast_Error": error,
                    "Absolute_Error": abs(error),
                    "Squared_Error": error ** 2
                })

# 11. Create backtesting results
results = pd.DataFrame(records)

# 12. Calculate accuracy metrics
def summarize_accuracy(data, group_columns):

    summary = data.groupby(
        group_columns,
        as_index=False
    ).agg(
        Observations=("Forecast_Error", "count"),
        MAE=("Absolute_Error", "mean"),
        MSE=("Squared_Error", "mean"),
        Total_Actual=("Actual_Increment", "sum"),
        Total_Absolute_Error=("Absolute_Error", "sum"),
        Total_Error=("Forecast_Error", "sum")
    )

    summary["RMSE"] = np.sqrt(summary["MSE"])

    denominator = summary["Total_Actual"].replace(
        0, np.nan
    )

    summary["WAPE"] = (
        summary["Total_Absolute_Error"] / denominator
    )

    summary["Bias"] = (
        summary["Total_Error"] / denominator
    )

    return summary.drop(columns=["MSE"])


overall = summarize_accuracy(
    results,
    ["Method"]
)

by_class = summarize_accuracy(
    results,
    ["Insurance_Class", "Method"]
)

# 13. Export results for Power BI
results.to_csv(
    PROCESSED_DIR / "backtesting_results.csv",
    index=False
)

overall.to_csv(
    PROCESSED_DIR / "backtesting_metrics.csv",
    index=False
)

by_class.to_csv(
    PROCESSED_DIR / "backtesting_by_class.csv",
    index=False
)

# 14. Visualize accuracy by insurance class
chart = by_class.pivot(
    index="Insurance_Class",
    columns="Method",
    values="WAPE"
) * 100

chart = chart.reindex(
    columns=["Chain Ladder", "Bornhuetter-Ferguson"]
)

ax = chart.plot(
    kind="bar",
    color=["#21496d", "#169b94"],
    figsize=(9, 5)
)

ax.set_title("Historical Forecast Error by Model")
ax.set_ylabel("WAPE (%)")
ax.set_xlabel("Insurance Class")

plt.xticks(rotation=0)
plt.legend(frameon=False)
plt.tight_layout()

plt.savefig(
    IMAGES_DIR / "model_backtesting.png",
    dpi=300
)

plt.close()

# 15. Display results
print("\nMODEL BACKTESTING SUMMARY")
print(overall.round(4).to_string(index=False))

print("\nBACKTESTING BY INSURANCE CLASS")
print(by_class.round(4).to_string(index=False))

print("\nBacktesting completed successfully!")
print(f"Total forecast records: {len(results)}")
