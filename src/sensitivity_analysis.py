
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Define project directories
ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
IMAGES_DIR = ROOT / "images"

# 2. Load validated actuarial results
df = pd.read_csv(
    PROCESSED_DIR / "actuarial_reserve_analysis.csv"
)

# 3. Define model scenarios
scenarios = [
    ("Base Case", 1.00, 1.00),
    ("Lower Expected Loss", 0.90, 1.00),
    ("Higher Expected Loss", 1.10, 1.00),
    ("Faster Development", 1.00, 0.90),
    ("Slower Development", 1.00, 1.10)
]

records = []

# 4. Simulate alternative model assumptions
for _, row in df.iterrows():

    base_unreported = (
        1 - 1 / row["Reported_CDF"]
    )

    for scenario, elr_factor, development_factor in scenarios:

        adjusted_elr = (
            row["Expected_Loss_Ratio"]
            * elr_factor
        )

        adjusted_unreported = np.clip(
            base_unreported * development_factor,
            0,
            0.999999
        )

        adjusted_expected = (
            row["Earned_Premium"]
            * adjusted_elr
        )

        adjusted_cdf = (
            1 / (1 - adjusted_unreported)
        )

        # Chain Ladder scenario
        cl_ibnr = (
            row["Reported_Claims"]
            * (adjusted_cdf - 1)
        )

        # Bornhuetter-Ferguson scenario
        bf_ibnr = (
            adjusted_expected
            * adjusted_unreported
        )

        records.append({
            "Insurance_Class": row["Insurance_Class"],
            "Accident_Year": row["Accident_Year"],
            "Scenario": scenario,
            "Adjusted_ELR": adjusted_elr,
            "Adjusted_CDF": adjusted_cdf,
            "Expected_Ultimate": adjusted_expected,
            "IBNR_CL": cl_ibnr,
            "IBNR_BF": bf_ibnr,
            "Reserve_CL": row["Case_Reserve"] + cl_ibnr,
            "Reserve_BF": row["Case_Reserve"] + bf_ibnr,
            "Change_in_IBNR_CL": (
                cl_ibnr - row["Reported_IBNR_CL"]
            ),
            "Change_in_IBNR_BF": (
                bf_ibnr - row["Reported_IBNR_BF"]
            )
        })

# 5. Consolidate scenario results
results = pd.DataFrame(records)

# 6. Validate base case results
base = results[
    results["Scenario"] == "Base Case"
]

np.testing.assert_allclose(
    base["Change_in_IBNR_CL"],
    0,
    atol=0.000001
)

np.testing.assert_allclose(
    base["Change_in_IBNR_BF"],
    0,
    atol=0.000001
)

# 7. Summarize sensitivity at portfolio level
summary = results.groupby(
    "Scenario",
    as_index=False,
    sort=False
)[[
    "IBNR_CL",
    "IBNR_BF",
    "Reserve_CL",
    "Reserve_BF",
    "Change_in_IBNR_CL",
    "Change_in_IBNR_BF"
]].sum()

# 8. Save results
results.to_csv(
    PROCESSED_DIR / "sensitivity_results.csv",
    index=False
)

summary.to_csv(
    PROCESSED_DIR / "sensitivity_summary.csv",
    index=False
)

# 9. Plot sensitivity chart
chart = summary.set_index("Scenario")[[
    "IBNR_CL",
    "IBNR_BF"
]] / 1_000_000

ax = chart.plot(
    kind="barh",
    color=["#21496d", "#169b94"],
    figsize=(10, 6)
)

ax.set_title("IBNR Sensitivity to Model Assumptions")
ax.set_xlabel("Estimated IBNR (LKR Millions)")
ax.set_ylabel("Scenario")

ax.invert_yaxis()

plt.legend(
    ["Chain Ladder", "Bornhuetter-Ferguson"],
    frameon=False
)

plt.tight_layout()

plt.savefig(
    IMAGES_DIR / "reserve_sensitivity.png",
    dpi=300
)

plt.close()

# 10. Display results
print("\nSENSITIVITY ANALYSIS SUMMARY")
print(summary.round(2).to_string(index=False))

print("\nSensitivity analysis completed successfully!")
print(f"Scenario records: {len(results)}")
print("Base case validation passed.")
