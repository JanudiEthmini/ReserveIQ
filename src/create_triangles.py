
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Define directories
ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
VALIDATION_DIR = ROOT / "validation"
IMAGES_DIR = ROOT / "images"

VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load validated claims data
claims = pd.read_csv(
    PROCESSED_DIR / "cleaned_claims.csv"
)

# 3. Define project settings
insurance_classes = [
    "Motor",
    "Property",
    "Liability"
]

accident_years = list(range(2016, 2026))
development_months = list(range(12, 121, 12))

triangle_types = {
    "Inc_Paid": "Incremental_Paid",
    "Cum_Paid": "Cumulative_Paid",
    "Cum_Reported": "Cumulative_Reported"
}

# 4. Function to create a claims triangle
def create_triangle(data, insurance_class, value_column):

    filtered_data = data[
        data["Insurance_Class"] == insurance_class
    ]

    triangle = filtered_data.pivot(
        index="Accident_Year",
        columns="Development_Month",
        values=value_column
    )

    triangle = triangle.reindex(
        index=accident_years,
        columns=development_months
    )

    return triangle


# 5. Create and export all nine triangles
excel_path = VALIDATION_DIR / "claims_triangles.xlsx"

powerbi_records = []

with pd.ExcelWriter(
    excel_path,
    engine="openpyxl"
) as writer:

    for insurance_class in insurance_classes:

        class_triangles = {}

        for triangle_name, value_column in triangle_types.items():

            triangle = create_triangle(
                claims,
                insurance_class,
                value_column
            )

            class_triangles[triangle_name] = triangle

            # Export Excel worksheet
            sheet_name = f"{insurance_class}_{triangle_name}"

            triangle.to_excel(
                writer,
                sheet_name=sheet_name
            )

            # Export individual CSV
            triangle.to_csv(
                PROCESSED_DIR / f"{sheet_name}.csv"
            )

            print(f"\n{sheet_name}")
            print(triangle)

            # Prepare long-format data for Power BI
            for accident_year in accident_years:

                for development_month in development_months:

                    amount = triangle.loc[
                        accident_year,
                        development_month
                    ]

                    powerbi_records.append({
                        "Insurance_Class": insurance_class,
                        "Triangle_Type": triangle_name,
                        "Accident_Year": accident_year,
                        "Development_Month": development_month,
                        "Claim_Amount": amount,
                        "Development_Status": (
                            "Future"
                            if pd.isna(amount)
                            else "Observed"
                        )
                    })

        # 6. Validate cumulative paid triangle
        calculated_cumulative = (
            class_triangles["Inc_Paid"].cumsum(axis=1)
        )

        actual_cumulative = class_triangles["Cum_Paid"]

        np.testing.assert_allclose(
            calculated_cumulative.to_numpy(),
            actual_cumulative.to_numpy(),
            equal_nan=True
        )

        print(
            f"{insurance_class}: "
            "Cumulative triangle validation passed."
        )

        # 7. Generate cumulative paid heatmap
        paid_triangle = class_triangles["Cum_Paid"]

        plt.figure(figsize=(12, 7))

        sns.heatmap(
            paid_triangle / 1_000_000,
            mask=paid_triangle.isna(),
            annot=True,
            fmt=".2f",
            cmap="Blues",
            linewidths=0.5,
            cbar_kws={
                "label": "Claims (LKR Millions)"
            }
        )

        plt.title(
            f"{insurance_class} Insurance - "
            "Cumulative Paid Claims Triangle"
        )

        plt.xlabel("Development Month")
        plt.ylabel("Accident Year")

        plt.tight_layout()

        plt.savefig(
            IMAGES_DIR /
            f"{insurance_class.lower()}_claims_triangle.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

# 8. Export Power BI data
powerbi_df = pd.DataFrame(powerbi_records)

powerbi_df.to_csv(
    PROCESSED_DIR / "powerbi_claims_triangles.csv",
    index=False
)

# 9. Display completion results
print("\nTriangle construction completed successfully!")
print("Total triangles created: 9")

print(
    "Observed records:",
    (powerbi_df["Development_Status"] == "Observed").sum()
)

print(
    "Future records:",
    (powerbi_df["Development_Status"] == "Future").sum()
)

print("Excel validation workbook created.")
print("Power BI triangle dataset created.")
