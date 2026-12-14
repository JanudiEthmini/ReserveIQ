
import numpy as np
import pandas as pd
from pathlib import Path

# 1. Define project directories
ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
VALIDATION_DIR = ROOT / "validation"

VALIDATION_DIR.mkdir(parents=True, exist_ok=True)

# 2. Define insurance classes
insurance_classes = [
    "Motor",
    "Property",
    "Liability"
]

factor_records = []
reserve_records = []
projection_records = []

# 3. Calculate volume-weighted development factors
def calculate_ldf(triangle):

    factors = {}
    months = triangle.columns

    for i in range(len(months) - 1):

        current_month = months[i]
        next_month = months[i + 1]

        # Only use observed pairs
        observed = triangle[
            [current_month, next_month]
        ].dropna()

        denominator = observed[current_month].sum()
        numerator = observed[next_month].sum()

        if observed.empty or denominator <= 0:
            raise ValueError(
                f"Cannot calculate factor for {current_month}"
            )

        factors[current_month] = (
            numerator / denominator
        )

    return pd.Series(factors, dtype=float)


# 4. Calculate cumulative development factors
def calculate_cdf(ldf, months):

    cdf = pd.Series(index=months, dtype=float)

    # Assume full development at 120 months
    cdf.iloc[-1] = 1.0

    for i in range(len(months) - 2, -1, -1):

        cdf.iloc[i] = (
            ldf.loc[months[i]] * cdf.iloc[i + 1]
        )

    return cdf


# 5. Project future claims development
def project_triangle(triangle, ldf):

    projected = triangle.copy().astype(float)

    months = triangle.columns

    for accident_year in triangle.index:

        for i in range(1, len(months)):

            current_month = months[i]
            previous_month = months[i - 1]

            if pd.isna(
                projected.loc[accident_year, current_month]
            ):

                projected.loc[
                    accident_year, current_month
                ] = (
                    projected.loc[
                        accident_year, previous_month
                    ]
                    * ldf.loc[previous_month]
                )

    return projected


# 6. Load triangle CSV files
def load_triangle(insurance_class, triangle_type):

    triangle = pd.read_csv(
        PROCESSED_DIR /
        f"{insurance_class}_{triangle_type}.csv",
        index_col="Accident_Year"
    )

    triangle.columns = triangle.columns.astype(int)

    return triangle.sort_index(axis=1)


# 7. Run Chain Ladder by insurance class
excel_file = VALIDATION_DIR / "chain_ladder_results.xlsx"

with pd.ExcelWriter(
    excel_file,
    engine="openpyxl"
) as writer:

    for insurance_class in insurance_classes:

        print(f"\nProcessing {insurance_class} Insurance")

        paid_triangle = load_triangle(
            insurance_class,
            "Cum_Paid"
        )

        reported_triangle = load_triangle(
            insurance_class,
            "Cum_Reported"
        )

        model_triangles = {
            "Paid": paid_triangle,
            "Reported": reported_triangle
        }

        model_results = {}

        for basis, triangle in model_triangles.items():

            # Calculate factors
            ldf = calculate_ldf(triangle)

            cdf = calculate_cdf(
                ldf,
                triangle.columns
            )

            projected = project_triangle(
                triangle,
                ldf
            )

            # Validate that observed values were preserved
            np.testing.assert_allclose(
                projected.to_numpy()[
                    triangle.notna().to_numpy()
                ],
                triangle.to_numpy()[
                    triangle.notna().to_numpy()
                ]
            )

            model_results[basis] = {
                "ldf": ldf,
                "cdf": cdf,
                "projected": projected
            }

            # Store development factors
            for month in triangle.columns:

                factor_records.append({
                    "Insurance_Class": insurance_class,
                    "Claims_Basis": basis,
                    "Development_Month": month,
                    "LDF": ldf.get(month, np.nan),
                    "CDF": cdf.loc[month],
                    "Percentage_Developed": (
                        1 / cdf.loc[month]
                    )
                })

            # Store observed and projected values
            for accident_year in triangle.index:

                for month in triangle.columns:

                    projection_records.append({
                        "Insurance_Class": insurance_class,
                        "Claims_Basis": basis,
                        "Accident_Year": accident_year,
                        "Development_Month": month,
                        "Claim_Amount": projected.loc[
                            accident_year, month
                        ],
                        "Development_Status": (
                            "Projected"
                            if pd.isna(
                                triangle.loc[accident_year, month]
                            )
                            else "Observed"
                        )
                    })

            # Export projected triangle
            projected.to_excel(
                writer,
                sheet_name=f"{insurance_class}_{basis}"
            )

        # 8. Estimate ultimate claims and reserves
        for accident_year in paid_triangle.index:

            latest_paid = (
                paid_triangle.loc[accident_year]
                .dropna()
            )

            latest_reported = (
                reported_triangle.loc[accident_year]
                .dropna()
            )

            latest_month = latest_paid.index[-1]

            paid_claims = latest_paid.iloc[-1]
            reported_claims = latest_reported.iloc[-1]

            paid_cdf = model_results["Paid"]["cdf"].loc[
                latest_month
            ]

            reported_cdf = model_results["Reported"]["cdf"].loc[
                latest_month
            ]

            paid_ultimate = paid_claims * paid_cdf

            reported_ultimate = (
                reported_claims * reported_cdf
            )

            case_reserve = reported_claims - paid_claims

            paid_unpaid_reserve = (
                paid_ultimate - paid_claims
            )

            ibnr_reserve = (
                reported_ultimate - reported_claims
            )

            reported_unpaid_reserve = (
                reported_ultimate - paid_claims
            )

            # Verify reported reserve reconciliation
            assert np.isclose(
                case_reserve + ibnr_reserve,
                reported_unpaid_reserve
            )

            reserve_records.append({
                "Insurance_Class": insurance_class,
                "Accident_Year": accident_year,
                "Latest_Development_Month": latest_month,
                "Paid_Claims": paid_claims,
                "Reported_Claims": reported_claims,
                "Case_Reserve": case_reserve,
                "Paid_CDF": paid_cdf,
                "Reported_CDF": reported_cdf,
                "Paid_Ultimate_CL": paid_ultimate,
                "Reported_Ultimate_CL": reported_ultimate,
                "Paid_Unpaid_Reserve_CL": paid_unpaid_reserve,
                "Reported_IBNR_CL": ibnr_reserve,
                "Reported_Unpaid_Reserve_CL": (
                    reported_unpaid_reserve
                )
            })

    # 9. Create results DataFrames
    factors_df = pd.DataFrame(factor_records)

    reserves_df = pd.DataFrame(reserve_records)

    projections_df = pd.DataFrame(projection_records)

    # 10. Export summaries to Excel
    factors_df.to_excel(
        writer,
        sheet_name="Development_Factors",
        index=False
    )

    reserves_df.to_excel(
        writer,
        sheet_name="Reserve_Summary",
        index=False
    )

# 11. Export CSV datasets for Power BI
factors_df.to_csv(
    PROCESSED_DIR / "chain_ladder_factors.csv",
    index=False
)

reserves_df.to_csv(
    PROCESSED_DIR / "chain_ladder_reserves.csv",
    index=False
)

projections_df.to_csv(
    PROCESSED_DIR / "chain_ladder_projections.csv",
    index=False
)

# 12. Display actuarial results
summary = reserves_df.groupby(
    "Insurance_Class"
)[[
    "Paid_Ultimate_CL",
    "Reported_Ultimate_CL",
    "Paid_Unpaid_Reserve_CL",
    "Reported_IBNR_CL",
    "Reported_Unpaid_Reserve_CL"
]].sum()

print("\nCHAIN LADDER RESERVE SUMMARY")
print(summary.round(2).to_string())

print("\nChain Ladder modelling completed successfully!")
print(f"Development factor records: {len(factors_df)}")
print(f"Reserve records: {len(reserves_df)}")
print(f"Projection records: {len(projections_df)}")
