
# ReserveIQ
### Actuarial Claims Reserving & IBNR Analytics

ReserveIQ is an intermediate-level actuarial analytics project developed to estimate insurance claim reserves, compare actuarial reserving methods and evaluate model performance.

## Project Objectives

- Estimate ultimate claims and unpaid claim reserves.
- Calculate Incurred But Not Reported (IBNR) reserves.
- Analyze historical insurance claims development.
- Compare actuarial reserving methods.
- Evaluate forecasting accuracy and reserve sensitivity.

## Technologies Used

- Python
- Pandas
- NumPy
- SciPy
- Matplotlib
- Seaborn
- Microsoft Excel
- Microsoft Power BI
- DAX
- Git and GitHub

## Actuarial Methods

- Chain Ladder Method
- Bornhuetter-Ferguson Method
- Link Development Factors (LDF)
- Cumulative Development Factors (CDF)
- Ultimate Claims Estimation
- IBNR and Unpaid Reserve Estimation
- Historical Model Backtesting
- Sensitivity Analysis

## Data Overview

- Insurance Classes: Motor, Property and Liability
- Accident Years: 2016–2025
- Development Period: 12–120 months
- Valuation Date: 31 December 2025
- Data Source: Synthetic insurance data

## Dashboard Pages

### 1. Executive Overview

Portfolio-level insurance reserves, ultimate claims, loss ratios and reserve composition.

![Executive Overview](images/01.png)

### 2. Claim Development

Claims development triangles, observed and projected claims, and development factors.

![Claim Development](images/02.png)

### 3. Model Comparison

Comparison of Chain Ladder and Bornhuetter-Ferguson reserve estimates.

![Model Comparison](images/03.png)

### 4. Model Validation

Historical backtesting, forecast errors, model bias and sensitivity analysis.

![Model Validation](images/04.png)

## Backtesting Results

| Metric | Chain Ladder | Bornhuetter-Ferguson |
|---|---:|---:|
| WAPE | 11.71% | 14.59% |
| RMSE (LKR M) | 0.26 | 0.38 |

Chain Ladder achieved lower forecast errors in this synthetic-data backtesting exercise. Results should not be generalized to real insurance portfolios.

## Key Learning Outcomes

- General insurance actuarial reserving
- Claims development triangle construction
- Deterministic reserve estimation
- Actuarial model comparison
- Forecast error evaluation
- Reserve sensitivity analysis
- Power BI data modeling and interactive reporting

## Disclaimer

This project uses synthetic insurance data and is intended for educational and portfolio purposes only. It is not intended for commercial actuarial valuations or financial decision-making.

## Developer

Janudi Ethmini

Aspiring Actuary
