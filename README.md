# UP PricePulse AI

![UP PricePulse AI Dashboard](https://raw.githubusercontent.com/saniyasiddiqui0875-commits/UP-PricePulse-AI/main/assets/dashboard_overview.png)

### An Intelligent Food Price Volatility, Forecasting and Economic Risk Assessment System for Uttar Pradesh

**Research | Econometrics | Machine Learning | Economic Analytics | Interactive Dashboard**

---

## Key Project Highlights

- 11 years of monthly food inflation analysis (2015–2025).
- Rural–urban comparative economic analysis.
- Five forecasting approaches, including SARIMA, XGBoost and LSTM.
- Robust food inflation shock detection.
- SHAP-based model explainability.
- Seven-page interactive Streamlit dashboard.
- Integration of econometric and machine learning techniques.

## Project Overview

UP PricePulse AI is a research-oriented economic analytics system designed to examine food price inflation, volatility, forecasting performance and potential economic shocks in Uttar Pradesh.

The project combines official Consumer Price Index (CPI) data, econometric techniques, machine learning models and interactive visualisation to investigate food inflation dynamics across rural and urban sectors.

The analytical framework covers **January 2015 to December 2025** and aims to support evidence-based understanding of food price movements and their implications for economic research.

## Research Motivation

Food inflation affects household purchasing power, consumption decisions and economic welfare. However, food price movements may differ across rural and urban markets.

This project investigates:

- How has food inflation evolved in Uttar Pradesh?
- Do rural and urban sectors exhibit different inflation volatility?
- Which food subgroups contribute most to inflation?
- Can machine learning and econometric models forecast food inflation?
- Can unusual food inflation movements be identified through robust shock detection?
- What do model diagnostics reveal about forecasting reliability?

## Data and Coverage

| Component | Description |
|---|---|
| Geography | Uttar Pradesh, India |
| Period | January 2015 – December 2025 |
| Frequency | Monthly |
| Main data source | Ministry of Statistics and Programme Implementation (MoSPI) |
| Indicator | CPI Food and Beverages |
| Sectors | Rural and Urban |
| Food subgroups | 13 |
| Cleaned observations | 3,302 |

### Data Considerations

- The main historical analysis uses the CPI series with base year 2012.
- March–July 2020 observations are unavailable in the extracted dataset.
- Inflation values for March–May 2021 are missing for the relevant subgroup-sector observations.
- Missing observations are not artificially imputed in the main historical analysis.
- All-India NSS 68th Round consumption weights are used as benchmark weights. These are not official Uttar Pradesh-specific CPI weights.

## Methodology

### 1. Data Collection and Preprocessing

- Extraction of CPI observations.
- Data cleaning and validation.
- Rural–urban classification.
- Monthly time-series construction.
- Missing-value and coverage assessment.
- Year-on-year inflation validation.

### 2. Inflation and Volatility Analysis

- Descriptive statistical analysis.
- Rural–urban inflation comparison.
- Rolling standard deviation.
- Food subgroup volatility assessment.
- Structural-period descriptive comparisons.

### 3. Forecasting Models

The project evaluates:

- Seasonal Naive Benchmark
- SARIMA
- XGBoost
- Tuned XGBoost
- Long Short-Term Memory (LSTM)

The forecasting evaluation uses a chronological holdout period:

- **Training:** January 2015 – September 2023
- **Testing:** October 2023 – December 2025

Performance metrics include:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

### 4. Food Inflation Shock Detection

Three complementary approaches are examined:

- Static Z-score detection.
- Rolling historical Z-score detection.
- Robust rolling modified Z-score detection using median and MAD-based scaling, with fallback scaling methods.

The analysis also explores subgroup-level and rural–urban systemic shock coincidence.

### 5. Model Explainability and Diagnostics

- SHAP feature importance.
- Forecast error analysis.
- Ljung–Box residual autocorrelation diagnostics.
- Model comparison across rural and urban sectors.

### 6. Interactive Economic Dashboard

The Streamlit dashboard contains seven analytical sections:

1. Economic Overview
2. Rural–Urban Analysis
3. Food Subgroups
4. Forecasting
5. Shock Detection
6. Model Diagnostics
7. Economic Risk Monitoring

## Selected Empirical Findings

### Forecasting Performance

The best-performing models on the current holdout sample are:

| Sector | Best Model | MAE | RMSE |
|---|---|---:|---:|
| Rural | Original XGBoost | 3.1810 | 3.9337 |
| Urban | Original SARIMA | 3.7941 | 5.0283 |

These findings describe performance on the selected holdout period and should not be interpreted as proof of universal model superiority.

### Inflation Volatility

The average of subgroup-level inflation standard deviations is:

| Sector | Average Subgroup Inflation SD |
|---|---:|
| Rural | 7.8673 |
| Urban | 7.7285 |

Vegetables and pulses display particularly high volatility.

### Robust Shock Detection

Using a rolling modified Z-score threshold of ±3.5:

- 2,400 observations were evaluated.
- 85 shock events were detected.
- 63 were positive shocks.
- 22 were negative shocks.
- 35 shock episodes were identified.

These are exploratory statistical classifications, not independently verified causal economic shocks.

### Model Explainability

SHAP analysis indicates that the one-month lag (`lag_1`) is the most influential feature in both rural and urban XGBoost models.

SHAP values indicate model attribution, not causality.

## Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Visualisation | Matplotlib, Plotly |
| Econometrics | Statsmodels, ARCH |
| Machine Learning | Scikit-learn, XGBoost |
| Deep Learning | TensorFlow / Keras |
| Explainable AI | SHAP |
| Dashboard | Streamlit |
| Development | Visual Studio Code |
| Version Control | Git and GitHub |

## Project Structure

```text
UP-PricePulse-AI/
│
├── app/
│   └── dashboard.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
├── reports/
│
├── src/
│   ├── data_collection/
│   ├── preprocessing/
│   ├── econometrics/
│   ├── models/
│   ├── nlp/
│   ├── agents/
│   ├── monitoring/
│   └── utils/
│
├── tests/
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/saniyasiddiqui0875-commits/UP-PricePulse-AI.git
cd UP-PricePulse-AI
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment on Windows

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Dashboard

```bash
python -m streamlit run app/dashboard.py
```

Open the local URL displayed in the terminal.

## Research Limitations

1. Historical CPI coverage contains specific missing months and inflation observations.
2. Benchmark expenditure weights are All-India weights, not Uttar Pradesh-specific official weights.
3. Forecasting performance is evaluated on one chronological holdout period.
4. Statistical shock detection identifies unusual observations but does not establish their causes.
5. CPI inflation data do not directly measure household inflation expectations.

**Household inflation expectations require dedicated survey evidence.** The current CPI-based analytical system provides the price-inflation foundation for the broader research question; it does not claim to estimate household expectations from CPI data alone.

## Future Development

- Integration of household inflation expectation survey data.
- Rural–urban household expectation comparisons.
- Advanced econometric modelling.
- Integration of additional agricultural and commodity price indicators.
- Improved economic risk monitoring.
- Research-oriented forecasting and scenario analysis.

## Research Context

This project is connected to the broader research interest:

**Food Price Volatility and Household Inflation Expectations in Uttar Pradesh: An Urban-Rural Comparative Study.**

It combines applied economic research, econometric modelling, machine learning and data visualisation.

## Author

**Saniya Siddiqui**  
Research Scholar – Economics  
University of Lucknow, Lucknow, India

**Research Interests:**  
Econometrics, Inflation Dynamics, Monetary Economics, Food Price Volatility, Machine Learning and Economic Forecasting.

---

## Copyright and Usage

© 2027 Saniya Siddiqui. All rights reserved.

This repository is publicly available for viewing and academic reference.

- Viewing the source code is permitted.
- Running the project for personal and academic learning is permitted with attribution.
- Modification, redistribution, or commercial use of the source code requires prior written permission from the author.
- This project must not be presented as another person's original work.

The author retains copyright over the original project and its source code.

---

*This project is developed for academic research, analytical exploration and evidence-based economic understanding.*
