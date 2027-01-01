from pathlib import Path

from src.utils.paths import REPORTS_DIR

report = """
UP PRICEPULSE AI
TIME-SERIES DIAGNOSTIC REPORT
================================

Data:
Monthly Uttar Pradesh Food and Beverages inflation.
Separate Rural and Urban series.
CPI base year: 2012.

SEGMENT COVERAGE
----------------
Segment 1: January 2015 - February 2020 (62 observations)
Segment 2: August 2020 - February 2021 (7 observations)
Segment 3: June 2021 - December 2025 (55 observations)

The seven-observation segment was excluded from diagnostics.

DIAGNOSTIC RESULTS
------------------
Rural, 2015-2020:
ADF p-value = 0.5951
ARCH-LM p-value = 0.0463

Rural, 2021-2025:
ADF p-value = 0.8822
ARCH-LM p-value = 0.8425

Urban, 2015-2020:
ADF p-value = 0.2329
ARCH-LM p-value = 0.6987

Urban, 2021-2025:
ADF p-value = 0.7852
ARCH-LM p-value = 0.9762

INTERPRETATION
--------------
At the 5% significance level, the ADF tests fail to
reject the unit-root null hypothesis in all four segments.
Stationarity has not been established.

The ARCH-LM test identifies marginal evidence of
conditional heteroskedasticity only in the Rural
2015-2020 segment.

The remaining segments show no statistically
significant ARCH effects.

METHODOLOGICAL LIMITATIONS
--------------------------
1. Segment lengths are relatively short.
2. Missing observations prevent continuous analysis
   of the complete 2015-2025 period.
3. ARCH-LM findings should be interpreted cautiously.
4. GARCH modelling is not justified as the primary
   volatility method based on these diagnostics alone.

CONCLUSION
----------
Rolling standard deviation remains the primary
descriptive volatility measure.

GARCH may be explored as a supplementary analysis
with explicit small-sample limitations.
"""

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

output_path = REPORTS_DIR / "time_series_diagnostic_report.txt"

output_path.write_text(report.strip(), encoding="utf-8")

print("Diagnostic report generated successfully.")
print(output_path)