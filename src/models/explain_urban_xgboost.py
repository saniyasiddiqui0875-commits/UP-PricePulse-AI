
import pandas as pd
import shap
import matplotlib.pyplot as plt
import xgboost as xgb

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

# Load urban forecasting features
df = pd.read_csv(
    PROCESSED_DATA_DIR / "urban_xgboost_data.csv",
    parse_dates=["date"]
).set_index("date").sort_index()

# Use training period only
split_date = pd.Timestamp("2023-10-01")
train = df.loc[df.index < split_date]

feature_columns = [
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "rolling_mean_3", "rolling_mean_6", "rolling_mean_12",
    "rolling_std_3", "rolling_std_6", "rolling_std_12",
    "month", "quarter"
]

X_train = train[feature_columns]
y_train = train["inflation"]

# Fit original urban XGBoost model
model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_train)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Global feature importance
importance = pd.DataFrame({
    "feature": X_train.columns,
    "mean_absolute_shap": abs(shap_values.values).mean(axis=0)
}).sort_values(
    "mean_absolute_shap",
    ascending=False
)

importance.to_csv(
    REPORTS_DIR / "urban_xgboost_shap_importance.csv",
    index=False
)

print("\nURBAN XGBOOST — SHAP FEATURE IMPORTANCE")
print("-" * 55)
print(importance.to_string(index=False))

# SHAP summary plot
plt.figure()
shap.summary_plot(
    shap_values,
    X_train,
    show=False
)
plt.tight_layout()
plt.savefig(
    REPORTS_DIR / "urban_xgboost_shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

# SHAP feature importance bar plot
plt.figure()
shap.plots.bar(
    shap_values,
    show=False
)
plt.tight_layout()
plt.savefig(
    REPORTS_DIR / "urban_xgboost_shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nUrban SHAP analysis completed.")
print("Saved:")
print("reports/urban_xgboost_shap_importance.csv")
print("reports/urban_xgboost_shap_summary.png")
print("reports/urban_xgboost_shap_bar.png")
