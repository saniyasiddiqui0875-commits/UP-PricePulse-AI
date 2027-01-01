import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ==========================================================
# CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="UP PricePulse AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"


# ==========================================================
# HELPER FUNCTIONS
# ==========================================================

def find_column(df, name):
    return next(
        (c for c in df.columns if str(c).strip().lower() == name.lower()),
        None
    )


@st.cache_data
def load_optional_csv(filename):
    path = REPORTS_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


# ==========================================================
# MAIN DATA LOADING
# ==========================================================

@st.cache_data
def load_data():

    dashboard = pd.read_csv(
        REPORTS_DIR / "food_contribution_dashboard_data.csv",
        parse_dates=["date"]
    )

    contributions = pd.read_csv(
        REPORTS_DIR / "weighted_food_subgroup_contributions.csv",
        parse_dates=["date"]
    )

    metrics = pd.read_csv(
        REPORTS_DIR / "forecast_model_comparison.csv"
    )

    shocks = pd.read_csv(
        REPORTS_DIR / "robust_shock_episodes.csv"
    )

    volatility = pd.read_csv(
        REPORTS_DIR / "inflation_volatility_summary.csv"
    )

    return dashboard, contributions, metrics, shocks, volatility


try:
    dashboard, contributions, metrics, shocks, volatility = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# ==========================================================
# ADDITIONAL DATASETS
# ==========================================================

forecast_error_data = load_optional_csv(
    "forecast_error_diagnostics.csv"
)

systemic_data = load_optional_csv(
    "monthly_systemic_food_shocks.csv"
)

coincidence_data = load_optional_csv(
    "rural_urban_shock_coincidence.csv"
)

shock_summary_data = load_optional_csv(
    "robust_shock_episode_summary.csv"
)


# ==========================================================
# FORECAST DATA LOADING
# ==========================================================

@st.cache_data
def load_forecasts():

    frames = []

    forecast_files = [
        ("Original XGBoost", "xgboost_forecasts.csv"),
        ("Original SARIMA", "sarima_forecasts.csv"),
        ("Differenced SARIMA", "selected_sarima_forecasts.csv"),
        ("Seasonal Naive", "seasonal_naive_forecasts.csv")
    ]

    for model, filename in forecast_files:

        path = REPORTS_DIR / filename

        if not path.exists():
            continue

        df = pd.read_csv(path)

        df = df.rename(columns={
            "actual": "actual_inflation",
            "predicted": "forecast_inflation"
        })

        required = {
            "date",
            "sector",
            "actual_inflation",
            "forecast_inflation"
        }

        if not required.issubset(df.columns):
            continue

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["Model"] = model

        frames.append(df)

    additional_files = [
        ("Tuned XGBoost", "rural_tuned_xgboost_forecasts.csv", "Rural"),
        ("Tuned XGBoost", "urban_tuned_xgboost_forecasts.csv", "Urban"),
        ("LSTM", "rural_lstm_forecasts.csv", "Rural"),
        ("LSTM", "urban_lstm_forecasts.csv", "Urban")
    ]

    for model, filename, sector_name in additional_files:

        path = REPORTS_DIR / filename

        if not path.exists():
            continue

        df = pd.read_csv(path)

        df = df.rename(columns={
            "actual": "actual_inflation",
            "predicted": "forecast_inflation"
        })

        required = {
            "date",
            "actual_inflation",
            "forecast_inflation"
        }

        if not required.issubset(df.columns):
            continue

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["sector"] = sector_name
        df["Model"] = model

        frames.append(df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)

    combined["sector"] = combined["sector"].astype(str).str.title()

    combined = combined.dropna(
        subset=[
            "date",
            "sector",
            "actual_inflation",
            "forecast_inflation"
        ]
    )

    return combined.drop_duplicates(
        subset=["date", "sector", "Model"],
        keep="last"
    )


try:
    forecast_data = load_forecasts()

except Exception as error:
    st.error(f"Forecast loading error: {error}")
    st.stop()


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("📊 UP PricePulse AI")

st.sidebar.caption("Economic Intelligence Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Rural–Urban Analysis",
        "Food Subgroups",
        "Forecasting",
        "Shock Detection",
        "Model Diagnostics",
        "Economic Risk Monitoring"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Data Filters")

sector = st.sidebar.selectbox(
    "Select Sector",
    ["Both", "Rural", "Urban"]
)

start_date = st.sidebar.date_input(
    "Start Date",
    value=dashboard["date"].min().date()
)

end_date = st.sidebar.date_input(
    "End Date",
    value=dashboard["date"].max().date()
)

if start_date > end_date:
    st.error("Start date cannot be later than end date.")
    st.stop()


# ==========================================================
# FILTER DATA
# ==========================================================

filtered = dashboard[
    dashboard["date"].between(
        pd.Timestamp(start_date),
        pd.Timestamp(end_date)
    )
].copy()

if sector != "Both":
    filtered = filtered[
        filtered["sector"] == sector
    ]


# ==========================================================
# HEADER
# ==========================================================

st.title("UP PricePulse AI")

st.caption(
    "Food Price Volatility, Inflation Forecasting "
    "and Economic Risk Assessment"
)

st.caption("Uttar Pradesh | January 2015 – December 2025")

st.divider()


# ==========================================================
# PAGE 1: OVERVIEW
# ==========================================================

if page == "Overview":

    st.header("Economic Overview")

    st.write(
        "Explore historical food inflation patterns, "
        "sector differences and economic risk indicators."
    )

    rural_mean = dashboard.loc[
        dashboard["sector"] == "Rural",
        "benchmark_food_inflation"
    ].mean()

    urban_mean = dashboard.loc[
        dashboard["sector"] == "Urban",
        "benchmark_food_inflation"
    ].mean()

    total_months = dashboard["date"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rural Benchmark Inflation", f"{rural_mean:.2f}%")
    c2.metric("Urban Benchmark Inflation", f"{urban_mean:.2f}%")
    c3.metric("Shock Episodes", len(shocks))
    c4.metric("Monthly Coverage", total_months)

    st.divider()

    st.subheader("Benchmark-Weighted Food Inflation")

    fig = px.line(
        filtered,
        x="date",
        y="benchmark_food_inflation",
        color="sector",
        labels={
            "date": "Month",
            "benchmark_food_inflation": "Inflation (%)",
            "sector": "Sector"
        }
    )

    fig.add_hline(y=0, line_dash="dash")

    st.plotly_chart(fig, width="stretch")

    st.subheader("Inflation Distribution")

    fig = px.box(
        filtered,
        x="sector",
        y="benchmark_food_inflation",
        color="sector"
    )

    st.plotly_chart(fig, width="stretch")

    st.info(
        "These estimates apply All-India 2012-base CPI subgroup "
        "weights to UP subgroup inflation. They are not official "
        "UP-specific expenditure-weighted CPI estimates."
    )


# ==========================================================
# PAGE 2: RURAL–URBAN ANALYSIS
# ==========================================================

elif page == "Rural–Urban Analysis":

    st.header("Rural–Urban Inflation Analysis")

    differential = dashboard[
        ["date", "rural_minus_urban_pp"]
    ].drop_duplicates("date")

    differential = differential[
        differential["date"].between(
            pd.Timestamp(start_date),
            pd.Timestamp(end_date)
        )
    ]

    st.subheader("Rural–Urban Inflation Differential")

    fig = px.line(
        differential,
        x="date",
        y="rural_minus_urban_pp",
        labels={
            "date": "Month",
            "rural_minus_urban_pp": "Rural minus Urban (pp)"
        }
    )

    fig.add_hline(y=0, line_dash="dash")

    st.plotly_chart(fig, width="stretch")

    st.subheader("Sector-Level Statistics")

    comparison = filtered.groupby("sector")[
        "benchmark_food_inflation"
    ].agg(["mean", "std", "min", "max"]).reset_index()

    comparison.columns = [
        "Sector",
        "Mean Inflation",
        "Standard Deviation",
        "Minimum",
        "Maximum"
    ]

    st.dataframe(
        comparison.round(3),
        width="stretch",
        hide_index=True
    )

    st.subheader("Differential Distribution")

    fig = px.histogram(
        differential,
        x="rural_minus_urban_pp",
        nbins=25
    )

    st.plotly_chart(fig, width="stretch")


# ==========================================================
# PAGE 3: FOOD SUBGROUPS
# ==========================================================

elif page == "Food Subgroups":

    st.header("Food Subgroup Contribution Analysis")

    contribution_filtered = contributions[
        contributions["date"].between(
            pd.Timestamp(start_date),
            pd.Timestamp(end_date)
        )
    ].copy()

    if sector != "Both":
        contribution_filtered = contribution_filtered[
            contribution_filtered["sector"] == sector
        ]

    subgroup_summary = (
        contribution_filtered.groupby(
            ["subgroup", "sector"]
        )["weighted_contribution_pp"]
        .mean()
        .reset_index()
    )

    st.subheader("Average Signed Contribution")

    fig = px.bar(
        subgroup_summary,
        x="weighted_contribution_pp",
        y="subgroup",
        color="sector",
        orientation="h",
        barmode="group"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Contribution Ranking")

    st.dataframe(
        subgroup_summary.sort_values(
            "weighted_contribution_pp",
            ascending=False
        ).round(4),
        width="stretch",
        hide_index=True
    )

    st.info(
        "Weights are normalized within the selected 12-subgroup "
        "food basket using All-India benchmark weights. These are "
        "relative subgroup contributions, not official UP CPI contributions."
    )


# ==========================================================
# PAGE 4: FORECASTING
# ==========================================================

elif page == "Forecasting":

    st.header("Food Inflation Forecasting")

    st.write(
        "Compare model forecasts against observed food inflation "
        "during October 2023–December 2025."
    )

    if forecast_data.empty:

        st.warning("No forecast files were loaded.")

    else:

        selected_sector = st.selectbox(
            "Forecast Sector",
            ["Rural", "Urban"]
        )

        sector_forecasts = forecast_data[
            forecast_data["sector"] == selected_sector
        ]

        available_models = sorted(
            sector_forecasts["Model"].unique()
        )

        if not available_models:

            st.warning("No forecast data for this sector.")

        else:

            selected_model = st.selectbox(
                "Select Model",
                available_models
            )

            model_data = sector_forecasts[
                sector_forecasts["Model"] == selected_model
            ].sort_values("date")

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=model_data["date"],
                    y=model_data["actual_inflation"],
                    mode="lines+markers",
                    name="Actual"
                )
            )

            fig.add_trace(
                go.Scatter(
                    x=model_data["date"],
                    y=model_data["forecast_inflation"],
                    mode="lines+markers",
                    name="Forecast"
                )
            )

            fig.update_layout(
                xaxis_title="Month",
                yaxis_title="Inflation (%)",
                hovermode="x unified"
            )

            st.plotly_chart(fig, width="stretch")

            errors = (
                model_data["actual_inflation"]
                - model_data["forecast_inflation"]
            )

            c1, c2, c3 = st.columns(3)

            c1.metric("MAE", f"{errors.abs().mean():.3f}")
            c2.metric("RMSE", f"{(errors.pow(2).mean()) ** 0.5:.3f}")
            c3.metric("Test Observations", len(model_data))

            st.subheader("Model Performance Comparison")

            metric_data = metrics.copy()

            sector_column = find_column(metric_data, "sector")
            model_column = find_column(metric_data, "model")
            mae_column = find_column(metric_data, "mae")

            if sector_column:
                metric_data = metric_data[
                    metric_data[sector_column].astype(str).str.title()
                    == selected_sector
                ]

            if model_column and mae_column:

                fig = px.bar(
                    metric_data,
                    x=model_column,
                    y=mae_column,
                    title="Model Comparison — MAE"
                )

                st.plotly_chart(fig, width="stretch")

            st.dataframe(
                metric_data,
                width="stretch",
                hide_index=True
            )

            st.subheader("Forecast Data")

            st.dataframe(
                model_data,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "Download Forecast Results",
                data=model_data.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_sector.lower()}_forecasts.csv",
                mime="text/csv"
            )


# ==========================================================
# PAGE 5: SHOCK DETECTION
# ==========================================================

elif page == "Shock Detection":

    st.header("Robust Food Inflation Shock Detection")

    selected_shocks = shocks.copy()

    selected_shocks["episode_start"] = pd.to_datetime(
        selected_shocks["episode_start"],
        errors="coerce"
    )

    if sector != "Both":
        selected_shocks = selected_shocks[
            selected_shocks["sector"] == sector
        ]

    selected_shocks = selected_shocks[
        selected_shocks["episode_start"].between(
            pd.Timestamp(start_date),
            pd.Timestamp(end_date)
        )
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric("Shock Episodes", len(selected_shocks))

    c2.metric(
        "Longest Episode",
        f"{selected_shocks['duration_months'].max()} months"
        if not selected_shocks.empty else "N/A"
    )

    c3.metric(
        "Average Duration",
        f"{selected_shocks['duration_months'].mean():.2f} months"
        if not selected_shocks.empty else "N/A"
    )

    st.divider()

    st.subheader("Shock Direction")

    if not selected_shocks.empty:

        direction_summary = (
            selected_shocks.groupby(["sector", "direction"])
            .size()
            .reset_index(name="episodes")
        )

        fig = px.bar(
            direction_summary,
            x="sector",
            y="episodes",
            color="direction",
            barmode="group"
        )

        st.plotly_chart(fig, width="stretch")

    st.subheader("Shock Episode Records")

    st.dataframe(
        selected_shocks.sort_values(
            "duration_months",
            ascending=False
        ),
        width="stretch",
        hide_index=True
    )

    st.info(
        "Episodes represent consecutive anomalous months within "
        "the same subgroup and sector. They do not automatically "
        "indicate a system-wide food shock."
    )


# ==========================================================
# PAGE 6: MODEL DIAGNOSTICS
# ==========================================================

elif page == "Model Diagnostics":

    st.header("Forecast Model Diagnostics")

    if forecast_data.empty:

        st.warning("Forecast data unavailable.")

    else:

        diagnostic_sector = st.selectbox(
            "Diagnostic Sector",
            ["Rural", "Urban"]
        )

        sector_data = forecast_data[
            forecast_data["sector"] == diagnostic_sector
        ]

        available_models = sorted(
            sector_data["Model"].unique()
        )

        if not available_models:

            st.warning("No models available for this sector.")

        else:

            diagnostic_model = st.selectbox(
                "Diagnostic Model",
                available_models
            )

            model_data = sector_data[
                sector_data["Model"] == diagnostic_model
            ].sort_values("date").copy()

            model_data["error"] = (
                model_data["actual_inflation"]
                - model_data["forecast_inflation"]
            )

            errors = model_data["error"]

            mean_error = errors.mean()
            mae = errors.abs().mean()
            rmse = (errors.pow(2).mean()) ** 0.5
            error_sd = errors.std()

            st.subheader("Forecast Error Summary")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Mean Error", f"{mean_error:+.3f}")
            c2.metric("MAE", f"{mae:.3f}")
            c3.metric("RMSE", f"{rmse:.3f}")
            c4.metric("Error SD", f"{error_sd:.3f}")

            if mean_error > 0:
                st.info("Positive mean error indicates underprediction on average.")
            elif mean_error < 0:
                st.info("Negative mean error indicates overprediction on average.")
            else:
                st.info("Mean error is approximately zero.")

            st.subheader("Forecast Error Over Time")

            fig = px.line(
                model_data,
                x="date",
                y="error",
                markers=True
            )

            fig.add_hline(y=0, line_dash="dash")

            st.plotly_chart(fig, width="stretch")

            st.subheader("Error Distribution")

            fig = px.histogram(
                model_data,
                x="error",
                nbins=15
            )

            fig.add_vline(x=0, line_dash="dash")

            st.plotly_chart(fig, width="stretch")

            st.subheader("Actual vs Predicted")

            fig = px.scatter(
                model_data,
                x="actual_inflation",
                y="forecast_inflation",
                hover_data=["date"]
            )

            minimum = min(
                model_data["actual_inflation"].min(),
                model_data["forecast_inflation"].min()
            )

            maximum = max(
                model_data["actual_inflation"].max(),
                model_data["forecast_inflation"].max()
            )

            fig.add_trace(
                go.Scatter(
                    x=[minimum, maximum],
                    y=[minimum, maximum],
                    mode="lines",
                    name="Perfect Prediction"
                )
            )

            st.plotly_chart(fig, width="stretch")

            st.subheader("Detailed Forecast Errors")

            error_table = model_data[
                [
                    "date",
                    "actual_inflation",
                    "forecast_inflation",
                    "error"
                ]
            ]

            st.dataframe(
                error_table.round(4),
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "Download Error Data",
                data=error_table.to_csv(index=False).encode("utf-8"),
                file_name="forecast_error_data.csv",
                mime="text/csv"
            )

            st.divider()

            st.subheader("Stored Ljung–Box Diagnostics")

            if not forecast_error_data.empty:

                sector_col = find_column(forecast_error_data, "sector")
                model_col = find_column(forecast_error_data, "model")

                p6_col = find_column(forecast_error_data, "Ljung_Box_p_6")
                p12_col = find_column(forecast_error_data, "Ljung_Box_p_12")

                if all([sector_col, model_col, p6_col, p12_col]):

                    stored = forecast_error_data.copy()

                    stored[sector_col] = (
                        stored[sector_col].astype(str).str.title()
                    )

                    match = stored[
                        (stored[sector_col] == diagnostic_sector)
                        & (
                            stored[model_col].astype(str).str.lower()
                            == diagnostic_model.lower()
                        )
                    ]

                    if not match.empty:

                        result = match.iloc[0]

                        c1, c2 = st.columns(2)

                        c1.metric("Ljung–Box p (6)", f"{result[p6_col]:.6f}")
                        c2.metric("Ljung–Box p (12)", f"{result[p12_col]:.6f}")

                    else:
                        st.warning(
                            "No stored Ljung–Box result for this model. "
                            "Only previously tested model combinations "
                            "have stored p-values."
                        )

                else:
                    st.warning("Expected Ljung–Box columns are missing.")

            else:
                st.warning("Forecast diagnostics CSV is unavailable.")


# ==========================================================
# PAGE 7: ECONOMIC RISK MONITORING
# ==========================================================

elif page == "Economic Risk Monitoring":

    st.header("Economic Risk Monitoring")

    st.write(
        "Monitor historical food inflation variability, robust "
        "anomaly episodes and systemic shock patterns across "
        "rural and urban Uttar Pradesh."
    )

    st.caption(
        "Risk indicators are historical monitoring measures, "
        "not forecasts of future crises."
    )

    st.divider()

    # ------------------------------------------------------
    # 1. VOLATILITY OVERVIEW
    # ------------------------------------------------------

    st.subheader("1. Food Inflation Volatility")

    risk_volatility = volatility.copy()

    if sector != "Both":
        risk_volatility = risk_volatility[
            risk_volatility["sector"] == sector
        ]

    c1, c2 = st.columns(2)

    for col, sector_name in [
        (c1, "Rural"),
        (c2, "Urban")
    ]:

        sector_vol = volatility[
            volatility["sector"] == sector_name
        ]

        col.metric(
            f"{sector_name} Average Subgroup Volatility",
            f"{sector_vol['inflation_std'].mean():.2f}"
        )

        col.caption(
            "Mean of subgroup inflation standard deviations."
        )

    fig = px.bar(
        risk_volatility,
        x="subgroup",
        y="inflation_std",
        color="sector",
        barmode="group",
        title="Inflation Standard Deviation by Food Subgroup",
        labels={
            "subgroup": "Food Subgroup",
            "inflation_std": "Inflation Standard Deviation",
            "sector": "Sector"
        }
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Volatility Ranking")

    volatility_ranking = risk_volatility.sort_values(
        "inflation_std",
        ascending=False
    )

    st.dataframe(
        volatility_ranking.round(3),
        width="stretch",
        hide_index=True
    )

    st.info(
        "Higher standard deviation indicates greater historical "
        "variability. It is not a direct measure of the probability "
        "of a future price shock."
    )

    st.divider()

    # ------------------------------------------------------
    # 2. SHOCK EPISODE MONITORING
    # ------------------------------------------------------

    st.subheader("2. Robust Shock Episode Monitoring")

    risk_shocks = shocks.copy()

    risk_shocks["episode_start"] = pd.to_datetime(
        risk_shocks["episode_start"],
        errors="coerce"
    )

    risk_shocks = risk_shocks[
        risk_shocks["episode_start"].between(
            pd.Timestamp(start_date),
            pd.Timestamp(end_date)
        )
    ]

    if sector != "Both":
        risk_shocks = risk_shocks[
            risk_shocks["sector"] == sector
        ]

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Episodes", len(risk_shocks))

    c2.metric(
        "Positive Episodes",
        int((risk_shocks["direction"] == "Positive").sum())
    )

    c3.metric(
        "Negative Episodes",
        int((risk_shocks["direction"] == "Negative").sum())
    )

    if not risk_shocks.empty:

        direction_data = (
            risk_shocks.groupby(["sector", "direction"])
            .size()
            .reset_index(name="episode_count")
        )

        fig = px.bar(
            direction_data,
            x="sector",
            y="episode_count",
            color="direction",
            barmode="group",
            title="Positive and Negative Shock Episodes"
        )

        st.plotly_chart(fig, width="stretch")

        st.subheader("Shock Episode Details")

        st.dataframe(
            risk_shocks.sort_values(
                "maximum_absolute_modified_z",
                ascending=False
            ),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Shock Episode Records",
            data=risk_shocks.to_csv(index=False).encode("utf-8"),
            file_name="filtered_robust_shock_episodes.csv",
            mime="text/csv"
        )

    else:
        st.info("No shock episodes in the selected filters.")

    st.divider()

    # ------------------------------------------------------
    # 3. SYSTEMIC SHOCK MONITORING
    # ------------------------------------------------------

    st.subheader("3. Monthly Systemic Food Shock Monitoring")

    if systemic_data.empty:

        st.warning("Monthly systemic shock dataset is unavailable.")

    else:

        systemic = systemic_data.copy()

        systemic["date"] = pd.to_datetime(
            systemic["date"],
            errors="coerce"
        )

        systemic = systemic[
            systemic["date"].between(
                pd.Timestamp(start_date),
                pd.Timestamp(end_date)
            )
        ]

        if sector != "Both":
            systemic = systemic[
                systemic["sector"] == sector
            ]

        systemic_months = systemic[
            systemic["is_systemic"].astype(str).str.lower().isin(
                ["true", "1"]
            )
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Months Monitored",
            systemic["date"].nunique()
        )

        c2.metric(
            "Systemic Sector-Months",
            len(systemic_months)
        )

        c3.metric(
            "Shock Events",
            int(systemic_months["shock_events"].sum())
            if not systemic_months.empty else 0
        )

        fig = px.line(
            systemic,
            x="date",
            y="affected_subgroups",
            color="sector",
            markers=True,
            title="Monthly Number of Affected Food Subgroups"
        )

        st.plotly_chart(fig, width="stretch")

        st.subheader("Systemic Shock Months")

        st.dataframe(
            systemic_months.sort_values("date"),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Monthly Systemic Shock Data",
            data=systemic.to_csv(index=False).encode("utf-8"),
            file_name="filtered_monthly_systemic_shocks.csv",
            mime="text/csv"
        )

    st.caption(
        "The systemic shock indicator is exploratory and uses "
        "the threshold of at least three affected subgroups "
        "within a sector-month."
    )

    st.divider()

    # ------------------------------------------------------
    # 4. RURAL-URBAN SHOCK COINCIDENCE
    # ------------------------------------------------------

    st.subheader("4. Rural–Urban Systemic Shock Coincidence")

    if coincidence_data.empty:

        st.warning("Rural–urban coincidence data unavailable.")

    else:

        coincidence = coincidence_data.copy()

        coincidence["date"] = pd.to_datetime(
            coincidence["date"],
            errors="coerce"
        )

        coincidence = coincidence[
            coincidence["date"].between(
                pd.Timestamp(start_date),
                pd.Timestamp(end_date)
            )
        ]

        if sector == "Rural":
            coincidence = coincidence[
                coincidence["rural_systemic"].astype(str).str.lower()
                .isin(["true", "1"])
            ]

        elif sector == "Urban":
            coincidence = coincidence[
                coincidence["urban_systemic"].astype(str).str.lower()
                .isin(["true", "1"])
            ]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Both Sectors Systemic",
            int(
                coincidence["both_systemic"].astype(str).str.lower()
                .isin(["true", "1"]).sum()
            )
        )

        c2.metric(
            "Rural Only",
            int(
                coincidence["rural_only_systemic"].astype(str).str.lower()
                .isin(["true", "1"]).sum()
            )
        )

        c3.metric(
            "Urban Only",
            int(
                coincidence["urban_only_systemic"].astype(str).str.lower()
                .isin(["true", "1"]).sum()
            )
        )

        st.subheader("Coincidence Records")

        st.dataframe(
            coincidence,
            width="stretch",
            hide_index=True
        )

    st.divider()

    # ------------------------------------------------------
    # 5. SUBGROUP RISK SUMMARY
    # ------------------------------------------------------

    st.subheader("5. Food Subgroup Risk Summary")

    if not shock_summary_data.empty:

        risk_summary = shock_summary_data.copy()

        if sector != "Both":
            risk_summary = risk_summary[
                risk_summary["sector"] == sector
            ]

        risk_summary = risk_summary.merge(
            volatility[
                ["sector", "subgroup", "inflation_std"]
            ],
            on=["sector", "subgroup"],
            how="left"
        )

        risk_summary = risk_summary.sort_values(
            ["inflation_std", "episode_count"],
            ascending=False
        )

        st.dataframe(
            risk_summary.round(3),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Download Subgroup Risk Summary",
            data=risk_summary.to_csv(index=False).encode("utf-8"),
            file_name="food_subgroup_risk_summary.csv",
            mime="text/csv"
        )

    else:

        st.warning("Shock summary dataset is unavailable.")

    st.info(
        "The subgroup risk summary combines historical volatility "
        "and detected episode counts. It is a descriptive screening "
        "tool, not a calibrated probability-based risk score."
    )


# ==========================================================
# FOOTER
# ==========================================================

st.divider()

st.caption(
    "UP PricePulse AI | Economics × Data Science × AI/ML"
)

st.caption(
    "Research Prototype | Historical Dataset: 2015–2025"
)
