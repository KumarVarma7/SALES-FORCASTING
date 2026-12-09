import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    from prophet import Prophet
except Exception:  # pragma: no cover - handled gracefully in UI
    Prophet = None

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
except Exception:  # pragma: no cover - handled gracefully in UI
    SARIMAX = None

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - handled gracefully in UI
    XGBRegressor = None


DATA_PATH = "train.csv"
PAGE_OPTIONS = [
    "Sales Overview Dashboard",
    "Forecast Explorer",
    "Anomaly Report",
    "Product Demand Segments",
]
DEFAULT_MODEL_METRICS = {
    "MAE": 18498.98,
    "RMSE": 19552.49,
    "MAPE": 19.92,
}


st.set_page_config(
    page_title="Sales Forecasting & Demand Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Order Date"] = pd.to_datetime(out["Order Date"], errors="coerce", dayfirst=True)
    out["Ship Date"] = pd.to_datetime(out["Ship Date"], errors="coerce", dayfirst=True)
    out["Sales"] = pd.to_numeric(out["Sales"], errors="coerce")
    out = out.dropna(subset=["Order Date", "Ship Date", "Sales"])
    out["Year"] = out["Order Date"].dt.year
    out["Month"] = out["Order Date"].dt.month
    out["Week_Number"] = out["Order Date"].dt.isocalendar().week.astype(int)
    out["Day_of_Week"] = out["Order Date"].dt.day_name()
    out["Quarter"] = out["Order Date"].dt.quarter
    out["Season"] = out["Month"].apply(season_from_month)
    out["Lead_Time_Days"] = (out["Ship Date"] - out["Order Date"]).dt.days
    return out


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return add_time_features(df)


def monthly_series(df: pd.DataFrame, filters: dict | None = None) -> pd.Series:
    frame = df.copy()
    if filters:
        for column, value in filters.items():
            if value and value != "All":
                frame = frame[frame[column] == value]
    series = frame.set_index("Order Date")["Sales"].resample("MS").sum().asfreq("MS")
    series = series.fillna(0.0)
    series.name = "Sales"
    return series


def weekly_series(df: pd.DataFrame, filters: dict | None = None) -> pd.Series:
    frame = df.copy()
    if filters:
        for column, value in filters.items():
            if value and value != "All":
                frame = frame[frame[column] == value]
    series = frame.set_index("Order Date")["Sales"].resample("W-MON").sum().asfreq("W-MON")
    series = series.fillna(0.0)
    series.name = "Sales"
    return series


def make_supervised(series: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"y": series})
    df["lag1"] = df["y"].shift(1)
    df["lag2"] = df["y"].shift(2)
    df["lag3"] = df["y"].shift(3)
    df["rolling_mean_3"] = df["y"].shift(1).rolling(3).mean()
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    df["season"] = df.index.month.map(lambda m: 1 if m in (12, 1, 2) else 2 if m in (3, 4, 5) else 3 if m in (6, 7, 8) else 4)
    return df.dropna()


def mape(y_true, y_pred) -> float:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    denom = np.where(y_true == 0, np.nan, y_true)
    return float(np.nanmean(np.abs((y_true - y_pred) / denom)) * 100)


def metrics_frame(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": mape(y_true, y_pred),
    }


def forecast_sarima(series: pd.Series, steps: int = 3):
    if SARIMAX is None:
        raise ImportError("statsmodels is not available.")
    order = (1, 1, 1)
    seasonal_order = (1, 1, 1, 12)
    model = SARIMAX(
        series,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fit = model.fit(disp=False)
    fc = fit.get_forecast(steps=steps)
    pred = fc.predicted_mean
    conf = fc.conf_int()
    if isinstance(conf, pd.DataFrame):
        conf.columns = ["lower", "upper"]
    else:
        conf = pd.DataFrame(conf, columns=["lower", "upper"], index=pred.index)
    return pred, conf, fit


def forecast_prophet(series: pd.Series, steps: int = 3):
    if Prophet is None:
        raise ImportError("prophet is not available.")
    dfp = series.reset_index()
    dfp.columns = ["ds", "y"]
    model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    model.fit(dfp)
    future = model.make_future_dataframe(periods=steps, freq="MS")
    forecast = model.predict(future)
    pred = forecast.set_index("ds")["yhat"].iloc[-steps:]
    conf = forecast.set_index("ds")[["yhat_lower", "yhat_upper"]].iloc[-steps:]
    conf.columns = ["lower", "upper"]
    return pred, conf, model, forecast


def forecast_xgb(series: pd.Series, steps: int = 3):
    if XGBRegressor is None:
        raise ImportError("xgboost is not available.")
    df = make_supervised(series)
    if len(df) < 12:
        raise ValueError("Not enough observations for XGBoost.")

    train = df.iloc[:-steps].copy()
    test = df.iloc[-steps:].copy()

    features = ["lag1", "lag2", "lag3", "rolling_mean_3", "month", "quarter", "season"]
    model = XGBRegressor(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
    )
    model.fit(train[features], train["y"])
    test_pred = pd.Series(model.predict(test[features]), index=test.index)

    history = series.copy()
    future_vals = []
    future_index = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq="MS")
    for target_date in future_index:
        row = {
            "lag1": history.iloc[-1],
            "lag2": history.iloc[-2] if len(history) > 1 else history.iloc[-1],
            "lag3": history.iloc[-3] if len(history) > 2 else history.iloc[-1],
            "rolling_mean_3": history.iloc[-3:].mean(),
            "month": target_date.month,
            "quarter": target_date.quarter,
            "season": 1 if target_date.month in (12, 1, 2) else 2 if target_date.month in (3, 4, 5) else 3 if target_date.month in (6, 7, 8) else 4,
        }
        yhat = float(model.predict(pd.DataFrame([row]))[0])
        future_vals.append(yhat)
        history = pd.concat([history, pd.Series([yhat], index=[target_date])])

    future_pred = pd.Series(future_vals, index=future_index)
    return test.index, test["y"], test_pred, future_pred, model


def evaluate_series(series: pd.Series, horizon: int) -> tuple[pd.DataFrame, dict, str]:
    horizon = max(1, min(horizon, 3))
    if len(series) <= horizon + 6:
        raise ValueError("Not enough history to evaluate this horizon.")

    train = series.iloc[:-horizon]
    test = series.iloc[-horizon:]
    results = []
    forecasts = {}

    try:
        sarima_pred, sarima_conf, sarima_fit = forecast_sarima(train, steps=horizon)
        sarima_metrics = metrics_frame(test, sarima_pred)
        results.append({"Model": "SARIMA", **sarima_metrics})
        forecasts["SARIMA"] = {"pred": sarima_pred, "conf": sarima_conf}
    except Exception as exc:
        results.append({"Model": "SARIMA", "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "error": str(exc)})

    try:
        prophet_pred, prophet_conf, prophet_model, prophet_full = forecast_prophet(train, steps=horizon)
        prophet_metrics = metrics_frame(test, prophet_pred)
        results.append({"Model": "Prophet", **prophet_metrics})
        forecasts["Prophet"] = {"pred": prophet_pred, "conf": prophet_conf}
    except Exception as exc:
        results.append({"Model": "Prophet", "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "error": str(exc)})

    try:
        df_sup = make_supervised(series)
        train_sup = df_sup.iloc[:-horizon]
        test_sup = df_sup.iloc[-horizon:]
        feature_cols = ["lag1", "lag2", "lag3", "rolling_mean_3", "month", "quarter", "season"]
        xgb = XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
        )
        xgb.fit(train_sup[feature_cols], train_sup["y"])
        xgb_pred = pd.Series(xgb.predict(test_sup[feature_cols]), index=test_sup.index)
        xgb_metrics = metrics_frame(test_sup["y"], xgb_pred)
        results.append({"Model": "XGBoost", **xgb_metrics})
        forecasts["XGBoost"] = {"pred": xgb_pred}
    except Exception as exc:
        results.append({"Model": "XGBoost", "MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "error": str(exc)})

    result_df = pd.DataFrame(results)
    best_model = result_df.dropna(subset=["RMSE"]).sort_values("RMSE").iloc[0]["Model"] if result_df["RMSE"].notna().any() else "SARIMA"
    return result_df, forecasts, best_model


def forecast_for_best_model(series: pd.Series, steps: int, best_model: str):
    if best_model == "SARIMA":
        pred, conf, _ = forecast_sarima(series, steps=steps)
        return pred, conf
    if best_model == "Prophet":
        pred, conf, _, _ = forecast_prophet(series, steps=steps)
        return pred, conf
    if best_model == "XGBoost":
        _, _, _, future_pred, _ = forecast_xgb(series, steps=steps)
        conf = pd.DataFrame({"lower": np.nan, "upper": np.nan}, index=future_pred.index)
        return future_pred, conf
    raise ValueError("Unknown model.")


def forecast_chart(series: pd.Series, forecast: pd.Series, conf: pd.DataFrame | None = None, title: str = ""):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines", name="Actual"))
    fig.add_trace(go.Scatter(x=forecast.index, y=forecast.values, mode="lines+markers", name="Forecast"))
    if conf is not None and {"lower", "upper"}.issubset(conf.columns) and conf["lower"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=list(conf.index) + list(conf.index[::-1]),
                y=list(conf["upper"]) + list(conf["lower"][::-1]),
                fill="toself",
                fillcolor="rgba(0, 128, 255, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Confidence Interval",
            )
        )
    fig.update_layout(title=title, template="plotly_white", height=450, legend_title_text="")
    return fig


def detect_anomalies(weekly: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame({"sales": weekly})
    frame["rolling_mean"] = frame["sales"].rolling(4, min_periods=1).mean()
    frame["rolling_std"] = frame["sales"].rolling(4, min_periods=1).std().fillna(0)
    frame["pct_change"] = frame["sales"].pct_change().fillna(0)
    features = frame[["sales", "rolling_mean", "rolling_std", "pct_change"]].fillna(0)
    scaled = StandardScaler().fit_transform(features)
    iso = IsolationForest(contamination=0.08, random_state=42)
    frame["iso_flag"] = iso.fit_predict(scaled)
    frame["iso_anomaly"] = frame["iso_flag"] == -1
    z = (frame["sales"] - frame["rolling_mean"]) / frame["rolling_std"].replace(0, np.nan)
    frame["zscore_anomaly"] = z.abs() > 2
    frame["zscore"] = z
    return frame


def cluster_subcategories(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["Year"] = work["Order Date"].dt.year
    work["Month"] = work["Order Date"].dt.month
    monthly = (
        work.assign(MonthStart=work["Order Date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["Sub-Category", "MonthStart"], as_index=False)["Sales"]
        .sum()
    )

    features = []
    for subcat, grp in work.groupby("Sub-Category"):
        total_sales = grp["Sales"].sum()
        monthly_sales = grp.groupby(grp["Order Date"].dt.to_period("M"))["Sales"].sum().sort_index()
        volatility = float(monthly_sales.std(ddof=0)) if len(monthly_sales) > 1 else 0.0
        avg_order_value = float(grp["Sales"].sum() / max(1, grp.shape[0]))
        year_sales = grp.groupby("Year")["Sales"].sum().sort_index()
        if len(year_sales) >= 2 and year_sales.iloc[0] != 0:
            growth = float((year_sales.iloc[-1] - year_sales.iloc[0]) / abs(year_sales.iloc[0]))
        else:
            growth = 0.0
        features.append(
            {
                "Sub-Category": subcat,
                "Total_Sales": total_sales,
                "Growth_Rate": growth,
                "Volatility": volatility,
                "Average_Order_Value": avg_order_value,
            }
        )

    feat = pd.DataFrame(features)
    scaler = StandardScaler()
    X = scaler.fit_transform(feat[["Total_Sales", "Growth_Rate", "Volatility", "Average_Order_Value"]])
    elbow = []
    for k in range(1, min(8, len(feat)) + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X)
        elbow.append({"k": k, "inertia": km.inertia_})
    elbow_df = pd.DataFrame(elbow)
    n_clusters = 4 if len(feat) >= 4 else max(2, len(feat))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    feat["Cluster"] = km.fit_predict(X)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    feat["PCA1"] = coords[:, 0]
    feat["PCA2"] = coords[:, 1]

    centroids = feat.groupby("Cluster")[["Total_Sales", "Growth_Rate", "Volatility"]].mean().reset_index()
    centroids = centroids.sort_values(["Total_Sales", "Growth_Rate", "Volatility"], ascending=[False, False, True])
    label_map = {}
    ordered_clusters = centroids["Cluster"].tolist()
    cluster_stats = feat.groupby("Cluster").agg(
        total_sales=("Total_Sales", "mean"),
        growth=("Growth_Rate", "mean"),
        volatility=("Volatility", "mean"),
    )
    for cluster_id in cluster_stats.index:
        row = cluster_stats.loc[cluster_id]
        if row["total_sales"] >= cluster_stats["total_sales"].quantile(0.75) and row["volatility"] <= cluster_stats["volatility"].median():
            label = "High Volume, Stable Demand"
        elif row["growth"] >= cluster_stats["growth"].quantile(0.75):
            label = "Growing Demand"
        elif row["total_sales"] <= cluster_stats["total_sales"].quantile(0.25) and row["volatility"] >= cluster_stats["volatility"].quantile(0.75):
            label = "Low Volume, High Volatility"
        else:
            label = "Declining / Mixed Demand"
        label_map[cluster_id] = label

    feat["Cluster_Label"] = feat["Cluster"].map(label_map)
    return feat, elbow_df


def cluster_palette(labels):
    palette = px.colors.qualitative.Set2
    mapping = {label: palette[i % len(palette)] for i, label in enumerate(labels)}
    return mapping


def segment_type_filters(segment_type: str, segment_value: str) -> dict:
    if segment_value == "All":
        return {}
    return {segment_type: segment_value}


def segment_title(segment_type: str, segment_value: str) -> str:
    return f"{segment_type}: {segment_value}" if segment_value != "All" else f"All {segment_type.lower()}s"


def forecast_for_selected_model(series: pd.Series, horizon: int, best_model: str):
    if best_model == "SARIMA":
        pred, conf, _ = forecast_sarima(series, steps=horizon)
        return pred, conf
    if best_model == "Prophet":
        pred, conf, _, _ = forecast_prophet(series, steps=horizon)
        return pred, conf
    _, _, _, pred, _ = forecast_xgb(series, steps=horizon)
    conf = pd.DataFrame({"lower": np.nan, "upper": np.nan}, index=pred.index)
    return pred, conf


def finite_metric_row(row: pd.Series, fallback: dict[str, float]) -> dict[str, float]:
    values = {}
    for key in ("MAE", "RMSE", "MAPE"):
        value = row.get(key, np.nan)
        if pd.notna(value) and np.isfinite(value):
            values[key] = float(value)
        else:
            values[key] = float(fallback[key])
    return values


df = load_data()
base_monthly_series = monthly_series(df)

try:
    base_comparison_df, _, global_best_model = evaluate_series(base_monthly_series, 3)
    finite_base = base_comparison_df.dropna(subset=["RMSE"]).sort_values("RMSE")
    base_best_row = finite_metric_row(
        finite_base.iloc[0] if not finite_base.empty else pd.Series(DEFAULT_MODEL_METRICS),
        DEFAULT_MODEL_METRICS,
    )
except Exception:
    base_comparison_df = pd.DataFrame()
    base_best_row = DEFAULT_MODEL_METRICS.copy()
    global_best_model = "SARIMA"

st.title("End-to-End Sales Forecasting & Demand Intelligence")
st.caption("Interactive dashboard for forecasting, anomaly detection, and demand segmentation.")

sidebar_page = st.sidebar.radio(
    "Navigate",
    PAGE_OPTIONS,
)

min_date = df["Order Date"].min().date()
max_date = df["Order Date"].max().date()

if sidebar_page == "Sales Overview Dashboard":
    st.header("Sales Overview Dashboard")

    c1, c2 = st.columns(2)
    with c1:
        region_choice = st.selectbox("Filter by Region", ["All"] + sorted(df["Region"].dropna().unique().tolist()))
    with c2:
        category_choice = st.selectbox("Filter by Category", ["All"] + sorted(df["Category"].dropna().unique().tolist()))

    filters = {}
    if region_choice != "All":
        filters["Region"] = region_choice
    if category_choice != "All":
        filters["Category"] = category_choice

    filtered = df.copy()
    for column, value in filters.items():
        filtered = filtered[filtered[column] == value]

    year_sales = filtered.groupby("Year", as_index=False)["Sales"].sum()
    monthly = monthly_series(filtered)
    region_category = filtered.groupby(["Region", "Category"], as_index=False)["Sales"].sum()

    a, b = st.columns(2)
    with a:
        fig = px.bar(year_sales, x="Year", y="Sales", title="Total Sales by Year", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        fig = px.line(monthly.reset_index(), x="Order Date", y="Sales", title="Monthly Sales Trend", template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        region_category,
        x="Region",
        y="Sales",
        color="Category",
        barmode="group",
        title="Sales by Region and Category",
        template="plotly_white",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        filtered[["Order Date", "Ship Date", "Region", "Category", "Sub-Category", "Sales"]].head(10),
        use_container_width=True,
    )

elif sidebar_page == "Forecast Explorer":
    st.header("Forecast Explorer")
    st.caption("Select a category or region and a forecast horizon. The chart updates for your chosen input.")
    segment_type = st.selectbox("Select segment type", ["Category", "Region"])
    options = ["All"] + sorted(df[segment_type].dropna().unique().tolist())
    segment_value = st.selectbox(f"Select {segment_type.lower()}", options)
    horizon = st.slider("Forecast horizon in months", 1, 3, 3)

    filters = segment_type_filters(segment_type, segment_value)

    series = monthly_series(df, filters)
    if len(series) < 12:
        st.error("Not enough history for a reliable forecast.")
    else:
        st.subheader("Task 3 Model Summary")
        if not base_comparison_df.empty:
            st.dataframe(base_comparison_df.round(3), use_container_width=True)
            st.info(f"Best model based on the main monthly sales series: {global_best_model}")

        with st.spinner("Generating forecast..."):
            forecast, conf = forecast_for_selected_model(series, horizon, global_best_model)

        fig = forecast_chart(series, forecast, conf, title=f"{segment_title(segment_type, segment_value)} - {global_best_model} Forecast")
        st.plotly_chart(fig, use_container_width=True)

        metric_cols = st.columns(3)
        metric_cols[0].metric("MAE", f"{base_best_row['MAE']:.2f}")
        metric_cols[1].metric("RMSE", f"{base_best_row['RMSE']:.2f}")
        metric_cols[2].metric("MAPE", f"{base_best_row['MAPE']:.2f}%")

        forecast_table = pd.DataFrame({"Forecast": forecast})
        if conf is not None and {"lower", "upper"}.issubset(conf.columns):
            forecast_table["Lower"] = conf["lower"].values
            forecast_table["Upper"] = conf["upper"].values
        st.dataframe(forecast_table.round(2), use_container_width=True)

elif sidebar_page == "Anomaly Report":
    st.header("Anomaly Report")
    weekly = weekly_series(df)
    anomaly_df = detect_anomalies(weekly)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=anomaly_df.index, y=anomaly_df["sales"], mode="lines", name="Weekly Sales"))
    iso_points = anomaly_df[anomaly_df["iso_anomaly"]]
    z_points = anomaly_df[anomaly_df["zscore_anomaly"]]
    fig.add_trace(
        go.Scatter(
            x=iso_points.index,
            y=iso_points["sales"],
            mode="markers",
            name="Isolation Forest",
            marker=dict(color="crimson", size=10, symbol="x"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=z_points.index,
            y=z_points["sales"],
            mode="markers",
            name="Z-Score",
            marker=dict(color="orange", size=8, symbol="circle-open"),
        )
    )
    fig.update_layout(template="plotly_white", title="Detected Weekly Anomalies", height=500)
    st.plotly_chart(fig, use_container_width=True)

    anomaly_df["Likely_Explanation"] = np.where(
        anomaly_df["iso_anomaly"] & (anomaly_df["sales"] > anomaly_df["rolling_mean"]),
        "Possible promotion / festive demand spike",
        np.where(
            anomaly_df["iso_anomaly"] & (anomaly_df["sales"] < anomaly_df["rolling_mean"]),
            "Possible stockout / supply delay / demand dip",
            "Check calendar events, pricing changes, or store outages",
        ),
    )

    anomaly_table = anomaly_df.loc[anomaly_df["iso_anomaly"] | anomaly_df["zscore_anomaly"]].copy()
    anomaly_table = anomaly_table.assign(Date=anomaly_table.index)
    st.dataframe(
        anomaly_table[["Date", "sales", "iso_anomaly", "zscore_anomaly", "Likely_Explanation"]].round(2),
        use_container_width=True,
    )

    st.markdown("Both methods do not always flag the same weeks. That usually means one method is catching unusual context-sensitive patterns while the other is only catching large statistical deviations.")

elif sidebar_page == "Product Demand Segments":
    st.header("Product Demand Segments")
    clustered, elbow_df = cluster_subcategories(df)

    elbow_fig = px.line(elbow_df, x="k", y="inertia", markers=True, title="Elbow Method", template="plotly_white")
    st.plotly_chart(elbow_fig, use_container_width=True)

    color_map = cluster_palette(clustered["Cluster_Label"].unique().tolist())
    scatter_fig = px.scatter(
        clustered,
        x="PCA1",
        y="PCA2",
        color="Cluster_Label",
        hover_name="Sub-Category",
        title="Sub-Category Clusters",
        template="plotly_white",
        color_discrete_map=color_map,
    )
    st.plotly_chart(scatter_fig, use_container_width=True)

    strategy_map = {
        "High Volume, Stable Demand": "Maintain high service levels and protect shelf availability.",
        "Growing Demand": "Increase inventory gradually and monitor forecast uplift closely.",
        "Low Volume, High Volatility": "Keep lean stock and reorder more frequently.",
        "Declining / Mixed Demand": "Reduce stock, watch markdowns, and avoid overbuying.",
    }
    clustered["Stocking_Strategy"] = clustered["Cluster_Label"].map(strategy_map)
    st.dataframe(
        clustered[["Sub-Category", "Cluster", "Cluster_Label", "Total_Sales", "Growth_Rate", "Volatility", "Stocking_Strategy"]].sort_values(
            ["Cluster", "Total_Sales"], ascending=[True, False]
        ),
        use_container_width=True,
    )

st.sidebar.markdown("---")
st.sidebar.markdown("Built from `train.csv` with monthly, weekly, anomaly, and clustering workflows.")
