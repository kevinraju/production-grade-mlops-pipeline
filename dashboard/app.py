
"""Telecom Churn Intelligence Platform.

Customer-level predictions are served by the existing FastAPI deployment.
Historical churn analytics use the dataset's actual target labels.
"""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import streamlit as st


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "telecom_churn_cleaned.csv"
)

MONITORING_DIR = PROJECT_ROOT / "reports" / "monitoring"
AUTOMATION_DIR = MONITORING_DIR / "automation_logs"
EVIDENTLY_DIR = PROJECT_ROOT / "reports" / "evidently"

API_URL = os.getenv(
    "CHURN_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

API_TIMEOUT = 60

ID_COLUMN = "Customer_ID"
TARGET_COLUMN = "churn"

# Business-facing risk bands, independent of the model's
# binary classification threshold.
LOW_RISK_LIMIT = 0.30
HIGH_RISK_LIMIT = 0.60


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="Churn Intelligence | Telecom",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    @import url(
      'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap'
    );

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                circle at 85% 0%,
                rgba(91, 75, 180, 0.14),
                transparent 28%
            ),
            #0b1020;
        color: #eef2ff;
    }

    [data-testid="stSidebar"] {
        background: #10172a;
        border-right: 1px solid #26304a;
    }

    [data-testid="stSidebar"] * {
        color: #dce4f8;
    }

    .hero {
        padding: 26px 30px;
        border-radius: 18px;
        background: linear-gradient(
            115deg,
            #171f3b,
            #252354 65%,
            #34306e
        );
        border: 1px solid #3b3b78;
        margin-bottom: 22px;
    }

    .hero-eyebrow {
        color: #a8a9ff;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .hero-title {
        color: #ffffff;
        font-size: 30px;
        font-weight: 800;
        margin: 8px 0 5px 0;
    }

    .hero-subtitle {
        color: #c4c9e8;
        font-size: 14px;
    }

    .panel {
        background: #141d32;
        border: 1px solid #283550;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 12px;
    }

    .panel-label {
        color: #9ba9c7;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 700;
    }

    .panel-value {
        color: #f5f7ff;
        font-size: 25px;
        font-weight: 800;
        margin-top: 7px;
    }

    .muted {
        color: #9ba9c7;
        font-size: 12px;
    }

    .risk-low {
        background: #123b35;
        border: 1px solid #247c67;
        color: #79e3c1;
        padding: 8px 13px;
        border-radius: 9px;
        font-weight: 800;
        display: inline-block;
    }

    .risk-medium {
        background: #45351a;
        border: 1px solid #92702e;
        color: #ffd37a;
        padding: 8px 13px;
        border-radius: 9px;
        font-weight: 800;
        display: inline-block;
    }

    .risk-high {
        background: #451f31;
        border: 1px solid #a34468;
        color: #ff9cbd;
        padding: 8px 13px;
        border-radius: 9px;
        font-weight: 800;
        display: inline-block;
    }

    div[data-testid="stMetric"] {
        background: #141d32;
        border: 1px solid #283550;
        padding: 15px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #aab6d1;
    }

    div[data-testid="stMetricValue"] {
        color: #f4f6ff;
    }

    h1, h2, h3 {
        color: #f2f4ff;
    }

    .stButton > button {
        background: linear-gradient(90deg, #6559d9, #8874ef);
        color: white;
        border: 0;
        border-radius: 9px;
        font-weight: 700;
        min-height: 42px;
    }

    .stButton > button:hover {
        border: 1px solid #b2a8ff;
        color: white;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #283550;
        border-radius: 10px;
    }

    hr {
        border-color: #283550;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------

@st.cache_data(ttl=300)
def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {DATA_PATH}"
        )

    dataframe = pd.read_csv(DATA_PATH)

    required = {ID_COLUMN, TARGET_COLUMN}
    missing = required - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    return dataframe


def load_jsonl(path):
    records = []

    if not path.exists():
        return pd.DataFrame()

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    return pd.DataFrame(records)


def load_json(path):
    if not path.exists():
        return {}

    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}


def get_api_health():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as error:
        return None, str(error)


def get_monitoring_summary():
    try:
        response = requests.get(
            f"{API_URL}/monitoring/summary",
            timeout=10,
        )
        response.raise_for_status()
        return response.json(), None
    except requests.RequestException as error:
        return None, str(error)


def format_number(value, decimals=2):
    if pd.isna(value):
        return "Unavailable"

    return f"{value:,.{decimals}f}"


def get_risk(probability):
    if probability < LOW_RISK_LIMIT:
        return "LOW", "risk-low"

    if probability < HIGH_RISK_LIMIT:
        return "MEDIUM", "risk-medium"

    return "HIGH", "risk-high"


def find_customer(dataframe, customer_id):
    matches = dataframe[
        dataframe[ID_COLUMN].astype(str).str.strip()
        == str(customer_id).strip()
    ]

    if matches.empty:
        return None

    return matches.iloc[0]


def predict_customer(customer):
    """Send exactly the 98 model features to the existing API."""

    feature_row = pd.DataFrame([customer]).drop(
        columns=[ID_COLUMN, TARGET_COLUMN],
        errors="ignore",
    )

    if len(feature_row.columns) != 98:
        raise ValueError(
            f"Expected 98 model features, found {len(feature_row.columns)}."
        )

    # Convert NumPy/Pandas scalar values to JSON-compatible values.
    records = json.loads(
        feature_row.to_json(
            orient="records",
            date_format="iso",
        )
    )

    response = requests.post(
        f"{API_URL}/predict",
        json={"records": records},
        timeout=API_TIMEOUT,
    )

    if response.status_code != 200:
        try:
            detail = response.json()
        except ValueError:
            detail = response.text

        raise RuntimeError(
            f"Prediction API returned HTTP {response.status_code}: {detail}"
        )

    result = response.json()

    if not result.get("predictions"):
        raise RuntimeError("The API returned no prediction results.")

    return result


# ---------------------------------------------------------
# Automation log helpers
# ---------------------------------------------------------

def load_automation_logs():
    records = []

    if not AUTOMATION_DIR.exists():
        return pd.DataFrame()

    for path in AUTOMATION_DIR.glob("*.log"):
        try:
            content = path.read_text(
                encoding="utf-8",
                errors="replace",
            )

            def extract(pattern):
                match = re.search(
                    pattern,
                    content,
                    re.IGNORECASE,
                )
                return match.group(1).strip() if match else None

            records.append({
                "Job": path.stem,
                "File": path.name,
                "Status": extract(r"Status:\s*(SUCCESS|FAILED)"),
                "Exit Code": extract(r"Exit code:\s*(\d+)"),
                "Duration (seconds)": extract(
                    r"Duration seconds:\s*([\d.]+)"
                ),
                "Modified": datetime.fromtimestamp(
                    path.stat().st_mtime,
                    tz=timezone.utc,
                ),
            })

        except OSError:
            continue

    return pd.DataFrame(records)


# ---------------------------------------------------------
# Load application data
# ---------------------------------------------------------

try:
    df = load_dataset()
except Exception as error:
    st.error(f"Unable to load the customer dataset: {error}")
    st.stop()

api_health, api_error = get_api_health()


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------

with st.sidebar:
    st.markdown("## 📡 CHURN INTELLIGENCE")
    st.caption("TELECOM CUSTOMER ANALYTICS")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Customer Intelligence",
            "Churn Analytics",
            "Model Monitoring",
        ],
    )

    st.divider()

    st.markdown("### Deployment status")

    if api_health:
        st.success("Prediction API online")
        st.caption(
            f"Model: {api_health.get('model_name', 'Unknown')}"
        )
        st.caption(
            f"Version: {api_health.get('model_version', 'Unknown')}"
        )
    else:
        st.error("Prediction API unavailable")
        st.caption(api_error)

    st.divider()

    st.caption("DATASET")
    st.markdown(f"**{len(df):,} customers**")
    st.caption("98 model input features")


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="hero-eyebrow">
            CUSTOMER RETENTION ANALYTICS PLATFORM
        </div>
        <div class="hero-title">
            Telecom Churn Intelligence
        </div>
        <div class="hero-subtitle">
            Customer-level risk assessment, churn analytics,
            and production model monitoring.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# CUSTOMER INTELLIGENCE
# ---------------------------------------------------------

if page == "Customer Intelligence":

    st.header("Customer Intelligence")
    st.caption(
        "Search a customer and generate a prediction "
        "using the currently deployed model."
    )

    # Keep the customer list sourced from the same processed dataset
    # used by the dashboard's analytics and prediction workflow.
    customer_ids = (
        df[ID_COLUMN]
        .dropna()
        .astype(str)
        .str.strip()
        .drop_duplicates()
        .tolist()
    )

    left, right = st.columns([3, 1])

    with left:
        selection_method = st.radio(
            "Customer selection method",
            options=["Search customer list", "Enter ID manually"],
            horizontal=True,
        )

        if selection_method == "Search customer list":
            customer_search = st.selectbox(
                "Search or select a customer",
                options=customer_ids,
                index=None,
                placeholder="Type a Customer ID, e.g. 1000001",
                help=(
                    f"Search the available customer IDs from all "
                    f"{len(customer_ids):,} dataset records."
                ),
            )
        else:
            customer_search = st.text_input(
                "Customer ID",
                placeholder="Example: 1000001",
                help="Enter an exact Customer_ID from the dataset.",
            ).strip()

    with right:
        st.write("")
        st.write("")
        run_prediction = st.button(
            "Assess customer",
            type="primary",
            use_container_width=True,
        )

    if run_prediction:

        if not customer_search or not customer_search.strip():
            st.warning("Select or enter a Customer ID first.")

        elif not api_health:
            st.error(
                "The prediction API is unavailable. "
                "Start the existing API deployment and try again."
            )

        else:
            customer = find_customer(df, customer_search)

            if customer is None:
                st.error(
                    f"Customer ID {customer_search} was not found."
                )

            else:
                try:
                    with st.spinner(
                        "Sending customer features to the deployed model..."
                    ):
                        result = predict_customer(customer)

                    prediction = result["predictions"][0]
                    probability = float(
                        prediction["probability_churn"]
                    )
                    confidence = float(
                        prediction["confidence"]
                    )

                    risk, risk_class = get_risk(probability)

                    st.session_state["last_customer_assessment"] = {
                        "customer_id": str(customer[ID_COLUMN]),
                        "prediction": prediction,
                        "probability": probability,
                        "confidence": confidence,
                        "risk": risk,
                        "risk_class": risk_class,
                        "model_name": result.get("model_name"),
                        "model_version": result.get("model_version"),
                        "assessed_at": datetime.now(timezone.utc),
                        "customer": customer.to_dict(),
                    }

                except Exception as error:
                    st.error(f"Prediction failed: {error}")

    assessment = st.session_state.get(
        "last_customer_assessment"
    )

    if assessment:

        st.divider()

        st.subheader(
            f"Assessment — Customer {assessment['customer_id']}"
        )

        prediction = assessment["prediction"]
        probability = assessment["probability"]

        result_col, risk_col, confidence_col = st.columns(3)

        with result_col:
            st.metric(
                "Model prediction",
                prediction["prediction"],
            )

        with risk_col:
            st.markdown("**Business risk band**")
            st.markdown(
                f'<span class="{assessment["risk_class"]}">'
                f'{assessment["risk"]} RISK'
                f'</span>',
                unsafe_allow_html=True,
            )

        with confidence_col:
            st.metric(
                "Model confidence",
                f"{assessment['confidence']:.2%}",
            )

        st.markdown("### Churn probability")

        st.progress(
            max(0.0, min(1.0, probability))
        )

        st.markdown(
            f"**{probability:.2%}** estimated probability of churn"
        )

        st.caption(
            "Risk bands are dashboard business categories: "
            "Low below 30%, Medium from 30% to below 60%, "
            "High at 60% or above. They do not change the model prediction."
        )

        st.divider()

        st.subheader("Customer profile")

        customer = assessment["customer"]

        profile_fields = [
            ("months", "Tenure (months)"),
            ("totmrc_Mean", "Monthly recurring charge"),
            ("rev_Mean", "Average revenue"),
            ("mou_Mean", "Average monthly usage"),
            ("totmou", "Total usage"),
            ("eqpdays", "Equipment age (days)"),
            ("phones", "Number of phones"),
            ("models", "Number of models"),
            ("income", "Income category"),
            ("area", "Area"),
            ("marital", "Marital category"),
            ("creditcd", "Credit card indicator"),
        ]

        available_fields = [
            (key, label)
            for key, label in profile_fields
            if key in customer
        ]

        profile_columns = st.columns(3)

        for index, (key, label) in enumerate(available_fields):
            value = customer.get(key)

            if pd.isna(value):
                display_value = "Unavailable"
            else:
                display_value = str(value)

            with profile_columns[index % 3]:
                st.markdown(
                    f"""
                    <div class="panel">
                        <div class="panel-label">{label}</div>
                        <div class="panel-value">
                            {display_value}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.divider()

        st.subheader("Historical customer outcome")

        actual_churn = customer.get(TARGET_COLUMN)

        if pd.notna(actual_churn):
            if int(actual_churn) == 1:
                st.warning(
                    "Historical dataset label: CHURN. "
                    "This is the recorded target, not the model's prediction."
                )
            else:
                st.success(
                    "Historical dataset label: NO CHURN. "
                    "This is the recorded target, not the model's prediction."
                )

            if int(actual_churn) == int(
                prediction["churn_prediction"]
            ):
                st.caption(
                    "The prediction agrees with this customer's "
                    "historical dataset label."
                )
            else:
                st.caption(
                    "The prediction differs from this customer's "
                    "historical dataset label."
                )

        st.divider()

        metadata_col1, metadata_col2 = st.columns(2)

        metadata_col1.write(
            f"**Model:** {assessment['model_name']}"
        )
        metadata_col1.write(
            f"**Model version:** {assessment['model_version']}"
        )

        metadata_col2.write(
            "**Assessed:** "
            + assessment["assessed_at"].strftime(
                "%d %b %Y, %H:%M:%S UTC"
            )
        )

        st.caption(
            "This assessment is generated by the deployed API. "
            "It is not a guarantee of future customer behaviour."
        )

    else:
        st.info(
            "Search the customer list or enter a Customer ID manually "
            "to view its prediction, risk band, and customer profile."
        )

    st.divider()

    st.markdown("### Risk band definitions")

    risk_cols = st.columns(3)

    risk_cols[0].markdown(
        '<span class="risk-low">LOW RISK</span>'
        '<p class="muted">Probability below 30%</p>',
        unsafe_allow_html=True,
    )

    risk_cols[1].markdown(
        '<span class="risk-medium">MEDIUM RISK</span>'
        '<p class="muted">Probability from 30% to below 60%</p>',
        unsafe_allow_html=True,
    )

    risk_cols[2].markdown(
        '<span class="risk-high">HIGH RISK</span>'
        '<p class="muted">Probability 60% or higher</p>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# CHURN ANALYTICS
# ---------------------------------------------------------

elif page == "Churn Analytics":

    st.header("Churn Analytics")
    st.caption(
        "Explore historical churn outcomes in the processed dataset. "
        "These figures are actual recorded labels, not predictions."
    )

    actual = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce",
    )

    valid_actual = actual.dropna()

    total = len(valid_actual)
    churned = int((valid_actual == 1).sum())
    retained = int((valid_actual == 0).sum())

    churn_rate = (
        churned / total * 100
        if total
        else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Customers", f"{total:,}")
    c2.metric("Historical churn", f"{churned:,}")
    c3.metric("Historical retained", f"{retained:,}")
    c4.metric("Historical churn rate", f"{churn_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Historical churn distribution")

        distribution = pd.DataFrame({
            "Outcome": ["Churn", "No churn"],
            "Customers": [churned, retained],
        }).set_index("Outcome")

        st.bar_chart(distribution)

    with right:
        st.subheader("Historical outcome percentages")

        percentages = pd.DataFrame({
            "Outcome": ["Churn", "No churn"],
            "Percentage": [
                churn_rate,
                100 - churn_rate,
            ],
        }).set_index("Outcome")

        st.bar_chart(percentages)

    st.divider()

    if "months" in df.columns:
        st.subheader("Churn by customer tenure")

        tenure_data = df[["months", TARGET_COLUMN]].copy()

        tenure_data["months"] = pd.to_numeric(
            tenure_data["months"],
            errors="coerce",
        )

        tenure_data = tenure_data.dropna()

        tenure_data["Tenure group"] = pd.cut(
            tenure_data["months"],
            bins=[-1, 6, 12, 24, 36, 60, float("inf")],
            labels=[
                "0–6 months",
                "7–12 months",
                "13–24 months",
                "25–36 months",
                "37–60 months",
                "60+ months",
            ],
        )

        tenure_summary = (
            tenure_data.groupby(
                "Tenure group",
                observed=False,
            )[TARGET_COLUMN]
            .mean()
            .mul(100)
            .rename("Churn rate (%)")
            .to_frame()
        )

        st.bar_chart(tenure_summary)

    if "area" in df.columns:
        st.subheader("Churn by area")

        area_summary = (
            df.groupby("area", dropna=False)[TARGET_COLUMN]
            .agg(["mean", "count"])
            .reset_index()
        )

        area_summary["Churn rate (%)"] = (
            area_summary["mean"] * 100
        )

        area_summary = area_summary.sort_values(
            "Churn rate (%)",
            ascending=False,
        )

        st.bar_chart(
            area_summary.set_index("area")[
                ["Churn rate (%)"]
            ]
        )

    if "totmrc_Mean" in df.columns:
        st.subheader("Churn by monthly recurring charge")

        charge_data = df[
            ["totmrc_Mean", TARGET_COLUMN]
        ].copy()

        charge_data["totmrc_Mean"] = pd.to_numeric(
            charge_data["totmrc_Mean"],
            errors="coerce",
        )

        charge_data = charge_data.dropna()

        try:
            charge_data["Charge group"] = pd.qcut(
                charge_data["totmrc_Mean"],
                q=5,
                duplicates="drop",
            )

            charge_summary = (
                charge_data.groupby(
                    "Charge group",
                    observed=False,
                )[TARGET_COLUMN]
                .mean()
                .mul(100)
                .rename("Churn rate (%)")
                .to_frame()
            )

            st.bar_chart(charge_summary)

        except ValueError:
            st.info(
                "Not enough distinct charge values to create groups."
            )

    st.divider()

    st.subheader("Explore customer records")

    outcome_filter = st.selectbox(
        "Historical outcome",
        [
            "All customers",
            "Churn only",
            "No churn only",
        ],
    )

    filtered = df.copy()

    if outcome_filter == "Churn only":
        filtered = filtered[filtered[TARGET_COLUMN] == 1]

    elif outcome_filter == "No churn only":
        filtered = filtered[filtered[TARGET_COLUMN] == 0]

    st.caption(
        f"Showing {len(filtered):,} matching customer records."
    )

    display_columns = [
        column
        for column in [
            ID_COLUMN,
            "months",
            "totmrc_Mean",
            "rev_Mean",
            "mou_Mean",
            "area",
            TARGET_COLUMN,
        ]
        if column in filtered.columns
    ]

    st.dataframe(
        filtered[display_columns].head(1000),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "The customer table is limited to the first 1,000 matching "
        "records for display performance."
    )


# ---------------------------------------------------------
# MODEL MONITORING
# ---------------------------------------------------------

elif page == "Model Monitoring":

    st.header("Model Monitoring")
    st.caption(
        "Deployment health, prediction activity, API performance, "
        "scheduled jobs, and drift report artifacts."
    )

    health, health_error = get_api_health()

    if health:
        st.success(
            f"API healthy — {health.get('model_name')} "
            f"(version {health.get('model_version')})"
        )
    else:
        st.error(f"API health check failed: {health_error}")

    summary, summary_error = get_monitoring_summary()

    if summary is not None:

        st.subheader("API monitoring summary")

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Recorded predictions",
            f"{summary.get('total_predictions', 0):,}",
        )

        m2.metric(
            "Churn predictions",
            f"{summary.get('churn_predictions', 0):,}",
        )

        m3.metric(
            "No-churn predictions",
            f"{summary.get('no_churn_predictions', 0):,}",
        )

        m4, m5, m6 = st.columns(3)

        m4.metric(
            "Average churn probability",
            f"{summary.get('average_churn_probability', 0):.2%}",
        )

        m5.metric(
            "Average prediction confidence",
            f"{summary.get('average_prediction_confidence', 0):.2%}",
        )

        m6.metric(
            "Average prediction latency",
            f"{summary.get('average_prediction_latency_ms', 0):.2f} ms",
        )

        st.divider()

        st.subheader("API request performance")

        a1, a2, a3 = st.columns(3)

        a1.metric(
            "API requests",
            f"{summary.get('total_api_requests', 0):,}",
        )

        a2.metric(
            "API errors",
            f"{summary.get('api_error_count', 0):,}",
        )

        a3.metric(
            "Average API latency",
            f"{summary.get('average_api_latency_ms', 0):.2f} ms",
        )

        st.caption(
            "These metrics are returned by the API's monitoring endpoint. "
            "They reflect the API container's monitoring records."
        )

    else:
        st.warning(
            f"Monitoring summary unavailable: {summary_error}"
        )

    st.divider()

    st.subheader("Scheduled monitoring jobs")

    automation = load_automation_logs()

    if not automation.empty:

        automation = automation.sort_values(
            "Modified",
            ascending=False,
        )

        latest = automation.iloc[0]
        latest_status = latest["Status"] or "UNKNOWN"

        if latest_status == "SUCCESS":
            st.success(
                f"Latest recorded job: {latest['Job']} — SUCCESS"
            )
        elif latest_status == "FAILED":
            st.error(
                f"Latest recorded job: {latest['Job']} — FAILED"
            )
        else:
            st.warning(
                f"Latest recorded job: {latest['Job']} — UNKNOWN"
            )

        st.dataframe(
            automation[
                [
                    "Job",
                    "Status",
                    "Exit Code",
                    "Duration (seconds)",
                    "Modified",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:
        st.info("No local automation logs were found.")

    st.divider()

    st.subheader("Evidently data drift reports")

    if EVIDENTLY_DIR.exists():

        reports = sorted(
            EVIDENTLY_DIR.glob("*.html"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )

        if reports:

            for report in reports:

                modified = datetime.fromtimestamp(
                    report.stat().st_mtime,
                    tz=timezone.utc,
                )

                with st.expander(report.name):

                    st.caption(
                        "Last modified: "
                        + modified.strftime(
                            "%d %b %Y, %H:%M:%S UTC"
                        )
                    )

                    st.download_button(
                        "Download HTML report",
                        data=report.read_bytes(),
                        file_name=report.name,
                        mime="text/html",
                        key=f"report_{report.name}",
                    )

        else:
            st.info("No Evidently HTML reports found.")

    else:
        st.info("The Evidently report directory does not exist.")

    st.divider()

    st.subheader("Local monitoring records")

    predictions = load_jsonl(
        MONITORING_DIR / "predictions.jsonl"
    )

    api_requests = load_jsonl(
        MONITORING_DIR / "api_requests.jsonl"
    )

    feature_observations = load_jsonl(
        MONITORING_DIR / "feature_observations.jsonl"
    )

    l1, l2, l3 = st.columns(3)

    l1.metric("Local prediction records", f"{len(predictions):,}")
    l2.metric("Local API request records", f"{len(api_requests):,}")
    l3.metric(
        "Local feature observations",
        f"{len(feature_observations):,}",
    )

    st.caption(
    "Monitoring records are stored in the shared host directory "
    "mounted at /app/reports/monitoring in both candidate and "
    "production API containers. The dashboard reads these host-side "
    "JSONL files directly."
)


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.divider()

st.caption(
    "Telecom Churn Intelligence Platform | "
    "FastAPI deployment | MLflow registered model | "
    "Streamlit customer analytics"
)
