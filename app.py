from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
FEATURES = ["price", "freight_value", "payment_value", "delivery_delay", "customer_risk_score"]


def risk_bucket(score: float) -> str:
    if score >= 0.7:
        return "High"
    if score >= 0.4:
        return "Medium"
    return "Low"


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "returnguard_gradient_boosting.pkl")


@st.cache_data
def load_data():
    return pd.read_csv(BASE_DIR / "return_risk_dataset.csv")


def explain(row: pd.Series) -> list[str]:
    reasons = []
    if row.get("review_score", 3) <= 2:
        reasons.append("Low review score")
    if row["delivery_delay"] > 5:
        reasons.append("Delivery delay")
    if row["customer_risk_score"] > 0.5:
        reasons.append("High customer risk history")
    return reasons or ["No critical risk signals"]


def manual_form(model) -> None:
    st.subheader("Manual Prediction")
    with st.form("manual_prediction_form"):
        price = st.number_input("Price", min_value=0.0, value=120.0, step=10.0)
        freight_value = st.number_input("Freight Value", min_value=0.0, value=20.0, step=5.0)
        payment_value = st.number_input("Payment Value", min_value=0.0, value=140.0, step=10.0)
        delivery_delay = st.number_input("Delivery Delay (days)", value=3, step=1)
        customer_risk_score = st.slider("Customer Risk Score", min_value=0.0, max_value=1.0, value=0.2)
        review_score = st.slider("Review Score", min_value=1, max_value=5, value=4)
        submitted = st.form_submit_button("Predict Return Risk")

    if submitted:
        x = pd.DataFrame(
            [
                {
                    "price": price,
                    "freight_value": freight_value,
                    "payment_value": payment_value,
                    "delivery_delay": delivery_delay,
                    "customer_risk_score": customer_risk_score,
                }
            ]
        )
        score = float(model.predict_proba(x)[0][1])
        level = risk_bucket(score)
        synthetic_row = x.iloc[0].copy()
        synthetic_row["review_score"] = review_score

        st.metric("Return Risk Score", f"{score:.2%}")
        st.write("Risk level:", level)
        st.write("Likely reasons:")
        for item in explain(synthetic_row):
            st.write(f"- {item}")
        st.write("Estimated return loss:", f"${price * score:,.2f}")


def order_lookup(data: pd.DataFrame, model) -> None:
    st.subheader("Order Lookup")
    order_id = st.text_input("Enter Order ID from dataset", "")
    if st.button("Check Order"):
        if not order_id.strip():
            st.warning("Please enter an order ID.")
            return
        row_df = data[data["order_id"].astype(str) == order_id.strip()]
        if row_df.empty:
            st.error("Order ID not found.")
            return

        row = row_df.iloc[0]
        x = pd.DataFrame([row[FEATURES].to_dict()])
        score = float(model.predict_proba(x)[0][1])
        level = risk_bucket(score)

        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Score", f"{score:.2%}")
        c2.metric("Risk Level", level)
        c3.metric("Estimated Loss", f"${row['price'] * score:,.2f}")

        st.write("Likely reasons:")
        for item in explain(row):
            st.write(f"- {item}")

        st.dataframe(row_df[["order_id", "customer_id", "price", "delivery_delay", "review_score"]])


def dashboard(data: pd.DataFrame) -> None:
    st.subheader("Business Snapshot")
    total_orders = int(data["order_id"].nunique())
    avg_risk = float(data["return_risk_score"].mean()) if "return_risk_score" in data.columns else 0.0
    flagged = int((data["return_risk_score"] >= 0.7).sum()) if "return_risk_score" in data.columns else 0

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Orders", f"{total_orders:,}")
    m2.metric("Average Risk", f"{avg_risk:.2%}")
    m3.metric("High-Risk Rows", f"{flagged:,}")

    if "return_risk_score" in data.columns:
        top = data.sort_values("return_risk_score", ascending=False).head(10)
        st.write("Top 10 risky orders")
        st.dataframe(top[["order_id", "customer_id", "price", "delivery_delay", "return_risk_score"]])


def main():
    st.set_page_config(page_title="ReturnGuard", page_icon=":shield:", layout="wide")
    st.title("ReturnGuard: Smart Return Intelligence")
    st.caption("Train with `python train_pipeline.py`, then run this interface.")

    model_path = BASE_DIR / "returnguard_gradient_boosting.pkl"
    data_path = BASE_DIR / "return_risk_dataset.csv"

    missing = [str(p.name) for p in [model_path, data_path] if not p.exists()]
    if missing:
        st.error(f"Missing artifact(s): {', '.join(missing)}")
        st.info("Run: python train_pipeline.py")
        return

    model = load_model()
    data = load_data()

    tab1, tab2, tab3 = st.tabs(["Order Lookup", "Manual Prediction", "Dashboard"])
    with tab1:
        order_lookup(data, model)
    with tab2:
        manual_form(model)
    with tab3:
        dashboard(data)


if __name__ == "__main__":
    main()
