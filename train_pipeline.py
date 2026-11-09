import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import GridSearchCV, train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
PREPARED_DATASET_PATH = BASE_DIR / "return_risk_dataset.csv"
RAW_DATASET_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
}

FEATURES = [
    "price",
    "freight_value",
    "payment_value",
    "delivery_delay",
    "customer_risk_score",
]


def load_base_tables() -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_csv(DATASET_DIR / filename)
        for name, filename in RAW_DATASET_FILES.items()
    }


def load_training_data() -> pd.DataFrame:
    """Load raw Olist data when present, otherwise use the prepared project dataset."""
    raw_paths = [DATASET_DIR / filename for filename in RAW_DATASET_FILES.values()]
    missing_raw = [path.name for path in raw_paths if not path.is_file()]

    if not missing_raw:
        return build_feature_table(load_base_tables())

    if PREPARED_DATASET_PATH.is_file():
        df = pd.read_csv(PREPARED_DATASET_PATH)
        required_columns = {*FEATURES, "order_id", "customer_id", "review_score", "returned"}
        missing_columns = sorted(required_columns.difference(df.columns))
        if missing_columns:
            raise ValueError(
                f"{PREPARED_DATASET_PATH.name} is missing required columns: "
                f"{', '.join(missing_columns)}"
            )
        # The checked-in prepared file may contain multiple item/payment rows
        # for an order. Keep one row so an order cannot leak into its own
        # customer history or appear in both train and test data.
        return df.drop_duplicates(subset="order_id", keep="first").reset_index(drop=True)

    expected_files = ", ".join(RAW_DATASET_FILES.values())
    raise FileNotFoundError(
        "Training data was not found. Add the raw Olist CSV files to "
        f"{DATASET_DIR} ({expected_files}) or provide {PREPARED_DATASET_PATH.name}."
    )


def build_feature_table(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = tables["orders"]
    items = (
        tables["items"]
        .groupby("order_id", as_index=False)
        .agg(price=("price", "sum"), freight_value=("freight_value", "sum"))
    )
    reviews = (
        tables["reviews"]
        .groupby("order_id", as_index=False)
        .agg(review_score=("review_score", "mean"))
    )
    customers = tables["customers"]
    payments = (
        tables["payments"]
        .groupby("order_id", as_index=False)
        .agg(payment_value=("payment_value", "sum"))
    )

    df = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(items, on="order_id", how="left")
        .merge(reviews, on="order_id", how="left")
        .merge(payments, on="order_id", how="left")
    )

    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    df["order_delivered_customer_date"] = pd.to_datetime(
        df["order_delivered_customer_date"], errors="coerce"
    )
    df["order_estimated_delivery_date"] = pd.to_datetime(
        df["order_estimated_delivery_date"], errors="coerce"
    )

    df["delivery_delay"] = (
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    ).dt.days

    df["delivery_delay"] = df["delivery_delay"].fillna(0)
    df["review_score"] = df["review_score"].fillna(3)
    df["price"] = df["price"].fillna(0)
    df["freight_value"] = df["freight_value"].fillna(0)
    df["payment_value"] = df["payment_value"].fillna(0)

    # Proxy target because explicit return labels are not available in raw Olist tables.
    df["returned"] = ((df["delivery_delay"] > 5) | (df["review_score"] <= 2)).astype(int)
    df = df.sort_values("order_purchase_timestamp")
    df["customer_risk_score"] = (
        df.groupby("customer_id")["returned"].transform(lambda x: x.shift().expanding().mean())
    )
    df["customer_risk_score"] = df["customer_risk_score"].fillna(0)

    return df


def train_model(df: pd.DataFrame) -> tuple[GradientBoostingClassifier, pd.DataFrame]:
    X = df[FEATURES]
    y = df["returned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    params = {
        "n_estimators": [100, 150],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
    }

    grid = GridSearchCV(
        estimator=GradientBoostingClassifier(random_state=42),
        param_grid=params,
        cv=3,
        scoring="f1",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    model = grid.best_estimator_

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    print("Best parameters:", grid.best_params_)
    print("ROC-AUC:", round(float(roc_auc_score(y_test, probs)), 4))
    print(classification_report(y_test, preds))

    importance = (
        pd.DataFrame({"Feature": FEATURES, "Importance": model.feature_importances_})
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )
    return model, importance


def export_artifacts(df: pd.DataFrame, model: GradientBoostingClassifier, importance: pd.DataFrame) -> None:
    scored = df.copy()
    scored["return_risk_score"] = model.predict_proba(scored[FEATURES])[:, 1]
    scored["return_loss"] = scored["price"] * scored["returned"]

    customer_profile = (
        scored.groupby("customer_id")
        .agg(
            total_orders=("order_id", "count"),
            total_returns=("returned", "sum"),
            total_spent=("payment_value", "sum"),
            avg_risk_score=("return_risk_score", "mean"),
        )
        .reset_index()
    )

    scoring_cols = ["order_id", "customer_id", *FEATURES, "review_score", "return_risk_score", "returned"]
    scored[scoring_cols].to_csv(BASE_DIR / "return_risk_dataset.csv", index=False)
    customer_profile.to_csv(BASE_DIR / "customer_profiles.csv", index=False)
    importance.to_csv(BASE_DIR / "feature_importance.csv", index=False)
    joblib.dump(model, BASE_DIR / "returnguard_gradient_boosting.pkl")

    print("Saved:", BASE_DIR / "return_risk_dataset.csv")
    print("Saved:", BASE_DIR / "customer_profiles.csv")
    print("Saved:", BASE_DIR / "feature_importance.csv")
    print("Saved:", BASE_DIR / "returnguard_gradient_boosting.pkl")


def main(skip_training: bool) -> None:
    if skip_training:
        print("skip-training selected; no model retraining performed.")
        return

    df = load_training_data()
    model, importance = train_model(df)
    export_artifacts(df, model, importance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ReturnGuard model and export artifacts.")
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training and exit.",
    )
    args = parser.parse_args()
    main(skip_training=args.skip_training)
