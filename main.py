import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
orders=pd.read_csv("dataset/olist_orders_dataset.csv")
items=pd.read_csv("dataset/olist_order_items_dataset.csv")
reviews=pd.read_csv("dataset/olist_order_reviews_dataset.csv")
customers=pd.read_csv("dataset/olist_customers_dataset.csv")
payments=pd.read_csv("dataset/olist_order_payments_dataset.csv")

print("Orders shape:", orders.shape)
print("Items shape:", items.shape)
print("Reviews shape:", reviews.shape)
print("Customers shape:", customers.shape)
print("Payments shape:", payments.shape)
print("\nOrders Sample:")
print(orders.head())

df = orders.merge(customers, on="customer_id", how="left") \
           .merge(items, on="order_id", how="left") \
           .merge(reviews, on="order_id", how="left") \
           .merge(payments, on="order_id", how="left")
print("Merged dataset shape:", df.shape)

df["delivery_delay"] = (
    pd.to_datetime(df["order_delivered_customer_date"]) -
    pd.to_datetime(df["order_estimated_delivery_date"])
).dt.days

df["delivery_delay"] = df["delivery_delay"].fillna(0)
df["review_score"] = df["review_score"].fillna(3)
df["price"] = df["price"].fillna(0)
df["freight_value"] = df["freight_value"].fillna(0)
df["payment_value"] = df["payment_value"].fillna(0)

df["returned"] = ((df["delivery_delay"] > 5) | (df["review_score"] <= 2)).astype(int)

df = df.sort_values("order_purchase_timestamp")
df["customer_risk_score"] = (
    df.groupby("customer_id")["returned"]
      .transform(lambda x: x.shift().expanding().mean()))

df["customer_risk_score"] = df["customer_risk_score"].fillna(0)
features = [
    "price",
    "freight_value",
     "payment_value",
    "customer_risk_score"
]

print("\nSelected Features:")
print(features)

print("\nSample Data:")
print(df[features + ["returned"]].head())

X = df[features]
y = df["returned"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("\nMissing values check:")
print(df[features].isnull().sum())
print("\nTraining samples:", X_train.shape)
print("Testing samples:", X_test.shape)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_split=50, min_samples_leaf=20, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

best_model = None
best_accuracy = 0

print("\nModel Performance Comparison")

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    acc = accuracy_score(y_test, predictions)

    print(f"{name}: Accuracy = {acc:.4f}")

    if acc > best_accuracy:
        best_accuracy = acc
        best_model = model


print("\n Best Model Selected:", type(best_model).__name__)
print(classification_report(y_test, best_model.predict(X_test)))

joblib.dump(best_model, "returnguard_model.pkl")
print("\n Model saved as returnguard_model.pkl")

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": best_model.feature_importances_}).sort_values(by="Importance", ascending=False)
print(" Feature Importance:")
print(importance_df)
from sklearn.model_selection import GridSearchCV
dt_params = {
    "max_depth": [3, 5, 7, 10],
    "min_samples_split": [10, 50, 100],
    "min_samples_leaf": [5, 20, 50]
}
dt = DecisionTreeClassifier(random_state=42)
grid_dt = GridSearchCV(
    estimator=dt,
    param_grid=dt_params,
    cv=5,
    scoring="f1",
    n_jobs=-1)
grid_dt.fit(X_train, y_train)
best_dt = grid_dt.best_estimator_
print("Best Parameters:", grid_dt.best_params_)
y_pred = best_dt.predict(X_test)

print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
joblib.dump(best_dt, "returnguard_model.pkl")