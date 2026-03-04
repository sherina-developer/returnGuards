import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib



orders = pd.read_csv("dataset/olist_orders_dataset.csv")
items = pd.read_csv("dataset/olist_order_items_dataset.csv")
reviews = pd.read_csv("dataset/olist_order_reviews_dataset.csv")
customers = pd.read_csv("dataset/olist_customers_dataset.csv")
payments = pd.read_csv("dataset/olist_order_payments_dataset.csv")

print("Orders shape:", orders.shape)
print("Items shape:", items.shape)
print("Reviews shape:", reviews.shape)
print("Customers shape:", customers.shape)
print("Payments shape:", payments.shape)



df = orders.merge(customers, on="customer_id", how="left") \
           .merge(items, on="order_id", how="left") \
           .merge(reviews, on="order_id", how="left") \
           .merge(payments, on="order_id", how="left")

print("Merged dataset shape:", df.shape)


df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
df["order_delivered_customer_date"] = pd.to_datetime(df["order_delivered_customer_date"])
df["order_estimated_delivery_date"] = pd.to_datetime(df["order_estimated_delivery_date"])

df["delivery_delay"] = (
    df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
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
    .transform(lambda x: x.shift().expanding().mean())
)

df["customer_risk_score"] = df["customer_risk_score"].fillna(0)


features = [
    "price",
    "freight_value",
    "payment_value",
    "delivery_delay",
    "customer_risk_score"
]

X = df[features]
y = df["returned"]



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)



gb_model = GradientBoostingClassifier()

params = {
    "n_estimators": [100, 150],
    "learning_rate": [0.05, 0.1],
    "max_depth": [3, 5]
}

grid = GridSearchCV(
    gb_model,
    param_grid=params,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)



y_pred = best_model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))



df["return_risk_score"] = best_model.predict_proba(X)[:,1]



importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": best_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance")
print(importance_df)


customer_profile = df.groupby("customer_id").agg({
    "order_id": "count",
    "returned": "sum",
    "payment_value": "sum",
    "return_risk_score": "mean"
}).rename(columns={
    "order_id": "total_orders",
    "returned": "total_returns",
    "payment_value": "total_spent",
    "return_risk_score": "avg_risk_score"
})

print("\nCustomer Profile Sample")
print(customer_profile.head())

# 13. Delivery Delay Analysis


delay_analysis = df.groupby("delivery_delay")["returned"].mean()

print("\nDelivery Delay vs Return Rate")
print(delay_analysis.head())

# 14. Return Loss Estimation


df["return_loss"] = df["price"] * df["returned"]
total_loss = df["return_loss"].sum()

print("\nEstimated Return Loss:", total_loss)


#  Export Business Insights


df[[
    "order_id",
    "customer_id",
    "price",
    "delivery_delay",
    "return_risk_score",
    "returned"
]].to_csv("return_risk_dataset.csv", index=False)

customer_profile.to_csv("customer_profiles.csv")
importance_df.to_csv("feature_importance.csv", index=False)

print("\nBusiness insight datasets exported.")



joblib.dump(best_model, "returnguard_gradient_boosting.pkl")
print("\nModel saved successfully.")

# Industry Style Prediction Output


print("\n==============================")
print("RETURN GUARD PREDICTION")
print("==============================")

sample_order = {
    "order_id": "12345",
    "price": 45,
    "freight_value": 10,
    "payment_value": 55,
    "delivery_delay": 6,
    "customer_risk_score": 0.7,
    "review_score": 1
}

sample_df = pd.DataFrame([{
    "price": sample_order["price"],
    "freight_value": sample_order["freight_value"],
    "payment_value": sample_order["payment_value"],
    "delivery_delay": sample_order["delivery_delay"],
    "customer_risk_score": sample_order["customer_risk_score"]
}])

risk_score = best_model.predict_proba(sample_df)[0][1]

# Risk level
if risk_score > 0.7:
    risk_level = "High Risk"
elif risk_score > 0.4:
    risk_level = "Medium Risk"
else:
    risk_level = "Low Risk"

# Reason detection
reasons = []

if sample_order["review_score"] <= 2:
    reasons.append("Low review score")

if sample_order["delivery_delay"] > 5:
    reasons.append("Delivery delay")

if sample_order["customer_risk_score"] > 0.5:
    reasons.append("High customer risk")

estimated_loss = sample_order["price"]

# Final Output

print(f"\nOrder ID: {sample_order['order_id']}")
print(f"\nReturn Risk Score: {risk_score:.2f} ({risk_level})")

print("\nReason:")
for r in reasons:
    print(f"• {r}")

print(f"\nEstimated Return Loss: ${estimated_loss}")


print("\n==============================")
print("CHECK ORDER BY ID")
print("==============================")

user_order = input("Enter Order ID: ")

order_data = df[df["order_id"] == user_order]

if order_data.empty:
    print("\n Order ID not found in dataset")

else:
    order = order_data.iloc[0]

    order_features = pd.DataFrame([{
        "price": order["price"],
        "freight_value": order["freight_value"],
        "payment_value": order["payment_value"],
        "delivery_delay": order["delivery_delay"],
        "customer_risk_score": order["customer_risk_score"]
    }])

    risk_score = best_model.predict_proba(order_features)[0][1]

    if risk_score > 0.7:
        risk_level = "High Risk"
    elif risk_score > 0.4:
        risk_level = "Medium Risk"
    else:
        risk_level = "Low Risk"

    reasons = []

    if order["review_score"] <= 2:
        reasons.append("Low review score")

    if order["delivery_delay"] > 5:
        reasons.append("Delivery delay")

    if order["customer_risk_score"] > 0.5:
        reasons.append("High customer risk")

    estimated_loss = order["price"]

    print("\n==============================")
    print("RETURN GUARD RESULT")
    print("==============================")

    print(f"\nOrder ID: {user_order}")
    print(f"\nReturn Risk Score: {risk_score:.2f} ({risk_level})")

    print("\nReason:")
    for r in reasons:
        print(f"• {r}")

    print(f"\nEstimated Return Loss: ${estimated_loss}")
 

print("\nTop 10 Most Risky Orders")

top_risky_orders = df.sort_values(
    by="return_risk_score",
    ascending=False
)[[
    "order_id",
    "customer_id",
    "price",
    "delivery_delay",
    "return_risk_score"
]].head(10)

print(top_risky_orders)
   

joblib.dump(best_model, "returnguard_gradient_boosting.pkl")

print("\nFinal model saved successfully.")
