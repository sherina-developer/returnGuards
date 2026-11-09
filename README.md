# ReturnGuard End-to-End Project

This project predicts order return risk using the Olist dataset and provides a user interface for business users.

## 1) Setup

```bash
pip install -r requirements.txt
```

## 2) Train and Export Artifacts

```bash
python train_pipeline.py
```

The training pipeline uses the five raw Olist CSV files in `dataset/` when they
are available. If they are absent, it trains from the included
`return_risk_dataset.csv` file.

Training generates or refreshes:
- `returnguard_gradient_boosting.pkl`
- `return_risk_dataset.csv`
- `customer_profiles.csv`
- `feature_importance.csv`

## 3) Launch Interface

```bash
streamlit run app.py
```

## Interface Features

- `Order Lookup`: check any order ID from the dataset.
- `Manual Prediction`: enter custom values and get risk + estimated loss.
- `Dashboard`: high-level KPIs and top risky orders.
