"""Data loading, cleaning and feature engineering."""
import pandas as pd


def load_data(path):
    """Read the sales CSV and parse dates."""
    return pd.read_csv(path, parse_dates=["order_date"])


def add_features(df):
    """Add profit, margin, month and discount-tier columns (returns a copy)."""
    out = df.copy()
    out["profit"] = out["revenue"] - out["cost"]
    out["margin"] = out["profit"] / out["revenue"]
    out["discount_value"] = out["units"] * out["unit_price"] * out["discount_pct"] / 100
    out["month"] = out["order_date"].dt.to_period("M").astype(str)
    out["discounted"] = out["discount_pct"] > 0
    out["discount_tier"] = pd.cut(out["discount_pct"], [-1, 0, 10, 20, 30],
                                  labels=["None", "Low (5-10)", "Medium (15-20)", "High (25-30)"])
    out["high_discount"] = out["discount_pct"] >= 20
    return out


def check_quality(df):
    """Return a dict of basic data-quality checks."""
    calc = df["units"] * df["unit_price"] * (1 - df["discount_pct"] / 100)
    return {
        "rows": len(df), "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_order_ids": int(df["order_id"].duplicated().sum()),
        "revenue_formula_mismatches": int((abs(calc - df["revenue"]) > 0.01).sum()),
    }


def classify_variables(df):
    """Return a DataFrame describing the statistical type of each variable."""
    kinds = {
        "order_id": "Identifier (nominal)", "order_date": "Time-series (date)",
        "city": "Categorical - nominal", "region": "Categorical - nominal",
        "channel": "Categorical - nominal", "category": "Categorical - nominal",
        "product": "Categorical - nominal", "units": "Numerical - discrete",
        "unit_price": "Numerical - discrete (list price)",
        "discount_pct": "Numerical - discrete (ordinal-like levels)",
        "revenue": "Numerical - continuous", "cost": "Numerical - continuous",
    }
    return pd.DataFrame({"variable": df.columns[:12],
                         "type": [kinds.get(c, "Derived") for c in df.columns[:12]],
                         "dtype": [str(df[c].dtype) for c in df.columns[:12]],
                         "unique": [df[c].nunique() for c in df.columns[:12]]})
