"""Descriptive statistical analysis for the product pricing dataset."""

import pandas as pd


def summarize_measures(df, columns):
    """Calculate central tendency, dispersion and the five-number summary."""

    # Select the measurements we want to study, such as unit price and discount.
    # Keeping this list explicit avoids calculating meaningless averages for IDs.
    values = df[columns]

    # Q1 is the 25th percentile and Q3 is the 75th percentile.
    # The interval from Q1 to Q3 covers the middle 50% of the data.
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    # Each row in the result represents one measurement from the dataset.
    # Pandas skips missing values when calculating these statistics.
    summary = pd.DataFrame({
        "Valid count": values.count(),
        "Missing count": values.isna().sum(),
        "Mean": values.mean(),
        "Variance": values.var(ddof=1),
        "Std dev": values.std(ddof=1),
        "Min": values.min(),
        "Q1": q1,
        "Median": values.median(),
        "Q3": q3,
        "Max": values.max(),
        "IQR": q3 - q1,
    })

    # Min, Q1, Median, Q3, and Max together form the five-number summary.
    # ddof=1 above gives the sample variance and sample standard deviation.
    summary.index.name = "Variable"
    return summary


def find_iqr_outliers(df, column):
    """Find unusually low or high values for one measurement using the IQR rule."""

    values = df[column]

    # Calculate the quartiles for this measurement only.
    # Unit price and discount percentage each need their own limits.
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    # A value is an outlier if it falls strictly outside these limits.
    lower_limit = q1 - 1.5 * iqr
    upper_limit = q3 + 1.5 * iqr

    below = values < lower_limit
    above = values > upper_limit

    # Count low and high outliers separately to help interpret the result.
    counts = {
        "Variable": column,
        "Lower limit": lower_limit,
        "Upper limit": upper_limit,
        "Low outliers": int(below.sum()),
        "High outliers": int(above.sum()),
        "Total outliers": int((below | above).sum()),
    }

    # Keep the full matching rows so we can inspect the original records.
    # This leaves the original DataFrame unchanged.
    outlier_rows = df.loc[below | above].sort_values(column, ascending=False)

    return counts, outlier_rows