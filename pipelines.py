"""
pipelines.py

This file contains reusable data preparation pipeline functions
for both the Job Placement dataset and the College Completion dataset.

All functions are modular to support reuse in future projects.

Code follows PEP8 style guidelines and is heavily commented
for clarity and grading transparency.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =========================================================
# COMMON DATA SPLITTING FUNCTION
# =========================================================
def split_data(df):
    """
    Split dataframe into train, tune, and test sets.

    Parameters
    ----------
    df : pandas.DataFrame
        Cleaned dataframe ready for modeling.

    Returns
    -------
    train, tune, test : pandas.DataFrame
        Partitioned datasets.
    """
    # First split: 70% train, 30% temporary
    train, temp = train_test_split(
        df,
        test_size=0.3,
        random_state=42
    )

    # Second split: 15% tune, 15% test
    tune, test = train_test_split(
        temp,
        test_size=0.5,
        random_state=42
    )

    return train, tune, test


# =========================================================
# JOB PLACEMENT PIPELINE FUNCTIONS
# =========================================================
def load_job_data(path):
    """
    Load and clean job placement dataset.

    Steps:
    - Load CSV
    - Drop ID column
    - Convert salary to numeric
    - Create binary target variable
    - Drop unused columns
    """
    df = pd.read_csv(path)

    # Drop serial number if present
    if "sl_no" in df.columns:
        df = df.drop(columns=["sl_no"])

    # Convert salary column to numeric (coerce errors to NaN)
    if "salary" in df.columns:
        df["salary"] = pd.to_numeric(df["salary"], errors="coerce")

    # Create binary target: 1 = placed, 0 = not placed
    df["target"] = df["status"].map({
        "Placed": 1,
        "Not Placed": 0
    })

    # Drop columns not used for prediction
    drop_cols = [
        col for col in ["status", "salary"]
        if col in df.columns
    ]
    df = df.drop(columns=drop_cols)

    return df


def encode_and_scale(df):
    """
    One-hot encode categorical variables and scale numeric variables.
    """
    # Identify categorical columns
    cat_cols = df.select_dtypes(include="object").columns

    # Identify numeric columns
    num_cols = df.select_dtypes(exclude="object").columns.tolist()

    # Remove target from scaling list
    if "target" in num_cols:
        num_cols.remove("target")

    # One-hot encode categorical variables
    df = pd.get_dummies(
        df,
        columns=cat_cols,
        drop_first=True
    )

    # Standardize numeric features
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df


def job_pipeline(path):
    """
    Full job dataset pipeline.
    Returns train, tune, and test datasets.
    """
    df = load_job_data(path)
    df = encode_and_scale(df)
    return split_data(df)


# =========================================================
# COLLEGE PIPELINE FUNCTIONS
# =========================================================
def college_pipeline(path, target_col):
    """
    Full college dataset pipeline.

    Steps:
    - Load dataset
    - Drop rows missing completion data
    - Create binary target based on median completion rate
    - One-hot encode categorical variables
    - Scale numeric variables
    - Split into train/tune/test
    """
    df = pd.read_csv(path)

    # Drop rows missing target column
    df = df.dropna(subset=[target_col])

    # Create binary target using median completion rate
    median_val = df[target_col].median()
    df["target"] = (df[target_col] > median_val).astype(int)

    # Drop original completion column
    df = df.drop(columns=[target_col])

    # Identify categorical and numeric columns
    cat_cols = df.select_dtypes(include="object").columns
    num_cols = df.select_dtypes(exclude="object").columns.tolist()

    if "target" in num_cols:
        num_cols.remove("target")

    # One-hot encode categorical variables
    df = pd.get_dummies(
        df,
        columns=cat_cols,
        drop_first=True
    )

    # Scale numeric variables
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return split_data(df)