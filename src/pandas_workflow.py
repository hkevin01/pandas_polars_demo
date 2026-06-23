"""
Pandas Data Workflow Demonstration

ID: PANDAS-001
Requirement: Demonstrate core Pandas capabilities for data cleaning, 
             manipulation, and feature engineering.
Purpose: Show typical Pandas usage in data science workflows.
Rationale: Pandas provides intuitive, Python-like API for tabular data operations.

Input: CSV file with sales data
Output: Processed and analyzed DataFrames
"""

import pandas as pd
import numpy as np


def pandas_basic_workflow(filepath="data/sales.csv"):
    """
    Demonstrate basic Pandas workflow: load, clean, engineer, aggregate.
    
    Precondition: CSV file exists at filepath
    Postcondition: Returns cleaned and aggregated DataFrame
    """
    # Load data
    df = pd.read_csv(filepath)
    
    # Cleaning: type conversion
    df["date"] = pd.to_datetime(df["date"])
    
    # Remove rows with missing values
    df = df.dropna()
    
    # Feature engineering: create revenue column
    df["revenue"] = df["quantity"] * df["price"]
    
    # Aggregation by category
    summary = df.groupby("category")["revenue"].sum().reset_index()
    summary.columns = ["category", "total_revenue"]
    summary = summary.sort_values("total_revenue", ascending=False)
    
    return summary


def pandas_advanced_workflow(filepath="data/sales.csv"):
    """
    Advanced Pandas workflow with multiple transformations and calculations.
    
    Operations: date parsing, filtering, grouping, aggregation, pivot
    """
    df = pd.read_csv(filepath)
    
    # Type conversions
    df["date"] = pd.to_datetime(df["date"])
    
    # Remove nulls
    df = df.dropna()
    
    # Feature engineering
    df["revenue"] = df["quantity"] * df["price"]
    df["profit_margin"] = df["revenue"] * 0.25  # Assume 25% margin
    df["month"] = df["date"].dt.to_period('M')
    
    # Multi-level aggregation
    summary = df.groupby(["category", "region"]).agg({
        "revenue": "sum",
        "profit_margin": "sum",
        "quantity": "sum",
        "price": "mean"
    }).reset_index()
    
    # Pivot for cross-tabulation
    pivot = summary.pivot_table(
        index="category",
        columns="region",
        values="revenue",
        aggfunc="sum",
        fill_value=0
    )
    
    return summary, pivot


def pandas_cleaning_demo(filepath="data/sales.csv"):
    """
    Showcase Pandas data cleaning capabilities.
    """
    df = pd.read_csv(filepath)
    
    print(f"Original shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    
    # Clean data
    df = df.dropna()
    df["date"] = pd.to_datetime(df["date"])
    df["quantity"] = df["quantity"].astype(int)
    df["price"] = df["price"].astype(float)
    
    # Remove outliers (example: prices > 2000)
    df = df[df["price"] <= 2000]
    
    print(f"Cleaned shape: {df.shape}")
    print(f"Data types:\n{df.dtypes}")
    
    return df


def pandas_feature_engineering(filepath="data/sales.csv"):
    """
    Demonstrate feature engineering with Pandas.
    """
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna()
    
    # Create features
    df["revenue"] = df["quantity"] * df["price"]
    df["revenue_per_unit"] = df["revenue"] / df["quantity"]
    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.day_name()
    df["is_high_value"] = (df["revenue"] > df["revenue"].median()).astype(int)
    
    # Binning
    df["price_tier"] = pd.cut(
        df["price"],
        bins=[0, 50, 200, 500, 2000],
        labels=["Budget", "Standard", "Premium", "Luxury"]
    )
    
    # Category encoding
    df["region_code"] = pd.factorize(df["region"])[0]
    
    return df[["date", "revenue", "revenue_per_unit", "month", 
               "is_high_value", "price_tier", "region_code"]]


def pandas_eda(filepath="data/sales.csv"):
    """
    Exploratory Data Analysis with Pandas.
    
    Returns: Summary statistics and insights
    """
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna()
    df["revenue"] = df["quantity"] * df["price"]
    
    summary = {
        "total_rows": len(df),
        "total_revenue": df["revenue"].sum(),
        "average_revenue": df["revenue"].mean(),
        "categories": df["category"].unique().tolist(),
        "regions": df["region"].unique().tolist(),
        "date_range": f"{df['date'].min()} to {df['date'].max()}",
        "revenue_by_category": df.groupby("category")["revenue"].sum().to_dict(),
        "revenue_by_region": df.groupby("region")["revenue"].sum().to_dict(),
    }
    
    return summary


if __name__ == "__main__":
    print("Pandas Basic Workflow:")
    result = pandas_basic_workflow()
    print(result)
    
    print("\nPandas Feature Engineering:")
    features = pandas_feature_engineering()
    print(features.head())
    
    print("\nPandas EDA:")
    eda_results = pandas_eda()
    for key, value in eda_results.items():
        print(f"  {key}: {value}")
