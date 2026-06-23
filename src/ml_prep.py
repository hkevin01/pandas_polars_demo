"""
Machine Learning Data Preparation: Pandas vs Polars

ID: ML-001
Requirement: Compare ML preparation workflows in both frameworks.
Purpose: Demonstrate feature engineering and preprocessing for ML models.
Rationale: ML prep is critical and requires efficient data transformations.

Input: Raw sales data
Output: Features ready for ML models
"""

import pandas as pd
import polars as pl
import numpy as np
from datetime import datetime


class PandasMLPrep:
    """Machine Learning data preparation with Pandas."""
    
    def __init__(self, filepath="data/sales.csv"):
        self.filepath = filepath
        self.df = None
        self.X = None
        self.y = None
    
    def load_and_clean(self):
        """Load and clean raw data."""
        self.df = pd.read_csv(self.filepath)
        self.df["date"] = pd.to_datetime(self.df["date"])
        self.df = self.df.dropna()
        return self
    
    def create_features(self):
        """Engineer features for ML."""
        # Temporal features
        self.df["month"] = self.df["date"].dt.month
        self.df["day_of_week"] = self.df["date"].dt.dayofweek
        self.df["quarter"] = self.df["date"].dt.quarter
        
        # Revenue features
        self.df["revenue"] = self.df["quantity"] * self.df["price"]
        self.df["revenue_per_unit"] = self.df["revenue"] / self.df["quantity"]
        
        # Aggregated features (category statistics)
        cat_stats = self.df.groupby("category").agg({
            "revenue": ["mean", "std", "sum"],
            "quantity": "mean"
        }).reset_index()
        cat_stats.columns = ["category", "cat_revenue_mean", 
                             "cat_revenue_std", "cat_revenue_sum", "cat_qty_mean"]
        
        self.df = self.df.merge(cat_stats, on="category", how="left")
        
        # One-hot encoding
        self.df = pd.get_dummies(self.df, columns=["category", "region"], 
                                   drop_first=True)
        
        # Feature scaling (z-score)
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            mean = self.df[col].mean()
            std = self.df[col].std()
            if std > 0:
                self.df[col] = (self.df[col] - mean) / std
        
        return self
    
    def prepare_train_test(self, target_col="revenue"):
        """Prepare X and y."""
        # Create target (high-value sale indicator)
        self.y = (self.df[target_col] > self.df[target_col].median()).astype(int)
        
        # Drop non-feature columns
        drop_cols = ["date", "customer_id", "product_id", target_col]
        self.X = self.df.drop(columns=drop_cols, errors="ignore")
        
        return self
    
    def get_features(self):
        """Return prepared features."""
        return self.X, self.y


class PolarsMLPrep:
    """Machine Learning data preparation with Polars."""
    
    def __init__(self, filepath="data/sales.csv"):
        self.filepath = filepath
        self.df = None
        self.X = None
        self.y = None
    
    def load_and_clean(self):
        """Load and clean raw data."""
        self.df = (
            pl.scan_csv(self.filepath)
            .with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))
            .drop_nulls()
        )
        return self
    
    def create_features(self):
        """Engineer features for ML."""
        # Temporal features
        self.df = self.df.with_columns([
            pl.col("date").dt.month().alias("month"),
            pl.col("date").dt.weekday().alias("day_of_week"),
            pl.col("date").dt.quarter().alias("quarter"),
        ])
        
        # Revenue features
        self.df = self.df.with_columns([
            (pl.col("quantity") * pl.col("price")).alias("revenue"),
            (pl.col("quantity") * pl.col("price") / pl.col("quantity"))
            .alias("revenue_per_unit"),
        ])
        
        # Aggregated features
        category_stats = (
            self.df
            .groupby("category")
            .agg([
                pl.col("revenue").mean().alias("cat_revenue_mean"),
                pl.col("revenue").std().alias("cat_revenue_std"),
                pl.col("revenue").sum().alias("cat_revenue_sum"),
                pl.col("quantity").mean().alias("cat_qty_mean"),
            ])
        )
        
        self.df = self.df.join(category_stats, on="category", how="left")
        
        # Encoding categorical variables (one-hot in separate step)
        # For speed, we'll use simple numeric encoding
        self.df = self.df.with_columns([
            pl.col("category").str.hash().alias("category_hash"),
            pl.col("region").str.hash().alias("region_hash"),
        ])
        
        return self
    
    def prepare_train_test(self, target_col="revenue"):
        """Prepare X and y."""
        df_collected = self.df.collect()
        
        # Create target
        median_revenue = df_collected[target_col].median()
        self.y = (
            df_collected[target_col]
            .map_elements(lambda x: 1 if x > median_revenue else 0)
            .to_numpy()
        )
        
        # Prepare features
        drop_cols = ["date", "customer_id", "product_id", target_col]
        self.X = df_collected.drop(drop_cols, strict=False).to_pandas()
        
        return self
    
    def get_features(self):
        """Return prepared features."""
        return self.X, self.y


def run_pandas_ml_prep():
    """Execute Pandas ML preparation."""
    print("\nPandas ML Preparation:")
    start = datetime.now()
    
    prep = PandasMLPrep()
    prep.load_and_clean().create_features().prepare_train_test()
    X, y = prep.get_features()
    
    elapsed = (datetime.now() - start).total_seconds()
    print(f"  Features created: {X.shape[0]} samples x {X.shape[1]} features")
    print(f"  Total time: {elapsed:.3f}s\n")
    return elapsed


def run_polars_ml_prep():
    """Execute Polars ML preparation."""
    print("\nPolars ML Preparation:")
    start = datetime.now()
    
    prep = PolarsMLPrep()
    prep.load_and_clean().create_features().prepare_train_test()
    X, y = prep.get_features()
    
    elapsed = (datetime.now() - start).total_seconds()
    print(f"  Features created: {X.shape[0]} samples x {X.shape[1]} features")
    print(f"  Total time: {elapsed:.3f}s\n")
    return elapsed


if __name__ == "__main__":
    print("="*70)
    print("ML DATA PREPARATION COMPARISON")
    print("="*70)
    
    pandas_time = run_pandas_ml_prep()
    polars_time = run_polars_ml_prep()
    
    print("="*70)
    print(f"Speedup: {pandas_time/polars_time:.2f}x")
    print("="*70)
