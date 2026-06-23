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


MAD_EPSILON = 1e-9


def compute_model_readiness_metrics(X, y, corr_threshold=0.95):
    """
    Compute model-readiness metrics on prepared features.

    Metrics:
    - max_abs_corr_offdiag: strongest pairwise collinearity
    - high_corr_pairs: number of feature pairs above correlation threshold
    - sparsity_ratio: fraction of zeros across numeric feature matrix
    - class_balance_ratio: positive class ratio
    - class_balance_drift: |p - 0.5| (distance from balanced target)
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)

    numeric = X.select_dtypes(include=[np.number, bool]).astype(float)
    y_arr = np.asarray(y, dtype=float)

    if numeric.shape[1] == 0:
        return {
            "n_samples": float(len(X)),
            "n_features": float(X.shape[1]),
            "n_numeric_features": 0.0,
            "max_abs_corr_offdiag": 0.0,
            "high_corr_pairs": 0.0,
            "sparsity_ratio": 0.0,
            "class_balance_ratio": float(np.mean(y_arr)) if y_arr.size else 0.0,
            "class_balance_drift": float(abs(np.mean(y_arr) - 0.5)) if y_arr.size else 0.0,
        }

    values = numeric.to_numpy(dtype=float)
    zero_ratio = float(np.mean(np.isclose(values, 0.0, rtol=0.0, atol=1e-12)))

    if numeric.shape[1] > 1:
        corr = np.corrcoef(values, rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        upper = np.abs(np.triu(corr, k=1))
        max_abs_corr = float(np.max(upper))
        high_corr_pairs = float(np.sum(upper > corr_threshold))
    else:
        max_abs_corr = 0.0
        high_corr_pairs = 0.0

    pos_ratio = float(np.mean(y_arr)) if y_arr.size else 0.0
    return {
        "n_samples": float(len(X)),
        "n_features": float(X.shape[1]),
        "n_numeric_features": float(numeric.shape[1]),
        "max_abs_corr_offdiag": max_abs_corr,
        "high_corr_pairs": high_corr_pairs,
        "sparsity_ratio": zero_ratio,
        "class_balance_ratio": pos_ratio,
        "class_balance_drift": float(abs(pos_ratio - 0.5)),
    }


def _pandas_iqr_winsorize(df, cols, k=1.5):
    """Winsorize numeric columns using IQR fences [Q1-k*IQR, Q3+k*IQR]."""
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - (k * iqr)
        upper = q3 + (k * iqr)
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def _pandas_robust_zscore(df, cols, eps=MAD_EPSILON):
    """Apply robust z-score scaling using median and MAD."""
    for col in cols:
        median = df[col].median()
        mad = np.median(np.abs(df[col] - median))
        if mad > eps:
            df[col] = 0.6744897501960817 * (df[col] - median) / mad
        else:
            df[col] = df[col] - median
    return df


def _polars_iqr_winsorize(lf, cols, k=1.5):
    """Polars IQR winsorization using quantile expressions."""
    exprs = []
    for col in cols:
        q1 = pl.col(col).quantile(0.25)
        q3 = pl.col(col).quantile(0.75)
        iqr = q3 - q1
        lower = q1 - (k * iqr)
        upper = q3 + (k * iqr)
        exprs.append(pl.col(col).clip(lower_bound=lower, upper_bound=upper).alias(col))
    return lf.with_columns(exprs)


def _polars_robust_zscore(lf, cols, eps=MAD_EPSILON):
    """Polars robust z-score scaling computed from median and MAD."""
    exprs = []
    for col in cols:
        med = pl.col(col).median()
        mad = (pl.col(col) - med).abs().median()
        z_expr = pl.when(mad > eps).then(0.6744897501960817 * (pl.col(col) - med) / mad).otherwise(pl.col(col) - med)
        exprs.append(z_expr.alias(col))
    return lf.with_columns(exprs)


class PandasMLPrep:
    """Machine Learning data preparation with Pandas."""
    
    def __init__(self, filepath="data/sales.csv"):
        self.filepath = filepath
        self.df = None
        self.X = None
        self.y = None
        self.metrics = None
    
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

        # Robust preprocessing: IQR winsorization + MAD-based robust z-score.
        numeric_cols = [
            "quantity",
            "price",
            "revenue",
            "revenue_per_unit",
            "cat_revenue_mean",
            "cat_revenue_std",
            "cat_revenue_sum",
            "cat_qty_mean",
        ]
        self.df = _pandas_iqr_winsorize(self.df, numeric_cols, k=1.5)
        self.df = _pandas_robust_zscore(self.df, numeric_cols)

        # Deterministic one-hot encoding consistent with Polars output columns.
        self.df = pd.get_dummies(self.df, columns=["category", "region"], drop_first=False)
        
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

    def get_model_readiness_metrics(self):
        """Return model-readiness metrics after train/test prep."""
        if self.X is None or self.y is None:
            raise ValueError("Call prepare_train_test() before requesting readiness metrics")
        self.metrics = compute_model_readiness_metrics(self.X, self.y)
        return self.metrics


class PolarsMLPrep:
    """Machine Learning data preparation with Polars."""
    
    def __init__(self, filepath="data/sales.csv"):
        self.filepath = filepath
        self.df = None
        self.X = None
        self.y = None
        self.metrics = None
    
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
            .group_by("category")
            .agg([
                pl.col("revenue").mean().alias("cat_revenue_mean"),
                pl.col("revenue").std().alias("cat_revenue_std"),
                pl.col("revenue").sum().alias("cat_revenue_sum"),
                pl.col("quantity").mean().alias("cat_qty_mean"),
            ])
        )
        
        self.df = self.df.join(category_stats, on="category", how="left")

        numeric_cols = [
            "quantity",
            "price",
            "revenue",
            "revenue_per_unit",
            "cat_revenue_mean",
            "cat_revenue_std",
            "cat_revenue_sum",
            "cat_qty_mean",
        ]

        self.df = _polars_iqr_winsorize(self.df, numeric_cols, k=1.5)
        self.df = _polars_robust_zscore(self.df, numeric_cols)
        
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
        
        # Deterministic one-hot encoding to mirror Pandas.
        df_pd = pd.DataFrame(df_collected.to_dict(as_series=False))
        df_pd = pd.get_dummies(df_pd, columns=["category", "region"], drop_first=False)

        # Prepare features
        drop_cols = ["date", "customer_id", "product_id", target_col]
        self.X = df_pd.drop(columns=drop_cols, errors="ignore")
        
        return self
    
    def get_features(self):
        """Return prepared features."""
        return self.X, self.y

    def get_model_readiness_metrics(self):
        """Return model-readiness metrics after train/test prep."""
        if self.X is None or self.y is None:
            raise ValueError("Call prepare_train_test() before requesting readiness metrics")
        self.metrics = compute_model_readiness_metrics(self.X, self.y)
        return self.metrics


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
