"""
ETL Pipeline Comparison: Pandas vs Polars

ID: ETL-001
Requirement: Demonstrate complete ETL workflows in both frameworks.
Purpose: Show real-world data pipeline patterns and performance.
Rationale: ETL is a core data science workflow combining extract, transform, load.

Input: Raw CSV files
Output: Cleaned, transformed, and indexed data
"""

import pandas as pd
import polars as pl
from datetime import datetime
import os


class PandasETLPipeline:
    """ETL Pipeline using Pandas."""
    
    def __init__(self, source_path):
        self.source_path = source_path
        self.df = None
        
    def extract(self):
        """Extract: Load raw data."""
        print("  [PANDAS] Extracting data...")
        self.df = pd.read_csv(self.source_path)
        print(f"    - Loaded {len(self.df)} rows")
        return self
    
    def transform(self):
        """Transform: Clean and engineer features."""
        print("  [PANDAS] Transforming data...")
        
        # Type conversions
        self.df["date"] = pd.to_datetime(self.df["date"])
        self.df["quantity"] = self.df["quantity"].astype(int)
        self.df["price"] = self.df["price"].astype(float)
        
        # Clean nulls
        self.df = self.df.dropna()
        
        # Feature engineering
        self.df["revenue"] = self.df["quantity"] * self.df["price"]
        self.df["profit_margin"] = self.df["revenue"] * 0.25
        self.df["year_month"] = self.df["date"].dt.to_period('M')
        
        # Remove outliers
        self.df = self.df[self.df["price"] <= 2000]
        
        print(f"    - Transformed to {len(self.df)} rows with {len(self.df.columns)} columns")
        return self
    
    def load(self, output_path):
        """Load: Save processed data."""
        print(f"  [PANDAS] Loading data to {output_path}...")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.df.to_csv(output_path, index=False)
        print(f"    - Saved successfully")
        return self


class PolarsETLPipeline:
    """ETL Pipeline using Polars."""
    
    def __init__(self, source_path):
        self.source_path = source_path
        self.df = None
        
    def extract(self):
        """Extract: Load raw data."""
        print("  [POLARS] Extracting data...")
        self.df = pl.scan_csv(self.source_path)
        # Collect to see row count
        collected = self.df.collect()
        print(f"    - Loaded {len(collected)} rows")
        return self
    
    def transform(self):
        """Transform: Clean and engineer features."""
        print("  [POLARS] Transforming data...")
        
        self.df = (
            self.df
            .with_columns([
                pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
                pl.col("quantity").cast(pl.Int32),
                pl.col("price").cast(pl.Float64),
            ])
            .drop_nulls()
            .with_columns([
                (pl.col("quantity") * pl.col("price")).alias("revenue"),
                (pl.col("quantity") * pl.col("price") * 0.25).alias("profit_margin"),
            ])
            .filter(pl.col("price") <= 2000)
        )
        
        collected = self.df.collect()
        print(f"    - Transformed to {len(collected)} rows with {len(collected.columns)} columns")
        return self
    
    def load(self, output_path):
        """Load: Save processed data."""
        print(f"  [POLARS] Loading data to {output_path}...")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        self.df.collect().write_csv(output_path)
        print(f"    - Saved successfully")
        return self


def run_pandas_etl():
    """Execute Pandas ETL pipeline."""
    print("\nPandas ETL Pipeline:")
    start = datetime.now()
    
    pipeline = (
        PandasETLPipeline("data/sales.csv")
        .extract()
        .transform()
        .load("results/pandas_etl_output.csv")
    )
    
    elapsed = (datetime.now() - start).total_seconds()
    print(f"  Total time: {elapsed:.3f}s\n")
    return elapsed


def run_polars_etl():
    """Execute Polars ETL pipeline."""
    print("\nPolars ETL Pipeline:")
    start = datetime.now()
    
    pipeline = (
        PolarsETLPipeline("data/sales.csv")
        .extract()
        .transform()
        .load("results/polars_etl_output.csv")
    )
    
    elapsed = (datetime.now() - start).total_seconds()
    print(f"  Total time: {elapsed:.3f}s\n")
    return elapsed


if __name__ == "__main__":
    print("="*70)
    print("ETL PIPELINE COMPARISON")
    print("="*70)
    
    pandas_time = run_pandas_etl()
    polars_time = run_polars_etl()
    
    print("="*70)
    print(f"Speedup: {pandas_time/polars_time:.2f}x")
    print("="*70)
