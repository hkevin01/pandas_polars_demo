"""
Large-Scale Benchmarking: Pandas vs Polars

ID: BENCH-LARGE-001
Requirement: Compare performance on large datasets (100K+ rows).
Purpose: Demonstrate scalability and performance at realistic data volumes.
Rationale: Small dataset performance is misleading; real data science uses large datasets.

Input: Synthetically generated large CSV files
Output: Performance metrics and speedup comparisons
"""

import time
import sys
import os
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils import generate_large_dataset, format_timing_result
import pandas as pd
import polars as pl


class LargeScaleBenchmark:
    """Benchmark Pandas vs Polars on large datasets."""
    
    def __init__(self, num_rows=100000):
        self.num_rows = num_rows
        self.data_path = f"data/large_sales_{num_rows}.csv"
        self.results = {}
    
    def generate_data(self):
        """Generate large test dataset."""
        if not os.path.exists(self.data_path):
            generate_large_dataset(self.num_rows, self.data_path)
        return self
    
    def benchmark_pandas_aggregation(self, iterations=3):
        """Benchmark Pandas aggregation on large dataset."""
        print(f"  [Pandas] Aggregating {self.num_rows:,} rows...")
        
        times = []
        for _ in range(iterations):
            start = time.time()
            
            df = pd.read_csv(self.data_path)
            df["date"] = pd.to_datetime(df["date"])
            df["revenue"] = df["quantity"] * df["price"]
            
            summary = df.groupby("category").agg({
                "revenue": ["sum", "mean", "count"],
                "quantity": "sum",
                "price": "mean"
            })
            
            times.append(time.time() - start)
        
        avg_time = sum(times) / len(times)
        print(f"    Average: {format_timing_result('', avg_time)}")
        return avg_time
    
    def benchmark_polars_aggregation(self, iterations=3):
        """Benchmark Polars aggregation on large dataset."""
        print(f"  [Polars] Aggregating {self.num_rows:,} rows...")
        
        times = []
        for _ in range(iterations):
            start = time.time()
            
            df = (
                pl.scan_csv(self.data_path)
                .with_columns([
                    pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
                    (pl.col("quantity") * pl.col("price")).alias("revenue")
                ])
                .groupby("category")
                .agg([
                    pl.sum("revenue"),
                    pl.mean("revenue"),
                    pl.count(),
                    pl.sum("quantity"),
                    pl.mean("price")
                ])
                .collect()
            )
            
            times.append(time.time() - start)
        
        avg_time = sum(times) / len(times)
        print(f"    Average: {format_timing_result('', avg_time)}")
        return avg_time
    
    def benchmark_pandas_filtering(self, iterations=3):
        """Benchmark Pandas filtering and transformation."""
        print(f"  [Pandas] Filtering {self.num_rows:,} rows...")
        
        times = []
        for _ in range(iterations):
            start = time.time()
            
            df = pd.read_csv(self.data_path)
            df["date"] = pd.to_datetime(df["date"])
            df["revenue"] = df["quantity"] * df["price"]
            
            # Filter and transform
            filtered = df[df["revenue"] > df["revenue"].median()]
            filtered["revenue_category"] = pd.cut(
                filtered["revenue"],
                bins=[0, 100, 500, 2000, float('inf')],
                labels=["Low", "Medium", "High", "Premium"]
            )
            
            times.append(time.time() - start)
        
        avg_time = sum(times) / len(times)
        print(f"    Average: {format_timing_result('', avg_time)}")
        return avg_time
    
    def benchmark_polars_filtering(self, iterations=3):
        """Benchmark Polars filtering and transformation."""
        print(f"  [Polars] Filtering {self.num_rows:,} rows...")
        
        times = []
        for _ in range(iterations):
            start = time.time()
            
            df = (
                pl.scan_csv(self.data_path)
                .with_columns([
                    pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
                    (pl.col("quantity") * pl.col("price")).alias("revenue")
                ])
                .filter(pl.col("revenue") > pl.col("revenue").median())
                .collect()
            )
            
            times.append(time.time() - start)
        
        avg_time = sum(times) / len(times)
        print(f"    Average: {format_timing_result('', avg_time)}")
        return avg_time
    
    def run_all_benchmarks(self):
        """Execute all benchmark tests."""
        print(f"\nDataset size: {self.num_rows:,} rows")
        print("=" * 70)
        
        # Aggregation benchmark
        print("\n1. Aggregation Test")
        pandas_agg = self.benchmark_pandas_aggregation()
        polars_agg = self.benchmark_polars_aggregation()
        print(f"   Speedup: {pandas_agg/polars_agg:.2f}x\n")
        self.results["aggregation"] = (pandas_agg, polars_agg)
        
        # Filtering benchmark
        print("2. Filtering Test")
        pandas_filter = self.benchmark_pandas_filtering()
        polars_filter = self.benchmark_polars_filtering()
        print(f"   Speedup: {pandas_filter/polars_filter:.2f}x\n")
        self.results["filtering"] = (pandas_filter, polars_filter)
        
        return self.results


def run_benchmarks():
    """Execute large-scale benchmarks at multiple sizes."""
    print("=" * 70)
    print("LARGE-SCALE BENCHMARKING: Pandas vs Polars")
    print("=" * 70)
    
    # Test at different scales
    for num_rows in [10000, 50000]:
        print(f"\n{'='*70}")
        print(f"Benchmarking with {num_rows:,} rows")
        print(f"{'='*70}")
        
        benchmark = LargeScaleBenchmark(num_rows)
        benchmark.generate_data().run_all_benchmarks()


if __name__ == "__main__":
    run_benchmarks()
