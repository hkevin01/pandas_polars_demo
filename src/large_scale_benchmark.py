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
import numpy as np

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils import generate_large_dataset, format_timing_result, SCENARIO_PROFILES
import pandas as pd
import polars as pl


class LargeScaleBenchmark:
    """Benchmark Pandas vs Polars on large datasets."""
    
    def __init__(self, num_rows=100000, seed=42, scenario="baseline"):
        self.num_rows = num_rows
        self.seed = seed
        self.scenario = scenario
        self.data_path = f"data/large_sales_{scenario}_{seed}_{num_rows}.csv"
        self.results = {}
    
    def generate_data(self):
        """Generate large test dataset."""
        if not os.path.exists(self.data_path):
            generate_large_dataset(self.num_rows, self.data_path, seed=self.seed, scenario=self.scenario)
        return self

    def _assert_frame_parity(self, pandas_df, polars_df, key_cols, value_cols, tol=1e-9):
        """Assert parity by aligned keys and numeric tolerance, returning drift stats."""
        p_df = pandas_df.copy()
        if hasattr(polars_df, "to_dict"):
            l_df = pd.DataFrame(polars_df.to_dict(as_series=False))
        else:
            l_df = polars_df.copy()

        p_df = p_df[key_cols + value_cols].sort_values(key_cols).reset_index(drop=True)
        l_df = l_df[key_cols + value_cols].sort_values(key_cols).reset_index(drop=True)

        if len(p_df) != len(l_df):
            raise AssertionError(f"Parity row mismatch: pandas={len(p_df)} polars={len(l_df)}")

        max_abs_err = 0.0
        max_rel_l2 = 0.0
        for col in value_cols:
            p_vals = p_df[col].to_numpy(dtype=float)
            l_vals = l_df[col].to_numpy(dtype=float)
            diff = p_vals - l_vals
            max_abs_err = max(max_abs_err, float(np.max(np.abs(diff))) if diff.size else 0.0)
            rel_l2 = float(np.linalg.norm(diff, ord=2) / (np.linalg.norm(p_vals, ord=2) + 1e-12))
            max_rel_l2 = max(max_rel_l2, rel_l2)
            if not np.allclose(p_vals, l_vals, rtol=tol, atol=tol):
                max_abs = float(np.max(np.abs(diff)))
                raise AssertionError(f"Parity failed for column '{col}' max_abs_err={max_abs}")

        return {
            "max_abs_err": max_abs_err,
            "max_rel_l2": max_rel_l2,
        }

    def _build_reference_tables_pandas(self, df):
        """Build dimension table for realistic ETL join benchmark."""
        dim = (
            df[["product_id", "category", "price"]]
            .groupby(["product_id", "category"], as_index=False)
            .agg(base_price=("price", "mean"))
        )
        return dim

    def _build_reference_tables_polars(self, df):
        """Build dimension table for realistic ETL join benchmark."""
        return (
            df
            .group_by(["product_id", "category"])
            .agg(pl.mean("price").alias("base_price"))
        )
    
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
                .group_by("category")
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
            filtered = filtered.assign(revenue_category=pd.cut(
                filtered["revenue"],
                bins=[0, 100, 500, 2000, float('inf')],
                labels=["Low", "Medium", "High", "Premium"]
            ))
            
            times.append(time.time() - start)
        
        avg_time = sum(times) / len(times)
        print(f"    Average: {format_timing_result('', avg_time)}")
        return avg_time

    def benchmark_join_parity(self, iterations=3):
        """Benchmark join workload and assert correctness parity."""
        print(f"  [Parity] Join workload on {self.num_rows:,} rows...")

        pandas_times = []
        polars_times = []
        drift_stats = []

        for _ in range(iterations):
            src_pd = pd.read_csv(self.data_path)
            src_pd["date"] = pd.to_datetime(src_pd["date"])
            src_pd["revenue"] = src_pd["quantity"] * src_pd["price"]

            dim_pd = self._build_reference_tables_pandas(src_pd)

            p_start = time.time()
            p_join = src_pd.merge(dim_pd, on=["product_id", "category"], how="left")
            p_out = (
                p_join.assign(price_delta=p_join["price"] - p_join["base_price"])
                .groupby("category", as_index=False)
                .agg(
                    revenue_sum=("revenue", "sum"),
                    price_delta_mean=("price_delta", "mean"),
                )
            )
            pandas_times.append(time.time() - p_start)

            src_pl = (
                pl.scan_csv(self.data_path)
                .with_columns([
                    pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
                    (pl.col("quantity") * pl.col("price")).alias("revenue"),
                ])
                .collect()
            )
            dim_pl = self._build_reference_tables_polars(src_pl)

            l_start = time.time()
            l_out = (
                src_pl.join(dim_pl, on=["product_id", "category"], how="left")
                .with_columns((pl.col("price") - pl.col("base_price")).alias("price_delta"))
                .group_by("category")
                .agg([
                    pl.sum("revenue").alias("revenue_sum"),
                    pl.mean("price_delta").alias("price_delta_mean"),
                ])
            )
            polars_times.append(time.time() - l_start)

            drift_stats.append(self._assert_frame_parity(
                p_out,
                l_out,
                key_cols=["category"],
                value_cols=["revenue_sum", "price_delta_mean"],
            ))

        p_avg = sum(pandas_times) / len(pandas_times)
        l_avg = sum(polars_times) / len(polars_times)
        print(f"    Pandas: {format_timing_result('', p_avg)}")
        print(f"    Polars: {format_timing_result('', l_avg)}")
        print(f"    Parity: PASS")
        return p_avg, l_avg, {
            "max_abs_err": max(d["max_abs_err"] for d in drift_stats) if drift_stats else 0.0,
            "max_rel_l2": max(d["max_rel_l2"] for d in drift_stats) if drift_stats else 0.0,
        }

    def benchmark_window_parity(self, iterations=3):
        """Benchmark window-function workload and assert correctness parity."""
        print(f"  [Parity] Window workload on {self.num_rows:,} rows...")

        pandas_times = []
        polars_times = []
        drift_stats = []

        for _ in range(iterations):
            src_pd = pd.read_csv(self.data_path)
            src_pd["date"] = pd.to_datetime(src_pd["date"])
            src_pd["revenue"] = src_pd["quantity"] * src_pd["price"]

            p_start = time.time()
            p_work = src_pd.sort_values(["category", "date"]).copy()
            p_work["rolling_revenue_3"] = (
                p_work.groupby("category")["revenue"]
                .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
            )
            p_out = (
                p_work.groupby("category", as_index=False)
                .agg(
                    rolling_last=("rolling_revenue_3", "last"),
                    revenue_mean=("revenue", "mean"),
                )
            )
            pandas_times.append(time.time() - p_start)

            src_pl = (
                pl.scan_csv(self.data_path)
                .with_columns([
                    pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
                    (pl.col("quantity") * pl.col("price")).alias("revenue"),
                ])
                .collect()
            )

            l_start = time.time()
            l_work = (
                src_pl.sort(["category", "date"])
                .with_columns(
                    pl.col("revenue")
                    .rolling_mean(window_size=3, min_samples=1)
                    .over("category")
                    .alias("rolling_revenue_3")
                )
            )
            l_out = (
                l_work.group_by("category")
                .agg([
                    pl.col("rolling_revenue_3").last().alias("rolling_last"),
                    pl.col("revenue").mean().alias("revenue_mean"),
                ])
            )
            polars_times.append(time.time() - l_start)

            drift_stats.append(self._assert_frame_parity(
                p_out,
                l_out,
                key_cols=["category"],
                value_cols=["rolling_last", "revenue_mean"],
            ))

        p_avg = sum(pandas_times) / len(pandas_times)
        l_avg = sum(polars_times) / len(polars_times)
        print(f"    Pandas: {format_timing_result('', p_avg)}")
        print(f"    Polars: {format_timing_result('', l_avg)}")
        print(f"    Parity: PASS")
        return p_avg, l_avg, {
            "max_abs_err": max(d["max_abs_err"] for d in drift_stats) if drift_stats else 0.0,
            "max_rel_l2": max(d["max_rel_l2"] for d in drift_stats) if drift_stats else 0.0,
        }

    def run_scenario_parity_benchmarks(self, iterations=1):
        """Run parity benchmarks for all scenarios and track drift envelopes."""
        scenario_results = {}
        for scenario in SCENARIO_PROFILES.keys():
            print(f"\nScenario parity: {scenario}")
            scenario_runner = LargeScaleBenchmark(
                num_rows=self.num_rows,
                seed=self.seed,
                scenario=scenario,
            )
            scenario_runner.generate_data()
            p_join, l_join, join_drift = scenario_runner.benchmark_join_parity(iterations=iterations)
            p_win, l_win, win_drift = scenario_runner.benchmark_window_parity(iterations=iterations)

            scenario_results[scenario] = {
                "join_speedup": p_join / l_join if l_join > 0 else 0.0,
                "window_speedup": p_win / l_win if l_win > 0 else 0.0,
                "drift_envelope_max_abs": max(join_drift["max_abs_err"], win_drift["max_abs_err"]),
                "drift_envelope_max_rel_l2": max(join_drift["max_rel_l2"], win_drift["max_rel_l2"]),
            }

        return scenario_results
    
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

        # Join parity benchmark
        print("3. Join Parity Test")
        pandas_join, polars_join, join_drift = self.benchmark_join_parity()
        print(f"   Speedup: {pandas_join/polars_join:.2f}x\n")
        self.results["join_parity"] = (pandas_join, polars_join, join_drift)

        # Window parity benchmark
        print("4. Window Parity Test")
        pandas_window, polars_window, window_drift = self.benchmark_window_parity()
        print(f"   Speedup: {pandas_window/polars_window:.2f}x\n")
        self.results["window_parity"] = (pandas_window, polars_window, window_drift)

        # Scenario drift envelopes
        print("5. Scenario Parity Drift Envelopes")
        self.results["scenario_parity"] = self.run_scenario_parity_benchmarks(iterations=1)
        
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
        
        benchmark = LargeScaleBenchmark(num_rows=num_rows, seed=42, scenario="baseline")
        benchmark.generate_data().run_all_benchmarks()


if __name__ == "__main__":
    run_benchmarks()
