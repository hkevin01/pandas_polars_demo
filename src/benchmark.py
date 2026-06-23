"""
Benchmarking Module for Pandas vs Polars

ID: BENCH-001
Requirement: Compare performance of Pandas and Polars on standard operations.
Purpose: Quantify performance differences at scale.
Rationale: Systematic benchmarking reveals practical performance characteristics.

Input: CSV files of various sizes
Output: Timing comparisons and speedup ratios
"""

import time
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.pandas_workflow import (
    pandas_basic_workflow, pandas_advanced_workflow,
    pandas_feature_engineering, pandas_eda
)
from src.polars_workflow import (
    polars_basic_workflow, polars_advanced_workflow,
    polars_feature_engineering, polars_eda
)
from src.utils import format_timing_result, print_comparison_header, save_results


def benchmark_function(func, iterations=5):
    """
    Benchmark a function with multiple iterations.
    
    Inputs:
        func: Callable function to benchmark
        iterations: Number of times to run (default 5)
        
    Outputs:
        Average time in seconds
    """
    times = []
    for _ in range(iterations):
        start = time.time()
        try:
            func()
        except Exception as e:
            print(f"Error in benchmark: {e}")
            return None
        times.append(time.time() - start)
    
    # Return median to reduce outlier impact
    return sorted(times)[len(times) // 2]


def run_benchmarks():
    """Execute all benchmarking comparisons."""
    
    print_comparison_header()
    
    results = {}
    
    # Test 1: Basic Workflow
    print("Test 1: Basic Workflow (load, clean, aggregate)")
    pandas_time = benchmark_function(
        lambda: pandas_basic_workflow("data/sales.csv"), iterations=5
    )
    polars_time = benchmark_function(
        lambda: polars_basic_workflow("data/sales.csv"), iterations=5
    )
    
    if pandas_time and polars_time:
        speedup = pandas_time / polars_time
        print(f"  {format_timing_result('Pandas', pandas_time)}")
        print(f"  {format_timing_result('Polars', polars_time)}")
        print(f"  Speedup: {speedup:.2f}x\n")
        results["basic_workflow"] = (pandas_time, polars_time)
    
    # Test 2: Feature Engineering
    print("Test 2: Feature Engineering")
    pandas_time = benchmark_function(
        lambda: pandas_feature_engineering("data/sales.csv"), iterations=5
    )
    polars_time = benchmark_function(
        lambda: polars_feature_engineering("data/sales.csv"), iterations=5
    )
    
    if pandas_time and polars_time:
        speedup = pandas_time / polars_time
        print(f"  {format_timing_result('Pandas', pandas_time)}")
        print(f"  {format_timing_result('Polars', polars_time)}")
        print(f"  Speedup: {speedup:.2f}x\n")
        results["feature_engineering"] = (pandas_time, polars_time)
    
    # Test 3: EDA (Exploratory Data Analysis)
    print("Test 3: Exploratory Data Analysis")
    pandas_time = benchmark_function(
        lambda: pandas_eda("data/sales.csv"), iterations=5
    )
    polars_time = benchmark_function(
        lambda: polars_eda("data/sales.csv"), iterations=5
    )
    
    if pandas_time and polars_time:
        speedup = pandas_time / polars_time
        print(f"  {format_timing_result('Pandas', pandas_time)}")
        print(f"  {format_timing_result('Polars', polars_time)}")
        print(f"  Speedup: {speedup:.2f}x\n")
        results["eda"] = (pandas_time, polars_time)
    
    return results


if __name__ == "__main__":
    results = run_benchmarks()
    print(f"\nTotal benchmarks completed: {len(results)}")
