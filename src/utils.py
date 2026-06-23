"""
Utility functions for Pandas vs Polars comparison project.

ID: UTIL-001
Requirement: Provide shared functionality for data generation, analysis, and reporting.
Purpose: Support benchmark and workflow demonstrations with helper functions.
"""

import os
import numpy as np
from datetime import datetime, timedelta
import csv


def generate_large_dataset(num_rows=100000, output_path="data/large_sales.csv"):
    """
    Generate a large synthetic sales dataset for benchmarking.
    
    Inputs:
        num_rows: Number of rows to generate (default: 100,000)
        output_path: Path to save CSV file
        
    Outputs:
        Path to generated file
        
    Purpose: Create realistic test data for performance comparison at scale.
    """
    categories = ["Electronics", "Clothing", "Food", "Home", "Sports"]
    regions = ["North", "South", "East", "West", "Central"]
    
    print(f"Generating {num_rows:,} rows of synthetic data...")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    start_date = datetime(2024, 1, 1)
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'date', 'category', 'quantity', 'price', 'region',
            'customer_id', 'product_id', 'discount_percent'
        ])
        
        for i in range(num_rows):
            date = start_date + timedelta(days=i % 365)
            category = np.random.choice(categories)
            quantity = np.random.randint(1, 50)
            price = np.random.uniform(5, 1000)
            region = np.random.choice(regions)
            customer_id = f"C{np.random.randint(1000, 9999)}"
            product_id = f"P{np.random.randint(1000, 9999)}"
            discount = np.random.uniform(0, 20)
            
            writer.writerow([
                date.strftime("%Y-%m-%d"),
                category,
                quantity,
                f"{price:.2f}",
                region,
                customer_id,
                product_id,
                f"{discount:.2f}"
            ])
    
    print(f"✓ Dataset saved to {output_path}")
    return output_path


def format_timing_result(label, seconds):
    """Format timing results for display."""
    if seconds < 0.001:
        return f"{label}: {seconds*1000000:.2f} μs"
    elif seconds < 1:
        return f"{label}: {seconds*1000:.2f} ms"
    else:
        return f"{label}: {seconds:.2f} s"


def print_comparison_header():
    """Print a formatted header for comparisons."""
    print("\n" + "="*70)
    print("PANDAS vs POLARS COMPARISON")
    print("="*70 + "\n")


def save_results(results_dict, filename="results/comparison_results.csv"):
    """Save benchmark results to CSV."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['test_name', 'pandas_time', 'polars_time', 'speedup'])
        for test_name, (pandas_time, polars_time) in results_dict.items():
            speedup = pandas_time / polars_time if polars_time > 0 else 0
            writer.writerow([test_name, pandas_time, polars_time, speedup])
    
    print(f"✓ Results saved to {filename}")
