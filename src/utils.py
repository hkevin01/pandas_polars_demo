"""
Utility functions for Pandas vs Polars comparison project.

ID: UTIL-001
Requirement: Provide shared functionality for data generation, analysis, and reporting.
Purpose: Support benchmark and workflow demonstrations with helper functions.
"""

import csv
import hashlib
import json
import os
from datetime import datetime, timedelta

import numpy as np
import pandas as pd


SCENARIO_PROFILES = {
    "baseline": {
        "category_weights": {
            "Electronics": 0.22,
            "Clothing": 0.20,
            "Food": 0.25,
            "Home": 0.18,
            "Sports": 0.15,
        },
        "region_weights": {
            "North": 0.20,
            "South": 0.22,
            "East": 0.18,
            "West": 0.20,
            "Central": 0.20,
        },
        "discount_max": 20.0,
        "seasonality_strength": 0.08,
    },
    "promotion_heavy": {
        "category_weights": {
            "Electronics": 0.20,
            "Clothing": 0.22,
            "Food": 0.22,
            "Home": 0.18,
            "Sports": 0.18,
        },
        "region_weights": {
            "North": 0.18,
            "South": 0.24,
            "East": 0.18,
            "West": 0.20,
            "Central": 0.20,
        },
        "discount_max": 35.0,
        "seasonality_strength": 0.10,
    },
    "seasonal_spike": {
        "category_weights": {
            "Electronics": 0.24,
            "Clothing": 0.18,
            "Food": 0.24,
            "Home": 0.17,
            "Sports": 0.17,
        },
        "region_weights": {
            "North": 0.23,
            "South": 0.19,
            "East": 0.19,
            "West": 0.19,
            "Central": 0.20,
        },
        "discount_max": 25.0,
        "seasonality_strength": 0.20,
    },
}


BASE_PRICE_RANGES = {
    "Electronics": (80.0, 1600.0),
    "Clothing": (10.0, 220.0),
    "Food": (2.0, 45.0),
    "Home": (15.0, 650.0),
    "Sports": (8.0, 480.0),
}


def _normalize_weights(weights_dict):
    keys = list(weights_dict.keys())
    values = np.array([weights_dict[k] for k in keys], dtype=float)
    values = values / values.sum()
    return keys, values


def _seasonal_multiplier(day_index, scenario_strength):
    # Annual seasonality with an extra weekend-like spike every 7 days.
    annual = 1.0 + scenario_strength * np.sin((2.0 * np.pi * (day_index % 365)) / 365.0)
    weekly = 1.0 + 0.02 * np.cos((2.0 * np.pi * (day_index % 7)) / 7.0)
    return annual * weekly


def _build_synthetic_rows(num_rows, seed=42, scenario="baseline"):
    if scenario not in SCENARIO_PROFILES:
        raise ValueError(f"Unknown scenario '{scenario}'. Valid: {sorted(SCENARIO_PROFILES.keys())}")

    rng = np.random.default_rng(seed)
    profile = SCENARIO_PROFILES[scenario]

    categories, category_p = _normalize_weights(profile["category_weights"])
    regions, region_p = _normalize_weights(profile["region_weights"])

    start_date = datetime(2024, 1, 1)
    rows = []
    for i in range(num_rows):
        day_idx = i % 365
        dt = start_date + timedelta(days=day_idx)

        category = rng.choice(categories, p=category_p)
        region = rng.choice(regions, p=region_p)

        q_low, q_high = (1, 55)
        quantity = int(rng.integers(q_low, q_high))

        p_low, p_high = BASE_PRICE_RANGES[category]
        base_price = float(rng.uniform(p_low, p_high))

        seasonal = _seasonal_multiplier(day_idx, profile["seasonality_strength"])
        discount_pct = float(rng.uniform(0.0, profile["discount_max"]))
        final_price = max(0.5, base_price * seasonal * (1.0 - (discount_pct / 100.0)))

        customer_id = f"C{int(rng.integers(1000, 9999))}"
        product_id = f"P{int(rng.integers(1000, 9999))}"

        rows.append([
            dt.strftime("%Y-%m-%d"),
            category,
            quantity,
            round(final_price, 2),
            region,
            customer_id,
            product_id,
            round(discount_pct, 2),
        ])

    return rows


def generate_large_dataset(num_rows=100000, output_path="data/large_sales.csv", seed=42, scenario="baseline"):
    """
    Generate a deterministic synthetic sales dataset for benchmarking.

    Inputs:
        num_rows: Number of rows to generate.
        output_path: Path to save CSV file.
        seed: RNG seed for deterministic generation.
        scenario: Scenario profile controlling distribution shape.

    Outputs:
        Path to generated file.
    """
    print(f"Generating {num_rows:,} rows of synthetic data (seed={seed}, scenario={scenario})...")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rows = _build_synthetic_rows(num_rows=num_rows, seed=seed, scenario=scenario)

    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "date",
                "category",
                "quantity",
                "price",
                "region",
                "customer_id",
                "product_id",
                "discount_percent",
            ]
        )
        writer.writerows(rows)

    print(f"Dataset saved to {output_path}")
    return output_path


def compute_csv_snapshot(output_path, numeric_columns=None, top_rows=8):
    """Build a deterministic snapshot signature for regression tests."""
    if numeric_columns is None:
        numeric_columns = ["quantity", "price", "discount_percent"]

    with open(output_path, "rb") as fh:
        file_hash = hashlib.sha256(fh.read()).hexdigest()

    df = pd.read_csv(output_path)
    top_hash = hashlib.sha256(df.head(top_rows).to_csv(index=False).encode("utf-8")).hexdigest()

    snapshot = {
        "file_sha256": file_hash,
        "top_rows_sha256": top_hash,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "category_counts": {k: int(v) for k, v in df["category"].value_counts().sort_index().items()},
        "region_counts": {k: int(v) for k, v in df["region"].value_counts().sort_index().items()},
    }

    for col in numeric_columns:
        values = df[col].astype(float)
        snapshot[f"{col}_sum"] = round(float(values.sum()), 6)
        snapshot[f"{col}_mean"] = round(float(values.mean()), 6)
        snapshot[f"{col}_std"] = round(float(values.std(ddof=0)), 6)

    return snapshot


def save_snapshot(snapshot_dict, output_path):
    """Persist a snapshot dictionary as canonical JSON."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(snapshot_dict, fh, indent=2, sort_keys=True)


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
