"""
Unit tests for Pandas and Polars workflows.

Tests verify that both frameworks produce equivalent results
on the sample dataset.
"""

import unittest
import sys
import os
import tempfile
import json
import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.pandas_workflow import (
    pandas_basic_workflow,
    pandas_feature_engineering,
    pandas_eda
)
from src.polars_workflow import (
    polars_basic_workflow,
    polars_feature_engineering,
    polars_eda
)
from src.validation import (
    compute_error_metrics,
    compute_distribution_metrics,
    validate_schema_parity,
    validate_strict_schema_contracts,
    validate_distribution_parity,
    validate_basic_workflow_equivalence,
    validate_feature_engineering_equivalence,
    validate_eda_summary_equivalence,
    validate_advanced_transformation_parity,
    validate_model_readiness_parity,
)
from src.ml_prep import PandasMLPrep, PolarsMLPrep
from src.large_scale_benchmark import LargeScaleBenchmark
from src.utils import generate_large_dataset, compute_csv_snapshot


class TestPandasWorkflow(unittest.TestCase):
    """Test Pandas workflow functions."""
    
    def test_basic_workflow_returns_dataframe(self):
        """Test that basic workflow returns valid result."""
        result = pandas_basic_workflow()
        self.assertIsNotNone(result)
        self.assertEqual(len(result.columns), 2)  # category, total_revenue
    
    def test_feature_engineering_creates_features(self):
        """Test that feature engineering produces expected columns."""
        result = pandas_feature_engineering()
        self.assertIsNotNone(result)
        self.assertIn("revenue", result.columns)
        self.assertIn("revenue_per_unit", result.columns)
        self.assertIn("month", result.columns)
    
    def test_eda_returns_dict(self):
        """Test that EDA returns summary dictionary."""
        result = pandas_eda()
        self.assertIsInstance(result, dict)
        self.assertIn("total_rows", result)
        self.assertIn("total_revenue", result)
        self.assertGreater(result["total_rows"], 0)


class TestPolarsWorkflow(unittest.TestCase):
    """Test Polars workflow functions."""
    
    def test_basic_workflow_returns_dataframe(self):
        """Test that basic workflow returns valid result."""
        result = polars_basic_workflow()
        self.assertIsNotNone(result)
        # Polars DataFrame should have expected columns
        self.assertGreater(len(result.columns), 0)
    
    def test_feature_engineering_creates_features(self):
        """Test that feature engineering produces expected columns."""
        result = polars_feature_engineering()
        self.assertIsNotNone(result)
        self.assertIn("revenue", result.columns)
        self.assertIn("revenue_per_unit", result.columns)
    
    def test_eda_returns_dict(self):
        """Test that EDA returns summary dictionary."""
        result = polars_eda()
        self.assertIsInstance(result, dict)
        self.assertIn("total_rows", result)
        self.assertIn("total_revenue", result)
        self.assertGreater(result["total_rows"], 0)


class TestEquivalence(unittest.TestCase):
    """Test that Pandas and Polars produce equivalent results."""
    
    def test_basic_workflow_equivalence(self):
        """Test that basic workflows produce similar aggregate totals."""
        pandas_result = pandas_basic_workflow()
        polars_result = polars_basic_workflow()
        
        # Both should have same number of categories
        self.assertEqual(
            len(pandas_result),
            len(polars_result),
            "Both frameworks should identify same categories"
        )
    
    def test_eda_equivalence(self):
        """Test that EDA produces same row counts."""
        pandas_result = pandas_eda()
        polars_result = polars_eda()
        
        self.assertEqual(
            pandas_result["total_rows"],
            polars_result["total_rows"],
            "Row counts should match"
        )


class TestValidationAlgorithms(unittest.TestCase):
    """Test numerical validation algorithms and parity checks."""

    def test_compute_error_metrics_known_values(self):
        """Validate error formulas against a known toy example."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, 1.5, 3.5, 4.0])

        metrics = compute_error_metrics(y_true, y_pred)

        self.assertAlmostEqual(metrics["mae"], 0.25, places=10)
        self.assertAlmostEqual(metrics["rmse"], 0.3535533905932738, places=10)
        self.assertAlmostEqual(metrics["max_abs_error"], 0.5, places=10)
        self.assertGreaterEqual(metrics["mape_pct"], 0.0)
        self.assertGreaterEqual(metrics["smape_pct"], 0.0)
        self.assertGreaterEqual(metrics["relative_l2"], 0.0)

    def test_basic_workflow_validation_passes(self):
        """Basic workflow parity should pass tight tolerance on sample data."""
        result = validate_basic_workflow_equivalence("data/sales.csv")
        self.assertTrue(result.passed, msg=result.details)

    def test_feature_engineering_validation_passes(self):
        """Feature engineering parity should pass tight tolerance on sample data."""
        result = validate_feature_engineering_equivalence("data/sales.csv")
        self.assertTrue(result.passed, msg=result.details)

    def test_eda_summary_validation_passes(self):
        """EDA summary parity should pass with near-zero deltas."""
        result = validate_eda_summary_equivalence("data/sales.csv")
        self.assertTrue(result.passed, msg=result.details)

    def test_distribution_metrics_ks_bounds(self):
        """KS-style max CDF distance should be between 0 and 1."""
        x = np.array([1, 2, 3, 4, 5], dtype=float)
        y = np.array([1, 2, 3, 5, 8], dtype=float)
        metrics = compute_distribution_metrics(x, y)
        self.assertGreaterEqual(metrics["ks_max_cdf_distance"], 0.0)
        self.assertLessEqual(metrics["ks_max_cdf_distance"], 1.0)


class TestSchemaAndDistributionParity(unittest.TestCase):
    """Enforce schema-level and distribution-level parity checks."""

    def test_feature_schema_parity(self):
        p = pandas_feature_engineering("data/sales.csv")
        l = polars_feature_engineering("data/sales.csv")
        result = validate_schema_parity(p, l, required_columns=p.columns)
        self.assertTrue(result.passed, msg=f"schema metrics={result.metrics}")

    def test_feature_strict_schema_contracts(self):
        p = pandas_feature_engineering("data/sales.csv")
        l = polars_feature_engineering("data/sales.csv")
        result = validate_strict_schema_contracts(p, l, required_columns=p.columns)
        self.assertTrue(result.passed, msg=f"strict schema metrics={result.metrics}")

    def test_strict_schema_detects_float_promotion(self):
        p = np.array([1.0, 2.0, 3.0], dtype=float)
        left = pd.DataFrame({"x": p})
        right = pd.DataFrame({"x": np.array([1, 2, 3], dtype=int)})

        result = validate_strict_schema_contracts(left, right, required_columns=["x"])
        self.assertFalse(result.passed)
        self.assertGreater(result.metrics["float_promotion_flags"], 0)

    def test_feature_distribution_parity(self):
        p = pandas_feature_engineering("data/sales.csv")
        l = polars_feature_engineering("data/sales.csv")
        result = validate_distribution_parity(
            p,
            l,
            numeric_columns=["revenue", "revenue_per_unit", "month", "is_high_value"],
            quantile_drift_tolerance=1e-9,
            ks_tolerance=1e-9,
        )
        self.assertTrue(result.passed, msg=f"distribution metrics={result.metrics}")


class TestRobustMLPrep(unittest.TestCase):
    """Verify robust preprocessing algorithms in Pandas and Polars ML prep."""

    def test_ml_prep_feature_space_consistency(self):
        pandas_prep = PandasMLPrep("data/sales.csv")
        polars_prep = PolarsMLPrep("data/sales.csv")

        pandas_prep.load_and_clean().create_features().prepare_train_test()
        polars_prep.load_and_clean().create_features().prepare_train_test()

        pX, py = pandas_prep.get_features()
        lX, ly = polars_prep.get_features()

        self.assertEqual(pX.shape[0], lX.shape[0])
        self.assertEqual(len(py), len(ly))

        p_cols = set(pX.columns)
        l_cols = set(lX.columns)
        self.assertEqual(p_cols, l_cols)

        robust_cols = [
            "quantity",
            "price",
            "revenue_per_unit",
            "cat_revenue_mean",
            "cat_revenue_std",
            "cat_revenue_sum",
            "cat_qty_mean",
        ]
        for col in robust_cols:
            self.assertTrue(np.isfinite(pX[col].to_numpy(dtype=float)).all())
            self.assertTrue(np.isfinite(lX[col].to_numpy(dtype=float)).all())

    def test_model_readiness_metrics_post_preprocessing(self):
        pandas_prep = PandasMLPrep("data/sales.csv")
        polars_prep = PolarsMLPrep("data/sales.csv")

        pandas_prep.load_and_clean().create_features().prepare_train_test()
        polars_prep.load_and_clean().create_features().prepare_train_test()

        p_metrics = pandas_prep.get_model_readiness_metrics()
        l_metrics = polars_prep.get_model_readiness_metrics()

        for metrics in (p_metrics, l_metrics):
            self.assertGreater(metrics["n_samples"], 0)
            self.assertGreater(metrics["n_features"], 0)
            self.assertGreaterEqual(metrics["sparsity_ratio"], 0.0)
            self.assertLessEqual(metrics["sparsity_ratio"], 1.0)
            self.assertGreaterEqual(metrics["class_balance_ratio"], 0.0)
            self.assertLessEqual(metrics["class_balance_ratio"], 1.0)
            self.assertGreaterEqual(metrics["class_balance_drift"], 0.0)

        # Readiness parity should be close, even if not bit-identical.
        self.assertLess(abs(p_metrics["class_balance_ratio"] - l_metrics["class_balance_ratio"]), 1e-9)
        self.assertLess(abs(p_metrics["sparsity_ratio"] - l_metrics["sparsity_ratio"]), 0.05)

    def test_model_readiness_parity_validator(self):
        result = validate_model_readiness_parity("data/sales.csv", tolerance=0.05)
        self.assertTrue(result.passed, msg=f"model readiness parity metrics={result.metrics}")


class TestJoinWindowParityBenchmarks(unittest.TestCase):
    """Ensure realistic ETL join/window parity benchmarks include correctness checks."""

    def test_join_and_window_parity(self):
        benchmark = LargeScaleBenchmark(num_rows=300, seed=123, scenario="baseline")
        benchmark.generate_data()

        p_join, l_join, join_drift = benchmark.benchmark_join_parity(iterations=1)
        p_win, l_win, win_drift = benchmark.benchmark_window_parity(iterations=1)

        self.assertGreater(p_join, 0.0)
        self.assertGreater(l_join, 0.0)
        self.assertGreater(p_win, 0.0)
        self.assertGreater(l_win, 0.0)
        self.assertLessEqual(join_drift["max_rel_l2"], 1e-9)
        self.assertLessEqual(win_drift["max_rel_l2"], 1e-9)

    def test_scenario_parity_drift_envelopes(self):
        benchmark = LargeScaleBenchmark(num_rows=300, seed=123, scenario="baseline")
        results = benchmark.run_scenario_parity_benchmarks(iterations=1)

        self.assertEqual(set(results.keys()), {"baseline", "promotion_heavy", "seasonal_spike"})
        for scenario_name, metrics in results.items():
            self.assertGreater(metrics["join_speedup"], 0.0, msg=scenario_name)
            self.assertGreater(metrics["window_speedup"], 0.0, msg=scenario_name)
            self.assertLessEqual(metrics["drift_envelope_max_rel_l2"], 1e-9, msg=scenario_name)


class TestAdvancedTransformParity(unittest.TestCase):
    """Validate advanced transformations parity (pivot/crosstab + multi-key windows)."""

    def test_advanced_transformation_parity(self):
        result = validate_advanced_transformation_parity("data/sales.csv", tolerance=1e-9)
        self.assertTrue(result.passed, msg=f"advanced parity metrics={result.metrics}")


class TestDeterministicSnapshots(unittest.TestCase):
    """Regression tests for deterministic synthetic data and snapshots."""

    def test_synthetic_data_deterministic_snapshot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path_a = os.path.join(tmpdir, "dataset_a.csv")
            path_b = os.path.join(tmpdir, "dataset_b.csv")

            generate_large_dataset(num_rows=200, output_path=path_a, seed=99, scenario="promotion_heavy")
            generate_large_dataset(num_rows=200, output_path=path_b, seed=99, scenario="promotion_heavy")

            snap_a = compute_csv_snapshot(path_a)
            snap_b = compute_csv_snapshot(path_b)

            self.assertEqual(snap_a["file_sha256"], snap_b["file_sha256"])
            self.assertEqual(snap_a["top_rows_sha256"], snap_b["top_rows_sha256"])
            self.assertEqual(snap_a["row_count"], 200)

    def test_synthetic_data_scenario_changes_snapshot(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path_a = os.path.join(tmpdir, "baseline.csv")
            path_b = os.path.join(tmpdir, "seasonal.csv")

            generate_large_dataset(num_rows=200, output_path=path_a, seed=99, scenario="baseline")
            generate_large_dataset(num_rows=200, output_path=path_b, seed=99, scenario="seasonal_spike")

            snap_a = compute_csv_snapshot(path_a)
            snap_b = compute_csv_snapshot(path_b)

            self.assertNotEqual(snap_a["file_sha256"], snap_b["file_sha256"])

    def test_snapshot_fixture_regression_with_tolerances(self):
        fixture_path = os.path.join(os.path.dirname(__file__), "fixtures", "approved_snapshots.json")
        with open(fixture_path, "r", encoding="utf-8") as fh:
            approved = json.load(fh)

        with tempfile.TemporaryDirectory() as tmpdir:
            for name, spec in approved.items():
                out_path = os.path.join(tmpdir, f"{name}.csv")
                generate_large_dataset(
                    num_rows=spec["num_rows"],
                    output_path=out_path,
                    seed=spec["seed"],
                    scenario=spec["scenario"],
                )
                actual = compute_csv_snapshot(out_path)

                self.assertEqual(actual["row_count"], spec["row_count"], msg=name)
                self.assertEqual(actual["column_count"], spec["column_count"], msg=name)
                self.assertEqual(actual["category_counts"], spec["category_counts"], msg=name)
                self.assertEqual(actual["region_counts"], spec["region_counts"], msg=name)

                # Explicit statistical regression tolerances.
                self.assertLessEqual(abs(actual["price_mean"] - spec["price_mean"]), 1e-6, msg=name)
                self.assertLessEqual(abs(actual["price_std"] - spec["price_std"]), 1e-6, msg=name)
                self.assertLessEqual(abs(actual["discount_percent_mean"] - spec["discount_percent_mean"]), 1e-6, msg=name)


if __name__ == "__main__":
    unittest.main()
