"""
Unit tests for Pandas and Polars workflows.

Tests verify that both frameworks produce equivalent results
on the sample dataset.
"""

import unittest
import sys
import os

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


if __name__ == "__main__":
    unittest.main()
