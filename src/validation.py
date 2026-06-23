"""
Validation and numerical parity checks for Pandas vs Polars outputs.

ID: VALIDATION-001
Requirement: Verify that speed comparisons are backed by equivalent results.
Purpose: Quantify correctness with explicit error formulas and tolerances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
from datetime import date, datetime

from src.pandas_workflow import pandas_basic_workflow, pandas_eda, pandas_feature_engineering
from src.polars_workflow import polars_basic_workflow, polars_eda, polars_feature_engineering
from src.ml_prep import PandasMLPrep, PolarsMLPrep, compute_model_readiness_metrics


EPSILON = 1e-12


@dataclass
class ValidationResult:
    """Container for validation status and computed metrics."""

    passed: bool
    metrics: Dict[str, float]
    details: str


def _to_pandas(df_obj):
    """Normalize input DataFrame object to pandas DataFrame."""
    if isinstance(df_obj, pd.DataFrame):
        return df_obj

    if hasattr(df_obj, "to_dict"):
        try:
            return pd.DataFrame(df_obj.to_dict(as_series=False))
        except TypeError:
            pass

    if hasattr(df_obj, "to_pandas"):
        return df_obj.to_pandas()

    raise TypeError("Unsupported dataframe type for conversion to pandas")


def _normalize_dtype_name(dtype_obj) -> str:
    dt = str(dtype_obj).lower()
    if "int" in dt:
        return "int"
    if "float" in dt or "double" in dt:
        return "float"
    if "bool" in dt:
        return "bool"
    if "datetime" in dt or "date" in dt:
        return "datetime"
    if "category" in dt:
        return "category"
    if "string" in dt or "utf" in dt or "object" in dt or dt == "str":
        return "string"
    return dt


def _infer_series_semantic_dtype(series: pd.Series) -> str:
    """Infer semantic dtype, including object columns carrying typed values."""
    base = _normalize_dtype_name(series.dtype)
    if base != "string":
        return base

    non_null = series.dropna()
    if len(non_null) == 0:
        return base

    sample = non_null.iloc[0]
    if isinstance(sample, (date, datetime, np.datetime64, pd.Timestamp)):
        return "datetime"
    if isinstance(sample, (bool, np.bool_)):
        return "bool"
    if isinstance(sample, (int, np.integer)):
        return "int"
    if isinstance(sample, (float, np.floating)):
        return "float"
    return base


def _dtypes_compatible(left_dtype: str, right_dtype: str) -> bool:
    if left_dtype == right_dtype:
        return True
    # Categorical values may roundtrip as strings via pyarrow-free conversions.
    if {left_dtype, right_dtype} == {"category", "string"}:
        return True
    return False


def _ks_max_cdf_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov style max CDF distance in NumPy only."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    y = np.sort(np.asarray(y, dtype=np.float64))

    if x.size == 0 and y.size == 0:
        return 0.0

    points = np.unique(np.concatenate([x, y]))
    cdf_x = np.searchsorted(x, points, side="right") / max(len(x), 1)
    cdf_y = np.searchsorted(y, points, side="right") / max(len(y), 1)
    return float(np.max(np.abs(cdf_x - cdf_y)))


def compute_distribution_metrics(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute distribution-level drift metrics between two vectors."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    q_levels = [0.1, 0.25, 0.5, 0.75, 0.9]
    metrics = {}
    for q in q_levels:
        qx = float(np.quantile(x, q))
        qy = float(np.quantile(y, q))
        metrics[f"q{int(q*100)}_abs_drift"] = abs(qx - qy)

    metrics["mean_abs_drift"] = abs(float(np.mean(x)) - float(np.mean(y)))
    metrics["std_abs_drift"] = abs(float(np.std(x)) - float(np.std(y)))
    metrics["ks_max_cdf_distance"] = _ks_max_cdf_distance(x, y)
    return metrics


def validate_schema_parity(
    pandas_df,
    polars_df,
    required_columns: Iterable[str] | None = None,
    null_ratio_tolerance: float = 0.0,
) -> ValidationResult:
    """
    Validate schema parity across frameworks.

    Checks:
    - required columns presence
    - normalized dtype compatibility
    - nullable behavior by column null ratio
    - categorical domain consistency for string/category columns
    """
    left = _to_pandas(pandas_df)
    right = _to_pandas(polars_df)

    left_cols = set(left.columns)
    right_cols = set(right.columns)

    if required_columns is None:
        required_columns = sorted(left_cols.intersection(right_cols))
    required_columns = list(required_columns)

    missing_left = [c for c in required_columns if c not in left_cols]
    missing_right = [c for c in required_columns if c not in right_cols]

    dtype_mismatches = 0
    null_ratio_mismatches = 0
    categorical_mismatches = 0

    for col in required_columns:
        if col not in left.columns or col not in right.columns:
            continue

        left_dtype = _infer_series_semantic_dtype(left[col])
        right_dtype = _infer_series_semantic_dtype(right[col])
        if not _dtypes_compatible(left_dtype, right_dtype):
            dtype_mismatches += 1

        left_null_ratio = float(left[col].isna().mean())
        right_null_ratio = float(right[col].isna().mean())
        if abs(left_null_ratio - right_null_ratio) > null_ratio_tolerance:
            null_ratio_mismatches += 1

        if left_dtype in {"string", "category"}:
            left_values = set(left[col].dropna().astype(str).unique().tolist())
            right_values = set(right[col].dropna().astype(str).unique().tolist())
            if left_values != right_values:
                categorical_mismatches += 1

    passed = (
        len(missing_left) == 0
        and len(missing_right) == 0
        and dtype_mismatches == 0
        and null_ratio_mismatches == 0
        and categorical_mismatches == 0
    )

    details = "Schema parity passed" if passed else "Schema parity failed"
    metrics = {
        "missing_left": float(len(missing_left)),
        "missing_right": float(len(missing_right)),
        "dtype_mismatches": float(dtype_mismatches),
        "null_ratio_mismatches": float(null_ratio_mismatches),
        "categorical_mismatches": float(categorical_mismatches),
    }
    return ValidationResult(passed=passed, metrics=metrics, details=details)


def _series_has_only_integral_floats(series: pd.Series) -> bool:
    vals = series.dropna().to_numpy(dtype=np.float64)
    if vals.size == 0:
        return True
    return bool(np.all(np.isclose(vals, np.round(vals), rtol=0.0, atol=1e-12)))


def validate_strict_schema_contracts(
    pandas_df,
    polars_df,
    required_columns: Iterable[str] | None = None,
    enforce_no_float_promotion: bool = True,
) -> ValidationResult:
    """
    Enforce strict schema contracts, including nullable-int vs float promotion checks.

    Contract rules:
    - Required columns must exist in both frames.
    - Logical dtypes should match exactly after normalization.
    - Unintended float promotion is flagged when one side is float and the other is int,
      while all float values are integral (suggesting avoidable coercion).
    - Nullability parity is enforced by exact null ratio match.
    """
    left = _to_pandas(pandas_df)
    right = _to_pandas(polars_df)

    if required_columns is None:
        required_columns = sorted(set(left.columns).intersection(set(right.columns)))
    required_columns = list(required_columns)

    missing_left = [c for c in required_columns if c not in left.columns]
    missing_right = [c for c in required_columns if c not in right.columns]

    dtype_mismatches = 0
    nullability_mismatches = 0
    float_promotion_flags = 0

    for col in required_columns:
        if col not in left.columns or col not in right.columns:
            continue

        l_dtype = _infer_series_semantic_dtype(left[col])
        r_dtype = _infer_series_semantic_dtype(right[col])
        if not _dtypes_compatible(l_dtype, r_dtype):
            dtype_mismatches += 1

        l_null_ratio = float(left[col].isna().mean())
        r_null_ratio = float(right[col].isna().mean())
        if l_null_ratio != r_null_ratio:
            nullability_mismatches += 1

        if enforce_no_float_promotion:
            mismatch_pair = {l_dtype, r_dtype} == {"int", "float"}
            if mismatch_pair:
                l_is_promoted = l_dtype == "float" and _series_has_only_integral_floats(left[col])
                r_is_promoted = r_dtype == "float" and _series_has_only_integral_floats(right[col])
                if l_is_promoted or r_is_promoted:
                    float_promotion_flags += 1

    passed = (
        len(missing_left) == 0
        and len(missing_right) == 0
        and dtype_mismatches == 0
        and nullability_mismatches == 0
        and float_promotion_flags == 0
    )

    return ValidationResult(
        passed=passed,
        metrics={
            "missing_left": float(len(missing_left)),
            "missing_right": float(len(missing_right)),
            "dtype_mismatches": float(dtype_mismatches),
            "nullability_mismatches": float(nullability_mismatches),
            "float_promotion_flags": float(float_promotion_flags),
        },
        details="Strict schema contracts passed" if passed else "Strict schema contracts failed",
    )


def validate_distribution_parity(
    pandas_df,
    polars_df,
    numeric_columns: Iterable[str],
    quantile_drift_tolerance: float = 1e-9,
    ks_tolerance: float = 1e-9,
) -> ValidationResult:
    """Validate distribution parity on selected numeric columns."""
    left = _to_pandas(pandas_df)
    right = _to_pandas(polars_df)

    all_metrics: Dict[str, float] = {}
    worst_quantile_drift = 0.0
    worst_ks = 0.0

    for col in numeric_columns:
        dist_metrics = compute_distribution_metrics(
            left[col].to_numpy(dtype=np.float64),
            right[col].to_numpy(dtype=np.float64),
        )
        for m_name, m_value in dist_metrics.items():
            all_metrics[f"{col}_{m_name}"] = m_value
            if "_abs_drift" in m_name:
                worst_quantile_drift = max(worst_quantile_drift, m_value)
        worst_ks = max(worst_ks, dist_metrics["ks_max_cdf_distance"])

    passed = worst_quantile_drift <= quantile_drift_tolerance and worst_ks <= ks_tolerance
    details = "Distribution parity passed" if passed else "Distribution parity failed"
    return ValidationResult(passed=passed, metrics=all_metrics, details=details)


def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = EPSILON) -> Dict[str, float]:
    """
    Compute numerical error metrics used for parity validation.

    Formulas:
      MAE   = mean(|y_true - y_pred|)
      RMSE  = sqrt(mean((y_true - y_pred)^2))
      MAPE  = mean(|err| / max(|y_true|, epsilon)) * 100
      sMAPE = mean(2*|err| / (|y_true| + |y_pred| + epsilon)) * 100
      RelL2 = ||err||_2 / (||y_true||_2 + epsilon)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")

    err = y_true - y_pred
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    max_abs_error = float(np.max(abs_err)) if abs_err.size else 0.0

    denom_mape = np.maximum(np.abs(y_true), epsilon)
    mape = float(np.mean(abs_err / denom_mape) * 100.0)

    smape_denom = np.abs(y_true) + np.abs(y_pred) + epsilon
    smape = float(np.mean((2.0 * abs_err) / smape_denom) * 100.0)

    rel_l2 = float(np.linalg.norm(err, ord=2) / (np.linalg.norm(y_true, ord=2) + epsilon))

    return {
        "mae": mae,
        "rmse": rmse,
        "max_abs_error": max_abs_error,
        "mape_pct": mape,
        "smape_pct": smape,
        "relative_l2": rel_l2,
    }


def _align_frames(
    left_df,
    right_df,
    key_columns: Iterable[str],
    value_columns: Iterable[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Align two grouped frames by key columns so values can be compared directly."""
    left_pd = _to_pandas(left_df)
    right_pd = _to_pandas(right_df)

    key_columns = list(key_columns)
    value_columns = list(value_columns)

    left_pd = left_pd[key_columns + value_columns].copy()
    right_pd = right_pd[key_columns + value_columns].copy()

    for col in key_columns:
        left_pd[col] = left_pd[col].astype(str)
        right_pd[col] = right_pd[col].astype(str)

    left_pd = left_pd.sort_values(key_columns).reset_index(drop=True)
    right_pd = right_pd.sort_values(key_columns).reset_index(drop=True)

    return left_pd, right_pd


def compare_grouped_results(
    pandas_df,
    polars_df,
    key_columns: Iterable[str],
    value_columns: Iterable[str],
) -> Dict[str, Dict[str, float]]:
    """Compare grouped outputs column-by-column using error metrics."""
    left_pd, right_pd = _align_frames(pandas_df, polars_df, key_columns, value_columns)

    if len(left_pd) != len(right_pd):
        raise ValueError("Mismatched row counts after alignment")

    metrics_by_column: Dict[str, Dict[str, float]] = {}
    for value_col in value_columns:
        metrics_by_column[value_col] = compute_error_metrics(
            left_pd[value_col].to_numpy(dtype=np.float64),
            right_pd[value_col].to_numpy(dtype=np.float64),
        )

    return metrics_by_column


def validate_basic_workflow_equivalence(
    filepath: str = "data/sales.csv",
    relative_l2_tolerance: float = 1e-9,
) -> ValidationResult:
    """Validate revenue aggregation parity for basic workflows."""
    pandas_out = pandas_basic_workflow(filepath)
    polars_out = polars_basic_workflow(filepath)

    metrics = compare_grouped_results(
        pandas_out,
        polars_out,
        key_columns=["category"],
        value_columns=["total_revenue"],
    )["total_revenue"]

    passed = metrics["relative_l2"] <= relative_l2_tolerance
    details = (
        "Basic workflow parity passed"
        if passed
        else "Basic workflow parity failed: relative_l2 exceeds tolerance"
    )
    return ValidationResult(passed=passed, metrics=metrics, details=details)


def validate_feature_engineering_equivalence(
    filepath: str = "data/sales.csv",
    relative_l2_tolerance: float = 1e-9,
) -> ValidationResult:
    """Validate key numeric features are equivalent between frameworks."""
    pandas_features = pandas_feature_engineering(filepath)
    polars_features = _to_pandas(polars_feature_engineering(filepath))

    compare_cols = ["revenue", "revenue_per_unit", "month", "is_high_value"]
    pandas_num = pandas_features[compare_cols].copy().astype(float)
    polars_num = polars_features[compare_cols].copy().astype(float)

    if len(pandas_num) != len(polars_num):
        return ValidationResult(
            passed=False,
            metrics={"row_count_pandas": float(len(pandas_num)), "row_count_polars": float(len(polars_num))},
            details="Feature engineering parity failed: row counts differ",
        )

    metrics = {}
    worst_rel_l2 = 0.0
    for col in compare_cols:
        col_metrics = compute_error_metrics(
            pandas_num[col].to_numpy(),
            polars_num[col].to_numpy(),
        )
        metrics[f"{col}_relative_l2"] = col_metrics["relative_l2"]
        metrics[f"{col}_rmse"] = col_metrics["rmse"]
        worst_rel_l2 = max(worst_rel_l2, col_metrics["relative_l2"])

    passed = worst_rel_l2 <= relative_l2_tolerance
    details = (
        "Feature engineering parity passed"
        if passed
        else "Feature engineering parity failed: at least one column exceeds tolerance"
    )

    schema_check = validate_schema_parity(
        pandas_features,
        polars_features,
        required_columns=pandas_features.columns,
        null_ratio_tolerance=0.0,
    )

    strict_schema_check = validate_strict_schema_contracts(
        pandas_features,
        polars_features,
        required_columns=pandas_features.columns,
        enforce_no_float_promotion=True,
    )

    distribution_check = validate_distribution_parity(
        pandas_num,
        polars_num,
        numeric_columns=compare_cols,
        quantile_drift_tolerance=1e-9,
        ks_tolerance=1e-9,
    )

    merged_metrics = {**metrics}
    merged_metrics.update({f"schema_{k}": v for k, v in schema_check.metrics.items()})
    merged_metrics.update({f"strict_schema_{k}": v for k, v in strict_schema_check.metrics.items()})
    merged_metrics.update({f"dist_{k}": v for k, v in distribution_check.metrics.items()})

    final_passed = passed and schema_check.passed and strict_schema_check.passed and distribution_check.passed
    final_details = (
        "Feature engineering parity passed"
        if final_passed
        else "Feature engineering parity failed: numeric, schema, or distribution checks failed"
    )
    return ValidationResult(passed=final_passed, metrics=merged_metrics, details=final_details)


def validate_advanced_transformation_parity(
    filepath: str = "data/sales.csv",
    tolerance: float = 1e-9,
) -> ValidationResult:
    """
    Validate parity for advanced transforms:
    - multi-key aggregation
    - pivot/crosstab equivalents
    - multi-key rolling window analytics
    """
    pdf = pd.read_csv(filepath)
    pdf["date"] = pd.to_datetime(pdf["date"])
    pdf = pdf.dropna().copy()
    pdf["revenue"] = pdf["quantity"] * pdf["price"]
    pdf["profit_margin"] = pdf["revenue"] * 0.25

    p_summary = (
        pdf.groupby(["category", "region"], as_index=False)
        .agg(
            revenue_sum=("revenue", "sum"),
            profit_sum=("profit_margin", "sum"),
            quantity_sum=("quantity", "sum"),
            price_mean=("price", "mean"),
        )
    )
    p_pivot = (
        p_summary.pivot_table(
            index="category",
            columns="region",
            values="revenue_sum",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
    )
    p_crosstab = pd.crosstab(pdf["category"], pdf["region"]).reset_index()

    p_window = pdf.sort_values(["category", "region", "date"]).copy()
    p_window["rolling_rev_3"] = (
        p_window.groupby(["category", "region"])["revenue"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
    )
    p_window_out = (
        p_window.groupby(["category", "region"], as_index=False)
        .agg(rolling_last=("rolling_rev_3", "last"), revenue_mean=("revenue", "mean"))
    )

    ldf = (
        pl.scan_csv(filepath)
        .with_columns([
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
            (pl.col("quantity") * pl.col("price")).alias("revenue"),
            (pl.col("quantity") * pl.col("price") * 0.25).alias("profit_margin"),
        ])
        .drop_nulls()
    )
    ldf_eager = ldf.collect()

    l_summary = (
        ldf_eager.group_by(["category", "region"])
        .agg([
            pl.sum("revenue").alias("revenue_sum"),
            pl.sum("profit_margin").alias("profit_sum"),
            pl.sum("quantity").alias("quantity_sum"),
            pl.mean("price").alias("price_mean"),
        ])
    )
    l_pivot = l_summary.pivot(on="region", index="category", values="revenue_sum", aggregate_function="sum")
    l_crosstab = (
        ldf_eager.group_by(["category", "region"])
        .agg(pl.len().alias("count"))
        .pivot(on="region", index="category", values="count", aggregate_function="sum")
        .fill_null(0)
    )

    l_window_out = (
        ldf_eager
        .sort(["category", "region", "date"])
        .with_columns(
            pl.col("revenue")
            .rolling_mean(window_size=3, min_samples=1)
            .over(["category", "region"])
            .alias("rolling_rev_3")
        )
        .group_by(["category", "region"])
        .agg([
            pl.col("rolling_rev_3").last().alias("rolling_last"),
            pl.col("revenue").mean().alias("revenue_mean"),
        ])
    )

    summary_metrics = compare_grouped_results(
        p_summary,
        l_summary,
        key_columns=["category", "region"],
        value_columns=["revenue_sum", "profit_sum", "quantity_sum", "price_mean"],
    )

    # Normalize pivot and crosstab into keyed long form for robust comparisons.
    p_pivot_long = p_pivot.melt(id_vars=["category"], var_name="region", value_name="value")
    l_pivot_long = _to_pandas(l_pivot).melt(id_vars=["category"], var_name="region", value_name="value")
    pivot_metrics = compare_grouped_results(
        p_pivot_long,
        l_pivot_long,
        key_columns=["category", "region"],
        value_columns=["value"],
    )["value"]

    p_cross_long = p_crosstab.melt(id_vars=["category"], var_name="region", value_name="value")
    l_cross_long = _to_pandas(l_crosstab).melt(id_vars=["category"], var_name="region", value_name="value")
    crosstab_metrics = compare_grouped_results(
        p_cross_long,
        l_cross_long,
        key_columns=["category", "region"],
        value_columns=["value"],
    )["value"]

    window_metrics = compare_grouped_results(
        p_window_out,
        l_window_out,
        key_columns=["category", "region"],
        value_columns=["rolling_last", "revenue_mean"],
    )

    worst_rel_l2 = 0.0
    merged = {}

    for metric_name, vals in summary_metrics.items():
        merged.update({f"summary_{metric_name}_{k}": v for k, v in vals.items()})
        worst_rel_l2 = max(worst_rel_l2, vals["relative_l2"])

    merged.update({f"pivot_{k}": v for k, v in pivot_metrics.items()})
    merged.update({f"crosstab_{k}": v for k, v in crosstab_metrics.items()})
    worst_rel_l2 = max(worst_rel_l2, pivot_metrics["relative_l2"], crosstab_metrics["relative_l2"])

    for metric_name, vals in window_metrics.items():
        merged.update({f"window_{metric_name}_{k}": v for k, v in vals.items()})
        worst_rel_l2 = max(worst_rel_l2, vals["relative_l2"])

    passed = worst_rel_l2 <= tolerance
    return ValidationResult(
        passed=passed,
        metrics=merged,
        details="Advanced transformation parity passed" if passed else "Advanced transformation parity failed",
    )


def validate_model_readiness_parity(
    filepath: str = "data/sales.csv",
    tolerance: float = 0.05,
) -> ValidationResult:
    """Validate parity of model-readiness metrics after robust preprocessing."""
    p_prep = PandasMLPrep(filepath)
    l_prep = PolarsMLPrep(filepath)

    p_prep.load_and_clean().create_features().prepare_train_test()
    l_prep.load_and_clean().create_features().prepare_train_test()

    p_metrics = compute_model_readiness_metrics(*p_prep.get_features())
    l_metrics = compute_model_readiness_metrics(*l_prep.get_features())

    metric_keys = [
        "max_abs_corr_offdiag",
        "high_corr_pairs",
        "sparsity_ratio",
        "class_balance_ratio",
        "class_balance_drift",
    ]
    abs_deltas = {
        f"{k}_abs_delta": abs(float(p_metrics[k]) - float(l_metrics[k]))
        for k in metric_keys
    }
    worst_delta = max(abs_deltas.values()) if abs_deltas else 0.0

    passed = worst_delta <= tolerance
    return ValidationResult(
        passed=passed,
        metrics=abs_deltas,
        details="Model-readiness parity passed" if passed else "Model-readiness parity failed",
    )


def validate_eda_summary_equivalence(
    filepath: str = "data/sales.csv",
    float_tolerance: float = 1e-9,
) -> ValidationResult:
    """Validate parity for high-level EDA summary statistics."""
    p_eda = pandas_eda(filepath)
    l_eda = polars_eda(filepath)

    rows_match = p_eda["total_rows"] == l_eda["total_rows"]
    total_revenue_delta = float(abs(p_eda["total_revenue"] - l_eda["total_revenue"]))
    average_revenue_delta = float(abs(p_eda["average_revenue"] - l_eda["average_revenue"]))

    passed = rows_match and total_revenue_delta <= float_tolerance and average_revenue_delta <= float_tolerance
    details = "EDA parity passed" if passed else "EDA parity failed"
    metrics = {
        "rows_match": float(rows_match),
        "total_revenue_abs_delta": total_revenue_delta,
        "average_revenue_abs_delta": average_revenue_delta,
    }
    return ValidationResult(passed=passed, metrics=metrics, details=details)


def run_validation_suite(filepath: str = "data/sales.csv") -> Dict[str, ValidationResult]:
    """Run all parity validations and return per-test results."""
    return {
        "basic_workflow": validate_basic_workflow_equivalence(filepath),
        "feature_engineering": validate_feature_engineering_equivalence(filepath),
        "eda_summary": validate_eda_summary_equivalence(filepath),
        "advanced_transforms": validate_advanced_transformation_parity(filepath),
        "model_readiness": validate_model_readiness_parity(filepath),
    }
