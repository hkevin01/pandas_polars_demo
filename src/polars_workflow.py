"""
Polars Data Workflow Demonstration

ID: POLARS-001
Requirement: Demonstrate core Polars capabilities with modern syntax.
Purpose: Show Polars optimization and lazy evaluation advantages.
Rationale: Polars provides columnar, parallel, and lazy execution for efficiency.

Input: CSV file with sales data
Output: Processed and analyzed DataFrames
"""

import polars as pl


def polars_basic_workflow(filepath="data/sales.csv"):
    """
    Demonstrate basic Polars workflow using lazy evaluation.
    
    Precondition: CSV file exists at filepath
    Postcondition: Returns eager DataFrame with aggregated results
    """
    df = pl.scan_csv(filepath)
    
    summary = (
        df
        .with_columns([
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
            (pl.col("quantity") * pl.col("price")).alias("revenue")
        ])
        .group_by("category")
        .agg(pl.sum("revenue").alias("total_revenue"))
        .sort("total_revenue", descending=True)
        .collect()
    )
    
    return summary


def polars_advanced_workflow(filepath="data/sales.csv"):
    """
    Advanced Polars workflow with multiple transformations.
    
    Operations: lazy evaluation, type casting, multi-level grouping, pivoting
    """
    df = pl.scan_csv(filepath)
    
    # Chain operations with lazy evaluation
    summary = (
        df
        .with_columns([
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
            (pl.col("quantity") * pl.col("price")).alias("revenue"),
            (pl.col("quantity") * pl.col("price") * 0.25).alias("profit_margin")
        ])
        .group_by(["category", "region"])
        .agg([
            pl.sum("revenue"),
            pl.sum("profit_margin"),
            pl.sum("quantity"),
            pl.mean("price")
        ])
        .collect()
    )
    
    # Pivot operation
    pivot = (
        pl.scan_csv(filepath)
        .with_columns([
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
            (pl.col("quantity") * pl.col("price")).alias("revenue")
        ])
        .group_by("category")
        .agg(pl.sum("revenue").alias("revenue_by_category"))
        .collect()
    )
    
    return summary, pivot


def polars_cleaning_demo(filepath="data/sales.csv"):
    """
    Showcase Polars data cleaning with efficient operations.
    """
    df = pl.read_csv(filepath)
    
    print(f"Original shape: {df.shape}")
    print(f"Null counts:\n{df.null_count()}")
    
    # Clean data: drop nulls, type conversions
    df_clean = (
        df
        .drop_nulls()
        .with_columns([
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
            pl.col("quantity").cast(pl.Int32),
            pl.col("price").cast(pl.Float64)
        ])
        .filter(pl.col("price") <= 2000)
    )
    
    print(f"Cleaned shape: {df_clean.shape}")
    print(f"Data types:\n{df_clean.schema}")
    
    return df_clean


def polars_feature_engineering(filepath="data/sales.csv"):
    """
    Demonstrate feature engineering with Polars.
    """
    df = (
        pl.scan_csv(filepath)
        .with_columns([
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
        ])
        .drop_nulls()
        .with_columns([
            (pl.col("quantity") * pl.col("price")).alias("revenue"),
            (pl.col("quantity") * pl.col("price") / pl.col("quantity"))
            .alias("revenue_per_unit"),
            pl.col("date").dt.month().alias("month"),
            pl.col("date").dt.strftime("%A").alias("day_of_week"),
            (
                pl.col("quantity") * pl.col("price") >
                (pl.col("quantity") * pl.col("price")).median()
            ).cast(pl.Int32).alias("is_high_value"),
            pl.when(pl.col("price") <= 50)
            .then(pl.lit("Budget"))
            .when(pl.col("price") <= 200)
            .then(pl.lit("Standard"))
            .when(pl.col("price") <= 500)
            .then(pl.lit("Premium"))
            .otherwise(pl.lit("Luxury"))
            .alias("price_tier"),
            pl.col("region").cast(pl.Categorical).to_physical().alias("region_code"),
        ])
        .collect()
        .select([
            "date",
            "revenue",
            "revenue_per_unit",
            "month",
            "is_high_value",
            "price_tier",
            "region_code",
        ])
    )
    
    return df


def polars_eda(filepath="data/sales.csv"):
    """
    Exploratory Data Analysis with Polars lazy evaluation.
    
    Returns: Summary statistics and insights
    """
    df = (
        pl.scan_csv(filepath)
        .with_columns([
            pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"),
            (pl.col("quantity") * pl.col("price")).alias("revenue")
        ])
        .drop_nulls()
        .collect()
    )
    
    summary = {
        "total_rows": len(df),
        "total_revenue": df["revenue"].sum(),
        "average_revenue": df["revenue"].mean(),
        "categories": df["category"].unique().to_list(),
        "regions": df["region"].unique().to_list(),
        "date_range": f"{df['date'].min()} to {df['date'].max()}",
        "revenue_by_category": (
            df.group_by("category")
            .agg(pl.sum("revenue").alias("total"))
            .to_dict(as_series=False)
        ),
        "revenue_by_region": (
            df.group_by("region")
            .agg(pl.sum("revenue").alias("total"))
            .to_dict(as_series=False)
        ),
    }
    
    return summary


if __name__ == "__main__":
    print("Polars Basic Workflow:")
    result = polars_basic_workflow()
    print(result)
    
    print("\nPolars Feature Engineering:")
    features = polars_feature_engineering()
    print(features.head())
    
    print("\nPolars EDA:")
    eda_results = polars_eda()
    for key, value in eda_results.items():
        print(f"  {key}: {value}")
