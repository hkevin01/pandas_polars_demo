# Quick Start Guide

Get up and running with Pandas vs Polars demos in 5 minutes!

## Step 1: Install Dependencies

```bash
cd /home/kevin/Projects/pandas_polars_demo
pip install -r requirements.txt
```

If you encounter issues, you can install individually:

```bash
pip install pandas polars numpy
```

## Step 2: Run Your First Demo

### Option A: See Both Frameworks in Action

```bash
# Pandas workflow
python src/pandas_workflow.py

# Polars workflow
python src/polars_workflow.py
```

You'll see similar outputs with different execution styles.

### Option B: Quick Benchmark Comparison

```bash
python src/benchmark.py
```

This runs standard benchmarks and shows speedup ratios.

### Option C: ETL Pipeline Demo

```bash
python src/etl_pipeline.py
```

See a complete Extract-Transform-Load workflow.

### Option D: ML Data Preparation

```bash
python src/ml_prep.py
```

Feature engineering for machine learning models.

### Option E: Large Dataset Performance

```bash
python src/large_scale_benchmark.py
```

Generate synthetic data and compare performance at scale.

## Step 3: Run Tests

```bash
python -m pytest tests/
# or
python -m unittest discover tests/
```

## Understanding the Results

### Small Dataset (15 rows)
Both frameworks perform similarly - overhead doesn't matter.

### Medium Dataset (10,000+ rows)
Polars shows 2-3x speedup on typical operations.

### Large Dataset (100,000+ rows)
Polars shows 10-15x speedup, especially on aggregations.

## Next Steps

1. **Read the README.md** - Full documentation and explanations
2. **Explore the code** - Look at `src/` for real examples
3. **Run the benchmarks** - See performance in action
4. **Try your own data** - Modify examples with your datasets

## Troubleshooting

**Issue:** ModuleNotFoundError: No module named 'pandas'

**Solution:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Issue:** Polars slower than Pandas on small data

**This is expected!** Lazy evaluation has overhead. Try with larger datasets.

**Issue:** Out of memory errors

**Solution:** Use `large_scale_benchmark.py` with smaller row counts:
```python
benchmark = LargeScaleBenchmark(num_rows=10000)
```

## File Descriptions

| File | Purpose |
|------|---------|
| `pandas_workflow.py` | Core Pandas examples and workflows |
| `polars_workflow.py` | Equivalent Polars workflows |
| `benchmark.py` | Standard performance comparison |
| `etl_pipeline.py` | ETL pipeline implementation |
| `ml_prep.py` | Machine learning data prep |
| `large_scale_benchmark.py` | Large dataset performance tests |
| `utils.py` | Shared utilities and helpers |

## Need Help?

- Check the main README.md
- Look at the docstrings in each Python file
- Review the workflow examples in the code
- Check the results/ folder for outputs

Happy learning!
