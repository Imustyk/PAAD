#!/usr/bin/env python3
"""
Minimal working demo of the AI Developer Performance Analysis system
Works with basic Python without requiring heavy dependencies.
"""

import os
import sys
import csv
import json
import statistics
from pathlib import Path

def load_csv_data(filepath):
    """Load CSV data without pandas."""
    data = []
    headers = []
    try:
        with open(filepath, 'r') as f:
            reader = csv.reader(f)
            headers = next(reader)  # First row is headers
            for row in reader:
                if row:  # Skip empty rows
                    data.append([float(x) if x.replace('.', '').replace('-', '').isdigit() else x for x in row])
        return headers, data
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return [], []

def calculate_basic_stats(data, headers):
    """Calculate basic statistics for numerical columns."""
    if not data:
        return {}

    # Identify numerical columns
    num_cols = {}
    for i, header in enumerate(headers):
        try:
            values = [row[i] for row in data if isinstance(row[i], (int, float))]
            if len(values) > 0:
                num_cols[header] = values
        except:
            continue

    stats = {}
    for col, values in num_cols.items():
        try:
            stats[col] = {
                'count': len(values),
                'mean': statistics.mean(values),
                'median': statistics.median(values),
                'std': statistics.stdev(values) if len(values) > 1 else 0,
                'min': min(values),
                'max': max(values),
                'range': max(values) - min(values)
            }
        except:
            continue

    return stats

def calculate_correlations(data, headers, target_col='Task_Success_Rate'):
    """Calculate correlations with target variable."""
    if not data or target_col not in headers:
        return {}

    # Get target column index and values
    target_idx = headers.index(target_col)
    target_values = [row[target_idx] for row in data if isinstance(row[target_idx], (int, float))]

    if not target_values:
        return {}

    correlations = {}
    for i, header in enumerate(headers):
        if header == target_col:
            continue

        try:
            col_values = [row[i] for row in data if isinstance(row[i], (int, float))]
            if len(col_values) == len(target_values):
                # Calculate Pearson correlation manually
                n = len(col_values)
                sum_x = sum(col_values)
                sum_y = sum(target_values)
                sum_xy = sum(x * y for x, y in zip(col_values, target_values))
                sum_x2 = sum(x**2 for x in col_values)
                sum_y2 = sum(y**2 for y in target_values)

                numerator = n * sum_xy - sum_x * sum_y
                denominator = ((n * sum_x2 - sum_x**2) * (n * sum_y2 - sum_y**2)) ** 0.5

                if denominator != 0:
                    corr = numerator / denominator
                    correlations[header] = round(corr, 4)
        except:
            continue

    return dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True))

def create_simple_visualization(stats, correlations):
    """Create simple text-based visualizations."""
    print("\n" + "="*60)
    print("📊 BASIC STATISTICS SUMMARY")
    print("="*60)

    for col, stat in list(stats.items())[:5]:  # Show first 5 columns
        print(f"\n{col}:")
        print(f"  Count: {stat['count']}")
        print(f"  Mean: {stat['mean']:.2f}")
        print(f"  Median: {stat['median']:.2f}")
        print(f"  Std Dev: {stat['std']:.2f}")
        print(f"  Range: {stat['min']:.2f} - {stat['max']:.2f}")

    print("\n" + "="*60)
    print("🔗 TOP CORRELATIONS WITH TASK SUCCESS RATE")
    print("="*60)

    for col, corr in list(correlations.items())[:10]:  # Top 10 correlations
        strength = "🔴 Strong" if abs(corr) > 0.7 else "🟠 Moderate" if abs(corr) > 0.4 else "🟢 Weak"
        direction = "📈 Positive" if corr > 0 else "📉 Negative"
        print(f"  {col}: {corr:.3f} ({strength}, {direction})")

def analyze_outliers(data, headers):
    """Simple outlier detection using IQR method."""
    outliers = {}

    for i, header in enumerate(headers):
        try:
            values = [row[i] for row in data if isinstance(row[i], (int, float))]
            if len(values) < 4:  # Need at least 4 values for quartiles
                continue

            values.sort()
            q1 = values[len(values)//4]
            q3 = values[3*len(values)//4]
            iqr = q3 - q1

            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outlier_values = [v for v in values if v < lower_bound or v > upper_bound]
            outliers[header] = {
                'count': len(outlier_values),
                'percentage': len(outlier_values) / len(values) * 100,
                'bounds': (lower_bound, upper_bound)
            }
        except:
            continue

    return outliers

def main():
    print("🚀 AI DEVELOPER PERFORMANCE ANALYSIS - MINIMAL DEMO")
    print("Working with basic Python (no heavy dependencies required)")
    print()

    # Check for data files
    data_dir = Path("data/processed")
    csv_files = list(data_dir.glob("*.csv")) if data_dir.exists() else []

    if not csv_files:
        print("❌ No processed data files found. Please run the Jupyter notebooks first.")
        print("Expected files:")
        print("  - data/processed/processed_clean.csv")
        return

    print(f"✅ Found {len(csv_files)} processed data files:")
    for f in csv_files:
        print(f"  - {f.name}")

    # Load and analyze the clean data
    clean_data_file = data_dir / "processed_clean.csv"
    if clean_data_file.exists():
        print(f"\n📂 Loading {clean_data_file.name}...")

        headers, data = load_csv_data(clean_data_file)

        if not data:
            print("❌ Failed to load data")
            return

        print(f"✅ Loaded {len(data)} rows with {len(headers)} columns")
        print(f"Columns: {', '.join(headers[:5])}{'...' if len(headers) > 5 else ''}")

        # Basic statistics
        stats = calculate_basic_stats(data, headers)

        # Correlations
        correlations = calculate_correlations(data, headers)

        # Outliers
        outliers = analyze_outliers(data, headers)

        # Display results
        create_simple_visualization(stats, correlations)

        # Outlier summary
        print("\n" + "="*60)
        print("🚨 OUTLIER ANALYSIS")
        print("="*60)

        significant_outliers = {k: v for k, v in outliers.items() if v['percentage'] > 5}
        if significant_outliers:
            for col, info in list(significant_outliers.items())[:5]:
                print(f"  {col}: {info['count']} outliers ({info['percentage']:.1f}%)")
        else:
            print("  No significant outliers detected (>5%)")

        # Key insights
        print("\n" + "="*60)
        print("💡 KEY INSIGHTS")
        print("="*60)

        # Find strongest positive and negative correlations
        if correlations:
            pos_corr = max(correlations.items(), key=lambda x: x[1])
            neg_corr = min(correlations.items(), key=lambda x: x[1])

            print(f"📈 Strongest positive correlation: {pos_corr[0]} ({pos_corr[1]:.3f})")
            print(f"📉 Strongest negative correlation: {neg_corr[0]} ({neg_corr[1]:.3f})")

        # Performance summary
        if 'Task_Success_Rate' in stats:
            tsr_stats = stats['Task_Success_Rate']
            print("\n🎯 Task Success Rate Summary:")
            print(f"  Average: {tsr_stats['mean']:.1f}%")
            print(f"  Range: {tsr_stats['min']:.1f}% - {tsr_stats['max']:.1f}%")
            print(f"  Most common range: {tsr_stats['median']:.1f}% ± {tsr_stats['std']:.1f}%")

        print("\n" + "="*60)
        print("✅ ANALYSIS COMPLETE")
        print("="*60)
        print("This demonstrates the core functionality of the AI Developer")
        print("Performance Analysis system using only basic Python libraries.")
        print()
        print("To run the full interactive web application:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run: streamlit run app/streamlit_app.py")
        print("3. Open http://localhost:8501 in your browser")

    else:
        print(f"❌ {clean_data_file.name} not found")
        print("Please run the preprocessing notebook to generate processed data.")

if __name__ == "__main__":
    main()
