#!/usr/bin/env python3
"""
Simple heatmap demonstration using basic Python (no pandas dependency)
Shows correlation matrix for the AI Developer Performance dataset
"""

import csv
import statistics
import matplotlib.pyplot as plt
import seaborn as sns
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
                    # Convert to float if possible, keep as string otherwise
                    processed_row = []
                    for x in row:
                        try:
                            processed_row.append(float(x))
                        except ValueError:
                            processed_row.append(x)
                    data.append(processed_row)
        return headers, data
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return [], []

def calculate_correlations(data, headers, target_col='Task_Success_Rate'):
    """Calculate correlations with target variable."""
    if target_col not in headers:
        print(f"Error: Target column '{target_col}' not found")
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
                    correlations[header] = round(corr, 3)
        except:
            continue

    return correlations

def create_correlation_matrix(data, headers):
    """Create full correlation matrix for numerical columns."""
    # Identify numerical columns
    numerical_cols = []
    for i, header in enumerate(headers):
        values = [row[i] for row in data if isinstance(row[i], (int, float))]
        if len(values) > 10:  # Must have enough data
            numerical_cols.append((i, header))

    if len(numerical_cols) < 2:
        return [], []

    n = len(numerical_cols)
    corr_matrix = [[0] * n for _ in range(n)]

    # Fill diagonal with 1.0
    for i in range(n):
        corr_matrix[i][i] = 1.0

    # Calculate correlations
    for i in range(n):
        for j in range(i + 1, n):
            idx1, col1 = numerical_cols[i]
            idx2, col2 = numerical_cols[j]

            values1 = [row[idx1] for row in data if isinstance(row[idx1], (int, float))]
            values2 = [row[idx2] for row in data if isinstance(row[idx2], (int, float))]

            if len(values1) == len(values2) and len(values1) > 10:
                try:
                    # Calculate correlation
                    n_samples = len(values1)
                    sum_x = sum(values1)
                    sum_y = sum(values2)
                    sum_xy = sum(x * y for x, y in zip(values1, values2))
                    sum_x2 = sum(x**2 for x in values1)
                    sum_y2 = sum(y**2 for y in values2)

                    numerator = n_samples * sum_xy - sum_x * sum_y
                    denominator = ((n_samples * sum_x2 - sum_x**2) * (n_samples * sum_y2 - sum_y**2)) ** 0.5

                    if denominator != 0:
                        corr = numerator / denominator
                        corr_matrix[i][j] = round(corr, 3)
                        corr_matrix[j][i] = round(corr, 3)
                except:
                    pass

    column_names = [col for _, col in numerical_cols]
    return corr_matrix, column_names

def plot_correlation_heatmap():
    """Create and display correlation heatmap."""
    print("🔥 AI DEVELOPER PERFORMANCE - CORRELATION HEATMAP")
    print("=" * 60)

    # Load processed data
    data_dir = Path("data/processed")
    csv_file = data_dir / "processed_clean.csv"

    if not csv_file.exists():
        print(f"❌ Error: {csv_file} not found")
        print("Please run the preprocessing notebook first.")
        return

    print(f"📂 Loading data from {csv_file}")
    headers, data = load_csv_data(csv_file)

    if not data:
        print("❌ No data loaded")
        return

    print(f"✅ Loaded {len(data)} samples with {len(headers)} columns")

    # Create correlation matrix
    print("🔄 Calculating correlation matrix...")
    corr_matrix, column_names = create_correlation_matrix(data, headers)

    if not corr_matrix or not column_names:
        print("❌ Could not create correlation matrix")
        return

    print(f"✅ Correlation matrix created: {len(column_names)} × {len(column_names)}")

    # Create heatmap
    try:
        plt.style.use('default')
        fig, ax = plt.subplots(figsize=(12, 10))

        # Create heatmap
        im = ax.imshow(corr_matrix, cmap='coolwarm', vmin=-1, vmax=1)

        # Add colorbar
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel("Correlation", rotation=-90, va="bottom")

        # Set ticks and labels
        ax.set_xticks(range(len(column_names)))
        ax.set_yticks(range(len(column_names)))
        ax.set_xticklabels(column_names, rotation=45, ha='right')
        ax.set_yticklabels(column_names)

        # Add correlation values as text
        for i in range(len(column_names)):
            for j in range(len(column_names)):
                text = ax.text(j, i, f'{corr_matrix[i][j]:.2f}',
                             ha="center", va="center", color="black", fontsize=8)

        ax.set_title("AI Developer Performance - Correlation Heatmap", fontsize=16, pad=20)
        plt.tight_layout()

        print("📊 Heatmap created successfully!")
        print("🔍 Key correlations with Task_Success_Rate:")

        # Find Task_Success_Rate correlations
        if 'Task_Success_Rate' in column_names:
            tsr_idx = column_names.index('Task_Success_Rate')
            correlations = [(column_names[j], corr_matrix[tsr_idx][j])
                          for j in range(len(column_names)) if j != tsr_idx]

            # Sort by absolute correlation
            correlations.sort(key=lambda x: abs(x[1]), reverse=True)

            for col, corr in correlations[:8]:  # Top 8
                strength = "🔴 Strong" if abs(corr) > 0.7 else "🟠 Moderate" if abs(corr) > 0.4 else "🟢 Weak"
                direction = "📈 Positive" if corr > 0 else "📉 Negative"
                print(f"  {col}: {corr:.3f} ({strength}, {direction})")

        plt.show()

    except Exception as e:
        print(f"❌ Error creating heatmap: {e}")
        print("💡 This might be due to matplotlib display issues in terminal")
        print("   Try running in a Jupyter notebook or with a display")

if __name__ == "__main__":
    plot_correlation_heatmap()
