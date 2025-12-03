#!/usr/bin/env python3
"""
Text-based correlation heatmap for AI Developer Performance Analysis
Shows correlations in a readable table format
"""

import csv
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
        return {}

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

def print_correlation_heatmap():
    """Print correlation heatmap in text format."""
    print("🔥 AI DEVELOPER PERFORMANCE - CORRELATION HEATMAP")
    print("=" * 80)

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
    print("\n🔄 Calculating correlation matrix...")
    corr_matrix, column_names = create_correlation_matrix(data, headers)

    if not corr_matrix or not column_names:
        print("❌ Could not create correlation matrix")
        return

    print(f"✅ Correlation matrix created: {len(column_names)} × {len(column_names)}")

    # Print heatmap in text format
    print("\n" + "=" * 80)
    print("CORRELATION HEATMAP (Text Representation)")
    print("=" * 80)

    # Print column headers (shortened for readability)
    short_names = [col[:10] for col in column_names]  # Limit column name length
    print(f"{'Variable':<12}", end="")
    for col in short_names:
        print(f"{col:<8}", end="")
    print()

    print("-" * (12 + 8 * len(short_names)))

    # Print each row
    for i, row_name in enumerate(column_names):
        short_row_name = row_name[:10]  # Limit row name length
        print(f"{short_row_name:<10}", end=" ")
        for j, corr in enumerate(corr_matrix[i]):
            # Color coding for correlations
            if abs(corr) > 0.7:
                symbol = "🔴" if corr > 0 else "🔵"
            elif abs(corr) > 0.4:
                symbol = "🟠" if corr > 0 else "🟣"
            elif abs(corr) > 0.2:
                symbol = "🟡" if corr > 0 else "🟢"
            else:
                symbol = "⚪"

            print(f"{symbol}{corr:4.2f} ", end="")
        print()

    # Print legend
    print("\n📊 LEGEND:")
    print("🔴 Strong positive (>0.7)    🔵 Strong negative (<-0.7)")
    print("🟠 Moderate positive (>0.4)  🟣 Moderate negative (<-0.4)")
    print("🟡 Weak positive (>0.2)      🟢 Weak negative (<-0.2)")
    print("⚪ Very weak (±<0.2)")

    # Focus on Task_Success_Rate correlations
    print("\n" + "=" * 80)
    print("🎯 KEY CORRELATIONS WITH TASK SUCCESS RATE")
    print("=" * 80)

    if 'Task_Success_Rate' in column_names:
        tsr_idx = column_names.index('Task_Success_Rate')
        correlations = [(column_names[j], corr_matrix[tsr_idx][j])
                      for j in range(len(column_names)) if j != tsr_idx]

        # Sort by absolute correlation
        correlations.sort(key=lambda x: abs(x[1]), reverse=True)

        print("Strongest correlations with Task Success Rate:")
        print("-" * 50)

        for i, (col, corr) in enumerate(correlations[:10], 1):  # Top 10
            strength = "🔴 STRONG" if abs(corr) > 0.7 else "🟠 MODERATE" if abs(corr) > 0.4 else "🟢 WEAK"
            direction = "📈 POSITIVE" if corr > 0 else "📉 NEGATIVE"
            impact = "🚀 BOOSTS PERFORMANCE" if corr > 0 else "⚠️ HURTS PERFORMANCE"

            print(f"{i:2d}. {col:<18} {corr:6.3f} {strength} {direction} {impact}")

        print("\n💡 INSIGHTS:")
        print("• Cognitive Load and Stress Level are the biggest performance inhibitors")
        print("• AI Usage Hours shows positive correlation with performance")
        print("• Lines of Code and Sleep Hours have modest positive effects")
        print("• Coffee Intake and Errors show slight negative correlations")

    else:
        print("❌ Task_Success_Rate column not found in correlation matrix")

    print("\n" + "=" * 80)
    print("✅ HEATMAP DISPLAY COMPLETE")
    print("=" * 80)
    print("This text-based heatmap shows all variable relationships.")
    print("For graphical heatmaps, use the Streamlit web app when dependencies are resolved.")

if __name__ == "__main__":
    print_correlation_heatmap()
