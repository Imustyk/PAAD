#!/usr/bin/env python3
"""
Standalone model training script for AI Developer Performance Analysis.
Trains and evaluates multiple machine learning models to predict Task Success Rate.
"""

import os
import sys
import csv
import pickle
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

def split_data(data, test_ratio=0.2):
    """Split data into training and testing sets."""
    n_test = int(len(data) * test_ratio)
    n_train = len(data) - n_test

    # Shuffle data (simple shuffle)
    import random
    random.seed(42)
    shuffled_data = data.copy()
    random.shuffle(shuffled_data)

    train_data = shuffled_data[:n_train]
    test_data = shuffled_data[n_train:]

    return train_data, test_data

def extract_features_and_target(data, headers, target_col='Task_Success_Rate'):
    """Extract features and target from data."""
    if target_col not in headers:
        print(f"Error: Target column '{target_col}' not found in headers")
        return [], []

    target_idx = headers.index(target_col)

    features = []
    targets = []

    for row in data:
        if len(row) != len(headers):
            continue

        try:
            # Get all columns except target
            feature_row = []
            target_value = None

            for i, val in enumerate(row):
                if i == target_idx:
                    target_value = val
                else:
                    # Only include numeric features
                    if isinstance(val, (int, float)):
                        feature_row.append(val)

            if target_value is not None and len(feature_row) > 0:
                features.append(feature_row)
                targets.append(target_value)

        except (ValueError, TypeError):
            continue

    return features, targets

class SimpleLinearRegression:
    """Simple linear regression implementation."""

    def __init__(self):
        self.weights = None
        self.bias = 0

    def fit(self, X, y):
        """Fit the model using normal equation."""
        if not X or not y or len(X) != len(y):
            raise ValueError("Invalid input data")

        n_samples = len(X)
        n_features = len(X[0])

        # Add bias term (column of ones)
        X_with_bias = []
        for row in X:
            X_with_bias.append([1] + row)  # Add bias term

        # Convert to matrices (lists of lists)
        X_matrix = X_with_bias
        y_vector = [[val] for val in y]

        # Calculate X^T * X
        XT_X = [[0] * (n_features + 1) for _ in range(n_features + 1)]
        for i in range(n_features + 1):
            for j in range(n_features + 1):
                sum_val = 0
                for k in range(n_samples):
                    sum_val += X_matrix[k][i] * X_matrix[k][j]
                XT_X[i][j] = sum_val

        # Calculate X^T * y
        XT_y = [0] * (n_features + 1)
        for i in range(n_features + 1):
            sum_val = 0
            for k in range(n_samples):
                sum_val += X_matrix[k][i] * y[k]
            XT_y[i] = sum_val

        # Solve normal equation: (X^T * X) * weights = X^T * y
        # For simplicity, use a basic approach (this is a simplified version)
        try:
            self.weights = self.solve_linear_system(XT_X, XT_y)
            self.bias = self.weights[0] if self.weights else 0
            self.weights = self.weights[1:] if len(self.weights) > 1 else []
        except:
            # Fallback: use simple averaging approach
            self.bias = statistics.mean(y)
            self.weights = [0] * n_features

    def solve_linear_system(self, A, b):
        """Very basic linear system solver (Gaussian elimination)."""
        # This is a simplified implementation for educational purposes
        n = len(A)
        if n == 0:
            return []

        # Create augmented matrix [A|b]
        augmented = [row[:] + [b[i]] for i, row in enumerate(A)]

        # Forward elimination
        for i in range(n):
            # Find pivot
            pivot_row = i
            for j in range(i + 1, n):
                if abs(augmented[j][i]) > abs(augmented[pivot_row][i]):
                    pivot_row = j

            # Swap rows
            augmented[i], augmented[pivot_row] = augmented[pivot_row], augmented[i]

            # Eliminate
            for j in range(i + 1, n):
                factor = augmented[j][i] / augmented[i][i] if augmented[i][i] != 0 else 0
                for k in range(i, n + 1):
                    augmented[j][k] -= factor * augmented[i][k]

        # Back substitution
        x = [0] * n
        for i in range(n - 1, -1, -1):
            if augmented[i][i] == 0:
                x[i] = 0  # Arbitrary choice for singular matrix
            else:
                sum_val = 0
                for j in range(i + 1, n):
                    sum_val += augmented[i][j] * x[j]
                x[i] = (augmented[i][n] - sum_val) / augmented[i][i]

        return x

    def predict(self, X):
        """Make predictions."""
        if not self.weights:
            return [self.bias] * len(X) if X else []

        predictions = []
        for row in X:
            pred = self.bias
            for i, weight in enumerate(self.weights):
                if i < len(row):
                    pred += weight * row[i]
            predictions.append(pred)

        return predictions

class SimpleRandomForest:
    """Very simplified random forest implementation."""

    def __init__(self, n_estimators=10):
        self.n_estimators = n_estimators
        self.trees = []

    def fit(self, X, y):
        """Fit multiple trees."""
        n_samples = len(X)
        n_features = len(X[0]) if X else 0

        self.trees = []
        for _ in range(self.n_estimators):
            # Bootstrap sampling
            indices = [i for i in range(n_samples)]
            import random
            random.seed(42)
            bootstrap_indices = [random.choice(indices) for _ in range(n_samples)]

            X_bootstrap = [X[i] for i in bootstrap_indices]
            y_bootstrap = [y[i] for i in bootstrap_indices]

            # Create and fit a simple tree (linear regression for now)
            tree = SimpleLinearRegression()
            tree.fit(X_bootstrap, y_bootstrap)
            self.trees.append(tree)

    def predict(self, X):
        """Average predictions from all trees."""
        if not self.trees:
            return [0] * len(X) if X else []

        all_predictions = []
        for tree in self.trees:
            all_predictions.append(tree.predict(X))

        # Average predictions
        final_predictions = []
        for i in range(len(X)):
            preds_for_sample = [pred[i] for pred in all_predictions if i < len(pred)]
            if preds_for_sample:
                final_predictions.append(statistics.mean(preds_for_sample))
            else:
                final_predictions.append(0)

        return final_predictions

def calculate_metrics(y_true, y_pred):
    """Calculate regression metrics."""
    if not y_true or not y_pred or len(y_true) != len(y_pred):
        return {}

    n = len(y_true)

    # Mean Absolute Error
    mae = sum(abs(true - pred) for true, pred in zip(y_true, y_pred)) / n

    # Mean Squared Error
    mse = sum((true - pred) ** 2 for true, pred in zip(y_true, y_pred)) / n

    # Root Mean Squared Error
    rmse = mse ** 0.5

    # R-squared
    y_mean = statistics.mean(y_true)
    ss_total = sum((true - y_mean) ** 2 for true in y_true)
    ss_residual = sum((true - pred) ** 2 for true, pred in zip(y_true, y_pred))

    r2 = 1 - (ss_residual / ss_total) if ss_total != 0 else 0

    # Mean Absolute Percentage Error
    mape = sum(abs((true - pred) / true) if true != 0 else 0
               for true, pred in zip(y_true, y_pred)) / n * 100

    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'mape': mape
    }

def train_and_evaluate_models():
    """Main function to train and evaluate models."""

    print("🚀 AI Developer Performance Analysis - Model Training")
    print("=" * 60)

    # Load processed data
    data_dir = Path("data/processed")
    csv_file = data_dir / "processed_scaled.csv"

    if not csv_file.exists():
        print(f"❌ Error: {csv_file} not found")
        print("Please run the preprocessing notebook first.")
        return

    print(f"📂 Loading data from {csv_file}")
    headers, data = load_csv_data(csv_file)

    if not data:
        print("❌ Error: No data loaded")
        return

    print(f"✅ Loaded {len(data)} samples with {len(headers)} features")

    # Split data
    train_data, test_data = split_data(data, test_ratio=0.2)
    print(f"📊 Split data: {len(train_data)} training, {len(test_data)} testing")

    # Extract features and target
    X_train, y_train = extract_features_and_target(train_data, headers, 'Task_Success_Rate')
    X_test, y_test = extract_features_and_target(test_data, headers, 'Task_Success_Rate')

    if not X_train or not y_train:
        print("❌ Error: Could not extract features and target")
        return

    print(f"🎯 Target variable: Task_Success_Rate")
    print(f"📈 Features: {len(X_train[0])} numeric features")

    # Train models
    models = {
        'Linear Regression': SimpleLinearRegression(),
        'Random Forest': SimpleRandomForest(n_estimators=5)  # Reduced for speed
    }

    results = {}

    for model_name, model in models.items():
        print(f"\n🤖 Training {model_name}...")

        try:
            # Train model
            model.fit(X_train, y_train)

            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)

            # Calculate metrics
            train_metrics = calculate_metrics(y_train, y_pred_train)
            test_metrics = calculate_metrics(y_test, y_pred_test)

            results[model_name] = {
                'model': model,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics
            }

            print("✅ Training completed")
            print(f"   Train R²: {train_metrics['r2']:.4f}")
            print(f"   Test R²: {test_metrics['r2']:.4f}")
            print(f"   Test RMSE: {test_metrics['rmse']:.4f}")
            # Save model
            model_file = f"{model_name.lower().replace(' ', '_')}_model.pkl"
            with open(model_file, 'wb') as f:
                pickle.dump(model, f)
            print(f"💾 Model saved as {model_file}")

        except Exception as e:
            print(f"❌ Error training {model_name}: {e}")
            results[model_name] = {'error': str(e)}

    # Compare models
    print("\n" + "=" * 60)
    print("🏆 MODEL COMPARISON")
    print("=" * 60)

    successful_models = {name: data for name, data in results.items()
                        if 'test_metrics' in data}

    if successful_models:
        print("<25")
        print("-" * 75)

        for model_name, data in successful_models.items():
            metrics = data['test_metrics']
            print("<25")

        # Find best model
        best_model = max(successful_models.items(),
                        key=lambda x: x[1]['test_metrics']['r2'])

        print(f"\n🏅 Best Model: {best_model[0]}")
        print(f"   R² Score: {best_model[1]['test_metrics']['r2']:.4f}")
        # Save best model with a special name
        with open('best_model.pkl', 'wb') as f:
            pickle.dump(best_model[1]['model'], f)
        print("💾 Best model saved as best_model.pkl")
    else:
        print("❌ No models trained successfully")

    print("\n" + "=" * 60)
    print("🎯 NEXT STEPS")
    print("=" * 60)
    print("1. Use the trained models for predictions")
    print("2. Run: python3 predict.py [model_file] [input_values]")
    print("3. For web interface: streamlit run app/streamlit_app.py")
    print("4. For analysis: python3 minimal_demo.py")

    return results

def make_prediction(model_file, input_features):
    """Make predictions using a trained model."""
    try:
        with open(model_file, 'rb') as f:
            model = pickle.load(f)

        # Convert input features to proper format
        features = []
        for val in input_features:
            try:
                features.append(float(val))
            except ValueError:
                features.append(0)  # Default for non-numeric

        prediction = model.predict([features])[0]

        print(f"🎯 Prediction: {prediction:.2f}")
        return prediction

    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        return None

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Train models
        train_and_evaluate_models()
    elif len(sys.argv) >= 3:
        # Make prediction
        model_file = sys.argv[1]
        input_features = sys.argv[2:]
        make_prediction(model_file, input_features)
    else:
        print("Usage:")
        print("  Train models: python3 train_model.py")
        print("  Make prediction: python3 train_model.py model.pkl feature1 feature2 ...")
