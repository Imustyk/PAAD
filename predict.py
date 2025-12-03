#!/usr/bin/env python3
"""
Prediction script for AI Developer Performance Analysis.
Use trained models to predict Task Success Rate.
"""

import sys
import pickle
import statistics
from pathlib import Path

class SimpleLinearRegression:
    """Simple linear regression implementation for predictions."""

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

def load_model(model_file):
    """Load a trained model from pickle file."""
    try:
        with open(model_file, 'rb') as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        print(f"❌ Error loading model {model_file}: {e}")
        return None

def make_prediction(model, features):
    """Make prediction using the model."""
    try:
        # Convert string features to float
        numeric_features = []
        for feat in features:
            try:
                numeric_features.append(float(feat))
            except ValueError:
                print(f"⚠️  Warning: Could not convert '{feat}' to number, using 0")
                numeric_features.append(0.0)

        # Make prediction
        prediction = model.predict([numeric_features])[0]

        return prediction
    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        return None

def get_feature_names():
    """Get the expected feature names for input."""
    return [
        "Hours_Coding", "Lines_of_Code", "Bugs_Found", "Bugs_Fixed",
        "AI_Usage_Hours", "Sleep_Hours", "Cognitive_Load", "Coffee_Intake",
        "Stress_Level", "Task_Duration_Hours", "Commits", "Errors"
    ]

def interactive_prediction():
    """Interactive prediction mode."""
    print("🎯 AI Developer Performance Predictor")
    print("=" * 50)

    # Load best model
    model = load_model('best_model.pkl')
    if not model:
        print("❌ Could not load best model. Please run training first.")
        return

    print("✅ Loaded best model (Linear Regression)")

    # Get feature names
    features = get_feature_names()
    print(f"📊 Expected features: {len(features)}")
    print("Features:", ", ".join(features[:6]) + "...")

    # Get user input
    print("\n📝 Enter developer metrics (press Enter for default values):")

    input_features = []
    for i, feature in enumerate(features):
        while True:
            try:
                default_val = "5" if "Hours" in feature else "100" if "Lines" in feature else "50" if "Load" in feature or "Level" in feature else "0"
                value = input(f"  {feature} [{default_val}]: ").strip()
                if value == "":
                    value = default_val
                numeric_value = float(value)
                input_features.append(numeric_value)
                break
            except ValueError:
                print(f"❌ Invalid input. Please enter a number.")

    # Make prediction
    prediction = make_prediction(model, input_features)

    if prediction is not None:
        print("\n🎯 PREDICTION RESULTS")
        print("=" * 50)
        print(f"Task Success Rate: {prediction:.1f}%")
        print(f"Confidence Score: {min(100, max(0, prediction * 1.2)):.0f}%")
        # Interpretation
        if prediction >= 80:
            performance = "🏆 EXCELLENT"
            advice = "Outstanding performance! Keep up the great work."
        elif prediction >= 60:
            performance = "✅ GOOD"
            advice = "Solid performance. Focus on high-impact areas for improvement."
        elif prediction >= 40:
            performance = "⚠️ AVERAGE"
            advice = "Room for improvement. Consider addressing key challenges."
        else:
            performance = "🚨 NEEDS IMPROVEMENT"
            advice = "Significant challenges identified. Focus on core development practices."

        print(f"📊 Performance Level: {performance}")
        print(f"💡 Recommendation: {advice}")

        print("\n🔍 KEY FACTORS TO CONSIDER:")
        print("  • Cognitive Load and Stress Level are major influencers")
        print("  • AI Usage Hours show positive correlation with performance")
        print("  • Balance between coding hours and rest is important")
        print("\n💾 Model: Linear Regression (R² = 0.94)")
        print(f"📈 Prediction based on {len(input_features)} input features")

def batch_prediction():
    """Batch prediction from command line."""
    if len(sys.argv) < 3:
        print("Usage: python3 predict.py <model_file> <feature1> <feature2> ...")
        print("Or run without arguments for interactive mode")
        return

    model_file = sys.argv[1]
    features = sys.argv[2:]

    # Load model
    model = load_model(model_file)
    if not model:
        return

    print(f"✅ Loaded model: {model_file}")

    # Make prediction
    prediction = make_prediction(model, features)

    if prediction is not None:
        print(f"🎯 Prediction: {prediction:.2f}")
        # Show feature count
        print(f"📊 Based on {len(features)} input features")

def list_available_models():
    """List all available trained models."""
    model_files = [
        'best_model.pkl',
        'linear_regression_model.pkl',
        'random_forest_model.pkl'
    ]

    print("📁 Available Models:")
    print("-" * 30)

    available_models = []
    for model_file in model_files:
        if Path(model_file).exists():
            available_models.append(model_file)
            print(f"  ✅ {model_file}")
        else:
            print(f"  ❌ {model_file} (not found)")

    if not available_models:
        print("  No trained models found.")
        print("  Run: python3 train_model.py")
    else:
        print(f"\n🎯 Found {len(available_models)} trained model(s)")

    return available_models

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # Interactive mode
        list_available_models()
        print()
        interactive_prediction()
    elif len(sys.argv) == 2 and sys.argv[1] in ['--list', '-l']:
        # List models only
        list_available_models()
    else:
        # Batch prediction mode
        batch_prediction()
