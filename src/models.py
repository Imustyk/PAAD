import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, AdaBoostRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from typing import Dict, Any, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class RegressionModelTrainer:
    """
    Comprehensive regression model trainer with multiple algorithms and evaluation.
    """

    def __init__(self, random_state: int = 42):
        """
        Initialize the trainer.

        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.scaler = StandardScaler()

    def prepare_data(self, df: pd.DataFrame, target: str, test_size: float = 0.2,
                    scale_features: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Prepare data for training.

        Args:
            df: Input dataframe
            target: Target column name
            test_size: Test set proportion
            scale_features: Whether to scale features

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Separate features and target
        X = df.drop(columns=[target])
        y = df[target]

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )

        # Scale features if requested
        if scale_features:
            X_train_scaled = pd.DataFrame(
                self.scaler.fit_transform(X_train),
                columns=X_train.columns,
                index=X_train.index
            )
            X_test_scaled = pd.DataFrame(
                self.scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
            return X_train_scaled, X_test_scaled, y_train, y_test
        else:
            return X_train, X_test, y_train, y_test

    def train_linear_regression(self, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, Any]:
        """Train Linear Regression model."""
        model = LinearRegression()
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'Linear Regression',
            'params': {}
        }

    def train_ridge_regression(self, X_train: pd.DataFrame, y_train: pd.Series,
                             alpha: float = 1.0) -> Dict[str, Any]:
        """Train Ridge Regression model."""
        model = Ridge(alpha=alpha, random_state=self.random_state)
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'Ridge Regression',
            'params': {'alpha': alpha}
        }

    def train_lasso_regression(self, X_train: pd.DataFrame, y_train: pd.Series,
                             alpha: float = 0.1) -> Dict[str, Any]:
        """Train Lasso Regression model."""
        model = Lasso(alpha=alpha, random_state=self.random_state)
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'Lasso Regression',
            'params': {'alpha': alpha}
        }

    def train_decision_tree(self, X_train: pd.DataFrame, y_train: pd.Series,
                          max_depth: Optional[int] = None, min_samples_split: int = 2) -> Dict[str, Any]:
        """Train Decision Tree model."""
        model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=self.random_state
        )
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'Decision Tree',
            'params': {'max_depth': max_depth, 'min_samples_split': min_samples_split}
        }

    def train_random_forest(self, X_train: pd.DataFrame, y_train: pd.Series,
                          n_estimators: int = 100, max_depth: Optional[int] = None) -> Dict[str, Any]:
        """Train Random Forest model."""
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=self.random_state,
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'Random Forest',
            'params': {'n_estimators': n_estimators, 'max_depth': max_depth}
        }

    def train_gradient_boosting(self, X_train: pd.DataFrame, y_train: pd.Series,
                              n_estimators: int = 100, learning_rate: float = 0.1,
                              max_depth: int = 3) -> Dict[str, Any]:
        """Train Gradient Boosting model."""
        model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=self.random_state
        )
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'Gradient Boosting',
            'params': {'n_estimators': n_estimators, 'learning_rate': learning_rate, 'max_depth': max_depth}
        }

    def train_adaboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                     n_estimators: int = 50, learning_rate: float = 1.0) -> Dict[str, Any]:
        """Train AdaBoost model."""
        model = AdaBoostRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=self.random_state
        )
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'AdaBoost',
            'params': {'n_estimators': n_estimators, 'learning_rate': learning_rate}
        }

    def train_knn(self, X_train: pd.DataFrame, y_train: pd.Series,
                n_neighbors: int = 5, weights: str = 'uniform') -> Dict[str, Any]:
        """Train K-Nearest Neighbors model."""
        model = KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights)
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'K-Nearest Neighbors',
            'params': {'n_neighbors': n_neighbors, 'weights': weights}
        }

    def train_svr(self, X_train: pd.DataFrame, y_train: pd.Series,
                kernel: str = 'rbf', C: float = 1.0, epsilon: float = 0.1) -> Dict[str, Any]:
        """Train Support Vector Regression model."""
        model = SVR(kernel=kernel, C=C, epsilon=epsilon)
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'Support Vector Regression',
            'params': {'kernel': kernel, 'C': C, 'epsilon': epsilon}
        }

    def train_neural_network(self, X_train: pd.DataFrame, y_train: pd.Series,
                           hidden_layer_sizes: tuple = (100,), max_iter: int = 1000,
                           learning_rate_init: float = 0.001) -> Dict[str, Any]:
        """Train Neural Network model."""
        model = MLPRegressor(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            learning_rate_init=learning_rate_init,
            random_state=self.random_state
        )
        model.fit(X_train, y_train)

        return {
            'model': model,
            'model_type': 'Neural Network',
            'params': {'hidden_layer_sizes': hidden_layer_sizes, 'max_iter': max_iter,
                      'learning_rate_init': learning_rate_init}
        }

    def evaluate_model(self, model_dict: Dict, X_test: pd.DataFrame,
                      y_test: pd.Series) -> Dict[str, Any]:
        """
        Evaluate a trained model.

        Args:
            model_dict: Dictionary containing model and metadata
            X_test: Test features
            y_test: Test target

        Returns:
            Dictionary with evaluation metrics
        """
        model = model_dict['model']
        y_pred = model.predict(X_test)

        metrics = {
            'r2_score': r2_score(y_test, y_pred),
            'mae': mean_absolute_error(y_test, y_pred),
            'mse': mean_squared_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mape': np.mean(np.abs((y_test - y_pred) / y_test)) * 100,
            'model_type': model_dict['model_type'],
            'params': model_dict['params']
        }

        return metrics

    def train_all_models(self, df: pd.DataFrame, target: str,
                        test_size: float = 0.2, scale_features: bool = True) -> pd.DataFrame:
        """
        Train and evaluate all available models.

        Args:
            df: Input dataframe
            target: Target column name
            test_size: Test set proportion
            scale_features: Whether to scale features

        Returns:
            DataFrame with model comparison results
        """
        # Prepare data
        X_train, X_test, y_train, y_test = self.prepare_data(df, target, test_size, scale_features)

        # Define models to train
        models_config = [
            {'method': 'train_linear_regression', 'args': {}},
            {'method': 'train_ridge_regression', 'args': {'alpha': 1.0}},
            {'method': 'train_lasso_regression', 'args': {'alpha': 0.1}},
            {'method': 'train_decision_tree', 'args': {'max_depth': 10}},
            {'method': 'train_random_forest', 'args': {'n_estimators': 100, 'max_depth': 10}},
            {'method': 'train_gradient_boosting', 'args': {'n_estimators': 100}},
            {'method': 'train_adaboost', 'args': {'n_estimators': 50}},
            {'method': 'train_knn', 'args': {'n_neighbors': 5}},
            {'method': 'train_svr', 'args': {'kernel': 'rbf'}},
            {'method': 'train_neural_network', 'args': {'max_iter': 500}}
        ]

        results = []

        for config in models_config:
            try:
                # Train model
                method = getattr(self, config['method'])
                model_dict = method(X_train, y_train, **config['args'])

                # Evaluate model
                metrics = self.evaluate_model(model_dict, X_test, y_test)

                results.append(metrics)

                # Store model
                self.models[model_dict['model_type']] = model_dict

            except Exception as e:
                results.append({
                    'model_type': config['method'].replace('train_', '').replace('_', ' ').title(),
                    'error': str(e),
                    'r2_score': None, 'mae': None, 'mse': None, 'rmse': None, 'mape': None
                })

        return pd.DataFrame(results)

    def get_feature_importance(self, model_type: str) -> Optional[pd.DataFrame]:
        """
        Get feature importance for tree-based models.

        Args:
            model_type: Type of model

        Returns:
            DataFrame with feature importance or None
        """
        if model_type not in self.models:
            return None

        model = self.models[model_type]['model']

        if hasattr(model, 'feature_importances_'):
            # Tree-based models
            importance_df = pd.DataFrame({
                'feature': self.scaler.feature_names_in_ if hasattr(self.scaler, 'feature_names_in_') else [f'feature_{i}' for i in range(len(model.feature_importances_))],
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)

            return importance_df
        elif hasattr(model, 'coef_'):
            # Linear models
            coef_df = pd.DataFrame({
                'feature': self.scaler.feature_names_in_ if hasattr(self.scaler, 'feature_names_in_') else [f'feature_{i}' for i in range(len(model.coef_))],
                'coefficient': model.coef_
            }).sort_values('coefficient', key=abs, ascending=False)

            return coef_df

        return None

    def predict_new_data(self, model_type: str, new_data: pd.DataFrame) -> Optional[np.ndarray]:
        """
        Make predictions on new data.

        Args:
            model_type: Type of model to use
            new_data: New data for prediction

        Returns:
            Predictions array or None
        """
        if model_type not in self.models:
            return None

        model = self.models[model_type]['model']

        # Scale new data if scaler was used
        if hasattr(self.scaler, 'mean_'):
            new_data_scaled = self.scaler.transform(new_data)
        else:
            new_data_scaled = new_data

        return model.predict(new_data_scaled)

def train_linear(df: pd.DataFrame, target: str) -> Tuple[LinearRegression, float]:
    """
    Legacy function for backward compatibility.
    """
    trainer = RegressionModelTrainer()
    X_train, X_test, y_train, y_test = trainer.prepare_data(df, target)

    model_dict = trainer.train_linear_regression(X_train, y_train)
    metrics = trainer.evaluate_model(model_dict, X_test, y_test)

    return model_dict['model'], metrics['r2_score']

def compare_models(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """
    Quick model comparison function.

    Args:
        df: Input dataframe
        target: Target column name

    Returns:
        DataFrame with model comparison
    """
    trainer = RegressionModelTrainer()
    results = trainer.train_all_models(df, target)
    return results.sort_values('r2_score', ascending=False)
