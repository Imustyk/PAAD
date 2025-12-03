import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from typing import Dict, Any, List, Union, Optional
import warnings
warnings.filterwarnings('ignore')

class DataTransformer:
    """
    Advanced data transformation class supporting various preprocessing techniques.
    """

    def __init__(self, df: pd.DataFrame):
        """
        Initialize with dataframe.

        Args:
            df: Input dataframe for transformation
        """
        self.df = df.copy()
        self.original_df = df.copy()
        self.transformations_applied = []
        self.encoders = {}
        self.scalers = {}

    def clean_data(self, remove_duplicates: bool = True, handle_missing: str = 'drop',
                   missing_strategy: Optional[str] = None) -> 'DataTransformer':
        """
        Clean the dataset by removing duplicates and handling missing values.

        Args:
            remove_duplicates: Whether to remove duplicate rows
            handle_missing: Strategy for missing values ('drop', 'fill', 'interpolate')
            missing_strategy: Specific strategy for filling missing values

        Returns:
            Self for method chaining
        """
        if remove_duplicates:
            initial_rows = len(self.df)
            self.df = self.df.drop_duplicates()
            removed = initial_rows - len(self.df)
            self.transformations_applied.append(f"Removed {removed} duplicate rows")

        if handle_missing == 'drop':
            initial_rows = len(self.df)
            self.df = self.df.dropna()
            removed = initial_rows - len(self.df)
            self.transformations_applied.append(f"Dropped {removed} rows with missing values")
        elif handle_missing == 'fill':
            if missing_strategy == 'mean':
                numerical_cols = self.df.select_dtypes(include=[np.number]).columns
                self.df[numerical_cols] = self.df[numerical_cols].fillna(self.df[numerical_cols].mean())
                self.transformations_applied.append("Filled missing numerical values with mean")
            elif missing_strategy == 'median':
                numerical_cols = self.df.select_dtypes(include=[np.number]).columns
                self.df[numerical_cols] = self.df[numerical_cols].fillna(self.df[numerical_cols].median())
                self.transformations_applied.append("Filled missing numerical values with median")
            elif missing_strategy == 'mode':
                for col in self.df.columns:
                    if self.df[col].isnull().any():
                        mode_val = self.df[col].mode()
                        if len(mode_val) > 0:
                            self.df[col] = self.df[col].fillna(mode_val.iloc[0])
                self.transformations_applied.append("Filled missing values with mode")

        return self

    def encode_categorical(self, columns: List[str] = None, method: str = 'onehot',
                          handle_unknown: str = 'ignore') -> 'DataTransformer':
        """
        Encode categorical variables.

        Args:
            columns: List of columns to encode (if None, auto-detect categorical)
            method: Encoding method ('onehot', 'label', 'ordinal')
            handle_unknown: How to handle unknown categories

        Returns:
            Self for method chaining
        """
        if columns is None:
            columns = self.df.select_dtypes(include=['object', 'category']).columns.tolist()

        for col in columns:
            if col not in self.df.columns:
                continue

            if method == 'onehot':
                # One-hot encoding
                dummies = pd.get_dummies(self.df[col], prefix=col, drop_first=False)
                self.df = pd.concat([self.df, dummies], axis=1)
                self.df = self.df.drop(col, axis=1)
                self.transformations_applied.append(f"One-hot encoded column: {col}")
            elif method == 'label':
                # Label encoding
                encoder = LabelEncoder()
                self.df[f"{col}_encoded"] = encoder.fit_transform(self.df[col].astype(str))
                self.encoders[col] = encoder
                self.transformations_applied.append(f"Label encoded column: {col}")
            elif method == 'ordinal':
                # Ordinal encoding (assuming natural order)
                unique_vals = self.df[col].unique()
                mapping = {val: idx for idx, val in enumerate(sorted(unique_vals))}
                self.df[f"{col}_ordinal"] = self.df[col].map(mapping)
                self.transformations_applied.append(f"Ordinal encoded column: {col}")

        return self

    def create_cyclical_features(self, columns: List[str], max_values: Dict[str, int]) -> 'DataTransformer':
        """
        Convert linear time/cyclic features to cyclical features using sine and cosine.

        Args:
            columns: List of columns to transform
            max_values: Dictionary mapping column names to their maximum values

        Returns:
            Self for method chaining
        """
        for col in columns:
            if col not in self.df.columns:
                continue

            max_val = max_values.get(col, self.df[col].max())
            self.df[f"{col}_sin"] = np.sin(2 * np.pi * self.df[col] / max_val)
            self.df[f"{col}_cos"] = np.cos(2 * np.pi * self.df[col] / max_val)
            self.transformations_applied.append(f"Created cyclical features for: {col}")

        return self

    def apply_binning(self, columns: List[str], bins: Union[int, List[int], Dict[str, Union[int, List[int]]]],
                     labels: Optional[Union[List[str], Dict[str, List[str]]]] = None,
                     strategy: str = 'equal_width') -> 'DataTransformer':
        """
        Apply binning/discretization to numerical columns.

        Args:
            columns: Columns to bin
            bins: Number of bins or bin edges (int, list, or dict)
            labels: Bin labels (list or dict)
            strategy: Binning strategy ('equal_width', 'equal_freq', 'custom')

        Returns:
            Self for method chaining
        """
        for col in columns:
            if col not in self.df.columns:
                continue

            # Determine bins for this column
            if isinstance(bins, dict):
                col_bins = bins.get(col, 5)
            else:
                col_bins = bins

            # Determine labels for this column
            if isinstance(labels, dict):
                col_labels = labels.get(col, None)
            else:
                col_labels = labels

            if strategy == 'equal_width':
                if isinstance(col_bins, int):
                    self.df[f"{col}_binned"] = pd.cut(self.df[col], bins=col_bins, labels=col_labels)
                else:
                    self.df[f"{col}_binned"] = pd.cut(self.df[col], bins=col_bins, labels=col_labels)
            elif strategy == 'equal_freq':
                if isinstance(col_bins, int):
                    self.df[f"{col}_binned"] = pd.qcut(self.df[col], q=col_bins, labels=col_labels, duplicates='drop')
                else:
                    # For custom bins with equal frequency, use qcut with quantiles
                    quantiles = [i/col_bins for i in range(col_bins+1)]
                    self.df[f"{col}_binned"] = pd.qcut(self.df[col], q=quantiles, labels=col_labels, duplicates='drop')
            elif strategy == 'custom':
                if isinstance(col_bins, list):
                    self.df[f"{col}_binned"] = pd.cut(self.df[col], bins=col_bins, labels=col_labels)

            self.transformations_applied.append(f"Applied {strategy} binning to: {col}")

        return self

    def apply_logarithmic_transform(self, columns: List[str], add_constant: bool = True) -> 'DataTransformer':
        """
        Apply logarithmic transformation to numerical columns.

        Args:
            columns: Columns to transform
            add_constant: Whether to add 1 to avoid log(0)

        Returns:
            Self for method chaining
        """
        for col in columns:
            if col not in self.df.columns:
                continue

            if add_constant:
                self.df[f"{col}_log"] = np.log1p(self.df[col])
                self.transformations_applied.append(f"Applied log(1+x) transformation to: {col}")
            else:
                # Only apply to positive values
                positive_mask = self.df[col] > 0
                self.df[f"{col}_log"] = np.nan
                self.df.loc[positive_mask, f"{col}_log"] = np.log(self.df.loc[positive_mask, col])
                self.transformations_applied.append(f"Applied log transformation to positive values in: {col}")

        return self

    def apply_scaling(self, columns: List[str] = None, method: str = 'standard',
                     scaler_name: str = 'default') -> 'DataTransformer':
        """
        Apply scaling/normalization to numerical columns.

        Args:
            columns: Columns to scale (if None, scale all numerical)
            method: Scaling method ('standard', 'minmax', 'robust')
            scaler_name: Name to store the scaler for later use

        Returns:
            Self for method chaining
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()

        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown scaling method: {method}")

        self.df[columns] = scaler.fit_transform(self.df[columns])
        self.scalers[scaler_name] = scaler
        self.transformations_applied.append(f"Applied {method} scaling to {len(columns)} columns")

        return self

    def create_interaction_features(self, columns: List[str], interactions: List[tuple]) -> 'DataTransformer':
        """
        Create interaction features between columns.

        Args:
            columns: Base columns
            interactions: List of tuples specifying column interactions

        Returns:
            Self for method chaining
        """
        for col1, col2 in interactions:
            if col1 in self.df.columns and col2 in self.df.columns:
                self.df[f"{col1}_{col2}_interaction"] = self.df[col1] * self.df[col2]
                self.transformations_applied.append(f"Created interaction feature: {col1} × {col2}")

        return self

    def create_polynomial_features(self, columns: List[str], degree: int = 2) -> 'DataTransformer':
        """
        Create polynomial features for specified columns.

        Args:
            columns: Columns to create polynomial features for
            degree: Degree of polynomial

        Returns:
            Self for method chaining
        """
        from sklearn.preprocessing import PolynomialFeatures

        for col in columns:
            if col not in self.df.columns:
                continue

            poly = PolynomialFeatures(degree=degree, include_bias=False)
            poly_features = poly.fit_transform(self.df[[col]])
            feature_names = [f"{col}_poly_{i}" for i in range(1, degree+1)]

            for i, name in enumerate(feature_names):
                self.df[name] = poly_features[:, i+1]  # Skip bias term

            self.transformations_applied.append(f"Created polynomial features (degree {degree}) for: {col}")

        return self

    def get_transformed_data(self) -> pd.DataFrame:
        """
        Get the transformed dataframe.

        Returns:
            Transformed dataframe
        """
        return self.df.copy()

    def get_transformation_log(self) -> List[str]:
        """
        Get the log of transformations applied.

        Returns:
            List of transformation descriptions
        """
        return self.transformations_applied.copy()

    def reset_transformations(self) -> 'DataTransformer':
        """
        Reset to original dataframe and clear transformation log.

        Returns:
            Self for method chaining
        """
        self.df = self.original_df.copy()
        self.transformations_applied = []
        return self

def create_derived_features(df: pd.DataFrame, feature_configs: Dict[str, Dict]) -> pd.DataFrame:
    """
    Create derived features based on configuration.

    Args:
        df: Input dataframe
        feature_configs: Dictionary of feature creation configurations

    Returns:
        Dataframe with derived features
    """
    df_transformed = df.copy()

    for feature_name, config in feature_configs.items():
        feature_type = config.get('type', 'ratio')

        if feature_type == 'ratio':
            numerator = config.get('numerator')
            denominator = config.get('denominator')
            if numerator in df.columns and denominator in df.columns:
                df_transformed[feature_name] = df[numerator] / df[denominator].replace(0, np.nan)

        elif feature_type == 'difference':
            col1 = config.get('col1')
            col2 = config.get('col2')
            if col1 in df.columns and col2 in df.columns:
                df_transformed[feature_name] = df[col1] - df[col2]

        elif feature_type == 'sum':
            columns = config.get('columns', [])
            existing_cols = [col for col in columns if col in df.columns]
            if existing_cols:
                df_transformed[feature_name] = df[existing_cols].sum(axis=1)

    return df_transformed
