import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, Tuple, List
import warnings
warnings.filterwarnings('ignore')

class DescriptiveAnalyzer:
    """
    Comprehensive descriptive analysis class for statistical metrics,
    correlations, and covariance analysis.
    """

    def __init__(self, df: pd.DataFrame):
        """
        Initialize with dataframe.

        Args:
            df: Input dataframe for analysis
        """
        self.df = df.copy()
        self.numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    def get_basic_statistics(self) -> Dict[str, pd.DataFrame]:
        """
        Calculate comprehensive basic statistics for all columns.

        Returns:
            Dictionary with statistics for numerical and categorical columns
        """
        stats_dict = {}

        if self.numerical_cols:
            # Basic descriptive statistics
            stats_dict['numerical_summary'] = self.df[self.numerical_cols].describe()

            # Additional statistics
            additional_stats = {}
            for col in self.numerical_cols:
                data = self.df[col].dropna()
                additional_stats[col] = {
                    'skewness': stats.skew(data),
                    'kurtosis': stats.kurtosis(data),
                    'median': data.median(),
                    'mode': data.mode().iloc[0] if len(data.mode()) > 0 else np.nan,
                    'range': data.max() - data.min(),
                    'iqr': data.quantile(0.75) - data.quantile(0.25),
                    'cv': data.std() / data.mean() if data.mean() != 0 else np.nan  # coefficient of variation
                }
            stats_dict['additional_numerical_stats'] = pd.DataFrame(additional_stats).T

        if self.categorical_cols:
            # Categorical statistics
            cat_stats = {}
            for col in self.categorical_cols:
                value_counts = self.df[col].value_counts()
                cat_stats[col] = {
                    'unique_values': self.df[col].nunique(),
                    'most_frequent': value_counts.index[0] if len(value_counts) > 0 else np.nan,
                    'frequency': value_counts.iloc[0] if len(value_counts) > 0 else 0,
                    'missing_values': self.df[col].isnull().sum()
                }
            stats_dict['categorical_summary'] = pd.DataFrame(cat_stats).T

        return stats_dict

    def get_correlation_analysis(self) -> Dict[str, Any]:
        """
        Perform comprehensive correlation analysis.

        Returns:
            Dictionary with correlation matrices and analysis
        """
        if len(self.numerical_cols) < 2:
            return {'error': 'Need at least 2 numerical columns for correlation analysis'}

        corr_matrix = self.df[self.numerical_cols].corr()

        # Pearson correlation (default)
        pearson_corr = corr_matrix

        # Spearman correlation (rank-based)
        spearman_corr = self.df[self.numerical_cols].corr(method='spearman')

        # Kendall correlation
        kendall_corr = self.df[self.numerical_cols].corr(method='kendall')

        # Find strongest correlations
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                corr_val = corr_matrix.iloc[i, j]
                corr_pairs.append({
                    'variable1': col1,
                    'variable2': col2,
                    'pearson_corr': corr_val,
                    'spearman_corr': spearman_corr.iloc[i, j],
                    'kendall_corr': kendall_corr.iloc[i, j],
                    'abs_correlation': abs(corr_val)
                })

        corr_pairs_df = pd.DataFrame(corr_pairs).sort_values('abs_correlation', ascending=False)

        return {
            'pearson_correlation': pearson_corr,
            'spearman_correlation': spearman_corr,
            'kendall_correlation': kendall_corr,
            'correlation_pairs': corr_pairs_df,
            'strongest_correlations': corr_pairs_df.head(10)
        }

    def get_covariance_analysis(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Calculate covariance matrix and related analysis.

        Returns:
            Tuple of (covariance_matrix, analysis_dict)
        """
        if len(self.numerical_cols) < 2:
            return pd.DataFrame(), {'error': 'Need at least 2 numerical columns for covariance analysis'}

        cov_matrix = self.df[self.numerical_cols].cov()

        # Additional covariance insights
        analysis = {
            'covariance_matrix': cov_matrix,
            'variance_diagonal': np.diag(cov_matrix),
            'correlation_from_covariance': self._cov_to_corr(cov_matrix)
        }

        return cov_matrix, analysis

    def _cov_to_corr(self, cov_matrix: pd.DataFrame) -> pd.DataFrame:
        """
        Convert covariance matrix to correlation matrix.

        Args:
            cov_matrix: Input covariance matrix

        Returns:
            Correlation matrix
        """
        std_dev = np.sqrt(np.diag(cov_matrix))
        corr_matrix = cov_matrix.copy()
        for i in range(len(corr_matrix)):
            for j in range(len(corr_matrix)):
                corr_matrix.iloc[i, j] = cov_matrix.iloc[i, j] / (std_dev[i] * std_dev[j])
        return corr_matrix

    def detect_outliers(self, method: str = 'iqr', threshold: float = 1.5) -> Dict[str, Any]:
        """
        Detect outliers using various methods.

        Args:
            method: Method for outlier detection ('iqr', 'zscore', 'isolation_forest')
            threshold: Threshold for outlier detection

        Returns:
            Dictionary with outlier information
        """
        outlier_info = {}

        for col in self.numerical_cols:
            data = self.df[col].dropna()

            if method == 'iqr':
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                outliers = data[(data < lower_bound) | (data > upper_bound)]
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(data))
                outliers = data[z_scores > threshold]
            else:
                outliers = pd.Series(dtype=float)

            outlier_info[col] = {
                'outlier_count': len(outliers),
                'outlier_percentage': len(outliers) / len(data) * 100,
                'outlier_indices': outliers.index.tolist() if len(outliers) > 0 else [],
                'outlier_values': outliers.tolist() if len(outliers) > 0 else []
            }

        return outlier_info

    def get_distribution_analysis(self) -> Dict[str, Any]:
        """
        Analyze distributions of numerical variables.

        Returns:
            Dictionary with distribution analysis
        """
        dist_analysis = {}

        for col in self.numerical_cols:
            data = self.df[col].dropna()

            # Normality tests
            _, p_value_shapiro = stats.shapiro(data.sample(min(5000, len(data))))
            _, p_value_ks = stats.kstest(data, 'norm', args=(data.mean(), data.std()))

            # Distribution parameters
            dist_analysis[col] = {
                'mean': data.mean(),
                'median': data.median(),
                'std': data.std(),
                'skewness': stats.skew(data),
                'kurtosis': stats.kurtosis(data),
                'shapiro_p_value': p_value_shapiro,
                'ks_p_value': p_value_ks,
                'is_normal_shapiro': p_value_shapiro > 0.05,
                'is_normal_ks': p_value_ks > 0.05
            }

        return dist_analysis

    def get_comprehensive_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive descriptive analysis report.

        Returns:
            Complete analysis report
        """
        report = {
            'basic_statistics': self.get_basic_statistics(),
            'correlation_analysis': self.get_correlation_analysis(),
            'covariance_analysis': self.get_covariance_analysis()[1],
            'outlier_analysis': self.detect_outliers(),
            'distribution_analysis': self.get_distribution_analysis(),
            'dataset_info': {
                'total_rows': len(self.df),
                'total_columns': len(self.df.columns),
                'numerical_columns': len(self.numerical_cols),
                'categorical_columns': len(self.categorical_cols),
                'missing_values_total': self.df.isnull().sum().sum(),
                'missing_percentage_total': self.df.isnull().sum().sum() / (len(self.df) * len(self.df.columns)) * 100
            }
        }

        return report

def print_analysis_summary(report: Dict[str, Any]) -> None:
    """
    Print a formatted summary of the descriptive analysis.

    Args:
        report: Analysis report from DescriptiveAnalyzer
    """
    print("=" * 60)
    print("COMPREHENSIVE DESCRIPTIVE ANALYSIS REPORT")
    print("=" * 60)

    # Dataset info
    info = report['dataset_info']
    print(f"Dataset Shape: {info['total_rows']} rows × {info['total_columns']} columns")
    print(f"Missing Values: {info['missing_values_total']} ({info['missing_percentage_total']:.2f}%)")
    print()

    # Basic statistics summary
    if 'numerical_summary' in report['basic_statistics']:
        print("NUMERICAL COLUMNS SUMMARY:")
        num_summary = report['basic_statistics']['numerical_summary']
        print(num_summary[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']].round(2))
        print()

    # Correlation analysis
    corr_analysis = report['correlation_analysis']
    if 'strongest_correlations' in corr_analysis:
        print("TOP 10 STRONGEST CORRELATIONS:")
        strong_corr = corr_analysis['strongest_correlations']
        for _, row in strong_corr.head(5).iterrows():
            print(f"  {row['variable1']} ↔ {row['variable2']}: {row['pearson_corr']:.3f}")
        print()

    # Outlier analysis
    outlier_analysis = report['outlier_analysis']
    total_outliers = sum([col_data['outlier_count'] for col_data in outlier_analysis.values()])
    print(f"TOTAL OUTLIERS DETECTED: {total_outliers}")
    if total_outliers > 0:
        outlier_cols = [(col, data['outlier_count']) for col, data in outlier_analysis.items() if data['outlier_count'] > 0]
        outlier_cols.sort(key=lambda x: x[1], reverse=True)
        print("Outliers by column:")
        for col, count in outlier_cols[:5]:  # Top 5
            pct = outlier_analysis[col]['outlier_percentage']
            print(f"  {col}: {count} outliers ({pct:.2f}%)")
    print()

    # Distribution analysis
    dist_analysis = report['distribution_analysis']
    normal_cols = [col for col, data in dist_analysis.items() if data['is_normal_shapiro']]
    print(f"NORMALLY DISTRIBUTED COLUMNS (Shapiro test): {len(normal_cols)}/{len(dist_analysis)}")
    if normal_cols:
        print(f"  Normal: {', '.join(normal_cols[:3])}{'...' if len(normal_cols) > 3 else ''}")

    print("=" * 60)
