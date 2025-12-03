import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from typing import Dict, Any, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    plt.style.use('seaborn-v0_8-darkgrid')
except OSError:
    try:
        plt.style.use('seaborn-darkgrid')
    except OSError:
        plt.style.use('default')

try:
    sns.set_palette('husl')
except:
    pass

class TimeSeriesAnalyzer:
    """
    Comprehensive time series analysis class supporting decomposition,
    stationarity testing, and forecasting models.
    """

    def __init__(self, df: pd.DataFrame, time_col: str = None, value_col: str = None):
        """
        Initialize with dataframe and time series columns.

        Args:
            df: Input dataframe
            time_col: Name of time column
            value_col: Name of value column to analyze
        """
        self.df = df.copy()
        self.time_col = time_col
        self.value_col = value_col
        self.ts_data = None
        self.decomposition = None

        # Prepare time series data
        if time_col and value_col:
            self._prepare_time_series()

    def _prepare_time_series(self) -> None:
        """
        Prepare time series data by setting datetime index.
        """
        if self.time_col not in self.df.columns or self.value_col not in self.df.columns:
            print(f"Warning: Columns {self.time_col} or {self.value_col} not found")
            return

        # Convert to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(self.df[self.time_col]):
            try:
                self.df[self.time_col] = pd.to_datetime(self.df[self.time_col])
            except Exception as e:
                print(f"Error converting {self.time_col} to datetime: {e}")
                return

        # Sort and set index
        self.ts_data = self.df.sort_values(self.time_col).set_index(self.time_col)[self.value_col]

        # Handle missing values
        self.ts_data = self.ts_data.dropna()

    def test_stationarity(self, test: str = 'adf') -> Dict[str, Any]:
        """
        Test for stationarity using ADF or KPSS test.

        Args:
            test: Test to use ('adf' or 'kpss')

        Returns:
            dictionary with test results
        """
        if self.ts_data is None:
            return {'error': 'Time series data not prepared'}

        if test == 'adf':
            result = adfuller(self.ts_data, autolag='AIC')
            test_statistic = result[0]
            p_value = result[1]
            critical_values = result[4]

            return {
                'test': 'Augmented Dickey-Fuller',
                'test_statistic': test_statistic,
                'p_value': p_value,
                'critical_values': critical_values,
                'is_stationary': p_value < 0.05,
                'interpretation': 'Stationary' if p_value < 0.05 else 'Non-stationary'
            }

        elif test == 'kpss':
            result = kpss(self.ts_data, regression='c', nlags='auto')
            test_statistic = result[0]
            p_value = result[1]
            critical_values = result[3]

            return {
                'test': 'KPSS',
                'test_statistic': test_statistic,
                'p_value': p_value,
                'critical_values': critical_values,
                'is_stationary': p_value >= 0.05,
                'interpretation': 'Stationary' if p_value >= 0.05 else 'Non-stationary'
            }

        else:
            return {'error': f'Unknown test: {test}'}

    def decompose_time_series(self, model: str = 'additive', period: int = None,
                            extrapolate_trend: int = 0) -> Dict[str, pd.Series]:
        """
        Decompose time series into trend, seasonal, and residual components.

        Args:
            model: Decomposition model ('additive' or 'multiplicative')
            period: Period for seasonal decomposition (auto-detected if None)
            extrapolate_trend: Number of periods to extrapolate trend

        Returns:
            dictionary with decomposed components
        """
        if self.ts_data is None:
            return {'error': 'Time series data not prepared'}

        # Auto-detect period if not provided
        if period is None:
            # Try to infer frequency
            try:
                inferred_freq = pd.infer_freq(self.ts_data.index)
                if inferred_freq:
                    if 'D' in inferred_freq:
                        period = 7  # Weekly seasonality for daily data
                    elif 'H' in inferred_freq:
                        period = 24  # Daily seasonality for hourly data
                    elif 'M' in inferred_freq:
                        period = 12  # Yearly seasonality for monthly data
                    else:
                        period = 12  # Default
                else:
                    period = min(12, len(self.ts_data) // 2)
            except:
                period = min(12, len(self.ts_data) // 2)

        try:
            self.decomposition = seasonal_decompose(
                self.ts_data,
                model=model,
                period=period,
                extrapolate_trend=extrapolate_trend
            )

            return {
                'trend': self.decomposition.trend,
                'seasonal': self.decomposition.seasonal,
                'residual': self.decomposition.resid,
                'observed': self.decomposition.observed,
                'model': model,
                'period': period
            }

        except Exception as e:
            return {'error': f'Decomposition failed: {str(e)}'}

    def plot_decomposition(self, figsize: tuple = (12, 10)) -> None:
        """
        Plot the decomposed time series components.

        Args:
            figsize: Figure size for the plot
        """
        if self.decomposition is None:
            print("No decomposition available. Run decompose_time_series() first.")
            return

        fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)

        self.decomposition.observed.plot(ax=axes[0], title='Observed')
        self.decomposition.trend.plot(ax=axes[1], title='Trend')
        self.decomposition.seasonal.plot(ax=axes[2], title='Seasonal')
        self.decomposition.resid.plot(ax=axes[3], title='Residual')

        plt.tight_layout()
        plt.show()

    def plot_acf_pacf(self, lags: int = 40, figsize: tuple = (12, 6)) -> None:
        """
        Plot ACF and PACF for time series analysis.

        Args:
            lags: Number of lags to plot
            figsize: Figure size for the plot
        """
        if self.ts_data is None:
            print("Time series data not prepared")
            return

        fig, axes = plt.subplots(1, 2, figsize=figsize)

        plot_acf(self.ts_data, lags=lags, ax=axes[0])
        plot_pacf(self.ts_data, lags=lags, ax=axes[1])

        plt.tight_layout()
        plt.show()

class ForecastingModel:
    """
    Time series forecasting models including ARIMA, SARIMA, and moving averages.
    """

    def __init__(self, df: pd.DataFrame, time_col: str = None, value_col: str = None):
        """
        Initialize forecasting model.

        Args:
            df: Input dataframe
            time_col: Time column name
            value_col: Value column name
        """
        self.df = df.copy()
        self.time_col = time_col
        self.value_col = value_col
        self.ts_data = None
        self.model = None
        self.model_type = None
        self.predictions = None

        if time_col and value_col:
            self._prepare_data()

    def _prepare_data(self) -> None:
        """
        Prepare time series data for forecasting.
        """
        if self.time_col not in self.df.columns or self.value_col not in self.df.columns:
            return

        if not pd.api.types.is_datetime64_any_dtype(self.df[self.time_col]):
            try:
                self.df[self.time_col] = pd.to_datetime(self.df[self.time_col])
            except:
                return

        self.ts_data = self.df.sort_values(self.time_col).set_index(self.time_col)[self.value_col].dropna()

    def fit_arima(self, order: tuple = (1, 1, 1), seasonal_order: tuple = None) -> Dict[str, Any]:
        """
        Fit ARIMA or SARIMA model.

        Args:
            order: ARIMA order (p, d, q)
            seasonal_order: Seasonal order for SARIMA (P, D, Q, s)

        Returns:
            dictionary with model information
        """
        if self.ts_data is None:
            return {'error': 'Time series data not prepared'}

        try:
            if seasonal_order:
                self.model = SARIMAX(self.ts_data, order=order, seasonal_order=seasonal_order)
                self.model_type = 'SARIMA'
            else:
                self.model = ARIMA(self.ts_data, order=order)
                self.model_type = 'ARIMA'

            fitted_model = self.model.fit()
            self.fitted_model = fitted_model

            # Get model summary
            summary = str(fitted_model.summary())

            return {
                'model_type': self.model_type,
                'order': order,
                'seasonal_order': seasonal_order,
                'aic': fitted_model.aic,
                'bic': fitted_model.bic,
                'log_likelihood': fitted_model.llf,
                'summary': summary
            }

        except Exception as e:
            return {'error': f'Model fitting failed: {str(e)}'}

    def fit_exponential_smoothing(self, trend: str = None, seasonal: str = None,
                                seasonal_periods: int = None) -> Dict[str, Any]:
        """
        Fit Exponential Smoothing model.

        Args:
            trend: Trend component ('add', 'mul', None)
            seasonal: Seasonal component ('add', 'mul', None)
            seasonal_periods: Number of seasonal periods

        Returns:
            dictionary with model information
        """
        if self.ts_data is None:
            return {'error': 'Time series data not prepared'}

        try:
            self.model = ExponentialSmoothing(
                self.ts_data,
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods
            )
            fitted_model = self.model.fit()
            self.fitted_model = fitted_model
            self.model_type = 'Exponential Smoothing'

            return {
                'model_type': self.model_type,
                'trend': trend,
                'seasonal': seasonal,
                'seasonal_periods': seasonal_periods,
                'aic': fitted_model.aic if hasattr(fitted_model, 'aic') else None,
                'bic': fitted_model.bic if hasattr(fitted_model, 'bic') else None
            }

        except Exception as e:
            return {'error': f'Model fitting failed: {str(e)}'}

    def fit_moving_average(self, window: int = 3) -> Dict[str, Any]:
        """
        Fit simple moving average model.

        Args:
            window: Window size for moving average

        Returns:
            dictionary with model information
        """
        if self.ts_data is None:
            return {'error': 'Time series data not prepared'}

        try:
            # Simple moving average as forecast
            self.model = 'moving_average'
            self.model_type = f'Moving Average ({window})'
            self.ma_window = window

            return {
                'model_type': self.model_type,
                'window': window,
                'description': f'Simple moving average with window size {window}'
            }

        except Exception as e:
            return {'error': f'Model fitting failed: {str(e)}'}

    def forecast(self, steps: int = 10, confidence_level: float = 0.95) -> Dict[str, Any]:
        """
        Generate forecasts.

        Args:
            steps: Number of steps to forecast
            confidence_level: Confidence level for prediction intervals

        Returns:
            dictionary with forecast results
        """
        if self.model is None:
            return {'error': 'No model fitted'}

        try:
            if self.model_type in ['ARIMA', 'SARIMA']:
                forecast_result = self.fitted_model.forecast(steps=steps)
                if hasattr(self.fitted_model, 'get_prediction'):
                    pred = self.fitted_model.get_prediction(start=len(self.ts_data), end=len(self.ts_data)+steps-1)
                    pred_ci = pred.conf_int(alpha=1-confidence_level)
                else:
                    pred_ci = None

            elif self.model_type == 'Exponential Smoothing':
                forecast_result = self.fitted_model.forecast(steps=steps)
                pred_ci = None  # Could implement prediction intervals

            elif 'Moving Average' in self.model_type:
                # Simple moving average forecast (last MA value repeated)
                ma_values = self.ts_data.rolling(window=self.ma_window).mean()
                last_ma = ma_values.iloc[-1]
                forecast_result = pd.Series([last_ma] * steps)
                forecast_result.index = pd.date_range(
                    start=self.ts_data.index[-1] + pd.Timedelta(days=1),
                    periods=steps,
                    freq='D'
                )
                pred_ci = None

            else:
                return {'error': f'Forecasting not implemented for {self.model_type}'}

            # Create forecast dataframe
            forecast_df = pd.DataFrame({
                'forecast': forecast_result,
                'lower_ci': pred_ci.iloc[:, 0] if pred_ci is not None else None,
                'upper_ci': pred_ci.iloc[:, 1] if pred_ci is not None else None
            })

            return {
                'forecast': forecast_df,
                'steps': steps,
                'model_type': self.model_type,
                'confidence_level': confidence_level
            }

        except Exception as e:
            return {'error': f'Forecasting failed: {str(e)}'}

    def evaluate_forecast(self, train_size: float = 0.8, test_steps: int = 10) -> Dict[str, Any]:
        """
        Evaluate forecast accuracy using train-test split.

        Args:
            train_size: Proportion of data for training
            test_steps: Number of steps to test

        Returns:
            dictionary with evaluation metrics
        """
        if self.ts_data is None or self.model is None:
            return {'error': 'Data or model not prepared'}

        try:
            n_train = int(len(self.ts_data) * train_size)
            train_data = self.ts_data[:n_train]
            test_data = self.ts_data[n_train:n_train+test_steps]

            if len(test_data) == 0:
                return {'error': 'Not enough data for evaluation'}

            # Refit model on training data
            if self.model_type in ['ARIMA', 'SARIMA']:
                if self.model_type == 'SARIMA':
                    temp_model = SARIMAX(train_data, order=self.model.order,
                                       seasonal_order=self.model.seasonal_order)
                else:
                    temp_model = ARIMA(train_data, order=self.model.order)
                fitted_temp = temp_model.fit()

                predictions = fitted_temp.forecast(steps=len(test_data))

            elif self.model_type == 'Exponential Smoothing':
                temp_model = ExponentialSmoothing(train_data, trend=self.model.trend,
                                                seasonal=self.model.seasonal,
                                                seasonal_periods=self.model.seasonal_periods)
                fitted_temp = temp_model.fit()
                predictions = fitted_temp.forecast(steps=len(test_data))

            elif 'Moving Average' in self.model_type:
                ma_values = train_data.rolling(window=self.ma_window).mean()
                last_ma = ma_values.iloc[-1]
                predictions = pd.Series([last_ma] * len(test_data))

            else:
                return {'error': f'Evaluation not implemented for {self.model_type}'}

            # Calculate metrics
            mae = mean_absolute_error(test_data, predictions)
            mse = mean_squared_error(test_data, predictions)
            rmse = np.sqrt(mse)
            mape = np.mean(np.abs((test_data - predictions) / test_data)) * 100

            return {
                'mae': mae,
                'mse': mse,
                'rmse': rmse,
                'mape': mape,
                'predictions': predictions,
                'actual': test_data,
                'model_type': self.model_type
            }

        except Exception as e:
            return {'error': f'Evaluation failed: {str(e)}'}

    def plot_forecast(self, forecast_result: Dict, steps_to_show: int = 50,
                     figsize: tuple = (12, 6)) -> None:
        """
        Plot forecast results with historical data.

        Args:
            forecast_result: Result from forecast method
            steps_to_show: Number of historical steps to show
            figsize: Figure size for the plot
        """
        if 'error' in forecast_result:
            print(f"Error: {forecast_result['error']}")
            return

        plt.figure(figsize=figsize)

        # Plot historical data
        historical_data = self.ts_data[-steps_to_show:] if steps_to_show else self.ts_data
        plt.plot(historical_data.index, historical_data.values,
                label='Historical', color='blue')

        # Plot forecast
        forecast_data = forecast_result['forecast']
        plt.plot(forecast_data.index, forecast_data['forecast'].values,
                label='Forecast', color='red', linestyle='--')

        # Plot confidence intervals if available
        if 'lower_ci' in forecast_data.columns and 'upper_ci' in forecast_data.columns:
            plt.fill_between(forecast_data.index,
                           forecast_data['lower_ci'],
                           forecast_data['upper_ci'],
                           alpha=0.3, color='red', label=f"{int(forecast_result['confidence_level']*100)}% CI")

        plt.title(f'{forecast_result["model_type"]} Forecast')
        plt.xlabel('Time')
        plt.ylabel(self.value_col or 'Value')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

def compare_forecasting_models(df: pd.DataFrame, time_col: str, value_col: str,
                              models_config: Dict[str, Dict], train_size: float = 0.8) -> pd.DataFrame:
    """
    Compare multiple forecasting models.

    Args:
        df: Input dataframe
        time_col: Time column name
        value_col: Value column name
        models_config: dictionary of model configurations
        train_size: Training data proportion

    Returns:
        DataFrame with model comparison results
    """
    results = []

    for model_name, config in models_config.items():
        try:
            forecaster = ForecastingModel(df, time_col, value_col)

            # Fit model
            if config['type'] == 'arima':
                fit_result = forecaster.fit_arima(**config.get('params', {}))
            elif config['type'] == 'exponential_smoothing':
                fit_result = forecaster.fit_exponential_smoothing(**config.get('params', {}))
            elif config['type'] == 'moving_average':
                fit_result = forecaster.fit_moving_average(**config.get('params', {}))
            else:
                continue

            if 'error' in fit_result:
                results.append({
                    'model': model_name,
                    'error': fit_result['error'],
                    'mae': None, 'rmse': None, 'mape': None
                })
                continue

            # Evaluate model
            eval_result = forecaster.evaluate_forecast(train_size=train_size)

            if 'error' in eval_result:
                results.append({
                    'model': model_name,
                    'error': eval_result['error'],
                    'mae': None, 'rmse': None, 'mape': None
                })
            else:
                results.append({
                    'model': model_name,
                    'mae': eval_result['mae'],
                    'rmse': eval_result['rmse'],
                    'mape': eval_result['mape'],
                    'error': None
                })

        except Exception as e:
            results.append({
                'model': model_name,
                'error': str(e),
                'mae': None, 'rmse': None, 'mape': None
            })

    return pd.DataFrame(results)
