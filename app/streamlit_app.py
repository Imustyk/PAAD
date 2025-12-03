import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from src.data_loader import load_data, get_data_summary, print_data_overview, get_correlation_matrix
from src.descriptive_analysis import DescriptiveAnalyzer, print_analysis_summary
from src.preprocessing import DataTransformer
from src.visualization import DataVisualizer
from src.models import RegressionModelTrainer, compare_models
from src.time_series_analysis import TimeSeriesAnalyzer, ForecastingModel, compare_forecasting_models

# Set page configuration
st.set_page_config(
    page_title="AI Developer Performance Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .sidebar-header {
        font-size: 1.2rem;
        font-weight: bold;
        color: #34495e;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def main():
    st.markdown('<div class="main-header">📊 AI Developer Performance Analysis</div>', unsafe_allow_html=True)

    # Sidebar navigation
    st.sidebar.markdown('<div class="sidebar-header">Navigation</div>', unsafe_allow_html=True)

    page = st.sidebar.selectbox(
        "Choose Analysis Type",
        ["🏠 Overview", "📋 Data Loading", "📊 Descriptive Analysis",
         "🔧 Data Transformation", "📈 Data Visualization", "🤖 Regression Models",
         "🔮 Time Series & Forecasting"],
        key="main_nav"
    )

    # Load data (cached)
    @st.cache_data
    def load_dataset():
        try:
            df = load_data()
            return df
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return None

    df = load_dataset()

    if df is None:
        st.error("Failed to load dataset. Please check the data file.")
        return

    # Display current page
    if page == "🏠 Overview":
        show_overview(df)
    elif page == "📋 Data Loading":
        show_data_loading(df)
    elif page == "📊 Descriptive Analysis":
        show_descriptive_analysis(df)
    elif page == "🔧 Data Transformation":
        show_data_transformation(df)
    elif page == "📈 Data Visualization":
        show_data_visualization(df)
    elif page == "🤖 Regression Models":
        show_regression_models(df)
    elif page == "🔮 Time Series & Forecasting":
        show_time_series_forecasting(df)

def show_overview(df):
    st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Records", f"{len(df):,}")

    with col2:
        st.metric("Features", f"{len(df.columns)}")

    with col3:
        missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
        st.metric("Missing Data", f"{missing_pct:.1f}%")

    with col4:
        duplicates = df.duplicated().sum()
        st.metric("Duplicates", f"{duplicates}")

    st.markdown("---")

    # Dataset preview
    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(), width='stretch')

    # Basic info
    st.subheader("📊 Basic Information")
    summary = get_data_summary(df)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Numerical Columns:**")
        st.write(", ".join(summary['numerical_columns']))

        st.markdown("**Categorical Columns:**")
        st.write(", ".join(summary['categorical_columns']) if summary['categorical_columns'] else "None")

    with col2:
        st.markdown("**Data Types:**")
        # Convert dtypes to strings to avoid pyarrow serialization issues
        dtypes_list = [(col, str(dtype)) for col, dtype in summary['dtypes'].items()]
        dtypes_df = pd.DataFrame(dtypes_list, columns=['Column', 'Type'])
        st.dataframe(dtypes_df, width='stretch')

def show_data_loading(df):
    st.markdown('<div class="section-header">Data Loading & Summary</div>', unsafe_allow_html=True)

    # Dataset summary
    st.subheader("📊 Dataset Summary")

    summary = get_data_summary(df)

    # Create two columns
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📈 Shape & Missing Values")
        st.info(f"**Shape:** {summary['shape'][0]} rows × {summary['shape'][1]} columns")
        st.info(f"**Missing Values:** {sum(summary['missing_values'].values())} total")

        if summary['missing_values']:
            st.markdown("**Missing Values by Column:**")
            missing_df = pd.DataFrame({
                'Column': list(summary['missing_values'].keys()),
                'Missing': list(summary['missing_values'].values()),
                'Percentage': [f"{pct:.1f}%" for pct in summary['missing_percentage'].values()]
            })
            st.dataframe(missing_df[missing_df['Missing'] > 0], width='stretch')

    with col2:
        st.markdown("### 📋 Column Information")
        info_df = pd.DataFrame({
            'Column': df.columns,
            'Type': [str(df[col].dtype) for col in df.columns],
            'Unique Values': [df[col].nunique() for col in df.columns],
            'Non-Null': [df[col].notna().sum() for col in df.columns]
        })
        st.dataframe(info_df, width='stretch')

    # Statistical summary
    st.subheader("📊 Statistical Summary")
    st.dataframe(df.describe().round(2), width='stretch')

def show_descriptive_analysis(df):
    st.markdown('<div class="section-header">Descriptive Analysis</div>', unsafe_allow_html=True)

    # Initialize analyzer
    analyzer = DescriptiveAnalyzer(df)

    # Get comprehensive report
    with st.spinner("Generating comprehensive analysis..."):
        report = analyzer.get_comprehensive_report()

    # Display results in tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Statistics", "🔗 Correlations", "📈 Distributions", "🚨 Outliers"])

    with tab1:
        st.subheader("Basic Statistics")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Numerical Summary**")
            if 'numerical_summary' in report['basic_statistics']:
                st.dataframe(report['basic_statistics']['numerical_summary'].round(2),
                           width='stretch')

        with col2:
            st.markdown("**Additional Statistics**")
            if 'additional_numerical_stats' in report['basic_statistics']:
                st.dataframe(report['basic_statistics']['additional_numerical_stats'].round(3),
                           width='stretch')

    with tab2:
        st.subheader("Correlation Analysis")

        corr_method = st.selectbox("Correlation Method", ['pearson', 'spearman', 'kendall'],
                                 key="corr_method")

        if corr_method in report['correlation_analysis']:
            corr_matrix = analyzer.df[analyzer.numerical_cols].corr(method=corr_method)

            # Heatmap
            fig = plt.figure(figsize=(10, 8))
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm',
                       center=0, square=True, linewidths=0.5)
            plt.title(f'Correlation Heatmap ({corr_method.capitalize()})')
            st.pyplot(fig)

            # Top correlations
            if 'strongest_correlations' in report['correlation_analysis']:
                st.markdown("**Top 10 Strongest Correlations**")
                strong_corr = report['correlation_analysis']['strongest_correlations']
                st.dataframe(strong_corr[['variable1', 'variable2', 'pearson_corr']].round(3),
                           width='stretch')

    with tab3:
        st.subheader("Distribution Analysis")

        if 'distribution_analysis' in report:
            dist_df = pd.DataFrame(report['distribution_analysis']).T

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Normality Tests**")
                normality_df = dist_df[['is_normal_shapiro', 'is_normal_ks']].copy()
                normality_df.columns = ['Shapiro-Wilk', 'Kolmogorov-Smirnov']
                st.dataframe(normality_df, width='stretch')

            with col2:
                st.markdown("**Distribution Parameters**")
                params_df = dist_df[['mean', 'std', 'skewness', 'kurtosis']].round(3)
                st.dataframe(params_df, width='stretch')

    with tab4:
        st.subheader("Outlier Analysis")

        outlier_method = st.selectbox("Outlier Detection Method", ['iqr', 'zscore'],
                                    key="outlier_method")

        threshold = st.slider("Threshold", 1.0, 3.0, 1.5 if outlier_method == 'iqr' else 3.0,
                            key="outlier_threshold")

        outliers = analyzer.detect_outliers(method=outlier_method, threshold=threshold)

        # Summary
        total_outliers = sum([col_data['outlier_count'] for col_data in outliers.values()])
        st.metric("Total Outliers Detected", total_outliers)

        # Details
        outlier_df = pd.DataFrame([
            {'Column': col, 'Outliers': data['outlier_count'],
             'Percentage': f"{data['outlier_percentage']:.2f}%"}
            for col, data in outliers.items()
        ])
        st.dataframe(outlier_df, width='stretch')

def show_data_transformation(df):
    st.markdown('<div class="section-header">Data Transformation</div>', unsafe_allow_html=True)

    # Initialize transformer
    transformer = DataTransformer(df)

    # Transformation options
    st.subheader("🔧 Transformation Pipeline")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Data Cleaning**")
        remove_duplicates = st.checkbox("Remove Duplicates", value=True)
        handle_missing = st.selectbox("Handle Missing Values", ['drop', 'fill', 'interpolate'])
        if handle_missing == 'fill':
            fill_method = st.selectbox("Fill Method", ['mean', 'median', 'mode'])

    with col2:
        st.markdown("**Feature Engineering**")
        encode_categorical = st.checkbox("Encode Categorical Variables")
        if encode_categorical:
            encoding_method = st.selectbox("Encoding Method", ['onehot', 'label'])

        create_bins = st.checkbox("Create Bins for Numerical Features")
        if create_bins:
            bin_strategy = st.selectbox("Binning Strategy", ['equal_width', 'equal_freq'])

    # Apply transformations
    if st.button("Apply Transformations", key="apply_transforms"):
        with st.spinner("Applying transformations..."):
            # Clean data
            if handle_missing == 'fill':
                missing_strategy = fill_method
            else:
                missing_strategy = None

            transformer.clean_data(
                remove_duplicates=remove_duplicates,
                handle_missing=handle_missing,
                missing_strategy=missing_strategy
            )

            # Encode categorical
            if encode_categorical:
                cat_cols = transformer.df.select_dtypes(include=['object', 'category']).columns.tolist()
                if cat_cols:
                    transformer.encode_categorical(columns=cat_cols, method=encoding_method)

            # Create bins
            if create_bins:
                num_cols = transformer.df.select_dtypes(include=[np.number]).columns.tolist()
                if num_cols and len(num_cols) > 0:
                    transformer.apply_binning(columns=num_cols[:3], strategy=bin_strategy)  # First 3 columns

            st.success("Transformations applied successfully!")

            # Show results
            st.subheader("📊 Transformation Results")
            st.markdown(f"**Original shape:** {df.shape}")
            st.markdown(f"**Transformed shape:** {transformer.df.shape}")

            st.markdown("**Applied Transformations:**")
            for transform in transformer.get_transformation_log():
                st.markdown(f"• {transform}")

            # Preview transformed data
            st.subheader("📋 Transformed Data Preview")
            st.dataframe(transformer.get_transformed_data().head(), width='stretch')

def show_data_visualization(df):
    st.markdown('<div class="section-header">Data Visualization</div>', unsafe_allow_html=True)

    # Initialize visualizer
    use_plotly = st.checkbox("Use Interactive Plots (Plotly)", value=False)
    visualizer = DataVisualizer(df, use_plotly=use_plotly)

    # Visualization type
    viz_type = st.selectbox(
        "Visualization Type",
        ["Histograms", "Box Plots", "Correlation Heatmap", "Scatter Plots", "Pair Plot"],
        key="viz_type"
    )

    if viz_type == "Histograms":
        st.subheader("📊 Distribution Histograms")

        columns = st.multiselect(
            "Select columns to plot",
            df.select_dtypes(include=[np.number]).columns.tolist(),
            default=df.select_dtypes(include=[np.number]).columns.tolist()[:4],
            key="hist_cols"
        )

        if columns:
            bins = st.slider("Number of bins", 5, 50, 30, key="hist_bins")
            visualizer.create_histograms(columns=columns, bins=bins)

    elif viz_type == "Box Plots":
        st.subheader("📦 Box Plots")

        columns = st.multiselect(
            "Select numerical columns",
            df.select_dtypes(include=[np.number]).columns.tolist(),
            default=df.select_dtypes(include=[np.number]).columns.tolist()[:3],
            key="box_cols"
        )

        hue_col = st.selectbox(
            "Group by (optional)",
            ["None"] + df.select_dtypes(include=['object', 'category']).columns.tolist(),
            key="box_hue"
        )

        if columns:
            hue = None if hue_col == "None" else hue_col
            visualizer.create_boxplots(columns=columns, by_category=hue)

    elif viz_type == "Correlation Heatmap":
        st.subheader("🔗 Correlation Heatmap")

        method = st.selectbox("Correlation method", ['pearson', 'spearman', 'kendall'], key="corr_method_viz")
        annot = st.checkbox("Show correlation values", value=True, key="corr_annot")

        visualizer.create_correlation_heatmap(method=method, annot=annot)

    elif viz_type == "Scatter Plots":
        st.subheader("📈 Scatter Plots")

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        col1, col2 = st.columns(2)
        with col1:
            x_vars = st.multiselect("X variables", num_cols, default=num_cols[:2], key="scatter_x")
        with col2:
            y_vars = st.multiselect("Y variables", num_cols, default=num_cols[2:4], key="scatter_y")

        hue_col = st.selectbox(
            "Color by (optional)",
            ["None"] + df.columns.tolist(),
            key="scatter_hue"
        )

        if x_vars and y_vars:
            hue = None if hue_col == "None" else hue_col
            visualizer.create_scatter_plots(x_vars, y_vars, hue=hue)

    elif viz_type == "Pair Plot":
        st.subheader("🔗 Pairwise Relationships")

        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        selected_cols = st.multiselect(
            "Select variables for pair plot",
            num_cols,
            default=num_cols[:4],
            key="pair_cols"
        )

        hue_col = st.selectbox(
            "Color by (optional)",
            ["None"] + df.columns.tolist(),
            key="pair_hue"
        )

        if len(selected_cols) >= 2:
            hue = None if hue_col == "None" else hue_col
            visualizer.create_pairplot(vars=selected_cols, hue=hue)

def show_regression_models(df):
    st.markdown('<div class="section-header">Regression Models</div>', unsafe_allow_html=True)

    # Target selection
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    target_col = st.selectbox("Select Target Variable", numerical_cols, key="target_col")

    if target_col:
        # Model training
        if st.button("Train All Models", key="train_models"):
            with st.spinner("Training models... This may take a few minutes."):
                trainer = RegressionModelTrainer()
                results_df = trainer.train_all_models(df, target_col)

                # Store results in session state
                st.session_state['model_results'] = results_df
                st.session_state['trainer'] = trainer

            st.success("Model training completed!")

        # Display results if available
        if 'model_results' in st.session_state:
            results_df = st.session_state['model_results']

            st.subheader("📊 Model Performance Comparison")

            # Filter out models with errors
            valid_results = results_df.dropna(subset=['r2_score'])

            if not valid_results.empty:
                # Best model
                best_model = valid_results.loc[valid_results['r2_score'].idxmax()]
                st.metric("Best Model", best_model['model_type'],
                         f"R² = {best_model['r2_score']:.3f}")

                # Results table
                display_cols = ['model_type', 'r2_score', 'mae', 'rmse', 'mape']
                st.dataframe(valid_results[display_cols].round(4), width='stretch')

                # Feature importance for best model
                if 'trainer' in st.session_state:
                    trainer = st.session_state['trainer']

                    st.subheader("🔍 Feature Importance")
                    importance_df = trainer.get_feature_importance(best_model['model_type'])

                    if importance_df is not None:
                        fig = px.bar(importance_df.head(10),
                                   x='importance', y='feature',
                                   orientation='h',
                                   title=f"Top 10 Features - {best_model['model_type']}")
                        st.plotly_chart(fig, width='stretch')
                    else:
                        st.info("Feature importance not available for this model type.")
            else:
                st.error("No valid model results. Check for errors in training.")

def show_time_series_forecasting(df):
    st.markdown('<div class="section-header">Time Series Analysis & Forecasting</div>', unsafe_allow_html=True)

    # Check for datetime columns
    datetime_cols = []
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            datetime_cols.append(col)
        else:
            try:
                pd.to_datetime(df[col].head())
                datetime_cols.append(col)
            except:
                pass

    if not datetime_cols:
        st.warning("No datetime columns detected. Time series analysis requires a time column.")
        st.info("Please ensure your dataset has a datetime column for time series analysis.")
        return

    # Time series setup
    time_col = st.selectbox("Select Time Column", datetime_cols, key="ts_time_col")
    value_col = st.selectbox("Select Value Column",
                           df.select_dtypes(include=[np.number]).columns.tolist(),
                           key="ts_value_col")

    if time_col and value_col:
        # Initialize time series analyzer
        analyzer = TimeSeriesAnalyzer(df, time_col, value_col)

        # Analysis type
        analysis_type = st.selectbox(
            "Analysis Type",
            ["Stationarity Tests", "Decomposition", "ACF/PACF", "Forecasting"],
            key="ts_analysis_type"
        )

        if analysis_type == "Stationarity Tests":
            st.subheader("📊 Stationarity Tests")

            test_type = st.selectbox("Test Type", ['adf', 'kpss'], key="stationarity_test")

            if st.button("Run Test", key="run_stationarity"):
                result = analyzer.test_stationarity(test=test_type)

                if 'error' in result:
                    st.error(result['error'])
                else:
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Test Statistic", f"{result['test_statistic']:.4f}")
                    with col2:
                        st.metric("P-Value", f"{result['p_value']:.4f}")
                    with col3:
                        st.metric("Stationary", "Yes" if result['is_stationary'] else "No")

                    st.markdown("**Critical Values:**")
                    cv_df = pd.DataFrame(list(result['critical_values'].items()),
                                       columns=['Significance Level', 'Value'])
                    st.dataframe(cv_df, width='stretch')

        elif analysis_type == "Decomposition":
            st.subheader("🔍 Time Series Decomposition")

            model_type = st.selectbox("Decomposition Model", ['additive', 'multiplicative'],
                                    key="decomp_model")

            if st.button("Decompose Series", key="decompose"):
                result = analyzer.decompose_time_series(model=model_type)

                if 'error' in result:
                    st.error(result['error'])
                else:
                    st.success("Decomposition completed!")

                    # Plot decomposition
                    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
                    result['observed'].plot(ax=axes[0], title='Observed')
                    result['trend'].plot(ax=axes[1], title='Trend')
                    result['seasonal'].plot(ax=axes[2], title='Seasonal')
                    result['residual'].plot(ax=axes[3], title='Residual')
                    plt.tight_layout()
                    st.pyplot(fig)

        elif analysis_type == "ACF/PACF":
            st.subheader("📈 ACF & PACF Analysis")

            lags = st.slider("Number of Lags", 10, 100, 40, key="acf_lags")

            if st.button("Plot ACF/PACF", key="plot_acf_pacf"):
                analyzer.plot_acf_pacf(lags=lags)
                st.pyplot(plt.gcf())

        elif analysis_type == "Forecasting":
            st.subheader("🔮 Time Series Forecasting")

            # Model selection
            model_type = st.selectbox(
                "Forecasting Model",
                ["ARIMA", "SARIMA", "Exponential Smoothing", "Moving Average"],
                key="forecast_model"
            )

            # Model parameters
            col1, col2, col3 = st.columns(3)

            with col1:
                steps = st.slider("Forecast Steps", 1, 50, 10, key="forecast_steps")

            if model_type in ["ARIMA", "SARIMA"]:
                with col2:
                    p = st.slider("AR Order (p)", 0, 5, 1, key="arima_p")
                with col3:
                    d = st.slider("Differencing (d)", 0, 2, 1, key="arima_d")
                q = st.slider("MA Order (q)", 0, 5, 1, key="arima_q")

                if model_type == "SARIMA":
                    seasonal_p = st.slider("Seasonal AR (P)", 0, 2, 0, key="sarima_P")
                    seasonal_d = st.slider("Seasonal Differencing (D)", 0, 1, 0, key="sarima_D")
                    seasonal_q = st.slider("Seasonal MA (Q)", 0, 2, 0, key="sarima_Q")
                    seasonal_periods = st.slider("Seasonal Period", 2, 24, 12, key="seasonal_periods")

            elif model_type == "Exponential Smoothing":
                with col2:
                    trend = st.selectbox("Trend", [None, 'add', 'mul'], key="es_trend")
                with col3:
                    seasonal = st.selectbox("Seasonal", [None, 'add', 'mul'], key="es_seasonal")
                seasonal_periods = st.slider("Seasonal Periods", 2, 24, 12, key="es_seasonal_periods") if seasonal else None

            elif model_type == "Moving Average":
                with col2:
                    window = st.slider("Window Size", 2, 20, 5, key="ma_window")

            # Train and forecast
            if st.button("Train Model & Forecast", key="train_forecast"):
                with st.spinner("Training model and generating forecast..."):
                    forecaster = ForecastingModel(df, time_col, value_col)

                    # Fit model
                    if model_type == "ARIMA":
                        fit_result = forecaster.fit_arima(order=(p, d, q))
                    elif model_type == "SARIMA":
                        fit_result = forecaster.fit_arima(
                            order=(p, d, q),
                            seasonal_order=(seasonal_p, seasonal_d, seasonal_q, seasonal_periods)
                        )
                    elif model_type == "Exponential Smoothing":
                        fit_result = forecaster.fit_exponential_smoothing(
                            trend=trend, seasonal=seasonal, seasonal_periods=seasonal_periods
                        )
                    elif model_type == "Moving Average":
                        fit_result = forecaster.fit_moving_average(window=window)

                    if 'error' in fit_result:
                        st.error(f"Model fitting failed: {fit_result['error']}")
                    else:
                        # Generate forecast
                        forecast_result = forecaster.forecast(steps=steps)

                        if 'error' in forecast_result:
                            st.error(f"Forecasting failed: {forecast_result['error']}")
                        else:
                            st.success("Forecast generated successfully!")

                            # Display metrics
                            st.subheader("📊 Model Information")
                            st.json(fit_result)

                            # Plot forecast
                            st.subheader("📈 Forecast Visualization")
                            forecaster.plot_forecast(forecast_result)
                            st.pyplot(plt.gcf())

                            # Forecast table
                            st.subheader("📋 Forecast Data")
                            st.dataframe(forecast_result['forecast'], width='stretch')

if __name__ == "__main__":
    main()
