import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Set style for matplotlib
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

class DataVisualizer:
    """
    Comprehensive data visualization class with matplotlib and plotly support.
    """

    def __init__(self, df: pd.DataFrame, use_plotly: bool = False):
        """
        Initialize with dataframe.

        Args:
            df: Input dataframe for visualization
            use_plotly: Whether to use plotly for interactive plots
        """
        self.df = df.copy()
        self.use_plotly = use_plotly
        self.numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    def create_histograms(self, columns: List[str] = None, bins: int = 30,
                         figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Create histograms for numerical columns.

        Args:
            columns: Columns to plot (if None, plot all numerical)
            bins: Number of bins for histograms
            figsize: Figure size for matplotlib plots
        """
        if columns is None:
            columns = self.numerical_cols

        if self.use_plotly:
            # Plotly histograms
            n_cols = min(3, len(columns))
            n_rows = (len(columns) + n_cols - 1) // n_cols

            fig = make_subplots(rows=n_rows, cols=n_cols,
                              subplot_titles=columns,
                              specs=[[{'type': 'histogram'} for _ in range(n_cols)] for _ in range(n_rows)])

            for i, col in enumerate(columns):
                row = i // n_cols + 1
                col_pos = i % n_cols + 1

                if col in self.df.columns:
                    fig.add_trace(
                        go.Histogram(x=self.df[col], nbinsx=bins, name=col),
                        row=row, col=col_pos
                    )

            fig.update_layout(height=300*n_rows, title_text="Distribution Histograms")
            fig.show()
        else:
            # Matplotlib histograms
            n_cols = min(3, len(columns))
            n_rows = (len(columns) + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
            if n_rows == 1:
                axes = [axes]
            if n_cols == 1:
                axes = [[ax] for ax in axes]

            for i, col in enumerate(columns):
                if col not in self.df.columns:
                    continue

                row = i // n_cols
                col_pos = i % n_cols

                if n_rows == 1 and n_cols == 1:
                    ax = axes[0]
                elif n_rows == 1:
                    ax = axes[col_pos]
                else:
                    ax = axes[row][col_pos]

                ax.hist(self.df[col], bins=bins, alpha=0.7, edgecolor='black')
                ax.set_title(f'Distribution of {col}')
                ax.set_xlabel(col)
                ax.set_ylabel('Frequency')

            # Hide empty subplots
            for i in range(len(columns), n_rows * n_cols):
                row = i // n_cols
                col_pos = i % n_cols
                if n_rows == 1 and n_cols == 1:
                    axes[0].set_visible(False)
                elif n_rows == 1:
                    axes[col_pos].set_visible(False)
                else:
                    axes[row][col_pos].set_visible(False)

            plt.tight_layout()
            plt.show()

    def create_boxplots(self, columns: List[str] = None, by_category: Optional[str] = None,
                       figsize: Tuple[int, int] = (15, 8)) -> None:
        """
        Create boxplots for numerical columns.

        Args:
            columns: Columns to plot (if None, plot all numerical)
            by_category: Categorical column to group by
            figsize: Figure size for matplotlib plots
        """
        if columns is None:
            columns = self.numerical_cols[:6]  # Limit to first 6 for readability

        if self.use_plotly:
            if by_category and by_category in self.df.columns:
                # Grouped boxplots
                fig = px.box(self.df, x=by_category, y=columns[0] if len(columns) == 1 else None,
                           title=f"Boxplot by {by_category}")
                if len(columns) > 1:
                    fig = make_subplots(rows=1, cols=len(columns), subplot_titles=columns)
                    for i, col in enumerate(columns):
                        box_fig = px.box(self.df, x=by_category, y=col)
                        for trace in box_fig.data:
                            fig.add_trace(trace, row=1, col=i+1)
                    fig.update_layout(title_text=f"Boxplots by {by_category}")
            else:
                # Single boxplots
                if len(columns) == 1:
                    fig = px.box(self.df, y=columns[0], title=f"Boxplot of {columns[0]}")
                else:
                    fig = make_subplots(rows=1, cols=len(columns), subplot_titles=columns)
                    for i, col in enumerate(columns):
                        fig.add_trace(go.Box(y=self.df[col], name=col), row=1, col=i+1)
                    fig.update_layout(title_text="Boxplots")
            fig.show()
        else:
            if by_category and by_category in self.df.columns:
                # Grouped boxplots
                n_cols = min(3, len(columns))
                n_rows = (len(columns) + n_cols - 1) // n_cols

                fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

                for i, col in enumerate(columns):
                    if col not in self.df.columns:
                        continue

                    row = i // n_cols
                    col_pos = i % n_cols

                    if n_rows == 1 and n_cols == 1:
                        ax = axes
                    elif n_rows == 1:
                        ax = axes[col_pos]
                    else:
                        ax = axes[row][col_pos]

                    sns.boxplot(data=self.df, x=by_category, y=col, ax=ax)
                    ax.set_title(f'{col} by {by_category}')
                    ax.tick_params(axis='x', rotation=45)
            else:
                # Single boxplots
                n_cols = min(4, len(columns))
                n_rows = (len(columns) + n_cols - 1) // n_cols

                fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

                for i, col in enumerate(columns):
                    if col not in self.df.columns:
                        continue

                    row = i // n_cols
                    col_pos = i % n_cols

                    if n_rows == 1 and n_cols == 1:
                        ax = axes
                    elif n_rows == 1:
                        ax = axes[col_pos]
                    else:
                        ax = axes[row][col_pos]

                    sns.boxplot(data=self.df, y=col, ax=ax)
                    ax.set_title(f'Boxplot of {col}')

            plt.tight_layout()
            plt.show()

    def create_correlation_heatmap(self, method: str = 'pearson', figsize: Tuple[int, int] = (12, 10),
                                  annot: bool = True) -> None:
        """
        Create correlation heatmap.

        Args:
            method: Correlation method ('pearson', 'spearman', 'kendall')
            figsize: Figure size for matplotlib plots
            annot: Whether to annotate correlation values
        """
        if len(self.numerical_cols) < 2:
            print("Need at least 2 numerical columns for correlation heatmap")
            return

        corr_matrix = self.df[self.numerical_cols].corr(method=method)

        if self.use_plotly:
            # Plotly heatmap
            fig = go.Figure(data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale='RdBu',
                zmid=0,
                text=np.round(corr_matrix.values, 2) if annot else None,
                texttemplate='%{text}' if annot else None,
                textfont={"size": 10},
                hoverongaps=False
            ))

            fig.update_layout(
                title=f"Correlation Heatmap ({method})",
                xaxis_title="Variables",
                yaxis_title="Variables",
                width=figsize[0]*80,
                height=figsize[1]*80
            )
            fig.show()
        else:
            # Matplotlib heatmap
            plt.figure(figsize=figsize)
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
            sns.heatmap(corr_matrix, mask=mask, annot=annot, cmap='coolwarm',
                       center=0, square=True, linewidths=0.5,
                       cbar_kws={"shrink": 0.8})
            plt.title(f'Correlation Heatmap ({method})', fontsize=16, pad=20)
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.show()

    def create_scatter_plots(self, x_vars: List[str], y_vars: List[str],
                           hue: Optional[str] = None, figsize: Tuple[int, int] = (15, 10)) -> None:
        """
        Create scatter plots for variable pairs.

        Args:
            x_vars: X-axis variables
            y_vars: Y-axis variables
            hue: Variable for color coding
            figsize: Figure size for matplotlib plots
        """
        plot_pairs = [(x, y) for x in x_vars for y in y_vars if x != y]

        if self.use_plotly:
            # Plotly scatter plots
            n_cols = min(3, len(plot_pairs))
            n_rows = (len(plot_pairs) + n_cols - 1) // n_cols

            fig = make_subplots(rows=n_rows, cols=n_cols,
                              subplot_titles=[f"{x} vs {y}" for x, y in plot_pairs[:n_rows*n_cols]])

            for i, (x, y) in enumerate(plot_pairs):
                if i >= n_rows * n_cols:
                    break

                row = i // n_cols + 1
                col_pos = i % n_cols + 1

                if hue and hue in self.df.columns:
                    for hue_val in self.df[hue].unique():
                        mask = self.df[hue] == hue_val
                        fig.add_trace(
                            go.Scatter(x=self.df[mask][x], y=self.df[mask][y],
                                     mode='markers', name=f"{hue_val}",
                                     text=self.df[mask][hue]),
                            row=row, col=col_pos
                        )
                else:
                    fig.add_trace(
                        go.Scatter(x=self.df[x], y=self.df[y], mode='markers'),
                        row=row, col=col_pos
                    )

            fig.update_layout(height=400*n_rows, title_text="Scatter Plots")
            fig.show()
        else:
            # Matplotlib scatter plots
            n_cols = min(3, len(plot_pairs))
            n_rows = (len(plot_pairs) + n_cols - 1) // n_cols

            fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)

            for i, (x, y) in enumerate(plot_pairs):
                if i >= n_rows * n_cols:
                    break

                row = i // n_cols
                col_pos = i % n_cols

                if n_rows == 1 and n_cols == 1:
                    ax = axes
                elif n_rows == 1:
                    ax = axes[col_pos]
                else:
                    ax = axes[row][col_pos]

                if hue and hue in self.df.columns:
                    sns.scatterplot(data=self.df, x=x, y=y, hue=hue, ax=ax, alpha=0.6)
                else:
                    sns.scatterplot(data=self.df, x=x, y=y, ax=ax, alpha=0.6)

                ax.set_title(f'{x} vs {y}')

            plt.tight_layout()
            plt.show()

    def create_time_series_plot(self, time_col: str, value_cols: List[str],
                              figsize: Tuple[int, int] = (15, 8)) -> None:
        """
        Create time series plots.

        Args:
            time_col: Time column for x-axis
            value_cols: Value columns to plot
            figsize: Figure size for matplotlib plots
        """
        if time_col not in self.df.columns:
            print(f"Time column '{time_col}' not found in dataframe")
            return

        # Convert time column to datetime if not already
        if not pd.api.types.is_datetime64_any_dtype(self.df[time_col]):
            try:
                self.df[time_col] = pd.to_datetime(self.df[time_col])
            except:
                print(f"Could not convert '{time_col}' to datetime")
                return

        # Sort by time
        df_sorted = self.df.sort_values(time_col)

        if self.use_plotly:
            # Plotly time series
            fig = go.Figure()

            for col in value_cols:
                if col in df_sorted.columns:
                    fig.add_trace(go.Scatter(
                        x=df_sorted[time_col],
                        y=df_sorted[col],
                        mode='lines+markers',
                        name=col
                    ))

            fig.update_layout(
                title="Time Series Plot",
                xaxis_title=time_col,
                yaxis_title="Values",
                width=figsize[0]*80,
                height=figsize[1]*80
            )
            fig.show()
        else:
            # Matplotlib time series
            plt.figure(figsize=figsize)

            for col in value_cols:
                if col in df_sorted.columns:
                    plt.plot(df_sorted[time_col], df_sorted[col],
                           label=col, marker='o', markersize=3, linewidth=2)

            plt.title('Time Series Plot', fontsize=16)
            plt.xlabel(time_col)
            plt.ylabel('Values')
            plt.legend()
            plt.xticks(rotation=45)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()

    def create_pairplot(self, vars: List[str] = None, hue: Optional[str] = None) -> None:
        """
        Create pairplot for multiple variables.

        Args:
            vars: Variables to include in pairplot (if None, use numerical columns)
            hue: Variable for color coding
        """
        if vars is None:
            vars = self.numerical_cols[:5]  # Limit to 5 for performance

        if self.use_plotly:
            # For plotly, create scatter plot matrix
            if len(vars) > 5:
                vars = vars[:5]  # Limit for performance

            fig = px.scatter_matrix(self.df, dimensions=vars, color=hue,
                                  title="Scatter Matrix")
            fig.update_layout(width=1000, height=1000)
            fig.show()
        else:
            # Matplotlib pairplot
            sns.pairplot(self.df[vars + ([hue] if hue else [])],
                        hue=hue, diag_kind='kde', plot_kws={'alpha': 0.6})
            plt.suptitle('Pairwise Relationships', fontsize=16, y=1.02)
            plt.show()

    def create_comprehensive_eda_plots(self, save_path: Optional[str] = None) -> None:
        """
        Create comprehensive EDA plots showing distributions, correlations, and relationships.

        Args:
            save_path: Path to save plots (optional)
        """
        print("Creating comprehensive EDA visualizations...")

        # 1. Histograms
        print("1. Creating distribution histograms...")
        self.create_histograms()

        # 2. Boxplots
        print("2. Creating boxplots...")
        self.create_boxplots()

        # 3. Correlation heatmap
        print("3. Creating correlation heatmap...")
        self.create_correlation_heatmap()

        # 4. Scatter plots for key relationships
        if len(self.numerical_cols) >= 2:
            print("4. Creating scatter plots...")
            key_vars = self.numerical_cols[:4]  # First 4 numerical columns
            self.create_scatter_plots(key_vars[:2], key_vars[2:4])

        print("EDA visualization complete!")

def plot_correlation_matrix(df: pd.DataFrame, method: str = 'pearson',
                          figsize: Tuple[int, int] = (10, 8)) -> None:
    """
    Legacy function for correlation heatmap.

    Args:
        df: Input dataframe
        method: Correlation method
        figsize: Figure size
    """
    visualizer = DataVisualizer(df, use_plotly=False)
    visualizer.create_correlation_heatmap(method=method, figsize=figsize)

def plot_scatter_matrix(df: pd.DataFrame, vars: List[str] = None,
                       figsize: Tuple[int, int] = (10, 10)) -> None:
    """
    Legacy function for scatter plots.

    Args:
        df: Input dataframe
        vars: Variables to plot
        figsize: Figure size
    """
    if vars is None:
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        vars = numerical_cols[:4]

    visualizer = DataVisualizer(df, use_plotly=False)
    visualizer.create_scatter_plots(vars[:2], vars[2:], figsize=figsize)
