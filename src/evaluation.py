"""
Evaluation Module
Handles model evaluation and performance metrics
"""

import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_absolute_error, 
    mean_squared_error, 
    r2_score,
    mean_absolute_percentage_error
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Class for evaluating forecasting models"""
    
    def __init__(self, output_dir=None):
        self.output_dir = output_dir or Path(__file__).parent.parent / 'reports'
        self.output_dir.mkdir(exist_ok=True)
        self.results = {}
    
    def calculate_mae(self, y_true, y_pred):
        """Calculate Mean Absolute Error"""
        return mean_absolute_error(y_true, y_pred)
    
    def calculate_rmse(self, y_true, y_pred):
        """Calculate Root Mean Squared Error"""
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    def calculate_mape(self, y_true, y_pred):
        """Calculate Mean Absolute Percentage Error"""
        # Handle division by zero
        mask = y_true != 0
        if mask.sum() > 0:
            return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            return np.nan
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate comprehensive evaluation metrics"""
        metrics = {}
        
        # Mean Absolute Error
        metrics['MAE'] = mean_absolute_error(y_true, y_pred)
        
        # Mean Squared Error
        metrics['MSE'] = mean_squared_error(y_true, y_pred)
        
        # Root Mean Squared Error
        metrics['RMSE'] = np.sqrt(metrics['MSE'])
        
        # R-squared Score
        metrics['R2'] = r2_score(y_true, y_pred)
        
        # Mean Absolute Percentage Error
        # Handle division by zero
        mask = y_true != 0
        if mask.sum() > 0:
            metrics['MAPE'] = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        else:
            metrics['MAPE'] = np.nan
        
        # Mean Absolute Scaled Error (MASE)
        n = len(y_true)
        naive_error = np.mean(np.abs(y_true[1:] - y_true[:-1]))
        if naive_error > 0:
            metrics['MASE'] = metrics['MAE'] / naive_error
        else:
            metrics['MASE'] = np.nan
        
        return metrics
    
    def evaluate_model(self, model_name, y_true, y_pred):
        """Evaluate a single model and store results"""
        logger.info(f"Evaluating {model_name}...")
        
        metrics = self.calculate_metrics(y_true, y_pred)
        metrics['model'] = model_name
        
        self.results[model_name] = metrics
        
        return metrics
    
    def compare_models(self, results_dict=None):
        """Compare multiple models"""
        if results_dict is None:
            results_dict = self.results
        
        comparison_df = pd.DataFrame(results_dict).T
        comparison_df = comparison_df.sort_values('RMSE')
        
        logger.info("\n" + "="*80)
        logger.info("MODEL COMPARISON RESULTS")
        logger.info("="*80)
        print(comparison_df.to_string())
        logger.info("="*80)
        
        return comparison_df
    
    def plot_predictions(self, y_true, y_pred, model_name, dates=None, save=True):
        """Plot actual vs predicted values"""
        plt.figure(figsize=(14, 6))
        
        if dates is None:
            dates = range(len(y_true))
        
        plt.subplot(1, 2, 1)
        plt.plot(dates, y_true, label='Actual', alpha=0.7, linewidth=2)
        plt.plot(dates, y_pred, label='Predicted', alpha=0.7, linewidth=2)
        plt.xlabel('Time')
        plt.ylabel('Sales')
        plt.title(f'{model_name} - Actual vs Predicted')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Scatter plot
        plt.subplot(1, 2, 2)
        plt.scatter(y_true, y_pred, alpha=0.5)
        max_val = max(y_true.max(), y_pred.max())
        plt.plot([0, max_val], [0, max_val], 'r--', linewidth=2)
        plt.xlabel('Actual Sales')
        plt.ylabel('Predicted Sales')
        plt.title(f'{model_name} - Prediction Scatter')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / f'{model_name}_predictions.png'
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"Saved plot to {filepath}")
        
        return plt.gcf()
    
    def plot_residuals(self, y_true, y_pred, model_name, dates=None, save=True):
        """Plot residual analysis"""
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Residual over time
        if dates is None:
            dates = range(len(residuals))
        
        axes[0, 0].plot(dates, residuals, alpha=0.7)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Residual')
        axes[0, 0].set_title(f'{model_name} - Residuals Over Time')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residual histogram
        axes[0, 1].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
        axes[0, 1].set_xlabel('Residual')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title(f'{model_name} - Residual Distribution')
        axes[0, 1].axvline(x=0, color='r', linestyle='--')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1, 0])
        axes[1, 0].set_title(f'{model_name} - Q-Q Plot')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Actual vs Predicted
        axes[1, 1].scatter(y_pred, residuals, alpha=0.5)
        axes[1, 1].axhline(y=0, color='r', linestyle='--')
        axes[1, 1].set_xlabel('Predicted Values')
        axes[1, 1].set_ylabel('Residuals')
        axes[1, 1].set_title(f'{model_name} - Residuals vs Predicted')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / f'{model_name}_residuals.png'
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"Saved residual plot to {filepath}")
        
        return fig
    
    def plot_model_comparison(self, comparison_df, save=True):
        """Plot comparison of multiple models"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        metrics_to_plot = ['MAE', 'RMSE', 'MAPE', 'R2']
        titles = ['Mean Absolute Error', 'Root Mean Squared Error', 
                  'MAPE (%)', 'R² Score']
        
        for idx, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
            ax = axes[idx // 2, idx % 2]
            
            if metric == 'R2':
                # Higher is better for R2
                colors = ['green' if x == comparison_df[metric].max() else 'steelblue' 
                         for x in comparison_df[metric]]
                ax.barh(comparison_df.index, comparison_df[metric], color=colors)
            else:
                # Lower is better for others
                colors = ['green' if x == comparison_df[metric].min() else 'steelblue' 
                         for x in comparison_df[metric]]
                ax.barh(comparison_df.index, comparison_df[metric], color=colors)
            
            ax.set_xlabel(metric)
            ax.set_title(title)
            ax.grid(True, alpha=0.3, axis='x')
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / 'model_comparison.png'
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"Saved comparison plot to {filepath}")
        
        return fig
    
    def plot_time_series_decomposition(self, series, model_name, save=True):
        """Plot time series decomposition"""
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        plt.figure(figsize=(14, 10))
        
        decomposition = seasonal_decompose(series, model='additive', period=30)
        
        plt.subplot(4, 1, 1)
        plt.plot(series)
        plt.title(f'{model_name} - Original Time Series')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(4, 1, 2)
        plt.plot(decomposition.trend)
        plt.title('Trend')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(4, 1, 3)
        plt.plot(decomposition.seasonal)
        plt.title('Seasonality')
        plt.grid(True, alpha=0.3)
        
        plt.subplot(4, 1, 4)
        plt.plot(decomposition.resid)
        plt.title('Residuals')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / f'{model_name}_decomposition.png'
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            logger.info(f"Saved decomposition plot to {filepath}")
        
        return plt.gcf()
    
    def generate_report(self, comparison_df, save=True):
        """Generate comprehensive evaluation report"""
        report = []
        
        report.append("="*80)
        report.append("SALES FORECASTING - MODEL EVALUATION REPORT")
        report.append("="*80)
        report.append("")
        
        # Best model summary
        best_rmse_model = comparison_df['RMSE'].idxmin()
        best_mae_model = comparison_df['MAE'].idxmin()
        best_r2_model = comparison_df['R2'].idxmax()
        
        report.append("SUMMARY")
        report.append("-"*40)
        report.append(f"Best Model (RMSE): {best_rmse_model}")
        report.append(f"Best Model (MAE): {best_mae_model}")
        report.append(f"Best Model (R²): {best_r2_model}")
        report.append("")
        
        # Detailed metrics
        report.append("DETAILED METRICS")
        report.append("-"*40)
        report.append(comparison_df.to_string())
        report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-"*40)
        
        if best_rmse_model == best_mae_model:
            report.append(f"✓ {best_rmse_model} is recommended for production use.")
            report.append(f"  It performs best on both MAE and RMSE metrics.")
        else:
            report.append(f"• For minimizing large errors: Use {best_rmse_model} (best RMSE)")
            report.append(f"• For consistent predictions: Use {best_mae_model} (best MAE)")
        
        if comparison_df.loc[best_r2_model, 'R2'] > 0.8:
            report.append(f"• {best_r2_model} explains {comparison_df.loc[best_r2_model, 'R2']*100:.1f}% of variance")
        else:
            report.append("• Consider feature engineering or additional data sources")
        
        report.append("")
        report.append("="*80)
        
        report_text = "\n".join(report)
        print(report_text)
        
        if save:
            filepath = self.output_dir / 'evaluation_report.txt'
            with open(filepath, 'w') as f:
                f.write(report_text)
            logger.info(f"Saved report to {filepath}")
        
        return report_text
    
    def save_results(self, filename='evaluation_results.csv'):
        """Save evaluation results to CSV"""
        if not self.results:
            logger.warning("No results to save")
            return None
        
        results_df = pd.DataFrame(self.results).T
        results_df = results_df.reset_index().rename(columns={'index': 'model'})
        
        filepath = self.output_dir / filename
        results_df.to_csv(filepath, index=False)
        logger.info(f"Saved results to {filepath}")
        
        return results_df
    
    def cross_validate(self, X, y, model, n_splits=5):
        """Perform time series cross-validation"""
        from sklearn.model_selection import TimeSeriesSplit
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        
        cv_results = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            
            metrics = self.calculate_metrics(y_val, y_pred)
            metrics['fold'] = fold + 1
            cv_results.append(metrics)
            
            logger.info(f"Fold {fold + 1}: RMSE = {metrics['RMSE']:.2f}, MAE = {metrics['MAE']:.2f}")
        
        cv_df = pd.DataFrame(cv_results)
        logger.info(f"\nCross-validation complete. Mean RMSE: {cv_df['RMSE'].mean():.2f}")
        
        return cv_df


def main():
    """Example usage"""
    from src.models import SalesForecaster
    from src.data_loader import DataLoader
    from src.feature_engineering import FeatureEngineer
    
    # Load data
    loader = DataLoader()
    loader.load_train_data()
    
    df = loader.train_df.copy()
    
    # Feature engineering
    engineer = FeatureEngineer()
    df_features = engineer.create_all_features(df)
    
    # Get features
    feature_cols = engineer.get_feature_columns(df_features)
    
    # Prepare data
    X, y = engineer.prepare_data_for_ml(df_features, feature_cols)
    
    # Split data
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Train models
    forecaster = SalesForecaster()
    forecaster.train_xgboost(X_train, y_train)
    forecaster.train_random_forest(X_train, y_train)
    
    # Evaluate
    evaluator = ModelEvaluator()
    
    models = ['xgb', 'rf']
    for model_name in models:
        y_pred = forecaster.predict_ml_model(model_name, X_test)
        evaluator.evaluate_model(model_name, y_test, y_pred)
        evaluator.plot_predictions(y_test, y_pred, model_name)
        evaluator.plot_residuals(y_test, y_pred, model_name)
    
    # Compare
    comparison = evaluator.compare_models()
    evaluator.plot_model_comparison(comparison)
    evaluator.generate_report(comparison)
    
    return evaluator


if __name__ == "__main__":
    evaluator = main()
