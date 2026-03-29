#!/usr/bin/env python3
"""
Sales Forecasting Pipeline
Run the complete ML pipeline from data loading to predictions
"""

import sys
import argparse
from pathlib import Path
import logging
import json
from datetime import datetime

import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import project modules
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.models import SalesForecaster
from src.evaluation import ModelEvaluator


def run_pipeline(
    steps=None,
    test_size=0.2,
    n_estimators=100,
    save_results=True,
    output_dir='reports'
):
    """
    Run the complete sales forecasting pipeline
    
    Args:
        steps: List of steps to run ['load', 'features', 'train', 'evaluate', 'predict']
               If None, runs all steps
        test_size: Proportion of data for testing
        n_estimators: Number of trees for tree-based models
        save_results: Whether to save results to files
        output_dir: Directory to save results
    """
    
    if steps is None:
        steps = ['load', 'features', 'train', 'evaluate', 'predict']
    
    logger.info("=" * 60)
    logger.info("SALES FORECASTING PIPELINE")
    logger.info("=" * 60)
    logger.info(f"Steps to run: {', '.join(steps)}")
    logger.info(f"Test size: {test_size}")
    logger.info("")
    
    results_summary = {
        'timestamp': datetime.now().isoformat(),
        'steps_completed': [],
        'models_trained': [],
        'metrics': {}
    }
    
    # ========================================
    # STEP 1: Load Data
    # ========================================
    if 'load' in steps:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 1: Loading Data")
        logger.info("=" * 60)
        
        loader = DataLoader()
        
        logger.info("Loading train data...")
        train_df = loader.load_train_data()
        
        logger.info("Loading store information...")
        stores_df = loader.load_stores()
        
        logger.info("Loading oil prices...")
        oil_df = loader.load_oil_prices()
        
        logger.info("Loading holidays...")
        holidays_df = loader.load_holidays()
        
        logger.info(f"\nData loaded successfully!")
        logger.info(f"  Train data: {train_df.shape}")
        logger.info(f"  Stores: {stores_df.shape}")
        logger.info(f"  Oil prices: {oil_df.shape}")
        logger.info(f"  Holidays: {holidays_df.shape}")
        
        results_summary['data_info'] = {
            'train_rows': int(train_df.shape[0]),
            'train_cols': int(train_df.shape[1]),
            'date_range': f"{train_df['date'].min()} to {train_df['date'].max()}"
        }
        
        # Merge data
        df = train_df.merge(stores_df, on='store_nbr', how='left')
        logger.info(f"Merged data shape: {df.shape}")
        
        results_summary['steps_completed'].append('load')
    
    # ========================================
    # STEP 2: Feature Engineering
    # ========================================
    if 'features' in steps:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 2: Feature Engineering")
        logger.info("=" * 60)
        
        # Initialize feature engineer
        engineer = FeatureEngineer()
        
        # Create time features
        logger.info("Creating time features...")
        df = engineer.create_time_features(df)
        
        # Aggregate to daily level for modeling
        logger.info("Aggregating to daily level...")
        daily_df = df.groupby('date').agg({
            'sales': 'sum',
            'store_nbr': 'nunique'
        }).reset_index()
        
        # Create lag features
        logger.info("Creating lag features...")
        daily_df = engineer.create_lag_features(daily_df, lags=[1, 7, 14, 30])
        
        # Create rolling features
        logger.info("Creating rolling features...")
        daily_df = engineer.create_rolling_features(
            daily_df, 
            windows=[7, 14, 30],
            stats=['mean', 'std', 'min', 'max']
        )
        
        # Create EWM features
        logger.info("Creating exponential weighted features...")
        daily_df = engineer.create_exponential_weighted_features(daily_df, spans=[7, 14, 30])
        
        # Create difference features
        logger.info("Creating difference features...")
        daily_df = engineer.create_difference_features(daily_df, periods=[1, 7])
        
        # Add holiday features
        logger.info("Adding holiday features...")
        daily_df = engineer.add_holiday_features(daily_df, holidays_df)
        
        # Add oil price features
        logger.info("Adding oil price features...")
        daily_df = engineer.add_oil_price_features(daily_df, oil_df)
        
        # Drop rows with NaN
        logger.info("Cleaning data...")
        daily_df_clean = daily_df.dropna()
        
        # Get feature columns
        feature_cols = engineer.get_feature_columns(
            daily_df_clean,
            exclude_cols=['date', 'sales', 'store_nbr']
        )
        
        logger.info(f"\nFeature engineering complete!")
        logger.info(f"  Total features: {len(feature_cols)}")
        logger.info(f"  Final dataset shape: {daily_df_clean.shape}")
        
        results_summary['features_info'] = {
            'num_features': len(feature_cols),
            'feature_list': feature_cols
        }
        results_summary['steps_completed'].append('features')
    
    # ========================================
    # STEP 3: Train Models
    # ========================================
    if 'train' in steps:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 3: Training Models")
        logger.info("=" * 60)
        
        # Prepare data
        X = daily_df_clean[feature_cols].values
        y = daily_df_clean['sales'].values
        
        # Split data
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        logger.info(f"Training set: {X_train.shape}")
        logger.info(f"Test set: {X_test.shape}")
        
        # Initialize forecaster
        forecaster = SalesForecaster()
        
        # Train models
        logger.info("\nTraining Linear Regression...")
        forecaster.train_linear_model(X_train, y_train)
        results_summary['models_trained'].append('linear')
        
        logger.info("\nTraining Random Forest...")
        forecaster.train_random_forest(X_train, y_train, n_estimators=n_estimators)
        results_summary['models_trained'].append('rf')
        
        logger.info("\nTraining XGBoost...")
        try:
            forecaster.train_xgboost(X_train, y_train)
            results_summary['models_trained'].append('xgb')
        except Exception as e:
            logger.warning(f"XGBoost training failed: {e}")
        
        logger.info("\nTraining Gradient Boosting...")
        forecaster.train_gradient_boosting(X_train, y_train)
        results_summary['models_trained'].append('gb')
        
        # Train ARIMA on time series
        logger.info("\nTraining ARIMA on daily sales...")
        try:
            # Prepare time series data
            train_series = daily_df_clean['sales'].iloc[:split_idx]
            forecaster.train_arima(train_series, order=(5, 1, 0))
            results_summary['models_trained'].append('arima')
            logger.info("ARIMA trained successfully!")
        except Exception as e:
            logger.warning(f"ARIMA training failed: {e}")
        
        # Save models
        logger.info("\nSaving models...")
        for model_name in forecaster.models.keys():
            forecaster.save_model(model_name)
        
        logger.info(f"\nModels trained successfully!")
        logger.info(f"  Models: {', '.join(results_summary['models_trained'])}")
        
        results_summary['steps_completed'].append('train')
        results_summary['data_split'] = {
            'train_size': int(X_train.shape[0]),
            'test_size': int(X_test.shape[0]),
            'test_size_ratio': test_size
        }
    
    # ========================================
    # STEP 4: Evaluate Models
    # ========================================
    if 'evaluate' in steps:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 4: Evaluating Models")
        logger.info("=" * 60)
        
        # Initialize evaluator
        evaluator = ModelEvaluator()
        
        # Evaluate each model
        model_metrics = {}
        
        for model_name in ['linear', 'rf', 'gb']:
            if model_name in forecaster.models:
                logger.info(f"\nEvaluating {model_name}...")
                
                # Make predictions
                predictions = forecaster.predict_ml_model(model_name, X_test)
                
                # Calculate metrics
                mae = evaluator.calculate_mae(y_test, predictions)
                rmse = evaluator.calculate_rmse(y_test, predictions)
                mape = evaluator.calculate_mape(y_test, predictions)
                
                metrics = {
                    'MAE': float(mae),
                    'RMSE': float(rmse),
                    'MAPE': float(mape)
                }
                
                model_metrics[model_name] = metrics
                
                logger.info(f"  MAE:  {mae:.4f}")
                logger.info(f"  RMSE: {rmse:.4f}")
                logger.info(f"  MAPE: {mape:.4f}%")
        
        # Evaluate ARIMA
        if 'arima' in forecaster.models:
            logger.info(f"\nEvaluating ARIMA...")
            try:
                arima_predictions = forecaster.predict_arima(steps=len(y_test))
                # Align lengths
                min_len = min(len(y_test), len(arima_predictions))
                arima_mae = evaluator.calculate_mae(y_test[:min_len], arima_predictions[:min_len])
                arima_rmse = evaluator.calculate_rmse(y_test[:min_len], arima_predictions[:min_len])
                arima_mape = evaluator.calculate_mape(y_test[:min_len], arima_predictions[:min_len])
                
                arima_metrics = {
                    'MAE': float(arima_mae),
                    'RMSE': float(arima_rmse),
                    'MAPE': float(arima_mape)
                }
                
                model_metrics['arima'] = arima_metrics
                
                logger.info(f"  MAE:  {arima_mae:.4f}")
                logger.info(f"  RMSE: {arima_rmse:.4f}")
                logger.info(f"  MAPE: {arima_mape:.4f}%")
            except Exception as e:
                logger.warning(f"ARIMA evaluation failed: {e}")
        
        results_summary['metrics'] = model_metrics
        
        # Find best model
        if model_metrics:
            best_model = min(model_metrics.keys(), 
                           key=lambda x: model_metrics[x]['MAE'])
            results_summary['best_model'] = {
                'name': best_model,
                'MAE': model_metrics[best_model]['MAE']
            }
            logger.info(f"\n🏆 Best model: {best_model} (MAE: {model_metrics[best_model]['MAE']:.4f})")
        
        results_summary['steps_completed'].append('evaluate')
    
    # ========================================
    # STEP 5: Generate Predictions
    # ========================================
    if 'predict' in steps:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 5: Generating Predictions")
        logger.info("=" * 60)
        
        # Load test data
        logger.info("Loading test data...")
        test_df = loader.load_test_data()
        logger.info(f"Test data shape: {test_df.shape}")
        
        # For demonstration, use recent data patterns
        # In production, you would generate actual future predictions
        logger.info("\nGenerating predictions for test period...")
        
        # Create predictions dataframe
        predictions_df = pd.DataFrame({
            'date': daily_df_clean['date'].iloc[-len(X_test):].values,
            'actual': y_test
        })
        
        # Add predictions from best model
        if 'best_model' in results_summary:
            best_model_name = results_summary['best_model']['name']
            best_predictions = forecaster.predict_ml_model(best_model_name, X_test)
            predictions_df['predicted'] = best_predictions
            
            # Calculate residual
            predictions_df['residual'] = predictions_df['actual'] - predictions_df['predicted']
        
        logger.info(f"\nPredictions generated!")
        logger.info(f"  Shape: {predictions_df.shape}")
        logger.info(f"\nSample predictions:")
        print(predictions_df.head(10).to_string(index=False))
        
        results_summary['steps_completed'].append('predict')
        results_summary['predictions_info'] = {
            'num_predictions': int(len(predictions_df)),
            'columns': list(predictions_df.columns)
        }
    
    # ========================================
    # Save Results Summary
    # ========================================
    if save_results:
        logger.info("\n" + "=" * 60)
        logger.info("Saving Results")
        logger.info("=" * 60)
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save JSON summary
        summary_path = output_path / 'pipeline_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        logger.info(f"Summary saved to: {summary_path}")
        
        # Save predictions if available
        if 'predict' in steps:
            predictions_path = output_path / 'predictions.csv'
            predictions_df.to_csv(predictions_path, index=False)
            logger.info(f"Predictions saved to: {predictions_path}")
    
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE!")
    logger.info("=" * 60)
    
    return results_summary


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Sales Forecasting Pipeline'
    )
    
    parser.add_argument(
        '--steps',
        nargs='+',
        choices=['load', 'features', 'train', 'evaluate', 'predict'],
        help='Steps to run (default: all)'
    )
    
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Test set proportion (default: 0.2)'
    )
    
    parser.add_argument(
        '--n-estimators',
        type=int,
        default=100,
        help='Number of trees for ensemble models (default: 100)'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save results'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='reports',
        help='Output directory for results (default: reports)'
    )
    
    args = parser.parse_args()
    
    # Run pipeline
    results = run_pipeline(
        steps=args.steps,
        test_size=args.test_size,
        n_estimators=args.n_estimators,
        save_results=not args.no_save,
        output_dir=args.output_dir
    )
    
    return results


if __name__ == "__main__":
    results = main()
