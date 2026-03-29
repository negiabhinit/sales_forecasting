"""
Models Module
Contains multiple forecasting models for sales prediction
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
import importlib

# Check optional dependencies
PROPHET_AVAILABLE = importlib.util.find_spec("prophet") is not None
XGBOOST_AVAILABLE = importlib.util.find_spec("xgboost") is not None

# Set to None initially - will be imported lazily when needed
xgb = None
Prophet = None

if not PROPHET_AVAILABLE:
    print("Warning: Prophet not installed. Run 'pip install prophet' for Prophet support.")
if not XGBOOST_AVAILABLE:
    print("Warning: XGBoost not installed. Run 'pip install xgboost' for XGBoost support.")

import joblib
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SalesForecaster:
    """Main class for sales forecasting with multiple models"""
    
    def __init__(self, model_dir=None):
        self.model_dir = model_dir or Path(__file__).parent.parent / 'models'
        self.model_dir.mkdir(exist_ok=True)
        self.models = {}
        self.scalers = {}
    
    def prepare_data_for_ml(self, df, feature_cols, target_col='sales'):
        """Prepare data for machine learning models"""
        logger.info("Preparing data for ML models...")
        
        X = df[feature_cols].values
        y = df[target_col].values
        
        return X, y
    
    def train_linear_model(self, X_train, y_train, model_type='linear'):
        """Train linear regression model"""
        logger.info(f"Training {model_type} model...")
        
        if model_type == 'ridge':
            model = Ridge(alpha=1.0)
        else:
            model = LinearRegression()
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        model.fit(X_train_scaled, y_train)
        
        self.models['linear'] = model
        self.scalers['linear'] = scaler
        
        return model
    
    def train_random_forest(self, X_train, y_train, n_estimators=100, max_depth=15):
        """Train Random Forest model"""
        logger.info("Training Random Forest model...")
        
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        self.models['rf'] = model
        
        return model
    
    def train_xgboost(self, X_train, y_train, params=None):
        """Train XGBoost model"""
        logger.info("Training XGBoost model...")
        
        default_params = {
            'objective': 'reg:squarederror',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        }
        
        if params:
            default_params.update(params)
        
        model = xgb.XGBRegressor(**default_params)
        model.fit(X_train, y_train)
        
        self.models['xgb'] = model
        
        return model
    
    def train_gradient_boosting(self, X_train, y_train):
        """Train Gradient Boosting model"""
        logger.info("Training Gradient Boosting model...")
        
        model = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        self.models['gb'] = model
        
        return model
    
    def train_arima(self, train_series, order=(5, 1, 0)):
        """Train ARIMA model"""
        logger.info(f"Training ARIMA model with order={order}...")
        
        model = ARIMA(train_series, order=order)
        fitted_model = model.fit()
        
        self.models['arima'] = fitted_model
        
        return fitted_model
    
    def train_prophet(self, df, target_col='y', date_col='ds'):
        """Train Prophet model"""
        logger.info("Training Prophet model...")
        
        # Prepare data for Prophet
        prophet_df = df[[date_col, target_col]].copy()
        prophet_df.columns = ['ds', 'y']
        
        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            changepoint_prior_scale=0.05
        )
        
        model.fit(prophet_df)
        
        self.models['prophet'] = model
        
        return model
    
    def predict_ml_model(self, model_name, X):
        """Make predictions with ML model"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not trained yet")
        
        model = self.models[model_name]
        
        if model_name in self.scalers:
            X = self.scalers[model_name].transform(X)
        
        predictions = model.predict(X)
        
        return predictions
    
    def predict_arima(self, steps=30):
        """Make predictions with ARIMA model"""
        if 'arima' not in self.models:
            raise ValueError("ARIMA model not trained yet")
        
        model = self.models['arima']
        predictions = model.forecast(steps=steps)
        
        return predictions
    
    def predict_prophet(self, periods=30, freq='D'):
        """Make predictions with Prophet model"""
        if 'prophet' not in self.models:
            raise ValueError("Prophet model not trained yet")
        
        model = self.models['prophet']
        
        future = model.make_future_dataframe(periods=periods, freq=freq)
        forecast = model.predict(future)
        
        return forecast
    
    def save_model(self, model_name):
        """Save a trained model to disk"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model_path = self.model_dir / f'{model_name}_model.pkl'
        joblib.dump(self.models[model_name], model_path)
        logger.info(f"Saved {model_name} model to {model_path}")
        
        if model_name in self.scalers:
            scaler_path = self.model_dir / f'{model_name}_scaler.pkl'
            joblib.dump(self.scalers[model_name], scaler_path)
    
    def load_model(self, model_name):
        """Load a model from disk"""
        model_path = self.model_dir / f'{model_name}_model.pkl'
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file {model_path} not found")
        
        self.models[model_name] = joblib.load(model_path)
        logger.info(f"Loaded {model_name} model from {model_path}")
        
        scaler_path = self.model_dir / f'{model_name}_scaler.pkl'
        if scaler_path.exists():
            self.scalers[model_name] = joblib.load(scaler_path)
        
        return self.models[model_name]
    
    def train_all_models(self, X_train, y_train, train_series=None):
        """Train all available models"""
        logger.info("Training all models...")
        
        # ML models
        self.train_linear_model(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_xgboost(X_train, y_train)
        self.train_gradient_boosting(X_train, y_train)
        
        # Time series models
        if train_series is not None:
            self.train_arima(train_series)
            self.train_prophet(train_series.reset_index().rename(columns={'date': 'ds'}))
        
        logger.info("All models trained successfully!")
    
    def get_feature_importance(self, model_name='xgb'):
        """Get feature importance from tree-based models"""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        
        if hasattr(model, 'feature_importances_'):
            importance = model.feature_importances_
            return importance
        
        return None


class ModelEnsemble:
    """Ensemble of multiple models for better predictions"""
    
    def __init__(self, forecaster):
        self.forecaster = forecaster
        self.weights = {}
    
    def set_weights(self, weights):
        """Set weights for each model"""
        self.weights = weights
    
    def predict(self, X, models=None):
        """Make ensemble predictions"""
        if models is None:
            models = list(self.forecaster.models.keys())
        
        predictions = {}
        
        for model_name in models:
            if model_name in self.forecaster.models:
                pred = self.forecaster.predict_ml_model(model_name, X)
                predictions[model_name] = pred
        
        # Weighted average
        if self.weights:
            weights_sum = sum(self.weights.values())
            ensemble_pred = np.zeros_like(list(predictions.values())[0])
            
            for model_name, pred in predictions.items():
                weight = self.weights.get(model_name, 1.0)
                ensemble_pred += weight * pred
            
            ensemble_pred /= weights_sum
        else:
            # Simple average
            ensemble_pred = np.mean(list(predictions.values()), axis=0)
        
        return ensemble_pred


def main():
    """Example usage"""
    from src.data_loader import DataLoader
    from src.feature_engineering import FeatureEngineer
    
    # Load and prepare data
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
    
    # Train models
    forecaster = SalesForecaster()
    
    # Split data
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Train all models
    forecaster.train_all_models(X_train, y_train)
    
    # Make predictions
    for model_name in ['linear', 'rf', 'xgb']:
        pred = forecaster.predict_ml_model(model_name, X_test)
        print(f"{model_name} predictions shape: {pred.shape}")
    
    return forecaster


if __name__ == "__main__":
    forecaster = main()
