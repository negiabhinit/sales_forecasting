"""
Sales Forecasting Project
A comprehensive sales forecasting system using machine learning.
"""

__version__ = "1.0.0"

from .data_loader import DataLoader
from .feature_engineering import FeatureEngineer
from .evaluation import ModelEvaluator

# Import models with optional Prophet support
from .models import SalesForecaster, ModelEnsemble, PROPHET_AVAILABLE

__all__ = [
    'DataLoader',
    'FeatureEngineer',
    'SalesForecaster',
    'ModelEnsemble',
    'ModelEvaluator',
    'PROPHET_AVAILABLE',
]
