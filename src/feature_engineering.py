"""
Feature Engineering Module
Creates features for time series forecasting
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Class for creating features for sales forecasting"""
    
    def __init__(self):
        self.holidays = None
    
    def create_time_features(self, df, date_col='date'):
        """Create time-based features from date column"""
        logger.info("Creating time features...")
        
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        
        # Basic time features
        df['year'] = df[date_col].dt.year
        df['month'] = df[date_col].dt.month
        df['day'] = df[date_col].dt.day
        df['dayofweek'] = df[date_col].dt.dayofweek
        df['dayofyear'] = df[date_col].dt.dayofyear
        df['quarter'] = df[date_col].dt.quarter
        df['weekofyear'] = df[date_col].dt.isocalendar().week.astype(int)
        
        # Boolean features
        df['is_weekend'] = df['dayofweek'].isin([5, 6]).astype(int)
        df['is_month_start'] = df[date_col].dt.is_month_start.astype(int)
        df['is_month_end'] = df[date_col].dt.is_month_end.astype(int)
        df['is_quarter_start'] = df[date_col].dt.is_quarter_start.astype(int)
        df['is_quarter_end'] = df[date_col].dt.is_quarter_end.astype(int)
        
        # Cyclical encoding for month and day of week
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
        df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
        df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
        df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)
        
        logger.info(f"Created {len(df.columns)} total columns")
        return df
    
    def create_lag_features(self, df, target_col='sales', lags=[1, 7, 14, 30]):
        """Create lag features for time series"""
        logger.info(f"Creating lag features with lags: {lags}")
        
        df = df.copy()
        df = df.sort_values('date')
        
        for lag in lags:
            df[f'lag_{lag}'] = df[target_col].shift(lag)
        
        logger.info(f"Created {len(lags)} lag features")
        return df
    
    def create_rolling_features(self, df, target_col='sales', 
                                 windows=[7, 14, 30], 
                                 stats=['mean', 'std', 'min', 'max']):
        """Create rolling window features"""
        logger.info(f"Creating rolling features with windows: {windows}")
        
        df = df.copy()
        df = df.sort_values('date')
        
        for window in windows:
            # Rolling mean
            if 'mean' in stats:
                df[f'rolling_mean_{window}'] = df[target_col].shift(1).rolling(window=window).mean()
            
            # Rolling std
            if 'std' in stats:
                df[f'rolling_std_{window}'] = df[target_col].shift(1).rolling(window=window).std()
            
            # Rolling min
            if 'min' in stats:
                df[f'rolling_min_{window}'] = df[target_col].shift(1).rolling(window=window).min()
            
            # Rolling max
            if 'max' in stats:
                df[f'rolling_max_{window}'] = df[target_col].shift(1).rolling(window=window).max()
            
            # Rolling median
            if 'median' in stats:
                df[f'rolling_median_{window}'] = df[target_col].shift(1).rolling(window=window).median()
        
        logger.info(f"Created rolling features")
        return df
    
    def create_exponential_weighted_features(self, df, target_col='sales', spans=[7, 14, 30]):
        """Create exponential weighted moving average features"""
        logger.info(f"Creating EWM features with spans: {spans}")
        
        df = df.copy()
        df = df.sort_values('date')
        
        for span in spans:
            df[f'ewm_{span}'] = df[target_col].shift(1).ewm(span=span, adjust=False).mean()
        
        return df
    
    def create_difference_features(self, df, target_col='sales', periods=[1, 7]):
        """Create difference features"""
        logger.info(f"Creating difference features with periods: {periods}")
        
        df = df.copy()
        df = df.sort_values('date')
        
        for period in periods:
            df[f'diff_{period}'] = df[target_col].diff(period)
        
        return df
    
    def add_holiday_features(self, df, holidays_df, date_col='date'):
        """Add holiday-related features"""
        logger.info("Adding holiday features...")
        
        df = df.copy()
        holidays = holidays_df.copy()
        holidays['date'] = pd.to_datetime(holidays['date'])
        
        # Create a set of holiday dates
        holiday_dates = set(holidays['date'].dt.date)
        
        # Check if date is a holiday
        df['is_holiday'] = df[date_col].dt.date.isin(holiday_dates).astype(int)
        
        # Days until next holiday
        # Days since last holiday
        
        return df
    
    def add_oil_price_features(self, df, oil_df, date_col='date'):
        """Add oil price features"""
        logger.info("Adding oil price features...")
        
        df = df.copy()
        
        # Merge oil prices
        df = df.merge(oil_df, on=date_col, how='left')
        
        # Fill missing oil prices (using ffill/bfill instead of deprecated method)
        df['dcoilwtico'] = df['dcoilwtico'].ffill()
        df['dcoilwtico'] = df['dcoilwtico'].bfill()
        
        # Create oil price change
        df['oil_change'] = df['dcoilwtico'].diff()
        df['oil_pct_change'] = df['dcoilwtico'].pct_change()
        
        # Rolling oil price
        df['oil_rolling_7'] = df['dcoilwtico'].rolling(7).mean()
        
        return df
    
    def create_all_features(self, df, target_col='sales'):
        """Create all features at once"""
        logger.info("Creating all features...")
        
        # Time features
        df = self.create_time_features(df)
        
        # Lag features
        df = self.create_lag_features(df, target_col)
        
        # Rolling features
        df = self.create_rolling_features(df, target_col)
        
        # Exponential weighted features
        df = self.create_exponential_weighted_features(df, target_col)
        
        # Difference features
        df = self.create_difference_features(df, target_col)
        
        # Drop rows with NaN values from lag/rolling features
        df = df.dropna()
        
        logger.info(f"Final dataset shape: {df.shape}")
        return df
    
    def get_feature_columns(self, df, exclude_cols=['date', 'sales', 'id', 'store_nbr', 'family']):
        """Get list of feature columns"""
        features = [col for col in df.columns if col not in exclude_cols]
        return features


def main():
    """Example usage"""
    import sys
    from pathlib import Path
    
    # Add parent directory to path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    
    from src.data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    loader.load_train_data()
    
    df = loader.train_df.copy()
    
    # Create features
    engineer = FeatureEngineer()
    df_features = engineer.create_all_features(df)
    
    # Get feature columns
    features = engineer.get_feature_columns(df_features)
    print(f"Number of features: {len(features)}")
    print(f"Features: {features[:10]}...")  # Print first 10
    
    return df_features


if __name__ == "__main__":
    df = main()
