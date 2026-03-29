"""
Data Loader Module
Handles loading and preprocessing of sales data
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """Class for loading and preparing sales data"""
    
    def __init__(self, data_path=None):
        self.data_path = data_path or Path(__file__).parent.parent / 'data'
        self.train_df = None
        self.test_df = None
        self.stores_df = None
        self.oil_df = None
        self.holidays_df = None
    
    def load_train_data(self, filename='train.csv'):
        """Load training data"""
        logger.info(f"Loading training data from {filename}")
        self.train_df = pd.read_csv(self.data_path / filename)
        self.train_df['date'] = pd.to_datetime(self.train_df['date'])
        logger.info(f"Training data shape: {self.train_df.shape}")
        return self.train_df
    
    def load_test_data(self, filename='test.csv'):
        """Load test data for predictions"""
        logger.info(f"Loading test data from {filename}")
        self.test_df = pd.read_csv(self.data_path / filename)
        self.test_df['date'] = pd.to_datetime(self.test_df['date'])
        logger.info(f"Test data shape: {self.test_df.shape}")
        return self.test_df
    
    def load_stores(self, filename='stores.csv'):
        """Load store metadata"""
        logger.info(f"Loading stores data from {filename}")
        self.stores_df = pd.read_csv(self.data_path / filename)
        logger.info(f"Stores data shape: {self.stores_df.shape}")
        return self.stores_df
    
    def load_oil_prices(self, filename='oil.csv'):
        """Load oil price data"""
        logger.info(f"Loading oil prices from {filename}")
        self.oil_df = pd.read_csv(self.data_path / filename)
        self.oil_df['date'] = pd.to_datetime(self.oil_df['date'])
        logger.info(f"Oil data shape: {self.oil_df.shape}")
        return self.oil_df
    
    def load_holidays(self, filename='holidays_events.csv'):
        """Load holidays data"""
        logger.info(f"Loading holidays from {filename}")
        self.holidays_df = pd.read_csv(self.data_path / filename)
        self.holidays_df['date'] = pd.to_datetime(self.holidays_df['date'])
        logger.info(f"Holidays data shape: {self.holidays_df.shape}")
        return self.holidays_df
    
    def merge_all_data(self):
        """Merge all available datasets"""
        logger.info("Merging all datasets...")
        
        # Start with train data
        df = self.train_df.copy()
        
        # Merge with stores
        if self.stores_df is not None:
            df = df.merge(self.stores_df, on='store_nbr', how='left')
        
        # Merge with oil prices
        if self.oil_df is not None:
            df = df.merge(self.oil_df, on='date', how='left')
            df['dcoilwtico'].fillna(method='ffill', inplace=True)
            df['dcoilwtico'].fillna(method='bfill', inplace=True)
        
        logger.info(f"Final merged data shape: {df.shape}")
        return df
    
    def get_family_sales(self, family):
        """Get sales time series for a specific product family"""
        family_df = self.train_df[self.train_df['family'] == family].copy()
        daily_sales = family_df.groupby('date')['sales'].sum().reset_index()
        daily_sales.columns = ['ds', 'y']
        daily_sales = daily_sales.set_index('ds')
        return daily_sales
    
    def get_store_sales(self, store_nbr):
        """Get sales time series for a specific store"""
        store_df = self.train_df[self.train_df['store_nbr'] == store_nbr].copy()
        daily_sales = store_df.groupby('date')['sales'].sum().reset_index()
        daily_sales.columns = ['ds', 'y']
        daily_sales = daily_sales.set_index('ds')
        return daily_sales
    
    def create_train_test_split(self, df, test_size=0.2):
        """Split data into training and validation sets"""
        split_idx = int(len(df) * (1 - test_size))
        train = df.iloc[:split_idx]
        test = df.iloc[split_idx:]
        logger.info(f"Train size: {len(train)}, Test size: {len(test)}")
        return train, test


def main():
    """Example usage"""
    loader = DataLoader()
    
    # Load data
    loader.load_train_data()
    loader.load_stores()
    loader.load_oil_prices()
    
    # Merge
    df = loader.merge_all_data()
    
    # Get specific product family
    sales = loader.get_family_sales('GROCERY I')
    print(sales.head())
    
    return df


if __name__ == "__main__":
    df = main()
