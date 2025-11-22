"""
Data Preprocessing Pipeline
Handles missing values, outliers, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class OxygenDataPreprocessor:
    """Preprocessing pipeline for oxygen sensor data"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.fitted = False
        
    def handle_missing_values(self, df: pd.DataFrame, 
                             strategy: str = 'interpolate') -> pd.DataFrame:
        """
        Handle missing values in Oxygen readings
        
        Strategies:
        - 'interpolate': Linear interpolation (good for time series)
        - 'forward_fill': Forward fill (assumes sensor maintains value)
        - 'drop': Drop missing values
        """
        df = df.copy()
        
        logger.info(f"Missing values before: {df['Oxygen[%sat]'].isna().sum()}")
        
        if strategy == 'interpolate':
            # Time-based interpolation
            df = df.sort_values('time').reset_index(drop=True)
            
            # Set time as index temporarily for time-based interpolation
            if df['Oxygen[%sat]'].isna().any():
                df_temp = df.set_index('time')
                df_temp['Oxygen[%sat]'] = df_temp['Oxygen[%sat]'].interpolate(
                    method='time', 
                    limit_direction='both'
                )
                df = df_temp.reset_index()
        elif strategy == 'forward_fill':
            df['Oxygen[%sat]'] = df['Oxygen[%sat]'].fillna(method='ffill')
            df['Oxygen[%sat]'] = df['Oxygen[%sat]'].fillna(method='bfill')
        elif strategy == 'drop':
            df = df.dropna(subset=['Oxygen[%sat]'])
        
        logger.info(f"Missing values after: {df['Oxygen[%sat]'].isna().sum()}")
        
        return df
    
    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract time-based features for modeling
        """
        df = df.copy()
        
        # Ensure time is datetime
        df['time'] = pd.to_datetime(df['time'])
        
        # Time features
        df['hour'] = df['time'].dt.hour
        df['day_of_week'] = df['time'].dt.dayofweek
        df['day_of_month'] = df['time'].dt.day
        df['month'] = df['time'].dt.month
        df['minute_of_day'] = df['time'].dt.hour * 60 + df['time'].dt.minute
        
        # Cyclical encoding for periodic features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        return df
    
    def create_lag_features(self, df: pd.DataFrame, 
                           lags: list = [1, 5, 10, 30, 60]) -> pd.DataFrame:
        """
        Create lagged features for time series prediction
        """
        df = df.copy()
        df = df.sort_values('time')
        
        for lag in lags:
            df[f'oxygen_lag_{lag}'] = df['Oxygen[%sat]'].shift(lag)
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame,
                               windows: list = [5, 15, 30, 60]) -> pd.DataFrame:
        """
        Create rolling statistics for anomaly detection
        """
        df = df.copy()
        df = df.sort_values('time')
        
        for window in windows:
            # Rolling mean
            df[f'rolling_mean_{window}'] = df['Oxygen[%sat]'].rolling(
                window=window, min_periods=1
            ).mean()
            
            # Rolling std
            df[f'rolling_std_{window}'] = df['Oxygen[%sat]'].rolling(
                window=window, min_periods=1
            ).std()
            
            # Rolling min/max
            df[f'rolling_min_{window}'] = df['Oxygen[%sat]'].rolling(
                window=window, min_periods=1
            ).min()
            df[f'rolling_max_{window}'] = df['Oxygen[%sat]'].rolling(
                window=window, min_periods=1
            ).max()
        
        return df
    
    def create_rate_of_change(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate rate of change (useful for detecting spikes)
        """
        df = df.copy()
        df = df.sort_values('time')
        
        # First derivative (rate of change)
        df['rate_of_change'] = df['Oxygen[%sat]'].diff()
        
        # Second derivative (acceleration)
        df['acceleration'] = df['rate_of_change'].diff()
        
        # Absolute rate of change
        df['abs_rate_of_change'] = df['rate_of_change'].abs()
        
        return df
    
    def detect_stuck_sensor(self, df: pd.DataFrame, 
                           threshold: int = 10) -> pd.DataFrame:
        """
        Flag periods where sensor appears stuck (repeated values)
        """
        df = df.copy()
        df = df.sort_values('time')
        
        # Count consecutive same values
        df['value_diff'] = df['Oxygen[%sat]'].diff()
        df['is_stuck'] = df['value_diff'] == 0
        
        # Count consecutive stuck readings
        df['stuck_count'] = (df['is_stuck'] != df['is_stuck'].shift()).cumsum()
        df['stuck_length'] = df.groupby('stuck_count')['is_stuck'].transform('sum')
        
        # Flag as stuck if more than threshold consecutive same values
        df['stuck_sensor_flag'] = (df['is_stuck'] & (df['stuck_length'] >= threshold)).astype(int)
        
        # Clean up temporary columns
        df = df.drop(['value_diff', 'is_stuck', 'stuck_count', 'stuck_length'], axis=1)
        
        return df
    
    def normalize_features(self, df: pd.DataFrame, 
                          features: list,
                          fit: bool = True) -> pd.DataFrame:
        """
        Normalize features using StandardScaler
        """
        df = df.copy()
        
        if fit:
            df[features] = self.scaler.fit_transform(df[features])
            self.fitted = True
        else:
            if not self.fitted:
                raise ValueError("Scaler must be fitted first")
            df[features] = self.scaler.transform(df[features])
        
        return df
    
    def preprocess_full_pipeline(self, df: pd.DataFrame,
                                for_training: bool = True) -> pd.DataFrame:
        """
        Complete preprocessing pipeline
        """
        logger.info("Starting preprocessing pipeline")
        
        # 1. Handle missing values
        df = self.handle_missing_values(df, strategy='interpolate')
        
        # 2. Sort by time
        df = df.sort_values('time').reset_index(drop=True)
        
        # 3. Create time features
        df = self.create_time_features(df)
        
        # 4. Create lag features
        df = self.create_lag_features(df)
        
        # 5. Create rolling features
        df = self.create_rolling_features(df)
        
        # 6. Create rate of change
        df = self.create_rate_of_change(df)
        
        # 7. Detect stuck sensor
        df = self.detect_stuck_sensor(df)
        
        # 8. Drop rows with NaN from feature creation
        if for_training:
            df = df.dropna()
        
        logger.info(f"Preprocessing complete. Shape: {df.shape}")
        
        return df


# Example usage
if __name__ == "__main__":
    # Load sample data
    from data_loader import OxygenDataLoader
    
    loader = OxygenDataLoader("data/raw/oxygen_data.csv")
    df = loader.load_sample(n_rows=10000)
    
    # Preprocess
    preprocessor = OxygenDataPreprocessor()
    df_processed = preprocessor.preprocess_full_pipeline(df)
    
    print(f"Processed data shape: {df_processed.shape}")
    print(f"Columns: {df_processed.columns.tolist()}")
    print(f"\nSample stats:")
    print(df_processed[['Oxygen[%sat]', 'rolling_mean_30', 'rate_of_change']].describe())