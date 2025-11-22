"""
Time Series Forecasting for Oxygen Sensor Data
1-week ahead forecasting at minute-level resolution
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
from typing import Dict, List, Tuple
warnings.filterwarnings('ignore')

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    
import logging

logger = logging.getLogger(__name__)


class OxygenForecaster:
    """
    Multi-model forecasting system for oxygen sensor data
    """
    
    def __init__(self, model_type: str = 'gradient_boosting'):
        """
        Args:
            model_type: 'gradient_boosting', 'random_forest', 'prophet', or 'ensemble'
        """
        self.model_type = model_type
        self.model = None
        self.feature_columns = []
        self.metrics = {}
        
    def prepare_features(self, df: pd.DataFrame, 
                        target_col: str = 'Oxygen[%sat]',
                        forecast_horizon: int = 1) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare features and target for forecasting
        """
        df = df.copy()
        df = df.sort_values('time')
        
        # Create target (shifted oxygen values)
        df['target'] = df[target_col].shift(-forecast_horizon)
        
        # Select features
        self.feature_columns = [
            target_col,
            'hour_sin', 'hour_cos',
            'day_sin', 'day_cos',
            'rolling_mean_30', 'rolling_std_30',
            'rate_of_change'
        ]
        
        # Add lag features if available
        lag_cols = [c for c in df.columns if 'lag_' in c]
        self.feature_columns.extend(lag_cols)
        
        # Filter only available columns
        self.feature_columns = [c for c in self.feature_columns if c in df.columns]
        
        # Remove rows with NaN
        df_clean = df.dropna(subset=self.feature_columns + ['target'])
        
        X = df_clean[self.feature_columns]
        y = df_clean['target']
        
        return X, y
    
    def train_gradient_boosting(self, X_train, y_train):
        """Train Gradient Boosting model"""
        self.model = GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            subsample=0.8
        )
        self.model.fit(X_train, y_train)
        logger.info("Gradient Boosting model trained")
        
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model"""
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        logger.info("Random Forest model trained")
    
    def train_prophet(self, df: pd.DataFrame):
        """Train Prophet model (if available)"""
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet not installed. Install with: pip install prophet")
        
        # Prepare data for Prophet
        prophet_df = df[['time', 'Oxygen[%sat]']].copy()
        prophet_df.columns = ['ds', 'y']
        prophet_df = prophet_df.dropna()
        
        self.model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=False,
            changepoint_prior_scale=0.05
        )
        self.model.fit(prophet_df)
        logger.info("Prophet model trained")
    
    def train(self, df: pd.DataFrame, test_size: float = 0.2):
        """
        Train the forecasting model
        """
        logger.info(f"Training {self.model_type} model...")
        
        if self.model_type == 'prophet':
            self.train_prophet(df)
            return
        
        # Prepare data
        X, y = self.prepare_features(df)
        
        # Split data (time-based split)
        split_idx = int(len(X) * (1 - test_size))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        logger.info(f"Training set: {len(X_train)}, Test set: {len(X_test)}")
        
        # Train model
        if self.model_type == 'gradient_boosting':
            self.train_gradient_boosting(X_train, y_train)
        elif self.model_type == 'random_forest':
            self.train_random_forest(X_train, y_train)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # Evaluate
        self.evaluate(X_test, y_test)
        
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.model.predict(X_test)
        
        self.metrics = {
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'mape': np.mean(np.abs((y_test - y_pred) / (y_test + 1e-5))) * 100
        }
        
        logger.info("Model Evaluation Metrics:")
        logger.info(f"  MAE: {self.metrics['mae']:.4f}")
        logger.info(f"  RMSE: {self.metrics['rmse']:.4f}")
        logger.info(f"  R²: {self.metrics['r2']:.4f}")
        logger.info(f"  MAPE: {self.metrics['mape']:.2f}%")
    
    def forecast_next_week(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Forecast oxygen levels for the next week (10,080 minutes)
        """
        logger.info("Forecasting next week...")
        
        if self.model_type == 'prophet':
            return self._forecast_prophet(df, periods=10080)
        
        # For ML models, use recursive forecasting
        return self._forecast_recursive(df, periods=10080)
    
    def _forecast_prophet(self, df: pd.DataFrame, periods: int) -> pd.DataFrame:
        """Forecast using Prophet"""
        future = self.model.make_future_dataframe(periods=periods, freq='T')
        forecast = self.model.predict(future)
        
        # Extract relevant columns
        forecast_df = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
        forecast_df.columns = ['time', 'forecast', 'lower_bound', 'upper_bound']
        
        return forecast_df
    
    def _forecast_recursive(self, df: pd.DataFrame, periods: int) -> pd.DataFrame:
        """
        Recursive multi-step forecasting
        """
        df = df.copy()
        df = df.sort_values('time')
        
        # Get last known values
        last_row = df.iloc[-1:].copy()
        forecasts = []
        
        # Get time step (assume 1 minute)
        time_delta = pd.Timedelta(minutes=1)
        current_time = last_row['time'].values[0]
        
        for step in range(periods):
            # Prepare features from last row
            X_forecast = last_row[self.feature_columns].copy()
            
            # Make prediction
            pred = self.model.predict(X_forecast)[0]
            
            # Update time
            current_time = pd.Timestamp(current_time) + time_delta
            
            # Store forecast
            forecasts.append({
                'time': current_time,
                'forecast': pred
            })
            
            # Update features for next prediction
            last_row['Oxygen[%sat]'] = pred
            
            # Update time-based features
            hour = pd.Timestamp(current_time).hour
            last_row['hour_sin'] = np.sin(2 * np.pi * hour / 24)
            last_row['hour_cos'] = np.cos(2 * np.pi * hour / 24)
            
            # Update rolling features (simplified)
            if 'rolling_mean_30' in last_row.columns:
                last_row['rolling_mean_30'] = pred
            if 'rate_of_change' in last_row.columns:
                last_row['rate_of_change'] = 0  # Reset
            
            # Progress update
            if (step + 1) % 1440 == 0:  # Every day
                logger.info(f"Forecasted {(step+1)/1440:.1f} days")
        
        forecast_df = pd.DataFrame(forecasts)
        return forecast_df
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance for tree-based models"""
        if self.model_type in ['gradient_boosting', 'random_forest']:
            importance = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return importance
        else:
            return pd.DataFrame()


# Example usage
if __name__ == "__main__":
    from data_loader import OxygenDataLoader
    from preprocessing import OxygenDataPreprocessor
    
    # Load data
    loader = OxygenDataLoader("data/raw/oxygen_14_11_25.csv")
    df = loader.load_by_time_window(
        start_date='2025-04-01',
        end_date='2025-04-03'
    )
    
    # Preprocess
    preprocessor = OxygenDataPreprocessor()
    df = preprocessor.preprocess_full_pipeline(df)
    
    # Train forecaster
    forecaster = OxygenForecaster(model_type='gradient_boosting')
    forecaster.train(df)
    
    # Forecast next week
    forecast_df = forecaster.forecast_next_week(df)
    print(f"Forecast shape: {forecast_df.shape}")
    print(forecast_df.head())
    
    # Save forecast
    forecast_df.to_csv('data/processed/forecast_next_week.csv', index=False)
    
    # Feature importance
    importance = forecaster.get_feature_importance()
    print("\nFeature Importance:")
    print(importance)
