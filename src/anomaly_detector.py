"""
Comprehensive Anomaly Detection System
Handles multiple anomaly types: point, collective, contextual, and sensor faults
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from scipy import stats
from typing import Dict, Tuple, List
import logging

logger = logging.getLogger(__name__)


class MultiTypeAnomalyDetector:
    """
    Unified anomaly detection system for multiple anomaly types
    """
    
    def __init__(self):
        self.isolation_forest = None
        self.elliptic_envelope = None
        self.thresholds = {}
        
    def detect_point_anomalies(self, df: pd.DataFrame,
                              contamination: float = 0.01) -> pd.DataFrame:
        """
        Detect point anomalies (outliers) using multiple methods
        
        Methods:
        1. Statistical (Z-score, IQR)
        2. Isolation Forest
        3. Elliptic Envelope
        """
        df = df.copy()
        
        # Method 1: Z-score
        z_scores = np.abs(stats.zscore(df['Oxygen[%sat]'].fillna(df['Oxygen[%sat]'].mean())))
        df['point_anomaly_zscore'] = (z_scores > 3).astype(int)
        
        # Method 2: IQR
        Q1 = df['Oxygen[%sat]'].quantile(0.25)
        Q3 = df['Oxygen[%sat]'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df['point_anomaly_iqr'] = (
            (df['Oxygen[%sat]'] < lower_bound) | 
            (df['Oxygen[%sat]'] > upper_bound)
        ).astype(int)
        
        # Method 3: Isolation Forest
        features = ['Oxygen[%sat]', 'rolling_mean_30', 'rolling_std_30', 'rate_of_change']
        available_features = [f for f in features if f in df.columns]
        
        if len(available_features) > 0:
            self.isolation_forest = IsolationForest(
                contamination=contamination,
                random_state=42
            )
            X = df[available_features].fillna(df[available_features].mean())
            predictions = self.isolation_forest.fit_predict(X)
            df['point_anomaly_iforest'] = (predictions == -1).astype(int)
        
        # Combine methods (voting)
        anomaly_cols = [c for c in df.columns if 'point_anomaly' in c]
        df['point_anomaly_score'] = df[anomaly_cols].mean(axis=1)
        df['point_anomaly'] = (df['point_anomaly_score'] > 0.5).astype(int)
        
        return df
    
    def detect_collective_anomalies(self, df: pd.DataFrame,
                                   window_size: int = 60,
                                   threshold: float = 2.0) -> pd.DataFrame:
        """
        Detect collective anomalies (unusual patterns/sequences)
        Using discord discovery and sliding window statistics
        """
        df = df.copy()
        df = df.sort_values('time')
        
        # Calculate rolling statistics
        df['rolling_mean_local'] = df['Oxygen[%sat]'].rolling(
            window=window_size, center=True
        ).mean()
        df['rolling_std_local'] = df['Oxygen[%sat]'].rolling(
            window=window_size, center=True
        ).std()
        
        # Deviation from local pattern
        df['pattern_deviation'] = np.abs(
            df['Oxygen[%sat]'] - df['rolling_mean_local']
        ) / (df['rolling_std_local'] + 1e-5)
        
        # Flag collective anomalies
        df['collective_anomaly'] = (df['pattern_deviation'] > threshold).astype(int)
        
        # Count consecutive anomalies (true collective)
        df['collective_group'] = (
            df['collective_anomaly'] != df['collective_anomaly'].shift()
        ).cumsum()
        df['collective_length'] = df.groupby('collective_group')[
            'collective_anomaly'
        ].transform('sum')
        
        # Only flag if collective (3+ consecutive points)
        df['collective_anomaly_final'] = (
            (df['collective_anomaly'] == 1) & (df['collective_length'] >= 3)
        ).astype(int)
        
        df['collective_anomaly_score'] = df['pattern_deviation'] / df['pattern_deviation'].max()
        
        # Clean up
        df = df.drop(['rolling_mean_local', 'rolling_std_local', 
                     'pattern_deviation', 'collective_group', 'collective_length',
                     'collective_anomaly'], axis=1)
        
        return df
    
    def detect_contextual_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect contextual anomalies (conditional outliers)
        Values that are anomalous given the context (time of day, day of week)
        """
        df = df.copy()
        
        # Group by context (hour of day)
        if 'hour' in df.columns:
            # Calculate statistics per hour
            hourly_stats = df.groupby('hour')['Oxygen[%sat]'].agg(['mean', 'std'])
            
            # Merge back
            df = df.merge(
                hourly_stats, 
                left_on='hour', 
                right_index=True, 
                suffixes=('', '_hourly')
            )
            
            # Calculate contextual z-score
            df['contextual_zscore'] = np.abs(
                (df['Oxygen[%sat]'] - df['mean']) / (df['std'] + 1e-5)
            )
            
            df['contextual_anomaly'] = (df['contextual_zscore'] > 3).astype(int)
            df['contextual_anomaly_score'] = df['contextual_zscore'] / 10  # Normalize
            
            # Clean up
            df = df.drop(['mean', 'std', 'contextual_zscore'], axis=1)
        else:
            df['contextual_anomaly'] = 0
            df['contextual_anomaly_score'] = 0.0
        
        return df
    
    def detect_sensor_faults(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect sensor faults:
        1. Stuck sensor (repeated values)
        2. Spikes/glitches (sudden jumps)
        3. High noise (high variance)
        """
        df = df.copy()
        df = df.sort_values('time')
        
        # 1. Stuck sensor (already detected in preprocessing)
        if 'stuck_sensor_flag' not in df.columns:
            df['value_change'] = df['Oxygen[%sat]'].diff().abs()
            df['stuck_sensor'] = (df['value_change'] < 0.01).astype(int)
            
            # Count consecutive stuck periods
            df['stuck_group'] = (df['stuck_sensor'] != df['stuck_sensor'].shift()).cumsum()
            df['stuck_length'] = df.groupby('stuck_group')['stuck_sensor'].transform('sum')
            df['stuck_sensor_flag'] = ((df['stuck_sensor'] == 1) & (df['stuck_length'] >= 10)).astype(int)
            
            df = df.drop(['value_change', 'stuck_sensor', 'stuck_group', 'stuck_length'], axis=1)
        
        # 2. Spikes/Glitches (sudden large changes)
        if 'rate_of_change' in df.columns:
            roc_threshold = df['rate_of_change'].abs().quantile(0.99)
            df['spike_flag'] = (df['rate_of_change'].abs() > roc_threshold).astype(int)
        else:
            df['rate_of_change'] = df['Oxygen[%sat]'].diff()
            roc_threshold = df['rate_of_change'].abs().quantile(0.99)
            df['spike_flag'] = (df['rate_of_change'].abs() > roc_threshold).astype(int)
        
        # 3. High noise (high local variance)
        df['local_variance'] = df['Oxygen[%sat]'].rolling(window=30).std()
        variance_threshold = df['local_variance'].quantile(0.95)
        df['high_noise_flag'] = (df['local_variance'] > variance_threshold).astype(int)
        
        # Combined sensor fault score
        df['sensor_fault_score'] = (
            df['stuck_sensor_flag'] * 0.4 + 
            df['spike_flag'] * 0.4 + 
            df['high_noise_flag'] * 0.2
        )
        df['sensor_fault_anomaly'] = (df['sensor_fault_score'] > 0.3).astype(int)
        
        return df
    
    def detect_all_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run all anomaly detection methods and create unified score
        """
        logger.info("Running comprehensive anomaly detection...")
        
        # Detect all types
        df = self.detect_point_anomalies(df)
        logger.info("Point anomalies detected")
        
        df = self.detect_collective_anomalies(df)
        logger.info("Collective anomalies detected")
        
        df = self.detect_contextual_anomalies(df)
        logger.info("Contextual anomalies detected")
        
        df = self.detect_sensor_faults(df)
        logger.info("Sensor faults detected")
        
        # Create unified anomaly score
        df['anomaly_score'] = (
            df['point_anomaly_score'] * 0.3 +
            df['collective_anomaly_score'] * 0.25 +
            df['contextual_anomaly_score'] * 0.2 +
            df['sensor_fault_score'] * 0.25
        )
        
        # Clip to [0, 1]
        df['anomaly_score'] = df['anomaly_score'].clip(0, 1)
        
        # Binary flag (any anomaly)
        df['is_anomaly'] = (df['anomaly_score'] > 0.5).astype(int)
        
        # Anomaly severity (Low, Medium, High)
        df['anomaly_severity'] = pd.cut(
            df['anomaly_score'],
            bins=[0, 0.33, 0.66, 1.0],
            labels=['Low', 'Medium', 'High']
        )
        
        logger.info(f"Total anomalies detected: {df['is_anomaly'].sum()} "
                   f"({df['is_anomaly'].mean()*100:.2f}%)")
        
        return df
    
    def get_anomaly_summary(self, df: pd.DataFrame) -> Dict:
        """
        Generate summary statistics of detected anomalies
        """
        summary = {
            'total_records': len(df),
            'total_anomalies': int(df['is_anomaly'].sum()),
            'anomaly_percentage': float(df['is_anomaly'].mean() * 100),
            'by_type': {
                'point': int(df['point_anomaly'].sum()),
                'collective': int(df['collective_anomaly_final'].sum()),
                'contextual': int(df['contextual_anomaly'].sum()),
                'sensor_fault': int(df['sensor_fault_anomaly'].sum())
            },
            'by_severity': {
                'low': int((df['anomaly_severity'] == 'Low').sum()),
                'medium': int((df['anomaly_severity'] == 'Medium').sum()),
                'high': int((df['anomaly_severity'] == 'High').sum())
            },
            'avg_anomaly_score': float(df['anomaly_score'].mean()),
            'max_anomaly_score': float(df['anomaly_score'].max())
        }
        
        return summary


# Example usage
if __name__ == "__main__":
    from data_loader import OxygenDataLoader
    from preprocessing import OxygenDataPreprocessor
    
    # Load and preprocess data
    loader = OxygenDataLoader("data/raw/oxygen_14_11_25.csv")
    df = loader.load_sample(n_rows=10000)
    
    preprocessor = OxygenDataPreprocessor()
    df = preprocessor.preprocess_full_pipeline(df)
    
    # Detect anomalies
    detector = MultiTypeAnomalyDetector()
    df = detector.detect_all_anomalies(df)
    
    # Get summary
    summary = detector.get_anomaly_summary(df)
    print("Anomaly Detection Summary:")
    print(summary)
    
    # Save results
    df.to_csv('data/processed/anomalies_detected.csv', index=False)
    print("Results saved!")
