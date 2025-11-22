"""
Synthetic Data Generator for Anomaly Detection Testing
Creates datasets with known anomalies for validation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


class SyntheticAnomalyGenerator:
    """Generate synthetic oxygen sensor data with controlled anomalies"""
    
    def __init__(self, start_date: str = '2025-04-01', 
                 duration_days: int = 7,
                 base_oxygen: float = 90.0):
        self.start_date = pd.to_datetime(start_date)
        self.duration_days = duration_days
        self.base_oxygen = base_oxygen
        
    def generate_base_signal(self, n_points: int) -> np.ndarray:
        """
        Generate base oxygen signal with natural patterns
        - Daily seasonality
        - Weekly patterns
        - Random noise
        """
        t = np.arange(n_points)
        
        # Daily pattern (24-hour cycle)
        daily_pattern = 5 * np.sin(2 * np.pi * t / 1440)  # 1440 minutes/day
        
        # Weekly pattern
        weekly_pattern = 2 * np.sin(2 * np.pi * t / (1440 * 7))
        
        # Random walk component
        random_walk = np.cumsum(np.random.randn(n_points) * 0.1)
        
        # Combine
        signal = self.base_oxygen + daily_pattern + weekly_pattern + random_walk
        
        # Add noise
        noise = np.random.randn(n_points) * 1.0
        signal = signal + noise
        
        # Clip to valid range [0, 100]
        signal = np.clip(signal, 0, 100)
        
        return signal
    
    def inject_point_anomalies(self, signal: np.ndarray, 
                               n_anomalies: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inject point anomalies (sudden spikes or drops)
        """
        signal_copy = signal.copy()
        labels = np.zeros(len(signal))
        
        # Random positions for anomalies
        anomaly_positions = np.random.choice(
            len(signal), 
            size=n_anomalies, 
            replace=False
        )
        
        for pos in anomaly_positions:
            # Random spike or drop
            if np.random.rand() > 0.5:
                # Spike (add large value)
                signal_copy[pos] += np.random.uniform(15, 30)
            else:
                # Drop (subtract large value)
                signal_copy[pos] -= np.random.uniform(15, 30)
            
            # Clip to valid range
            signal_copy[pos] = np.clip(signal_copy[pos], 0, 100)
            labels[pos] = 1  # Mark as anomaly
        
        return signal_copy, labels
    
    def inject_collective_anomalies(self, signal: np.ndarray,
                                   n_anomalies: int = 5,
                                   duration: int = 120) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inject collective anomalies (unusual patterns over time)
        """
        signal_copy = signal.copy()
        labels = np.zeros(len(signal))
        
        for _ in range(n_anomalies):
            # Random start position
            start = np.random.randint(0, len(signal) - duration)
            end = start + duration
            
            # Type of collective anomaly
            anomaly_type = np.random.choice(['plateau', 'trend', 'oscillation'])
            
            if anomaly_type == 'plateau':
                # Flat line
                signal_copy[start:end] = signal_copy[start]
            elif anomaly_type == 'trend':
                # Linear trend
                trend = np.linspace(signal_copy[start], 
                                  signal_copy[start] + np.random.uniform(-20, 20),
                                  duration)
                signal_copy[start:end] = trend
            else:  # oscillation
                # High-frequency oscillation
                osc = 10 * np.sin(np.linspace(0, 10*np.pi, duration))
                signal_copy[start:end] += osc
            
            labels[start:end] = 2  # Mark as collective anomaly
        
        return signal_copy, labels
    
    def inject_sensor_faults(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inject sensor fault anomalies
        """
        signal_copy = signal.copy()
        labels = np.zeros(len(signal))
        
        # 1. Stuck sensor (5 occurrences)
        for _ in range(5):
            start = np.random.randint(0, len(signal) - 100)
            duration = np.random.randint(50, 100)
            end = start + duration
            
            # Freeze at current value
            signal_copy[start:end] = signal_copy[start]
            labels[start:end] = 3  # Stuck sensor
        
        # 2. Random spikes/glitches (20 occurrences)
        spike_positions = np.random.choice(len(signal), size=20, replace=False)
        for pos in spike_positions:
            # Very short spike
            signal_copy[pos] += np.random.uniform(20, 40) * np.random.choice([-1, 1])
            signal_copy[pos] = np.clip(signal_copy[pos], 0, 100)
            labels[pos] = 4  # Spike/glitch
        
        # 3. High noise periods (3 occurrences)
        for _ in range(3):
            start = np.random.randint(0, len(signal) - 200)
            duration = np.random.randint(100, 200)
            end = start + duration
            
            # Add high-variance noise
            noise = np.random.randn(duration) * 5
            signal_copy[start:end] += noise
            labels[start:end] = 5  # High noise
        
        return signal_copy, labels
    
    def generate_complete_dataset(self) -> pd.DataFrame:
        """
        Generate complete synthetic dataset with all anomaly types
        """
        logger.info("Generating synthetic dataset...")
        
        # Calculate number of minutes
        n_minutes = self.duration_days * 24 * 60
        
        # Generate time index
        time_index = pd.date_range(
            start=self.start_date,
            periods=n_minutes,
            freq='T'  # Minute frequency
        )
        
        # Generate base signal
        signal = self.generate_base_signal(n_minutes)
        
        # Initialize labels (0 = normal)
        labels = np.zeros(n_minutes)
        
        # Inject anomalies sequentially
        signal, point_labels = self.inject_point_anomalies(signal, n_anomalies=50)
        labels = np.maximum(labels, point_labels)
        
        signal, collective_labels = self.inject_collective_anomalies(signal, n_anomalies=5)
        labels = np.maximum(labels, collective_labels)
        
        signal, fault_labels = self.inject_sensor_faults(signal)
        labels = np.maximum(labels, fault_labels)
        
        # Create DataFrame
        df = pd.DataFrame({
            'time': time_index,
            'Oxygen[%sat]': signal,
            'EquipmentUnit': 'EquipmentUnit_Synthetic',
            'SubUnit': 'SubUnit_Test',
            'System': 'System_Test',
            'Unit': 'Unit_Test',
            'true_label': labels
        })
        
        # Add label descriptions
        label_map = {
            0: 'Normal',
            1: 'Point Anomaly',
            2: 'Collective Anomaly',
            3: 'Stuck Sensor',
            4: 'Spike/Glitch',
            5: 'High Noise'
        }
        df['anomaly_type'] = df['true_label'].map(label_map)
        
        logger.info(f"Generated {len(df)} records")
        logger.info(f"Anomaly distribution:")
        logger.info(df['anomaly_type'].value_counts())
        
        return df
    
    def generate_multiple_scenarios(self) -> Dict[str, pd.DataFrame]:
        """
        Generate multiple synthetic scenarios for testing
        """
        scenarios = {}
        
        # Scenario 1: Low anomaly rate
        self.base_oxygen = 90.0
        df_low = self.generate_complete_dataset()
        scenarios['low_anomaly'] = df_low
        
        # Scenario 2: High anomaly rate
        # (increase anomaly counts)
        df_high = self.generate_complete_dataset()
        scenarios['high_anomaly'] = df_high
        
        # Scenario 3: Sensor drift
        signal = self.generate_base_signal(self.duration_days * 24 * 60)
        drift = np.linspace(0, -20, len(signal))  # Gradual drift down
        signal += drift
        
        df_drift = pd.DataFrame({
            'time': pd.date_range(self.start_date, periods=len(signal), freq='T'),
            'Oxygen[%sat]': signal,
            'EquipmentUnit': 'EquipmentUnit_Drift',
            'SubUnit': 'SubUnit_Test',
            'System': 'System_Test',
            'Unit': 'Unit_Test'
        })
        scenarios['sensor_drift'] = df_drift
        
        return scenarios


# Example usage
if __name__ == "__main__":
    generator = SyntheticAnomalyGenerator(
        start_date='2025-04-01',
        duration_days=7
    )
    
    # Generate dataset
    synthetic_df = generator.generate_complete_dataset()
    
    # Save
    synthetic_df.to_csv('data/synthetic/synthetic_anomalies.csv', index=False)
    logger.info("Synthetic data saved!")
    
    # Statistics
    print("\nDataset Statistics:")
    print(f"Total records: {len(synthetic_df)}")
    print(f"Normal: {(synthetic_df['true_label'] == 0).sum()}")
    print(f"Anomalies: {(synthetic_df['true_label'] > 0).sum()}")
    print(f"Anomaly rate: {(synthetic_df['true_label'] > 0).mean() * 100:.2f}%")
    