"""
Visualization utilities for anomaly detection and forecasting results
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (15, 6)


class OxygenVisualizer:
    """Visualization class for oxygen sensor data and results"""
    
    def __init__(self, output_dir='visualizations'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_oxygen_with_anomalies(self, df: pd.DataFrame, 
                                   save=True, filename='oxygen_anomalies.png'):
        """
        Plot oxygen levels with detected anomalies highlighted
        """
        fig, ax = plt.subplots(figsize=(16, 7))
        
        # Plot normal data
        normal_data = df[df['is_anomaly'] == 0]
        ax.plot(normal_data['time'], normal_data['Oxygen[%sat]'], 
               color='#3498db', alpha=0.6, linewidth=1, label='Normal')
        
        # Plot anomalies by severity
        if 'anomaly_severity' in df.columns:
            high_anomalies = df[df['anomaly_severity'] == 'High']
            med_anomalies = df[df['anomaly_severity'] == 'Medium']
            low_anomalies = df[df['anomaly_severity'] == 'Low']
            
            ax.scatter(high_anomalies['time'], high_anomalies['Oxygen[%sat]'],
                      color='#e74c3c', s=50, alpha=0.8, label='High Severity', zorder=5)
            ax.scatter(med_anomalies['time'], med_anomalies['Oxygen[%sat]'],
                      color='#f39c12', s=30, alpha=0.7, label='Medium Severity', zorder=4)
            ax.scatter(low_anomalies['time'], low_anomalies['Oxygen[%sat]'],
                      color='#95a5a6', s=20, alpha=0.6, label='Low Severity', zorder=3)
        else:
            anomalies = df[df['is_anomaly'] == 1]
            ax.scatter(anomalies['time'], anomalies['Oxygen[%sat]'],
                      color='#e74c3c', s=30, alpha=0.7, label='Anomaly', zorder=5)
        
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Oxygen Saturation (%)', fontsize=12)
        ax.set_title('Oxygen Levels with Detected Anomalies', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"✓ Saved plot to {filepath}")
        
        plt.show()
    
    def plot_anomaly_scores_distribution(self, df: pd.DataFrame,
                                        save=True, filename='anomaly_scores_dist.png'):
        """
        Plot distribution of anomaly scores
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Histogram
        axes[0].hist(df['anomaly_score'], bins=50, color='#3498db', 
                    alpha=0.7, edgecolor='black')
        axes[0].axvline(0.5, color='#e74c3c', linestyle='--', 
                       linewidth=2, label='Threshold (0.5)')
        axes[0].set_xlabel('Anomaly Score', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Distribution of Anomaly Scores', fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Box plot by anomaly type
        if 'is_anomaly' in df.columns:
            df['Status'] = df['is_anomaly'].map({0: 'Normal', 1: 'Anomaly'})
            sns.boxplot(data=df, x='Status', y='anomaly_score', ax=axes[1], palette='Set2')
            axes[1].set_title('Anomaly Scores: Normal vs Anomaly', fontsize=13, fontweight='bold')
            axes[1].set_ylabel('Anomaly Score', fontsize=12)
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"✓ Saved plot to {filepath}")
        
        plt.show()
    
    def plot_anomaly_types(self, df: pd.DataFrame,
                          save=True, filename='anomaly_types.png'):
        """
        Plot counts of different anomaly types
        """
        anomaly_counts = {
            'Point': df['point_anomaly'].sum(),
            'Collective': df['collective_anomaly_final'].sum(),
            'Contextual': df['contextual_anomaly'].sum(),
            'Sensor Fault': df['sensor_fault_anomaly'].sum()
        }
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = ['#e74c3c', '#f39c12', '#3498db', '#9b59b6']
        bars = ax.bar(anomaly_counts.keys(), anomaly_counts.values(), 
                     color=colors, alpha=0.8, edgecolor='black')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height):,}',
                   ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Anomaly Type Distribution', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"✓ Saved plot to {filepath}")
        
        plt.show()
    
    def plot_forecast(self, historical_df: pd.DataFrame, 
                     forecast_df: pd.DataFrame,
                     save=True, filename='forecast.png'):
        """
        Plot historical data and forecast
        """
        fig, ax = plt.subplots(figsize=(16, 7))
        
        # Plot historical data (last 2 days)
        if len(historical_df) > 2880:  # 2 days = 2880 minutes
            historical_df = historical_df.tail(2880)
        
        ax.plot(historical_df['time'], historical_df['Oxygen[%sat]'],
               color='#3498db', linewidth=2, label='Historical', alpha=0.8)
        
        # Plot forecast
        ax.plot(forecast_df['time'], forecast_df['forecast'],
               color='#e74c3c', linewidth=2, label='Forecast', linestyle='--', alpha=0.8)
        
        # Add confidence interval if available
        if 'lower_bound' in forecast_df.columns and 'upper_bound' in forecast_df.columns:
            ax.fill_between(forecast_df['time'], 
                           forecast_df['lower_bound'],
                           forecast_df['upper_bound'],
                           color='#e74c3c', alpha=0.2, label='Confidence Interval')
        
        # Mark the transition point
        transition_time = historical_df['time'].iloc[-1]
        ax.axvline(transition_time, color='#2c3e50', linestyle=':', 
                  linewidth=2, label='Forecast Start')
        
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Oxygen Saturation (%)', fontsize=12)
        ax.set_title('Historical Data and 1-Week Forecast', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"✓ Saved plot to {filepath}")
        
        plt.show()
    
    def plot_time_series_decomposition(self, df: pd.DataFrame,
                                      save=True, filename='decomposition.png'):
        """
        Plot time series decomposition (trend, seasonality, residual)
        """
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        # Prepare data
        ts_data = df.set_index('time')['Oxygen[%sat]'].dropna()
        
        # Perform decomposition (daily seasonality)
        try:
            decomposition = seasonal_decompose(ts_data, model='additive', 
                                             period=1440)  # 1440 minutes = 1 day
            
            fig, axes = plt.subplots(4, 1, figsize=(15, 10))
            
            # Original
            axes[0].plot(decomposition.observed, color='#3498db')
            axes[0].set_ylabel('Original', fontsize=11)
            axes[0].set_title('Time Series Decomposition', fontsize=14, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # Trend
            axes[1].plot(decomposition.trend, color='#e74c3c')
            axes[1].set_ylabel('Trend', fontsize=11)
            axes[1].grid(True, alpha=0.3)
            
            # Seasonal
            axes[2].plot(decomposition.seasonal, color='#f39c12')
            axes[2].set_ylabel('Seasonal', fontsize=11)
            axes[2].grid(True, alpha=0.3)
            
            # Residual
            axes[3].plot(decomposition.resid, color='#9b59b6')
            axes[3].set_ylabel('Residual', fontsize=11)
            axes[3].set_xlabel('Time', fontsize=11)
            axes[3].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save:
                filepath = self.output_dir / filename
                plt.savefig(filepath, dpi=300, bbox_inches='tight')
                print(f"✓ Saved plot to {filepath}")
            
            plt.show()
        except Exception as e:
            print(f"Could not perform decomposition: {e}")
    
    def plot_anomaly_timeline(self, df: pd.DataFrame,
                            save=True, filename='anomaly_timeline.png'):
        """
        Plot anomaly occurrence over time
        """
        fig, ax = plt.subplots(figsize=(15, 5))
        
        # Resample to hourly anomaly rate
        df_hourly = df.set_index('time').resample('H')['is_anomaly'].mean() * 100
        
        ax.bar(df_hourly.index, df_hourly.values, color='#e74c3c', 
              alpha=0.7, edgecolor='black', width=0.03)
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Anomaly Rate (%)', fontsize=12)
        ax.set_title('Anomaly Rate Over Time (Hourly)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save:
            filepath = self.output_dir / filename
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"✓ Saved plot to {filepath}")
        
        plt.show()
    
    def create_dashboard(self, df_anomalies: pd.DataFrame, 
                        forecast_df: pd.DataFrame):
        """
        Create comprehensive dashboard with all visualizations
        """
        print("Creating comprehensive dashboard...")
        
        # 1. Main plot with anomalies
        self.plot_oxygen_with_anomalies(df_anomalies, 
                                       filename='01_oxygen_anomalies.png')
        
        # 2. Anomaly scores distribution
        self.plot_anomaly_scores_distribution(df_anomalies,
                                             filename='02_anomaly_scores.png')
        
        # 3. Anomaly types
        self.plot_anomaly_types(df_anomalies,
                               filename='03_anomaly_types.png')
        
        # 4. Forecast
        self.plot_forecast(df_anomalies, forecast_df,
                          filename='04_forecast.png')
        
        # 5. Timeline
        self.plot_anomaly_timeline(df_anomalies,
                                   filename='05_anomaly_timeline.png')
        
        # 6. Decomposition
        self.plot_time_series_decomposition(df_anomalies,
                                           filename='06_decomposition.png')
        
        print(f"\n✓ All visualizations saved to {self.output_dir}/")


# Example usage
if __name__ == "__main__":
    # Load results
    df_anomalies = pd.read_csv('data/processed/anomalies_detected.csv', 
                              parse_dates=['time'])
    forecast_df = pd.read_csv('data/processed/forecast_next_week.csv',
                             parse_dates=['time'])
    
    # Create visualizer
    viz = OxygenVisualizer(output_dir='visualizations')
    
    # Create dashboard
    viz.create_dashboard(df_anomalies, forecast_df)
    
    print("\nVisualization complete!")
    