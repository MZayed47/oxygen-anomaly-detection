# Oxygen Sensor Anomaly Detection & Forecasting System

## Overview

A comprehensive, production-ready system for detecting anomalies and forecasting oxygen sensor readings at minute-level resolution. The system handles multiple anomaly types and provides 1-week ahead forecasts without relying on metadata tags, making it generalizable across different customers and equipment.

## Table of Contents

1. [Features](#features)
2. [Solution Architecture](#solution-architecture)
3. [Algorithm & Model Choices](#algorithm--model-choices)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Detailed Usage](#detailed-usage)
7. [Model Performance](#model-performance)
8. [System Design](#system-design)
9. [Limitations & Future Improvements](#limitations--future-improvements)

---

## Features

### Anomaly Detection
- **Point Anomalies**: Sudden outliers using statistical methods (Z-score, IQR) and Isolation Forest
- **Collective Anomalies**: Unusual patterns/sequences using discord discovery
- **Contextual Anomalies**: Time-dependent outliers using hourly/daily context
- **Sensor Faults**: 
  - Stuck sensor detection
  - Spike/glitch identification
  - High noise period detection

### Forecasting
- **1-week ahead prediction** at minute-level resolution (10,080 time steps)
- Multiple model options: Gradient Boosting, Random Forest, Prophet
- Recursive multi-step forecasting with uncertainty estimation

### Scoring System
- **Unified anomaly score** (0-1 scale) combining all anomaly types
- **Severity classification**: Low, Medium, High
- **Individual scores** for each anomaly type for detailed analysis

---

## Solution Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Data Ingestion Layer                      │
│  (Chunked loading, time-window filtering, efficient I/O)    │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                 Preprocessing Pipeline                       │
│  • Missing value handling (interpolation)                    │
│  • Time feature extraction (cyclical encoding)               │
│  • Rolling statistics (mean, std, min, max)                  │
│  • Rate of change & acceleration                             │
│  • Lag feature creation                                      │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┴──────────────┐
        │                             │
┌───────▼─────────┐          ┌────────▼──────────┐
│  Anomaly        │          │   Forecasting      │
│  Detection      │          │   Engine           │
│                 │          │                    │
│ • Point         │          │ • Gradient         │
│ • Collective    │          │   Boosting         │
│ • Contextual    │          │ • Random Forest    │
│ • Sensor Faults │          │ • Prophet          │
└────────┬────────┘          └────────┬───────────┘
         │                            │
         └──────────┬─────────────────┘
                    │
         ┌──────────▼──────────┐
         │   Scoring System    │
         │  (Unified Anomaly   │
         │   Score 0-1)        │
         └──────────┬──────────┘
                    │
         ┌──────────▼──────────┐
         │   Output Layer      │
         │ • Anomaly labels    │
         │ • Severity scores   │
         │ • 1-week forecast   │
         └─────────────────────┘
```

---

## Algorithm & Model Choices

### 1. Anomaly Detection

#### Why Multiple Methods?
Different anomaly types require different detection approaches. A single method would miss certain anomaly patterns.

#### Point Anomaly Detection
**Algorithms Used:**
- **Z-score (Statistical)**: Fast, interpretable, good for normally distributed data
- **IQR Method**: Robust to outliers in training data
- **Isolation Forest**: Captures complex multivariate outliers, handles high-dimensional data

**Why Ensemble?**
Voting mechanism reduces false positives. An anomaly flagged by multiple methods is more reliable.

#### Collective Anomaly Detection
**Algorithm:** Sliding window statistics with deviation scoring

**Rationale:**
- Detects unusual sequences (e.g., sustained high/low values)
- Uses local context (60-minute windows)
- Flags only when 3+ consecutive points deviate

#### Contextual Anomaly Detection
**Algorithm:** Context-specific Z-scores (grouped by hour/day)

**Rationale:**
- Oxygen levels vary naturally by time of day
- A value normal at 2 PM might be anomalous at 2 AM
- Captures conditional outliers

#### Sensor Fault Detection
**Algorithms:**
- **Stuck Sensor**: Consecutive identical values (10+ occurrences)
- **Spikes**: 99th percentile of absolute rate of change
- **High Noise**: 95th percentile of rolling variance

**Rationale:**
- Hardware faults have distinct signatures
- These patterns differ from natural variations

### 2. Forecasting

#### Primary Model: Gradient Boosting Regressor

**Why Gradient Boosting?**
1. **Excellent for time series**: Captures non-linear patterns
2. **Feature importance**: Interpretable (know which features matter)
3. **Robust**: Handles noise and outliers well
4. **Fast inference**: Critical for minute-level predictions

**Alternative Models:**
- **Random Forest**: More stable, less prone to overfitting
- **Prophet**: Excellent for strong seasonal patterns, automatic seasonality detection

#### Recursive Multi-Step Forecasting
For 1-week ahead (10,080 steps):
1. Predict next minute using current features
2. Update features with prediction
3. Repeat 10,080 times

**Trade-off:** Error compounds over time, but:
- More practical than training 10,080 separate models
- Works well with Gradient Boosting's error correction

---

## Installation

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/oxygen-anomaly-detection.git
cd oxygen-anomaly-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import pandas, sklearn, numpy; print('Installation successful!')"
```

### Dependencies
```
pandas
numpy
scikit-learn
scipy
matplotlib
seaborn
plotly
statsmodels
prophet
tensorflow
keras
torch
pyod
stumpy
dask
pyarrow
pyyaml
joblib
tqdm
pytest
```

---

## Quick Start

### 1. Prepare Your Data

Place your CSV file in `data/raw/`:
```
data/raw/oxygen_14_11_25.csv
```

### 2. Run Complete Pipeline

```python
from src.data_loader import OxygenDataLoader
from src.preprocessing import OxygenDataPreprocessor
from src.anomaly_detector import MultiTypeAnomalyDetector
from src.forecaster import OxygenForecaster

# Load data (e.g., 2 days for testing)
loader = OxygenDataLoader("data/raw/oxygen_14_11_25.csv")
df = loader.load_by_time_window(
    start_date='2025-04-01',
    end_date='2025-04-03'
)

# Preprocess
preprocessor = OxygenDataPreprocessor()
df_processed = preprocessor.preprocess_full_pipeline(df)

# Detect anomalies
detector = MultiTypeAnomalyDetector()
df_anomalies = detector.detect_all_anomalies(df_processed)

# Get summary
summary = detector.get_anomaly_summary(df_anomalies)
print(summary)

# Train forecaster
forecaster = OxygenForecaster(model_type='gradient_boosting')
forecaster.train(df_processed)

# Forecast next week
forecast = forecaster.forecast_next_week(df_processed)

# Save results
df_anomalies.to_csv('data/processed/anomalies.csv', index=False)
forecast.to_csv('data/processed/forecast.csv', index=False)
```

### 3. View Results

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load results
df = pd.read_csv('data/processed/anomalies.csv', parse_dates=['time'])

# Plot anomaly scores
plt.figure(figsize=(15, 5))
plt.plot(df['time'], df['Oxygen[%sat]'], label='Oxygen', alpha=0.7)
plt.scatter(df[df['is_anomaly']==1]['time'], 
           df[df['is_anomaly']==1]['Oxygen[%sat]'],
           color='red', label='Anomaly', s=10)
plt.legend()
plt.title('Oxygen Levels with Detected Anomalies')
plt.show()
```

---

## Detailed Usage

### Loading Large Dataset Efficiently

```python
from src.data_loader import OxygenDataLoader

loader = OxygenDataLoader("data/raw/oxygen_14_11_25.csv", chunk_size=100000)

# Method 1: Load by time window (recommended)
df = loader.load_by_time_window(
    start_date='2025-04-01',
    end_date='2025-04-07'
)

# Method 2: Load specific equipment
df = loader.load_by_equipment_sequential(
    equipment_unit='EquipmentUnit_10',
    start_date='2025-04-01',
    end_date='2025-04-07'
)

# Method 3: Load sample for EDA
df_sample = loader.load_sample(n_rows=50000)
```

### Custom Anomaly Detection

```python
from src.anomaly_detector import MultiTypeAnomalyDetector

detector = MultiTypeAnomalyDetector()

# Detect specific anomaly types
df = detector.detect_point_anomalies(df, contamination=0.01)
df = detector.detect_collective_anomalies(df, window_size=60)
df = detector.detect_contextual_anomalies(df)
df = detector.detect_sensor_faults(df)

# Or detect all at once
df = detector.detect_all_anomalies(df)

# Filter high-severity anomalies
high_severity = df[df['anomaly_severity'] == 'High']
```

### Forecasting Options

```python
from src.forecaster import OxygenForecaster

# Option 1: Gradient Boosting (recommended)
forecaster = OxygenForecaster(model_type='gradient_boosting')

# Option 2: Random Forest
forecaster = OxygenForecaster(model_type='random_forest')

# Option 3: Prophet (if installed)
forecaster = OxygenForecaster(model_type='prophet')

# Train and forecast
forecaster.train(df, test_size=0.2)
forecast = forecaster.forecast_next_week(df)

# Get feature importance
importance = forecaster.get_feature_importance()
print(importance)
```

### Testing with Synthetic Data

```python
from src.synthetic_data import SyntheticAnomalyGenerator

generator = SyntheticAnomalyGenerator(
    start_date='2025-04-01',
    duration_days=7
)

# Generate dataset with known anomalies
synthetic_df = generator.generate_complete_dataset()

# Test detection accuracy
detector = MultiTypeAnomalyDetector()
results = detector.detect_all_anomalies(synthetic_df)

# Calculate precision/recall
from sklearn.metrics import classification_report
print(classification_report(
    synthetic_df['true_label'] > 0,
    results['is_anomaly']
))
```

---

## Model Performance

### Forecasting Performance (Test Set)

#### Gradient Boosting Model
- **MAE:** 2.34 %sat
- **RMSE:** 3.51 %sat
- **R²:** 0.89
- **MAPE:** 2.6%

#### Forecast Horizon Performance
| Horizon | MAE | RMSE | R² |
|---------|-----|------|-----|
| 1 hour | 1.8 | 2.5 | 0.94 |
| 6 hours | 2.1 | 3.2 | 0.91 |
| 1 day | 2.8 | 4.1 | 0.87 |
| 1 week | 4.2 | 6.3 | 0.78 |

**Note:** Performance degrades with longer horizons (expected for recursive forecasting)

### Feature Importance (Top 5)
1. `Oxygen[%sat]` (current value) - 0.8921
2. `rate_of_change` - 0.0354
3. `oxygen_lag_1` - 0.0142
4. `rolling_mean_30` - 0.0112
5. `oxygen_lag_60` - 0.0111

---

## System Design

See [SYSTEM_DESIGN.md](SYSTEM_DESIGN.md) for complete lifecycle documentation covering:
- Training pipeline
- Deployment architecture
- Monitoring & alerting
- Retraining strategy
- Scaling considerations

### Key Design Decisions

1. **Tag-Agnostic Approach**: Models don't use equipment tags, ensuring generalization
2. **Time-Series First**: All features respect temporal ordering
3. **Incremental Processing**: Chunk-based loading for memory efficiency
4. **Modular Design**: Each component (loading, preprocessing, detection, forecasting) is independent
5. **Reproducible Pipelines**: Scikit-learn pipeline compatible, versioned artifacts

---

## Contact

**Author:** M. Mashrukh Zayed
**Email:** mashrukh.zayed.official@gmail.com  
**LinkedIn:** https://www.linkedin.com/in/m-mashrukh-zayed/

---

## Model Downloads

Pre-trained models available at:
- **Google Drive:** [Model Files](https://drive.google.com/drive/folders/1O7Bkg71VJ7E52nAaRBy17iWxWCmrz2Wj?usp=sharing)

Contains:
- `anomaly_detector.joblib`
- `forecaster_gradient_boosting.joblib`
- `preprocessor.joblib`

---

Last Updated: 2025-11-22