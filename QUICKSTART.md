# Quick Start Guide

## 🚀 Get Up and Running in 5 Minutes

### Step 1: Setup Environment (2 minutes)

```bash
# Clone the repository
git clone https://github.com/yourusername/oxygen-anomaly-detection.git
cd oxygen-anomaly-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Prepare Your Data (1 minute)

Place your CSV file in the `data/raw/` directory:

```bash
mkdir -p data/raw
cp /path/to/your/oxygen_14_11_25.csv data/raw/
```

**Expected CSV format:**
```
time,Oxygen[%sat],EquipmentUnit,SubUnit,System,Unit
2025-04-01 17:47:00,87.95713043,EquipmentUnit_10,SubUnit_07,System_10,Unit_01
2025-04-01 17:48:00,90.44946459,EquipmentUnit_10,SubUnit_07,System_10,Unit_01
...
```

### Step 3: Run the Pipeline (2 minutes)

#### Option A: Test with Synthetic Data (Recommended for First Run)

```bash
python main.py --mode synthetic
```

This will:
- Generate 7 days of synthetic oxygen data with known anomalies
- Test anomaly detection accuracy
- Save results to `data/synthetic/`

#### Option B: Run on Sample of Your Data

```bash
python main.py \
    --mode full \
    --data-path data/raw/oxygen_14_11_25.csv \
    --sample-size 50000 \
    --save-models
```

This will:
- Load 50,000 random samples from your data
- Detect anomalies
- Train forecasting model
- Generate 1-week forecast
- Save all results and models

#### Option C: Run on Specific Time Window

```bash
python main.py \
    --mode full \
    --data-path data/raw/oxygen_14_11_25.csv \
    --start-date 2025-04-01 \
    --end-date 2025-04-03 \
    --save-models
```

### Step 4: View Results

Results are saved in `data/processed/`:

```bash
# View anomaly detection results
head data/processed/anomalies_detected.csv

# View forecast
head data/processed/forecast_next_week.csv

# View summary
cat data/processed/anomaly_summary.json

# Open HTML report in browser
open data/processed/analysis_report.html  # macOS
# or
xdg-open data/processed/analysis_report.html  # Linux
# or
start data/processed/analysis_report.html  # Windows
```

### Step 5: Create Visualizations

```bash
python src/visualization.py
```

Visualizations will be saved in `visualizations/`:
- `01_oxygen_anomalies.png` - Time series with anomalies
- `02_anomaly_scores.png` - Score distributions
- `03_anomaly_types.png` - Anomaly type breakdown
- `04_forecast.png` - Historical + forecast
- `05_anomaly_timeline.png` - Anomaly rate over time
- `06_decomposition.png` - Trend, seasonal, residual

---

## 📊 Understanding the Output

### 1. Anomalies Detected CSV

Columns include:
- `time`: Timestamp
- `Oxygen[%sat]`: Original oxygen reading
- `anomaly_score`: Overall anomaly score (0-1)
- `is_anomaly`: Binary flag (1=anomaly, 0=normal)
- `anomaly_severity`: Low/Medium/High
- `point_anomaly`: Point anomaly flag
- `collective_anomaly_final`: Collective anomaly flag
- `contextual_anomaly`: Contextual anomaly flag
- `sensor_fault_anomaly`: Sensor fault flag

### 2. Forecast CSV

Columns:
- `time`: Future timestamp
- `forecast`: Predicted oxygen level

### 3. Anomaly Summary JSON

```json
{
  "total_records": 172800,
  "total_anomalies": 2341,
  "anomaly_percentage": 1.35,
  "by_type": {
    "point": 1205,
    "collective": 456,
    "contextual": 389,
    "sensor_fault": 291
  },
  "by_severity": {
    "low": 1534,
    "medium": 602,
    "high": 205
  }
}
```

---

## 🔧 Common Use Cases

### Use Case 1: Batch Analysis of Historical Data

```bash
# Analyze entire dataset
python main.py \
    --mode full \
    --data-path data/raw/oxygen_14_11_25.csv \
    --start-date 2025-04-01 \
    --end-date 2025-04-30
```

### Use Case 2: Real-Time Prediction with Pre-trained Models

```bash
# 1. Train models once
python main.py --mode train --save-models

# 2. Use for prediction (much faster)
python main.py \
    --mode predict \
    --data-path data/raw/new_data.csv \
    --start-date 2025-05-01 \
    --end-date 2025-05-01
```

### Use Case 3: Compare Different Forecasting Models

```bash
# Gradient Boosting (default, recommended)
python main.py --model-type gradient_boosting

# Random Forest (more stable)
python main.py --model-type random_forest

# Prophet (best for strong seasonality)
pip install prophet
python main.py --model-type prophet
```

### Use Case 4: Analyze Specific Equipment

```python
# In Python script or notebook
from src.data_loader import OxygenDataLoader

loader = OxygenDataLoader("data/raw/oxygen_14_11_25.csv")
df = loader.load_by_equipment_sequential(
    equipment_unit='EquipmentUnit_10',
    start_date='2025-04-01',
    end_date='2025-04-07'
)

# Then run pipeline on this data...
```

---

## 🐛 Troubleshooting

### Issue: "Memory Error" when loading large file

**Solution:** Use time-window or sampling:

```bash
# Option 1: Load specific time window
python main.py --start-date 2025-04-01 --end-date 2025-04-03

# Option 2: Use sampling
python main.py --sample-size 100000
```

### Issue: "Model training takes too long"

**Solution:** Reduce data size or use faster model:

```bash
# Use smaller sample
python main.py --sample-size 50000

# Or use Random Forest (faster training)
python main.py --model-type random_forest
```

### Issue: "Too many/few anomalies detected"

**Solution:** Adjust contamination parameter in code:

```python
# In src/anomaly_detector.py, line ~45
def detect_point_anomalies(self, df, contamination=0.01):  # Adjust this value
    # 0.01 = 1% expected anomalies
    # Increase for more anomalies, decrease for fewer
```

---

## 📈 Performance Tips

### For Large Datasets (>1M rows):

1. **Use time-window loading:**
   ```bash
   python main.py --start-date 2025-04-01 --end-date 2025-04-07
   ```

2. **Process in batches:**
   ```python
   # Custom script
   for i in range(1, 31):
       date = f"2025-04-{i:02d}"
       # Process each day separately
   ```

3. **Use Dask for parallel processing:**
   ```python
   import dask.dataframe as dd
   df = dd.read_csv('data/raw/*.csv')
   ```

### For Faster Inference:

1. **Pre-compute features:**
   Save preprocessed data to avoid recomputing.

2. **Use model quantization:**
   Reduce model size for faster loading.

3. **Deploy as REST API:**
   Use the FastAPI service in `SYSTEM_DESIGN.md`.

---
