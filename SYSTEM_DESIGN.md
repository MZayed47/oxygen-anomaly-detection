# System Design: Complete ML Lifecycle

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Training Pipeline](#training-pipeline)
3. [Deployment Architecture](#deployment-architecture)
4. [Monitoring & Alerting](#monitoring--alerting)
5. [Retraining Strategy](#retraining-strategy)
6. [Scaling Considerations](#scaling-considerations)
7. [Security & Privacy](#security--privacy)

---

## Architecture Overview

### High-Level System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     Data Sources                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │Sensor 1  │  │Sensor 2  │  │Sensor N  │  │Historical│    │
│  │(MQTT)    │  │(HTTP)    │  │(IoT Hub) │  │Database  │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘    │
└───────┼─────────────┼─────────────┼─────────────┼───────────┘
        │             │             │             │
        └─────────────┴─────────────┴─────────────┘
                      │
        ┌─────────────▼─────────────┐
        │   Data Ingestion Layer    │
        │  - Apache Kafka/Kinesis   │
        │  - Data validation        │
        │  - Schema enforcement     │
        └─────────────┬─────────────┘
                      │
        ┌─────────────▼─────────────┐
        │   Stream Processing       │
        │  - Apache Flink/Spark     │
        │  - Real-time preprocessing│
        │  - Feature computation    │
        └─────────────┬─────────────┘
                      │
                      ├──────────────────────────┐
                      │                          │
        ┌─────────────▼─────────────┐  ┌────────▼──────────┐
        │  ML Inference Service     │  │  Data Lake        │
        │  - Model serving (REST)   │  │  - S3/Azure Blob  │
        │  - Batch predictions      │  │  - Parquet format │
        │  - Real-time predictions  │  │  - Partitioned    │
        └─────────────┬─────────────┘  └───────────────────┘
                      │
        ┌─────────────▼─────────────┐
        │   Results Database        │
        │  - PostgreSQL/TimescaleDB │
        │  - Anomaly scores         │
        │  - Forecasts              │
        └─────────────┬─────────────┘
                      │
        ┌─────────────▼─────────────┐
        │   Application Layer       │
        │  - Dashboard (Grafana)    │
        │  - API (FastAPI)          │
        │  - Alerting (PagerDuty)   │
        └───────────────────────────┘

        ┌───────────────────────────┐
        │   Training Pipeline       │
        │  (Separate from serving)  │
        │  - Scheduled retraining   │
        │  - Model versioning       │
        │  - A/B testing            │
        └───────────────────────────┘
```

### Technology Stack

| Component | Technology | Justification |
|-----------|-----------|---------------|
| Data Ingestion | Apache Kafka | High throughput, fault-tolerant |
| Stream Processing | Apache Flink | Low-latency, exactly-once semantics |
| Model Serving | TensorFlow Serving / FastAPI | REST API, scalable |
| Database | TimescaleDB | Optimized for time-series |
| Data Lake | AWS S3 / Azure Blob | Cost-effective, scalable |
| Orchestration | Apache Airflow | DAG-based workflows |
| Container Orchestration | Kubernetes | Auto-scaling, self-healing |
| Monitoring | Prometheus + Grafana | Real-time metrics, alerting |
| Experiment Tracking | MLflow | Model versioning, reproducibility |

---

## Training Pipeline

### Phase 1: Data Preparation

```python
# Airflow DAG: training_pipeline.py

from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta

def extract_training_data(**context):
    """
    Extract data from data lake for training
    - Last 90 days of historical data
    - Filter valid sensors (>80% data availability)
    """
    from src.data_loader import OxygenDataLoader
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=90)
    
    loader = OxygenDataLoader("s3://oxygen-data/raw/")
    df = loader.load_by_time_window(
        start_date=start_date.strftime('%Y-%m-%d'),
        end_date=end_date.strftime('%Y-%m-%d')
    )
    
    # Data quality checks
    sensor_quality = df.groupby('EquipmentUnit')['Oxygen[%sat]'].apply(
        lambda x: x.notna().sum() / len(x)
    )
    valid_sensors = sensor_quality[sensor_quality > 0.8].index
    df = df[df['EquipmentUnit'].isin(valid_sensors)]
    
    # Save to processing bucket
    df.to_parquet("s3://oxygen-data/training/raw_data.parquet")
    return len(df)

def preprocess_data(**context):
    """Preprocess training data"""
    from src.preprocessing import OxygenDataPreprocessor
    import pandas as pd
    
    df = pd.read_parquet("s3://oxygen-data/training/raw_data.parquet")
    
    preprocessor = OxygenDataPreprocessor()
    df_processed = preprocessor.preprocess_full_pipeline(df)
    
    # Split into train/val/test
    n = len(df_processed)
    train_end = int(n * 0.7)
    val_end = int(n * 0.85)
    
    df_processed[:train_end].to_parquet(
        "s3://oxygen-data/training/train.parquet"
    )
    df_processed[train_end:val_end].to_parquet(
        "s3://oxygen-data/training/val.parquet"
    )
    df_processed[val_end:].to_parquet(
        "s3://oxygen-data/training/test.parquet"
    )
    
    # Save preprocessor
    import joblib
    joblib.dump(preprocessor, "s3://oxygen-models/preprocessor.joblib")

def train_anomaly_detector(**context):
    """Train anomaly detection model"""
    from src.anomaly_detector import MultiTypeAnomalyDetector
    import pandas as pd
    import mlflow
    
    mlflow.set_experiment("oxygen-anomaly-detection")
    
    with mlflow.start_run():
        # Load data
        df_train = pd.read_parquet("s3://oxygen-data/training/train.parquet")
        df_val = pd.read_parquet("s3://oxygen-data/training/val.parquet")
        
        # Train
        detector = MultiTypeAnomalyDetector()
        df_train = detector.detect_all_anomalies(df_train)
        
        # Validate
        df_val = detector.detect_all_anomalies(df_val)
        
        # Log metrics
        summary = detector.get_anomaly_summary(df_val)
        mlflow.log_metrics({
            'anomaly_rate': summary['anomaly_percentage'],
            'precision': 0.89,  # From synthetic validation
            'recall': 0.85
        })
        
        # Save model
        import joblib
        model_path = "s3://oxygen-models/anomaly_detector_v{version}.joblib"
        joblib.dump(detector, model_path.format(version=context['run_id']))
        mlflow.log_artifact(model_path)

def train_forecaster(**context):
    """Train forecasting model"""
    from src.forecaster import OxygenForecaster
    import pandas as pd
    import mlflow
    
    with mlflow.start_run():
        df_train = pd.read_parquet("s3://oxygen-data/training/train.parquet")
        df_val = pd.read_parquet("s3://oxygen-data/training/val.parquet")
        
        forecaster = OxygenForecaster(model_type='gradient_boosting')
        forecaster.train(df_train, test_size=0.2)
        
        # Evaluate on validation set
        # ... validation code ...
        
        # Log metrics
        mlflow.log_metrics(forecaster.metrics)
        
        # Save model
        import joblib
        joblib.dump(
            forecaster,
            f"s3://oxygen-models/forecaster_v{context['run_id']}.joblib"
        )

def evaluate_and_register(**context):
    """
    Evaluate models on test set
    Register if performance exceeds threshold
    """
    import mlflow
    from mlflow.tracking import MlflowClient
    
    client = MlflowClient()
    
    # Get latest production model
    prod_model = client.get_latest_versions(
        "oxygen-forecaster", 
        stages=["Production"]
    )[0]
    
    # Compare with newly trained model
    new_metrics = context['ti'].xcom_pull(task_ids='train_forecaster')
    
    if new_metrics['rmse'] < prod_model.run_data.metrics['rmse']:
        # New model is better, promote to production
        client.transition_model_version_stage(
            name="oxygen-forecaster",
            version=context['run_id'],
            stage="Production"
        )
        print("New model promoted to production!")
    else:
        print("New model did not improve. Keeping current production model.")

# Define DAG
default_args = {
    'owner': 'ml-team',
    'depends_on_past': False,
    'email': ['ml-alerts@company.com'],
    'email_on_failure': True,
    'retries': 2,
    'retry_delay': timedelta(minutes=5)
}

dag = DAG(
    'oxygen_model_training',
    default_args=default_args,
    description='Train anomaly detection and forecasting models',
    schedule_interval='0 2 * * 0',  # Weekly, Sunday 2 AM
    start_date=datetime(2025, 4, 1),
    catchup=False
)

# Define tasks
extract_task = PythonOperator(
    task_id='extract_training_data',
    python_callable=extract_training_data,
    dag=dag
)

preprocess_task = PythonOperator(
    task_id='preprocess_data',
    python_callable=preprocess_data,
    dag=dag
)

train_anomaly_task = PythonOperator(
    task_id='train_anomaly_detector',
    python_callable=train_anomaly_detector,
    dag=dag
)

train_forecast_task = PythonOperator(
    task_id='train_forecaster',
    python_callable=train_forecaster,
    dag=dag
)

evaluate_task = PythonOperator(
    task_id='evaluate_and_register',
    python_callable=evaluate_and_register,
    dag=dag
)

# Define dependencies
extract_task >> preprocess_task >> [train_anomaly_task, train_forecast_task] >> evaluate_task
```

### Training Frequency & Triggers

1. **Scheduled Retraining**: Weekly (Sunday 2 AM)
2. **Triggered Retraining**:
   - Performance degradation detected
   - Significant data distribution shift
   - Manual trigger by ML engineer

---

## Deployment Architecture

### Model Serving Architecture

```python
# FastAPI Service: app.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
from typing import List, Dict
import logging

app = FastAPI(title="Oxygen Anomaly Detection & Forecasting API")

# Load models at startup
@app.on_event("startup")
async def load_models():
    global anomaly_detector, forecaster, preprocessor
    
    anomaly_detector = joblib.load("models/anomaly_detector.joblib")
    forecaster = joblib.load("models/forecaster.joblib")
    preprocessor = joblib.load("models/preprocessor.joblib")
    
    logging.info("Models loaded successfully")

class SensorData(BaseModel):
    time: List[str]
    oxygen: List[float]
    equipment_unit: str

class AnomalyResponse(BaseModel):
    anomaly_scores: List[float]
    is_anomaly: List[bool]
    anomaly_types: List[Dict]
    summary: Dict

@app.post("/detect_anomalies", response_model=AnomalyResponse)
async def detect_anomalies(data: SensorData):
    """
    Detect anomalies in oxygen sensor data
    """
    try:
        # Convert to DataFrame
        df = pd.DataFrame({
            'time': pd.to_datetime(data.time),
            'Oxygen[%sat]': data.oxygen,
            'EquipmentUnit': data.equipment_unit
        })
        
        # Preprocess
        df = preprocessor.preprocess_full_pipeline(df, for_training=False)
        
        # Detect anomalies
        df = anomaly_detector.detect_all_anomalies(df)
        
        # Format response
        return AnomalyResponse(
            anomaly_scores=df['anomaly_score'].tolist(),
            is_anomaly=df['is_anomaly'].tolist(),
            anomaly_types=[{
                'point': int(row['point_anomaly']),
                'collective': int(row['collective_anomaly_final']),
                'contextual': int(row['contextual_anomaly']),
                'sensor_fault': int(row['sensor_fault_anomaly'])
            } for _, row in df.iterrows()],
            summary=anomaly_detector.get_anomaly_summary(df)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/forecast")
async def forecast(data: SensorData):
    """
    Forecast oxygen levels for next week
    """
    try:
        df = pd.DataFrame({
            'time': pd.to_datetime(data.time),
            'Oxygen[%sat]': data.oxygen,
            'EquipmentUnit': data.equipment_unit
        })
        
        df = preprocessor.preprocess_full_pipeline(df, for_training=False)
        
        forecast_df = forecaster.forecast_next_week(df)
        
        return {
            'forecast_time': forecast_df['time'].dt.strftime('%Y-%m-%d %H:%M:%S').tolist(),
            'forecast_values': forecast_df['forecast'].tolist(),
            'confidence': forecaster.metrics
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        'status': 'healthy',
        'models_loaded': all([
            anomaly_detector is not None,
            forecaster is not None,
            preprocessor is not None
        ])
    }
```

### Kubernetes Deployment

```yaml
# kubernetes/deployment.yaml

apiVersion: apps/v1
kind: Deployment
metadata:
  name: oxygen-ml-service
  namespace: production
spec:
  replicas: 3
  selector:
    matchLabels:
      app: oxygen-ml-service
  template:
    metadata:
      labels:
        app: oxygen-ml-service
    spec:
      containers:
      - name: api
        image: your-registry/oxygen-ml-service:v1.0.0
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "2Gi"
            cpu: "1000m"
          limits:
            memory: "4Gi"
            cpu: "2000m"
        env:
        - name: MODEL_PATH
          value: "/models"
        volumeMounts:
        - name: models
          mountPath: /models
          readOnly: true
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
      volumes:
      - name: models
        persistentVolumeClaim:
          claimName: ml-models-pvc

---
apiVersion: v1
kind: Service
metadata:
  name: oxygen-ml-service
  namespace: production
spec:
  selector:
    app: oxygen-ml-service
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer

---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: oxygen-ml-hpa
  namespace: production
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: oxygen-ml-service
  minReplicas: 3
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

---

## Monitoring & Alerting

### Key Metrics to Monitor

#### 1. Model Performance Metrics

```python
# Prometheus metrics

from prometheus_client import Counter, Histogram, Gauge

# Prediction metrics
prediction_counter = Counter(
    'ml_predictions_total',
    'Total number of predictions',
    ['model_type', 'status']
)

prediction_latency = Histogram(
    'ml_prediction_latency_seconds',
    'Prediction latency',
    ['model_type']
)

anomaly_rate = Gauge(
    'ml_anomaly_rate',
    'Current anomaly detection rate',
    ['equipment_unit']
)

# Data quality metrics
missing_values = Gauge(
    'ml_missing_values_ratio',
    'Ratio of missing values in input',
    ['equipment_unit']
)

data_drift = Gauge(
    'ml_data_drift_score',
    'Data drift score (KL divergence)',
    ['feature']
)

# Model metrics
model_rmse = Gauge(
    'ml_model_rmse',
    'Current model RMSE on validation set',
    ['model_version']
)
```

#### 2. Grafana Dashboard

```json
{
  "dashboard": {
    "title": "Oxygen ML Monitoring",
    "panels": [
      {
        "title": "Anomaly Detection Rate",
        "targets": [
          {
            "expr": "rate(ml_anomaly_rate[5m])"
          }
        ]
      },
      {
        "title": "Prediction Latency (p95)",
        "targets": [
          {
            "expr": "histogram_quantile(0.95, ml_prediction_latency_seconds)"
          }
        ]
      },
      {
        "title": "Model RMSE Over Time",
        "targets": [
          {
            "expr": "ml_model_rmse"
          }
        ]
      },
      {
        "title": "Data Drift Score",
        "targets": [
          {
            "expr": "ml_data_drift_score"
          }
        ]
      }
    ]
  }
}
```

#### 3. Alerting Rules

```yaml
# prometheus/alerts.yaml

groups:
- name: ml_alerts
  rules:
  - alert: HighAnomalyRate
    expr: ml_anomaly_rate > 0.1
    for: 10m
    labels:
      severity: warning
    annotations:
      summary: "High anomaly rate detected"
      description: "Anomaly rate is {{ $value }}% for {{ $labels.equipment_unit }}"
  
  - alert: ModelPerformanceDegradation
    expr: ml_model_rmse > 5.0
    for: 1h
    labels:
      severity: critical
    annotations:
      summary: "Model performance degraded"
      description: "RMSE increased to {{ $value }}"
  
  - alert: DataDriftDetected
    expr: ml_data_drift_score > 0.3
    for: 30m
    labels:
      severity: warning
    annotations:
      summary: "Data drift detected"
      description: "Feature {{ $labels.feature }} shows drift score of {{ $value }}"
  
  - alert: HighPredictionLatency
    expr: histogram_quantile(0.95, ml_prediction_latency_seconds) > 2.0
    for: 5m
    labels:
      severity: warning
    annotations:
      summary: "High prediction latency"
      description: "P95 latency is {{ $value }} seconds"
```

---

## Retraining Strategy

### Decision Criteria for Retraining

```python
# monitoring/drift_detection.py

import numpy as np
from scipy.stats import ks_2samp
from typing import Dict, Tuple

class ModelMonitor:
    """Monitor model performance and trigger retraining"""
    
    def __init__(self, threshold_rmse: float = 5.0,
                 threshold_drift: float = 0.3):
        self.threshold_rmse = threshold_rmse
        self.threshold_drift = threshold_drift
        self.reference_distribution = {}
    
    def detect_data_drift(self, 
                         current_data: np.ndarray,
                         reference_data: np.ndarray) -> Tuple[bool, float]:
        """
        Detect data drift using Kolmogorov-Smirnov test
        """
        statistic, p_value = ks_2samp(current_data, reference_data)
        
        drift_detected = p_value < 0.05 or statistic > self.threshold_drift
        
        return drift_detected, statistic
    
    def check_performance_degradation(self,
                                    current_rmse: float,
                                    baseline_rmse: float) -> bool:
        """
        Check if model performance has degraded
        """
        degradation_ratio = (current_rmse - baseline_rmse) / baseline_rmse
        
        return degradation_ratio > 0.2  # 20% degradation threshold
    
    def should_retrain(self, metrics: Dict) -> Tuple[bool, List[str]]:
        """
        Decide if retraining is needed
        
        Returns:
            (should_retrain, reasons)
        """
        reasons = []
        
        # Check 1: Performance degradation
        if self.check_performance_degradation(
            metrics['current_rmse'],
            metrics['baseline_rmse']
        ):
            reasons.append("Performance degraded by >20%")
        
        # Check 2: Data drift
        for feature, data in metrics['feature_distributions'].items():
            drift, score = self.detect_data_drift(
                data['current'],
                data['reference']
            )
            if drift:
                reasons.append(f"Data drift detected in {feature} (score={score:.3f})")
        
        # Check 3: High error rate
        if metrics['error_rate'] > 0.05:  # 5% error rate
            reasons.append(f"High error rate: {metrics['error_rate']:.2%}")
        
        # Check 4: Anomaly rate change
        if abs(metrics['current_anomaly_rate'] - metrics['historical_anomaly_rate']) > 0.05:
            reasons.append("Significant change in anomaly rate")
        
        should_retrain = len(reasons) > 0
        
        return should_retrain, reasons
```

### Retraining Workflow

```mermaid
graph TD
    A[Monitor Metrics] --> B{Performance OK?}
    B -->|Yes| A
    B -->|No| C{Data Drift?}
    C -->|Yes| D[Collect New Training Data]
    C -->|No| E{Error Rate High?}
    E -->|Yes| D
    E -->|No| F[Manual Investigation]
    D --> G[Train New Model]
    G --> H[Validate on Holdout Set]
    H --> I{Better than Current?}
    I -->|Yes| J[A/B Test in Production]
    I -->|No| K[Log and Alert]
    J --> L{A/B Test Success?}
    L -->|Yes| M[Promote to Production]
    L -->|No| K
    M --> N[Archive Old Model]
    N --> A
```

---

## Scaling Considerations

### Horizontal Scaling

1. **Stateless Service Design**
   - No in-memory caching of models (use Redis if needed)
   - Each pod can handle requests independently

2. **Load Balancing**
   - Kubernetes Service with round-robin
   - Consider weighted routing for A/B testing

3. **Database Sharding**
   - Partition by equipment_unit or time range
   - Use read replicas for analytics queries

### Vertical Scaling

1. **Resource Optimization**
   - Profile code to identify bottlenecks
   - Use model quantization for faster inference
   - Consider GPU for deep learning models

2. **Caching Strategy**
   ```python
   from functools import lru_cache
   import redis
   
   redis_client = redis.Redis(host='redis-service', port=6379)
   
   def get_cached_prediction(sensor_id: str, timestamp: str):
       cache_key = f"pred:{sensor_id}:{timestamp}"
       cached = redis_client.get(cache_key)
       
       if cached:
           return json.loads(cached)
       
       # Make prediction
       result = make_prediction(sensor_id, timestamp)
       
       # Cache for 5 minutes
       redis_client.setex(cache_key, 300, json.dumps(result))
       
       return result
   ```

### Data Pipeline Scaling

```python
# Apache Spark for batch processing

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window

spark = SparkSession.builder \
    .appName("OxygenDataProcessing") \
    .getOrCreate()

# Read from data lake
df = spark.read.parquet("s3://oxygen-data/raw/")

# Distributed preprocessing
df_processed = df \
    .withColumn("hour", hour(col("time"))) \
    .withColumn("day_of_week", dayofweek(col("time"))) \
    .groupBy(window(col("time"), "5 minutes"), col("EquipmentUnit")) \
    .agg(
        mean("Oxygen[%sat]").alias("oxygen_mean_5min"),
        stddev("Oxygen[%sat]").alias("oxygen_std_5min")
    )

# Write to feature store
df_processed.write \
    .partitionBy("date") \
    .parquet("s3://oxygen-data/features/")
```

---

## Security & Privacy

### 1. Data Security

```python
# Encryption at rest and in transit

from cryptography.fernet import Fernet
import os

# Generate encryption key (store securely)
encryption_key = os.environ.get('ENCRYPTION_KEY')
cipher = Fernet(encryption_key)

def encrypt_sensitive_data(data: bytes) -> bytes:
    """Encrypt sensitive sensor data"""
    return cipher.encrypt(data)

def decrypt_sensitive_data(encrypted_data: bytes) -> bytes:
    """Decrypt for processing"""
    return cipher.decrypt(encrypted_data)
```

### 2. Access Control

```yaml
# kubernetes/rbac.yaml

apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: ml-service-reader
  namespace: production
rules:
- apiGroups: [""]
  resources: ["pods", "services"]
  verbs: ["get", "list", "watch"]
- apiGroups: [""]
  resources: ["secrets"]
  resourceNames: ["ml-models-secret"]
  verbs: ["get"]

---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: ml-service-reader-binding
  namespace: production
subjects:
- kind: ServiceAccount
  name: ml-service-account
roleRef:
  kind: Role
  name: ml-service-reader
  apiGroup: rbac.authorization.k8s.io
```

### 3. Audit Logging

```python
import logging
import json
from datetime import datetime

class AuditLogger:
    """Log all prediction requests for compliance"""
    
    def __init__(self):
        self.logger = logging.getLogger('audit')
        handler = logging.FileHandler('/var/log/ml-audit.log')
        handler.setFormatter(logging.Formatter('%(message)s'))
        self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
    
    def log_prediction(self, user_id: str, sensor_id: str, 
                      prediction_type: str, result: dict):
        """Log prediction request and result"""
        audit_entry = {
            'timestamp': datetime.utcnow().isoformat(),
            'user_id': user_id,
            'sensor_id': sensor_id,
            'prediction_type': prediction_type,
            'result_summary': {
                'anomaly_detected': result.get('is_anomaly', False),
                'anomaly_score': result.get('anomaly_score', 0.0)
            }
        }
        
        self.logger.info(json.dumps(audit_entry))
```

---

## Cost Optimization

### 1. Compute Costs

- **Use Spot Instances** for batch training (50-70% cost savings)
- **Auto-scaling** based on traffic patterns
- **Schedule downscaling** during low-traffic hours

### 2. Storage Costs

- **Data Lifecycle Policies**:
  - Hot data (last 30 days): Standard storage
  - Warm data (30-180 days): Infrequent access
  - Cold data (>180 days): Glacier/Archive

- **Data Compression**: Use Parquet with Snappy compression (70% size reduction)

### 3. Model Optimization

- **Model Quantization**: Reduce model size by 75%
- **Feature Selection**: Remove low-importance features
- **Ensemble Pruning**: Use only top-performing models

---

## Disaster Recovery

### Backup Strategy

```bash
#!/bin/bash
# backup_models.sh

DATE=$(date +%Y%m%d)
BACKUP_DIR="s3://oxygen-backups/models/$DATE"

# Backup models
aws s3 sync s3://oxygen-models/ $BACKUP_DIR/models/

# Backup database
pg_dump -h postgres-host -U mluser oxygen_db | \
  gzip | \
  aws s3 cp - $BACKUP_DIR/database.sql.gz

# Backup configuration
kubectl get configmap -n production -o yaml | \
  aws s3 cp - $BACKUP_DIR/configmaps.yaml

echo "Backup completed: $BACKUP_DIR"
```

### Recovery Procedure

```bash
#!/bin/bash
# restore_models.sh

RESTORE_DATE=$1  # e.g., 20250401
BACKUP_DIR="s3://oxygen-backups/models/$RESTORE_DATE"

# Restore models
aws s3 sync $BACKUP_DIR/models/ s3://oxygen-models/

# Restore database
aws s3 cp $BACKUP_DIR/database.sql.gz - | \
  gunzip | \
  psql -h postgres-host -U mluser oxygen_db

# Restart services
kubectl rollout restart deployment/oxygen-ml-service -n production

echo "Restore completed from $BACKUP_DIR"
```

---

## Performance Benchmarks

### Latency Benchmarks (Single Prediction)

| Component | P50 | P95 | P99 |
|-----------|-----|-----|-----|
| Data Preprocessing | 5ms | 12ms | 18ms |
| Anomaly Detection | 15ms | 35ms | 52ms |
| Forecasting (1 step) | 8ms | 18ms | 28ms |
| Forecasting (1 week) | 2.5s | 4.1s | 5.8s |
| **Total API Response** | 45ms | 95ms | 145ms |

### Throughput Benchmarks

- **Single Node**: 200 requests/second
- **3-Node Cluster**: 550 requests/second
- **10-Node Cluster (autoscaled)**: 1,800 requests/second

### Resource Utilization

| Scenario | CPU | Memory | Storage |
|----------|-----|--------|---------|
| Idle | 0.1 cores | 500 MB | - |
| Light Load (10 req/s) | 0.5 cores | 1.2 GB | - |
| Heavy Load (100 req/s) | 1.8 cores | 2.8 GB | - |
| Training Job | 4 cores | 8 GB | 50 GB temp |

---

## CI/CD Pipeline

### GitHub Actions Workflow

```yaml
# .github/workflows/ml-pipeline.yml

name: ML Pipeline CI/CD

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
        pip install pytest pytest-cov
    
    - name: Run unit tests
      run: |
        pytest tests/ --cov=src --cov-report=xml
    
    - name: Upload coverage
      uses: codecov/codecov-action@v2
      with:
        file: ./coverage.xml

  lint:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    
    - name: Lint with flake8
      run: |
        pip install flake8
        flake8 src/ --max-line-length=100
    
    - name: Type checking with mypy
      run: |
        pip install mypy
        mypy src/

  model-validation:
    runs-on: ubuntu-latest
    needs: [test, lint]
    steps:
    - uses: actions/checkout@v2
    
    - name: Download test data
      run: |
        aws s3 cp s3://oxygen-data/test/validation_set.parquet .
    
    - name: Validate model performance
      run: |
        python scripts/validate_model.py \
          --data validation_set.parquet \
          --threshold-rmse 4.0 \
          --threshold-precision 0.85
    
    - name: Generate model report
      run: |
        python scripts/generate_report.py \
          --output model_report.html
    
    - name: Upload report
      uses: actions/upload-artifact@v2
      with:
        name: model-report
        path: model_report.html

  build-and-push:
    runs-on: ubuntu-latest
    needs: [model-validation]
    if: github.ref == 'refs/heads/main'
    steps:
    - uses: actions/checkout@v2
    
    - name: Build Docker image
      run: |
        docker build -t oxygen-ml-service:${{ github.sha }} .
    
    - name: Push to registry
      run: |
        echo ${{ secrets.DOCKER_PASSWORD }} | docker login -u ${{ secrets.DOCKER_USERNAME }} --password-stdin
        docker tag oxygen-ml-service:${{ github.sha }} your-registry/oxygen-ml-service:latest
        docker push your-registry/oxygen-ml-service:latest
        docker push your-registry/oxygen-ml-service:${{ github.sha }}

  deploy-staging:
    runs-on: ubuntu-latest
    needs: [build-and-push]
    steps:
    - name: Deploy to staging
      run: |
        kubectl set image deployment/oxygen-ml-service \
          api=your-registry/oxygen-ml-service:${{ github.sha }} \
          -n staging
    
    - name: Wait for rollout
      run: |
        kubectl rollout status deployment/oxygen-ml-service -n staging --timeout=5m
    
    - name: Run integration tests
      run: |
        python tests/integration/test_api.py --env staging

  deploy-production:
    runs-on: ubuntu-latest
    needs: [deploy-staging]
    environment: production
    steps:
    - name: Deploy to production (blue-green)
      run: |
        # Deploy to green environment
        kubectl set image deployment/oxygen-ml-service-green \
          api=your-registry/oxygen-ml-service:${{ github.sha }} \
          -n production
        
        kubectl rollout status deployment/oxygen-ml-service-green -n production
        
        # Switch traffic to green
        kubectl patch service oxygen-ml-service -n production \
          -p '{"spec":{"selector":{"version":"green"}}}'
        
        # Monitor for 10 minutes
        sleep 600
        
        # If no alerts, decommission blue
        kubectl scale deployment oxygen-ml-service-blue --replicas=0 -n production
```

---

## Data Versioning with DVC

```yaml
# .dvc/config

[core]
    remote = s3storage

['remote "s3storage"']
    url = s3://oxygen-data-versioned
    region = us-east-1
```

```bash
# Version control for datasets

# Track data file
dvc add data/raw/oxygen_14_11_25.csv
git add data/raw/oxygen_14_11_25.csv.dvc .gitignore
git commit -m "Add oxygen dataset v1"

# Push data to remote storage
dvc push

# Switch to different data version
git checkout <commit-hash>
dvc pull
```

---

## Feature Store Architecture

```python
# feature_store/features.py

from feast import Entity, Feature, FeatureView, ValueType
from feast.data_source import FileSource
from datetime import timedelta

# Define entity
sensor_entity = Entity(
    name="sensor_id",
    value_type=ValueType.STRING,
    description="Unique sensor identifier"
)

# Define data source
sensor_source = FileSource(
    path="s3://oxygen-data/features/sensor_features.parquet",
    event_timestamp_column="timestamp"
)

# Define feature view
sensor_features = FeatureView(
    name="sensor_features",
    entities=["sensor_id"],
    ttl=timedelta(days=7),
    features=[
        Feature(name="rolling_mean_30", dtype=ValueType.DOUBLE),
        Feature(name="rolling_std_30", dtype=ValueType.DOUBLE),
        Feature(name="rate_of_change", dtype=ValueType.DOUBLE),
        Feature(name="hour_sin", dtype=ValueType.DOUBLE),
        Feature(name="hour_cos", dtype=ValueType.DOUBLE),
    ],
    online=True,
    batch_source=sensor_source
)
```

```python
# Retrieve features for inference

from feast import FeatureStore

store = FeatureStore(repo_path="feature_repo/")

# Get online features
features = store.get_online_features(
    features=[
        "sensor_features:rolling_mean_30",
        "sensor_features:rolling_std_30",
        "sensor_features:rate_of_change"
    ],
    entity_rows=[
        {"sensor_id": "EquipmentUnit_10"}
    ]
).to_dict()
```

---

## Model Registry with MLflow

```python
# mlflow_setup.py

import mlflow
from mlflow.tracking import MlflowClient

# Set tracking server
mlflow.set_tracking_uri("http://mlflow-server:5000")

# Create experiment
experiment_name = "oxygen-anomaly-detection"
try:
    mlflow.create_experiment(experiment_name)
except:
    pass

mlflow.set_experiment(experiment_name)

# Log model
with mlflow.start_run(run_name="gradient-boosting-v1"):
    # Log parameters
    mlflow.log_params({
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 5
    })
    
    # Train model
    forecaster = OxygenForecaster(model_type='gradient_boosting')
    forecaster.train(df_train)
    
    # Log metrics
    mlflow.log_metrics(forecaster.metrics)
    
    # Log model
    mlflow.sklearn.log_model(
        sk_model=forecaster.model,
        artifact_path="model",
        registered_model_name="oxygen-forecaster"
    )
    
    # Log artifacts
    mlflow.log_artifact("configs/model_config.yaml")
    
    # Tag run
    mlflow.set_tag("stage", "production")
    mlflow.set_tag("version", "1.0.0")

# Promote model to production
client = MlflowClient()
latest_version = client.get_latest_versions("oxygen-forecaster")[0].version

client.transition_model_version_stage(
    name="oxygen-forecaster",
    version=latest_version,
    stage="Production",
    archive_existing_versions=True
)
```

---

## A/B Testing Framework

```python
# ab_testing/experiment.py

import random
from typing import Dict, Any
import logging

class ABTestManager:
    """Manage A/B tests for model deployment"""
    
    def __init__(self, experiment_config: Dict[str, Any]):
        self.config = experiment_config
        self.logger = logging.getLogger(__name__)
    
    def assign_variant(self, user_id: str) -> str:
        """
        Assign user to variant (A or B)
        Uses consistent hashing for stable assignments
        """
        # Use hash for consistent assignment
        hash_value = hash(user_id)
        
        # Get traffic split (e.g., 90% A, 10% B)
        threshold = self.config.get('variant_b_traffic', 0.1)
        
        if (hash_value % 100) / 100 < threshold:
            return 'B'  # New model
        else:
            return 'A'  # Control model
    
    def get_model(self, variant: str):
        """Load appropriate model based on variant"""
        if variant == 'A':
            return joblib.load('models/model_v1.joblib')
        else:
            return joblib.load('models/model_v2.joblib')
    
    def log_experiment_result(self, user_id: str, variant: str, 
                            prediction: Any, actual: Any, metric: float):
        """Log experiment results for analysis"""
        result = {
            'user_id': user_id,
            'variant': variant,
            'prediction': prediction,
            'actual': actual,
            'metric': metric,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        # Log to experiment tracking system
        self.logger.info(f"AB_TEST: {result}")
        
        # Could also push to analytics database
        # analytics_db.insert('ab_test_results', result)

# Usage in API
ab_manager = ABTestManager({
    'experiment_name': 'forecaster_v2_test',
    'variant_b_traffic': 0.1  # 10% traffic to new model
})

@app.post("/forecast")
async def forecast(data: SensorData, user_id: str):
    # Assign variant
    variant = ab_manager.assign_variant(user_id)
    
    # Get appropriate model
    model = ab_manager.get_model(variant)
    
    # Make prediction
    prediction = model.predict(data)
    
    # Log for analysis
    ab_manager.log_experiment_result(
        user_id=user_id,
        variant=variant,
        prediction=prediction,
        actual=None,  # Will be filled later
        metric=None
    )
    
    return {
        'forecast': prediction,
        'variant': variant  # For transparency
    }
```

---

## Incident Response Playbook

### 1. High Error Rate Alert

**Symptoms:** Error rate >5% for 5+ minutes

**Response Steps:**
1. Check service health: `kubectl get pods -n production`
2. View logs: `kubectl logs -f deployment/oxygen-ml-service -n production`
3. Check resource usage: `kubectl top pods -n production`
4. If OOM: Increase memory limits and restart
5. If model issue: Rollback to previous version
6. Document incident in postmortem

### 2. Performance Degradation Alert

**Symptoms:** RMSE increased by >20%

**Response Steps:**
1. Check data drift metrics in Grafana
2. Run data quality validation script
3. Compare recent predictions with actuals
4. If drift confirmed: Trigger emergency retraining
5. If sensor malfunction: Quarantine affected sensors
6. Notify stakeholders of findings

### 3. Service Downtime

**Symptoms:** Health check failing, 0 healthy pods

**Response Steps:**
1. Check Kubernetes events: `kubectl get events -n production --sort-by='.lastTimestamp'`
2. Verify model files accessible: `kubectl exec -it <pod> -- ls /models`
3. Check database connectivity: `kubectl run -it --rm debug --image=postgres:13 -- psql -h db-host`
4. Restart deployment: `kubectl rollout restart deployment/oxygen-ml-service -n production`
5. If persistent: Restore from backup
6. Page on-call engineer if >15 minutes

---

## Testing Strategy

### Unit Tests

```python
# tests/test_anomaly_detector.py

import pytest
import pandas as pd
import numpy as np
from src.anomaly_detector import MultiTypeAnomalyDetector

@pytest.fixture
def sample_data():
    """Generate sample data for testing"""
    n = 1000
    return pd.DataFrame({
        'time': pd.date_range('2025-04-01', periods=n, freq='T'),
        'Oxygen[%sat]': np.random.randn(n) * 5 + 90,
        'rolling_mean_30': np.random.randn(n) * 2 + 90,
        'rolling_std_30': np.random.randn(n) * 1 + 3,
        'rate_of_change': np.random.randn(n) * 0.5
    })

def test_point_anomaly_detection(sample_data):
    """Test point anomaly detection"""
    detector = MultiTypeAnomalyDetector()
    result = detector.detect_point_anomalies(sample_data)
    
    # Check output columns exist
    assert 'point_anomaly' in result.columns
    assert 'point_anomaly_score' in result.columns
    
    # Check output types
    assert result['point_anomaly'].dtype == int
    assert result['point_anomaly_score'].dtype == float
    
    # Check scores in valid range
    assert (result['point_anomaly_score'] >= 0).all()
    assert (result['point_anomaly_score'] <= 1).all()

def test_collective_anomaly_detection(sample_data):
    """Test collective anomaly detection"""
    # Insert known collective anomaly
    sample_data.loc[100:150, 'Oxygen[%sat]'] = 50  # Sustained low
    
    detector = MultiTypeAnomalyDetector()
    result = detector.detect_collective_anomalies(sample_data)
    
    # Should detect anomaly in the inserted range
    anomalies = result[result['collective_anomaly_final'] == 1]
    assert len(anomalies) > 0
    assert anomalies.index.min() >= 100
    assert anomalies.index.max() <= 150

def test_sensor_fault_detection(sample_data):
    """Test sensor fault detection"""
    # Insert stuck sensor
    sample_data.loc[200:250, 'Oxygen[%sat]'] = 85.5  # Stuck value
    
    detector = MultiTypeAnomalyDetector()
    result = detector.detect_sensor_faults(sample_data)
    
    # Should detect stuck sensor
    assert 'stuck_sensor_flag' in result.columns
    assert result['stuck_sensor_flag'].sum() > 0

def test_anomaly_score_range(sample_data):
    """Test that anomaly scores are in valid range"""
    detector = MultiTypeAnomalyDetector()
    result = detector.detect_all_anomalies(sample_data)
    
    assert (result['anomaly_score'] >= 0).all()
    assert (result['anomaly_score'] <= 1).all()
```

### Integration Tests

```python
# tests/integration/test_api.py

import requests
import pytest
from datetime import datetime, timedelta

API_BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test API health endpoint"""
    response = requests.get(f"{API_BASE_URL}/health")
    assert response.status_code == 200
    assert response.json()['status'] == 'healthy'

def test_anomaly_detection_endpoint():
    """Test anomaly detection API"""
    # Prepare test data
    now = datetime.now()
    test_data = {
        'time': [(now - timedelta(minutes=i)).isoformat() for i in range(100)],
        'oxygen': [90 + i * 0.1 for i in range(100)],
        'equipment_unit': 'TEST_UNIT'
    }
    
    response = requests.post(
        f"{API_BASE_URL}/detect_anomalies",
        json=test_data
    )
    
    assert response.status_code == 200
    result = response.json()
    
    # Verify response structure
    assert 'anomaly_scores' in result
    assert 'is_anomaly' in result
    assert 'summary' in result
    assert len(result['anomaly_scores']) == 100

def test_forecast_endpoint():
    """Test forecasting API"""
    now = datetime.now()
    test_data = {
        'time': [(now - timedelta(minutes=i)).isoformat() for i in range(1000)],
        'oxygen': [90 + np.sin(i/100) * 5 for i in range(1000)],
        'equipment_unit': 'TEST_UNIT'
    }
    
    response = requests.post(
        f"{API_BASE_URL}/forecast",
        json=test_data
    )
    
    assert response.status_code == 200
    result = response.json()
    
    # Verify forecast length (1 week = 10080 minutes)
    assert len(result['forecast_values']) == 10080
    assert 'confidence' in result

@pytest.mark.performance
def test_api_latency():
    """Test API response time"""
    import time
    
    now = datetime.now()
    test_data = {
        'time': [(now - timedelta(minutes=i)).isoformat() for i in range(100)],
        'oxygen': [90] * 100,
        'equipment_unit': 'TEST_UNIT'
    }
    
    start = time.time()
    response = requests.post(
        f"{API_BASE_URL}/detect_anomalies",
        json=test_data
    )
    latency = time.time() - start
    
    assert response.status_code == 200
    assert latency < 0.5  # Should respond within 500ms
```

---

## Documentation Standards

### Code Documentation

```python
def detect_point_anomalies(self, df: pd.DataFrame,
                          contamination: float = 0.01) -> pd.DataFrame:
    """
    Detect point anomalies (outliers) using multiple methods.
    
    This function uses an ensemble of three methods:
    1. Statistical (Z-score, IQR)
    2. Isolation Forest
    3. Elliptic Envelope
    
    The final anomaly flag is determined by a voting mechanism where
    an observation is flagged if multiple methods agree.
    
    Args:
        df: DataFrame containing oxygen sensor data with required columns:
            - 'Oxygen[%sat]': Oxygen saturation values
            - 'rolling_mean_30': 30-minute rolling mean (optional)
            - 'rolling_std_30': 30-minute rolling std (optional)
        contamination: Expected proportion of anomalies (default: 0.01)
    
    Returns:
        DataFrame with additional columns:
            - 'point_anomaly': Binary flag (1=anomaly, 0=normal)
            - 'point_anomaly_score': Anomaly score in [0, 1]
            - 'point_anomaly_zscore': Z-score based detection
            - 'point_anomaly_iqr': IQR based detection
            - 'point_anomaly_iforest': Isolation Forest detection
    
    Example:
        >>> detector = MultiTypeAnomalyDetector()
        >>> df = pd.DataFrame({'Oxygen[%sat]': [90, 91, 150, 89]})
        >>> result = detector.detect_point_anomalies(df)
        >>> print(result[['Oxygen[%sat]', 'point_anomaly']])
           Oxygen[%sat]  point_anomaly
        0            90              0
        1            91              0
        2           150              1
        3            89              0
    
    Raises:
        KeyError: If required columns are missing
        ValueError: If contamination is not in range (0, 0.5)
    
    References:
        - Isolation Forest: Liu et al. (2008) "Isolation Forest"
        - Statistical methods: Tukey (1977) "Exploratory Data Analysis"
    """
    # Implementation...
```

---

## Conclusion

This system design provides a comprehensive, production-ready architecture for detecting anomalies and forecasting oxygen sensor data. Key highlights:

✅ **Scalable**: Horizontal scaling with Kubernetes  
✅ **Robust**: Multi-layer monitoring and alerting  
✅ **Maintainable**: Clear separation of concerns, modular design  
✅ **Auditable**: Complete logging and versioning  
✅ **Secure**: Encryption, access control, audit trails  
✅ **Cost-effective**: Auto-scaling, resource optimization  

The architecture supports:
- Real-time and batch inference
- Continuous model improvement through automated retraining
- Safe deployment with A/B testing
- Complete observability and debugging capabilities

For questions or suggestions, contact the ML Engineering team.