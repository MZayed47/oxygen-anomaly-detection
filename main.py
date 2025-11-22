"""
Main execution script for the entire pipeline
Runs data loading, preprocessing, anomaly detection, and forecasting
"""

import argparse
import logging
import sys
from pathlib import Path
import pandas as pd
import joblib
from datetime import datetime

from src.data_loader import OxygenDataLoader
from src.preprocessing import OxygenDataPreprocessor
from src.anomaly_detector import MultiTypeAnomalyDetector
from src.forecaster import OxygenForecaster
from src.synthetic_data import SyntheticAnomalyGenerator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Oxygen Sensor Anomaly Detection & Forecasting Pipeline'
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['full', 'train', 'predict', 'synthetic'],
        default='full',
        help='Execution mode'
    )
    
    parser.add_argument(
        '--data-path',
        type=str,
        default='data/raw/oxygen_14_11_25.csv',
        help='Path to input data CSV file'
    )
    
    parser.add_argument(
        '--start-date',
        type=str,
        default='2025-04-01',
        help='Start date for data loading (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--end-date',
        type=str,
        default='2025-04-07',
        help='End date for data loading (YYYY-MM-DD)'
    )
    
    parser.add_argument(
        '--sample-size',
        type=int,
        default=None,
        help='Sample size for quick testing (optional)'
    )
    
    parser.add_argument(
        '--model-type',
        type=str,
        choices=['gradient_boosting', 'random_forest', 'prophet'],
        default='gradient_boosting',
        help='Forecasting model type'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='data/processed',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--save-models',
        action='store_true',
        help='Save trained models'
    )
    
    return parser.parse_args()


def load_data(args):
    """Load data based on arguments"""
    logger.info("=" * 60)
    logger.info("STEP 1: DATA LOADING")
    logger.info("=" * 60)
    
    loader = OxygenDataLoader(args.data_path)
    
    if args.sample_size:
        logger.info(f"Loading sample of {args.sample_size} rows...")
        df = loader.load_sample(n_rows=args.sample_size)
    else:
        logger.info(f"Loading data from {args.start_date} to {args.end_date}...")
        df = loader.load_by_time_window(
            start_date=args.start_date,
            end_date=args.end_date
        )
    
    logger.info(f"✓ Loaded {len(df)} records")
    logger.info(f"  Date range: {df['time'].min()} to {df['time'].max()}")
    logger.info(f"  Missing values: {df['Oxygen[%sat]'].isna().sum()} ({df['Oxygen[%sat]'].isna().mean()*100:.1f}%)")
    
    return df


def preprocess_data(df):
    """Preprocess data"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 2: DATA PREPROCESSING")
    logger.info("=" * 60)
    
    preprocessor = OxygenDataPreprocessor()
    df_processed = preprocessor.preprocess_full_pipeline(df, for_training=True)
    
    logger.info(f"✓ Preprocessing complete")
    logger.info(f"  Output shape: {df_processed.shape}")
    logger.info(f"  Features created: {len(df_processed.columns)}")
    
    return df_processed, preprocessor


def detect_anomalies(df):
    """Detect anomalies"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 3: ANOMALY DETECTION")
    logger.info("=" * 60)
    
    detector = MultiTypeAnomalyDetector()
    df_anomalies = detector.detect_all_anomalies(df)
    
    summary = detector.get_anomaly_summary(df_anomalies)
    
    logger.info("✓ Anomaly detection complete")
    logger.info(f"  Total anomalies: {summary['total_anomalies']} ({summary['anomaly_percentage']:.2f}%)")
    logger.info(f"  By type:")
    for anomaly_type, count in summary['by_type'].items():
        logger.info(f"    - {anomaly_type}: {count}")
    logger.info(f"  By severity:")
    for severity, count in summary['by_severity'].items():
        logger.info(f"    - {severity}: {count}")
    
    return df_anomalies, detector, summary


def train_forecaster(df, model_type='gradient_boosting'):
    """Train forecasting model"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 4: FORECASTING MODEL TRAINING")
    logger.info("=" * 60)
    
    forecaster = OxygenForecaster(model_type=model_type)
    forecaster.train(df, test_size=0.2)
    
    logger.info("✓ Model training complete")
    logger.info(f"  Model type: {model_type}")
    logger.info(f"  Performance metrics:")
    for metric, value in forecaster.metrics.items():
        logger.info(f"    - {metric.upper()}: {value:.4f}")
    
    # Feature importance
    if model_type in ['gradient_boosting', 'random_forest']:
        importance = forecaster.get_feature_importance()
        logger.info(f"  Top 5 important features:")
        for _, row in importance.head(5).iterrows():
            logger.info(f"    - {row['feature']}: {row['importance']:.4f}")
    
    return forecaster


def generate_forecast(forecaster, df):
    """Generate 1-week forecast"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: GENERATING 1-WEEK FORECAST")
    logger.info("=" * 60)
    
    forecast_df = forecaster.forecast_next_week(df)
    
    logger.info("✓ Forecast generation complete")
    logger.info(f"  Forecast length: {len(forecast_df)} minutes (7 days)")
    logger.info(f"  Forecast range: {forecast_df['time'].min()} to {forecast_df['time'].max()}")
    logger.info(f"  Mean forecast: {forecast_df['forecast'].mean():.2f} %sat")
    logger.info(f"  Std forecast: {forecast_df['forecast'].std():.2f} %sat")
    
    return forecast_df


def save_results(df_anomalies, forecast_df, summary, output_dir, args):
    """Save all results"""
    logger.info("\n" + "=" * 60)
    logger.info("STEP 6: SAVING RESULTS")
    logger.info("=" * 60)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save anomaly results
    anomaly_file = output_path / 'anomalies_detected.csv'
    df_anomalies.to_csv(anomaly_file, index=False)
    logger.info(f"✓ Saved anomaly results to {anomaly_file}")
    
    # Save forecast
    forecast_file = output_path / 'forecast_next_week.csv'
    forecast_df.to_csv(forecast_file, index=False)
    logger.info(f"✓ Saved forecast to {forecast_file}")
    
    # Save summary as JSON
    import json
    summary_file = output_path / 'anomaly_summary.json'
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    logger.info(f"✓ Saved summary to {summary_file}")
    
    # Generate report
    generate_report(df_anomalies, forecast_df, summary, output_path)
    
    logger.info(f"\n✓ All results saved to {output_path}/")


def save_models(detector, forecaster, preprocessor, output_dir):
    """Save trained models"""
    logger.info("\n" + "=" * 60)
    logger.info("SAVING MODELS")
    logger.info("=" * 60)
    
    models_path = Path('models')
    models_path.mkdir(exist_ok=True)
    
    # Save anomaly detector
    detector_file = models_path / 'anomaly_detector.joblib'
    joblib.dump(detector, detector_file)
    logger.info(f"✓ Saved anomaly detector to {detector_file}")
    
    # Save forecaster
    forecaster_file = models_path / f'forecaster_{forecaster.model_type}.joblib'
    joblib.dump(forecaster, forecaster_file)
    logger.info(f"✓ Saved forecaster to {forecaster_file}")
    
    # Save preprocessor
    preprocessor_file = models_path / 'preprocessor.joblib'
    joblib.dump(preprocessor, preprocessor_file)
    logger.info(f"✓ Saved preprocessor to {preprocessor_file}")


def generate_report(df_anomalies, forecast_df, summary, output_dir):
    """Generate HTML report"""
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Oxygen Sensor Analysis Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            h1 {{ color: #2c3e50; }}
            h2 {{ color: #34495e; margin-top: 30px; }}
            .metric {{ background: #ecf0f1; padding: 15px; margin: 10px 0; border-radius: 5px; }}
            .metric-value {{ font-size: 24px; font-weight: bold; color: #e74c3c; }}
            table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
            th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
            th {{ background-color: #3498db; color: white; }}
            tr:nth-child(even) {{ background-color: #f2f2f2; }}
        </style>
    </head>
    <body>
        <h1>🔬 Oxygen Sensor Analysis Report</h1>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <h2>📊 Summary Statistics</h2>
        <div class="metric">
            <strong>Total Records Analyzed:</strong> 
            <span class="metric-value">{summary['total_records']:,}</span>
        </div>
        <div class="metric">
            <strong>Anomalies Detected:</strong> 
            <span class="metric-value">{summary['total_anomalies']:,}</span>
            ({summary['anomaly_percentage']:.2f}%)
        </div>
        
        <h2>🔍 Anomaly Breakdown</h2>
        <table>
            <tr>
                <th>Anomaly Type</th>
                <th>Count</th>
                <th>Percentage</th>
            </tr>
            <tr>
                <td>Point Anomalies</td>
                <td>{summary['by_type']['point']:,}</td>
                <td>{summary['by_type']['point']/summary['total_records']*100:.2f}%</td>
            </tr>
            <tr>
                <td>Collective Anomalies</td>
                <td>{summary['by_type']['collective']:,}</td>
                <td>{summary['by_type']['collective']/summary['total_records']*100:.2f}%</td>
            </tr>
            <tr>
                <td>Contextual Anomalies</td>
                <td>{summary['by_type']['contextual']:,}</td>
                <td>{summary['by_type']['contextual']/summary['total_records']*100:.2f}%</td>
            </tr>
            <tr>
                <td>Sensor Faults</td>
                <td>{summary['by_type']['sensor_fault']:,}</td>
                <td>{summary['by_type']['sensor_fault']/summary['total_records']*100:.2f}%</td>
            </tr>
        </table>
        
        <h2>⚠️ Severity Distribution</h2>
        <table>
            <tr>
                <th>Severity Level</th>
                <th>Count</th>
            </tr>
            <tr>
                <td>Low</td>
                <td>{summary['by_severity']['low']:,}</td>
            </tr>
            <tr>
                <td>Medium</td>
                <td>{summary['by_severity']['medium']:,}</td>
            </tr>
            <tr>
                <td>High</td>
                <td>{summary['by_severity']['high']:,}</td>
            </tr>
        </table>
        
        <h2>📈 Forecast Information</h2>
        <div class="metric">
            <strong>Forecast Duration:</strong> 7 days (10,080 minutes)
        </div>
        <div class="metric">
            <strong>Mean Forecast Value:</strong> {forecast_df['forecast'].mean():.2f} %sat
        </div>
        <div class="metric">
            <strong>Forecast Range:</strong> {forecast_df['forecast'].min():.2f} - {forecast_df['forecast'].max():.2f} %sat
        </div>
        
        <h2>📁 Output Files</h2>
        <ul>
            <li><strong>anomalies_detected.csv</strong> - Complete anomaly detection results</li>
            <li><strong>forecast_next_week.csv</strong> - 1-week forecast</li>
            <li><strong>anomaly_summary.json</strong> - Summary statistics in JSON format</li>
        </ul>
        
        <hr>
        <p><em>Generated by Oxygen Sensor Anomaly Detection & Forecasting System</em></p>
    </body>
    </html>
    """
    
    report_file = output_dir / 'analysis_report.html'
    with open(report_file, 'w') as f:
        f.write(html_content)
    
    logger.info(f"✓ Generated HTML report: {report_file}")


def run_synthetic_mode():
    """Generate and test with synthetic data"""
    logger.info("=" * 60)
    logger.info("SYNTHETIC DATA MODE")
    logger.info("=" * 60)
    
    # Generate synthetic data
    generator = SyntheticAnomalyGenerator(
        start_date='2025-04-01',
        duration_days=7
    )
    df = generator.generate_complete_dataset()
    
    logger.info(f"✓ Generated {len(df)} synthetic records with known anomalies")
    
    # Save synthetic data
    synthetic_path = Path('data/synthetic')
    synthetic_path.mkdir(parents=True, exist_ok=True)
    df.to_csv(synthetic_path / 'synthetic_anomalies.csv', index=False)
    logger.info(f"✓ Saved to {synthetic_path / 'synthetic_anomalies.csv'}")
    
    # Test detection accuracy
    preprocessor = OxygenDataPreprocessor()
    df_processed = preprocessor.preprocess_full_pipeline(df, for_training=True)
    
    detector = MultiTypeAnomalyDetector()
    df_results = detector.detect_all_anomalies(df_processed)
    
    # Calculate accuracy (where we have ground truth)
    from sklearn.metrics import classification_report, confusion_matrix
    
    true_labels = df['true_label'] > 0  # Binary: anomaly or not
    pred_labels = df_results['is_anomaly'] == 1
    
    # Align indices
    common_idx = true_labels.index.intersection(pred_labels.index)
    true_labels = true_labels.loc[common_idx]
    pred_labels = pred_labels.loc[common_idx]
    
    logger.info("\n" + "=" * 60)
    logger.info("VALIDATION RESULTS ON SYNTHETIC DATA")
    logger.info("=" * 60)
    logger.info("\nClassification Report:")
    logger.info("\n" + classification_report(true_labels, pred_labels))
    
    logger.info("\nConfusion Matrix:")
    logger.info(confusion_matrix(true_labels, pred_labels))
    
    return df_results


def main():
    """Main execution function"""
    args = parse_arguments()
    
    logger.info("\n" + "=" * 80)
    logger.info("OXYGEN SENSOR ANOMALY DETECTION & FORECASTING PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80 + "\n")
    
    try:
        if args.mode == 'synthetic':
            run_synthetic_mode()
            
        elif args.mode == 'full':
            # Full pipeline
            df = load_data(args)
            df_processed, preprocessor = preprocess_data(df)
            df_anomalies, detector, summary = detect_anomalies(df_processed)
            forecaster = train_forecaster(df_processed, args.model_type)
            forecast_df = generate_forecast(forecaster, df_processed)
            save_results(df_anomalies, forecast_df, summary, args.output_dir, args)
            
            if args.save_models:
                save_models(detector, forecaster, preprocessor, args.output_dir)
        
        elif args.mode == 'train':
            # Training only
            df = load_data(args)
            df_processed, preprocessor = preprocess_data(df)
            detector = MultiTypeAnomalyDetector()
            forecaster = train_forecaster(df_processed, args.model_type)
            save_models(detector, forecaster, preprocessor, args.output_dir)
        
        elif args.mode == 'predict':
            # Prediction only (load existing models)
            logger.info("Loading pre-trained models...")
            detector = joblib.load('models/anomaly_detector.joblib')
            forecaster = joblib.load(f'models/forecaster_{args.model_type}.joblib')
            preprocessor = joblib.load('models/preprocessor.joblib')
            
            df = load_data(args)
            df_processed = preprocessor.preprocess_full_pipeline(df, for_training=False)
            df_anomalies = detector.detect_all_anomalies(df_processed)
            forecast_df = forecaster.forecast_next_week(df_processed)
            summary = detector.get_anomaly_summary(df_anomalies)
            save_results(df_anomalies, forecast_df, summary, args.output_dir, args)
        
        logger.info("\n" + "=" * 80)
        logger.info("✓ PIPELINE COMPLETED SUCCESSFULLY!")
        logger.info(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info("=" * 80 + "\n")
        
    except Exception as e:
        logger.error(f"\n❌ PIPELINE FAILED: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
