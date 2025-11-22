#!/bin/bash

# Oxygen Sensor Anomaly Detection - Setup and Test Script
# This script sets up the environment and runs tests

set -e  # Exit on error

echo "=================================="
echo "Setup and Test Script"
echo "=================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}ℹ $1${NC}"
}

# Step 1: Check Python version
echo "Step 1: Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
REQUIRED_VERSION="3.8.0"

if python3 -c "import sys; exit(0 if sys.version_info >= (3,8) else 1)"; then
    print_success "Python $PYTHON_VERSION detected (>= 3.8)"
else
    print_error "Python 3.8+ required. Found: $PYTHON_VERSION"
    exit 1
fi

# Step 2: Create directory structure
echo ""
echo "Step 2: Creating directory structure..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/synthetic
mkdir -p models
mkdir -p notebooks
mkdir -p visualizations
mkdir -p logs
mkdir -p tests
print_success "Directory structure created"

# Step 3: Create virtual environment
echo ""
echo "Step 3: Setting up virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    print_success "Virtual environment created"
else
    print_info "Virtual environment already exists"
fi

# Activate virtual environment
source venv/bin/activate
print_success "Virtual environment activated"

# Step 4: Upgrade pip
echo ""
echo "Step 4: Upgrading pip..."
pip install --upgrade pip > /dev/null 2>&1
print_success "Pip upgraded"

# Step 5: Install dependencies
echo ""
echo "Step 5: Installing dependencies..."
print_info "This may take a few minutes..."

# Check if requirements.txt exists
if [ ! -f "requirements.txt" ]; then
    echo "Creating requirements.txt..."
    cat > requirements.txt << EOF
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
scipy>=1.11.0
matplotlib>=3.7.0
seaborn>=0.12.0
statsmodels>=0.14.0
joblib>=1.3.0
tqdm>=4.65.0
pytest>=7.4.0
EOF
fi

pip install -r requirements.txt > /dev/null 2>&1
print_success "Dependencies installed"

# Step 6: Run tests
echo ""
echo "Step 6: Running basic tests..."

# Create a simple test
cat > tests/test_basic.py << 'EOF'
import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_imports():
    """Test that all required modules can be imported"""
    try:
        from src.data_loader import OxygenDataLoader
        from src.preprocessing import OxygenDataPreprocessor
        from src.anomaly_detector import MultiTypeAnomalyDetector
        from src.forecaster import OxygenForecaster
        assert True
    except ImportError as e:
        pytest.fail(f"Import error: {e}")

def test_data_loader():
    """Test data loader with mock data"""
    # Create mock CSV
    test_file = Path('tests/test_data.csv')
    test_file.parent.mkdir(exist_ok=True)
    
    df = pd.DataFrame({
        'time': pd.date_range('2025-04-01', periods=1000, freq='T'),
        'Oxygen[%sat]': np.random.randn(1000) * 5 + 90,
        'EquipmentUnit': 'TEST',
        'SubUnit': 'TEST',
        'System': 'TEST',
        'Unit': 'TEST'
    })
    df.to_csv(test_file, index=False)
    
    from src.data_loader import OxygenDataLoader
    loader = OxygenDataLoader(str(test_file))
    
    # Test sample loading
    sample = loader.load_sample(n_rows=100)
    assert len(sample) <= 100
    assert 'Oxygen[%sat]' in sample.columns
    
    # Cleanup
    test_file.unlink()

def test_preprocessing():
    """Test preprocessing pipeline"""
    from src.preprocessing import OxygenDataPreprocessor
    
    df = pd.DataFrame({
        'time': pd.date_range('2025-04-01', periods=1000, freq='T'),
        'Oxygen[%sat]': np.random.randn(1000) * 5 + 90,
    })
    
    preprocessor = OxygenDataPreprocessor()
    df_processed = preprocessor.preprocess_full_pipeline(df)
    
    assert len(df_processed) > 0
    assert 'hour' in df_processed.columns
    assert 'rolling_mean_30' in df_processed.columns

def test_anomaly_detector():
    """Test anomaly detection"""
    from src.anomaly_detector import MultiTypeAnomalyDetector
    
    df = pd.DataFrame({
        'time': pd.date_range('2025-04-01', periods=1000, freq='T'),
        'Oxygen[%sat]': np.random.randn(1000) * 5 + 90,
        'rolling_mean_30': np.random.randn(1000) * 2 + 90,
        'rolling_std_30': np.abs(np.random.randn(1000)) + 2,
        'rate_of_change': np.random.randn(1000) * 0.5
    })
    
    detector = MultiTypeAnomalyDetector()
    result = detector.detect_point_anomalies(df)
    
    assert 'point_anomaly' in result.columns
    assert 'anomaly_score' not in result.columns or (result['point_anomaly_score'] >= 0).all()

if __name__ == '__main__':
    pytest.main([__file__, '-v'])
EOF

# Run pytest
python -m pytest tests/test_basic.py -v
if [ $? -eq 0 ]; then
    print_success "All tests passed"
else
    print_error "Some tests failed"
fi

# Step 7: Generate synthetic data and test full pipeline
echo ""
echo "Step 7: Testing with synthetic data..."
python main.py --mode synthetic > logs/synthetic_test.log 2>&1
if [ $? -eq 0 ]; then
    print_success "Synthetic data test completed"
    print_info "Check logs/synthetic_test.log for details"
else
    print_error "Synthetic data test failed"
    print_info "Check logs/synthetic_test.log for errors"
fi

# Step 8: Create example configuration file
echo ""
echo "Step 8: Creating configuration file..."
cat > config.yaml << EOF
# Oxygen Sensor Anomaly Detection Configuration

# Data Loading
data:
  chunk_size: 100000
  default_date_range_days: 7

# Preprocessing
preprocessing:
  missing_value_strategy: 'interpolate'  # interpolate, forward_fill, drop
  lag_features: [1, 5, 10, 30, 60]
  rolling_windows: [5, 15, 30, 60]

# Anomaly Detection
anomaly_detection:
  point_contamination: 0.01
  collective_window: 60
  collective_threshold: 2.0
  stuck_sensor_threshold: 10

# Forecasting
forecasting:
  default_model: 'gradient_boosting'
  test_size: 0.2
  forecast_horizon_minutes: 10080  # 1 week

# Model Parameters
models:
  gradient_boosting:
    n_estimators: 100
    learning_rate: 0.1
    max_depth: 5
  random_forest:
    n_estimators: 100
    max_depth: 10

# Output
output:
  save_models: true
  generate_visualizations: true
  create_report: true
EOF
print_success "Configuration file created (config.yaml)"

# Step 9: Create .gitignore
echo ""
echo "Step 9: Creating .gitignore..."
cat > .gitignore << EOF
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
ENV/

# Data
data/raw/*.csv
data/processed/*.csv
data/synthetic/*.csv
*.parquet

# Models
models/*.joblib
models/*.pkl
models/*.h5

# Logs
logs/
*.log

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db

# Jupyter
.ipynb_checkpoints/
*.ipynb

# Distribution
dist/
build/
*.egg-info/
EOF
print_success ".gitignore created"

# Step 10: Summary and next steps
echo ""
echo "=================================="
echo "Setup Complete! ✓"
echo "=================================="
echo ""
echo "Next steps:"
echo "1. Place your CSV file in data/raw/"
echo "2. Run: python main.py --mode full --sample-size 50000"
echo "3. View results in data/processed/"
echo "4. Generate visualizations: python src/visualization.py"
echo ""
echo "Quick commands:"
echo "  - Test with synthetic data:  python main.py --mode synthetic"
echo "  - Process sample:            python main.py --sample-size 10000"
echo "  - Process time window:       python main.py --start-date 2025-04-01 --end-date 2025-04-03"
echo "  - View help:                 python main.py --help"
echo ""
echo "Documentation:"
echo "  - Quick start: QUICKSTART.md"
echo "  - Full README: README.md"
echo "  - System design: SYSTEM_DESIGN.md"
echo ""
print_success "Environment ready for use!"
