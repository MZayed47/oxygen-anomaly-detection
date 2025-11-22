"""
Efficient Data Loader for Large CSV Files
Handles chunked loading and time-based filtering
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OxygenDataLoader:
    """Efficient loader for large oxygen sensor data"""
    
    def __init__(self, file_path: str, chunk_size: int = 100000):
        self.file_path = Path(file_path)
        self.chunk_size = chunk_size
        
    def load_by_chunks(self, 
                       date_range: Optional[Tuple[str, str]] = None,
                       equipment_filter: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Load data in chunks with optional filtering
        
        Args:
            date_range: Tuple of (start_date, end_date) in 'YYYY-MM-DD' format
            equipment_filter: List of equipment units to filter
            
        Returns:
            Filtered DataFrame
        """
        chunks = []
        total_rows = 0
        
        logger.info(f"Loading data from {self.file_path}")
        
        # Read in chunks
        for chunk in tqdm(pd.read_csv(self.file_path, 
                                      chunksize=self.chunk_size)):
            
            # Convert time to datetime first
            chunk['time'] = pd.to_datetime(chunk['time'], format='mixed', errors='coerce')
            
            # Apply filters
            if date_range:
                start, end = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
                chunk = chunk[(chunk['time'] >= start) & (chunk['time'] <= end)]
            
            if equipment_filter:
                chunk = chunk[chunk['EquipmentUnit'].isin(equipment_filter)]
            
            if len(chunk) > 0:
                chunks.append(chunk)
                total_rows += len(chunk)
        
        logger.info(f"Loaded {total_rows} rows")
        return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    
    def load_sample(self, n_rows: int = 100000, random_state: int = 42) -> pd.DataFrame:
        """
        Load a random sample of data for quick exploration
        """
        logger.info(f"Loading sample of {n_rows} rows")
        
        # Set random seed for reproducibility
        np.random.seed(random_state)
        
        # Get total rows (approximate)
        total_rows = sum(1 for _ in open(self.file_path)) - 1
        skip_prob = 1 - (n_rows / total_rows)
        
        df = pd.read_csv(
            self.file_path,
            skiprows=lambda i: i > 0 and np.random.random() > (1 - skip_prob)
        ).head(n_rows)
        
        # Ensure time column is datetime with mixed format handling
        df['time'] = pd.to_datetime(df['time'], format='mixed', errors='coerce')
        
        return df
    
    def load_by_time_window(self, 
                           start_date: str, 
                           end_date: str,
                           equipment_unit: Optional[str] = None) -> pd.DataFrame:
        """
        Load data for a specific time window
        More efficient than loading all data
        """
        return self.load_by_chunks(
            date_range=(start_date, end_date),
            equipment_filter=[equipment_unit] if equipment_unit else None
        )
    
    def get_data_info(self) -> dict:
        """
        Get basic information about the dataset without loading it all
        """
        # Read first chunk to get column info
        first_chunk = pd.read_csv(self.file_path, nrows=1000, parse_dates=['time'])
        
        info = {
            'columns': list(first_chunk.columns),
            'dtypes': first_chunk.dtypes.to_dict(),
            'file_size_mb': self.file_path.stat().st_size / (1024 * 1024),
            'sample_dates': {
                'min': first_chunk['time'].min(),
                'max': first_chunk['time'].max()
            }
        }
        
        return info
    
    def load_by_equipment_sequential(self, 
                                    equipment_unit: str,
                                    start_date: Optional[str] = None,
                                    end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Load data for a specific equipment unit
        Useful for model training on individual sensors
        """
        chunks = []
        
        for chunk in pd.read_csv(self.file_path, 
                                chunksize=self.chunk_size,
                                parse_dates=['time']):
            
            # Filter by equipment
            filtered = chunk[chunk['EquipmentUnit'] == equipment_unit]
            
            # Filter by date if provided
            if start_date and end_date:
                start = pd.to_datetime(start_date)
                end = pd.to_datetime(end_date)
                filtered = filtered[(filtered['time'] >= start) & 
                                  (filtered['time'] <= end)]
            
            if len(filtered) > 0:
                chunks.append(filtered)
        
        return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


# Example usage
if __name__ == "__main__":
    loader = OxygenDataLoader("data/raw/oxygen_data.csv")
    
    # Get data info
    info = loader.get_data_info()
    print("Dataset Info:", info)
    
    # Load sample for EDA
    sample_df = loader.load_sample(n_rows=50000)
    print(f"Sample loaded: {sample_df.shape}")
    
    # Load specific time window
    df_window = loader.load_by_time_window(
        start_date='2025-04-01',
        end_date='2025-04-02'
    )
    print(f"Time window loaded: {df_window.shape}")