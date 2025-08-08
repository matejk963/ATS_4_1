#!/usr/bin/env python3
"""
Load backtest data files, normalize timestamp handling, and create clean arrays for GPU candles processing
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, List

def load_and_normalize_backtest_data(file_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Load backtest data and normalize structure for GPU candles processing
    
    Args:
        file_path: Path to the parquet file
        
    Returns:
        Tuple of (timestamps_array, prices_array, volumes_array, file_info)
    """
    
    print(f"📁 Loading: {Path(file_path).name}")
    
    # Load the parquet file
    df = pd.read_parquet(file_path)
    
    print(f"   • Shape: {df.shape}")
    print(f"   • Columns: {list(df.columns)}")
    print(f"   • Index type: {type(df.index).__name__}")
    
    # Identify timestamp column/index
    timestamps_series = None
    timestamp_source = None
    
    # Check if index is datetime
    if pd.api.types.is_datetime64_any_dtype(df.index):
        timestamps_series = pd.Series(df.index, index=df.index)
        timestamp_source = "index"
        print(f"   • Timestamps found in: INDEX")
    
    # Check for 'index' column with datetime data
    elif 'index' in df.columns and pd.api.types.is_datetime64_any_dtype(df['index']):
        timestamps_series = df['index']
        timestamp_source = "index_column"
        print(f"   • Timestamps found in: 'index' COLUMN")
    
    # Check for other potential datetime columns
    else:
        datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
        if datetime_cols:
            timestamps_series = df[datetime_cols[0]]
            timestamp_source = f"column_{datetime_cols[0]}"
            print(f"   • Timestamps found in: '{datetime_cols[0]}' COLUMN")
        else:
            raise ValueError(f"No datetime column found in {Path(file_path).name}")
    
    # Get price and volume data
    if 'price' not in df.columns:
        raise ValueError(f"No 'price' column found in {Path(file_path).name}")
    
    if 'volume' not in df.columns:
        raise ValueError(f"No 'volume' column found in {Path(file_path).name}")
    
    prices_series = df['price']
    volumes_series = df['volume']
    
    # Report data quality before cleaning
    total_rows = len(df)
    price_nan_count = prices_series.isna().sum()
    volume_nan_count = volumes_series.isna().sum()
    
    print(f"   • Total rows: {total_rows:,}")
    print(f"   • Price NaN values: {price_nan_count:,} ({price_nan_count/total_rows*100:.1f}%)")
    print(f"   • Volume NaN values: {volume_nan_count:,} ({volume_nan_count/total_rows*100:.1f}%)")
    
    # Drop rows where price is NaN (keeping only actual trades)
    valid_trades_mask = ~prices_series.isna()
    
    # Filter all series consistently
    clean_timestamps = timestamps_series[valid_trades_mask]
    clean_prices = prices_series[valid_trades_mask]
    clean_volumes = volumes_series[valid_trades_mask]
    
    # Handle volume NaN values (replace with 1 if NaN)
    clean_volumes = clean_volumes.fillna(1.0)
    
    # Convert to numpy arrays
    timestamps_array = clean_timestamps.values
    prices_array = clean_prices.values
    volumes_array = clean_volumes.values
    
    # Report cleaned data
    clean_rows = len(timestamps_array)
    print(f"   • Clean trade rows: {clean_rows:,} ({clean_rows/total_rows*100:.1f}%)")
    print(f"   • Date range: {clean_timestamps.min()} to {clean_timestamps.max()}")
    print(f"   • Price range: {prices_array.min():.4f} to {prices_array.max():.4f}")
    print(f"   • Volume range: {volumes_array.min():.0f} to {volumes_array.max():.0f}")
    
    # Create file info string
    file_info = f"{Path(file_path).stem}_{clean_rows}trades_{timestamp_source}"
    
    return timestamps_array, prices_array, volumes_array, file_info

def load_all_backtest_files() -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load all backtest data files and return normalized arrays
    
    Returns:
        Dictionary mapping file_info to (timestamps, prices, volumes) arrays
    """
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    
    print("🔄 LOADING ALL BACKTEST DATA FILES")
    print("=" * 80)
    
    if not data_dir.exists():
        raise FileNotFoundError(f"Directory not found: {data_dir}")
    
    # Find all parquet files
    parquet_files = list(data_dir.glob("*.parquet"))
    
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {data_dir}")
    
    print(f"Found {len(parquet_files)} files to process\n")
    
    # Load each file
    all_data = {}
    total_trades = 0
    
    for file_path in sorted(parquet_files):
        try:
            timestamps, prices, volumes, file_info = load_and_normalize_backtest_data(str(file_path))
            all_data[file_info] = (timestamps, prices, volumes)
            total_trades += len(timestamps)
            
        except Exception as e:
            print(f"❌ Failed to load {file_path.name}: {e}")
            continue
        
        print()  # Blank line between files
    
    print("=" * 80)
    print(f"✅ Successfully loaded {len(all_data)} files")
    print(f"📊 Total clean trades: {total_trades:,}")
    
    return all_data

def demo_data_loading():
    """Demo function to test data loading"""
    
    try:
        # Load all data
        all_data = load_all_backtest_files()
        
        print("\n📋 SUMMARY OF LOADED DATA:")
        print("-" * 60)
        
        for file_info, (timestamps, prices, volumes) in all_data.items():
            print(f"• {file_info}")
            print(f"    Trades: {len(timestamps):,}")
            print(f"    Arrays: timestamps({timestamps.dtype}), prices({prices.dtype}), volumes({volumes.dtype})")
            print(f"    Memory: {(timestamps.nbytes + prices.nbytes + volumes.nbytes) / 1024**2:.2f} MB")
        
        print("\n🚀 Ready for GPU candles processing!")
        return all_data
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

if __name__ == "__main__":
    demo_data_loading()