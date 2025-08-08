#!/usr/bin/env python3
"""
Analyze backtest data files to understand their format and structure
"""

import pandas as pd
import os
from pathlib import Path

def analyze_backtest_data():
    """Analyze all backtest data files in the Testing Data directory"""
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    
    print("🔍 ANALYZING BACKTEST DATA FILES")
    print("=" * 80)
    
    if not data_dir.exists():
        print(f"❌ Directory not found: {data_dir}")
        return
    
    # List all files
    parquet_files = list(data_dir.glob("*.parquet"))
    
    print(f"📁 Found {len(parquet_files)} parquet files:")
    for file in parquet_files:
        print(f"   • {file.name}")
    print()
    
    # Analyze each file
    for file_path in parquet_files:
        print(f"📊 ANALYZING: {file_path.name}")
        print("-" * 60)
        
        try:
            # Read the parquet file
            df = pd.read_parquet(file_path)
            
            # Basic info
            print(f"Shape: {df.shape} (rows × columns)")
            print(f"Columns: {list(df.columns)}")
            print(f"Data types:")
            for col, dtype in df.dtypes.items():
                print(f"   • {col}: {dtype}")
            
            print(f"\nIndex type: {type(df.index)}")
            if hasattr(df.index, 'dtype'):
                print(f"Index dtype: {df.index.dtype}")
            
            # Show first few rows
            print(f"\nFirst 5 rows:")
            print(df.head())
            
            # Show sample of data types and ranges
            print(f"\nData summary:")
            print(df.describe())
            
            # Check for timestamp columns
            datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
            if datetime_cols:
                print(f"\nDatetime columns found: {datetime_cols}")
                for col in datetime_cols:
                    print(f"   • {col} range: {df[col].min()} to {df[col].max()}")
            
            # Check index for datetime
            if pd.api.types.is_datetime64_any_dtype(df.index):
                print(f"\nDatetime index range: {df.index.min()} to {df.index.max()}")
            
            # Memory usage
            print(f"\nMemory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            
        except Exception as e:
            print(f"❌ Error reading {file_path.name}: {e}")
        
        print("\n" + "=" * 80 + "\n")
    
    # Overall summary
    print("📋 OVERALL SUMMARY")
    print("-" * 40)
    print(f"Total files: {len(parquet_files)}")
    print("File naming pattern analysis:")
    
    # Extract patterns from filenames
    for file in parquet_files:
        name = file.stem  # filename without extension
        print(f"   • {name}")
    
    print("\n✅ Analysis complete!")

if __name__ == "__main__":
    analyze_backtest_data()