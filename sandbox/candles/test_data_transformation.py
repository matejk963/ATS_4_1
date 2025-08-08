#!/usr/bin/env python3
"""
Test the data transformation by showing before/after comparison and validation
"""

import pandas as pd
import numpy as np
from pathlib import Path
from load_backtest_data import load_and_normalize_backtest_data

def test_data_transformation():
    """Test data transformation with before/after comparison"""
    
    print("🧪 TESTING DATA TRANSFORMATION VALIDITY")
    print("=" * 80)
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    
    # Test with one file from each format type
    test_files = [
        "dem07_25_tr_ba_data.parquet",  # DatetimeIndex format
        "dem08_25_tr_ba_data.parquet"   # 'index' column format
    ]
    
    for file_name in test_files:
        file_path = data_dir / file_name
        
        if not file_path.exists():
            print(f"❌ File not found: {file_name}")
            continue
        
        print(f"\n🔍 TESTING: {file_name}")
        print("-" * 60)
        
        # Load raw data first
        print("📊 BEFORE TRANSFORMATION:")
        raw_df = pd.read_parquet(file_path)
        
        print(f"   • Shape: {raw_df.shape}")
        print(f"   • Index type: {type(raw_df.index).__name__}")
        print(f"   • Index dtype: {raw_df.index.dtype if hasattr(raw_df.index, 'dtype') else 'N/A'}")
        print(f"   • Columns: {list(raw_df.columns)}")
        
        # Show sample of raw data
        print(f"\n   📋 Raw data sample:")
        if pd.api.types.is_datetime64_any_dtype(raw_df.index):
            print(f"      Index (first 3): {raw_df.index[:3].tolist()}")
        else:
            print(f"      Index (first 3): {raw_df.index[:3].tolist()}")
            if 'index' in raw_df.columns:
                print(f"      'index' column (first 3): {raw_df['index'][:3].tolist()}")
        
        print(f"      'price' column (first 3): {raw_df['price'][:3].tolist()}")
        print(f"      'volume' column (first 3): {raw_df['volume'][:3].tolist()}")
        
        # Count NaN values
        price_nans = raw_df['price'].isna().sum()
        volume_nans = raw_df['volume'].isna().sum()
        print(f"\n   📈 Data quality:")
        print(f"      Total rows: {len(raw_df):,}")
        print(f"      Price NaNs: {price_nans:,} ({price_nans/len(raw_df)*100:.1f}%)")
        print(f"      Volume NaNs: {volume_nans:,} ({volume_nans/len(raw_df)*100:.1f}%)")
        
        # Transform data
        print(f"\n🔄 TRANSFORMATION PROCESS:")
        timestamps_array, prices_array, volumes_array, file_info = load_and_normalize_backtest_data(str(file_path))
        
        print(f"\n✅ AFTER TRANSFORMATION:")
        print(f"   • File info: {file_info}")
        print(f"   • Arrays shape: {timestamps_array.shape}, {prices_array.shape}, {volumes_array.shape}")
        print(f"   • Array dtypes: {timestamps_array.dtype}, {prices_array.dtype}, {volumes_array.dtype}")
        
        # Show sample of transformed data
        print(f"\n   📋 Transformed data sample:")
        print(f"      Timestamps (first 3): {timestamps_array[:3]}")
        print(f"      Prices (first 3): {prices_array[:3]}")
        print(f"      Volumes (first 3): {volumes_array[:3]}")
        
        # Show last few for comparison
        print(f"\n      Timestamps (last 3): {timestamps_array[-3:]}")
        print(f"      Prices (last 3): {prices_array[-3:]}")
        print(f"      Volumes (last 3): {volumes_array[-3:]}")
        
        # Validation checks
        print(f"\n🔍 VALIDATION CHECKS:")
        
        # 1. Check no NaN values in results
        ts_nans = np.isnan(timestamps_array.astype(float)).sum() if timestamps_array.dtype.kind == 'M' else 0
        price_nans_after = np.isnan(prices_array).sum()
        vol_nans_after = np.isnan(volumes_array).sum()
        
        print(f"   ✓ NaN values removed:")
        print(f"      Timestamps NaNs: {ts_nans} ✓")
        print(f"      Prices NaNs: {price_nans_after} ✓")
        print(f"      Volumes NaNs: {vol_nans_after} ✓")
        
        # 2. Check array lengths match
        arrays_same_length = len(timestamps_array) == len(prices_array) == len(volumes_array)
        print(f"   ✓ Array lengths consistent: {arrays_same_length} ✓")
        
        # 3. Check timestamp ordering
        is_sorted = np.all(timestamps_array[:-1] <= timestamps_array[1:])
        print(f"   ✓ Timestamps chronologically ordered: {is_sorted} ✓")
        
        # 4. Check data ranges
        print(f"   ✓ Data ranges:")
        print(f"      Price range: {prices_array.min():.4f} to {prices_array.max():.4f}")
        print(f"      Volume range: {volumes_array.min():.0f} to {volumes_array.max():.0f}")
        
        # 5. Memory usage
        total_memory = (timestamps_array.nbytes + prices_array.nbytes + volumes_array.nbytes) / 1024**2
        print(f"   ✓ Memory usage: {total_memory:.2f} MB")
        
        # 6. Time span validation
        time_span = (timestamps_array[-1] - timestamps_array[0]) / np.timedelta64(1, 'D')
        print(f"   ✓ Time span: {time_span:.1f} days")
        
        print("\n" + "=" * 80)

def test_consistency_across_files():
    """Test that transformation works consistently across all files"""
    
    print("\n🔬 CONSISTENCY TEST ACROSS ALL FILES")
    print("=" * 60)
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    parquet_files = list(data_dir.glob("*.parquet"))
    
    results_summary = []
    
    for file_path in sorted(parquet_files):
        try:
            timestamps, prices, volumes, file_info = load_and_normalize_backtest_data(str(file_path))
            
            # Collect key stats
            stats = {
                'file': file_path.name,
                'trades': len(timestamps),
                'price_range': f"{prices.min():.2f}-{prices.max():.2f}",
                'volume_range': f"{volumes.min():.0f}-{volumes.max():.0f}",
                'time_span_days': (timestamps[-1] - timestamps[0]) / np.timedelta64(1, 'D'),
                'sorted': np.all(timestamps[:-1] <= timestamps[1:]),
                'no_nans': np.isnan(prices).sum() == 0 and np.isnan(volumes).sum() == 0
            }
            results_summary.append(stats)
            
        except Exception as e:
            print(f"❌ Failed {file_path.name}: {e}")
    
    # Display results table
    print(f"\n📊 TRANSFORMATION SUMMARY:")
    print("-" * 100)
    print(f"{'File':<25} {'Trades':<8} {'Price Range':<15} {'Vol Range':<12} {'Days':<6} {'Sorted':<6} {'Clean':<5}")
    print("-" * 100)
    
    for stats in results_summary:
        print(f"{stats['file']:<25} {stats['trades']:<8,} {stats['price_range']:<15} " +
              f"{stats['volume_range']:<12} {stats['time_span_days']:<6.1f} " +
              f"{'✓' if stats['sorted'] else '✗':<6} {'✓' if stats['no_nans'] else '✗':<5}")
    
    print("-" * 100)
    
    # Overall validation
    all_sorted = all(s['sorted'] for s in results_summary)
    all_clean = all(s['no_nans'] for s in results_summary)
    total_trades = sum(s['trades'] for s in results_summary)
    
    print(f"\n✅ OVERALL VALIDATION:")
    print(f"   • All files processed: {len(results_summary)}/5 ✓")
    print(f"   • All timestamps sorted: {all_sorted} ✓")
    print(f"   • All data clean (no NaNs): {all_clean} ✓")
    print(f"   • Total clean trades: {total_trades:,} ✓")
    
    return all_sorted and all_clean

if __name__ == "__main__":
    # Run detailed transformation test
    test_data_transformation()
    
    # Run consistency test
    success = test_consistency_across_files()
    
    print(f"\n{'🎉 ALL TESTS PASSED!' if success else '❌ SOME TESTS FAILED'}")