#!/usr/bin/env python3
"""
Full Dataset Validation Test
Run GPU candles on complete dem08_25 dataset and validate results
"""

import time
import numpy as np
import pandas as pd
from pathlib import Path

try:
    import cupy as cp
    print("✅ CuPy available")
    GPU_AVAILABLE = True
except ImportError:
    print("❌ CuPy not available")
    cp = np
    GPU_AVAILABLE = False

def load_full_dem08_dataset():
    """Load the complete dem08_25 dataset efficiently"""
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    file_path = data_dir / "dem08_25_tr_ba_data.parquet"
    
    print(f"📂 Loading FULL dem08_25 dataset...")
    print(f"   File: {file_path.name}")
    print(f"   Size: {file_path.stat().st_size / 1e6:.1f} MB")
    
    load_start = time.time()
    
    try:
        # Load parquet
        df = pd.read_parquet(file_path)
        load_time = time.time() - load_start
        
        print(f"   Loaded in {load_time:.2f}s: {len(df):,} total rows")
        
        # Process timestamps and filter clean data
        process_start = time.time()
        
        # Handle 'index' column timestamp format  
        timestamps = pd.to_datetime(df['index']).values
        
        # Filter for clean trades (non-NaN price and volume)
        clean_mask = ~(pd.isna(df['price']) | pd.isna(df['volume']))
        clean_df = df[clean_mask]
        clean_timestamps = timestamps[clean_mask]
        
        # Convert to seconds from start
        start_timestamp = clean_timestamps[0]
        timestamps_seconds = (clean_timestamps - start_timestamp).astype('timedelta64[ns]').astype(np.float64) / 1e9
        
        process_time = time.time() - process_start
        
        time_span_hours = (clean_timestamps[-1] - clean_timestamps[0]) / np.timedelta64(1, 'h')
        
        print(f"   Processed in {process_time:.2f}s: {len(clean_df):,} clean trades ({len(clean_df)/len(df)*100:.1f}%)")
        print(f"   Time span: {time_span_hours:.1f} hours ({time_span_hours/24:.1f} days)")
        print(f"   Price range: {clean_df['price'].min():.4f} - {clean_df['price'].max():.4f}")
        print(f"   Trade density: {len(clean_df)/time_span_hours:.1f} trades/hour")
        
        return {
            'timestamps': timestamps_seconds.astype(np.float32),
            'prices': clean_df['price'].values.astype(np.float32),
            'volumes': clean_df['volume'].values.astype(np.float32),
            'total_trades': len(clean_df),
            'time_span_hours': time_span_hours,
            'file_info': f"dem08_25_{len(clean_df)}trades"
        }
        
    except Exception as e:
        print(f"❌ Failed to load: {e}")
        return None

def gpu_candles_full_dataset(timestamps, prices, volumes, window_seconds=300.0):
    """GPU candles processing for full dataset with detailed timing"""
    
    print(f"\n🔥 PROCESSING FULL DATASET ({len(timestamps):,} trades)")
    print(f"   Candle size: {window_seconds/60:.0f} minutes")
    
    overall_start = time.time()
    
    # Phase 1: Transfer to GPU
    transfer_start = time.time()
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    cp.cuda.Stream.null.synchronize()
    transfer_time = time.time() - transfer_start
    
    # Phase 2: Sort data (critical for OHLC accuracy)
    sort_start = time.time()
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    cp.cuda.Stream.null.synchronize()
    sort_time = time.time() - sort_start
    
    # Phase 3: Create time bins
    bin_start = time.time()
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    cp.cuda.Stream.null.synchronize()
    bin_time = time.time() - bin_start
    
    print(f"   Created {n_bins:,} time bins ({window_seconds/60:.0f}-min intervals)")
    
    # Phase 4: OHLCV extraction - THE MAIN PROCESSING LOOP
    ohlcv_start = time.time()
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    active_bins = 0
    
    # Process bins with progress tracking
    progress_interval = max(1, n_bins // 10)  # Show progress every 10%
    
    for i in range(n_bins):
        if i % progress_interval == 0:
            progress = i / n_bins * 100
            print(f"      Progress: {progress:.0f}% ({i:,}/{n_bins:,} bins)")
        
        mask = bin_indices == i
        if cp.any(mask):
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            
            # Standard OHLCV calculation
            ohlcv[i, 0] = bin_prices[0]          # Open
            ohlcv[i, 1] = cp.max(bin_prices)     # High
            ohlcv[i, 2] = cp.min(bin_prices)     # Low
            ohlcv[i, 3] = bin_prices[-1]        # Close
            ohlcv[i, 4] = cp.sum(bin_volumes)    # Volume
            active_bins += 1
    
    cp.cuda.Stream.null.synchronize()
    ohlcv_time = time.time() - ohlcv_start
    
    total_time = time.time() - overall_start
    
    print(f"   Completed: {active_bins:,} active candles ({active_bins/n_bins*100:.1f}% utilization)")
    
    return {
        'ohlcv': ohlcv,
        'n_bins': n_bins,
        'active_bins': active_bins,
        'trades': len(timestamps),
        'timing': {
            'transfer': transfer_time,
            'sort': sort_time,
            'binning': bin_time,
            'ohlcv': ohlcv_time,
            'total': total_time
        }
    }

def validate_candles_results(result, data_info):
    """Validate the candles generation results"""
    
    print(f"\n🔍 VALIDATING CANDLES RESULTS")
    print("-" * 40)
    
    ohlcv = result['ohlcv']
    
    # Convert to CPU for validation
    ohlcv_cpu = cp.asnumpy(ohlcv) if GPU_AVAILABLE else ohlcv
    
    # Find non-zero candles
    active_candles = ohlcv_cpu[ohlcv_cpu[:, 4] > 0]  # Volume > 0
    
    print(f"✅ Basic Validation:")
    print(f"   Total candles: {len(ohlcv_cpu):,}")
    print(f"   Active candles: {len(active_candles):,}")
    print(f"   Empty candles: {len(ohlcv_cpu) - len(active_candles):,}")
    
    if len(active_candles) > 0:
        # OHLC relationship validation
        valid_ohlc = 0
        
        for candle in active_candles:
            o, h, l, c, v = candle
            # Check OHLC relationships: High >= max(Open, Close), Low <= min(Open, Close)
            if h >= max(o, c) and l <= min(o, c):
                valid_ohlc += 1
        
        ohlc_validity = valid_ohlc / len(active_candles) * 100
        
        print(f"   OHLC validity: {valid_ohlc:,}/{len(active_candles):,} ({ohlc_validity:.1f}%)")
        
        # Price and volume ranges
        print(f"   Price range: {ohlcv_cpu[:, 1].max():.4f} high, {ohlcv_cpu[:, 2].min():.4f} low")
        print(f"   Volume range: {active_candles[:, 4].min():.0f} - {active_candles[:, 4].max():.0f}")
        
        # Average trades per active candle
        avg_trades_per_candle = result['trades'] / result['active_bins']
        print(f"   Avg trades per candle: {avg_trades_per_candle:.1f}")
        
        validation_passed = ohlc_validity > 95.0
    else:
        print("   ❌ No active candles found!")
        validation_passed = False
    
    return validation_passed

def analyze_performance(result, data_info):
    """Analyze processing performance"""
    
    print(f"\n📊 PERFORMANCE ANALYSIS")
    print("-" * 40)
    
    timing = result['timing']
    total_trades = result['trades']
    
    print(f"📈 Processing Times:")
    print(f"   Transfer to GPU: {timing['transfer']:.3f}s ({timing['transfer']/timing['total']*100:.1f}%)")
    print(f"   Sorting:         {timing['sort']:.3f}s ({timing['sort']/timing['total']*100:.1f}%)")
    print(f"   Time binning:    {timing['binning']:.3f}s ({timing['binning']/timing['total']*100:.1f}%)")
    print(f"   OHLCV loop:      {timing['ohlcv']:.3f}s ({timing['ohlcv']/timing['total']*100:.1f}%)")
    print(f"   TOTAL:           {timing['total']:.3f}s")
    
    print(f"\n🚀 Performance Metrics:")
    print(f"   Processing rate: {total_trades/timing['total']:.0f} trades/second")
    print(f"   Processing rate: {total_trades/(timing['total']*1000):.1f}K trades/ms")
    print(f"   Candles created: {result['active_bins']:,} in {timing['total']:.3f}s")
    print(f"   Candle rate:     {result['active_bins']/timing['total']:.1f} candles/second")
    
    print(f"\n🎯 Comparison to Claims:")
    rate_claims = 361  # K trades/ms claimed
    actual_rate = total_trades/(timing['total']*1000)
    
    print(f"   Claimed rate:    {rate_claims}K trades/ms")
    print(f"   Actual rate:     {actual_rate:.1f}K trades/ms")
    print(f"   Performance:     {actual_rate/rate_claims*100:.1f}% of claimed rate")

def main():
    """Main validation test"""
    
    print("🚀 FULL DATASET VALIDATION TEST")
    print("=" * 50)
    print("Testing complete dem08_25 dataset with GPU candles generation")
    
    # Load full dataset
    data = load_full_dem08_dataset()
    if not data:
        print("❌ Cannot proceed without data")
        return False
    
    # Process with 5-minute candles
    result = gpu_candles_full_dataset(data['timestamps'], data['prices'], data['volumes'], window_seconds=300.0)
    
    # Validate results
    validation_passed = validate_candles_results(result, data)
    
    # Analyze performance
    analyze_performance(result, data)
    
    # Summary
    print(f"\n🎯 FULL DATASET SUMMARY:")
    print("=" * 50)
    print(f"Dataset: {data['file_info']}")
    print(f"Processing time: {result['timing']['total']:.3f} seconds")
    print(f"Processing rate: {result['trades']/(result['timing']['total']*1000):.1f}K trades/ms")
    print(f"Validation: {'✅ PASSED' if validation_passed else '❌ FAILED'}")
    
    return validation_passed

if __name__ == "__main__":
    success = main()
    print(f"\n{'🎉 VALIDATION SUCCESSFUL' if success else '❌ VALIDATION FAILED'}")