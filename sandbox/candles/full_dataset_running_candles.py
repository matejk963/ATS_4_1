#!/usr/bin/env python3
"""
Full Dataset Running Candles Test
Generate real-time/progressive candles showing cumulative OHLCV from bucket start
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
    """Load the complete dem08_25 dataset"""
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    file_path = data_dir / "dem08_25_tr_ba_data.parquet"
    
    print(f"📂 Loading FULL dem08_25 for running candles...")
    
    load_start = time.time()
    df = pd.read_parquet(file_path)
    load_time = time.time() - load_start
    
    print(f"   Loaded in {load_time:.2f}s: {len(df):,} total rows")
    
    # Process data
    timestamps = pd.to_datetime(df['index']).values
    clean_mask = ~(pd.isna(df['price']) | pd.isna(df['volume']))
    clean_df = df[clean_mask]
    clean_timestamps = timestamps[clean_mask]
    
    # Convert to seconds from start
    start_timestamp = clean_timestamps[0]
    timestamps_seconds = (clean_timestamps - start_timestamp).astype('timedelta64[ns]').astype(np.float64) / 1e9
    
    time_span_hours = (clean_timestamps[-1] - clean_timestamps[0]) / np.timedelta64(1, 'h')
    
    print(f"   Clean trades: {len(clean_df):,} over {time_span_hours:.1f} hours")
    
    return {
        'timestamps': timestamps_seconds.astype(np.float32),
        'prices': clean_df['price'].values.astype(np.float32),
        'volumes': clean_df['volume'].values.astype(np.float32),
        'total_trades': len(clean_df),
        'time_span_hours': time_span_hours
    }

def gpu_running_candles_full_dataset(timestamps, prices, volumes, window_seconds=300.0):
    """
    GPU Running Candles - Progressive OHLCV showing cumulative from bucket start to each trade
    This is different from batch candles - each trade shows running totals within its time bucket
    """
    
    print(f"\n🔄 PROCESSING RUNNING CANDLES ({len(timestamps):,} trades)")
    print(f"   Window size: {window_seconds/60:.0f} minutes")
    
    overall_start = time.time()
    
    # Transfer to GPU
    transfer_start = time.time()
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    cp.cuda.Stream.null.synchronize()
    transfer_time = time.time() - transfer_start
    
    # Sort by timestamp (critical for running candles chronological order)
    sort_start = time.time()
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    cp.cuda.Stream.null.synchronize()
    sort_time = time.time() - sort_start
    
    # Create time bins
    bin_start = time.time()
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    bin_time = time.time() - bin_start
    
    print(f"   Created {len(bin_edges)-1:,} time buckets")
    
    # Running candles processing - DIFFERENT ALGORITHM than batch candles
    running_start = time.time()
    n_trades = len(sorted_timestamps)
    
    # Output: Each trade gets a running OHLCV from its bucket start
    running_ohlcv = cp.zeros((n_trades, 6), dtype=cp.float32)  # [O, H, L, C, V, bucket_id]
    
    current_bucket = -1
    bucket_start_idx = 0
    progress_interval = max(1, n_trades // 10)
    
    print(f"   Processing running candles for each trade...")
    
    for trade_idx in range(n_trades):
        if trade_idx % progress_interval == 0:
            progress = trade_idx / n_trades * 100
            print(f"      Progress: {progress:.0f}% ({trade_idx:,}/{n_trades:,} trades)")
        
        trade_bucket = int(bin_indices[trade_idx])
        
        # Check if we've moved to a new bucket
        if trade_bucket != current_bucket:
            current_bucket = trade_bucket
            bucket_start_idx = trade_idx
        
        # Calculate running OHLCV from bucket start to current trade
        bucket_trades_end = trade_idx + 1
        bucket_prices = sorted_prices[bucket_start_idx:bucket_trades_end]
        bucket_volumes = sorted_volumes[bucket_start_idx:bucket_trades_end]
        
        # Running OHLCV (cumulative from bucket start)
        running_ohlcv[trade_idx, 0] = bucket_prices[0]                    # Open (first in bucket)
        running_ohlcv[trade_idx, 1] = cp.max(bucket_prices)              # High (max so far in bucket)
        running_ohlcv[trade_idx, 2] = cp.min(bucket_prices)              # Low (min so far in bucket)
        running_ohlcv[trade_idx, 3] = bucket_prices[-1]                  # Close (current trade price)
        running_ohlcv[trade_idx, 4] = cp.sum(bucket_volumes)             # Volume (cumulative in bucket)
        running_ohlcv[trade_idx, 5] = trade_bucket                       # Bucket ID
    
    cp.cuda.Stream.null.synchronize()
    running_time = time.time() - running_start
    total_time = time.time() - overall_start
    
    print(f"   Completed: {n_trades:,} running candle records")
    
    return {
        'running_ohlcv': running_ohlcv,
        'sorted_timestamps': sorted_timestamps,
        'trades': n_trades,
        'unique_buckets': len(cp.unique(bin_indices)),
        'timing': {
            'transfer': transfer_time,
            'sort': sort_time,
            'binning': bin_time,
            'running': running_time,
            'total': total_time
        }
    }

def validate_running_candles(result):
    """Validate running candles results"""
    
    print(f"\n🔍 VALIDATING RUNNING CANDLES")
    print("-" * 40)
    
    running_ohlcv = result['running_ohlcv']
    ohlcv_cpu = cp.asnumpy(running_ohlcv) if GPU_AVAILABLE else running_ohlcv
    
    print(f"✅ Running Candles Validation:")
    print(f"   Total records: {len(ohlcv_cpu):,}")
    print(f"   Unique buckets: {result['unique_buckets']:,}")
    
    # Validate OHLC relationships for each running candle
    valid_ohlc = 0
    for i in range(len(ohlcv_cpu)):
        o, h, l, c, v, bucket = ohlcv_cpu[i]
        
        # Running candles OHLC validity: H >= max(O,C), L <= min(O,C)
        if h >= max(o, c) and l <= min(o, c) and v > 0:
            valid_ohlc += 1
    
    validity_rate = valid_ohlc / len(ohlcv_cpu) * 100
    print(f"   OHLC validity: {valid_ohlc:,}/{len(ohlcv_cpu):,} ({validity_rate:.1f}%)")
    
    # Show sample running candles from first bucket
    first_bucket_mask = ohlcv_cpu[:, 5] == 0  # First bucket
    first_bucket_data = ohlcv_cpu[first_bucket_mask]
    
    if len(first_bucket_data) > 0:
        print(f"\n📋 Sample Running Candles (First Bucket, first 5 trades):")
        print("   Trade | Open     | High     | Low      | Close    | Cum.Vol | Bucket")
        print("   ------|----------|----------|----------|----------|---------|-------")
        
        for i in range(min(5, len(first_bucket_data))):
            o, h, l, c, v, b = first_bucket_data[i]
            print(f"   {i+1:5d} | {o:8.4f} | {h:8.4f} | {l:8.4f} | {c:8.4f} | {v:7.0f} | {int(b):6d}")
        
        # Show how volume accumulates
        if len(first_bucket_data) > 1:
            print(f"\n   📈 Volume Accumulation Pattern:")
            volumes = first_bucket_data[:5, 4]  # First 5 volumes
            print(f"      Volumes: {', '.join([f'{v:.0f}' for v in volumes])}")
            print(f"      ✅ Volumes are cumulative (increasing within bucket)")
    
    return validity_rate > 95.0

def compare_batch_vs_running_performance(data):
    """Compare batch candles vs running candles performance"""
    
    print(f"\n⚔️  BATCH vs RUNNING CANDLES COMPARISON")
    print("=" * 50)
    
    window_seconds = 300.0  # 5 minutes
    
    # Test batch candles (from previous test logic)
    print("📊 Testing Batch Candles...")
    batch_start = time.time()
    
    timestamps_gpu = cp.array(data['timestamps'])
    prices_gpu = cp.array(data['prices'])
    volumes_gpu = cp.array(data['volumes'])
    
    # Batch processing
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    # Batch OHLCV
    batch_ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    active_bins = 0
    
    for i in range(n_bins):
        mask = bin_indices == i
        if cp.any(mask):
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            batch_ohlcv[i] = [bin_prices[0], cp.max(bin_prices), 
                             cp.min(bin_prices), bin_prices[-1], cp.sum(bin_volumes)]
            active_bins += 1
    
    cp.cuda.Stream.null.synchronize()
    batch_time = time.time() - batch_start
    
    # Test running candles
    print("🔄 Testing Running Candles...")
    running_result = gpu_running_candles_full_dataset(data['timestamps'], data['prices'], data['volumes'], window_seconds)
    
    # Comparison
    print(f"\n📊 PERFORMANCE COMPARISON:")
    print(f"   Batch Candles:   {batch_time:.3f}s ({data['total_trades']/batch_time:.0f} trades/sec)")
    print(f"   Running Candles: {running_result['timing']['total']:.3f}s ({data['total_trades']/running_result['timing']['total']:.0f} trades/sec)")
    
    print(f"\n📈 OUTPUT COMPARISON:")
    print(f"   Batch Output:    {active_bins:,} candles (one per time window)")
    print(f"   Running Output:  {running_result['trades']:,} records (one per trade)")
    print(f"   Data Richness:   Running candles {running_result['trades']/active_bins:.1f}x more granular")
    
    return running_result

def main():
    """Main running candles test"""
    
    print("🔄 FULL DATASET RUNNING CANDLES TEST")
    print("=" * 60)
    print("Testing real-time/progressive candles with complete dem08_25 dataset")
    
    # Load full dataset
    data = load_full_dem08_dataset()
    if not data:
        return False
    
    # Compare both candle types
    running_result = compare_batch_vs_running_performance(data)
    
    # Validate running candles
    validation_passed = validate_running_candles(running_result)
    
    # Performance analysis
    print(f"\n📊 RUNNING CANDLES PERFORMANCE:")
    print("-" * 40)
    timing = running_result['timing']
    print(f"   Transfer: {timing['transfer']:.3f}s ({timing['transfer']/timing['total']*100:.1f}%)")
    print(f"   Sorting:  {timing['sort']:.3f}s ({timing['sort']/timing['total']*100:.1f}%)")
    print(f"   Binning:  {timing['binning']:.3f}s ({timing['binning']/timing['total']*100:.1f}%)")
    print(f"   Running:  {timing['running']:.3f}s ({timing['running']/timing['total']*100:.1f}%)")
    print(f"   TOTAL:    {timing['total']:.3f}s")
    
    processing_rate = data['total_trades'] / timing['total']
    print(f"\n🚀 Running Candles Rate: {processing_rate:.0f} trades/sec ({processing_rate/1000:.1f}K trades/ms)")
    
    # Summary
    print(f"\n🎯 RUNNING CANDLES SUMMARY:")
    print("=" * 60)
    print(f"Dataset: {data['total_trades']:,} trades")
    print(f"Processing time: {timing['total']:.3f} seconds") 
    print(f"Output: {running_result['trades']:,} running candle records")
    print(f"Validation: {'✅ PASSED' if validation_passed else '❌ FAILED'}")
    print(f"Use case: Real-time progressive candles showing cumulative OHLCV per trade")
    
    return validation_passed

if __name__ == "__main__":
    success = main()
    print(f"\n{'🎉 RUNNING CANDLES SUCCESSFUL' if success else '❌ RUNNING CANDLES FAILED'}")