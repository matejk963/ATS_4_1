#!/usr/bin/env python3
"""
Running Candles Test - Real-time progressive candles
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

def load_dataset():
    """Load dataset for running candles test"""
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    file_path = data_dir / "dem08_25_tr_ba_data.parquet"
    
    print(f"📂 Loading dem08_25 for running candles...")
    
    df = pd.read_parquet(file_path)
    timestamps = pd.to_datetime(df['index']).values
    clean_mask = ~(pd.isna(df['price']) | pd.isna(df['volume']))
    clean_df = df[clean_mask]
    clean_timestamps = timestamps[clean_mask]
    
    # Convert to seconds
    start_timestamp = clean_timestamps[0]
    timestamps_seconds = (clean_timestamps - start_timestamp).astype('timedelta64[ns]').astype(np.float64) / 1e9
    
    print(f"   Loaded: {len(clean_df):,} trades")
    
    return {
        'timestamps': timestamps_seconds.astype(np.float32),
        'prices': clean_df['price'].values.astype(np.float32),
        'volumes': clean_df['volume'].values.astype(np.float32),
        'total_trades': len(clean_df)
    }

def gpu_running_candles(timestamps, prices, volumes, window_seconds=300.0):
    """
    Running Candles - Each trade shows progressive OHLCV from bucket start
    Different from batch candles which show final OHLCV per time window
    """
    
    print(f"\n🔄 RUNNING CANDLES PROCESSING")
    print(f"   Trades: {len(timestamps):,}")
    print(f"   Window: {window_seconds/60:.0f} minutes")
    
    start_time = time.time()
    
    # GPU transfer and sort
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    # Time buckets
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    
    print(f"   Time buckets: {len(bin_edges)-1:,}")
    
    # Running candles calculation
    running_start = time.time()
    n_trades = len(sorted_timestamps)
    
    # Output array: [trade_idx, bucket_id, open, high, low, close, cumulative_volume]
    running_candles = cp.zeros((n_trades, 7), dtype=cp.float32)
    
    current_bucket = -1
    bucket_start_idx = 0
    
    print(f"   Processing running candles...")
    
    for trade_idx in range(n_trades):
        if trade_idx % 5000 == 0:
            print(f"      Progress: {trade_idx:,}/{n_trades:,} ({trade_idx/n_trades*100:.1f}%)")
        
        trade_bucket = int(bin_indices[trade_idx])
        
        # New bucket detection
        if trade_bucket != current_bucket:
            current_bucket = trade_bucket
            bucket_start_idx = trade_idx
        
        # Progressive OHLCV from bucket start to current trade
        end_idx = trade_idx + 1
        bucket_prices = sorted_prices[bucket_start_idx:end_idx]
        bucket_volumes = sorted_volumes[bucket_start_idx:end_idx]
        
        # Store running candle data
        running_candles[trade_idx, 0] = trade_idx                          # Trade index
        running_candles[trade_idx, 1] = trade_bucket                       # Bucket ID
        running_candles[trade_idx, 2] = bucket_prices[0]                   # Open (first in bucket)
        running_candles[trade_idx, 3] = cp.max(bucket_prices)              # High (max so far)
        running_candles[trade_idx, 4] = cp.min(bucket_prices)              # Low (min so far)
        running_candles[trade_idx, 5] = bucket_prices[-1]                  # Close (current trade)
        running_candles[trade_idx, 6] = cp.sum(bucket_volumes)             # Cumulative volume
    
    cp.cuda.Stream.null.synchronize()
    running_time = time.time() - running_start
    total_time = time.time() - start_time
    
    print(f"   Completed: {n_trades:,} running candle records")
    
    return {
        'running_candles': running_candles,
        'trades': n_trades,
        'unique_buckets': len(cp.unique(bin_indices)),
        'running_time': running_time,
        'total_time': total_time
    }

def validate_running_candles(result):
    """Validate running candles"""
    
    print(f"\n🔍 RUNNING CANDLES VALIDATION")
    print("-" * 40)
    
    candles = result['running_candles']
    candles_cpu = cp.asnumpy(candles) if GPU_AVAILABLE else candles
    
    print(f"✅ Basic Validation:")
    print(f"   Records: {len(candles_cpu):,}")
    print(f"   Buckets: {result['unique_buckets']:,}")
    
    # Check OHLC validity
    valid_count = 0
    for i in range(len(candles_cpu)):
        _, _, o, h, l, c, v = candles_cpu[i]
        if h >= max(o, c) and l <= min(o, c) and v > 0:
            valid_count += 1
    
    validity = valid_count / len(candles_cpu) * 100
    print(f"   OHLC validity: {validity:.1f}%")
    
    # Show sample from first bucket
    first_bucket = candles_cpu[candles_cpu[:, 1] == 0]  # Bucket 0
    if len(first_bucket) > 0:
        print(f"\n📋 First Bucket Sample (first 3 trades):")
        for i in range(min(3, len(first_bucket))):
            trade_idx, bucket, o, h, l, c, v = first_bucket[i]
            print(f"   Trade {int(trade_idx)+1}: O={o:.4f} H={h:.4f} L={l:.4f} C={c:.4f} V={v:.0f}")
    
    return validity > 95.0

def compare_candle_types(data):
    """Compare batch vs running candles"""
    
    print(f"\n⚔️  BATCH vs RUNNING CANDLES")
    print("=" * 40)
    
    # Batch candles (simplified)
    print("📊 Batch Candles:")
    batch_start = time.time()
    
    # Simple batch processing
    timestamps_gpu = cp.array(data['timestamps'])
    prices_gpu = cp.array(data['prices'])
    volumes_gpu = cp.array(data['volumes'])
    
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx] 
    sorted_volumes = volumes_gpu[sort_idx]
    
    # 5-minute bins
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + 300.0, 300.0)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    active_candles = 0
    for i in range(n_bins):
        mask = bin_indices == i
        if cp.any(mask):
            active_candles += 1
    
    batch_time = time.time() - batch_start
    
    # Running candles
    print("🔄 Running Candles:")
    running_result = gpu_running_candles(data['timestamps'], data['prices'], data['volumes'])
    
    # Comparison
    print(f"\n📊 COMPARISON RESULTS:")
    print(f"   Batch candles:   {batch_time:.3f}s → {active_candles:,} candles")
    print(f"   Running candles: {running_result['total_time']:.3f}s → {running_result['trades']:,} records")
    print(f"   Granularity:     Running candles {running_result['trades']/active_candles:.1f}x more detailed")
    
    return running_result

def main():
    """Main running candles test"""
    
    print("🔄 RUNNING CANDLES TEST")
    print("=" * 40)
    
    # Load data
    data = load_dataset()
    
    # Compare candle types
    running_result = compare_candle_types(data)
    
    # Validate
    validation_passed = validate_running_candles(running_result)
    
    # Performance summary
    print(f"\n🎯 RUNNING CANDLES SUMMARY:")
    print("=" * 40)
    print(f"Processing time: {running_result['total_time']:.3f}s")
    print(f"Processing rate: {data['total_trades']/running_result['total_time']:.0f} trades/sec")
    print(f"Output: {running_result['trades']:,} running candle records")
    print(f"Validation: {'✅ PASSED' if validation_passed else '❌ FAILED'}")
    
    print(f"\n💡 Running Candles Use Case:")
    print("   • Real-time trading dashboards")
    print("   • Progressive analytics per trade")
    print("   • Streaming candle updates")
    print("   • Intraday pattern analysis")
    
    return validation_passed

if __name__ == "__main__":
    success = main()
    print(f"\n{'🎉 RUNNING CANDLES SUCCESSFUL' if success else '❌ FAILED'}")