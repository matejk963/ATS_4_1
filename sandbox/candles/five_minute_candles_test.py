#!/usr/bin/env python3
"""
5-Minute Candles GPU Parallelization Test
Test with realistic trading granularity
"""

import time
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    import cupy as cp
    print("✅ CuPy available")
    GPU_AVAILABLE = True
except ImportError:
    print("❌ CuPy not available")
    cp = np
    GPU_AVAILABLE = False

def load_and_process_sample():
    """Load backtest data sample"""
    
    print("📂 Loading backtest sample...")
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    df = pd.read_parquet(data_dir / "deq3_25_tr_ba_data.parquet")
    
    # Get clean data
    clean_mask = ~(pd.isna(df['price']) | pd.isna(df['volume']))
    clean_df = df[clean_mask].iloc[:10000]  # First 10K clean trades
    
    # Process timestamps
    timestamps = pd.to_datetime(clean_df['index']).values
    start_timestamp = timestamps[0]
    timestamps_seconds = (timestamps - start_timestamp).astype('timedelta64[ns]').astype(np.float64) / 1e9
    
    time_span_hours = (timestamps[-1] - timestamps[0]) / np.timedelta64(1, 'h')
    
    print(f"✅ Sample: 10,000 trades over {time_span_hours:.1f} hours")
    print(f"   Trade density: {10000/time_span_hours:.1f} trades/hour")
    
    return {
        'timestamps': timestamps_seconds.astype(np.float32),
        'prices': clean_df['price'].values.astype(np.float32),
        'volumes': clean_df['volume'].values.astype(np.float32),
        'time_span_hours': time_span_hours
    }

def create_chunks(data, n_chunks=4):
    """Split data into chunks"""
    
    chunk_size = len(data['timestamps']) // n_chunks
    chunks = []
    
    for i in range(n_chunks):
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size if i < n_chunks - 1 else len(data['timestamps'])
        
        chunks.append({
            'timestamps': data['timestamps'][start_idx:end_idx],
            'prices': data['prices'][start_idx:end_idx],
            'volumes': data['volumes'][start_idx:end_idx]
        })
    
    return chunks

def gpu_candles_5min(timestamps, prices, volumes):
    """GPU candles with 5-minute windows"""
    
    start_time = time.time()
    
    # GPU processing
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Sort
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    # 5-minute bins
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    window_seconds = 300.0  # 5 minutes = 300 seconds
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    # OHLCV loop
    loop_start = time.time()
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    active_bins = 0
    
    for i in range(n_bins):
        mask = bin_indices == i
        if cp.any(mask):
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            
            ohlcv[i, 0] = bin_prices[0]          # Open
            ohlcv[i, 1] = cp.max(bin_prices)     # High
            ohlcv[i, 2] = cp.min(bin_prices)     # Low
            ohlcv[i, 3] = bin_prices[-1]        # Close
            ohlcv[i, 4] = cp.sum(bin_volumes)    # Volume
            active_bins += 1
    
    cp.cuda.Stream.null.synchronize()
    loop_time = time.time() - loop_start
    total_time = time.time() - start_time
    
    return {
        'n_bins': n_bins,
        'active_bins': active_bins,
        'trades': len(timestamps),
        'loop_time': loop_time,
        'total_time': total_time
    }

def test_5min_candles():
    """Test 5-minute candles sequential vs parallel"""
    
    print("\n🚀 5-MINUTE CANDLES GPU PARALLELIZATION TEST")
    print("=" * 60)
    
    # Load data
    data = load_and_process_sample()
    chunks = create_chunks(data, n_chunks=4)
    
    print(f"\n🔧 Testing with 4 chunks of ~2,500 trades each")
    
    # Sequential test
    print("\n📊 Sequential Processing (5-minute candles):")
    seq_start = time.time()
    seq_results = []
    seq_loop_time = 0
    
    for i, chunk in enumerate(chunks, 1):
        result = gpu_candles_5min(chunk['timestamps'], chunk['prices'], chunk['volumes'])
        seq_results.append(result)
        seq_loop_time += result['loop_time']
        
        print(f"   Chunk {i}: {result['trades']:,} trades → {result['active_bins']}/{result['n_bins']} bins " +
              f"({result['total_time']:.3f}s, loop: {result['loop_time']:.3f}s)")
    
    seq_wall_time = time.time() - seq_start
    
    # Parallel test
    print("\n🚀 Parallel Processing (5-minute candles):")
    
    def process_chunk(chunk):
        return gpu_candles_5min(chunk['timestamps'], chunk['prices'], chunk['volumes'])
    
    par_start = time.time()
    with ThreadPoolExecutor(max_workers=4) as executor:
        par_results = list(executor.map(process_chunk, chunks))
    par_wall_time = time.time() - par_start
    par_loop_time = sum(r['loop_time'] for r in par_results)
    
    for i, result in enumerate(par_results, 1):
        print(f"   Chunk {i}: {result['trades']:,} trades → {result['active_bins']}/{result['n_bins']} bins " +
              f"({result['total_time']:.3f}s, loop: {result['loop_time']:.3f}s)")
    
    # Analysis
    speedup = seq_wall_time / par_wall_time
    total_trades = sum(result['trades'] for result in seq_results)
    
    # Calculate statistics
    avg_trades_per_bin = np.mean([r['trades']/r['active_bins'] for r in seq_results if r['active_bins'] > 0])
    bin_utilization = np.mean([r['active_bins']/r['n_bins'] for r in seq_results]) * 100
    
    print(f"\n📊 5-MINUTE CANDLES RESULTS:")
    print(f"   Sequential: {seq_wall_time:.3f}s wall, {seq_loop_time:.3f}s loop")
    print(f"   Parallel:   {par_wall_time:.3f}s wall, {par_loop_time:.3f}s loop")
    print(f"   Speedup:    {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    print(f"   Rates:      Sequential {total_trades/seq_wall_time:.0f} vs Parallel {total_trades/par_wall_time:.0f} trades/sec")
    
    print(f"\n🔍 5-Minute Candle Characteristics:")
    print(f"   Avg trades per candle: {avg_trades_per_bin:.1f}")
    print(f"   Bin utilization: {bin_utilization:.1f}%")
    print(f"   Total active candles: {sum(r['active_bins'] for r in seq_results)}")
    
    print(f"\n🎯 5-MINUTE CANDLES CONCLUSION:")
    if speedup > 1.2:
        print("   ✅ EFFECTIVE: 5-minute candles benefit from parallelization!")
        conclusion = "EFFECTIVE"
    elif speedup > 1.0:
        print("   📊 MARGINAL: Some benefit with 5-minute granularity")
        conclusion = "MARGINAL"  
    else:
        print("   ⚠️  INEFFECTIVE: Sequential still better even with 5-minute candles")
        conclusion = "INEFFECTIVE"
    
    return conclusion, speedup, avg_trades_per_bin, bin_utilization

if __name__ == "__main__":
    conclusion, speedup, trades_per_bin, utilization = test_5min_candles()
    
    print(f"\n🏁 FINAL RESULT:")
    print(f"   5-minute candles: {conclusion}")
    print(f"   Speedup: {speedup:.2f}x")
    print(f"   Utilization: {utilization:.1f}% of bins active")
    print(f"   Density: {trades_per_bin:.1f} trades per candle")