#!/usr/bin/env python3
"""
Realistic Backtest Data Test - Manageable subset of real data
Test with a realistic portion that won't timeout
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

def load_realistic_sample():
    """Load a realistic sample from backtest data"""
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    file_path = data_dir / "deq3_25_tr_ba_data.parquet"
    
    print(f"📂 Loading realistic sample from deq3_25...")
    
    try:
        # Load and process efficiently
        df = pd.read_parquet(file_path)
        print(f"   Total rows: {len(df):,}")
        
        # Get clean trades
        clean_mask = ~(pd.isna(df['price']) | pd.isna(df['volume']))
        clean_df = df[clean_mask]
        
        # Take a contiguous sample for realistic time patterns
        sample_size = 10000  # Manageable size
        start_idx = 0  # Take first 10K clean trades
        end_idx = min(start_idx + sample_size, len(clean_df))
        
        sample_df = clean_df.iloc[start_idx:end_idx]
        
        print(f"   Using sample: {len(sample_df):,} trades (first consecutive trades)")
        
        # Process timestamps
        if 'index' in sample_df.columns:
            timestamps = pd.to_datetime(sample_df['index']).values
        else:
            timestamps = sample_df.index.values
        
        # Convert to seconds from start
        start_timestamp = timestamps[0]
        timestamps_seconds = (timestamps - start_timestamp).astype('timedelta64[ns]').astype(np.float64) / 1e9
        
        time_span_hours = (timestamps[-1] - timestamps[0]) / np.timedelta64(1, 'h')
        
        print(f"   Time span: {time_span_hours:.1f} hours")
        print(f"   Price range: {sample_df['price'].min():.4f} - {sample_df['price'].max():.4f}")
        print(f"   Trade density: {len(sample_df)/time_span_hours:.1f} trades/hour")
        
        return {
            'timestamps': timestamps_seconds.astype(np.float32),
            'prices': sample_df['price'].values.astype(np.float32),
            'volumes': sample_df['volume'].values.astype(np.float32),
            'total_trades': len(sample_df),
            'time_span_hours': time_span_hours
        }
        
    except Exception as e:
        print(f"❌ Failed: {e}")
        return None

def create_realistic_chunks(data, n_chunks=4):
    """Create realistic chunks from the sample"""
    
    total_trades = data['total_trades'] 
    chunk_size = total_trades // n_chunks
    
    print(f"🔧 Creating {n_chunks} realistic chunks ({chunk_size:,} trades each)...")
    
    chunks = {}
    
    for i in range(n_chunks):
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size if i < n_chunks - 1 else total_trades
        
        actual_size = end_idx - start_idx
        
        chunks[f"backtest_chunk_{i+1}"] = {
            'timestamps': data['timestamps'][start_idx:end_idx],
            'prices': data['prices'][start_idx:end_idx],
            'volumes': data['volumes'][start_idx:end_idx]
        }
        
        # Time span for this chunk
        time_span = data['timestamps'][end_idx-1] - data['timestamps'][start_idx]
        print(f"   Chunk {i+1}: {actual_size:,} trades over {time_span/3600:.1f} hours")
    
    return chunks

def gpu_candles_realistic(timestamps, prices, volumes, window_seconds=60.0):
    """GPU candles with realistic window size for this data"""
    
    start_time = time.time()
    
    # GPU operations
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Sort
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    # Create bins
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    # OHLCV extraction - measure the loop specifically
    loop_start = time.time()
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    active_bins = 0
    
    for i in range(n_bins):
        mask = bin_indices == i
        if cp.any(mask):
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            
            ohlcv[i, 0] = bin_prices[0]
            ohlcv[i, 1] = cp.max(bin_prices)
            ohlcv[i, 2] = cp.min(bin_prices)
            ohlcv[i, 3] = bin_prices[-1]
            ohlcv[i, 4] = cp.sum(bin_volumes)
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

def realistic_comparison_test(chunks, window_seconds=60.0):
    """Compare sequential vs parallel with realistic data"""
    
    print(f"\n🧪 REALISTIC COMPARISON TEST ({window_seconds}s candles)")
    print("=" * 60)
    
    total_trades = sum(len(chunk['timestamps']) for chunk in chunks.values())
    print(f"Total realistic trades: {total_trades:,}")
    
    # Sequential test
    print(f"\n📊 Sequential Processing:")
    seq_start = time.time()
    seq_results = []
    seq_loop_time = 0
    
    for i, (name, data) in enumerate(chunks.items(), 1):
        print(f"   {i}. Processing {name}... ", end="", flush=True)
        
        result = gpu_candles_realistic(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        seq_results.append(result)
        seq_loop_time += result['loop_time']
        
        print(f"{result['trades']:,} trades → {result['active_bins']:,}/{result['n_bins']:,} bins " +
              f"({result['total_time']:.3f}s, loop: {result['loop_time']:.3f}s)")
    
    seq_wall_time = time.time() - seq_start
    
    # Parallel test
    print(f"\n🚀 Parallel Processing (4 workers):")
    
    def process_realistic_parallel(item):
        name, data = item
        return gpu_candles_realistic(data['timestamps'], data['prices'], data['volumes'], window_seconds)
    
    par_start = time.time()
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(process_realistic_parallel, item) for item in chunks.items()]
        par_results = [future.result() for future in futures]
    
    par_wall_time = time.time() - par_start
    par_loop_time = sum(r['loop_time'] for r in par_results)
    
    for i, (result, (name, _)) in enumerate(zip(par_results, chunks.items()), 1):
        print(f"   {i}. {name}: {result['trades']:,} trades → {result['active_bins']:,}/{result['n_bins']:,} bins " +
              f"({result['total_time']:.3f}s, loop: {result['loop_time']:.3f}s)")
    
    # Analysis
    speedup = seq_wall_time / par_wall_time
    
    print(f"\n📊 REALISTIC BACKTEST RESULTS:")
    print(f"   Sequential: {seq_wall_time:.3f}s wall, {seq_loop_time:.3f}s loop")
    print(f"   Parallel:   {par_wall_time:.3f}s wall, {par_loop_time:.3f}s loop")
    print(f"   Speedup:    {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    print(f"   Rates:      Sequential {total_trades/seq_wall_time:.0f} vs Parallel {total_trades/par_wall_time:.0f} trades/sec")
    
    # Show bin density
    avg_trades_per_bin = np.mean([r['trades']/r['active_bins'] for r in seq_results])
    bin_utilization = np.mean([r['active_bins']/r['n_bins'] for r in seq_results]) * 100
    
    print(f"   Avg trades per bin: {avg_trades_per_bin:.1f}")
    print(f"   Bin utilization: {bin_utilization:.1f}%")
    
    return speedup > 1.0, speedup

def main():
    """Main realistic test"""
    
    print("🚀 REALISTIC BACKTEST DATA GPU PARALLELIZATION TEST")
    print("=" * 70)
    
    # Load realistic sample
    data = load_realistic_sample()
    if not data:
        return False
    
    # Create chunks
    chunks = create_realistic_chunks(data, n_chunks=4)
    
    # Test with 1-minute candles (reasonable for this timeframe)
    success, speedup = realistic_comparison_test(chunks, window_seconds=60.0)
    
    print(f"\n🎯 REALISTIC BACKTEST CONCLUSION:")
    print(f"   Data: {data['total_trades']:,} real trades over {data['time_span_hours']:.1f} hours")
    print(f"   Speedup: {speedup:.2f}x")
    
    if success:
        print("   ✅ GPU parallelization effective with realistic backtest data!")
    else:
        print("   📊 Sequential processing better even with substantial real data")
    
    return success

if __name__ == "__main__":
    main()