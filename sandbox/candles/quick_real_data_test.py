#!/usr/bin/env python3
"""
Quick Real Data Test - Small sample from dem08_25 for immediate results
"""

import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

try:
    import cupy as cp
    print("✅ CuPy available")
    GPU_AVAILABLE = True
except ImportError:
    print("❌ CuPy not available")
    cp = np
    GPU_AVAILABLE = False

from load_backtest_data import load_and_normalize_backtest_data

def load_sample_real_data(sample_size=10000):
    """Load a small sample of real dem08_25 data for quick testing"""
    
    file_path = "/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data/dem08_25_tr_ba_data.parquet"
    
    print(f"📂 Loading sample of dem08_25 data ({sample_size:,} trades)...")
    
    try:
        # Load full data first
        timestamps, prices, volumes, file_info = load_and_normalize_backtest_data(file_path)
        
        print(f"   Full dataset: {len(timestamps):,} trades")
        
        # Take a random sample for quick testing
        if len(timestamps) > sample_size:
            indices = np.random.choice(len(timestamps), sample_size, replace=False)
            indices = np.sort(indices)  # Keep chronological order
            
            timestamps = timestamps[indices]
            prices = prices[indices]
            volumes = volumes[indices]
        
        # Convert to seconds
        timestamps_seconds = timestamps.astype('datetime64[ns]').astype(np.float64) / 1e9
        
        print(f"✅ Using sample: {len(timestamps):,} trades")
        print(f"   Price range: {prices.min():.4f} - {prices.max():.4f}")
        print(f"   Time span: {(timestamps_seconds[-1] - timestamps_seconds[0])/3600:.1f} hours")
        
        return {
            'timestamps': timestamps_seconds.astype(np.float32),
            'prices': prices.astype(np.float32),
            'volumes': volumes.astype(np.float32)
        }
        
    except Exception as e:
        print(f"❌ Failed to load data: {e}")
        return None

def create_multiple_datasets_from_sample(sample_data, n_datasets=4):
    """Create multiple overlapping datasets from the sample for parallel testing"""
    
    total_trades = len(sample_data['timestamps'])
    dataset_size = total_trades // 2  # Overlapping datasets for more realistic test
    
    print(f"🔧 Creating {n_datasets} datasets from sample ({dataset_size:,} trades each)...")
    
    datasets = {}
    
    for i in range(n_datasets):
        # Create overlapping windows
        start_idx = (i * total_trades) // (n_datasets + 1)
        end_idx = start_idx + dataset_size
        
        if end_idx > total_trades:
            end_idx = total_trades
            start_idx = max(0, end_idx - dataset_size)
        
        datasets[f"real_data_{i+1}"] = {
            'timestamps': sample_data['timestamps'][start_idx:end_idx],
            'prices': sample_data['prices'][start_idx:end_idx],
            'volumes': sample_data['volumes'][start_idx:end_idx]
        }
        
        actual_size = end_idx - start_idx
        print(f"   Dataset {i+1}: {actual_size:,} trades")
    
    return datasets

def gpu_candles_quick(timestamps, prices, volumes, window_seconds=5.0):
    """Quick GPU candles implementation"""
    
    start_time = time.time()
    
    # GPU processing
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Sort and bin
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    # OHLCV extraction
    loop_start = time.time()
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    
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
    
    cp.cuda.Stream.null.synchronize()
    loop_time = time.time() - loop_start
    total_time = time.time() - start_time
    
    return {
        'n_bins': n_bins,
        'trades': len(timestamps),
        'loop_time': loop_time,
        'total_time': total_time
    }

def quick_test_comparison(datasets, window_seconds=5.0):
    """Quick comparison test"""
    
    print(f"\n🧪 QUICK COMPARISON TEST ({window_seconds}s candles)")
    print("=" * 50)
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"Total trades to process: {total_trades:,}")
    
    # Sequential test
    print(f"\n📊 Sequential Processing:")
    seq_start = time.time()
    seq_loop_time = 0
    
    for i, (name, data) in enumerate(datasets.items(), 1):
        result = gpu_candles_quick(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        seq_loop_time += result['loop_time']
        print(f"   {i}. {name}: {result['trades']:,} trades → {result['n_bins']} bins ({result['total_time']:.3f}s)")
    
    seq_wall_time = time.time() - seq_start
    
    # Parallel test
    print(f"\n🚀 Parallel Processing (4 workers):")
    
    def process_parallel(item):
        name, data = item
        return gpu_candles_quick(data['timestamps'], data['prices'], data['volumes'], window_seconds)
    
    par_start = time.time()
    
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(process_parallel, item) for item in datasets.items()]
        results = [future.result() for future in futures]
    
    par_wall_time = time.time() - par_start
    par_loop_time = sum(r['loop_time'] for r in results)
    
    for i, (result, (name, _)) in enumerate(zip(results, datasets.items()), 1):
        print(f"   {i}. {name}: {result['trades']:,} trades → {result['n_bins']} bins ({result['total_time']:.3f}s)")
    
    # Analysis
    speedup = seq_wall_time / par_wall_time
    
    print(f"\n📊 QUICK RESULTS:")
    print(f"   Sequential: {seq_wall_time:.3f}s wall time, {seq_loop_time:.3f}s loop time")
    print(f"   Parallel:   {par_wall_time:.3f}s wall time, {par_loop_time:.3f}s loop time")
    print(f"   Speedup:    {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    print(f"   Rate:       Sequential {total_trades/seq_wall_time:.0f} vs Parallel {total_trades/par_wall_time:.0f} trades/sec")
    
    return speedup > 1.0, speedup

def main():
    """Quick test with real data sample"""
    
    print("⚡ QUICK REAL DATA PARALLELIZATION TEST")
    print("=" * 50)
    
    # Load small sample of real data
    sample_data = load_sample_real_data(sample_size=8000)  # Small sample for speed
    if not sample_data:
        print("❌ Cannot load real data sample")
        return False
    
    # Create multiple datasets
    datasets = create_multiple_datasets_from_sample(sample_data, n_datasets=4)
    
    # Quick comparison test
    success, speedup = quick_test_comparison(datasets, window_seconds=5.0)
    
    print(f"\n🎯 QUICK CONCLUSION:")
    print(f"   Real data speedup: {speedup:.2f}x")
    
    if success:
        print("   ✅ Parallelization shows benefits with real data!")
    else:
        print("   📊 Sequential processing still preferred")
    
    return success

if __name__ == "__main__":
    main()