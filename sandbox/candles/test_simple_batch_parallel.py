#!/usr/bin/env python3
"""
Simple and working test for batch parallel GPU candles
Focus on correctness and clear performance measurement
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

def create_test_datasets(n_datasets=6, n_trades=50000):
    """Create simple test datasets"""
    datasets = {}
    pairs = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD"]
    
    for i in range(n_datasets):
        pair = pairs[i % len(pairs)]
        np.random.seed(42 + i)
        
        # Simple data generation
        timestamps = np.sort(np.random.uniform(0, 1800, n_trades))  # 30 min of data
        prices = 1.2000 + np.cumsum(np.random.normal(0, 0.0001, n_trades))
        volumes = np.random.exponential(1000, n_trades)
        
        datasets[f"{pair}_{i}"] = {
            'timestamps': timestamps,
            'prices': prices,
            'volumes': volumes
        }
    
    return datasets

def gpu_candles_working(timestamps, prices, volumes, window_seconds=5.0):
    """Working GPU candles implementation with proper CuPy usage"""
    
    # Move to GPU
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Sort data
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    # Create bins
    start_time = float(cp.min(sorted_timestamps))
    end_time = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_time, end_time + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    # OHLCV extraction - fixed CuPy assignment
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    
    for i in range(n_bins):
        mask = bin_indices == i
        if cp.any(mask):
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            
            # Proper CuPy assignment
            ohlcv[i, 0] = bin_prices[0]          # Open
            ohlcv[i, 1] = cp.max(bin_prices)     # High
            ohlcv[i, 2] = cp.min(bin_prices)     # Low
            ohlcv[i, 3] = bin_prices[-1]        # Close
            ohlcv[i, 4] = cp.sum(bin_volumes)    # Volume
    
    # Synchronize
    cp.cuda.Stream.null.synchronize()
    
    return {
        'ohlcv': ohlcv,
        'n_bins': n_bins,
        'trades': len(timestamps)
    }

def benchmark_sequential(datasets, window_seconds):
    """Benchmark sequential processing"""
    print(f"📊 Sequential benchmark...")
    
    start_time = time.time()
    results = {}
    
    for pair, data in datasets.items():
        result = gpu_candles_working(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        results[pair] = result
    
    total_time = time.time() - start_time
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"   Sequential: {total_time:.3f}s, {total_trades/(total_time*1000):.1f}K trades/ms")
    return results, total_time

def benchmark_parallel(datasets, window_seconds, max_workers=4):
    """Benchmark parallel processing"""
    print(f"📊 Parallel benchmark ({max_workers} workers)...")
    
    def process_one(item):
        pair, data = item
        result = gpu_candles_working(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        return pair, result
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_one, item) for item in datasets.items()]
        results = dict([future.result() for future in futures])
    
    total_time = time.time() - start_time
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"   Parallel:   {total_time:.3f}s, {total_trades/(total_time*1000):.1f}K trades/ms")
    return results, total_time

def validate_results_match(results1, results2):
    """Quick validation that results are identical"""
    for pair in results1:
        ohlcv1 = cp.asnumpy(results1[pair]['ohlcv']) if GPU_AVAILABLE else results1[pair]['ohlcv']
        ohlcv2 = cp.asnumpy(results2[pair]['ohlcv']) if GPU_AVAILABLE else results2[pair]['ohlcv']
        
        if not np.allclose(ohlcv1, ohlcv2, rtol=1e-6):
            return False
    return True

def run_test():
    """Run the simple batch parallel test"""
    
    print("🧪 SIMPLE BATCH PARALLEL TEST")
    print("=" * 50)
    
    # Test different scenarios
    scenarios = [
        {"datasets": 4, "trades": 30000, "window": 10.0},
        {"datasets": 6, "trades": 50000, "window": 5.0}, 
        {"datasets": 8, "trades": 40000, "window": 3.0},
    ]
    
    best_speedup = 0
    
    for i, scenario in enumerate(scenarios, 1):
        print(f"\nScenario {i}: {scenario['datasets']} datasets × {scenario['trades']:,} trades, {scenario['window']}s windows")
        print("-" * 50)
        
        # Create datasets
        datasets = create_test_datasets(scenario['datasets'], scenario['trades'])
        total_trades = sum(len(data['timestamps']) for data in datasets.values())
        print(f"Total trades: {total_trades:,}")
        
        # Benchmark sequential
        results_seq, time_seq = benchmark_sequential(datasets, scenario['window'])
        
        # Benchmark parallel
        results_par, time_par = benchmark_parallel(datasets, scenario['window'])
        
        # Validate results match
        if validate_results_match(results_seq, results_par):
            print("✅ Results validation: PASSED")
        else:
            print("❌ Results validation: FAILED")
            continue
        
        # Calculate speedup
        speedup = time_seq / time_par
        print(f"🚀 Speedup: {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
        
        if speedup > best_speedup:
            best_speedup = speedup
    
    print(f"\n" + "=" * 50)
    print(f"🏆 BEST SPEEDUP ACHIEVED: {best_speedup:.2f}x")
    
    if best_speedup > 1.0:
        print("✅ Batch parallelization shows benefits!")
        return True
    else:
        print("⚠️  Limited speedup - GPU overhead may dominate")
        return False

if __name__ == "__main__":
    success = run_test()
    print(f"\n{'🎉 SUCCESS' if success else '📊 ANALYSIS COMPLETE'}")