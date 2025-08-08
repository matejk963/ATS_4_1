#!/usr/bin/env python3
"""
FINAL GPU PARALLELIZATION TEST - Simple and Fast
Direct answer to: Can we parallelize the GPU candles for loop?
"""

import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

try:
    import cupy as cp
    print("✅ CuPy available")
    
    # Show GPU info
    mempool = cp.get_default_memory_pool()
    print(f"   GPU memory pool: {mempool.total_bytes()/1e9:.1f} GB total")
    
    GPU_AVAILABLE = True
except ImportError:
    print("❌ CuPy not available")
    cp = np
    GPU_AVAILABLE = False

def create_quick_test_data(n_datasets=4, trades_per_dataset=20000):
    """Create quick test data for immediate results"""
    
    print(f"🔧 Creating {n_datasets} test datasets ({trades_per_dataset:,} trades each)...")
    
    datasets = {}
    
    for i in range(n_datasets):
        np.random.seed(100 + i)  # Consistent seeds
        
        # Simple data creation - prioritize speed
        timestamps = np.sort(np.random.uniform(0, 3600, trades_per_dataset))  # 1 hour
        prices = 1.2000 + np.cumsum(np.random.normal(0, 0.0001, trades_per_dataset))
        volumes = np.random.exponential(1000, trades_per_dataset)
        
        datasets[f"dataset_{i+1}"] = {
            'timestamps': timestamps.astype(np.float32),
            'prices': prices.astype(np.float32),
            'volumes': volumes.astype(np.float32)
        }
    
    total_trades = trades_per_dataset * n_datasets
    print(f"✅ Created {total_trades:,} total trades ready for testing")
    
    return datasets

def gpu_candles_fast(timestamps, prices, volumes, window_seconds=10.0):
    """Fast GPU candles implementation - focus on the for loop"""
    
    start_time = time.time()
    
    # Quick GPU operations
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Sort (GPU accelerated)
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    # Binning (GPU accelerated)
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    # THE FOR LOOP WE'RE TESTING FOR PARALLELIZATION
    loop_start = time.time()
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    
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
    
    # Synchronize and measure
    cp.cuda.Stream.null.synchronize()
    loop_time = time.time() - loop_start
    total_time = time.time() - start_time
    
    return {
        'ohlcv': ohlcv,
        'n_bins': n_bins,
        'trades': len(timestamps),
        'loop_time': loop_time,
        'total_time': total_time
    }

def test_sequential_processing(datasets, window_seconds=10.0):
    """Test sequential processing"""
    
    print(f"\n📊 SEQUENTIAL TEST")
    print("-" * 30)
    
    start_time = time.time()
    results = {}
    total_loop_time = 0
    
    for name, data in datasets.items():
        result = gpu_candles_fast(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        results[name] = result
        total_loop_time += result['loop_time']
        
        print(f"   {name}: {result['trades']:,} trades → {result['n_bins']} bins " +
              f"(loop: {result['loop_time']:.3f}s, total: {result['total_time']:.3f}s)")
    
    wall_time = time.time() - start_time
    
    print(f"📊 Sequential Results:")
    print(f"   Wall time: {wall_time:.3f}s")
    print(f"   Total loop time: {total_loop_time:.3f}s")
    
    return results, wall_time, total_loop_time

def test_parallel_processing(datasets, window_seconds=10.0, max_workers=4):
    """Test parallel processing"""
    
    print(f"\n🚀 PARALLEL TEST ({max_workers} workers)")
    print("-" * 30)
    
    def process_dataset(item):
        name, data = item
        result = gpu_candles_fast(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        return name, result
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_dataset, item) for item in datasets.items()]
        
        results = {}
        total_loop_time = 0
        
        for future in futures:
            name, result = future.result()
            results[name] = result
            total_loop_time += result['loop_time']
            
            print(f"   {name}: {result['trades']:,} trades → {result['n_bins']} bins " +
                  f"(loop: {result['loop_time']:.3f}s, total: {result['total_time']:.3f}s)")
    
    wall_time = time.time() - start_time
    
    print(f"📊 Parallel Results:")
    print(f"   Wall time: {wall_time:.3f}s")
    print(f"   Total loop time: {total_loop_time:.3f}s")
    
    return results, wall_time, total_loop_time

def validate_identical_results(seq_results, par_results):
    """Quick validation that results are identical"""
    
    for name in seq_results:
        seq_ohlcv = cp.asnumpy(seq_results[name]['ohlcv']) if GPU_AVAILABLE else seq_results[name]['ohlcv']
        par_ohlcv = cp.asnumpy(par_results[name]['ohlcv']) if GPU_AVAILABLE else par_results[name]['ohlcv']
        
        if not np.allclose(seq_ohlcv, par_ohlcv, rtol=1e-6):
            return False
    return True

def final_analysis(seq_wall, par_wall, seq_loop, par_loop, datasets):
    """Final analysis and conclusion"""
    
    print(f"\n🎯 FINAL ANALYSIS")
    print("=" * 40)
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    speedup = seq_wall / par_wall
    loop_efficiency = seq_loop / par_loop
    
    print(f"📊 Performance Results:")
    print(f"   Total trades: {total_trades:,}")
    print(f"   Sequential wall time: {seq_wall:.3f}s")
    print(f"   Parallel wall time:   {par_wall:.3f}s")
    print(f"   Wall time speedup:    {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    
    print(f"\n⚡ For Loop Analysis:")
    print(f"   Sequential loop time: {seq_loop:.3f}s")
    print(f"   Parallel loop time:   {par_loop:.3f}s")  
    print(f"   Loop efficiency:      {loop_efficiency:.2f}x")
    
    print(f"\n💡 CONCLUSIONS:")
    
    if speedup > 1.3:
        print("   ✅ EXCELLENT: Batch parallelization highly effective!")
        conclusion = "HIGH_SUCCESS"
    elif speedup > 1.1:
        print("   ✅ GOOD: Batch parallelization shows clear benefits")
        conclusion = "SUCCESS"
    elif speedup > 0.9:
        print("   📊 NEUTRAL: Batch parallelization roughly equivalent")
        conclusion = "NEUTRAL"
    else:
        print("   ⚠️  OVERHEAD: Batch parallelization adds overhead")
        conclusion = "OVERHEAD"
    
    # GPU-specific analysis
    if GPU_AVAILABLE:
        print(f"\n🔬 GPU Analysis:")
        if speedup < 0.8:
            print("   • GPU context switching overhead dominates")
            print("   • Multiple threads competing for same GPU resources")
            print("   • For loop is not the bottleneck - GPU ops are already fast")
        elif speedup > 1.2:
            print("   • GPU can handle multiple streams effectively")
            print("   • Parallelization overcomes GPU context overhead")
            print("   • Multiple datasets benefit from concurrent processing")
        else:
            print("   • GPU parallelization shows marginal benefits")
            print("   • Dataset sizes may be too small to see clear gains")
    
    return conclusion, speedup

def main():
    """Main test execution"""
    
    print("🚀 FINAL GPU PARALLELIZATION TEST")
    print("=" * 50)
    print("Question: Can we parallelize GPU candles for loop processing?")
    print()
    
    # Quick test setup
    datasets = create_quick_test_data(n_datasets=4, trades_per_dataset=20000)
    window_seconds = 10.0  # Larger windows = fewer bins = focus on core processing
    
    # Sequential test
    seq_results, seq_wall, seq_loop = test_sequential_processing(datasets, window_seconds)
    
    # Parallel test
    par_results, par_wall, par_loop = test_parallel_processing(datasets, window_seconds, max_workers=4)
    
    # Validation
    if validate_identical_results(seq_results, par_results):
        print("✅ Results validation: PASSED - Outputs are identical")
    else:
        print("❌ Results validation: FAILED - Outputs differ!")
        return False
    
    # Final analysis
    conclusion, speedup = final_analysis(seq_wall, par_wall, seq_loop, par_loop, datasets)
    
    print(f"\n🎯 ANSWER: {conclusion}")
    print(f"   Speedup achieved: {speedup:.2f}x")
    
    if conclusion in ["HIGH_SUCCESS", "SUCCESS"]:
        print(f"   ✅ YES - Batch parallelization of GPU candles is effective!")
    elif conclusion == "NEUTRAL":
        print(f"   📊 MAYBE - Depends on dataset size and use case")
    else:
        print(f"   ❌ NO - Sequential processing is more efficient")
    
    return conclusion in ["HIGH_SUCCESS", "SUCCESS"]

if __name__ == "__main__":
    success = main()
    print(f"\n{'🎉 PARALLELIZATION RECOMMENDED' if success else '📊 SEQUENTIAL RECOMMENDED'}")