#!/usr/bin/env python3
"""
Find the optimal dataset size where batch parallelization shows clear benefits
Test multiple scenarios with different dataset sizes and configurations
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

def create_medium_datasets(n_datasets=8, n_trades_per_dataset=75000):
    """Create medium-sized datasets for optimal parallelization testing"""
    
    datasets = {}
    pairs = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD", "EURJPY"]
    
    print(f"📊 Creating {n_datasets} medium datasets ({n_trades_per_dataset:,} trades each)...")
    
    for i in range(n_datasets):
        pair = pairs[i % len(pairs)]
        np.random.seed(42 + i)
        
        # Generate timestamps over longer time period for more bins
        time_span = 3600  # 1 hour of data
        timestamps = np.sort(np.random.uniform(0, time_span, n_trades_per_dataset))
        
        # Random walk prices
        base_price = 1.2000 if "EUR" in pair else 110.0 if "JPY" in pair else 1.0000
        price_changes = np.random.normal(0, 0.0001, n_trades_per_dataset)
        prices = base_price + np.cumsum(price_changes)
        
        # Random volumes
        volumes = np.random.exponential(1000, n_trades_per_dataset)
        
        datasets[f"{pair}_{i}"] = {
            'timestamps': timestamps,
            'prices': prices,
            'volumes': volumes
        }
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"   ✅ Created {total_trades:,} total trades across {len(datasets)} datasets")
    return datasets

def gpu_candles_simple(timestamps, prices, volumes, window_seconds=5.0):
    """Simplified GPU candles implementation"""
    
    # Move to GPU
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Sort and bin
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    start_time = float(cp.min(sorted_timestamps))
    end_time = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_time, end_time + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    # OHLCV extraction
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    
    for i in range(n_bins):
        mask = bin_indices == i
        if cp.any(mask):
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            ohlcv[i] = [bin_prices[0], cp.max(bin_prices), cp.min(bin_prices), 
                       bin_prices[-1], cp.sum(bin_volumes)]
    
    cp.cuda.Stream.null.synchronize()
    
    return {
        'ohlcv': ohlcv,
        'n_bins': n_bins,
        'trades_processed': len(timestamps)
    }

def run_sequential_test(datasets, window_seconds):
    """Run sequential processing"""
    
    print(f"📊 Sequential processing ({len(datasets)} datasets, {window_seconds}s windows)...")
    
    start_time = time.time()
    results = {}
    
    for pair, data in datasets.items():
        result = gpu_candles_simple(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        results[pair] = result
    
    total_time = time.time() - start_time
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"   ✅ Sequential: {total_time:.3f}s ({total_trades/(total_time*1000):.1f}K trades/ms)")
    
    return results, total_time

def run_batch_parallel_test(datasets, window_seconds, max_workers=4):
    """Run batch parallel processing"""
    
    print(f"📊 Batch parallel processing ({max_workers} workers)...")
    
    def process_dataset(pair_data):
        pair, data = pair_data
        result = gpu_candles_simple(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        return pair, result
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_dataset, (pair, data)) for pair, data in datasets.items()]
        results = {pair: result for pair, result in [future.result() for future in futures]}
    
    total_time = time.time() - start_time
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"   ✅ Parallel: {total_time:.3f}s ({total_trades/(total_time*1000):.1f}K trades/ms)")
    
    return results, total_time

def test_different_configurations():
    """Test multiple configurations to find optimal parallelization scenario"""
    
    print("🧪 TESTING BATCH PARALLELIZATION ACROSS DIFFERENT CONFIGURATIONS")
    print("=" * 80)
    
    test_configs = [
        {"datasets": 4, "trades": 50000, "window": 10.0, "workers": 4},
        {"datasets": 8, "trades": 75000, "window": 5.0, "workers": 4}, 
        {"datasets": 8, "trades": 100000, "window": 2.0, "workers": 4},
        {"datasets": 12, "trades": 60000, "window": 5.0, "workers": 6},
    ]
    
    best_speedup = 0
    best_config = None
    
    for i, config in enumerate(test_configs, 1):
        print(f"\n📊 TEST {i}/4: {config['datasets']} datasets × {config['trades']:,} trades, {config['window']}s windows")
        print("-" * 60)
        
        # Create datasets for this configuration
        datasets = create_medium_datasets(config['datasets'], config['trades'])
        total_trades = sum(len(data['timestamps']) for data in datasets.values())
        
        # Run sequential test
        results_seq, time_seq = run_sequential_test(datasets, config['window'])
        
        # Run parallel test
        results_par, time_par = run_batch_parallel_test(datasets, config['window'], config['workers'])
        
        # Calculate speedup
        speedup = time_seq / time_par
        
        print(f"\n   📊 Results:")
        print(f"      Sequential: {time_seq:.3f}s")
        print(f"      Parallel:   {time_par:.3f}s")
        print(f"      Speedup:    {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
        print(f"      Total trades: {total_trades:,}")
        
        if speedup > best_speedup:
            best_speedup = speedup
            best_config = config
        
        # Quick validation that results are the same
        first_pair = list(datasets.keys())[0]
        seq_ohlcv = cp.asnumpy(results_seq[first_pair]['ohlcv']) if GPU_AVAILABLE else results_seq[first_pair]['ohlcv']
        par_ohlcv = cp.asnumpy(results_par[first_pair]['ohlcv']) if GPU_AVAILABLE else results_par[first_pair]['ohlcv']
        
        if np.allclose(seq_ohlcv, par_ohlcv, rtol=1e-6):
            print(f"      Validation: ✅ Results identical")
        else:
            print(f"      Validation: ❌ Results differ!")
    
    print(f"\n" + "=" * 80)
    print(f"🏆 BEST PERFORMANCE:")
    if best_speedup > 1.0:
        print(f"   Configuration: {best_config}")
        print(f"   Speedup: {best_speedup:.2f}x")
        print(f"   🎉 Batch parallelization shows clear benefits!")
    else:
        print(f"   Best speedup: {best_speedup:.2f}x")
        print(f"   ⚠️  No configuration showed significant speedup")
        print(f"   💡 May need larger datasets or different GPU optimization")
    
    return best_speedup > 1.0, best_speedup, best_config

def run_gpu_memory_analysis():
    """Analyze GPU memory usage patterns"""
    
    if not GPU_AVAILABLE:
        print("⚠️ GPU not available - skipping memory analysis")
        return
    
    print(f"\n🔍 GPU MEMORY ANALYSIS")
    print("-" * 40)
    
    mempool = cp.get_default_memory_pool()
    
    print(f"Initial GPU memory: {mempool.used_bytes()/1e6:.1f} MB")
    
    # Test with one large dataset
    large_dataset = create_medium_datasets(1, 100000)
    pair, data = list(large_dataset.items())[0]
    
    print(f"Created dataset: {mempool.used_bytes()/1e6:.1f} MB")
    
    # Process it
    result = gpu_candles_simple(data['timestamps'], data['prices'], data['volumes'], 5.0)
    
    print(f"After processing: {mempool.used_bytes()/1e6:.1f} MB")
    print(f"Processed {result['trades_processed']:,} trades → {result['n_bins']} candles")

def main():
    """Main test runner"""
    
    print("🚀 OPTIMAL BATCH PARALLEL GPU CANDLES TESTING")
    print("=" * 60)
    
    if GPU_AVAILABLE:
        # Run GPU memory analysis
        run_gpu_memory_analysis()
    
    # Test different configurations
    success, best_speedup, best_config = test_different_configurations()
    
    # Summary
    print(f"\n🎯 FINAL SUMMARY:")
    print("=" * 60)
    
    if success:
        print(f"✅ Batch parallelization is EFFECTIVE")
        print(f"🏆 Best speedup: {best_speedup:.2f}x")
        print(f"⚙️  Optimal config: {best_config}")
        print(f"💡 Recommendation: Use batch parallel for large-scale processing")
    else:
        print(f"⚠️  Batch parallelization shows limited benefits")
        print(f"📊 Best achieved: {best_speedup:.2f}x")
        print(f"💭 Possible reasons:")
        print(f"   • GPU overhead dominates for these dataset sizes")
        print(f"   • Memory bandwidth is not the bottleneck")
        print(f"   • Need even larger datasets or different parallelization approach")
    
    return success

if __name__ == "__main__":
    main()