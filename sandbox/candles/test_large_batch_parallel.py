#!/usr/bin/env python3
"""
Test Batch Parallel GPU Candles with LARGE datasets to see true parallelization benefits
"""

import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import threading

try:
    import cupy as cp
    print("✅ CuPy available")
    GPU_AVAILABLE = True
except ImportError:
    print("❌ CuPy not available")
    cp = np
    GPU_AVAILABLE = False

def create_large_test_datasets(n_datasets=10, n_trades_per_dataset=200000):
    """Create large test datasets to see parallelization benefits"""
    
    print(f"📊 Creating {n_datasets} LARGE datasets with {n_trades_per_dataset:,} trades each...")
    
    datasets = {}
    currency_pairs = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", 
                      "USDCAD", "NZDUSD", "EURJPY", "GBPJPY", "EURGBP"]
    
    base_prices = {"EURUSD": 1.2000, "GBPUSD": 1.3500, "USDJPY": 110.00, 
                   "USDCHF": 0.9200, "AUDUSD": 0.7500, "USDCAD": 1.2500,
                   "NZDUSD": 0.7200, "EURJPY": 132.00, "GBPJPY": 148.50, "EURGBP": 0.8900}
    
    for i in range(n_datasets):
        pair = currency_pairs[i % len(currency_pairs)]
        np.random.seed(42 + i)
        
        print(f"   Creating {pair}_{i}... ", end="", flush=True)
        start_time = time.time()
        
        # Create timestamps with high frequency (much larger dataset)
        base_times = np.arange(0, n_trades_per_dataset // 20, 0.05)  # Every 0.05 seconds
        timestamps = []
        prices = []
        volumes = []
        
        current_price = base_prices.get(pair, 1.0000)
        
        for base_time in base_times:
            # Many more trades per window for larger dataset
            n_trades_in_window = np.random.randint(3, 12)  # 3-12 trades per 0.05s
            
            for j in range(n_trades_in_window):
                trade_time = base_time + np.random.uniform(0, 0.05)
                timestamps.append(trade_time)
                
                # Random walk with more realistic parameters
                volatility = 0.00005 if "JPY" not in pair else 0.005
                price_change = np.random.normal(0, volatility)
                current_price += price_change
                prices.append(current_price)
                
                # Larger volume ranges
                volume = np.random.exponential(2000) + 500
                volumes.append(volume)
        
        datasets[f"{pair}_{i}"] = {
            'timestamps': np.array(timestamps),
            'prices': np.array(prices), 
            'volumes': np.array(volumes)
        }
        
        creation_time = time.time() - start_time
        actual_trades = len(timestamps)
        print(f"{actual_trades:,} trades in {creation_time:.2f}s")
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"   📈 Created {len(datasets)} datasets with {total_trades:,} total trades")
    
    return datasets

def gpu_candles_sequential_original(timestamps, prices, volumes, window_seconds=5.0):
    """Original sequential implementation - optimized for larger datasets"""
    
    # Move to GPU
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Pre-sort by timestamp
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    # Create time bins and digitize
    start_time = float(cp.min(sorted_timestamps))
    end_time = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_time, end_time + window_seconds, window_seconds)
    n_bins = len(bin_edges) - 1
    
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    
    # Extract OHLCV using sequential for loop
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
    
    # Synchronize before returning
    cp.cuda.Stream.null.synchronize()
    
    return {
        'ohlcv': ohlcv,
        'bin_edges': bin_edges,
        'n_bins': n_bins,
        'trades_processed': len(timestamps)
    }

def gpu_candles_optimized_batch_parallel(datasets_batch, window_seconds=5.0):
    """
    Optimized batch parallel - better GPU stream management for large datasets
    """
    
    print(f"🚀 OPTIMIZED BATCH PARALLEL: Processing {len(datasets_batch)} large datasets")
    
    # Pre-allocate GPU streams for efficiency
    n_streams = min(len(datasets_batch), 4)  # Limit concurrent GPU streams
    streams = [cp.cuda.Stream() for _ in range(n_streams)]
    stream_idx = 0
    
    def process_dataset_optimized(pair_data_tuple):
        """Process dataset with optimized GPU stream usage"""
        nonlocal stream_idx
        pair, data = pair_data_tuple
        
        # Get dedicated stream for this dataset
        current_stream = streams[stream_idx % n_streams]
        stream_idx += 1
        
        start_time = time.time()
        
        with current_stream:
            result = gpu_candles_sequential_original(
                data['timestamps'], data['prices'], data['volumes'], window_seconds
            )
            # Ensure this stream completes before next dataset uses it
            current_stream.synchronize()
        
        process_time = time.time() - start_time
        result['processing_time'] = process_time
        
        return pair, result
    
    overall_start = time.time()
    
    # Use fewer workers to avoid GPU resource contention
    max_workers = min(len(datasets_batch), 4)
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_dataset_optimized, (pair, data))
            for pair, data in datasets_batch.items()
        ]
        
        results = {}
        completed = 0
        
        for future in futures:
            pair, result = future.result()
            results[pair] = result
            completed += 1
            print(f"   ✅ {completed}/{len(datasets_batch)}: {pair} - {result['trades_processed']:,} trades in {result['processing_time']:.3f}s ({result['trades_processed']/(result['processing_time']*1000):.1f}K trades/ms)")
    
    overall_time = time.time() - overall_start
    
    # Cleanup streams
    for stream in streams:
        stream.synchronize()
    
    individual_times = [result['processing_time'] for result in results.values()]
    total_sequential_time = sum(individual_times)
    
    print(f"✅ OPTIMIZED BATCH PARALLEL completed:")
    print(f"   Overall wall time: {overall_time:.3f}s")
    print(f"   Sum of individual times: {total_sequential_time:.3f}s")
    print(f"   Parallelization efficiency: {total_sequential_time/overall_time:.1f}x")
    
    return results, overall_time

def run_sequential_large_benchmark(datasets, window_seconds=5.0):
    """Sequential processing for large datasets"""
    
    print(f"📊 SEQUENTIAL: Processing {len(datasets)} large datasets sequentially")
    
    results = {}
    overall_start = time.time()
    
    for i, (pair, data) in enumerate(datasets.items(), 1):
        print(f"   Processing {pair}... ", end="", flush=True)
        start_time = time.time()
        
        result = gpu_candles_sequential_original(
            data['timestamps'], data['prices'], data['volumes'], window_seconds
        )
        
        process_time = time.time() - start_time
        result['processing_time'] = process_time
        results[pair] = result
        
        print(f"{result['trades_processed']:,} trades in {process_time:.3f}s ({result['trades_processed']/(process_time*1000):.1f}K trades/ms)")
    
    overall_time = time.time() - overall_start
    
    print(f"✅ SEQUENTIAL completed in {overall_time:.3f}s total")
    
    return results, overall_time

def main_large_test():
    """Test with large datasets to see true parallelization benefits"""
    
    print("🧪 LARGE BATCH PARALLEL GPU CANDLES TEST")
    print("=" * 70)
    
    # Create large datasets
    n_datasets = 8  
    n_trades_per_dataset = 150000  # Much larger datasets
    datasets = create_large_test_datasets(n_datasets, n_trades_per_dataset)
    
    window_seconds = 1.0  # Smaller window = more bins = more work per dataset
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"\n📊 Test Configuration:")
    print(f"   Datasets: {len(datasets)}")
    print(f"   Total trades: {total_trades:,}")
    print(f"   Window size: {window_seconds}s")
    print(f"   GPU streams: Up to 4 concurrent")
    
    # Run sequential benchmark
    print(f"\n" + "="*70)
    results_sequential, time_sequential = run_sequential_large_benchmark(datasets, window_seconds)
    
    # Run optimized batch parallel
    print(f"\n" + "="*70)
    results_parallel, time_parallel = gpu_candles_optimized_batch_parallel(datasets, window_seconds)
    
    # Performance comparison
    speedup = time_sequential / time_parallel
    seq_rate = total_trades / (time_sequential * 1000)
    par_rate = total_trades / (time_parallel * 1000)
    
    print(f"\n📊 LARGE DATASET PERFORMANCE RESULTS")
    print("=" * 70)
    print(f"Total trades processed: {total_trades:,}")
    print(f"Sequential time:        {time_sequential:.3f}s")
    print(f"Parallel time:          {time_parallel:.3f}s")
    print(f"Speedup achieved:       {speedup:.2f}x")
    print()
    print(f"Sequential rate:        {seq_rate:.1f}K trades/ms")
    print(f"Parallel rate:          {par_rate:.1f}K trades/ms")
    print()
    
    if speedup > 1.0:
        print(f"🎉 SUCCESS: {speedup:.2f}x speedup achieved with large datasets!")
        print(f"✅ Batch parallelization is effective for large-scale processing")
    else:
        print(f"⚠️  Still getting {speedup:.2f}x - may need even larger datasets or optimization")
    
    print("=" * 70)
    
    return speedup > 1.0, speedup

if __name__ == "__main__":
    success, speedup = main_large_test()
    print(f"\n{'🎉 BATCH PARALLELIZATION SUCCESSFUL' if success else '📊 NEEDS MORE OPTIMIZATION'}")
    print(f"Final speedup: {speedup:.2f}x")