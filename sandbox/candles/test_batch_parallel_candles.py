#!/usr/bin/env python3
"""
Test Batch Parallel GPU Candles vs Sequential Implementation
Compare performance and validate results are identical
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
    print("❌ CuPy not available - using NumPy fallback")
    cp = np
    GPU_AVAILABLE = False

def create_test_datasets(n_datasets=8, n_trades_per_dataset=50000):
    """Create multiple test datasets for comparison"""
    
    print(f"📊 Creating {n_datasets} test datasets with {n_trades_per_dataset:,} trades each...")
    
    datasets = {}
    currency_pairs = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", 
                      "USDCAD", "NZDUSD", "EURJPY", "GBPJPY", "EURGBP"]
    
    base_prices = {"EURUSD": 1.2000, "GBPUSD": 1.3500, "USDJPY": 110.00, 
                   "USDCHF": 0.9200, "AUDUSD": 0.7500, "USDCAD": 1.2500,
                   "NZDUSD": 0.7200, "EURJPY": 132.00, "GBPJPY": 148.50, "EURGBP": 0.8900}
    
    for i in range(n_datasets):
        pair = currency_pairs[i % len(currency_pairs)]
        np.random.seed(42 + i)  # Different seed per dataset
        
        # Create realistic trading data
        base_times = np.arange(0, n_trades_per_dataset // 10, 0.1)
        timestamps = []
        prices = []
        volumes = []
        
        current_price = base_prices.get(pair, 1.0000)
        
        for base_time in base_times:
            n_trades_in_window = np.random.randint(1, 6)
            
            for j in range(n_trades_in_window):
                trade_time = base_time + np.random.uniform(0, 0.1)
                timestamps.append(trade_time)
                
                # Random walk price
                volatility = 0.0001 if "JPY" not in pair else 0.01
                price_change = np.random.normal(0, volatility)
                current_price += price_change
                prices.append(current_price)
                
                # Random volume
                volume = np.random.exponential(1000)
                volumes.append(volume)
        
        datasets[f"{pair}_{i}"] = {
            'timestamps': np.array(timestamps),
            'prices': np.array(prices),
            'volumes': np.array(volumes)
        }
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"   Created {len(datasets)} datasets with {total_trades:,} total trades")
    
    return datasets

def gpu_candles_sequential_original(timestamps, prices, volumes, window_seconds=5.0):
    """Original sequential implementation from sandbox"""
    
    # Move to GPU if available
    if GPU_AVAILABLE:
        timestamps_gpu = cp.array(timestamps)
        prices_gpu = cp.array(prices)
        volumes_gpu = cp.array(volumes)
    else:
        timestamps_gpu = timestamps
        prices_gpu = prices
        volumes_gpu = volumes
    
    # Pre-sort by timestamp
    sort_idx = cp.argsort(timestamps_gpu) if GPU_AVAILABLE else np.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    # Create time bins and digitize
    start_time = float(cp.min(sorted_timestamps) if GPU_AVAILABLE else np.min(sorted_timestamps))
    end_time = float(cp.max(sorted_timestamps) if GPU_AVAILABLE else np.max(sorted_timestamps))
    bin_edges = cp.arange(start_time, end_time + window_seconds, window_seconds) if GPU_AVAILABLE else np.arange(start_time, end_time + window_seconds, window_seconds)
    n_bins = len(bin_edges) - 1
    
    bin_indices = (cp.digitize(sorted_timestamps, bin_edges) if GPU_AVAILABLE else np.digitize(sorted_timestamps, bin_edges)) - 1
    
    # Extract OHLCV using sequential for loop
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32) if GPU_AVAILABLE else np.zeros((n_bins, 5), dtype=np.float32)
    
    for i in range(n_bins):
        mask = bin_indices == i
        
        if (cp.any(mask) if GPU_AVAILABLE else np.any(mask)):
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            
            ohlcv[i, 0] = bin_prices[0]          # Open
            ohlcv[i, 1] = cp.max(bin_prices) if GPU_AVAILABLE else np.max(bin_prices)     # High
            ohlcv[i, 2] = cp.min(bin_prices) if GPU_AVAILABLE else np.min(bin_prices)     # Low
            ohlcv[i, 3] = bin_prices[-1]        # Close
            ohlcv[i, 4] = cp.sum(bin_volumes) if GPU_AVAILABLE else np.sum(bin_volumes)   # Volume
    
    return {
        'ohlcv': ohlcv,
        'bin_edges': bin_edges,
        'n_bins': n_bins,
        'trades_processed': len(timestamps)
    }

def gpu_candles_batch_parallel(datasets_batch, window_seconds=5.0):
    """
    Batch parallel implementation - process multiple datasets simultaneously
    Each dataset runs the same for loop but on separate GPU streams/threads
    """
    
    print(f"🚀 BATCH PARALLEL: Processing {len(datasets_batch)} datasets simultaneously")
    
    # Thread-local storage for GPU streams if available
    thread_local = threading.local()
    
    def process_single_dataset_on_stream(pair_data_tuple):
        """Process one dataset - potentially on dedicated GPU stream"""
        pair, data = pair_data_tuple
        
        start_time = time.time()
        
        if GPU_AVAILABLE:
            # Create dedicated CUDA stream for this thread
            if not hasattr(thread_local, 'stream'):
                thread_local.stream = cp.cuda.Stream()
            
            with thread_local.stream:
                # Same logic as sequential but on dedicated stream
                result = gpu_candles_sequential_original(
                    data['timestamps'], data['prices'], data['volumes'], window_seconds
                )
                # Ensure stream completes
                thread_local.stream.synchronize()
        else:
            # CPU fallback - still benefits from parallel execution
            result = gpu_candles_sequential_original(
                data['timestamps'], data['prices'], data['volumes'], window_seconds
            )
        
        process_time = time.time() - start_time
        result['processing_time'] = process_time
        
        return pair, result
    
    # Execute all datasets in parallel using ThreadPoolExecutor
    overall_start = time.time()
    
    # Use number of GPU SMs or CPU cores as max workers
    max_workers = min(len(datasets_batch), 8)  # Reasonable limit
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all datasets for parallel processing
        futures = [
            executor.submit(process_single_dataset_on_stream, (pair, data))
            for pair, data in datasets_batch.items()
        ]
        
        # Collect results as they complete
        results = {}
        for future in futures:
            pair, result = future.result()
            results[pair] = result
    
    overall_time = time.time() - overall_start
    
    # Add timing summary
    individual_times = [result['processing_time'] for result in results.values()]
    total_sequential_time = sum(individual_times)
    
    print(f"✅ BATCH PARALLEL completed:")
    print(f"   Overall wall time: {overall_time:.3f}s")
    print(f"   Total sequential time: {total_sequential_time:.3f}s") 
    print(f"   Parallelization efficiency: {total_sequential_time/overall_time:.1f}x")
    
    return results, overall_time

def run_sequential_benchmark(datasets, window_seconds=5.0):
    """Run sequential processing benchmark"""
    
    print(f"📊 SEQUENTIAL: Processing {len(datasets)} datasets one by one")
    
    results = {}
    overall_start = time.time()
    
    for i, (pair, data) in enumerate(datasets.items(), 1):
        start_time = time.time()
        
        result = gpu_candles_sequential_original(
            data['timestamps'], data['prices'], data['volumes'], window_seconds
        )
        
        process_time = time.time() - start_time
        result['processing_time'] = process_time
        results[pair] = result
        
        print(f"   {i:2d}. {pair}: {result['trades_processed']:,} trades in {process_time:.3f}s")
    
    overall_time = time.time() - overall_start
    
    print(f"✅ SEQUENTIAL completed in {overall_time:.3f}s total")
    
    return results, overall_time

def validate_results_identical(results_seq, results_par):
    """Validate that sequential and parallel results are identical"""
    
    print(f"\n🔍 VALIDATING RESULTS IDENTICAL...")
    
    all_identical = True
    
    for pair in results_seq.keys():
        if pair not in results_par:
            print(f"❌ Missing pair in parallel results: {pair}")
            all_identical = False
            continue
        
        seq_ohlcv = results_seq[pair]['ohlcv']
        par_ohlcv = results_par[pair]['ohlcv']
        
        # Convert to numpy for comparison
        if GPU_AVAILABLE:
            seq_ohlcv = cp.asnumpy(seq_ohlcv)
            par_ohlcv = cp.asnumpy(par_ohlcv)
        
        # Check shapes match
        if seq_ohlcv.shape != par_ohlcv.shape:
            print(f"❌ {pair}: Shape mismatch - Seq: {seq_ohlcv.shape}, Par: {par_ohlcv.shape}")
            all_identical = False
            continue
        
        # Check values are identical (within floating point precision)
        if not np.allclose(seq_ohlcv, par_ohlcv, rtol=1e-6, atol=1e-8):
            print(f"❌ {pair}: OHLCV values differ")
            # Show first difference
            diff = np.abs(seq_ohlcv - par_ohlcv)
            max_diff_idx = np.unravel_index(np.argmax(diff), diff.shape)
            print(f"   Max difference at {max_diff_idx}: {diff[max_diff_idx]}")
            print(f"   Seq value: {seq_ohlcv[max_diff_idx]}")
            print(f"   Par value: {par_ohlcv[max_diff_idx]}")
            all_identical = False
            continue
        
        # Check other metadata
        if (results_seq[pair]['n_bins'] != results_par[pair]['n_bins'] or
            results_seq[pair]['trades_processed'] != results_par[pair]['trades_processed']):
            print(f"❌ {pair}: Metadata mismatch")
            all_identical = False
            continue
        
        print(f"✅ {pair}: Results identical")
    
    if all_identical:
        print(f"🎉 ALL RESULTS IDENTICAL - Parallel implementation is correct!")
    else:
        print(f"❌ RESULTS DIFFER - Need to debug parallel implementation")
    
    return all_identical

def display_performance_comparison(seq_time, par_time, datasets):
    """Display detailed performance comparison"""
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"\n📊 PERFORMANCE COMPARISON")
    print("=" * 70)
    print(f"Dataset count: {len(datasets)}")
    print(f"Total trades: {total_trades:,}")
    print(f"GPU available: {'Yes' if GPU_AVAILABLE else 'No (CPU fallback)'}")
    print()
    print(f"Sequential time:    {seq_time:.3f}s")
    print(f"Batch parallel time: {par_time:.3f}s")
    print(f"Speedup: {seq_time/par_time:.1f}x")
    print()
    print(f"Sequential rate:    {total_trades/(seq_time*1000):.1f}K trades/ms")
    print(f"Parallel rate:      {total_trades/(par_time*1000):.1f}K trades/ms")
    print("=" * 70)

def main():
    """Main test function"""
    
    print("🧪 BATCH PARALLEL GPU CANDLES TEST")
    print("=" * 60)
    
    # Create test datasets
    n_datasets = 8
    n_trades_per_dataset = 30000  # Smaller for testing
    datasets = create_test_datasets(n_datasets, n_trades_per_dataset)
    
    window_seconds = 5.0
    
    print(f"\n🔄 Testing with {window_seconds}s candles...")
    
    # Run sequential benchmark
    print(f"\n" + "="*60)
    results_sequential, time_sequential = run_sequential_benchmark(datasets, window_seconds)
    
    # Run batch parallel benchmark  
    print(f"\n" + "="*60)
    results_parallel, time_parallel = gpu_candles_batch_parallel(datasets, window_seconds)
    
    # Validate results are identical
    validation_passed = validate_results_identical(results_sequential, results_parallel)
    
    # Display performance comparison
    display_performance_comparison(time_sequential, time_parallel, datasets)
    
    # Final summary
    print(f"\n🎯 TEST SUMMARY:")
    print(f"✅ Implementation: {'PASSED' if validation_passed else 'FAILED'}")
    print(f"🚀 Speedup achieved: {time_sequential/time_parallel:.1f}x")
    
    if GPU_AVAILABLE and validation_passed:
        print(f"🎉 Batch parallel GPU candles working correctly!")
    elif not GPU_AVAILABLE and validation_passed:
        print(f"🎉 Batch parallel CPU candles working correctly!")
    else:
        print(f"❌ Need to debug implementation")
    
    return validation_passed, time_sequential/time_parallel

if __name__ == "__main__":
    success, speedup = main()
    print(f"\n{'🎉 SUCCESS' if success else '❌ FAILED'} - Speedup: {speedup:.1f}x")