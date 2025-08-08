#!/usr/bin/env python3
"""
Final GPU Parallelization Test using pre-processed CSV data
Quick test with actual market data from sandbox/candles
"""

import time
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

try:
    import cupy as cp
    print("✅ CuPy available")
    GPU_AVAILABLE = True
except ImportError:
    print("❌ CuPy not available") 
    cp = np
    GPU_AVAILABLE = False

def load_csv_data():
    """Load the original_trades.csv data"""
    
    print("📂 Loading original_trades.csv...")
    
    try:
        # Load CSV data
        df = pd.read_csv('original_trades.csv')
        
        # Convert timestamp to seconds since start
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        start_time = df['timestamp'].iloc[0]
        timestamps = (df['timestamp'] - start_time).dt.total_seconds().values
        
        prices = df['price'].values
        volumes = df['volume'].values
        
        print(f"✅ Loaded CSV data:")
        print(f"   Trades: {len(timestamps):,}")
        print(f"   Time span: {timestamps[-1] - timestamps[0]:.1f} seconds")
        print(f"   Price range: {prices.min():.6f} - {prices.max():.6f}")
        
        return {
            'timestamps': timestamps.astype(np.float32),
            'prices': prices.astype(np.float32),
            'volumes': volumes.astype(np.float32)
        }
        
    except Exception as e:
        print(f"❌ Failed to load CSV data: {e}")
        return None

def create_datasets_from_csv(csv_data, n_datasets=4):
    """Create multiple datasets by repeating and slightly modifying the CSV data"""
    
    print(f"🔧 Creating {n_datasets} datasets from CSV data...")
    
    datasets = {}
    
    for i in range(n_datasets):
        # Create variations by shifting time and slightly modifying prices
        time_shift = i * 3600  # 1 hour shifts
        price_shift = i * 0.001  # Small price shifts
        
        timestamps = csv_data['timestamps'] + time_shift
        prices = csv_data['prices'] + price_shift
        volumes = csv_data['volumes'] * (0.8 + 0.4 * np.random.random())  # Volume variations
        
        datasets[f"csv_variant_{i+1}"] = {
            'timestamps': timestamps,
            'prices': prices,
            'volumes': volumes
        }
        
        print(f"   Variant {i+1}: {len(timestamps):,} trades (shifted +{time_shift}s, +{price_shift:.3f} price)")
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"✅ Created {total_trades:,} total trades from CSV data")
    
    return datasets

def gpu_candles_csv(timestamps, prices, volumes, window_seconds=5.0):
    """GPU candles processing for CSV data"""
    
    start_time = time.time()
    
    # Move to GPU
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Sort (should already be sorted, but ensure)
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
    
    # OHLCV extraction - the loop we're testing for parallelization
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

def test_csv_sequential(datasets, window_seconds=5.0):
    """Sequential test with CSV data"""
    
    print(f"\n📊 SEQUENTIAL TEST - CSV Data ({window_seconds}s candles)")
    print("-" * 50)
    
    start_time = time.time()
    results = {}
    total_loop_time = 0
    
    for name, data in datasets.items():
        result = gpu_candles_csv(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        results[name] = result
        total_loop_time += result['loop_time']
        
        print(f"   {name}: {result['trades']:,} trades → {result['active_bins']}/{result['n_bins']} active bins " +
              f"({result['total_time']:.3f}s)")
    
    wall_time = time.time() - start_time
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"\n📊 Sequential Results:")
    print(f"   Wall time: {wall_time:.3f}s")
    print(f"   Total loop time: {total_loop_time:.3f}s")
    print(f"   Processing rate: {total_trades/wall_time:.0f} trades/sec")
    
    return results, wall_time, total_loop_time

def test_csv_parallel(datasets, window_seconds=5.0, max_workers=4):
    """Parallel test with CSV data"""
    
    print(f"\n🚀 PARALLEL TEST - CSV Data ({max_workers} workers)")
    print("-" * 50)
    
    def process_csv_dataset(item):
        name, data = item
        result = gpu_candles_csv(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        return name, result
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_csv_dataset, item) for item in datasets.items()]
        
        results = {}
        total_loop_time = 0
        
        for future in futures:
            name, result = future.result()
            results[name] = result
            total_loop_time += result['loop_time']
            
            print(f"   {name}: {result['trades']:,} trades → {result['active_bins']}/{result['n_bins']} active bins " +
                  f"({result['total_time']:.3f}s)")
    
    wall_time = time.time() - start_time
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"\n📊 Parallel Results:")
    print(f"   Wall time: {wall_time:.3f}s")
    print(f"   Total loop time: {total_loop_time:.3f}s")
    print(f"   Processing rate: {total_trades/wall_time:.0f} trades/sec")
    
    return results, wall_time, total_loop_time

def analyze_csv_results(seq_wall, par_wall, seq_loop, par_loop, datasets):
    """Analyze results from CSV data test"""
    
    print(f"\n🔬 CSV DATA ANALYSIS")
    print("=" * 40)
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    speedup = seq_wall / par_wall
    
    print(f"📊 Performance with Real Market Data (CSV):")
    print(f"   Source: original_trades.csv (sandbox/candles)")
    print(f"   Total trades processed: {total_trades:,}")
    print(f"   Sequential: {seq_wall:.3f}s ({total_trades/seq_wall:.0f} trades/sec)")
    print(f"   Parallel:   {par_wall:.3f}s ({total_trades/par_wall:.0f} trades/sec)")
    print(f"   Speedup:    {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    
    print(f"\n⚡ OHLCV Loop Performance:")
    print(f"   Sequential loop: {seq_loop:.3f}s")
    print(f"   Parallel loop:   {par_loop:.3f}s")
    print(f"   Loop speedup:    {seq_loop/par_loop:.2f}x")
    
    print(f"\n💡 Final Answer for GPU Parallelization:")
    if speedup > 1.2:
        print("   ✅ EFFECTIVE: GPU batch parallelization works with real data!")
        print("   📈 Recommendation: Use parallel processing for multiple datasets")
        return "EFFECTIVE"
    elif speedup > 1.0:
        print("   📊 MARGINAL: Small benefits from parallelization")
        print("   💭 Consider based on specific use case")
        return "MARGINAL"
    else:
        print("   ❌ INEFFECTIVE: Sequential processing is better")
        print("   📉 GPU overhead dominates - stick with sequential")
        return "INEFFECTIVE"

def main():
    """Main CSV data test"""
    
    print("🚀 FINAL GPU PARALLELIZATION TEST - CSV DATA")
    print("=" * 60)
    print("Using real market data from sandbox/candles/original_trades.csv")
    
    # Load CSV data
    csv_data = load_csv_data()
    if not csv_data:
        print("❌ Cannot load CSV data")
        return False
    
    # Create test datasets
    datasets = create_datasets_from_csv(csv_data, n_datasets=4)
    
    # Run tests with 5-second candles (good balance)
    window_seconds = 5.0
    
    # Sequential test
    seq_results, seq_wall, seq_loop = test_csv_sequential(datasets, window_seconds)
    
    # Parallel test
    par_results, par_wall, par_loop = test_csv_parallel(datasets, window_seconds)
    
    # Analysis
    conclusion = analyze_csv_results(seq_wall, par_wall, seq_loop, par_loop, datasets)
    
    # Final summary
    print(f"\n🎯 FINAL CONCLUSION FOR GPU PARALLELIZATION:")
    print("=" * 60)
    print(f"Result: {conclusion}")
    
    success = conclusion in ["EFFECTIVE", "MARGINAL"]
    speedup = seq_wall / par_wall
    
    print(f"Speedup achieved: {speedup:.2f}x")
    print(f"Data source: Real market trades from sandbox/candles")
    
    if success:
        print("✅ GPU batch parallelization has merit for multiple datasets")
    else:
        print("📊 Sequential GPU processing remains optimal")
    
    return success

if __name__ == "__main__":
    success = main()
    print(f"\n{'🎉 PARALLELIZATION RECOMMENDED' if success else '📊 SEQUENTIAL PROCESSING OPTIMAL'}")