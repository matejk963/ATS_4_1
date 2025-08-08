#!/usr/bin/env python3
"""
Real Data Parallelization Test - Using dem08_25_tr_ba_data.parquet
Test GPU parallelization with actual backtest data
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

def load_dem08_data():
    """Load the specific dem08_25_tr_ba_data.parquet file"""
    
    file_path = "/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data/dem08_25_tr_ba_data.parquet"
    
    print(f"📂 Loading dem08_25 real data...")
    
    try:
        timestamps, prices, volumes, file_info = load_and_normalize_backtest_data(file_path)
        
        # Convert timestamps to seconds for GPU processing
        timestamps_seconds = timestamps.astype('datetime64[ns]').astype(np.float64) / 1e9
        
        print(f"✅ Loaded dem08_25 data:")
        print(f"   Trades: {len(timestamps):,}")
        print(f"   Price range: {prices.min():.4f} - {prices.max():.4f}")
        print(f"   Time span: {(timestamps[-1] - timestamps[0]) / np.timedelta64(1, 'h'):.1f} hours")
        
        return {
            'timestamps': timestamps_seconds.astype(np.float32),
            'prices': prices.astype(np.float32),
            'volumes': volumes.astype(np.float32),
            'original_count': len(timestamps)
        }
        
    except Exception as e:
        print(f"❌ Failed to load dem08_25 data: {e}")
        return None

def create_data_subsets(real_data, n_subsets=4):
    """Create multiple subsets from the real data for parallel testing"""
    
    total_trades = len(real_data['timestamps'])
    subset_size = total_trades // n_subsets
    
    print(f"🔧 Creating {n_subsets} subsets from real data ({subset_size:,} trades each)...")
    
    datasets = {}
    
    for i in range(n_subsets):
        start_idx = i * subset_size
        end_idx = start_idx + subset_size if i < n_subsets - 1 else total_trades
        
        datasets[f"dem08_subset_{i+1}"] = {
            'timestamps': real_data['timestamps'][start_idx:end_idx],
            'prices': real_data['prices'][start_idx:end_idx], 
            'volumes': real_data['volumes'][start_idx:end_idx]
        }
        
        print(f"   Subset {i+1}: {end_idx - start_idx:,} trades")
    
    total_subset_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"✅ Created {total_subset_trades:,} total trades across {n_subsets} subsets")
    
    return datasets

def gpu_candles_real_data(timestamps, prices, volumes, window_seconds=5.0):
    """GPU candles processing for real data"""
    
    start_time = time.time()
    
    # Transfer to GPU
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    # Sort by timestamp (critical for OHLC accuracy)
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    
    # Create time bins
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    
    # OHLCV extraction - the for loop we're testing
    ohlcv_start = time.time()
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
    ohlcv_time = time.time() - ohlcv_start
    total_time = time.time() - start_time
    
    return {
        'ohlcv': ohlcv,
        'n_bins': n_bins,
        'trades': len(timestamps),
        'ohlcv_time': ohlcv_time,
        'total_time': total_time,
        'trades_per_second': len(timestamps) / total_time
    }

def test_sequential_real_data(datasets, window_seconds):
    """Sequential processing test with real data"""
    
    print(f"\n📊 SEQUENTIAL TEST - Real Data ({window_seconds}s candles)")
    print("-" * 50)
    
    start_time = time.time()
    results = {}
    total_ohlcv_time = 0
    
    for name, data in datasets.items():
        print(f"   Processing {name}... ", end="", flush=True)
        
        result = gpu_candles_real_data(
            data['timestamps'], data['prices'], data['volumes'], window_seconds
        )
        results[name] = result
        total_ohlcv_time += result['ohlcv_time']
        
        print(f"{result['trades']:,} trades → {result['n_bins']} candles " +
              f"({result['trades_per_second']:.0f} trades/sec)")
    
    wall_time = time.time() - start_time
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"\n📊 Sequential Results:")
    print(f"   Wall time: {wall_time:.3f}s")
    print(f"   Total OHLCV time: {total_ohlcv_time:.3f}s")
    print(f"   Overall rate: {total_trades/wall_time:.0f} trades/sec")
    
    return results, wall_time, total_ohlcv_time

def test_parallel_real_data(datasets, window_seconds, max_workers=4):
    """Parallel processing test with real data"""
    
    print(f"\n🚀 PARALLEL TEST - Real Data ({max_workers} workers)")
    print("-" * 50)
    
    def process_subset(item):
        name, data = item
        result = gpu_candles_real_data(
            data['timestamps'], data['prices'], data['volumes'], window_seconds
        )
        return name, result
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_subset, item) for item in datasets.items()]
        
        results = {}
        total_ohlcv_time = 0
        
        for future in futures:
            name, result = future.result()
            results[name] = result
            total_ohlcv_time += result['ohlcv_time']
            
            print(f"   ✅ {name}: {result['trades']:,} trades → {result['n_bins']} candles " +
                  f"({result['trades_per_second']:.0f} trades/sec)")
    
    wall_time = time.time() - start_time
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"\n📊 Parallel Results:")
    print(f"   Wall time: {wall_time:.3f}s")
    print(f"   Total OHLCV time: {total_ohlcv_time:.3f}s")
    print(f"   Overall rate: {total_trades/wall_time:.0f} trades/sec")
    
    return results, wall_time, total_ohlcv_time

def analyze_real_data_results(seq_wall, par_wall, seq_ohlcv, par_ohlcv, datasets, window_seconds):
    """Analyze results with real data context"""
    
    print(f"\n🔬 REAL DATA ANALYSIS")
    print("=" * 50)
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    speedup = seq_wall / par_wall
    
    print(f"📊 Performance with Real Market Data:")
    print(f"   Dataset: dem08_25_tr_ba_data.parquet")
    print(f"   Total trades: {total_trades:,}")
    print(f"   Candle granularity: {window_seconds}s")
    print(f"   Sequential time: {seq_wall:.3f}s ({total_trades/seq_wall:.0f} trades/sec)")
    print(f"   Parallel time:   {par_wall:.3f}s ({total_trades/par_wall:.0f} trades/sec)")
    print(f"   Speedup: {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    
    print(f"\n⚡ OHLCV Loop Analysis:")
    print(f"   Sequential OHLCV time: {seq_ohlcv:.3f}s")
    print(f"   Parallel OHLCV time:   {par_ohlcv:.3f}s")
    print(f"   Loop speedup: {seq_ohlcv/par_ohlcv:.2f}x")
    
    # Calculate estimated bins
    first_dataset = list(datasets.values())[0]
    time_span = first_dataset['timestamps'][-1] - first_dataset['timestamps'][0]
    estimated_bins = int(time_span / window_seconds)
    
    print(f"\n📊 Real Data Characteristics:")
    print(f"   Time span per subset: ~{time_span:.0f} seconds ({time_span/3600:.1f} hours)")
    print(f"   Estimated bins per subset: ~{estimated_bins}")
    print(f"   Average trades per bin: ~{len(first_dataset['timestamps'])/estimated_bins:.1f}")
    
    print(f"\n💡 Conclusion for Real Data:")
    if speedup > 1.1:
        print("   ✅ Parallelization effective with real market data")
        return "SUCCESS"
    elif speedup > 0.9:
        print("   📊 Parallelization neutral with real market data") 
        return "NEUTRAL"
    else:
        print("   ⚠️  Sequential processing better for real market data")
        return "SEQUENTIAL_BETTER"

def main():
    """Main test with real dem08_25 data"""
    
    print("🚀 REAL DATA GPU PARALLELIZATION TEST")
    print("=" * 60)
    print("Using: dem08_25_tr_ba_data.parquet")
    
    # Load real data
    real_data = load_dem08_data()
    if not real_data:
        print("❌ Cannot proceed without real data")
        return False
    
    # Create subsets for parallel testing
    datasets = create_data_subsets(real_data, n_subsets=4)
    
    # Test with different granularities
    test_granularities = [1.0, 5.0, 10.0]  # 1s, 5s, 10s candles
    
    best_speedup = 0
    best_granularity = None
    
    for window_seconds in test_granularities:
        print(f"\n" + "="*60)
        print(f"🕒 TESTING {window_seconds}s CANDLES")
        print("="*60)
        
        # Sequential test
        seq_results, seq_wall, seq_ohlcv = test_sequential_real_data(datasets, window_seconds)
        
        # Parallel test
        par_results, par_wall, par_ohlcv = test_parallel_real_data(datasets, window_seconds)
        
        # Analysis
        result = analyze_real_data_results(seq_wall, par_wall, seq_ohlcv, par_ohlcv, datasets, window_seconds)
        
        speedup = seq_wall / par_wall
        if speedup > best_speedup:
            best_speedup = speedup
            best_granularity = window_seconds
    
    # Final summary
    print(f"\n🎯 FINAL RESULTS WITH REAL DATA")
    print("=" * 60)
    print(f"Best speedup: {best_speedup:.2f}x at {best_granularity}s granularity")
    
    if best_speedup > 1.1:
        print("✅ REAL DATA CONCLUSION: Parallelization is effective")
        return True
    else:
        print("📊 REAL DATA CONCLUSION: Sequential processing preferred")
        return False

if __name__ == "__main__":
    success = main()
    print(f"\n{'🎉 PARALLELIZATION WORKS WITH REAL DATA' if success else '📊 SEQUENTIAL OPTIMAL FOR REAL DATA'}")