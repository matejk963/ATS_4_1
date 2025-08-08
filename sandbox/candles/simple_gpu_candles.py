#!/usr/bin/env python3
"""
Simple GPU Candles Creation using cp.digitize()
Pre-sort data, digitize, extract OHLCV - clean and efficient
"""

import time
import numpy as np

try:
    import cupy as cp
    print("✅ CuPy available")
except ImportError:
    print("❌ CuPy not available")
    exit(1)

def create_sample_trading_data(n_trades=100000, currency_pair="EURUSD"):
    """Create realistic trading data with multiple trades per second for a single currency pair"""
    np.random.seed(42 + hash(currency_pair) % 1000)  # Different seed per pair
    
    # Create timestamps with multiple trades per second
    base_times = np.arange(0, n_trades // 10, 0.1)  # Every 0.1 seconds
    # Add random sub-second timing
    timestamps = []
    prices = []
    volumes = []
    
    # Different base prices for different pairs
    base_prices = {
        "EURUSD": 1.2000, "GBPUSD": 1.3500, "USDJPY": 110.00, "USDCHF": 0.9200, "AUDUSD": 0.7500,
        "USDCAD": 1.2500, "NZDUSD": 0.7200, "EURJPY": 132.00, "GBPJPY": 148.50, "EURGBP": 0.8900
    }
    base_price = base_prices.get(currency_pair, 1.0000)
    current_price = base_price
    
    for base_time in base_times:
        # 1-5 trades per 0.1 second window
        n_trades_in_window = np.random.randint(1, 6)
        
        for i in range(n_trades_in_window):
            # Random timing within the 0.1s window
            trade_time = base_time + np.random.uniform(0, 0.1)
            timestamps.append(trade_time)
            
            # Random walk price movement (different volatility per pair)
            volatility = 0.0001 if "JPY" not in currency_pair else 0.01
            price_change = np.random.normal(0, volatility)
            current_price += price_change
            prices.append(current_price)
            
            # Random volume
            volume = np.random.exponential(1000)
            volumes.append(volume)
    
    return np.array(timestamps), np.array(prices), np.array(volumes)

def create_multiple_trading_datasets(n_arrays=10, n_trades_per_array=50000):
    """Create multiple trading datasets for different currency pairs"""
    currency_pairs = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", 
                      "USDCAD", "NZDUSD", "EURJPY", "GBPJPY", "EURGBP"]
    
    datasets = {}
    
    print(f"📊 Creating {n_arrays} trading datasets...")
    for i in range(n_arrays):
        pair = currency_pairs[i % len(currency_pairs)]
        timestamps, prices, volumes = create_sample_trading_data(n_trades_per_array, pair)
        datasets[pair] = {
            'timestamps': timestamps,
            'prices': prices, 
            'volumes': volumes
        }
        print(f"   {i+1:2d}. {pair}: {len(timestamps):,} trades")
    
    return datasets

def gpu_candles_simple(timestamps, prices, volumes, window_seconds=5.0, pair_name=""):
    """
    Simple GPU candle creation:
    1. Pre-sort by timestamp
    2. Use cp.digitize for time binning  
    3. Extract OHLCV with boolean masking
    """
    
    # Move to GPU
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    
    total_start = time.time()
    
    # Step 1: Pre-sort by timestamp (ensures chronological order)
    sort_start = time.time()
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    sort_time = time.time() - sort_start
    
    # Step 2: Create time bins and digitize
    digitize_start = time.time()
    start_time = float(cp.min(sorted_timestamps))
    end_time = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_time, end_time + window_seconds, window_seconds)
    n_bins = len(bin_edges) - 1
    
    # Digitize - assign each trade to a time bin
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    cp.cuda.Stream.null.synchronize()
    digitize_time = time.time() - digitize_start
    
    # Step 3: Extract OHLCV using boolean masking
    ohlcv_start = time.time()
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)  # [Open, High, Low, Close, Volume]
    
    for i in range(n_bins):
        mask = bin_indices == i
        
        if cp.any(mask):
            # Extract trades for this time bin (chronologically ordered)
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            
            # OHLCV calculation - chronologically correct
            ohlcv[i, 0] = bin_prices[0]          # Open (first trade chronologically)
            ohlcv[i, 1] = cp.max(bin_prices)     # High (highest price)
            ohlcv[i, 2] = cp.min(bin_prices)     # Low (lowest price)
            ohlcv[i, 3] = bin_prices[-1]        # Close (last trade chronologically)
            ohlcv[i, 4] = cp.sum(bin_volumes)    # Volume (total volume)
    
    cp.cuda.Stream.null.synchronize()
    ohlcv_time = time.time() - ohlcv_start
    total_time = time.time() - total_start
    
    return {
        'ohlcv': ohlcv,
        'bin_edges': bin_edges,
        'n_bins': n_bins,
        'times': {
            'sort': sort_time,
            'digitize': digitize_time,
            'ohlcv': ohlcv_time,
            'total': total_time
        },
        'trades_processed': len(timestamps)
    }

def gpu_candles_multiple_arrays(datasets, window_seconds=5.0):
    """
    Process multiple trading arrays to create candles for each currency pair
    """
    print(f"\n🚀 Processing {len(datasets)} arrays for {window_seconds}s candles...")
    print("=" * 70)
    
    results = {}
    total_trades = 0
    overall_start = time.time()
    
    # Process each currency pair
    for i, (pair, data) in enumerate(datasets.items(), 1):
        print(f"\n{i:2d}. Processing {pair} ({len(data['timestamps']):,} trades)...")
        
        # Process single array
        result = gpu_candles_simple(
            data['timestamps'], 
            data['prices'], 
            data['volumes'], 
            window_seconds, 
            pair
        )
        
        results[pair] = result
        total_trades += result['trades_processed']
        
        # Show individual results
        times = result['times']
        print(f"    Sort: {times['sort']*1000:.1f}ms | Digitize: {times['digitize']*1000:.1f}ms | " +
              f"OHLCV: {times['ohlcv']*1000:.1f}ms | Total: {times['total']*1000:.1f}ms")
        print(f"    Created {result['n_bins']} candles | Rate: {result['trades_processed']/(times['total']*1000):.1f}K trades/ms")
    
    overall_time = time.time() - overall_start
    
    # Overall summary
    print(f"\n🎯 OVERALL PERFORMANCE SUMMARY:")
    print("=" * 70)
    print(f"Currency pairs processed: {len(datasets)}")
    print(f"Total trades processed: {total_trades:,}")
    print(f"Total processing time: {overall_time:.3f}s")
    print(f"Overall processing rate: {total_trades/(overall_time*1000):.1f}K trades/ms")
    
    # Aggregate timing breakdown
    total_sort_time = sum(result['times']['sort'] for result in results.values())
    total_digitize_time = sum(result['times']['digitize'] for result in results.values())
    total_ohlcv_time = sum(result['times']['ohlcv'] for result in results.values())
    
    print(f"\nAggregate timing breakdown:")
    print(f"  Total sort time:     {total_sort_time*1000:.1f}ms ({total_sort_time/overall_time*100:.1f}%)")
    print(f"  Total digitize time: {total_digitize_time*1000:.1f}ms ({total_digitize_time/overall_time*100:.1f}%)")
    print(f"  Total OHLCV time:    {total_ohlcv_time*1000:.1f}ms ({total_ohlcv_time/overall_time*100:.1f}%)")
    
    return results

def display_sample_candles_multiple(results, window_seconds, n_samples=3):
    """Display sample candles from multiple currency pairs"""
    
    print(f"\n📈 Sample {window_seconds}s Candles from Each Currency Pair:")
    print("=" * 80)
    
    for pair, result in results.items():
        ohlcv = result['ohlcv']
        bin_edges = result['bin_edges']
        
        print(f"\n{pair} (showing first {n_samples} candles with trades):")
        print("-" * 70)
        print("Bin | Start Time | Open      | High      | Low       | Close     | Volume")
        print("-" * 70)
        
        ohlcv_cpu = cp.asnumpy(ohlcv)
        bin_edges_cpu = cp.asnumpy(bin_edges)
        
        sample_count = 0
        for i in range(len(ohlcv_cpu)):
            o, h, l, c, v = ohlcv_cpu[i]
            
            # Only show candles with actual trades
            if v > 0 and sample_count < n_samples:
                start_time = bin_edges_cpu[i]
                print(f"{i:3d} | {start_time:8.1f}s | {o:.5f} | {h:.5f} | {l:.5f} | {c:.5f} | {v:8.0f}")
                sample_count += 1
        
        # Summary for this pair
        valid_candles = ohlcv_cpu[ohlcv_cpu[:, 4] > 0]
        total_volume = float(cp.sum(ohlcv[:, 4]))
        
        print(f"     Total: {len(ohlcv_cpu)} candles | Active: {len(valid_candles)} | " + 
              f"Volume: {total_volume:,.0f}")

def display_performance_comparison(results):
    """Display performance comparison across currency pairs"""
    
    print(f"\n⚡ Performance Comparison Across Currency Pairs:")
    print("=" * 80)
    print("Pair    | Trades   | Sort(ms) | Digitize(ms) | OHLCV(ms) | Total(ms) | Rate(K/ms)")
    print("-" * 80)
    
    for pair, result in results.items():
        trades = result['trades_processed']
        times = result['times']
        rate = trades / (times['total'] * 1000)
        
        print(f"{pair:7} | {trades:8,} | {times['sort']*1000:8.1f} | " +
              f"{times['digitize']*1000:11.1f} | {times['ohlcv']*1000:9.1f} | " +
              f"{times['total']*1000:9.1f} | {rate:9.1f}")
    
    print("-" * 80)

def main():
    print("🚀 Multi-Array GPU Candles Creation Test")
    print("=" * 50)
    
    # Create multiple trading datasets
    n_arrays = 10
    n_trades_per_array = 50000
    datasets = create_multiple_trading_datasets(n_arrays, n_trades_per_array)
    
    print(f"\nDataset summary:")
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"Total arrays: {n_arrays}")
    print(f"Total trades across all pairs: {total_trades:,}")
    
    # Check if any datasets need sorting
    unsorted_count = 0
    for pair, data in datasets.items():
        if not np.all(data['timestamps'][:-1] <= data['timestamps'][1:]):
            unsorted_count += 1
    
    if unsorted_count > 0:
        print(f"⚠️  {unsorted_count} datasets are NOT chronologically sorted - will demonstrate sorting")
    else:
        print("✅ All datasets are chronologically sorted")
    
    # Process all arrays
    window_seconds = 5.0  # 5-second candles
    results = gpu_candles_multiple_arrays(datasets, window_seconds)
    
    # Display results
    display_sample_candles_multiple(results, window_seconds, n_samples=3)
    display_performance_comparison(results)
    
    print(f"\n✅ Multi-array GPU candles creation completed successfully!")
    print(f"📊 Processed {len(datasets)} currency pairs with {total_trades:,} total trades")
    
    # Memory cleanup check
    mempool = cp.get_default_memory_pool()
    print(f"🧹 Final GPU memory pool: {mempool.used_bytes()/1e6:.1f} MB")

if __name__ == "__main__":
    main()