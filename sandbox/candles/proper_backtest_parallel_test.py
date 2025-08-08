#!/usr/bin/env python3
"""
Proper Backtest Data GPU Parallelization Test
Use the real 2.5 months of parquet data for authentic testing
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

def load_single_parquet_efficiently(file_name="deq3_25_tr_ba_data.parquet"):
    """Load one parquet file efficiently for GPU testing"""
    
    data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
    file_path = data_dir / file_name
    
    print(f"📂 Loading {file_name} directly...")
    print(f"   File size: {file_path.stat().st_size / 1e6:.1f} MB")
    
    try:
        start_time = time.time()
        
        # Load parquet directly with pandas (faster than the custom loader)
        df = pd.read_parquet(file_path)
        load_time = time.time() - start_time
        
        print(f"   Loaded in {load_time:.2f}s: {len(df):,} total rows")
        
        # Quick data processing
        process_start = time.time()
        
        # Handle timestamp column (index vs 'index' column)
        if df.index.dtype.kind == 'M':  # DatetimeIndex
            timestamps = df.index.values
        elif 'index' in df.columns:
            timestamps = pd.to_datetime(df['index']).values
        else:
            raise ValueError("No timestamp column found")
        
        # Filter clean trades (non-NaN price and volume)
        clean_mask = ~(pd.isna(df['price']) | pd.isna(df['volume']))
        
        clean_df = df[clean_mask]
        clean_timestamps = timestamps[clean_mask]
        
        process_time = time.time() - process_start
        
        print(f"   Processed in {process_time:.2f}s: {len(clean_df):,} clean trades ({len(clean_df)/len(df)*100:.1f}%)")
        
        # Convert to seconds from start
        start_timestamp = clean_timestamps[0]
        timestamps_seconds = (clean_timestamps - start_timestamp).astype('timedelta64[ns]').astype(np.float64) / 1e9
        
        time_span_hours = (clean_timestamps[-1] - clean_timestamps[0]) / np.timedelta64(1, 'h')
        
        print(f"   Time span: {time_span_hours:.1f} hours")
        print(f"   Price range: {clean_df['price'].min():.4f} - {clean_df['price'].max():.4f}")
        
        return {
            'timestamps': timestamps_seconds.astype(np.float32),
            'prices': clean_df['price'].values.astype(np.float32),
            'volumes': clean_df['volume'].values.astype(np.float32),
            'file_info': f"{file_name}_{len(clean_df)}trades",
            'total_trades': len(clean_df),
            'time_span_hours': time_span_hours
        }
        
    except Exception as e:
        print(f"❌ Failed to load {file_name}: {e}")
        return None

def split_data_for_parallel_test(data, n_chunks=4):
    """Split large dataset into chunks for parallel testing"""
    
    total_trades = data['total_trades']
    chunk_size = total_trades // n_chunks
    
    print(f"🔧 Splitting {total_trades:,} trades into {n_chunks} chunks ({chunk_size:,} trades each)...")
    
    chunks = {}
    
    for i in range(n_chunks):
        start_idx = i * chunk_size
        end_idx = start_idx + chunk_size if i < n_chunks - 1 else total_trades
        
        actual_size = end_idx - start_idx
        
        chunks[f"chunk_{i+1}"] = {
            'timestamps': data['timestamps'][start_idx:end_idx],
            'prices': data['prices'][start_idx:end_idx],
            'volumes': data['volumes'][start_idx:end_idx]
        }
        
        # Calculate time span for this chunk
        time_span = data['timestamps'][end_idx-1] - data['timestamps'][start_idx]
        print(f"   Chunk {i+1}: {actual_size:,} trades over {time_span/3600:.1f} hours")
    
    return chunks

def gpu_candles_backtest_data(timestamps, prices, volumes, window_seconds=5.0):
    """GPU candles processing for real backtest data"""
    
    process_start = time.time()
    
    # Transfer to GPU
    transfer_start = time.time()
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    transfer_time = time.time() - transfer_start
    
    # Sort (should already be sorted in backtest data)
    sort_start = time.time()
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    sort_time = time.time() - sort_start
    
    # Binning
    bin_start = time.time()
    start_t = float(cp.min(sorted_timestamps))
    end_t = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_t, end_t + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    bin_time = time.time() - bin_start
    
    # OHLCV extraction - THE LOOP WE'RE TESTING FOR PARALLELIZATION
    ohlcv_start = time.time()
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
    ohlcv_time = time.time() - ohlcv_start
    total_time = time.time() - process_start
    
    return {
        'n_bins': n_bins,
        'active_bins': active_bins,
        'trades': len(timestamps),
        'timing': {
            'transfer': transfer_time,
            'sort': sort_time,
            'binning': bin_time,
            'ohlcv': ohlcv_time,
            'total': total_time
        }
    }

def test_sequential_backtest(chunks, window_seconds=5.0):
    """Sequential test with real backtest data chunks"""
    
    print(f"\n📊 SEQUENTIAL TEST - Real Backtest Data ({window_seconds}s candles)")
    print("-" * 60)
    
    start_time = time.time()
    results = {}
    total_ohlcv_time = 0
    
    for name, data in chunks.items():
        print(f"   Processing {name}... ", end="", flush=True)
        
        result = gpu_candles_backtest_data(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        results[name] = result
        total_ohlcv_time += result['timing']['ohlcv']
        
        timing = result['timing']
        print(f"{result['trades']:,} trades → {result['active_bins']:,}/{result['n_bins']:,} bins " +
              f"({timing['total']:.3f}s, OHLCV: {timing['ohlcv']:.3f}s)")
    
    wall_time = time.time() - start_time
    total_trades = sum(result['trades'] for result in results.values())
    
    print(f"\n📊 Sequential Results:")
    print(f"   Wall time: {wall_time:.3f}s")
    print(f"   Total OHLCV time: {total_ohlcv_time:.3f}s")
    print(f"   Processing rate: {total_trades/wall_time:.0f} trades/sec")
    
    return results, wall_time, total_ohlcv_time

def test_parallel_backtest(chunks, window_seconds=5.0, max_workers=4):
    """Parallel test with real backtest data chunks"""
    
    print(f"\n🚀 PARALLEL TEST - Real Backtest Data ({max_workers} workers)")
    print("-" * 60)
    
    def process_chunk_parallel(item):
        name, data = item
        result = gpu_candles_backtest_data(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        return name, result
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_chunk_parallel, item) for item in chunks.items()]
        
        results = {}
        total_ohlcv_time = 0
        
        for future in futures:
            name, result = future.result()
            results[name] = result
            total_ohlcv_time += result['timing']['ohlcv']
            
            timing = result['timing']
            print(f"   ✅ {name}: {result['trades']:,} trades → {result['active_bins']:,}/{result['n_bins']:,} bins " +
                  f"({timing['total']:.3f}s, OHLCV: {timing['ohlcv']:.3f}s)")
    
    wall_time = time.time() - start_time
    total_trades = sum(result['trades'] for result in results.values())
    
    print(f"\n📊 Parallel Results:")
    print(f"   Wall time: {wall_time:.3f}s")
    print(f"   Total OHLCV time: {total_ohlcv_time:.3f}s")
    print(f"   Processing rate: {total_trades/wall_time:.0f} trades/sec")
    
    return results, wall_time, total_ohlcv_time

def analyze_backtest_results(seq_wall, par_wall, seq_ohlcv, par_ohlcv, data_info):
    """Analyze results with proper backtest data"""
    
    print(f"\n🔬 REAL BACKTEST DATA ANALYSIS")
    print("=" * 50)
    
    speedup = seq_wall / par_wall
    
    print(f"📊 Performance with 2.5 Months of Real Market Data:")
    print(f"   Source: {data_info['file_info']}")
    print(f"   Dataset: {data_info['total_trades']:,} trades over {data_info['time_span_hours']:.1f} hours")
    print(f"   Sequential: {seq_wall:.3f}s ({data_info['total_trades']/seq_wall:.0f} trades/sec)")
    print(f"   Parallel:   {par_wall:.3f}s ({data_info['total_trades']/par_wall:.0f} trades/sec)")
    print(f"   Speedup:    {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    
    print(f"\n⚡ OHLCV Loop Performance:")
    print(f"   Sequential OHLCV: {seq_ohlcv:.3f}s")
    print(f"   Parallel OHLCV:   {par_ohlcv:.3f}s")
    print(f"   Loop speedup:     {seq_ohlcv/par_ohlcv:.2f}x")
    
    print(f"\n💡 Conclusion for Real 2.5-Month Dataset:")
    if speedup > 1.2:
        print("   ✅ EFFECTIVE: GPU parallelization works with substantial backtest data")
        return "EFFECTIVE"
    elif speedup > 1.0:
        print("   📊 MARGINAL: Some benefits with large-scale real data")
        return "MARGINAL"
    else:
        print("   ⚠️  OVERHEAD: Even with large datasets, sequential is better")
        return "INEFFECTIVE"

def main():
    """Main test with proper backtest data"""
    
    print("🚀 PROPER BACKTEST DATA GPU PARALLELIZATION TEST")
    print("=" * 70)
    print("Testing with real 2.5 months of market data")
    
    # Load one substantial backtest file
    data = load_single_parquet_efficiently("deq3_25_tr_ba_data.parquet")  # ~70K trades
    if not data:
        print("❌ Failed to load backtest data")
        return False
    
    # Split into chunks for parallel testing
    chunks = split_data_for_parallel_test(data, n_chunks=4)
    
    # Test with 5-second candles (good balance for this timeframe)
    window_seconds = 5.0
    print(f"\nTesting with {window_seconds}s candles...")
    
    # Sequential test
    seq_results, seq_wall, seq_ohlcv = test_sequential_backtest(chunks, window_seconds)
    
    # Parallel test
    par_results, par_wall, par_ohlcv = test_parallel_backtest(chunks, window_seconds)
    
    # Analysis
    conclusion = analyze_backtest_results(seq_wall, par_wall, seq_ohlcv, par_ohlcv, data)
    
    print(f"\n🎯 FINAL VERDICT FOR GPU PARALLELIZATION:")
    print("=" * 70)
    print(f"Result: {conclusion}")
    print(f"Speedup: {seq_wall/par_wall:.2f}x")
    print(f"Dataset: Real {data['time_span_hours']:.1f}-hour market data")
    
    success = conclusion in ["EFFECTIVE", "MARGINAL"]
    
    if success:
        print("✅ GPU batch parallelization justified for large backtest datasets")
    else:
        print("📊 Sequential processing remains optimal even for large datasets")
    
    return success

if __name__ == "__main__":
    success = main()
    print(f"\n{'🎉 PARALLELIZATION WORKS WITH REAL DATA' if success else '📊 SEQUENTIAL OPTIMAL FOR REAL DATA'}")