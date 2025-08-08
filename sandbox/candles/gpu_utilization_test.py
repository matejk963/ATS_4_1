#!/usr/bin/env python3
"""
Comprehensive GPU Utilization Test for Batch Parallel Candles
Uses real backtest data from sandbox/candles with proper GPU monitoring
"""

import time
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import psutil
import os

try:
    import cupy as cp
    print("✅ CuPy available")
    GPU_AVAILABLE = True
except ImportError:
    print("❌ CuPy not available")
    cp = np
    GPU_AVAILABLE = False

try:
    import pynvml
    pynvml.nvmlInit()
    GPU_MONITORING = True
    print("✅ GPU monitoring (pynvml) available")
except ImportError:
    print("❌ GPU monitoring not available - install nvidia-ml-py")
    GPU_MONITORING = False

# Import the real data loader
try:
    from load_backtest_data import load_all_backtest_files
    print("✅ Backtest data loader available")
    DATA_LOADER_AVAILABLE = True
except ImportError:
    print("❌ Backtest data loader not available")
    DATA_LOADER_AVAILABLE = False

class GPUMonitor:
    """Real-time GPU utilization monitoring"""
    
    def __init__(self):
        self.monitoring = False
        self.gpu_usage = []
        self.memory_usage = []
        self.timestamps = []
        
        if GPU_MONITORING:
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    
    def start_monitoring(self):
        """Start background GPU monitoring"""
        if not GPU_MONITORING:
            return
        
        self.monitoring = True
        self.gpu_usage = []
        self.memory_usage = []
        self.timestamps = []
        
        def monitor_loop():
            while self.monitoring:
                try:
                    # Get GPU utilization
                    gpu_util = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
                    memory_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
                    
                    self.gpu_usage.append(gpu_util.gpu)
                    self.memory_usage.append(memory_info.used / memory_info.total * 100)
                    self.timestamps.append(time.time())
                    
                    time.sleep(0.1)  # Sample every 100ms
                except Exception as e:
                    print(f"GPU monitoring error: {e}")
                    break
        
        self.monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        self.monitor_thread.start()
        print("🔍 GPU monitoring started")
    
    def stop_monitoring(self):
        """Stop GPU monitoring and return results"""
        if not GPU_MONITORING:
            return {"gpu_avg": 0, "gpu_max": 0, "memory_avg": 0, "memory_max": 0}
        
        self.monitoring = False
        time.sleep(0.2)  # Allow final samples
        
        if self.gpu_usage:
            return {
                "gpu_avg": np.mean(self.gpu_usage),
                "gpu_max": np.max(self.gpu_usage),
                "memory_avg": np.mean(self.memory_usage),
                "memory_max": np.max(self.memory_usage),
                "samples": len(self.gpu_usage)
            }
        else:
            return {"gpu_avg": 0, "gpu_max": 0, "memory_avg": 0, "memory_max": 0, "samples": 0}

def gpu_candles_with_monitoring(timestamps, prices, volumes, window_seconds=5.0):
    """GPU candles with built-in performance monitoring"""
    
    process_start = time.time()
    
    # Move to GPU and measure transfer time
    transfer_start = time.time()
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    cp.cuda.Stream.null.synchronize()
    transfer_time = time.time() - transfer_start
    
    # Sorting phase
    sort_start = time.time()
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    cp.cuda.Stream.null.synchronize()
    sort_time = time.time() - sort_start
    
    # Binning phase
    bin_start = time.time()
    start_time = float(cp.min(sorted_timestamps))
    end_time = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_time, end_time + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    cp.cuda.Stream.null.synchronize()
    bin_time = time.time() - bin_start
    
    # OHLCV extraction phase (the sequential for loop)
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
    
    cp.cuda.Stream.null.synchronize()
    ohlcv_time = time.time() - ohlcv_start
    
    total_time = time.time() - process_start
    
    return {
        'ohlcv': ohlcv,
        'n_bins': n_bins,
        'trades': len(timestamps),
        'timing': {
            'transfer': transfer_time,
            'sort': sort_time,
            'binning': bin_time,
            'ohlcv': ohlcv_time,
            'total': total_time
        }
    }

def load_real_backtest_data():
    """Load real backtest data from sandbox/candles"""
    
    if not DATA_LOADER_AVAILABLE:
        print("❌ Cannot load real data - creating synthetic data instead")
        return create_synthetic_backtest_data()
    
    print("📂 Loading real backtest data...")
    
    try:
        # Load all backtest files
        all_data = load_all_backtest_files()
        
        if not all_data:
            print("❌ No backtest data found - creating synthetic data")
            return create_synthetic_backtest_data()
        
        print(f"✅ Loaded {len(all_data)} real backtest files")
        
        # Convert to the format our test expects
        datasets = {}
        for file_info, (timestamps, prices, volumes) in all_data.items():
            datasets[file_info] = {
                'timestamps': timestamps.astype('datetime64[ns]').astype(np.float64) / 1e9,  # Convert to seconds
                'prices': prices,
                'volumes': volumes
            }
        
        # Show summary
        total_trades = sum(len(data['timestamps']) for data in datasets.values())
        print(f"   📊 Total trades across all files: {total_trades:,}")
        
        for file_name, data in datasets.items():
            print(f"      {file_name}: {len(data['timestamps']):,} trades")
        
        return datasets
        
    except Exception as e:
        print(f"❌ Error loading real data: {e}")
        print("   Creating synthetic data instead...")
        return create_synthetic_backtest_data()

def create_synthetic_backtest_data():
    """Create synthetic data similar to real backtest data"""
    
    print("🔧 Creating synthetic backtest data (5 files, realistic sizes)...")
    
    datasets = {}
    file_names = ["dem07_25_tr_ba_data", "dem08_25_tr_ba_data", "dem09_25_tr_ba_data", 
                  "dem10_25_tr_ba_data", "dem11_25_tr_ba_data"]
    trade_counts = [45000, 48000, 52000, 46000, 49000]  # Realistic sizes
    
    for i, (file_name, n_trades) in enumerate(zip(file_names, trade_counts)):
        np.random.seed(42 + i)
        
        # Create realistic timestamp distribution (6 hours of trading)
        time_span = 6 * 3600  # 6 hours in seconds
        timestamps = np.sort(np.random.exponential(0.1, n_trades))
        timestamps = timestamps / np.max(timestamps) * time_span
        
        # Create realistic price walk
        base_price = 1.2000 + i * 0.0050  # Slightly different base prices
        price_changes = np.random.normal(0, 0.00008, n_trades)
        prices = base_price + np.cumsum(price_changes)
        
        # Create realistic volumes
        volumes = np.random.lognormal(7, 1.2, n_trades)  # Log-normal distribution
        
        datasets[file_name] = {
            'timestamps': timestamps,
            'prices': prices,
            'volumes': volumes
        }
        
        print(f"   {file_name}: {n_trades:,} trades")
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"✅ Created {total_trades:,} synthetic trades total")
    
    return datasets

def benchmark_sequential_with_monitoring(datasets, window_seconds=5.0):
    """Sequential benchmark with detailed GPU monitoring"""
    
    print(f"\n📊 SEQUENTIAL BENCHMARK WITH GPU MONITORING")
    print("-" * 60)
    
    monitor = GPUMonitor()
    monitor.start_monitoring()
    
    start_time = time.time()
    results = {}
    detailed_timings = []
    
    for i, (file_name, data) in enumerate(datasets.items(), 1):
        print(f"   {i}. Processing {file_name}... ", end="", flush=True)
        
        result = gpu_candles_with_monitoring(
            data['timestamps'], data['prices'], data['volumes'], window_seconds
        )
        results[file_name] = result
        detailed_timings.append(result['timing'])
        
        timing = result['timing']
        print(f"{result['trades']:,} trades → {result['n_bins']} candles in {timing['total']:.3f}s " +
              f"({result['trades']/(timing['total']*1000):.1f}K trades/ms)")
    
    total_time = time.time() - start_time
    gpu_stats = monitor.stop_monitoring()
    
    # Aggregate timing analysis
    avg_timings = {}
    for phase in ['transfer', 'sort', 'binning', 'ohlcv', 'total']:
        avg_timings[phase] = np.mean([t[phase] for t in detailed_timings])
    
    print(f"\n📊 Sequential Results:")
    print(f"   Total wall time: {total_time:.3f}s")
    print(f"   Average phase timings:")
    for phase, avg_time in avg_timings.items():
        percentage = avg_time / avg_timings['total'] * 100
        print(f"      {phase.capitalize():8}: {avg_time:.3f}s ({percentage:.1f}%)")
    
    print(f"\n🔍 GPU Utilization (Sequential):")
    print(f"   Average GPU usage: {gpu_stats['gpu_avg']:.1f}%")
    print(f"   Peak GPU usage:    {gpu_stats['gpu_max']:.1f}%")
    print(f"   Average memory:    {gpu_stats['memory_avg']:.1f}%")
    print(f"   Peak memory:       {gpu_stats['memory_max']:.1f}%")
    print(f"   Monitoring samples: {gpu_stats['samples']}")
    
    return results, total_time, gpu_stats, avg_timings

def benchmark_parallel_with_monitoring(datasets, window_seconds=5.0, max_workers=4):
    """Parallel benchmark with detailed GPU monitoring"""
    
    print(f"\n🚀 PARALLEL BENCHMARK WITH GPU MONITORING ({max_workers} workers)")
    print("-" * 60)
    
    monitor = GPUMonitor()
    monitor.start_monitoring()
    
    def process_with_detailed_monitoring(item):
        file_name, data = item
        result = gpu_candles_with_monitoring(
            data['timestamps'], data['prices'], data['volumes'], window_seconds
        )
        return file_name, result
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_with_detailed_monitoring, item) 
                  for item in datasets.items()]
        
        results = {}
        detailed_timings = []
        completed = 0
        
        for future in futures:
            file_name, result = future.result()
            results[file_name] = result
            detailed_timings.append(result['timing'])
            completed += 1
            
            timing = result['timing']
            print(f"   ✅ {completed}/{len(datasets)}: {file_name} - " +
                  f"{result['trades']:,} trades in {timing['total']:.3f}s " +
                  f"({result['trades']/(timing['total']*1000):.1f}K trades/ms)")
    
    total_time = time.time() - start_time
    gpu_stats = monitor.stop_monitoring()
    
    # Aggregate timing analysis
    avg_timings = {}
    for phase in ['transfer', 'sort', 'binning', 'ohlcv', 'total']:
        avg_timings[phase] = np.mean([t[phase] for t in detailed_timings])
    
    print(f"\n📊 Parallel Results:")
    print(f"   Total wall time: {total_time:.3f}s")
    print(f"   Average phase timings:")
    for phase, avg_time in avg_timings.items():
        percentage = avg_time / avg_timings['total'] * 100
        print(f"      {phase.capitalize():8}: {avg_time:.3f}s ({percentage:.1f}%)")
    
    print(f"\n🔍 GPU Utilization (Parallel):")
    print(f"   Average GPU usage: {gpu_stats['gpu_avg']:.1f}%")
    print(f"   Peak GPU usage:    {gpu_stats['gpu_max']:.1f}%")
    print(f"   Average memory:    {gpu_stats['memory_avg']:.1f}%")
    print(f"   Peak memory:       {gpu_stats['memory_max']:.1f}%")
    print(f"   Monitoring samples: {gpu_stats['samples']}")
    
    return results, total_time, gpu_stats, avg_timings

def analyze_gpu_utilization_comparison(seq_stats, par_stats, seq_time, par_time):
    """Analyze GPU utilization differences between sequential and parallel"""
    
    print(f"\n🔬 GPU UTILIZATION ANALYSIS")
    print("=" * 60)
    
    speedup = seq_time / par_time
    gpu_improvement = par_stats['gpu_avg'] / seq_stats['gpu_avg'] if seq_stats['gpu_avg'] > 0 else float('inf')
    memory_improvement = par_stats['memory_avg'] / seq_stats['memory_avg'] if seq_stats['memory_avg'] > 0 else float('inf')
    
    print(f"⏱️  Performance:")
    print(f"   Sequential time: {seq_time:.3f}s")
    print(f"   Parallel time:   {par_time:.3f}s")
    print(f"   Speedup:         {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    
    print(f"\n🔍 GPU Utilization:")
    print(f"   Sequential avg GPU: {seq_stats['gpu_avg']:.1f}%")
    print(f"   Parallel avg GPU:   {par_stats['gpu_avg']:.1f}%")
    print(f"   GPU improvement:    {gpu_improvement:.2f}x")
    
    print(f"\n💾 Memory Utilization:")
    print(f"   Sequential avg memory: {seq_stats['memory_avg']:.1f}%")
    print(f"   Parallel avg memory:   {par_stats['memory_avg']:.1f}%")
    print(f"   Memory improvement:    {memory_improvement:.2f}x")
    
    # Analysis insights
    print(f"\n💡 Analysis:")
    if speedup > 1.1:
        print(f"   ✅ Parallelization is EFFECTIVE ({speedup:.2f}x speedup)")
    elif speedup > 0.9:
        print(f"   📊 Parallelization is NEUTRAL ({speedup:.2f}x)")
    else:
        print(f"   ⚠️  Parallelization has OVERHEAD ({speedup:.2f}x slowdown)")
    
    if par_stats['gpu_avg'] > seq_stats['gpu_avg'] * 1.5:
        print(f"   🚀 GPU utilization significantly improved")
    elif par_stats['gpu_avg'] > seq_stats['gpu_avg'] * 1.1:
        print(f"   📈 GPU utilization moderately improved") 
    else:
        print(f"   📉 GPU utilization not significantly improved")
    
    return speedup, gpu_improvement

def main():
    """Main comprehensive GPU utilization test"""
    
    print("🧪 COMPREHENSIVE GPU UTILIZATION TEST FOR BATCH PARALLEL CANDLES")
    print("=" * 80)
    
    # Load real backtest data
    datasets = load_real_backtest_data()
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"\n📊 Test Configuration:")
    print(f"   Datasets: {len(datasets)}")
    print(f"   Total trades: {total_trades:,}")
    print(f"   GPU monitoring: {'✅ Enabled' if GPU_MONITORING else '❌ Disabled'}")
    
    # Test parameters
    window_seconds = 5.0
    max_workers = 4
    
    print(f"   Window size: {window_seconds}s")
    print(f"   Max workers: {max_workers}")
    
    # Run sequential benchmark
    seq_results, seq_time, seq_gpu_stats, seq_timings = benchmark_sequential_with_monitoring(
        datasets, window_seconds
    )
    
    # Run parallel benchmark  
    par_results, par_time, par_gpu_stats, par_timings = benchmark_parallel_with_monitoring(
        datasets, window_seconds, max_workers
    )
    
    # Comprehensive analysis
    speedup, gpu_improvement = analyze_gpu_utilization_comparison(
        seq_gpu_stats, par_gpu_stats, seq_time, par_time
    )
    
    print(f"\n🎯 FINAL CONCLUSIONS:")
    print("=" * 60)
    
    if speedup > 1.1 and gpu_improvement > 1.2:
        print("🎉 SUCCESS: Batch parallelization shows clear benefits!")
        print(f"   • {speedup:.2f}x performance improvement")
        print(f"   • {gpu_improvement:.2f}x GPU utilization improvement")
    elif speedup > 1.0:
        print("📊 MODERATE: Some parallelization benefits observed")
        print(f"   • {speedup:.2f}x performance improvement")
        print(f"   • Limited GPU utilization gains")
    else:
        print("⚠️  LIMITED: Parallelization overhead dominates benefits")
        print(f"   • {speedup:.2f}x performance (slowdown)")
        print(f"   • Possible reasons: dataset size, GPU context switching, memory contention")
    
    return speedup > 1.0

if __name__ == "__main__":
    success = main()
    print(f"\n{'🎉 PARALLELIZATION EFFECTIVE' if success else '📊 ANALYSIS COMPLETE'}")