#!/usr/bin/env python3
"""
Focused GPU Utilization Test - Quick analysis with real data subset
Tests specific scenarios to understand GPU parallelization effectiveness
"""

import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

try:
    import cupy as cp
    print("✅ CuPy available")
    GPU_AVAILABLE = True
    
    # Check GPU properties
    gpu_props = cp.cuda.runtime.getDeviceProperties(0)
    print(f"   GPU: {gpu_props['name'].decode()}")
    print(f"   SMs: {gpu_props['multiProcessorCount']}")
    print(f"   Memory: {gpu_props['totalGlobalMem']/1e9:.1f} GB")
    
except ImportError:
    print("❌ CuPy not available")
    cp = np
    GPU_AVAILABLE = False

try:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    GPU_MONITORING = True
    print("✅ GPU monitoring available")
except ImportError:
    print("❌ GPU monitoring not available")
    GPU_MONITORING = False

def get_gpu_utilization():
    """Get current GPU utilization snapshot"""
    if not GPU_MONITORING:
        return {"gpu": 0, "memory": 0}
    
    try:
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return {
            "gpu": util.gpu,
            "memory": memory.used / memory.total * 100
        }
    except:
        return {"gpu": 0, "memory": 0}

def load_subset_real_data():
    """Load a manageable subset of real backtest data"""
    
    try:
        from load_backtest_data import load_and_normalize_backtest_data
        import glob
        from pathlib import Path
        
        data_dir = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/backtest_data")
        files = list(data_dir.glob("*.parquet"))
        
        if not files:
            raise FileNotFoundError("No backtest data files found")
        
        # Load first 3 files with trade limits for focused testing
        datasets = {}
        max_trades_per_file = 25000  # Reasonable size for quick testing
        
        print(f"📂 Loading subset of real data (max {max_trades_per_file:,} trades per file)...")
        
        for i, file_path in enumerate(files[:3]):  # Only first 3 files
            print(f"   Loading {file_path.name}... ", end="", flush=True)
            
            try:
                timestamps, prices, volumes, file_info = load_and_normalize_backtest_data(str(file_path))
                
                # Take subset if too large
                if len(timestamps) > max_trades_per_file:
                    indices = np.random.choice(len(timestamps), max_trades_per_file, replace=False)
                    indices = np.sort(indices)  # Keep chronological order
                    timestamps = timestamps[indices]
                    prices = prices[indices]
                    volumes = volumes[indices]
                
                # Convert timestamps to seconds
                timestamps_seconds = timestamps.astype('datetime64[ns]').astype(np.float64) / 1e9
                
                datasets[f"file_{i+1}_{file_path.stem}"] = {
                    'timestamps': timestamps_seconds,
                    'prices': prices.astype(np.float32),
                    'volumes': volumes.astype(np.float32)
                }
                
                print(f"{len(timestamps):,} trades ✅")
                
            except Exception as e:
                print(f"failed ({e}) ❌")
        
        total_trades = sum(len(data['timestamps']) for data in datasets.values())
        print(f"✅ Loaded {len(datasets)} files with {total_trades:,} total trades")
        return datasets
        
    except Exception as e:
        print(f"❌ Could not load real data: {e}")
        return create_focused_synthetic_data()

def create_focused_synthetic_data():
    """Create focused synthetic data for testing"""
    
    print("🔧 Creating focused synthetic data for testing...")
    
    datasets = {}
    configs = [
        {"name": "small_high_freq", "trades": 15000, "time_span": 300},    # 5 min, high frequency
        {"name": "medium_regular", "trades": 25000, "time_span": 1800},   # 30 min, regular frequency  
        {"name": "large_sparse", "trades": 35000, "time_span": 3600},     # 1 hour, sparse
    ]
    
    for i, config in enumerate(configs):
        np.random.seed(42 + i)
        
        # Create timestamps
        n_trades = config["trades"]
        time_span = config["time_span"]
        timestamps = np.sort(np.random.exponential(time_span/n_trades, n_trades))
        timestamps = np.cumsum(timestamps)
        timestamps = timestamps / timestamps[-1] * time_span
        
        # Create price walk
        base_price = 1.2000 + i * 0.01
        price_changes = np.random.normal(0, 0.0001, n_trades)
        prices = base_price + np.cumsum(price_changes)
        
        # Create volumes
        volumes = np.random.lognormal(7, 1, n_trades)
        
        datasets[config["name"]] = {
            'timestamps': timestamps.astype(np.float32),
            'prices': prices.astype(np.float32), 
            'volumes': volumes.astype(np.float32)
        }
        
        print(f"   {config['name']}: {n_trades:,} trades over {time_span}s")
    
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    print(f"✅ Created {total_trades:,} synthetic trades")
    return datasets

def gpu_candles_instrumented(timestamps, prices, volumes, window_seconds=5.0):
    """GPU candles with detailed instrumentation"""
    
    start_util = get_gpu_utilization()
    process_start = time.time()
    
    # GPU transfer
    transfer_start = time.time()
    timestamps_gpu = cp.array(timestamps)
    prices_gpu = cp.array(prices)
    volumes_gpu = cp.array(volumes)
    cp.cuda.Stream.null.synchronize()
    transfer_time = time.time() - transfer_start
    transfer_util = get_gpu_utilization()
    
    # Sorting
    sort_start = time.time()
    sort_idx = cp.argsort(timestamps_gpu)
    sorted_timestamps = timestamps_gpu[sort_idx]
    sorted_prices = prices_gpu[sort_idx]
    sorted_volumes = volumes_gpu[sort_idx]
    cp.cuda.Stream.null.synchronize()
    sort_time = time.time() - sort_start
    sort_util = get_gpu_utilization()
    
    # Binning
    bin_start = time.time()
    start_time = float(cp.min(sorted_timestamps))
    end_time = float(cp.max(sorted_timestamps))
    bin_edges = cp.arange(start_time, end_time + window_seconds, window_seconds)
    bin_indices = cp.digitize(sorted_timestamps, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    cp.cuda.Stream.null.synchronize()
    bin_time = time.time() - bin_start
    bin_util = get_gpu_utilization()
    
    # OHLCV (the for loop we're trying to parallelize)
    ohlcv_start = time.time()
    loop_util_samples = []
    
    ohlcv = cp.zeros((n_bins, 5), dtype=cp.float32)
    
    # Sample GPU utilization during the for loop
    sample_interval = max(1, n_bins // 5)  # Sample 5 times during loop
    
    for i in range(n_bins):
        if i % sample_interval == 0:
            loop_util_samples.append(get_gpu_utilization())
            
        mask = bin_indices == i
        if cp.any(mask):
            bin_prices = sorted_prices[mask]
            bin_volumes = sorted_volumes[mask]
            
            ohlcv[i, 0] = bin_prices[0]
            ohlcv[i, 1] = cp.max(bin_prices)
            ohlcv[i, 2] = cp.min(bin_prices)
            ohlcv[i, 3] = bin_prices[-1]
            ohlcv[i, 4] = cp.sum(bin_volumes)
    
    cp.cuda.Stream.null.synchronize()
    ohlcv_time = time.time() - ohlcv_start
    end_util = get_gpu_utilization()
    
    total_time = time.time() - process_start
    
    # Calculate average loop utilization
    avg_loop_gpu = np.mean([s["gpu"] for s in loop_util_samples]) if loop_util_samples else 0
    avg_loop_memory = np.mean([s["memory"] for s in loop_util_samples]) if loop_util_samples else 0
    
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
        },
        'utilization': {
            'start': start_util,
            'transfer': transfer_util,
            'sort': sort_util,
            'binning': bin_util,
            'ohlcv_avg': {"gpu": avg_loop_gpu, "memory": avg_loop_memory},
            'end': end_util
        }
    }

def focused_sequential_test(datasets, window_seconds=5.0):
    """Focused sequential test with detailed analysis"""
    
    print(f"\n📊 SEQUENTIAL TEST (Detailed GPU Analysis)")
    print("-" * 50)
    
    results = {}
    all_utilizations = []
    
    for name, data in datasets.items():
        print(f"   Processing {name}... ", end="", flush=True)
        
        result = gpu_candles_instrumented(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        results[name] = result
        
        timing = result['timing']
        util = result['utilization']
        
        print(f"{result['trades']:,} trades → {result['n_bins']} bins in {timing['total']:.3f}s")
        print(f"      GPU during OHLCV loop: {util['ohlcv_avg']['gpu']:.1f}% (avg)")
        
        all_utilizations.append(util)
    
    return results, all_utilizations

def focused_parallel_test(datasets, window_seconds=5.0, max_workers=3):
    """Focused parallel test"""
    
    print(f"\n🚀 PARALLEL TEST ({max_workers} workers)")
    print("-" * 50)
    
    def process_with_name(item):
        name, data = item
        result = gpu_candles_instrumented(data['timestamps'], data['prices'], data['volumes'], window_seconds)
        return name, result
    
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_with_name, item) for item in datasets.items()]
        
        results = {}
        all_utilizations = []
        completed = 0
        
        for future in futures:
            name, result = future.result()
            results[name] = result
            completed += 1
            
            timing = result['timing']
            util = result['utilization']
            
            print(f"   ✅ {completed}/{len(datasets)}: {name} - {result['trades']:,} trades in {timing['total']:.3f}s")
            print(f"      GPU during OHLCV loop: {util['ohlcv_avg']['gpu']:.1f}% (avg)")
            
            all_utilizations.append(util)
    
    total_time = time.time() - start_time
    
    return results, all_utilizations, total_time

def analyze_focused_results(seq_results, seq_utils, par_results, par_utils, par_time):
    """Analyze the focused test results"""
    
    print(f"\n🔬 FOCUSED ANALYSIS")
    print("=" * 50)
    
    # Calculate total processing times
    seq_total_time = sum(r['timing']['total'] for r in seq_results.values())
    
    # GPU utilization analysis
    seq_avg_gpu = np.mean([u['ohlcv_avg']['gpu'] for u in seq_utils])
    par_avg_gpu = np.mean([u['ohlcv_avg']['gpu'] for u in par_utils])
    
    seq_avg_memory = np.mean([u['ohlcv_avg']['memory'] for u in seq_utils])  
    par_avg_memory = np.mean([u['ohlcv_avg']['memory'] for u in par_utils])
    
    speedup = seq_total_time / par_time
    
    print(f"⏱️  Performance:")
    print(f"   Sequential total: {seq_total_time:.3f}s")
    print(f"   Parallel wall:    {par_time:.3f}s") 
    print(f"   Speedup:          {speedup:.2f}x {'🎉' if speedup > 1.0 else '⚠️'}")
    
    print(f"\n🔍 GPU Utilization During OHLCV Loop:")
    print(f"   Sequential avg: {seq_avg_gpu:.1f}% GPU, {seq_avg_memory:.1f}% memory")
    print(f"   Parallel avg:   {par_avg_gpu:.1f}% GPU, {par_avg_memory:.1f}% memory")
    
    gpu_improvement = par_avg_gpu / seq_avg_gpu if seq_avg_gpu > 0 else 1.0
    print(f"   GPU improvement: {gpu_improvement:.2f}x")
    
    # Phase analysis
    seq_phases = {}
    par_phases = {}
    
    for phase in ['transfer', 'sort', 'binning', 'ohlcv']:
        seq_phases[phase] = np.mean([r['timing'][phase] for r in seq_results.values()])
        par_phases[phase] = np.mean([r['timing'][phase] for r in par_results.values()])
    
    print(f"\n⚡ Phase Analysis (average times):")
    for phase in ['transfer', 'sort', 'binning', 'ohlcv']:
        phase_speedup = seq_phases[phase] / par_phases[phase] if par_phases[phase] > 0 else 1.0
        print(f"   {phase.capitalize():8}: {seq_phases[phase]:.4f}s → {par_phases[phase]:.4f}s ({phase_speedup:.2f}x)")
    
    print(f"\n💡 Conclusions:")
    if speedup > 1.2:
        print("   ✅ Parallelization shows clear benefits")
    elif speedup > 1.0:
        print("   📊 Parallelization shows modest benefits")
    else:
        print("   ⚠️  Parallelization overhead dominates")
        
    if gpu_improvement > 1.3:
        print("   🚀 GPU utilization significantly improved")
    elif gpu_improvement > 1.1:
        print("   📈 GPU utilization moderately improved")
    else:
        print("   📉 GPU utilization not significantly improved")
    
    return speedup > 1.0, speedup

def main():
    """Main focused GPU test"""
    
    print("🎯 FOCUSED GPU UTILIZATION TEST")
    print("=" * 40)
    
    # Load focused dataset
    datasets = load_subset_real_data()
    total_trades = sum(len(data['timestamps']) for data in datasets.values())
    
    print(f"\n📊 Test Setup:")
    print(f"   Datasets: {len(datasets)}")
    print(f"   Total trades: {total_trades:,}")
    print(f"   Window: 5.0s candles")
    
    # Run tests
    seq_results, seq_utils = focused_sequential_test(datasets, 5.0)
    par_results, par_utils, par_time = focused_parallel_test(datasets, 5.0, 3)
    
    # Analysis
    success, speedup = analyze_focused_results(seq_results, seq_utils, par_results, par_utils, par_time)
    
    print(f"\n🎯 RESULT: {'SUCCESS' if success else 'LIMITED BENEFIT'} - {speedup:.2f}x speedup")
    return success

if __name__ == "__main__":
    main()