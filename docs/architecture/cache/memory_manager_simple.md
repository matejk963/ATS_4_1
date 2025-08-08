# Memory Management - Array Cache Manager

## Overview

**Numpy Array Cache Management**: Ultra-simple disk space monitoring and array cache clearing for massive numpy array reuse. Manages 1TB cache limit with intelligent clearing when array storage gets full. Optimized for array batch processing with 90%+ computation elimination.

## Core Responsibility

**Array Cache Monitoring**: Track numpy array disk usage across contract-specific directory structure
**Array Cache Clearing**: Clear entire cache/ directory when array storage limit reached
**Array Reuse Optimization**: Enable massive array reuse (ATR(14) array → 50+ combinations)
**Ultra-Simple Strategy**: No sophisticated algorithms - just threshold-based array cache management

## Implementation

### **Basic Disk Cache Monitoring**
```python
from src.optimization.core_data_structures import (
    DiskCacheManager,
    GPOrganizerError
)
from pathlib import Path

class UltraSimpleDiskCacheManager:
    """
    Ultra-simple numpy array cache management for massive array reuse
    
    Array Caching Strategy: 
    - All features stored as numpy arrays (no complex data structures)
    - GP1: {"hist_candles": array(n,4), "rt_candles": array(n,4)}
    - GP2-GP14: Individual numpy arrays (atr_array(n,), ma_array(n,), etc.)
    - When array cache gets full → clear entire cache/ directory and start fresh
    - Array batch processing can regenerate arrays from unique parameter sets
    - Three-phase workflow (Extract Array Params → Batch Process Arrays → Assemble Arrays)
    """
    
    def __init__(self, gp_organizer, contract_name: str, max_cache_gb: float = 1000.0):
        self.gp_organizer = gp_organizer
        self.contract_name = contract_name
        self.max_cache_gb = max_cache_gb
        self.disk_cache_manager = DiskCacheManager(contract_name, max_cache_gb)
        
    def check_disk_cache_and_evict_if_needed(self):
        """
        Ultra-simple array cache check with intelligent clearing
        
        Array Cache Management:
        - Monitor numpy array storage across all granularities and GP types
        - 80% threshold → clear entire cache/ directory to free array storage
        - Simple and effective: array batch processing can regenerate arrays from parameters
        - Maintains array reuse efficiency while preventing storage overflow
        """
        
        current_usage_gb = self.disk_cache_manager.get_array_cache_usage()
        
        if current_usage_gb > self.max_cache_gb * 0.8:  # 80% threshold
            print(f"🧹 Array cache usage: {current_usage_gb:.1f}GB ({current_usage_gb/self.max_cache_gb*100:.1f}%) - clearing array cache directory")
            self._clear_array_cache()
            print(f"✅ Array cache cleared - {current_usage_gb:.1f}GB numpy array storage freed")
        elif current_usage_gb > self.max_cache_gb * 0.7:  # 70% warning
            print(f"⚠️  Array cache usage: {current_usage_gb:.1f}GB ({current_usage_gb/self.max_cache_gb*100:.1f}%) - approaching limit")
    
    def _clear_array_cache(self):
        """
        Ultra-simple array eviction: clear entire cache/ directory
        
        Array Clearing Benefits:
        - Clears all numpy arrays (.pkl files) from cache/ directory
        - Array batch processing can regenerate arrays from unique parameter sets
        - ATR(14) arrays, MA(12) arrays, etc. can be regenerated when needed
        - Simple and safe: no partial corruption, predictable memory management
        - Maintains array processing efficiency through regeneration
        """
        
        # Clear all numpy array caches from disk
        self.disk_cache_manager.clear_array_cache()
        
        print("🗑️  All numpy array cache cleared - storage space freed for new arrays")
    
    def get_cache_statistics(self) -> Dict[str, Any]:
        """Get comprehensive array cache statistics with reuse efficiency metrics"""
        
        current_usage = self.disk_cache_manager.get_array_cache_usage()
        usage_percentage = (current_usage / self.max_cache_gb) * 100
        
        # Count numpy array files in cache/ directory structure
        total_array_files = 0
        granularity_breakdown = {}
        array_type_breakdown = {}
        
        # Count .pkl array files in cache/ directory structure
        cache_path = self.disk_cache_manager.cache_path
        if cache_path.exists():
            for granularity_dir in cache_path.iterdir():
                if granularity_dir.is_dir() and granularity_dir.name != 'parameters':
                    granularity_arrays = 0
                    for gp_dir in granularity_dir.iterdir():
                        if gp_dir.is_dir():
                            pkl_files = list(gp_dir.glob("*.pkl"))
                            gp_array_count = len(pkl_files)
                            granularity_arrays += gp_array_count
                            array_type_breakdown[gp_dir.name] = array_type_breakdown.get(gp_dir.name, 0) + gp_array_count
                    total_array_files += granularity_arrays
                    granularity_breakdown[granularity_dir.name] = granularity_arrays
            
            # Count parameter-based arrays (GP13-GP14)
            parameters_dir = cache_path / 'parameters'
            if parameters_dir.exists():
                param_arrays = 0
                for gp_dir in parameters_dir.iterdir():
                    if gp_dir.is_dir():
                        pkl_files = list(gp_dir.glob("*.pkl"))
                        gp_array_count = len(pkl_files)
                        param_arrays += gp_array_count
                        array_type_breakdown[gp_dir.name] = array_type_breakdown.get(gp_dir.name, 0) + gp_array_count
                granularity_breakdown['parameters'] = param_arrays
                total_array_files += param_arrays
        
        return {
            'current_usage_gb': current_usage,
            'max_cache_gb': self.max_cache_gb,
            'usage_percentage': usage_percentage,
            'total_array_files': total_array_files,
            'granularity_breakdown': granularity_breakdown,
            'array_type_breakdown': array_type_breakdown,
            'array_reuse_efficiency': self._calculate_array_reuse_efficiency(total_array_files)
        }
    
    def _calculate_array_reuse_efficiency(self, total_arrays: int) -> Dict[str, Any]:
        """Calculate array reuse efficiency metrics"""
        
        # Estimate reuse based on typical patterns
        estimated_combinations_processed = getattr(self.gp_organizer, '_estimated_combinations', 100)
        theoretical_max_arrays = estimated_combinations_processed * 14  # 14 GPs per combination
        
        if theoretical_max_arrays > 0:
            reuse_efficiency = max(0, 1 - (total_arrays / theoretical_max_arrays))
        else:
            reuse_efficiency = 0.0
        
        return {
            'reuse_percentage': reuse_efficiency,
            'arrays_generated': total_arrays,
            'theoretical_max_arrays': theoretical_max_arrays,
            'computation_elimination': reuse_efficiency
        }
    
    def estimate_array_cache_size(self) -> float:
        """Estimate total numpy array cache size in GB"""
        
        return self.disk_cache_manager.estimate_array_cache_size_gb()
```

### **Integration with GPOrganizer Array Processing**
```python
# GPOrganizer with numpy array batch processing and 1TB array cache
organizer = GPOrganizer(contract_name="EURUSD", max_cache_gb=1000.0)

# Array cache manager automatically handles numpy array storage
array_cache_stats = organizer.memory_manager.get_cache_statistics()
print(f"Array cache efficiency: {array_cache_stats['array_reuse_efficiency']['reuse_percentage']:.1%}")
```

### **Array Cache Usage Patterns**

```python
# Example usage with numpy array batch processing and intelligent array caching:
organizer = GPOrganizer(contract_name="EURUSD", max_cache_gb=1000.0)

# Process ALL combinations using numpy array batch processing
combinations = [
    {'combo_id': 'combo_1', 'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 14},
    {'combo_id': 'combo_2', 'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 21},
    {'combo_id': 'combo_3', 'granularity': '30min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 14},
    # ... hundreds more combinations
]

# Input: Simple price DataFrame
price_df = pd.DataFrame({
    'price': price_series,
    'timestamp': datetime_index
})

try:
    # Array batch processing with automatic array cache management
    # Processing: ALL combinations through GP1 arrays, then ALL through GP2 arrays, etc.
    all_results = organizer.process_all_combinations(combinations, price_df)
    
    # Array cache is automatically managed during batch processing:
    # - Check numpy array cache usage before each GP array batch
    # - Clear cache/ directory if array storage exceeds 80% threshold (800GB)
    # - Continue with fresh array cache for remaining array processing
    # - Massive array reuse: ATR(14) array generated once, used by 50+ combinations
    
    # Array results structure for each combination:
    for result in all_results:
        # result['arrays'] includes numpy arrays:
        # - hist_candles: np.array(n,4) - OHLC historical data
        # - rt_candles: np.array(n,4) - OHLC realtime data  
        # - atr: np.array(n,) - ATR values
        # - ma_fast: np.array(n,) - Fast MA values
        # - ma_slow: np.array(n,) - Slow MA values
        # - trading_signals: np.array(n,) - (-1, 0, 1) signal values
        # - sl_distances: np.array(n,) - Stop loss distances
        # - tp_distances: np.array(n,) - Take profit distances
        
        # Final array results saved to data/ directory automatically
        # Each combination saved as combo_id.pkl with numpy arrays
        # Ready for ML training, backtesting, or further analysis
        pass
        
except GPOrganizerError as e:
    print(f"Failed to process array batch: {e}")

# Array cache statistics with batch processing breakdown
stats = organizer.memory_manager.get_cache_statistics()
print(f"Final array cache usage: {stats['usage_percentage']:.1f}%")
print(f"Total numpy array files: {stats['total_array_files']}")
print(f"Array reuse efficiency: {stats['array_reuse_efficiency']['reuse_percentage']:.1%}")
print(f"Computation elimination: {stats['array_reuse_efficiency']['computation_elimination']:.1%}")
print(f"Array type breakdown: {stats['array_type_breakdown']}")
print(f"Granularity breakdown: {stats['granularity_breakdown']}")

# Final numpy array directory structure created:
# C:\Users\krajcovic\Documents\Testing Data\ATS_data\fetures\EURUSD\
# ├── cache\                           # Numpy array cache directory
# │   ├── 15min\
# │   │   ├── candles\
# │   │   │   └── candles_15min.pkl     # {"hist_candles": array(n,4), "rt_candles": array(n,4)}
# │   │   ├── atr\
# │   │   │   ├── atr_14.pkl            # np.array(n,) - ATR values
# │   │   │   └── atr_21.pkl            # np.array(n,) - ATR values
# │   │   ├── ma\
# │   │   │   ├── ma_12.pkl             # np.array(n,) - MA(12) values
# │   │   │   └── ma_26.pkl             # np.array(n,) - MA(26) values
# │   │   └── trading_signal\
# │   │       └── signal_hash.pkl       # np.array(n,) - (-1,0,1) signals
# │   └── 30min\
# │       └── ...
# ├── data\                            # Final assembled array results
# │   ├── combo_1.pkl                   # Assembled arrays for combo_1
# │   ├── combo_2.pkl                   # Assembled arrays for combo_2
# │   └── ...
# └── EURUSD_metadata.parquet           # Combinations metadata

# Example of massive numpy array reuse with batch processing:
# - ATR(14) array for 15min: Generated once (atr_14.pkl), reused by 50+ combinations
# - MA(12) array for 15min: Generated once (ma_12.pkl), used as 'fast' by many combinations
# - MA(26) array for 15min: Generated once (ma_26.pkl), used as 'slow' by many combinations
# - Trading signal arrays: Generated in batches, massive array reuse across combinations
# - OHLC arrays: Generated once per granularity, reused by all combinations for that granularity
# - Result: 90%+ computation elimination through intelligent numpy array caching and reuse
```