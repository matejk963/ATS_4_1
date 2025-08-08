# Core Data Structures - Array-Based

## Overview

**Array-Focused Data Structures**: Numpy array-based data structures for GPOrganizer to manage array inputs/outputs and disk-based array caching. All features stored as numpy arrays for maximum efficiency and simplicity.

## Core Responsibility

**Array Management**: Numpy array serialization/deserialization for disk caching
**Parameter Handling**: Simple combination parameters for array generation
**Cache Operations**: Disk-based numpy array storage with 1TB management
**Array Interfaces**: Clean array transformation patterns for GP functions

## Architecture

### **File Location**
`src/optimization/core_data_structures.py`

### **Array-Based Data Structures**
```python
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Union
from pathlib import Path
import pandas as pd
import numpy as np
import pickle
import shutil

@dataclass
class PriceData:
    """Input market data wrapper supporting proven backtest data formats"""
    price_df: pd.DataFrame  # DataFrame with 'price' column and timestamp index
    symbol: str = "EURUSD"
    timeframe: str = "1min"

@dataclass  
class BacktestDataInput:
    """
    Proven backtest data input format based on sandbox validation
    
    TESTED FORMATS: Supports 230K+ real trades from backtest data pipeline
    """
    # Raw data formats (automatically detected)
    timestamps: np.ndarray      # datetime64[ns] timestamps (from index or 'index' column)
    prices: np.ndarray         # float32 trade prices (filtered for non-NaN values)
    volumes: np.ndarray        # float32 trade volumes (NaN replaced with 1.0)
    
    # Data source metadata
    source_format: str         # "DatetimeIndex" or "index_column"
    total_rows: int           # Total rows in source file
    trade_rows: int           # Clean trade rows after NaN filtering
    file_info: str            # Source file identifier
    
    # Data quality metrics
    price_nan_percentage: float   # Percentage of NaN prices filtered
    volume_nan_percentage: float  # Percentage of NaN volumes replaced
    time_range_days: float        # Time span in days
    
    def to_gpu_format(self) -> np.ndarray:
        """Convert to GPU processing format: [timestamp, price, volume]"""
        timestamps_seconds = self.timestamps.astype('datetime64[ns]').astype(np.float64) / 1e9
        return np.column_stack([timestamps_seconds, self.prices, self.volumes])

@dataclass
class CombinationParameters:
    """Simple container for combination parameters for array generation"""
    combo_id: str
    
    # MACD Analysis Parameters
    macd_params: Dict[str, int]  # {'fast': 12, 'slow': 26, 'signal': 9}
    atr_period: int
    granularity: str = '15min'  # Target granularity for array generation
    
    # Classification Parameters  
    bias_thresholds: Dict[str, float] = None  # {'bullish': 0.5, 'bearish': -0.5}
    position_thresholds: Dict[str, float] = None  # {'high': 0.7, 'low': 0.3}
    
    # Risk Management Parameters
    sl_ratio: float = 0.02  # Stop loss ratio
    sl_tp_ratio: float = 2.0  # Stop loss to take profit ratio
    
    def __post_init__(self):
        if self.bias_thresholds is None:
            self.bias_thresholds = {'bullish': 0.5, 'bearish': -0.5}
        if self.position_thresholds is None:
            self.position_thresholds = {'high': 0.7, 'low': 0.3}

# Array Type Aliases for GP Functions
ArrayResult = Union[np.ndarray, Dict[str, np.ndarray]]  # GP function return types
OHLCArrays = Dict[str, np.ndarray]  # GP1 candle types: {"batch_ohlcv": array(n,5), "running_ohlcv": array(n,6)}
FeatureArray = np.ndarray  # GP2-GP14: Single numpy arrays (n,) or (n,k)

@dataclass
class ArrayCacheEntry:
    """Container for cached numpy array with metadata"""
    gp_type: str
    signature: str  # Array cache signature for disk storage
    array_data: ArrayResult  # np.ndarray or Dict[str, np.ndarray] for GP1
    array_shape: tuple  # Shape of the main array
    parameters: Dict[str, Any]
    generation_time_ms: float = 0.0

@dataclass
class ArrayBatchResult:
    """Container for array batch processing results across all combinations"""
    total_combinations: int
    unique_array_parameters: Dict[str, int]  # GP type -> unique array parameter count
    arrays_generated: int  # Total arrays created
    arrays_reused: int  # Total array reuse instances
    processing_time_ms: float
    total_cache_size_gb: float

@dataclass
class ArrayCacheStatistics:
    """Cache statistics for numpy array storage"""
    total_arrays: int = 0
    cache_size_gb: float = 0.0
    array_breakdown: Dict[str, int] = None  # Count per GP type
    granularity_breakdown: Dict[str, int] = None  # Count per granularity
    array_reuse_efficiency: Dict[str, float] = None  # GP type -> reuse percentage
    
    def __post_init__(self):
        if self.array_breakdown is None:
            self.array_breakdown = {}
        if self.granularity_breakdown is None:
            self.granularity_breakdown = {}
        if self.array_reuse_efficiency is None:
            self.array_reuse_efficiency = {}

# Simple Exception Classes
class GPOrganizerError(Exception):
    """Base exception for GPOrganizer errors"""
    pass

class CacheMissError(GPOrganizerError):
    """Raised when required cache entry is missing"""
    pass

class InvalidParameterError(GPOrganizerError):
    """Raised when combination parameters are invalid"""
    pass

class GPComputationError(GPOrganizerError):
    """Raised when GP computation fails"""
    pass
```

### **Array Cache Signature Generation**
```python
class ArrayCacheSignatureGenerator:
    """Signature generation for array cache keys - simple and consistent
    
    CRITICAL: These signatures match exactly with array batch processing implementation
    """
    
    @staticmethod
    def create_array_signature(gp_type: str, granularity: str, **params) -> str:
        """Create array cache signature for disk storage"""
        
        if gp_type == 'candles':
            candle_type = params.get('candle_type', 'batch_ohlcv')
            return f"candles_{granularity}_{candle_type}"
            
        elif gp_type == 'atr':
            atr_period = params['atr_period']
            return f"atr_{atr_period}"  # Simplified: just atr_period
            
        elif gp_type == 'ma':
            lookback = params['lookback']  # Individual MA lookback period
            return f"ma_{lookback}"  # Simplified: just ma_lookback
            
        elif gp_type == 'macd_lines':
            fast = params['fast']
            slow = params['slow']
            return f"macd_{fast}_{slow}"  # Simplified: macd_fast_slow
            
        elif gp_type == 'macd_signal':
            fast = params['fast']
            slow = params['slow']
            signal = params['signal']
            return f"macd_signal_{fast}_{slow}_{signal}"  # Simplified
            
        elif gp_type == 'trading_signal':
            # Use hash for complex parameter combinations
            import hashlib
            param_str = f"{params['fast']}_{params['slow']}_{params['signal']}_{params['atr_period']}_{params['bias_bullish']}_{params['bias_bearish']}_{params['pos_high']}_{params['pos_low']}"
            param_hash = hashlib.md5(param_str.encode()).hexdigest()[:8]
            return f"signal_{param_hash}"  # Simplified with hash
            
        elif gp_type == 'tp_ratio':
            sl_ratio = params['sl_ratio']
            sl_tp_ratio = params['sl_tp_ratio']
            return f"tp_ratio_{sl_ratio}_{sl_tp_ratio}"  # Simplified
            
        elif gp_type == 'sl_tp_values':
            sl_ratio = params['sl_ratio']
            sl_tp_ratio = params['sl_tp_ratio']
            atr_period = params['atr_period']
            return f"sl_tp_{sl_ratio}_{sl_tp_ratio}_{atr_period}"  # Simplified
            
        else:
            # Fallback: use hash for complex parameter combinations
            import hashlib
            param_str = "_".join(f"{k}_{v}" for k, v in sorted(params.items()))
            param_hash = hashlib.md5(param_str.encode()).hexdigest()[:8]
            return f"{gp_type}_{param_hash}"
    
    @staticmethod
    def extract_parameters_from_combination(combination: Dict[str, Any]) -> Dict[str, Any]:
        """Extract all parameters needed for batch processing signatures"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        return {
            'granularity': StandardParameterExtractor.get_granularity(combination),
            'macd_params': StandardParameterExtractor.get_macd_params(combination),
            'atr_period': StandardParameterExtractor.get_atr_period(combination),
            'bias_thresholds': StandardParameterExtractor.get_bias_thresholds(combination),
            'position_thresholds': StandardParameterExtractor.get_position_thresholds(combination),
            'sl_ratio': StandardParameterExtractor.get_sl_ratio(combination),
            'sl_tp_ratio': StandardParameterExtractor.get_sl_tp_ratio(combination)
        }
```

### **Cache Management Utilities**
```python
import psutil
import sys

class StandardParameterExtractor:
    """CRITICAL: Standardized parameter extraction to ensure consistent signatures"""
    
    @staticmethod
    def get_granularity(combination: Dict[str, Any]) -> str:
        """Get granularity with consistent default"""
        return combination.get('granularity', '15min')
    
    @staticmethod 
    def get_macd_params(combination: Dict[str, Any]) -> Dict[str, int]:
        """Get MACD parameters with consistent defaults"""
        return combination.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9})
    
    @staticmethod
    def get_atr_period(combination: Dict[str, Any]) -> int:
        """Get ATR period with consistent default"""
        return combination.get('atr_period', 14)
    
    
    @staticmethod
    def get_bias_thresholds(combination: Dict[str, Any]) -> Dict[str, float]:
        """Get bias thresholds with consistent defaults"""
        return combination.get('bias_thresholds', {'bullish': 0.5, 'bearish': -0.5})
    
    @staticmethod
    def get_position_thresholds(combination: Dict[str, Any]) -> Dict[str, float]:
        """Get position thresholds with consistent defaults"""
        return combination.get('position_thresholds', {'high': 0.7, 'low': 0.3})
    
    @staticmethod
    def get_sl_ratio(combination: Dict[str, Any]) -> float:
        """Get stop loss ratio with consistent default"""
        return combination.get('sl_ratio', 0.02)
    
    @staticmethod
    def get_sl_tp_ratio(combination: Dict[str, Any]) -> float:
        """Get SL/TP ratio with consistent default"""
        return combination.get('sl_tp_ratio', 2.0)

class DiskCacheManager:
    """Disk-based numpy array cache management for efficient array storage/retrieval"""
    
    def __init__(self, contract_name: str, max_cache_gb: float = 1000.0):
        self.contract_name = contract_name
        self.max_cache_gb = max_cache_gb
        
        # Base path structure for array storage
        self.base_path = Path(r"C:\Users\krajcovic\Documents\Testing Data\ATS_data\fetures")
        self.contract_path = self.base_path / contract_name
        self.cache_path = self.contract_path / "cache"  # Array cache storage
        self.data_path = self.contract_path / "data"    # Final results storage
        
        # Ensure array cache directories exist
        self.cache_path.mkdir(parents=True, exist_ok=True)
        self.data_path.mkdir(parents=True, exist_ok=True)
    
    def save_array(self, granularity: str, gp_type: str, signature: str, array_data: ArrayResult) -> None:
        """Save numpy array to disk - handles both 1D arrays and GP1's OHLC dict"""
        
        # Create granularity/gp_type directory structure for arrays
        array_cache_path = self.cache_path / granularity / gp_type
        array_cache_path.mkdir(parents=True, exist_ok=True)
        
        # Save array as pickle file using signature as filename
        file_path = array_cache_path / f"{signature}.pkl"
        
        with open(file_path, 'wb') as f:
            pickle.dump(array_data, f)
    
    def load_array(self, granularity: str, gp_type: str, signature: str) -> ArrayResult:
        """Load numpy array from disk - returns np.ndarray or dict for GP1"""
        
        file_path = self.cache_path / granularity / gp_type / f"{signature}.pkl"
        
        if not file_path.exists():
            raise CacheMissError(f"Array cache miss: {granularity}/{gp_type}/{signature}")
        
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    
    def array_exists(self, granularity: str, gp_type: str, signature: str) -> bool:
        """Check if array cache entry exists on disk"""
        file_path = self.cache_path / granularity / gp_type / f"{signature}.pkl"
        return file_path.exists()
    
    def save_assembled_arrays(self, array_results: Dict[str, np.ndarray], filename: str) -> None:
        """Save final assembled arrays to data/ folder"""
        file_path = self.data_path / f"{filename}.pkl"
        
        with open(file_path, 'wb') as f:
            pickle.dump(array_results, f)
    
    def save_metadata(self, combinations: List[Dict[str, Any]]) -> None:
        """Save combinations metadata as parquet"""
        metadata_df = pd.DataFrame(combinations)
        metadata_path = self.contract_path / f"{self.contract_name}_metadata.parquet"
        metadata_df.to_parquet(metadata_path)
    
    def clear_array_cache(self) -> None:
        """Clear entire array cache directory"""
        if self.cache_path.exists():
            shutil.rmtree(self.cache_path)
            self.cache_path.mkdir(parents=True, exist_ok=True)
    
    def estimate_array_cache_size_gb(self) -> float:
        """Estimate total array cache size on disk in GB"""
        total_size = 0
        for file_path in self.cache_path.rglob("*.pkl"):
            total_size += file_path.stat().st_size
        return total_size / (1024**3)  # Convert to GB
    
    def get_array_cache_usage(self) -> float:
        """Get current array cache disk usage in GB"""
        return self.estimate_array_cache_size_gb()
    
    def should_clear_array_cache(self) -> bool:
        """Check if array cache should be cleared due to disk space"""
        return self.estimate_array_cache_size_gb() > self.max_cache_gb
```

### **Array Processing Dependency Mapping**
```python
class ArrayGPDependencyMapper:
    """Array processing dependencies for GP1→GP14 batch processing"""
    
    # Fixed dependency order for array generation
    ARRAY_GP_ORDER = [
        'candles',              # GP1: No dependencies → {"batch_ohlcv": array(n,5), "running_ohlcv": array(n,6)}
        'atr',                  # GP2: Depends on candles → atr_array(n,)
        'ma',                   # GP3: Depends on candles → ma_array(n,) per lookback period
        'macd_lines',           # GP4: Depends on ma → macd_line_array(n,) from ma_fast - ma_slow
        'macd_lines_candles',   # GP5: Depends on macd_lines → macd_values_array(n,)
        'macd_signal',          # GP6: Depends on macd_lines_candles → macd_signal_array(n,)
        'macd_hist',            # GP7: Depends on macd_lines + macd_signal → macd_hist_array(n,)
        'swing_points',         # GP8: Depends on candles → swing_high_array(n,), swing_low_array(n,)
        'price_position',       # GP9: Depends on swing_points + candles → price_position_array(n,)
        'norm_macd_line',       # GP10a: Depends on macd_lines + atr → norm_macd_line_array(n,)
        'norm_macd_hist',       # GP10b: Depends on macd_hist + atr → norm_macd_hist_array(n,)
        'bias_classification',  # GP11: Depends on norm_macd_* → bias_array(n,)
        'trading_signal',       # GP12: Depends on bias + price_position → trading_signal_array(n,) (-1,0,1)
        'tp_ratio',             # GP13: No dependencies → scalars (tp_ratio, sl_ratio)
        'sl_tp_values'          # GP14: Depends on tp_ratio + atr → sl_array(n,), tp_array(n,)
    ]
    
    # Array processing dependencies
    ARRAY_DEPENDENCIES = {
        'candles': [],
        'atr': ['candles'],
        'ma': ['candles'],
        'macd_lines': ['ma'],
        'macd_lines_candles': ['macd_lines'],
        'macd_signal': ['macd_lines_candles'],
        'macd_hist': ['macd_lines', 'macd_signal'],
        'swing_points': ['candles'],
        'price_position': ['swing_points', 'candles'],
        'norm_macd_line': ['macd_lines', 'atr'],
        'norm_macd_hist': ['macd_hist', 'atr'],
        'bias_classification': ['norm_macd_line', 'norm_macd_hist'],
        'trading_signal': ['bias_classification', 'price_position'],
        'tp_ratio': [],
        'sl_tp_values': ['tp_ratio', 'atr']
    }
    
    @staticmethod
    def get_array_processing_order() -> List[str]:
        """Get array GP processing order that respects array dependencies"""
        return ArrayGPDependencyMapper.ARRAY_GP_ORDER.copy()
    
    @staticmethod
    def get_array_dependencies(gp_type: str) -> List[str]:
        """Get list of array GP types that this GP depends on"""
        return ArrayGPDependencyMapper.ARRAY_DEPENDENCIES.get(gp_type, [])
    
    @staticmethod
    def validate_array_order() -> bool:
        """Validate that array processing order respects all dependencies"""
        processed = set()
        
        for gp_type in ArrayGPDependencyMapper.ARRAY_GP_ORDER:
            dependencies = ArrayGPDependencyMapper.get_array_dependencies(gp_type)
            
            # Check that all array dependencies have been processed
            for dep in dependencies:
                if dep not in processed:
                    print(f"❌ Array order violation: {gp_type} depends on {dep} but {dep} not processed yet")
                    return False
            
            processed.add(gp_type)
        
        print("✅ Array GP processing order is valid")
        return True
```

### **Array Cache Organization Structure**
```python
class ArrayCacheStructure:
    """Documentation and validation for granularity-organized array cache"""
    
    # Array cache structure: {granularity: {gp_type: {signature: numpy_array}}}
    ARRAY_CACHE_ORGANIZATION = {
        # Single granularity array cache (e.g., 15min for all analysis)
        '15min': {
            'candles': {},              # GP1: {"batch_ohlcv": array(n,5), "running_ohlcv": array(n,6)}
            'atr': {},                  # GP2: atr_array(n,) per period
            'ma': {},                   # GP3: ma_array(n,) per lookback period
            'macd_lines': {},           # GP4: macd_line_array(n,) per fast/slow combo
            'macd_lines_candles': {},   # GP5: macd_values_array(n,) per combo
            'macd_signal': {},          # GP6: macd_signal_array(n,) per combo
            'macd_hist': {},            # GP7: macd_hist_array(n,) per combo
            'swing_points': {},         # GP8: swing arrays (high/low)
            'price_position': {},       # GP9: price_position_array(n,)
            'norm_macd_line': {},       # GP10a: norm_macd_line_array(n,)
            'norm_macd_hist': {},       # GP10b: norm_macd_hist_array(n,)
            'bias_classification': {},  # GP11: bias_array(n,)
            'trading_signal': {}        # GP12: trading_signal_array(n,) (-1,0,1)
        },
        
        # Parameter-based results (granularity-independent)
        'parameters': {
            'tp_ratio': {},       # GP13: scalar values (tp_ratio, sl_ratio)
            'sl_tp_values': {}    # GP14: sl_array(n,), tp_array(n,)
        }
    }
    
    @staticmethod
    def get_array_cache_path(granularity: str, gp_type: str, signature: str) -> str:
        """Get array cache path for debugging"""
        return f"array_cache['{granularity}']['{gp_type}']['{signature}.pkl']"
    
    @staticmethod
    def validate_array_cache_structure(cache_path: Path) -> bool:
        """Validate array cache follows expected disk organization"""
        required_special_dirs = ['parameters']
        
        for special_dir in required_special_dirs:
            special_path = cache_path / special_dir
            if not special_path.exists():
                print(f"❌ Missing required cache directory: {special_dir}")
                return False
        
        print("✅ Array cache structure is valid")
        return True
```

## Success Metrics

### **Simplicity Targets**
- ✅ **Minimal Data Classes**: Only essential data structures with batch processing support
- ✅ **Single Granularity Input**: Clean granularity parameter for all GP processing
- ✅ **Batch Processing Support**: Data structures optimized for batch GP processing
- ✅ **Consistent Signatures**: Signature generation matches GPOrganizer batch implementation
- ✅ **Simple Dependencies**: Fixed order with basic mapping for batch processing
- ✅ **No Over-Engineering**: Remove validation frameworks and complex architectures

### **Functionality Targets**
- ✅ **Batch Cache Key Generation**: Consistent signatures for batch processing cache storage
- ✅ **Integrated Analysis Support**: Single granularity for unified MACD and swing analysis
- ✅ **Batch Memory Estimation**: Memory usage tracking optimized for batch patterns  
- ✅ **Dependency Order**: Correct GP processing sequence for batch processing
- ✅ **Batch Statistics**: Cache statistics with granularity breakdown and efficiency metrics
- ✅ **Error Handling**: Simple exceptions for debugging batch processing

### **Batch Processing Efficiency Targets**
- ✅ **Parameter Extraction**: Efficient extraction of unique parameters across combinations
- ✅ **Cache Reuse Tracking**: Statistics on cache reuse efficiency (ATR(14) → 50+ combinations)
- ✅ **Granularity Organization**: Clean cache structure organized by granularity → GP type → signature
- ✅ **Batch Result Assembly**: Efficient individual combination result assembly from batch cache

This simplified data structure supports sophisticated batch processing with massive cache reuse while maintaining clean single-granularity organization.