# Phase 1.2: Array-Focused Data Classes

## 🎯 Sub-Phase Objective

Implement comprehensive data classes and type definitions for numpy array batch processing, including combination parameters, array cache entries, and statistics tracking. These classes provide the structural foundation for all array operations.

## 📋 Development Context

### **Architecture Context**
- **Position in System**: Data structure layer between user input and array processing
- **Data Flow**: User combinations → CombinationParameters → Array processing → ArrayCacheEntry → Statistics
- **Integration Point**: Used by DiskCacheManager (Phase 1.1) and GPOrganizer (Phase 2)
- **Array Focus**: All data structures optimized for numpy array operations

### **Critical Requirements from Main Architecture**
- **Array Type Support**: Must handle both single arrays (GP2-GP14) and dict of arrays (GP1)
- **Parameter Extraction**: Standardized parameter extraction for consistent cache signatures
- **Batch Processing**: Data structures optimized for processing 100s-1000s of combinations
- **Statistics Tracking**: Support for measuring 90%+ computation elimination
- **Error Handling**: Clear exception hierarchy for debugging

## 🔧 Implementation Requirements

### **Core Data Classes**
```python
# File: src/optimization/core_data_structures.py (continued from Phase 1.1)

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Union, Tuple
import numpy as np
import pandas as pd
import time

# Array Type Definitions - CRITICAL for type safety
ArrayResult = Union[np.ndarray, Dict[str, np.ndarray]]  # GP function return types
OHLCArrays = Dict[str, np.ndarray]  # GP1 special case: {"hist_candles": array(n,4), "rt_candles": array(n,4)}
FeatureArray = np.ndarray  # GP2-GP14: Single numpy arrays (n,) or (n,k)

@dataclass
class PriceData:
    """
    Simple wrapper for price input data
    
    DESIGN PRINCIPLE: Minimal wrapper around pandas DataFrame
    Used as input to GPOrganizer.process_all_combinations()
    """
    price_df: pd.DataFrame  # DataFrame with 'price' column and timestamp index
    symbol: str = "dem08_25"  # Contract symbol (e.g., Germany August 2025)
    timeframe: str = "1min"
    
    def __post_init__(self):
        """Validate price data structure"""
        if not isinstance(self.price_df, pd.DataFrame):
            raise TypeError("price_df must be pandas DataFrame")
        
        if 'price' not in self.price_df.columns:
            raise ValueError("price_df must contain 'price' column")
        
        if self.price_df.empty:
            raise ValueError("price_df cannot be empty")
        
        # Ensure index is datetime-like for time-based operations
        if not pd.api.types.is_datetime64_any_dtype(self.price_df.index):
            print("Warning: price_df index is not datetime-like, some operations may fail")

@dataclass
class CombinationParameters:
    """
    Container for combination parameters used in array generation
    
    CRITICAL DESIGN: This class defines the parameter space for batch processing
    Each unique parameter combination becomes a cache signature
    Must support all 14 GP parameter requirements
    
    REAL ARCHITECTURE: Based on actual ATS_2 parameter space with millions of combinations
    """
    combo_id: str
    
    # Date Range Parameters
    date_range: Dict[str, str]  # {'start': '2025-04-01', 'end': '2025-06-30'}
    contracts: List[str]  # ['dem08_25', 'dem09_25'] - contract month/year (e.g., Germany August 2025)
    
    # Single Granularity System - used by all GPs
    granularity: str = '15min'  # Target granularity for all GP processing
    
    # MACD Analysis Parameters - Used by GP3, GP4, GP5, GP6, GP7
    # Real ranges: short=[5-19], long=[18-45], signal=[5-12]
    macd_params: Dict[str, int]  # {'short': 12, 'long': 26, 'signal': 9}
    
    # ATR Parameters - Used by GP2, GP10, GP11, GP14
    atr_lookback: int = 21  # ATR lookback period (currently fixed at 21)
    
    # Bias Classification Thresholds - Used by GP11, GP12
    # COMPLEX: MACD line pairs AND histogram pairs (25 combinations)
    bias_thresholds: Dict[str, float]  # {
    #     'macd_line_lower': -2.5, 'macd_line_upper': 2.5,
    #     'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25
    # }
    
    # Strategy Position Thresholds - Used by GP12
    # COMPLEX: 6 bias categories with 4^6 = 4,096 combinations
    strategy_thresholds: Dict[str, Dict[str, Optional[float]]]  # {
    #     'Strong Bullish': {'buy': 0.15, 'sell': None},
    #     'Bullish': {'buy': 0.20, 'sell': 0.85},
    #     'Neutral': {'buy': 0.25, 'sell': 0.75},
    #     'Bearish': {'buy': 0.15, 'sell': 0.75},
    #     'Strong Bearish': {'buy': None, 'sell': 0.70}
    # }
    
    # Risk Management Parameters - Used by GP13, GP14
    # Real ranges: SL=[0.5, 1.0, 1.5], SL/TP=[1.5, 2.0]
    stop_loss: float = 0.5  # Stop loss as fraction of ATR
    sl_tp_ratio: float = 2.0  # Take profit as multiple of stop loss
    tp_value: float = field(init=False)  # Calculated: stop_loss * sl_tp_ratio
    
    def __post_init__(self):
        """Initialize default values and validate parameters"""
        # Calculate derived parameters
        self.tp_value = self.stop_loss * self.sl_tp_ratio
        
        # Validate combo_id
        if not self.combo_id or not isinstance(self.combo_id, str):
            raise ValueError("combo_id must be non-empty string")
        
        # Validate date range
        if not isinstance(self.date_range, dict):
            raise TypeError("date_range must be dictionary")
        required_date_keys = {'start', 'end'}
        if not required_date_keys.issubset(self.date_range.keys()):
            raise ValueError(f"date_range must contain keys: {required_date_keys}")
        
        # Validate contracts
        if not isinstance(self.contracts, list) or not all(isinstance(c, str) for c in self.contracts):
            raise TypeError("contracts must be list of strings")
        if len(self.contracts) == 0:
            raise ValueError("contracts list cannot be empty")
        
        # Validate single granularity system
        if not isinstance(self.granularity, str):
            raise TypeError("granularity must be string")
        
        valid_granularities = {'15min', '30min', '1h', '4h'}
        if self.granularity not in valid_granularities:
            print(f"Warning: unusual granularity '{self.granularity}', expected one of {valid_granularities}")
        
        # Validate MACD parameters
        if not isinstance(self.macd_params, dict):
            raise TypeError("macd_params must be dictionary")
        required_macd_keys = {'short', 'long', 'signal'}
        if not required_macd_keys.issubset(self.macd_params.keys()):
            raise ValueError(f"macd_params must contain keys: {required_macd_keys}")
        
        # Validate MACD ranges (from actual ATS_2 analysis)
        macd_short = self.macd_params['short']
        macd_long = self.macd_params['long']
        macd_signal = self.macd_params['signal']
        
        if not (5 <= macd_short <= 19):
            print(f"Warning: MACD short {macd_short} outside typical range [5-19]")
        if not (18 <= macd_long <= 45):
            print(f"Warning: MACD long {macd_long} outside typical range [18-45]")
        if not (5 <= macd_signal <= 12):
            print(f"Warning: MACD signal {macd_signal} outside typical range [5-12]")
        if macd_short >= macd_long:
            raise ValueError(f"MACD short ({macd_short}) must be less than long ({macd_long})")
        
        # Validate ATR parameters
        if not isinstance(self.atr_lookback, int) or self.atr_lookback <= 0:
            raise ValueError("atr_lookback must be positive integer")
        
        # Validate bias thresholds (complex structure)
        if not isinstance(self.bias_thresholds, dict):
            raise TypeError("bias_thresholds must be dictionary")
        required_bias_keys = {'macd_line_lower', 'macd_line_upper', 'macd_histogram_lower', 'macd_histogram_upper'}
        if not required_bias_keys.issubset(self.bias_thresholds.keys()):
            raise ValueError(f"bias_thresholds must contain keys: {required_bias_keys}")
        
        # Validate bias threshold ranges (symmetric pairs)
        line_lower = self.bias_thresholds['macd_line_lower']
        line_upper = self.bias_thresholds['macd_line_upper']
        hist_lower = self.bias_thresholds['macd_histogram_lower']
        hist_upper = self.bias_thresholds['macd_histogram_upper']
        
        if line_lower >= line_upper:
            raise ValueError("macd_line_lower must be less than macd_line_upper")
        if hist_lower >= hist_upper:
            raise ValueError("macd_histogram_lower must be less than macd_histogram_upper")
        if abs(line_lower + line_upper) > 0.01:  # Should be symmetric
            print(f"Warning: MACD line thresholds not symmetric: {line_lower}, {line_upper}")
        if abs(hist_lower + hist_upper) > 0.01:  # Should be symmetric
            print(f"Warning: MACD histogram thresholds not symmetric: {hist_lower}, {hist_upper}")
        
        # Validate strategy thresholds (complex nested structure)
        if not isinstance(self.strategy_thresholds, dict):
            raise TypeError("strategy_thresholds must be dictionary")
        required_bias_categories = {'Strong Bullish', 'Bullish', 'Neutral', 'Bearish', 'Strong Bearish'}
        if not required_bias_categories.issubset(self.strategy_thresholds.keys()):
            raise ValueError(f"strategy_thresholds must contain bias categories: {required_bias_categories}")
        
        for bias_category, thresholds in self.strategy_thresholds.items():
            if not isinstance(thresholds, dict):
                raise TypeError(f"strategy_thresholds['{bias_category}'] must be dictionary")
            if 'buy' not in thresholds or 'sell' not in thresholds:
                raise ValueError(f"strategy_thresholds['{bias_category}'] must contain 'buy' and 'sell' keys")
            
            # Validate threshold values (can be None for some bias categories)
            buy_thresh = thresholds['buy']
            sell_thresh = thresholds['sell']
            
            if buy_thresh is not None:
                if not isinstance(buy_thresh, (int, float)) or not (0.0 <= buy_thresh <= 1.0):
                    raise ValueError(f"buy threshold for {bias_category} must be float in [0.0, 1.0] or None")
            
            if sell_thresh is not None:
                if not isinstance(sell_thresh, (int, float)) or not (0.0 <= sell_thresh <= 1.0):
                    raise ValueError(f"sell threshold for {bias_category} must be float in [0.0, 1.0] or None")
            
            # Validate logical constraints
            if buy_thresh is not None and sell_thresh is not None and buy_thresh >= sell_thresh:
                raise ValueError(f"buy threshold ({buy_thresh}) must be less than sell threshold ({sell_thresh}) for {bias_category}")
        
        # Validate risk management parameters
        if not isinstance(self.stop_loss, (int, float)) or self.stop_loss <= 0:
            raise ValueError("stop_loss must be positive number")
        if not isinstance(self.sl_tp_ratio, (int, float)) or self.sl_tp_ratio <= 0:
            raise ValueError("sl_tp_ratio must be positive number")
        
        # Validate against known ranges from ATS_2
        if self.stop_loss not in [0.5, 1.0, 1.5]:
            print(f"Warning: stop_loss {self.stop_loss} not in typical range [0.5, 1.0, 1.5]")
        if self.sl_tp_ratio not in [1.5, 2.0]:
            print(f"Warning: sl_tp_ratio {self.sl_tp_ratio} not in typical range [1.5, 2.0]")

@dataclass
class ArrayCacheEntry:
    """
    Container for cached numpy array with metadata
    
    CRITICAL for cache management: Stores both array data and metadata
    Used internally by DiskCacheManager for tracking cached arrays
    """
    gp_type: str  # GP type identifier (e.g., 'atr', 'candles', 'trading_signal')
    signature: str  # Array cache signature for disk storage
    array_data: ArrayResult  # Either np.ndarray or Dict[str, np.ndarray] for GP1
    array_shape: Tuple[int, ...]  # Shape of the main array (for logging/debugging)
    parameters: Dict[str, Any]  # Parameters used to generate this array
    generation_time_ms: float = 0.0  # Time taken to generate array (for performance tracking)
    
    def __post_init__(self):
        """Validate cache entry and extract array shape"""
        if not self.gp_type or not isinstance(self.gp_type, str):
            raise ValueError("gp_type must be non-empty string")
        
        if not self.signature or not isinstance(self.signature, str):
            raise ValueError("signature must be non-empty string")
        
        # Validate and extract array shape information
        if isinstance(self.array_data, dict):
            # GP1 case: dict of arrays
            if not self.array_data:
                raise ValueError("array_data dict cannot be empty")
            
            # Use shape of first array as representative shape
            first_array = next(iter(self.array_data.values()))
            if not isinstance(first_array, np.ndarray):
                raise TypeError("All dict values must be numpy arrays")
            
            self.array_shape = first_array.shape
            
        elif isinstance(self.array_data, np.ndarray):
            # GP2-GP14 case: single array
            self.array_shape = self.array_data.shape
            
        else:
            raise TypeError("array_data must be np.ndarray or dict of arrays")
        
        if not isinstance(self.parameters, dict):
            raise TypeError("parameters must be dictionary")

@dataclass
class ArrayBatchResult:
    """
    Container for array batch processing results across all combinations
    
    CRITICAL for performance tracking: Measures batch processing efficiency
    Used to validate 90%+ computation elimination target
    """
    total_combinations: int  # Total combinations processed
    unique_array_parameters: Dict[str, int]  # GP type -> unique parameter combinations count
    arrays_generated: int  # Total unique arrays created (cache misses)
    arrays_reused: int  # Total array reuse instances (cache hits)
    processing_time_ms: float  # Total processing time
    total_cache_size_gb: float  # Final cache size
    
    # Derived metrics (calculated in __post_init__)
    cache_efficiency: float = field(init=False)  # Percentage of computation eliminated
    arrays_per_second: float = field(init=False)  # Processing throughput
    average_reuse_per_array: float = field(init=False)  # Reuse multiplier
    
    def __post_init__(self):
        """Calculate derived performance metrics"""
        # Calculate cache efficiency (percentage of computation eliminated through reuse)
        total_possible_computations = self.total_combinations * 14  # 14 GPs per combination
        if total_possible_computations > 0:
            self.cache_efficiency = (1 - (self.arrays_generated / total_possible_computations)) * 100
        else:
            self.cache_efficiency = 0.0
        
        # Calculate processing throughput
        if self.processing_time_ms > 0:
            self.arrays_per_second = (self.arrays_generated / self.processing_time_ms) * 1000
        else:
            self.arrays_per_second = 0.0
        
        # Calculate average reuse per array
        if self.arrays_generated > 0:
            self.average_reuse_per_array = self.arrays_reused / self.arrays_generated
        else:
            self.average_reuse_per_array = 0.0
    
    def print_summary(self) -> None:
        """Print formatted summary of batch processing results"""
        print(f"🚀 Array Batch Processing Results:")
        print(f"   📊 Combinations: {self.total_combinations:,}")
        print(f"   🔧 Arrays Generated: {self.arrays_generated:,}")
        print(f"   ♻️  Arrays Reused: {self.arrays_reused:,}")
        print(f"   ⚡ Cache Efficiency: {self.cache_efficiency:.1f}%")
        print(f"   ⏱️  Processing Time: {self.processing_time_ms/1000:.1f}s")
        print(f"   🎯 Throughput: {self.arrays_per_second:.1f} arrays/sec")
        print(f"   📈 Reuse Multiplier: {self.average_reuse_per_array:.1f}x")
        print(f"   💾 Cache Size: {self.total_cache_size_gb:.2f}GB")

@dataclass
class ArrayCacheStatistics:
    """
    Comprehensive cache statistics for numpy array storage
    
    CRITICAL for monitoring: Provides detailed breakdown of cache usage
    Used by UltraSimpleDiskCacheManager for memory management decisions
    """
    total_arrays: int = 0
    cache_size_gb: float = 0.0
    array_breakdown: Dict[str, int] = field(default_factory=dict)  # Count per GP type
    granularity_breakdown: Dict[str, int] = field(default_factory=dict)  # Count per granularity
    array_reuse_efficiency: Dict[str, float] = field(default_factory=dict)  # GP type -> reuse %
    
    # Additional statistics
    largest_arrays: Dict[str, float] = field(default_factory=dict)  # GP type -> largest array size MB
    total_disk_files: int = 0  # Total .pkl files on disk
    average_array_size_mb: float = 0.0  # Average array file size
    
    def update_from_cache_scan(self, cache_path: 'Path') -> None:
        """
        Update statistics by scanning cache directory
        
        PERFORMANCE CRITICAL: This method scans disk, use sparingly
        """
        import os
        
        # Reset counters
        self.total_arrays = 0
        self.cache_size_gb = 0.0
        self.array_breakdown.clear()
        self.granularity_breakdown.clear()
        self.largest_arrays.clear()
        self.total_disk_files = 0
        
        total_size_bytes = 0
        file_sizes = []
        
        try:
            # Scan all .pkl files recursively
            for root, dirs, files in os.walk(cache_path):
                root_path = Path(root)
                
                # Extract granularity from path structure
                try:
                    relative_path = root_path.relative_to(cache_path)
                    if len(relative_path.parts) >= 2:
                        granularity = relative_path.parts[0]
                        gp_type = relative_path.parts[1]
                    else:
                        continue  # Skip intermediate directories
                except ValueError:
                    continue
                
                # Process .pkl files in this directory
                for file in files:
                    if file.endswith('.pkl'):
                        file_path = root_path / file
                        try:
                            file_size = file_path.stat().st_size
                            file_size_mb = file_size / (1024**2)
                            
                            # Update counters
                            self.total_arrays += 1
                            self.total_disk_files += 1
                            total_size_bytes += file_size
                            file_sizes.append(file_size_mb)
                            
                            # Update breakdowns
                            self.array_breakdown[gp_type] = self.array_breakdown.get(gp_type, 0) + 1
                            self.granularity_breakdown[granularity] = self.granularity_breakdown.get(granularity, 0) + 1
                            
                            # Track largest arrays per GP type
                            if gp_type not in self.largest_arrays or file_size_mb > self.largest_arrays[gp_type]:
                                self.largest_arrays[gp_type] = file_size_mb
                                
                        except (OSError, IOError):
                            continue  # Skip files that can't be accessed
            
            # Calculate derived statistics
            self.cache_size_gb = total_size_bytes / (1024**3)
            if file_sizes:
                self.average_array_size_mb = sum(file_sizes) / len(file_sizes)
                
        except Exception as e:
            print(f"Warning: Failed to scan cache directory: {e}")
    
    def print_detailed_breakdown(self) -> None:
        """Print detailed cache statistics breakdown"""
        print(f"📊 Array Cache Statistics:")
        print(f"   💾 Total Size: {self.cache_size_gb:.2f}GB")
        print(f"   📁 Total Arrays: {self.total_arrays:,}")
        print(f"   📄 Disk Files: {self.total_disk_files:,}")
        print(f"   📏 Avg Array Size: {self.average_array_size_mb:.1f}MB")
        
        if self.granularity_breakdown:
            print(f"   🕐 By Granularity:")
            for granularity, count in sorted(self.granularity_breakdown.items()):
                print(f"      {granularity}: {count:,} arrays")
        
        if self.array_breakdown:
            print(f"   🔧 By GP Type:")
            for gp_type, count in sorted(self.array_breakdown.items()):
                largest = self.largest_arrays.get(gp_type, 0)
                print(f"      {gp_type}: {count:,} arrays (largest: {largest:.1f}MB)")
```

### **Exception Classes**
```python
# Exception hierarchy for clear error handling
class GPOrganizerError(Exception):
    """Base exception for GPOrganizer and related classes"""
    pass

class CacheMissError(GPOrganizerError):
    """Raised when required cache entry is missing"""
    def __init__(self, message: str, granularity: str = None, gp_type: str = None, signature: str = None):
        super().__init__(message)
        self.granularity = granularity
        self.gp_type = gp_type
        self.signature = signature

class InvalidParameterError(GPOrganizerError):
    """Raised when combination parameters are invalid"""
    def __init__(self, message: str, parameter_name: str = None, parameter_value: Any = None):
        super().__init__(message)
        self.parameter_name = parameter_name
        self.parameter_value = parameter_value

class GPComputationError(GPOrganizerError):
    """Raised when GP computation fails"""
    def __init__(self, message: str, gp_type: str = None, parameters: Dict[str, Any] = None):
        super().__init__(message)
        self.gp_type = gp_type
        self.parameters = parameters

class ArrayValidationError(GPOrganizerError):
    """Raised when array validation fails"""
    def __init__(self, message: str, array_shape: Tuple[int, ...] = None, expected_shape: Tuple[int, ...] = None):
        super().__init__(message)
        self.array_shape = array_shape
        self.expected_shape = expected_shape
```

## 🧪 Testing Requirements

### **Comprehensive Data Class Testing**
```python
# File: tests/test_array_data_classes.py

import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from src.optimization.core_data_structures import (
    PriceData, CombinationParameters, ArrayCacheEntry, 
    ArrayBatchResult, ArrayCacheStatistics,
    InvalidParameterError, ArrayValidationError
)

class TestPriceData:
    """Test PriceData validation and functionality"""
    
    def test_valid_price_data(self):
        """Test creation with valid price DataFrame"""
        # Create valid price DataFrame
        dates = pd.date_range(start='2023-01-01', periods=1000, freq='1min')
        price_df = pd.DataFrame({
            'price': np.random.random(1000) * 100 + 1000
        }, index=dates)
        
        price_data = PriceData(price_df=price_df, symbol="dem08_25", timeframe="1min")
        
        assert price_data.symbol == "dem08_25"
        assert price_data.timeframe == "1min"
        assert len(price_data.price_df) == 1000
        assert 'price' in price_data.price_df.columns
    
    def test_invalid_price_data(self):
        """Test validation catches invalid data"""
        # Test missing price column
        invalid_df = pd.DataFrame({'close': [1, 2, 3]})
        with pytest.raises(ValueError, match="must contain 'price' column"):
            PriceData(price_df=invalid_df)
        
        # Test empty DataFrame
        empty_df = pd.DataFrame({'price': []})
        with pytest.raises(ValueError, match="cannot be empty"):
            PriceData(price_df=empty_df)
        
        # Test non-DataFrame input
        with pytest.raises(TypeError, match="must be pandas DataFrame"):
            PriceData(price_df="not a dataframe")

class TestCombinationParameters:
    """Test CombinationParameters validation and defaults"""
    
    def test_valid_combination_parameters(self):
        """Test creation with valid parameters"""
        params = CombinationParameters(
            combo_id="test_combo_1",
            date_range={'start': '2025-04-01', 'end': '2025-06-30'},
            contracts=['dem08_25', 'dem09_25'],
            granularity='15min',
            macd_params={'short': 12, 'long': 26, 'signal': 9},
            atr_lookback=21,
            bias_thresholds={
                'macd_line_lower': -2.5, 'macd_line_upper': 2.5,
                'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25
            },
            strategy_thresholds={
                'Strong Bullish': {'buy': 0.35, 'sell': None},
                'Bullish': {'buy': 0.25, 'sell': 0.75},
                'Neutral': {'buy': 0.25, 'sell': 0.65},
                'Bearish': {'buy': 0.15, 'sell': 0.65},
                'Strong Bearish': {'buy': None, 'sell': 0.55}
            },
            stop_loss=0.5,
            sl_tp_ratio=2.0
        )
        
        assert params.combo_id == "test_combo_1"
        assert params.macd_params['short'] == 12
        assert params.atr_lookback == 21
        assert params.tp_value == 1.0  # 0.5 * 2.0
        assert params.granularity == '15min'
        assert len(params.contracts) == 2
    
    def test_parameter_validation(self):
        """Test parameter validation catches errors"""
        # Test invalid MACD parameters
        with pytest.raises(ValueError, match="macd_params must contain keys"):
            CombinationParameters(
                combo_id="test",
                date_range={'start': '2025-04-01', 'end': '2025-06-30'},
                contracts=['dem08_25'],
                granularity='15min',
                macd_params={'short': 12},  # Missing long, signal
                atr_lookback=21,
                bias_thresholds={'macd_line_lower': -2.5, 'macd_line_upper': 2.5, 'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25},
                strategy_thresholds={'Strong Bullish': {'buy': 0.35, 'sell': None}, 'Bullish': {'buy': 0.25, 'sell': 0.75}, 'Neutral': {'buy': 0.25, 'sell': 0.65}, 'Bearish': {'buy': 0.15, 'sell': 0.65}, 'Strong Bearish': {'buy': None, 'sell': 0.55}}
            )
        
        # Test invalid ATR lookback
        with pytest.raises(ValueError, match="atr_lookback must be positive"):
            CombinationParameters(
                combo_id="test",
                date_range={'start': '2025-04-01', 'end': '2025-06-30'},
                contracts=['dem08_25'],
                granularity='15min',
                macd_params={'short': 12, 'long': 26, 'signal': 9},
                atr_lookback=-5,
                bias_thresholds={'macd_line_lower': -2.5, 'macd_line_upper': 2.5, 'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25},
                strategy_thresholds={'Strong Bullish': {'buy': 0.35, 'sell': None}, 'Bullish': {'buy': 0.25, 'sell': 0.75}, 'Neutral': {'buy': 0.25, 'sell': 0.65}, 'Bearish': {'buy': 0.15, 'sell': 0.65}, 'Strong Bearish': {'buy': None, 'sell': 0.55}}
            )
        
        # Test empty combo_id
        with pytest.raises(ValueError, match="combo_id must be non-empty"):
            CombinationParameters(
                combo_id="",
                date_range={'start': '2025-04-01', 'end': '2025-06-30'},
                contracts=['dem08_25'],
                granularity='15min',
                macd_params={'short': 12, 'long': 26, 'signal': 9},
                atr_lookback=21,
                bias_thresholds={'macd_line_lower': -2.5, 'macd_line_upper': 2.5, 'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25},
                strategy_thresholds={'Strong Bullish': {'buy': 0.35, 'sell': None}, 'Bullish': {'buy': 0.25, 'sell': 0.75}, 'Neutral': {'buy': 0.25, 'sell': 0.65}, 'Bearish': {'buy': 0.15, 'sell': 0.65}, 'Strong Bearish': {'buy': None, 'sell': 0.55}}
            )
        
        # Test invalid MACD ordering
        with pytest.raises(ValueError, match="MACD short .* must be less than long"):
            CombinationParameters(
                combo_id="test",
                date_range={'start': '2025-04-01', 'end': '2025-06-30'},
                contracts=['dem08_25'],
                granularity='15min',
                macd_params={'short': 26, 'long': 12, 'signal': 9},  # short > long
                atr_lookback=21,
                bias_thresholds={'macd_line_lower': -2.5, 'macd_line_upper': 2.5, 'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25},
                strategy_thresholds={'Strong Bullish': {'buy': 0.35, 'sell': None}, 'Bullish': {'buy': 0.25, 'sell': 0.75}, 'Neutral': {'buy': 0.25, 'sell': 0.65}, 'Bearish': {'buy': 0.15, 'sell': 0.65}, 'Strong Bearish': {'buy': None, 'sell': 0.55}}
            )
        
        # Test invalid bias thresholds (non-symmetric)
        with pytest.raises(ValueError, match="macd_line_lower must be less than macd_line_upper"):
            CombinationParameters(
                combo_id="test",
                date_range={'start': '2025-04-01', 'end': '2025-06-30'},
                contracts=['dem08_25'],
                granularity='15min',
                macd_params={'short': 12, 'long': 26, 'signal': 9},
                atr_lookback=21,
                bias_thresholds={'macd_line_lower': 2.5, 'macd_line_upper': -2.5, 'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25},  # Inverted
                strategy_thresholds={'Strong Bullish': {'buy': 0.35, 'sell': None}, 'Bullish': {'buy': 0.25, 'sell': 0.75}, 'Neutral': {'buy': 0.25, 'sell': 0.65}, 'Bearish': {'buy': 0.15, 'sell': 0.65}, 'Strong Bearish': {'buy': None, 'sell': 0.55}}
            )

class TestArrayCacheEntry:
    """Test ArrayCacheEntry validation and metadata extraction"""
    
    def test_single_array_cache_entry(self):
        """Test cache entry with single array (GP2-GP14)"""
        test_array = np.random.random(1000)
        parameters = {'atr_period': 14, 'granularity': '15min'}
        
        entry = ArrayCacheEntry(
            gp_type='atr',
            signature='atr_14',
            array_data=test_array,
            array_shape=test_array.shape,
            parameters=parameters,
            generation_time_ms=50.0
        )
        
        assert entry.gp_type == 'atr'
        assert entry.signature == 'atr_14'
        assert entry.array_shape == (1000,)
        assert entry.generation_time_ms == 50.0
        assert isinstance(entry.array_data, np.ndarray)
    
    def test_dict_array_cache_entry(self):
        """Test cache entry with dict of arrays (GP1)"""
        ohlc_arrays = {
            "hist_candles": np.random.random((1000, 4)),
            "rt_candles": np.random.random((500, 4))
        }
        parameters = {'granularity': '15min'}
        
        entry = ArrayCacheEntry(
            gp_type='candles',
            signature='candles',
            array_data=ohlc_arrays,
            array_shape=(1000, 4),  # Will be overridden by __post_init__
            parameters=parameters
        )
        
        assert entry.gp_type == 'candles'
        assert entry.array_shape == (1000, 4)  # Shape of first array
        assert isinstance(entry.array_data, dict)
        assert 'hist_candles' in entry.array_data

class TestArrayBatchResult:
    """Test ArrayBatchResult performance metric calculations"""
    
    def test_performance_metrics_calculation(self):
        """Test derived metrics are calculated correctly"""
        result = ArrayBatchResult(
            total_combinations=1000,
            unique_array_parameters={'atr': 3, 'ma': 4, 'candles': 2},
            arrays_generated=100,  # 100 unique arrays generated
            arrays_reused=13900,   # 13,900 reuse instances (1000*14 - 100)
            processing_time_ms=60000,  # 60 seconds
            total_cache_size_gb=5.5
        )
        
        # Check cache efficiency calculation
        # Total possible = 1000 combinations * 14 GPs = 14,000
        # Generated = 100, so eliminated = (14000 - 100) / 14000 = 99.29%
        assert result.cache_efficiency > 99.0
        assert result.cache_efficiency < 99.5
        
        # Check throughput calculation
        assert result.arrays_per_second > 1.5  # Should be ~1.67 arrays/sec
        
        # Check reuse multiplier
        assert result.average_reuse_per_array == 139.0  # 13900 / 100
```

## 🚨 Risk Mitigation

### **Critical Risks and Solutions**
1. **Parameter Validation Gaps**: Comprehensive validation in __post_init__ methods
2. **Type Safety Issues**: Strong typing with Union types and runtime checks
3. **Memory Usage in Statistics**: Lazy loading and caching for performance
4. **Default Value Consistency**: Centralized defaults with validation
5. **Exception Hierarchy**: Clear error types with contextual information

## ✅ Success Criteria

### **Functional Requirements**
- [ ] All data classes validate input parameters correctly
- [ ] Array type definitions support both single arrays and dict of arrays
- [ ] Default values are consistent across all parameter classes
- [ ] Exception hierarchy provides clear error messages
- [ ] Statistics classes accurately track cache performance

### **Performance Requirements**
- [ ] Data class creation completes within 1ms for typical parameters
- [ ] Parameter validation adds minimal overhead
- [ ] Statistics calculation completes within 100ms for large caches
- [ ] Memory usage remains predictable for large combination sets

### **Integration Requirements**
- [ ] Data classes integrate seamlessly with DiskCacheManager (Phase 1.1)
- [ ] Type definitions work correctly with numpy array operations
- [ ] Exception classes provide useful debugging information
- [ ] Statistics classes support memory management decisions

## 📊 Dependencies

### **Prerequisites**
- Phase 1.1: DiskCacheManager implementation (for integration testing)
- Python packages: numpy, pandas, dataclasses, typing
- Exception base classes defined

### **Provides for Next Sub-Phases**
- Complete data structure foundation for array operations
- Parameter validation and extraction framework
- Performance tracking and statistics capabilities
- Type safety for all array operations

---

**Next Sub-Phase**: Phase 1.3 - ArrayCacheSignatureGenerator