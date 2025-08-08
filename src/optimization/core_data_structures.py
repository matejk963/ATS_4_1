"""
Core data structures for ATS optimization system

This module provides the foundational classes for disk-based caching
of numpy arrays used in GP batch processing operations.
"""

import pickle
import shutil
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Union, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Array type definitions
ArrayResult = Union[np.ndarray, Dict[str, np.ndarray]]
OHLCArrays = Dict[str, np.ndarray]  # GP1 special case: {"hist_candles": array(n,4), "rt_candles": array(n,4)}
FeatureArray = np.ndarray  # GP2-GP14: Single numpy arrays (n,) or (n,k)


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


import os

class DiskCacheManager:
    """
    Disk-based numpy array cache management for GPOrganizer batch processing
    
    CRITICAL DESIGN PRINCIPLES:
    1. All arrays stored as pickle files for simplicity and numpy compatibility
    2. Directory structure: cache/{granularity}/{gp_type}/{signature}.pkl
    3. Atomic file operations to prevent corruption
    4. Contract isolation through separate base directories
    5. Support for both single arrays and dict of arrays (GP1 special case)
    """
    
    def __init__(self, contract_name: str, max_cache_gb: float = 1000.0):
        """
        Initialize disk cache manager for specific contract
        
        Args:
            contract_name: Trading contract (e.g., "EURUSD") for directory isolation
            max_cache_gb: Maximum cache size in GB (default 1TB)
        """
        self.contract_name = contract_name
        self.max_cache_gb = max_cache_gb
        
        # CRITICAL: Cross-platform path handling for WSL/PowerShell compatibility
        # Use appropriate path format based on environment
        if os.environ.get('WSL_DISTRO_NAME'):
            # Running in WSL - use WSL mount point
            windows_base = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/ATS_data/fetures")
        else:
            # Running in PowerShell/Windows - use Windows path
            windows_base = Path("C:/Users/krajcovic/Documents/Testing Data/ATS_data/fetures")
        
        project_relative_base = Path.cwd() / "cache_data" / "fetures"
        
        # Determine appropriate base path based on environment
        try:
            # Test if Windows path is actually accessible by trying to create a directory
            if windows_base.exists() or (windows_base.parent.exists() and os.access(str(windows_base.parent), os.W_OK)):
                # Windows path is accessible - use it
                self.base_path = windows_base
                print(f"Using Windows cache path: {windows_base}")
            else:
                # Windows path not accessible - use project-relative
                self.base_path = project_relative_base
                print(f"Using project-relative cache path: {project_relative_base}")
        except (OSError, PermissionError):
            # Any error accessing Windows path - fallback to project-relative
            self.base_path = project_relative_base
            print(f"Windows path inaccessible, using project-relative: {project_relative_base}")
        
        self.contract_path = self.base_path / contract_name
        self.cache_path = self.contract_path / "cache"  # Array cache storage
        self.data_path = self.contract_path / "data"    # Final results storage
        
        # Create directory structure immediately
        self._ensure_directory_structure()
        
        # Initialize statistics tracking
        self._operation_count = 0
        self._last_size_check = 0
        self._cached_size_gb = 0.0
    
    def _ensure_directory_structure(self) -> None:
        """Create required directory structure for array caching"""
        try:
            self.cache_path.mkdir(parents=True, exist_ok=True)
            self.data_path.mkdir(parents=True, exist_ok=True)
            
            # Create initial granularity directories for common cases
            common_granularities = ['15min', '30min', '1h', '4h']
            for granularity in common_granularities:
                (self.cache_path / granularity).mkdir(exist_ok=True)
                
        except PermissionError as e:
            raise RuntimeError(f"Cannot create cache directories for {self.contract_name}: {e}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error creating directories: {e}")
    
    def save_array(self, granularity: str, gp_type: str, signature: str, array_data: ArrayResult) -> None:
        """
        Save numpy array to disk with atomic operation
        
        CRITICAL IMPLEMENTATION DETAILS:
        - Must handle both np.ndarray and Dict[str, np.ndarray] (GP1 case)
        - Use atomic write (temp file + rename) to prevent corruption
        - Create directory structure on demand
        - Validate array data before saving
        
        Args:
            granularity: Time granularity (e.g., '15min')
            gp_type: GP type identifier (e.g., 'atr', 'candles', 'trading_signal')
            signature: Unique cache signature for this array
            array_data: Either np.ndarray or dict of arrays (GP1)
        """
        # Validate inputs
        if not granularity or not gp_type or not signature:
            raise ValueError("granularity, gp_type, and signature cannot be empty")
        
        # Validate array data
        if isinstance(array_data, dict):
            # GP1 case: dict of arrays
            for key, array in array_data.items():
                if not isinstance(array, np.ndarray):
                    raise TypeError(f"GP1 dict value '{key}' must be numpy array, got {type(array)}")
        elif isinstance(array_data, np.ndarray):
            # GP2-GP14 case: single array
            pass
        else:
            raise TypeError(f"array_data must be np.ndarray or dict of arrays, got {type(array_data)}")
        
        # Create directory structure for this granularity/gp_type
        array_cache_path = self.cache_path / granularity / gp_type
        array_cache_path.mkdir(parents=True, exist_ok=True)
        
        # Target file path
        file_path = array_cache_path / f"{signature}.pkl"
        temp_file_path = array_cache_path / f"{signature}.tmp"
        
        try:
            # ATOMIC WRITE: Write to temp file first
            with open(temp_file_path, 'wb') as f:
                pickle.dump(array_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            # Atomic rename (guaranteed atomic on most filesystems)
            temp_file_path.rename(file_path)
            
            # Update operation count for statistics
            self._operation_count += 1
            
        except Exception as e:
            # Clean up temp file if it exists
            if temp_file_path.exists():
                temp_file_path.unlink()
            raise RuntimeError(f"Failed to save array {granularity}/{gp_type}/{signature}: {e}")
    
    def load_array(self, granularity: str, gp_type: str, signature: str) -> ArrayResult:
        """
        Load numpy array from disk with error handling
        
        CRITICAL IMPLEMENTATION DETAILS:
        - Must return correct type (np.ndarray or dict for GP1)
        - Handle corrupted files gracefully
        - Provide clear error messages for debugging
        - Update statistics for cache monitoring
        
        Returns:
            ArrayResult: Either np.ndarray or Dict[str, np.ndarray]
        
        Raises:
            CacheMissError: If file doesn't exist
            RuntimeError: If file is corrupted or cannot be loaded
        """
        file_path = self.cache_path / granularity / gp_type / f"{signature}.pkl"
        
        # Check if file exists
        if not file_path.exists():
            raise CacheMissError(f"Array cache miss: {granularity}/{gp_type}/{signature}")
        
        try:
            with open(file_path, 'rb') as f:
                array_data = pickle.load(f)
            
            # Validate loaded data
            if isinstance(array_data, dict):
                # GP1 case: validate all values are numpy arrays
                for key, array in array_data.items():
                    if not isinstance(array, np.ndarray):
                        raise RuntimeError(f"Corrupted GP1 cache: '{key}' is not numpy array")
            elif not isinstance(array_data, np.ndarray):
                raise RuntimeError(f"Corrupted cache: expected numpy array, got {type(array_data)}")
            
            # Update operation count
            self._operation_count += 1
            
            return array_data
            
        except pickle.PickleError as e:
            raise RuntimeError(f"Corrupted array cache file {granularity}/{gp_type}/{signature}: {e}")
        except Exception as e:
            raise RuntimeError(f"Failed to load array {granularity}/{gp_type}/{signature}: {e}")
    
    def array_exists(self, granularity: str, gp_type: str, signature: str) -> bool:
        """
        Check if array cache entry exists on disk
        
        PERFORMANCE CRITICAL: This method is called frequently during batch processing
        Must be as fast as possible - just check file existence
        """
        file_path = self.cache_path / granularity / gp_type / f"{signature}.pkl"
        return file_path.exists()
    
    def save_assembled_arrays(self, array_results: Dict[str, np.ndarray], filename: str) -> None:
        """
        Save final assembled arrays to data/ directory
        
        CRITICAL for final output: These are the assembled results per combination
        Must be easily loadable for downstream analysis
        
        Args:
            array_results: Dictionary of GP type to numpy array
            filename: Base filename (without extension)
        """
        if not filename:
            raise ValueError("filename cannot be empty")
        
        # Ensure filename ends with .pkl
        if not filename.endswith('.pkl'):
            filename = f"{filename}.pkl"
            
        file_path = self.data_path / filename
        temp_file_path = self.data_path / f"{filename}.tmp"
        
        try:
            # Validate array_results
            for gp_type, array_data in array_results.items():
                if not isinstance(array_data, (np.ndarray, dict)):
                    raise TypeError(f"Invalid array data for {gp_type}: {type(array_data)}")
            
            # Atomic write
            with open(temp_file_path, 'wb') as f:
                pickle.dump(array_results, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            temp_file_path.rename(file_path)
            
        except (TypeError, ValueError) as e:
            # Re-raise validation errors directly
            if temp_file_path.exists():
                temp_file_path.unlink()
            raise e
        except Exception as e:
            if temp_file_path.exists():
                temp_file_path.unlink()
            raise RuntimeError(f"Failed to save assembled arrays to {filename}: {e}")
    
    def save_metadata(self, combinations: List[Dict[str, Any]]) -> None:
        """
        Save combinations metadata as parquet for efficient querying
        
        CRITICAL for debugging and analysis: Store all combination parameters
        """
        if not combinations:
            return
            
        try:
            metadata_df = pd.DataFrame(combinations)
            metadata_path = self.contract_path / f"{self.contract_name}_metadata.parquet"
            
            # Save with compression for space efficiency
            metadata_df.to_parquet(metadata_path, compression='snappy', index=False)
            
        except Exception as e:
            # Non-critical error - log but don't fail
            print(f"Warning: Failed to save metadata: {e}")
    
    def clear_array_cache(self) -> None:
        """
        Clear entire array cache directory
        
        CRITICAL for memory management: Called by UltraSimpleDiskCacheManager
        Must be safe and complete - remove all cache files
        """
        if self.cache_path.exists():
            try:
                shutil.rmtree(self.cache_path)
                self.cache_path.mkdir(parents=True, exist_ok=True)
                
                # Reset cached statistics
                self._cached_size_gb = 0.0
                self._last_size_check = time.time()
                
            except Exception as e:
                raise RuntimeError(f"Failed to clear array cache: {e}")
    
    def estimate_array_cache_size_gb(self) -> float:
        """
        Estimate total array cache size on disk in GB
        
        PERFORMANCE OPTIMIZATION: Cache result for 60 seconds to avoid repeated disk scans
        Called frequently by memory management
        """
        current_time = time.time()
        
        # Use cached value if recent (within 60 seconds)
        if current_time - self._last_size_check < 60 and self._cached_size_gb > 0:
            return self._cached_size_gb
        
        total_size = 0
        try:
            # Recursively scan all .pkl files
            for file_path in self.cache_path.rglob("*.pkl"):
                total_size += file_path.stat().st_size
            
            # Convert to GB and cache result
            self._cached_size_gb = total_size / (1024**3)
            self._last_size_check = current_time
            
            return self._cached_size_gb
            
        except Exception as e:
            print(f"Warning: Failed to estimate cache size: {e}")
            return self._cached_size_gb  # Return last known value
    
    def get_array_cache_usage(self) -> float:
        """Get current array cache disk usage in GB"""
        return self.estimate_array_cache_size_gb()
    
    def get_current_memory_usage(self) -> float:
        """Alias for compatibility with UltraSimpleDiskCacheManager"""
        return self.estimate_array_cache_size_gb()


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
    macd_params: Dict[str, int] = None  # {'short': 12, 'long': 26, 'signal': 9}
    
    # ATR Parameters - Used by GP2, GP10, GP11, GP14
    atr_lookback: int = 21  # ATR lookback period (currently fixed at 21)
    
    # Bias Classification Thresholds - Used by GP11, GP12
    # COMPLEX: MACD line pairs AND histogram pairs (25 combinations)
    bias_thresholds: Dict[str, float] = None  # {
    #     'macd_line_lower': -2.5, 'macd_line_upper': 2.5,
    #     'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25
    # }
    
    # Strategy Position Thresholds - Used by GP12
    # COMPLEX: 6 bias categories with 4^6 = 4,096 combinations
    strategy_thresholds: Dict[str, Dict[str, Optional[float]]] = None  # {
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
        # Set defaults if not provided
        if self.macd_params is None:
            self.macd_params = {'short': 12, 'long': 26, 'signal': 9}
        
        if self.bias_thresholds is None:
            self.bias_thresholds = {
                'macd_line_lower': -2.5, 'macd_line_upper': 2.5,
                'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25
            }
        
        if self.strategy_thresholds is None:
            self.strategy_thresholds = {
                'Strong Bullish': {'buy': 0.35, 'sell': None},
                'Bullish': {'buy': 0.25, 'sell': 0.75},
                'Neutral': {'buy': 0.25, 'sell': 0.65},
                'Bearish': {'buy': 0.15, 'sell': 0.65},
                'Strong Bearish': {'buy': None, 'sell': 0.55}
            }
        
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
    
    def update_from_cache_scan(self, cache_path: Path) -> None:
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


class ArrayCacheSignatureGenerator:
    """
    Signature generation for array cache keys - optimized for batch processing
    
    CRITICAL DESIGN PRINCIPLES:
    1. Same parameters → Same signature (consistency)
    2. Different parameters → Different signatures (collision resistance)
    3. Human-readable signatures when possible (debugging)
    4. Fast generation for batch processing performance
    5. Support for all 14 GP parameter patterns
    
    SIGNATURE PATTERNS:
    - Simple GPs: Use parameter-based names (e.g., "atr_14", "ma_12")
    - Complex GPs: Use hash-based names (e.g., "signal_a3b7c2d9")
    - Granularity-only GPs: Use simple names (e.g., "candles", "swing", "position")
    """
    
    @staticmethod
    def create_array_signature(gp_type: str, granularity: str, **params) -> str:
        """
        Create array cache signature for disk storage
        
        CRITICAL: This method determines cache reuse efficiency
        Must generate identical signatures for identical parameter sets
        
        Args:
            gp_type: GP type identifier ('atr', 'candles', 'trading_signal', etc.)
            granularity: Time granularity ('15min', '30min', etc.)
            **params: All parameters needed for this GP type
            
        Returns:
            str: Unique cache signature for this parameter combination
        """
        if not gp_type or not isinstance(gp_type, str):
            raise ValueError("gp_type must be non-empty string")
        
        if not granularity or not isinstance(granularity, str):
            raise ValueError("granularity must be non-empty string")
        
        # Dispatch to specific signature generators based on GP type
        signature_generators = {
            # Foundation GPs (1-3)
            'candles': ArrayCacheSignatureGenerator._generate_candles_signature,
            'atr': ArrayCacheSignatureGenerator._generate_atr_signature,
            'ma': ArrayCacheSignatureGenerator._generate_ma_signature,
            
            # MACD Chain GPs (4-7)
            'macd_lines': ArrayCacheSignatureGenerator._generate_macd_lines_signature,
            'macd_lines_candles': ArrayCacheSignatureGenerator._generate_macd_candles_signature,
            'macd_signal': ArrayCacheSignatureGenerator._generate_macd_signal_signature,
            'macd_hist': ArrayCacheSignatureGenerator._generate_macd_hist_signature,
            
            # Swing Analysis GPs (8-9)
            'swing_points': ArrayCacheSignatureGenerator._generate_swing_signature,
            'price_position': ArrayCacheSignatureGenerator._generate_position_signature,
            
            # Advanced Analysis GPs (10-12)
            'norm_macd_line': ArrayCacheSignatureGenerator._generate_norm_macd_line_signature,
            'norm_macd_hist': ArrayCacheSignatureGenerator._generate_norm_macd_hist_signature,
            'bias_classification': ArrayCacheSignatureGenerator._generate_bias_signature,
            'trading_signal': ArrayCacheSignatureGenerator._generate_trading_signal_signature,
            
            # Risk Management GPs (13-14)
            'sl_distances': ArrayCacheSignatureGenerator._generate_sl_distances_signature,
            'tp_distances': ArrayCacheSignatureGenerator._generate_tp_distances_signature
        }
        
        generator = signature_generators.get(gp_type)
        if not generator:
            # Fallback for unknown GP types
            return ArrayCacheSignatureGenerator._generate_hash_signature(gp_type, granularity, **params)
        
        try:
            signature = generator(granularity, **params)
            
            # Validate signature format
            if not signature or not isinstance(signature, str):
                raise ValueError(f"Invalid signature generated for {gp_type}: {signature}")
            
            # Ensure signature is filesystem-safe
            if any(char in signature for char in '<>:"/\\|?*'):
                raise ValueError(f"Signature contains invalid filesystem characters: {signature}")
            
            return signature
            
        except ValueError:
            # Re-raise validation errors as-is for proper test behavior
            raise
        except Exception as e:
            raise RuntimeError(f"Failed to generate signature for {gp_type}: {e}")
    
    # Foundation GP Signature Generators
    @staticmethod
    def _generate_candles_signature(granularity: str, **params) -> str:
        """GP1: Candles signature - granularity handled by directory structure"""
        return "candles"
    
    @staticmethod
    def _generate_atr_signature(granularity: str, **params) -> str:
        """GP2: ATR signature - period only (granularity handled by directory structure)"""
        atr_period = params.get('atr_period')
        if atr_period is None:
            raise ValueError("atr_period required for ATR signature")
        return f"atr_{atr_period}"
    
    @staticmethod
    def _generate_ma_signature(granularity: str, **params) -> str:
        """GP3: MA signature - individual lookback period ONLY"""
        lookback = params.get('lookback')
        if lookback is None:
            raise ValueError("MA signature requires explicit 'lookback' parameter - do not pass MACD params")
        return f"ma_{lookback}"
    
    # MACD Chain Signature Generators
    @staticmethod
    def _generate_macd_lines_signature(granularity: str, **params) -> str:
        """GP4: MACD Lines signature - fast/slow combination"""
        fast = params.get('fast')
        slow = params.get('slow')
        if fast is None or slow is None:
            raise ValueError("fast and slow required for MACD lines signature")
        return f"macd_{fast}_{slow}"
    
    @staticmethod
    def _generate_macd_candles_signature(granularity: str, **params) -> str:
        """GP5: MACD Candles signature - same as MACD lines"""
        return ArrayCacheSignatureGenerator._generate_macd_lines_signature(granularity, **params)
    
    @staticmethod
    def _generate_macd_signal_signature(granularity: str, **params) -> str:
        """GP6: MACD Signal signature - fast/slow/signal combination"""
        fast = params.get('fast')
        slow = params.get('slow')
        signal = params.get('signal')
        if fast is None or slow is None or signal is None:
            raise ValueError("fast, slow, and signal required for MACD signal signature")
        return f"macd_signal_{fast}_{slow}_{signal}"
    
    @staticmethod
    def _generate_macd_hist_signature(granularity: str, **params) -> str:
        """GP7: MACD Histogram signature - same as MACD signal"""
        return ArrayCacheSignatureGenerator._generate_macd_signal_signature(granularity, **params)
    
    # Swing Analysis Signature Generators
    @staticmethod
    def _generate_swing_signature(granularity: str, **params) -> str:
        """GP8: Swing Points signature - granularity handled by directory structure"""
        return "swing"
    
    @staticmethod
    def _generate_position_signature(granularity: str, **params) -> str:
        """GP9: Price Position signature - granularity handled by directory structure"""
        return "position"
    
    # Advanced Analysis Signature Generators
    @staticmethod
    def _generate_norm_macd_line_signature(granularity: str, **params) -> str:
        """GP10a: Normalized MACD Line signature - MACD params + ATR period"""
        fast = params.get('fast')
        slow = params.get('slow')
        atr_period = params.get('atr_period')
        if fast is None or slow is None or atr_period is None:
            raise ValueError("fast, slow, and atr_period required for normalized MACD line signature")
        return f"norm_macd_line_{fast}_{slow}_{atr_period}"
    
    @staticmethod
    def _generate_norm_macd_hist_signature(granularity: str, **params) -> str:
        """GP10b: Normalized MACD Histogram signature - MACD params + signal + ATR"""
        fast = params.get('fast')
        slow = params.get('slow')
        signal = params.get('signal')
        atr_period = params.get('atr_period')
        if fast is None or slow is None or signal is None or atr_period is None:
            raise ValueError("fast, slow, signal, and atr_period required for normalized MACD hist signature")
        return f"norm_macd_hist_{fast}_{slow}_{signal}_{atr_period}"
    
    @staticmethod
    def _generate_bias_signature(granularity: str, **params) -> str:
        """GP11: Bias Classification signature - normalized MACD + bias thresholds"""
        # Get base normalized MACD parameters
        fast = params.get('fast')
        slow = params.get('slow')
        signal = params.get('signal')
        atr_period = params.get('atr_period')
        
        # Get bias thresholds
        bias_bullish = params.get('bias_bullish')
        bias_bearish = params.get('bias_bearish')
        
        if any(x is None for x in [fast, slow, signal, atr_period, bias_bullish, bias_bearish]):
            raise ValueError("fast, slow, signal, atr_period, bias_bullish, bias_bearish required for bias signature")
        
        # Use hash for complex parameter combinations
        param_str = f"bias_{fast}_{slow}_{signal}_{atr_period}_{bias_bullish}_{bias_bearish}"
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:8]
        return f"bias_{param_hash}"
    
    @staticmethod
    def _generate_trading_signal_signature(granularity: str, **params) -> str:
        """GP12: Trading Signal signature - all parameters (most complex)"""
        # Required parameters for trading signals
        required_params = [
            'fast', 'slow', 'signal', 'atr_period',
            'bias_bullish', 'bias_bearish', 'pos_high', 'pos_low'
        ]
        
        # Check all required parameters are present
        for param in required_params:
            if params.get(param) is None:
                raise ValueError(f"{param} required for trading signal signature")
        
        # Create deterministic parameter string
        param_values = [str(params[param]) for param in sorted(required_params)]
        param_str = f"signal_{'_'.join(param_values)}"
        
        # Use hash for manageable signature length
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:12]  # Longer hash for complex parameters
        return f"signal_{param_hash}"
    
    # Risk Management Signature Generators
    @staticmethod
    def _generate_sl_distances_signature(granularity: str, **params) -> str:
        """GP13: SL Distances signature - sl_ratio + ATR period"""
        sl_ratio = params.get('sl_ratio')
        atr_period = params.get('atr_period')
        if sl_ratio is None or atr_period is None:
            raise ValueError("sl_ratio and atr_period required for SL distances signature")
        
        # Format float consistently to avoid precision issues
        sl_str = f"{sl_ratio:.4f}".rstrip('0').rstrip('.')
        return f"sl_distances_{sl_str}_{atr_period}"
    
    @staticmethod
    def _generate_tp_distances_signature(granularity: str, **params) -> str:
        """GP14: TP Distances signature - sl_ratio + sl_tp_ratio + ATR period"""
        sl_ratio = params.get('sl_ratio')
        sl_tp_ratio = params.get('sl_tp_ratio')
        atr_period = params.get('atr_period')
        if sl_ratio is None or sl_tp_ratio is None or atr_period is None:
            raise ValueError("sl_ratio, sl_tp_ratio, and atr_period required for TP distances signature")
        
        # Format floats consistently
        sl_str = f"{sl_ratio:.4f}".rstrip('0').rstrip('.')
        sl_tp_str = f"{sl_tp_ratio:.4f}".rstrip('0').rstrip('.')
        return f"tp_distances_{sl_str}_{sl_tp_str}_{atr_period}"
    
    # Fallback Hash Generator
    @staticmethod
    def _generate_hash_signature(gp_type: str, granularity: str, **params) -> str:
        """Fallback hash-based signature for unknown GP types"""
        # Create deterministic parameter string
        param_items = sorted(params.items())
        param_str = f"{gp_type}_{granularity}_{'_'.join(f'{k}_{v}' for k, v in param_items)}"
        
        # Generate hash
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:10]
        return f"{gp_type}_{param_hash}"


class StandardParameterExtractor:
    """
    CRITICAL: Standardized parameter extraction to ensure consistent signatures
    
    This class bridges between user combination parameters and signature generation
    Must extract parameters in exactly the same way every time
    """
    
    @staticmethod
    def get_granularity(combination: Dict[str, Any]) -> str:
        """Get granularity with consistent default"""
        granularity = combination.get('granularity', '15min')
        if not isinstance(granularity, str):
            raise TypeError("granularity must be string")
        return granularity
    
    @staticmethod 
    def get_macd_params(combination: Dict[str, Any]) -> Dict[str, int]:
        """Get MACD parameters with consistent defaults and validation"""
        macd_params = combination.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9})
        
        if not isinstance(macd_params, dict):
            raise TypeError("macd_params must be dictionary")
        
        # Ensure all required keys present
        required_keys = {'fast', 'slow', 'signal'}
        if not required_keys.issubset(macd_params.keys()):
            raise ValueError(f"macd_params must contain keys: {required_keys}")
        
        # Ensure all values are integers
        for key, value in macd_params.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"macd_params['{key}'] must be positive integer, got {value}")
        
        return macd_params
    
    @staticmethod
    def get_atr_period(combination: Dict[str, Any]) -> int:
        """Get ATR period with consistent default and validation"""
        atr_period = combination.get('atr_period', 14)
        
        if not isinstance(atr_period, int) or atr_period <= 0:
            raise ValueError(f"atr_period must be positive integer, got {atr_period}")
        
        return atr_period
    
    @staticmethod
    def get_bias_thresholds(combination: Dict[str, Any]) -> Dict[str, float]:
        """Get bias thresholds with consistent defaults and validation"""
        bias_thresholds = combination.get('bias_thresholds', {'bullish': 0.5, 'bearish': -0.5})
        
        if not isinstance(bias_thresholds, dict):
            raise TypeError("bias_thresholds must be dictionary")
        
        # Ensure required keys present
        required_keys = {'bullish', 'bearish'}
        if not required_keys.issubset(bias_thresholds.keys()):
            raise ValueError(f"bias_thresholds must contain keys: {required_keys}")
        
        # Validate values
        for key, value in bias_thresholds.items():
            if not isinstance(value, (int, float)):
                raise TypeError(f"bias_thresholds['{key}'] must be number, got {type(value)}")
        
        return bias_thresholds
    
    @staticmethod
    def get_position_thresholds(combination: Dict[str, Any]) -> Dict[str, float]:
        """Get position thresholds with consistent defaults and validation"""
        position_thresholds = combination.get('position_thresholds', {'high': 0.7, 'low': 0.3})
        
        if not isinstance(position_thresholds, dict):
            raise TypeError("position_thresholds must be dictionary")
        
        # Ensure required keys present
        required_keys = {'high', 'low'}
        if not required_keys.issubset(position_thresholds.keys()):
            raise ValueError(f"position_thresholds must contain keys: {required_keys}")
        
        # Validate values and logical ordering
        high_val = position_thresholds['high']
        low_val = position_thresholds['low']
        
        if not isinstance(high_val, (int, float)) or not isinstance(low_val, (int, float)):
            raise TypeError("position_thresholds values must be numbers")
        
        if high_val <= low_val:
            raise ValueError("position_thresholds['high'] must be > position_thresholds['low']")
        
        return position_thresholds
    
    @staticmethod
    def get_sl_ratio(combination: Dict[str, Any]) -> float:
        """Get stop loss ratio with consistent default and validation"""
        sl_ratio = combination.get('sl_ratio', 0.02)
        
        if not isinstance(sl_ratio, (int, float)) or sl_ratio <= 0:
            raise ValueError(f"sl_ratio must be positive number, got {sl_ratio}")
        
        return float(sl_ratio)  # Ensure float type
    
    @staticmethod
    def get_sl_tp_ratio(combination: Dict[str, Any]) -> float:
        """Get SL/TP ratio with consistent default and validation"""
        sl_tp_ratio = combination.get('sl_tp_ratio', 2.0)
        
        if not isinstance(sl_tp_ratio, (int, float)) or sl_tp_ratio <= 0:
            raise ValueError(f"sl_tp_ratio must be positive number, got {sl_tp_ratio}")
        
        return float(sl_tp_ratio)  # Ensure float type
    
    @staticmethod
    def extract_signature_parameters(gp_type: str, combination: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract all parameters needed for signature generation for specific GP type
        
        CRITICAL: This method determines which parameters are used for each GP signature
        Must be perfectly consistent to ensure cache reuse works correctly
        """
        granularity = StandardParameterExtractor.get_granularity(combination)
        
        # Base parameters always needed
        signature_params = {'granularity': granularity}
        
        # Add GP-specific parameters
        if gp_type in ['candles']:
            # GP1: Only granularity needed
            pass
            
        elif gp_type in ['atr']:
            # GP2: ATR period needed
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            
        # NOTE: 'ma' type is NOT handled here - MA signatures require specific lookback periods
        # MA signatures are generated directly during batch processing with individual periods:
        # create_array_signature('ma', granularity, lookback=12) → "ma_12"
        # create_array_signature('ma', granularity, lookback=26) → "ma_26"
            
        elif gp_type in ['macd_lines', 'macd_lines_candles']:
            # GP4, GP5: MACD lines need fast/slow
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            signature_params['fast'] = macd_params['fast']
            signature_params['slow'] = macd_params['slow']
            
        elif gp_type in ['macd_signal', 'macd_hist']:
            # GP6, GP7: MACD signal/hist need fast/slow/signal
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            signature_params.update(macd_params)
            
        elif gp_type in ['swing_points', 'price_position']:
            # GP8, GP9: Only granularity needed
            pass
            
        elif gp_type in ['norm_macd_line']:
            # GP10a: Normalized MACD line
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            signature_params['fast'] = macd_params['fast']
            signature_params['slow'] = macd_params['slow']
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            
        elif gp_type in ['norm_macd_hist']:
            # GP10b: Normalized MACD histogram
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            signature_params.update(macd_params)
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            
        elif gp_type in ['bias_classification']:
            # GP11: Bias classification
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            bias_thresholds = StandardParameterExtractor.get_bias_thresholds(combination)
            signature_params.update(macd_params)
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            signature_params['bias_bullish'] = bias_thresholds['bullish']
            signature_params['bias_bearish'] = bias_thresholds['bearish']
            
        elif gp_type in ['trading_signal']:
            # GP12: Trading signals (most complex)
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            bias_thresholds = StandardParameterExtractor.get_bias_thresholds(combination)
            position_thresholds = StandardParameterExtractor.get_position_thresholds(combination)
            
            signature_params.update(macd_params)
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            signature_params['bias_bullish'] = bias_thresholds['bullish']
            signature_params['bias_bearish'] = bias_thresholds['bearish']
            signature_params['pos_high'] = position_thresholds['high']
            signature_params['pos_low'] = position_thresholds['low']
            
        elif gp_type in ['sl_distances']:
            # GP13: SL distances
            signature_params['sl_ratio'] = StandardParameterExtractor.get_sl_ratio(combination)
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            
        elif gp_type in ['tp_distances']:
            # GP14: TP distances
            signature_params['sl_ratio'] = StandardParameterExtractor.get_sl_ratio(combination)
            signature_params['sl_tp_ratio'] = StandardParameterExtractor.get_sl_tp_ratio(combination)
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
        
        return signature_params


# =============================================================================
# Phase 1.4: UltraSimpleDiskCacheManager - Memory Management Layer
# =============================================================================

import time
import gc
from typing import List

class UltraSimpleDiskCacheManager:
    """
    Ultra-simple disk cache management for GPOrganizer batch processing
    
    DESIGN PHILOSOPHY:
    - When cache gets full (80% of limit), clear entire cache directory
    - Simple binary approach: full cache or empty cache
    - Batch processing regenerates entries as needed
    - No complex eviction algorithms or partial clearing
    - Predictable behavior and minimal complexity
    
    CACHE CLEARING STRATEGY:
    - 70% threshold: Start monitoring and warnings
    - 80% threshold: Clear entire cache directory
    - Benefits: Simple, fast, no partial corruption, batch processing handles regeneration
    """
    
    def __init__(self, gp_organizer, contract_name: str, max_cache_gb: float = 1000.0):
        """
        Initialize ultra-simple disk cache manager
        
        Args:
            gp_organizer: Reference to GPOrganizer instance (for integration)
            contract_name: Trading contract name for isolation
            max_cache_gb: Maximum cache size in GB (default 1TB)
        """
        self.gp_organizer = gp_organizer  # Reference for integration
        self.contract_name = contract_name
        self.max_cache_gb = max_cache_gb
        
        # Get DiskCacheManager from GPOrganizer
        if hasattr(gp_organizer, 'disk_cache_manager'):
            self.disk_cache_manager = gp_organizer.disk_cache_manager
        else:
            # Create temporary reference for testing
            self.disk_cache_manager = DiskCacheManager(contract_name, max_cache_gb)
        
        # Cache monitoring configuration
        self.warning_threshold = 0.7   # 70% - start detailed monitoring
        self.clearing_threshold = 0.8  # 80% - clear entire cache
        self.monitoring_enabled = True
        
        # Statistics tracking
        self.cache_clears_count = 0
        self.last_cache_clear_time = None
        self.monitoring_start_time = time.time()
        self.total_gb_cleared = 0.0
        
        # Performance tracking
        self._cache_operation_count = 0
        self._last_detailed_log = 0
        
        print(f"🔧 UltraSimpleDiskCacheManager initialized for {contract_name}")
        print(f"   💾 Max cache size: {max_cache_gb:.0f}GB")
        print(f"   ⚠️  Warning threshold: {self.warning_threshold*100:.0f}%")
        print(f"   🚨 Clearing threshold: {self.clearing_threshold*100:.0f}%")
    
    def check_disk_cache_and_evict_if_needed(self) -> None:
        """
        Ultra-simple disk cache check with progressive thresholds
        
        CRITICAL: This method is called frequently during batch processing
        Must be fast and reliable
        
        Thresholds:
        - < 70%: Normal operation with periodic logging
        - 70-80%: Detailed monitoring and warnings  
        - >= 80%: Clear entire cache directory
        """
        if not self.monitoring_enabled:
            return
        
        try:
            # Get current cache usage
            current_usage_gb = self.disk_cache_manager.get_current_memory_usage()
            usage_percentage = (current_usage_gb / self.max_cache_gb) * 100
            
            # Check clearing threshold first (most critical)
            if usage_percentage >= self.clearing_threshold * 100:
                print(f"🚨 CACHE FULL: {current_usage_gb:.1f}GB ({usage_percentage:.1f}%) - clearing cache directory")
                self._clear_disk_cache()
                return
            
            # Check warning threshold
            elif usage_percentage >= self.warning_threshold * 100:
                print(f"⚠️  CACHE WARNING: {current_usage_gb:.1f}GB ({usage_percentage:.1f}%) - approaching limit")
                self._log_cache_breakdown()
                return
            
            # Normal operation - log periodically
            else:
                self._cache_operation_count += 1
                current_time = time.time()
                
                # Log every 100 operations or every 5 minutes
                if (self._cache_operation_count % 100 == 0 or 
                    current_time - self._last_detailed_log > 300):
                    
                    print(f"💾 Cache usage: {current_usage_gb:.1f}GB ({usage_percentage:.1f}%)")
                    self._last_detailed_log = current_time
                    
        except Exception as e:
            # Non-critical error - log but don't break processing
            print(f"Warning: Cache monitoring failed: {e}")
    
    def _clear_disk_cache(self) -> None:
        """
        Ultra-simple eviction: clear entire cache directory
        
        CRITICAL OPERATION: This enables continued processing when cache is full
        Must be safe, complete, and fast
        
        Benefits of complete clearing:
        - Simple implementation with no edge cases
        - No partial state corruption
        - Batch processing regenerates needed entries
        - Predictable memory behavior
        - Fast operation (single directory delete)
        """
        start_time = time.time()
        
        try:
            # Get pre-clear statistics for logging
            pre_clear_stats = self.get_cache_statistics()
            pre_clear_size = pre_clear_stats.get('current_usage_gb', 0.0)
            pre_clear_files = pre_clear_stats.get('total_cache_entries', 0)
            
            print(f"🗑️  Starting cache clear operation...")
            print(f"   📊 Pre-clear: {pre_clear_size:.1f}GB, {pre_clear_files:,} files")
            
            # Clear all cache entries through DiskCacheManager
            self.disk_cache_manager.clear_array_cache()
            
            # Update tracking statistics
            self.cache_clears_count += 1
            self.last_cache_clear_time = time.time()
            self.total_gb_cleared += pre_clear_size
            clearing_time = self.last_cache_clear_time - start_time
            
            # Force Python garbage collection to free memory
            gc.collect()
            
            # Log detailed clearing information
            print(f"✅ Cache cleared successfully in {clearing_time:.2f}s")
            print(f"   💾 Freed: {pre_clear_size:.1f}GB")
            print(f"   📁 Removed: {pre_clear_files:,} cache files")
            print(f"   🔢 Total clears this session: {self.cache_clears_count}")
            print(f"   📈 Total GB cleared this session: {self.total_gb_cleared:.1f}GB")
            
            # Post-clear verification
            post_clear_size = self.disk_cache_manager.get_current_memory_usage()
            if post_clear_size > 1.0:  # Should be near 0 after clearing
                print(f"⚠️  Warning: {post_clear_size:.1f}GB remaining after clear")
            
        except Exception as e:
            # Critical error - cache clearing failed
            print(f"❌ CRITICAL: Cache clearing failed: {e}")
            # Try to continue - batch processing might still work
            
    def _log_cache_breakdown(self) -> None:
        """
        Log detailed cache usage breakdown when approaching limits
        
        MONITORING: Helps understand cache usage patterns
        Called when usage exceeds warning threshold
        """
        try:
            stats = self.get_cache_statistics()
            
            print(f"📋 Detailed Cache Breakdown:")
            print(f"   💾 Total usage: {stats['current_usage_gb']:.1f}GB / {stats['max_cache_gb']:.0f}GB")
            print(f"   📁 Total files: {stats['total_cache_entries']:,}")
            print(f"   📊 Usage: {(stats['current_usage_gb']/stats['max_cache_gb']*100):.1f}%")
            
            # Log granularity breakdown if available
            if 'granularity_breakdown' in stats and stats['granularity_breakdown']:
                print(f"   🕐 By granularity:")
                for granularity, count in sorted(stats['granularity_breakdown'].items()):
                    print(f"      {granularity}: {count:,} files")
            
            # Log GP type breakdown if available
            if 'gp_breakdown' in stats and stats['gp_breakdown']:
                print(f"   🔧 By GP type:")
                for gp_type, count in sorted(stats['gp_breakdown'].items()):
                    print(f"      {gp_type}: {count:,} files")
                    
            # Log file size breakdown if available
            if 'file_size_breakdown' in stats and stats['file_size_breakdown']:
                sizes = stats['file_size_breakdown']
                print(f"   📏 By file size:")
                print(f"      Small (<1MB): {sizes.get('small', 0):,} files")
                print(f"      Medium (1-10MB): {sizes.get('medium', 0):,} files")
                print(f"      Large (>10MB): {sizes.get('large', 0):,} files")
                
        except Exception as e:
            print(f"Warning: Failed to log cache breakdown: {e}")
    
    def get_cache_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive disk cache statistics with detailed breakdowns
        
        PERFORMANCE CRITICAL: Used for monitoring and management decisions
        Must be efficient for frequent calls during batch processing
        """
        try:
            current_usage = self.disk_cache_manager.get_current_memory_usage()
            usage_percentage = (current_usage / self.max_cache_gb) * 100
            
            # Initialize statistics dictionary
            stats = {
                'current_usage_gb': current_usage,
                'max_cache_gb': self.max_cache_gb,
                'usage_percentage': usage_percentage,
                'total_cache_entries': 0,
                'granularity_breakdown': {},
                'gp_breakdown': {},
                'file_size_breakdown': {'small': 0, 'medium': 0, 'large': 0}
            }
            
            # Detailed analysis of cache directory structure
            cache_path = self.disk_cache_manager.cache_path
            if cache_path.exists():
                total_entries = 0
                
                # Scan cache directory structure
                for granularity_dir in cache_path.iterdir():
                    if granularity_dir.is_dir():
                        granularity_entries = 0
                        
                        for gp_dir in granularity_dir.iterdir():
                            if gp_dir.is_dir():
                                # Count .pkl files in this GP directory
                                pkl_files = list(gp_dir.glob("*.pkl"))
                                gp_entries = len(pkl_files)
                                
                                # Update counters
                                granularity_entries += gp_entries
                                total_entries += gp_entries
                                stats['gp_breakdown'][gp_dir.name] = stats['gp_breakdown'].get(gp_dir.name, 0) + gp_entries
                                
                                # Analyze file sizes for breakdown
                                for pkl_file in pkl_files:
                                    try:
                                        file_size_mb = pkl_file.stat().st_size / (1024**2)
                                        if file_size_mb < 1:
                                            stats['file_size_breakdown']['small'] += 1
                                        elif file_size_mb <= 10:
                                            stats['file_size_breakdown']['medium'] += 1
                                        else:
                                            stats['file_size_breakdown']['large'] += 1
                                    except (OSError, IOError):
                                        continue  # Skip files that can't be accessed
                        
                        # Update granularity breakdown
                        if granularity_entries > 0:
                            stats['granularity_breakdown'][granularity_dir.name] = granularity_entries
                
                stats['total_cache_entries'] = total_entries
            
            # Add session statistics
            session_duration = time.time() - self.monitoring_start_time
            stats['session_stats'] = {
                'cache_clears_count': self.cache_clears_count,
                'session_duration_hours': session_duration / 3600,
                'last_cache_clear': self.last_cache_clear_time,
                'total_gb_cleared': self.total_gb_cleared,
                'monitoring_enabled': self.monitoring_enabled,
                'operation_count': self._cache_operation_count
            }
            
            # Add threshold information
            stats['threshold_info'] = {
                'warning_threshold': self.warning_threshold,
                'clearing_threshold': self.clearing_threshold,
                'warning_gb': self.max_cache_gb * self.warning_threshold,
                'clearing_gb': self.max_cache_gb * self.clearing_threshold,
                'remaining_gb': self.max_cache_gb - current_usage
            }
            
            return stats
            
        except Exception as e:
            # Return minimal stats on error
            print(f"Warning: Failed to get detailed cache statistics: {e}")
            return {
                'current_usage_gb': 0.0,
                'max_cache_gb': self.max_cache_gb,
                'usage_percentage': 0.0,
                'total_cache_entries': 0,
                'error': str(e)
            }
    
    def estimate_cache_size(self) -> float:
        """
        Estimate total cache size in GB with performance caching
        
        PERFORMANCE OPTIMIZATION: Cache result for 60 seconds to avoid repeated disk scans
        Used frequently by monitoring and batch processing
        """
        return self.disk_cache_manager.estimate_array_cache_size_gb()
    
    def force_cache_clear(self) -> None:
        """
        Force immediate cache clearing (for testing and manual management)
        
        TESTING/DEBUG: Allows manual cache clearing regardless of thresholds
        """
        print(f"🔧 Force clearing cache for {self.contract_name}")
        self._clear_disk_cache()
    
    def disable_monitoring(self) -> None:
        """Disable cache monitoring (for testing)"""
        self.monitoring_enabled = False
        print(f"⏸️  Cache monitoring disabled for {self.contract_name}")
    
    def enable_monitoring(self) -> None:
        """Enable cache monitoring"""
        self.monitoring_enabled = True
        print(f"▶️  Cache monitoring enabled for {self.contract_name}")
    
    def get_monitoring_summary(self) -> Dict[str, Any]:
        """
        Get summary of monitoring activity and performance
        
        REPORTING: Used for system health monitoring and optimization
        """
        session_duration = time.time() - self.monitoring_start_time
        
        return {
            'contract_name': self.contract_name,
            'max_cache_gb': self.max_cache_gb,
            'monitoring_enabled': self.monitoring_enabled,
            'session_duration_hours': session_duration / 3600,
            'cache_clears_count': self.cache_clears_count,
            'total_gb_cleared': self.total_gb_cleared,
            'last_cache_clear': self.last_cache_clear_time,
            'operation_count': self._cache_operation_count,
            'current_usage_gb': self.disk_cache_manager.get_current_memory_usage(),
            'warning_threshold': self.warning_threshold,
            'clearing_threshold': self.clearing_threshold
        }
    
    def print_monitoring_summary(self) -> None:
        """Print formatted monitoring summary"""
        summary = self.get_monitoring_summary()
        
        print(f"📊 Cache Monitoring Summary - {summary['contract_name']}")
        print(f"   💾 Max Size: {summary['max_cache_gb']:.0f}GB")
        print(f"   📈 Current Usage: {summary['current_usage_gb']:.1f}GB")
        print(f"   ⏱️  Session Duration: {summary['session_duration_hours']:.1f}h")
        print(f"   🗑️  Cache Clears: {summary['cache_clears_count']}")
        print(f"   📊 Total Cleared: {summary['total_gb_cleared']:.1f}GB")
        print(f"   🔄 Operations: {summary['operation_count']:,}")
        print(f"   📊 Status: {'Monitoring' if summary['monitoring_enabled'] else 'Disabled'}")
    
    def estimate_processing_cache_requirements(self, combinations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Estimate cache requirements before processing starts
        
        PREDICTIVE ANALYSIS: Helps determine if cache clearing needed before batch processing
        Provides recommendations for optimal processing
        """
        if not combinations:
            return {'total_estimated_gb': 0.0, 'recommendations': ['No combinations to process']}
        
        try:
            # Extract unique parameters across all combinations
            
            # Remove granularity from parameter tuples - handled by directory structure
            unique_granularities = set()
            unique_atr_params = set()
            unique_ma_params = set()
            unique_macd_line_params = set()
            unique_macd_signal_params = set()
            unique_sl_distance_params = set()
            unique_tp_distance_params = set()
            
            for combination in combinations:
                # Use defaults for missing parameters to handle partial combinations
                granularity = combination.get('granularity', '15min')
                macd_params = combination.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9})
                atr_period = combination.get('atr_period', 14)
                sl_ratio = combination.get('sl_ratio', 0.02)
                sl_tp_ratio = combination.get('sl_tp_ratio', 2.0)
                
                # GP1: Candles - granularity only (handled by directory structure)
                unique_granularities.add(granularity)
                
                # GP2: ATR - atr_period only (granularity handled by directory)
                unique_atr_params.add((atr_period,))
                
                # GP3: MA - individual lookback periods only (prevent "fast always wins" bug)
                unique_ma_params.add((macd_params['fast'],))   # MA(12) 
                unique_ma_params.add((macd_params['slow'],))   # MA(26)
                
                # GP4-GP5: MACD Lines - fast/slow only (granularity handled by directory)
                unique_macd_line_params.add((macd_params['fast'], macd_params['slow']))
                
                # GP6-GP7: MACD Signal/Hist - fast/slow/signal only (granularity handled by directory)
                unique_macd_signal_params.add((macd_params['fast'], macd_params['slow'], macd_params['signal']))
                
                # GP13: SL Distances - sl_ratio + atr_period only (granularity handled by directory)
                unique_sl_distance_params.add((sl_ratio, atr_period))
                
                # GP14: TP Distances - sl_ratio + sl_tp_ratio + atr_period only (granularity handled by directory)
                unique_tp_distance_params.add((sl_ratio, sl_tp_ratio, atr_period))
            
            # Estimate cache size for each category aligned with new GP13/GP14 architecture
            estimates = {
                'candles': len(unique_granularities) * 0.1,          # ~100MB per granularity (GP1)
                'atr': len(unique_atr_params) * 0.05,                # ~50MB per ATR period (GP2)
                'ma': len(unique_ma_params) * 0.05,                  # ~50MB per MA period (GP3)
                'macd_lines': len(unique_macd_line_params) * 0.1,    # ~100MB per MACD line parameter set (GP4-GP5)
                'macd_signal': len(unique_macd_signal_params) * 0.1, # ~100MB per MACD signal parameter set (GP6-GP7)
                'swing_analysis': len(unique_granularities) * 0.05,  # ~50MB per granularity (GP8-GP9: swing + position)
                'advanced_analysis': len(combinations) * 0.01,       # ~10MB per combination (GP10-GP12: complex dependencies)
                'sl_distances': len(unique_sl_distance_params) * 0.05,  # ~50MB per SL parameter set (GP13)
                'tp_distances': len(unique_tp_distance_params) * 0.05   # ~50MB per TP parameter set (GP14)
            }
            
            total_estimated = sum(estimates.values())
            current_usage = self.disk_cache_manager.get_current_memory_usage()
            available_space = self.max_cache_gb - current_usage
            
            # Generate recommendations
            recommendations = self._generate_cache_recommendations(total_estimated, current_usage, available_space)
            
            return {
                'detailed_estimates': estimates,
                'total_estimated_gb': total_estimated,
                'current_usage_gb': current_usage,
                'available_space_gb': available_space,
                'clearing_likely': total_estimated > available_space,
                'recommendations': recommendations,
                'unique_parameters': {
                    'granularities': len(unique_granularities),
                    'atr_params': len(unique_atr_params),
                    'ma_params': len(unique_ma_params),
                    'macd_line_params': len(unique_macd_line_params),
                    'macd_signal_params': len(unique_macd_signal_params),
                    'sl_distance_params': len(unique_sl_distance_params),
                    'tp_distance_params': len(unique_tp_distance_params)
                }
            }
            
        except Exception as e:
            return {
                'error': f"Failed to estimate cache requirements: {e}",
                'total_estimated_gb': 0.0,
                'recommendations': ['Error in estimation - proceed with caution']
            }
    
    def _generate_cache_recommendations(self, estimated_usage: float, current_usage: float, available_space: float) -> List[str]:
        """Generate cache management recommendations based on estimates"""
        recommendations = []
        
        # Check if pre-clearing recommended
        if estimated_usage > available_space:
            recommendations.append("🚨 Pre-clear cache before processing - estimated usage exceeds available space")
        
        # Check if large processing job
        if estimated_usage > self.max_cache_gb * 0.8:
            recommendations.append("⚠️  Large processing job - expect cache clearing during processing")
        
        # Check if moderate size job
        elif estimated_usage > self.max_cache_gb * 0.5:
            recommendations.append("💡 Moderate processing job - consider monitoring cache usage")
        
        # Check current usage level
        usage_percentage = (current_usage / self.max_cache_gb) * 100
        if usage_percentage > 60:
            recommendations.append(f"📊 Current cache usage high ({usage_percentage:.1f}%) - clearing may occur soon")
        
        # Add positive recommendation if no issues
        if not recommendations:
            recommendations.append("✅ Processing should complete without cache clearing")
        
        return recommendations