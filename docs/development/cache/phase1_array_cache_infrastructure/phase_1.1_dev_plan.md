# Phase 1.1: DiskCacheManager Array Implementation

## 🎯 Sub-Phase Objective

Implement the core DiskCacheManager class with numpy array serialization capabilities, directory structure management, and atomic file operations. This forms the foundation for all array caching operations.

## 📋 Development Context

### **Architecture Context**
- **Position in System**: Core storage layer for numpy array batch processing
- **Data Flow**: Receives numpy arrays from GP computations → Stores to disk → Retrieves for assembly
- **Array Types**: Must handle both single arrays (GP2-GP14) and dict of arrays (GP1)
- **Storage Pattern**: `cache/{granularity}/{gp_type}/{signature}.pkl`

### **Critical Requirements from Main Architecture**
- **1TB Cache Limit**: Must support cache size monitoring for memory management
- **Contract Isolation**: Each contract gets separate directory structure
- **Array Types**: GP1 returns `{"hist_candles": array(n,4), "rt_candles": array(n,4)}`, GP2-GP14 return single arrays
- **Atomic Operations**: Prevent corruption during concurrent access
- **Error Recovery**: Handle corrupted files gracefully

## 🔧 Implementation Requirements

### **Core Class Structure**
```python
# File: src/optimization/core_data_structures.py

import pickle
import shutil
from pathlib import Path
from typing import Dict, List, Any, Union
import numpy as np
import pandas as pd
import time

# Array type definitions (needed for type hints)
ArrayResult = Union[np.ndarray, Dict[str, np.ndarray]]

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
        
        # CRITICAL: Path structure must match architecture specification
        self.base_path = Path(r"C:\Users\krajcovic\Documents\Testing Data\ATS_data\fetures")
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
```

### **Core Array Storage Methods**
```python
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
```

### **Final Results and Metadata Storage**
```python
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
```

### **Cache Management Operations**
```python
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
        if current_time - self._last_size_check < 60:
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
```

## 🧪 Testing Requirements

### **Unit Tests Structure**
```python
# File: tests/test_disk_cache_manager.py

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path
from src.optimization.core_data_structures import DiskCacheManager, CacheMissError

class TestDiskCacheManager:
    """Comprehensive testing for DiskCacheManager array operations"""
    
    @pytest.fixture
    def temp_cache_manager(self):
        """Create temporary cache manager for testing"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Override base path for testing
            original_base_path = DiskCacheManager.__init__.__defaults__
            
            # Create test manager
            manager = DiskCacheManager("TEST_CONTRACT", max_cache_gb=1.0)
            # Override paths to use temp directory
            manager.base_path = Path(temp_dir)
            manager.contract_path = manager.base_path / "TEST_CONTRACT"
            manager.cache_path = manager.contract_path / "cache"
            manager.data_path = manager.contract_path / "data"
            manager._ensure_directory_structure()
            
            yield manager
    
    def test_directory_creation(self, temp_cache_manager):
        """Test automatic directory creation"""
        manager = temp_cache_manager
        
        # Check required directories exist
        assert manager.cache_path.exists()
        assert manager.data_path.exists()
        
        # Check common granularity directories created
        assert (manager.cache_path / "15min").exists()
        assert (manager.cache_path / "30min").exists()
        
    def test_single_array_save_load_cycle(self, temp_cache_manager):
        """Test save/load cycle for single numpy arrays (GP2-GP14)"""
        manager = temp_cache_manager
        
        # Create test array
        test_array = np.random.random(1000)
        
        # Save array
        manager.save_array("15min", "atr", "atr_14", test_array)
        
        # Verify exists
        assert manager.array_exists("15min", "atr", "atr_14")
        
        # Load and verify
        loaded_array = manager.load_array("15min", "atr", "atr_14")
        assert isinstance(loaded_array, np.ndarray)
        assert np.array_equal(loaded_array, test_array)
    
    def test_dict_array_save_load_cycle(self, temp_cache_manager):
        """Test save/load cycle for dict of arrays (GP1)"""
        manager = temp_cache_manager
        
        # Create test OHLC arrays (GP1 case)
        ohlc_arrays = {
            "hist_candles": np.random.random((1000, 4)),
            "rt_candles": np.random.random((500, 4))
        }
        
        # Save dict of arrays
        manager.save_array("15min", "candles", "candles", ohlc_arrays)
        
        # Verify exists
        assert manager.array_exists("15min", "candles", "candles")
        
        # Load and verify
        loaded_arrays = manager.load_array("15min", "candles", "candles")
        assert isinstance(loaded_arrays, dict)
        assert "hist_candles" in loaded_arrays
        assert "rt_candles" in loaded_arrays
        assert np.array_equal(loaded_arrays["hist_candles"], ohlc_arrays["hist_candles"])
        assert np.array_equal(loaded_arrays["rt_candles"], ohlc_arrays["rt_candles"])
```

## 🚨 Risk Mitigation

### **Critical Risks and Solutions**
1. **Windows Path Issues**: Test with actual Windows paths, use pathlib.Path consistently
2. **File Corruption**: Implement atomic writes with temp files and rename
3. **Permission Errors**: Comprehensive error handling with clear messages
4. **Large Array Performance**: Profile pickle operations with realistic array sizes
5. **Concurrent Access**: Atomic operations prevent corruption during simultaneous access

## ✅ Success Criteria

### **Functional Requirements**
- [ ] Directory structure created correctly for different contracts
- [ ] Single arrays (GP2-GP14) save/load correctly
- [ ] Dict of arrays (GP1) save/load correctly
- [ ] Cache existence checks are accurate
- [ ] Atomic operations prevent corruption
- [ ] Error handling provides clear messages

### **Performance Requirements**
- [ ] Array save operations complete within 100ms for typical arrays
- [ ] Array load operations complete within 50ms for typical arrays
- [ ] Cache size estimation completes within 1 second
- [ ] Directory operations handle 1000+ files efficiently

### **Integration Requirements**
- [ ] Multiple contracts can operate simultaneously without interference
- [ ] Error recovery works for various corruption scenarios
- [ ] Memory usage remains predictable during operations

## 📊 Dependencies

### **Prerequisites**
- Python packages: numpy, pandas, pickle (built-in), pathlib (built-in)
- Directory permissions: Write access to base cache path
- Error classes: CacheMissError must be defined first

### **Provides for Next Sub-Phases**
- Core array storage and retrieval functionality
- Directory structure management
- Atomic file operations foundation
- Cache size monitoring capabilities

---

**Next Sub-Phase**: Phase 1.2 - Array-Focused Data Classes