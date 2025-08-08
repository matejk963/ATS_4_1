"""
Comprehensive tests for DiskCacheManager array operations

Tests cover all core functionality including:
- Directory creation and structure
- Single array save/load cycles (GP2-GP14)
- Dict array save/load cycles (GP1)
- Error handling and validation
- Cache size management
- Atomic operations
"""

import pytest
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch

from src.optimization.core_data_structures import DiskCacheManager, CacheMissError


class TestDiskCacheManager:
    """Comprehensive testing for DiskCacheManager array operations"""
    
    @pytest.fixture
    def temp_cache_manager(self):
        """Create temporary cache manager for testing"""
        with tempfile.TemporaryDirectory() as temp_dir:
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
        assert (manager.cache_path / "1h").exists()
        assert (manager.cache_path / "4h").exists()
    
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
        manager.save_array("15min", "candles", "candles_15min", ohlc_arrays)
        
        # Verify exists
        assert manager.array_exists("15min", "candles", "candles_15min")
        
        # Load and verify
        loaded_arrays = manager.load_array("15min", "candles", "candles_15min")
        assert isinstance(loaded_arrays, dict)
        assert "hist_candles" in loaded_arrays
        assert "rt_candles" in loaded_arrays
        assert np.array_equal(loaded_arrays["hist_candles"], ohlc_arrays["hist_candles"])
        assert np.array_equal(loaded_arrays["rt_candles"], ohlc_arrays["rt_candles"])
    
    def test_cache_miss_error(self, temp_cache_manager):
        """Test that CacheMissError is raised for missing files"""
        manager = temp_cache_manager
        
        # Try to load non-existent array
        with pytest.raises(CacheMissError, match="Array cache miss: 15min/atr/nonexistent"):
            manager.load_array("15min", "atr", "nonexistent")
    
    def test_save_array_validation(self, temp_cache_manager):
        """Test input validation for save_array method"""
        manager = temp_cache_manager
        
        # Test empty parameters
        with pytest.raises(ValueError, match="granularity, gp_type, and signature cannot be empty"):
            manager.save_array("", "atr", "test", np.array([1, 2, 3]))
        
        with pytest.raises(ValueError, match="granularity, gp_type, and signature cannot be empty"):
            manager.save_array("15min", "", "test", np.array([1, 2, 3]))
        
        with pytest.raises(ValueError, match="granularity, gp_type, and signature cannot be empty"):
            manager.save_array("15min", "atr", "", np.array([1, 2, 3]))
        
        # Test invalid array data types
        with pytest.raises(TypeError, match="array_data must be np.ndarray or dict of arrays"):
            manager.save_array("15min", "atr", "test", "invalid_data")
        
        # Test invalid dict values (GP1 case)
        invalid_dict = {"hist_candles": "not_an_array", "rt_candles": np.array([1, 2, 3])}
        with pytest.raises(TypeError, match="GP1 dict value 'hist_candles' must be numpy array"):
            manager.save_array("15min", "candles", "test", invalid_dict)
    
    def test_directory_creation_on_demand(self, temp_cache_manager):
        """Test that directories are created on demand during save operations"""
        manager = temp_cache_manager
        
        # Save to non-existent granularity/gp_type
        test_array = np.array([1, 2, 3, 4, 5])
        manager.save_array("5min", "custom_indicator", "test_sig", test_array)
        
        # Verify directory was created
        assert (manager.cache_path / "5min" / "custom_indicator").exists()
        
        # Verify file was saved
        assert manager.array_exists("5min", "custom_indicator", "test_sig")
    
    def test_atomic_write_operations(self, temp_cache_manager):
        """Test that atomic write operations work correctly"""
        manager = temp_cache_manager
        test_array = np.array([1, 2, 3, 4, 5])
        
        # Save array
        manager.save_array("15min", "atr", "atomic_test", test_array)
        
        # Verify no temp files left behind
        cache_dir = manager.cache_path / "15min" / "atr"
        temp_files = list(cache_dir.glob("*.tmp"))
        assert len(temp_files) == 0
        
        # Verify actual file exists
        assert (cache_dir / "atomic_test.pkl").exists()
    
    def test_save_assembled_arrays(self, temp_cache_manager):
        """Test saving final assembled arrays to data directory"""
        manager = temp_cache_manager
        
        # Create test assembled results
        assembled_results = {
            "atr": np.random.random(1000),
            "rsi": np.random.random(1000),
            "candles": {
                "hist_candles": np.random.random((1000, 4)),
                "rt_candles": np.random.random((500, 4))
            }
        }
        
        # Save assembled arrays
        manager.save_assembled_arrays(assembled_results, "test_combination")
        
        # Verify file was created in data directory
        assert (manager.data_path / "test_combination.pkl").exists()
        
        # Load and verify content
        import pickle
        with open(manager.data_path / "test_combination.pkl", 'rb') as f:
            loaded_results = pickle.load(f)
        
        assert "atr" in loaded_results
        assert "rsi" in loaded_results
        assert "candles" in loaded_results
        assert np.array_equal(loaded_results["atr"], assembled_results["atr"])
    
    def test_save_assembled_arrays_validation(self, temp_cache_manager):
        """Test validation for save_assembled_arrays method"""
        manager = temp_cache_manager
        
        # Test empty filename
        with pytest.raises(ValueError, match="filename cannot be empty"):
            manager.save_assembled_arrays({"test": np.array([1, 2, 3])}, "")
        
        # Test invalid array data
        invalid_results = {"test": "not_an_array_or_dict"}
        with pytest.raises(TypeError, match="Invalid array data for test"):
            manager.save_assembled_arrays(invalid_results, "test_file")
    
    def test_clear_array_cache(self, temp_cache_manager):
        """Test clearing entire array cache"""
        manager = temp_cache_manager
        
        # Save some test arrays
        test_array = np.array([1, 2, 3, 4, 5])
        manager.save_array("15min", "atr", "test1", test_array)
        manager.save_array("30min", "rsi", "test2", test_array)
        
        # Verify arrays exist
        assert manager.array_exists("15min", "atr", "test1")
        assert manager.array_exists("30min", "rsi", "test2")
        
        # Clear cache
        manager.clear_array_cache()
        
        # Verify arrays are gone
        assert not manager.array_exists("15min", "atr", "test1")
        assert not manager.array_exists("30min", "rsi", "test2")
        
        # Verify cache directory still exists but is empty
        assert manager.cache_path.exists()
        pkl_files = list(manager.cache_path.rglob("*.pkl"))
        assert len(pkl_files) == 0
    
    def test_cache_size_estimation(self, temp_cache_manager):
        """Test cache size estimation functionality"""
        manager = temp_cache_manager
        
        # Initially should be 0
        initial_size = manager.estimate_array_cache_size_gb()
        assert initial_size == 0.0
        
        # Save some arrays
        large_array = np.random.random(10000)  # ~80KB array
        manager.save_array("15min", "atr", "large_test", large_array)
        
        # Size should increase
        new_size = manager.estimate_array_cache_size_gb()
        assert new_size > initial_size
        
        # Test cache usage aliases
        assert manager.get_array_cache_usage() == new_size
        assert manager.get_current_memory_usage() == new_size
    
    def test_save_metadata(self, temp_cache_manager):
        """Test metadata saving functionality"""
        manager = temp_cache_manager
        
        # Create test metadata
        test_combinations = [
            {"atr_period": 14, "rsi_period": 14, "granularity": "15min"},
            {"atr_period": 21, "rsi_period": 21, "granularity": "30min"}
        ]
        
        # Save metadata
        manager.save_metadata(test_combinations)
        
        # Verify metadata file was created
        metadata_path = manager.contract_path / f"{manager.contract_name}_metadata.parquet"
        assert metadata_path.exists()
        
        # Load and verify content
        import pandas as pd
        loaded_df = pd.read_parquet(metadata_path)
        assert len(loaded_df) == 2
        assert "atr_period" in loaded_df.columns
        assert "rsi_period" in loaded_df.columns
    
    def test_contract_isolation(self):
        """Test that different contracts have isolated cache directories"""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create two managers for different contracts
            manager1 = DiskCacheManager("EURUSD", max_cache_gb=1.0)
            manager2 = DiskCacheManager("GBPUSD", max_cache_gb=1.0)
            
            # Override paths to use temp directory
            for manager in [manager1, manager2]:
                manager.base_path = Path(temp_dir)
                manager.contract_path = manager.base_path / manager.contract_name
                manager.cache_path = manager.contract_path / "cache"
                manager.data_path = manager.contract_path / "data"
                manager._ensure_directory_structure()
            
            # Save arrays with same signature to both managers
            test_array = np.array([1, 2, 3, 4, 5])
            manager1.save_array("15min", "atr", "test_isolation", test_array)
            manager2.save_array("15min", "atr", "test_isolation", test_array * 2)
            
            # Verify both exist and have different values
            array1 = manager1.load_array("15min", "atr", "test_isolation")
            array2 = manager2.load_array("15min", "atr", "test_isolation")
            
            assert np.array_equal(array1, test_array)
            assert np.array_equal(array2, test_array * 2)
            assert not np.array_equal(array1, array2)
    
    def test_operation_count_tracking(self, temp_cache_manager):
        """Test that operation counts are tracked correctly"""
        manager = temp_cache_manager
        
        initial_count = manager._operation_count
        
        # Perform some operations
        test_array = np.array([1, 2, 3, 4, 5])
        manager.save_array("15min", "atr", "op_test", test_array)  # Should increment
        loaded_array = manager.load_array("15min", "atr", "op_test")  # Should increment
        
        # Verify count increased
        assert manager._operation_count == initial_count + 2
    
    def test_filename_extension_handling(self, temp_cache_manager):
        """Test that .pkl extension is added automatically to assembled arrays"""
        manager = temp_cache_manager
        
        # Save without .pkl extension
        test_results = {"atr": np.array([1, 2, 3])}
        manager.save_assembled_arrays(test_results, "test_file")
        
        # Verify .pkl extension was added
        assert (manager.data_path / "test_file.pkl").exists()
        
        # Save with .pkl extension already present
        manager.save_assembled_arrays(test_results, "test_file2.pkl")
        assert (manager.data_path / "test_file2.pkl").exists()
        # Verify no double extension
        assert not (manager.data_path / "test_file2.pkl.pkl").exists()