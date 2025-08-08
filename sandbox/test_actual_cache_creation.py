"""
Test actual cache creation with corrected path handling
"""

import sys
import os
sys.path.append('/mnt/c/Users/krajcovic/Documents/GitHub/ATS_4/src')

from optimization.core_data_structures import DiskCacheManager
import numpy as np
from pathlib import Path

def test_actual_cache_creation():
    """Test that cache files are created in the correct location"""
    
    print("=== Actual Cache Creation Test ===")
    print(f"Current OS: {os.name}")
    print(f"WSL Environment: {os.environ.get('WSL_DISTRO_NAME', 'Not WSL')}")
    print(f"Current working directory: {Path.cwd()}")
    
    # Create cache manager with a new test contract
    contract_name = "ACTUAL_CACHE_TEST"
    cache_manager = DiskCacheManager(contract_name, max_cache_gb=1.0)
    
    print(f"\n=== Path Information ===")
    print(f"Base path: {cache_manager.base_path}")
    print(f"Base path type: {type(cache_manager.base_path)}")
    print(f"Base path exists: {cache_manager.base_path.exists()}")
    print(f"Cache path: {cache_manager.cache_path}")
    print(f"Cache path absolute: {cache_manager.cache_path.absolute()}")
    
    # Create test data
    test_data = np.random.rand(10, 5).astype(np.float32)
    signature = "actual_test_123"
    granularity = "15min"
    gp_type = "candles"
    
    print(f"\n=== Creating Test Cache Entry ===")
    try:
        cache_manager.save_array(granularity, gp_type, signature, test_data)
        print(f"✓ Successfully saved cache entry")
        
        # Check where it was actually created
        expected_file = cache_manager.cache_path / granularity / gp_type / f"{signature}.pkl"
        print(f"Expected file path: {expected_file}")
        print(f"Expected file absolute: {expected_file.absolute()}")
        print(f"File exists: {expected_file.exists()}")
        
        if expected_file.exists():
            file_size = expected_file.stat().st_size
            print(f"File size: {file_size} bytes")
            
        # Check if it's in project directory (old bug)
        project_mixed_path = Path.cwd() / cache_manager.base_path.as_posix() / contract_name / "cache" / granularity / gp_type / f"{signature}.pkl"
        print(f"\nChecking for mixed path bug:")
        print(f"Mixed path: {project_mixed_path}")
        print(f"Mixed path exists: {project_mixed_path.exists()}")
        
        # Check if it's in proper Windows path
        windows_path = Path("/mnt/c/Users/krajcovic/Documents/Testing Data/ATS_data/fetures") / contract_name / "cache" / granularity / gp_type / f"{signature}.pkl"
        print(f"\nChecking Windows path:")
        print(f"Windows path: {windows_path}")
        print(f"Windows path exists: {windows_path.exists()}")
        
        # Check project-relative path
        project_relative_path = Path.cwd() / "cache_data" / "fetures" / contract_name / "cache" / granularity / gp_type / f"{signature}.pkl"
        print(f"\nChecking project-relative path:")
        print(f"Project-relative path: {project_relative_path}")
        print(f"Project-relative exists: {project_relative_path.exists()}")
        
    except Exception as e:
        print(f"✗ Error creating cache entry: {e}")
        import traceback
        traceback.print_exc()
    
    # Test loading
    print(f"\n=== Testing Cache Load ===")
    try:
        loaded_data = cache_manager.load_array(granularity, gp_type, signature)
        print(f"✓ Successfully loaded cache entry")
        print(f"Loaded data shape: {loaded_data.shape}")
        print(f"Data matches: {np.array_equal(test_data, loaded_data)}")
    except Exception as e:
        print(f"✗ Error loading cache entry: {e}")
    
    print(f"\n=== Summary ===")
    print(f"Cache manager base path: {cache_manager.base_path}")
    print(f"Cache directory: {cache_manager.cache_path}")
    
    return cache_manager

if __name__ == "__main__":
    test_actual_cache_creation()