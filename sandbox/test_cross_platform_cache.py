"""
Test cross-platform cache path handling
"""

import sys
import os
sys.path.append('/mnt/c/Users/krajcovic/Documents/GitHub/ATS_4/src')

from optimization.core_data_structures import DiskCacheManager
import numpy as np

def test_cross_platform_paths():
    """Test that cache paths work correctly in both WSL and PowerShell environments"""
    
    print("=== Cross-Platform Cache Path Test ===")
    print(f"Current OS: {os.name}")
    print(f"WSL Environment: {os.environ.get('WSL_DISTRO_NAME', 'Not WSL')}")
    print(f"Current working directory: {os.getcwd()}")
    
    # Create cache manager
    cache_manager = DiskCacheManager("CROSSPLATFORM_TEST", max_cache_gb=1.0)
    
    print(f"Selected base path: {cache_manager.base_path}")
    print(f"Contract path: {cache_manager.contract_path}")
    print(f"Cache path: {cache_manager.cache_path}")
    print(f"Base path exists: {cache_manager.base_path.exists()}")
    print(f"Cache path exists: {cache_manager.cache_path.exists()}")
    
    # Test cache operations
    signature = "crossplatform_test_12345"
    granularity = "15min"
    gp_type = "candles"
    
    # Create test data
    test_data = np.random.rand(50, 5).astype(np.float32)  # 50 OHLCV candles
    
    print(f"\n=== Testing Cache Operations ===")
    
    # Save data
    try:
        cache_manager.save_array(granularity, gp_type, signature, test_data)
        print(f"✓ Successfully saved test data")
        
        # Verify file exists
        file_path = cache_manager.cache_path / granularity / gp_type / f"{signature}.pkl"
        print(f"Cache file path: {file_path}")
        print(f"Cache file exists: {file_path.exists()}")
        print(f"Cache file size: {file_path.stat().st_size if file_path.exists() else 0} bytes")
        
    except Exception as e:
        print(f"✗ Failed to save: {e}")
        return
    
    # Load data
    try:
        loaded_data = cache_manager.load_array(granularity, gp_type, signature)
        print(f"✓ Successfully loaded test data")
        print(f"Data shape: {loaded_data.shape}")
        print(f"Data matches: {np.array_equal(test_data, loaded_data)}")
        
    except Exception as e:
        print(f"✗ Failed to load: {e}")
        return
    
    # Test cache existence check
    exists = cache_manager.array_exists(granularity, gp_type, signature)
    print(f"Cache exists check: {exists}")
    
    print(f"\n=== Final Directory Structure ===")
    print(f"Full cache directory: {cache_manager.cache_path.absolute()}")
    
    # List all created files
    try:
        for pkl_file in cache_manager.cache_path.rglob("*.pkl"):
            rel_path = pkl_file.relative_to(cache_manager.cache_path)
            print(f"  {rel_path} ({pkl_file.stat().st_size} bytes)")
    except Exception as e:
        print(f"Could not list files: {e}")
    
    print(f"\n✓ Cross-platform cache test completed successfully!")

if __name__ == "__main__":
    test_cross_platform_paths()