"""
Test cache file structure creation to show actual directory layout
"""

import sys
import os
sys.path.append('/mnt/c/Users/krajcovic/Documents/GitHub/ATS_4/src')

from optimization.core_data_structures import DiskCacheManager
import numpy as np
from pathlib import Path

def test_cache_file_structure():
    """Create comprehensive cache structure to show real directory layout"""
    
    print("=== Cache File Structure Test ===")
    print(f"Current OS: {os.name}")
    print(f"WSL Environment: {os.environ.get('WSL_DISTRO_NAME', 'Not WSL')}")
    
    # Create cache manager
    cache_manager = DiskCacheManager("STRUCTURE_TEST", max_cache_gb=1.0)
    
    print(f"\n=== Selected Paths ===")
    print(f"Base path: {cache_manager.base_path}")
    print(f"Contract path: {cache_manager.contract_path}")
    print(f"Cache path: {cache_manager.cache_path}")
    print(f"Cache path exists: {cache_manager.cache_path.exists()}")
    
    # Test data for different scenarios
    test_scenarios = [
        # Different granularities
        ("5min", "candles", "candles_5min", np.random.rand(100, 5).astype(np.float32)),
        ("15min", "candles", "candles_15min", np.random.rand(200, 5).astype(np.float32)),
        ("1h", "candles", "candles_1h", np.random.rand(50, 5).astype(np.float32)),
        ("4h", "candles", "candles_4h", np.random.rand(25, 5).astype(np.float32)),
        
        # Different GP types
        ("15min", "atr", "atr_14", np.random.rand(200).astype(np.float32)),
        ("15min", "atr", "atr_21", np.random.rand(200).astype(np.float32)),
        ("15min", "ma", "ma_12", np.random.rand(200).astype(np.float32)),
        ("15min", "ma", "ma_26", np.random.rand(200).astype(np.float32)),
        ("15min", "macd_lines", "macd_12_26", np.random.rand(200, 2).astype(np.float32)),
        ("15min", "macd_signal", "macd_signal_12_26_9", np.random.rand(200).astype(np.float32)),
        ("15min", "swing_points", "swing", np.random.rand(50, 3).astype(np.float32)),
        ("15min", "trading_signal", "signal_abc123def456", np.random.rand(200).astype(np.float32)),
        
        # Multiple granularities for same GP type
        ("30min", "atr", "atr_14", np.random.rand(150).astype(np.float32)),
        ("1h", "atr", "atr_14", np.random.rand(75).astype(np.float32)),
        ("4h", "macd_lines", "macd_12_26", np.random.rand(50, 2).astype(np.float32)),
    ]
    
    print(f"\n=== Creating Cache Entries ===")
    
    created_files = []
    total_size = 0
    
    for granularity, gp_type, signature, test_data in test_scenarios:
        try:
            cache_manager.save_array(granularity, gp_type, signature, test_data)
            
            # Get file path and size
            file_path = cache_manager.cache_path / granularity / gp_type / f"{signature}.pkl"
            if file_path.exists():
                file_size = file_path.stat().st_size
                created_files.append((file_path, file_size))
                total_size += file_size
                print(f"✓ Created: {granularity}/{gp_type}/{signature}.pkl ({file_size} bytes)")
            else:
                print(f"✗ Failed to create: {granularity}/{gp_type}/{signature}.pkl")
                
        except Exception as e:
            print(f"✗ Error creating {granularity}/{gp_type}/{signature}: {e}")
    
    print(f"\n=== Directory Structure ===")
    print(f"Total files created: {len(created_files)}")
    print(f"Total size: {total_size:,} bytes ({total_size/1024:.1f} KB)")
    
    # Show full directory tree
    cache_root = cache_manager.cache_path
    print(f"\nCache root: {cache_root}")
    print(f"Absolute path: {cache_root.absolute()}")
    
    def show_directory_tree(path, indent=""):
        """Recursively show directory structure"""
        if not path.exists():
            print(f"{indent}[PATH DOES NOT EXIST]")
            return
            
        try:
            items = sorted(path.iterdir())
            for i, item in enumerate(items):
                is_last = (i == len(items) - 1)
                prefix = "└── " if is_last else "├── "
                
                if item.is_file():
                    size = item.stat().st_size
                    print(f"{indent}{prefix}{item.name} ({size:,} bytes)")
                else:
                    print(f"{indent}{prefix}{item.name}/")
                    # Recursively show subdirectories
                    next_indent = indent + ("    " if is_last else "│   ")
                    show_directory_tree(item, next_indent)
                    
        except Exception as e:
            print(f"{indent}[ERROR: {e}]")
    
    print(f"\n=== Complete Directory Tree ===")
    show_directory_tree(cache_root)
    
    # Show summary by granularity and GP type
    print(f"\n=== Summary by Granularity ===")
    granularity_counts = {}
    for file_path, file_size in created_files:
        granularity = file_path.parent.parent.name
        granularity_counts[granularity] = granularity_counts.get(granularity, 0) + 1
    
    for granularity, count in sorted(granularity_counts.items()):
        print(f"  {granularity}: {count} files")
    
    print(f"\n=== Summary by GP Type ===")
    gp_type_counts = {}
    for file_path, file_size in created_files:
        gp_type = file_path.parent.name
        gp_type_counts[gp_type] = gp_type_counts.get(gp_type, 0) + 1
    
    for gp_type, count in sorted(gp_type_counts.items()):
        print(f"  {gp_type}: {count} files")
    
    print(f"\n✅ Cache file structure test completed!")
    print(f"Cache location: {cache_root.absolute()}")

if __name__ == "__main__":
    test_cache_file_structure()