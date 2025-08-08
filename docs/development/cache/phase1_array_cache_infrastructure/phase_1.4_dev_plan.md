# Phase 1.4: UltraSimpleDiskCacheManager

## 🎯 Sub-Phase Objective

Implement the UltraSimpleDiskCacheManager that monitors disk cache usage, manages the 1TB cache limit, and provides intelligent cache clearing when storage gets full. This component ensures the system can run continuously without manual intervention.

## 📋 Development Context

### **Architecture Context**
- **Position in System**: Memory management layer above DiskCacheManager
- **Data Flow**: Monitors cache size → Triggers clearing at 80% threshold → Enables continued processing
- **Integration Point**: Used by GPOrganizer during batch processing
- **Philosophy**: Simple binary approach - clear entire cache when full, let batch processing regenerate

### **Critical Requirements from Main Architecture**
- **1TB Limit**: Monitor and enforce 1000GB cache size limit
- **Automatic Management**: No manual intervention required during processing
- **Batch Processing Compatibility**: Cache clearing doesn't break ongoing operations
- **Performance Monitoring**: Track cache statistics and clearing effectiveness
- **Simple Strategy**: Clear entire cache directory when threshold exceeded

### **Design Philosophy**
Ultra-simple approach chosen over complex LRU/LFU algorithms:
- **Why Simple**: Batch processing can regenerate any cache entry from parameters
- **Performance**: Clearing entire cache is faster than selective eviction
- **Predictability**: No partial state corruption or complex algorithms
- **Maintenance**: Minimal code, minimal bugs, easy to understand

## 🔧 Implementation Requirements

### **Core Memory Management Class**
```python
# File: src/optimization/core_data_structures.py (continued from Phase 1.3)

import time
import gc
import psutil
from pathlib import Path
from typing import Dict, Any, Optional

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
            from src.optimization.core_data_structures import DiskCacheManager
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
```

### **Integration Helper Methods**
```python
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
            from src.optimization.core_data_structures import StandardParameterExtractor
            
            # FIXED: Remove granularity from parameter tuples - handled by directory structure
            unique_granularities = set()
            unique_atr_params = set()
            unique_ma_params = set()
            unique_macd_line_params = set()
            unique_macd_signal_params = set()
            unique_sl_distance_params = set()
            unique_tp_distance_params = set()
            
            for combination in combinations:
                granularity = StandardParameterExtractor.get_granularity(combination)
                macd_params = StandardParameterExtractor.get_macd_params(combination)
                atr_period = StandardParameterExtractor.get_atr_period(combination)
                sl_ratio = StandardParameterExtractor.get_sl_ratio(combination)
                sl_tp_ratio = StandardParameterExtractor.get_sl_tp_ratio(combination)
                
                # GP1: Candles - granularity only (handled by directory structure)
                unique_granularities.add(granularity)
                
                # FIXED: GP2: ATR - atr_period only (granularity handled by directory)
                unique_atr_params.add((atr_period,))
                
                # FIXED: GP3: MA - individual lookback periods only (prevent "fast always wins" bug)
                unique_ma_params.add((macd_params['fast'],))   # MA(12) 
                unique_ma_params.add((macd_params['slow'],))   # MA(26)
                
                # FIXED: GP4-GP5: MACD Lines - fast/slow only (granularity handled by directory)
                unique_macd_line_params.add((macd_params['fast'], macd_params['slow']))
                
                # FIXED: GP6-GP7: MACD Signal/Hist - fast/slow/signal only (granularity handled by directory)
                unique_macd_signal_params.add((macd_params['fast'], macd_params['slow'], macd_params['signal']))
                
                # FIXED: GP13: SL Distances - sl_ratio + atr_period only (granularity handled by directory)
                unique_sl_distance_params.add((sl_ratio, atr_period))
                
                # FIXED: GP14: TP Distances - sl_ratio + sl_tp_ratio + atr_period only (granularity handled by directory)
                unique_tp_distance_params.add((sl_ratio, sl_tp_ratio, atr_period))
            
            # FIXED: Estimate cache size for each category aligned with new GP13/GP14 architecture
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
```

## 🧪 Testing Requirements

### **Memory Management Testing**
```python
# File: tests/test_ultra_simple_cache_manager.py

import pytest
import tempfile
import time
from unittest.mock import Mock, patch
from pathlib import Path

from src.optimization.core_data_structures import (
    UltraSimpleDiskCacheManager, DiskCacheManager
)

class TestUltraSimpleDiskCacheManager:
    """Test memory management functionality"""
    
    @pytest.fixture
    def mock_gp_organizer(self):
        """Create mock GPOrganizer for testing"""
        organizer = Mock()
        
        # Create real DiskCacheManager for integration
        with tempfile.TemporaryDirectory() as temp_dir:
            manager = DiskCacheManager("TEST_CONTRACT", max_cache_gb=1.0)
            manager.base_path = Path(temp_dir)
            manager.contract_path = manager.base_path / "TEST_CONTRACT"
            manager.cache_path = manager.contract_path / "cache"
            manager.data_path = manager.contract_path / "data"
            manager._ensure_directory_structure()
            
            organizer.disk_cache_manager = manager
            yield organizer
    
    def test_initialization(self, mock_gp_organizer):
        """Test UltraSimpleDiskCacheManager initialization"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        assert memory_manager.contract_name == "TEST_CONTRACT"
        assert memory_manager.max_cache_gb == 10.0
        assert memory_manager.warning_threshold == 0.7
        assert memory_manager.clearing_threshold == 0.8
        assert memory_manager.monitoring_enabled == True
        assert memory_manager.cache_clears_count == 0
    
    def test_threshold_monitoring(self, mock_gp_organizer):
        """Test cache threshold monitoring behavior"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer, "TEST_CONTRACT", max_cache_gb=1.0  # Small limit for testing
        )
        
        # Test normal operation (should not trigger warnings)
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.5):
            memory_manager.check_disk_cache_and_evict_if_needed()
            assert memory_manager.cache_clears_count == 0
        
        # Test warning threshold (should log warnings but not clear)
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.75):
            memory_manager.check_disk_cache_and_evict_if_needed()
            assert memory_manager.cache_clears_count == 0
        
        # Test clearing threshold (should trigger cache clear)
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.85):
            with patch.object(memory_manager, '_clear_disk_cache') as mock_clear:
                memory_manager.check_disk_cache_and_evict_if_needed()
                mock_clear.assert_called_once()
    
    def test_cache_clearing_behavior(self, mock_gp_organizer):
        """Test cache clearing functionality"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Mock cache statistics before clearing
        mock_stats = {
            'current_usage_gb': 0.9,
            'total_cache_entries': 100
        }
        
        with patch.object(memory_manager, 'get_cache_statistics', return_value=mock_stats):
            with patch.object(memory_manager.disk_cache_manager, 'clear_array_cache') as mock_clear:
                memory_manager._clear_disk_cache()
                
                # Verify clearing was called
                mock_clear.assert_called_once()
                
                # Verify statistics updated
                assert memory_manager.cache_clears_count == 1
                assert memory_manager.last_cache_clear_time is not None
                assert memory_manager.total_gb_cleared == 0.9
    
    def test_cache_statistics_collection(self, mock_gp_organizer):
        """Test comprehensive cache statistics"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Get statistics
        stats = memory_manager.get_cache_statistics()
        
        # Verify required fields present
        required_fields = [
            'current_usage_gb', 'max_cache_gb', 'usage_percentage',
            'total_cache_entries', 'session_stats', 'threshold_info'
        ]
        
        for field in required_fields:
            assert field in stats, f"Missing required field: {field}"
        
        # Verify session stats
        session_stats = stats['session_stats']
        assert 'cache_clears_count' in session_stats
        assert 'session_duration_hours' in session_stats
        assert 'monitoring_enabled' in session_stats
        
        # Verify threshold info
        threshold_info = stats['threshold_info']
        assert threshold_info['warning_threshold'] == 0.7
        assert threshold_info['clearing_threshold'] == 0.8
    
    def test_processing_requirements_estimation(self, mock_gp_organizer):
        """Test cache requirements estimation"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Create test combinations
        test_combinations = [
            {'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 14},
            {'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 21},
            {'granularity': '30min', 'macd_params': {'fast': 8, 'slow': 21, 'signal': 5}, 'atr_period': 14},
        ]
        
        # Get requirements estimation
        requirements = memory_manager.estimate_processing_cache_requirements(test_combinations)
        
        # Verify estimation structure
        assert 'total_estimated_gb' in requirements
        assert 'recommendations' in requirements
        assert 'unique_parameters' in requirements
        assert isinstance(requirements['recommendations'], list)
        assert len(requirements['recommendations']) > 0
    
    def test_monitoring_enable_disable(self, mock_gp_organizer):
        """Test monitoring control functionality"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Test initial state
        assert memory_manager.monitoring_enabled == True
        
        # Test disable
        memory_manager.disable_monitoring()
        assert memory_manager.monitoring_enabled == False
        
        # Test that monitoring is actually disabled
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.9):
            with patch.object(memory_manager, '_clear_disk_cache') as mock_clear:
                memory_manager.check_disk_cache_and_evict_if_needed()
                mock_clear.assert_not_called()  # Should not clear when disabled
        
        # Test re-enable
        memory_manager.enable_monitoring()
        assert memory_manager.monitoring_enabled == True
    
    def test_force_cache_clear(self, mock_gp_organizer):
        """Test manual cache clearing"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        with patch.object(memory_manager, '_clear_disk_cache') as mock_clear:
            memory_manager.force_cache_clear()
            mock_clear.assert_called_once()
    
    def test_error_handling(self, mock_gp_organizer):
        """Test error handling in monitoring operations"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Test error in usage calculation
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', side_effect=Exception("Disk error")):
            # Should not raise exception
            memory_manager.check_disk_cache_and_evict_if_needed()
        
        # Test error in statistics collection
        with patch.object(memory_manager.disk_cache_manager, 'cache_path', None):
            stats = memory_manager.get_cache_statistics()
            # Should return error info
            assert 'current_usage_gb' in stats
```

## 🚨 Risk Mitigation

### **Critical Risks and Solutions**
1. **Cache Clearing During Critical Processing**: Clear cache between batch phases, not during GP processing
2. **Disk I/O Performance**: Optimize directory scanning and caching of size calculations
3. **Monitoring Overhead**: Minimal checks during normal operation, detailed only at thresholds
4. **Clearing Failure**: Graceful degradation if cache clearing fails
5. **Memory Calculation Accuracy**: Regular validation of size estimation accuracy

## ✅ Success Criteria

### **Functional Requirements**
- [ ] 1TB cache limit properly monitored and enforced
- [ ] Cache clearing triggered at 80% threshold automatically
- [ ] Cache statistics provide accurate breakdowns
- [ ] Monitoring integrates seamlessly with batch processing
- [ ] Error handling allows continued operation

### **Performance Requirements**
- [ ] Cache size estimation completes within 1 second for large caches
- [ ] Cache clearing completes within 30 seconds for 1TB cache
- [ ] Monitoring adds minimal overhead (< 1% processing time)
- [ ] Statistics collection efficient for frequent calls

### **Integration Requirements**
- [ ] Integrates correctly with GPOrganizer batch processing workflow
- [ ] Cache clearing doesn't break ongoing operations
- [ ] Multiple contracts can be managed simultaneously
- [ ] Predictive analysis helps optimize processing schedules

## 📊 Dependencies

### **Prerequisites**
- Phase 1.1: DiskCacheManager (for cache operations)
- Phase 1.3: StandardParameterExtractor (for requirements estimation)
- Python packages: time, gc, psutil, pathlib

### **Provides for Next Sub-Phases**
- Complete memory management system for batch processing
- Cache clearing automation for continuous operation
- Performance monitoring and optimization insights
- Foundation for production deployment

---

**Next Sub-Phase**: Phase 1.5 - Integration Testing & Validation