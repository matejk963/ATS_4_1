"""
Test suite for UltraSimpleDiskCacheManager - Phase 1.4

Tests ultra-simple disk cache management functionality including:
- Cache threshold monitoring (70% warning, 80% clearing)
- Automatic cache clearing when limits exceeded
- Cache statistics collection and breakdown analysis
- Processing requirements estimation for batch optimization
- Integration with DiskCacheManager and Phase 1.3 components
- Performance validation and error handling
"""

import pytest
import tempfile
import time
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import numpy as np

from src.optimization.core_data_structures import (
    UltraSimpleDiskCacheManager, DiskCacheManager, 
    StandardParameterExtractor, InvalidParameterError
)


class TestUltraSimpleDiskCacheManager:
    """Test ultra-simple cache management functionality"""
    
    @pytest.fixture
    def temp_cache_structure(self):
        """Create temporary cache directory structure for testing"""
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            
            # Create cache directory structure: cache/{granularity}/{gp_type}/{signature}.pkl
            cache_root = temp_path / "cache"
            
            # Create structure for 15min granularity
            gran_15min = cache_root / "15min"
            (gran_15min / "atr").mkdir(parents=True)
            (gran_15min / "ma").mkdir(parents=True)
            (gran_15min / "candles").mkdir(parents=True)
            
            # Create structure for 30min granularity
            gran_30min = cache_root / "30min"
            (gran_30min / "atr").mkdir(parents=True)
            (gran_30min / "macd_lines").mkdir(parents=True)
            
            # Create some test cache files
            test_files = [
                gran_15min / "atr" / "atr_14.pkl",
                gran_15min / "atr" / "atr_21.pkl", 
                gran_15min / "ma" / "ma_12.pkl",
                gran_15min / "ma" / "ma_26.pkl",
                gran_15min / "candles" / "candles.pkl",
                gran_30min / "atr" / "atr_14.pkl",
                gran_30min / "macd_lines" / "macd_12_26.pkl"
            ]
            
            # Write test data to files (different sizes)
            for i, file_path in enumerate(test_files):
                # Create files of varying sizes for testing
                size_mb = [0.5, 2.0, 8.0, 15.0, 0.1, 1.5, 5.0][i]  # Different sizes in MB
                test_data = b'0' * int(size_mb * 1024 * 1024)  # Convert to bytes
                file_path.write_bytes(test_data)
            
            yield temp_path, cache_root, test_files
    
    @pytest.fixture
    def mock_gp_organizer(self, temp_cache_structure):
        """Create mock GPOrganizer with real DiskCacheManager for testing"""
        temp_path, cache_root, test_files = temp_cache_structure
        
        organizer = Mock()
        
        # Create real DiskCacheManager for integration testing
        disk_manager = DiskCacheManager("TEST_CONTRACT", max_cache_gb=1.0)
        disk_manager.base_path = temp_path
        disk_manager.contract_path = temp_path / "TEST_CONTRACT"
        disk_manager.cache_path = cache_root
        disk_manager.data_path = temp_path / "TEST_CONTRACT" / "data"
        disk_manager._ensure_directory_structure()
        
        organizer.disk_cache_manager = disk_manager
        yield organizer, cache_root, test_files
    
    def test_initialization(self, mock_gp_organizer):
        """Test UltraSimpleDiskCacheManager initialization with correct defaults"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Verify basic initialization
        assert memory_manager.contract_name == "TEST_CONTRACT"
        assert memory_manager.max_cache_gb == 10.0
        assert memory_manager.warning_threshold == 0.7
        assert memory_manager.clearing_threshold == 0.8
        assert memory_manager.monitoring_enabled == True
        
        # Verify statistics initialization
        assert memory_manager.cache_clears_count == 0
        assert memory_manager.last_cache_clear_time is None
        assert memory_manager.total_gb_cleared == 0.0
        assert memory_manager.monitoring_start_time > 0
        assert memory_manager._cache_operation_count == 0
        
        # Verify integration with DiskCacheManager
        assert memory_manager.disk_cache_manager == organizer.disk_cache_manager
    
    def test_threshold_monitoring_normal_operation(self, mock_gp_organizer):
        """Test cache monitoring behavior under normal conditions (<70%)"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Mock normal usage (50% of limit)
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.5):
            with patch('builtins.print') as mock_print:
                memory_manager.check_disk_cache_and_evict_if_needed()
                
                # Should not trigger any clearing
                assert memory_manager.cache_clears_count == 0
                
                # Should increment operation count
                assert memory_manager._cache_operation_count == 1
    
    def test_threshold_monitoring_warning_level(self, mock_gp_organizer):
        """Test cache monitoring at warning threshold (70-80%)"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Mock warning level usage (75% of limit)
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.75):
            with patch.object(memory_manager, '_log_cache_breakdown') as mock_log:
                with patch('builtins.print') as mock_print:
                    memory_manager.check_disk_cache_and_evict_if_needed()
                    
                    # Should not clear cache yet
                    assert memory_manager.cache_clears_count == 0
                    
                    # Should log detailed breakdown
                    mock_log.assert_called_once()
                    
                    # Should print warning message
                    mock_print.assert_called()
                    warning_message = str(mock_print.call_args[0][0])
                    assert "⚠️  CACHE WARNING" in warning_message
                    assert "75.0%" in warning_message
    
    def test_threshold_monitoring_clearing_level(self, mock_gp_organizer):
        """Test cache clearing triggered at threshold (>=80%)"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Mock clearing level usage (85% of limit)
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.85):
            with patch.object(memory_manager, '_clear_disk_cache') as mock_clear:
                with patch('builtins.print') as mock_print:
                    memory_manager.check_disk_cache_and_evict_if_needed()
                    
                    # Should trigger cache clearing
                    mock_clear.assert_called_once()
                    
                    # Should print clearing message
                    mock_print.assert_called()
                    clearing_message = str(mock_print.call_args[0][0])
                    assert "🚨 CACHE FULL" in clearing_message
                    assert "85.0%" in clearing_message
    
    def test_cache_clearing_behavior(self, mock_gp_organizer):
        """Test complete cache clearing functionality"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Mock pre-clear statistics
        mock_stats = {
            'current_usage_gb': 0.9,
            'total_cache_entries': 150
        }
        
        with patch.object(memory_manager, 'get_cache_statistics', return_value=mock_stats):
            with patch.object(memory_manager.disk_cache_manager, 'clear_array_cache') as mock_clear:
                with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.05):
                    with patch('builtins.print') as mock_print:
                        memory_manager._clear_disk_cache()
                        
                        # Verify clearing was called
                        mock_clear.assert_called_once()
                        
                        # Verify statistics updated
                        assert memory_manager.cache_clears_count == 1
                        assert memory_manager.last_cache_clear_time is not None
                        assert memory_manager.total_gb_cleared == 0.9
                        
                        # Verify detailed logging
                        print_calls = [str(call[0][0]) for call in mock_print.call_args_list]
                        assert any("🗑️  Starting cache clear" in call for call in print_calls)
                        assert any("✅ Cache cleared successfully" in call for call in print_calls)
                        assert any("Freed: 0.9GB" in call for call in print_calls)
                        assert any("Removed: 150 cache files" in call for call in print_calls)
    
    def test_cache_statistics_collection(self, mock_gp_organizer):
        """Test comprehensive cache statistics collection"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Mock current usage
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=2.5):
            stats = memory_manager.get_cache_statistics()
            
            # Verify required top-level fields
            required_fields = [
                'current_usage_gb', 'max_cache_gb', 'usage_percentage',
                'total_cache_entries', 'session_stats', 'threshold_info',
                'granularity_breakdown', 'gp_breakdown', 'file_size_breakdown'
            ]
            
            for field in required_fields:
                assert field in stats, f"Missing required field: {field}"
            
            # Verify basic calculations
            assert stats['current_usage_gb'] == 2.5
            assert stats['max_cache_gb'] == 10.0
            assert stats['usage_percentage'] == 25.0
            
            # Verify session statistics structure
            session_stats = stats['session_stats']
            assert 'cache_clears_count' in session_stats
            assert 'session_duration_hours' in session_stats
            assert 'monitoring_enabled' in session_stats
            assert 'operation_count' in session_stats
            assert session_stats['cache_clears_count'] == 0
            assert session_stats['monitoring_enabled'] == True
            
            # Verify threshold information
            threshold_info = stats['threshold_info']
            assert threshold_info['warning_threshold'] == 0.7
            assert threshold_info['clearing_threshold'] == 0.8
            assert threshold_info['warning_gb'] == 7.0  # 70% of 10GB
            assert threshold_info['clearing_gb'] == 8.0  # 80% of 10GB
            assert threshold_info['remaining_gb'] == 7.5  # 10GB - 2.5GB
    
    def test_cache_breakdown_analysis(self, mock_gp_organizer):
        """Test detailed cache breakdown analysis from real file structure"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Get statistics with real file analysis
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.032):
            stats = memory_manager.get_cache_statistics()
            
            # Verify file counting
            assert stats['total_cache_entries'] == 7  # Number of test files created
            
            # Verify granularity breakdown
            granularity_breakdown = stats['granularity_breakdown']
            assert '15min' in granularity_breakdown
            assert '30min' in granularity_breakdown
            assert granularity_breakdown['15min'] == 5  # 5 files in 15min
            assert granularity_breakdown['30min'] == 2  # 2 files in 30min
            
            # Verify GP type breakdown
            gp_breakdown = stats['gp_breakdown']
            assert 'atr' in gp_breakdown
            assert 'ma' in gp_breakdown
            assert 'candles' in gp_breakdown
            assert 'macd_lines' in gp_breakdown
            assert gp_breakdown['atr'] == 3  # ATR files in both granularities
            assert gp_breakdown['ma'] == 2   # MA files in 15min only
            
            # Verify file size breakdown
            size_breakdown = stats['file_size_breakdown']
            assert 'small' in size_breakdown
            assert 'medium' in size_breakdown  
            assert 'large' in size_breakdown
            # Files: 0.5MB, 2MB, 8MB, 15MB, 0.1MB, 1.5MB, 5MB
            # Small (<1MB): 0.5MB, 0.1MB = 2 files
            # Medium (1-10MB): 2MB, 8MB, 1.5MB, 5MB = 4 files  
            # Large (>10MB): 15MB = 1 file
            assert size_breakdown['small'] == 2
            assert size_breakdown['medium'] == 4
            assert size_breakdown['large'] == 1
    
    def test_processing_requirements_estimation(self, mock_gp_organizer):
        """Test cache requirements estimation for batch processing"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Create test combinations with different parameter variations
        test_combinations = [
            {
                'granularity': '15min', 
                'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 
                'atr_period': 14,
                'sl_ratio': 0.02,
                'sl_tp_ratio': 2.0
            },
            {
                'granularity': '15min', 
                'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 
                'atr_period': 21,
                'sl_ratio': 0.02,
                'sl_tp_ratio': 2.0
            },
            {
                'granularity': '30min', 
                'macd_params': {'fast': 8, 'slow': 21, 'signal': 5}, 
                'atr_period': 14,
                'sl_ratio': 0.03,
                'sl_tp_ratio': 2.5
            },
        ]
        
        # Mock current usage
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=2.0):
            requirements = memory_manager.estimate_processing_cache_requirements(test_combinations)
            
            # Verify estimation structure
            required_fields = [
                'detailed_estimates', 'total_estimated_gb', 'current_usage_gb',
                'available_space_gb', 'clearing_likely', 'recommendations', 'unique_parameters'
            ]
            
            for field in required_fields:
                assert field in requirements, f"Missing required field: {field}"
            
            # Verify detailed estimates structure
            detailed_estimates = requirements['detailed_estimates']
            expected_categories = [
                'candles', 'atr', 'ma', 'macd_lines', 'macd_signal', 
                'swing_analysis', 'advanced_analysis', 'sl_distances', 'tp_distances'
            ]
            
            for category in expected_categories:
                assert category in detailed_estimates, f"Missing category: {category}"
                assert isinstance(detailed_estimates[category], (int, float))
                assert detailed_estimates[category] >= 0
            
            # Verify unique parameter counting
            unique_params = requirements['unique_parameters']
            assert unique_params['granularities'] == 2  # '15min', '30min'
            assert unique_params['atr_params'] == 2     # (14,), (21,)
            assert unique_params['ma_params'] == 4      # (12,), (26,), (8,), (21,)
            assert unique_params['macd_line_params'] == 2  # (12,26), (8,21)
            assert unique_params['macd_signal_params'] == 2  # (12,26,9), (8,21,5)
            assert unique_params['sl_distance_params'] == 3  # (0.02,14), (0.02,21), (0.03,14)
            assert unique_params['tp_distance_params'] == 3  # (0.02,2.0,14), (0.02,2.0,21), (0.03,2.5,14)
            
            # Verify calculations
            assert requirements['total_estimated_gb'] > 0
            assert requirements['current_usage_gb'] == 2.0
            assert requirements['available_space_gb'] == 8.0  # 10.0 - 2.0
            assert isinstance(requirements['clearing_likely'], bool)
            assert isinstance(requirements['recommendations'], list)
            assert len(requirements['recommendations']) > 0
    
    def test_processing_requirements_recommendations(self, mock_gp_organizer):
        """Test cache recommendations generation for different scenarios"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0  # Small cache for testing
        )
        
        # Test scenario 1: Large processing job requiring clearing
        large_combinations = [{'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 14}] * 100
        
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.1):
            requirements = memory_manager.estimate_processing_cache_requirements(large_combinations)
            
            # Should recommend pre-clearing for large job
            recommendations = requirements['recommendations']
            assert any("Large processing job" in rec for rec in recommendations)
            assert requirements['clearing_likely'] == True
        
        # Test scenario 2: Small processing job  
        small_combinations = [{'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 14}]
        
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.1):
            requirements = memory_manager.estimate_processing_cache_requirements(small_combinations)
            
            recommendations = requirements['recommendations']
            # For single combination, it's still classified as moderate since it needs all GP types
            assert any("Moderate processing job" in rec for rec in recommendations)
            assert requirements['clearing_likely'] == False
        
        # Test scenario 3: Very small job on large cache
        memory_manager_large = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=10.0  # Large cache for testing
        )
        
        tiny_combinations = [{'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 14}]
        
        with patch.object(memory_manager_large.disk_cache_manager, 'get_current_memory_usage', return_value=0.1):
            requirements = memory_manager_large.estimate_processing_cache_requirements(tiny_combinations)
            
            recommendations = requirements['recommendations']
            # Should be fine on large cache
            assert any("✅" in rec for rec in recommendations)
            assert requirements['clearing_likely'] == False
        
        # Test scenario 4: High current usage
        small_combinations = [{'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}, 'atr_period': 14}]
        
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.7):  # 70% usage
            requirements = memory_manager.estimate_processing_cache_requirements(small_combinations)
            
            recommendations = requirements['recommendations']
            assert any("Current cache usage high" in rec for rec in recommendations)
    
    def test_monitoring_enable_disable(self, mock_gp_organizer):
        """Test monitoring control functionality"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Test initial state
        assert memory_manager.monitoring_enabled == True
        
        # Test disable monitoring
        with patch('builtins.print') as mock_print:
            memory_manager.disable_monitoring()
            assert memory_manager.monitoring_enabled == False
            
            # Should print disable message
            disable_message = str(mock_print.call_args[0][0])
            assert "⏸️  Cache monitoring disabled" in disable_message
        
        # Test that monitoring is actually disabled
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=0.9):
            with patch.object(memory_manager, '_clear_disk_cache') as mock_clear:
                memory_manager.check_disk_cache_and_evict_if_needed()
                mock_clear.assert_not_called()  # Should not clear when disabled
        
        # Test re-enable monitoring
        with patch('builtins.print') as mock_print:
            memory_manager.enable_monitoring()
            assert memory_manager.monitoring_enabled == True
            
            # Should print enable message
            enable_message = str(mock_print.call_args[0][0])
            assert "▶️  Cache monitoring enabled" in enable_message
    
    def test_force_cache_clear(self, mock_gp_organizer):
        """Test manual cache clearing functionality"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        with patch.object(memory_manager, '_clear_disk_cache') as mock_clear:
            with patch('builtins.print') as mock_print:
                memory_manager.force_cache_clear()
                
                # Should call clearing method
                mock_clear.assert_called_once()
                
                # Should print force message
                force_message = str(mock_print.call_args[0][0])
                assert "🔧 Force clearing cache" in force_message
    
    def test_monitoring_summary_functionality(self, mock_gp_organizer):
        """Test monitoring summary generation and printing"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=5.0
        )
        
        # Simulate some activity
        memory_manager.cache_clears_count = 2
        memory_manager.total_gb_cleared = 3.5
        memory_manager.last_cache_clear_time = time.time()
        memory_manager._cache_operation_count = 150
        
        # Test summary generation
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=1.8):
            summary = memory_manager.get_monitoring_summary()
            
            # Verify summary structure
            expected_fields = [
                'contract_name', 'max_cache_gb', 'monitoring_enabled', 
                'session_duration_hours', 'cache_clears_count', 'total_gb_cleared',
                'last_cache_clear', 'operation_count', 'current_usage_gb',
                'warning_threshold', 'clearing_threshold'
            ]
            
            for field in expected_fields:
                assert field in summary, f"Missing summary field: {field}"
            
            # Verify values
            assert summary['contract_name'] == "TEST_CONTRACT"
            assert summary['max_cache_gb'] == 5.0
            assert summary['monitoring_enabled'] == True
            assert summary['cache_clears_count'] == 2
            assert summary['total_gb_cleared'] == 3.5
            assert summary['operation_count'] == 150
            assert summary['current_usage_gb'] == 1.8
        
        # Test summary printing
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', return_value=1.8):
            with patch('builtins.print') as mock_print:
                memory_manager.print_monitoring_summary()
                
                # Verify printed information
                print_calls = [str(call[0][0]) for call in mock_print.call_args_list]
                assert any("📊 Cache Monitoring Summary" in call for call in print_calls)
                assert any("Max Size: 5GB" in call for call in print_calls)
                assert any("Current Usage: 1.8GB" in call for call in print_calls)
                assert any("Cache Clears: 2" in call for call in print_calls)
                assert any("Total Cleared: 3.5GB" in call for call in print_calls)
    
    def test_error_handling_monitoring(self, mock_gp_organizer):
        """Test error handling in monitoring operations"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Test error in usage calculation
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', side_effect=Exception("Disk error")):
            with patch('builtins.print') as mock_print:
                # Should not raise exception
                memory_manager.check_disk_cache_and_evict_if_needed()
                
                # Should print warning message
                warning_calls = [str(call[0][0]) for call in mock_print.call_args_list]
                assert any("Warning: Cache monitoring failed" in call for call in warning_calls)
    
    def test_error_handling_statistics(self, mock_gp_organizer):
        """Test error handling in statistics collection"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Test error in statistics collection
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', side_effect=Exception("Stats error")):
            stats = memory_manager.get_cache_statistics()
            
            # Should return error information
            assert 'error' in stats
            assert stats['current_usage_gb'] == 0.0
            assert stats['max_cache_gb'] == 1.0
            assert stats['usage_percentage'] == 0.0
            assert stats['total_cache_entries'] == 0
    
    def test_error_handling_requirements_estimation(self, mock_gp_organizer):
        """Test error handling in processing requirements estimation"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Test with invalid combinations that should cause error inside try block
        # We'll mock the disk_cache_manager to throw an exception
        with patch.object(memory_manager.disk_cache_manager, 'get_current_memory_usage', side_effect=Exception("Test error")):
            invalid_combinations = [{'granularity': '15min', 'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}}]
            
            requirements = memory_manager.estimate_processing_cache_requirements(invalid_combinations)
            
            # Should return error information
            assert 'error' in requirements
            assert requirements['total_estimated_gb'] == 0.0
            assert 'Error in estimation' in requirements['recommendations'][0]
    
    def test_empty_combinations_handling(self, mock_gp_organizer):
        """Test handling of empty combinations list"""
        organizer, cache_root, test_files = mock_gp_organizer
        
        memory_manager = UltraSimpleDiskCacheManager(
            organizer, "TEST_CONTRACT", max_cache_gb=1.0
        )
        
        # Test empty combinations
        requirements = memory_manager.estimate_processing_cache_requirements([])
        
        assert requirements['total_estimated_gb'] == 0.0
        assert 'No combinations to process' in requirements['recommendations']


class TestUltraSimpleCacheManagerPerformance:
    """Test performance requirements for cache management"""
    
    @pytest.fixture
    def mock_gp_organizer_perf(self):
        """Create mock organizer for performance testing"""
        organizer = Mock()
        disk_manager = Mock()
        disk_manager.get_current_memory_usage.return_value = 0.5
        organizer.disk_cache_manager = disk_manager
        return organizer
    
    def test_cache_statistics_performance(self, mock_gp_organizer_perf):
        """Test cache statistics collection performance (<1s requirement)"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer_perf, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Test performance with mocked operations
        with patch.object(memory_manager.disk_cache_manager, 'cache_path') as mock_cache_path:
            # Mock a large cache directory structure
            mock_cache_path.exists.return_value = True
            mock_cache_path.iterdir.return_value = []  # Empty for performance test
            
            start_time = time.time()
            stats = memory_manager.get_cache_statistics()
            duration = time.time() - start_time
            
            # Should complete within performance requirement
            assert duration < 1.0, f"Statistics collection took {duration:.3f}s (requirement: <1s)"
            assert 'current_usage_gb' in stats
    
    def test_monitoring_check_performance(self, mock_gp_organizer_perf):
        """Test monitoring check performance (minimal overhead requirement)"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer_perf, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Test multiple monitoring checks (simulating batch processing)
        start_time = time.time()
        
        for _ in range(100):  # Simulate 100 monitoring checks
            memory_manager.check_disk_cache_and_evict_if_needed()
        
        total_duration = time.time() - start_time
        avg_duration = total_duration / 100
        
        # Each check should be very fast (< 1ms average)
        assert avg_duration < 0.001, f"Average monitoring check: {avg_duration*1000:.3f}ms (requirement: <1ms)"
    
    def test_requirements_estimation_performance(self, mock_gp_organizer_perf):
        """Test requirements estimation performance with large combination sets"""
        memory_manager = UltraSimpleDiskCacheManager(
            mock_gp_organizer_perf, "TEST_CONTRACT", max_cache_gb=10.0
        )
        
        # Create large combination set (simulate real batch processing)
        large_combinations = []
        for i in range(1000):  # 1000 combinations for performance test
            combination = {
                'granularity': '15min',
                'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
                'atr_period': 14 + (i % 3),  # Vary ATR period
                'sl_ratio': 0.02 + (i % 2) * 0.01,  # Vary SL ratio
                'sl_tp_ratio': 2.0 + (i % 3) * 0.5   # Vary SL/TP ratio
            }
            large_combinations.append(combination)
        
        # Test estimation performance
        start_time = time.time()
        requirements = memory_manager.estimate_processing_cache_requirements(large_combinations)
        duration = time.time() - start_time
        
        # Should handle large combination sets efficiently
        assert duration < 1.0, f"Requirements estimation took {duration:.3f}s for 1000 combinations (requirement: <1s)"
        assert requirements['total_estimated_gb'] > 0
        assert len(requirements['recommendations']) > 0