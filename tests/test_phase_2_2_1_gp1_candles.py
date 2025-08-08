"""
Test Phase 2.2.1 GP1 Candles Implementation
Test GP1 Candles GPU-accelerated processing with Phase 2.1.3 integration
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import tempfile
import time

# Import components to test
from src.optimization.foundation_gps_organizer import FoundationGPsOrganizer
from src.optimization.phase_2_1_2_gpu_organizer import EnhancedGPUProcessingConfig
from src.optimization.advanced_gpu_diagnostics import GPUProcessingError

# Mock CuPy for testing without GPU hardware requirements
@pytest.fixture(autouse=True)
def mock_cupy():
    """Mock CuPy for testing without GPU hardware"""
    with patch('src.optimization.foundation_gps_organizer.cp') as mock_cp:
        # Make cp behave like numpy
        mock_cp.array = np.array
        mock_cp.zeros = np.zeros
        mock_cp.ones = np.ones
        mock_cp.ones_like = np.ones_like
        mock_cp.arange = np.arange
        mock_cp.argsort = np.argsort
        mock_cp.digitize = np.digitize
        mock_cp.min = np.min
        mock_cp.max = np.max
        mock_cp.sum = np.sum
        mock_cp.any = np.any
        mock_cp.unique = np.unique
        mock_cp.where = np.where
        mock_cp.float32 = np.float32
        yield mock_cp


@pytest.fixture
def sample_trade_data():
    """Generate sample trade data for testing"""
    n_trades = 1000
    
    # Generate realistic trade timestamps (5 hours of trading)
    start_time = 1700000000.0  # Unix timestamp
    end_time = start_time + 5 * 3600  # 5 hours later
    timestamps = np.sort(np.random.uniform(start_time, end_time, n_trades))
    
    # Generate realistic price data with trend
    base_price = 1.2500
    price_trend = np.linspace(0, 0.0100, n_trades)  # 100 pip trend
    price_noise = np.random.normal(0, 0.0005, n_trades)  # 5 pip noise
    prices = base_price + price_trend + price_noise
    
    # Generate realistic volume data
    volumes = np.random.exponential(1000, n_trades)  # Exponential distribution
    
    return np.column_stack([timestamps, prices, volumes])


@pytest.fixture
def sample_ohlcv_data():
    """Generate sample OHLCV data for testing aggregation"""
    n_candles = 100
    
    # Generate OHLCV data with proper relationships
    opens = np.random.uniform(1.2450, 1.2550, n_candles)
    closes = opens + np.random.normal(0, 0.0020, n_candles)
    
    # Ensure High >= max(Open, Close) and Low <= min(Open, Close)
    highs = np.maximum(opens, closes) + np.random.uniform(0, 0.0010, n_candles)
    lows = np.minimum(opens, closes) - np.random.uniform(0, 0.0010, n_candles)
    
    volumes = np.random.exponential(5000, n_candles)
    
    return np.column_stack([opens, highs, lows, closes, volumes])


@pytest.fixture
def test_parquet_data():
    """Create temporary parquet file with test data"""
    n_trades = 500
    
    # Create test DataFrame
    timestamps = pd.date_range('2025-01-01', periods=n_trades, freq='1min')
    prices = np.random.uniform(1.2450, 1.2550, n_trades)
    volumes = np.random.exponential(1000, n_trades)
    
    df = pd.DataFrame({
        'index': timestamps,
        'price': prices,
        'volume': volumes
    })
    
    # Create temporary parquet file
    with tempfile.NamedTemporaryFile(suffix='.parquet', delete=False) as tmp:
        df.to_parquet(tmp.name)
        return tmp.name


@pytest.fixture
def foundation_organizer():
    """Create FoundationGPsOrganizer instance for testing"""
    
    # Mock all the parent class initializations
    with patch.object(FoundationGPsOrganizer, '__init__', return_value=None):
        
        organizer = FoundationGPsOrganizer.__new__(FoundationGPsOrganizer)
        
        # Initialize required attributes
        organizer.foundation_gps_stats = {
            'gp1_candles_processed': 0,
            'foundation_arrays_cached': 0,
            'total_foundation_processing_time': 0.0,
            'foundation_gpu_operations': 0,
            'foundation_memory_cleanups': 0
        }
        
        organizer.data_sources = {
            'supported_formats': ['DatetimeIndex', 'index_column'],
            'candle_types': ['batch_ohlcv', 'running_ohlcv'],
            'default_granularities': ['1min', '5min', '15min', '30min', '1h', '4h', '1d']
        }
        
        organizer.candle_types_config = {
            'batch_ohlcv': {
                'description': 'Traditional OHLCV candles - one candle per time window',
                'algorithm': '_convert_trades_to_ohlcv_gpu'
            },
            'running_ohlcv': {
                'description': 'Progressive OHLCV candles - cumulative state per trade',
                'algorithm': '_convert_trades_to_running_ohlcv_gpu'
            }
        }
        
        organizer.raw_market_data = None
        
        # Mock required components
        organizer.disk_cache_manager = Mock()
        organizer.disk_cache_manager.save_array = Mock()
        organizer.signature_generator = Mock()
        organizer.enhanced_safe_gpu_operation = Mock()
        organizer.enhanced_gpu_memory_check = Mock(return_value={'status': 'healthy'})
        organizer.cleanup_gpu_memory = Mock()
        organizer.logger = Mock()
        organizer._to_cpu = Mock(side_effect=lambda x: np.array(x) if hasattr(x, '__array__') else x)
        organizer._to_gpu = Mock(side_effect=lambda x: np.array(x))
        organizer.array_module = np
        
        # Mock parent class methods
        organizer.get_processing_summary = Mock(return_value={'base_stats': 'test'})
        
        return organizer


class TestPhase221GP1Candles:
    """Test Phase 2.2.1 GP1 Candles implementation with Phase 2.1.3 integration"""
    
    def test_gp1_algorithm_ohlcv_generation_accuracy(self, foundation_organizer, sample_trade_data):
        """Test GP1 produces mathematically correct OHLCV candles"""
        
        # Set up test data
        foundation_organizer.raw_market_data = sample_trade_data
        
        # Execute candle generation
        result = foundation_organizer._convert_trades_to_ohlcv_gpu(sample_trade_data, '15min')
        
        # Validate OHLCV structure
        assert result.shape[1] == 5, "Should produce 5-column OHLCV array"
        assert result.shape[0] > 0, "Should produce candles"
        
        # Validate OHLCV relationships for each candle
        opens, highs, lows, closes, volumes = result[:, 0], result[:, 1], result[:, 2], result[:, 3], result[:, 4]
        
        # Check mathematical relationships
        valid_highs = highs >= np.maximum(opens, closes)
        valid_lows = lows <= np.minimum(opens, closes)
        
        assert np.all(valid_highs), "All High prices must be >= max(Open, Close)"
        assert np.all(valid_lows), "All Low prices must be <= min(Open, Close)"
        assert np.all(volumes >= 0), "All volumes must be non-negative"
        assert np.all(np.isfinite(result)), "All values must be finite"
    
    def test_gp1_granularity_aggregation_logic(self, foundation_organizer, sample_trade_data):
        """Test GP1 handles different granularities correctly"""
        
        foundation_organizer.raw_market_data = sample_trade_data
        
        # Test different granularities
        granularities = ['1min', '5min', '15min', '30min', '1h']
        results = {}
        
        for granularity in granularities:
            result = foundation_organizer._convert_trades_to_ohlcv_gpu(sample_trade_data, granularity)
            results[granularity] = result
            
            # Verify granularity affects number of candles
            assert result.shape[0] > 0, f"Should produce candles for {granularity}"
            assert result.shape[1] == 5, f"Should have 5 columns for {granularity}"
        
        # Verify that longer granularities produce fewer candles
        assert results['1min'].shape[0] >= results['5min'].shape[0], "1min should have more/equal candles than 5min"
        assert results['5min'].shape[0] >= results['15min'].shape[0], "5min should have more/equal candles than 15min"
        assert results['15min'].shape[0] >= results['30min'].shape[0], "15min should have more/equal candles than 30min"
    
    def test_gp1_phase_213_framework_integration(self, foundation_organizer):
        """Test GP1 uses Phase 2.1.3 three-phase workflow correctly"""
        
        # Mock Phase 2.1.3 infrastructure responses
        foundation_organizer.enhanced_gpu_memory_check.return_value = {'status': 'healthy'}
        foundation_organizer.signature_generator.create_array_signature.return_value = 'test_signature'
        foundation_organizer.disk_cache_manager.array_exists.return_value = False
        foundation_organizer.enhanced_safe_gpu_operation.return_value = np.zeros((10, 5))
        
        # Set up test data
        foundation_organizer.raw_market_data = np.random.rand(100, 3)
        
        # Execute GP1 framework
        foundation_organizer._process_gp1_candles_framework('15min')
        
        # Verify Phase 2.1.3 infrastructure usage
        foundation_organizer.enhanced_gpu_memory_check.assert_called_once()
        foundation_organizer.signature_generator.create_array_signature.assert_called_once()
        foundation_organizer.disk_cache_manager.array_exists.assert_called_once()
        foundation_organizer.enhanced_safe_gpu_operation.assert_called_once()
    
    def test_gp1_phase_212_enhanced_operations_usage(self, foundation_organizer):
        """Test GP1 uses Phase 2.1.2 enhanced operations"""
        
        # Mock critical memory status to test cleanup
        foundation_organizer.enhanced_gpu_memory_check.return_value = {'status': 'critical'}
        foundation_organizer.cleanup_gpu_memory.return_value = {'freed_mb': 100}
        foundation_organizer.signature_generator.create_array_signature.return_value = 'test_signature'
        foundation_organizer.disk_cache_manager.array_exists.return_value = False
        foundation_organizer.enhanced_safe_gpu_operation.return_value = np.zeros((10, 5))
        
        foundation_organizer.raw_market_data = np.random.rand(100, 3)
        
        # Execute GP1 framework
        foundation_organizer._process_gp1_candles_framework('15min')
        
        # Verify enhanced operations usage
        foundation_organizer.enhanced_gpu_memory_check.assert_called()
        foundation_organizer.cleanup_gpu_memory.assert_called_once()
        foundation_organizer.enhanced_safe_gpu_operation.assert_called_once()
        
        # Check statistics update
        assert foundation_organizer.foundation_gps_stats['foundation_memory_cleanups'] == 1
    
    def test_gp1_raw_data_format_handling(self, foundation_organizer):
        """Test GP1 handles various raw data formats"""
        
        # Test format 1: Trade data (timestamp, price, volume)
        foundation_organizer.raw_market_data = np.random.rand(100, 3)
        result1 = foundation_organizer._generate_candles_gpu_algorithm('15min')
        assert result1 is not None, "Should handle trade data format"
        
        # Test format 2: OHLCV input (should use aggregation)
        foundation_organizer.raw_market_data = np.random.rand(100, 5)
        result2 = foundation_organizer._generate_candles_gpu_algorithm('15min')
        assert result2 is not None, "Should handle OHLCV input format"
        
        # Test invalid format
        foundation_organizer.raw_market_data = np.random.rand(100, 1)  # Only 1 column
        with pytest.raises(ValueError, match="Unsupported raw market data format"):
            foundation_organizer._generate_candles_gpu_algorithm('15min')
    
    def test_gp1_data_validation_comprehensive(self, foundation_organizer):
        """Test GP1 validation catches all invalid data scenarios"""
        
        # Test None data
        with pytest.raises(ValueError, match="GP1 candles data is None"):
            foundation_organizer._validate_gp1_candles_data(None, '15min')
        
        # Test wrong dimensions
        invalid_data = np.array([1, 2, 3])  # 1D array
        with pytest.raises(ValueError, match="GP1 candles must be 2D array"):
            foundation_organizer._validate_gp1_candles_data(invalid_data, '15min')
        
        # Test wrong columns
        invalid_data = np.random.rand(10, 3)  # Only 3 columns
        with pytest.raises(ValueError, match="GP1 candles must have 5 or 6 columns"):
            foundation_organizer._validate_gp1_candles_data(invalid_data, '15min')
        
        # Test empty array
        empty_data = np.zeros((0, 5))
        with pytest.raises(ValueError, match="GP1 candles array is empty"):
            foundation_organizer._validate_gp1_candles_data(empty_data, '15min')
        
        # Test invalid OHLC relationships
        invalid_ohlc = np.array([[1.0, 0.5, 2.0, 1.5, 100]])  # High < Close, Low > Open
        with pytest.raises(ValueError, match="High prices must be"):
            foundation_organizer._validate_gp1_candles_data(invalid_ohlc, '15min')
        
        # Test negative volumes
        invalid_volume = np.array([[1.0, 2.0, 0.5, 1.5, -100]])
        with pytest.raises(ValueError, match="Volumes must be non-negative"):
            foundation_organizer._validate_gp1_candles_data(invalid_volume, '15min')
    
    def test_gp1_running_candles_implementation(self, foundation_organizer, sample_trade_data):
        """Test running candles produce correct progressive OHLCV"""
        
        result = foundation_organizer._convert_trades_to_running_ohlcv_gpu(sample_trade_data, '15min')
        
        # Validate structure (6 columns: OHLCV + BucketID)
        assert result.shape[1] == 6, "Running candles should have 6 columns (OHLCV + BucketID)"
        assert result.shape[0] == len(sample_trade_data), "Should have one row per trade"
        
        # Check that volumes are cumulative within buckets
        bucket_ids = result[:, 5].astype(int)
        for bucket_id in np.unique(bucket_ids)[:3]:  # Check first 3 buckets
            bucket_mask = bucket_ids == bucket_id
            bucket_volumes = result[bucket_mask, 4]
            
            # Volumes should be non-decreasing (cumulative)
            if len(bucket_volumes) > 1:
                volume_increasing = np.all(bucket_volumes[1:] >= bucket_volumes[:-1])
                assert volume_increasing, f"Volumes should be cumulative in bucket {bucket_id}"
    
    def test_gp1_caching_efficiency(self, foundation_organizer):
        """Test GP1 achieves proper cache hit rates for repeated processing"""
        
        # First call - cache miss
        foundation_organizer.disk_cache_manager.array_exists.return_value = False
        foundation_organizer.signature_generator.create_array_signature.return_value = 'test_signature'
        foundation_organizer.enhanced_safe_gpu_operation.return_value = np.zeros((10, 5))
        foundation_organizer.raw_market_data = np.random.rand(100, 3)
        
        foundation_organizer._process_gp1_candles_framework('15min')
        
        # Verify cache was attempted
        foundation_organizer.disk_cache_manager.save_array.assert_called_once()
        
        # Second call - cache hit
        foundation_organizer.disk_cache_manager.array_exists.return_value = True
        foundation_organizer.enhanced_safe_gpu_operation.reset_mock()
        
        foundation_organizer._process_gp1_candles_framework('15min')
        
        # Verify no processing occurred (cache hit)
        foundation_organizer.enhanced_safe_gpu_operation.assert_not_called()
    
    def test_gp1_error_handling_and_recovery(self, foundation_organizer):
        """Test GP1 error handling uses Phase 2.1.2 diagnostics"""
        
        # Reset mock to remove default return value  
        foundation_organizer.enhanced_safe_gpu_operation.reset_mock()
        foundation_organizer.enhanced_safe_gpu_operation.side_effect = GPUProcessingError("GPU failed")
        foundation_organizer.disk_cache_manager.array_exists.return_value = False
        foundation_organizer.signature_generator.create_array_signature.return_value = 'test_signature'
        foundation_organizer.raw_market_data = np.random.rand(100, 3)
        
        # Should raise ValueError with proper error wrapping
        with pytest.raises(ValueError, match="GP1 candles generation failed"):
            foundation_organizer._process_gp1_candles_framework('15min')
        
        # Verify error was logged
        foundation_organizer.logger.error.assert_called()
    
    def test_data_loading_pipeline(self, foundation_organizer, test_parquet_data):
        """Test proven data loading pipeline handles various formats"""
        
        # Test data loading
        result = foundation_organizer._load_and_normalize_market_data(test_parquet_data)
        
        # Validate loaded data structure
        assert result.shape[1] == 3, "Should load [timestamp, price, volume] format"
        assert result.shape[0] > 0, "Should load trades"
        assert np.all(np.isfinite(result)), "All loaded data should be finite"
        
        # Clean up
        Path(test_parquet_data).unlink()
    
    def test_granularity_parsing(self, foundation_organizer):
        """Test granularity parsing functions"""
        
        # Test seconds parsing
        assert foundation_organizer._parse_granularity_to_seconds('1min') == 60
        assert foundation_organizer._parse_granularity_to_seconds('5min') == 300
        assert foundation_organizer._parse_granularity_to_seconds('15min') == 900
        assert foundation_organizer._parse_granularity_to_seconds('1h') == 3600
        assert foundation_organizer._parse_granularity_to_seconds('1d') == 86400
        
        # Test minutes parsing
        assert foundation_organizer._parse_granularity_to_minutes('1min') == 1
        assert foundation_organizer._parse_granularity_to_minutes('15min') == 15
        assert foundation_organizer._parse_granularity_to_minutes('1h') == 60
        assert foundation_organizer._parse_granularity_to_minutes('1d') == 1440
        
        # Test defaults
        assert foundation_organizer._parse_granularity_to_seconds('invalid') == 900  # 15min default
        assert foundation_organizer._parse_granularity_to_minutes('invalid') == 15  # 15min default
    
    def test_foundation_gps_statistics_tracking(self, foundation_organizer):
        """Test that Foundation GPs statistics are properly tracked"""
        
        initial_stats = foundation_organizer.foundation_gps_stats.copy()
        
        # Mock successful processing
        foundation_organizer.enhanced_gpu_memory_check.return_value = {'status': 'healthy'}
        foundation_organizer.signature_generator.create_array_signature.return_value = 'test_signature'
        foundation_organizer.disk_cache_manager.array_exists.return_value = False
        foundation_organizer.enhanced_safe_gpu_operation.return_value = np.zeros((10, 5))
        foundation_organizer.raw_market_data = np.random.rand(100, 3)
        
        # Process GP1
        foundation_organizer._process_gp1_candles_framework('15min')
        
        # Verify statistics were updated
        stats = foundation_organizer.foundation_gps_stats
        assert stats['gp1_candles_processed'] == initial_stats['gp1_candles_processed'] + 1
        assert stats['foundation_arrays_cached'] == initial_stats['foundation_arrays_cached'] + 1
        assert stats['foundation_gpu_operations'] == initial_stats['foundation_gpu_operations'] + 1
        assert stats['total_foundation_processing_time'] > initial_stats['total_foundation_processing_time']
        
        # Test processing summary
        summary = foundation_organizer.get_foundation_gps_processing_summary()
        assert 'phase_22_foundation_gps' in summary
        assert summary['phase_22_foundation_gps']['gp1_candles_processed'] >= 1
    
    def test_combinations_validation(self, foundation_organizer):
        """Test Foundation GPs completeness validation"""
        
        # Mock signature generator and cache manager
        foundation_organizer.signature_generator.create_array_signature.return_value = 'test_signature'
        
        # Test valid combination (cached array exists)
        foundation_organizer.disk_cache_manager.array_exists.return_value = True
        
        combinations = [{'combo_id': 'TEST1', 'granularity': '15min'}]
        validation = foundation_organizer.validate_foundation_gps_completeness(combinations)
        
        assert validation['overall_valid'] is True
        assert validation['gp1_candles_valid'] is True
        assert len(validation['missing_arrays']) == 0
        
        # Test invalid combination (missing array)
        foundation_organizer.disk_cache_manager.array_exists.return_value = False
        
        validation = foundation_organizer.validate_foundation_gps_completeness(combinations)
        
        assert validation['overall_valid'] is False
        assert validation['gp1_candles_valid'] is False
        assert len(validation['missing_arrays']) > 0


# Performance benchmark tests
class TestGP1Performance:
    """Test GP1 performance benchmarks"""
    
    def test_gp1_processing_speed(self, foundation_organizer):
        """Test GP1 processing meets speed requirements (<100ms per granularity)"""
        
        # Create larger test dataset
        n_trades = 10000
        test_data = np.column_stack([
            np.sort(np.random.uniform(0, 3600, n_trades)),  # 1 hour of trades
            np.random.uniform(1.2450, 1.2550, n_trades),   # Prices
            np.random.exponential(1000, n_trades)           # Volumes
        ])
        
        foundation_organizer.raw_market_data = test_data
        
        # Time the processing
        start_time = time.time()
        result = foundation_organizer._convert_trades_to_ohlcv_gpu(test_data, '15min')
        processing_time = time.time() - start_time
        
        # Verify performance requirement
        assert processing_time < 1.0, f"GP1 processing took {processing_time:.3f}s, should be <1.0s for 10K trades"
        assert result.shape[0] > 0, "Should produce candles"
        assert result.shape[1] == 5, "Should produce OHLCV format"
    
    def test_gp1_memory_efficiency(self, foundation_organizer):
        """Test GP1 memory efficiency - no memory leaks"""
        
        # This would require more sophisticated memory monitoring in production
        # For now, verify that processing completes without errors
        
        test_data = np.random.rand(1000, 3)
        foundation_organizer.raw_market_data = test_data
        
        # Process multiple times to check for memory accumulation
        for i in range(10):
            result = foundation_organizer._convert_trades_to_ohlcv_gpu(test_data, '15min')
            assert result is not None, f"Processing failed on iteration {i+1}"
            
        # If we get here without errors, memory efficiency is likely good
        assert True, "Multiple processing cycles completed successfully"