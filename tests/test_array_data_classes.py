"""
Test suite for Phase 1.2 Array-Focused Data Classes

Comprehensive testing of all data structures defined in the development plan,
following TDD methodology with RED-GREEN-REFACTOR cycles.
"""

import pytest
import numpy as np
import pandas as pd
import time
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch, MagicMock
from tempfile import TemporaryDirectory


class TestPriceData:
    """Test PriceData validation and functionality"""
    
    def test_valid_price_data(self):
        """Test creation with valid price DataFrame"""
        from src.optimization.core_data_structures import PriceData
        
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
        assert pd.api.types.is_datetime64_any_dtype(price_data.price_df.index)
    
    def test_invalid_price_data_missing_column(self):
        """Test validation catches missing price column"""
        from src.optimization.core_data_structures import PriceData
        
        # Test missing price column
        invalid_df = pd.DataFrame({'close': [1, 2, 3]})
        with pytest.raises(ValueError, match="must contain 'price' column"):
            PriceData(price_df=invalid_df)
    
    def test_invalid_price_data_empty_dataframe(self):
        """Test validation catches empty DataFrame"""
        from src.optimization.core_data_structures import PriceData
        
        # Test empty DataFrame
        empty_df = pd.DataFrame({'price': []})
        with pytest.raises(ValueError, match="cannot be empty"):
            PriceData(price_df=empty_df)
    
    def test_invalid_price_data_non_dataframe(self):
        """Test validation catches non-DataFrame input"""
        from src.optimization.core_data_structures import PriceData
        
        # Test non-DataFrame input
        with pytest.raises(TypeError, match="must be pandas DataFrame"):
            PriceData(price_df="not a dataframe")
    
    def test_price_data_non_datetime_index_warning(self):
        """Test warning for non-datetime index"""
        from src.optimization.core_data_structures import PriceData
        
        # Create DataFrame with non-datetime index
        price_df = pd.DataFrame({
            'price': [100, 101, 102]
        }, index=[0, 1, 2])  # Integer index
        
        # Should create successfully but show warning
        with patch('builtins.print') as mock_print:
            price_data = PriceData(price_df=price_df)
            mock_print.assert_called_once()
            assert "Warning: price_df index is not datetime-like" in mock_print.call_args[0][0]


class TestCombinationParameters:
    """Test CombinationParameters validation and defaults"""
    
    def get_valid_params(self):
        """Helper to create valid combination parameters"""
        return {
            'combo_id': "test_combo_1",
            'date_range': {'start': '2025-04-01', 'end': '2025-06-30'},
            'contracts': ['dem08_25', 'dem09_25'],
            'granularity': '15min',
            'macd_params': {'short': 12, 'long': 26, 'signal': 9},
            'atr_lookback': 21,
            'bias_thresholds': {
                'macd_line_lower': -2.5, 'macd_line_upper': 2.5,
                'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25
            },
            'strategy_thresholds': {
                'Strong Bullish': {'buy': 0.35, 'sell': None},
                'Bullish': {'buy': 0.25, 'sell': 0.75},
                'Neutral': {'buy': 0.25, 'sell': 0.65},
                'Bearish': {'buy': 0.15, 'sell': 0.65},
                'Strong Bearish': {'buy': None, 'sell': 0.55}
            },
            'stop_loss': 0.5,
            'sl_tp_ratio': 2.0
        }
    
    def test_valid_combination_parameters(self):
        """Test creation with valid parameters"""
        from src.optimization.core_data_structures import CombinationParameters
        
        params = CombinationParameters(**self.get_valid_params())
        
        assert params.combo_id == "test_combo_1"
        assert params.macd_params['short'] == 12
        assert params.atr_lookback == 21
        assert params.tp_value == 1.0  # 0.5 * 2.0
        assert params.granularity == '15min'
        assert len(params.contracts) == 2
    
    def test_parameter_validation_missing_macd_keys(self):
        """Test MACD parameter validation catches missing keys"""
        from src.optimization.core_data_structures import CombinationParameters
        
        params = self.get_valid_params()
        params['macd_params'] = {'short': 12}  # Missing long, signal
        
        with pytest.raises(ValueError, match="macd_params must contain keys"):
            CombinationParameters(**params)
    
    def test_parameter_validation_invalid_atr_lookback(self):
        """Test ATR lookback validation"""
        from src.optimization.core_data_structures import CombinationParameters
        
        params = self.get_valid_params()
        params['atr_lookback'] = -5
        
        with pytest.raises(ValueError, match="atr_lookback must be positive"):
            CombinationParameters(**params)
    
    def test_parameter_validation_empty_combo_id(self):
        """Test combo_id validation"""
        from src.optimization.core_data_structures import CombinationParameters
        
        params = self.get_valid_params()
        params['combo_id'] = ""
        
        with pytest.raises(ValueError, match="combo_id must be non-empty"):
            CombinationParameters(**params)
    
    def test_parameter_validation_macd_ordering(self):
        """Test MACD short must be less than long"""
        from src.optimization.core_data_structures import CombinationParameters
        
        params = self.get_valid_params()
        params['macd_params'] = {'short': 26, 'long': 12, 'signal': 9}  # short > long
        
        with pytest.raises(ValueError, match="MACD short .* must be less than long"):
            CombinationParameters(**params)
    
    def test_parameter_validation_bias_thresholds_inverted(self):
        """Test bias thresholds validation"""
        from src.optimization.core_data_structures import CombinationParameters
        
        params = self.get_valid_params()
        params['bias_thresholds'] = {
            'macd_line_lower': 2.5, 'macd_line_upper': -2.5,  # Inverted
            'macd_histogram_lower': -1.25, 'macd_histogram_upper': 1.25
        }
        
        with pytest.raises(ValueError, match="macd_line_lower must be less than macd_line_upper"):
            CombinationParameters(**params)
    
    def test_parameter_validation_strategy_thresholds_invalid_buy_sell(self):
        """Test strategy thresholds buy >= sell validation"""
        from src.optimization.core_data_structures import CombinationParameters
        
        params = self.get_valid_params()
        params['strategy_thresholds']['Neutral'] = {'buy': 0.75, 'sell': 0.25}  # buy > sell
        
        with pytest.raises(ValueError, match="buy threshold .* must be less than sell threshold"):
            CombinationParameters(**params)
    
    def test_parameter_warnings_for_unusual_values(self):
        """Test warnings for unusual parameter values"""
        from src.optimization.core_data_structures import CombinationParameters
        
        params = self.get_valid_params()
        params['macd_params']['short'] = 2  # Outside typical range [5-19]
        params['stop_loss'] = 3.0  # Outside typical range [0.5, 1.0, 1.5]
        
        with patch('builtins.print') as mock_print:
            CombinationParameters(**params)
            # Should have multiple warning calls
            assert mock_print.call_count >= 2


class TestArrayCacheEntry:
    """Test ArrayCacheEntry validation and metadata extraction"""
    
    def test_single_array_cache_entry(self):
        """Test cache entry with single array (GP2-GP14)"""
        from src.optimization.core_data_structures import ArrayCacheEntry
        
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
        from src.optimization.core_data_structures import ArrayCacheEntry
        
        ohlc_arrays = {
            "hist_candles": np.random.random((1000, 4)),
            "rt_candles": np.random.random((500, 4))
        }
        parameters = {'granularity': '15min'}
        
        entry = ArrayCacheEntry(
            gp_type='candles',
            signature='candles_15min',
            array_data=ohlc_arrays,
            array_shape=(1000, 4),  # Will be overridden by __post_init__
            parameters=parameters
        )
        
        assert entry.gp_type == 'candles'
        assert entry.array_shape == (1000, 4)  # Shape of first array
        assert isinstance(entry.array_data, dict)
        assert 'hist_candles' in entry.array_data
    
    def test_cache_entry_validation_empty_signature(self):
        """Test cache entry validation catches empty signature"""
        from src.optimization.core_data_structures import ArrayCacheEntry
        
        test_array = np.random.random(100)
        
        with pytest.raises(ValueError, match="signature must be non-empty"):
            ArrayCacheEntry(
                gp_type='atr',
                signature='',
                array_data=test_array,
                array_shape=(100,),
                parameters={}
            )
    
    def test_cache_entry_validation_invalid_array_data(self):
        """Test cache entry validation catches invalid array data"""
        from src.optimization.core_data_structures import ArrayCacheEntry
        
        with pytest.raises(TypeError, match="array_data must be np.ndarray or dict"):
            ArrayCacheEntry(
                gp_type='atr',
                signature='test',
                array_data="not an array",
                array_shape=(100,),
                parameters={}
            )


class TestArrayBatchResult:
    """Test ArrayBatchResult performance metric calculations"""
    
    def test_performance_metrics_calculation(self):
        """Test derived metrics are calculated correctly"""
        from src.optimization.core_data_structures import ArrayBatchResult
        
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
    
    def test_batch_result_print_summary(self):
        """Test print_summary method produces expected output"""
        from src.optimization.core_data_structures import ArrayBatchResult
        
        result = ArrayBatchResult(
            total_combinations=100,
            unique_array_parameters={'atr': 2},
            arrays_generated=10,
            arrays_reused=1390,
            processing_time_ms=5000,
            total_cache_size_gb=1.0
        )
        
        with patch('builtins.print') as mock_print:
            result.print_summary()
            
            # Check that summary was printed with expected content
            assert mock_print.call_count >= 5  # Multiple print statements
            printed_text = ' '.join([str(call.args[0]) for call in mock_print.call_args_list])
            assert 'Array Batch Processing Results' in printed_text
            assert '100' in printed_text  # combinations
            assert '10' in printed_text   # arrays generated


class TestArrayCacheStatistics:
    """Test ArrayCacheStatistics disk scanning and metrics"""
    
    def test_statistics_initialization(self):
        """Test statistics initialization with defaults"""
        from src.optimization.core_data_structures import ArrayCacheStatistics
        
        stats = ArrayCacheStatistics()
        
        assert stats.total_arrays == 0
        assert stats.cache_size_gb == 0.0
        assert len(stats.array_breakdown) == 0
        assert len(stats.granularity_breakdown) == 0
        assert stats.average_array_size_mb == 0.0
    
    def test_statistics_update_from_cache_scan(self):
        """Test cache scanning functionality"""
        from src.optimization.core_data_structures import ArrayCacheStatistics
        
        # Create a temporary directory structure to simulate cache
        with TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir)
            
            # Create realistic cache structure
            granularity_dir = cache_path / "15min" / "atr"
            granularity_dir.mkdir(parents=True)
            
            # Create some fake .pkl files
            test_files = [
                granularity_dir / "sig1.pkl",
                granularity_dir / "sig2.pkl"
            ]
            
            for file_path in test_files:
                file_path.write_bytes(b"fake_pickle_data" * 1000)  # ~15KB each
            
            # Test the scanning
            stats = ArrayCacheStatistics()
            stats.update_from_cache_scan(cache_path)
            
            assert stats.total_arrays == 2
            assert stats.total_disk_files == 2
            assert stats.cache_size_gb > 0
            assert '15min' in stats.granularity_breakdown
            assert 'atr' in stats.array_breakdown
            assert stats.array_breakdown['atr'] == 2
    
    def test_statistics_print_detailed_breakdown(self):
        """Test detailed breakdown printing"""
        from src.optimization.core_data_structures import ArrayCacheStatistics
        
        stats = ArrayCacheStatistics(
            total_arrays=100,
            cache_size_gb=2.5,
            array_breakdown={'atr': 50, 'ma': 30, 'candles': 20},
            granularity_breakdown={'15min': 60, '1h': 40},
            total_disk_files=100,
            average_array_size_mb=25.6,
            largest_arrays={'atr': 50.2, 'ma': 30.1}
        )
        
        with patch('builtins.print') as mock_print:
            stats.print_detailed_breakdown()
            
            # Check that breakdown was printed
            assert mock_print.call_count >= 5
            printed_text = ' '.join([str(call.args[0]) for call in mock_print.call_args_list])
            assert 'Array Cache Statistics' in printed_text
            assert '2.50GB' in printed_text


class TestExceptionClasses:
    """Test exception hierarchy and error handling"""
    
    def test_cache_miss_error_with_context(self):
        """Test CacheMissError with contextual information"""
        from src.optimization.core_data_structures import CacheMissError
        
        error = CacheMissError(
            "Cache miss occurred",
            granularity="15min",
            gp_type="atr",
            signature="atr_14"
        )
        
        assert str(error) == "Cache miss occurred"
        assert error.granularity == "15min"
        assert error.gp_type == "atr"
        assert error.signature == "atr_14"
    
    def test_invalid_parameter_error_with_context(self):
        """Test InvalidParameterError with contextual information"""
        from src.optimization.core_data_structures import InvalidParameterError
        
        error = InvalidParameterError(
            "Invalid parameter value",
            parameter_name="stop_loss",
            parameter_value=-1.0
        )
        
        assert str(error) == "Invalid parameter value"
        assert error.parameter_name == "stop_loss"
        assert error.parameter_value == -1.0
    
    def test_gp_computation_error_with_context(self):
        """Test GPComputationError with contextual information"""
        from src.optimization.core_data_structures import GPComputationError
        
        error = GPComputationError(
            "GP computation failed",
            gp_type="atr",
            parameters={'period': 14}
        )
        
        assert str(error) == "GP computation failed"
        assert error.gp_type == "atr"
        assert error.parameters == {'period': 14}
    
    def test_array_validation_error_with_context(self):
        """Test ArrayValidationError with contextual information"""
        from src.optimization.core_data_structures import ArrayValidationError
        
        error = ArrayValidationError(
            "Array shape mismatch",
            array_shape=(100, 4),
            expected_shape=(100, 3)
        )
        
        assert str(error) == "Array shape mismatch"
        assert error.array_shape == (100, 4)
        assert error.expected_shape == (100, 3)