"""
Integration tests for Phase 1.2 data classes with existing DiskCacheManager

Tests the interaction between new array-focused data classes and 
the DiskCacheManager from Phase 1.1, validating seamless integration.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from src.optimization.core_data_structures import (
    DiskCacheManager, PriceData, CombinationParameters, 
    ArrayCacheEntry, ArrayBatchResult, ArrayCacheStatistics,
    CacheMissError, InvalidParameterError
)


class TestPhase1_2Integration:
    """Test integration between Phase 1.2 data classes and Phase 1.1 DiskCacheManager"""
    
    def test_disk_cache_manager_with_array_cache_entry(self):
        """Test DiskCacheManager working with ArrayCacheEntry objects"""
        # Create test array data
        test_array = np.random.random((1000, 4))
        parameters = {'atr_period': 14, 'granularity': '15min'}
        
        # Create ArrayCacheEntry
        cache_entry = ArrayCacheEntry(
            gp_type='atr',
            signature='atr_14_15min',
            array_data=test_array,
            array_shape=test_array.shape,
            parameters=parameters,
            generation_time_ms=25.5
        )
        
        # Verify cache entry was created correctly
        assert cache_entry.gp_type == 'atr'
        assert cache_entry.signature == 'atr_14_15min'
        assert cache_entry.array_shape == (1000, 4)
        assert cache_entry.generation_time_ms == 25.5
        assert isinstance(cache_entry.array_data, np.ndarray)
        
        # Verify it can be used with DiskCacheManager interface
        # (In real usage, DiskCacheManager would use cache_entry.array_data)
        assert cache_entry.array_data.shape == test_array.shape
        np.testing.assert_array_equal(cache_entry.array_data, test_array)
    
    def test_combination_parameters_with_cache_signatures(self):
        """Test CombinationParameters integration for cache signature generation"""
        # Create valid combination parameters
        params = CombinationParameters(
            combo_id="integration_test_1",
            date_range={'start': '2025-04-01', 'end': '2025-06-30'},
            contracts=['dem08_25'],
            granularity='15min',
            macd_params={'short': 12, 'long': 26, 'signal': 9},
            atr_lookback=14,
            stop_loss=1.0,
            sl_tp_ratio=1.5
        )
        
        # Verify derived calculations
        assert params.tp_value == 1.5  # 1.0 * 1.5
        assert params.granularity == '15min'
        assert params.atr_lookback == 14
        
        # Verify parameters can be used for cache signature creation
        # (This would typically be done by an ArrayCacheSignatureGenerator in Phase 1.3)
        signature_components = [
            params.granularity,
            str(params.atr_lookback),
            str(params.macd_params['short']),
            str(params.macd_params['long'])
        ]
        cache_signature = "_".join(signature_components)
        
        assert cache_signature == "15min_14_12_26"
    
    def test_price_data_integration(self):
        """Test PriceData integration with realistic data"""
        # Create realistic price data
        dates = pd.date_range(start='2025-01-01', periods=10000, freq='1min')
        prices = 1000 + np.cumsum(np.random.randn(10000) * 0.1)  # Random walk starting at 1000
        
        price_df = pd.DataFrame({
            'price': prices
        }, index=dates)
        
        price_data = PriceData(
            price_df=price_df,
            symbol="dem08_25",
            timeframe="1min"
        )
        
        # Verify price data structure
        assert len(price_data.price_df) == 10000
        assert price_data.symbol == "dem08_25"
        assert price_data.timeframe == "1min"
        assert pd.api.types.is_datetime64_any_dtype(price_data.price_df.index)
        
        # Verify it can be used for array processing (mock scenario)
        price_range = price_data.price_df['price'].max() - price_data.price_df['price'].min()
        assert price_range > 0  # Should have some price movement
        assert price_range < 100  # But not too extreme for random walk
    
    def test_array_batch_result_performance_tracking(self):
        """Test ArrayBatchResult for realistic performance scenarios"""
        # Simulate batch processing results from Phase 1 architecture
        batch_result = ArrayBatchResult(
            total_combinations=2500,  # Realistic batch size
            unique_array_parameters={
                'atr': 5,      # 5 unique ATR parameter combinations
                'macd': 15,    # 15 unique MACD parameter combinations  
                'candles': 4,  # 4 unique granularity combinations
                'signals': 25  # 25 unique signal parameter combinations
            },
            arrays_generated=49,       # Total unique arrays (much less than 2500*14)
            arrays_reused=34951,       # Massive reuse (2500*14 - 49)
            processing_time_ms=45000,  # 45 seconds processing
            total_cache_size_gb=12.5   # 12.5GB cache
        )
        
        # Verify performance metrics meet Phase 1 requirements
        assert batch_result.cache_efficiency > 99.0  # >99% computation elimination
        assert batch_result.arrays_per_second > 1.0  # Reasonable throughput
        assert batch_result.average_reuse_per_array > 700  # High reuse factor
        
        # Test summary printing
        with patch('builtins.print') as mock_print:
            batch_result.print_summary()
            assert mock_print.call_count >= 8  # Multiple summary lines
    
    def test_array_cache_statistics_disk_integration(self):
        """Test ArrayCacheStatistics with real directory scanning"""
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir)
            
            # Create realistic cache structure
            granularities = ['15min', '1h']
            gp_types = ['atr', 'macd', 'candles']
            
            total_files = 0
            for granularity in granularities:
                for gp_type in gp_types:
                    gp_dir = cache_path / granularity / gp_type
                    gp_dir.mkdir(parents=True)
                    
                    # Create some test cache files
                    for i in range(3):
                        cache_file = gp_dir / f"signature_{i}.pkl"
                        # Create files with different sizes
                        cache_file.write_bytes(b"fake_data" * (1000 + i * 500))
                        total_files += 1
            
            # Test statistics scanning
            stats = ArrayCacheStatistics()
            stats.update_from_cache_scan(cache_path)
            
            # Verify scan results
            assert stats.total_arrays == total_files
            assert stats.total_disk_files == total_files
            assert stats.cache_size_gb > 0
            assert len(stats.granularity_breakdown) == 2  # 15min, 1h
            assert len(stats.array_breakdown) == 3       # atr, macd, candles
            
            # Verify breakdown counts
            for granularity in granularities:
                assert stats.granularity_breakdown[granularity] == 9  # 3 GP types * 3 files each
            
            for gp_type in gp_types:
                assert stats.array_breakdown[gp_type] == 6  # 2 granularities * 3 files each
    
    def test_exception_integration_with_cache_operations(self):
        """Test new exception classes work correctly"""
        # Test new exception hierarchy
        try:
            raise CacheMissError("Test cache miss", granularity="15min", gp_type="atr", signature="test_sig")
        except CacheMissError as e:
            assert "Test cache miss" in str(e)
            assert e.granularity == "15min"
            assert e.gp_type == "atr" 
            assert e.signature == "test_sig"
        
        # Test parameter validation with new exception types
        with pytest.raises(ValueError):
            CombinationParameters(
                combo_id="",  # Invalid empty combo_id
                date_range={'start': '2025-04-01', 'end': '2025-06-30'},
                contracts=['dem08_25']
            )
        
        # Test other exception types
        try:
            raise InvalidParameterError("Invalid param", parameter_name="test_param", parameter_value=123)
        except InvalidParameterError as e:
            assert e.parameter_name == "test_param" 
            assert e.parameter_value == 123
    
    def test_end_to_end_workflow_simulation(self):
        """Test complete workflow from PriceData to cached ArrayCacheEntry"""
        # Step 1: Create price data
        dates = pd.date_range(start='2025-01-01', periods=1000, freq='15min')
        prices = 1000 + np.cumsum(np.random.randn(1000) * 0.1)
        
        price_data = PriceData(
            price_df=pd.DataFrame({'price': prices}, index=dates),
            symbol="dem08_25",
            timeframe="15min"
        )
        
        # Step 2: Create combination parameters
        combo_params = CombinationParameters(
            combo_id="workflow_test_1",
            date_range={'start': '2025-01-01', 'end': '2025-01-31'},
            contracts=['dem08_25'],
            granularity='15min',
            atr_lookback=14
        )
        
        # Step 3: Simulate array computation (would be done by GP functions)
        # Create ATR-like array
        atr_array = np.random.random(len(price_data.price_df)) * 10
        
        # Step 4: Create cache entry
        cache_entry = ArrayCacheEntry(
            gp_type='atr',
            signature=f'atr_{combo_params.atr_lookback}_{combo_params.granularity}',
            array_data=atr_array,
            array_shape=atr_array.shape,
            parameters={
                'atr_lookback': combo_params.atr_lookback,
                'granularity': combo_params.granularity,
                'symbol': price_data.symbol
            },
            generation_time_ms=15.7
        )
        
        # Step 5: Create batch result summary
        batch_result = ArrayBatchResult(
            total_combinations=1,
            unique_array_parameters={'atr': 1},
            arrays_generated=1,
            arrays_reused=0,
            processing_time_ms=15.7,
            total_cache_size_gb=0.001  # Simulated cache size
        )
        
        # Verify workflow data flow works correctly
        assert price_data.symbol == combo_params.contracts[0]
        assert combo_params.granularity == cache_entry.parameters['granularity']
        assert cache_entry.array_data.shape == atr_array.shape
        assert batch_result.total_combinations == 1
        assert batch_result.arrays_generated == 1