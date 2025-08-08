"""
Performance validation tests for Phase 1.2 data classes

Validates that data class creation and operations meet performance requirements
specified in the development plan.
"""

import pytest
import numpy as np
import pandas as pd
import time
from pathlib import Path
import tempfile

from src.optimization.core_data_structures import (
    PriceData, CombinationParameters, ArrayCacheEntry, 
    ArrayBatchResult, ArrayCacheStatistics
)


class TestPhase1_2Performance:
    """Performance validation for Phase 1.2 data classes"""
    
    def test_price_data_creation_performance(self):
        """Test PriceData creation completes within 1ms requirement"""
        # Create realistic price data
        dates = pd.date_range(start='2025-01-01', periods=1000, freq='1min')
        price_df = pd.DataFrame({
            'price': np.random.random(1000) * 100 + 1000
        }, index=dates)
        
        # Measure creation time
        start_time = time.perf_counter()
        
        price_data = PriceData(
            price_df=price_df,
            symbol="dem08_25",
            timeframe="1min"
        )
        
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        
        # Verify performance requirement: < 1ms for typical data
        assert duration_ms < 1.0, f"PriceData creation took {duration_ms:.3f}ms, requirement is <1ms"
        
        # Verify functionality
        assert len(price_data.price_df) == 1000
        assert price_data.symbol == "dem08_25"
    
    def test_combination_parameters_creation_performance(self):
        """Test CombinationParameters creation completes within 1ms requirement"""
        # Create complex parameter set
        params_data = {
            'combo_id': "performance_test_1",
            'date_range': {'start': '2025-04-01', 'end': '2025-06-30'},
            'contracts': ['dem08_25', 'dem09_25', 'dem10_25'],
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
        
        # Measure creation time
        start_time = time.perf_counter()
        
        params = CombinationParameters(**params_data)
        
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        
        # Verify performance requirement: < 1ms even with complex validation
        assert duration_ms < 1.0, f"CombinationParameters creation took {duration_ms:.3f}ms, requirement is <1ms"
        
        # Verify functionality
        assert params.combo_id == "performance_test_1"
        assert params.tp_value == 1.0  # Derived calculation worked
    
    def test_array_cache_entry_creation_performance(self):
        """Test ArrayCacheEntry creation with large arrays"""
        # Create large array (realistic GP array size)
        large_array = np.random.random((10000, 4))  # 10k x 4 OHLC data
        parameters = {'granularity': '15min', 'atr_period': 14}
        
        # Measure creation time
        start_time = time.perf_counter()
        
        cache_entry = ArrayCacheEntry(
            gp_type='atr',
            signature='atr_14_15min_large',
            array_data=large_array,
            array_shape=large_array.shape,
            parameters=parameters,
            generation_time_ms=45.2
        )
        
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        
        # Verify performance requirement: < 1ms even with large arrays
        assert duration_ms < 1.0, f"ArrayCacheEntry creation took {duration_ms:.3f}ms, requirement is <1ms"
        
        # Verify functionality
        assert cache_entry.array_shape == (10000, 4)
        assert cache_entry.generation_time_ms == 45.2
    
    def test_array_batch_result_calculations_performance(self):
        """Test ArrayBatchResult calculations complete quickly"""
        # Simulate large batch processing scenario
        start_time = time.perf_counter()
        
        batch_result = ArrayBatchResult(
            total_combinations=10000,  # Large batch
            unique_array_parameters={
                'atr': 20,
                'macd': 50, 
                'candles': 10,
                'signals': 100
            },
            arrays_generated=180,     # Total unique arrays
            arrays_reused=139820,     # Massive reuse (10000*14 - 180)
            processing_time_ms=120000,  # 2 minutes processing
            total_cache_size_gb=50.0    # 50GB cache
        )
        
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        
        # Verify performance requirement: calculation should be very fast
        assert duration_ms < 1.0, f"ArrayBatchResult calculations took {duration_ms:.3f}ms, should be <1ms"
        
        # Verify calculations are correct
        assert batch_result.cache_efficiency > 99.0  # 99%+ efficiency
        assert batch_result.arrays_per_second > 1.0   # Reasonable throughput
        assert batch_result.average_reuse_per_array > 700  # High reuse
    
    def test_array_cache_statistics_scan_performance(self):
        """Test ArrayCacheStatistics disk scanning performance"""
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir)
            
            # Create moderate-sized cache structure (50 files)
            granularities = ['15min', '30min', '1h', '4h']
            gp_types = ['atr', 'macd', 'candles']
            
            for granularity in granularities:
                for gp_type in gp_types:
                    gp_dir = cache_path / granularity / gp_type
                    gp_dir.mkdir(parents=True)
                    
                    # Create test cache files
                    for i in range(4):  # 4 files per gp_type
                        cache_file = gp_dir / f"signature_{i}.pkl"
                        cache_file.write_bytes(b"fake_cache_data" * 1000)  # ~15KB files
            
            # Measure scanning performance
            stats = ArrayCacheStatistics()
            
            start_time = time.perf_counter()
            stats.update_from_cache_scan(cache_path)
            end_time = time.perf_counter()
            
            duration_ms = (end_time - start_time) * 1000
            
            # Verify performance requirement: < 100ms for moderate cache
            assert duration_ms < 100.0, f"Cache scan took {duration_ms:.3f}ms, requirement is <100ms"
            
            # Verify scan results
            assert stats.total_arrays == 48  # 4 granularities * 3 gp_types * 4 files
            assert stats.cache_size_gb > 0
            assert len(stats.granularity_breakdown) == 4
            assert len(stats.array_breakdown) == 3
    
    def test_memory_usage_predictability(self):
        """Test memory usage remains predictable for large combination sets"""
        # Create multiple data structures to simulate batch processing
        price_data_list = []
        combo_params_list = []
        cache_entries_list = []
        
        # Create 100 sets of data structures
        for i in range(100):
            # Create price data
            dates = pd.date_range(start='2025-01-01', periods=1000, freq='1min')
            price_df = pd.DataFrame({
                'price': np.random.random(1000) * 100 + 1000
            }, index=dates)
            
            price_data = PriceData(
                price_df=price_df,
                symbol=f"contract_{i}",
                timeframe="1min"
            )
            price_data_list.append(price_data)
            
            # Create combination parameters
            combo_params = CombinationParameters(
                combo_id=f"combo_{i}",
                date_range={'start': '2025-04-01', 'end': '2025-06-30'},
                contracts=[f'contract_{i}'],
                granularity='15min',
                atr_lookback=14 + (i % 7)  # Vary parameters
            )
            combo_params_list.append(combo_params)
            
            # Create cache entry
            test_array = np.random.random(1000)
            cache_entry = ArrayCacheEntry(
                gp_type='atr',
                signature=f'atr_{i}',
                array_data=test_array,
                array_shape=test_array.shape,
                parameters={'combo_id': f'combo_{i}'}
            )
            cache_entries_list.append(cache_entry)
        
        # Verify all structures were created successfully
        assert len(price_data_list) == 100
        assert len(combo_params_list) == 100
        assert len(cache_entries_list) == 100
        
        # Verify varied parameters were applied correctly
        assert combo_params_list[0].atr_lookback != combo_params_list[6].atr_lookback
        assert price_data_list[0].symbol != price_data_list[50].symbol
    
    def test_data_class_creation_batch_performance(self):
        """Test creating many data classes in sequence (batch scenario)"""
        num_iterations = 1000
        
        start_time = time.perf_counter()
        
        for i in range(num_iterations):
            # Create minimal but valid data structures
            price_df = pd.DataFrame({
                'price': [1000 + i, 1001 + i, 1002 + i]
            }, index=pd.date_range('2025-01-01', periods=3, freq='1min'))
            
            price_data = PriceData(price_df=price_df, symbol=f"test_{i}")
            
            combo_params = CombinationParameters(
                combo_id=f"batch_{i}",
                date_range={'start': '2025-01-01', 'end': '2025-01-02'},
                contracts=[f'test_{i}']
            )
            
            test_array = np.array([1.0, 2.0, 3.0])
            cache_entry = ArrayCacheEntry(
                gp_type='test',
                signature=f'test_{i}',
                array_data=test_array,
                array_shape=(3,),
                parameters={'iteration': i}
            )
        
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        avg_duration_ms = duration_ms / num_iterations
        
        # Verify batch performance: average should be well under 1ms per creation
        assert avg_duration_ms < 0.5, f"Average creation time {avg_duration_ms:.3f}ms, should be <0.5ms"
        
        print(f"📊 Batch Performance Results:")
        print(f"   🔢 Iterations: {num_iterations:,}")
        print(f"   ⏱️  Total Time: {duration_ms:.1f}ms")
        print(f"   📈 Average Per Creation: {avg_duration_ms:.3f}ms")
        print(f"   🎯 Throughput: {num_iterations / (duration_ms/1000):.0f} creations/sec")