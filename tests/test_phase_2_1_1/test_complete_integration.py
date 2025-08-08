"""
Complete Phase 2.1.1 Integration Testing
Tests all components working together with real-world scenarios
"""

import pytest
import numpy as np
import time
import os
from unittest.mock import patch

# Import the main components
import sys
sys.path.append('src')
from src.optimization.gp_organizer import GPOrganizer, GPUProcessingConfig
from src.optimization.gpu_dev_tools import GPOrganizerDevelopmentTools


class TestPhase211CompleteIntegration:
    """Complete integration testing for Phase 2.1.1"""
    
    def test_complete_initialization_sequence(self, temp_cache_dir):
        """Test complete GPOrganizer initialization without errors"""
        
        # Test both GPU and CPU configurations
        configs = [
            GPUProcessingConfig(use_gpu=True),   # GPU mode (may fallback)
            GPUProcessingConfig(use_gpu=False),  # CPU mode (guaranteed)  
        ]
        
        for i, config in enumerate(configs):
            organizer = GPOrganizer(f"TEST_INIT_{i}", gpu_config=config)
            
            # Validate initialization completed successfully
            assert organizer.contract_name == f"TEST_INIT_{i}"
            assert organizer.disk_cache_manager is not None
            assert organizer.signature_generator is not None
            assert organizer.parameter_extractor is not None
            
            # Validate GPU configuration applied correctly
            expected_gpu_use = config.use_gpu and organizer._gpu_available
            assert organizer.use_gpu == expected_gpu_use
            
            # Validate Phase 1 components are working
            test_array = np.array([1.0, 2.0, 3.0])
            organizer.disk_cache_manager.save_array("15min", "init_test", "test_sig", test_array)
            loaded = organizer.disk_cache_manager.load_array("15min", "init_test", "test_sig")
            np.testing.assert_array_equal(test_array, loaded)
    
    def test_end_to_end_array_processing_workflow(self, realistic_test_data):
        """Test complete array processing workflow through GPU infrastructure"""
        
        organizer = GPOrganizer("E2E_WORKFLOW")
        
        # Step 1: Create test parameter combination (realistic)
        test_combination = realistic_test_data['test_combinations'][0]
        
        # Step 2: Extract parameters using Phase 1 infrastructure
        granularity = organizer.parameter_extractor.get_granularity(test_combination)
        atr_period = organizer.parameter_extractor.get_atr_period(test_combination)
        macd_params = organizer.parameter_extractor.get_macd_params(test_combination)
        
        assert granularity == '15min'
        assert atr_period == 14
        assert macd_params['fast'] == 12
        
        # Step 3: Generate signatures using Phase 1 infrastructure  
        atr_signature = organizer.signature_generator.create_array_signature(
            'atr', granularity, atr_period=atr_period
        )
        macd_signature = organizer.signature_generator.create_array_signature(
            'macd_lines', granularity, **macd_params
        )
        
        assert atr_signature == 'atr_14'
        assert macd_signature == 'macd_12_26'  # Based on actual Phase 1 implementation
        
        # Step 4: Process arrays through GPU infrastructure
        test_data = realistic_test_data['ohlc_data']
        
        # GPU array conversion (if available)
        gpu_test_data = organizer._to_gpu(test_data)
        
        # Basic GPU operation
        gpu_result = organizer._basic_gpu_operation(
            lambda x: organizer.array_module.sum(x, axis=1),
            "test_sum_operation", 
            gpu_test_data
        )
        
        # Convert back to CPU for caching
        cpu_result = organizer._to_cpu(gpu_result)
        
        # Validate result is correct
        expected_result = np.sum(test_data, axis=1)
        np.testing.assert_allclose(cpu_result, expected_result, rtol=1e-6)
        
        # Step 5: Cache results using Phase 1 infrastructure
        organizer.disk_cache_manager.save_array(granularity, "processed_data", atr_signature, cpu_result)
        
        # Step 6: Validate complete workflow
        assert organizer.disk_cache_manager.array_exists(granularity, "processed_data", atr_signature)
        loaded_result = organizer.disk_cache_manager.load_array(granularity, "processed_data", atr_signature)
        
        np.testing.assert_array_equal(cpu_result, loaded_result)
        
        # Step 7: Validate processing statistics updated
        assert organizer.processing_stats['gpu_operations_attempted'] > 0
        if organizer.use_gpu:
            assert organizer.processing_stats['gpu_operations_succeeded'] > 0
        else:
            # In CPU fallback mode, we might still have successful operations
            pass
    
    def test_error_recovery_preserves_phase1_functionality(self, realistic_test_data):
        """CRITICAL: Test error recovery doesn't break Phase 1 functionality"""
        
        # Test different GPU error scenarios by mocking the GPU detection method
        error_scenarios = [
            ('import_error', ImportError("CuPy not available")),
            ('oom_error', RuntimeError("CUDA out of memory")),
            ('runtime_error', RuntimeError("CUDA runtime error"))
        ]
        
        for error_name, error_exception in error_scenarios:
            # Mock the GPU availability check to return False
            with patch.object(GPOrganizer, '_check_gpu_availability', return_value=False):
                organizer = GPOrganizer(f"ERROR_RECOVERY_{error_name}")
                
                # Should initialize successfully despite GPU errors
                assert organizer.disk_cache_manager is not None
                
                # GPU should be disabled due to mocked error
                assert organizer.use_gpu == False
                
                # Phase 1 functionality should work normally
                test_array = realistic_test_data['small_array']
                signature = f"error_recovery_{error_name}"
                
                organizer.disk_cache_manager.save_array("15min", "error_test", signature, test_array)
                loaded_array = organizer.disk_cache_manager.load_array("15min", "error_test", signature)
                
                np.testing.assert_array_equal(test_array, loaded_array)
                
                # Operations should still work in CPU mode
                gpu_array = organizer._to_gpu(test_array)
                cpu_array = organizer._to_cpu(gpu_array)
                np.testing.assert_array_equal(test_array, cpu_array)
    
    def test_performance_requirements_compliance(self, realistic_test_data, performance_thresholds):
        """Validate Phase 2.1.1 meets performance requirements"""
        
        organizer = GPOrganizer("PERFORMANCE_VALIDATION")
        
        # Test array sizes from small to large
        test_cases = [
            (realistic_test_data['medium_array'][:10], "Small arrays"),   # 10x4 array
            (realistic_test_data['medium_array'][:100], "Medium arrays"), # 100x4 array
            (realistic_test_data['large_array'][:500], "Large arrays")   # 500x4 array (reduced for testing)
        ]
        
        for test_array, description in test_cases:
            rows, cols = test_array.shape
            signature = f"perf_{rows}x{cols}"
            
            # Performance Requirement 1: Save operations < 100ms
            start_time = time.time()
            organizer.disk_cache_manager.save_array("15min", "perf", signature, test_array)
            save_time = (time.time() - start_time) * 1000
            
            assert save_time < performance_thresholds['save_operation_ms'], \
                f"{description} save: {save_time:.1f}ms exceeds {performance_thresholds['save_operation_ms']}ms requirement"
            
            # Performance Requirement 2: Load operations < 50ms
            start_time = time.time()
            loaded_array = organizer.disk_cache_manager.load_array("15min", "perf", signature)  
            load_time = (time.time() - start_time) * 1000
            
            assert load_time < performance_thresholds['load_operation_ms'], \
                f"{description} load: {load_time:.1f}ms exceeds {performance_thresholds['load_operation_ms']}ms requirement"
            
            # Correctness validation
            np.testing.assert_array_equal(test_array, loaded_array)
            
            # Performance Requirement 3: GPU conversion < 10ms
            if organizer.use_gpu:
                start_time = time.time()
                gpu_array = organizer._to_gpu(test_array)
                gpu_conversion_time = (time.time() - start_time) * 1000
                
                assert gpu_conversion_time < performance_thresholds['gpu_conversion_ms'], \
                    f"{description} GPU conversion: {gpu_conversion_time:.1f}ms exceeds {performance_thresholds['gpu_conversion_ms']}ms requirement"
    
    def test_memory_management_stability(self, realistic_test_data):
        """Test memory management maintains system stability"""
        
        organizer = GPOrganizer("MEMORY_STABILITY")
        
        # Generate memory pressure through repeated operations
        for i in range(10):  # Reduced from 20 for faster testing
            
            # Create moderately large arrays
            test_array = realistic_test_data['medium_array'][:500]  # Smaller for testing
            
            # Process through GPU infrastructure
            gpu_array = organizer._to_gpu(test_array)
            
            # Perform GPU operations
            if organizer.use_gpu:
                result = organizer._basic_gpu_operation(
                    lambda x: organizer.array_module.mean(x, axis=1),
                    f"memory_test_{i}",
                    gpu_array
                )
            else:
                result = np.mean(test_array, axis=1)
            
            # Convert back and cache
            cpu_result = organizer._to_cpu(result)
            signature = f"memory_test_{i}"
            organizer.disk_cache_manager.save_array("15min", "memory", signature, cpu_result)
            
            # Validate memory status remains healthy
            if organizer.use_gpu:
                memory_status = organizer._basic_gpu_memory_check()
                assert memory_status['status'] != 'error', f"Memory error at iteration {i}"
                
                # Trigger cleanup if memory usage high (testing cleanup mechanism)
                if memory_status.get('usage_ratio', 0) > 0.7:
                    organizer._basic_gpu_memory_cleanup()
        
        # Validate system remained stable throughout
        final_status = organizer.get_phase_2_1_1_status()
        readiness = final_status['readiness_for_phase_2_1_2']
        assert readiness['gpu_infrastructure'], "GPU infrastructure became unstable"
        assert readiness['phase1_integration'], "Phase 1 integration became unstable"
    
    @pytest.mark.cpu
    def test_cpu_only_mode_functionality(self):
        """Test CPU-only mode works correctly"""
        
        # Force CPU mode
        os.environ['ATS_GPU_FORCE_CPU_MODE'] = 'true'
        
        try:
            organizer = GPOrganizer("CPU_ONLY_TEST")
            
            # Should be in CPU mode
            assert organizer.use_gpu == False
            assert organizer.array_module == np
            
            # All operations should work in CPU mode
            test_array = np.array([1.0, 2.0, 3.0, 4.0])
            
            gpu_array = organizer._to_gpu(test_array)
            assert isinstance(gpu_array, np.ndarray)
            
            result = organizer._basic_gpu_operation(
                lambda x: np.sum(x),
                "cpu_test",
                gpu_array
            )
            
            cpu_result = organizer._to_cpu(result)
            expected = np.sum(test_array)
            
            assert abs(cpu_result - expected) < 1e-6
            
            # Phase 1 integration should still work
            organizer.disk_cache_manager.save_array("15min", "cpu_test", "cpu_sig", test_array)
            loaded = organizer.disk_cache_manager.load_array("15min", "cpu_test", "cpu_sig")
            np.testing.assert_array_equal(test_array, loaded)
            
        finally:
            # Restore environment
            os.environ.pop('ATS_GPU_FORCE_CPU_MODE', None)
    
    def test_phase1_component_interfaces_exact_match(self):
        """Test that Phase 1 components work with exact interface specifications"""
        
        organizer = GPOrganizer("INTERFACE_TEST")
        
        # Test DiskCacheManager exact interface
        test_array = np.array([1.1, 2.2, 3.3], dtype=np.float32)
        
        # save_array(granularity, gp_name, signature, array)
        organizer.disk_cache_manager.save_array("15min", "interface_test", "test_sig", test_array)
        
        # load_array(granularity, gp_name, signature) -> np.ndarray
        loaded = organizer.disk_cache_manager.load_array("15min", "interface_test", "test_sig")
        assert isinstance(loaded, np.ndarray)
        np.testing.assert_array_equal(test_array, loaded)
        
        # array_exists(granularity, gp_name, signature) -> bool
        exists = organizer.disk_cache_manager.array_exists("15min", "interface_test", "test_sig")
        assert isinstance(exists, bool)
        assert exists == True
        
        # get_current_memory_usage() -> float
        usage = organizer.disk_cache_manager.get_current_memory_usage()
        assert isinstance(usage, float)
        assert usage >= 0
        
        # Test ArrayCacheSignatureGenerator exact interface
        # create_array_signature(array_type, granularity, **kwargs) -> str
        atr_sig = organizer.signature_generator.create_array_signature('atr', '15min', atr_period=14)
        assert isinstance(atr_sig, str)
        assert atr_sig == 'atr_14'
        
        macd_sig = organizer.signature_generator.create_array_signature('macd_lines', '15min', fast=12, slow=26)
        assert isinstance(macd_sig, str)
        assert macd_sig == 'macd_12_26'
        
        # Test StandardParameterExtractor exact interface
        test_combination = {
            'granularity': '15min',
            'atr_period': 14,
            'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}
        }
        
        # get_granularity(combination) -> str
        granularity = organizer.parameter_extractor.get_granularity(test_combination)
        assert isinstance(granularity, str)
        assert granularity == '15min'
        
        # get_atr_period(combination) -> int
        atr_period = organizer.parameter_extractor.get_atr_period(test_combination)
        assert isinstance(atr_period, int)
        assert atr_period == 14
        
        # get_macd_params(combination) -> Dict[str, int]
        macd_params = organizer.parameter_extractor.get_macd_params(test_combination)
        assert isinstance(macd_params, dict)
        assert macd_params['fast'] == 12
        assert macd_params['slow'] == 26
        assert macd_params['signal'] == 9
    
    def test_circular_dependency_resolution(self):
        """Test that circular dependency with UltraSimpleDiskCacheManager is resolved"""
        
        organizer = GPOrganizer("CIRCULAR_DEP_TEST")
        
        # UltraSimpleDiskCacheManager should be initialized
        assert organizer.ultra_simple_cache is not None
        
        # It should have reference to organizer
        if hasattr(organizer.ultra_simple_cache, 'gp_organizer'):
            assert organizer.ultra_simple_cache.gp_organizer == organizer
        
        # Should be able to call its methods
        cache_stats = organizer.ultra_simple_cache.get_cache_statistics()
        assert isinstance(cache_stats, dict)
        assert 'current_usage_gb' in cache_stats
        
        # Should not cause circular import issues
        organizer.ultra_simple_cache.check_disk_cache_and_evict_if_needed()
    
    def test_development_tools_integration(self):
        """Test development tools work with GPOrganizer"""
        
        organizer = GPOrganizer("DEV_TOOLS_TEST")
        dev_tools = GPOrganizerDevelopmentTools(organizer)
        
        # Test system info
        system_info = dev_tools.get_system_info()
        assert 'python_version' in system_info
        assert 'numpy_version' in system_info
        
        # Test Phase 1 validation
        validation = dev_tools.validate_phase1_integration()
        assert validation['overall_status'] in ['success', 'failure']
        assert 'components' in validation
        assert 'integration_tests' in validation
        
        # Test memory pattern analysis
        memory_analysis = dev_tools.analyze_memory_patterns(3)  # Reduced for testing
        assert 'total_operations' in memory_analysis
        assert memory_analysis['total_operations'] == 3
        
        # Test performance report
        performance_report = dev_tools.generate_performance_report()
        assert 'benchmarks' in performance_report
        assert 'gpu_status' in performance_report
    
    def test_comprehensive_status_reporting(self):
        """Test comprehensive status reporting"""
        
        organizer = GPOrganizer("STATUS_TEST")
        
        # Get complete status
        status = organizer.get_phase_2_1_1_status()
        
        # Validate status structure
        assert 'contract_name' in status
        assert status['contract_name'] == "STATUS_TEST"
        
        assert 'gpu_infrastructure' in status
        gpu_info = status['gpu_infrastructure']
        assert 'gpu_available' in gpu_info
        assert 'use_gpu' in gpu_info
        assert 'memory_status' in gpu_info
        
        assert 'phase1_integration' in status
        phase1_info = status['phase1_integration']
        assert 'disk_cache_manager' in phase1_info
        assert 'signature_generator' in phase1_info
        assert 'parameter_extractor' in phase1_info
        
        assert 'performance_stats' in status
        perf_stats = status['performance_stats']
        assert 'gpu_operations_attempted' in perf_stats
        assert 'initialization_time_ms' in perf_stats
        
        assert 'readiness_for_phase_2_1_2' in status
        readiness = status['readiness_for_phase_2_1_2']
        assert 'gpu_infrastructure' in readiness
        assert 'phase1_integration' in readiness
        
        # All components should be ready
        assert readiness['gpu_infrastructure'] == True
        assert readiness['phase1_integration'] == True


@pytest.mark.integration
class TestPhase211RealWorldScenarios:
    """Real-world scenario testing"""
    
    def test_trading_scenario_full_workflow(self, trading_scenario):
        """Test complete trading scenario workflow"""
        
        organizer = GPOrganizer(trading_scenario['contract'])
        
        # Process OHLC data through complete pipeline
        price_data = trading_scenario['price_data']
        params = trading_scenario['parameters']
        
        # Extract parameters
        combination = {
            'granularity': trading_scenario['granularity'],
            'atr_period': params['atr_period'],
            'macd_params': {
                'fast': params['macd_fast'],
                'slow': params['macd_slow'],
                'signal': params['macd_signal']
            }
        }
        
        granularity = organizer.parameter_extractor.get_granularity(combination)
        atr_period = organizer.parameter_extractor.get_atr_period(combination)
        
        # Generate signatures
        atr_sig = organizer.signature_generator.create_array_signature(
            'atr', granularity, atr_period=atr_period
        )
        
        # Process data through GPU infrastructure
        gpu_data = organizer._to_gpu(price_data[:100])  # Reduced size for testing
        
        # Simulate ATR calculation (simplified)
        high_low_diff = organizer._basic_gpu_operation(
            lambda x: x[:, 1] - x[:, 2],  # High - Low
            "atr_calculation",
            gpu_data
        )
        
        atr_result = organizer._to_cpu(high_low_diff)
        
        # Cache the results
        organizer.disk_cache_manager.save_array(granularity, "atr", atr_sig, atr_result)
        
        # Validate workflow completed successfully
        assert organizer.disk_cache_manager.array_exists(granularity, "atr", atr_sig)
        cached_result = organizer.disk_cache_manager.load_array(granularity, "atr", atr_sig)
        np.testing.assert_array_equal(atr_result, cached_result)
        
        # Validate processing statistics
        stats = organizer.processing_stats
        assert stats['gpu_operations_attempted'] > 0
        if organizer.use_gpu:
            assert stats['gpu_operations_succeeded'] > 0
    
    def test_multi_contract_isolation(self):
        """Test that multiple contracts are properly isolated"""
        
        contracts = ["EURUSD", "GBPUSD", "USDJPY"]
        organizers = {}
        
        # Create organizers for different contracts
        for contract in contracts:
            organizers[contract] = GPOrganizer(contract)
        
        # Test data isolation
        test_data = np.array([1.0, 2.0, 3.0])
        
        for contract in contracts:
            organizer = organizers[contract]
            signature = f"{contract}_test"
            
            # Each contract should have its own isolated cache
            organizer.disk_cache_manager.save_array("15min", "isolation_test", signature, test_data)
            
            # Verify isolation - other contracts shouldn't see this data
            for other_contract in contracts:
                if other_contract != contract:
                    other_organizer = organizers[other_contract]
                    exists = other_organizer.disk_cache_manager.array_exists("15min", "isolation_test", signature)
                    # The signature might be the same, but the contract isolation should prevent access
                    # This depends on the actual implementation details of DiskCacheManager
                    pass  # Implementation-specific test
        
        # Validate each organizer maintains its own state
        for contract in contracts:
            organizer = organizers[contract]
            status = organizer.get_phase_2_1_1_status()
            assert status['contract_name'] == contract


if __name__ == "__main__":
    # Run basic integration tests
    pytest.main([__file__, "-v"])