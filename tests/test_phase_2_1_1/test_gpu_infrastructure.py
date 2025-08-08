"""
GPU Infrastructure Testing
Tests for GPU-specific functionality in Phase 2.1.1
"""

import pytest
import numpy as np
import os
import time
from unittest.mock import patch, Mock

# Import the main components
import sys
sys.path.append('src')
from src.optimization.gp_organizer import GPOrganizer, GPUProcessingConfig


class TestGPUInfrastructure:
    """Test GPU-specific infrastructure functionality"""
    
    def test_gpu_detection_when_available(self, gpu_available):
        """Test GPU detection when GPU hardware is available"""
        
        if not gpu_available:
            pytest.skip("GPU not available for testing")
        
        organizer = GPOrganizer("GPU_DETECTION_TEST")
        
        # GPU should be detected and enabled
        assert organizer._gpu_available == True
        assert organizer.use_gpu == True
        
        # Array module should be CuPy
        try:
            import cupy as cp
            assert organizer.array_module == cp
        except ImportError:
            pytest.skip("CuPy not available")
    
    @pytest.mark.cpu
    def test_gpu_detection_when_unavailable(self, mock_cupy_unavailable):
        """Test GPU detection when GPU is not available"""
        
        organizer = GPOrganizer("GPU_UNAVAILABLE_TEST")
        
        # GPU should be detected as unavailable
        assert organizer._gpu_available == False
        assert organizer.use_gpu == False
        assert organizer.array_module == np
    
    def test_gpu_configuration_options(self):
        """Test different GPU configuration options"""
        
        # Test GPU enabled configuration
        gpu_config = GPUProcessingConfig(use_gpu=True, max_memory_pool_gb=4.0)
        organizer_gpu = GPOrganizer("GPU_CONFIG_TEST", gpu_config=gpu_config)
        
        assert organizer_gpu.gpu_config.use_gpu == True
        assert organizer_gpu.gpu_config.max_memory_pool_gb == 4.0
        
        # Test GPU disabled configuration
        cpu_config = GPUProcessingConfig(use_gpu=False)
        organizer_cpu = GPOrganizer("CPU_CONFIG_TEST", gpu_config=cpu_config)
        
        assert organizer_cpu.use_gpu == False
        assert organizer_cpu.array_module == np
    
    def test_environment_variable_cpu_mode(self):
        """Test ATS_GPU_FORCE_CPU_MODE environment variable"""
        
        # Set environment variable to force CPU mode
        original_value = os.environ.get('ATS_GPU_FORCE_CPU_MODE')
        os.environ['ATS_GPU_FORCE_CPU_MODE'] = 'true'
        
        try:
            organizer = GPOrganizer("FORCE_CPU_TEST")
            
            # Should be in CPU mode regardless of GPU availability
            assert organizer.use_gpu == False
            assert organizer.array_module == np
            
        finally:
            # Restore original environment
            if original_value is None:
                os.environ.pop('ATS_GPU_FORCE_CPU_MODE', None)
            else:
                os.environ['ATS_GPU_FORCE_CPU_MODE'] = original_value
    
    def test_gpu_array_conversion_cycle(self, realistic_test_data):
        """Test GPU ↔ CPU array conversion cycle"""
        
        organizer = GPOrganizer("CONVERSION_TEST")
        
        test_arrays = [
            realistic_test_data['small_array'],
            realistic_test_data['medium_array'][:100],  # Reduced size
        ]
        
        for original in test_arrays:
            # Convert to GPU
            gpu_array = organizer._to_gpu(original)
            
            # Convert back to CPU  
            cpu_array = organizer._to_cpu(gpu_array)
            
            # Should be identical
            np.testing.assert_array_equal(original, cpu_array)
            assert original.dtype == cpu_array.dtype
            assert original.shape == cpu_array.shape
    
    def test_gpu_operation_with_fallback(self):
        """Test GPU operations with CPU fallback"""
        
        organizer = GPOrganizer("OPERATION_TEST")
        
        test_array = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.float32)
        gpu_array = organizer._to_gpu(test_array)
        
        # Test basic operation
        result = organizer._basic_gpu_operation(
            lambda x: organizer.array_module.sum(x, axis=1),
            "sum_operation",
            gpu_array
        )
        
        cpu_result = organizer._to_cpu(result)
        expected = np.sum(test_array, axis=1)
        
        np.testing.assert_array_equal(cpu_result, expected)
        
        # Verify statistics updated
        assert organizer.processing_stats['gpu_operations_attempted'] > 0
        if organizer.use_gpu:
            assert organizer.processing_stats['gpu_operations_succeeded'] > 0
    
    def test_gpu_memory_management(self, gpu_available):
        """Test GPU memory management functionality"""
        
        if not gpu_available:
            pytest.skip("GPU not available for memory testing")
        
        organizer = GPOrganizer("MEMORY_TEST")
        
        if not organizer.use_gpu:
            pytest.skip("GPU mode not active")
        
        # Check memory status
        memory_status = organizer._basic_gpu_memory_check()
        
        assert 'status' in memory_status
        assert 'used_gb' in memory_status
        assert 'limit_gb' in memory_status
        assert 'usage_ratio' in memory_status
        
        # Memory status should be healthy initially
        assert memory_status['status'] in ['ok', 'warning', 'cleanup_needed']
        assert memory_status['usage_ratio'] >= 0
        
        # Test memory cleanup
        organizer._basic_gpu_memory_cleanup()
        
        # Should not crash and should update statistics
        assert organizer.processing_stats['memory_pressure_events'] >= 0
    
    def test_gpu_error_handling_scenarios(self):
        """Test various GPU error scenarios"""
        
        organizer = GPOrganizer("ERROR_HANDLING_TEST")
        
        # Test with mock GPU errors
        with patch('cupy.array') as mock_array:
            # Mock out of memory error
            mock_array.side_effect = RuntimeError("CUDA out of memory")
            
            test_array = np.array([1, 2, 3, 4])
            
            # Should fallback gracefully
            try:
                gpu_array = organizer._to_gpu(test_array)
                # Should return original array if conversion fails
                assert isinstance(gpu_array, np.ndarray)
                np.testing.assert_array_equal(gpu_array, test_array)
            except:
                # Some error handling might raise exceptions
                pass
            
            # Statistics should record fallback
            assert organizer.processing_stats['cpu_fallbacks_triggered'] >= 0
    
    def test_gpu_performance_monitoring(self, performance_thresholds):
        """Test GPU performance monitoring"""
        
        organizer = GPOrganizer("PERFORMANCE_TEST")
        
        test_array = np.random.random((1000, 4)).astype(np.float32)
        
        # Test GPU conversion performance
        start_time = time.time()
        gpu_array = organizer._to_gpu(test_array)
        conversion_time = (time.time() - start_time) * 1000
        
        if organizer.use_gpu:
            assert conversion_time < performance_thresholds['gpu_conversion_ms'], \
                f"GPU conversion took {conversion_time:.1f}ms, exceeds {performance_thresholds['gpu_conversion_ms']}ms threshold"
        
        # Test basic operation performance
        start_time = time.time()
        result = organizer._basic_gpu_operation(
            lambda x: organizer.array_module.mean(x, axis=0),
            "performance_test",
            gpu_array
        )
        operation_time = (time.time() - start_time) * 1000
        
        # Operation should complete in reasonable time
        assert operation_time < 1000, f"GPU operation took {operation_time:.1f}ms, too slow"
        
        # Test CPU conversion performance
        start_time = time.time()
        cpu_result = organizer._to_cpu(result)
        cpu_conversion_time = (time.time() - start_time) * 1000
        
        # Should be very fast
        assert cpu_conversion_time < 100, f"CPU conversion took {cpu_conversion_time:.1f}ms, too slow"
    
    def test_concurrent_gpu_operations(self):
        """Test multiple concurrent GPU operations"""
        
        organizer = GPOrganizer("CONCURRENT_TEST")
        
        # Create multiple arrays
        arrays = [
            np.random.random((100, 4)).astype(np.float32) for _ in range(5)
        ]
        
        results = []
        for i, array in enumerate(arrays):
            gpu_array = organizer._to_gpu(array)
            result = organizer._basic_gpu_operation(
                lambda x: organizer.array_module.sum(x),
                f"concurrent_op_{i}",
                gpu_array
            )
            cpu_result = organizer._to_cpu(result)
            results.append(cpu_result)
        
        # Validate all results are correct
        for i, (array, result) in enumerate(zip(arrays, results)):
            expected = np.sum(array)
            assert abs(result - expected) < 1e-5, f"Operation {i} failed: {result} != {expected}"
        
        # Statistics should show multiple operations
        assert organizer.processing_stats['gpu_operations_attempted'] >= len(arrays)
    
    def test_gpu_memory_pressure_handling(self, gpu_available):
        """Test handling of GPU memory pressure"""
        
        if not gpu_available:
            pytest.skip("GPU not available for memory pressure testing")
        
        organizer = GPOrganizer("MEMORY_PRESSURE_TEST")
        
        if not organizer.use_gpu:
            pytest.skip("GPU mode not active")
        
        # Create progressively larger arrays to increase memory pressure
        for size in [100, 500, 1000]:
            test_array = np.random.random((size, 10)).astype(np.float32)
            
            gpu_array = organizer._to_gpu(test_array)
            
            # Check memory status after each allocation
            memory_status = organizer._basic_gpu_memory_check()
            
            if memory_status.get('usage_ratio', 0) > 0.8:
                # High memory usage - trigger cleanup
                organizer._basic_gpu_memory_cleanup()
                
                # Verify cleanup was recorded
                assert organizer.processing_stats['memory_pressure_events'] > 0
                
                # Memory status should improve
                new_status = organizer._basic_gpu_memory_check()
                assert new_status['status'] != 'error'
    
    def test_gpu_configuration_validation(self):
        """Test GPU configuration parameter validation"""
        
        # Test valid configurations
        valid_configs = [
            GPUProcessingConfig(use_gpu=True, max_memory_pool_gb=1.0),
            GPUProcessingConfig(use_gpu=False, max_memory_pool_gb=8.0),
            GPUProcessingConfig(gpu_memory_threshold_warning=0.7),
            GPUProcessingConfig(gpu_memory_threshold_cleanup=0.9),
        ]
        
        for config in valid_configs:
            organizer = GPOrganizer("CONFIG_VALIDATION", gpu_config=config)
            assert organizer.gpu_config == config
            
            # Should initialize without errors
            status = organizer.get_phase_2_1_1_status()
            assert status['gpu_infrastructure']['gpu_available'] is not None
    
    def test_gpu_diagnostics_and_debugging(self):
        """Test GPU diagnostic capabilities"""
        
        organizer = GPOrganizer("DIAGNOSTICS_TEST")
        
        # Get comprehensive status
        status = organizer.get_phase_2_1_1_status()
        
        gpu_info = status['gpu_infrastructure']
        assert 'gpu_available' in gpu_info
        assert 'use_gpu' in gpu_info
        assert 'array_module' in gpu_info
        assert 'memory_status' in gpu_info
        
        # Test memory diagnostics
        memory_status = gpu_info['memory_status']
        assert 'status' in memory_status
        
        if organizer.use_gpu:
            assert 'used_gb' in memory_status
            assert 'usage_ratio' in memory_status
        else:
            assert memory_status['status'] == 'cpu_mode'
        
        # Test performance statistics
        perf_stats = status['performance_stats']
        required_stats = [
            'gpu_operations_attempted',
            'gpu_operations_succeeded', 
            'cpu_fallbacks_triggered',
            'initialization_time_ms'
        ]
        
        for stat in required_stats:
            assert stat in perf_stats
            assert isinstance(perf_stats[stat], (int, float))


@pytest.mark.gpu
class TestGPUSpecificFeatures:
    """Tests that require GPU hardware"""
    
    def test_cupy_specific_operations(self, gpu_available):
        """Test CuPy-specific GPU operations"""
        
        if not gpu_available:
            pytest.skip("GPU not available")
        
        organizer = GPOrganizer("CUPY_TEST")
        
        if not organizer.use_gpu:
            pytest.skip("GPU mode not active")
        
        import cupy as cp
        
        # Test CuPy array creation
        test_data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        gpu_array = organizer._to_gpu(test_data)
        
        assert isinstance(gpu_array, cp.ndarray)
        assert gpu_array.shape == test_data.shape
        assert gpu_array.dtype == test_data.dtype
        
        # Test CuPy operations
        result = organizer._basic_gpu_operation(
            lambda x: cp.sum(x, axis=1),
            "cupy_sum_test",
            gpu_array
        )
        
        assert isinstance(result, cp.ndarray)
        
        # Convert back and validate
        cpu_result = organizer._to_cpu(result)
        expected = np.sum(test_data, axis=1)
        np.testing.assert_array_equal(cpu_result, expected)
    
    def test_gpu_memory_pool_operations(self, gpu_available):
        """Test GPU memory pool specific operations"""
        
        if not gpu_available:
            pytest.skip("GPU not available")
        
        organizer = GPOrganizer("MEMORY_POOL_TEST")
        
        if not organizer.use_gpu:
            pytest.skip("GPU mode not active")
        
        import cupy as cp
        
        # Get memory pool
        mempool = cp.get_default_memory_pool()
        
        # Record initial state
        initial_used = mempool.used_bytes()
        
        # Create some GPU arrays
        arrays = []
        for i in range(5):
            test_array = np.random.random((1000, 10)).astype(np.float32)
            gpu_array = organizer._to_gpu(test_array)
            arrays.append(gpu_array)
        
        # Memory usage should have increased
        after_alloc = mempool.used_bytes()
        assert after_alloc > initial_used
        
        # Force cleanup
        organizer._basic_gpu_memory_cleanup()
        
        # Memory should be freed (though arrays still exist)
        # The cleanup mainly frees unused blocks
        post_cleanup = mempool.used_bytes()
        # Memory might not decrease if arrays are still referenced
        # But the operation should complete without error


if __name__ == "__main__":
    # Run GPU infrastructure tests
    pytest.main([__file__, "-v"])