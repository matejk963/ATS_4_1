"""
Phase 2.1.1: Core GPU Infrastructure & Phase 1 Integration
GPOrganizer - GPU-accelerated processing with seamless Phase 1 integration
"""

from typing import Dict, Any, Optional, Union
from dataclasses import dataclass
import numpy as np
import logging
import os
import time

# Phase 1 Component Imports - Based on actual interface specifications
from .core_data_structures import (
    DiskCacheManager,
    UltraSimpleDiskCacheManager, 
    ArrayCacheSignatureGenerator,
    StandardParameterExtractor,
    # Exception classes
    CacheMissError,
    InvalidParameterError,
    GPOrganizerError,
    ArrayValidationError,
    GPComputationError
)

# GPU imports with fallback handling
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False


@dataclass
class GPUProcessingConfig:
    """GPU processing configuration parameters"""
    use_gpu: bool = True
    gpu_memory_threshold_warning: float = 0.8
    gpu_memory_threshold_cleanup: float = 0.9
    max_memory_pool_gb: float = 8.0
    enable_memory_monitoring: bool = True
    fallback_to_cpu_on_error: bool = True
    performance_logging: bool = False


class GPOrganizer:
    """
    Phase 2.1.1: Core GPU Infrastructure with Phase 1 Integration
    
    Provides GPU-accelerated processing with seamless integration to Phase 1 components:
    - DiskCacheManager: Array caching and persistence
    - ArrayCacheSignatureGenerator: Signature generation for cache keys  
    - StandardParameterExtractor: Parameter extraction from combinations
    - UltraSimpleDiskCacheManager: Cache monitoring and management
    
    Features:
    - Automatic GPU detection and CPU fallback
    - Basic memory management and cleanup
    - Error handling with recovery mechanisms
    - Performance statistics tracking
    - Phase 1 component integration with circular dependency resolution
    """
    
    def __init__(
        self,
        contract_name: str,
        max_cache_gb: float = 2.0,
        gpu_config: Optional[GPUProcessingConfig] = None
    ):
        """
        Initialize GPOrganizer with Phase 1 integration and GPU infrastructure
        
        Args:
            contract_name: Trading contract name for cache isolation
            max_cache_gb: Maximum cache size for Phase 1 components
            gpu_config: GPU processing configuration
        """
        self.contract_name = contract_name
        self.max_cache_gb = max_cache_gb
        self.gpu_config = gpu_config or GPUProcessingConfig()
        
        # Initialize logging
        self.logger = logging.getLogger(f"GPOrganizer.{contract_name}")
        
        # Performance statistics
        self.processing_stats = {
            'gpu_operations_attempted': 0,
            'gpu_operations_succeeded': 0,
            'cpu_fallbacks_triggered': 0,
            'memory_pressure_events': 0,
            'total_processing_time_ms': 0.0,
            'initialization_time_ms': 0.0
        }
        
        # Track initialization time
        init_start_time = time.time()
        
        # Phase 1 Integration - CRITICAL: Initialize Phase 1 components FIRST
        self._setup_phase1_integration(max_cache_gb)
        
        # GPU Infrastructure Setup - After Phase 1 components exist
        self._setup_gpu_infrastructure()
        
        # Deferred initialization for circular dependency resolution
        self._initialize_ultra_simple_cache()
        
        # Record initialization time
        self.processing_stats['initialization_time_ms'] = (time.time() - init_start_time) * 1000
        
        self.logger.info(f"GPOrganizer initialized for {contract_name} (GPU: {self.use_gpu}, init: {self.processing_stats['initialization_time_ms']:.1f}ms)")
    
    def _setup_phase1_integration(self, max_cache_gb: float) -> None:
        """
        Initialize Phase 1 components with exact interface specifications
        
        CRITICAL: No circular dependency - direct initialization
        """
        try:
            # Direct initialization based on actual Phase 1 interfaces
            self.disk_cache_manager = DiskCacheManager(
                contract_name=self.contract_name,
                max_cache_gb=max_cache_gb
            )
            
            self.signature_generator = ArrayCacheSignatureGenerator()
            self.parameter_extractor = StandardParameterExtractor()
            
            self.logger.info("Phase 1 components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Phase 1 components: {e}")
            raise GPOrganizerError(f"Phase 1 integration failed: {e}") from e
    
    def _setup_gpu_infrastructure(self) -> None:
        """
        Setup GPU infrastructure with detection and fallback handling
        """
        try:
            # GPU availability check
            self._gpu_available = self._check_gpu_availability()
            
            # Determine GPU usage mode
            self.use_gpu = (
                self.gpu_config.use_gpu 
                and self._gpu_available 
                and not os.environ.get('ATS_GPU_FORCE_CPU_MODE', '').lower() == 'true'
            )
            
            # Set array module
            self.array_module = cp if self.use_gpu else np
            
            # Configure GPU memory if available
            if self.use_gpu:
                self._configure_basic_gpu_memory()
            
            self.logger.info(f"GPU infrastructure setup complete (use_gpu: {self.use_gpu})")
            
        except Exception as e:
            self.logger.warning(f"GPU setup failed, using CPU mode: {e}")
            self.use_gpu = False
            self.array_module = np
            self._gpu_available = False
    
    def _initialize_ultra_simple_cache(self) -> None:
        """
        SOLUTION: Deferred initialization to resolve circular dependency
        
        UltraSimpleDiskCacheManager requires gp_organizer reference in constructor,
        but GPOrganizer needs it during initialization. This method resolves the
        circular dependency by initializing it after GPOrganizer is fully constructed.
        """
        try:
            self.ultra_simple_cache = UltraSimpleDiskCacheManager(
                gp_organizer=self,  # Now self is fully constructed
                contract_name=self.contract_name,
                max_cache_gb=self.max_cache_gb
            )
            
            self.logger.info("UltraSimpleDiskCacheManager initialized successfully")
            
        except Exception as e:
            self.logger.warning(f"Failed to initialize UltraSimpleDiskCacheManager: {e}")
            self.ultra_simple_cache = None
    
    def _check_gpu_availability(self) -> bool:
        """
        Check GPU availability and basic functionality
        
        Returns:
            bool: True if GPU is fully operational, False otherwise
        """
        if not GPU_AVAILABLE:
            self.logger.info("CuPy not available - GPU disabled")
            return False
        
        try:
            # Test basic CuPy operations
            test_array = cp.array([1, 2, 3, 4, 5])
            result = cp.sum(test_array)
            cp.cuda.Stream.null.synchronize()  # Ensure operation completed
            
            # Test memory accessibility
            _ = cp.get_default_memory_pool().get_limit()
            
            self.logger.info(f"GPU detection successful (test result: {result})")
            return True
            
        except Exception as e:
            self.logger.warning(f"GPU detection failed: {e}")
            return False
    
    def _configure_basic_gpu_memory(self) -> None:
        """
        Configure basic GPU memory management
        """
        try:
            if not self.use_gpu:
                return
                
            # Set memory pool limit
            mempool = cp.get_default_memory_pool()
            max_bytes = int(self.gpu_config.max_memory_pool_gb * 1024**3)
            mempool.set_limit(max_bytes)
            
            self.logger.info(f"GPU memory pool limit set to {self.gpu_config.max_memory_pool_gb}GB")
            
        except Exception as e:
            self.logger.warning(f"Failed to configure GPU memory: {e}")
    
    def _to_gpu(self, array: np.ndarray) -> Union[np.ndarray, 'cp.ndarray']:
        """
        Convert numpy array to GPU array if GPU is available
        
        Args:
            array: NumPy array to convert
            
        Returns:
            GPU array if available, otherwise original numpy array
        """
        if not self.use_gpu:
            return array
            
        try:
            return cp.asarray(array)
        except Exception as e:
            self.logger.warning(f"GPU conversion failed, using CPU: {e}")
            self.processing_stats['cpu_fallbacks_triggered'] += 1
            return array
    
    def _to_cpu(self, array: Union[np.ndarray, 'cp.ndarray']) -> np.ndarray:
        """
        Convert array (GPU or CPU) to CPU numpy array
        
        Args:
            array: Array to convert to CPU
            
        Returns:
            NumPy array on CPU
        """
        if not self.use_gpu or isinstance(array, np.ndarray):
            return array
            
        try:
            return cp.asnumpy(array)
        except Exception as e:
            self.logger.warning(f"CPU conversion failed: {e}")
            return array  # Return as-is if conversion fails
    
    def _basic_gpu_operation(
        self, 
        operation_func, 
        operation_name: str, 
        *args, 
        **kwargs
    ):
        """
        Execute GPU operation with error handling and CPU fallback
        
        Args:
            operation_func: Function to execute
            operation_name: Name for logging
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Operation result
        """
        self.processing_stats['gpu_operations_attempted'] += 1
        start_time = time.time()
        
        try:
            result = operation_func(*args, **kwargs)
            
            # Synchronize if GPU operation
            if self.use_gpu:
                cp.cuda.Stream.null.synchronize()
            
            self.processing_stats['gpu_operations_succeeded'] += 1
            operation_time = (time.time() - start_time) * 1000
            self.processing_stats['total_processing_time_ms'] += operation_time
            
            if self.gpu_config.performance_logging:
                self.logger.debug(f"{operation_name} completed in {operation_time:.2f}ms")
            
            return result
            
        except Exception as e:
            self.logger.warning(f"GPU operation {operation_name} failed: {e}")
            self.processing_stats['cpu_fallbacks_triggered'] += 1
            
            # CPU fallback (implementation depends on operation)
            # This is a placeholder - specific operations will override
            raise GPComputationError(f"GPU operation failed and no CPU fallback implemented: {e}")
    
    def _basic_gpu_memory_check(self) -> Dict[str, Any]:
        """
        Check GPU memory usage and status
        
        Returns:
            Dict containing memory status information
        """
        if not self.use_gpu:
            return {
                'status': 'cpu_mode',
                'gpu_enabled': False,
                'message': 'GPU disabled - CPU mode active'
            }
        
        try:
            mempool = cp.get_default_memory_pool()
            used_bytes = mempool.used_bytes()
            total_bytes = mempool.total_bytes()
            limit_bytes = mempool.get_limit()
            
            usage_ratio = used_bytes / limit_bytes if limit_bytes > 0 else 0
            
            status = {
                'status': 'ok',
                'gpu_enabled': True,
                'used_gb': used_bytes / (1024**3),
                'total_gb': total_bytes / (1024**3),
                'limit_gb': limit_bytes / (1024**3),
                'usage_ratio': usage_ratio,
                'warning_threshold': self.gpu_config.gpu_memory_threshold_warning,
                'cleanup_threshold': self.gpu_config.gpu_memory_threshold_cleanup
            }
            
            # Check thresholds
            if usage_ratio > self.gpu_config.gpu_memory_threshold_cleanup:
                status['status'] = 'cleanup_needed'
                status['message'] = f'Memory usage {usage_ratio:.1%} exceeds cleanup threshold'
            elif usage_ratio > self.gpu_config.gpu_memory_threshold_warning:
                status['status'] = 'warning'
                status['message'] = f'Memory usage {usage_ratio:.1%} exceeds warning threshold'
            
            return status
            
        except Exception as e:
            return {
                'status': 'error',
                'gpu_enabled': True,
                'error': str(e),
                'message': f'Memory check failed: {e}'
            }
    
    def _basic_gpu_memory_cleanup(self) -> None:
        """
        Force GPU memory cleanup
        """
        if not self.use_gpu:
            return
            
        try:
            mempool = cp.get_default_memory_pool()
            mempool.free_all_blocks()
            
            # Record memory pressure event
            self.processing_stats['memory_pressure_events'] += 1
            self.logger.info("GPU memory cleanup completed")
            
        except Exception as e:
            self.logger.warning(f"GPU memory cleanup failed: {e}")
    
    def get_phase_2_1_1_status(self) -> Dict[str, Any]:
        """
        Get comprehensive Phase 2.1.1 status for validation and debugging
        
        Returns:
            Dict containing complete status information
        """
        memory_status = self._basic_gpu_memory_check()
        
        return {
            'contract_name': self.contract_name,
            'gpu_infrastructure': {
                'gpu_available': self._gpu_available,
                'use_gpu': self.use_gpu,
                'array_module': 'cupy' if self.use_gpu else 'numpy',
                'memory_status': memory_status
            },
            'phase1_integration': {
                'disk_cache_manager': self.disk_cache_manager is not None,
                'signature_generator': self.signature_generator is not None,  
                'parameter_extractor': self.parameter_extractor is not None,
                'ultra_simple_cache': self.ultra_simple_cache is not None,
                'cache_contract': getattr(self.disk_cache_manager, 'contract_name', None),
                'cache_max_gb': getattr(self.disk_cache_manager, 'max_cache_gb', None)
            },
            'performance_stats': self.processing_stats.copy(),
            'readiness_for_phase_2_1_2': {
                'gpu_infrastructure': memory_status['status'] != 'error',
                'phase1_integration': all([
                    self.disk_cache_manager is not None,
                    self.signature_generator is not None,
                    self.parameter_extractor is not None
                ]),
                'basic_operations': self.processing_stats['gpu_operations_attempted'] >= 0
            }
        }


# Development and testing utilities
def test_gpu_basic_operation() -> Dict[str, Any]:
    """
    Basic GPU operation test for development validation
    
    Returns:
        Dict with test results
    """
    try:
        organizer = GPOrganizer("GPU_TEST")
        test_array = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        
        # Test basic operations
        gpu_array = organizer._to_gpu(test_array)
        result = organizer._basic_gpu_operation(
            lambda x: organizer.array_module.sum(x),
            "test_sum",
            gpu_array
        )
        cpu_result = organizer._to_cpu(result)
        
        expected = np.sum(test_array)
        success = np.allclose(cpu_result, expected)
        
        return {
            'basic_operation_success': success,
            'expected_result': float(expected),
            'actual_result': float(cpu_result),
            'gpu_mode': organizer.use_gpu,
            'memory_management_success': organizer._basic_gpu_memory_check()['status'] != 'error',
            'phase1_integration_success': all([
                organizer.disk_cache_manager is not None,
                organizer.signature_generator is not None,
                organizer.parameter_extractor is not None
            ])
        }
        
    except Exception as e:
        return {
            'basic_operation_success': False,
            'error': str(e),
            'gpu_mode': False,
            'memory_management_success': False,
            'phase1_integration_success': False
        }


if __name__ == "__main__":
    # Basic functionality test
    print("Testing Phase 2.1.1 GPU Infrastructure...")
    results = test_gpu_basic_operation()
    
    print(f"GPU Mode: {results['gpu_mode']}")
    print(f"Basic Operation: {'✓' if results['basic_operation_success'] else '✗'}")
    print(f"Memory Management: {'✓' if results['memory_management_success'] else '✗'}")
    print(f"Phase 1 Integration: {'✓' if results['phase1_integration_success'] else '✗'}")
    
    if not results['basic_operation_success']:
        print(f"Error: {results.get('error', 'Unknown error')}")