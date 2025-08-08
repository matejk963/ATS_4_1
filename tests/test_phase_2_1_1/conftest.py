"""
Phase 2.1.1 Testing Infrastructure
Provides mocks and fixtures for comprehensive Phase 2.1.1 testing
"""

import pytest
import tempfile
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any, Optional

# Import actual Phase 1 components for interface compliance
try:
    from src.optimization.core_data_structures import (
        DiskCacheManager, UltraSimpleDiskCacheManager,
        ArrayCacheSignatureGenerator, StandardParameterExtractor,
        CacheMissError, InvalidParameterError, GPOrganizerError
    )
except ImportError:
    # Fallback for testing environments where components might not be available
    class MockPhase1Component:
        pass
    DiskCacheManager = MockPhase1Component
    UltraSimpleDiskCacheManager = MockPhase1Component
    ArrayCacheSignatureGenerator = MockPhase1Component
    StandardParameterExtractor = MockPhase1Component
    
    class CacheMissError(Exception):
        pass
    class InvalidParameterError(Exception):
        pass
    class GPOrganizerError(Exception):
        pass


@pytest.fixture(scope="session")
def gpu_available():
    """Check if GPU is available for testing"""
    try:
        import cupy as cp
        test_array = cp.array([1, 2, 3])
        cp.sum(test_array)
        cp.cuda.Stream.null.synchronize()
        return True
    except:
        return False


@pytest.fixture
def temp_cache_dir():
    """Create temporary directory for cache testing"""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def mock_phase1_components():
    """Complete mock suite for Phase 1 components"""
    return {
        'disk_cache_manager': create_mock_disk_cache_manager(),
        'signature_generator': create_mock_signature_generator(),
        'parameter_extractor': create_mock_parameter_extractor(),
        'ultra_simple_cache': create_mock_ultra_simple_cache_manager()
    }


def create_mock_disk_cache_manager():
    """Create mock DiskCacheManager matching actual interface"""
    mock = Mock(spec=DiskCacheManager)
    
    # Set up method behaviors based on actual interface
    mock.contract_name = "TEST_CONTRACT"
    mock.max_cache_gb = 2.0
    mock.save_array = Mock()
    mock.load_array = Mock()
    mock.array_exists = Mock(return_value=True)
    mock.get_current_memory_usage = Mock(return_value=0.1)  # 0.1 GB
    mock.clear_array_cache = Mock()
    
    # Configure realistic behaviors for integration testing
    saved_arrays = {}  # Store for load/save simulation
    
    def mock_save(granularity, gp_name, signature, array):
        """Mock save that stores arrays for later retrieval"""
        key = f"{granularity}_{gp_name}_{signature}"
        saved_arrays[key] = array.copy()
        mock.save_array.call_count = getattr(mock.save_array, 'call_count', 0) + 1
    
    def mock_load(granularity, gp_name, signature):
        """Mock load that retrieves stored arrays"""
        key = f"{granularity}_{gp_name}_{signature}"
        if key in saved_arrays:
            return saved_arrays[key]
        raise CacheMissError(f"Array not found: {key}")
    
    def mock_exists(granularity, gp_name, signature):
        """Mock exists check based on stored arrays"""
        key = f"{granularity}_{gp_name}_{signature}"
        return key in saved_arrays
    
    def mock_clear_cache(granularity):
        """Mock cache clearing"""
        keys_to_remove = [key for key in saved_arrays.keys() if key.startswith(f"{granularity}_")]
        for key in keys_to_remove:
            del saved_arrays[key]
    
    # Bind mock behaviors
    mock.save_array.side_effect = mock_save
    mock.load_array.side_effect = mock_load
    mock.array_exists.side_effect = mock_exists
    mock.clear_array_cache.side_effect = mock_clear_cache
    
    # Add access to internal storage for testing
    mock._test_storage = saved_arrays
    
    return mock


def create_mock_signature_generator():
    """Create mock ArrayCacheSignatureGenerator matching actual interface"""
    mock = Mock(spec=ArrayCacheSignatureGenerator)
    
    def mock_create_signature(array_type: str, granularity: str, **kwargs) -> str:
        """Mock signature generation with realistic patterns"""
        if array_type == 'atr':
            atr_period = kwargs.get('atr_period', 14)
            return f"atr_{atr_period}"
        elif array_type == 'ma':
            lookback = kwargs.get('lookback', 12)
            return f"ma_{lookback}"
        elif array_type == 'macd_lines':
            fast = kwargs.get('fast', 12)
            slow = kwargs.get('slow', 26)
            return f"macd_{fast}_{slow}"
        elif array_type == 'macd_signal':
            fast = kwargs.get('fast', 12)
            slow = kwargs.get('slow', 26)
            signal = kwargs.get('signal', 9)
            return f"macd_signal_{fast}_{slow}_{signal}"
        elif array_type == 'macd_hist':
            fast = kwargs.get('fast', 12)
            slow = kwargs.get('slow', 26)
            signal = kwargs.get('signal', 9)
            return f"macd_hist_{fast}_{slow}_{signal}"
        else:
            # Generic signature for unknown types
            return f"{array_type}_{'_'.join(str(v) for v in kwargs.values())}"
    
    mock.create_array_signature.side_effect = mock_create_signature
    
    return mock


def create_mock_parameter_extractor():
    """Create mock StandardParameterExtractor matching actual interface"""
    mock = Mock(spec=StandardParameterExtractor)
    
    def mock_get_granularity(combination: Dict) -> str:
        """Mock granularity extraction"""
        return combination.get('granularity', '15min')
    
    def mock_get_macd_params(combination: Dict) -> Dict[str, int]:
        """Mock MACD parameter extraction"""
        macd_params = combination.get('macd_params', {})
        return {
            'fast': macd_params.get('fast', 12),
            'slow': macd_params.get('slow', 26),
            'signal': macd_params.get('signal', 9)
        }
    
    def mock_get_atr_period(combination: Dict) -> int:
        """Mock ATR period extraction"""
        return combination.get('atr_period', 14)
    
    def mock_get_bias_thresholds(combination: Dict) -> Dict:
        """Mock bias threshold extraction"""
        return combination.get('bias_thresholds', {
            'macd_line_lower': -0.5,
            'macd_line_upper': 0.5,
            'macd_histogram_lower': -0.3,
            'macd_histogram_upper': 0.3
        })
    
    def mock_get_position_thresholds(combination: Dict) -> Dict:
        """Mock position threshold extraction"""
        return combination.get('position_thresholds', {
            'entry_threshold': 0.1,
            'exit_threshold': 0.05
        })
    
    # Bind mock behaviors
    mock.get_granularity.side_effect = mock_get_granularity
    mock.get_macd_params.side_effect = mock_get_macd_params
    mock.get_atr_period.side_effect = mock_get_atr_period
    mock.get_bias_thresholds.side_effect = mock_get_bias_thresholds
    mock.get_position_thresholds.side_effect = mock_get_position_thresholds
    
    return mock


def create_mock_ultra_simple_cache_manager():
    """Create mock UltraSimpleDiskCacheManager matching actual interface"""
    mock = Mock(spec=UltraSimpleDiskCacheManager)
    
    # Mock initialization (requires gp_organizer reference)
    mock.gp_organizer = None  # Will be set when attached to organizer
    mock.contract_name = "TEST_CONTRACT"
    mock.max_cache_gb = 2.0
    
    def mock_get_cache_statistics() -> Dict[str, Any]:
        """Mock cache statistics"""
        return {
            'current_usage_gb': 0.15,
            'max_cache_gb': 2.0,
            'usage_percentage': 7.5,
            'cache_clears_count': 0,
            'total_gb_cleared': 0.0,
            'monitoring_enabled': True
        }
    
    def mock_check_disk_cache_and_evict_if_needed() -> None:
        """Mock cache eviction check"""
        # Simulate cache monitoring
        pass
    
    def mock_force_cache_clear() -> Dict[str, Any]:
        """Mock force cache clear"""
        return {
            'cache_cleared': True,
            'gb_freed': 0.15,
            'files_removed': 10
        }
    
    # Bind mock behaviors
    mock.get_cache_statistics.side_effect = mock_get_cache_statistics
    mock.check_disk_cache_and_evict_if_needed.side_effect = mock_check_disk_cache_and_evict_if_needed
    mock.force_cache_clear.side_effect = mock_force_cache_clear
    
    return mock


@pytest.fixture
def gpu_error_scenarios():
    """Fixtures for testing different GPU error conditions"""
    return {
        'import_error': patch('src.optimization.gp_organizer.GPU_AVAILABLE', False),
        'oom_error': patch('src.optimization.gp_organizer.cp.array', side_effect=RuntimeError("CUDA out of memory")),
        'runtime_error': patch('src.optimization.gp_organizer.cp.array', side_effect=RuntimeError("CUDA runtime error")),
        'device_error': patch('src.optimization.gp_organizer.cp.cuda.is_available', return_value=False)
    }


@pytest.fixture
def mock_cupy_unavailable():
    """Mock CuPy unavailable for testing CPU fallback"""
    with patch('cupy.array', side_effect=ImportError("CuPy not available")):
        with patch('cupy.cuda.is_available', return_value=False):
            yield


@pytest.fixture
def mock_gpu_oom():
    """Mock GPU out of memory for testing error handling"""
    with patch('cupy.array', side_effect=RuntimeError("CUDA out of memory")):
        yield


@pytest.fixture
def realistic_test_data():
    """Generate realistic test data for various scenarios"""
    return {
        'small_array': np.array([1.1, 2.2, 3.3, 4.4], dtype=np.float32),
        'medium_array': np.random.random((1000, 4)).astype(np.float32),
        'large_array': np.random.random((10000, 4)).astype(np.float32),
        'ohlc_data': np.column_stack([
            np.random.uniform(1.1000, 1.1100, 1000),  # Open
            np.random.uniform(1.1000, 1.1100, 1000),  # High  
            np.random.uniform(1.1000, 1.1100, 1000),  # Low
            np.random.uniform(1.1000, 1.1100, 1000)   # Close
        ]).astype(np.float32),
        'test_combinations': [
            {
                'granularity': '15min',
                'atr_period': 14,
                'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}
            },
            {
                'granularity': '1h', 
                'atr_period': 20,
                'macd_params': {'fast': 8, 'slow': 21, 'signal': 5}
            },
            {
                'granularity': '4h',
                'atr_period': 10,
                'macd_params': {'fast': 6, 'slow': 15, 'signal': 7}
            }
        ]
    }


@pytest.fixture
def performance_thresholds():
    """Performance requirements for validation"""
    return {
        'save_operation_ms': 100,      # Phase 1 requirement
        'load_operation_ms': 50,       # Phase 1 requirement
        'gpu_conversion_ms': 10,       # GPU conversion requirement
        'initialization_ms': 2000,     # Initialization requirement
        'memory_check_ms': 5,          # Memory check requirement
        'error_recovery_ms': 100       # Error recovery requirement
    }


@pytest.fixture(autouse=True)
def setup_test_environment():
    """Set up test environment variables and cleanup"""
    import os
    
    # Store original environment
    original_env = {}
    test_env_vars = [
        'ATS_GPU_FORCE_CPU_MODE',
        'ATS_GPU_DEVELOPMENT',
        'CUDA_VISIBLE_DEVICES',
        'CUPY_CACHE_DIR'
    ]
    
    for var in test_env_vars:
        original_env[var] = os.environ.get(var)
    
    # Set test environment
    os.environ['ATS_GPU_DEVELOPMENT'] = 'true'
    
    yield
    
    # Restore original environment
    for var, value in original_env.items():
        if value is None:
            os.environ.pop(var, None)
        else:
            os.environ[var] = value


@pytest.fixture
def captured_logs():
    """Capture log output for testing"""
    import logging
    from io import StringIO
    
    log_capture = StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.DEBUG)
    
    # Add handler to GPOrganizer logger
    logger = logging.getLogger("GPOrganizer")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    
    yield log_capture
    
    # Cleanup
    logger.removeHandler(handler)


class TestDataManager:
    """Helper class for managing test data during tests"""
    
    def __init__(self):
        self.arrays = {}
        self.signatures = {}
        self.combinations = {}
    
    def store_array(self, name: str, array: np.ndarray) -> None:
        """Store array for later retrieval"""
        self.arrays[name] = array.copy()
    
    def get_array(self, name: str) -> np.ndarray:
        """Retrieve stored array"""
        return self.arrays[name].copy()
    
    def store_signature(self, name: str, signature: str) -> None:
        """Store signature for validation"""
        self.signatures[name] = signature
    
    def get_signature(self, name: str) -> str:
        """Retrieve stored signature"""
        return self.signatures[name]
    
    def store_combination(self, name: str, combination: Dict) -> None:
        """Store combination for testing"""
        self.combinations[name] = combination.copy()
    
    def get_combination(self, name: str) -> Dict:
        """Retrieve stored combination"""
        return self.combinations[name].copy()
    
    def clear_all(self) -> None:
        """Clear all stored data"""
        self.arrays.clear()
        self.signatures.clear()
        self.combinations.clear()


@pytest.fixture
def test_data_manager():
    """Provide test data manager for organizing test data"""
    manager = TestDataManager()
    yield manager
    manager.clear_all()


# Performance testing utilities
def benchmark_operation(operation_func, *args, **kwargs) -> Dict[str, Any]:
    """Benchmark operation and return timing information"""
    import time
    
    start_time = time.time()
    try:
        result = operation_func(*args, **kwargs)
        end_time = time.time()
        return {
            'success': True,
            'duration_ms': (end_time - start_time) * 1000,
            'result': result
        }
    except Exception as e:
        end_time = time.time()
        return {
            'success': False,
            'duration_ms': (end_time - start_time) * 1000,
            'error': str(e),
            'error_type': type(e).__name__
        }


def assert_performance_requirement(operation_name: str, duration_ms: float, threshold_ms: float):
    """Assert that operation meets performance requirement"""
    assert duration_ms <= threshold_ms, (
        f"{operation_name} took {duration_ms:.1f}ms, "
        f"exceeds {threshold_ms}ms requirement"
    )


def validate_array_integrity(original: np.ndarray, processed: np.ndarray, tolerance: float = 1e-5) -> bool:
    """Validate that processed array maintains data integrity"""
    if original.shape != processed.shape:
        return False
    if original.dtype != processed.dtype:
        return False
    return np.allclose(original, processed, rtol=tolerance, atol=tolerance)


# Integration test helpers
def create_realistic_trading_scenario() -> Dict[str, Any]:
    """Create realistic trading scenario for integration testing"""
    np.random.seed(42)  # Reproducible results
    
    return {
        'contract': 'EURUSD',
        'granularity': '15min',
        'price_data': np.column_stack([
            np.random.uniform(1.1000, 1.1100, 2000),  # Open
            np.random.uniform(1.1000, 1.1100, 2000),  # High
            np.random.uniform(1.1000, 1.1100, 2000),  # Low
            np.random.uniform(1.1000, 1.1100, 2000)   # Close
        ]).astype(np.float32),
        'parameters': {
            'atr_period': 14,
            'macd_fast': 12,
            'macd_slow': 26,
            'macd_signal': 9,
            'bias_thresholds': {
                'macd_line_lower': -0.5,
                'macd_line_upper': 0.5
            }
        }
    }


@pytest.fixture
def trading_scenario():
    """Provide realistic trading scenario for testing"""
    return create_realistic_trading_scenario()


# Mark tests for different categories
def pytest_configure(config):
    """Configure custom pytest markers"""
    config.addinivalue_line(
        "markers", "gpu: mark test as requiring GPU hardware"
    )
    config.addinivalue_line(
        "markers", "cpu: mark test as CPU-only"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as integration test"
    )
    config.addinivalue_line(
        "markers", "performance: mark test as performance test"
    )
    config.addinivalue_line(
        "markers", "phase1_integration: mark test as Phase 1 integration test"
    )


def pytest_runtest_setup(item):
    """Set up test based on markers"""
    # Skip GPU tests if GPU not available
    if item.get_closest_marker("gpu"):
        try:
            import cupy as cp
            cp.array([1, 2, 3])
        except:
            pytest.skip("GPU not available")
    
    # Force CPU mode for CPU-only tests
    if item.get_closest_marker("cpu"):
        import os
        os.environ['ATS_GPU_FORCE_CPU_MODE'] = 'true'