"""
Test Configuration for Phase 2.1.2 Test Suite

Shared fixtures and configuration for Phase 2.1.2 testing.
"""

import pytest
import sys
import os
from pathlib import Path
from unittest.mock import Mock, patch

# Add src to path for all tests
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

@pytest.fixture(autouse=True)
def setup_test_environment():
    """Setup test environment for all Phase 2.1.2 tests"""
    
    # Ensure clean state for each test
    os.environ.pop('ATS_GPU_FORCE_CPU_MODE', None)
    os.environ.pop('ATS_GPU_DEVELOPMENT', None)
    
    yield
    
    # Cleanup after test
    os.environ.pop('ATS_GPU_FORCE_CPU_MODE', None)
    os.environ.pop('ATS_GPU_DEVELOPMENT', None)

@pytest.fixture
def mock_phase_211_base():
    """Mock Phase 2.1.1 base components for testing"""
    
    with patch('optimization.gp_organizer.DiskCacheManager') as mock_disk_cache:
        with patch('optimization.gp_organizer.ArrayCacheSignatureGenerator') as mock_sig_gen:
            with patch('optimization.gp_organizer.StandardParameterExtractor') as mock_param_ext:
                with patch('optimization.gp_organizer.UltraSimpleDiskCacheManager') as mock_ultra_cache:
                    
                    # Setup mock returns
                    mock_disk_cache.return_value = Mock()
                    mock_sig_gen.return_value = Mock()
                    mock_param_ext.return_value = Mock()
                    mock_ultra_cache.return_value = Mock()
                    
                    yield {
                        'disk_cache': mock_disk_cache,
                        'sig_gen': mock_sig_gen,
                        'param_ext': mock_param_ext,
                        'ultra_cache': mock_ultra_cache
                    }

@pytest.fixture
def mock_cupy_basic():
    """Basic CuPy mocking for tests that don't need detailed GPU simulation"""
    
    with patch('optimization.advanced_gpu_diagnostics.CUPY_AVAILABLE', True):
        with patch('optimization.enhanced_gpu_memory.CUPY_AVAILABLE', True):
            with patch('optimization.advanced_gpu_diagnostics.cp') as mock_cp:
                with patch('optimization.enhanced_gpu_memory.cp', mock_cp):
                    
                    # Basic mock setup
                    mock_device = Mock()
                    mock_device.id = 0
                    mock_device.compute_capability = (8, 0)
                    mock_device.mem_info = (4 * 1024**3, 8 * 1024**3)
                    
                    mock_mempool = Mock()
                    mock_mempool.used_bytes.return_value = 1 * 1024**3
                    mock_mempool.total_bytes.return_value = 4 * 1024**3
                    mock_mempool.n_free_blocks.return_value = 20
                    
                    mock_cp.cuda.Device.return_value = mock_device
                    mock_cp.get_default_memory_pool.return_value = mock_mempool
                    mock_cp.get_default_pinned_memory_pool.return_value = Mock()
                    mock_cp.cuda.stream.get_current_stream.return_value = Mock()
                    
                    yield mock_cp

@pytest.fixture
def sample_gpu_config():
    """Sample GPU configuration for testing"""
    from optimization.phase_2_1_2_gpu_organizer import EnhancedGPUProcessingConfig
    
    return EnhancedGPUProcessingConfig(
        use_gpu=True,
        development_mode=True,
        enable_advanced_diagnostics=True,
        enable_enhanced_memory_management=True,
        background_memory_monitoring=False  # Disable for testing
    )

@pytest.fixture
def mock_logger():
    """Mock logger for testing"""
    return Mock()

# Test markers
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.gpu_required = pytest.mark.skipif(
    not os.environ.get('TEST_WITH_GPU', False),
    reason="GPU tests require TEST_WITH_GPU=true"
)