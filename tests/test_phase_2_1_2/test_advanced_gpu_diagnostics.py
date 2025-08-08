"""
Test Advanced GPU Diagnostics System

Tests the comprehensive GPU failure analysis, pattern recognition,
and development guidance system from Phase 2.1.2.
"""

import pytest
import time
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from optimization.advanced_gpu_diagnostics import (
    AdvancedGPUDiagnostics,
    AdvancedGPUFailureDetails,
    AdvancedGPUErrorCategory,
    GPUProcessingError
)


class TestAdvancedGPUFailureDetails:
    """Test Advanced GPU Failure Details data structure"""
    
    def test_failure_details_creation(self):
        """Test creating AdvancedGPUFailureDetails"""
        
        test_exception = RuntimeError("Test error")
        
        details = AdvancedGPUFailureDetails(
            error_type="RuntimeError",
            error_category="unknown",
            severity="medium",
            original_exception=test_exception,
            stack_trace="test stack trace",
            gpu_memory_state={'status': 'ok'},
            operation_context="test_operation",
            retry_recommended=True,
            development_notes="Test development notes",
            timestamp=time.time(),
            failure_frequency=1,
            similar_failures_in_session=0,
            memory_pressure_level="low",
            potential_solutions=["Solution 1", "Solution 2"],
            related_operations=["related_op1"],
            performance_impact="minor"
        )
        
        assert details.error_type == "RuntimeError"
        assert details.error_category == "unknown"
        assert details.severity == "medium"
        assert details.original_exception == test_exception
        assert details.retry_recommended is True
        assert len(details.potential_solutions) == 2


class TestAdvancedGPUDiagnostics:
    """Test Advanced GPU Diagnostics System"""
    
    @pytest.fixture
    def mock_gpu_organizer(self):
        """Create mock GPU organizer for testing"""
        organizer = Mock()
        organizer.use_gpu = True
        organizer.gpu_config = Mock()
        organizer.gpu_config.development_mode = True
        organizer.gpu_config.track_failure_patterns = True
        organizer.gpu_config.alert_on_recurring_failures = 3
        organizer.gpu_config.log_memory_state_on_failure = True
        organizer.logger = Mock()
        return organizer
    
    def test_advanced_diagnostics_initialization(self, mock_gpu_organizer):
        """Test Advanced GPU Diagnostics initialization"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        assert diagnostics.organizer == mock_gpu_organizer
        assert diagnostics.gpu_config == mock_gpu_organizer.gpu_config
        assert diagnostics.development_mode is True
        assert diagnostics.track_failure_patterns is True
        assert diagnostics.alert_on_recurring_failures == 3
        
        # Check initialization of tracking structures
        assert len(diagnostics.failure_history) == 0
        assert len(diagnostics.failure_patterns) == 0
        assert len(diagnostics.context_patterns) == 0
        assert len(diagnostics.memory_pressure_events) == 0
        assert len(diagnostics.performance_degradation_events) == 0
        assert diagnostics.consecutive_failures == 0
    
    def test_diagnostics_initialization_requires_gpu_organizer(self):
        """Test that diagnostics requires a valid GPU organizer"""
        
        with pytest.raises(ValueError, match="Advanced diagnostics requires Phase 2.1.1 GPOrganizer instance"):
            AdvancedGPUDiagnostics("not_a_gpu_organizer")
    
    @patch('optimization.advanced_gpu_diagnostics.CUPY_AVAILABLE', True)
    @patch('optimization.advanced_gpu_diagnostics.cp')
    def test_capture_comprehensive_gpu_memory_state_success(self, mock_cp, mock_gpu_organizer):
        """Test capturing comprehensive GPU memory state"""
        
        # Mock CuPy device and memory pool
        mock_device = Mock()
        mock_device.id = 0
        mock_device.compute_capability = (8, 6)
        mock_device.mem_info = (2 * 1024**3, 8 * 1024**3)  # 2GB free, 8GB total
        
        mock_mempool = Mock()
        mock_mempool.used_bytes.return_value = 1 * 1024**3  # 1GB used
        mock_mempool.total_bytes.return_value = 6 * 1024**3  # 6GB total pool
        mock_mempool.n_free_blocks.return_value = 10
        
        mock_pinned_mempool = Mock()
        mock_pinned_mempool.used_bytes.return_value = 0.5 * 1024**3  # 0.5GB
        
        mock_cp.cuda.Device.return_value = mock_device
        mock_cp.get_default_memory_pool.return_value = mock_mempool
        mock_cp.get_default_pinned_memory_pool.return_value = mock_pinned_mempool
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        memory_state = diagnostics._capture_comprehensive_gpu_memory_state()
        
        # Verify comprehensive memory state capture
        assert 'timestamp' in memory_state
        assert 'device_id' in memory_state
        assert 'compute_capability' in memory_state
        assert 'device_free_memory_gb' in memory_state
        assert 'device_total_memory_gb' in memory_state
        assert 'device_usage_ratio' in memory_state
        assert 'mempool_used_gb' in memory_state
        assert 'mempool_n_free_blocks' in memory_state
        assert 'memory_fragmentation_risk' in memory_state
        assert 'memory_pressure_score' in memory_state
        
        # Verify calculated values
        assert memory_state['device_usage_ratio'] == 0.75  # 6GB used / 8GB total
        assert memory_state['device_free_memory_gb'] == 2.0
        assert memory_state['device_total_memory_gb'] == 8.0
    
    def test_capture_gpu_memory_state_gpu_disabled(self, mock_gpu_organizer):
        """Test memory state capture when GPU is disabled"""
        
        mock_gpu_organizer.use_gpu = False
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        memory_state = diagnostics._capture_comprehensive_gpu_memory_state()
        
        assert memory_state['status'] == 'gpu_disabled_or_unavailable'
    
    @patch('optimization.advanced_gpu_diagnostics.CUPY_AVAILABLE', True)
    @patch('optimization.advanced_gpu_diagnostics.cp')
    def test_capture_gpu_memory_state_error(self, mock_cp, mock_gpu_organizer):
        """Test memory state capture when CuPy operations fail"""
        
        # Mock CuPy to raise exception
        mock_cp.cuda.Device.side_effect = RuntimeError("CUDA error")
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        memory_state = diagnostics._capture_comprehensive_gpu_memory_state()
        
        assert memory_state['status'] == 'memory_state_capture_failed'
        assert 'error' in memory_state
        assert 'timestamp' in memory_state
    
    def test_categorize_advanced_error_memory_exhaustion(self, mock_gpu_organizer):
        """Test advanced error categorization for memory exhaustion"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Mock memory state with high usage
        gpu_memory_state = {
            'device_usage_ratio': 0.96,
            'memory_fragmentation_risk': 'high'
        }
        
        exception = RuntimeError("CUDA out of memory")
        
        (category, severity, dev_notes, retry, solutions, impact) = diagnostics._categorize_advanced_error(
            exception, gpu_memory_state
        )
        
        assert category == AdvancedGPUErrorCategory.MEMORY_EXHAUSTED
        assert severity == "critical"
        assert retry is False
        assert "GPU memory exhaustion" in dev_notes
        assert len(solutions) > 0
        assert "severe_performance_degradation" in impact
        assert any("Reduce GPU batch sizes" in solution for solution in solutions)
    
    def test_categorize_advanced_error_cuda_driver_issue(self, mock_gpu_organizer):
        """Test advanced error categorization for CUDA driver issues"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        gpu_memory_state = {'device_usage_ratio': 0.5}
        exception = RuntimeError("CUDA driver initialization failed")
        
        (category, severity, dev_notes, retry, solutions, impact) = diagnostics._categorize_advanced_error(
            exception, gpu_memory_state
        )
        
        assert category == AdvancedGPUErrorCategory.CUDA_DRIVER
        assert severity == "critical"
        assert retry is False
        assert "CUDA driver/runtime fundamental issue" in dev_notes
        assert impact == "complete_gpu_unavailability"
        assert any("Verify CUDA installation" in solution for solution in solutions)
    
    def test_categorize_advanced_error_cupy_operation(self, mock_gpu_organizer):
        """Test advanced error categorization for CuPy operation issues"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        gpu_memory_state = {'device_usage_ratio': 0.3}
        
        # Mock CuPy-specific exception
        class CupyError(Exception):
            pass
        
        exception = CupyError("CuPy operation not supported")
        
        (category, severity, dev_notes, retry, solutions, impact) = diagnostics._categorize_advanced_error(
            exception, gpu_memory_state
        )
        
        assert category == AdvancedGPUErrorCategory.CUPY_OPERATION
        assert severity == "medium"
        assert retry is True
        assert "CuPy operation compatibility issue" in dev_notes
        assert any("Verify operation GPU support" in solution for solution in solutions)
    
    def test_categorize_advanced_error_unknown(self, mock_gpu_organizer):
        """Test advanced error categorization for unknown errors"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        gpu_memory_state = {'device_usage_ratio': 0.3}
        exception = ValueError("Unknown error")
        
        (category, severity, dev_notes, retry, solutions, impact) = diagnostics._categorize_advanced_error(
            exception, gpu_memory_state
        )
        
        assert category == AdvancedGPUErrorCategory.UNKNOWN
        assert severity == "low"
        assert retry is True
        assert "Unrecognized GPU error requiring investigation" in dev_notes
        assert "unknown_performance_impact" in impact
    
    def test_assess_advanced_fragmentation_risk(self, mock_gpu_organizer):
        """Test advanced fragmentation risk assessment"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Test severe fragmentation (many small blocks)
        risk = diagnostics._assess_advanced_fragmentation_risk(
            free_blocks=500,  # Many blocks
            pool_total=1024 * 1024 * 1024,  # 1GB
            pool_used=512 * 1024 * 1024   # 512MB used
        )
        assert risk == 'severe'
        
        # Test high fragmentation
        risk = diagnostics._assess_advanced_fragmentation_risk(
            free_blocks=250,  # Moderate blocks
            pool_total=1024 * 1024 * 1024,
            pool_used=512 * 1024 * 1024
        )
        assert risk == 'high'
        
        # Test low fragmentation
        risk = diagnostics._assess_advanced_fragmentation_risk(
            free_blocks=5,  # Few blocks
            pool_total=1024 * 1024 * 1024,
            pool_used=512 * 1024 * 1024
        )
        assert risk == 'low'
    
    def test_calculate_memory_pressure_score(self, mock_gpu_organizer):
        """Test memory pressure score calculation"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Test high pressure
        pressure = diagnostics._calculate_memory_pressure_score(
            device_ratio=0.9,  # High device usage
            pool_ratio=0.8,    # High pool usage
            free_blocks=300    # Many fragments
        )
        assert pressure > 0.7
        
        # Test low pressure
        pressure = diagnostics._calculate_memory_pressure_score(
            device_ratio=0.3,  # Low device usage
            pool_ratio=0.2,    # Low pool usage
            free_blocks=10     # Few fragments
        )
        assert pressure < 0.3
    
    def test_analyze_failure_frequency(self, mock_gpu_organizer):
        """Test failure frequency analysis"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Add some failure patterns
        diagnostics.failure_patterns['RuntimeError:test_operation'] = 3
        
        exception = RuntimeError("Test error")
        frequency = diagnostics._analyze_failure_frequency(exception, "test_operation")
        
        assert frequency == 3
    
    def test_count_similar_failures_in_session(self, mock_gpu_organizer):
        """Test counting similar failures in current session"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Add some failure history
        test_exception = RuntimeError("Test error")
        failure1 = AdvancedGPUFailureDetails(
            error_type="RuntimeError",
            error_category="unknown",
            severity="medium",
            original_exception=test_exception,
            stack_trace="",
            gpu_memory_state={},
            operation_context="test_operation_1",
            retry_recommended=True,
            development_notes="",
            timestamp=time.time(),
            failure_frequency=1,
            similar_failures_in_session=0,
            memory_pressure_level="low",
            potential_solutions=[],
            related_operations=[],
            performance_impact="minor"
        )
        
        failure2 = AdvancedGPUFailureDetails(
            error_type="RuntimeError",
            error_category="unknown", 
            severity="medium",
            original_exception=test_exception,
            stack_trace="",
            gpu_memory_state={},
            operation_context="test_operation_2",
            retry_recommended=True,
            development_notes="",
            timestamp=time.time(),
            failure_frequency=1,
            similar_failures_in_session=0,
            memory_pressure_level="low",
            potential_solutions=[],
            related_operations=[],
            performance_impact="minor"
        )
        
        diagnostics.failure_history.extend([failure1, failure2])
        
        # Count similar failures
        similar_count = diagnostics._count_similar_failures_in_session(
            RuntimeError("New error"), "test_operation"
        )
        
        # Should find both previous RuntimeError failures with "test_operation" in context
        assert similar_count == 2
    
    def test_identify_related_operations(self, mock_gpu_organizer):
        """Test identification of related operations"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Test array conversion context
        related = diagnostics._identify_related_operations("array_conversion_operation")
        assert 'gpu_memory_allocation' in related
        assert 'array_processing' in related
        
        # Test batch processing context  
        related = diagnostics._identify_related_operations("batch_processing_operation")
        assert 'memory_management' in related
        assert 'array_operations' in related
        
        # Test unknown context
        related = diagnostics._identify_related_operations("unknown_operation")
        assert len(related) == 0
    
    def test_assess_memory_pressure_level(self, mock_gpu_organizer):
        """Test memory pressure level assessment"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Test critical pressure
        gpu_memory_state = {'memory_pressure_score': 0.97}
        level = diagnostics._assess_memory_pressure_level(gpu_memory_state)
        assert level == "critical"
        
        # Test high pressure
        gpu_memory_state = {'memory_pressure_score': 0.75}
        level = diagnostics._assess_memory_pressure_level(gpu_memory_state)
        assert level == "high"
        
        # Test low pressure
        gpu_memory_state = {'memory_pressure_score': 0.3}
        level = diagnostics._assess_memory_pressure_level(gpu_memory_state)
        assert level == "low"
        
        # Test unknown pressure (GPU disabled)
        gpu_memory_state = {'status': 'gpu_disabled_or_unavailable'}
        level = diagnostics._assess_memory_pressure_level(gpu_memory_state)
        assert level == "unknown"
    
    @patch('optimization.advanced_gpu_diagnostics.CUPY_AVAILABLE', True)
    def test_diagnose_advanced_gpu_failure(self, mock_gpu_organizer):
        """Test comprehensive GPU failure diagnosis"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Mock memory state capture
        diagnostics._capture_comprehensive_gpu_memory_state = Mock(return_value={
            'device_usage_ratio': 0.9,
            'memory_fragmentation_risk': 'high',
            'memory_pressure_score': 0.85
        })
        
        # Mock pattern tracking
        diagnostics._track_advanced_failure_patterns = Mock()
        diagnostics._log_advanced_failure_analysis = Mock()
        diagnostics._check_advanced_failure_alerts = Mock()
        
        exception = RuntimeError("GPU memory exhausted")
        operation_context = "test_batch_operation"
        
        failure_details = diagnostics.diagnose_advanced_gpu_failure(exception, operation_context)
        
        # Verify failure details structure
        assert isinstance(failure_details, AdvancedGPUFailureDetails)
        assert failure_details.error_type == "RuntimeError"
        assert failure_details.operation_context == operation_context
        assert failure_details.original_exception == exception
        assert len(failure_details.potential_solutions) > 0
        
        # Verify pattern tracking was called
        diagnostics._track_advanced_failure_patterns.assert_called_once_with(failure_details)
        diagnostics._log_advanced_failure_analysis.assert_called_once_with(failure_details)
        diagnostics._check_advanced_failure_alerts.assert_called_once_with(failure_details)
        
        # Verify failure was recorded
        assert len(diagnostics.failure_history) == 1
        assert diagnostics.consecutive_failures == 1
    
    def test_record_successful_operation(self, mock_gpu_organizer):
        """Test recording successful operation"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Set some consecutive failures
        diagnostics.consecutive_failures = 3
        
        # Record successful operation
        diagnostics.record_successful_operation("test_operation")
        
        # Should reset consecutive failures
        assert diagnostics.consecutive_failures == 0
        assert diagnostics.last_successful_operation is not None
        assert diagnostics.last_successful_operation['context'] == "test_operation"
    
    def test_enhanced_safe_gpu_operation_success(self, mock_gpu_organizer):
        """Test enhanced safe GPU operation with success"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Mock successful basic GPU operation
        mock_gpu_organizer._basic_gpu_operation.return_value = "success_result"
        
        # Test operation
        result = diagnostics.enhanced_safe_gpu_operation(
            lambda x: x * 2,
            "test_operation",
            5
        )
        
        # Verify operation succeeded
        assert result == "success_result"
        mock_gpu_organizer._basic_gpu_operation.assert_called_once()
        
        # Verify success was recorded
        assert diagnostics.consecutive_failures == 0
    
    def test_enhanced_safe_gpu_operation_failure(self, mock_gpu_organizer):
        """Test enhanced safe GPU operation with failure"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Mock failed basic GPU operation
        test_exception = RuntimeError("GPU operation failed")
        mock_gpu_organizer._basic_gpu_operation.side_effect = test_exception
        
        # Mock diagnosis result
        diagnostics.diagnose_advanced_gpu_failure = Mock()
        mock_failure_details = Mock()
        mock_failure_details.development_notes = "Test development notes"
        diagnostics.diagnose_advanced_gpu_failure.return_value = mock_failure_details
        
        # Test operation should raise enhanced error
        with pytest.raises(GPUProcessingError, match="Enhanced GPU operation failed"):
            diagnostics.enhanced_safe_gpu_operation(
                lambda x: x * 2,
                "test_operation",
                5
            )
        
        # Verify diagnosis was called
        diagnostics.diagnose_advanced_gpu_failure.assert_called_once_with(test_exception, "test_operation")
    
    def test_get_comprehensive_gpu_health_report_no_failures(self, mock_gpu_organizer):
        """Test health report with no failures"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        report = diagnostics.get_comprehensive_gpu_health_report()
        
        assert report['status'] == 'excellent'
        assert report['total_failures'] == 0
        assert report['gpu_health_score'] == 1.0
        assert 'GPU operations running smoothly' in report['recommendations'][0]
    
    def test_get_comprehensive_gpu_health_report_with_failures(self, mock_gpu_organizer):
        """Test health report with failure data"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        # Add some mock failure data
        test_exception = RuntimeError("Test error")
        failure = AdvancedGPUFailureDetails(
            error_type="RuntimeError",
            error_category="memory_exhausted", 
            severity="high",
            original_exception=test_exception,
            stack_trace="",
            gpu_memory_state={},
            operation_context="test_operation",
            retry_recommended=False,
            development_notes="",
            timestamp=time.time(),
            failure_frequency=2,
            similar_failures_in_session=1,
            memory_pressure_level="high",
            potential_solutions=["Reduce batch size"],
            related_operations=["batch_processing"],
            performance_impact="severe_performance_degradation"
        )
        
        diagnostics.failure_history.append(failure)
        diagnostics.consecutive_failures = 2
        
        report = diagnostics.get_comprehensive_gpu_health_report()
        
        # Verify report includes failure analysis
        assert report['total_failures'] == 1
        assert report['consecutive_failures'] == 2
        assert 'failure_categories' in report
        assert 'severity_breakdown' in report
        assert 'recent_failures' in report
        assert len(report['recommendations']) > 0
        assert report['critical_actions_required'] is False  # No critical failures
    
    def test_track_advanced_failure_patterns(self, mock_gpu_organizer):
        """Test advanced failure pattern tracking"""
        
        diagnostics = AdvancedGPUDiagnostics(mock_gpu_organizer)
        
        test_exception = RuntimeError("Test error")
        failure_details = AdvancedGPUFailureDetails(
            error_type="RuntimeError",
            error_category="memory_exhausted",
            severity="high", 
            original_exception=test_exception,
            stack_trace="",
            gpu_memory_state={},
            operation_context="batch_processing",
            retry_recommended=False,
            development_notes="",
            timestamp=time.time(),
            failure_frequency=1,
            similar_failures_in_session=0,
            memory_pressure_level="severe",
            potential_solutions=[],
            related_operations=[],
            performance_impact="severe_performance_degradation"
        )
        
        diagnostics._track_advanced_failure_patterns(failure_details)
        
        # Verify pattern tracking
        assert diagnostics.failure_patterns['memory_exhausted:RuntimeError'] == 1
        assert diagnostics.context_patterns['batch_processing:memory_exhausted'] == 1
        
        # Verify memory pressure event tracking
        assert len(diagnostics.memory_pressure_events) == 1
        assert diagnostics.memory_pressure_events[0]['pressure_level'] == 'severe'
        
        # Verify performance degradation tracking
        assert len(diagnostics.performance_degradation_events) == 1
        assert diagnostics.performance_degradation_events[0]['impact_level'] == 'severe_performance_degradation'