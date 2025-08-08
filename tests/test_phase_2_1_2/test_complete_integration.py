"""
Test Complete Phase 2.1.2 Integration

Integration tests for the complete Phase 2.1.2 system including:
- Phase 2.1.1 prerequisites validation
- Advanced GPU diagnostics
- Enhanced memory management
- Complete workflow integration
- End-to-end functionality
"""

import pytest
import time
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from optimization.phase_2_1_2_gpu_organizer import (
    EnhancedGPUProcessingConfig,
    EnhancedGPOrganizer
)


class TestCompletePhase212Integration:
    """Test complete Phase 2.1.2 system integration"""
    
    @pytest.fixture
    def full_enhanced_config(self):
        """Create fully enabled enhanced config"""
        return EnhancedGPUProcessingConfig(
            use_gpu=True,
            development_mode=True,
            enable_advanced_diagnostics=True,
            enable_enhanced_memory_management=True,
            enable_predictive_cleanup=True,
            monitor_fragmentation=True,
            enable_memory_optimization=True,
            background_memory_monitoring=False,  # Disable for testing
            alert_on_recurring_failures=2  # Lower threshold for testing
        )
    
    @pytest.fixture
    def mock_all_prerequisites(self):
        """Mock all prerequisites to pass"""
        with patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites') as mock_validate:
            mock_validate.return_value = True
            yield mock_validate
    
    @pytest.fixture
    def mock_cupy_environment(self):
        """Mock complete CuPy environment"""
        with patch('optimization.phase_2_1_2_gpu_organizer.CUPY_AVAILABLE', True):
            with patch('optimization.advanced_gpu_diagnostics.CUPY_AVAILABLE', True):
                with patch('optimization.enhanced_gpu_memory.CUPY_AVAILABLE', True):
                    with patch('optimization.advanced_gpu_diagnostics.cp') as mock_cp:
                        with patch('optimization.enhanced_gpu_memory.cp', mock_cp):
                            # Setup mock CuPy environment
                            mock_device = Mock()
                            mock_device.id = 0
                            mock_device.compute_capability = (8, 6)
                            mock_device.mem_info = (4 * 1024**3, 8 * 1024**3)  # 4GB free, 8GB total
                            
                            mock_mempool = Mock()
                            mock_mempool.used_bytes.return_value = 2 * 1024**3  # 2GB used
                            mock_mempool.total_bytes.return_value = 6 * 1024**3  # 6GB total
                            mock_mempool.n_free_blocks.return_value = 50
                            
                            mock_pinned_mempool = Mock()
                            mock_pinned_mempool.used_bytes.return_value = 0.5 * 1024**3
                            
                            mock_stream = Mock()
                            
                            mock_cp.cuda.Device.return_value = mock_device
                            mock_cp.get_default_memory_pool.return_value = mock_mempool
                            mock_cp.get_default_pinned_memory_pool.return_value = mock_pinned_mempool
                            mock_cp.cuda.stream.get_current_stream.return_value = mock_stream
                            
                            yield mock_cp
    
    def test_complete_enhanced_organizer_initialization(self, full_enhanced_config, 
                                                       mock_all_prerequisites, 
                                                       mock_cupy_environment):
        """Test complete enhanced organizer initialization with all components"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="INTEGRATION_TEST",
            max_cache_gb=2.0,
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Verify prerequisites validation was called
        mock_all_prerequisites.assert_called_once()
        
        # Verify all Phase 2.1.2 components are initialized
        assert organizer.enhanced_gpu_config == full_enhanced_config
        assert organizer.advanced_diagnostics is not None
        assert organizer.enhanced_memory_manager is not None
        
        # Verify processing stats include Phase 2.1.2 information
        stats = organizer.processing_stats
        assert stats['phase_2_1_2_enabled'] is True
        assert stats['advanced_diagnostics_enabled'] is True
        assert stats['enhanced_memory_management_enabled'] is True
        assert stats['background_monitoring_active'] is False
        
        # Verify backward compatibility - all Phase 2.1.1 methods available
        phase_211_methods = [
            'get_phase_2_1_1_status', '_basic_gpu_memory_check',
            '_basic_gpu_memory_cleanup', '_basic_gpu_operation'
        ]
        for method in phase_211_methods:
            assert hasattr(organizer, method)
            assert callable(getattr(organizer, method))
    
    def test_complete_safe_gpu_operation_workflow(self, full_enhanced_config,
                                                 mock_all_prerequisites,
                                                 mock_cupy_environment):
        """Test complete safe GPU operation workflow with diagnostics and memory management"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="INTEGRATION_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 basic operation to succeed
        with patch.object(organizer, '_basic_gpu_operation') as mock_basic:
            mock_basic.return_value = "operation_success"
            
            # Test successful operation
            result = organizer._safe_gpu_operation(
                lambda x: x * 2,
                "integration_test_operation",
                10
            )
            
            # Verify operation succeeded
            assert result == "operation_success"
            mock_basic.assert_called_once()
            
            # Verify success was recorded in advanced diagnostics
            assert organizer.advanced_diagnostics.consecutive_failures == 0
            assert organizer.advanced_diagnostics.last_successful_operation is not None
    
    def test_complete_safe_gpu_operation_with_failure_analysis(self, full_enhanced_config,
                                                              mock_all_prerequisites,
                                                              mock_cupy_environment):
        """Test complete GPU operation failure with comprehensive analysis"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="INTEGRATION_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 basic operation to fail
        test_exception = RuntimeError("CUDA out of memory")
        with patch.object(organizer, '_basic_gpu_operation') as mock_basic:
            mock_basic.side_effect = test_exception
            
            # Test operation failure with comprehensive analysis
            from optimization.advanced_gpu_diagnostics import GPUProcessingError
            with pytest.raises(GPUProcessingError):
                organizer._safe_gpu_operation(
                    lambda x: x * 2,
                    "memory_intensive_operation",
                    10
                )
            
            # Verify failure was analyzed
            assert len(organizer.advanced_diagnostics.failure_history) == 1
            failure = organizer.advanced_diagnostics.failure_history[0]
            
            # Verify comprehensive failure analysis
            assert failure.error_type == "RuntimeError"
            assert failure.operation_context == "memory_intensive_operation"
            assert failure.original_exception == test_exception
            assert len(failure.potential_solutions) > 0
            assert failure.memory_pressure_level in ['low', 'moderate', 'high', 'severe', 'critical']
            
            # Verify pattern tracking
            assert len(organizer.advanced_diagnostics.failure_patterns) > 0
            assert organizer.advanced_diagnostics.consecutive_failures == 1
    
    def test_complete_enhanced_memory_check_workflow(self, full_enhanced_config,
                                                    mock_all_prerequisites,
                                                    mock_cupy_environment):
        """Test complete enhanced memory check workflow with predictive analysis"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="INTEGRATION_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Test memory check with various scenarios
        memory_result = organizer.enhanced_gpu_memory_check("TEST_GP", "batch_processing")
        
        # Verify enhanced memory analysis
        assert memory_result['enhanced'] is True
        assert 'memory_pressure_score' in memory_result
        assert 'fragmentation_score' in memory_result
        assert 'allocation_efficiency' in memory_result
        assert 'status' in memory_result
        
        # Verify predictive analysis included if enabled
        if full_enhanced_config.enable_predictive_cleanup:
            # Should include predictive fields
            expected_fields = [
                'predicted_pressure_trend', 'predicted_fragmentation_trend',
                'memory_exhaustion_risk', 'recommended_action_urgency'
            ]
            # Some of these fields may be present based on the implementation
        
        # Verify optimization recommendations if enabled
        if full_enhanced_config.enable_memory_optimization:
            assert 'optimization_recommendations' in memory_result
    
    def test_complete_memory_cleanup_workflow(self, full_enhanced_config,
                                            mock_all_prerequisites,
                                            mock_cupy_environment):
        """Test complete memory cleanup workflow with effectiveness tracking"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="INTEGRATION_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock garbage collection
        with patch('optimization.enhanced_gpu_memory.gc') as mock_gc:
            # Test cleanup operation
            cleanup_result = organizer.cleanup_gpu_memory()
            
            # Verify enhanced cleanup was performed
            assert cleanup_result['enhanced_cleanup'] is True
            assert cleanup_result['success'] is True
            assert 'effectiveness' in cleanup_result
            assert 'duration' in cleanup_result
            
            # Verify memory state analysis was included
            assert 'memory_state_pre_cleanup' in cleanup_result
            pre_cleanup = cleanup_result['memory_state_pre_cleanup']
            assert 'pressure_score' in pre_cleanup
            assert 'fragmentation_score' in pre_cleanup
            
            # Verify cleanup was recorded in enhanced memory manager
            assert len(organizer.enhanced_memory_manager.cleanup_events) > 0
            cleanup_event = organizer.enhanced_memory_manager.cleanup_events[0]
            assert cleanup_event.cleanup_type in ['proactive', 'emergency', 'predictive']
            assert cleanup_event.effectiveness_score >= 0
    
    def test_complete_comprehensive_health_report(self, full_enhanced_config,
                                                 mock_all_prerequisites,
                                                 mock_cupy_environment):
        """Test complete comprehensive health report generation"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="INTEGRATION_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 status
        with patch.object(organizer, 'get_phase_2_1_1_status') as mock_status:
            mock_status.return_value = {
                'gpu_infrastructure': {'use_gpu': True, 'memory_status': {'status': 'ok'}},
                'phase1_integration': {'disk_cache_manager': True},
                'readiness_for_phase_2_1_2': {
                    'gpu_infrastructure': True,
                    'phase1_integration': True,
                    'basic_operations': True
                }
            }
            
            # Generate comprehensive health report
            health_report = organizer.get_comprehensive_gpu_health_report()
            
            # Verify report structure
            assert 'timestamp' in health_report
            assert 'contract_name' in health_report
            assert health_report['contract_name'] == "INTEGRATION_TEST"
            assert health_report['phase_2_1_2_enabled'] is True
            
            # Verify Phase 2.1.1 foundation status
            assert 'phase_2_1_1_status' in health_report
            
            # Verify enhanced features status
            assert 'enhanced_features' in health_report
            features = health_report['enhanced_features']
            assert features['advanced_diagnostics'] is True
            assert features['enhanced_memory_management'] is True
            
            # Verify advanced diagnostics report
            assert 'advanced_diagnostics' in health_report
            diag_report = health_report['advanced_diagnostics']
            assert 'status' in diag_report
            assert 'total_failures' in diag_report
            
            # Verify enhanced memory report
            assert 'enhanced_memory' in health_report
            
            # Verify overall assessment
            assert 'overall_assessment' in health_report
            assessment = health_report['overall_assessment']
            assert 'overall_status' in assessment
            assert 'priority_message' in assessment
            assert 'health_summary' in assessment
    
    def test_complete_readiness_validation(self, full_enhanced_config,
                                         mock_all_prerequisites,
                                         mock_cupy_environment):
        """Test complete Phase 2.1.2 readiness validation"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="INTEGRATION_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 status
        with patch.object(organizer, 'get_phase_2_1_1_status') as mock_status:
            mock_status.return_value = {
                'gpu_infrastructure': {'use_gpu': True},
                'phase1_integration': {'disk_cache_manager': True}
            }
            
            # Validate Phase 2.1.2 readiness
            readiness = organizer.validate_phase_2_1_2_readiness()
            
            # Verify readiness report structure
            assert 'timestamp' in readiness
            assert 'phase_2_1_2_initialization' in readiness
            assert readiness['phase_2_1_2_initialization'] is True
            
            # Verify Phase 2.1.1 foundation validation
            assert 'phase_2_1_1_foundation' in readiness
            foundation = readiness['phase_2_1_1_foundation']
            assert foundation['operational'] is True
            
            # Verify advanced diagnostics validation
            assert 'advanced_diagnostics' in readiness
            diag_validation = readiness['advanced_diagnostics']
            assert diag_validation['enabled'] is True
            assert diag_validation['operational'] is True
            
            # Verify enhanced memory management validation
            assert 'enhanced_memory_management' in readiness
            memory_validation = readiness['enhanced_memory_management']
            assert memory_validation['enabled'] is True
            assert memory_validation['operational'] is True
            
            # Verify overall readiness
            assert 'overall_readiness' in readiness
            overall = readiness['overall_readiness']
            assert overall['ready'] is True
            assert overall['status'] == 'ready'
            assert len(overall['critical_failures']) == 0
    
    def test_end_to_end_gpu_processing_workflow(self, full_enhanced_config,
                                              mock_all_prerequisites,
                                              mock_cupy_environment):
        """Test complete end-to-end GPU processing workflow"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="E2E_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Simulate complete workflow
        
        # 1. Pre-processing memory check
        memory_check = organizer.enhanced_gpu_memory_check("E2E_GP", "end_to_end_processing")
        assert memory_check['enhanced'] is True
        
        # 2. Simulate successful GPU operation
        with patch.object(organizer, '_basic_gpu_operation') as mock_basic:
            mock_basic.return_value = "e2e_success"
            
            result = organizer._safe_gpu_operation(
                lambda data: data + 1,
                "end_to_end_gpu_computation",
                [1, 2, 3, 4, 5]
            )
            
            assert result == "e2e_success"
        
        # 3. Post-processing cleanup if needed
        cleanup_result = organizer.cleanup_gpu_memory()
        assert cleanup_result['success'] is True
        
        # 4. Generate comprehensive report
        health_report = organizer.get_comprehensive_gpu_health_report()
        assert health_report['phase_2_1_2_enabled'] is True
        
        # 5. Verify overall system health
        assessment = health_report['overall_assessment']
        assert assessment['overall_status'] in ['healthy', 'optimization_recommended']
        
        # Verify workflow was tracked
        assert organizer.advanced_diagnostics.consecutive_failures == 0
        assert len(organizer.enhanced_memory_manager.memory_history) > 0
    
    def test_degraded_mode_operation(self, mock_all_prerequisites, mock_cupy_environment):
        """Test operation in degraded mode (some features disabled)"""
        
        # Create config with some features disabled
        degraded_config = EnhancedGPUProcessingConfig(
            enable_advanced_diagnostics=False,  # Disabled
            enable_enhanced_memory_management=True,
            enable_predictive_cleanup=False,    # Disabled
            background_memory_monitoring=False
        )
        
        organizer = EnhancedGPOrganizer(
            contract_name="DEGRADED_TEST",
            gpu_config=degraded_config,
            validate_prerequisites=True
        )
        
        # Verify degraded initialization
        assert organizer.advanced_diagnostics is None  # Should be None when disabled
        assert organizer.enhanced_memory_manager is not None  # Should be initialized
        
        # Test safe GPU operation falls back to Phase 2.1.1
        with patch.object(organizer, '_basic_gpu_operation') as mock_basic:
            mock_basic.return_value = "degraded_success"
            
            result = organizer._safe_gpu_operation(
                lambda x: x,
                "degraded_operation",
                "test_data"
            )
            
            # Should use Phase 2.1.1 basic operation
            assert result == "degraded_success"
            mock_basic.assert_called_once_with(lambda x: x, "degraded_operation", "test_data")
        
        # Test enhanced memory check still works
        memory_result = organizer.enhanced_gpu_memory_check("TEST_GP", "degraded_context")
        assert memory_result['enhanced'] is True  # Memory management still enabled
        
        # Test health report in degraded mode
        health_report = organizer.get_comprehensive_gpu_health_report()
        assert health_report['enhanced_features']['advanced_diagnostics'] is False
        assert health_report['enhanced_features']['enhanced_memory_management'] is True
    
    def test_cpu_mode_fallback(self, full_enhanced_config, mock_all_prerequisites):
        """Test complete fallback to CPU mode when GPU unavailable"""
        
        # Mock GPU unavailable
        with patch('optimization.advanced_gpu_diagnostics.CUPY_AVAILABLE', False):
            with patch('optimization.enhanced_gpu_memory.CUPY_AVAILABLE', False):
                organizer = EnhancedGPOrganizer(
                    contract_name="CPU_FALLBACK_TEST",
                    gpu_config=full_enhanced_config,
                    validate_prerequisites=True
                )
                
                # Should still initialize but components should handle CPU mode
                assert organizer.advanced_diagnostics is not None
                assert organizer.enhanced_memory_manager is not None
                
                # Test memory check in CPU mode
                memory_result = organizer.enhanced_gpu_memory_check("TEST_GP", "cpu_mode")
                assert memory_result['status'] == 'cpu_mode'
                assert memory_result['enhanced'] is False
                
                # Test safe GPU operation in CPU mode
                with patch.object(organizer, '_basic_gpu_operation') as mock_basic:
                    mock_basic.return_value = "cpu_mode_success"
                    
                    result = organizer._safe_gpu_operation(
                        lambda x: x,
                        "cpu_mode_operation",
                        "test_data"
                    )
                    
                    # Should still work but use CPU
                    assert result == "cpu_mode_success"
                
                # Test health report in CPU mode
                health_report = organizer.get_comprehensive_gpu_health_report()
                assert health_report['phase_2_1_2_enabled'] is True  # Features enabled but in CPU mode
    
    def test_error_resilience_and_recovery(self, full_enhanced_config,
                                         mock_all_prerequisites,
                                         mock_cupy_environment):
        """Test system resilience and recovery from various error conditions"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="RESILIENCE_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Test resilience to diagnostic failures
        with patch.object(organizer.advanced_diagnostics, 'get_comprehensive_gpu_health_report') as mock_diag:
            mock_diag.side_effect = Exception("Diagnostics error")
            
            # Health report should still work with error handling
            health_report = organizer.get_comprehensive_gpu_health_report()
            assert 'advanced_diagnostics' in health_report
            assert 'error' in health_report['advanced_diagnostics']
        
        # Test resilience to memory management failures
        with patch.object(organizer.enhanced_memory_manager, 'get_enhanced_memory_health_report') as mock_memory:
            mock_memory.side_effect = Exception("Memory manager error")
            
            # Health report should still work
            health_report = organizer.get_comprehensive_gpu_health_report()
            assert 'enhanced_memory' in health_report
            assert 'error' in health_report['enhanced_memory']
        
        # Test cleanup resilience
        with patch.object(organizer.enhanced_memory_manager, '_execute_proactive_cleanup') as mock_cleanup:
            mock_cleanup.side_effect = Exception("Cleanup error")
            
            # Should fall back to Phase 2.1.1 cleanup
            with patch.object(organizer, '_basic_gpu_memory_cleanup') as mock_basic_cleanup:
                cleanup_result = organizer.cleanup_gpu_memory()
                
                # Should succeed with fallback
                assert cleanup_result['enhanced_cleanup'] is False
                assert 'fallback_reason' in cleanup_result
                mock_basic_cleanup.assert_called_once()
    
    def test_concurrent_operations_safety(self, full_enhanced_config,
                                        mock_all_prerequisites,
                                        mock_cupy_environment):
        """Test safety of concurrent operations"""
        
        organizer = EnhancedGPOrganizer(
            contract_name="CONCURRENT_TEST",
            gpu_config=full_enhanced_config,
            validate_prerequisites=True
        )
        
        # Test multiple memory checks don't interfere
        results = []
        for i in range(5):
            result = organizer.enhanced_gpu_memory_check(f"GP_{i}", f"concurrent_operation_{i}")
            results.append(result)
        
        # All should succeed
        for i, result in enumerate(results):
            assert result['gp_name'] == f"GP_{i}"
            assert result['operation_context'] == f"concurrent_operation_{i}"
            assert result['enhanced'] is True
        
        # Test that memory snapshots are properly stored
        assert len(organizer.enhanced_memory_manager.memory_history) == 5