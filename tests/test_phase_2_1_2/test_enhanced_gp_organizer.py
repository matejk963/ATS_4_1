"""
Test Enhanced GPOrganizer (Phase 2.1.2 Integration)

Tests the complete Phase 2.1.2 integration including:
- Enhanced GPU processing configuration
- Advanced GPU diagnostics integration
- Enhanced memory management integration
- Backward compatibility with Phase 2.1.1
- Comprehensive health reporting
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


class TestEnhancedGPUProcessingConfig:
    """Test Enhanced GPU Processing Configuration"""
    
    def test_enhanced_config_creation_default(self):
        """Test creating enhanced config with default values"""
        config = EnhancedGPUProcessingConfig()
        
        # Phase 2.1.1 compatibility
        assert config.use_gpu is True
        assert config.development_mode is True
        assert config.max_memory_pool_gb == 4.0
        assert config.gpu_memory_threshold_warning == 0.75
        assert config.gpu_memory_threshold_cleanup == 0.85
        assert config.track_failure_patterns is True
        
        # Phase 2.1.2 enhancements
        assert config.enable_advanced_diagnostics is True
        assert config.enable_enhanced_memory_management is True
        assert config.enable_predictive_cleanup is True
        assert config.monitor_fragmentation is True
        assert config.enable_memory_optimization is True
        assert config.background_memory_monitoring is True
        assert config.alert_on_recurring_failures == 3
        assert config.log_memory_state_on_failure is True
        assert config.gpu_memory_threshold_emergency == 0.95
    
    def test_enhanced_config_creation_custom(self):
        """Test creating enhanced config with custom values"""
        config = EnhancedGPUProcessingConfig(
            use_gpu=False,
            development_mode=False,
            enable_advanced_diagnostics=False,
            enable_enhanced_memory_management=False,
            background_memory_monitoring=False,
            alert_on_recurring_failures=5,
            gpu_memory_threshold_emergency=0.98
        )
        
        # Verify custom values
        assert config.use_gpu is False
        assert config.development_mode is False
        assert config.enable_advanced_diagnostics is False
        assert config.enable_enhanced_memory_management is False
        assert config.background_memory_monitoring is False
        assert config.alert_on_recurring_failures == 5
        assert config.gpu_memory_threshold_emergency == 0.98
    
    def test_backward_compatibility_with_phase_2_1_1(self):
        """Test that enhanced config is backward compatible with Phase 2.1.1"""
        config = EnhancedGPUProcessingConfig()
        
        # Test that all Phase 2.1.1 attributes exist and are accessible
        phase_2_1_1_attrs = [
            'use_gpu', 'development_mode', 'performance_logging',
            'max_memory_pool_gb', 'gpu_memory_threshold_warning',
            'gpu_memory_threshold_cleanup', 'track_failure_patterns'
        ]
        
        for attr in phase_2_1_1_attrs:
            assert hasattr(config, attr), f"Missing Phase 2.1.1 attribute: {attr}"
            assert getattr(config, attr) is not None


class TestEnhancedGPOrganizer:
    """Test Enhanced GPOrganizer with Phase 2.1.2 features"""
    
    @pytest.fixture
    def enhanced_config(self):
        """Create enhanced config for testing"""
        return EnhancedGPUProcessingConfig(
            development_mode=True,
            enable_advanced_diagnostics=True,
            enable_enhanced_memory_management=True,
            background_memory_monitoring=False  # Disable for testing
        )
    
    @pytest.fixture
    def mock_prerequisites_validation(self):
        """Mock prerequisites validation to always pass"""
        with patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites') as mock_validate:
            mock_validate.return_value = True
            yield mock_validate
    
    def test_enhanced_gp_organizer_creation(self, enhanced_config, mock_prerequisites_validation):
        """Test creating Enhanced GPOrganizer"""
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            max_cache_gb=1.0,
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Verify basic attributes
        assert organizer.contract_name == "TEST_CONTRACT"
        assert organizer.max_cache_gb == 1.0
        assert organizer.enhanced_gpu_config == enhanced_config
        
        # Verify Phase 2.1.2 components are initialized
        assert hasattr(organizer, 'advanced_diagnostics')
        assert hasattr(organizer, 'enhanced_memory_manager')
        
        # Verify processing stats include Phase 2.1.2 info
        assert 'phase_2_1_2_enabled' in organizer.processing_stats
        assert organizer.processing_stats['phase_2_1_2_enabled'] is True
        assert 'advanced_diagnostics_enabled' in organizer.processing_stats
        assert 'enhanced_memory_management_enabled' in organizer.processing_stats
    
    def test_prerequisites_validation_required(self):
        """Test that prerequisites validation is enforced"""
        with patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites') as mock_validate:
            mock_validate.side_effect = RuntimeError("Prerequisites not met")
            
            with pytest.raises(RuntimeError, match="Cannot initialize Phase 2.1.2"):
                EnhancedGPOrganizer(
                    contract_name="TEST_CONTRACT",
                    validate_prerequisites=True
                )
    
    def test_prerequisites_validation_can_be_disabled(self, enhanced_config):
        """Test that prerequisites validation can be disabled for testing"""
        # Should not raise error even if validation would fail
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=False
        )
        
        assert organizer.contract_name == "TEST_CONTRACT"
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_safe_gpu_operation_enhanced(self, mock_validate, enhanced_config):
        """Test enhanced safe GPU operation"""
        mock_validate.return_value = True
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock the advanced diagnostics
        mock_diagnostics = Mock()
        mock_diagnostics.enhanced_safe_gpu_operation.return_value = "test_result"
        organizer.advanced_diagnostics = mock_diagnostics
        
        # Test operation
        result = organizer._safe_gpu_operation(
            lambda x: x * 2, 
            "test_operation", 
            5
        )
        
        # Verify advanced diagnostics was used
        mock_diagnostics.enhanced_safe_gpu_operation.assert_called_once()
        assert result == "test_result"
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_safe_gpu_operation_fallback(self, mock_validate, enhanced_config):
        """Test safe GPU operation falls back to Phase 2.1.1 when diagnostics disabled"""
        mock_validate.return_value = True
        
        # Disable advanced diagnostics
        enhanced_config.enable_advanced_diagnostics = False
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock the Phase 2.1.1 basic operation
        with patch.object(organizer, '_basic_gpu_operation') as mock_basic:
            mock_basic.return_value = "basic_result"
            
            result = organizer._safe_gpu_operation(
                lambda x: x * 2, 
                "test_operation", 
                5
            )
            
            # Verify Phase 2.1.1 basic operation was used
            mock_basic.assert_called_once_with(lambda x: x * 2, "test_operation", 5)
            assert result == "basic_result"
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_enhanced_gpu_memory_check(self, mock_validate, enhanced_config):
        """Test enhanced GPU memory check"""
        mock_validate.return_value = True
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock the enhanced memory manager
        mock_memory_manager = Mock()
        mock_memory_manager.check_enhanced_gpu_memory_before_gp.return_value = {
            'status': 'optimal',
            'enhanced': True,
            'memory_pressure_score': 0.3
        }
        organizer.enhanced_memory_manager = mock_memory_manager
        
        # Test memory check
        result = organizer.enhanced_gpu_memory_check("TEST_GP", "test_context")
        
        # Verify enhanced memory management was used
        mock_memory_manager.check_enhanced_gpu_memory_before_gp.assert_called_once_with(
            "TEST_GP", "test_context"
        )
        assert result['status'] == 'optimal'
        assert result['enhanced'] is True
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_enhanced_gpu_memory_check_fallback(self, mock_validate, enhanced_config):
        """Test enhanced GPU memory check falls back to Phase 2.1.1"""
        mock_validate.return_value = True
        
        # Disable enhanced memory management
        enhanced_config.enable_enhanced_memory_management = False
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 basic memory check
        with patch.object(organizer, '_basic_gpu_memory_check') as mock_basic:
            mock_basic.return_value = {'status': 'ok', 'gpu_enabled': True}
            
            result = organizer.enhanced_gpu_memory_check("TEST_GP", "test_context")
            
            # Verify Phase 2.1.1 fallback was used
            mock_basic.assert_called_once()
            assert result['enhanced'] is False
            assert 'fallback_reason' in result
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_comprehensive_gpu_health_report(self, mock_validate, enhanced_config):
        """Test comprehensive GPU health report generation"""
        mock_validate.return_value = True
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 status
        with patch.object(organizer, 'get_phase_2_1_1_status') as mock_status:
            mock_status.return_value = {
                'gpu_infrastructure': {'use_gpu': True},
                'readiness_for_phase_2_1_2': {
                    'gpu_infrastructure': True,
                    'phase1_integration': True,
                    'basic_operations': True
                }
            }
            
            # Mock advanced diagnostics report
            mock_diagnostics = Mock()
            mock_diagnostics.get_comprehensive_gpu_health_report.return_value = {
                'status': 'excellent',
                'recommendations': ['Continue monitoring']
            }
            organizer.advanced_diagnostics = mock_diagnostics
            
            # Mock enhanced memory report
            mock_memory_manager = Mock()
            mock_memory_manager.get_enhanced_memory_health_report.return_value = {
                'status': 'good',
                'recommendations': ['Optimal memory usage']
            }
            organizer.enhanced_memory_manager = mock_memory_manager
            
            # Generate report
            report = organizer.get_comprehensive_gpu_health_report()
            
            # Verify report structure
            assert 'timestamp' in report
            assert 'contract_name' in report
            assert 'phase_2_1_1_status' in report
            assert 'phase_2_1_2_enabled' in report
            assert 'enhanced_features' in report
            assert 'advanced_diagnostics' in report
            assert 'enhanced_memory' in report
            assert 'overall_assessment' in report
            
            # Verify enhanced features info
            assert report['enhanced_features']['advanced_diagnostics'] is True
            assert report['enhanced_features']['enhanced_memory_management'] is True
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_validate_phase_2_1_2_readiness(self, mock_validate, enhanced_config):
        """Test Phase 2.1.2 readiness validation"""
        mock_validate.return_value = True
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 status
        with patch.object(organizer, 'get_phase_2_1_1_status') as mock_status:
            mock_status.return_value = {
                'gpu_infrastructure': {'use_gpu': True},
                'phase1_integration': {'disk_cache_manager': True}
            }
            
            # Mock component health reports
            if organizer.advanced_diagnostics:
                organizer.advanced_diagnostics.get_comprehensive_gpu_health_report = Mock(
                    return_value={'status': 'excellent'}
                )
            
            if organizer.enhanced_memory_manager:
                organizer.enhanced_memory_manager.get_enhanced_memory_health_report = Mock(
                    return_value={'status': 'good', 'monitoring_active': False}
                )
            
            # Validate readiness
            readiness = organizer.validate_phase_2_1_2_readiness()
            
            # Verify readiness structure
            assert 'timestamp' in readiness
            assert 'phase_2_1_2_initialization' in readiness
            assert 'phase_2_1_1_foundation' in readiness
            assert 'advanced_diagnostics' in readiness
            assert 'enhanced_memory_management' in readiness
            assert 'overall_readiness' in readiness
            
            # Should be ready if all components initialized successfully
            if (organizer.advanced_diagnostics and organizer.enhanced_memory_manager):
                assert readiness['overall_readiness']['ready'] is True
                assert readiness['overall_readiness']['status'] == 'ready'
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_cleanup_gpu_memory_enhanced(self, mock_validate, enhanced_config):
        """Test enhanced GPU memory cleanup"""
        mock_validate.return_value = True
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock enhanced memory manager
        mock_memory_manager = Mock()
        mock_memory_manager._capture_enhanced_memory_state.return_value = {
            'memory_pressure_score': 0.7,
            'fragmentation_score': 0.4,
            'device_usage_ratio': 0.6
        }
        mock_memory_manager._execute_proactive_cleanup.return_value = {
            'success': True,
            'effectiveness': 0.8,
            'duration': 0.5
        }
        organizer.enhanced_memory_manager = mock_memory_manager
        
        # Test cleanup
        result = organizer.cleanup_gpu_memory()
        
        # Verify enhanced cleanup was used
        assert result['enhanced_cleanup'] is True
        assert result['success'] is True
        assert 'memory_state_pre_cleanup' in result
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_cleanup_gpu_memory_fallback(self, mock_validate, enhanced_config):
        """Test GPU memory cleanup falls back to Phase 2.1.1"""
        mock_validate.return_value = True
        
        # Disable enhanced memory management
        enhanced_config.enable_enhanced_memory_management = False
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 basic cleanup
        with patch.object(organizer, '_basic_gpu_memory_cleanup') as mock_cleanup:
            mock_cleanup.return_value = None  # Basic cleanup returns None
            
            result = organizer.cleanup_gpu_memory()
            
            # Verify Phase 2.1.1 fallback was used
            mock_cleanup.assert_called_once()
            assert result['enhanced_cleanup'] is False
            assert result['cleanup_type'] == 'basic_phase_2_1_1'
            assert result['success'] is True
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_backward_compatibility_with_phase_2_1_1(self, mock_validate, enhanced_config):
        """Test complete backward compatibility with Phase 2.1.1 interfaces"""
        mock_validate.return_value = True
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Test all Phase 2.1.1 methods are available
        phase_2_1_1_methods = [
            'get_phase_2_1_1_status',
            '_basic_gpu_memory_check',
            '_basic_gpu_memory_cleanup',
            '_basic_gpu_operation',
            '_setup_gpu_infrastructure',
            '_setup_phase1_integration'
        ]
        
        for method_name in phase_2_1_1_methods:
            assert hasattr(organizer, method_name), f"Missing Phase 2.1.1 method: {method_name}"
            assert callable(getattr(organizer, method_name)), f"Method {method_name} is not callable"
        
        # Test Phase 2.1.1 attributes are available
        phase_2_1_1_attrs = [
            'contract_name', 'max_cache_gb', 'use_gpu', 'array_module',
            'disk_cache_manager', 'signature_generator', 'parameter_extractor',
            'processing_stats', 'logger'
        ]
        
        for attr_name in phase_2_1_1_attrs:
            assert hasattr(organizer, attr_name), f"Missing Phase 2.1.1 attribute: {attr_name}"
    
    @patch('optimization.phase_2_1_2_gpu_organizer.validate_phase_211_prerequisites')
    def test_enhanced_failure_reporting(self, mock_validate, enhanced_config):
        """Test enhanced GPU failure reporting"""
        mock_validate.return_value = True
        
        organizer = EnhancedGPOrganizer(
            contract_name="TEST_CONTRACT",
            gpu_config=enhanced_config,
            validate_prerequisites=True
        )
        
        # Mock Phase 2.1.1 basic memory check
        with patch.object(organizer, '_basic_gpu_memory_check') as mock_basic:
            mock_basic.return_value = {'status': 'ok', 'gpu_enabled': True}
            
            # Mock advanced diagnostics with failure data
            mock_diagnostics = Mock()
            mock_diagnostics.failure_patterns = {'memory_exhausted:OutOfMemoryError': 2}
            mock_diagnostics.context_patterns = {'batch_processing:memory_exhausted': 1}
            mock_diagnostics.consecutive_failures = 0
            mock_diagnostics.memory_pressure_events = []
            mock_diagnostics.performance_degradation_events = []
            mock_diagnostics.session_start_time = time.time() - 3600  # 1 hour ago
            mock_diagnostics.failure_history = []
            mock_diagnostics.last_successful_operation = None
            organizer.advanced_diagnostics = mock_diagnostics
            
            # Get failure report
            report = organizer.get_gpu_failure_report()
            
            # Verify enhanced reporting
            assert 'enhanced_failure_analysis' in report
            assert 'enhanced_diagnostics_available' in report
            assert report['enhanced_diagnostics_available'] is True
            
            enhanced_analysis = report['enhanced_failure_analysis']
            assert 'failure_patterns' in enhanced_analysis
            assert 'context_patterns' in enhanced_analysis
            assert 'consecutive_failures' in enhanced_analysis
            assert 'session_duration_minutes' in enhanced_analysis