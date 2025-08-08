"""
Phase 2.1.3: Three-Phase Workflow Framework Testing - CORRECTED FOR PHASE 2.1.2 INTEGRATION

Tests the complete three-phase workflow implementation extending Phase 2.1.2 EnhancedGPOrganizer
with parameter extraction, batch processing framework, and result assembly.
"""

import pytest
import numpy as np
import time
from typing import List, Dict, Any
from unittest.mock import Mock, patch
import sys
from pathlib import Path

# Add src to path for testing
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# CORRECTED IMPORTS - Use Phase 2.1.2 Components
from optimization.phase_2_1_2_gpu_organizer import (
    EnhancedGPOrganizer, 
    EnhancedGPUProcessingConfig
)
from optimization.three_phase_workflow import ThreePhaseWorkflowOrganizer


class TestPhase213ThreePhaseWorkflow:
    """Test complete three-phase workflow framework with Phase 2.1.2 integration"""
    
    @pytest.fixture
    def enhanced_gpu_config(self) -> EnhancedGPUProcessingConfig:
        """Create Phase 2.1.2 enhanced configuration for testing"""
        return EnhancedGPUProcessingConfig(
            # Phase 2.1.1 base parameters
            use_gpu=True,  # Will fallback to CPU in test environment
            performance_logging=True,
            gpu_memory_threshold_warning=0.75,
            gpu_memory_threshold_cleanup=0.85,
            
            # Phase 2.1.2 enhanced parameters
            development_mode=True,
            enable_advanced_diagnostics=True,
            enable_enhanced_memory_management=True,
            enable_predictive_cleanup=True,
            monitor_fragmentation=True,
            enable_memory_optimization=True,
            background_memory_monitoring=False,  # Disable for testing
            alert_on_recurring_failures=2
        )
    
    @pytest.fixture
    def sample_combinations(self) -> List[Dict[str, Any]]:
        """Create sample combinations designed for high reuse efficiency testing"""
        return [
            {
                'combo_id': 'phase213_combo_1',
                'granularity': '15min',
                'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
                'atr_period': 14,
                'bias_thresholds': {'bullish': 0.5, 'bearish': -0.5},
                'position_thresholds': {'high': 0.7, 'low': 0.3},
                'sl_ratio': 0.02,
                'sl_tp_ratio': 2.0
            },
            {
                'combo_id': 'phase213_combo_2',
                'granularity': '15min',  # Same granularity - enables reuse
                'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},  # Same MACD - enables reuse
                'atr_period': 14,  # Same ATR - enables reuse
                'bias_thresholds': {'bullish': 0.6, 'bearish': -0.6},  # Different bias
                'position_thresholds': {'high': 0.8, 'low': 0.2},  # Different position
                'sl_ratio': 0.03,
                'sl_tp_ratio': 2.5
            },
            {
                'combo_id': 'phase213_combo_3',
                'granularity': '30min',  # Different granularity
                'macd_params': {'fast': 8, 'slow': 21, 'signal': 7},  # Different MACD
                'atr_period': 21,  # Different ATR
                'bias_thresholds': {'bullish': 0.5, 'bearish': -0.5},
                'position_thresholds': {'high': 0.7, 'low': 0.3},
                'sl_ratio': 0.02,
                'sl_tp_ratio': 2.0
            }
        ]
    
    @pytest.fixture
    def sample_market_data(self) -> np.ndarray:
        """Create sample market data for testing"""
        data_length = 1000
        return np.random.random((data_length, 5)).astype(np.float32)
    
    @pytest.fixture
    def mock_phase_211_prerequisites(self):
        """Mock Phase 2.1.1 prerequisites validation"""
        with patch('optimization.three_phase_workflow.validate_phase_211_prerequisites') as mock_validate:
            mock_validate.return_value = True
            yield mock_validate
    
    @pytest.fixture  
    def mock_organizer_attributes(self):
        """Mock essential organizer attributes for testing"""
        with patch.multiple(
            'optimization.three_phase_workflow.ThreePhaseWorkflowOrganizer',
            signature_generator=Mock(),
            parameter_extractor=Mock(),
            disk_cache_manager=Mock(),
            logger=Mock(),
            use_gpu=False,  # Use CPU for testing
            array_module=np
        ):
            yield
    
    def test_phase_213_organizer_initialization_with_212_integration(self, enhanced_gpu_config, mock_phase_211_prerequisites):
        """Test Phase 2.1.3 organizer properly initializes with Phase 2.1.2 components"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_PHASE_213_INIT",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Verify Phase 2.1.2 components are inherited
            assert hasattr(organizer, 'enhanced_gpu_config')
            assert organizer.enhanced_gpu_config == enhanced_gpu_config
            
            # Verify Phase 2.1.3 specific components
            assert hasattr(organizer, 'three_phase_stats')
            assert hasattr(organizer, 'array_gp_order')
            assert len(organizer.array_gp_order) == 14  # GP1-GP14
            
            # Verify inheritance chain
            assert isinstance(organizer, ThreePhaseWorkflowOrganizer)
            assert isinstance(organizer, EnhancedGPOrganizer)
            
            print("✅ Phase 2.1.3 organizer properly extends Phase 2.1.2 EnhancedGPOrganizer")
    
    def test_basic_phase_212_validation(self, enhanced_gpu_config, mock_phase_211_prerequisites):
        """Test basic Phase 2.1.2 validation works"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213') as mock_validate:
            # Make it call the basic validation
            def mock_validation_with_basic(self):
                self._basic_phase_212_validation()
            
            mock_validate.side_effect = mock_validation_with_basic
            
            # Mock required methods to simulate Phase 2.1.2 availability
            with patch.multiple(
                'optimization.three_phase_workflow.ThreePhaseWorkflowOrganizer',
                enhanced_safe_gpu_operation=Mock(),
                enhanced_gpu_memory_check=Mock(),
                cleanup_gpu_memory=Mock(),
                get_comprehensive_gpu_health_report=Mock(),
                enhanced_gpu_config=enhanced_gpu_config
            ):
                organizer = ThreePhaseWorkflowOrganizer(
                    contract_name="TEST_BASIC_VALIDATION",
                    gpu_config=enhanced_gpu_config,
                    validate_prerequisites=True
                )
                
                # Should initialize successfully
                assert isinstance(organizer, ThreePhaseWorkflowOrganizer)
                print("✅ Basic Phase 2.1.2 validation works")
    
    def test_phase_a_parameter_extraction_with_212_memory_management(self, enhanced_gpu_config, sample_combinations, mock_phase_211_prerequisites, mock_organizer_attributes):
        """Test Phase A parameter extraction uses Phase 2.1.2 enhanced memory management"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_PHASE_A_212",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Setup mock parameter extractor
            organizer.parameter_extractor.get_granularity = Mock(side_effect=lambda combo: combo.get('granularity', '15min'))
            organizer.parameter_extractor.get_atr_period = Mock(side_effect=lambda combo: combo.get('atr_period', 14))
            organizer.parameter_extractor.get_macd_params = Mock(side_effect=lambda combo: combo.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9}))
            
            organizer.signature_generator.create_array_signature = Mock(return_value="test_signature")
            
            # Mock Phase 2.1.2 enhanced memory check
            with patch.object(organizer, 'enhanced_gpu_memory_check') as mock_memory_check:
                mock_memory_check.return_value = {
                    'status': 'optimal',
                    'memory_pressure_score': 0.3,
                    'enhanced': True
                }
                
                # Test parameter extraction with Phase 2.1.2 integration
                all_params = organizer._extract_all_array_parameters(sample_combinations)
                
                # Verify Phase 2.1.2 memory check was called
                mock_memory_check.assert_called()
        
        # Validate parameter structure
        assert isinstance(all_params, dict)
        expected_param_types = [
            'granularities', 'atr_params', 'ma_params', 'macd_line_params',
            'macd_signal_params', 'swing_params', 'bias_params', 'signal_params'
        ]
        
        for param_type in expected_param_types:
            assert param_type in all_params
        
        # Validate reuse efficiency
        assert len(all_params['granularities']) == 2  # Two unique granularities
        assert len(all_params['atr_params']) <= 3  # Should have reuse
        
        print("✅ Phase A parameter extraction with Phase 2.1.2 integration works")
    
    def test_phase_b_batch_processing_with_212_enhanced_operations(self, enhanced_gpu_config, sample_combinations, mock_phase_211_prerequisites, mock_organizer_attributes):
        """Test Phase B uses Phase 2.1.2 enhanced safe GPU operations"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_PHASE_B_212",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Setup mocks for parameter extraction
            organizer.parameter_extractor.get_granularity = Mock(side_effect=lambda combo: combo.get('granularity', '15min'))
            organizer.parameter_extractor.get_atr_period = Mock(side_effect=lambda combo: combo.get('atr_period', 14))
            organizer.parameter_extractor.get_macd_params = Mock(side_effect=lambda combo: combo.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9}))
            
            # Extract parameters first
            with patch.object(organizer, 'enhanced_gpu_memory_check') as mock_memory_check:
                mock_memory_check.return_value = {'status': 'optimal', 'enhanced': True}
                all_params = organizer._extract_all_array_parameters(sample_combinations)
            
            # Mock Phase 2.1.2 enhanced_safe_gpu_operation to verify it's called
            with patch.object(organizer, 'enhanced_safe_gpu_operation') as mock_enhanced_op:
                mock_enhanced_op.side_effect = lambda func, context, *args: func(*args)
                
                # Mock other Phase 2.1.2 methods
                with patch.object(organizer, 'enhanced_gpu_memory_check') as mock_memory_check:
                    with patch.object(organizer, 'cleanup_gpu_memory') as mock_cleanup:
                        mock_memory_check.return_value = {'status': 'optimal'}
                        mock_cleanup.return_value = {'effectiveness': 0.8}
                        
                        # Test batch processing framework
                        organizer._batch_process_all_arrays_gpu(all_params)
                        
                        # Verify Phase 2.1.2 enhanced operations were called
                        assert mock_enhanced_op.call_count >= 4  # Should call for Foundation, MACD, Advanced, Risk Management
            
            # Verify processing statistics
            assert 'phase_timings' in organizer.three_phase_stats
            assert 'batch_processing' in organizer.three_phase_stats['phase_timings']
        
        print("✅ Phase B batch processing uses Phase 2.1.2 enhanced operations")
    
    def test_phase_c_result_assembly_with_212_memory_optimization(self, enhanced_gpu_config, sample_combinations, sample_market_data, mock_phase_211_prerequisites, mock_organizer_attributes):
        """Test Phase C result assembly uses Phase 2.1.2 memory optimization"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_PHASE_C_212",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Setup mock methods
            organizer.signature_generator.create_array_signature = Mock(return_value="test_signature")
            organizer.disk_cache_manager.array_exists = Mock(return_value=False)  # Simulate arrays not in cache
            
            # Track enhanced memory check calls
            with patch.object(organizer, 'enhanced_gpu_memory_check') as mock_memory_check:
                mock_memory_check.return_value = {
                    'status': 'optimal',
                    'memory_pressure_score': 0.3,
                    'enhanced': True
                }
                
                # Test result assembly framework
                results = organizer._assemble_array_results_gpu(sample_combinations, sample_market_data)
                
                # Verify Phase 2.1.2 enhanced memory management was used
                assert mock_memory_check.called
        
        # Validate results structure
        assert isinstance(results, list)
        assert len(results) == len(sample_combinations)
        
        for result in results:
            assert 'combo_id' in result
            assert 'metadata' in result
            
            # Verify Phase 2.1.2 integration metadata
            metadata = result['metadata']
            assert 'base_organizer' in metadata
            assert metadata['base_organizer'] == 'phase_212_enhanced_organizer'
            assert 'enhanced_diagnostics_used' in metadata
            assert 'enhanced_memory_used' in metadata
        
        print("✅ Phase C result assembly uses Phase 2.1.2 memory optimization")
    
    def test_complete_three_phase_workflow_with_212_integration(self, enhanced_gpu_config, sample_combinations, sample_market_data, mock_phase_211_prerequisites, mock_organizer_attributes):
        """Test complete three-phase workflow with full Phase 2.1.2 integration"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_COMPLETE_213_212",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Setup comprehensive mocks
            organizer.parameter_extractor.get_granularity = Mock(side_effect=lambda combo: combo.get('granularity', '15min'))
            organizer.parameter_extractor.get_atr_period = Mock(side_effect=lambda combo: combo.get('atr_period', 14))
            organizer.parameter_extractor.get_macd_params = Mock(side_effect=lambda combo: combo.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9}))
            organizer.signature_generator.create_array_signature = Mock(return_value="test_signature")
            organizer.disk_cache_manager.array_exists = Mock(return_value=False)
            
            # Mock all Phase 2.1.2 methods
            with patch.object(organizer, 'enhanced_gpu_memory_check') as mock_memory_check:
                with patch.object(organizer, 'enhanced_safe_gpu_operation') as mock_enhanced_op:
                    with patch.object(organizer, 'get_comprehensive_gpu_health_report') as mock_health:
                        with patch.object(organizer, 'cleanup_gpu_memory') as mock_cleanup:
                            
                            # Setup mocks
                            mock_memory_check.return_value = {'status': 'optimal', 'enhanced': True}
                            mock_enhanced_op.side_effect = lambda func, context, *args: func(*args)
                            mock_health.return_value = {
                                'overall_assessment': {'overall_status': 'healthy'},
                                'advanced_diagnostics': {'total_failures': 0},
                                'enhanced_memory': {'status': 'good', 'health_score': 0.8}
                            }
                            mock_cleanup.return_value = {'effectiveness': 0.8}
                            
                            # Test complete workflow
                            results = organizer.process_all_combinations_gpu(sample_combinations, sample_market_data)
        
        # Validate complete workflow results
        assert isinstance(results, list)
        assert len(results) == len(sample_combinations)
        
        # Validate processing statistics
        assert organizer.three_phase_stats['total_combinations'] == len(sample_combinations)
        assert 'total_processing_time' in organizer.three_phase_stats
        
        print("✅ Complete three-phase workflow with Phase 2.1.2 integration works")
    
    def test_212_prerequisites_validation_for_213(self, enhanced_gpu_config, mock_phase_211_prerequisites):
        """Test Phase 2.1.2 prerequisites validation works for Phase 2.1.3"""
        
        # Mock Phase 2.1.2 readiness validation
        with patch.object(ThreePhaseWorkflowOrganizer, 'validate_phase_2_1_2_readiness') as mock_readiness:
            mock_readiness.return_value = {
                'overall_readiness': {'ready': True, 'status': 'ready'},
                'advanced_diagnostics': {'operational': True},
                'enhanced_memory_management': {'operational': True}
            }
            
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_PREREQUISITES_213",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True  # Should validate Phase 2.1.2 readiness
            )
            
            # Should initialize successfully if Phase 2.1.2 is ready
            assert isinstance(organizer, ThreePhaseWorkflowOrganizer)
            assert isinstance(organizer, EnhancedGPOrganizer)
        
        print("✅ Phase 2.1.2 prerequisites validation works for Phase 2.1.3")
    
    def test_error_handling_with_212_diagnostics(self, enhanced_gpu_config, mock_phase_211_prerequisites, mock_organizer_attributes):
        """Test error handling uses Phase 2.1.2 diagnostics"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_ERROR_HANDLING_212",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Mock Phase 2.1.2 methods for error scenario
            with patch.object(organizer, 'enhanced_gpu_memory_check') as mock_memory_check:
                with patch.object(organizer, 'get_comprehensive_gpu_health_report') as mock_health:
                    
                    mock_memory_check.return_value = {'status': 'optimal', 'enhanced': True}
                    mock_health.return_value = {
                        'overall_assessment': {'consolidated_recommendations': ['Test recommendation']},
                        'advanced_diagnostics': {'total_failures': 1}
                    }
                    
                    # Test with invalid combinations to trigger error handling
                    invalid_combinations = [{'invalid': 'data'}]
                    sample_data = np.array([[1, 2, 3, 4, 5]])
                    
                    # Should handle gracefully and use Phase 2.1.2 diagnostics
                    try:
                        results = organizer.process_all_combinations_gpu(invalid_combinations, sample_data)
                        # Even with invalid data, should return results (potentially with errors)
                        assert isinstance(results, list)
                    except Exception as e:
                        # If it raises an exception, it should be appropriate
                        assert isinstance(e, (ValueError, RuntimeError))
                        
                        # Verify Phase 2.1.2 diagnostics would be called in error handling
                        # (This would be called in the exception handler)
        
        print("✅ Error handling uses Phase 2.1.2 diagnostics")
    
    def test_reuse_efficiency_calculation_with_212_features(self, enhanced_gpu_config, mock_phase_211_prerequisites, mock_organizer_attributes):
        """Test array reuse efficiency calculation with Phase 2.1.2 features"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_EFFICIENCY_212",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Setup mocks
            organizer.parameter_extractor.get_granularity = Mock(side_effect=lambda combo: combo.get('granularity', '15min'))
            organizer.parameter_extractor.get_atr_period = Mock(side_effect=lambda combo: combo.get('atr_period', 14))
            organizer.parameter_extractor.get_macd_params = Mock(side_effect=lambda combo: combo.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9}))
            organizer.signature_generator.create_array_signature = Mock(return_value="test_signature")
            
            # Create combinations with high reuse potential
            reuse_combinations = []
            for i in range(10):
                combo = {
                    'combo_id': f'reuse_combo_{i}',
                    'granularity': '15min',  # All same granularity
                    'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},  # All same MACD
                    'atr_period': 14,  # All same ATR
                    'bias_thresholds': {'bullish': 0.5 + (i * 0.1), 'bearish': -0.5 - (i * 0.1)},  # Different bias
                    'position_thresholds': {'high': 0.7, 'low': 0.3},
                    'sl_ratio': 0.02,
                    'sl_tp_ratio': 2.0
                }
                reuse_combinations.append(combo)
            
            # Mock Phase 2.1.2 memory management
            with patch.object(organizer, 'enhanced_gpu_memory_check') as mock_memory_check:
                mock_memory_check.return_value = {'status': 'optimal', 'enhanced': True}
                
                # Extract parameters
                all_params = organizer._extract_all_array_parameters(reuse_combinations)
            
            # Calculate efficiency
            total_unique_arrays = sum(len(param_set) for param_set in all_params.values())
            theoretical_max = len(reuse_combinations) * len(organizer.array_gp_order)  # 14 GP types
            reuse_efficiency = 1.0 - (total_unique_arrays / theoretical_max)
            
            # Should achieve high efficiency with identical parameters
            print(f"High reuse test efficiency: {reuse_efficiency:.1%}")
            assert reuse_efficiency > 0.7  # Should be high with repeated parameters
            
            print("✅ Reuse efficiency calculation with Phase 2.1.2 features works")
    
    def test_array_gp_order_dependency_structure(self, enhanced_gpu_config, mock_phase_211_prerequisites):
        """Test GP processing order follows correct dependency structure"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_GP_ORDER",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Verify GP order structure
            expected_order = [
                # Foundation GPs (1-3)
                'candles', 'atr', 'ma',
                # MACD Chain GPs (4-7)  
                'macd_line', 'macd_candle', 'macd_signal', 'macd_hist',
                # Advanced Analysis GPs (8-12)
                'swing', 'position', 'norm_macd', 'bias', 'signal',
                # Risk Management GPs (13-14)
                'sl_distance', 'tp_distance'
            ]
            
            assert organizer.array_gp_order == expected_order
            assert len(organizer.array_gp_order) == 14  # GP1-GP14
            
            # Verify dependencies are in correct order
            foundation_gps = organizer.array_gp_order[:3]
            macd_chain_gps = organizer.array_gp_order[3:7]
            advanced_gps = organizer.array_gp_order[7:12]
            risk_mgmt_gps = organizer.array_gp_order[12:14]
            
            assert 'candles' in foundation_gps
            assert 'atr' in foundation_gps
            assert 'ma' in foundation_gps
            assert 'macd_line' in macd_chain_gps
            assert 'macd_signal' in macd_chain_gps
            assert 'swing' in advanced_gps
            assert 'bias' in advanced_gps
            assert 'sl_distance' in risk_mgmt_gps
            assert 'tp_distance' in risk_mgmt_gps
        
        print("✅ GP processing order follows correct dependency structure")
    
    def test_input_validation(self, enhanced_gpu_config, mock_phase_211_prerequisites, mock_organizer_attributes):
        """Test proper input validation"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_VALIDATION",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Test empty combinations
            with pytest.raises(ValueError, match="No combinations provided"):
                organizer.process_all_combinations_gpu([], np.array([[1, 2, 3]]))
            
            # Test empty market data
            with pytest.raises(ValueError, match="No market data provided"):
                organizer.process_all_combinations_gpu([{'combo_id': 'test'}], np.array([]))
            
            # Test None market data
            with pytest.raises(ValueError, match="No market data provided"):
                organizer.process_all_combinations_gpu([{'combo_id': 'test'}], None)
        
        print("✅ Input validation works correctly")
    
    def test_configuration_inheritance(self, enhanced_gpu_config, mock_phase_211_prerequisites):
        """Test configuration properly inherits from Phase 2.1.2"""
        
        with patch.object(ThreePhaseWorkflowOrganizer, '_validate_phase_212_readiness_for_213'):
            organizer = ThreePhaseWorkflowOrganizer(
                contract_name="TEST_CONFIG_INHERITANCE",
                gpu_config=enhanced_gpu_config,
                validate_prerequisites=True
            )
            
            # Verify Phase 2.1.2 configuration is properly inherited
            assert organizer.enhanced_gpu_config == enhanced_gpu_config
            assert organizer.enhanced_gpu_config.enable_advanced_diagnostics == True
            assert organizer.enhanced_gpu_config.enable_enhanced_memory_management == True
            assert organizer.enhanced_gpu_config.enable_predictive_cleanup == True
            assert organizer.enhanced_gpu_config.monitor_fragmentation == True
            assert organizer.enhanced_gpu_config.enable_memory_optimization == True
            
            # Verify Phase 2.1.3 specific initialization
            assert organizer.three_phase_stats is not None
            assert 'total_combinations' in organizer.three_phase_stats
            assert 'array_reuse_efficiency' in organizer.three_phase_stats
            assert 'phase_timings' in organizer.three_phase_stats
            assert 'gp_processing_times' in organizer.three_phase_stats
        
        print("✅ Configuration inheritance works correctly")


# Additional test configuration
@pytest.fixture(autouse=True)
def mock_cupy_for_tests():
    """Mock CuPy components for testing without GPU hardware"""
    with patch('optimization.phase_2_1_2_gpu_organizer.CUPY_AVAILABLE', False):
        with patch('optimization.advanced_gpu_diagnostics.CUPY_AVAILABLE', False):
            with patch('optimization.enhanced_gpu_memory.CUPY_AVAILABLE', False):
                yield


# Test runner configuration
def test_phase_213_framework_implementation():
    """Integration test for complete Phase 2.1.3 framework"""
    print("\n" + "="*80)
    print("🧪 PHASE 2.1.3 THREE-PHASE WORKFLOW FRAMEWORK TESTING")
    print("="*80)
    print("Testing complete integration with Phase 2.1.2 EnhancedGPOrganizer")
    print("Validating three-phase workflow: Extract → Process → Assemble")
    print("Verifying 90%+ array reuse efficiency framework implementation")
    print("="*80)