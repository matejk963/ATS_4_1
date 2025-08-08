"""
Phase 2.1.2: Enhanced GPOrganizer Integration

EXTENDS Phase 2.1.1 GPOrganizer with advanced GPU diagnostics and memory management
while maintaining full backward compatibility with existing interfaces.

INTEGRATION: This file provides the enhanced GPOrganizer that combines:
- Phase 2.1.1 foundation (GPOrganizer base functionality) 
- Phase 2.1.2 Advanced GPU Diagnostics
- Phase 2.1.2 Enhanced GPU Memory Management
"""

import time
from typing import Dict, List, Any, Optional, Union
import logging

# Import Phase 2.1.1 foundation
from .gp_organizer import GPOrganizer, GPUProcessingConfig

# Import Phase 2.1.2 enhancements
from .phase_validation import validate_phase_211_prerequisites
from .advanced_gpu_diagnostics import AdvancedGPUDiagnostics, GPUProcessingError
from .enhanced_gpu_memory import EnhancedGPUMemoryManager

try:
    import cupy as cp
    import numpy as np
    CUPY_AVAILABLE = True
except ImportError:
    import numpy as np
    CUPY_AVAILABLE = False


class EnhancedGPUProcessingConfig(GPUProcessingConfig):
    """
    ENHANCED: GPU processing configuration extending Phase 2.1.1 config with Phase 2.1.2 features
    
    Adds configuration options for advanced diagnostics and enhanced memory management
    while maintaining backward compatibility with all Phase 2.1.1 settings.
    """
    
    def __init__(self,
                 # Phase 2.1.1 compatibility parameters (actual Phase 2.1.1 parameters)
                 use_gpu: bool = True,
                 gpu_memory_threshold_warning: float = 0.8,
                 gpu_memory_threshold_cleanup: float = 0.9,
                 max_memory_pool_gb: float = 8.0,
                 enable_memory_monitoring: bool = True,
                 fallback_to_cpu_on_error: bool = True,
                 performance_logging: bool = False,
                 
                 # Phase 2.1.2 ENHANCED parameters (new functionality)
                 development_mode: bool = True,
                 track_failure_patterns: bool = True,
                 enable_advanced_diagnostics: bool = True,
                 enable_enhanced_memory_management: bool = True,
                 enable_predictive_cleanup: bool = True,
                 monitor_fragmentation: bool = True,
                 enable_memory_optimization: bool = True,
                 background_memory_monitoring: bool = True,
                 alert_on_recurring_failures: int = 3,
                 log_memory_state_on_failure: bool = True,
                 gpu_memory_threshold_emergency: float = 0.95):
        
        # Initialize Phase 2.1.1 base configuration with actual parameters
        super().__init__(
            use_gpu=use_gpu,
            gpu_memory_threshold_warning=gpu_memory_threshold_warning,
            gpu_memory_threshold_cleanup=gpu_memory_threshold_cleanup,
            max_memory_pool_gb=max_memory_pool_gb,
            enable_memory_monitoring=enable_memory_monitoring,
            fallback_to_cpu_on_error=fallback_to_cpu_on_error,
            performance_logging=performance_logging
        )
        
        # Phase 2.1.2 ENHANCED configuration (attributes not in Phase 2.1.1)
        self.development_mode = development_mode
        self.track_failure_patterns = track_failure_patterns
        self.enable_advanced_diagnostics = enable_advanced_diagnostics
        self.enable_enhanced_memory_management = enable_enhanced_memory_management
        self.enable_predictive_cleanup = enable_predictive_cleanup
        self.monitor_fragmentation = monitor_fragmentation
        self.enable_memory_optimization = enable_memory_optimization
        self.background_memory_monitoring = background_memory_monitoring
        self.alert_on_recurring_failures = alert_on_recurring_failures
        self.log_memory_state_on_failure = log_memory_state_on_failure
        self.gpu_memory_threshold_emergency = gpu_memory_threshold_emergency


class EnhancedGPOrganizer(GPOrganizer):
    """
    ENHANCED: Phase 2.1.2 GPOrganizer with advanced diagnostics and memory management
    
    EXTENDS Phase 2.1.1 GPOrganizer foundation with:
    - Advanced GPU failure diagnostics and pattern recognition
    - Enhanced memory management with predictive cleanup
    - Comprehensive GPU health monitoring and reporting
    - Background memory monitoring with proactive optimization
    
    BACKWARD COMPATIBILITY: All Phase 2.1.1 interfaces are preserved and enhanced
    """
    
    def __init__(self,
                 contract_name: str,
                 max_cache_gb: float = 2.0,
                 gpu_config: Optional[EnhancedGPUProcessingConfig] = None,
                 validate_prerequisites: bool = True):
        """
        Initialize Enhanced GPOrganizer with Phase 2.1.2 capabilities
        
        Args:
            contract_name: Trading contract name for cache isolation
            max_cache_gb: Maximum cache size for Phase 1 components
            gpu_config: Enhanced GPU processing configuration
            validate_prerequisites: Whether to validate Phase 2.1.1 prerequisites
        """
        
        # CRITICAL: Validate Phase 2.1.1 prerequisites before Phase 2.1.2 initialization
        if validate_prerequisites:
            try:
                validate_phase_211_prerequisites()
                print("✅ Phase 2.1.1 prerequisites validated successfully")
            except RuntimeError as e:
                print(f"❌ Phase 2.1.1 prerequisites validation failed: {e}")
                raise RuntimeError("Cannot initialize Phase 2.1.2 - Phase 2.1.1 prerequisites not met") from e
        
        # Set default enhanced config if not provided
        self.enhanced_gpu_config = gpu_config or EnhancedGPUProcessingConfig()
        
        # Initialize Phase 2.1.1 foundation with enhanced config
        super().__init__(
            contract_name=contract_name,
            max_cache_gb=max_cache_gb,
            gpu_config=self.enhanced_gpu_config  # Pass enhanced config as base config
        )
        
        # Phase 2.1.2 Enhanced Components
        self.advanced_diagnostics: Optional[AdvancedGPUDiagnostics] = None
        self.enhanced_memory_manager: Optional[EnhancedGPUMemoryManager] = None
        
        # Initialize Phase 2.1.2 enhancements
        self._initialize_phase_2_1_2_enhancements()
        
        # Start background monitoring if enabled
        if (self.enhanced_gpu_config.background_memory_monitoring and 
            self.enhanced_gpu_config.enable_enhanced_memory_management):
            self._start_background_monitoring()
        
        # Update processing stats with Phase 2.1.2 info
        self.processing_stats.update({
            'phase_2_1_2_enabled': True,
            'advanced_diagnostics_enabled': self.enhanced_gpu_config.enable_advanced_diagnostics,
            'enhanced_memory_management_enabled': self.enhanced_gpu_config.enable_enhanced_memory_management,
            'background_monitoring_active': self.enhanced_gpu_config.background_memory_monitoring
        })
        
        self.logger.info(f"Enhanced GPOrganizer (Phase 2.1.2) initialized for {contract_name}")
        self.logger.info(f"   Advanced diagnostics: {self.enhanced_gpu_config.enable_advanced_diagnostics}")
        self.logger.info(f"   Enhanced memory management: {self.enhanced_gpu_config.enable_enhanced_memory_management}")
        self.logger.info(f"   Background monitoring: {self.enhanced_gpu_config.background_memory_monitoring}")
    
    def _initialize_phase_2_1_2_enhancements(self) -> None:
        """Initialize Phase 2.1.2 enhanced components"""
        
        try:
            # Initialize Advanced GPU Diagnostics
            if self.enhanced_gpu_config.enable_advanced_diagnostics:
                self.advanced_diagnostics = AdvancedGPUDiagnostics(self)
                self.logger.info("Advanced GPU diagnostics initialized")
            
            # Initialize Enhanced GPU Memory Manager
            if self.enhanced_gpu_config.enable_enhanced_memory_management:
                self.enhanced_memory_manager = EnhancedGPUMemoryManager(self)
                self.logger.info("Enhanced GPU memory manager initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Phase 2.1.2 enhancements: {e}")
            raise RuntimeError(f"Phase 2.1.2 enhancement initialization failed: {e}") from e
    
    def _start_background_monitoring(self) -> None:
        """Start background memory monitoring if available"""
        
        if self.enhanced_memory_manager:
            try:
                self.enhanced_memory_manager.start_background_monitoring()
                self.logger.info("Background memory monitoring started")
            except Exception as e:
                self.logger.warning(f"Failed to start background monitoring: {e}")
    
    def __del__(self):
        """Cleanup background monitoring on destruction"""
        
        if hasattr(self, 'enhanced_memory_manager') and self.enhanced_memory_manager:
            try:
                self.enhanced_memory_manager.stop_background_monitoring()
            except Exception:
                pass  # Ignore cleanup errors
    
    def _safe_gpu_operation(self, operation_func, operation_context: str, *args, **kwargs):
        """
        ENHANCED: Safe GPU operation with Phase 2.1.2 advanced diagnostics
        
        EXTENDS Phase 2.1.1 _basic_gpu_operation with comprehensive failure analysis,
        pattern recognition, and enhanced memory management.
        
        This method maintains backward compatibility while adding Phase 2.1.2 enhancements.
        
        Args:
            operation_func: Function to execute
            operation_context: Description of what was being attempted
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Operation result
        """
        
        # Use advanced diagnostics if available, otherwise fall back to Phase 2.1.1
        if self.advanced_diagnostics and self.enhanced_gpu_config.enable_advanced_diagnostics:
            return self.advanced_diagnostics.enhanced_safe_gpu_operation(
                operation_func, operation_context, *args, **kwargs
            )
        else:
            # Fall back to Phase 2.1.1 basic operation
            return self._basic_gpu_operation(operation_func, operation_context, *args, **kwargs)
    
    def enhanced_gpu_memory_check(self, gp_name: str, operation_context: str = "") -> Dict[str, Any]:
        """
        ENHANCED: Comprehensive GPU memory check with Phase 2.1.2 advanced analysis
        
        EXTENDS Phase 2.1.1 _basic_gpu_memory_check with predictive analysis,
        fragmentation detection, and optimization recommendations.
        
        Args:
            gp_name: Name of the GP being processed
            operation_context: Additional context for predictive analysis
            
        Returns:
            Enhanced memory status with comprehensive analysis and recommendations
        """
        
        # Use enhanced memory management if available, otherwise fall back to Phase 2.1.1
        if (self.enhanced_memory_manager and 
            self.enhanced_gpu_config.enable_enhanced_memory_management):
            return self.enhanced_memory_manager.check_enhanced_gpu_memory_before_gp(
                gp_name, operation_context
            )
        else:
            # Fall back to Phase 2.1.1 basic memory check
            basic_status = self._basic_gpu_memory_check()
            basic_status.update({
                'gp_name': gp_name,
                'operation_context': operation_context,
                'enhanced': False,
                'fallback_reason': 'enhanced_memory_management_disabled'
            })
            return basic_status
    
    def get_comprehensive_gpu_health_report(self) -> Dict[str, Any]:
        """
        ENHANCED: Comprehensive GPU health report combining all Phase 2.1.2 diagnostics
        
        Provides detailed health analysis with:
        - Phase 2.1.1 basic status information
        - Advanced failure diagnostics and pattern analysis  
        - Enhanced memory health and optimization recommendations
        - Performance trends and actionable guidance
        
        Returns:
            Comprehensive GPU health analysis for development and monitoring
        """
        
        # Get Phase 2.1.1 base status
        base_status = self.get_phase_2_1_1_status()
        
        # Initialize comprehensive report
        health_report = {
            'timestamp': time.time(),
            'contract_name': self.contract_name,
            'phase_2_1_1_status': base_status,
            'phase_2_1_2_enabled': True,
            'enhanced_features': {
                'advanced_diagnostics': self.enhanced_gpu_config.enable_advanced_diagnostics,
                'enhanced_memory_management': self.enhanced_gpu_config.enable_enhanced_memory_management,
                'background_monitoring': self.enhanced_gpu_config.background_memory_monitoring
            }
        }
        
        # Add advanced diagnostics report if available
        if self.advanced_diagnostics and self.enhanced_gpu_config.enable_advanced_diagnostics:
            try:
                diagnostics_report = self.advanced_diagnostics.get_comprehensive_gpu_health_report()
                health_report['advanced_diagnostics'] = diagnostics_report
            except Exception as e:
                health_report['advanced_diagnostics'] = {
                    'error': f'Failed to generate diagnostics report: {e}',
                    'status': 'error'
                }
        
        # Add enhanced memory report if available
        if (self.enhanced_memory_manager and 
            self.enhanced_gpu_config.enable_enhanced_memory_management):
            try:
                memory_report = self.enhanced_memory_manager.get_enhanced_memory_health_report()
                health_report['enhanced_memory'] = memory_report
            except Exception as e:
                health_report['enhanced_memory'] = {
                    'error': f'Failed to generate memory report: {e}',
                    'status': 'error'
                }
        
        # Generate overall assessment
        health_report['overall_assessment'] = self._generate_overall_gpu_assessment(health_report)
        
        return health_report
    
    def _generate_overall_gpu_assessment(self, health_report: Dict[str, Any]) -> Dict[str, Any]:
        """Generate overall GPU health assessment from all reports"""
        
        assessments = []
        recommendations = []
        critical_issues = []
        
        # Assess Phase 2.1.1 foundation health
        phase_211_ready = health_report['phase_2_1_1_status']['readiness_for_phase_2_1_2']
        if not all(phase_211_ready.values()):
            critical_issues.append("Phase 2.1.1 foundation has unresolved issues")
            recommendations.append("🚨 CRITICAL: Fix Phase 2.1.1 infrastructure issues")
        
        # Assess advanced diagnostics
        if 'advanced_diagnostics' in health_report:
            diag_report = health_report['advanced_diagnostics']
            if isinstance(diag_report, dict) and 'status' in diag_report:
                if diag_report['status'] in ['critical_issues', 'significant_issues']:
                    critical_issues.append(f"Advanced diagnostics: {diag_report['status']}")
                    if 'recommendations' in diag_report:
                        recommendations.extend(diag_report['recommendations'][:2])  # Top 2
        
        # Assess enhanced memory management
        if 'enhanced_memory' in health_report:
            memory_report = health_report['enhanced_memory']
            if isinstance(memory_report, dict) and 'status' in memory_report:
                if memory_report['status'] in ['critical_issues', 'significant_issues']:
                    critical_issues.append(f"Enhanced memory management: {memory_report['status']}")
                    if 'recommendations' in memory_report:
                        recommendations.extend(memory_report['recommendations'][:2])  # Top 2
        
        # Determine overall status
        if critical_issues:
            overall_status = 'critical_attention_required'
            priority_message = "🚨 CRITICAL issues detected requiring immediate attention"
        elif recommendations:
            overall_status = 'optimization_recommended'
            priority_message = "⚠️ Optimization opportunities identified"
        else:
            overall_status = 'healthy'
            priority_message = "✅ GPU infrastructure operating optimally"
        
        return {
            'overall_status': overall_status,
            'priority_message': priority_message,
            'critical_issues': critical_issues,
            'consolidated_recommendations': recommendations[:5],  # Top 5 recommendations
            'health_summary': {
                'phase_2_1_1_foundation': 'operational' if not critical_issues else 'needs_attention',
                'advanced_diagnostics_health': health_report.get('advanced_diagnostics', {}).get('status', 'not_available'),
                'enhanced_memory_health': health_report.get('enhanced_memory', {}).get('status', 'not_available')
            }
        }
    
    def get_gpu_failure_report(self) -> Dict[str, Any]:
        """
        ENHANCED: GPU failure report extending Phase 2.1.1 basic reporting
        
        Provides comprehensive failure analysis with Phase 2.1.2 enhancements
        while maintaining backward compatibility.
        
        Returns:
            Enhanced failure report with advanced diagnostics if available
        """
        
        # Get Phase 2.1.1 base failure information
        base_report = {
            'contract_name': self.contract_name,
            'gpu_enabled': self.use_gpu,
            'processing_stats': self.processing_stats.copy(),
            'basic_memory_status': self._basic_gpu_memory_check(),
            'timestamp': time.time()
        }
        
        # Add Phase 2.1.2 enhanced failure analysis if available
        if self.advanced_diagnostics and self.enhanced_gpu_config.enable_advanced_diagnostics:
            try:
                # Get comprehensive failure patterns and analysis
                enhanced_report = {
                    'failure_patterns': dict(self.advanced_diagnostics.failure_patterns),
                    'context_patterns': dict(self.advanced_diagnostics.context_patterns),
                    'consecutive_failures': self.advanced_diagnostics.consecutive_failures,
                    'memory_pressure_events': len(self.advanced_diagnostics.memory_pressure_events),
                    'performance_degradation_events': len(self.advanced_diagnostics.performance_degradation_events),
                    'session_duration_minutes': (time.time() - self.advanced_diagnostics.session_start_time) / 60,
                    'failure_history_count': len(self.advanced_diagnostics.failure_history),
                    'last_successful_operation': self.advanced_diagnostics.last_successful_operation
                }
                
                base_report['enhanced_failure_analysis'] = enhanced_report
                base_report['enhanced_diagnostics_available'] = True
                
            except Exception as e:
                base_report['enhanced_diagnostics_error'] = str(e)
                base_report['enhanced_diagnostics_available'] = False
        else:
            base_report['enhanced_diagnostics_available'] = False
            base_report['enhanced_diagnostics_reason'] = 'advanced_diagnostics_disabled'
        
        return base_report
    
    def cleanup_gpu_memory(self) -> Dict[str, Any]:
        """
        ENHANCED: GPU memory cleanup extending Phase 2.1.1 basic cleanup
        
        Uses enhanced memory management if available, otherwise falls back
        to Phase 2.1.1 basic cleanup.
        
        Returns:
            Cleanup results with enhanced analysis if available
        """
        
        cleanup_start = time.time()
        
        # Use enhanced memory management if available
        if (self.enhanced_memory_manager and 
            self.enhanced_gpu_config.enable_enhanced_memory_management):
            try:
                # Get current memory state for analysis
                memory_state = self.enhanced_memory_manager._capture_enhanced_memory_state(
                    "manual_cleanup", "user_requested"
                )
                
                # Execute appropriate cleanup based on memory state
                cleanup_result = self.enhanced_memory_manager._execute_proactive_cleanup(memory_state)
                
                cleanup_result.update({
                    'enhanced_cleanup': True,
                    'total_duration': time.time() - cleanup_start,
                    'memory_state_pre_cleanup': {
                        'pressure_score': memory_state['memory_pressure_score'],
                        'fragmentation_score': memory_state['fragmentation_score'],
                        'device_usage_ratio': memory_state['device_usage_ratio']
                    }
                })
                
                return cleanup_result
                
            except Exception as e:
                self.logger.warning(f"Enhanced cleanup failed, falling back to basic: {e}")
        
        # Fall back to Phase 2.1.1 basic cleanup
        try:
            self._basic_gpu_memory_cleanup()
            return {
                'enhanced_cleanup': False,
                'success': True,
                'cleanup_type': 'basic_phase_2_1_1',
                'duration': time.time() - cleanup_start,
                'fallback_reason': 'enhanced_memory_management_not_available'
            }
        except Exception as e:
            return {
                'enhanced_cleanup': False,
                'success': False,
                'error': str(e),
                'cleanup_type': 'basic_phase_2_1_1_failed',
                'duration': time.time() - cleanup_start
            }
    
    def validate_phase_2_1_2_readiness(self) -> Dict[str, Any]:
        """
        Validate that Phase 2.1.2 is properly initialized and operational
        
        Returns:
            Comprehensive readiness validation report
        """
        
        validation_results = {
            'timestamp': time.time(),
            'contract_name': self.contract_name,
            'phase_2_1_2_initialization': True
        }
        
        # Validate Phase 2.1.1 foundation
        try:
            phase_211_status = self.get_phase_2_1_1_status()
            validation_results['phase_2_1_1_foundation'] = {
                'operational': True,
                'gpu_infrastructure': phase_211_status['gpu_infrastructure'],
                'phase1_integration': phase_211_status['phase1_integration']
            }
        except Exception as e:
            validation_results['phase_2_1_1_foundation'] = {
                'operational': False,
                'error': str(e)
            }
        
        # Validate Advanced Diagnostics
        validation_results['advanced_diagnostics'] = {
            'enabled': self.enhanced_gpu_config.enable_advanced_diagnostics,
            'operational': self.advanced_diagnostics is not None,
            'error': None
        }
        
        if self.advanced_diagnostics:
            try:
                # Test diagnostics functionality
                test_report = self.advanced_diagnostics.get_comprehensive_gpu_health_report()
                validation_results['advanced_diagnostics']['test_successful'] = True
                validation_results['advanced_diagnostics']['health_status'] = test_report.get('status', 'unknown')
            except Exception as e:
                validation_results['advanced_diagnostics']['test_successful'] = False
                validation_results['advanced_diagnostics']['error'] = str(e)
        
        # Validate Enhanced Memory Management
        validation_results['enhanced_memory_management'] = {
            'enabled': self.enhanced_gpu_config.enable_enhanced_memory_management,
            'operational': self.enhanced_memory_manager is not None,
            'background_monitoring_active': False,
            'error': None
        }
        
        if self.enhanced_memory_manager:
            try:
                # Test memory management functionality
                test_report = self.enhanced_memory_manager.get_enhanced_memory_health_report()
                validation_results['enhanced_memory_management']['test_successful'] = True
                validation_results['enhanced_memory_management']['health_status'] = test_report.get('status', 'unknown')
                validation_results['enhanced_memory_management']['background_monitoring_active'] = test_report.get('monitoring_active', False)
            except Exception as e:
                validation_results['enhanced_memory_management']['test_successful'] = False
                validation_results['enhanced_memory_management']['error'] = str(e)
        
        # Overall readiness assessment
        critical_failures = []
        
        if not validation_results['phase_2_1_1_foundation']['operational']:
            critical_failures.append('Phase 2.1.1 foundation not operational')
        
        if (self.enhanced_gpu_config.enable_advanced_diagnostics and 
            not validation_results['advanced_diagnostics']['operational']):
            critical_failures.append('Advanced diagnostics failed to initialize')
        
        if (self.enhanced_gpu_config.enable_enhanced_memory_management and 
            not validation_results['enhanced_memory_management']['operational']):
            critical_failures.append('Enhanced memory management failed to initialize')
        
        validation_results['overall_readiness'] = {
            'ready': len(critical_failures) == 0,
            'critical_failures': critical_failures,
            'status': 'ready' if len(critical_failures) == 0 else 'not_ready',
            'message': 'Phase 2.1.2 fully operational' if len(critical_failures) == 0 
                      else f'Phase 2.1.2 has {len(critical_failures)} critical issues'
        }
        
        return validation_results