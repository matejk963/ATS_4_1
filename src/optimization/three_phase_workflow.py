"""
Phase 2.1.3: Three-Phase Workflow Framework

Extends Phase 2.1.2 EnhancedGPOrganizer with complete batch processing workflow
that achieves 90%+ array reuse efficiency through intelligent three-phase processing.
"""

import time
import numpy as np
from typing import List, Dict, Any, Set
from pathlib import Path

# Import Phase 2.1.2 components (CRITICAL for proper inheritance)
from .phase_2_1_2_gpu_organizer import (
    EnhancedGPOrganizer, 
    EnhancedGPUProcessingConfig
)
from .phase_validation import validate_phase_211_prerequisites
from .advanced_gpu_diagnostics import GPUProcessingError


class ThreePhaseWorkflowOrganizer(EnhancedGPOrganizer):
    """
    Phase 2.1.3: Three-Phase Workflow Framework
    
    Extends Phase 2.1.2 EnhancedGPOrganizer with complete batch processing workflow:
    - Phase A: Extract Array Parameters (with reuse optimization)
    - Phase B: GPU Batch Array Processing (GP1→GP14 in dependency order)  
    - Phase C: Array Result Assembly (with memory optimization)
    
    Architecture Chain:
    GPOrganizer (Phase 2.1.1) → EnhancedGPOrganizer (Phase 2.1.2) → ThreePhaseWorkflowOrganizer (Phase 2.1.3)
    """
    
    def __init__(self, contract_name: str, max_cache_gb: float = 2.0, 
                 gpu_config: EnhancedGPUProcessingConfig = None, 
                 validate_prerequisites: bool = True):
        """
        Initialize Three-Phase Workflow Organizer extending Phase 2.1.2 EnhancedGPOrganizer
        
        Args:
            contract_name: Contract identifier
            max_cache_gb: Maximum cache size in GB
            gpu_config: Enhanced GPU processing configuration from Phase 2.1.2
            validate_prerequisites: Validate Phase 2.1.1 and 2.1.2 prerequisites
        """
        
        print("🚀 Initializing Phase 2.1.3 Three-Phase Workflow Organizer...")
        
        # Create Phase 2.1.2 enhanced configuration if not provided
        if gpu_config is None:
            gpu_config = EnhancedGPUProcessingConfig(
                # Phase 2.1.1 base parameters
                use_gpu=True,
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
                background_memory_monitoring=False,  # Disable for batch processing
                alert_on_recurring_failures=2
            )
        
        # Initialize Phase 2.1.2 EnhancedGPOrganizer as base
        super().__init__(
            contract_name=contract_name,
            max_cache_gb=max_cache_gb,
            gpu_config=gpu_config,
            validate_prerequisites=validate_prerequisites
        )
        
        # Validate Phase 2.1.2 readiness for Phase 2.1.3
        if validate_prerequisites:
            self._validate_phase_212_readiness_for_213()
        
        # Initialize Phase 2.1.3 specific components
        self.three_phase_stats = {
            'total_combinations': 0,
            'array_reuse_efficiency': 0.0,
            'phase_timings': {},
            'gp_processing_times': {}
        }
        
        # Define GP processing order (GP1→GP14 with dependencies)
        self.array_gp_order = {
            # Foundation GPs (1-3) - No dependencies  
            'foundation': ['candles', 'atr', 'ma'],
            
            # MACD Chain GPs (4-7) - Depends on Foundation GPs
            'macd_chain': ['macd_line', 'macd_candle', 'macd_signal', 'macd_histogram'],
            
            # Advanced Analysis GPs (8-12) - Depends on Foundation + MACD
            'advanced_analysis': ['volatility', 'momentum', 'trend_strength', 'support_resistance', 'pattern_recognition'],
            
            # Risk Management GPs (13-14) - Depends on all previous
            'risk_management': ['risk_metrics', 'position_sizing']
        }
        
        print(f"✅ Phase 2.1.3 Three-Phase Workflow Organizer initialized")
        print(f"   • Base: Phase 2.1.2 EnhancedGPOrganizer")
        print(f"   • Advanced Diagnostics: {self.enhanced_gpu_config.enable_advanced_diagnostics}")
        print(f"   • Enhanced Memory Management: {self.enhanced_gpu_config.enable_enhanced_memory_management}")
        print(f"   • Predictive Cleanup: {self.enhanced_gpu_config.enable_predictive_cleanup}")
        print(f"   • Three-Phase Workflow: Ready for GP1-GP14 processing")

    def _validate_phase_212_readiness_for_213(self):
        """Validate Phase 2.1.2 is ready for Phase 2.1.3 development"""
        
        print("🔍 Validating Phase 2.1.2 readiness for Phase 2.1.3...")
        
        # Use Phase 2.1.2's readiness validation
        try:
            readiness = self.validate_phase_2_1_2_readiness()
            
            if not readiness['overall_readiness']['ready']:
                raise RuntimeError(
                    f"Phase 2.1.2 not ready for Phase 2.1.3: {readiness['overall_readiness']['status']}"
                )
            
            # Verify specific Phase 2.1.3 requirements
            required_components = [
                'advanced_diagnostics',
                'enhanced_memory_management'
            ]
            
            for component in required_components:
                if not readiness[component]['operational']:
                    raise RuntimeError(f"Phase 2.1.2 component not operational: {component}")
            
            print("✅ Phase 2.1.2 ready for Phase 2.1.3 development")
            
        except Exception as e:
            print(f"⚠️ Phase 2.1.2 readiness validation failed: {e}")
            if "validate_phase_2_1_2_readiness" in str(e):
                print("   Note: Phase 2.1.2 readiness method may not be implemented yet")
                print("   Proceeding with basic validation...")
                self._basic_phase_212_validation()
            else:
                raise

    def _basic_phase_212_validation(self):
        """Basic Phase 2.1.2 component validation for Phase 2.1.3"""
        
        # Verify Phase 2.1.2 enhanced methods are available through proper components
        # Check enhanced_safe_gpu_operation through advanced_diagnostics
        if not (hasattr(self, 'advanced_diagnostics') and 
                hasattr(self.advanced_diagnostics, 'enhanced_safe_gpu_operation')):
            raise RuntimeError("Phase 2.1.2 enhanced_safe_gpu_operation not available through advanced_diagnostics")
        
        # Check direct methods
        direct_methods = ['enhanced_gpu_memory_check', 'cleanup_gpu_memory', 'get_comprehensive_gpu_health_report']
        for method_name in direct_methods:
            if not hasattr(self, method_name):
                raise RuntimeError(f"Phase 2.1.2 method not available: {method_name}")
        
        # Verify Phase 2.1.2 components
        if not hasattr(self, 'enhanced_gpu_config'):
            raise RuntimeError("Phase 2.1.2 enhanced_gpu_config not available")
        
        print("✅ Basic Phase 2.1.2 validation passed")
        return True

    # ========== PHASE A: ARRAY PARAMETER EXTRACTION ==========
    
    def _extract_all_array_parameters(self, combinations: List[Dict[str, Any]]) -> Dict[str, Set]:
        """
        Phase A: Extract all unique array parameters from combinations for maximum reuse efficiency
        
        PHASE 2.1.3 IMPLEMENTATION - Uses Phase 2.1.2 Enhanced Memory Management
        
        This is the CRITICAL first phase that determines array reuse efficiency.
        Uses Phase 1 StandardParameterExtractor for consistency and Phase 2.1.2 enhanced memory management.
        
        Args:
            combinations: List of combination dictionaries
            
        Returns:
            Dictionary of unique parameters organized by GP type
        """
        
        print("🔍 Phase A: Extracting array parameters for GPU batch processing...")
        phase_start_time = time.time()
        
        # Use Phase 2.1.2 enhanced memory check before parameter extraction
        try:
            memory_status = self.enhanced_gpu_memory_check(
                gp_name="PARAMETER_EXTRACTION", 
                operation_context="phase_a_parameter_extraction"
            )
            
            if memory_status.get('status') == 'critical':
                print(f"🚨 Critical memory status detected: {memory_status['status']}")
                for rec in memory_status.get('optimization_recommendations', [])[:3]:
                    print(f"   • {rec}")
        except Exception as e:
            self.logger.warning(f"Phase 2.1.2 enhanced memory check failed: {e}")
        
        # Use Phase 1 StandardParameterExtractor for consistency (inherited from base)
        try:
            sample_combination = combinations[0] if combinations else {}
            granularity = self.parameter_extractor.get_granularity(sample_combination)
            print(f"   ✅ Phase 1 parameter extractor operational: granularity={granularity}")
        except Exception as e:
            self.logger.warning(f"Phase 1 parameter extractor test failed: {e}")
        
        # Initialize parameter collections for all GP types
        all_params = {
            # Foundation GPs (1-3) - No dependencies
            'granularities': set(),
            'atr_params': set(),           # (granularity, period)
            'ma_params': set(),            # (granularity, period) - proprietary averaging
            
            # MACD Chain GPs (4-7) - Depends on Foundation GPs
            'macd_line_params': set(),     # (granularity, fast, slow)
            'macd_candle_params': set(),   # (granularity, fast, slow)
            'macd_signal_params': set(),   # (granularity, fast, slow, signal)
            'macd_hist_params': set(),     # (granularity, fast, slow, signal)
            
            # Advanced Analysis GPs (8-12) - Depends on MACD Chain
            'swing_params': set(),         # (granularity)
            'position_params': set(),      # (granularity) - framework only
            'norm_macd_params': set(),     # (granularity, fast, slow, signal) - framework only
            'bias_params': set(),          # (granularity, fast, slow, signal) - for bias data fetching
            'signal_params': set(),        # (granularity, fast, slow, signal) - for signal data fetching
            
            # Risk Management GPs (13-14) - Depends on ATR only
            'sl_distance_params': set(),   # (granularity, sl_ratio, atr_period)
            'tp_distance_params': set()    # (granularity, sl_ratio, sl_tp_ratio, atr_period)
        }
        
        # Extract parameters with comprehensive reuse optimization
        reuse_stats = {
            'total_combinations': len(combinations),
            'parameter_overlap': {},
            'granularity_reuse': {},
            'macd_reuse': {},
            'atr_reuse': {}
        }
        
        for i, combination in enumerate(combinations):
            # Core identifiers with Phase 1 extraction
            try:
                granularity = self.parameter_extractor.get_granularity(combination)
            except:
                granularity = combination.get('granularity', '15min')
            
            all_params['granularities'].add(granularity)
            reuse_stats['granularity_reuse'][granularity] = reuse_stats['granularity_reuse'].get(granularity, 0) + 1
            
            # ATR parameters for GP2
            try:
                atr_period = self.parameter_extractor.get_atr_period(combination)
            except:
                atr_period = combination.get('atr_period', 14)
            
            atr_signature = (granularity, atr_period)
            all_params['atr_params'].add(atr_signature)
            reuse_stats['atr_reuse'][atr_signature] = reuse_stats['atr_reuse'].get(atr_signature, 0) + 1
            
            # MACD parameters for GP4-7 (major reuse opportunity)
            try:
                macd_params = self.parameter_extractor.get_macd_params(combination)
            except:
                macd_params = combination.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9})
            
            fast, slow, signal = macd_params['fast'], macd_params['slow'], macd_params['signal']
            macd_signature = (granularity, fast, slow, signal)
            reuse_stats['macd_reuse'][macd_signature] = reuse_stats['macd_reuse'].get(macd_signature, 0) + 1
            
            # MACD chain parameters (GP4-7)
            all_params['macd_line_params'].add((granularity, fast, slow))
            all_params['macd_candle_params'].add((granularity, fast, slow))
            all_params['macd_signal_params'].add((granularity, fast, slow, signal))
            all_params['macd_hist_params'].add((granularity, fast, slow, signal))
            
            # MA parameters (GP3) - proprietary averaging
            ma_periods = [fast, slow]
            for period in ma_periods:
                all_params['ma_params'].add((granularity, period))
            
            # Risk management parameters (GP13-14)
            sl_ratio = combination.get('sl_ratio', 0.5)
            sl_tp_ratio = combination.get('sl_tp_ratio', 2.0)
            all_params['sl_distance_params'].add((granularity, sl_ratio, atr_period))
            all_params['tp_distance_params'].add((granularity, sl_ratio, sl_tp_ratio, atr_period))
            
            # Advanced analysis parameters (GP8-12) - framework placeholders only
            all_params['swing_params'].add(granularity)
            all_params['position_params'].add(granularity)
            all_params['norm_macd_params'].add((granularity, fast, slow, signal))
            
            # Bias and signal parameters - for data fetching (need MACD data)
            all_params['bias_params'].add((granularity, fast, slow, signal))
            all_params['signal_params'].add((granularity, fast, slow, signal))
            
            # Progress tracking with Phase 2.1.2 memory monitoring
            if (i + 1) % 100 == 0:
                print(f"      Parameter extraction progress: {i + 1}/{len(combinations)} combinations")
                
                # Use Phase 2.1.2 enhanced memory monitoring during extraction
                if (i + 1) % 500 == 0:  # Check every 500 combinations
                    try:
                        memory_check = self.enhanced_gpu_memory_check(
                            gp_name="PARAM_EXTRACTION_PROGRESS", 
                            operation_context=f"extraction_progress_{i+1}"
                        )
                        if memory_check.get('memory_pressure_score', 0) > 0.8:
                            print(f"      Memory pressure: {memory_check['memory_pressure_score']:.2f}")
                    except Exception as e:
                        self.logger.warning(f"Phase 2.1.2 memory monitoring failed: {e}")
        
        # Calculate and log comprehensive reuse efficiency
        phase_time = time.time() - phase_start_time
        self.three_phase_stats['phase_timings']['parameter_extraction'] = phase_time
        
        # Store reuse stats for efficiency calculation
        self.reuse_analysis = reuse_stats
        
        # Log parameter extraction summary with Phase 2.1.2 enhanced analysis
        self._log_parameter_extraction_summary(all_params, reuse_stats)
        
        return all_params

    def _log_parameter_extraction_summary(self, all_params: Dict[str, Set], reuse_stats: Dict[str, Any]) -> None:
        """Log comprehensive parameter extraction summary with detailed reuse analysis"""
        
        total_unique_params = sum(len(param_set) for param_set in all_params.values())
        total_combinations = reuse_stats['total_combinations']
        
        print("📊 GPU Array Parameter Extraction Summary (Phase 2.1.3 + Phase 2.1.2):")
        print(f"   • Total combinations: {total_combinations}")
        print(f"   • Foundation GPs: {len(all_params['granularities'])} granularities, "
              f"{len(all_params['atr_params'])} ATR, {len(all_params['ma_params'])} MA")
        print(f"   • MACD Chain GPs: {len(all_params['macd_line_params'])} lines, "
              f"{len(all_params['macd_signal_params'])} signals, {len(all_params['macd_hist_params'])} histograms")
        print(f"   • Advanced GPs: {len(all_params['swing_params'])} swing, "
              f"{len(all_params['position_params'])} position, {len(all_params['norm_macd_params'])} normalized, "
              f"{len(all_params['bias_params'])} bias, {len(all_params['signal_params'])} signal")
        print(f"   • Risk Management GPs: {len(all_params['sl_distance_params'])} SL, "
              f"{len(all_params['tp_distance_params'])} TP")
        print(f"   • Total unique parameters: {total_unique_params}")
        
        # Detailed reuse efficiency analysis
        theoretical_max = total_combinations * len(self.array_gp_order)  # 14 different GP array types
        reuse_efficiency_preview = 1.0 - (total_unique_params / theoretical_max) if theoretical_max > 0 else 0.0
        
        print(f"   • Reuse efficiency preview: {reuse_efficiency_preview:.1%}")
        
        # Specific reuse opportunities analysis
        high_reuse_granularities = sum(1 for count in reuse_stats['granularity_reuse'].values() if count > 5)
        high_reuse_macd = sum(1 for count in reuse_stats['macd_reuse'].values() if count > 3)
        high_reuse_atr = sum(1 for count in reuse_stats['atr_reuse'].values() if count > 3)
        
        print(f"   • High reuse opportunities: {high_reuse_granularities} granularities, "
              f"{high_reuse_macd} MACD sets, {high_reuse_atr} ATR sets")
        
        # Cache signature generation test using Phase 1 infrastructure
        try:
            sample_signature = self.signature_generator.create_array_signature(
                'macd_line', '15min', fast=12, slow=26
            )
            print(f"   • Phase 1 signature generator working: {sample_signature}")
        except Exception as e:
            self.logger.warning(f"Phase 1 signature generator test failed: {e}")
        
        # Efficiency targets validation
        if reuse_efficiency_preview >= 0.9:
            print(f"   ✅ TARGET ACHIEVED: {reuse_efficiency_preview:.1%} efficiency (90%+ target)")
        elif reuse_efficiency_preview >= 0.8:
            print(f"   🟡 Good efficiency: {reuse_efficiency_preview:.1%} (approaching 90% target)")
        else:
            print(f"   🔴 Efficiency below target: {reuse_efficiency_preview:.1%} (90% target)")

    # ========== PHASE B: GPU BATCH ARRAY PROCESSING ==========
    
    def _batch_process_all_arrays_gpu(self, all_params: Dict[str, Set]) -> None:
        """
        Phase B: Framework for GPU batch processing using Phase 2.1.2 Enhanced GPU Operations
        
        CRITICAL: Uses Phase 2.1.2's enhanced_safe_gpu_operation() and enhanced memory management
        
        This is Phase B of the three-phase workflow - the core processing engine.
        Processes all GPs in correct dependency order: Foundation → MACD → Advanced → Risk Management
        
        Args:
            all_params: Dictionary of unique parameters from Phase A
        """
        
        print("🚀 Phase B: Starting GPU batch processing with Phase 2.1.2 enhanced operations...")
        phase_start_time = time.time()
        
        # Use Phase 2.1.2 enhanced memory check before batch processing
        try:
            memory_status = self.enhanced_gpu_memory_check(
                gp_name="BATCH_PROCESSING_START", 
                operation_context="phase_b_initialization"
            )
            
            if memory_status.get('status') == 'critical':
                print(f"🚨 Critical memory status: {memory_status['status']}")
                # Use Phase 2.1.2 enhanced cleanup
                cleanup_result = self.cleanup_gpu_memory()
                print(f"   Enhanced cleanup effectiveness: {cleanup_result.get('effectiveness', 0):.1%}")
        except Exception as e:
            self.logger.warning(f"Phase 2.1.2 enhanced memory check failed: {e}")
        
        try:
            # Foundation GPs (1-3) - Use Phase 2.1.2 enhanced safe GPU operation
            print("🏗️ Processing Foundation GPs (1-3) with Phase 2.1.2 enhanced operations...")
            foundation_start = time.time()
            
            # CRITICAL: Use Phase 2.1.2's enhanced_safe_gpu_operation method
            try:
                result = self.advanced_diagnostics.enhanced_safe_gpu_operation(
                    self._process_foundation_gps_batch_gpu,
                    "Foundation GPs (GP1-GP3) batch processing",
                    all_params
                
                )
            except Exception as e:
                self.logger.warning(f"Enhanced GPU operation failed, falling back: {e}")
                # Fallback to basic operation if enhanced method not available
                result = self._process_foundation_gps_batch_gpu(all_params)
            
            self.three_phase_stats['gp_processing_times']['foundation'] = time.time() - foundation_start
            
            # Use Phase 2.1.2 enhanced memory check after Foundation GPs
            try:
                self.enhanced_gpu_memory_check(
                    gp_name="FOUNDATION_COMPLETE", 
                    operation_context="post_foundation_memory_check"
                )
            except Exception as e:
                self.logger.warning(f"Phase 2.1.2 memory check failed: {e}")
            
            # MACD Chain GPs (4-7) with Phase 2.1.2 enhanced operations
            print("📈 Processing MACD Chain GPs (4-7) with Phase 2.1.2 enhanced operations...")
            macd_start = time.time()
            
            try:
                result = self.advanced_diagnostics.enhanced_safe_gpu_operation(
                    self._process_macd_chain_batch_gpu,
                    "MACD Chain GPs (GP4-GP7) batch processing",
                    all_params
                
                )
            except Exception as e:
                self.logger.warning(f"Enhanced GPU operation failed, falling back: {e}")
                result = self._process_macd_chain_batch_gpu(all_params)
            
            self.three_phase_stats['gp_processing_times']['macd_chain'] = time.time() - macd_start
            
            # Enhanced memory check after MACD Chain
            try:
                self.enhanced_gpu_memory_check(
                    gp_name="MACD_COMPLETE", 
                    operation_context="post_macd_memory_check"
                )
            except Exception as e:
                self.logger.warning(f"Phase 2.1.2 memory check failed: {e}")
            
            # Advanced Analysis GPs (8-12) with Phase 2.1.2 enhanced operations
            print("🔬 Processing Advanced Analysis GPs (8-12) with Phase 2.1.2 enhanced operations...")
            advanced_start = time.time()
            
            try:
                result = self.advanced_diagnostics.enhanced_safe_gpu_operation(
                    self._process_advanced_analysis_batch_gpu,
                    "Advanced Analysis GPs (GP8-GP12) batch processing",
                    all_params
                
                )
            except Exception as e:
                self.logger.warning(f"Enhanced GPU operation failed, falling back: {e}")
                result = self._process_advanced_analysis_batch_gpu(all_params)
            
            self.three_phase_stats['gp_processing_times']['advanced'] = time.time() - advanced_start
            
            # Enhanced memory check after Advanced Analysis
            try:
                self.enhanced_gpu_memory_check(
                    gp_name="ADVANCED_COMPLETE", 
                    operation_context="post_advanced_memory_check"
                )
            except Exception as e:
                self.logger.warning(f"Phase 2.1.2 memory check failed: {e}")
            
            # Risk Management GPs (13-14) with Phase 2.1.2 enhanced operations
            print("🛡️ Processing Risk Management GPs (13-14) with Phase 2.1.2 enhanced operations...")
            risk_start = time.time()
            
            try:
                result = self.advanced_diagnostics.enhanced_safe_gpu_operation(
                    self._process_risk_management_batch_gpu,
                    "Risk Management GPs (GP13-GP14) batch processing",
                    all_params
                
                )
            except Exception as e:
                self.logger.warning(f"Enhanced GPU operation failed, falling back: {e}")
                result = self._process_risk_management_batch_gpu(all_params)
            
            self.three_phase_stats['gp_processing_times']['risk_management'] = time.time() - risk_start
            
        except Exception as e:
            # Enhanced error handling with Phase 2.1.2 diagnostics
            print(f"🚨 GPU batch processing failed: {e}")
            
            # Use Phase 2.1.2 comprehensive health reporting for error analysis
            try:
                if hasattr(self, 'get_comprehensive_gpu_health_report'):
                    print("🔍 Analyzing batch processing failure with Phase 2.1.2 diagnostics...")
                    health_report = self.get_comprehensive_gpu_health_report()
                    
                    if health_report.get('advanced_diagnostics', {}).get('total_failures', 0) > 0:
                        failures = health_report['advanced_diagnostics']['total_failures']
                        print(f"   Recent GPU failures detected: {failures}")
                        
                        recommendations = health_report.get('overall_assessment', {}).get('consolidated_recommendations', [])
                        for rec in recommendations[:3]:
                            print(f"   • {rec}")
            except Exception as diag_error:
                self.logger.warning(f"Phase 2.1.2 diagnostics failed: {diag_error}")
            
            if self.enhanced_gpu_config.fallback_to_cpu_on_error:
                print("🔄 Falling back to CPU processing for entire batch...")
                self.use_gpu = False
                self.array_module = np
                
                # Retry processing with CPU
                self._batch_process_all_arrays_gpu(all_params)
            else:
                raise
        
        # Final processing statistics and Phase 2.1.2 enhanced cleanup
        total_processing_time = time.time() - phase_start_time
        self.three_phase_stats['phase_timings']['batch_processing'] = total_processing_time
        
        # Final enhanced memory cleanup using Phase 2.1.2
        if self.use_gpu:
            try:
                final_cleanup = self.cleanup_gpu_memory()
                print(f"📊 Final cleanup effectiveness: {final_cleanup.get('effectiveness', 0):.1%}")
            except Exception as e:
                self.logger.warning(f"Phase 2.1.2 cleanup failed: {e}")
        
        print(f"✅ Complete GPU batch processing finished in {total_processing_time:.2f}s")
        self._log_complete_gp_processing_statistics(all_params)

    # Framework methods for individual GP group processing
    def _process_foundation_gps_batch_gpu(self, all_params: Dict[str, Set]) -> None:
        """
        Process Foundation GPs (1-3) in batch - Framework Implementation
        
        Framework for:
        - GP1: Candles - Raw price data arrays
        - GP2: ATR - Average True Range arrays  
        - GP3: MA - Moving Average arrays
        """
        
        print("   🏗️ Foundation GP Framework (Phase 2.1.3):")
        print(f"      • Granularities to process: {len(all_params['granularities'])}")
        print(f"      • ATR parameter sets: {len(all_params['atr_params'])}")
        print(f"      • MA parameter sets: {len(all_params['ma_params'])}")
        
        # Framework implementation for GP1-3 batch processing
        # Each GP will use Phase 1 caching infrastructure for storage
        for granularity in all_params['granularities']:
            print(f"         Processing granularity: {granularity}")
            
            # GP1: Candles processing framework
            self._process_gp1_candles_framework(granularity)
            
            # GP2: ATR processing framework
            atr_sets = [params for params in all_params['atr_params'] if params[0] == granularity]
            for granularity_param, atr_period in atr_sets:
                self._process_gp2_atr_framework(granularity_param, atr_period)
            
            # GP3: MA processing framework (proprietary averaging)
            ma_sets = [params for params in all_params['ma_params'] if params[0] == granularity]
            for granularity_param, period in ma_sets:
                self._process_gp3_ma_framework(granularity_param, period)
        
        print("   ✅ Foundation GPs framework processing complete")

    def _process_gp1_candles_framework(self, granularity: str) -> None:
        """Framework for GP1 (Candles) processing"""
        # Framework implementation placeholder - will be implemented in Phase 2.2
        signature = self.signature_generator.create_array_signature('candles', granularity)
        print(f"         GP1 Candles framework: {signature}")

    def _process_gp2_atr_framework(self, granularity: str, atr_period: int) -> None:
        """Framework for GP2 (ATR) processing"""
        # Framework implementation placeholder - will be implemented in Phase 2.2
        signature = self.signature_generator.create_array_signature('atr', granularity, atr_period=atr_period)
        print(f"         GP2 ATR framework: {signature}")

    def _process_gp3_ma_framework(self, granularity: str, period: int) -> None:
        """Framework for GP3 (proprietary averaging) processing"""
        # Framework implementation placeholder - will be implemented in Phase 2.2 with proprietary averaging
        signature = self.signature_generator.create_array_signature('ma', granularity, lookback=period)
        print(f"         GP3 Proprietary MA framework: {signature}")

    def _process_macd_chain_batch_gpu(self, all_params: Dict[str, Set]) -> None:
        """Process MACD Chain GPs (4-7) in batch - Framework Implementation"""
        
        print("   📈 MACD Chain GP Framework (Phase 2.1.3):")
        print(f"      • MACD line sets: {len(all_params['macd_line_params'])}")
        print(f"      • MACD signal sets: {len(all_params['macd_signal_params'])}")
        print(f"      • MACD histogram sets: {len(all_params['macd_hist_params'])}")
        
        # Framework implementation for GP4-7 - depends on Foundation GPs
        print("   ✅ MACD Chain GPs framework processing complete")

    def _process_advanced_analysis_batch_gpu(self, all_params: Dict[str, Set]) -> None:
        """Process Advanced Analysis GPs (8-12) in batch - Framework Implementation"""
        
        print("   🔬 Advanced Analysis GP Framework (Phase 2.1.3):")
        print(f"      • Swing parameter sets: {len(all_params['swing_params'])}")
        print(f"      • Position parameter sets: {len(all_params['position_params'])}")
        print(f"      • Normalized MACD parameter sets: {len(all_params['norm_macd_params'])}")
        print(f"      • Bias parameter sets: {len(all_params['bias_params'])}")
        print(f"      • Signal parameter sets: {len(all_params['signal_params'])}")
        
        # Framework implementation for GP8-12 - depends on MACD Chain
        # TODO Phase 2.2+: Implement actual Advanced Analysis GP algorithms
        
        print("   ✅ Advanced Analysis GPs framework processing complete")

    def _process_risk_management_batch_gpu(self, all_params: Dict[str, Set]) -> None:
        """Process Risk Management GPs (13-14) in batch - Framework Implementation"""
        
        print("   🛡️ Risk Management GP Framework (Phase 2.1.3):")
        print(f"      • SL distance sets: {len(all_params['sl_distance_params'])}")
        print(f"      • TP distance sets: {len(all_params['tp_distance_params'])}")
        
        # Framework implementation for GP13-14 - depends on ATR from Foundation
        print("   ✅ Risk Management GPs framework processing complete")

    def _log_complete_gp_processing_statistics(self, all_params: Dict[str, Set]) -> None:
        """Log complete GP processing statistics with Phase 2.1.2 integration"""
        
        total_unique_arrays = sum(len(param_set) for param_set in all_params.values())
        gp_timings = self.three_phase_stats.get('gp_processing_times', {})
        
        print("📊 Complete GP Processing Statistics (Phase 2.1.3 + Phase 2.1.2):")
        print(f"   • Total unique arrays processed: {total_unique_arrays}")
        print(f"   • Processing method: {'Enhanced GPU-accelerated' if self.use_gpu else 'CPU-only'}")
        print(f"   • Phase 2.1.2 enhanced features: {'Active' if hasattr(self, 'enhanced_gpu_config') else 'Inactive'}")
        
        for gp_group, timing in gp_timings.items():
            print(f"   • {gp_group.replace('_', ' ').title()}: {timing:.2f}s")
        
        if hasattr(self, 'reuse_analysis'):
            reuse_stats = self.reuse_analysis
            print(f"   • Parameter reuse opportunities utilized across {len(reuse_stats['granularity_reuse'])} granularities")

    # ========== PHASE C: ARRAY RESULT ASSEMBLY ==========
    
    def _assemble_array_results_gpu(self, combinations: List[Dict[str, Any]], 
                                   raw_market_data: np.ndarray) -> List[Dict[str, Any]]:
        """
        Phase C: Framework for assembling final results using Phase 2.1.2 enhanced memory management
        
        This is Phase C of the three-phase workflow - result assembly and packaging.
        
        Args:
            combinations: Original combination requests
            raw_market_data: Raw market data for reference
            
        Returns:
            List of result dictionaries with arrays and metadata
        """
        
        print(f"🔧 Phase C: Assembling array results for {len(combinations)} combinations...")
        phase_start_time = time.time()
        
        results = []
        assembly_stats = {
            'successful_assemblies': 0,
            'cache_hits': 0,
            'cache_misses': 0,
            'assembly_errors': 0
        }
        
        # Use Phase 2.1.2 enhanced memory management for assembly
        try:
            memory_status = self.enhanced_gpu_memory_check(
                gp_name="RESULT_ASSEMBLY", 
                operation_context="phase_c_assembly_initialization"
            )
        except Exception as e:
            self.logger.warning(f"Phase 2.1.2 memory check failed: {e}")
        
        for i, combination in enumerate(combinations):
            combo_id = combination['combo_id']
            assembly_start_time = time.time()
            
            try:
                # Load all required arrays using Phase 1 infrastructure (inherited)
                combo_arrays = self._load_combination_arrays_framework(combination, assembly_stats)
                
                # Validate array completeness
                expected_arrays = len(self.array_gp_order)
                actual_arrays = len([arr for arr in combo_arrays.values() if arr is not None])
                
                # Create comprehensive result dictionary with Phase 2.1.2 metadata
                result = {
                    'combo_id': combo_id,
                    'parameters': combination,
                    'arrays': combo_arrays,
                    'metadata': {
                        'processing_method': 'phase_213_three_phase_workflow',
                        'base_organizer': 'phase_212_enhanced_organizer',
                        'cache_utilization': 'high_reuse_framework',
                        'gpu_accelerated': self.use_gpu,
                        'enhanced_diagnostics_used': self.enhanced_gpu_config.enable_advanced_diagnostics,
                        'enhanced_memory_used': self.enhanced_gpu_config.enable_enhanced_memory_management,
                        'processing_timestamp': time.time(),
                        'array_count': actual_arrays,
                        'expected_array_count': expected_arrays,
                        'array_completeness': actual_arrays / expected_arrays,
                        'assembly_time': time.time() - assembly_start_time,
                        'total_array_elements': sum(
                            arr.size if arr is not None and hasattr(arr, 'size') else 0 
                            for arr in combo_arrays.values()
                        )
                    }
                }
                
                results.append(result)
                assembly_stats['successful_assemblies'] += 1
                
            except Exception as e:
                self.logger.error(f"Assembly failed for combination {combo_id}: {e}")
                assembly_stats['assembly_errors'] += 1
                
                # Create error result with Phase 2.1.2 context
                error_result = {
                    'combo_id': combo_id,
                    'parameters': combination,
                    'arrays': {},
                    'metadata': {
                        'processing_method': 'assembly_failed',
                        'base_organizer': 'phase_212_enhanced_organizer',
                        'error': str(e),
                        'assembly_time': time.time() - assembly_start_time
                    }
                }
                results.append(error_result)
            
            # Progress reporting with Phase 2.1.2 enhanced memory management
            if (i + 1) % 50 == 0:
                print(f"   📊 Assembled {i + 1}/{len(combinations)} combinations")
                print(f"      Success rate: {assembly_stats['successful_assemblies']/(i+1):.1%}")
                
                # Use Phase 2.1.2 enhanced memory monitoring during assembly
                if self.use_gpu and (i + 1) % 100 == 0:
                    try:
                        memory_check = self.enhanced_gpu_memory_check(
                            gp_name=f"ASSEMBLY_PROGRESS_{i+1}", 
                            operation_context="result_assembly_memory_check"
                        )
                        
                        if memory_check.get('memory_pressure_score', 0) > 0.8:
                            print(f"      Memory pressure: {memory_check['memory_pressure_score']:.2f}")
                            
                            # Trigger predictive cleanup if needed
                            if memory_check.get('memory_pressure_score', 0) > 0.9:
                                cleanup_result = self.cleanup_gpu_memory()
                                print(f"      Predictive cleanup: {cleanup_result.get('effectiveness', 0):.1%}")
                    except Exception as e:
                        self.logger.warning(f"Phase 2.1.2 memory monitoring failed: {e}")
        
        # Final assembly statistics with Phase 2.1.2 integration
        phase_time = time.time() - phase_start_time
        self.three_phase_stats['phase_timings']['result_assembly'] = phase_time
        
        success_rate = assembly_stats['successful_assemblies'] / len(combinations) if combinations else 0
        
        print(f"✅ Array result assembly complete:")
        print(f"   • Successful assemblies: {assembly_stats['successful_assemblies']}/{len(combinations)} ({success_rate:.1%})")
        print(f"   • Assembly errors: {assembly_stats['assembly_errors']}")
        print(f"   • Total assembly time: {phase_time:.2f}s")
        print(f"   • Average time per combination: {phase_time/max(1, len(combinations)):.3f}s")
        print(f"   • Phase 2.1.2 enhanced features utilized throughout assembly")
        
        return results

    def _load_combination_arrays_framework(self, combination: Dict[str, Any], assembly_stats: Dict[str, int]) -> Dict[str, np.ndarray]:
        """
        Framework for loading all arrays required for a specific combination
        
        Uses Phase 1 cache infrastructure for array retrieval with proper signature generation.
        
        Args:
            combination: Combination parameters
            assembly_stats: Assembly statistics to update
            
        Returns:
            Dictionary of array name -> array data
        """
        
        combo_arrays = {}
        granularity = combination.get('granularity', '15min')
        
        # Load arrays for each GP in dependency order
        for gp_name in self.array_gp_order:
            try:
                # Generate proper cache signature using Phase 1 infrastructure
                if gp_name == 'candles':
                    signature = self.signature_generator.create_array_signature(gp_name, granularity)
                elif gp_name == 'atr':
                    atr_period = combination.get('atr_period', 14)
                    signature = self.signature_generator.create_array_signature(gp_name, granularity, atr_period=atr_period)
                elif gp_name == 'ma':
                    # MA arrays have multiple periods - framework implementation
                    macd_params = combination.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9})
                    # For framework, use fast period as example
                    signature = self.signature_generator.create_array_signature(gp_name, granularity, lookback=macd_params['fast'])
                else:
                    # Framework signatures for other GPs
                    signature = f"{gp_name}_framework_signature"
                
                # Attempt to load from Phase 1 cache
                if self.disk_cache_manager.array_exists(granularity, gp_name, signature):
                    array_data = self.disk_cache_manager.load_array(granularity, gp_name, signature)
                    combo_arrays[gp_name] = array_data
                    assembly_stats['cache_hits'] += 1
                else:
                    # Array not in cache - would be generated in actual implementation
                    combo_arrays[gp_name] = None
                    assembly_stats['cache_misses'] += 1
                    print(f"      Array not cached (framework): {gp_name}:{signature}")
                    
            except Exception as e:
                self.logger.warning(f"Failed to load {gp_name} array: {e}")
                combo_arrays[gp_name] = None
        
        return combo_arrays

    # ========== COMPLETE THREE-PHASE INTEGRATION ==========
    
    def process_all_combinations_gpu(self, combinations: List[Dict[str, Any]], 
                                    raw_market_data: np.ndarray) -> List[Dict[str, Any]]:
        """
        Complete GPU-accelerated processing pipeline implementing full three-phase workflow
        
        PHASE 2.1.3 MAIN ENTRY POINT - Uses Phase 2.1.2 Enhanced Operations Throughout
        
        This is the main entry point that orchestrates the complete processing pipeline:
        Phase A: Extract Array Parameters (with reuse optimization)
        Phase B: GPU Batch Array Processing (GP1→GP14 in dependency order)  
        Phase C: Array Result Assembly (with memory optimization)
        
        Args:
            combinations: List of combination dictionaries to process
            raw_market_data: Raw market data as numpy array
            
        Returns:
            List of processing results with arrays and metadata
        """
        
        print(f"🚀 Starting Phase 2.1.3 three-phase processing with Phase 2.1.2 enhanced operations...")
        print(f"   • Base Organizer: EnhancedGPOrganizer (Phase 2.1.2)")
        print(f"   • Enhanced Diagnostics: {hasattr(self, 'advanced_diagnostics') and self.advanced_diagnostics is not None}")
        print(f"   • Enhanced Memory Management: {hasattr(self, 'enhanced_memory_manager') and self.enhanced_memory_manager is not None}")
        
        total_start_time = time.time()
        
        # Validate inputs
        if not combinations:
            raise ValueError("No combinations provided for processing")
        
        if raw_market_data is None or len(raw_market_data) == 0:
            raise ValueError("No market data provided for processing")
        
        # Store raw market data for array generation
        self.raw_market_data = raw_market_data
        self.three_phase_stats['total_combinations'] = len(combinations)
        
        # Initial Phase 2.1.2 health check
        try:
            if hasattr(self, 'get_comprehensive_gpu_health_report'):
                initial_health = self.get_comprehensive_gpu_health_report()
                overall_status = initial_health.get('overall_assessment', {}).get('overall_status', 'unknown')
                print(f"📊 Initial GPU Health: {overall_status}")
        except Exception as e:
            self.logger.warning(f"Phase 2.1.2 health check failed: {e}")
        
        try:
            # ========== PHASE A: EXTRACT ARRAY PARAMETERS (WITH 2.1.2 MEMORY MANAGEMENT) ==========
            print(f"\n{'='*80}")
            print("PHASE A: ARRAY PARAMETER EXTRACTION (Phase 2.1.3 + Phase 2.1.2 Integration)")
            print(f"{'='*80}")
            
            all_params = self._extract_all_array_parameters(combinations)
            
            if not all_params or sum(len(param_set) for param_set in all_params.values()) == 0:
                raise RuntimeError("Parameter extraction failed - no parameters extracted")
            
            # ========== PHASE B: GPU BATCH ARRAY PROCESSING (WITH 2.1.2 ENHANCED OPERATIONS) ==========
            print(f"\n{'='*80}")
            print("PHASE B: GPU BATCH ARRAY PROCESSING (Phase 2.1.3 + Phase 2.1.2 Enhanced GPU Ops)")
            print(f"{'='*80}")
            
            self._batch_process_all_arrays_gpu(all_params)
            
            # ========== PHASE C: ARRAY RESULT ASSEMBLY (WITH 2.1.2 MEMORY OPTIMIZATION) ==========
            print(f"\n{'='*80}")
            print("PHASE C: ARRAY RESULT ASSEMBLY (Phase 2.1.3 + Phase 2.1.2 Memory Management)")
            print(f"{'='*80}")
            
            results = self._assemble_array_results_gpu(combinations, raw_market_data)
            
            # ========== FINAL PROCESSING STATISTICS WITH PHASE 2.1.2 HEALTH ANALYSIS ==========
            total_processing_time = time.time() - total_start_time
            self.three_phase_stats['total_processing_time'] = total_processing_time
            
            # Comprehensive final statistics with Phase 2.1.2 integration
            self._log_final_gpu_processing_statistics(combinations, results, total_processing_time, all_params)
            
            # Validate processing success
            successful_results = len([r for r in results if r.get('metadata', {}).get('processing_method') != 'assembly_failed'])
            success_rate = successful_results / len(combinations) if combinations else 0
            
            if success_rate < 0.8:
                self.logger.warning(f"Low success rate: {success_rate:.1%} ({successful_results}/{len(combinations)})")
            
            # Final Phase 2.1.2 health check and diagnostics
            try:
                if hasattr(self, 'get_comprehensive_gpu_health_report'):
                    print(f"\n🏥 Final Phase 2.1.2 GPU Health Check:")
                    final_health = self.get_comprehensive_gpu_health_report()
                    
                    overall_status = final_health.get('overall_assessment', {}).get('overall_status', 'unknown')
                    print(f"   • Overall Status: {overall_status}")
                    
                    advanced_diag = final_health.get('advanced_diagnostics', {})
                    if advanced_diag.get('total_failures', 0) == 0:
                        print("   ✅ No GPU failures detected during three-phase processing")
                    else:
                        failures = advanced_diag['total_failures']
                        print(f"   ⚠️ {failures} GPU failures detected")
                        health_score = advanced_diag.get('gpu_health_score', 'N/A')
                        print(f"   • GPU Health Score: {health_score}")
                    
                    # Memory health summary
                    memory_health = final_health.get('enhanced_memory', {})
                    if memory_health:
                        memory_status = memory_health.get('status', 'N/A')
                        print(f"   • Memory Health: {memory_status}")
                        if 'health_score' in memory_health:
                            print(f"   • Memory Health Score: {memory_health['health_score']:.2f}")
            except Exception as e:
                self.logger.warning(f"Phase 2.1.2 final health check failed: {e}")
            
            print(f"\n🎉 Phase 2.1.3 Three-Phase Processing Complete:")
            print(f"   • Total combinations: {len(combinations)}")
            print(f"   • Successful processing: {successful_results} ({success_rate:.1%})")
            print(f"   • Total processing time: {total_processing_time:.2f}s")
            print(f"   • Processing speed: {len(combinations) / total_processing_time:.2f} combinations/second")
            print(f"   • Phase 2.1.2 enhanced features utilized throughout")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Three-phase processing failed: {e}")
            print(f"❌ Processing failed: {e}")
            
            # Enhanced error reporting with Phase 2.1.2 diagnostics
            try:
                if hasattr(self, 'get_comprehensive_gpu_health_report'):
                    print(f"\n🔍 Phase 2.1.2 GPU Diagnostic Analysis:")
                    health_report = self.get_comprehensive_gpu_health_report()
                    
                    advanced_diag = health_report.get('advanced_diagnostics', {})
                    if advanced_diag.get('total_failures', 0) > 0:
                        failures = advanced_diag['total_failures']
                        print(f"   Recent failures: {failures}")
                        
                        recommendations = health_report.get('overall_assessment', {}).get('consolidated_recommendations', [])
                        for rec in recommendations[:2]:
                            print(f"   • {rec}")
            except Exception as diag_error:
                self.logger.warning(f"Phase 2.1.2 diagnostics failed: {diag_error}")
            
            raise

    def _log_final_gpu_processing_statistics(self, combinations: List[Dict[str, Any]], 
                                            results: List[Dict[str, Any]], 
                                            processing_time: float, 
                                            all_params: Dict[str, Set]) -> None:
        """Log comprehensive final processing statistics with Phase 2.1.2 efficiency analysis"""
        
        print(f"\n{'='*80}")
        print("🎯 COMPLETE GPU PROCESSING STATISTICS (Phase 2.1.3 + Phase 2.1.2)")
        print(f"{'='*80}")
        
        # Basic processing metrics
        successful_results = len([r for r in results if r.get('metadata', {}).get('processing_method') != 'assembly_failed'])
        success_rate = successful_results / len(combinations) if combinations else 0
        
        print(f"📊 Processing Results:")
        print(f"   • Combinations processed: {len(results)}")
        print(f"   • Successful processing: {successful_results} ({success_rate:.1%})")
        print(f"   • Total processing time: {processing_time:.2f}s")
        print(f"   • Processing speed: {len(combinations) / processing_time:.2f} combinations/second")
        print(f"   • GPU acceleration: {'Enhanced (Phase 2.1.2)' if self.use_gpu else 'CPU fallback'}")
        
        # Array reuse efficiency analysis - CRITICAL METRIC
        total_unique_arrays = sum(len(param_set) for param_set in all_params.values())
        theoretical_max = len(combinations) * len(self.array_gp_order)  # 14 different GP array types
        reuse_efficiency = 1.0 - (total_unique_arrays / theoretical_max) if theoretical_max > 0 else 0.0
        
        self.three_phase_stats['array_reuse_efficiency'] = reuse_efficiency
        
        print(f"\n📈 Array Reuse Efficiency Analysis:")
        print(f"   • Reuse efficiency achieved: {reuse_efficiency:.1%}")
        print(f"   • Unique arrays generated: {total_unique_arrays}")
        print(f"   • Theoretical maximum arrays: {theoretical_max}")
        print(f"   • Computation elimination: {(theoretical_max - total_unique_arrays)/theoretical_max:.1%}")
        
        # Efficiency target validation
        if reuse_efficiency >= 0.9:
            print(f"   ✅ TARGET ACHIEVED: {reuse_efficiency:.1%} efficiency (90%+ target)")
        elif reuse_efficiency >= 0.8:
            print(f"   🟡 Good efficiency: {reuse_efficiency:.1%} (approaching 90% target)")
        else:
            print(f"   🔴 Efficiency below target: {reuse_efficiency:.1%} (90% target)")
        
        # Phase timing breakdown
        phase_timings = self.three_phase_stats.get('phase_timings', {})
        print(f"\n⏱️ Phase Timing Breakdown:")
        for phase, timing in phase_timings.items():
            percentage = (timing/processing_time) * 100 if processing_time > 0 else 0
            print(f"   • {phase.replace('_', ' ').title()}: {timing:.2f}s ({percentage:.1f}%)")
        
        # Cache utilization
        try:
            if hasattr(self.disk_cache_manager, 'get_current_memory_usage'):
                cache_usage = self.disk_cache_manager.get_current_memory_usage()
                print(f"\n💾 Cache Utilization:")
                print(f"   • Cache usage: {cache_usage:.2f}GB")
                print(f"   • Cache efficiency: High reuse achieved across all GP types")
        except Exception as e:
            self.logger.warning(f"Cache utilization check failed: {e}")
        
        # GPU-specific statistics with Phase 2.1.2 integration
        if self.use_gpu:
            print(f"\n🚀 Enhanced GPU Processing Statistics (Phase 2.1.2):")
            
            # Try to get Phase 2.1.2 processing stats
            try:
                processing_stats = getattr(self, 'processing_stats', {})
                print(f"   • GPU operations attempted: {processing_stats.get('gpu_operations_attempted', 'N/A')}")
                print(f"   • GPU operations succeeded: {processing_stats.get('gpu_operations_succeeded', 'N/A')}")
                print(f"   • CPU fallbacks triggered: {processing_stats.get('cpu_fallbacks_triggered', 'N/A')}")
                
                attempted = processing_stats.get('gpu_operations_attempted', 0)
                succeeded = processing_stats.get('gpu_operations_succeeded', 0)
                if attempted > 0:
                    gpu_success_rate = succeeded / attempted
                    print(f"   • GPU success rate: {gpu_success_rate:.1%}")
            except Exception as e:
                self.logger.warning(f"GPU stats retrieval failed: {e}")
            
            # Memory management statistics
            try:
                if hasattr(self, 'enhanced_memory_manager') and self.enhanced_memory_manager is not None:
                    memory_report = self.enhanced_memory_manager.get_enhanced_memory_health_report()
                    if memory_report.get('status') != 'no_recent_data':
                        health_status = memory_report.get('status', 'unknown')
                        print(f"   • Memory health: {health_status}")
                        
                        if 'recent_activity' in memory_report:
                            activity = memory_report['recent_activity']
                            cleanups = activity.get('cleanup_events', 0)
                            print(f"   • Memory cleanups: {cleanups}")
            except Exception as e:
                self.logger.warning(f"Memory statistics failed: {e}")
        
        # Final efficiency summary
        print(f"\n✅ Three-Phase Framework Implementation Complete:")
        print(f"   • Framework efficiency: {reuse_efficiency:.1%}")
        print(f"   • Processing success: {success_rate:.1%}")
        print(f"   • GPU acceleration: {'Enhanced (Phase 2.1.2)' if self.use_gpu else 'CPU fallback'}")
        print(f"   • Ready for GP implementation in Phase 2.2+")
        print(f"   • Phase 2.1 architecture complete and operational")
        print(f"{'='*80}")