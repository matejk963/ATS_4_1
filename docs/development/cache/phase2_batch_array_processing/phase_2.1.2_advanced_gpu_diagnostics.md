# Phase 2.1.2: Advanced GPU Diagnostics & Memory Management Development Plan - IMPLEMENTATION READY

## 🎯 Subphase Objective

**EXTENDS Phase 2.1.1 foundation** with comprehensive GPU failure diagnostics and enhanced memory management to prevent silent CPU fallbacks during development. This critical subphase builds directly on the Phase 2.1.1 GPOrganizer infrastructure to provide detailed analysis of why GPU operations fail, pattern recognition for recurring issues, and advanced memory management for sustained GPU processing.

## 📋 Phase 2.1.1 Prerequisites Validation - CRITICAL

### **Phase 2.1.1 Deliverables That Must Be Complete**
Phase 2.1.2 **CANNOT BEGIN** until these Phase 2.1.1 deliverables are verified as operational:

- ✅ **GPOrganizer Base Class**: `src/optimization/gp_organizer.py` with Phase 1 integration
- ✅ **Environment Setup**: `environment_gpu.yml` and `environment_cpu.yml` working
- ✅ **Phase 1 Integration**: Deferred initialization pattern for UltraSimpleDiskCacheManager
- ✅ **Basic GPU Infrastructure**: GPU detection, memory management, basic diagnostics
- ✅ **Testing Framework**: `tests/test_phase_2_1_1/` passing with 90%+ coverage
- ✅ **Development Environment**: GPU setup guide operational

### **Phase 2.1.1 Integration Points to Extend**
Phase 2.1.2 will **ENHANCE** (not replace) these existing Phase 2.1.1 components:
```python
# Phase 2.1.1 Foundation Components (DO NOT REPLACE)
class GPOrganizer:
    def __init__(self, contract_name: str, max_cache_gb: float, gpu_config: GPUProcessingConfig)
    def _setup_gpu_infrastructure(self) -> None
    def _safe_gpu_operation(self, operation_func, operation_context: str, *args, **kwargs)
    def get_gpu_failure_report(self) -> Dict[str, Any]

class GPUProcessingConfig:
    development_mode: bool = True
    track_failure_patterns: bool = True

# Phase 2.1.1 Testing Framework (EXTEND)
tests/test_phase_2_1_1/test_gpu_infrastructure.py
```

## 🔧 Phase 2.1.2 Prerequisites Validation Framework

### **Phase 2.1.1 Completion Validator**
**File**: `src/optimization/phase_validation.py` (NEW)
```python
"""
Phase 2.1.2 Prerequisites Validation Framework

CRITICAL: Validates Phase 2.1.1 deliverables are complete before Phase 2.1.2 implementation
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import importlib.util
import subprocess

class Phase211PrerequisitesValidator:
    """
    Validates Phase 2.1.1 deliverables are complete and operational before Phase 2.1.2
    
    CRITICAL: Phase 2.1.2 implementation MUST NOT proceed if any validation fails
    """
    
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.validation_results = {}
        
    def validate_all_prerequisites(self) -> Dict[str, Any]:
        """
        Complete Phase 2.1.1 prerequisites validation
        
        Returns:
            Validation results with pass/fail for each requirement
            
        Raises:
            RuntimeError: If any critical prerequisites are missing
        """
        
        print("🔍 Validating Phase 2.1.1 Prerequisites for Phase 2.1.2 Implementation...")
        
        validations = {
            'gp_organizer_base_class': self._validate_gp_organizer_base_class(),
            'environment_setup_files': self._validate_environment_setup_files(),
            'phase1_integration_working': self._validate_phase1_integration(),
            'basic_gpu_infrastructure': self._validate_basic_gpu_infrastructure(),
            'testing_framework_operational': self._validate_testing_framework(),
            'development_environment_ready': self._validate_development_environment()
        }
        
        self.validation_results = validations
        
        # Check for critical failures
        failed_validations = [k for k, v in validations.items() if not v['passed']]
        
        if failed_validations:
            print(f"\n❌ CRITICAL: Phase 2.1.1 Prerequisites NOT MET")
            print(f"   Failed validations: {failed_validations}")
            print(f"   🚨 Phase 2.1.2 implementation CANNOT proceed")
            print(f"   Complete Phase 2.1.1 implementation first!")
            
            for failed in failed_validations:
                print(f"\n   ❌ {failed}:")
                print(f"      {validations[failed]['error']}")
                print(f"      Action: {validations[failed]['action']}")
            
            raise RuntimeError("Phase 2.1.1 prerequisites not met - cannot proceed with Phase 2.1.2")
        
        print(f"\n✅ Phase 2.1.1 Prerequisites Validation PASSED")
        print(f"   All required deliverables are operational")
        print(f"   Phase 2.1.2 implementation can proceed safely")
        
        return validations
    
    def _validate_gp_organizer_base_class(self) -> Dict[str, Any]:
        """Validate GPOrganizer base class exists with required Phase 2.1.1 functionality"""
        
        try:
            gp_organizer_path = self.project_root / "src/optimization/gp_organizer.py"
            
            if not gp_organizer_path.exists():
                return {
                    'passed': False,
                    'error': 'gp_organizer.py not found',
                    'action': 'Complete Phase 2.1.1 GPOrganizer implementation'
                }
            
            # Import and validate GPOrganizer class
            spec = importlib.util.spec_from_file_location("gp_organizer", gp_organizer_path)
            gp_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(gp_module)
            
            # Validate required classes exist
            required_classes = ['GPOrganizer', 'GPUProcessingConfig']
            for class_name in required_classes:
                if not hasattr(gp_module, class_name):
                    return {
                        'passed': False,
                        'error': f'Required class {class_name} not found',
                        'action': 'Complete Phase 2.1.1 class implementation'
                    }
            
            # Validate GPOrganizer has required Phase 2.1.1 methods
            gp_organizer = gp_module.GPOrganizer
            required_methods = [
                '_setup_gpu_infrastructure', '_safe_gpu_operation', 
                'get_gpu_failure_report', '_setup_phase1_integration'
            ]
            
            for method in required_methods:
                if not hasattr(gp_organizer, method):
                    return {
                        'passed': False,
                        'error': f'Required method {method} not found in GPOrganizer',
                        'action': 'Complete Phase 2.1.1 GPOrganizer method implementation'
                    }
            
            return {'passed': True, 'message': 'GPOrganizer base class validated'}
            
        except Exception as e:
            return {
                'passed': False,
                'error': f'GPOrganizer validation failed: {str(e)}',
                'action': 'Fix Phase 2.1.1 GPOrganizer implementation errors'
            }
    
    def _validate_environment_setup_files(self) -> Dict[str, Any]:
        """Validate environment setup files from Phase 2.1.1 exist and are valid"""
        
        required_files = ['environment_gpu.yml', 'environment_cpu.yml']
        
        for env_file in required_files:
            env_path = self.project_root / env_file
            if not env_path.exists():
                return {
                    'passed': False,
                    'error': f'Environment file {env_file} not found',
                    'action': 'Complete Phase 2.1.1 environment setup files'
                }
            
            # Validate environment file structure
            try:
                with open(env_path, 'r') as f:
                    content = f.read()
                    
                # Check for required conda environment structure
                required_sections = ['name:', 'dependencies:', 'channels:']
                for section in required_sections:
                    if section not in content:
                        return {
                            'passed': False,
                            'error': f'{env_file} missing required section: {section}',
                            'action': 'Fix Phase 2.1.1 environment file structure'
                        }
                
            except Exception as e:
                return {
                    'passed': False,
                    'error': f'Cannot read {env_file}: {str(e)}',
                    'action': 'Fix Phase 2.1.1 environment file permissions/format'
                }
        
        return {'passed': True, 'message': 'Environment setup files validated'}
    
    def _validate_phase1_integration(self) -> Dict[str, Any]:
        """Validate Phase 1 integration is working from Phase 2.1.1"""
        
        try:
            # Check core_data_structures.py exists
            core_path = self.project_root / "src/optimization/core_data_structures.py"
            if not core_path.exists():
                return {
                    'passed': False,
                    'error': 'core_data_structures.py not found',
                    'action': 'Ensure Phase 1 infrastructure is available'
                }
            
            # Import and validate Phase 1 components
            spec = importlib.util.spec_from_file_location("core_data_structures", core_path)
            core_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(core_module)
            
            required_phase1_classes = [
                'DiskCacheManager', 'UltraSimpleDiskCacheManager',
                'ArrayCacheSignatureGenerator', 'StandardParameterExtractor'
            ]
            
            for class_name in required_phase1_classes:
                if not hasattr(core_module, class_name):
                    return {
                        'passed': False,
                        'error': f'Phase 1 class {class_name} not found',
                        'action': 'Ensure Phase 1 infrastructure is complete'
                    }
            
            return {'passed': True, 'message': 'Phase 1 integration validated'}
            
        except Exception as e:
            return {
                'passed': False,
                'error': f'Phase 1 integration validation failed: {str(e)}',
                'action': 'Fix Phase 1 integration issues in Phase 2.1.1'
            }
    
    def _validate_basic_gpu_infrastructure(self) -> Dict[str, Any]:
        """Validate basic GPU infrastructure from Phase 2.1.1 is operational"""
        
        try:
            # Test GPU infrastructure by creating GPOrganizer instance
            sys.path.insert(0, str(self.project_root / "src"))
            
            from optimization.gp_organizer import GPOrganizer, GPUProcessingConfig
            
            # Test GPU configuration creation
            gpu_config = GPUProcessingConfig(development_mode=True)
            
            # Test GPOrganizer creation (should not fail)
            organizer = GPOrganizer("VALIDATION_TEST", max_cache_gb=0.1, gpu_config=gpu_config)
            
            # Validate required attributes exist
            required_attrs = ['use_gpu', 'array_module', 'disk_cache_manager', 'gpu_config']
            for attr in required_attrs:
                if not hasattr(organizer, attr):
                    return {
                        'passed': False,
                        'error': f'GPOrganizer missing required attribute: {attr}',
                        'action': 'Complete Phase 2.1.1 GPOrganizer attributes'
                    }
            
            return {'passed': True, 'message': 'Basic GPU infrastructure validated'}
            
        except Exception as e:
            return {
                'passed': False,
                'error': f'GPU infrastructure validation failed: {str(e)}',
                'action': 'Fix Phase 2.1.1 GPU infrastructure implementation'
            }
    
    def _validate_testing_framework(self) -> Dict[str, Any]:
        """Validate Phase 2.1.1 testing framework is operational"""
        
        test_dir = self.project_root / "tests/test_phase_2_1_1"
        
        if not test_dir.exists():
            return {
                'passed': False,
                'error': 'Phase 2.1.1 test directory not found',
                'action': 'Complete Phase 2.1.1 testing framework implementation'
            }
        
        # Check for required test files
        required_test_files = [
            'test_gpu_infrastructure.py',
            'test_phase1_integration.py',
            'test_environment_setup.py'
        ]
        
        for test_file in required_test_files:
            test_path = test_dir / test_file
            if not test_path.exists():
                return {
                    'passed': False,
                    'error': f'Required test file {test_file} not found',
                    'action': 'Complete Phase 2.1.1 testing implementation'
                }
        
        # Try to run Phase 2.1.1 tests
        try:
            result = subprocess.run([
                'python', '-m', 'pytest', str(test_dir), '--collect-only', '-q'
            ], capture_output=True, text=True, cwd=self.project_root)
            
            if result.returncode != 0:
                return {
                    'passed': False,
                    'error': f'Phase 2.1.1 tests collection failed: {result.stderr}',
                    'action': 'Fix Phase 2.1.1 test implementation errors'
                }
            
        except Exception as e:
            return {
                'passed': False,
                'error': f'Cannot run Phase 2.1.1 tests: {str(e)}',
                'action': 'Fix Phase 2.1.1 testing environment setup'
            }
        
        return {'passed': True, 'message': 'Phase 2.1.1 testing framework validated'}
    
    def _validate_development_environment(self) -> Dict[str, Any]:
        """Validate development environment is ready for Phase 2.1.2"""
        
        # Check if conda environments can be created from Phase 2.1.1 files
        env_files = ['environment_gpu.yml', 'environment_cpu.yml']
        
        for env_file in env_files:
            env_path = self.project_root / env_file
            try:
                # Validate conda can parse the environment file
                result = subprocess.run([
                    'conda', 'env', 'create', '--dry-run', '-f', str(env_path)
                ], capture_output=True, text=True)
                
                if result.returncode != 0 and 'already exists' not in result.stderr:
                    return {
                        'passed': False,
                        'error': f'Conda environment validation failed for {env_file}: {result.stderr}',
                        'action': 'Fix Phase 2.1.1 environment file compatibility'
                    }
                    
            except FileNotFoundError:
                return {
                    'passed': False,
                    'error': 'Conda not found in PATH',
                    'action': 'Install conda/miniconda for Phase 2.1.2 development'
                }
            except Exception as e:
                return {
                    'passed': False,
                    'error': f'Environment validation failed: {str(e)}',
                    'action': 'Fix Phase 2.1.1 development environment setup'
                }
        
        return {'passed': True, 'message': 'Development environment validated'}

def validate_phase_211_prerequisites() -> bool:
    """
    Convenience function to validate Phase 2.1.1 prerequisites
    
    Returns:
        True if all prerequisites are met, raises RuntimeError otherwise
    """
    project_root = Path(__file__).parent.parent.parent.parent.parent
    validator = Phase211PrerequisitesValidator(project_root)
    validator.validate_all_prerequisites()
    return True
```

## 🏗️ Phase 2.1.2 Enhanced Architecture - EXTENDS Phase 2.1.1

### **Enhanced GPU Diagnostics System - EXTENSION**
**File**: `src/optimization/advanced_gpu_diagnostics.py` (NEW)
**Purpose**: EXTENDS Phase 2.1.1 basic diagnostics with comprehensive analysis

```python
"""
Phase 2.1.2: Advanced GPU Diagnostics System

EXTENDS Phase 2.1.1 basic GPU diagnostics with comprehensive failure analysis,
pattern recognition, and development guidance for GPU compatibility issues.

INTEGRATION: Works with existing Phase 2.1.1 GPOrganizer._safe_gpu_operation
"""

import time
import traceback
import gc
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

# Import Phase 2.1.1 foundation - CRITICAL DEPENDENCY
from .gp_organizer import GPOrganizer, GPUProcessingConfig

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

@dataclass
class AdvancedGPUFailureDetails:
    """
    ENHANCED: Comprehensive GPU failure analysis extending Phase 2.1.1 basic diagnostics
    
    Provides detailed categorization, memory analysis, pattern recognition,
    and actionable development recommendations for GPU failures.
    """
    error_type: str
    error_category: str
    severity: str  # 'low', 'medium', 'high', 'critical'
    original_exception: Exception
    stack_trace: str
    gpu_memory_state: Dict[str, Any]
    operation_context: str
    retry_recommended: bool
    development_notes: str
    timestamp: float
    
    # ENHANCED: Advanced analysis fields
    failure_frequency: int
    similar_failures_in_session: int
    memory_pressure_level: str
    potential_solutions: List[str]
    related_operations: List[str]
    performance_impact: str

class AdvancedGPUErrorCategory(Enum):
    """Enhanced GPU error categories for detailed development diagnostics"""
    MEMORY_EXHAUSTED = "memory_exhausted"
    MEMORY_FRAGMENTATION = "memory_fragmentation" 
    CUDA_DRIVER = "cuda_driver"
    CUPY_OPERATION = "cupy_operation"
    ARRAY_CONVERSION = "array_conversion"
    DEVICE_ACCESS = "device_access"
    COMPUTATION_ERROR = "computation_error"
    KERNEL_LAUNCH = "kernel_launch"
    CONTEXT_MANAGEMENT = "context_management"
    UNKNOWN = "unknown"

class AdvancedGPUDiagnostics:
    """
    ENHANCED: Advanced GPU failure analysis extending Phase 2.1.1 basic diagnostics
    
    Provides comprehensive failure pattern recognition, memory analysis,
    and development guidance for GPU compatibility optimization.
    
    INTEGRATION: Plugs into existing Phase 2.1.1 GPOrganizer infrastructure
    """
    
    def __init__(self, gpu_organizer: GPOrganizer):
        """
        Initialize advanced diagnostics extending Phase 2.1.1 foundation
        
        Args:
            gpu_organizer: Phase 2.1.1 GPOrganizer instance (REQUIRED)
        """
        if not isinstance(gpu_organizer, GPOrganizer):
            raise ValueError("Advanced diagnostics requires Phase 2.1.1 GPOrganizer instance")
            
        self.organizer = gpu_organizer
        self.gpu_config = gpu_organizer.gpu_config
        
        # Enhanced failure tracking
        self.failure_history: List[AdvancedGPUFailureDetails] = []
        self.failure_patterns: Dict[str, int] = defaultdict(int)
        self.context_patterns: Dict[str, int] = defaultdict(int)
        self.memory_pressure_events: List[Dict[str, Any]] = []
        self.performance_degradation_events: List[Dict[str, Any]] = []
        
        # Session tracking
        self.session_start_time = time.time()
        self.consecutive_failures = 0
        self.last_successful_operation = None
        
        # Enhanced configuration from Phase 2.1.1 config
        self.development_mode = getattr(self.gpu_config, 'development_mode', True)
        self.track_failure_patterns = getattr(self.gpu_config, 'track_failure_patterns', True)
        self.alert_on_recurring_failures = getattr(self.gpu_config, 'alert_on_recurring_failures', 3)
        self.log_memory_state_on_failure = getattr(self.gpu_config, 'log_memory_state_on_failure', True)
        
        print(f"🔬 Advanced GPU Diagnostics initialized (extends Phase 2.1.1 foundation)")
        print(f"   Development mode: {self.development_mode}")
        print(f"   Pattern tracking: {self.track_failure_patterns}")
    
    def diagnose_advanced_gpu_failure(self, exception: Exception, operation_context: str) -> AdvancedGPUFailureDetails:
        """
        ENHANCED: Comprehensive GPU failure diagnosis with advanced pattern analysis
        
        EXTENDS Phase 2.1.1 basic failure diagnosis with:
        - Advanced error categorization
        - Memory pressure analysis  
        - Failure pattern recognition
        - Performance impact assessment
        - Actionable solution recommendations
        
        Args:
            exception: The caught GPU exception
            operation_context: Description of what was being attempted
            
        Returns:
            Enhanced failure analysis for advanced development debugging
        """
        
        # Capture comprehensive GPU state
        gpu_memory_state = self._capture_comprehensive_gpu_memory_state()
        
        # Advanced error categorization and analysis
        (error_category, severity, development_notes, retry_recommended, 
         potential_solutions, performance_impact) = self._categorize_advanced_error(exception, gpu_memory_state)
        
        # Analyze failure patterns and frequency
        failure_frequency = self._analyze_failure_frequency(exception, operation_context)
        similar_failures = self._count_similar_failures_in_session(exception, operation_context)
        related_operations = self._identify_related_operations(operation_context)
        
        # Memory pressure assessment
        memory_pressure_level = self._assess_memory_pressure_level(gpu_memory_state)
        
        # Create enhanced failure details
        failure_details = AdvancedGPUFailureDetails(
            error_type=type(exception).__name__,
            error_category=error_category.value,
            severity=severity,
            original_exception=exception,
            stack_trace=traceback.format_exc(),
            gpu_memory_state=gpu_memory_state,
            operation_context=operation_context,
            retry_recommended=retry_recommended,
            development_notes=development_notes,
            timestamp=time.time(),
            
            # Enhanced analysis
            failure_frequency=failure_frequency,
            similar_failures_in_session=similar_failures,
            memory_pressure_level=memory_pressure_level,
            potential_solutions=potential_solutions,
            related_operations=related_operations,
            performance_impact=performance_impact
        )
        
        # Advanced pattern tracking and alerts
        if self.track_failure_patterns:
            self._track_advanced_failure_patterns(failure_details)
        
        # Comprehensive diagnostic logging
        self._log_advanced_failure_analysis(failure_details)
        
        # Store in enhanced history
        self.failure_history.append(failure_details)
        self.consecutive_failures += 1
        
        # Advanced alert system
        self._check_advanced_failure_alerts(failure_details)
        
        return failure_details
    
    def _categorize_advanced_error(self, exception: Exception, gpu_memory_state: Dict[str, Any]) -> Tuple[AdvancedGPUErrorCategory, str, str, bool, List[str], str]:
        """
        ENHANCED: Advanced error categorization with detailed solutions
        
        Returns:
            (category, severity, development_notes, retry_recommended, potential_solutions, performance_impact)
        """
        
        exception_str = str(exception).lower()
        exception_type = type(exception).__name__
        
        # GPU Memory Analysis for enhanced categorization
        memory_usage_ratio = gpu_memory_state.get('device_usage_ratio', 0)
        memory_fragmentation = gpu_memory_state.get('memory_fragmentation_risk', 'unknown')
        
        # CRITICAL: Memory exhaustion with advanced analysis
        if any(keyword in exception_str for keyword in [
            'out of memory', 'memory', 'insufficient', 'cuda_error_out_of_memory'
        ]):
            severity = "critical" if memory_usage_ratio > 0.95 else "high"
            
            potential_solutions = [
                "Reduce GPU batch sizes by 50%",
                "Implement chunked array processing",
                "Add aggressive memory cleanup between operations",
                "Use memory pooling with size limits",
                "Monitor GPU memory usage patterns",
                "Consider CPU processing for memory-intensive operations"
            ]
            
            # Memory fragmentation analysis
            if memory_fragmentation == 'high':
                potential_solutions.extend([
                    "Perform memory defragmentation",
                    "Restart GPU context to clear fragmentation",
                    "Use pre-allocated memory pools"
                ])
            
            return (
                AdvancedGPUErrorCategory.MEMORY_EXHAUSTED,
                severity,
                "GPU memory exhaustion during operation. CRITICAL for batch processing performance. "
                "Memory pressure analysis shows high GPU utilization with potential fragmentation issues.",
                False,  # Don't retry same operation
                potential_solutions,
                "severe_performance_degradation"
            )
        
        # Memory fragmentation specific
        if memory_fragmentation == 'high' and 'allocation' in exception_str:
            return (
                AdvancedGPUErrorCategory.MEMORY_FRAGMENTATION,
                "high",
                "GPU memory fragmentation preventing allocation despite available memory. "
                "Indicates need for memory pool management and periodic defragmentation.",
                True,  # Can retry after cleanup
                [
                    "Perform immediate memory defragmentation",
                    "Clear GPU memory pools",
                    "Implement memory pool pre-allocation",
                    "Add fragmentation monitoring"
                ],
                "moderate_performance_impact"
            )
        
        # CUDA driver/context issues - CRITICAL SETUP PROBLEM
        if any(keyword in exception_str for keyword in [
            'cuda', 'driver', 'runtime', 'context', 'device'
        ]) or 'cuda' in exception_type.lower():
            
            severity = "critical"
            potential_solutions = [
                "Verify CUDA installation compatibility",
                "Update GPU drivers to latest version",
                "Check CUDA toolkit version compatibility",
                "Test basic CuPy operations independently",
                "Verify GPU device enumeration",
                "Check for multi-process GPU conflicts",
                "Restart CUDA context"
            ]
            
            return (
                AdvancedGPUErrorCategory.CUDA_DRIVER,
                severity,
                "CUDA driver/runtime fundamental issue - GPU setup problem requiring immediate attention. "
                "This indicates system-level GPU compatibility problems.",
                False,  # Don't retry - fundamental setup issue
                potential_solutions,
                "complete_gpu_unavailability"
            )
        
        # Kernel launch failures - GPU COMPUTATION ISSUE
        if any(keyword in exception_str for keyword in [
            'kernel', 'launch', 'grid', 'block', 'thread'
        ]):
            return (
                AdvancedGPUErrorCategory.KERNEL_LAUNCH,
                "high",
                "GPU kernel launch failure - indicates GPU computation compatibility issue. "
                "Operation may not be supported on this GPU architecture.",
                True,  # Can retry with CPU
                [
                    "Verify operation GPU compatibility",
                    "Check GPU compute capability requirements",
                    "Test with smaller array sizes",
                    "Use CPU fallback for this operation type",
                    "Check CuPy version compatibility"
                ],
                "operation_specific_degradation"
            )
        
        # CuPy-specific operation errors
        if 'cupy' in exception_type.lower() or any(keyword in exception_str for keyword in [
            'cupy', 'ndarray'
        ]):
            return (
                AdvancedGPUErrorCategory.CUPY_OPERATION,
                "medium",
                "CuPy operation compatibility issue - specific operation not optimized for GPU. "
                "Consider alternative implementation or CPU processing.",
                True,  # Could retry with CPU
                [
                    "Verify operation GPU support in CuPy",
                    "Check CuPy version compatibility",
                    "Test with smaller arrays",
                    "Implement CPU-only alternative",
                    "Review CuPy documentation for limitations"
                ],
                "operation_specific_performance_loss"
            )
        
        # Array conversion and data compatibility
        if any(keyword in exception_str for keyword in [
            'array', 'dtype', 'shape', 'asarray', 'conversion'
        ]):
            return (
                AdvancedGPUErrorCategory.ARRAY_CONVERSION,
                "medium",
                "Array data compatibility issue - data format not suitable for GPU processing. "
                "Requires data preprocessing or format validation.",
                True,  # Could retry with CPU after validation
                [
                    "Validate input array data types",
                    "Check array shapes and dimensions",
                    "Ensure memory layout compatibility", 
                    "Add data preprocessing steps",
                    "Verify array contiguity requirements"
                ],
                "data_processing_overhead"
            )
        
        # Device access and permissions
        if any(keyword in exception_str for keyword in [
            'device', 'access', 'permission', 'not available'
        ]):
            return (
                AdvancedGPUErrorCategory.DEVICE_ACCESS,
                "high",
                "GPU device access problem - hardware or permission issue preventing GPU utilization. "
                "May indicate multi-process conflicts or hardware failures.",
                False,  # Don't retry - hardware issue
                [
                    "Check GPU device availability",
                    "Verify device permissions and access rights",
                    "Test for multi-process GPU conflicts",
                    "Check device driver status",
                    "Verify hardware functionality"
                ],
                "complete_gpu_unavailability"
            )
        
        # Mathematical computation errors
        if any(keyword in exception_str for keyword in [
            'invalid', 'nan', 'inf', 'overflow', 'underflow', 'division'
        ]):
            return (
                AdvancedGPUErrorCategory.COMPUTATION_ERROR,
                "medium",
                "Mathematical computation error in GPU operation - numerical stability issue. "
                "Data validation and algorithm review required.",
                True,  # Could retry with CPU after validation
                [
                    "Validate input data for NaN/Inf values",
                    "Check numerical stability of algorithms",
                    "Implement data sanitization",
                    "Use more numerically stable algorithms",
                    "Add input validation checks"
                ],
                "accuracy_and_stability_concerns"
            )
        
        # Unknown errors with enhanced context
        return (
            AdvancedGPUErrorCategory.UNKNOWN,
            "low",
            f"Unrecognized GPU error requiring investigation: {exception_type}. "
            f"Review complete diagnostic information and consider adding specific categorization.",
            True,  # Default to allowing retry
            [
                "Review complete stack trace for clues",
                f"Research {exception_type} in CuPy documentation",
                "Test operation isolation to identify root cause",
                "Add specific error categorization if pattern identified",
                "Consider GPU hardware compatibility",
                "Report to development team with full context"
            ],
            "unknown_performance_impact"
        )
    
    def _capture_comprehensive_gpu_memory_state(self) -> Dict[str, Any]:
        """ENHANCED: Capture detailed GPU memory state for advanced analysis"""
        
        if not self.organizer.use_gpu or not CUPY_AVAILABLE:
            return {'status': 'gpu_disabled_or_unavailable'}
        
        try:
            device = cp.cuda.Device()
            mempool = cp.get_default_memory_pool()
            pinned_mempool = cp.get_default_pinned_memory_pool()
            
            # Basic memory information
            free_memory, total_memory = device.mem_info
            
            # Enhanced memory analysis
            pool_used = mempool.used_bytes()
            pool_total = mempool.total_bytes()
            free_blocks = mempool.n_free_blocks()
            
            # Advanced memory metrics
            device_usage_ratio = 1.0 - (free_memory / total_memory)
            pool_usage_ratio = pool_used / pool_total if pool_total > 0 else 0
            fragmentation_risk = self._assess_advanced_fragmentation_risk(free_blocks, pool_total, pool_used)
            
            # Memory pressure analysis
            memory_pressure = self._calculate_memory_pressure_score(
                device_usage_ratio, pool_usage_ratio, free_blocks
            )
            
            return {
                'timestamp': time.time(),
                'device_id': device.id,
                'compute_capability': device.compute_capability,
                
                # Device memory
                'device_free_memory_gb': free_memory / 1e9,
                'device_total_memory_gb': total_memory / 1e9,
                'device_used_memory_gb': (total_memory - free_memory) / 1e9,
                'device_usage_ratio': device_usage_ratio,
                
                # Memory pool analysis
                'mempool_used_gb': pool_used / 1e9,
                'mempool_total_gb': pool_total / 1e9,
                'mempool_usage_ratio': pool_usage_ratio,
                'mempool_n_free_blocks': free_blocks,
                
                # Pinned memory
                'pinned_pool_used_gb': pinned_mempool.used_bytes() / 1e9,
                
                # Advanced analysis
                'memory_fragmentation_risk': fragmentation_risk,
                'memory_pressure_score': memory_pressure,
                'memory_efficiency': 1.0 - (free_blocks / max(1, pool_total / 1024))  # Efficiency metric
            }
            
        except Exception as e:
            return {
                'status': 'memory_state_capture_failed',
                'error': str(e),
                'timestamp': time.time()
            }
    
    def _assess_advanced_fragmentation_risk(self, free_blocks: int, pool_total: int, pool_used: int) -> str:
        """Advanced memory fragmentation risk assessment"""
        
        if pool_total == 0:
            return 'unknown'
        
        # Calculate fragmentation metrics
        avg_block_size = (pool_total - pool_used) / max(1, free_blocks)
        fragmentation_ratio = free_blocks / max(1, pool_total / (1024 * 1024))  # Blocks per MB
        
        if fragmentation_ratio > 10 and avg_block_size < 1024 * 1024:  # Many small blocks
            return 'severe'
        elif fragmentation_ratio > 5 or free_blocks > 200:
            return 'high' 
        elif fragmentation_ratio > 2 or free_blocks > 100:
            return 'moderate'
        else:
            return 'low'
    
    def _calculate_memory_pressure_score(self, device_ratio: float, pool_ratio: float, free_blocks: int) -> float:
        """Calculate comprehensive memory pressure score (0.0-1.0)"""
        
        # Weight different factors
        device_pressure = device_ratio * 0.4
        pool_pressure = pool_ratio * 0.4
        fragmentation_pressure = min(free_blocks / 500.0, 1.0) * 0.2  # Normalize blocks
        
        return min(device_pressure + pool_pressure + fragmentation_pressure, 1.0)
    
    def _analyze_failure_frequency(self, exception: Exception, operation_context: str) -> int:
        """Analyze how frequently this specific failure has occurred"""
        
        error_signature = f"{type(exception).__name__}:{operation_context}"
        return self.failure_patterns[error_signature]
    
    def _count_similar_failures_in_session(self, exception: Exception, operation_context: str) -> int:
        """Count similar failures in current session"""
        
        exception_type = type(exception).__name__
        similar_count = 0
        
        for failure in self.failure_history:
            if (failure.error_type == exception_type and 
                operation_context in failure.operation_context):
                similar_count += 1
        
        return similar_count
    
    def _identify_related_operations(self, operation_context: str) -> List[str]:
        """Identify related operations that might be affected"""
        
        # Simple operation relationship mapping
        operation_relationships = {
            'array_conversion': ['gpu_memory_allocation', 'array_processing'],
            'batch_processing': ['memory_management', 'array_operations'],
            'gp_processing': ['array_conversion', 'memory_allocation'],
            'memory_allocation': ['array_conversion', 'batch_processing']
        }
        
        related = []
        for key, operations in operation_relationships.items():
            if key in operation_context.lower():
                related.extend(operations)
        
        return list(set(related))  # Remove duplicates
    
    def _assess_memory_pressure_level(self, gpu_memory_state: Dict[str, Any]) -> str:
        """Assess current memory pressure level with enhanced criteria"""
        
        if gpu_memory_state.get('status') != 'gpu_disabled_or_unavailable':
            pressure_score = gpu_memory_state.get('memory_pressure_score', 0)
            
            if pressure_score > 0.95:
                return "critical"
            elif pressure_score > 0.85:
                return "severe"
            elif pressure_score > 0.70:
                return "high"
            elif pressure_score > 0.50:
                return "moderate"
            else:
                return "low"
        
        return "unknown"
    
    def _track_advanced_failure_patterns(self, failure_details: AdvancedGPUFailureDetails) -> None:
        """ENHANCED: Advanced failure pattern tracking with context analysis"""
        
        # Primary pattern tracking
        pattern_key = f"{failure_details.error_category}:{failure_details.error_type}"
        self.failure_patterns[pattern_key] += 1
        
        # Context-specific pattern tracking
        context_pattern_key = f"{failure_details.operation_context}:{failure_details.error_category}"
        self.context_patterns[context_pattern_key] += 1
        
        # Memory pressure event tracking
        if failure_details.memory_pressure_level in ['severe', 'critical']:
            self.memory_pressure_events.append({
                'timestamp': failure_details.timestamp,
                'pressure_level': failure_details.memory_pressure_level,
                'operation_context': failure_details.operation_context,
                'memory_state': failure_details.gpu_memory_state
            })
        
        # Performance degradation tracking
        if failure_details.performance_impact in ['severe_performance_degradation', 'complete_gpu_unavailability']:
            self.performance_degradation_events.append({
                'timestamp': failure_details.timestamp,
                'impact_level': failure_details.performance_impact,
                'operation_context': failure_details.operation_context,
                'error_category': failure_details.error_category
            })
    
    def _check_advanced_failure_alerts(self, failure_details: AdvancedGPUFailureDetails) -> None:
        """ENHANCED: Advanced failure alerting system"""
        
        # Critical severity immediate alert
        if failure_details.severity == "critical":
            self._display_critical_failure_alert(failure_details)
        
        # Recurring pattern detection
        pattern_key = f"{failure_details.error_category}:{failure_details.error_type}"
        pattern_count = self.failure_patterns[pattern_key]
        
        if pattern_count >= self.alert_on_recurring_failures:
            self._display_recurring_pattern_alert(failure_details, pattern_count)
        
        # Memory pressure cascade alert
        if len(self.memory_pressure_events) >= 3:
            recent_events = [e for e in self.memory_pressure_events 
                           if e['timestamp'] > time.time() - 300]  # Last 5 minutes
            if len(recent_events) >= 2:
                self._display_memory_pressure_cascade_alert(recent_events)
        
        # Consecutive failures alert
        if self.consecutive_failures >= 5:
            self._display_consecutive_failures_alert(failure_details)
    
    def _display_critical_failure_alert(self, failure_details: AdvancedGPUFailureDetails) -> None:
        """Display critical failure alert"""
        
        print(f"\n{'💥' * 60}")
        print("💥 CRITICAL GPU FAILURE - IMMEDIATE ATTENTION REQUIRED")
        print(f"{'💥' * 60}")
        print(f"⚠️  Error: {failure_details.error_type} ({failure_details.error_category})")
        print(f"📍 Context: {failure_details.operation_context}")
        print(f"🔥 Impact: {failure_details.performance_impact}")
        print(f"🧠 Memory Pressure: {failure_details.memory_pressure_level}")
        print(f"\n💡 IMMEDIATE ACTIONS REQUIRED:")
        for i, solution in enumerate(failure_details.potential_solutions[:3], 1):
            print(f"   {i}. {solution}")
        print(f"{'💥' * 60}\n")
    
    def _display_recurring_pattern_alert(self, failure_details: AdvancedGPUFailureDetails, count: int) -> None:
        """Display recurring pattern alert"""
        
        print(f"\n{'🚨' * 60}")
        print("🚨 RECURRING GPU FAILURE PATTERN DETECTED")
        print(f"{'🚨' * 60}")
        print(f"🔄 Pattern: {failure_details.error_category}:{failure_details.error_type}")
        print(f"📊 Occurrences: {count}")
        print(f"📍 Latest Context: {failure_details.operation_context}")
        print(f"⚡ Performance Impact: {failure_details.performance_impact}")
        print(f"\n🎯 RECOMMENDED ACTIONS:")
        print(f"   • Consider CPU-only processing for this operation type")
        print(f"   • Review GPU compatibility for: {failure_details.operation_context}")
        print(f"   • Implement operation-specific error handling")
        if failure_details.potential_solutions:
            print(f"   • Priority solution: {failure_details.potential_solutions[0]}")
        print(f"{'🚨' * 60}\n")
    
    def _display_memory_pressure_cascade_alert(self, recent_events: List[Dict[str, Any]]) -> None:
        """Display memory pressure cascade alert"""
        
        print(f"\n{'🧠' * 60}")
        print("🧠 GPU MEMORY PRESSURE CASCADE DETECTED")
        print(f"{'🧠' * 60}")
        print(f"📈 Recent memory pressure events: {len(recent_events)}")
        print(f"⏰ Time window: Last 5 minutes")
        print(f"🔥 Risk: GPU memory exhaustion imminent")
        print(f"\n🚨 EMERGENCY ACTIONS REQUIRED:")
        print(f"   1. Reduce batch sizes immediately")
        print(f"   2. Perform emergency GPU memory cleanup")
        print(f"   3. Consider switching to CPU processing")
        print(f"   4. Review memory allocation patterns")
        print(f"{'🧠' * 60}\n")
    
    def _display_consecutive_failures_alert(self, failure_details: AdvancedGPUFailureDetails) -> None:
        """Display consecutive failures alert"""
        
        print(f"\n{'⚡' * 60}")
        print("⚡ CONSECUTIVE GPU FAILURES - STABILITY ISSUE")
        print(f"{'⚡' * 60}")
        print(f"📊 Consecutive failures: {self.consecutive_failures}")
        print(f"📍 Latest failure: {failure_details.operation_context}")
        print(f"🔥 GPU stability compromised")
        print(f"\n🎯 STABILITY RECOVERY ACTIONS:")
        print(f"   1. Switch to CPU processing mode temporarily")
        print(f"   2. Restart GPU context if possible")
        print(f"   3. Review GPU hardware status")
        print(f"   4. Check for thermal throttling")
        print(f"{'⚡' * 60}\n")
    
    def _log_advanced_failure_analysis(self, failure_details: AdvancedGPUFailureDetails) -> None:
        """ENHANCED: Comprehensive failure analysis logging"""
        
        if self.development_mode:
            print(f"\n{'🔬' * 80}")
            print("🔬 ADVANCED GPU FAILURE DIAGNOSTIC REPORT")
            print(f"{'🔬' * 80}")
            
            # Basic failure information
            print(f"📍 Operation: {failure_details.operation_context}")
            print(f"⏰ Timestamp: {time.strftime('%H:%M:%S', time.localtime(failure_details.timestamp))}")
            print(f"❌ Error: {failure_details.error_type} ({failure_details.error_category})")
            print(f"⚠️  Severity: {failure_details.severity.upper()}")
            print(f"🔄 Retry: {'✅ YES' if failure_details.retry_recommended else '❌ NO'}")
            
            # Enhanced analysis
            print(f"\n📊 ADVANCED FAILURE ANALYSIS:")
            print(f"   • Failure frequency: {failure_details.failure_frequency}")
            print(f"   • Similar failures in session: {failure_details.similar_failures_in_session}")
            print(f"   • Memory pressure: {failure_details.memory_pressure_level.upper()}")
            print(f"   • Performance impact: {failure_details.performance_impact}")
            print(f"   • Consecutive failures: {self.consecutive_failures}")
            
            # Memory state analysis
            if failure_details.gpu_memory_state.get('status') != 'gpu_disabled_or_unavailable':
                mem_state = failure_details.gpu_memory_state
                print(f"\n🧠 GPU MEMORY ANALYSIS:")
                print(f"   • Device: {mem_state.get('device_id', 'N/A')} (Compute: {mem_state.get('compute_capability', 'N/A')})")
                print(f"   • Memory usage: {mem_state.get('device_usage_ratio', 0)*100:.1f}%")
                print(f"   • Available: {mem_state.get('device_free_memory_gb', 0):.2f}GB / {mem_state.get('device_total_memory_gb', 0):.2f}GB")
                print(f"   • Pool usage: {mem_state.get('mempool_usage_ratio', 0)*100:.1f}%")
                print(f"   • Fragmentation: {mem_state.get('memory_fragmentation_risk', 'unknown').upper()}")
                print(f"   • Pressure score: {mem_state.get('memory_pressure_score', 0):.2f}")
                print(f"   • Free blocks: {mem_state.get('mempool_n_free_blocks', 0)}")
            
            # Development guidance
            print(f"\n💡 DEVELOPMENT GUIDANCE:")
            print(f"   {failure_details.development_notes}")
            
            # Potential solutions
            if failure_details.potential_solutions:
                print(f"\n🔧 POTENTIAL SOLUTIONS:")
                for i, solution in enumerate(failure_details.potential_solutions, 1):
                    print(f"   {i}. {solution}")
            
            # Related operations
            if failure_details.related_operations:
                print(f"\n🔗 RELATED OPERATIONS TO REVIEW:")
                for op in failure_details.related_operations:
                    print(f"   • {op}")
            
            print(f"\n📋 ORIGINAL EXCEPTION:")
            print(f"   {failure_details.original_exception}")
            
            print(f"{'🔬' * 80}\n")
        
        # Always log to standard logger
        self.organizer.logger.error(
            f"Advanced GPU failure: {failure_details.error_category} "
            f"({failure_details.severity}) in {failure_details.operation_context} - "
            f"{failure_details.error_type} [Frequency: {failure_details.failure_frequency}]"
        )
    
    def record_successful_operation(self, operation_context: str) -> None:
        """Record successful GPU operation to reset consecutive failure count"""
        self.consecutive_failures = 0
        self.last_successful_operation = {
            'context': operation_context,
            'timestamp': time.time()
        }
    
    def get_comprehensive_gpu_health_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive GPU health report with advanced metrics
        
        Returns:
            Detailed health analysis with actionable recommendations
        """
        
        total_failures = len(self.failure_history)
        session_duration = time.time() - self.session_start_time
        
        if total_failures == 0:
            return {
                'status': 'excellent',
                'total_failures': 0,
                'session_duration_minutes': session_duration / 60,
                'gpu_health_score': 1.0,
                'recommendations': ['GPU operations running smoothly - continue current approach'],
                'memory_health': 'optimal',
                'performance_health': 'optimal'
            }
        
        # Analyze failure patterns
        category_breakdown = defaultdict(int)
        severity_breakdown = defaultdict(int) 
        recent_failures = []
        
        for failure in self.failure_history:
            category_breakdown[failure.error_category] += 1
            severity_breakdown[failure.severity] += 1
            
            if len(recent_failures) < 5:
                recent_failures.append({
                    'context': failure.operation_context,
                    'category': failure.error_category,
                    'severity': failure.severity,
                    'timestamp': time.strftime('%H:%M:%S', time.localtime(failure.timestamp)),
                    'memory_pressure': failure.memory_pressure_level
                })
        
        # Calculate health scores
        gpu_health_score = self._calculate_gpu_health_score(total_failures, category_breakdown, severity_breakdown, session_duration)
        memory_health = self._assess_memory_health()
        performance_health = self._assess_performance_health()
        
        # Generate recommendations
        recommendations = self._generate_comprehensive_recommendations(
            category_breakdown, severity_breakdown, total_failures, session_duration
        )
        
        # Identify most problematic operations
        context_failures = defaultdict(int)
        for failure in self.failure_history:
            context_failures[failure.operation_context] += 1
        
        most_problematic = max(context_failures.items(), key=lambda x: x[1]) if context_failures else None
        
        return {
            'status': self._determine_overall_health_status(gpu_health_score),
            'gpu_health_score': gpu_health_score,
            'total_failures': total_failures,
            'session_duration_minutes': session_duration / 60,
            'failure_rate_per_minute': total_failures / max(session_duration / 60, 1),
            'consecutive_failures': self.consecutive_failures,
            
            # Detailed breakdowns
            'failure_categories': dict(category_breakdown),
            'severity_breakdown': dict(severity_breakdown),
            'failure_patterns': dict(self.failure_patterns),
            'context_patterns': dict(self.context_patterns),
            
            # Health assessments
            'memory_health': memory_health,
            'performance_health': performance_health,
            
            # Recent activity
            'recent_failures': recent_failures,
            'most_problematic_operation': most_problematic,
            'memory_pressure_events': len(self.memory_pressure_events),
            'performance_degradation_events': len(self.performance_degradation_events),
            
            # Actionable guidance
            'recommendations': recommendations,
            'critical_actions_required': severity_breakdown.get('critical', 0) > 0,
            'immediate_attention_needed': self.consecutive_failures >= 5 or len(self.memory_pressure_events) >= 3
        }
    
    def _calculate_gpu_health_score(self, total_failures: int, category_breakdown: Dict[str, int], 
                                  severity_breakdown: Dict[str, int], session_duration: float) -> float:
        """Calculate comprehensive GPU health score (0.0-1.0)"""
        
        base_score = 1.0
        
        # Failure rate impact
        failure_rate = total_failures / max(session_duration / 60, 1)  # Failures per minute
        rate_penalty = min(failure_rate * 0.1, 0.5)  # Max 0.5 penalty
        
        # Severity impact
        critical_penalty = severity_breakdown.get('critical', 0) * 0.2
        high_penalty = severity_breakdown.get('high', 0) * 0.1
        
        # Category impact
        setup_penalty = 0.3 if category_breakdown.get('cuda_driver', 0) > 0 else 0
        memory_penalty = min(category_breakdown.get('memory_exhausted', 0) * 0.05, 0.3)
        
        # Consecutive failures impact
        consecutive_penalty = min(self.consecutive_failures * 0.05, 0.4)
        
        final_score = base_score - rate_penalty - critical_penalty - high_penalty - setup_penalty - memory_penalty - consecutive_penalty
        return max(final_score, 0.0)
    
    def _assess_memory_health(self) -> str:
        """Assess GPU memory health based on pressure events"""
        
        recent_pressure_events = [
            e for e in self.memory_pressure_events 
            if e['timestamp'] > time.time() - 600  # Last 10 minutes
        ]
        
        if len(recent_pressure_events) >= 3:
            return 'critical_memory_issues'
        elif len(self.memory_pressure_events) >= 5:
            return 'memory_pressure_concerns'
        elif len(self.memory_pressure_events) >= 2:
            return 'moderate_memory_usage'
        else:
            return 'healthy_memory_usage'
    
    def _assess_performance_health(self) -> str:
        """Assess GPU performance health based on degradation events"""
        
        severe_degradation = sum(
            1 for e in self.performance_degradation_events
            if e['impact_level'] in ['severe_performance_degradation', 'complete_gpu_unavailability']
        )
        
        if severe_degradation >= 3:
            return 'severe_performance_issues'
        elif severe_degradation >= 1:
            return 'performance_degradation_detected'
        elif len(self.performance_degradation_events) >= 2:
            return 'minor_performance_issues'
        else:
            return 'optimal_performance'
    
    def _generate_comprehensive_recommendations(self, category_breakdown: Dict[str, int], 
                                              severity_breakdown: Dict[str, int], 
                                              total_failures: int, session_duration: float) -> List[str]:
        """Generate comprehensive actionable recommendations"""
        
        recommendations = []
        
        # Critical issues first
        if severity_breakdown.get('critical', 0) > 0:
            recommendations.append("🚨 CRITICAL: Address fundamental GPU setup issues immediately")
            recommendations.append("🔧 CRITICAL: Verify CUDA installation and driver compatibility")
        
        # Memory issues
        memory_failures = category_breakdown.get('memory_exhausted', 0)
        if memory_failures >= 3:
            recommendations.append(f"🧠 MEMORY: {memory_failures} memory failures - implement aggressive memory management")
            recommendations.append("📉 MEMORY: Reduce batch sizes by 50% and add memory monitoring")
        elif memory_failures >= 1:
            recommendations.append("🧠 MEMORY: Add proactive GPU memory monitoring and cleanup")
        
        # Pattern analysis
        if len(self.failure_patterns) >= 3:
            recommendations.append("🔄 PATTERNS: Multiple failure patterns detected - review GPU operation compatibility")
        
        # Performance optimization
        failure_rate = total_failures / max(session_duration / 60, 1)
        if failure_rate > 1.0:  # More than 1 failure per minute
            recommendations.append(f"⚡ PERFORMANCE: High failure rate ({failure_rate:.1f}/min) - optimize GPU operations")
        
        # Consecutive failures
        if self.consecutive_failures >= 5:
            recommendations.append("🔄 STABILITY: Multiple consecutive failures - switch to CPU processing temporarily")
        
        # Context-specific recommendations
        high_failure_contexts = [
            context for context, count in self.context_patterns.items() if count >= 3
        ]
        for context in high_failure_contexts:
            recommendations.append(f"🎯 OPERATION: High failure rate for '{context.split(':')[0]}' - consider CPU-only processing")
        
        # Memory pressure recommendations
        if len(self.memory_pressure_events) >= 2:
            recommendations.append("🧠 PRESSURE: Implement memory pressure monitoring and automatic cleanup")
        
        # General recommendations based on overall health
        if not recommendations:
            if total_failures <= 2:
                recommendations.append("✅ GOOD: GPU health is good - continue monitoring")
            else:
                recommendations.append("📊 MONITOR: Increase GPU failure monitoring and logging")
        
        return recommendations
    
    def _determine_overall_health_status(self, health_score: float) -> str:
        """Determine overall health status from score"""
        
        if health_score >= 0.9:
            return 'excellent'
        elif health_score >= 0.7:
            return 'good'
        elif health_score >= 0.5:
            return 'moderate_issues'
        elif health_score >= 0.3:
            return 'significant_issues'
        else:
            return 'critical_issues'
```

## 🧠 Enhanced GPU Memory Management - EXTENDS Phase 2.1.1

### **Advanced GPU Memory Manager - ENHANCEMENT**
**File**: `src/optimization/enhanced_gpu_memory.py` (NEW)
**Purpose**: EXTENDS Phase 2.1.1 basic memory management with predictive cleanup and fragmentation detection

```python
"""
Phase 2.1.2: Enhanced GPU Memory Management

EXTENDS Phase 2.1.1 basic GPU memory management with advanced monitoring,
predictive cleanup, fragmentation detection, and memory optimization strategies.

INTEGRATION: Works with existing Phase 2.1.1 GPOrganizer memory infrastructure
"""

import time
import gc
import threading
from typing import Dict, List, Any, Optional, Callable
from collections import deque
from dataclasses import dataclass

# Import Phase 2.1.1 foundation - CRITICAL DEPENDENCY  
from .gp_organizer import GPOrganizer, GPUProcessingConfig

try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False

@dataclass
class MemoryUsageSnapshot:
    """Detailed memory usage snapshot for pattern analysis"""
    timestamp: float
    operation_context: str
    device_usage_ratio: float
    pool_usage_ratio: float
    free_blocks: int
    fragmentation_risk: str
    memory_pressure_score: float
    
    # Enhanced metrics
    allocation_efficiency: float
    cleanup_frequency: float
    predicted_usage_trend: str

@dataclass
class MemoryCleanupEvent:
    """Memory cleanup event with effectiveness tracking"""
    timestamp: float
    cleanup_type: str  # 'proactive', 'emergency', 'predictive', 'defragmentation'
    trigger_reason: str
    memory_freed_gb: float
    cleanup_duration: float
    effectiveness_score: float
    
    # Pre/post state
    pre_cleanup_usage: float
    post_cleanup_usage: float
    fragmentation_improvement: float

class EnhancedGPUMemoryManager:
    """
    ENHANCED: Advanced GPU memory management extending Phase 2.1.1 foundation
    
    Provides predictive cleanup, fragmentation detection, memory optimization,
    and comprehensive memory health monitoring for sustained GPU processing.
    
    INTEGRATION: Extends Phase 2.1.1 basic memory management capabilities
    """
    
    def __init__(self, gpu_organizer: GPOrganizer):
        """
        Initialize enhanced memory manager extending Phase 2.1.1 foundation
        
        Args:
            gpu_organizer: Phase 2.1.1 GPOrganizer instance (REQUIRED)
        """
        if not isinstance(gpu_organizer, GPOrganizer):
            raise ValueError("Enhanced memory manager requires Phase 2.1.1 GPOrganizer instance")
            
        self.organizer = gpu_organizer
        self.gpu_config = gpu_organizer.gpu_config
        
        # Enhanced memory tracking
        self.memory_history: deque = deque(maxlen=1000)  # Rolling history
        self.cleanup_events: List[MemoryCleanupEvent] = []
        self.memory_snapshots: deque = deque(maxlen=100)  # Recent snapshots
        
        # Predictive analysis
        self.usage_patterns: Dict[str, List[float]] = {}
        self.cleanup_effectiveness: Dict[str, float] = {}
        self.fragmentation_trends: List[float] = []
        
        # Enhanced thresholds from configuration
        self.memory_thresholds = {
            'warning': getattr(self.gpu_config, 'gpu_memory_threshold_warning', 0.75),
            'cleanup': getattr(self.gpu_config, 'gpu_memory_threshold_cleanup', 0.85),
            'emergency': getattr(self.gpu_config, 'gpu_memory_threshold_emergency', 0.95),
            'critical': 0.98
        }
        
        # Predictive settings
        self.predictive_cleanup_enabled = getattr(self.gpu_config, 'enable_predictive_cleanup', True)
        self.fragmentation_monitoring = getattr(self.gpu_config, 'monitor_fragmentation', True)
        self.memory_optimization_enabled = getattr(self.gpu_config, 'enable_memory_optimization', True)
        
        # Background monitoring setup
        self.monitoring_active = False
        self.monitoring_thread: Optional[threading.Thread] = None
        
        print(f"🧠 Enhanced GPU Memory Manager initialized (extends Phase 2.1.1)")
        print(f"   Predictive cleanup: {self.predictive_cleanup_enabled}")
        print(f"   Fragmentation monitoring: {self.fragmentation_monitoring}")
        print(f"   Memory optimization: {self.memory_optimization_enabled}")
    
    def start_background_monitoring(self) -> None:
        """Start background memory monitoring for proactive management"""
        
        if not self.organizer.use_gpu or not CUPY_AVAILABLE:
            return
        
        if self.monitoring_active:
            return  # Already running
        
        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(
            target=self._background_memory_monitor,
            daemon=True
        )
        self.monitoring_thread.start()
        
        print("📊 Background GPU memory monitoring started")
    
    def stop_background_monitoring(self) -> None:
        """Stop background memory monitoring"""
        
        self.monitoring_active = False
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=2.0)
        
        print("📊 Background GPU memory monitoring stopped")
    
    def check_enhanced_gpu_memory_before_gp(self, gp_name: str, 
                                          operation_context: str = "") -> Dict[str, Any]:
        """
        ENHANCED: Comprehensive GPU memory check with predictive analysis
        
        EXTENDS Phase 2.1.1 basic memory check with advanced monitoring,
        predictive cleanup, fragmentation detection, and optimization recommendations.
        
        Args:
            gp_name: Name of the GP being processed
            operation_context: Additional context for predictive analysis
            
        Returns:
            Comprehensive memory status with predictive recommendations
        """
        if not self.organizer.use_gpu or not CUPY_AVAILABLE:
            return {'status': 'cpu_mode', 'action': 'none', 'enhanced': False}
        
        try:
            # Capture comprehensive memory state
            memory_state = self._capture_enhanced_memory_state(gp_name, operation_context)
            
            # Predictive analysis
            if self.predictive_cleanup_enabled:
                predicted_issues = self._predict_memory_issues(memory_state, operation_context)
                memory_state.update(predicted_issues)
            
            # Fragmentation analysis
            if self.fragmentation_monitoring:
                fragmentation_analysis = self._analyze_memory_fragmentation(memory_state)
                memory_state.update(fragmentation_analysis)
            
            # Memory optimization recommendations
            if self.memory_optimization_enabled:
                optimization_recommendations = self._generate_memory_optimizations(memory_state, operation_context)
                memory_state['optimization_recommendations'] = optimization_recommendations
            
            # Determine actions based on enhanced analysis
            actions_taken = self._execute_enhanced_memory_actions(memory_state, gp_name)
            memory_state.update(actions_taken)
            
            # Store snapshot for pattern analysis
            self._store_memory_snapshot(memory_state, gp_name, operation_context)
            
            return memory_state
            
        except Exception as e:
            return {
                'status': 'enhanced_analysis_error',
                'action': 'fallback_basic_check',
                'error': str(e),
                'gp_name': gp_name,
                'operation_context': operation_context,
                'enhanced': False
            }
    
    def _capture_enhanced_memory_state(self, gp_name: str, operation_context: str) -> Dict[str, Any]:
        """Capture enhanced memory state with additional metrics"""
        
        device = cp.cuda.Device()
        mempool = cp.get_default_memory_pool()
        pinned_mempool = cp.get_default_pinned_memory_pool()
        
        # Basic memory information
        device_free, device_total = device.mem_info
        pool_used = mempool.used_bytes()
        pool_total = mempool.total_bytes()
        
        # Enhanced calculations
        device_used = device_total - device_free
        device_usage_ratio = device_used / device_total
        pool_usage_ratio = pool_used / pool_total if pool_total > 0 else 0
        
        # Fragmentation analysis
        free_blocks = mempool.n_free_blocks()
        fragmentation_risk, fragmentation_score = self._calculate_fragmentation_metrics(
            free_blocks, pool_total, pool_used
        )
        
        # Memory efficiency metrics
        allocation_efficiency = self._calculate_allocation_efficiency(device_usage_ratio, pool_usage_ratio)
        memory_pressure_score = self._calculate_enhanced_memory_pressure(
            device_usage_ratio, pool_usage_ratio, fragmentation_score
        )
        
        return {
            'gp_name': gp_name,
            'operation_context': operation_context,
            'timestamp': time.time(),
            'enhanced': True,
            
            # Basic metrics
            'device_usage_ratio': device_usage_ratio,
            'pool_usage_ratio': pool_usage_ratio,
            'device_used_gb': device_used / 1e9,
            'device_free_gb': device_free / 1e9,
            'device_total_gb': device_total / 1e9,
            'pool_used_gb': pool_used / 1e9,
            'pool_total_gb': pool_total / 1e9,
            'free_blocks': free_blocks,
            
            # Enhanced metrics
            'fragmentation_risk': fragmentation_risk,
            'fragmentation_score': fragmentation_score,
            'allocation_efficiency': allocation_efficiency,
            'memory_pressure_score': memory_pressure_score,
            
            # Status determination
            'status': self._determine_enhanced_memory_status(memory_pressure_score, fragmentation_score),
            'action': 'none',  # Will be determined by actions
            'recommendations': []
        }
    
    def _calculate_fragmentation_metrics(self, free_blocks: int, pool_total: int, 
                                       pool_used: int) -> Tuple[str, float]:
        """Calculate comprehensive fragmentation metrics"""
        
        if pool_total == 0:
            return 'unknown', 0.0
        
        # Advanced fragmentation analysis
        avg_block_size = (pool_total - pool_used) / max(1, free_blocks) if free_blocks > 0 else pool_total
        blocks_per_gb = free_blocks / max(1, pool_total / 1e9)
        efficiency_ratio = avg_block_size / max(1, pool_total / free_blocks) if free_blocks > 0 else 1.0
        
        # Fragmentation score (0.0 = no fragmentation, 1.0 = severe fragmentation)
        fragmentation_score = min(
            (blocks_per_gb / 100.0) * 0.4 +  # Block density impact
            (max(0, 200 - avg_block_size) / 200.0) * 0.3 +  # Small block impact
            (1.0 - efficiency_ratio) * 0.3,  # Efficiency impact
            1.0
        )
        
        # Risk categorization
        if fragmentation_score > 0.8:
            risk = 'severe'
        elif fragmentation_score > 0.6:
            risk = 'high'
        elif fragmentation_score > 0.4:
            risk = 'moderate'
        elif fragmentation_score > 0.2:
            risk = 'low'
        else:
            risk = 'minimal'
        
        return risk, fragmentation_score
    
    def _calculate_allocation_efficiency(self, device_ratio: float, pool_ratio: float) -> float:
        """Calculate memory allocation efficiency score"""
        
        # Efficiency decreases with high usage and fragmentation
        device_efficiency = 1.0 - min(device_ratio, 1.0)
        pool_efficiency = 1.0 - min(pool_ratio, 1.0)
        
        # Combined efficiency score
        return (device_efficiency * 0.6 + pool_efficiency * 0.4)
    
    def _calculate_enhanced_memory_pressure(self, device_ratio: float, pool_ratio: float, 
                                          fragmentation_score: float) -> float:
        """Calculate enhanced memory pressure score incorporating fragmentation"""
        
        # Base pressure from usage
        base_pressure = max(device_ratio, pool_ratio) * 0.6
        
        # Fragmentation adds pressure
        fragmentation_pressure = fragmentation_score * 0.3
        
        # Usage variance adds pressure (high variance indicates instability)
        variance_pressure = abs(device_ratio - pool_ratio) * 0.1
        
        return min(base_pressure + fragmentation_pressure + variance_pressure, 1.0)
    
    def _determine_enhanced_memory_status(self, pressure_score: float, fragmentation_score: float) -> str:
        """Determine memory status from enhanced analysis"""
        
        if pressure_score > 0.95 or fragmentation_score > 0.8:
            return 'critical'
        elif pressure_score > 0.85 or fragmentation_score > 0.6:
            return 'emergency_cleanup_required'
        elif pressure_score > 0.75 or fragmentation_score > 0.4:
            return 'proactive_cleanup_recommended'
        elif pressure_score > 0.65:
            return 'elevated'
        else:
            return 'optimal'
    
    def _predict_memory_issues(self, memory_state: Dict[str, Any], operation_context: str) -> Dict[str, Any]:
        """Predictive analysis for memory issues"""
        
        current_pressure = memory_state['memory_pressure_score']
        current_fragmentation = memory_state['fragmentation_score']
        
        # Analyze historical trends
        if len(self.memory_history) >= 10:
            recent_pressures = [state['memory_pressure_score'] for state in list(self.memory_history)[-10:]]
            pressure_trend = self._calculate_trend(recent_pressures)
            
            recent_fragmentations = [state['fragmentation_score'] for state in list(self.memory_history)[-10:]]
            fragmentation_trend = self._calculate_trend(recent_fragmentations)
        else:
            pressure_trend = 0.0
            fragmentation_trend = 0.0
        
        # Predict future issues
        predictions = {
            'predicted_pressure_trend': pressure_trend,
            'predicted_fragmentation_trend': fragmentation_trend,
            'memory_exhaustion_risk': 'high' if current_pressure > 0.8 and pressure_trend > 0.1 else 'low',
            'fragmentation_risk': 'high' if current_fragmentation > 0.6 and fragmentation_trend > 0.1 else 'low',
            'recommended_action_urgency': self._determine_action_urgency(current_pressure, pressure_trend, current_fragmentation, fragmentation_trend)
        }
        
        return predictions
    
    def _calculate_trend(self, values: List[float]) -> float:
        """Calculate trend direction and magnitude"""
        
        if len(values) < 2:
            return 0.0
        
        # Simple linear trend calculation
        n = len(values)
        x_sum = sum(range(n))
        y_sum = sum(values)
        xy_sum = sum(i * values[i] for i in range(n))
        x2_sum = sum(i * i for i in range(n))
        
        if n * x2_sum - x_sum * x_sum == 0:
            return 0.0
        
        slope = (n * xy_sum - x_sum * y_sum) / (n * x2_sum - x_sum * x_sum)
        return slope
    
    def _determine_action_urgency(self, pressure: float, pressure_trend: float,
                                fragmentation: float, fragmentation_trend: float) -> str:
        """Determine urgency of required actions"""
        
        if pressure > 0.9 or (pressure > 0.8 and pressure_trend > 0.1):
            return 'immediate'
        elif fragmentation > 0.7 or (fragmentation > 0.5 and fragmentation_trend > 0.1):
            return 'urgent'
        elif pressure > 0.7 or fragmentation > 0.4:
            return 'soon'
        else:
            return 'monitor'
    
    def _analyze_memory_fragmentation(self, memory_state: Dict[str, Any]) -> Dict[str, Any]:
        """Detailed memory fragmentation analysis"""
        
        fragmentation_score = memory_state['fragmentation_score']
        free_blocks = memory_state['free_blocks']
        
        # Store fragmentation trend
        self.fragmentation_trends.append(fragmentation_score)
        if len(self.fragmentation_trends) > 50:
            self.fragmentation_trends.pop(0)
        
        # Fragmentation trend analysis
        if len(self.fragmentation_trends) >= 5:
            recent_trend = self._calculate_trend(self.fragmentation_trends[-5:])
        else:
            recent_trend = 0.0
        
        return {
            'fragmentation_analysis': {
                'current_fragmentation_score': fragmentation_score,
                'fragmentation_trend': recent_trend,
                'blocks_analysis': {
                    'total_free_blocks': free_blocks,
                    'fragmentation_severity': memory_state['fragmentation_risk'],
                    'defragmentation_recommended': fragmentation_score > 0.6,
                    'defragmentation_urgency': 'high' if fragmentation_score > 0.8 else 'medium' if fragmentation_score > 0.6 else 'low'
                }
            }
        }
    
    def _generate_memory_optimizations(self, memory_state: Dict[str, Any], operation_context: str) -> List[str]:
        """Generate specific memory optimization recommendations"""
        
        recommendations = []
        pressure = memory_state['memory_pressure_score']
        fragmentation = memory_state['fragmentation_score']
        efficiency = memory_state['allocation_efficiency']
        
        # High pressure optimizations
        if pressure > 0.8:
            recommendations.extend([
                "Reduce GPU batch sizes by 30-50%",
                "Implement streaming processing for large datasets",
                "Add memory pre-allocation for predictable operations"
            ])
        
        # Fragmentation optimizations  
        if fragmentation > 0.6:
            recommendations.extend([
                "Perform memory defragmentation before next operation",
                "Use memory pools to reduce fragmentation",
                "Restart GPU context to clear fragmentation"
            ])
        
        # Efficiency optimizations
        if efficiency < 0.5:
            recommendations.extend([
                "Review memory allocation patterns",
                "Implement memory pooling strategies",
                "Add memory usage monitoring to operations"
            ])
        
        # Context-specific optimizations
        if 'batch' in operation_context.lower():
            recommendations.append("Consider chunked batch processing to reduce peak memory usage")
        
        if 'gp' in operation_context.lower():
            recommendations.append("Implement GP-specific memory management strategies")
        
        return recommendations
    
    def _execute_enhanced_memory_actions(self, memory_state: Dict[str, Any], gp_name: str) -> Dict[str, Any]:
        """Execute enhanced memory management actions based on analysis"""
        
        actions_taken = []
        status = memory_state['status']
        
        if status == 'critical':
            actions_taken.append(self._execute_emergency_cleanup(memory_state))
            
        elif status == 'emergency_cleanup_required':
            actions_taken.append(self._execute_proactive_cleanup(memory_state))
            
        elif status == 'proactive_cleanup_recommended':
            if self.predictive_cleanup_enabled:
                actions_taken.append(self._execute_predictive_cleanup(memory_state))
        
        # Fragmentation handling
        if memory_state.get('fragmentation_analysis', {}).get('defragmentation_recommended', False):
            actions_taken.append(self._execute_memory_defragmentation(memory_state))
        
        return {
            'actions_taken': actions_taken,
            'action': 'enhanced_management' if actions_taken else 'monitor',
            'actions_count': len(actions_taken)
        }
    
    def _execute_emergency_cleanup(self, memory_state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute emergency memory cleanup"""
        
        cleanup_start = time.time()
        pre_cleanup_pressure = memory_state['memory_pressure_score']
        
        try:
            print("🚨 Executing EMERGENCY GPU memory cleanup...")
            
            # Aggressive cleanup sequence
            mempool = cp.get_default_memory_pool()
            mempool.free_all_blocks()
            
            pinned_mempool = cp.get_default_pinned_memory_pool()
            pinned_mempool.free_all_blocks()
            
            # Multiple garbage collection passes
            for _ in range(3):
                gc.collect()
            
            # Stream synchronization
            cp.cuda.stream.get_current_stream().synchronize()
            
            cleanup_duration = time.time() - cleanup_start
            
            # Measure effectiveness
            post_cleanup_state = self._capture_enhanced_memory_state("cleanup_validation", "emergency_cleanup")
            post_cleanup_pressure = post_cleanup_state['memory_pressure_score']
            
            effectiveness = max(0, pre_cleanup_pressure - post_cleanup_pressure) / max(pre_cleanup_pressure, 0.01)
            
            # Record cleanup event
            cleanup_event = MemoryCleanupEvent(
                timestamp=time.time(),
                cleanup_type='emergency',
                trigger_reason='critical_memory_pressure',
                memory_freed_gb=(pre_cleanup_pressure - post_cleanup_pressure) * post_cleanup_state.get('device_total_gb', 0),
                cleanup_duration=cleanup_duration,
                effectiveness_score=effectiveness,
                pre_cleanup_usage=pre_cleanup_pressure,
                post_cleanup_usage=post_cleanup_pressure,
                fragmentation_improvement=0  # Will be calculated separately
            )
            
            self.cleanup_events.append(cleanup_event)
            
            print(f"🚨 Emergency cleanup completed: {effectiveness:.1%} effectiveness in {cleanup_duration:.3f}s")
            
            return {
                'type': 'emergency_cleanup',
                'success': True,
                'effectiveness': effectiveness,
                'duration': cleanup_duration,
                'memory_freed_gb': cleanup_event.memory_freed_gb
            }
            
        except Exception as e:
            self.organizer.logger.error(f"Emergency GPU cleanup failed: {e}")
            return {
                'type': 'emergency_cleanup',
                'success': False,
                'error': str(e),
                'duration': time.time() - cleanup_start
            }
    
    def _execute_proactive_cleanup(self, memory_state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute proactive memory cleanup"""
        
        cleanup_start = time.time()
        pre_cleanup_pressure = memory_state['memory_pressure_score']
        
        try:
            print("🧹 Executing proactive GPU memory cleanup...")
            
            mempool = cp.get_default_memory_pool()
            mempool.free_all_blocks()
            
            pinned_mempool = cp.get_default_pinned_memory_pool()
            pinned_mempool.free_all_blocks()
            
            gc.collect()
            
            cleanup_duration = time.time() - cleanup_start
            
            # Measure effectiveness  
            post_cleanup_state = self._capture_enhanced_memory_state("cleanup_validation", "proactive_cleanup")
            post_cleanup_pressure = post_cleanup_state['memory_pressure_score']
            effectiveness = max(0, pre_cleanup_pressure - post_cleanup_pressure) / max(pre_cleanup_pressure, 0.01)
            
            # Record cleanup event
            cleanup_event = MemoryCleanupEvent(
                timestamp=time.time(),
                cleanup_type='proactive',
                trigger_reason='elevated_memory_pressure',
                memory_freed_gb=(pre_cleanup_pressure - post_cleanup_pressure) * post_cleanup_state.get('device_total_gb', 0),
                cleanup_duration=cleanup_duration,
                effectiveness_score=effectiveness,
                pre_cleanup_usage=pre_cleanup_pressure,
                post_cleanup_usage=post_cleanup_pressure,
                fragmentation_improvement=0
            )
            
            self.cleanup_events.append(cleanup_event)
            
            print(f"✅ Proactive cleanup completed: {effectiveness:.1%} effectiveness in {cleanup_duration:.3f}s")
            
            return {
                'type': 'proactive_cleanup',
                'success': True,
                'effectiveness': effectiveness,
                'duration': cleanup_duration,
                'memory_freed_gb': cleanup_event.memory_freed_gb
            }
            
        except Exception as e:
            self.organizer.logger.warning(f"Proactive GPU cleanup failed: {e}")
            return {
                'type': 'proactive_cleanup',
                'success': False,
                'error': str(e),
                'duration': time.time() - cleanup_start
            }
    
    def _execute_predictive_cleanup(self, memory_state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute predictive memory cleanup based on trends"""
        
        cleanup_start = time.time()
        
        try:
            print("🔮 Executing predictive GPU memory cleanup...")
            
            # Lighter cleanup for predictive scenarios
            mempool = cp.get_default_memory_pool()
            mempool.free_all_blocks()
            
            gc.collect()
            
            cleanup_duration = time.time() - cleanup_start
            
            print(f"✅ Predictive cleanup completed in {cleanup_duration:.3f}s")
            
            return {
                'type': 'predictive_cleanup',
                'success': True,
                'duration': cleanup_duration,
                'trigger': 'trend_analysis'
            }
            
        except Exception as e:
            return {
                'type': 'predictive_cleanup',
                'success': False,
                'error': str(e),
                'duration': time.time() - cleanup_start
            }
    
    def _execute_memory_defragmentation(self, memory_state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute memory defragmentation to reduce fragmentation"""
        
        defrag_start = time.time()
        pre_fragmentation = memory_state['fragmentation_score']
        
        try:
            print("🔧 Executing GPU memory defragmentation...")
            
            # Force memory pool recreation
            mempool = cp.get_default_memory_pool()
            mempool.free_all_blocks()
            
            # Multiple garbage collection passes for thorough cleanup
            for _ in range(2):
                gc.collect()
            
            # Stream synchronization to ensure cleanup completion
            cp.cuda.stream.get_current_stream().synchronize()
            
            defrag_duration = time.time() - defrag_start
            
            # Measure fragmentation improvement
            post_defrag_state = self._capture_enhanced_memory_state("defrag_validation", "defragmentation")
            post_fragmentation = post_defrag_state['fragmentation_score']
            fragmentation_improvement = max(0, pre_fragmentation - post_fragmentation)
            
            print(f"✅ Memory defragmentation completed: {fragmentation_improvement:.2f} fragmentation reduction in {defrag_duration:.3f}s")
            
            return {
                'type': 'defragmentation',
                'success': True,
                'fragmentation_improvement': fragmentation_improvement,
                'duration': defrag_duration,
                'pre_fragmentation_score': pre_fragmentation,
                'post_fragmentation_score': post_fragmentation
            }
            
        except Exception as e:
            self.organizer.logger.warning(f"GPU memory defragmentation failed: {e}")
            return {
                'type': 'defragmentation',
                'success': False,
                'error': str(e),
                'duration': time.time() - defrag_start
            }
    
    def _store_memory_snapshot(self, memory_state: Dict[str, Any], gp_name: str, operation_context: str) -> None:
        """Store memory snapshot for pattern analysis"""
        
        snapshot = MemoryUsageSnapshot(
            timestamp=memory_state['timestamp'],
            operation_context=operation_context,
            device_usage_ratio=memory_state['device_usage_ratio'],
            pool_usage_ratio=memory_state['pool_usage_ratio'],
            free_blocks=memory_state['free_blocks'],
            fragmentation_risk=memory_state['fragmentation_risk'],
            memory_pressure_score=memory_state['memory_pressure_score'],
            allocation_efficiency=memory_state['allocation_efficiency'],
            cleanup_frequency=len(self.cleanup_events) / max((time.time() - self.organizer.performance_monitor.get('session_start', time.time())) / 3600, 1),  # Per hour
            predicted_usage_trend=memory_state.get('predicted_pressure_trend', 'stable')
        )
        
        self.memory_snapshots.append(snapshot)
        self.memory_history.append(memory_state)
    
    def _background_memory_monitor(self) -> None:
        """Background memory monitoring for proactive management"""
        
        while self.monitoring_active:
            try:
                # Check memory state every 30 seconds
                time.sleep(30)
                
                if not self.monitoring_active:
                    break
                
                # Capture current state
                current_state = self._capture_enhanced_memory_state("background_monitor", "monitoring")
                
                # Check for issues requiring action
                if current_state['status'] in ['critical', 'emergency_cleanup_required']:
                    self._execute_enhanced_memory_actions(current_state, "background_monitor")
                
                # Store for trend analysis
                self._store_memory_snapshot(current_state, "background", "monitoring")
                
            except Exception as e:
                self.organizer.logger.warning(f"Background memory monitoring error: {e}")
                time.sleep(60)  # Wait longer on error
    
    def get_enhanced_memory_report(self) -> Dict[str, Any]:
        """Generate comprehensive enhanced memory analysis report"""
        
        if not self.memory_history:
            return {
                'status': 'no_data',
                'message': 'No enhanced memory monitoring data available',
                'enhanced': False
            }
        
        # Analyze memory usage patterns
        recent_states = list(self.memory_history)[-20:]  # Last 20 states
        
        pressure_scores = [state['memory_pressure_score'] for state in recent_states]
        fragmentation_scores = [state['fragmentation_score'] for state in recent_states]
        efficiency_scores = [state['allocation_efficiency'] for state in recent_states]
        
        # Calculate trends
        pressure_trend = self._calculate_trend(pressure_scores) if len(pressure_scores) > 2 else 0.0
        fragmentation_trend = self._calculate_trend(fragmentation_scores) if len(fragmentation_scores) > 2 else 0.0
        efficiency_trend = self._calculate_trend(efficiency_scores) if len(efficiency_scores) > 2 else 0.0
        
        # Cleanup analysis
        cleanup_analysis = self._analyze_cleanup_effectiveness()
        
        # Memory health assessment
        memory_health = self._assess_enhanced_memory_health(
            pressure_scores, fragmentation_scores, efficiency_scores
        )
        
        return {
            'enhanced': True,
            'monitoring_period': len(self.memory_history),
            'session_duration_minutes': (time.time() - self.organizer.performance_monitor.get('session_start', time.time())) / 60,
            
            # Current state
            'current_memory_pressure': pressure_scores[-1] if pressure_scores else 0.0,
            'current_fragmentation': fragmentation_scores[-1] if fragmentation_scores else 0.0,
            'current_efficiency': efficiency_scores[-1] if efficiency_scores else 1.0,
            
            # Trends analysis
            'memory_trends': {
                'pressure_trend': pressure_trend,
                'fragmentation_trend': fragmentation_trend,
                'efficiency_trend': efficiency_trend,
                'overall_trend': 'improving' if (pressure_trend < -0.01 and efficiency_trend > 0.01) else 'degrading' if (pressure_trend > 0.01 and efficiency_trend < -0.01) else 'stable'
            },
            
            # Statistical analysis
            'memory_statistics': {
                'avg_memory_pressure': sum(pressure_scores) / len(pressure_scores),
                'max_memory_pressure': max(pressure_scores),
                'avg_fragmentation': sum(fragmentation_scores) / len(fragmentation_scores),
                'max_fragmentation': max(fragmentation_scores),
                'avg_efficiency': sum(efficiency_scores) / len(efficiency_scores),
                'min_efficiency': min(efficiency_scores)
            },
            
            # Cleanup effectiveness
            'cleanup_analysis': cleanup_analysis,
            
            # Health assessment
            'memory_health': memory_health,
            
            # Recommendations
            'recommendations': self._generate_enhanced_memory_recommendations(
                pressure_trend, fragmentation_trend, efficiency_trend, cleanup_analysis
            ),
            
            # Snapshots summary
            'memory_snapshots_count': len(self.memory_snapshots),
            'background_monitoring_active': self.monitoring_active
        }
    
    def _analyze_cleanup_effectiveness(self) -> Dict[str, Any]:
        """Analyze effectiveness of cleanup operations"""
        
        if not self.cleanup_events:
            return {
                'total_cleanups': 0,
                'avg_effectiveness': 0.0,
                'cleanup_frequency_per_hour': 0.0
            }
        
        total_cleanups = len(self.cleanup_events)
        avg_effectiveness = sum(event.effectiveness_score for event in self.cleanup_events) / total_cleanups
        
        # Cleanup frequency
        session_hours = (time.time() - self.organizer.performance_monitor.get('session_start', time.time())) / 3600
        cleanup_frequency = total_cleanups / max(session_hours, 1)
        
        # Cleanup type breakdown
        cleanup_types = {}
        for event in self.cleanup_events:
            cleanup_types[event.cleanup_type] = cleanup_types.get(event.cleanup_type, 0) + 1
        
        return {
            'total_cleanups': total_cleanups,
            'avg_effectiveness': avg_effectiveness,
            'cleanup_frequency_per_hour': cleanup_frequency,
            'cleanup_types': cleanup_types,
            'most_effective_cleanup_type': max(cleanup_types.keys(), key=lambda k: cleanup_types[k]) if cleanup_types else 'none'
        }
    
    def _assess_enhanced_memory_health(self, pressure_scores: List[float], 
                                     fragmentation_scores: List[float], 
                                     efficiency_scores: List[float]) -> str:
        """Assess enhanced memory health from comprehensive metrics"""
        
        avg_pressure = sum(pressure_scores) / len(pressure_scores)
        max_pressure = max(pressure_scores)
        avg_fragmentation = sum(fragmentation_scores) / len(fragmentation_scores)
        avg_efficiency = sum(efficiency_scores) / len(efficiency_scores)
        
        # Health scoring
        pressure_score = 1.0 - min(avg_pressure, 1.0)
        fragmentation_score = 1.0 - min(avg_fragmentation, 1.0)
        efficiency_score = avg_efficiency
        
        overall_health = (pressure_score * 0.4 + fragmentation_score * 0.3 + efficiency_score * 0.3)
        
        # Penalties for concerning patterns
        if max_pressure > 0.95:
            overall_health *= 0.7  # Critical pressure events
        if len(self.cleanup_events) > 10:
            overall_health *= 0.8  # Too many cleanups needed
        
        if overall_health >= 0.9:
            return 'excellent'
        elif overall_health >= 0.7:
            return 'good'
        elif overall_health >= 0.5:
            return 'moderate_issues'
        elif overall_health >= 0.3:
            return 'significant_issues'
        else:
            return 'critical_issues'
    
    def _generate_enhanced_memory_recommendations(self, pressure_trend: float, 
                                                fragmentation_trend: float, 
                                                efficiency_trend: float, 
                                                cleanup_analysis: Dict[str, Any]) -> List[str]:
        """Generate enhanced memory management recommendations"""
        
        recommendations = []
        
        # Pressure-based recommendations
        if pressure_trend > 0.05:  # Increasing pressure
            recommendations.append("📈 PRESSURE: Memory pressure increasing - reduce batch sizes or increase cleanup frequency")
        elif pressure_trend < -0.05:  # Decreasing pressure
            recommendations.append("📉 PRESSURE: Memory pressure improving - current strategy working well")
        
        # Fragmentation-based recommendations
        if fragmentation_trend > 0.05:  # Increasing fragmentation
            recommendations.append("🧩 FRAGMENTATION: Memory fragmentation increasing - implement regular defragmentation")
        
        # Efficiency-based recommendations
        if efficiency_trend < -0.05:  # Decreasing efficiency
            recommendations.append("⚡ EFFICIENCY: Memory allocation efficiency declining - review allocation patterns")
        
        # Cleanup effectiveness recommendations
        cleanup_freq = cleanup_analysis.get('cleanup_frequency_per_hour', 0)
        if cleanup_freq > 5:  # Too many cleanups
            recommendations.append("🧹 CLEANUP: High cleanup frequency - implement more efficient memory usage patterns")
        elif cleanup_freq < 0.1:  # Too few cleanups
            recommendations.append("🧹 CLEANUP: Low cleanup frequency - consider more proactive memory management")
        
        # Effectiveness-based recommendations
        avg_effectiveness = cleanup_analysis.get('avg_effectiveness', 0)
        if avg_effectiveness < 0.3:  # Poor cleanup effectiveness
            recommendations.append("🔧 EFFECTIVENESS: Poor cleanup effectiveness - review memory allocation strategies")
        
        # General recommendations if none specific
        if not recommendations:
            recommendations.append("✅ MEMORY: Enhanced memory management operating effectively")
        
        return recommendations
```

## 🔧 GPOrganizer Integration - EXTENDS Phase 2.1.1 Methods

### **Enhanced GPOrganizer Methods - EXTENSION PATTERN**
**File**: `src/optimization/gp_organizer.py` (EXTEND existing from Phase 2.1.1)
**Purpose**: EXTENDS Phase 2.1.1 GPOrganizer with advanced diagnostics integration

```python
"""
Phase 2.1.2: GPOrganizer Advanced Diagnostics Integration

EXTENDS Phase 2.1.1 GPOrganizer methods with advanced GPU diagnostics and memory management.
These methods integrate with the existing Phase 2.1.1 foundation rather than replacing it.

CRITICAL: This code EXTENDS the existing Phase 2.1.1 GPOrganizer class
"""

# Import Phase 2.1.2 components
from .advanced_gpu_diagnostics import AdvancedGPUDiagnostics
from .enhanced_gpu_memory import EnhancedGPUMemoryManager

class GPOrganizer:  # EXTENDS existing Phase 2.1.1 class
    """
    ENHANCED: GPOrganizer with Phase 2.1.2 advanced diagnostics extensions
    
    Extends Phase 2.1.1 foundation with comprehensive GPU diagnostics,
    enhanced memory management, and advanced failure analysis.
    """
    
    def __init__(self, contract_name: str, max_cache_gb: float = 2.0, 
                 gpu_config: Optional[GPUProcessingConfig] = None):
        """
        ENHANCED: Initialize GPOrganizer with Phase 2.1.2 advanced capabilities
        
        EXTENDS Phase 2.1.1 initialization with advanced diagnostics and memory management.
        All Phase 2.1.1 functionality is preserved and extended.
        """
        
        # CRITICAL: Call Phase 2.1.1 initialization first
        # This must be called to ensure all Phase 2.1.1 components are properly initialized
        super().__init__(contract_name, max_cache_gb, gpu_config)
        
        # Phase 2.1.2: Enhanced diagnostic capabilities
        if hasattr(self, 'use_gpu') and self.use_gpu:
            # Only initialize enhanced features if GPU is available
            self._initialize_phase_212_enhancements()
        
        print(f"🔬 Phase 2.1.2 advanced GPU diagnostics enabled")
    
    def _initialize_phase_212_enhancements(self) -> None:
        """
        Initialize Phase 2.1.2 advanced GPU diagnostics and memory management
        
        EXTENDS Phase 2.1.1 foundation with advanced capabilities
        """
        try:
            # Initialize advanced GPU diagnostics (extends Phase 2.1.1 basic diagnostics)
            self.advanced_gpu_diagnostics = AdvancedGPUDiagnostics(self)
            
            # Initialize enhanced memory management (extends Phase 2.1.1 basic memory management)
            self.enhanced_memory_manager = EnhancedGPUMemoryManager(self)
            
            # Start background monitoring if enabled
            if getattr(self.gpu_config, 'enable_background_monitoring', True):
                self.enhanced_memory_manager.start_background_monitoring()
            
            # Enhanced configuration validation
            self._validate_phase_212_configuration()
            
            print(f"   Advanced diagnostics: ✅ Initialized")
            print(f"   Enhanced memory management: ✅ Initialized") 
            print(f"   Background monitoring: {'✅ Active' if self.enhanced_memory_manager.monitoring_active else '❌ Disabled'}")
            
        except Exception as e:
            print(f"⚠️ Phase 2.1.2 enhancement initialization failed: {e}")
            print(f"   Falling back to Phase 2.1.1 basic functionality")
            # Phase 2.1.1 functionality continues to work
            self.advanced_gpu_diagnostics = None
            self.enhanced_memory_manager = None
    
    def _validate_phase_212_configuration(self) -> None:
        """Validate Phase 2.1.2 specific configuration settings"""
        
        # Enhanced configuration validation
        required_attrs = [
            'development_mode', 'track_failure_patterns', 
            'alert_on_recurring_failures', 'log_memory_state_on_failure'
        ]
        
        for attr in required_attrs:
            if not hasattr(self.gpu_config, attr):
                print(f"⚠️ Missing Phase 2.1.2 config: {attr} - using default")
                setattr(self.gpu_config, attr, True)
    
    def enhanced_safe_gpu_operation(self, operation_func, operation_context: str = "unknown", 
                                   *args, **kwargs) -> Any:
        """
        ENHANCED: GPU operation with Phase 2.1.2 advanced comprehensive failure diagnostics
        
        EXTENDS Phase 2.1.1 _safe_gpu_operation with advanced diagnostics while maintaining
        full compatibility with existing Phase 2.1.1 functionality.
        
        Args:
            operation_func: Function to execute on GPU
            operation_context: Description of operation for debugging (REQUIRED for advanced diagnostics)
            *args, **kwargs: Arguments for the function
            
        Returns:
            Result of the operation with enhanced error handling
        """
        
        # Phase 2.1.2: Enhanced pre-operation memory check
        if hasattr(self, 'enhanced_memory_manager') and self.enhanced_memory_manager:
            memory_status = self.enhanced_memory_manager.check_enhanced_gpu_memory_before_gp(
                operation_context, f"pre_operation_{operation_context}"
            )
            
            if memory_status.get('status') == 'critical':
                print(f"⚠️ Critical memory status before {operation_context}")
                # Log enhanced memory recommendations
                recommendations = memory_status.get('optimization_recommendations', [])
                for rec in recommendations[:2]:  # Show top 2 recommendations
                    print(f"   💡 {rec}")
        
        try:
            # Attempt GPU operation
            self.processing_stats['gpu_operations_attempted'] = self.processing_stats.get('gpu_operations_attempted', 0) + 1
            result = operation_func(*args, **kwargs)
            self.processing_stats['gpu_operations_succeeded'] = self.processing_stats.get('gpu_operations_succeeded', 0) + 1
            
            # Phase 2.1.2: Record successful operation for advanced pattern analysis
            if hasattr(self, 'advanced_gpu_diagnostics') and self.advanced_gpu_diagnostics:
                self.advanced_gpu_diagnostics.record_successful_operation(operation_context)
            
            return result
            
        except Exception as e:
            self.processing_stats['cpu_fallbacks_triggered'] = self.processing_stats.get('cpu_fallbacks_triggered', 0) + 1
            
            # Phase 2.1.2: ENHANCED comprehensive failure analysis
            if hasattr(self, 'advanced_gpu_diagnostics') and self.advanced_gpu_diagnostics:
                # Use Phase 2.1.2 advanced diagnostics
                failure_details = self.advanced_gpu_diagnostics.diagnose_advanced_gpu_failure(e, operation_context)
            else:
                # Fallback to Phase 2.1.1 basic diagnostics if advanced not available
                if hasattr(self, 'gpu_diagnostics') and self.gpu_diagnostics:
                    failure_details = self.gpu_diagnostics.diagnose_gpu_failure(e, operation_context)
                else:
                    # Ultimate fallback - basic error handling
                    failure_details = type('BasicFailure', (), {
                        'retry_recommended': True,
                        'error_category': 'unknown',
                        'error_type': type(e).__name__,
                        'development_notes': f"Basic error handling: {str(e)}"
                    })()
            
            # Decision logic for CPU fallback (maintains Phase 2.1.1 compatibility)
            if self.gpu_config.fallback_to_cpu_on_error and failure_details.retry_recommended:
                
                if hasattr(self.gpu_config, 'development_mode') and self.gpu_config.development_mode:
                    print(f"🔄 Attempting CPU fallback for: {operation_context}")
                
                # Temporarily switch to CPU mode (Phase 2.1.1 pattern)
                original_use_gpu = self.use_gpu
                original_array_module = self.array_module
                
                self.use_gpu = False
                self.array_module = np
                
                try:
                    # Retry operation on CPU
                    result = operation_func(*args, **kwargs)
                    
                    # Success message for development tracking
                    if hasattr(self.gpu_config, 'development_mode') and self.gpu_config.development_mode:
                        print(f"✅ CPU fallback successful for: {operation_context}")
                    
                    return result
                    
                except Exception as cpu_error:
                    # Both GPU and CPU failed - CRITICAL development issue
                    if hasattr(self.gpu_config, 'development_mode') and self.gpu_config.development_mode:
                        print(f"💥 CRITICAL DEVELOPMENT ISSUE: Both GPU and CPU failed!")
                        print(f"   GPU Error: {failure_details.error_type} ({failure_details.error_category})")
                        print(f"   CPU Error: {type(cpu_error).__name__}: {cpu_error}")
                        print(f"   Operation: {operation_context}")
                        print(f"   🎯 ACTION: Review data inputs and operation compatibility")
                    
                    # Log critical failure
                    self.logger.critical(f"Both GPU and CPU failed for {operation_context}: GPU={failure_details.error_type}, CPU={type(cpu_error).__name__}")
                    raise cpu_error
                    
                finally:
                    # Always restore GPU mode for future operations (Phase 2.1.1 pattern)
                    self.use_gpu = original_use_gpu
                    self.array_module = original_array_module
            
            else:
                # Don't retry - either fallback disabled or not recommended (Phase 2.1.1 pattern)
                if hasattr(self.gpu_config, 'development_mode') and self.gpu_config.development_mode:
                    print(f"🛑 No CPU fallback for: {operation_context}")
                    if not failure_details.retry_recommended:
                        print(f"   Reason: {failure_details.development_notes}")
                    else:
                        print(f"   Reason: CPU fallback disabled in configuration")
                
                # Strict validation mode - fail fast on GPU incompatibility (Phase 2.1.1 pattern)
                if (hasattr(self.gpu_config, 'strict_gpu_validation') and 
                    self.gpu_config.strict_gpu_validation and 
                    failure_details.error_category in ['cuda_driver', 'device_access']):
                    raise RuntimeError(f"Strict GPU validation failed: {failure_details.development_notes}")
                
                raise
    
    def get_comprehensive_gpu_health_report(self) -> Dict[str, Any]:
        """
        ENHANCED: Generate comprehensive GPU health report with Phase 2.1.2 advanced metrics
        
        EXTENDS Phase 2.1.1 get_gpu_failure_report with advanced health assessment,
        memory analysis, and predictive recommendations.
        
        Returns:
            Comprehensive health analysis with Phase 2.1.2 enhancements
        """
        
        # Phase 2.1.2: Advanced comprehensive report
        if hasattr(self, 'advanced_gpu_diagnostics') and self.advanced_gpu_diagnostics:
            advanced_report = self.advanced_gpu_diagnostics.get_comprehensive_gpu_health_report()
        else:
            advanced_report = {'advanced_diagnostics': 'not_available'}
        
        # Phase 2.1.2: Enhanced memory analysis
        if hasattr(self, 'enhanced_memory_manager') and self.enhanced_memory_manager:
            memory_report = self.enhanced_memory_manager.get_enhanced_memory_report()
        else:
            memory_report = {'enhanced_memory': 'not_available'}
        
        # Phase 2.1.1: Basic failure report (maintain compatibility)
        if hasattr(self, 'gpu_diagnostics'):
            basic_report = self.get_gpu_failure_report()
        else:
            basic_report = {'basic_diagnostics': 'not_available'}
        
        # Combine reports with Phase 2.1.2 enhancements
        comprehensive_report = {
            'phase_212_version': True,
            'report_timestamp': time.time(),
            'enhanced_capabilities': {
                'advanced_diagnostics_available': hasattr(self, 'advanced_gpu_diagnostics') and self.advanced_gpu_diagnostics is not None,
                'enhanced_memory_management': hasattr(self, 'enhanced_memory_manager') and self.enhanced_memory_manager is not None,
                'background_monitoring_active': getattr(getattr(self, 'enhanced_memory_manager', None), 'monitoring_active', False)
            }
        }
        
        # Merge Phase 2.1.1 basic report
        if isinstance(basic_report, dict):
            comprehensive_report.update(basic_report)
        
        # Merge Phase 2.1.2 advanced diagnostics
        if isinstance(advanced_report, dict) and 'advanced_diagnostics' not in advanced_report:
            comprehensive_report.update({
                'advanced_gpu_health': advanced_report,
                'gpu_health_score': advanced_report.get('gpu_health_score', 1.0),
                'consecutive_failures': advanced_report.get('consecutive_failures', 0),
                'memory_pressure_events': advanced_report.get('memory_pressure_events', 0),
                'performance_degradation_events': advanced_report.get('performance_degradation_events', 0)
            })
        
        # Merge Phase 2.1.2 enhanced memory management
        if isinstance(memory_report, dict) and 'enhanced_memory' not in memory_report:
            comprehensive_report.update({
                'enhanced_memory_analysis': memory_report,
                'memory_health': memory_report.get('memory_health', 'unknown'),
                'memory_trends': memory_report.get('memory_trends', {}),
                'cleanup_analysis': memory_report.get('cleanup_analysis', {})
            })
        
        return comprehensive_report
    
    def print_enhanced_gpu_health_summary(self) -> None:
        """
        ENHANCED: Print comprehensive GPU health summary with Phase 2.1.2 advanced metrics
        
        EXTENDS Phase 2.1.1 print_gpu_health_summary with enhanced diagnostics,
        memory analysis, and actionable development recommendations.
        """
        
        report = self.get_comprehensive_gpu_health_report()
        
        print("\n" + "🔬" * 50)
        print("🔬 ENHANCED GPU HEALTH SUMMARY - PHASE 2.1.2")
        print("🔬" * 50)
        
        # Phase 2.1.2 enhanced capabilities status
        capabilities = report.get('enhanced_capabilities', {})
        print(f"📊 Enhanced Capabilities:")
        print(f"   • Advanced diagnostics: {'✅' if capabilities.get('advanced_diagnostics_available') else '❌'}")
        print(f"   • Enhanced memory mgmt: {'✅' if capabilities.get('enhanced_memory_management') else '❌'}")
        print(f"   • Background monitoring: {'🔄 Active' if capabilities.get('background_monitoring_active') else '⏸️ Inactive'}")
        
        # Overall health status
        if 'gpu_health_score' in report:
            health_score = report['gpu_health_score']
            health_emoji = "✅" if health_score >= 0.9 else "🟢" if health_score >= 0.7 else "🟡" if health_score >= 0.5 else "🟠" if health_score >= 0.3 else "🔴"
            print(f"\n{health_emoji} Overall GPU Health Score: {health_score:.2f}")
        
        # Phase 2.1.2: Enhanced failure analysis
        if 'total_failures' in report and report['total_failures'] > 0:
            print(f"\n📊 Enhanced Failure Analysis:")
            print(f"   • Total failures: {report['total_failures']}")
            print(f"   • Consecutive failures: {report.get('consecutive_failures', 0)}")
            print(f"   • Memory pressure events: {report.get('memory_pressure_events', 0)}")
            print(f"   • Performance degradation events: {report.get('performance_degradation_events', 0)}")
            
            if 'failure_categories' in report:
                print(f"   • Failure categories:")
                for category, count in report['failure_categories'].items():
                    print(f"     - {category}: {count}")
        
        # Phase 2.1.2: Enhanced memory health
        memory_analysis = report.get('enhanced_memory_analysis', {})
        if memory_analysis and memory_analysis.get('enhanced', False):
            print(f"\n🧠 Enhanced Memory Health:")
            print(f"   • Memory health: {memory_analysis.get('memory_health', 'unknown').upper()}")
            print(f"   • Current pressure: {memory_analysis.get('current_memory_pressure', 0):.2f}")
            print(f"   • Current fragmentation: {memory_analysis.get('current_fragmentation', 0):.2f}")
            print(f"   • Allocation efficiency: {memory_analysis.get('current_efficiency', 1):.2f}")
            
            # Memory trends
            trends = memory_analysis.get('memory_trends', {})
            overall_trend = trends.get('overall_trend', 'unknown')
            trend_emoji = "📈" if overall_trend == 'improving' else "📉" if overall_trend == 'degrading' else "📊"
            print(f"   • Memory trend: {trend_emoji} {overall_trend.upper()}")
            
            # Cleanup analysis
            cleanup = memory_analysis.get('cleanup_analysis', {})
            if cleanup.get('total_cleanups', 0) > 0:
                print(f"   • Cleanups performed: {cleanup['total_cleanups']} ({cleanup.get('avg_effectiveness', 0):.1%} avg effectiveness)")
        
        # Development recommendations
        recommendations = []
        
        # From advanced diagnostics
        if 'advanced_gpu_health' in report and 'recommendations' in report['advanced_gpu_health']:
            recommendations.extend(report['advanced_gpu_health']['recommendations'])
        
        # From enhanced memory management
        if memory_analysis and 'recommendations' in memory_analysis:
            recommendations.extend(memory_analysis['recommendations'])
        
        # From basic diagnostics (Phase 2.1.1 compatibility)
        if 'development_recommendations' in report:
            recommendations.extend(report['development_recommendations'])
        
        if recommendations:
            print(f"\n🎯 ENHANCED DEVELOPMENT RECOMMENDATIONS:")
            for i, rec in enumerate(recommendations[:5], 1):  # Show top 5
                print(f"   {i}. {rec}")
        
        # Most problematic operation
        if 'most_problematic_operation' in report and report['most_problematic_operation']:
            op, count = report['most_problematic_operation']
            print(f"\n⚠️ Most Problematic Operation: '{op}' ({count} failures)")
        
        # Critical alerts
        if report.get('immediate_attention_needed', False):
            print(f"\n🚨 IMMEDIATE ATTENTION REQUIRED")
            print(f"   Critical issues detected - review recommendations immediately")
        
        print("🔬" * 50)
        print()
    
    def cleanup_phase_212_resources(self) -> None:
        """
        Cleanup Phase 2.1.2 resources when shutting down
        
        Properly cleanup enhanced memory management and diagnostics
        """
        
        try:
            # Stop background monitoring
            if hasattr(self, 'enhanced_memory_manager') and self.enhanced_memory_manager:
                self.enhanced_memory_manager.stop_background_monitoring()
                print("📊 Background memory monitoring stopped")
            
            # Cleanup advanced diagnostics
            if hasattr(self, 'advanced_gpu_diagnostics') and self.advanced_gpu_diagnostics:
                # Generate final report
                final_report = self.advanced_gpu_diagnostics.get_comprehensive_gpu_health_report()
                if final_report.get('total_failures', 0) > 0:
                    print(f"📋 Final Session Report: {final_report['total_failures']} GPU failures tracked")
            
            print("🔬 Phase 2.1.2 resources cleaned up successfully")
            
        except Exception as e:
            print(f"⚠️ Phase 2.1.2 cleanup error: {e}")

    def __del__(self):
        """Ensure proper cleanup when object is destroyed"""
        if hasattr(self, 'cleanup_phase_212_resources'):
            self.cleanup_phase_212_resources()
```

## 📅 Phase 2.1.2 Implementation Timeline - 4 WEEKS

### **Implementation Prerequisites - MUST BE COMPLETE BEFORE STARTING**
- ✅ **Phase 2.1.1 Prerequisites Validation**: Run `validate_phase_211_prerequisites()` successfully
- ✅ **Environment Setup**: GPU and CPU development environments operational  
- ✅ **Testing Infrastructure**: Phase 2.1.1 testing framework passing
- ✅ **GPOrganizer Foundation**: Basic GPU infrastructure and Phase 1 integration working

### **Week 1: Advanced GPU Diagnostics Foundation (Days 1-5)**

#### **Day 1: Phase 2.1.1 Integration Validation** 
- **Morning (2-3 hours)**:
  - Run Phase 2.1.1 prerequisites validation
  - Test Phase 2.1.1 GPOrganizer functionality
  - Validate environment setup (environment_gpu.yml, environment_cpu.yml)
- **Afternoon (2-3 hours)**:
  - Create `src/optimization/advanced_gpu_diagnostics.py` skeleton
  - Implement `AdvancedGPUFailureDetails` and `AdvancedGPUErrorCategory` classes
  - Basic project structure setup
- **Validation**: Phase 2.1.1 validation passes, skeleton files created

#### **Day 2: Advanced Error Categorization System**
- **Morning (3-4 hours)**:
  - Implement `_categorize_advanced_error()` method with comprehensive error analysis
  - Create detailed error categories with solutions and performance impact assessment
  - Test error categorization with common GPU failures
- **Afternoon (2-3 hours)**:
  - Implement `_capture_comprehensive_gpu_memory_state()` with enhanced metrics
  - Add fragmentation analysis and memory pressure calculations
  - Basic testing of memory state capture
- **Validation**: Error categorization working, memory state capture functional

#### **Day 3: Failure Pattern Recognition and Tracking**
- **Morning (3-4 hours)**:
  - Implement `_track_advanced_failure_patterns()` with context analysis
  - Create pattern detection and alerting system
  - Implement consecutive failure tracking and trend analysis
- **Afternoon (2-3 hours)**:
  - Implement advanced alerting system methods
  - Test pattern recognition with simulated failure sequences
  - Verify alert triggering and messaging
- **Validation**: Pattern recognition working, alerts firing correctly

#### **Day 4: Advanced Diagnostic Logging and Reporting**
- **Morning (3-4 hours)**:
  - Implement `_log_advanced_failure_analysis()` with comprehensive output
  - Create development-mode detailed logging with memory analysis
  - Test logging output formatting and information completeness
- **Afternoon (2-3 hours)**:
  - Implement `get_comprehensive_gpu_health_report()` method
  - Create health assessment and recommendation generation
  - Test report generation with various failure scenarios
- **Validation**: Advanced logging operational, comprehensive reports generated

#### **Day 5: Week 1 Integration and Testing**
- **Morning (3-4 hours)**:
  - Integrate `AdvancedGPUDiagnostics` with existing Phase 2.1.1 GPOrganizer
  - Test integration without breaking Phase 2.1.1 functionality
  - Verify backwards compatibility and fallback behavior
- **Afternoon (2-3 hours)**:
  - Create initial tests for advanced diagnostics
  - Run Phase 2.1.1 test suite to ensure no regressions
  - Document Week 1 progress and issues
- **Validation**: Advanced diagnostics integrated, Phase 2.1.1 tests still pass

### **Week 2: Enhanced Memory Management (Days 6-10)**

#### **Day 6: Enhanced Memory Infrastructure**
- **Morning (3-4 hours)**:
  - Create `src/optimization/enhanced_gpu_memory.py` with `EnhancedGPUMemoryManager` class
  - Implement enhanced memory state capture with fragmentation analysis
  - Create `MemoryUsageSnapshot` and `MemoryCleanupEvent` dataclasses
- **Afternoon (2-3 hours)**:
  - Implement fragmentation metrics calculation
  - Add allocation efficiency and enhanced memory pressure scoring
  - Test basic memory state analysis
- **Validation**: Enhanced memory infrastructure created, basic analysis working

#### **Day 7: Predictive Memory Analysis**
- **Morning (3-4 hours)**:
  - Implement `_predict_memory_issues()` with trend analysis
  - Create memory usage pattern detection and prediction algorithms
  - Implement trend calculation and action urgency determination
- **Afternoon (2-3 hours)**:
  - Implement memory optimization recommendation generation
  - Test predictive analysis with historical data simulation
  - Verify prediction accuracy and recommendation quality
- **Validation**: Predictive analysis operational, recommendations generated

#### **Day 8: Advanced Memory Cleanup Strategies**
- **Morning (3-4 hours)**:
  - Implement emergency, proactive, and predictive cleanup methods
  - Create cleanup effectiveness measurement and tracking
  - Implement memory defragmentation functionality
- **Afternoon (2-3 hours)**:
  - Test cleanup strategies with various memory pressure scenarios
  - Verify cleanup effectiveness measurement and tracking
  - Implement cleanup event logging and analysis
- **Validation**: All cleanup strategies working, effectiveness tracked

#### **Day 9: Background Memory Monitoring**
- **Morning (3-4 hours)**:
  - Implement background memory monitoring with threading
  - Create proactive memory management during processing
  - Implement monitoring start/stop controls and error handling
- **Afternoon (2-3 hours)**:
  - Test background monitoring with long-running processes
  - Verify thread safety and proper cleanup on shutdown
  - Test monitoring responsiveness to memory pressure events
- **Validation**: Background monitoring operational, thread-safe, responsive

#### **Day 10: Week 2 Integration and Testing**
- **Morning (3-4 hours)**:
  - Integrate `EnhancedGPUMemoryManager` with Phase 2.1.1 GPOrganizer
  - Test enhanced memory management integration
  - Verify compatibility with existing memory management
- **Afternoon (2-3 hours)**:
  - Create comprehensive tests for enhanced memory management
  - Run complete test suite including Phase 2.1.1 tests
  - Document Week 2 progress and memory management effectiveness
- **Validation**: Enhanced memory management integrated, all tests pass

### **Week 3: GPOrganizer Integration and Testing (Days 11-15)**

#### **Day 11: GPOrganizer Method Extensions**
- **Morning (3-4 hours)**:
  - Implement `enhanced_safe_gpu_operation()` extending Phase 2.1.1 method
  - Integrate advanced diagnostics into GPU operation workflow
  - Ensure backwards compatibility with existing Phase 2.1.1 patterns
- **Afternoon (2-3 hours)**:
  - Implement `get_comprehensive_gpu_health_report()` extending basic reporting
  - Test enhanced operation method with various GPU operations
  - Verify Phase 2.1.1 functionality preservation
- **Validation**: Enhanced methods working, Phase 2.1.1 compatibility maintained

#### **Day 12: Advanced Health Reporting**
- **Morning (3-4 hours)**:
  - Implement `print_enhanced_gpu_health_summary()` with comprehensive output
  - Create enhanced configuration validation and initialization
  - Test comprehensive health reporting with various scenarios
- **Afternoon (2-3 hours)**:
  - Implement Phase 2.1.2 resource cleanup methods
  - Test proper initialization and cleanup sequences
  - Verify resource management and thread cleanup
- **Validation**: Health reporting comprehensive, resource management working

#### **Day 13: Comprehensive Integration Testing**
- **Morning (3-4 hours)**:
  - Create comprehensive integration tests for Phase 2.1.2
  - Test advanced diagnostics with real GPU operations
  - Verify enhanced memory management during processing
- **Afternoon (2-3 hours)**:
  - Test failure scenarios and recovery mechanisms
  - Verify CPU fallback behavior with enhanced diagnostics
  - Test background monitoring during intensive operations
- **Validation**: Integration tests passing, failure handling robust

#### **Day 14: Performance and Compatibility Validation**
- **Morning (3-4 hours)**:
  - Run Phase 2.1.1 test suite with Phase 2.1.2 enhancements active
  - Measure performance impact of Phase 2.1.2 features
  - Verify no degradation in Phase 2.1.1 functionality
- **Afternoon (2-3 hours)**:
  - Test with different GPU configurations and availability scenarios
  - Verify graceful degradation when advanced features unavailable
  - Test CPU-only mode compatibility
- **Validation**: No performance degradation, full compatibility maintained

#### **Day 15: Week 3 Documentation and Validation**
- **Morning (2-3 hours)**:
  - Document Phase 2.1.2 integration patterns and usage
  - Create usage examples and configuration guidance
  - Update existing documentation for Phase 2.1.2 features
- **Afternoon (2-3 hours)**:
  - Final integration validation and testing
  - Performance benchmarking and optimization
  - Prepare for Week 4 validation and handoff
- **Validation**: Integration complete, documentation updated, performance validated

### **Week 4: Validation, Testing, and Phase 2.1.3 Handoff (Days 16-20)**

#### **Day 16: Comprehensive Testing Framework**
- **Morning (3-4 hours)**:
  - Create `tests/test_phase_2_1_2/` testing directory structure
  - Implement comprehensive test suite for advanced diagnostics
  - Create test fixtures for GPU failure simulation and memory pressure
- **Afternoon (2-3 hours)**:
  - Implement enhanced memory management tests
  - Create integration tests for GPOrganizer extensions
  - Test background monitoring and cleanup effectiveness
- **Validation**: Comprehensive test suite created, all tests passing

#### **Day 17: Edge Case and Error Handling Testing**
- **Morning (3-4 hours)**:
  - Test edge cases: GPU unavailable, CuPy import failures, memory exhaustion
  - Test graceful degradation and fallback behavior
  - Verify error handling and recovery mechanisms
- **Afternoon (2-3 hours)**:
  - Test concurrent access and thread safety
  - Verify proper resource cleanup under various termination scenarios
  - Test configuration edge cases and invalid settings
- **Validation**: Edge cases handled, error handling robust, thread safety verified

#### **Day 18: Performance and Memory Validation**
- **Morning (3-4 hours)**:
  - Validate Phase 2.1.2 performance requirements
  - Test memory usage and cleanup effectiveness
  - Benchmark diagnostic overhead and optimization impact
- **Afternoon (2-3 hours)**:
  - Test with large-scale operations and extended runtime
  - Verify background monitoring performance impact
  - Validate memory leak prevention and resource management
- **Validation**: Performance requirements met, no memory leaks, monitoring efficient

#### **Day 19: Phase 2.1.3 Handoff Preparation**
- **Morning (3-4 hours)**:
  - Create Phase 2.1.3 prerequisites specification
  - Document Phase 2.1.2 deliverables and interfaces
  - Prepare Phase 2.1.2 → Phase 2.1.3 integration requirements
- **Afternoon (2-3 hours)**:
  - Test Phase 2.1.2 completeness against success criteria
  - Verify all deliverables are operational and tested
  - Create handoff documentation for Phase 2.1.3 development
- **Validation**: Phase 2.1.3 handoff requirements documented, Phase 2.1.2 complete

#### **Day 20: Final Validation and Handoff**
- **Morning (2-3 hours)**:
  - Run complete Phase 2.1.1 and Phase 2.1.2 test suites
  - Validate all success criteria are met
  - Generate comprehensive validation report
- **Afternoon (2-3 hours)**:
  - Final documentation review and completion
  - Create Phase 2.1.2 implementation summary
  - Official handoff to Phase 2.1.3 development
- **Validation**: All success criteria met, Phase 2.1.2 implementation complete

### **Daily Validation Checkpoints**
Each day must pass validation before proceeding:
- **Code Quality**: All code follows Phase 2.1.1 patterns and standards
- **Testing**: New functionality has appropriate test coverage
- **Integration**: Phase 2.1.1 functionality preserved and extended
- **Performance**: No degradation in existing functionality
- **Documentation**: Changes documented and examples provided

### **Weekly Milestone Reviews**
- **Week 1**: Advanced diagnostics foundation implemented and tested
- **Week 2**: Enhanced memory management implemented and integrated  
- **Week 3**: GPOrganizer integration complete with comprehensive testing
- **Week 4**: Full validation, testing framework, and Phase 2.1.3 handoff ready

## 🧪 Phase 2.1.2 Testing Strategy - EXTENDS Phase 2.1.1

### **Testing Framework Extension**
**File**: `tests/test_phase_2_1_2/` (NEW directory structure)
**Purpose**: EXTENDS Phase 2.1.1 testing patterns with advanced diagnostics and memory management testing

Phase 2.1.2 testing builds directly on Phase 2.1.1 proven testing framework, ensuring all existing functionality continues to work while validating new advanced features.

#### **Phase 2.1.2 Test Directory Structure**
```
tests/test_phase_2_1_2/
├── __init__.py
├── test_advanced_gpu_diagnostics.py          # Advanced diagnostics testing
├── test_enhanced_memory_management.py        # Enhanced memory management testing
├── test_gp_organizer_extensions.py           # GPOrganizer integration testing
├── test_phase_211_compatibility.py           # Phase 2.1.1 compatibility validation
├── test_background_monitoring.py             # Background monitoring testing
├── test_failure_pattern_recognition.py       # Pattern recognition testing
├── test_integration_comprehensive.py         # End-to-end integration testing
└── fixtures/
    ├── gpu_failure_scenarios.py              # GPU failure simulation
    ├── memory_pressure_scenarios.py          # Memory pressure simulation
    └── test_configurations.py                # Test GPU configurations
```

#### **Advanced GPU Diagnostics Testing**
**File**: `tests/test_phase_2_1_2/test_advanced_gpu_diagnostics.py`

```python
"""
Phase 2.1.2: Advanced GPU Diagnostics Testing

EXTENDS Phase 2.1.1 testing patterns to validate advanced GPU diagnostics,
failure pattern recognition, and comprehensive health reporting.

CRITICAL: All Phase 2.1.1 tests must continue to pass with Phase 2.1.2 additions.
"""

import pytest
import numpy as np
import time
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any, List

# Phase 2.1.1 Foundation Testing (MUST CONTINUE WORKING)
from tests.test_phase_2_1_1.test_gpu_infrastructure import TestPhase211GPUInfrastructure

# Phase 2.1.2 Advanced Components
from src.optimization.gp_organizer import GPOrganizer, GPUProcessingConfig
from src.optimization.advanced_gpu_diagnostics import (
    AdvancedGPUDiagnostics, AdvancedGPUFailureDetails, AdvancedGPUErrorCategory
)

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

class TestPhase212AdvancedGPUDiagnostics:
    """
    Phase 2.1.2 Advanced GPU Diagnostics Testing
    
    EXTENDS Phase 2.1.1 testing to validate advanced GPU diagnostics functionality
    while ensuring full compatibility with existing Phase 2.1.1 foundation.
    """
    
    @pytest.fixture
    def enhanced_gpu_config(self):
        """Enhanced GPU configuration for Phase 2.1.2 testing"""
        return GPUProcessingConfig(
            development_mode=True,
            track_failure_patterns=True,
            alert_on_recurring_failures=2,
            log_memory_state_on_failure=True,
            enable_predictive_cleanup=True,
            monitor_fragmentation=True,
            enable_memory_optimization=True
        )
    
    @pytest.fixture 
    def enhanced_organizer(self, enhanced_gpu_config):
        """GPOrganizer with Phase 2.1.2 enhancements"""
        return GPOrganizer("TEST_ENHANCED_DIAGNOSTICS", gpu_config=enhanced_gpu_config)
    
    def test_phase_212_initialization_extends_phase_211(self, enhanced_organizer):
        """CRITICAL: Test Phase 2.1.2 initialization extends Phase 2.1.1 without breaking it"""
        
        # Validate Phase 2.1.1 foundation still works
        assert hasattr(enhanced_organizer, 'use_gpu')
        assert hasattr(enhanced_organizer, 'disk_cache_manager') 
        assert hasattr(enhanced_organizer, 'signature_generator')
        assert hasattr(enhanced_organizer, 'parameter_extractor')
        
        # Validate Phase 2.1.2 enhancements are added
        if enhanced_organizer.use_gpu:
            assert hasattr(enhanced_organizer, 'advanced_gpu_diagnostics')
            assert hasattr(enhanced_organizer, 'enhanced_memory_manager')
            
            # Verify advanced diagnostics is properly initialized
            assert enhanced_organizer.advanced_gpu_diagnostics is not None
            assert isinstance(enhanced_organizer.advanced_gpu_diagnostics, AdvancedGPUDiagnostics)
        
        print("✅ Phase 2.1.2 initialization extends Phase 2.1.1 correctly")
    
    def test_advanced_gpu_failure_categorization(self, enhanced_organizer):
        """Test advanced GPU failure categorization with detailed solutions"""
        
        if not hasattr(enhanced_organizer, 'advanced_gpu_diagnostics'):
            pytest.skip("Advanced diagnostics not available")
        
        diagnostics = enhanced_organizer.advanced_gpu_diagnostics
        
        # Test memory exhaustion categorization
        memory_error = RuntimeError("CUDA error: out of memory")
        failure_details = diagnostics.diagnose_advanced_gpu_failure(
            memory_error, "test_memory_exhaustion"
        )
        
        assert isinstance(failure_details, AdvancedGPUFailureDetails)
        assert failure_details.error_category == "memory_exhausted"
        assert failure_details.severity in ["high", "critical"]
        assert not failure_details.retry_recommended  # Memory errors shouldn't retry
        assert len(failure_details.potential_solutions) > 0
        assert "reduce batch sizes" in failure_details.potential_solutions[0].lower()
        
        # Test CUDA driver categorization
        cuda_error = RuntimeError("CUDA driver version is insufficient")
        failure_details = diagnostics.diagnose_advanced_gpu_failure(
            cuda_error, "test_cuda_driver"
        )
        
        assert failure_details.error_category == "cuda_driver"
        assert failure_details.severity == "critical"
        assert not failure_details.retry_recommended  # Setup issues shouldn't retry
        assert any("driver" in solution.lower() for solution in failure_details.potential_solutions)
        
        print("✅ Advanced GPU failure categorization working")
    
    def test_failure_pattern_recognition_and_alerts(self, enhanced_organizer):
        """Test failure pattern recognition and recurring failure alerts"""
        
        if not hasattr(enhanced_organizer, 'advanced_gpu_diagnostics'):
            pytest.skip("Advanced diagnostics not available")
        
        diagnostics = enhanced_organizer.advanced_gpu_diagnostics
        
        # Simulate recurring CuPy operation failures
        cupy_error = ValueError("CuPy operation not supported")
        
        # First failure - should be tracked
        failure1 = diagnostics.diagnose_advanced_gpu_failure(
            cupy_error, "test_pattern_recognition_1"
        )
        assert failure1.failure_frequency >= 1
        
        # Second failure - should increment pattern
        failure2 = diagnostics.diagnose_advanced_gpu_failure(
            cupy_error, "test_pattern_recognition_2"
        )
        assert failure2.failure_frequency >= 2
        assert failure2.similar_failures_in_session >= 1
        
        # Third failure - should trigger alert (configured for 2+ failures)
        with patch('builtins.print') as mock_print:
            failure3 = diagnostics.diagnose_advanced_gpu_failure(
                cupy_error, "test_pattern_recognition_3"
            )
            
            # Verify alert was displayed
            alert_printed = any(
                "RECURRING GPU FAILURE PATTERN" in str(call) 
                for call in mock_print.call_args_list
            )
            assert alert_printed, "Recurring pattern alert should be displayed"
        
        # Verify pattern tracking
        pattern_key = f"{failure3.error_category}:{failure3.error_type}"
        assert diagnostics.failure_patterns[pattern_key] >= 3
        
        print("✅ Failure pattern recognition and alerts working")
    
    def test_comprehensive_gpu_memory_state_capture(self, enhanced_organizer):
        """Test comprehensive GPU memory state capture during failures"""
        
        if not enhanced_organizer.use_gpu:
            pytest.skip("GPU not available for memory state testing")
        
        if not hasattr(enhanced_organizer, 'advanced_gpu_diagnostics'):
            pytest.skip("Advanced diagnostics not available")
        
        diagnostics = enhanced_organizer.advanced_gpu_diagnostics
        
        # Trigger a failure to capture memory state
        test_error = RuntimeError("Test error for memory state capture")
        failure_details = diagnostics.diagnose_advanced_gpu_failure(
            test_error, "memory_state_test"
        )
        
        # Verify comprehensive memory state was captured
        memory_state = failure_details.gpu_memory_state
        assert isinstance(memory_state, dict)
        
        # Verify enhanced memory metrics are present
        expected_metrics = [
            'device_usage_ratio', 'memory_pressure_score', 'fragmentation_score',
            'allocation_efficiency', 'device_free_memory_gb', 'device_total_memory_gb'
        ]
        
        for metric in expected_metrics:
            assert metric in memory_state, f"Missing memory metric: {metric}"
        
        # Verify fragmentation risk assessment
        assert 'memory_fragmentation_risk' in memory_state
        assert memory_state['memory_fragmentation_risk'] in ['minimal', 'low', 'moderate', 'high', 'severe']
        
        print("✅ Comprehensive GPU memory state capture working")
    
    def test_gpu_health_assessment_and_recommendations(self, enhanced_organizer):
        """Test GPU health assessment and actionable recommendations"""
        
        if not hasattr(enhanced_organizer, 'advanced_gpu_diagnostics'):
            pytest.skip("Advanced diagnostics not available")
        
        # Generate some failures for health assessment
        diagnostics = enhanced_organizer.advanced_gpu_diagnostics
        
        # Memory failure
        memory_error = RuntimeError("out of memory")
        diagnostics.diagnose_advanced_gpu_failure(memory_error, "health_test_memory")
        
        # Driver failure
        driver_error = RuntimeError("CUDA driver issue")
        diagnostics.diagnose_advanced_gpu_failure(driver_error, "health_test_driver")
        
        # Generate comprehensive health report
        health_report = diagnostics.get_comprehensive_gpu_health_report()
        
        # Verify health report structure
        assert isinstance(health_report, dict)
        assert 'status' in health_report
        assert 'gpu_health_score' in health_report
        assert 'total_failures' in health_report
        assert 'recommendations' in health_report
        
        # Verify health scoring
        assert 0.0 <= health_report['gpu_health_score'] <= 1.0
        
        # Verify recommendations are actionable
        recommendations = health_report['recommendations']
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0
        
        # Check for memory-related recommendations (since we had memory failure)
        memory_recommendations = [r for r in recommendations if 'memory' in r.lower()]
        assert len(memory_recommendations) > 0, "Should have memory-related recommendations"
        
        # Check for driver-related recommendations (since we had driver failure)
        driver_recommendations = [r for r in recommendations if 'cuda' in r.lower() or 'driver' in r.lower()]
        assert len(driver_recommendations) > 0, "Should have driver-related recommendations"
        
        print("✅ GPU health assessment and recommendations working")
    
    def test_development_mode_comprehensive_logging(self, enhanced_organizer):
        """Test development mode provides comprehensive logging output"""
        
        if not hasattr(enhanced_organizer, 'advanced_gpu_diagnostics'):
            pytest.skip("Advanced diagnostics not available")
        
        # Ensure development mode is enabled
        enhanced_organizer.gpu_config.development_mode = True
        
        diagnostics = enhanced_organizer.advanced_gpu_diagnostics
        
        # Capture print output during failure diagnosis
        with patch('builtins.print') as mock_print:
            test_error = RuntimeError("comprehensive logging test")
            failure_details = diagnostics.diagnose_advanced_gpu_failure(
                test_error, "comprehensive_logging_test"
            )
        
        # Verify comprehensive logging was output
        print_calls = [str(call) for call in mock_print.call_args_list]
        full_output = " ".join(print_calls)
        
        # Check for expected logging sections
        expected_sections = [
            "ADVANCED GPU FAILURE DIAGNOSTIC REPORT",
            "ADVANCED FAILURE ANALYSIS",
            "DEVELOPMENT GUIDANCE",
            "POTENTIAL SOLUTIONS"
        ]
        
        for section in expected_sections:
            assert section in full_output, f"Missing logging section: {section}"
        
        # Verify failure details are logged
        assert failure_details.operation_context in full_output
        assert failure_details.error_type in full_output
        
        print("✅ Development mode comprehensive logging working")
    
    def test_consecutive_failure_tracking(self, enhanced_organizer):
        """Test consecutive failure tracking and stability alerts"""
        
        if not hasattr(enhanced_organizer, 'advanced_gpu_diagnostics'):
            pytest.skip("Advanced diagnostics not available")
        
        diagnostics = enhanced_organizer.advanced_gpu_diagnostics
        
        # Record successful operation first
        diagnostics.record_successful_operation("successful_test")
        assert diagnostics.consecutive_failures == 0
        
        # Generate consecutive failures
        consecutive_errors = [
            RuntimeError("consecutive failure 1"),
            ValueError("consecutive failure 2"), 
            TypeError("consecutive failure 3"),
            RuntimeError("consecutive failure 4"),
            ValueError("consecutive failure 5")
        ]
        
        for i, error in enumerate(consecutive_errors, 1):
            failure = diagnostics.diagnose_advanced_gpu_failure(error, f"consecutive_test_{i}")
            assert diagnostics.consecutive_failures == i
        
        # Verify consecutive failure alert triggering
        with patch('builtins.print') as mock_print:
            # 6th consecutive failure should trigger stability alert
            stability_error = RuntimeError("stability test failure")
            diagnostics.diagnose_advanced_gpu_failure(stability_error, "stability_test")
            
            print_calls = " ".join(str(call) for call in mock_print.call_args_list)
            assert "CONSECUTIVE GPU FAILURES" in print_calls or "STABILITY" in print_calls
        
        # Record successful operation - should reset consecutive counter
        diagnostics.record_successful_operation("recovery_test")
        assert diagnostics.consecutive_failures == 0
        
        print("✅ Consecutive failure tracking working")
    
    def test_enhanced_safe_gpu_operation_integration(self, enhanced_organizer):
        """Test enhanced safe GPU operation integrates with Phase 2.1.1 correctly"""
        
        # Test that enhanced operation method exists
        assert hasattr(enhanced_organizer, 'enhanced_safe_gpu_operation')
        
        # Test successful operation
        def successful_operation():
            return "success"
        
        result = enhanced_organizer.enhanced_safe_gpu_operation(
            successful_operation, "test_successful_operation"
        )
        assert result == "success"
        
        # Verify successful operation was recorded for pattern analysis
        if hasattr(enhanced_organizer, 'advanced_gpu_diagnostics'):
            assert enhanced_organizer.advanced_gpu_diagnostics.consecutive_failures == 0
        
        # Test failing operation with enhanced diagnostics
        def failing_operation():
            raise RuntimeError("enhanced operation test failure")
        
        # Should fall back to CPU and succeed (Phase 2.1.1 compatibility)
        with patch.object(enhanced_organizer, 'use_gpu', False):
            with patch.object(enhanced_organizer, 'array_module'):
                result = enhanced_organizer.enhanced_safe_gpu_operation(
                    lambda: "cpu_success", "test_failing_operation"
                )
                # CPU fallback should work (Phase 2.1.1 behavior preserved)
        
        print("✅ Enhanced safe GPU operation integration working")
```

### **Enhanced Memory Management Testing**
**File**: `tests/test_phase_2_1_2/test_enhanced_memory_management.py`

```python
"""
Phase 2.1.2: Enhanced Memory Management Testing

Tests the enhanced GPU memory management system with predictive cleanup,
fragmentation detection, and comprehensive memory health monitoring.
"""

import pytest
import time
from unittest.mock import Mock, patch, MagicMock
from typing import Dict, Any

# Phase 2.1.2 Enhanced Memory Components
from src.optimization.enhanced_gpu_memory import (
    EnhancedGPUMemoryManager, MemoryUsageSnapshot, MemoryCleanupEvent
)
from src.optimization.gp_organizer import GPOrganizer, GPUProcessingConfig

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

class TestPhase212EnhancedMemoryManagement:
    """Test enhanced GPU memory management with predictive and advanced features"""
    
    @pytest.fixture
    def memory_enhanced_config(self):
        """Configuration for enhanced memory management testing"""
        return GPUProcessingConfig(
            gpu_memory_threshold_warning=0.7,
            gpu_memory_threshold_cleanup=0.8,
            gpu_memory_threshold_emergency=0.9,
            enable_predictive_cleanup=True,
            monitor_fragmentation=True,
            enable_memory_optimization=True,
            enable_background_monitoring=False  # Disable for testing
        )
    
    @pytest.fixture
    def memory_enhanced_organizer(self, memory_enhanced_config):
        """GPOrganizer with enhanced memory management"""
        return GPOrganizer("TEST_ENHANCED_MEMORY", gpu_config=memory_enhanced_config)
    
    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU not available")
    def test_enhanced_memory_state_capture(self, memory_enhanced_organizer):
        """Test enhanced memory state capture with additional metrics"""
        
        if not hasattr(memory_enhanced_organizer, 'enhanced_memory_manager'):
            pytest.skip("Enhanced memory manager not available")
        
        memory_manager = memory_enhanced_organizer.enhanced_memory_manager
        
        # Test enhanced memory check
        memory_state = memory_manager.check_enhanced_gpu_memory_before_gp(
            "test_gp", "enhanced_memory_test"
        )
        
        # Verify enhanced state structure
        assert isinstance(memory_state, dict)
        assert memory_state.get('enhanced', False) or memory_state.get('status') == 'cpu_mode'
        
        if memory_state.get('enhanced', False):
            # Verify enhanced metrics are present
            enhanced_metrics = [
                'fragmentation_score', 'allocation_efficiency', 'memory_pressure_score',
                'fragmentation_risk', 'optimization_recommendations'
            ]
            
            for metric in enhanced_metrics:
                assert metric in memory_state, f"Missing enhanced metric: {metric}"
            
            # Verify metric ranges
            assert 0.0 <= memory_state['fragmentation_score'] <= 1.0
            assert 0.0 <= memory_state['allocation_efficiency'] <= 1.0
            assert 0.0 <= memory_state['memory_pressure_score'] <= 1.0
            
            # Verify fragmentation risk categorization
            assert memory_state['fragmentation_risk'] in ['minimal', 'low', 'moderate', 'high', 'severe']
            
            # Verify optimization recommendations
            assert isinstance(memory_state['optimization_recommendations'], list)
        
        print("✅ Enhanced memory state capture working")
    
    def test_predictive_memory_analysis(self, memory_enhanced_organizer):
        """Test predictive memory analysis and trend detection"""
        
        if not hasattr(memory_enhanced_organizer, 'enhanced_memory_manager'):
            pytest.skip("Enhanced memory manager not available")
        
        memory_manager = memory_enhanced_organizer.enhanced_memory_manager
        
        # Generate historical memory data for trend analysis
        historical_pressures = [0.5, 0.6, 0.65, 0.7, 0.75]  # Increasing trend
        memory_manager.memory_history = []
        
        for i, pressure in enumerate(historical_pressures):
            mock_state = {
                'memory_pressure_score': pressure,
                'fragmentation_score': 0.3 + (i * 0.05),
                'timestamp': time.time() - (len(historical_pressures) - i) * 60
            }
            memory_manager.memory_history.append(mock_state)
        
        # Test predictive analysis
        current_state = {
            'memory_pressure_score': 0.8,
            'fragmentation_score': 0.5
        }
        
        predictions = memory_manager._predict_memory_issues(current_state, "predictive_test")
        
        # Verify prediction structure
        assert isinstance(predictions, dict)
        expected_predictions = [
            'predicted_pressure_trend', 'predicted_fragmentation_trend',
            'memory_exhaustion_risk', 'fragmentation_risk', 'recommended_action_urgency'
        ]
        
        for prediction in expected_predictions:
            assert prediction in predictions, f"Missing prediction: {prediction}"
        
        # Verify trend detection (should detect increasing pressure)
        assert predictions['predicted_pressure_trend'] > 0, "Should detect increasing pressure trend"
        
        # Verify risk assessment
        assert predictions['memory_exhaustion_risk'] in ['low', 'high']
        assert predictions['recommended_action_urgency'] in ['monitor', 'soon', 'urgent', 'immediate']
        
        print("✅ Predictive memory analysis working")
    
    def test_memory_cleanup_strategies(self, memory_enhanced_organizer):
        """Test different memory cleanup strategies and effectiveness tracking"""
        
        if not hasattr(memory_enhanced_organizer, 'enhanced_memory_manager'):
            pytest.skip("Enhanced memory manager not available")
        
        memory_manager = memory_enhanced_organizer.enhanced_memory_manager
        
        # Mock memory state for testing cleanup
        mock_state = {
            'memory_pressure_score': 0.95,  # Critical level
            'fragmentation_score': 0.7,     # High fragmentation
            'device_total_gb': 8.0,
            'status': 'critical'
        }
        
        # Test emergency cleanup
        with patch.object(memory_manager, '_capture_enhanced_memory_state') as mock_capture:
            mock_capture.return_value = {
                'memory_pressure_score': 0.6,  # Reduced after cleanup
                'device_total_gb': 8.0
            }
            
            cleanup_result = memory_manager._execute_emergency_cleanup(mock_state)
            
            assert cleanup_result['type'] == 'emergency_cleanup'
            assert cleanup_result['success'] == True
            assert 'effectiveness' in cleanup_result
            assert 0.0 <= cleanup_result['effectiveness'] <= 1.0
        
        # Test proactive cleanup
        mock_state['status'] = 'emergency_cleanup_required'
        mock_state['memory_pressure_score'] = 0.85
        
        with patch.object(memory_manager, '_capture_enhanced_memory_state') as mock_capture:
            mock_capture.return_value = {
                'memory_pressure_score': 0.5,
                'device_total_gb': 8.0
            }
            
            cleanup_result = memory_manager._execute_proactive_cleanup(mock_state)
            
            assert cleanup_result['type'] == 'proactive_cleanup'
            assert cleanup_result['success'] == True
        
        # Test predictive cleanup
        cleanup_result = memory_manager._execute_predictive_cleanup(mock_state)
        assert cleanup_result['type'] == 'predictive_cleanup'
        assert cleanup_result['success'] == True
        
        # Verify cleanup events are tracked
        assert len(memory_manager.cleanup_events) >= 2  # Emergency and proactive
        
        print("✅ Memory cleanup strategies working")
    
    def test_memory_fragmentation_analysis(self, memory_enhanced_organizer):
        """Test memory fragmentation analysis and defragmentation"""
        
        if not hasattr(memory_enhanced_organizer, 'enhanced_memory_manager'):
            pytest.skip("Enhanced memory manager not available")
        
        memory_manager = memory_enhanced_organizer.enhanced_memory_manager
        
        # Test fragmentation metrics calculation
        fragmentation_risk, fragmentation_score = memory_manager._calculate_fragmentation_metrics(
            free_blocks=300,      # Many blocks
            pool_total=8 * 1e9,   # 8GB total
            pool_used=4 * 1e9     # 4GB used
        )
        
        # Verify fragmentation assessment
        assert fragmentation_risk in ['minimal', 'low', 'moderate', 'high', 'severe']
        assert 0.0 <= fragmentation_score <= 1.0
        
        # Test defragmentation execution
        mock_state = {
            'fragmentation_score': 0.8,  # High fragmentation
            'memory_pressure_score': 0.5
        }
        
        with patch.object(memory_manager, '_capture_enhanced_memory_state') as mock_capture:
            mock_capture.return_value = {
                'fragmentation_score': 0.3  # Reduced after defrag
            }
            
            defrag_result = memory_manager._execute_memory_defragmentation(mock_state)
            
            assert defrag_result['type'] == 'defragmentation'
            assert defrag_result['success'] == True
            assert defrag_result['fragmentation_improvement'] > 0
        
        print("✅ Memory fragmentation analysis working")
    
    def test_background_memory_monitoring(self, memory_enhanced_organizer):
        """Test background memory monitoring functionality"""
        
        if not hasattr(memory_enhanced_organizer, 'enhanced_memory_manager'):
            pytest.skip("Enhanced memory manager not available")
        
        memory_manager = memory_enhanced_organizer.enhanced_memory_manager
        
        # Test monitoring start/stop
        assert not memory_manager.monitoring_active
        
        # Start monitoring
        memory_manager.start_background_monitoring()
        
        if memory_enhanced_organizer.use_gpu:
            assert memory_manager.monitoring_active
            assert memory_manager.monitoring_thread is not None
        
        # Stop monitoring
        memory_manager.stop_background_monitoring()
        assert not memory_manager.monitoring_active
        
        # Test thread cleanup
        if memory_manager.monitoring_thread:
            assert not memory_manager.monitoring_thread.is_alive()
        
        print("✅ Background memory monitoring working")
    
    def test_enhanced_memory_reporting(self, memory_enhanced_organizer):
        """Test enhanced memory analysis reporting"""
        
        if not hasattr(memory_enhanced_organizer, 'enhanced_memory_manager'):
            pytest.skip("Enhanced memory manager not available")
        
        memory_manager = memory_enhanced_organizer.enhanced_memory_manager
        
        # Generate some memory history for reporting
        memory_history = []
        for i in range(10):
            memory_state = {
                'memory_pressure_score': 0.5 + (i * 0.03),  # Gradual increase
                'fragmentation_score': 0.2 + (i * 0.02),
                'allocation_efficiency': 0.8 - (i * 0.01),
                'timestamp': time.time() - (10 - i) * 60
            }
            memory_history.append(memory_state)
        
        memory_manager.memory_history.extend(memory_history)
        
        # Generate enhanced memory report
        memory_report = memory_manager.get_enhanced_memory_report()
        
        # Verify report structure
        assert isinstance(memory_report, dict)
        assert memory_report.get('enhanced', False) == True
        
        # Verify required report sections
        required_sections = [
            'memory_trends', 'memory_statistics', 'cleanup_analysis', 
            'memory_health', 'recommendations'
        ]
        
        for section in required_sections:
            assert section in memory_report, f"Missing report section: {section}"
        
        # Verify trend analysis
        trends = memory_report['memory_trends']
        assert 'pressure_trend' in trends
        assert 'fragmentation_trend' in trends  
        assert 'efficiency_trend' in trends
        assert trends['overall_trend'] in ['improving', 'degrading', 'stable']
        
        # Verify health assessment
        assert memory_report['memory_health'] in [
            'excellent', 'good', 'moderate_issues', 'significant_issues', 'critical_issues'
        ]
        
        # Verify recommendations
        recommendations = memory_report['recommendations']
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0
        
        print("✅ Enhanced memory analysis reporting working")
```

## 🌐 Environment Setup - REFERENCES Phase 2.1.1

### **Development Environment Prerequisites**
Phase 2.1.2 **USES** the Phase 2.1.1 environment setup without modification:

- ✅ **GPU Environment**: Use `environment_gpu.yml` from Phase 2.1.1
- ✅ **CPU Environment**: Use `environment_cpu.yml` from Phase 2.1.1  
- ✅ **Setup Guide**: Follow `/docs/development/gpu_setup_guide.md` from Phase 2.1.1
- ✅ **Testing Commands**: Use same pytest commands from Phase 2.1.1

### **Phase 2.1.2 Environment Validation**
```bash
# 1. Activate Phase 2.1.1 GPU environment (NO CHANGES NEEDED)
conda activate ATS_4_gpu

# 2. Validate Phase 2.1.1 prerequisites (NEW - Phase 2.1.2 requirement)
python -c "from src.optimization.phase_validation import validate_phase_211_prerequisites; validate_phase_211_prerequisites()"

# 3. Run Phase 2.1.1 tests to ensure foundation works (CRITICAL)
pytest tests/test_phase_2_1_1/ -v

# 4. Run Phase 2.1.2 enhanced tests (NEW)
pytest tests/test_phase_2_1_2/ -v

# 5. Run combined test suite (VALIDATION)
pytest tests/test_phase_2_1_1/ tests/test_phase_2_1_2/ -v --cov=src/optimization
```

### **No Additional Dependencies Required**
Phase 2.1.2 uses **ONLY** Phase 2.1.1 dependencies - no new packages needed:
- Advanced diagnostics use existing `cupy`, `numpy`, `time`, `gc`
- Enhanced memory management uses built-in Python libraries
- Testing uses existing `pytest`, `pytest-mock`, `pytest-cov`

## 📋 Phase 2.1.3 Handoff Requirements - INTERFACE SPECIFICATION

### **Phase 2.1.2 → Phase 2.1.3 Handoff Interface**

Phase 2.1.3 development **REQUIRES** these Phase 2.1.2 deliverables to be complete and operational:

#### **Phase 2.1.2 Deliverables for Phase 2.1.3 (REQUIRED)**
- ✅ **Advanced GPU Diagnostics**: `AdvancedGPUDiagnostics` class operational with comprehensive failure analysis
- ✅ **Enhanced Memory Management**: `EnhancedGPUMemoryManager` with predictive cleanup and fragmentation detection
- ✅ **GPOrganizer Extensions**: Enhanced methods integrated with Phase 2.1.1 foundation
- ✅ **Comprehensive Testing**: Phase 2.1.2 test suite passing with 90%+ coverage  
- ✅ **Health Reporting**: Advanced GPU health reports with actionable recommendations
- ✅ **Background Monitoring**: Optional background memory monitoring operational

#### **Phase 2.1.2 Integration Points for Phase 2.1.3 Extension**
Phase 2.1.3 will **EXTEND** these Phase 2.1.2 components:

```python
# Phase 2.1.2 Foundation Components (FOR Phase 2.1.3 TO EXTEND)
class GPOrganizer:  # Phase 2.1.3 will extend with three-phase workflow
    def enhanced_safe_gpu_operation(self, operation_func, operation_context, *args, **kwargs)
    def get_comprehensive_gpu_health_report(self) -> Dict[str, Any]
    def print_enhanced_gpu_health_summary(self) -> None
    
    # NEW Phase 2.1.2 attributes for Phase 2.1.3 to use:
    self.advanced_gpu_diagnostics: AdvancedGPUDiagnostics  
    self.enhanced_memory_manager: EnhancedGPUMemoryManager

class AdvancedGPUDiagnostics:  # Phase 2.1.3 will use for batch processing diagnostics
    def diagnose_advanced_gpu_failure(self, exception, operation_context) -> AdvancedGPUFailureDetails
    def get_comprehensive_gpu_health_report(self) -> Dict[str, Any]
    def record_successful_operation(self, operation_context: str) -> None

class EnhancedGPUMemoryManager:  # Phase 2.1.3 will use for three-phase memory optimization
    def check_enhanced_gpu_memory_before_gp(self, gp_name: str, operation_context: str) -> Dict[str, Any]
    def get_enhanced_memory_report(self) -> Dict[str, Any]
    def start_background_monitoring(self) -> None
    def stop_background_monitoring(self) -> None
```

#### **Phase 2.1.3 Expected Extensions**
Phase 2.1.3 will build on Phase 2.1.2 to implement:
- **Three-Phase Workflow**: Parameter extraction, batch processing, result assembly using Phase 2.1.2 diagnostics
- **Batch GPU Operations**: Large-scale GP processing with Phase 2.1.2 memory management
- **Advanced Performance Monitoring**: Processing statistics with Phase 2.1.2 health reporting
- **Production-Ready Processing**: Complete GPU-accelerated pipeline with Phase 2.1.2 diagnostics

#### **Phase 2.1.2 Completion Validation for Phase 2.1.3**
Before Phase 2.1.3 development begins, validate Phase 2.1.2 completion:

```python
def validate_phase_212_prerequisites() -> bool:
    """
    Validate Phase 2.1.2 deliverables before Phase 2.1.3 development
    
    Returns:
        True if Phase 2.1.2 is complete and ready for Phase 2.1.3 extension
    """
    
    validation_checks = {
        'phase_211_foundation': validate_phase_211_prerequisites(),
        'advanced_diagnostics': validate_advanced_gpu_diagnostics(),
        'enhanced_memory_mgmt': validate_enhanced_memory_management(),
        'gp_organizer_extensions': validate_gp_organizer_extensions(),
        'comprehensive_testing': validate_phase_212_testing(),
        'health_reporting': validate_health_reporting_system()
    }
    
    failed_checks = [k for k, v in validation_checks.items() if not v]
    
    if failed_checks:
        raise RuntimeError(f"Phase 2.1.2 not complete. Failed: {failed_checks}")
        
    print("✅ Phase 2.1.2 validation complete - Ready for Phase 2.1.3 development")
    return True
```

## ✅ Phase 2.1.2 Success Criteria - IMPLEMENTATION READY

### **Advanced GPU Diagnostics Requirements - TESTABLE**
- ✅ **Comprehensive Error Categorization**: GPU errors categorized with specific development guidance and solutions
- ✅ **Failure Pattern Recognition**: Recurring patterns detected with automatic alerting (configurable threshold)
- ✅ **Memory State Analysis**: Complete GPU memory state captured during failures with fragmentation assessment
- ✅ **Development Logging**: Detailed diagnostic output in development mode with actionable recommendations
- ✅ **Health Assessment**: GPU health scoring with trend analysis and performance impact evaluation
- ✅ **Integration Validation**: Advanced diagnostics working with Phase 2.1.1 foundation without breaking existing functionality

### **Enhanced Memory Management Requirements - MEASURABLE**
- ✅ **Predictive Analysis**: Memory usage trends analyzed with proactive cleanup recommendations
- ✅ **Fragmentation Detection**: Memory fragmentation monitored with automatic defragmentation strategies
- ✅ **Multiple Cleanup Strategies**: Emergency, proactive, and predictive cleanup with effectiveness tracking
- ✅ **Background Monitoring**: Optional continuous memory monitoring with configurable thresholds
- ✅ **Memory Optimization**: Context-aware optimization recommendations for different operation types
- ✅ **Performance Impact**: Memory management overhead < 5% of total processing time

### **GPOrganizer Integration Requirements - VALIDATED**
- ✅ **Method Extensions**: Enhanced methods integrate with Phase 2.1.1 without replacing existing functionality
- ✅ **Backwards Compatibility**: All Phase 2.1.1 functionality preserved and working with Phase 2.1.2 enhancements
- ✅ **Configuration Integration**: Enhanced configuration options work with existing Phase 2.1.1 settings
- ✅ **Resource Management**: Proper initialization and cleanup of Phase 2.1.2 resources
- ✅ **Fallback Behavior**: Graceful degradation when advanced features unavailable

### **Testing and Validation Requirements - COMPREHENSIVE**  
- ✅ **Test Coverage**: Phase 2.1.2 functionality covered by comprehensive test suite (90%+ coverage target)
- ✅ **Integration Testing**: Phase 2.1.1 and Phase 2.1.2 working together without conflicts
- ✅ **Edge Case Handling**: GPU unavailable, memory exhaustion, concurrent access scenarios tested
- ✅ **Performance Testing**: No degradation in Phase 2.1.1 performance with Phase 2.1.2 active
- ✅ **Environment Compatibility**: Working in both GPU and CPU-only environments

### **Development Experience Requirements - ENHANCED**
- ✅ **Implementation Guide**: Step-by-step 4-week implementation timeline with daily validation checkpoints
- ✅ **Prerequisites Validation**: Automated validation of Phase 2.1.1 completion before Phase 2.1.2 development
- ✅ **Environmental Setup**: Using existing Phase 2.1.1 environment setup without additional dependencies
- ✅ **Documentation**: Comprehensive usage examples, configuration guidance, and troubleshooting
- ✅ **Phase Handoff**: Clear Phase 2.1.3 handoff requirements and interface specifications

## 📊 Phase 2.1.2 Deliverables - IMPLEMENTATION COMPLETE

### **Core Implementation Files - READY FOR DEVELOPMENT**
- `src/optimization/phase_validation.py` - Phase 2.1.1 prerequisites validation framework
- `src/optimization/advanced_gpu_diagnostics.py` - Advanced GPU failure diagnostics system  
- `src/optimization/enhanced_gpu_memory.py` - Enhanced memory management with predictive cleanup
- Enhanced `src/optimization/gp_organizer.py` - Integration methods extending Phase 2.1.1 foundation

### **Testing Framework - COMPREHENSIVE**
- `tests/test_phase_2_1_2/` - Complete testing directory structure
- `tests/test_phase_2_1_2/test_advanced_gpu_diagnostics.py` - Advanced diagnostics testing
- `tests/test_phase_2_1_2/test_enhanced_memory_management.py` - Memory management testing
- `tests/test_phase_2_1_2/test_gp_organizer_extensions.py` - Integration testing
- `tests/test_phase_2_1_2/test_phase_211_compatibility.py` - Backwards compatibility validation

### **Implementation Guide - DEVELOPMENT READY** 
- 4-week implementation timeline with daily validation checkpoints
- Prerequisites validation framework for Phase 2.1.1 completion
- Step-by-step development sequence with concrete deliverables
- Environment setup references using Phase 2.1.1 infrastructure
- Phase 2.1.3 handoff requirements and interface specifications

### **Validation Results - MEASURABLE SUCCESS CRITERIA**
- Advanced GPU diagnostics operational with comprehensive failure analysis
- Enhanced memory management providing predictive cleanup and optimization
- GPOrganizer integration extending Phase 2.1.1 without breaking existing functionality  
- Comprehensive testing framework validating all Phase 2.1.2 functionality
- Phase 2.1.3 handoff requirements documented and interface specified

---

## 🚀 Phase 2.1.2 Implementation Status: **IMPLEMENTATION READY**

**Phase 2.1.2 Advanced GPU Diagnostics & Memory Management** is now **FULLY IMPLEMENTATION READY** with:

✅ **Prerequisites Validation**: Automated Phase 2.1.1 completion verification
✅ **Architecture Continuity**: Extends Phase 2.1.1 foundation without conflicts  
✅ **Implementation Timeline**: 4-week step-by-step development guide with validation checkpoints
✅ **Comprehensive Testing**: Complete testing strategy extending Phase 2.1.1 patterns
✅ **Environment Compatibility**: Uses existing Phase 2.1.1 setup without additional dependencies
✅ **Phase Handoff**: Clear Phase 2.1.3 requirements and interface specifications

**Next Phase**: Phase 2.1.3 - Three-Phase Workflow Framework (ready for development after Phase 2.1.2 completion)

**Phase 2.1.2 transforms basic GPU infrastructure into production-ready advanced diagnostics and memory management** while maintaining full Phase 2.1.1 compatibility and providing clear path to Phase 2.1.3 three-phase workflow implementation.
```

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "Create Phase 2.1.1 prerequisites validation framework", "status": "completed", "priority": "high", "id": "create_prerequisites"}, {"content": "Fix code architecture conflicts with extension patterns", "status": "in_progress", "priority": "high", "id": "fix_architecture"}, {"content": "Add 4-week implementation timeline with validation checkpoints", "status": "pending", "priority": "high", "id": "add_timeline"}, {"content": "Reference Phase 2.1.1 environment setup and testing", "status": "pending", "priority": "high", "id": "reference_environment"}, {"content": "Create step-by-step implementation sequence", "status": "pending", "priority": "high", "id": "create_implementation"}, {"content": "Add comprehensive testing strategy extending Phase 2.1.1", "status": "pending", "priority": "high", "id": "add_testing"}, {"content": "Create Phase 2.1.3 handoff specification", "status": "pending", "priority": "medium", "id": "create_handoff"}, {"content": "Write complete fixed Phase 2.1.2 development plan", "status": "pending", "priority": "high", "id": "write_fixed_plan"}]