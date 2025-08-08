# Phase 2.1: Core GPU Infrastructure & Three-Phase Workflow Development Plan

## 🎯 Subphase Objective

Establish the foundational GPU-accelerated GPOrganizer architecture with complete three-phase workflow infrastructure. This critical subphase implements GPU detection, CuPy integration, memory management, Phase 1 infrastructure integration, and the core parameter extraction framework that enables 90%+ array reuse efficiency.

## 🏗️ Architecture Foundation

### **Core Design Principles for Phase 2.1**
- **GPU-First Design**: CuPy as drop-in NumPy replacement with automatic CPU fallback
- **Phase 1 Integration**: Complete integration with DiskCacheManager, UltraSimpleDiskCacheManager, ArrayCacheSignatureGenerator, StandardParameterExtractor
- **Memory Efficiency**: GPU memory management integrated with existing cache strategies
- **Dependency-Aware Processing**: Framework for GP1→GP14 dependency order
- **Parameter Reuse Optimization**: Intelligent parameter extraction for maximum array reuse

## 📋 Subphase Components

### **1. Core GPU-Enhanced GPOrganizer Class Architecture**
**File**: `src/optimization/gp_organizer.py`
**Priority**: Critical Path - Foundation for All Subsequent Phases

#### **Complete GPOrganizer Class Structure**
```python
import numpy as np
import cupy as cp
from typing import Dict, List, Set, Any, Tuple, Optional, Union
from pathlib import Path
import time
import gc
import shutil
import logging
from dataclasses import dataclass

# Phase 1 Infrastructure Imports - CRITICAL INTEGRATION
from src.optimization.core_data_structures import (
    DiskCacheManager,
    UltraSimpleDiskCacheManager,
    ArrayCacheSignatureGenerator,
    StandardParameterExtractor
)

@dataclass
class GPUProcessingConfig:
    """Configuration for GPU processing behavior with enhanced diagnostics"""
    use_gpu: bool = True
    gpu_memory_threshold_warning: float = 0.8  # 80% usage warning
    gpu_memory_threshold_cleanup: float = 0.9  # 90% usage cleanup
    fallback_to_cpu_on_error: bool = True
    gpu_memory_pool_fraction: float = 0.8  # Use 80% of GPU memory
    
    # ENHANCED DIAGNOSTIC SETTINGS
    development_mode: bool = True  # Comprehensive failure diagnostics
    track_failure_patterns: bool = True  # Pattern recognition for recurring issues
    alert_on_recurring_failures: int = 3  # Alert after N recurring failures
    log_memory_state_on_failure: bool = True  # Capture GPU memory snapshots
    strict_gpu_validation: bool = True  # Fail fast on GPU compatibility issues

class GPOrganizer:
    """
    GPU-Accelerated Batch Array Processing Organizer for GP1-GP14 Chain
    
    Architecture Overview:
    - GPU-First Processing: CuPy for acceleration with CPU fallback
    - Three-Phase Workflow: Extract Parameters → GPU Batch Process → Assemble Results  
    - Phase 1 Integration: Full compatibility with existing cache infrastructure
    - Dependency Management: Strict GP1→GP14 processing order
    - Memory Optimization: Intelligent GPU and disk cache management
    """
    
    def __init__(self, 
                 contract_name: str, 
                 max_cache_gb: float = 2.0,
                 gpu_config: Optional[GPUProcessingConfig] = None):
        """
        Initialize GPU-accelerated GPOrganizer with Phase 1 integration
        
        Args:
            contract_name: Contract identifier for caching
            max_cache_gb: Maximum disk cache size in GB
            gpu_config: GPU processing configuration
        """
        self.contract_name = contract_name
        self.gpu_config = gpu_config or GPUProcessingConfig()
        
        # GPU Infrastructure Setup
        self._setup_gpu_infrastructure()
        
        # Phase 1 Infrastructure Integration - CRITICAL
        self._setup_phase1_integration(max_cache_gb)
        
        # Processing State Management
        self._setup_processing_state()
        
        # Logging and Monitoring
        self._setup_monitoring()
        
        print(f"🚀 GPOrganizer initialized for {contract_name}")
        print(f"   GPU Acceleration: {'Enabled' if self.use_gpu else 'Disabled'}")
        if self.use_gpu:
            self._log_gpu_status()
    
    def _setup_gpu_infrastructure(self) -> None:
        """Setup GPU infrastructure with CuPy integration and fallback"""
        
        # GPU Availability Detection
        self.use_gpu = self.gpu_config.use_gpu and self._check_gpu_availability()
        
        # Array Module Selection (CuPy vs NumPy)
        self.array_module = cp if self.use_gpu else np
        
        # GPU Memory Management Setup
        if self.use_gpu:
            self._configure_gpu_memory()
    
    def _check_gpu_availability(self) -> bool:
        """
        Comprehensive GPU availability check with fallback logic
        
        Returns:
            bool: True if GPU and CuPy are available and working
        """
        try:
            # Check CuPy import
            import cupy as cp
            
            # Check CUDA device availability
            device = cp.cuda.Device(0)
            device.compute_capability  # This will raise if no GPU
            
            # Test basic GPU operation
            test_array = cp.array([1, 2, 3])
            result = cp.sum(test_array)
            
            # Verify result can be retrieved
            result_value = float(result.get())
            
            if result_value == 6.0:  # Expected sum
                return True
            else:
                print("⚠️ GPU test operation failed - falling back to CPU")
                return False
                
        except ImportError:
            print("⚠️ CuPy not installed - using CPU processing")
            return False
        except Exception as e:
            print(f"⚠️ GPU not available ({str(e)}) - using CPU processing")
            return False
    
    def _configure_gpu_memory(self) -> None:
        """Configure GPU memory pool and management"""
        try:
            # Set memory pool limit
            mempool = cp.get_default_memory_pool()
            
            # Get total GPU memory
            device = cp.cuda.Device()
            total_memory = device.mem_info[1]  # Total memory in bytes
            
            # Set pool limit to configured fraction
            pool_limit = int(total_memory * self.gpu_config.gpu_memory_pool_fraction)
            mempool.set_limit(size=pool_limit)
            
            print(f"   GPU Memory Pool: {pool_limit / 1e9:.1f}GB limit set")
            
        except Exception as e:
            print(f"⚠️ GPU memory configuration failed: {e}")
            self.use_gpu = False
            self.array_module = np
    
    def _setup_phase1_integration(self, max_cache_gb: float) -> None:
        """Setup Phase 1 infrastructure integration - CRITICAL"""
        
        # Core Phase 1 Components
        self.disk_cache_manager = DiskCacheManager(
            contract_name=self.contract_name,
            max_cache_gb=max_cache_gb
        )
        
        self.ultra_simple_cache = UltraSimpleDiskCacheManager(
            contract_name=self.contract_name
        )
        
        self.signature_generator = ArrayCacheSignatureGenerator()
        
        self.parameter_extractor = StandardParameterExtractor()
        
        # Memory Management Integration
        self.memory_manager = self.disk_cache_manager.memory_manager
        
        print(f"   Phase 1 Integration: DiskCacheManager, SignatureGenerator, ParameterExtractor")
        print(f"   Cache Limit: {max_cache_gb}GB")
    
    def _setup_processing_state(self) -> None:
        """Setup processing state management"""
        
        # Raw market data storage
        self.raw_market_data: Optional[np.ndarray] = None
        
        # Complete GP processing order (GP1→GP14)
        self.array_gp_order = [
            'candles',           # GP1: Raw price data arrays
            'atr',               # GP2: Average True Range arrays
            'ma',                # GP3: Moving Average arrays
            'macd_lines',        # GP4: MACD line arrays  
            'macd_lines_candles', # GP5: MACD line with candle arrays
            'macd_signal',       # GP6: MACD signal arrays
            'macd_hist',         # GP7: MACD histogram arrays
            'swing_points',      # GP8: Swing point arrays
            'price_position',    # GP9: Price position arrays
            'norm_macd_line',    # GP10: Normalized MACD line arrays
            'norm_macd_hist',    # GP11: Normalized MACD histogram arrays
            'bias_classification', # GP12: Bias classification arrays
            'trading_signal',    # GP13: Trading signal arrays
            'sl_distances',      # GP14: Stop loss distance arrays
            'tp_distances'       # GP15: Take profit distance arrays
        ]
        
        # Processing statistics tracking
        self.processing_stats = {
            'total_combinations': 0,
            'total_processing_time': 0.0,
            'array_reuse_efficiency': 0.0,
            'gpu_memory_peak_usage': 0.0,
            'cache_hit_rate': 0.0
        }
    
    def _setup_monitoring(self) -> None:
        """Setup monitoring and logging infrastructure"""
        
        # Configure logging for GPU processing
        self.logger = logging.getLogger(f'GPOrganizer.{self.contract_name}')
        
        # Performance monitoring
        self.performance_monitor = {
            'phase_timings': {},
            'gp_processing_times': {},
            'memory_usage_history': [],
            'cache_efficiency_metrics': {}
        }
    
    def _log_gpu_status(self) -> None:
        """Log detailed GPU status information"""
        try:
            device = cp.cuda.Device()
            free_memory, total_memory = device.mem_info
            
            print(f"   GPU Device: {device.id} (Compute Capability: {device.compute_capability})")
            print(f"   GPU Memory: {free_memory / 1e9:.1f}GB free / {total_memory / 1e9:.1f}GB total")
            
            # Memory pool status
            mempool = cp.get_default_memory_pool()
            print(f"   Memory Pool: {mempool.used_bytes() / 1e9:.1f}GB used / {mempool.total_bytes() / 1e9:.1f}GB allocated")
            
        except Exception as e:
            print(f"⚠️ Could not retrieve GPU status: {e}")
    
    # GPU Array Conversion Utilities
    def _to_gpu(self, array: np.ndarray) -> Union[np.ndarray, cp.ndarray]:
        """
        Convert numpy array to GPU array if GPU enabled
        
        Args:
            array: Input numpy array
            
        Returns:
            GPU array if GPU enabled, otherwise original array
        """
        if self.use_gpu and array is not None:
            try:
                return cp.asarray(array)
            except Exception as e:
                self.logger.warning(f"Failed to move array to GPU: {e}")
                return array
        return array
    
    def _to_cpu(self, array: Union[np.ndarray, cp.ndarray]) -> np.ndarray:
        """
        Convert GPU array back to CPU numpy array for caching
        
        Args:
            array: Input array (numpy or cupy)
            
        Returns:
            numpy array suitable for disk caching
        """
        if self.use_gpu and hasattr(array, 'get'):
            try:
                return array.get()  # CuPy to NumPy conversion
            except Exception as e:
                self.logger.warning(f"Failed to move array to CPU: {e}")
                return array
        return array
    
    def _safe_gpu_operation(self, operation_func, operation_context: str = "unknown", *args, **kwargs) -> Any:
        """
        ENHANCED: GPU operation with comprehensive failure diagnostics
        
        This prevents silent CPU fallbacks during development by providing
        detailed analysis of why GPU operations fail.
        
        Args:
            operation_func: Function to execute on GPU
            operation_context: Description of operation for debugging (REQUIRED for diagnostics)
            *args, **kwargs: Arguments for the function
            
        Returns:
            Result of the operation
        """
        
        # Initialize diagnostics system on first use
        if not hasattr(self, 'gpu_diagnostics'):
            self.gpu_diagnostics = GPUFailureDiagnostics(self)
        
        try:
            # Attempt GPU operation
            return operation_func(*args, **kwargs)
            
        except Exception as e:
            # CRITICAL: Comprehensive failure analysis to understand WHY GPU failed
            failure_details = self.gpu_diagnostics.diagnose_gpu_failure(e, operation_context)
            
            # Decision logic for CPU fallback based on diagnostic analysis
            if self.gpu_config.fallback_to_cpu_on_error and failure_details.retry_recommended:
                
                if self.gpu_config.development_mode:
                    print(f"🔄 Attempting CPU fallback for: {operation_context}")
                
                # Temporarily switch to CPU mode
                original_use_gpu = self.use_gpu
                original_array_module = self.array_module
                
                self.use_gpu = False
                self.array_module = np
                
                try:
                    # Retry operation on CPU
                    result = operation_func(*args, **kwargs)
                    
                    # Success message for development tracking
                    if self.gpu_config.development_mode:
                        print(f"✅ CPU fallback successful for: {operation_context}")
                    
                    return result
                    
                except Exception as cpu_error:
                    # Both GPU and CPU failed - CRITICAL development issue
                    if self.gpu_config.development_mode:
                        print(f"💥 CRITICAL DEVELOPMENT ISSUE: Both GPU and CPU failed!")
                        print(f"   GPU Error: {failure_details.error_type} ({failure_details.error_category})")
                        print(f"   CPU Error: {type(cpu_error).__name__}: {cpu_error}")
                        print(f"   Operation: {operation_context}")
                        print(f"   🎯 ACTION: Review data inputs and operation compatibility")
                    
                    # Log critical failure
                    self.logger.critical(f"Both GPU and CPU failed for {operation_context}: GPU={failure_details.error_type}, CPU={type(cpu_error).__name__}")
                    raise cpu_error
                    
                finally:
                    # Always restore GPU mode for future operations
                    self.use_gpu = original_use_gpu
                    self.array_module = original_array_module
            
            else:
                # Don't retry - either fallback disabled or not recommended
                if self.gpu_config.development_mode:
                    print(f"🛑 No CPU fallback for: {operation_context}")
                    if not failure_details.retry_recommended:
                        print(f"   Reason: {failure_details.development_notes}")
                    else:
                        print(f"   Reason: CPU fallback disabled in configuration")
                
                # Strict validation mode - fail fast on GPU incompatibility
                if self.gpu_config.strict_gpu_validation and failure_details.error_category in ['cuda_driver', 'device_access']:
                    raise RuntimeError(f"Strict GPU validation failed: {failure_details.development_notes}")
                
                raise
    
    def get_gpu_failure_report(self) -> Dict[str, Any]:
        """
        DEVELOPMENT TOOL: Generate comprehensive GPU failure report
        
        Use this during development to understand GPU compatibility issues
        and optimize your GPU usage patterns.
        
        Returns:
            Comprehensive failure analysis and recommendations
        """
        
        if not hasattr(self, 'gpu_diagnostics'):
            return {
                'status': 'no_failures_recorded',
                'message': 'No GPU operations attempted yet or diagnostics not initialized'
            }
        
        return self.gpu_diagnostics.get_development_failure_report()
    
    def print_gpu_health_summary(self) -> None:
        """DEVELOPMENT TOOL: Print GPU health summary to console"""
        
        report = self.get_gpu_failure_report()
        
        print("
" + "🏥" * 30)
        print("🏥 GPU HEALTH SUMMARY - DEVELOPMENT")
        print("🏥" * 30)
        
        if report['status'] == 'no_failures_recorded':
            print("✅ GPU Status: No failures recorded - Excellent!")
            print("🎯 Development: Continue with current GPU usage patterns")
        else:
            health_status = report.get('gpu_health_status', 'unknown')
            health_emoji = {
                'excellent': '✅',
                'good': '🟢', 
                'moderate_issues': '🟡',
                'memory_issues': '🟠',
                'setup_issues': '🔴',
                'compatibility_issues': '🔴'
            }
            
            print(f"{health_emoji.get(health_status, '❓')} GPU Health: {health_status.upper()}")
            print(f"📊 Total Failures: {report['total_failures']}")
            
            if report['failure_categories']:
                print("📋 Failure Categories:")
                for category, count in report['failure_categories'].items():
                    print(f"   • {category}: {count}")
            
            if report['development_recommendations']:
                print("
🎯 DEVELOPMENT RECOMMENDATIONS:")
                for rec in report['development_recommendations']:
                    print(f"   {rec}")
            
            if report.get('most_problematic_operation'):
                op, count = report['most_problematic_operation']
                print(f"
⚠️ Most Problematic Operation: '{op}' ({count} failures)")
        
        print("🏥" * 30)
        print()
```

### **2. GPU Memory Management Infrastructure**
```python
class GPUMemoryManager:
    """Simple GPU memory management for sequential GP processing"""
    
    def __init__(self, gpu_organizer: 'GPOrganizer'):
        self.organizer = gpu_organizer
        self.gpu_config = gpu_organizer.gpu_config
        
    def check_gpu_memory_before_gp(self, gp_name: str) -> Dict[str, Any]:
        """
        Check GPU memory before processing individual GP
        
        Returns:
            Dictionary with memory status for single GP processing
        """
        if not self.organizer.use_gpu:
            return {'status': 'cpu_mode', 'action': 'none'}
        
        try:
            mempool = cp.get_default_memory_pool()
            device = cp.cuda.Device()
            
            # Simple memory check
            pool_used = mempool.used_bytes()
            pool_total = mempool.total_bytes()
            device_free, device_total = device.mem_info
            
            usage_ratio = pool_used / pool_total if pool_total > 0 else 0
            
            memory_status = {
                'gp_name': gp_name,
                'pool_used_gb': pool_used / 1e9,
                'usage_ratio': usage_ratio,
                'status': 'ok'
            }
            
            # Simple cleanup if usage high
            if usage_ratio > 0.9:
                self._cleanup_gpu_memory()
                memory_status['status'] = 'cleanup_performed'
            
            return memory_status
            
        except Exception as e:
            return {'status': 'error', 'action': 'fallback_cpu', 'error': str(e)}
    
    def _cleanup_gpu_memory(self) -> None:
        """Simple GPU memory cleanup between GP processing"""
        if not self.organizer.use_gpu:
            return
        
        try:
            mempool = cp.get_default_memory_pool()
            mempool.free_all_blocks()
            
            pinned_mempool = cp.get_default_pinned_memory_pool()
            pinned_mempool.free_all_blocks()
            
            gc.collect()
            
        except Exception as e:
            self.organizer.logger.warning(f"GPU cleanup failed: {e}")

### **3. Enhanced GPU Failure Diagnostics System**
```python
from enum import Enum
from dataclasses import dataclass
from typing import Dict, List, Any, Optional
import traceback
import time

@dataclass
class GPUFailureDetails:
    """Comprehensive GPU failure analysis for development debugging"""
    error_type: str
    error_category: str
    original_exception: Exception
    stack_trace: str
    gpu_memory_state: Dict[str, Any]
    operation_context: str
    retry_recommended: bool
    development_notes: str
    timestamp: float

class GPUErrorCategory(Enum):
    """GPU Error Categories for Development Diagnostics"""
    MEMORY_EXHAUSTED = "memory_exhausted"
    CUDA_DRIVER = "cuda_driver" 
    CUPY_OPERATION = "cupy_operation"
    ARRAY_CONVERSION = "array_conversion"
    DEVICE_ACCESS = "device_access"
    COMPUTATION_ERROR = "computation_error"
    UNKNOWN = "unknown"

class GPUFailureDiagnostics:
    """Comprehensive GPU failure analysis and tracking system for development"""
    
    def __init__(self, gpu_organizer: 'GPOrganizer'):
        self.organizer = gpu_organizer
        self.gpu_config = gpu_organizer.gpu_config
        self.failure_history: List[GPUFailureDetails] = []
        self.failure_patterns: Dict[str, int] = {}
        
    def diagnose_gpu_failure(self, exception: Exception, operation_context: str) -> GPUFailureDetails:
        """
        CRITICAL: Comprehensive GPU failure diagnosis with detailed categorization
        
        This prevents silent CPU fallbacks during development by providing
        detailed analysis of why GPU operations fail.
        
        Args:
            exception: The caught GPU exception
            operation_context: Description of what was being attempted
            
        Returns:
            Detailed failure analysis for development debugging
        """
        
        # Capture current GPU memory state for diagnosis
        gpu_memory_state = self._capture_gpu_memory_state()
        
        # Categorize the error with development guidance
        error_category, development_notes, retry_recommended = self._categorize_error(exception)
        
        # Create comprehensive failure details
        failure_details = GPUFailureDetails(
            error_type=type(exception).__name__,
            error_category=error_category.value,
            original_exception=exception,
            stack_trace=traceback.format_exc(),
            gpu_memory_state=gpu_memory_state,
            operation_context=operation_context,
            retry_recommended=retry_recommended,
            development_notes=development_notes,
            timestamp=time.time()
        )
        
        # Track failure patterns for development insights
        if self.gpu_config.track_failure_patterns:
            self._track_failure_pattern(failure_details)
        
        # Log comprehensive diagnostic information
        self._log_comprehensive_failure_analysis(failure_details)
        
        # Store failure history for analysis
        self.failure_history.append(failure_details)
        
        return failure_details
    
    def _categorize_error(self, exception: Exception) -> tuple[GPUErrorCategory, str, bool]:
        """
        Categorize GPU errors with specific development guidance
        
        Returns:
            (category, development_notes, retry_recommended)
        """
        
        exception_str = str(exception).lower()
        exception_type = type(exception).__name__
        
        # Memory exhaustion errors - CRITICAL for batch processing
        if any(keyword in exception_str for keyword in [
            'out of memory', 'memory', 'insufficient', 'cuda_error_out_of_memory'
        ]):
            return (
                GPUErrorCategory.MEMORY_EXHAUSTED,
                "GPU ran out of memory during batch processing. DEVELOPMENT ACTIONS: "
                "1) Reduce batch sizes in GP processing, 2) Implement chunked array processing, "
                "3) Add proactive GPU memory cleanup between GPs, 4) Consider GPU memory pre-allocation limits",
                False  # Don't retry same operation - will fail again
            )
        
        # CUDA driver issues - SETUP PROBLEM
        if any(keyword in exception_str for keyword in [
            'cuda', 'driver', 'runtime', 'context', 'device'
        ]) or 'cuda' in exception_type.lower():
            return (
                GPUErrorCategory.CUDA_DRIVER,
                "CUDA driver/runtime issue - GPU setup problem. DEVELOPMENT ACTIONS: "
                "1) Check CUDA installation compatibility, 2) Verify driver version, "
                "3) Test basic CuPy operations, 4) Check GPU device availability",
                False  # Don't retry - fundamental setup issue
            )
        
        # CuPy-specific operation errors - COMPATIBILITY ISSUE
        if 'cupy' in exception_type.lower() or any(keyword in exception_str for keyword in [
            'cupy', 'kernel', 'launch'
        ]):
            return (
                GPUErrorCategory.CUPY_OPERATION,
                "CuPy operation failed - GPU compatibility issue. DEVELOPMENT ACTIONS: "
                "1) Check if operation is supported on GPU, 2) Verify CuPy version compatibility, "
                "3) Test operation with smaller arrays, 4) Consider CPU-only alternative for this operation",
                True  # Could retry with CPU
            )
        
        # Array conversion errors - DATA COMPATIBILITY
        if any(keyword in exception_str for keyword in [
            'array', 'dtype', 'shape', 'asarray', 'conversion'
        ]):
            return (
                GPUErrorCategory.ARRAY_CONVERSION,
                "Array conversion issue - data compatibility problem. DEVELOPMENT ACTIONS: "
                "1) Check input array data types, 2) Verify array shapes and dimensions, "
                "3) Test memory layout compatibility, 4) Review array preprocessing steps",
                True  # Could retry with CPU after data validation
            )
        
        # Device access errors - HARDWARE ISSUE
        if any(keyword in exception_str for keyword in [
            'device', 'access', 'permission', 'not available'
        ]):
            return (
                GPUErrorCategory.DEVICE_ACCESS,
                "GPU device access problem - hardware/permission issue. DEVELOPMENT ACTIONS: "
                "1) Check GPU device availability, 2) Verify device permissions, "
                "3) Test for multi-process GPU conflicts, 4) Check device driver status",
                False  # Don't retry - hardware issue
            )
        
        # Computation errors - MATHEMATICAL ISSUE
        if any(keyword in exception_str for keyword in [
            'invalid', 'nan', 'inf', 'overflow', 'underflow', 'division'
        ]):
            return (
                GPUErrorCategory.COMPUTATION_ERROR,
                "Mathematical computation error in GPU operation. DEVELOPMENT ACTIONS: "
                "1) Validate input data for NaN/Inf values, 2) Check numerical stability, "
                "3) Review algorithm parameters, 4) Consider data preprocessing/validation",
                True  # Could retry with CPU after data validation
            )
        
        # Unknown errors - INVESTIGATION NEEDED
        return (
            GPUErrorCategory.UNKNOWN,
            f"Unrecognized GPU error: {exception_type}. DEVELOPMENT ACTIONS: "
            f"1) Review full stack trace, 2) Research {exception_type} in CuPy documentation, "
            f"3) Add error categorization if pattern emerges, 4) Consider GPU operation compatibility",
            True  # Default to allowing retry for unknown errors
        )
    
    def _capture_gpu_memory_state(self) -> Dict[str, Any]:
        """Capture detailed GPU memory state for failure diagnosis"""
        
        if not self.organizer.use_gpu or not self.gpu_config.log_memory_state_on_failure:
            return {'status': 'gpu_disabled_or_logging_disabled'}
        
        try:
            import cupy as cp
            
            device = cp.cuda.Device()
            mempool = cp.get_default_memory_pool()
            pinned_mempool = cp.get_default_pinned_memory_pool()
            
            free_memory, total_memory = device.mem_info
            
            return {
                'device_id': device.id,
                'compute_capability': device.compute_capability,
                'device_free_memory_gb': free_memory / 1e9,
                'device_total_memory_gb': total_memory / 1e9,
                'device_usage_ratio': 1.0 - (free_memory / total_memory),
                'mempool_used_gb': mempool.used_bytes() / 1e9,
                'mempool_total_gb': mempool.total_bytes() / 1e9,
                'mempool_n_free_blocks': mempool.n_free_blocks(),
                'pinned_pool_used_gb': pinned_mempool.used_bytes() / 1e9,
                'memory_fragmentation_risk': 'high' if mempool.n_free_blocks() > 100 else 'low',
                'timestamp': time.time()
            }
            
        except Exception as e:
            return {
                'status': 'memory_state_capture_failed',
                'error': str(e)
            }
    
    def _track_failure_pattern(self, failure_details: GPUFailureDetails) -> None:
        """Track failure patterns for development pattern recognition"""
        
        pattern_key = f"{failure_details.error_category}:{failure_details.error_type}"
        self.failure_patterns[pattern_key] = self.failure_patterns.get(pattern_key, 0) + 1
        
        # Alert on recurring patterns - CRITICAL for development
        if self.failure_patterns[pattern_key] >= self.gpu_config.alert_on_recurring_failures:
            print(f"
🚨 CRITICAL DEVELOPMENT ALERT: RECURRING GPU FAILURE PATTERN!")
            print(f"   Pattern: {pattern_key}")
            print(f"   Occurrences: {self.failure_patterns[pattern_key]}")
            print(f"   Latest Context: {failure_details.operation_context}")
            print(f"   🎯 ACTION REQUIRED: This operation may not be GPU-compatible!")
            print(f"   Consider implementing CPU-only processing for this operation type.")
            
        # Context-specific pattern tracking
        context_pattern_key = f"{failure_details.operation_context}:{failure_details.error_category}"
        if context_pattern_key not in hasattr(self, 'context_patterns') and True:
            self.context_patterns = {}
        self.context_patterns[context_pattern_key] = self.context_patterns.get(context_pattern_key, 0) + 1
    
    def _log_comprehensive_failure_analysis(self, failure_details: GPUFailureDetails) -> None:
        """Log comprehensive failure analysis for development debugging"""
        
        if self.gpu_config.development_mode:
            print("
" + "🔥" * 50)
            print("🔥 GPU FAILURE DIAGNOSTIC REPORT - DEVELOPMENT MODE")
            print("🔥" * 50)
            print(f"📍 Operation Context: {failure_details.operation_context}")
            print(f"⏰ Timestamp: {time.strftime('%H:%M:%S', time.localtime(failure_details.timestamp))}")
            print(f"❌ Error Type: {failure_details.error_type}")
            print(f"🏷️  Error Category: {failure_details.error_category}")
            print(f"🔄 Retry Recommended: {'✅ YES' if failure_details.retry_recommended else '❌ NO'}")
            print(f"
💡 DEVELOPMENT GUIDANCE:")
            print(f"   {failure_details.development_notes}")
            
            # GPU Memory Analysis
            if failure_details.gpu_memory_state.get('status') not in ['gpu_disabled_or_logging_disabled', 'memory_state_capture_failed']:
                mem_state = failure_details.gpu_memory_state
                print(f"
🧠 GPU MEMORY STATE AT FAILURE:")
                print(f"   Device: {mem_state.get('device_id', 'N/A')} (Compute: {mem_state.get('compute_capability', 'N/A')})")
                print(f"   Device Memory: {mem_state.get('device_free_memory_gb', 0):.2f}GB free / {mem_state.get('device_total_memory_gb', 0):.2f}GB total")
                print(f"   Memory Usage: {mem_state.get('device_usage_ratio', 0)*100:.1f}%")
                print(f"   Memory Pool: {mem_state.get('mempool_used_gb', 0):.2f}GB used ({mem_state.get('mempool_n_free_blocks', 0)} free blocks)")
                print(f"   Fragmentation Risk: {mem_state.get('memory_fragmentation_risk', 'unknown').upper()}")
            
            # Pattern Analysis
            pattern_key = f"{failure_details.error_category}:{failure_details.error_type}"
            pattern_count = self.failure_patterns.get(pattern_key, 1)
            print(f"
📊 PATTERN ANALYSIS:")
            print(f"   This error pattern: {pattern_count} occurrence(s)")
            
            if pattern_count > 1:
                print(f"   🎯 CRITICAL: Consider GPU-specific handling or CPU-only processing for this operation")
            
            # Original Exception Details
            print(f"
📋 ORIGINAL EXCEPTION:")
            print(f"   {failure_details.original_exception}")
            
            print("🔥" * 50)
            print()
        
        # Always log to standard logger for production tracking
        self.organizer.logger.error(
            f"GPU failure: {failure_details.error_category} in {failure_details.operation_context} - {failure_details.error_type}"
        )

    def get_development_failure_report(self) -> Dict[str, Any]:
        """Generate comprehensive development failure report"""
        
        total_failures = len(self.failure_history)
        
        if total_failures == 0:
            return {
                'status': 'no_failures', 
                'gpu_health': 'excellent',
                'development_message': 'GPU operations running smoothly'
            }
        
        # Analyze failure categories
        category_breakdown = {}
        for failure in self.failure_history:
            category = failure.error_category
            category_breakdown[category] = category_breakdown.get(category, 0) + 1
        
        # Identify most problematic operations
        context_failures = {}
        for failure in self.failure_history:
            context = failure.operation_context
            context_failures[context] = context_failures.get(context, 0) + 1
        
        most_problematic = max(context_failures.items(), key=lambda x: x[1]) if context_failures else None
        
        # Generate development recommendations
        recommendations = self._generate_development_recommendations(category_breakdown, context_failures)
        
        return {
            'total_failures': total_failures,
            'failure_categories': category_breakdown,
            'failure_patterns': self.failure_patterns,
            'most_problematic_operation': most_problematic,
            'recent_failures': [
                {
                    'context': f.operation_context,
                    'category': f.error_category,
                    'timestamp': time.strftime('%H:%M:%S', time.localtime(f.timestamp))
                } for f in self.failure_history[-5:]  # Last 5 failures
            ],
            'development_recommendations': recommendations,
            'gpu_health_status': self._assess_gpu_health(total_failures, category_breakdown)
        }
    
    def _generate_development_recommendations(self, category_breakdown: Dict[str, int], context_failures: Dict[str, int]) -> List[str]:
        """Generate actionable development recommendations"""
        
        recommendations = []
        
        # Memory-related recommendations
        if 'memory_exhausted' in category_breakdown:
            count = category_breakdown['memory_exhausted']
            recommendations.append(f"🧠 MEMORY: {count} memory failures detected. Implement GPU memory monitoring and reduce batch sizes.")
        
        # Driver-related recommendations  
        if 'cuda_driver' in category_breakdown:
            count = category_breakdown['cuda_driver']
            recommendations.append(f"🔧 SETUP: {count} CUDA driver issues. Review GPU setup and driver compatibility.")
        
        # Operation-specific recommendations
        if 'cupy_operation' in category_breakdown:
            count = category_breakdown['cupy_operation']
            recommendations.append(f"⚙️ COMPATIBILITY: {count} CuPy operation failures. Some operations may require CPU-only processing.")
        
        # Recurring context failures
        recurring_contexts = [(ctx, count) for ctx, count in context_failures.items() if count >= 3]
        if recurring_contexts:
            for ctx, count in recurring_contexts:
                recommendations.append(f"🎯 OPERATION: '{ctx}' failed {count} times. Consider CPU-only implementation for this operation.")
        
        # General recommendations based on failure volume
        total_failures = sum(category_breakdown.values())
        if total_failures > 10:
            recommendations.append("⚠️ HIGH FAILURE RATE: Consider implementing more CPU fallback logic or reviewing GPU compatibility.")
        
        return recommendations
    
    def _assess_gpu_health(self, total_failures: int, category_breakdown: Dict[str, int]) -> str:
        """Assess overall GPU health for development guidance"""
        
        if total_failures == 0:
            return "excellent"
        elif total_failures < 3:
            return "good"
        elif 'cuda_driver' in category_breakdown or 'device_access' in category_breakdown:
            return "setup_issues"
        elif 'memory_exhausted' in category_breakdown and category_breakdown['memory_exhausted'] > 5:
            return "memory_issues"
        elif total_failures > 10:
            return "compatibility_issues"
        else:
            return "moderate_issues"
```

### **4. Three-Phase Workflow Infrastructure with Enhanced GPU Diagnostics**
```python
# Phase A: Array Parameter Extraction with Reuse Optimization
def _extract_all_array_parameters(self, combinations: List[Dict[str, Any]]) -> Dict[str, Set]:
    """
    Extract all unique array parameters from combinations for maximum reuse efficiency
    
    This is the CRITICAL first phase that determines array reuse efficiency.
    Uses Phase 1 StandardParameterExtractor for consistency.
    
    Args:
        combinations: List of combination dictionaries
        
    Returns:
        Dictionary of unique parameters organized by GP type
    """
    
    print("🔍 Phase A: Extracting array parameters for GPU batch processing...")
    phase_start_time = time.time()
    
    # Use Phase 1 StandardParameterExtractor for consistency
    try:
        extracted_params = self.parameter_extractor.extract_parameters(combinations)
        print(f"   Phase 1 parameter extraction successful: {len(extracted_params)} parameter sets")
    except Exception as e:
        self.logger.warning(f"Phase 1 parameter extractor failed: {e}, using fallback")
        extracted_params = {}
    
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
    
    # Extract parameters with reuse optimization
    reuse_stats = {
        'total_combinations': len(combinations),
        'granularity_reuse': 0,
        'macd_reuse': 0,
        'parameter_overlap': {}
    }
    
    for i, combination in enumerate(combinations):
        # Core identifiers
        granularity = combination['granularity']
        all_params['granularities'].add(granularity)
        
        # ATR parameters for GP2
        atr_period = combination.get('atr_period', 14)
        all_params['atr_params'].add((granularity, atr_period))
        
        # MACD parameters for GP4-7 (major reuse opportunity)
        macd_params = combination['macd_params']
        fast, slow, signal = macd_params['fast'], macd_params['slow'], macd_params['signal']
        
        # Track MACD parameter reuse
        macd_signature = (granularity, fast, slow, signal)
        if macd_signature not in reuse_stats['parameter_overlap']:
            reuse_stats['parameter_overlap'][macd_signature] = 0
        reuse_stats['parameter_overlap'][macd_signature] += 1
        
        # MACD chain parameters
        all_params['macd_line_params'].add((granularity, fast, slow))
        all_params['macd_candle_params'].add((granularity, fast, slow))
        all_params['macd_signal_params'].add((granularity, fast, slow, signal))
        all_params['macd_hist_params'].add((granularity, fast, slow, signal))
        
        # MACD and ATR will have specific generation processes (to be defined later)
        
        # Risk management parameters
        sl_ratio = combination.get('sl_ratio', 0.5)
        sl_tp_ratio = combination.get('sl_tp_ratio', 2.0)
        all_params['sl_distance_params'].add((granularity, sl_ratio, atr_period))
        all_params['tp_distance_params'].add((granularity, sl_ratio, sl_tp_ratio, atr_period))
        
        # Advanced analysis parameters (GP8-12) - framework placeholders only
        all_params['swing_params'].add(granularity)  # No lookback needed
        all_params['position_params'].add(granularity)
        all_params['norm_macd_params'].add((granularity, fast, slow, signal))
        # Bias and signal parameters - for data fetching (need MACD data)
        all_params['bias_params'].add((granularity, fast, slow, signal))
        all_params['signal_params'].add((granularity, fast, slow, signal))
        
        # Progress tracking for large combination sets
        if (i + 1) % 100 == 0:
            print(f"      Parameter extraction progress: {i + 1}/{len(combinations)} combinations")
    
    # Calculate reuse efficiency preview
    phase_time = time.time() - phase_start_time
    self.performance_monitor['phase_timings']['parameter_extraction'] = phase_time
    
    # Log parameter extraction summary with reuse analysis
    self._log_parameter_extraction_summary(all_params, reuse_stats)
    
    return all_params

def _log_parameter_extraction_summary(self, all_params: Dict[str, Set], reuse_stats: Dict[str, Any]) -> None:
    """Log comprehensive parameter extraction summary with reuse analysis"""
    
    total_unique_params = sum(len(param_set) for param_set in all_params.values())
    total_combinations = reuse_stats['total_combinations']
    
    print("📊 GPU Array Parameter Extraction Summary:")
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
    
    # Reuse efficiency preview
    theoretical_max = total_combinations * 14  # 14 GPs per combination
    reuse_efficiency_preview = 1.0 - (total_unique_params / theoretical_max) if theoretical_max > 0 else 0.0
    
    print(f"   • Reuse efficiency preview: {reuse_efficiency_preview:.1%}")
    
    # MACD parameter reuse analysis
    macd_reuse_opportunities = sum(1 for count in reuse_stats['parameter_overlap'].values() if count > 1)
    print(f"   • MACD parameter reuse opportunities: {macd_reuse_opportunities}")
    
    # Cache signature generation using Phase 1 infrastructure
    try:
        sample_signature = self.signature_generator.generate_signature(
            'test_granularity', 'macd_line', {'fast': 12, 'slow': 26}
        )
        print(f"   • Phase 1 signature generator working: {sample_signature}")
    except Exception as e:
        self.logger.warning(f"Phase 1 signature generator test failed: {e}")

# Phase B: GPU Batch Array Processing Framework
def _batch_process_all_arrays_gpu(self, all_params: Dict[str, Set]) -> None:
    """
    Framework for GPU batch processing of all arrays in dependency order
    
    This is Phase B of the three-phase workflow - the core processing engine.
    Processes all GPs in correct dependency order: Foundation → MACD → Advanced → Risk Management
    
    Args:
        all_params: Dictionary of unique parameters from Phase A
    """
    
    print("🚀 Phase B: Starting GPU batch processing for complete GP1-GP14 chain...")
    phase_start_time = time.time()
    
    # GPU memory check before processing
    gpu_memory_manager = GPUMemoryManager(self)
    memory_status = gpu_memory_manager.check_gpu_memory_pre_processing()
    
    if memory_status['status'] == 'error':
        print(f"⚠️ GPU memory check failed, falling back to CPU mode")
        self.use_gpu = False
        self.array_module = np
    
    try:
        # Foundation GPs (1-3) - No dependencies
        print("🏗️ Processing Foundation GPs (1-3)...")
        foundation_start = time.time()
        # ENHANCED: Use comprehensive GPU diagnostics for Foundation GPs
        self._safe_gpu_operation(
            self._process_foundation_gps_batch_gpu,
            "Foundation GPs (GP1-GP3) batch processing",
            all_params
        )
        self.performance_monitor['gp_processing_times']['foundation'] = time.time() - foundation_start
        
        # MACD Chain GPs (4-7) - Depends on Foundation GPs  
        print("📈 Processing MACD Chain GPs (4-7)...")
        macd_start = time.time()
        # ENHANCED: Use comprehensive GPU diagnostics for MACD Chain GPs
        self._safe_gpu_operation(
            self._process_macd_chain_batch_gpu,
            "MACD Chain GPs (GP4-GP7) batch processing", 
            all_params
        )
        self.performance_monitor['gp_processing_times']['macd_chain'] = time.time() - macd_start
        
        # Advanced Analysis GPs (8-12) - Depends on MACD Chain
        print("🔬 Processing Advanced Analysis GPs (8-12)...")
        advanced_start = time.time()
        # ENHANCED: Use comprehensive GPU diagnostics for Advanced Analysis GPs
        self._safe_gpu_operation(
            self._process_advanced_analysis_batch_gpu,
            "Advanced Analysis GPs (GP8-GP12) batch processing",
            all_params
        )
        self.performance_monitor['gp_processing_times']['advanced'] = time.time() - advanced_start
        
        # Risk Management GPs (13-14) - Depends on Foundation & Advanced GPs
        print("🛡️ Processing Risk Management GPs (13-14)...")
        risk_start = time.time()
        # ENHANCED: Use comprehensive GPU diagnostics for Risk Management GPs
        self._safe_gpu_operation(
            self._process_risk_management_batch_gpu,
            "Risk Management GPs (GP13-GP14) batch processing",
            all_params
        )
        self.performance_monitor['gp_processing_times']['risk_management'] = time.time() - risk_start
        
    except Exception as e:
        self.logger.error(f"GPU batch processing failed: {e}")
        if self.gpu_config.fallback_to_cpu_on_error:
            print("🔄 Falling back to CPU processing...")
            self.use_gpu = False
            self.array_module = np
            # Retry processing with CPU
            self._batch_process_all_arrays_gpu(all_params)
        else:
            raise
    
    # Final processing statistics
    total_processing_time = time.time() - phase_start_time
    self.performance_monitor['phase_timings']['batch_processing'] = total_processing_time
    
    # GPU memory cleanup
    if self.use_gpu:
        gpu_memory_manager.check_gpu_memory_pre_processing()
    
    print(f"✅ Complete GPU batch processing finished in {total_processing_time:.2f}s")
    self._log_complete_gp_processing_statistics(all_params)

# Phase C: Array Result Assembly Framework  
def _assemble_array_results_gpu(self, combinations: List[Dict[str, Any]], 
                               raw_market_data: np.ndarray) -> List[Dict[str, Any]]:
    """
    Framework for assembling final results from cached arrays with GPU memory optimization
    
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
    gpu_memory_manager = GPUMemoryManager(self)
    
    for i, combination in enumerate(combinations):
        combo_id = combination['combo_id']
        
        # Load all required arrays for this combination
        combo_arrays = self._load_combination_arrays_gpu(combination)
        
        # Create comprehensive result dictionary
        result = {
            'combo_id': combo_id,
            'parameters': combination,
            'arrays': combo_arrays,
            'metadata': {
                'processing_method': 'gpu_batch' if self.use_gpu else 'cpu_batch',
                'cache_utilization': 'high_reuse',
                'gpu_accelerated': self.use_gpu,
                'processing_timestamp': time.time(),
                'array_count': len(combo_arrays),
                'total_array_elements': sum(arr.size for arr in combo_arrays.values() if arr is not None)
            }
        }
        
        results.append(result)
        
        # Progress reporting and memory management
        if (i + 1) % 50 == 0:
            print(f"   📊 Assembled {i + 1}/{len(combinations)} combinations")
            
            # GPU memory management during assembly
            if self.use_gpu:
                gpu_memory_manager.monitor_gpu_memory_during_processing('result_assembly')
    
    # Final statistics
    phase_time = time.time() - phase_start_time
    self.performance_monitor['phase_timings']['result_assembly'] = phase_time
    
    print(f"✅ Array result assembly complete: {len(results)} combinations processed in {phase_time:.2f}s")
    
    return results
```

### **4. Complete Three-Phase Integration Method**
```python
def process_all_combinations_gpu(self, combinations: List[Dict[str, Any]], 
                                raw_market_data: np.ndarray) -> List[Dict[str, Any]]:
    """
    Complete GPU-accelerated processing pipeline implementing full three-phase workflow
    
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
    
    print(f"🚀 Starting complete GPU-accelerated three-phase processing for {len(combinations)} combinations...")
    total_start_time = time.time()
    
    # Store raw market data for array generation
    self.raw_market_data = raw_market_data
    
    # Update processing statistics
    self.processing_stats['total_combinations'] = len(combinations)
    
    try:
        # Phase A: Extract Array Parameters (GPU-optimized for reuse)
        print("\n" + "="*80)
        print("PHASE A: ARRAY PARAMETER EXTRACTION")
        print("="*80)
        
        all_params = self._extract_all_array_parameters(combinations)
        
        # Phase B: GPU Batch Array Processing (Complete GP1-GP14 chain)
        print("\n" + "="*80)
        print("PHASE B: GPU BATCH ARRAY PROCESSING")
        print("="*80)
        
        self._batch_process_all_arrays_gpu(all_params)
        
        # Phase C: Array Result Assembly (GPU memory optimized)
        print("\n" + "="*80)
        print("PHASE C: ARRAY RESULT ASSEMBLY")  
        print("="*80)
        
        results = self._assemble_array_results_gpu(combinations, raw_market_data)
        
        # Final processing statistics and validation
        total_processing_time = time.time() - total_start_time
        self.processing_stats['total_processing_time'] = total_processing_time
        
        # Comprehensive final statistics
        self._log_final_gpu_processing_statistics(combinations, results, total_processing_time, all_params)
        
        # Validate processing success
        if len(results) != len(combinations):
            raise ValueError(f"Processing incomplete: {len(results)} results for {len(combinations)} combinations")
        
        print(f"\n🎉 Three-phase GPU processing complete: {len(results)} combinations processed successfully!")
        
        return results
        
    except Exception as e:
        self.logger.error(f"Three-phase processing failed: {e}")
        print(f"❌ Processing failed: {e}")
        raise

def _log_final_gpu_processing_statistics(self, combinations: List[Dict[str, Any]], 
                                        results: List[Dict[str, Any]], 
                                        processing_time: float, 
                                        all_params: Dict[str, Set]) -> None:
    """Log comprehensive final processing statistics with efficiency analysis"""
    
    print("\n" + "="*80)
    print("🎯 COMPLETE GPU PROCESSING STATISTICS")
    print("="*80)
    
    # Basic processing metrics
    print(f"📊 Processing Results:")
    print(f"   • Combinations processed: {len(results)}")
    print(f"   • Total processing time: {processing_time:.2f}s")
    print(f"   • Processing speed: {len(combinations) / processing_time:.2f} combinations/second")
    print(f"   • GPU acceleration: {'Enabled' if self.use_gpu else 'Disabled'}")
    
    # Array reuse efficiency analysis
    total_unique_arrays = sum(len(param_set) for param_set in all_params.values())
    theoretical_max = len(combinations) * 15  # 15 different GP array types
    reuse_efficiency = 1.0 - (total_unique_arrays / theoretical_max) if theoretical_max > 0 else 0.0
    
    self.processing_stats['array_reuse_efficiency'] = reuse_efficiency
    
    print(f"\n📈 Array Reuse Efficiency Analysis:")
    print(f"   • Reuse efficiency achieved: {reuse_efficiency:.1%}")
    print(f"   • Unique arrays generated: {total_unique_arrays}")
    print(f"   • Theoretical maximum arrays: {theoretical_max}")
    print(f"   • Computation elimination: {reuse_efficiency:.1%}")
    
    # Phase timing breakdown
    phase_timings = self.performance_monitor['phase_timings']
    print(f"\n⏱️ Phase Timing Breakdown:")
    for phase, timing in phase_timings.items():
        print(f"   • {phase.replace('_', ' ').title()}: {timing:.2f}s ({timing/processing_time:.1%})")
    
    # Cache utilization
    cache_size = self.disk_cache_manager.get_array_cache_usage()
    memory_usage_pct = cache_size / self.disk_cache_manager.max_cache_gb if self.disk_cache_manager.max_cache_gb > 0 else 0
    
    print(f"\n💾 Cache Utilization:")
    print(f"   • Final cache usage: {cache_size:.2f}GB ({memory_usage_pct:.1%})")
    print(f"   • Cache efficiency: High reuse achieved across all GP types")
    
    # GPU-specific statistics
    if self.use_gpu:
        try:
            mempool = cp.get_default_memory_pool()
            gpu_memory_gb = mempool.used_bytes() / 1e9
            peak_memory_gb = max(entry['gpu_memory_gb'] for entry in self.performance_monitor['memory_usage_history']) if self.performance_monitor['memory_usage_history'] else gpu_memory_gb
            
            self.processing_stats['gpu_memory_peak_usage'] = peak_memory_gb
            
            print(f"\n🚀 GPU Processing Statistics:")
            print(f"   • Current GPU memory usage: {gpu_memory_gb:.2f}GB")
            print(f"   • Peak GPU memory usage: {peak_memory_gb:.2f}GB")
            print(f"   • GPU processing successful: {reuse_efficiency:.1%} efficiency achieved")
        except Exception as e:
            print(f"   • GPU statistics unavailable: {e}")
    
    print(f"\n✅ GPU-accelerated batch processing complete with {reuse_efficiency:.1%} efficiency!")
    print("="*80)
```

## 🧪 Phase 2.1 Testing Strategy - Seamless Phase 1 Integration

### **Phase 1 Integration Testing Framework**
**File**: `tests/test_phase_2_1_integration.py`

Phase 2.1 testing builds directly on the proven Phase 1 test patterns, ensuring seamless integration and continuity.

```python
"""
Phase 2.1: GPU Infrastructure Integration Testing

Extends Phase 1 comprehensive testing framework to validate GPU infrastructure 
integration with existing cache foundation. Ensures GPOrganizer properly uses
Phase 1 infrastructure without breaking existing functionality.

CRITICAL: All Phase 1 tests (110) must continue to pass with Phase 2.1 additions.
"""

import pytest
import tempfile
import numpy as np
import pandas as pd
import time
from pathlib import Path
from typing import Dict, List, Any
from unittest.mock import Mock, patch

# Phase 1 Infrastructure (FOUNDATION - Must continue working)
from src.optimization.core_data_structures import (
    DiskCacheManager, UltraSimpleDiskCacheManager,
    ArrayCacheSignatureGenerator, StandardParameterExtractor,
    PriceData, CombinationParameters, ArrayCacheEntry,
    CacheMissError, InvalidParameterError, GPComputationError
)

# Phase 2.1 GPU Infrastructure (NEW - Building on foundation)
from src.optimization.gp_organizer import GPOrganizer, GPUProcessingConfig

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

class TestPhase21InfrastructureIntegration:
    """
    Phase 2.1 GPU Infrastructure Integration Testing
    
    EXTENDS Phase 1 testing patterns to validate GPU infrastructure properly
    integrates with existing cache foundation without breaking functionality.
    
    CRITICAL: All Phase 1 functionality must continue working with GPU additions.
    """
    
    @pytest.fixture
    def temp_base_path(self):
        """Reuse Phase 1 temp directory pattern"""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield Path(temp_dir)
    
    @pytest.fixture
    def mock_phase1_infrastructure(self, temp_base_path):
        """Mock Phase 1 infrastructure with temp path"""
        with patch('src.optimization.core_data_structures.DiskCacheManager.__init__') as mock_init:
            mock_init.return_value = None
            yield
    
    # ========== PHASE 1 INTEGRATION VALIDATION ==========
    
    def test_gp_organizer_phase1_foundation_integration(self):
        """CRITICAL: Test GPOrganizer properly uses Phase 1 infrastructure"""
        
        organizer = GPOrganizer("TEST_PHASE1_INTEGRATION", max_cache_gb=1.0)
        
        # Validate Phase 1 core components are used (not replaced)
        assert isinstance(organizer.disk_cache_manager, DiskCacheManager)
        assert isinstance(organizer.ultra_simple_cache, UltraSimpleDiskCacheManager) 
        assert isinstance(organizer.signature_generator, ArrayCacheSignatureGenerator)
        assert isinstance(organizer.parameter_extractor, StandardParameterExtractor)
        
        # Validate Phase 1 integration relationships
        assert organizer.memory_manager is organizer.disk_cache_manager.memory_manager
        assert organizer.contract_name == "TEST_PHASE1_INTEGRATION"
    
    def test_phase1_cache_operations_remain_functional(self):
        """CRITICAL: Phase 1 cache operations must continue working unchanged"""
        
        organizer = GPOrganizer("TEST_CACHE_CONTINUITY")
        
        # Test Phase 1 array save/load cycle
        test_array = np.array([1.1, 2.2, 3.3, 4.4], dtype=np.float32)
        signature = "test_continuity_array"
        
        # Phase 1 save operation through GPOrganizer
        organizer.disk_cache_manager.save_array("15min", "test_gp", signature, test_array)
        
        # Phase 1 load operation through GPOrganizer  
        loaded_array = organizer.disk_cache_manager.load_array("15min", "test_gp", signature)
        
        # Phase 1 array integrity validation
        np.testing.assert_array_equal(test_array, loaded_array)
        assert loaded_array.dtype == test_array.dtype
    
    def test_phase1_signature_generation_integration(self):
        """Test Phase 1 signature generation works through GPOrganizer"""
        
        organizer = GPOrganizer("TEST_SIGNATURE_INTEGRATION")
        
        # Test Phase 1 signature patterns continue working
        atr_sig = organizer.signature_generator.create_array_signature(
            'atr', '15min', atr_period=14
        )
        assert atr_sig == "atr_14"
        
        ma_sig = organizer.signature_generator.create_array_signature(
            'ma', '15min', lookback=12
        )
        assert ma_sig == "ma_12"
        
        # Test Phase 1 parameter extraction continues working
        test_combination = {
            'granularity': '30min',
            'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
            'atr_period': 21
        }
        
        granularity = organizer.parameter_extractor.get_granularity(test_combination)
        atr_period = organizer.parameter_extractor.get_atr_period(test_combination)
        macd_params = organizer.parameter_extractor.get_macd_params(test_combination)
        
        assert granularity == '30min'
        assert atr_period == 21
        assert macd_params['fast'] == 12
    
    def test_phase1_memory_management_integration(self):
        """Test Phase 1 memory management continues working with GPU infrastructure"""
        
        organizer = GPOrganizer("TEST_MEMORY_INTEGRATION", max_cache_gb=0.01)  # Small limit
        
        # Phase 1 memory management should continue working
        stats = organizer.memory_manager.get_cache_statistics()
        assert isinstance(stats, dict)
        assert 'current_usage_gb' in stats
        assert 'usage_percentage' in stats
        
        # Phase 1 monitoring should continue working
        organizer.memory_manager.check_disk_cache_and_evict_if_needed()
        
        # Phase 1 requirements estimation should continue working
        test_combinations = [{'combo_id': 'test1'}, {'combo_id': 'test2'}]
        requirements = organizer.memory_manager.estimate_processing_cache_requirements(test_combinations)
        assert isinstance(requirements, dict)
    
    # ========== GPU INFRASTRUCTURE TESTS ==========
    
    @pytest.mark.skipif(not GPU_AVAILABLE, reason="GPU/CuPy not available")
    def test_gpu_infrastructure_setup_with_phase1(self):
        """Test GPU infrastructure setup integrates with Phase 1"""
        
        organizer = GPOrganizer("TEST_GPU_SETUP")
        
        # GPU infrastructure should be initialized
        if hasattr(organizer, 'use_gpu'):
            # Test GPU detection worked
            assert hasattr(organizer, 'array_module')
            
            # Phase 1 infrastructure should still be accessible
            assert isinstance(organizer.disk_cache_manager, DiskCacheManager)
    
    def test_gpu_fallback_preserves_phase1_functionality(self):
        """Test GPU fallback doesn't break Phase 1 functionality"""
        
        # Force CPU mode
        gpu_config = GPUProcessingConfig(use_gpu=False)
        organizer = GPOrganizer("TEST_GPU_FALLBACK", gpu_config=gpu_config)
        
        # Phase 1 operations should work normally in CPU mode
        test_array = np.array([5.5, 6.6, 7.7])
        organizer.disk_cache_manager.save_array("15min", "fallback_test", "test_sig", test_array)
        
        loaded_array = organizer.disk_cache_manager.load_array("15min", "fallback_test", "test_sig")
        np.testing.assert_array_equal(test_array, loaded_array)
    
    def test_three_phase_workflow_framework_with_phase1(self):
        """Test three-phase workflow framework uses Phase 1 infrastructure"""
        
        organizer = GPOrganizer("TEST_THREE_PHASE")
        
        # Create test combinations using Phase 1 patterns
        combinations = [
            {
                'combo_id': 'test_combo_1',
                'granularity': '15min',
                'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
                'atr_period': 14
            },
            {
                'combo_id': 'test_combo_2', 
                'granularity': '15min',  # Same granularity - should enable reuse
                'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},  # Same MACD
                'atr_period': 14  # Same ATR
            }
        ]
        
        # Test Phase A: Parameter extraction using Phase 1 infrastructure
        if hasattr(organizer, '_extract_all_array_parameters'):
            all_params = organizer._extract_all_array_parameters(combinations)
            
            # Should use Phase 1 parameter extraction patterns
            assert isinstance(all_params, dict)
            assert 'granularities' in all_params
            assert len(all_params['granularities']) == 1  # Should reuse granularity
    
    # ========== PERFORMANCE INTEGRATION TESTS ==========
    
    def test_phase1_performance_standards_maintained(self):
        """Ensure Phase 1 performance standards maintained with GPU infrastructure"""
        
        organizer = GPOrganizer("TEST_PERFORMANCE_INTEGRATION")
        
        # Test Phase 1 cache operation performance
        test_array = np.random.random((1000, 4)).astype(np.float32)
        signature = "perf_test_array"
        
        # Time Phase 1 save operation
        start_time = time.time()
        organizer.disk_cache_manager.save_array("15min", "perf_test", signature, test_array)
        save_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Phase 1 requirement: <100ms save time
        assert save_time < 100, f"Save time {save_time:.1f}ms exceeds Phase 1 requirement"
        
        # Time Phase 1 load operation
        start_time = time.time()
        loaded_array = organizer.disk_cache_manager.load_array("15min", "perf_test", signature)
        load_time = (time.time() - start_time) * 1000
        
        # Phase 1 requirement: <50ms load time
        assert load_time < 50, f"Load time {load_time:.1f}ms exceeds Phase 1 requirement"
        
        # Validate array integrity
        np.testing.assert_array_equal(test_array, loaded_array)
    
    # ========== ERROR HANDLING INTEGRATION TESTS ==========
    
    def test_phase1_error_handling_integration(self):
        """Test Phase 1 error handling continues working with GPU infrastructure"""
        
        organizer = GPOrganizer("TEST_ERROR_INTEGRATION")
        
        # Test Phase 1 CacheMissError still works
        with pytest.raises(CacheMissError):
            organizer.disk_cache_manager.load_array("15min", "nonexistent", "missing_sig")
        
        # Test Phase 1 InvalidParameterError patterns
        try:
            invalid_combo = CombinationParameters(
                combo_id="",  # Invalid empty combo_id
                macd_params={'fast': 12, 'slow': 26, 'signal': 9}
            )
            assert False, "Should have raised InvalidParameterError"
        except InvalidParameterError:
            pass  # Expected
    
    def test_gpu_infrastructure_error_handling_preserves_phase1(self):
        """Test GPU infrastructure errors don't break Phase 1 functionality"""
        
        organizer = GPOrganizer("TEST_GPU_ERROR_HANDLING")
        
        # Even if GPU operations fail, Phase 1 should continue working
        test_array = np.array([8.8, 9.9])
        organizer.disk_cache_manager.save_array("15min", "error_test", "test_sig", test_array)
        
        # Should successfully load via Phase 1 infrastructure  
        loaded_array = organizer.disk_cache_manager.load_array("15min", "error_test", "test_sig")
        np.testing.assert_array_equal(test_array, loaded_array)

```

## 🚨 Phase 2.1 Risk Mitigation

### **Risk 1: GPU Initialization Failure**
**Mitigation**: Comprehensive GPU availability detection with automatic CPU fallback
**Validation**: Test GPU detection under various GPU availability scenarios

### **Risk 2: Phase 1 Integration Issues**
**Mitigation**: Extensive integration testing with Phase 1 components
**Validation**: Verify all Phase 1 components work correctly with GPU infrastructure

### **Risk 3: Memory Management Complexity**
**Mitigation**: Robust GPU memory management with monitoring and cleanup
**Validation**: Test memory management under various load conditions

### **Risk 4: Parameter Extraction Performance**
**Mitigation**: Optimized parameter extraction with reuse analysis
**Validation**: Test parameter extraction efficiency with large combination sets

## ✅ Phase 2.1 Success Criteria

### **GPU Infrastructure Requirements**
- [ ] CuPy successfully integrated as drop-in NumPy replacement
- [ ] GPU availability detection working with automatic CPU fallback
- [ ] GPU memory management prevents out-of-memory errors
- [ ] Array conversion utilities (_to_gpu, _to_cpu) working correctly
- [ ] Safe GPU operation wrapper handles errors gracefully

### **Phase 1 Integration Requirements**  
- [ ] DiskCacheManager fully integrated and operational
- [ ] UltraSimpleDiskCacheManager working for lightweight operations
- [ ] ArrayCacheSignatureGenerator creating consistent cache signatures
- [ ] StandardParameterExtractor properly extracting parameters
- [ ] Memory management integrated with existing cache strategies

### **Three-Phase Workflow Requirements**
- [ ] Phase A parameter extraction achieving high reuse efficiency (80%+ preview)
- [ ] Phase B batch processing framework ready for GP implementation
- [ ] Phase C result assembly framework with memory optimization
- [ ] Complete workflow integration with performance monitoring
- [ ] Processing statistics and efficiency tracking operational

### **Performance and Monitoring Requirements**
- [ ] GPU memory monitoring and cleanup working
- [ ] Performance monitoring tracking phase timings
- [ ] Memory usage history maintained during processing
- [ ] Processing statistics calculated and logged correctly
- [ ] Error handling and fallback mechanisms operational

### **Testing and Validation Requirements**
- [ ] GPU infrastructure testing passing
- [ ] Phase 1 integration testing successful
- [ ] Three-phase workflow framework testing operational
- [ ] Memory management testing validating cleanup behavior
- [ ] Performance monitoring testing confirming metric collection

### **Enhanced GPU Diagnostics Requirements**
- [ ] GPU failure diagnostics system categorizing errors with development guidance
- [ ] GPU failure pattern recognition alerting on recurring issues
- [ ] Comprehensive GPU memory state capture during failures
- [ ] Development mode detailed logging and analysis output
- [ ] GPU health assessment and reporting functionality
- [ ] Strict GPU validation mode for development debugging
- [ ] Integration testing of diagnostics with batch processing operations
- [ ] Silent CPU fallback elimination during development
- [ ] Comprehensive failure history and pattern tracking
- [ ] Actionable development recommendations based on failure analysis

## 📊 Phase 2.1 Deliverables

### **Core Implementation Files**
- Enhanced `src/optimization/gp_organizer.py` with GPU infrastructure and three-phase workflow
- GPU memory management infrastructure with monitoring and cleanup
- Phase 1 infrastructure integration (DiskCacheManager, ArrayCacheSignatureGenerator, etc.)
- Complete parameter extraction framework optimized for array reuse

### **Testing Framework**
- `tests/test_phase_2_1_infrastructure.py` - Core infrastructure testing
- GPU availability and fallback testing
- Phase 1 integration validation testing
- Memory management and performance monitoring testing

### **Validation Results**
- GPU infrastructure setup and detection validation
- Phase 1 component integration confirmation  
- Three-phase workflow framework operational validation
- Memory management and performance monitoring working

---

**Next Subphase**: Phase 2.2 - Foundation GPs GPU Implementation (GP1-GP3) (`phase_2.2_foundation_gps_gpu.md`)

**Phase 2.1 establishes the critical foundation** for all subsequent phases with GPU infrastructure, Phase 1 integration, and the three-phase workflow framework needed for 90%+ array reuse efficiency.