"""
Phase 2.1.2: Advanced GPU Diagnostics System

EXTENDS Phase 2.1.1 basic GPU diagnostics with comprehensive failure analysis,
pattern recognition, and development guidance for GPU compatibility issues.

INTEGRATION: Works with existing Phase 2.1.1 GPOrganizer._basic_gpu_operation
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
    
    def enhanced_safe_gpu_operation(self, operation_func, operation_context: str, *args, **kwargs):
        """
        ENHANCED: GPU operation with comprehensive diagnostics extending Phase 2.1.1
        
        EXTENDS Phase 2.1.1 _basic_gpu_operation with advanced failure analysis,
        pattern recognition, and development guidance.
        
        Args:
            operation_func: Function to execute
            operation_context: Description of what was being attempted
            *args: Function arguments  
            **kwargs: Function keyword arguments
            
        Returns:
            Operation result or raises enhanced GPU error
        """
        try:
            # Call Phase 2.1.1 basic GPU operation first
            result = self.organizer._basic_gpu_operation(
                operation_func, operation_context, *args, **kwargs
            )
            
            # Record successful operation
            self.record_successful_operation(operation_context)
            
            return result
            
        except Exception as e:
            # Enhanced failure analysis
            failure_details = self.diagnose_advanced_gpu_failure(e, operation_context)
            
            # Re-raise with enhanced context
            raise GPUProcessingError(
                f"Enhanced GPU operation failed: {failure_details.development_notes}"
            ) from e
    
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
    
    # Additional helper methods for analysis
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
    
    # Additional helper methods for health assessment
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

# Custom exception for GPU processing errors
class GPUProcessingError(Exception):
    """Enhanced GPU processing error for Phase 2.1.2"""
    pass