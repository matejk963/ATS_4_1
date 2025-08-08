"""
Phase 2.1.2: Enhanced GPU Memory Management

EXTENDS Phase 2.1.1 basic GPU memory management with advanced monitoring,
predictive cleanup, fragmentation detection, and memory optimization strategies.

INTEGRATION: Works with existing Phase 2.1.1 GPOrganizer memory infrastructure
"""

import time
import gc
import threading
from typing import Dict, List, Any, Optional, Callable, Tuple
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
    
    def _background_memory_monitor(self) -> None:
        """Background memory monitoring loop"""
        
        while self.monitoring_active:
            try:
                # Capture current memory state
                memory_state = self._capture_enhanced_memory_state("background_monitor", "monitoring")
                
                # Store snapshot
                snapshot = MemoryUsageSnapshot(
                    timestamp=time.time(),
                    operation_context="background_monitor",
                    device_usage_ratio=memory_state.get('device_usage_ratio', 0),
                    pool_usage_ratio=memory_state.get('pool_usage_ratio', 0),
                    free_blocks=memory_state.get('free_blocks', 0),
                    fragmentation_risk=memory_state.get('fragmentation_risk', 'unknown'),
                    memory_pressure_score=memory_state.get('memory_pressure_score', 0),
                    allocation_efficiency=memory_state.get('allocation_efficiency', 1.0),
                    cleanup_frequency=len(self.cleanup_events),
                    predicted_usage_trend="stable"
                )
                
                self.memory_snapshots.append(snapshot)
                
                # Check for proactive cleanup needs
                if self.predictive_cleanup_enabled:
                    self._check_proactive_cleanup_needs(memory_state)
                
                # Sleep for monitoring interval
                time.sleep(10)  # Monitor every 10 seconds
                
            except Exception as e:
                self.organizer.logger.warning(f"Background memory monitoring error: {e}")
                time.sleep(30)  # Longer sleep on error
    
    def _check_proactive_cleanup_needs(self, memory_state: Dict[str, Any]) -> None:
        """Check if proactive cleanup is needed during background monitoring"""
        
        pressure_score = memory_state.get('memory_pressure_score', 0)
        fragmentation_score = memory_state.get('fragmentation_score', 0)
        
        # Proactive cleanup triggers
        if pressure_score > 0.8:
            print("🧹 Background monitor: High memory pressure detected - triggering proactive cleanup")
            self._execute_proactive_cleanup(memory_state)
        elif fragmentation_score > 0.6:
            print("🔧 Background monitor: High fragmentation detected - triggering defragmentation")
            self._execute_memory_defragmentation(memory_state)
    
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
                'pre_fragmentation': pre_fragmentation,
                'post_fragmentation': post_fragmentation
            }
            
        except Exception as e:
            return {
                'type': 'defragmentation',
                'success': False,
                'error': str(e),
                'duration': time.time() - defrag_start
            }
    
    def _store_memory_snapshot(self, memory_state: Dict[str, Any], gp_name: str, operation_context: str) -> None:
        """Store memory snapshot in history for pattern analysis"""
        
        # Add to rolling history
        self.memory_history.append(memory_state)
        
        # Track usage patterns by operation context
        context_key = f"{operation_context}:{gp_name}"
        if context_key not in self.usage_patterns:
            self.usage_patterns[context_key] = []
        
        self.usage_patterns[context_key].append(memory_state['memory_pressure_score'])
        
        # Limit pattern history
        if len(self.usage_patterns[context_key]) > 20:
            self.usage_patterns[context_key].pop(0)
    
    def get_enhanced_memory_health_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive enhanced memory health report
        
        Returns:
            Detailed memory health analysis with predictive insights
        """
        
        current_time = time.time()
        
        # Recent snapshot analysis
        recent_snapshots = [s for s in self.memory_snapshots if s.timestamp > current_time - 3600]  # Last hour
        
        if not recent_snapshots:
            return {
                'status': 'no_recent_data',
                'message': 'No recent memory snapshots available',
                'recommendations': ['Start background monitoring to collect memory data']
            }
        
        # Calculate metrics
        avg_pressure = sum(s.memory_pressure_score for s in recent_snapshots) / len(recent_snapshots)
        avg_fragmentation = sum(s.fragmentation_risk == 'high' for s in recent_snapshots) / len(recent_snapshots)
        avg_efficiency = sum(s.allocation_efficiency for s in recent_snapshots) / len(recent_snapshots)
        
        # Trend analysis
        pressure_values = [s.memory_pressure_score for s in recent_snapshots[-10:]]
        pressure_trend = self._calculate_trend(pressure_values) if len(pressure_values) > 2 else 0.0
        
        # Cleanup effectiveness analysis
        recent_cleanups = [e for e in self.cleanup_events if e.timestamp > current_time - 3600]
        avg_cleanup_effectiveness = (
            sum(e.effectiveness_score for e in recent_cleanups) / len(recent_cleanups)
            if recent_cleanups else 0.0
        )
        
        # Generate health score
        health_score = self._calculate_memory_health_score(avg_pressure, avg_fragmentation, avg_efficiency)
        
        # Generate recommendations
        recommendations = []
        if avg_pressure > 0.8:
            recommendations.append("🔴 HIGH PRESSURE: Implement immediate memory optimization")
        if avg_fragmentation > 0.5:
            recommendations.append("🔧 FRAGMENTATION: Enable regular defragmentation")
        if avg_efficiency < 0.6:
            recommendations.append("📈 EFFICIENCY: Review memory allocation patterns")
        if pressure_trend > 0.1:
            recommendations.append("📊 TREND: Memory pressure increasing - add proactive cleanup")
        if not recommendations:
            recommendations.append("✅ GOOD: Memory health is stable")
        
        return {
            'status': self._determine_memory_health_status(health_score),
            'health_score': health_score,
            'snapshot_count': len(recent_snapshots),
            'time_window_hours': 1,
            
            'metrics': {
                'average_memory_pressure': avg_pressure,
                'high_fragmentation_ratio': avg_fragmentation,
                'average_allocation_efficiency': avg_efficiency,
                'pressure_trend': pressure_trend,
                'cleanup_effectiveness': avg_cleanup_effectiveness
            },
            
            'recent_activity': {
                'cleanup_events': len(recent_cleanups),
                'emergency_cleanups': sum(1 for e in recent_cleanups if e.cleanup_type == 'emergency'),
                'proactive_cleanups': sum(1 for e in recent_cleanups if e.cleanup_type == 'proactive'),
                'defragmentations': sum(1 for e in recent_cleanups if e.cleanup_type == 'defragmentation')
            },
            
            'recommendations': recommendations,
            'monitoring_active': self.monitoring_active,
            'predictive_cleanup_enabled': self.predictive_cleanup_enabled
        }
    
    def _calculate_memory_health_score(self, avg_pressure: float, avg_fragmentation: float, avg_efficiency: float) -> float:
        """Calculate overall memory health score (0.0-1.0)"""
        
        # Base score
        base_score = 1.0
        
        # Pressure penalty
        pressure_penalty = min(avg_pressure * 0.6, 0.6)
        
        # Fragmentation penalty
        fragmentation_penalty = min(avg_fragmentation * 0.3, 0.3)
        
        # Efficiency bonus/penalty
        efficiency_adjustment = (avg_efficiency - 0.5) * 0.2
        
        final_score = base_score - pressure_penalty - fragmentation_penalty + efficiency_adjustment
        return max(min(final_score, 1.0), 0.0)
    
    def _determine_memory_health_status(self, health_score: float) -> str:
        """Determine memory health status from score"""
        
        if health_score >= 0.9:
            return 'excellent'
        elif health_score >= 0.7:
            return 'good'
        elif health_score >= 0.5:
            return 'moderate_concerns'
        elif health_score >= 0.3:
            return 'significant_issues'
        else:
            return 'critical_issues'