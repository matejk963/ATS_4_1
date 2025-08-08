"""
Test Enhanced GPU Memory Management System

Tests the predictive cleanup, fragmentation detection, and advanced
memory optimization system from Phase 2.1.2.
"""

import pytest
import time
import sys
import threading
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from collections import deque

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from optimization.enhanced_gpu_memory import (
    EnhancedGPUMemoryManager,
    MemoryUsageSnapshot,
    MemoryCleanupEvent
)


class TestMemoryUsageSnapshot:
    """Test Memory Usage Snapshot data structure"""
    
    def test_memory_snapshot_creation(self):
        """Test creating MemoryUsageSnapshot"""
        
        snapshot = MemoryUsageSnapshot(
            timestamp=time.time(),
            operation_context="test_operation",
            device_usage_ratio=0.7,
            pool_usage_ratio=0.6,
            free_blocks=50,
            fragmentation_risk="moderate",
            memory_pressure_score=0.65,
            allocation_efficiency=0.8,
            cleanup_frequency=2.5,
            predicted_usage_trend="increasing"
        )
        
        assert snapshot.device_usage_ratio == 0.7
        assert snapshot.pool_usage_ratio == 0.6
        assert snapshot.free_blocks == 50
        assert snapshot.fragmentation_risk == "moderate"
        assert snapshot.predicted_usage_trend == "increasing"


class TestMemoryCleanupEvent:
    """Test Memory Cleanup Event data structure"""
    
    def test_cleanup_event_creation(self):
        """Test creating MemoryCleanupEvent"""
        
        event = MemoryCleanupEvent(
            timestamp=time.time(),
            cleanup_type="proactive",
            trigger_reason="elevated_memory_pressure",
            memory_freed_gb=1.2,
            cleanup_duration=0.05,
            effectiveness_score=0.85,
            pre_cleanup_usage=0.8,
            post_cleanup_usage=0.6,
            fragmentation_improvement=0.2
        )
        
        assert event.cleanup_type == "proactive"
        assert event.trigger_reason == "elevated_memory_pressure"
        assert event.memory_freed_gb == 1.2
        assert event.effectiveness_score == 0.85
        assert event.fragmentation_improvement == 0.2


class TestEnhancedGPUMemoryManager:
    """Test Enhanced GPU Memory Management System"""
    
    @pytest.fixture
    def mock_gpu_organizer(self):
        """Create mock GPU organizer for testing"""
        organizer = Mock()
        organizer.use_gpu = True
        organizer.gpu_config = Mock()
        organizer.gpu_config.gpu_memory_threshold_warning = 0.75
        organizer.gpu_config.gpu_memory_threshold_cleanup = 0.85
        organizer.gpu_config.gpu_memory_threshold_emergency = 0.95
        organizer.gpu_config.enable_predictive_cleanup = True
        organizer.gpu_config.monitor_fragmentation = True
        organizer.gpu_config.enable_memory_optimization = True
        organizer.logger = Mock()
        return organizer
    
    def test_enhanced_memory_manager_initialization(self, mock_gpu_organizer):
        """Test Enhanced GPU Memory Manager initialization"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        assert memory_manager.organizer == mock_gpu_organizer
        assert memory_manager.gpu_config == mock_gpu_organizer.gpu_config
        assert memory_manager.predictive_cleanup_enabled is True
        assert memory_manager.fragmentation_monitoring is True
        assert memory_manager.memory_optimization_enabled is True
        
        # Check initialization of tracking structures
        assert isinstance(memory_manager.memory_history, deque)
        assert len(memory_manager.cleanup_events) == 0
        assert isinstance(memory_manager.memory_snapshots, deque)
        assert len(memory_manager.usage_patterns) == 0
        assert len(memory_manager.cleanup_effectiveness) == 0
        assert len(memory_manager.fragmentation_trends) == 0
        
        # Check thresholds
        assert memory_manager.memory_thresholds['warning'] == 0.75
        assert memory_manager.memory_thresholds['cleanup'] == 0.85
        assert memory_manager.memory_thresholds['emergency'] == 0.95
        assert memory_manager.memory_thresholds['critical'] == 0.98
    
    def test_memory_manager_initialization_requires_gpu_organizer(self):
        """Test that memory manager requires a valid GPU organizer"""
        
        with pytest.raises(ValueError, match="Enhanced memory manager requires Phase 2.1.1 GPOrganizer instance"):
            EnhancedGPUMemoryManager("not_a_gpu_organizer")
    
    def test_start_stop_background_monitoring(self, mock_gpu_organizer):
        """Test starting and stopping background monitoring"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Mock background monitor method to prevent actual threading
        memory_manager._background_memory_monitor = Mock()
        
        # Test starting monitoring
        with patch('threading.Thread') as mock_thread_class:
            mock_thread = Mock()
            mock_thread_class.return_value = mock_thread
            
            memory_manager.start_background_monitoring()
            
            assert memory_manager.monitoring_active is True
            mock_thread_class.assert_called_once()
            mock_thread.start.assert_called_once()
        
        # Test stopping monitoring
        mock_thread.is_alive.return_value = True
        memory_manager.monitoring_thread = mock_thread
        
        memory_manager.stop_background_monitoring()
        
        assert memory_manager.monitoring_active is False
        mock_thread.join.assert_called_once_with(timeout=2.0)
    
    def test_start_background_monitoring_gpu_disabled(self, mock_gpu_organizer):
        """Test background monitoring doesn't start when GPU disabled"""
        
        mock_gpu_organizer.use_gpu = False
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        memory_manager.start_background_monitoring()
        
        # Should not start monitoring
        assert memory_manager.monitoring_active is False
        assert memory_manager.monitoring_thread is None
    
    @patch('optimization.enhanced_gpu_memory.CUPY_AVAILABLE', True)
    @patch('optimization.enhanced_gpu_memory.cp')
    def test_capture_enhanced_memory_state_success(self, mock_cp, mock_gpu_organizer):
        """Test capturing enhanced memory state"""
        
        # Mock CuPy device and memory pool
        mock_device = Mock()
        mock_device.mem_info = (3 * 1024**3, 8 * 1024**3)  # 3GB free, 8GB total
        
        mock_mempool = Mock()
        mock_mempool.used_bytes.return_value = 2 * 1024**3  # 2GB used
        mock_mempool.total_bytes.return_value = 6 * 1024**3  # 6GB total pool
        mock_mempool.n_free_blocks.return_value = 25
        
        mock_pinned_mempool = Mock()
        mock_pinned_mempool.used_bytes.return_value = 0.1 * 1024**3  # 0.1GB
        
        mock_cp.cuda.Device.return_value = mock_device
        mock_cp.get_default_memory_pool.return_value = mock_mempool
        mock_cp.get_default_pinned_memory_pool.return_value = mock_pinned_mempool
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        memory_state = memory_manager._capture_enhanced_memory_state("TEST_GP", "test_context")
        
        # Verify enhanced memory state capture
        assert memory_state['gp_name'] == "TEST_GP"
        assert memory_state['operation_context'] == "test_context"
        assert memory_state['enhanced'] is True
        assert 'timestamp' in memory_state
        assert 'device_usage_ratio' in memory_state
        assert 'pool_usage_ratio' in memory_state
        assert 'fragmentation_risk' in memory_state
        assert 'fragmentation_score' in memory_state
        assert 'allocation_efficiency' in memory_state
        assert 'memory_pressure_score' in memory_state
        assert 'status' in memory_state
        
        # Verify calculations
        expected_device_usage = 5.0 / 8.0  # 5GB used / 8GB total
        assert abs(memory_state['device_usage_ratio'] - expected_device_usage) < 0.01
        
        expected_pool_usage = 2.0 / 6.0  # 2GB used / 6GB total pool
        assert abs(memory_state['pool_usage_ratio'] - expected_pool_usage) < 0.01
    
    def test_calculate_fragmentation_metrics(self, mock_gpu_organizer):
        """Test fragmentation metrics calculation"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test severe fragmentation (many small blocks)
        risk, score = memory_manager._calculate_fragmentation_metrics(
            free_blocks=1000,  # Many blocks
            pool_total=1024 * 1024 * 1024,  # 1GB
            pool_used=512 * 1024 * 1024   # 512MB used
        )
        assert risk == 'severe'
        assert score > 0.8
        
        # Test low fragmentation (few large blocks)
        risk, score = memory_manager._calculate_fragmentation_metrics(
            free_blocks=5,  # Few blocks
            pool_total=1024 * 1024 * 1024,  # 1GB
            pool_used=512 * 1024 * 1024   # 512MB used
        )
        assert risk in ['minimal', 'low']
        assert score < 0.4
        
        # Test unknown fragmentation (no pool)
        risk, score = memory_manager._calculate_fragmentation_metrics(
            free_blocks=0,
            pool_total=0,
            pool_used=0
        )
        assert risk == 'unknown'
        assert score == 0.0
    
    def test_calculate_allocation_efficiency(self, mock_gpu_organizer):
        """Test allocation efficiency calculation"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test high efficiency (low usage)
        efficiency = memory_manager._calculate_allocation_efficiency(
            device_ratio=0.2,  # Low device usage
            pool_ratio=0.1     # Low pool usage
        )
        assert efficiency > 0.8
        
        # Test low efficiency (high usage)
        efficiency = memory_manager._calculate_allocation_efficiency(
            device_ratio=0.9,  # High device usage
            pool_ratio=0.8     # High pool usage
        )
        assert efficiency < 0.3
    
    def test_calculate_enhanced_memory_pressure(self, mock_gpu_organizer):
        """Test enhanced memory pressure calculation"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test high pressure
        pressure = memory_manager._calculate_enhanced_memory_pressure(
            device_ratio=0.9,      # High device usage
            pool_ratio=0.8,        # High pool usage
            fragmentation_score=0.7 # High fragmentation
        )
        assert pressure > 0.7
        
        # Test low pressure
        pressure = memory_manager._calculate_enhanced_memory_pressure(
            device_ratio=0.3,      # Low device usage
            pool_ratio=0.2,        # Low pool usage
            fragmentation_score=0.1 # Low fragmentation
        )
        assert pressure < 0.4
    
    def test_determine_enhanced_memory_status(self, mock_gpu_organizer):
        """Test enhanced memory status determination"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test critical status
        status = memory_manager._determine_enhanced_memory_status(
            pressure_score=0.96,      # Very high pressure
            fragmentation_score=0.5   # Moderate fragmentation
        )
        assert status == 'critical'
        
        # Test emergency cleanup required
        status = memory_manager._determine_enhanced_memory_status(
            pressure_score=0.87,      # High pressure
            fragmentation_score=0.3   # Low fragmentation
        )
        assert status == 'emergency_cleanup_required'
        
        # Test optimal status
        status = memory_manager._determine_enhanced_memory_status(
            pressure_score=0.3,       # Low pressure
            fragmentation_score=0.2   # Low fragmentation
        )
        assert status == 'optimal'
    
    def test_calculate_trend(self, mock_gpu_organizer):
        """Test trend calculation"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test increasing trend
        increasing_values = [0.1, 0.2, 0.3, 0.4, 0.5]
        trend = memory_manager._calculate_trend(increasing_values)
        assert trend > 0
        
        # Test decreasing trend
        decreasing_values = [0.5, 0.4, 0.3, 0.2, 0.1]
        trend = memory_manager._calculate_trend(decreasing_values)
        assert trend < 0
        
        # Test stable trend
        stable_values = [0.3, 0.3, 0.3, 0.3, 0.3]
        trend = memory_manager._calculate_trend(stable_values)
        assert abs(trend) < 0.01  # Very close to zero
        
        # Test insufficient data
        trend = memory_manager._calculate_trend([0.5])
        assert trend == 0.0
    
    def test_determine_action_urgency(self, mock_gpu_organizer):
        """Test action urgency determination"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test immediate urgency
        urgency = memory_manager._determine_action_urgency(
            pressure=0.92,         # Very high pressure
            pressure_trend=0.05,   # Increasing
            fragmentation=0.5,     # Moderate fragmentation
            fragmentation_trend=0.0
        )
        assert urgency == 'immediate'
        
        # Test urgent
        urgency = memory_manager._determine_action_urgency(
            pressure=0.7,          # Moderate pressure
            pressure_trend=0.0,
            fragmentation=0.75,    # High fragmentation
            fragmentation_trend=0.0
        )
        assert urgency == 'urgent'
        
        # Test monitor
        urgency = memory_manager._determine_action_urgency(
            pressure=0.4,          # Low pressure
            pressure_trend=0.0,
            fragmentation=0.2,     # Low fragmentation
            fragmentation_trend=0.0
        )
        assert urgency == 'monitor'
    
    def test_predict_memory_issues(self, mock_gpu_organizer):
        """Test predictive memory issue analysis"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Add some historical data
        for i in range(15):
            memory_manager.memory_history.append({
                'memory_pressure_score': 0.5 + (i * 0.02),  # Increasing trend
                'fragmentation_score': 0.3 + (i * 0.01)     # Increasing trend
            })
        
        memory_state = {
            'memory_pressure_score': 0.8,
            'fragmentation_score': 0.4
        }
        
        predictions = memory_manager._predict_memory_issues(memory_state, "test_context")
        
        # Verify prediction structure
        assert 'predicted_pressure_trend' in predictions
        assert 'predicted_fragmentation_trend' in predictions
        assert 'memory_exhaustion_risk' in predictions
        assert 'fragmentation_risk' in predictions
        assert 'recommended_action_urgency' in predictions
        
        # With increasing trends and high current values, should predict high risk
        assert predictions['memory_exhaustion_risk'] == 'high'
        assert predictions['predicted_pressure_trend'] > 0  # Positive trend
    
    def test_analyze_memory_fragmentation(self, mock_gpu_organizer):
        """Test detailed memory fragmentation analysis"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        memory_state = {
            'fragmentation_score': 0.7,
            'free_blocks': 150,
            'fragmentation_risk': 'high'
        }
        
        analysis = memory_manager._analyze_memory_fragmentation(memory_state)
        
        # Verify analysis structure
        assert 'fragmentation_analysis' in analysis
        frag_analysis = analysis['fragmentation_analysis']
        
        assert 'current_fragmentation_score' in frag_analysis
        assert 'fragmentation_trend' in frag_analysis
        assert 'blocks_analysis' in frag_analysis
        
        blocks_analysis = frag_analysis['blocks_analysis']
        assert 'total_free_blocks' in blocks_analysis
        assert 'fragmentation_severity' in blocks_analysis
        assert 'defragmentation_recommended' in blocks_analysis
        
        # With high fragmentation, should recommend defragmentation
        assert blocks_analysis['defragmentation_recommended'] is True
        assert blocks_analysis['fragmentation_severity'] == 'high'
    
    def test_generate_memory_optimizations(self, mock_gpu_organizer):
        """Test memory optimization recommendations generation"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test high pressure scenario
        memory_state = {
            'memory_pressure_score': 0.85,  # High pressure
            'fragmentation_score': 0.7,     # High fragmentation
            'allocation_efficiency': 0.4    # Low efficiency
        }
        
        recommendations = memory_manager._generate_memory_optimizations(memory_state, "batch_processing")
        
        # Should include recommendations for all issues
        assert len(recommendations) > 0
        
        # Check for pressure-specific recommendations
        pressure_recs = [rec for rec in recommendations if 'batch' in rec.lower()]
        assert len(pressure_recs) > 0
        
        # Check for fragmentation-specific recommendations
        frag_recs = [rec for rec in recommendations if 'fragmentation' in rec.lower()]
        assert len(frag_recs) > 0
        
        # Check for efficiency-specific recommendations
        efficiency_recs = [rec for rec in recommendations if 'allocation' in rec.lower() or 'pooling' in rec.lower()]
        assert len(efficiency_recs) > 0
    
    @patch('optimization.enhanced_gpu_memory.CUPY_AVAILABLE', True)
    @patch('optimization.enhanced_gpu_memory.cp')
    @patch('optimization.enhanced_gpu_memory.gc')
    def test_execute_emergency_cleanup(self, mock_gc, mock_cp, mock_gpu_organizer):
        """Test emergency memory cleanup execution"""
        
        # Mock CuPy memory pools
        mock_mempool = Mock()
        mock_pinned_mempool = Mock()
        mock_stream = Mock()
        
        mock_cp.get_default_memory_pool.return_value = mock_mempool
        mock_cp.get_default_pinned_memory_pool.return_value = mock_pinned_mempool
        mock_cp.cuda.stream.get_current_stream.return_value = mock_stream
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Mock post-cleanup state capture
        memory_manager._capture_enhanced_memory_state = Mock(side_effect=[
            {'memory_pressure_score': 0.3, 'device_total_gb': 8.0}  # Post-cleanup state
        ])
        
        memory_state = {'memory_pressure_score': 0.95}  # Pre-cleanup state
        
        result = memory_manager._execute_emergency_cleanup(memory_state)
        
        # Verify cleanup operations
        mock_mempool.free_all_blocks.assert_called_once()
        mock_pinned_mempool.free_all_blocks.assert_called_once()
        assert mock_gc.collect.call_count == 3  # Multiple GC passes
        mock_stream.synchronize.assert_called_once()
        
        # Verify result
        assert result['type'] == 'emergency_cleanup'
        assert result['success'] is True
        assert 'effectiveness' in result
        assert 'duration' in result
        assert 'memory_freed_gb' in result
        
        # Should record cleanup event
        assert len(memory_manager.cleanup_events) == 1
        cleanup_event = memory_manager.cleanup_events[0]
        assert cleanup_event.cleanup_type == 'emergency'
    
    @patch('optimization.enhanced_gpu_memory.CUPY_AVAILABLE', True)
    @patch('optimization.enhanced_gpu_memory.cp')
    @patch('optimization.enhanced_gpu_memory.gc')
    def test_execute_proactive_cleanup(self, mock_gc, mock_cp, mock_gpu_organizer):
        """Test proactive memory cleanup execution"""
        
        # Mock CuPy memory pools
        mock_mempool = Mock()
        mock_pinned_mempool = Mock()
        
        mock_cp.get_default_memory_pool.return_value = mock_mempool
        mock_cp.get_default_pinned_memory_pool.return_value = mock_pinned_mempool
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Mock post-cleanup state capture
        memory_manager._capture_enhanced_memory_state = Mock(side_effect=[
            {'memory_pressure_score': 0.5, 'device_total_gb': 8.0}  # Post-cleanup state
        ])
        
        memory_state = {'memory_pressure_score': 0.8}  # Pre-cleanup state
        
        result = memory_manager._execute_proactive_cleanup(memory_state)
        
        # Verify cleanup operations (less aggressive than emergency)
        mock_mempool.free_all_blocks.assert_called_once()
        mock_pinned_mempool.free_all_blocks.assert_called_once()
        mock_gc.collect.assert_called_once()  # Single GC pass
        
        # Verify result
        assert result['type'] == 'proactive_cleanup'
        assert result['success'] is True
        assert 'effectiveness' in result
        
        # Should record cleanup event
        assert len(memory_manager.cleanup_events) == 1
        cleanup_event = memory_manager.cleanup_events[0]
        assert cleanup_event.cleanup_type == 'proactive'
    
    @patch('optimization.enhanced_gpu_memory.CUPY_AVAILABLE', True)
    @patch('optimization.enhanced_gpu_memory.cp')
    @patch('optimization.enhanced_gpu_memory.gc')
    def test_execute_memory_defragmentation(self, mock_gc, mock_cp, mock_gpu_organizer):
        """Test memory defragmentation execution"""
        
        # Mock CuPy memory pools
        mock_mempool = Mock()
        mock_stream = Mock()
        
        mock_cp.get_default_memory_pool.return_value = mock_mempool
        mock_cp.cuda.stream.get_current_stream.return_value = mock_stream
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Mock post-defrag state capture
        memory_manager._capture_enhanced_memory_state = Mock(side_effect=[
            {'fragmentation_score': 0.2}  # Post-defrag state
        ])
        
        memory_state = {'fragmentation_score': 0.8}  # Pre-defrag state
        
        result = memory_manager._execute_memory_defragmentation(memory_state)
        
        # Verify defragmentation operations
        mock_mempool.free_all_blocks.assert_called_once()
        assert mock_gc.collect.call_count == 2  # Multiple GC passes
        mock_stream.synchronize.assert_called_once()
        
        # Verify result
        assert result['type'] == 'defragmentation'
        assert result['success'] is True
        assert 'fragmentation_improvement' in result
        assert result['fragmentation_improvement'] > 0  # Should show improvement
    
    def test_check_enhanced_gpu_memory_before_gp_gpu_disabled(self, mock_gpu_organizer):
        """Test enhanced memory check when GPU is disabled"""
        
        mock_gpu_organizer.use_gpu = False
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        result = memory_manager.check_enhanced_gpu_memory_before_gp("TEST_GP", "test_context")
        
        assert result['status'] == 'cpu_mode'
        assert result['action'] == 'none'
        assert result['enhanced'] is False
    
    def test_check_enhanced_gpu_memory_before_gp_with_actions(self, mock_gpu_organizer):
        """Test enhanced memory check with cleanup actions"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Mock memory state capture to return critical state
        memory_manager._capture_enhanced_memory_state = Mock(return_value={
            'status': 'critical',
            'memory_pressure_score': 0.96,
            'fragmentation_score': 0.8,
            'fragmentation_analysis': {
                'defragmentation_recommended': True
            }
        })
        
        # Mock cleanup execution
        memory_manager._execute_emergency_cleanup = Mock(return_value={
            'type': 'emergency_cleanup',
            'success': True
        })
        
        memory_manager._execute_memory_defragmentation = Mock(return_value={
            'type': 'defragmentation',
            'success': True
        })
        
        # Mock other methods
        memory_manager._predict_memory_issues = Mock(return_value={})
        memory_manager._analyze_memory_fragmentation = Mock(return_value={
            'fragmentation_analysis': {'defragmentation_recommended': True}
        })
        memory_manager._generate_memory_optimizations = Mock(return_value=[])
        memory_manager._store_memory_snapshot = Mock()
        
        result = memory_manager.check_enhanced_gpu_memory_before_gp("TEST_GP", "test_context")
        
        # Should execute emergency cleanup due to critical status
        memory_manager._execute_emergency_cleanup.assert_called_once()
        memory_manager._execute_memory_defragmentation.assert_called_once()
        
        # Verify result includes actions taken
        assert 'actions_taken' in result
        assert result['actions_count'] == 2
        assert result['action'] == 'enhanced_management'
    
    def test_get_enhanced_memory_health_report_no_data(self, mock_gpu_organizer):
        """Test memory health report with no recent data"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        report = memory_manager.get_enhanced_memory_health_report()
        
        assert report['status'] == 'no_recent_data'
        assert 'No recent memory snapshots' in report['message']
        assert 'Start background monitoring' in report['recommendations'][0]
    
    def test_get_enhanced_memory_health_report_with_data(self, mock_gpu_organizer):
        """Test memory health report with data"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Add some mock snapshots
        current_time = time.time()
        for i in range(10):
            snapshot = MemoryUsageSnapshot(
                timestamp=current_time - (i * 60),  # Last 10 minutes
                operation_context=f"test_operation_{i}",
                device_usage_ratio=0.6 + (i * 0.02),  # Increasing usage
                pool_usage_ratio=0.5 + (i * 0.01),
                free_blocks=50 - i,
                fragmentation_risk="moderate",
                memory_pressure_score=0.7 + (i * 0.01),  # Increasing pressure
                allocation_efficiency=0.8 - (i * 0.01),  # Decreasing efficiency
                cleanup_frequency=1.0,
                predicted_usage_trend="increasing"
            )
            memory_manager.memory_snapshots.append(snapshot)
        
        # Add some cleanup events
        cleanup_event = MemoryCleanupEvent(
            timestamp=current_time - 300,  # 5 minutes ago
            cleanup_type='proactive',
            trigger_reason='elevated_pressure',
            memory_freed_gb=0.5,
            cleanup_duration=0.1,
            effectiveness_score=0.8,
            pre_cleanup_usage=0.8,
            post_cleanup_usage=0.6,
            fragmentation_improvement=0.1
        )
        memory_manager.cleanup_events.append(cleanup_event)
        
        report = memory_manager.get_enhanced_memory_health_report()
        
        # Verify report structure
        assert 'status' in report
        assert 'health_score' in report
        assert 'snapshot_count' in report
        assert 'metrics' in report
        assert 'recent_activity' in report
        assert 'recommendations' in report
        
        # Verify metrics
        metrics = report['metrics']
        assert 'average_memory_pressure' in metrics
        assert 'pressure_trend' in metrics
        assert 'cleanup_effectiveness' in metrics
        
        # Verify recent activity
        activity = report['recent_activity']
        assert activity['cleanup_events'] == 1
        assert activity['proactive_cleanups'] == 1
        
        # Should have some recommendations based on trends
        assert len(report['recommendations']) > 0
    
    def test_calculate_memory_health_score(self, mock_gpu_organizer):
        """Test memory health score calculation"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test excellent health (low pressure, low fragmentation, high efficiency)
        score = memory_manager._calculate_memory_health_score(
            avg_pressure=0.2,
            avg_fragmentation=0.1,
            avg_efficiency=0.9
        )
        assert score > 0.9
        
        # Test poor health (high pressure, high fragmentation, low efficiency)
        score = memory_manager._calculate_memory_health_score(
            avg_pressure=0.9,
            avg_fragmentation=0.8,
            avg_efficiency=0.2
        )
        assert score < 0.3
        
        # Test moderate health
        score = memory_manager._calculate_memory_health_score(
            avg_pressure=0.6,
            avg_fragmentation=0.4,
            avg_efficiency=0.6
        )
        assert 0.4 < score < 0.8
    
    def test_determine_memory_health_status(self, mock_gpu_organizer):
        """Test memory health status determination"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Test excellent status
        status = memory_manager._determine_memory_health_status(0.95)
        assert status == 'excellent'
        
        # Test good status
        status = memory_manager._determine_memory_health_status(0.75)
        assert status == 'good'
        
        # Test critical status
        status = memory_manager._determine_memory_health_status(0.2)
        assert status == 'critical_issues'
    
    def test_store_memory_snapshot(self, mock_gpu_organizer):
        """Test storing memory snapshot for pattern analysis"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        memory_state = {
            'memory_pressure_score': 0.7,
            'fragmentation_score': 0.4
        }
        
        memory_manager._store_memory_snapshot(memory_state, "TEST_GP", "test_operation")
        
        # Should add to rolling history
        assert len(memory_manager.memory_history) == 1
        assert memory_manager.memory_history[0] == memory_state
        
        # Should track usage patterns
        context_key = "test_operation:TEST_GP"
        assert context_key in memory_manager.usage_patterns
        assert memory_manager.usage_patterns[context_key] == [0.7]
    
    def test_usage_patterns_size_limit(self, mock_gpu_organizer):
        """Test usage patterns maintain size limit"""
        
        memory_manager = EnhancedGPUMemoryManager(mock_gpu_organizer)
        
        # Add more than the limit (20) of usage patterns
        for i in range(25):
            memory_state = {'memory_pressure_score': 0.5 + (i * 0.01)}
            memory_manager._store_memory_snapshot(memory_state, "TEST_GP", "test_operation")
        
        # Should maintain size limit
        context_key = "test_operation:TEST_GP"
        assert len(memory_manager.usage_patterns[context_key]) == 20