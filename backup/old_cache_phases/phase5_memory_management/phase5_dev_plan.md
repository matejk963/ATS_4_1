# Phase 5: Memory Management Development Plan

## 🎯 Phase Objective

Implement robust disk cache management with the UltraSimpleDiskCacheManager that monitors disk usage, manages the 1TB cache limit, and provides intelligent cache clearing when storage gets full.

## 📋 Phase Components

### **1. UltraSimpleDiskCacheManager Implementation**
**File**: `src/optimization/core_data_structures.py`

#### **Core Class Structure**
```python
class UltraSimpleDiskCacheManager:
    """
    Ultra-simple disk cache management for GPOrganizer batch processing
    
    Strategy: When disk cache gets full, clear the entire cache/ directory and start fresh.
    This works because batch processing can regenerate cache entries from unique parameter sets.
    """
    
    def __init__(self, gp_organizer, contract_name: str, max_cache_gb: float = 1000.0):
        self.gp_organizer = gp_organizer
        self.contract_name = contract_name
        self.max_cache_gb = max_cache_gb
        self.disk_cache_manager = DiskCacheManager(contract_name, max_cache_gb)
        
        # Cache monitoring configuration
        self.warning_threshold = 0.7   # 70% - start monitoring
        self.clearing_threshold = 0.8  # 80% - clear cache
        self.monitoring_enabled = True
        
        # Statistics tracking
        self.cache_clears_count = 0
        self.last_cache_clear_time = None
        self.monitoring_start_time = time.time()
```

#### **Core Memory Management Methods**
```python
def check_disk_cache_and_evict_if_needed(self):
    """
    Ultra-simple disk cache check with progressive thresholds
    
    Thresholds:
    - 70%: Start detailed monitoring and warnings
    - 80%: Clear entire cache/ directory
    """
    
    if not self.monitoring_enabled:
        return
    
    current_usage_gb = self.disk_cache_manager.get_current_memory_usage()
    usage_percentage = (current_usage_gb / self.max_cache_gb) * 100
    
    if usage_percentage >= self.clearing_threshold * 100:
        print(f"🚨 CACHE FULL: {current_usage_gb:.1f}GB ({usage_percentage:.1f}%) - clearing cache/ directory")
        self._clear_disk_cache()
        
    elif usage_percentage >= self.warning_threshold * 100:
        print(f"⚠️  Cache usage: {current_usage_gb:.1f}GB ({usage_percentage:.1f}%) - approaching limit")
        self._log_cache_breakdown()
    
    else:
        # Normal operation - log every 100 cache operations
        if hasattr(self, '_cache_operation_count'):
            self._cache_operation_count += 1
            if self._cache_operation_count % 100 == 0:
                print(f"💾 Cache usage: {current_usage_gb:.1f}GB ({usage_percentage:.1f}%)")
        else:
            self._cache_operation_count = 1

def _clear_disk_cache(self):
    """
    Ultra-simple eviction: clear entire cache/ directory
    
    Benefits of complete clearing:
    - Simple implementation
    - No partial state corruption
    - Batch processing can regenerate from parameter sets
    - Predictable memory management
    """
    
    start_time = time.time()
    
    # Get pre-clear statistics
    pre_clear_stats = self.get_cache_statistics()
    
    # Clear all GP caches from disk
    self.disk_cache_manager.clear_cache()
    
    # Update tracking
    self.cache_clears_count += 1
    self.last_cache_clear_time = time.time()
    clearing_time = self.last_cache_clear_time - start_time
    
    # Log detailed clearing information
    print(f"🗑️  Cache cleared in {clearing_time:.2f}s")
    print(f"   📊 Freed: {pre_clear_stats['current_usage_gb']:.1f}GB")
    print(f"   📁 Removed: {pre_clear_stats['total_cache_entries']} cache files")
    print(f"   🔢 Total clears this session: {self.cache_clears_count}")
    
    # Force garbage collection to free Python memory
    import gc
    gc.collect()

def _log_cache_breakdown(self):
    """Log detailed cache usage breakdown when approaching limits"""
    
    stats = self.get_cache_statistics()
    
    print(f"📋 Cache Breakdown:")
    print(f"   💾 Total usage: {stats['current_usage_gb']:.1f}GB / {stats['max_cache_gb']:.0f}GB")
    print(f"   📁 Total files: {stats['total_cache_entries']}")
    
    if 'granularity_breakdown' in stats:
        print(f"   📊 By granularity:")
        for granularity, count in sorted(stats['granularity_breakdown'].items()):
            print(f"      {granularity}: {count} files")
    
    if 'gp_breakdown' in stats:
        print(f"   🔧 By GP type:")
        for gp_type, count in sorted(stats['gp_breakdown'].items()):
            print(f"      {gp_type}: {count} files")
```

#### **Cache Statistics and Monitoring**
```python
def get_cache_statistics(self) -> Dict[str, Any]:
    """Get comprehensive disk cache statistics with detailed breakdowns"""
    
    current_usage = self.disk_cache_manager.get_current_memory_usage()
    usage_percentage = (current_usage / self.max_cache_gb) * 100
    
    # Initialize counters
    total_cache_entries = 0
    granularity_breakdown = {}
    gp_breakdown = {}
    file_size_breakdown = {'small': 0, 'medium': 0, 'large': 0}  # <1MB, 1-10MB, >10MB
    
    # Analyze cache directory structure
    cache_path = self.disk_cache_manager.cache_path
    if cache_path.exists():
        for granularity_dir in cache_path.iterdir():
            if granularity_dir.is_dir():
                granularity_entries = 0
                
                for gp_dir in granularity_dir.iterdir():
                    if gp_dir.is_dir():
                        pkl_files = list(gp_dir.glob("*.pkl"))
                        gp_entries = len(pkl_files)
                        
                        # Count entries
                        granularity_entries += gp_entries
                        gp_breakdown[gp_dir.name] = gp_breakdown.get(gp_dir.name, 0) + gp_entries
                        
                        # Analyze file sizes
                        for pkl_file in pkl_files:
                            file_size_mb = pkl_file.stat().st_size / (1024**2)
                            if file_size_mb < 1:
                                file_size_breakdown['small'] += 1
                            elif file_size_mb <= 10:
                                file_size_breakdown['medium'] += 1
                            else:
                                file_size_breakdown['large'] += 1
                
                total_cache_entries += granularity_entries
                if granularity_entries > 0:
                    granularity_breakdown[granularity_dir.name] = granularity_entries
    
    # Calculate session statistics
    session_duration = time.time() - self.monitoring_start_time
    
    return {
        'current_usage_gb': current_usage,
        'max_cache_gb': self.max_cache_gb,
        'usage_percentage': usage_percentage,
        'total_cache_entries': total_cache_entries,
        'granularity_breakdown': granularity_breakdown,
        'gp_breakdown': gp_breakdown,
        'file_size_breakdown': file_size_breakdown,
        'session_stats': {
            'cache_clears_count': self.cache_clears_count,
            'session_duration_hours': session_duration / 3600,
            'last_cache_clear': self.last_cache_clear_time,
            'monitoring_enabled': self.monitoring_enabled
        },
        'threshold_info': {
            'warning_threshold': self.warning_threshold,
            'clearing_threshold': self.clearing_threshold,
            'warning_gb': self.max_cache_gb * self.warning_threshold,
            'clearing_gb': self.max_cache_gb * self.clearing_threshold
        }
    }

def estimate_cache_size(self) -> float:
    """Estimate total cache size in GB with caching for performance"""
    
    # Cache size estimation for 1 minute to avoid repeated disk scanning
    if hasattr(self, '_cached_size_estimate') and hasattr(self, '_cache_estimate_time'):
        if time.time() - self._cache_estimate_time < 60:  # 1 minute cache
            return self._cached_size_estimate
    
    estimated_size = self.disk_cache_manager.estimate_cache_size_gb()
    
    # Cache the result
    self._cached_size_estimate = estimated_size
    self._cache_estimate_time = time.time()
    
    return estimated_size
```

### **2. Integration with GPOrganizer**
**File**: `src/optimization/gp_organizer.py`

#### **Memory Management Integration**
```python
def process_all_combinations(self, combinations: List[Dict[str, Any]], market_data: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Enhanced batch processing with integrated memory management
    """
    
    print(f"🎯 Processing {len(combinations)} combinations in batch mode")
    
    # Initial memory check
    self.memory_manager.check_disk_cache_and_evict_if_needed()
    
    # Store raw market data
    self.raw_market_data = market_data
    
    # Phase 1: Extract parameters
    print("📊 Phase 1: Extracting unique parameters")
    all_params = self._extract_all_parameters(combinations)
    
    # Phase 2: Batch processing with memory monitoring
    print("🔄 Phase 2: Processing all GPs in batch mode")
    self._process_all_gps_batch_with_monitoring(all_params)
    
    # Phase 3: Result assembly
    print("🔗 Phase 3: Assembling results")
    final_results = self._assemble_and_save_results_with_monitoring(combinations)
    
    # Final memory summary
    final_stats = self.memory_manager.get_cache_statistics()
    print(f"✅ Processing complete - Final cache usage: {final_stats['current_usage_gb']:.1f}GB ({final_stats['usage_percentage']:.1f}%)")
    
    return final_results

def _process_all_gps_batch_with_monitoring(self, all_params: Dict[str, Set]):
    """
    Process all GPs with memory monitoring at each major stage
    """
    
    # Memory check before each major GP group
    gp_groups = [
        ("Foundation GPs (1-3)", lambda: [
            self._process_gp1_batch(all_params['granularities']),
            self._process_gp2_batch(all_params['atr_params']),
            self._process_gp3_batch(all_params['ma_params'])
        ]),
        ("MACD Chain (4-7)", lambda: [
            self._process_gp4_batch(all_params['macd_line_params']),
            self._process_gp5_batch(all_params['macd_candle_params']),
            self._process_gp6_batch(all_params['macd_signal_params']),
            self._process_gp7_batch(all_params['macd_hist_params'])
        ]),
        ("Swing Analysis (8-9)", lambda: [
            self._process_gp8_batch(all_params['swing_params']),
            self._process_gp9_batch(all_params['position_params'])
        ]),
        ("Advanced Analysis (10-12)", lambda: [
            self._process_gp10_batch(all_params['norm_macd_params']),
            self._process_gp11_batch(all_params['bias_params']),
            self._process_gp12_batch(all_params['signal_params'])
        ]),
        ("Risk Management (13-14)", lambda: [
            self._process_gp13_batch(all_params['tp_ratio_params']),
            self._process_gp14_batch(all_params['sl_tp_params'])
        ])
    ]
    
    for group_name, process_func in gp_groups:
        print(f"   {group_name}")
        
        # Check memory before processing group
        self.memory_manager.check_disk_cache_and_evict_if_needed()
        
        # Process the GP group
        process_func()
        
        # Optional: Force garbage collection after each group
        import gc
        gc.collect()

def _assemble_and_save_results_with_monitoring(self, combinations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Result assembly with memory monitoring and batch saving
    """
    
    final_results = []
    batch_size = 50  # Process in batches to manage memory
    
    for i in range(0, len(combinations), batch_size):
        batch = combinations[i:i + batch_size]
        batch_end = min(i + batch_size, len(combinations))
        
        print(f"   📦 Assembling batch {i//batch_size + 1}: combinations {i+1}-{batch_end}")
        
        # Check memory before each batch
        self.memory_manager.check_disk_cache_and_evict_if_needed()
        
        # Process batch
        for j, combination in enumerate(batch):
            result = self._assemble_combination_result(combination)
            combo_id = combination.get('combo_id', f"combo_{i + j}")
            self.disk_cache_manager.save_final_result(result, combo_id)
            final_results.append(result)
        
        # Optional: Garbage collection after each batch
        import gc
        gc.collect()
    
    # Save metadata
    self.disk_cache_manager.save_metadata(combinations)
    
    return final_results
```

### **3. Advanced Memory Management Features**

#### **Predictive Cache Management**
```python
def estimate_processing_cache_requirements(self, combinations: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Estimate cache requirements before processing starts
    
    Helps determine if cache clearing might be needed during processing
    """
    
    # Extract unique parameters
    all_params = self._extract_all_parameters_preview(combinations)
    
    # Estimate cache size for each GP type
    estimates = {}
    
    # Foundation estimates (based on granularities)
    granularity_count = len(all_params['granularities'])
    estimates['candles'] = granularity_count * 0.1  # ~100MB per granularity candles
    estimates['atr'] = len(all_params['atr_params']) * 0.05  # ~50MB per ATR computation
    estimates['ma_lines'] = len(all_params['ma_params']) * 0.05  # ~50MB per MA computation
    
    # MACD chain estimates
    estimates['macd_chain'] = len(all_params['macd_signal_params']) * 0.2  # ~200MB per MACD signal set
    
    # Advanced analysis estimates
    estimates['advanced_analysis'] = len(all_params['signal_params']) * 0.1  # ~100MB per signal set
    
    # Risk management estimates (minimal)
    estimates['risk_management'] = len(all_params['tp_ratio_params']) * 0.001  # ~1MB per ratio set
    
    total_estimated = sum(estimates.values())
    
    return {
        'detailed_estimates': estimates,
        'total_estimated_gb': total_estimated,
        'current_usage_gb': self.disk_cache_manager.get_current_memory_usage(),
        'available_space_gb': self.max_cache_gb - self.disk_cache_manager.get_current_memory_usage(),
        'clearing_likely': total_estimated > (self.max_cache_gb * 0.6),  # If estimates exceed 60% of limit
        'recommendations': self._generate_cache_recommendations(total_estimated)
    }

def _generate_cache_recommendations(self, estimated_usage: float) -> List[str]:
    """Generate recommendations based on estimated cache usage"""
    
    recommendations = []
    current_usage = self.disk_cache_manager.get_current_memory_usage()
    available = self.max_cache_gb - current_usage
    
    if estimated_usage > available:
        recommendations.append("🚨 Pre-clear cache before processing - estimated usage exceeds available space")
    
    if estimated_usage > self.max_cache_gb * 0.8:
        recommendations.append("⚠️  Large processing job - expect cache clearing during processing")
    
    if estimated_usage > self.max_cache_gb * 0.5:
        recommendations.append("💡 Consider processing in smaller batches to avoid cache clearing")
    
    if len(recommendations) == 0:
        recommendations.append("✅ Processing should complete without cache clearing")
    
    return recommendations
```

## 🧪 Phase 5 Testing Strategy

### **Memory Management Testing**
**File**: `tests/test_memory_management.py`

```python
class TestMemoryManagement:
    def test_cache_threshold_triggers(self):
        # Test warning and clearing thresholds work correctly
        manager = UltraSimpleDiskCacheManager(None, "TEST_THRESHOLDS", max_cache_gb=1.0)
        
        # Fill cache to trigger warnings and clearing
        # Validate threshold behavior
    
    def test_cache_clearing_effectiveness(self):
        # Test cache clearing actually frees space
        manager = UltraSimpleDiskCacheManager(None, "TEST_CLEARING", max_cache_gb=1.0)
        
        # Fill cache, trigger clearing, verify space freed
    
    def test_large_batch_processing(self):
        # Test processing that exceeds cache limits
        combinations = create_large_combination_set(500)  # Designed to exceed 1TB
        
        organizer = GPOrganizer("TEST_LARGE", max_cache_gb=1.0)  # Small limit for testing
        
        # Should complete successfully with automatic cache management
        results = organizer.process_all_combinations(combinations, sample_data)
        assert len(results) == 500
    
    def test_memory_estimation_accuracy(self):
        # Test cache requirement estimation accuracy
        combinations = create_known_size_combinations()
        
        manager = UltraSimpleDiskCacheManager(None, "TEST_ESTIMATION")
        estimates = manager.estimate_processing_cache_requirements(combinations)
        
        # Process and compare actual vs estimated usage
        # Validate estimation accuracy within reasonable bounds
```

## 🚨 Phase 5 Risk Mitigation

### **Risk 1: Disk I/O Performance During Clearing**
**Mitigation**: Optimize cache clearing operations and monitor performance
**Validation**: Test clearing performance with large cache directories

### **Risk 2: Cache Clearing During Critical Processing**
**Mitigation**: Implement predictive analysis and pre-clearing recommendations
**Validation**: Test with processing jobs that exceed cache limits

### **Risk 3: Inaccurate Size Estimation**
**Mitigation**: Calibrate estimation with real-world data sizes
**Validation**: Compare estimated vs actual cache usage across various scenarios

## ✅ Phase 5 Success Criteria

### **Functional Requirements**
- [ ] UltraSimpleDiskCacheManager properly monitors 1TB cache limit
- [ ] Cache clearing triggered at 80% threshold and completes successfully
- [ ] Cache statistics provide accurate breakdowns by granularity and GP type
- [ ] Memory management integrated with batch processing workflow

### **Performance Requirements**
- [ ] Cache size estimation completes within 1 second
- [ ] Cache clearing completes within reasonable time (< 30 seconds for 1TB)
- [ ] Memory monitoring adds minimal overhead to batch processing

### **Integration Requirements**
- [ ] Large batch processing jobs complete successfully with automatic cache management
- [ ] Cache clearing doesn't corrupt ongoing processing
- [ ] Multiple contracts can be processed with proper cache isolation

## 🔄 Phase 5 Implementation Order

1. **Day 1**: Implement core UltraSimpleDiskCacheManager with threshold monitoring
2. **Day 2**: Implement cache clearing and statistics collection
3. **Day 3**: Integrate memory management with GPOrganizer batch processing
4. **Day 4**: Implement predictive cache management and estimation features
5. **Day 5**: Comprehensive testing with large batch processing scenarios
6. **Day 6-7**: Performance optimization and edge case handling

## 📊 Phase 5 Deliverables

### **Code Files**
- `src/optimization/core_data_structures.py` - UltraSimpleDiskCacheManager implementation
- `src/optimization/gp_organizer.py` - Integrated memory management
- `tests/test_memory_management.py` - Memory management test suite

### **Documentation**
- Memory management strategy and threshold configuration
- Cache clearing performance benchmarks
- Predictive analysis accuracy validation

### **Validation Results**
- 1TB cache limit properly enforced
- Cache clearing performance acceptable
- Large batch processing scenarios validated

---

**Next Phase**: Phase 6 - Integration & Performance Testing (`phase6_integration_testing/phase6_dev_plan.md`)