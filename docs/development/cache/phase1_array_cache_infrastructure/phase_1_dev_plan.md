# Phase 1: Array Cache Infrastructure Development Plan

## 🎯 Phase Objective

Implement the numpy array cache management system and core array-focused data structures that form the foundation for the entire array batch processing architecture. Focus on efficient numpy array serialization, 1TB cache management, contract-specific array storage, and integrated memory management.

## 📋 Phase Components

### **1. DiskCacheManager Array Implementation**
**File**: `src/optimization/core_data_structures.py`
**Priority**: Critical Path

#### **Core Array Functionality**
```python
class DiskCacheManager:
    def __init__(self, contract_name: str, max_cache_gb: float = 1000.0)
    
    # Numpy Array Cache Methods
    def save_array(self, granularity: str, gp_type: str, signature: str, array_data: ArrayResult) -> None
    def load_array(self, granularity: str, gp_type: str, signature: str) -> ArrayResult
    def array_exists(self, granularity: str, gp_type: str, signature: str) -> bool
    
    # Final Results and Metadata
    def save_assembled_arrays(self, array_results: Dict[str, np.ndarray], filename: str) -> None
    def save_metadata(self, combinations: List[Dict[str, Any]]) -> None
    
    # Array Cache Management
    def clear_array_cache(self) -> None
    def estimate_array_cache_size_gb(self) -> float
    def get_array_cache_usage(self) -> float
```

#### **Array Implementation Requirements**
- **Array Directory Structure**: Contract-specific array cache folders with granularity/gp_type organization
- **Array Serialization**: Robust numpy array pickle handling with error recovery
- **Array File Operations**: Atomic array saves to prevent corruption of .pkl files
- **Array Size Monitoring**: Accurate numpy array disk space calculation for 1TB management
- **Array Types**: Support GP1 dict of arrays, GP2-GP14 individual arrays

### **2. Array-Focused Data Classes**
**File**: `src/optimization/core_data_structures.py`

#### **Required Array Classes**
```python
@dataclass
class PriceData:
    """Simple wrapper for price input data"""
    price_df: pd.DataFrame  # DataFrame with 'price' column and timestamp index
    symbol: str = "EURUSD"
    timeframe: str = "1min"

@dataclass
class CombinationParameters:
    """Simple container for combination parameters for array generation"""
    combo_id: str
    macd_params: Dict[str, int]  # {'fast': 12, 'slow': 26, 'signal': 9}
    atr_period: int
    granularity: str = '15min'
    bias_thresholds: Dict[str, float] = None
    position_thresholds: Dict[str, float] = None
    sl_ratio: float = 0.02
    sl_tp_ratio: float = 2.0

# Array Type Aliases for GP Functions
ArrayResult = Union[np.ndarray, Dict[str, np.ndarray]]  # GP function return types
OHLCArrays = Dict[str, np.ndarray]  # GP1 special case
FeatureArray = np.ndarray  # GP2-GP14: Single numpy arrays

@dataclass
class ArrayCacheEntry:
    """Container for cached numpy array with metadata"""
    gp_type: str
    signature: str
    array_data: ArrayResult
    array_shape: tuple
    parameters: Dict[str, Any]
    generation_time_ms: float = 0.0
```

### **3. ArrayCacheSignatureGenerator**
**File**: `src/optimization/core_data_structures.py`

#### **Core Array Signature Functionality**
```python
class ArrayCacheSignatureGenerator:
    """Signature generation for array cache keys - simple and consistent"""
    
    @staticmethod
    def create_array_signature(gp_type: str, granularity: str, **params) -> str:
        """Create array cache signature for disk storage"""
```

### **4. UltraSimpleDiskCacheManager Implementation**
**File**: `src/optimization/core_data_structures.py`

#### **Integrated Memory Management**
```python
class UltraSimpleDiskCacheManager:
    """
    Ultra-simple disk cache management for GPOrganizer batch processing
    
    Strategy: When disk cache gets full, clear entire cache/ directory and start fresh.
    Works with batch processing to regenerate cache entries from unique parameter sets.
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
    
    def check_disk_cache_and_evict_if_needed(self) -> None:
        """Ultra-simple disk cache check with progressive thresholds"""
    
    def get_cache_statistics(self) -> Dict[str, Any]:
        """Get comprehensive disk cache statistics with detailed breakdowns"""
    
    def estimate_cache_size(self) -> float:
        """Estimate total cache size in GB with caching for performance"""
```

#### **Advanced Cache Management Features**
```python
def estimate_processing_cache_requirements(self, combinations: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Estimate cache requirements before processing starts
    
    Helps determine if cache clearing might be needed during processing
    """
```

### **5. Array Parameter Extraction & Standardization**
**File**: `src/optimization/core_data_structures.py`

#### **Array Parameter Extraction**
```python
class StandardParameterExtractor:
    """CRITICAL: Standardized parameter extraction for consistent array signatures"""
    @staticmethod
    def get_granularity(combination: Dict[str, Any]) -> str
    def get_macd_params(combination: Dict[str, Any]) -> Dict[str, int]
    def get_atr_period(combination: Dict[str, Any]) -> int
    def get_bias_thresholds(combination: Dict[str, Any]) -> Dict[str, float]
    def get_position_thresholds(combination: Dict[str, Any]) -> Dict[str, float]
    def get_sl_ratio(combination: Dict[str, Any]) -> float
    def get_sl_tp_ratio(combination: Dict[str, Any]) -> float
    
    @staticmethod
    def extract_parameters_from_combination(combination: Dict[str, Any]) -> Dict[str, Any]:
        """Extract all parameters needed for array batch processing signatures"""
```

## 🧪 Phase 1 Testing Strategy

### **Unit Tests**
**File**: `tests/test_core_data_structures.py`

```python
class TestDiskCacheManager:
    def test_directory_creation(self):
        # Test automatic directory creation for different contracts
        
    def test_save_load_cycle(self):
        # Test save/load with various numpy array types
        
    def test_array_cache_existence_checks(self):
        # Test array cache existence validation
        
    def test_signature_generation(self):
        # Test collision resistance and consistency

class TestParameterExtraction:
    def test_consistent_extraction(self):
        # Test parameter extraction consistency
        
    def test_default_values(self):
        # Test default value handling

class TestMemoryManagement:
    def test_cache_threshold_triggers(self):
        # Test warning and clearing thresholds work correctly
        
    def test_cache_clearing_effectiveness(self):
        # Test cache clearing actually frees space
        
    def test_cache_size_estimation(self):
        # Test cache size estimation accuracy
```

### **Integration Tests**
**File**: `tests/test_cache_integration.py`

```python
class TestCacheIntegration:
    def test_multiple_contracts(self):
        # Test simultaneous cache operations for different contracts
        
    def test_large_array_handling(self):
        # Test with realistic numpy array sizes
        
    def test_error_recovery(self):
        # Test corruption recovery and error handling
```

## 🚨 Phase 1 Risk Mitigation

### **Risk 1: Windows Path Issues**
**Mitigation Strategy**:
- Test with actual Windows paths immediately
- Use `pathlib.Path` consistently
- Validate special characters in contract names

### **Risk 2: Numpy Array Serialization Issues**
**Mitigation Strategy**:
- Test with various numpy array data types and shapes
- Implement error recovery for corrupted files
- Add file integrity checks

### **Risk 3: Memory Management Performance**
**Mitigation Strategy**:
- Profile cache size estimation with large arrays
- Optimize threshold monitoring performance
- Test cache clearing efficiency

## ✅ Phase 1 Success Criteria

### **Functional Requirements**
- [ ] DiskCacheManager creates proper array directory structure
- [ ] Array save/load cycle works with all numpy array types
- [ ] Array cache existence checks are accurate and fast
- [ ] Parameter extraction is consistent across combinations
- [ ] Array signature generation produces unique, collision-resistant keys
- [ ] UltraSimpleDiskCacheManager properly monitors 1TB limit

### **Performance Requirements**
- [ ] Array save/load operations complete within 100ms for typical GP results
- [ ] Cache size estimation completes within 1 second
- [ ] Memory monitoring adds minimal overhead to operations
- [ ] Cache clearing completes within reasonable time (< 30 seconds for 1TB)

### **Integration Requirements**
- [ ] Multiple contracts can operate simultaneously with array isolation
- [ ] Error recovery works for corrupted cache files
- [ ] Memory usage remains stable during operations
- [ ] Cache threshold monitoring triggers appropriately

## 🔄 Phase 1 Implementation Order

1. **Day 1-2**: Implement DiskCacheManager core array functionality
2. **Day 3**: Implement array-focused data classes and parameter extraction
3. **Day 4**: Implement array signature generation with collision testing
4. **Day 5**: Implement UltraSimpleDiskCacheManager with memory management
5. **Day 6**: Integration testing and cache performance optimization
6. **Day 7**: Risk mitigation validation and edge case testing

## 📊 Phase 1 Deliverables

### **Code Files**
- `src/optimization/core_data_structures.py` - Complete array cache infrastructure
- `tests/test_core_data_structures.py` - Comprehensive unit tests
- `tests/test_cache_integration.py` - Integration test suite
- `tests/test_memory_management.py` - Memory management test suite

### **Documentation**
- Array cache infrastructure implementation notes
- Memory management strategy and threshold configuration
- Performance benchmarks and optimization findings
- Risk mitigation validation results

### **Validation Results**
- All success criteria checkpoints passed
- Performance requirements met
- Memory management effectiveness validated
- Array reuse architecture foundation established

---

**Next Phase**: Phase 2 - Batch Array Processing Framework (`phase2_batch_array_processing/phase2_dev_plan.md`)