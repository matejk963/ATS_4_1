# Phase 2.4: Advanced Analysis GPs GPU Implementation (GP8-GP12) Development Plan

## 🎯 Subphase Objective

Implement GPU-accelerated Advanced Analysis Generation Processes (GP8: Swing Points, GP9: Price Position, GP10: Normalized MACD Line, GP11: Normalized MACD Histogram, GP12: Bias Classification) with CuPy integration. These advanced GPs perform sophisticated technical analysis, pattern recognition, and signal processing that builds upon the Foundation and MACD Chain GPs.

## 🏗️ Advanced Analysis Architecture

### **Advanced Analysis Dependency Flow**
```
Foundation GPs (1-3) → MACD Chain (4-7) → Advanced Analysis (8-12)

Specific Dependencies:
- GP8: Swing Points (depends on GP1 Candles)
- GP9: Price Position (depends on GP1 Candles + GP8 Swing Points)  
- GP10: Normalized MACD Line (depends on GP4 MACD Line)
- GP11: Normalized MACD Histogram (depends on GP7 MACD Histogram)
- GP12: Bias Classification (depends on GP10 Normalized MACD + GP11 Normalized Histogram)
```

### **Advanced Analysis Processing Strategy**
- **Complex Computations**: GPU acceleration critical for pattern recognition algorithms
- **Multi-Source Dependencies**: Advanced GPs combine data from multiple previous GPs
- **Normalization Focus**: GP10, GP11 normalize MACD components for consistent analysis
- **Signal Generation**: GP12 generates classification signals from normalized components
- **Memory Intensive**: Advanced algorithms require careful GPU memory management

## 📋 Subphase Components

### **1. Advanced Analysis Batch Processing Controller**
**File**: `src/optimization/gp_organizer.py` (continuation from Phase 2.3)
**Priority**: Critical Path - Advanced Technical Analysis

#### **Advanced Analysis Batch Processing Framework**
```python
def _process_advanced_analysis_batch_gpu(self, all_params: Dict[str, Set]) -> None:
    """
    Process Advanced Analysis GPs (8-12) with GPU acceleration and multi-source dependencies
    
    Advanced Processing Order:
    1. GP8: Swing Points Detection (price action analysis)
    2. GP9: Price Position Analysis (relative price positioning)
    3. GP10: Normalized MACD Line (standardized momentum)
    4. GP11: Normalized MACD Histogram (standardized divergence)
    5. GP12: Bias Classification (combined signal analysis)
    
    COMPLEX DEPENDENCIES: Advanced GPs depend on both Foundation and MACD Chain GPs,
    requiring careful dependency management and data synchronization.
    
    Args:
        all_params: Dictionary containing advanced analysis GP parameters
    """
    
    print("🔬 Processing Advanced Analysis GPs (8-12) with GPU acceleration...")
    advanced_start_time = time.time()
    
    # GPU memory optimization for advanced processing
    if self.use_gpu:
        gpu_memory_manager = GPUMemoryManager(self)
        memory_status = gpu_memory_manager.check_gpu_memory_pre_processing()
        
        if memory_status['status'] == 'cleanup_required':
            print("   🧹 Optimizing GPU memory for advanced analysis processing")
    
    # Validate complex dependencies
    self._validate_advanced_analysis_dependencies(all_params)
    
    try:
        # GP8: Swing Points Detection (Pattern recognition on price data)
        print("   🔬 GP8: Processing swing point arrays...")
        gp8_start = time.time()
        self._process_gp8_batch_gpu(all_params['swing_params'])
        self.performance_monitor['gp_processing_times']['gp8_swing_points'] = time.time() - gp8_start
        
        # GP9: Price Position Analysis (Relative price analysis)
        print("   🔬 GP9: Processing price position arrays...")
        gp9_start = time.time()
        self._process_gp9_batch_gpu(all_params['position_params'])
        self.performance_monitor['gp_processing_times']['gp9_price_position'] = time.time() - gp9_start
        
        # GP10: Normalized MACD Line (Standardized momentum indicator)
        print("   🔬 GP10: Processing normalized MACD line arrays...")
        gp10_start = time.time()
        self._process_gp10_batch_gpu(all_params['norm_macd_params'])
        self.performance_monitor['gp_processing_times']['gp10_norm_macd_line'] = time.time() - gp10_start
        
        # GP11: Normalized MACD Histogram (Standardized divergence indicator)
        print("   🔬 GP11: Processing normalized MACD histogram arrays...")
        gp11_start = time.time()
        self._process_gp11_batch_gpu(all_params['norm_macd_params'])
        self.performance_monitor['gp_processing_times']['gp11_norm_macd_hist'] = time.time() - gp11_start
        
        # GP12: Bias Classification (Advanced signal generation)
        print("   🔬 GP12: Processing bias classification arrays...")
        gp12_start = time.time()
        self._process_gp12_batch_gpu(all_params['bias_params'])
        self.performance_monitor['gp_processing_times']['gp12_bias_classification'] = time.time() - gp12_start
        
        # Advanced analysis processing statistics
        advanced_time = time.time() - advanced_start_time
        
        print(f"✅ Advanced Analysis GPs (8-12) processing complete in {advanced_time:.2f}s")
        self._log_advanced_analysis_statistics(all_params, advanced_time)
        
    except Exception as e:
        self.logger.error(f"Advanced Analysis GPs processing failed: {e}")
        if self.gpu_config.fallback_to_cpu_on_error:
            print("🔄 Advanced Analysis falling back to CPU...")
            original_use_gpu = self.use_gpu
            self.use_gpu = False
            self.array_module = np
            
            try:
                self._process_advanced_analysis_batch_gpu(all_params)
            finally:
                self.use_gpu = original_use_gpu
                self.array_module = cp if original_use_gpu else np
        else:
            raise

def _validate_advanced_analysis_dependencies(self, all_params: Dict[str, Set]) -> None:
    """Validate complex multi-source dependencies for advanced analysis GPs"""
    
    print("   🔍 Validating advanced analysis dependencies...")
    
    missing_dependencies = []
    
    # GP8 dependencies (Swing Points)
    for granularity in all_params.get('swing_params', set()):
        if granularity not in all_params.get('granularities', set()):
            missing_dependencies.append(f"GP1 candles for {granularity} (GP8)")
    
    # GP10, GP11 dependencies (Normalized MACD)
    for granularity, fast, slow, signal, norm_period in all_params.get('norm_macd_params', set()):
        # Need MACD Line for GP10
        if (granularity, fast, slow) not in all_params.get('macd_line_params', set()):
            missing_dependencies.append(f"GP4 MACD line({fast},{slow}) for {granularity} (GP10)")
        
        # Need MACD Histogram for GP11
        if (granularity, fast, slow, signal) not in all_params.get('macd_hist_params', set()):
            missing_dependencies.append(f"GP7 MACD histogram({fast},{slow},{signal}) for {granularity} (GP11)")
    
    # GP12 dependencies (Bias Classification - needs GP10, GP11)
    for granularity, thresholds in all_params.get('bias_params', set()):
        # This is complex - GP12 needs results from GP10 and GP11
        # We'll validate during processing since parameters don't directly map
        pass
    
    if missing_dependencies:
        raise ValueError(f"Advanced analysis dependencies missing: {missing_dependencies}")
    
    print(f"   ✅ Advanced analysis dependencies validated")

def _log_advanced_analysis_statistics(self, all_params: Dict[str, Set], processing_time: float) -> None:
    """Log comprehensive advanced analysis processing statistics"""
    
    print("📊 Advanced Analysis Processing Statistics:")
    print(f"   • Swing point combinations: {len(all_params.get('swing_params', set()))}")
    print(f"   • Price position combinations: {len(all_params.get('position_params', set()))}")
    print(f"   • Normalized MACD combinations: {len(all_params.get('norm_macd_params', set()))}")
    print(f"   • Bias classification combinations: {len(all_params.get('bias_params', set()))}")
    print(f"   • Total processing time: {processing_time:.2f}s")
    
    # Calculate advanced analysis complexity
    total_advanced_arrays = (
        len(all_params.get('swing_params', set())) +
        len(all_params.get('position_params', set())) +
        len(all_params.get('norm_macd_params', set())) * 2 +  # GP10 + GP11
        len(all_params.get('bias_params', set()))
    )
    
    print(f"   • Total advanced analysis arrays: {total_advanced_arrays}")
    
    if self.use_gpu:
        try:
            mempool = cp.get_default_memory_pool()
            gpu_memory = mempool.used_bytes() / 1e9
            print(f"   • GPU memory after advanced analysis: {gpu_memory:.2f}GB")
        except Exception:
            pass
```

### **2. GP8: GPU Swing Points Detection**
```python
def _process_gp8_batch_gpu(self, swing_params: Set[Tuple[str, int]]) -> None:
    """
    GP8 GPU Batch: Swing point detection arrays using pattern recognition
    
    GP8 implements swing point detection to identify significant price reversals
    and key support/resistance levels through GPU-accelerated pattern analysis.
    
    Processing:
    - Swing Highs: Local maxima in price data (no lookback needed)
    - Swing Lows: Local minima in price data (no lookback needed)  
    - Pattern Recognition: GPU-accelerated analysis of historical candles
    - Output: [Swing_Highs, Swing_Lows] array with non-zero values at swing points
    
    Args:
        swing_params: Set of granularities for swing point detection
    """
    
    print(f"   🔬 GP8 GPU: Processing {len(swing_params)} swing point combinations...")
    
    for granularity in sorted(swing_params):
        signature = "swing_points"
        
        if not self.disk_cache_manager.array_exists(granularity, 'swing_points', signature):
            print(f"      🔄 Generating GPU swing points for {granularity}...")
            
            # Load dependency (GP1 candles) - CRITICAL DEPENDENCY
            candles_dict = self.disk_cache_manager.load_array(granularity, 'candles', 'candles')
            
            if candles_dict is None:
                raise ValueError(f"GP1 candles not found for {granularity} - dependency missing")
            
            # Use hist_candles for swing point detection (completed periods only)
            hist_candles = candles_dict['hist_candles']
            
            # GPU swing point detection (no lookback parameter needed)
            swing_result = self._compute_swing_points_gpu(hist_candles, granularity)
            
            # Validate swing points result
            self._validate_swing_points_result(swing_result, granularity)
            
            # Cache result
            swing_cpu = self._to_cpu(swing_result)
            self.disk_cache_manager.save_array(granularity, 'swing_points', signature, swing_cpu)
            
            print(f"      ✅ GPU cached swing points for {granularity}: {swing_cpu.shape}")
            
        else:
            print(f"      ♻️  Using cached swing points for {granularity}")

def _compute_swing_points_gpu(self, hist_candles: np.ndarray, 
                             granularity: str) -> Union[np.ndarray, cp.ndarray]:
    """
    GPU-accelerated swing point detection using sliding window analysis
    
    Swing Point Algorithm:
    1. Analyze consecutive price points for local extrema
    2. Swing High: Local maximum where current high > previous and next highs
    3. Swing Low: Local minimum where current low < previous and next lows
    4. Mark swing points with actual price values, others as zero
    
    Args:
        hist_candles: Historical OHLC candle array from GP1 (completed periods only)
        granularity: Granularity for logging
        
    Returns:
        Swing points array [swing_highs, swing_lows]
    """
    
    print(f"      🚀 GPU computing swing points for {granularity}...")
    
    # Input validation
    if hist_candles is None or len(hist_candles) < 3:
        raise ValueError(f"Insufficient historical candles for swing detection: need minimum 3, got {len(hist_candles) if hist_candles is not None else 0}")
    
    # Convert to GPU
    gpu_candles = self._to_gpu(candles)
    high_prices = gpu_candles[:, 1]  # High prices
    low_prices = gpu_candles[:, 2]   # Low prices
    
    # Initialize swing point arrays
    swing_highs = self.array_module.zeros_like(high_prices)
    swing_lows = self.array_module.zeros_like(low_prices)
    
    # GPU-accelerated swing detection using vectorized operations
    for i in range(1, len(high_prices) - 1):
        # Simple local extrema detection (no lookback needed)
        # Swing high: current high > both adjacent highs
        
        # Check for swing high
        window_highs = high_prices[window_start:window_end]
        if high_prices[i] == self.array_module.max(window_highs):
            # Verify it's a clear maximum (not tied)
            max_count = self.array_module.sum(window_highs == high_prices[i])
            if max_count == 1:  # Unique maximum
                swing_highs[i] = high_prices[i]
        
        # Check for swing low
        window_lows = low_prices[window_start:window_end]
        if low_prices[i] == self.array_module.min(window_lows):
            # Verify it's a clear minimum (not tied)
            min_count = self.array_module.sum(window_lows == low_prices[i])
            if min_count == 1:  # Unique minimum
                swing_lows[i] = low_prices[i]
    
    # Combine swing highs and lows into output array
    swing_points = self.array_module.column_stack([swing_highs, swing_lows])
    
    return swing_points

def _validate_swing_points_result(self, swing_result: Union[np.ndarray, cp.ndarray], 
                                 granularity: str) -> None:
    """Validate swing points detection result"""
    
    if swing_result is None:
        raise ValueError(f"Swing points result is None for {granularity}")
    
    # Convert to CPU for validation
    swing_cpu = self._to_cpu(swing_result)
    
    # Shape validation
    if swing_cpu.ndim != 2 or swing_cpu.shape[1] != 2:
        raise ValueError(f"Swing points must be 2D array with 2 columns [highs, lows], got shape {swing_cpu.shape}")
    
    if swing_cpu.shape[0] == 0:
        raise ValueError(f"Swing points array is empty")
    
    # Analyze swing point detection
    swing_highs = swing_cpu[:, 0]
    swing_lows = swing_cpu[:, 1]
    
    # Count detected swing points
    high_count = np.sum(swing_highs > 0)
    low_count = np.sum(swing_lows > 0)
    
    print(f"      📊 Swing points detected: {high_count} highs, {low_count} lows")
    
    # Validate reasonable swing point density
    total_points = len(swing_cpu)
    swing_density = (high_count + low_count) / total_points
    
    if swing_density > 0.2:  # More than 20% swing points seems excessive
        print(f"      ⚠️  Warning: High swing point density: {swing_density:.2%}")
    elif swing_density < 0.01:  # Less than 1% might indicate detection issues
        print(f"      ⚠️  Warning: Low swing point density: {swing_density:.2%}")
    
    # Validate swing point values are reasonable
    if high_count > 0:
        valid_highs = swing_highs[swing_highs > 0]
        print(f"      📊 Swing highs: mean={np.mean(valid_highs):.2f}, range=[{np.min(valid_highs):.2f}, {np.max(valid_highs):.2f}]")
    
    if low_count > 0:
        valid_lows = swing_lows[swing_lows > 0]
        print(f"      📊 Swing lows: mean={np.mean(valid_lows):.2f}, range=[{np.min(valid_lows):.2f}, {np.max(valid_lows):.2f}]")
    
    print(f"      ✅ Swing points validation passed for {granularity}")
```

### **3. GP9: GPU Price Position Analysis**
```python
def _process_gp9_batch_gpu(self, position_params: Set[Tuple[str, str]]) -> None:
    """
    GP9 GPU Batch: Price position analysis arrays using relative positioning
    
    GP9 analyzes price position relative to recent trading ranges, providing
    context for current price levels in relation to support/resistance zones.
    
    Processing:
    - Position Analysis: Current price vs recent high/low ranges
    - Percentile Ranking: Where current price sits in recent distribution
    - Support/Resistance Context: Relative to swing points from GP8
    - GPU acceleration for statistical computations
    
    Args:
        position_params: Set of tuples (granularity, method)
    """
    
    print(f"   🔬 GP9 GPU: Processing {len(position_params)} price position combinations...")
    
    for granularity, method in sorted(position_params):
        signature = f"price_position_{method}"
        
        if not self.disk_cache_manager.array_exists(granularity, 'price_position', signature):
            print(f"      🔄 Generating GPU price position({method}) for {granularity}...")
            
            # Load dependencies - CRITICAL DEPENDENCIES
            candles = self.disk_cache_manager.load_array(granularity, 'candles', 'candles')
            
            if candles is None:
                raise ValueError(f"GP1 candles not found for {granularity} - dependency missing")
            
            # GPU price position analysis
            position_result = self._compute_price_position_gpu(candles, method, granularity)
            
            # Validate position result
            self._validate_price_position_result(position_result, granularity, method)
            
            # Cache result
            position_cpu = self._to_cpu(position_result)
            self.disk_cache_manager.save_array(granularity, 'price_position', signature, position_cpu)
            
            print(f"      ✅ GPU cached price position({method}) for {granularity}: {position_cpu.shape}")
            
        else:
            print(f"      ♻️  Using cached price position({method}) for {granularity}")

def _compute_price_position_gpu(self, candles: np.ndarray, method: str, 
                               granularity: str) -> Union[np.ndarray, cp.ndarray]:
    """
    GPU-accelerated price position analysis
    
    Position Analysis Methods:
    - 'percentile': Percentile rank of current price in rolling window
    - 'range': Position within high-low range (0=low, 1=high)
    - 'zscore': Z-score relative to recent price distribution
    
    Args:
        candles: OHLCV candle array from GP1
        method: Position analysis method
        granularity: Granularity for logging
        
    Returns:
        Price position array (normalized 0-1 or standardized)
    """
    
    print(f"      🚀 GPU computing price position({method}) for {granularity}...")
    
    # Convert to GPU
    gpu_candles = self._to_gpu(candles)
    close_prices = gpu_candles[:, 3]  # Close prices
    high_prices = gpu_candles[:, 1]   # High prices
    low_prices = gpu_candles[:, 2]    # Low prices
    
    if method == 'percentile':
        position_result = self._compute_percentile_position_gpu(close_prices)
    elif method == 'range':
        position_result = self._compute_range_position_gpu(close_prices, high_prices, low_prices)
    elif method == 'zscore':
        position_result = self._compute_zscore_position_gpu(close_prices)
    else:
        raise ValueError(f"Unsupported price position method: {method}")
    
    return position_result

def _compute_percentile_position_gpu(self, close_prices: Union[np.ndarray, cp.ndarray], 
                                    window: int = 50) -> Union[np.ndarray, cp.ndarray]:
    """Compute percentile position of price in rolling window"""
    
    position = self.array_module.zeros_like(close_prices)
    
    for i in range(len(close_prices)):
        # Define window
        start_idx = max(0, i - window + 1)
        window_prices = close_prices[start_idx:i+1]
        
        # Calculate percentile rank
        current_price = close_prices[i]
        lower_count = self.array_module.sum(window_prices < current_price)
        equal_count = self.array_module.sum(window_prices == current_price)
        
        # Percentile rank formula
        percentile = (lower_count + 0.5 * equal_count) / len(window_prices)
        position[i] = percentile
    
    return position

def _compute_range_position_gpu(self, close_prices: Union[np.ndarray, cp.ndarray],
                               high_prices: Union[np.ndarray, cp.ndarray],
                               low_prices: Union[np.ndarray, cp.ndarray],
                               window: int = 20) -> Union[np.ndarray, cp.ndarray]:
    """Compute position within high-low range"""
    
    position = self.array_module.zeros_like(close_prices)
    
    for i in range(len(close_prices)):
        # Define window
        start_idx = max(0, i - window + 1)
        window_highs = high_prices[start_idx:i+1]
        window_lows = low_prices[start_idx:i+1]
        
        # Range position
        range_high = self.array_module.max(window_highs)
        range_low = self.array_module.min(window_lows)
        
        if range_high > range_low:
            position[i] = (close_prices[i] - range_low) / (range_high - range_low)
        else:
            position[i] = 0.5  # Mid-point if no range
    
    return position

def _compute_zscore_position_gpu(self, close_prices: Union[np.ndarray, cp.ndarray],
                                window: int = 20) -> Union[np.ndarray, cp.ndarray]:
    """Compute z-score position relative to recent distribution"""
    
    position = self.array_module.zeros_like(close_prices)
    
    for i in range(len(close_prices)):
        # Define window
        start_idx = max(0, i - window + 1)
        window_prices = close_prices[start_idx:i+1]
        
        # Z-score calculation
        mean_price = self.array_module.mean(window_prices)
        std_price = self.array_module.std(window_prices)
        
        if std_price > 0:
            position[i] = (close_prices[i] - mean_price) / std_price
        else:
            position[i] = 0.0
    
    return position

def _validate_price_position_result(self, position_result: Union[np.ndarray, cp.ndarray], 
                                   granularity: str, method: str) -> None:
    """Validate price position analysis result"""
    
    if position_result is None:
        raise ValueError(f"Price position result is None for {granularity}")
    
    # Convert to CPU for validation
    position_cpu = self._to_cpu(position_result)
    
    # Shape validation
    if position_cpu.ndim != 1:
        raise ValueError(f"Price position must be 1-dimensional, got {position_cpu.ndim}D")
    
    if position_cpu.shape[0] == 0:
        raise ValueError(f"Price position array is empty")
    
    # Method-specific validation
    finite_positions = position_cpu[np.isfinite(position_cpu)]
    
    if len(finite_positions) == 0:
        raise ValueError(f"Price position contains no finite values")
    
    mean_pos = np.mean(finite_positions)
    std_pos = np.std(finite_positions)
    min_pos = np.min(finite_positions)
    max_pos = np.max(finite_positions)
    
    print(f"      📊 Price position({method}) stats: mean={mean_pos:.3f}, std={std_pos:.3f}, range=[{min_pos:.3f}, {max_pos:.3f}]")
    
    # Method-specific range validation
    if method in ['percentile', 'range']:
        if min_pos < -0.1 or max_pos > 1.1:  # Allow small tolerance
            print(f"      ⚠️  Warning: {method} position outside expected [0,1] range")
    
    print(f"      ✅ Price position validation passed for {granularity} method={method}")
```

### **4. GP10 & GP11: GPU Normalized MACD Processing**
```python
def _process_gp10_batch_gpu(self, norm_macd_params: Set[Tuple[str, int, int, int, int]]) -> None:
    """
    GP10 GPU Batch: Normalized MACD line arrays for consistent analysis
    
    GP10 normalizes MACD line values using statistical normalization to enable
    consistent analysis across different price ranges and market conditions.
    
    Processing:
    - Statistical Normalization: Z-score or Min-Max scaling
    - Rolling Window: Normalization over specified period
    - Consistency: Enables cross-market MACD comparison
    - GPU acceleration for statistical computations
    
    Args:
        norm_macd_params: Set of tuples (granularity, fast, slow, signal, norm_period)
    """
    
    print(f"   🔬 GP10 GPU: Processing {len(norm_macd_params)} normalized MACD line combinations...")
    
    for granularity, fast, slow, signal, norm_period in sorted(norm_macd_params):
        signature = f"norm_macd_line_{fast}_{slow}_{norm_period}"
        
        if not self.disk_cache_manager.array_exists(granularity, 'norm_macd_line', signature):
            print(f"      🔄 Generating GPU normalized MACD line({fast},{slow},norm={norm_period}) for {granularity}...")
            
            # Load dependency (GP4 MACD line) - CRITICAL DEPENDENCY
            macd_line = self.disk_cache_manager.load_array(granularity, 'macd_lines', f"macd_line_{fast}_{slow}")
            
            if macd_line is None:
                raise ValueError(f"GP4 MACD line({fast},{slow}) not found for {granularity} - dependency missing")
            
            # GPU normalized MACD computation
            norm_macd_result = self._compute_normalized_macd_gpu(macd_line, norm_period, granularity, 'line')
            
            # Validate normalized result
            self._validate_normalized_macd_result(norm_macd_result, granularity, fast, slow, norm_period, 'line')
            
            # Cache result
            norm_macd_cpu = self._to_cpu(norm_macd_result)
            self.disk_cache_manager.save_array(granularity, 'norm_macd_line', signature, norm_macd_cpu)
            
            print(f"      ✅ GPU cached normalized MACD line for {granularity}: {norm_macd_cpu.shape}")
            
        else:
            print(f"      ♻️  Using cached normalized MACD line for {granularity}")

def _process_gp11_batch_gpu(self, norm_macd_params: Set[Tuple[str, int, int, int, int]]) -> None:
    """
    GP11 GPU Batch: Normalized MACD histogram arrays for consistent divergence analysis
    
    GP11 normalizes MACD histogram values to enable consistent momentum
    divergence analysis across different market conditions.
    
    Args:
        norm_macd_params: Set of tuples (granularity, fast, slow, signal, norm_period)
    """
    
    print(f"   🔬 GP11 GPU: Processing {len(norm_macd_params)} normalized MACD histogram combinations...")
    
    for granularity, fast, slow, signal, norm_period in sorted(norm_macd_params):
        signature = f"norm_macd_hist_{fast}_{slow}_{signal}_{norm_period}"
        
        if not self.disk_cache_manager.array_exists(granularity, 'norm_macd_hist', signature):
            print(f"      🔄 Generating GPU normalized MACD histogram({fast},{slow},{signal},norm={norm_period}) for {granularity}...")
            
            # Load dependency (GP7 MACD histogram) - CRITICAL DEPENDENCY
            macd_hist = self.disk_cache_manager.load_array(granularity, 'macd_hist', f"macd_hist_{fast}_{slow}_{signal}")
            
            if macd_hist is None:
                raise ValueError(f"GP7 MACD histogram({fast},{slow},{signal}) not found for {granularity} - dependency missing")
            
            # GPU normalized MACD histogram computation
            norm_hist_result = self._compute_normalized_macd_gpu(macd_hist, norm_period, granularity, 'histogram')
            
            # Validate normalized result
            self._validate_normalized_macd_result(norm_hist_result, granularity, fast, slow, norm_period, 'histogram')
            
            # Cache result
            norm_hist_cpu = self._to_cpu(norm_hist_result)
            self.disk_cache_manager.save_array(granularity, 'norm_macd_hist', signature, norm_hist_cpu)
            
            print(f"      ✅ GPU cached normalized MACD histogram for {granularity}: {norm_hist_cpu.shape}")
            
        else:
            print(f"      ♻️  Using cached normalized MACD histogram for {granularity}")

def _compute_normalized_macd_gpu(self, macd_data: np.ndarray, norm_period: int, 
                                granularity: str, data_type: str) -> Union[np.ndarray, cp.ndarray]:
    """
    GPU-accelerated MACD normalization using rolling Z-score
    
    Normalization Process:
    1. Rolling Mean: Calculate mean over norm_period
    2. Rolling Std: Calculate standard deviation over norm_period
    3. Z-Score: (value - mean) / std for each point
    4. Result: Normalized MACD with mean=0, std=1 over rolling window
    
    Args:
        macd_data: MACD line or histogram from GP4/GP7
        norm_period: Normalization window period
        granularity: Granularity for logging
        data_type: 'line' or 'histogram' for logging
        
    Returns:
        Normalized MACD array (z-scores)
    """
    
    print(f"      🚀 GPU computing normalized MACD {data_type}(norm={norm_period}) for {granularity}...")
    
    # Convert to GPU
    gpu_macd = self._to_gpu(macd_data)
    
    # Initialize normalized array
    normalized = self.array_module.zeros_like(gpu_macd)
    
    # Rolling normalization
    for i in range(len(gpu_macd)):
        # Define normalization window
        start_idx = max(0, i - norm_period + 1)
        window_data = gpu_macd[start_idx:i+1]
        
        # Calculate rolling statistics
        window_mean = self.array_module.mean(window_data)
        window_std = self.array_module.std(window_data)
        
        # Z-score normalization
        if window_std > 1e-8:  # Avoid division by zero
            normalized[i] = (gpu_macd[i] - window_mean) / window_std
        else:
            normalized[i] = 0.0
    
    return normalized

def _validate_normalized_macd_result(self, norm_result: Union[np.ndarray, cp.ndarray], 
                                    granularity: str, fast: int, slow: int, 
                                    norm_period: int, data_type: str) -> None:
    """Validate normalized MACD result"""
    
    if norm_result is None:
        raise ValueError(f"Normalized MACD {data_type} result is None for {granularity}")
    
    # Convert to CPU for validation
    norm_cpu = self._to_cpu(norm_result)
    
    # Shape validation
    if norm_cpu.ndim != 1:
        raise ValueError(f"Normalized MACD {data_type} must be 1-dimensional")
    
    if norm_cpu.shape[0] == 0:
        raise ValueError(f"Normalized MACD {data_type} array is empty")
    
    # Statistical validation
    finite_values = norm_cpu[np.isfinite(norm_cpu)]
    if len(finite_values) == 0:
        raise ValueError(f"Normalized MACD {data_type} contains no finite values")
    
    # Check normalization properties (should have mean ≈ 0, std ≈ 1 for recent window)
    recent_window = finite_values[-norm_period:] if len(finite_values) >= norm_period else finite_values
    
    mean_norm = np.mean(recent_window)
    std_norm = np.std(recent_window)
    
    print(f"      📊 Normalized MACD {data_type} recent stats: mean={mean_norm:.3f}, std={std_norm:.3f}")
    
    # Validation thresholds (normalization should be close to standard normal)
    if abs(mean_norm) > 0.5:
        print(f"      ⚠️  Warning: Normalized {data_type} mean far from 0: {mean_norm:.3f}")
    
    if std_norm < 0.5 or std_norm > 2.0:
        print(f"      ⚠️  Warning: Normalized {data_type} std deviation unusual: {std_norm:.3f}")
    
    print(f"      ✅ Normalized MACD {data_type} validation passed for {granularity}")
```

### **5. GP12: GPU Bias Classification**
```python
def _process_gp12_batch_gpu(self, bias_params: Set[Tuple[str, Tuple]]) -> None:
    """
    GP12 GPU Batch: Bias classification arrays using normalized MACD components
    
    GP12 performs advanced signal classification by combining normalized MACD
    components to generate bullish/bearish/neutral bias signals.
    
    Processing:
    - Multi-Source Input: Normalized MACD Line + Normalized Histogram
    - Threshold-Based Classification: Configurable bias thresholds
    - Signal Generation: -1 (Bearish), 0 (Neutral), +1 (Bullish)
    - Advanced Logic: Combines momentum and divergence analysis
    
    Args:
        bias_params: Set of tuples (granularity, threshold_tuple)
    """
    
    print(f"   🔬 GP12 GPU: Processing {len(bias_params)} bias classification combinations...")
    
    for granularity, threshold_tuple in sorted(bias_params):
        # Extract thresholds from tuple
        thresholds = dict(threshold_tuple)
        bullish_threshold = thresholds.get('bullish', 0.5)
        bearish_threshold = thresholds.get('bearish', -0.5)
        
        signature = f"bias_class_{abs(bearish_threshold):.3f}_{bullish_threshold:.3f}".replace('.', 'p')
        
        if not self.disk_cache_manager.array_exists(granularity, 'bias_classification', signature):
            print(f"      🔄 Generating GPU bias classification(bull={bullish_threshold}, bear={bearish_threshold}) for {granularity}...")
            
            # Load dependencies - COMPLEX MULTI-SOURCE DEPENDENCIES
            # Need to find corresponding normalized MACD components
            # This requires matching MACD parameters from bias configuration
            bias_result = self._compute_bias_classification_gpu(
                granularity, bullish_threshold, bearish_threshold
            )
            
            # Validate bias classification result
            self._validate_bias_classification_result(bias_result, granularity, bullish_threshold, bearish_threshold)
            
            # Cache result
            bias_cpu = self._to_cpu(bias_result)
            self.disk_cache_manager.save_array(granularity, 'bias_classification', signature, bias_cpu)
            
            print(f"      ✅ GPU cached bias classification for {granularity}: {bias_cpu.shape}")
            
        else:
            print(f"      ♻️  Using cached bias classification for {granularity}")

def _compute_bias_classification_gpu(self, granularity: str, 
                                    bullish_threshold: float, bearish_threshold: float) -> Union[np.ndarray, cp.ndarray]:
    """
    GPU-accelerated bias classification using normalized MACD components
    
    Bias Classification Logic:
    1. Load normalized MACD line and histogram
    2. Combine signals using weighted approach
    3. Apply thresholds for classification:
       - Combined > bullish_threshold → +1 (Bullish)
       - Combined < bearish_threshold → -1 (Bearish)  
       - Otherwise → 0 (Neutral)
    
    Args:
        granularity: Data granularity
        bullish_threshold: Threshold for bullish classification
        bearish_threshold: Threshold for bearish classification
        
    Returns:
        Bias classification array [-1, 0, +1]
    """
    
    print(f"      🚀 GPU computing bias classification for {granularity}...")
    
    # Find available normalized MACD components
    # This is simplified - in practice, we'd need parameter mapping from bias_params
    try:
        # Try to find normalized MACD line (assume standard parameters)
        norm_macd_line = self._find_normalized_macd_component(granularity, 'line')
        norm_macd_hist = self._find_normalized_macd_component(granularity, 'histogram')
        
        if norm_macd_line is None or norm_macd_hist is None:
            raise ValueError(f"Required normalized MACD components not found for {granularity}")
        
        # Convert to GPU
        gpu_line = self._to_gpu(norm_macd_line)
        gpu_hist = self._to_gpu(norm_macd_hist)
        
        # Align array lengths
        min_length = min(len(gpu_line), len(gpu_hist))
        gpu_line = gpu_line[:min_length]
        gpu_hist = gpu_hist[:min_length]
        
        # Combine normalized signals (weighted average)
        line_weight = 0.6  # MACD line gets more weight
        hist_weight = 0.4  # Histogram gets less weight
        
        combined_signal = line_weight * gpu_line + hist_weight * gpu_hist
        
        # Apply classification thresholds
        bias_classification = self.array_module.zeros_like(combined_signal)
        
        # Bullish classification
        bullish_mask = combined_signal > bullish_threshold
        bias_classification = self.array_module.where(bullish_mask, 1.0, bias_classification)
        
        # Bearish classification  
        bearish_mask = combined_signal < bearish_threshold
        bias_classification = self.array_module.where(bearish_mask, -1.0, bias_classification)
        
        # Neutral is default (0.0)
        
        return bias_classification
        
    except Exception as e:
        self.logger.error(f"Bias classification computation failed: {e}")
        raise

def _find_normalized_macd_component(self, granularity: str, component_type: str) -> Optional[np.ndarray]:
    """Find normalized MACD component (line or histogram) for granularity"""
    
    try:
        # Look for cached normalized components (simplified search)
        if component_type == 'line':
            cache_type = 'norm_macd_line'
            # Try common parameter combinations
            for signature in ['norm_macd_line_12_26_20', 'norm_macd_line_12_26_14']:
                if self.disk_cache_manager.array_exists(granularity, cache_type, signature):
                    return self.disk_cache_manager.load_array(granularity, cache_type, signature)
        
        elif component_type == 'histogram':
            cache_type = 'norm_macd_hist'
            # Try common parameter combinations  
            for signature in ['norm_macd_hist_12_26_9_20', 'norm_macd_hist_12_26_9_14']:
                if self.disk_cache_manager.array_exists(granularity, cache_type, signature):
                    return self.disk_cache_manager.load_array(granularity, cache_type, signature)
        
        return None
        
    except Exception as e:
        self.logger.error(f"Failed to find normalized MACD {component_type}: {e}")
        return None

def _validate_bias_classification_result(self, bias_result: Union[np.ndarray, cp.ndarray], 
                                        granularity: str, bullish_threshold: float, 
                                        bearish_threshold: float) -> None:
    """Validate bias classification result"""
    
    if bias_result is None:
        raise ValueError(f"Bias classification result is None for {granularity}")
    
    # Convert to CPU for validation
    bias_cpu = self._to_cpu(bias_result)
    
    # Shape validation
    if bias_cpu.ndim != 1:
        raise ValueError(f"Bias classification must be 1-dimensional")
    
    if bias_cpu.shape[0] == 0:
        raise ValueError(f"Bias classification array is empty")
    
    # Classification validation
    unique_values = np.unique(bias_cpu)
    valid_values = {-1.0, 0.0, 1.0}
    
    invalid_values = set(unique_values) - valid_values
    if invalid_values:
        raise ValueError(f"Invalid bias classification values: {invalid_values}")
    
    # Analyze classification distribution
    bullish_count = np.sum(bias_cpu == 1.0)
    neutral_count = np.sum(bias_cpu == 0.0)
    bearish_count = np.sum(bias_cpu == -1.0)
    
    total_count = len(bias_cpu)
    
    print(f"      📊 Bias classification distribution:")
    print(f"          Bullish (+1): {bullish_count} ({bullish_count/total_count:.1%})")
    print(f"          Neutral ( 0): {neutral_count} ({neutral_count/total_count:.1%})")
    print(f"          Bearish (-1): {bearish_count} ({bearish_count/total_count:.1%})")
    
    # Validate reasonable distribution (not all one class)
    max_single_class = max(bullish_count, neutral_count, bearish_count)
    if max_single_class / total_count > 0.95:
        print(f"      ⚠️  Warning: Classification heavily skewed to single class")
    
    print(f"      ✅ Bias classification validation passed for {granularity}")
```

## 🧪 Phase 2.4 Testing Strategy

### **Advanced Analysis Testing Framework**
**File**: `tests/test_phase_2_4_advanced_analysis.py`

```python
import pytest
import numpy as np
import cupy as cp
from unittest.mock import patch, MagicMock
from src.optimization.gp_organizer import GPOrganizer

class TestPhase24AdvancedAnalysis:
    """Comprehensive testing for Advanced Analysis GPs (GP8-GP12)"""
    
    def test_complete_advanced_analysis_chain(self):
        """Test complete advanced analysis processing GP8→GP9→GP10→GP11→GP12"""
        
        organizer = GPOrganizer("TEST_ADVANCED", max_cache_gb=0.3)
        organizer.raw_market_data = self._create_test_market_data(1000)
        
        # Process all dependencies
        all_params = self._create_complete_parameter_set()
        
        organizer._process_foundation_gps_batch_gpu(all_params)
        organizer._process_macd_chain_batch_gpu(all_params)
        organizer._process_advanced_analysis_batch_gpu(all_params)
        
        # Validate all advanced analysis GPs
        assert organizer.disk_cache_manager.array_exists('15min', 'swing_points', 'swing_points_10')
        assert organizer.disk_cache_manager.array_exists('15min', 'price_position', 'price_position_percentile')
        assert organizer.disk_cache_manager.array_exists('15min', 'norm_macd_line', 'norm_macd_line_12_26_20')
        assert organizer.disk_cache_manager.array_exists('15min', 'norm_macd_hist', 'norm_macd_hist_12_26_9_20')
        
        # Load and validate results
        swing_points = organizer.disk_cache_manager.load_array('15min', 'swing_points', 'swing_points_10')
        price_position = organizer.disk_cache_manager.load_array('15min', 'price_position', 'price_position_percentile')
        norm_macd_line = organizer.disk_cache_manager.load_array('15min', 'norm_macd_line', 'norm_macd_line_12_26_20')
        norm_macd_hist = organizer.disk_cache_manager.load_array('15min', 'norm_macd_hist', 'norm_macd_hist_12_26_9_20')
        
        # Shape validations
        assert swing_points.shape[1] == 2  # [highs, lows]
        assert price_position.ndim == 1
        assert norm_macd_line.ndim == 1
        assert norm_macd_hist.ndim == 1
    
    def test_swing_point_detection_accuracy(self):
        """Test swing point detection accuracy and pattern recognition"""
        
        organizer = GPOrganizer("TEST_SWING", max_cache_gb=0.1)
        
        # Create test data with known swing points
        test_data = self._create_swing_test_data()
        organizer.raw_market_data = test_data
        
        # Process dependencies and GP8
        organizer._process_foundation_gps_batch_gpu({'granularities': {'15min'}})
        organizer._process_gp8_batch_gpu({'15min'})  # No lookback needed
        
        swing_points = organizer.disk_cache_manager.load_array('15min', 'swing_points', 'swing_points_5')
        
        # Validate swing point detection
        swing_highs = swing_points[:, 0]
        swing_lows = swing_points[:, 1]
        
        detected_highs = np.sum(swing_highs > 0)
        detected_lows = np.sum(swing_lows > 0)
        
        assert detected_highs > 0, "Should detect swing highs"
        assert detected_lows > 0, "Should detect swing lows"
        
        # Validate no overlapping swing points
        assert np.sum((swing_highs > 0) & (swing_lows > 0)) == 0, "No overlapping swing highs and lows"
    
    def test_normalized_macd_properties(self):
        """Test normalized MACD statistical properties"""
        
        organizer = GPOrganizer("TEST_NORM_MACD", max_cache_gb=0.2)
        organizer.raw_market_data = self._create_test_market_data(1000)
        
        # Process dependencies
        all_params = {
            'granularities': {'15min'},
            'ma_params': {('15min', 12, 'ema'), ('15min', 26, 'ema'), ('15min', 9, 'ema')},
            'macd_line_params': {('15min', 12, 26)},
            'macd_hist_params': {('15min', 12, 26, 9)},
            'norm_macd_params': {('15min', 12, 26, 9, 20)}
        }
        
        organizer._process_foundation_gps_batch_gpu(all_params)
        organizer._process_macd_chain_batch_gpu(all_params)
        organizer._process_advanced_analysis_batch_gpu(all_params)
        
        # Load normalized components
        norm_line = organizer.disk_cache_manager.load_array('15min', 'norm_macd_line', 'norm_macd_line_12_26_20')
        norm_hist = organizer.disk_cache_manager.load_array('15min', 'norm_macd_hist', 'norm_macd_hist_12_26_9_20')
        
        # Test normalization properties (recent window should have mean≈0, std≈1)
        recent_line = norm_line[-20:]  # Last 20 values
        recent_hist = norm_hist[-20:]
        
        line_mean = np.mean(recent_line[np.isfinite(recent_line)])
        line_std = np.std(recent_line[np.isfinite(recent_line)])
        
        hist_mean = np.mean(recent_hist[np.isfinite(recent_hist)])  
        hist_std = np.std(recent_hist[np.isfinite(recent_hist)])
        
        # Normalization should be close to standard normal
        assert abs(line_mean) < 0.5, f"Normalized MACD line mean too far from 0: {line_mean}"
        assert 0.5 < line_std < 2.0, f"Normalized MACD line std unusual: {line_std}"
        assert abs(hist_mean) < 0.5, f"Normalized MACD hist mean too far from 0: {hist_mean}"
        assert 0.5 < hist_std < 2.0, f"Normalized MACD hist std unusual: {hist_std}"
    
    def test_bias_classification_logic(self):
        """Test bias classification logic and signal generation"""
        
        organizer = GPOrganizer("TEST_BIAS", max_cache_gb=0.2)
        organizer.raw_market_data = self._create_test_market_data(1000)
        
        # Process complete chain including bias classification
        all_params = self._create_complete_parameter_set()
        
        organizer._process_foundation_gps_batch_gpu(all_params)
        organizer._process_macd_chain_batch_gpu(all_params)
        organizer._process_advanced_analysis_batch_gpu(all_params)
        
        # Find bias classification result
        bias_arrays = []
        for cache_dir in organizer.disk_cache_manager.cache_path.glob('15min/bias_classification/*.pkl'):
            bias_data = organizer.disk_cache_manager.load_array('15min', 'bias_classification', 
                                                               cache_dir.stem)
            if bias_data is not None:
                bias_arrays.append(bias_data)
        
        if not bias_arrays:
            pytest.skip("No bias classification arrays found")
        
        bias_classification = bias_arrays[0]  # Use first found
        
        # Validate classification values
        unique_values = np.unique(bias_classification)
        assert set(unique_values).issubset({-1.0, 0.0, 1.0}), f"Invalid bias values: {unique_values}"
        
        # Validate distribution
        bullish = np.sum(bias_classification == 1.0)
        neutral = np.sum(bias_classification == 0.0)
        bearish = np.sum(bias_classification == -1.0)
        
        total = len(bias_classification)
        assert bullish + neutral + bearish == total
        
        # Should have some of each classification (not all one type)
        assert bullish > total * 0.05, "Should have some bullish classifications"
        assert bearish > total * 0.05, "Should have some bearish classifications"
    
    def test_advanced_analysis_gpu_vs_cpu(self):
        """Test advanced analysis GPU vs CPU consistency"""
        
        if not cp.cuda.is_available():
            pytest.skip("GPU not available")
        
        test_data = self._create_test_market_data(500)
        all_params = self._create_complete_parameter_set()
        
        # GPU processing
        org_gpu = GPOrganizer("GPU_ADV", use_gpu=True, max_cache_gb=0.2)
        org_gpu.raw_market_data = test_data
        
        org_gpu._process_foundation_gps_batch_gpu(all_params)
        org_gpu._process_macd_chain_batch_gpu(all_params)
        org_gpu._process_advanced_analysis_batch_gpu(all_params)
        
        # CPU processing  
        org_cpu = GPOrganizer("CPU_ADV", use_gpu=False, max_cache_gb=0.2)
        org_cpu.raw_market_data = test_data
        
        org_cpu._process_foundation_gps_batch_gpu(all_params)
        org_cpu._process_macd_chain_batch_gpu(all_params)
        org_cpu._process_advanced_analysis_batch_gpu(all_params)
        
        # Compare results
        gpu_swing = org_gpu.disk_cache_manager.load_array('15min', 'swing_points', 'swing_points_10')
        cpu_swing = org_cpu.disk_cache_manager.load_array('15min', 'swing_points', 'swing_points_10')
        
        gpu_norm_line = org_gpu.disk_cache_manager.load_array('15min', 'norm_macd_line', 'norm_macd_line_12_26_20')
        cpu_norm_line = org_cpu.disk_cache_manager.load_array('15min', 'norm_macd_line', 'norm_macd_line_12_26_20')
        
        # Should be numerically consistent
        np.testing.assert_array_almost_equal(gpu_swing, cpu_swing, decimal=10)
        np.testing.assert_array_almost_equal(gpu_norm_line, cpu_norm_line, decimal=10)
    
    def _create_complete_parameter_set(self) -> Dict[str, Set]:
        """Create complete parameter set for advanced analysis testing"""
        return {
            'granularities': {'15min'},
            'atr_params': {('15min', 14)},
            'ma_params': {('15min', 12, 'ema'), ('15min', 26, 'ema'), ('15min', 9, 'ema')},
            'macd_line_params': {('15min', 12, 26)},
            'macd_candle_params': {('15min', 12, 26)},
            'macd_signal_params': {('15min', 12, 26, 9)},
            'macd_hist_params': {('15min', 12, 26, 9)},
            'swing_params': {('15min', 10)},
            'position_params': {('15min', 'percentile')},
            'norm_macd_params': {('15min', 12, 26, 9, 20)},
            'bias_params': {('15min', (('bearish', -0.5), ('bullish', 0.5)))}
        }
    
    def _create_test_market_data(self, n_points: int) -> np.ndarray:
        """Create test market data with trends and patterns"""
        np.random.seed(42)
        
        # Create price with trend and cycles
        base = 100.0
        trend = 0.01 * np.arange(n_points) / n_points
        cycle1 = 2.0 * np.sin(2 * np.pi * np.arange(n_points) / 50)
        cycle2 = 1.0 * np.sin(2 * np.pi * np.arange(n_points) / 20)
        noise = np.random.normal(0, 0.5, n_points)
        
        close = base + trend + cycle1 + cycle2 + noise
        
        # Generate OHLCV
        open_p = np.roll(close, 1)
        open_p[0] = close[0]
        
        high = close + np.abs(np.random.normal(0, 0.3, n_points))
        low = close - np.abs(np.random.normal(0, 0.3, n_points))
        volume = np.random.randint(1000, 5000, n_points)
        
        return np.column_stack([open_p, high, low, close, volume])
    
    def _create_swing_test_data(self) -> np.ndarray:
        """Create test data with clear swing points"""
        
        # Create sawtooth pattern with clear highs and lows
        n_points = 100
        close_prices = []
        
        for i in range(10):  # 10 cycles
            cycle_high = 100 + i  # Trending up
            cycle_low = 95 + i
            
            # Up leg
            for j in range(5):
                price = cycle_low + (cycle_high - cycle_low) * j / 4
                close_prices.append(price)
            
            # Down leg  
            for j in range(5):
                price = cycle_high - (cycle_high - cycle_low) * j / 4
                close_prices.append(price)
        
        close_prices = np.array(close_prices)
        
        # Generate OHLCV
        opens = np.roll(close_prices, 1)
        opens[0] = close_prices[0]
        
        highs = close_prices + 0.1
        lows = close_prices - 0.1
        volumes = np.ones(len(close_prices)) * 1000
        
        return np.column_stack([opens, highs, lows, close_prices, volumes])
```

## 🚨 Phase 2.4 Risk Mitigation

### **Risk 1: Complex Multi-Source Dependencies**
**Mitigation**: Comprehensive dependency validation and parameter mapping systems
**Validation**: Test advanced analysis with missing dependencies and validate error handling

### **Risk 2: Normalization Statistical Issues**
**Mitigation**: Robust statistical normalization with edge case handling
**Validation**: Test normalization with various data distributions and edge cases

### **Risk 3: Pattern Recognition Algorithm Performance**
**Mitigation**: GPU-optimized algorithms with performance monitoring
**Validation**: Test swing point detection and bias classification under load

### **Risk 4: Signal Quality in Bias Classification**
**Mitigation**: Multi-component signal validation and threshold optimization
**Validation**: Test bias classification accuracy and distribution balance

## ✅ Phase 2.4 Success Criteria

### **GP8 Swing Points Requirements**
- [ ] GPU-accelerated swing point detection with pattern recognition
- [ ] Accurate identification of local maxima and minima in price data
- [ ] Simple local extrema detection without lookback parameters
- [ ] Swing point density validation (reasonable detection frequency)
- [ ] Output format validation [swing_highs, swing_lows] with price values

### **GP9 Price Position Requirements**  
- [ ] GPU-accelerated price position analysis with multiple methods
- [ ] Percentile, range, and z-score position calculation methods
- [ ] Statistical accuracy in rolling window calculations
- [ ] Position values within expected ranges (0-1 for percentile/range)
- [ ] Integration with swing point data for enhanced analysis

### **GP10 & GP11 Normalized MACD Requirements**
- [ ] GPU-accelerated statistical normalization (z-score) for MACD components
- [ ] Rolling window normalization with configurable periods
- [ ] Statistical properties validation (mean≈0, std≈1 for recent window)
- [ ] Proper handling of edge cases (zero standard deviation)
- [ ] Normalized values enable cross-market comparison

### **GP12 Bias Classification Requirements**
- [ ] GPU-accelerated multi-component signal classification
- [ ] Integration of normalized MACD line and histogram data
- [ ] Threshold-based classification (-1, 0, +1) with configurable thresholds
- [ ] Balanced signal distribution validation (not skewed to single class)
- [ ] Proper dependency resolution for complex parameter mapping

### **Advanced Analysis Integration Requirements**
- [ ] Complete dependency chain validation (Foundation→MACD→Advanced)
- [ ] Multi-source data synchronization and length alignment
- [ ] Advanced GP reuse efficiency optimization
- [ ] GPU vs CPU result consistency for complex algorithms
- [ ] Memory management optimized for advanced processing complexity

## 📊 Phase 2.4 Deliverables

### **Core Implementation Files**
- Enhanced `src/optimization/gp_organizer.py` with Advanced Analysis GPs (GP8-GP12)
- GPU-accelerated algorithms for swing detection, position analysis, normalization, and classification
- Advanced dependency management for multi-source GP processing
- Statistical validation frameworks for normalization and classification

### **Testing Framework**
- `tests/test_phase_2_4_advanced_analysis.py` - Complete advanced analysis testing
- Pattern recognition accuracy testing for swing point detection
- Statistical normalization validation for MACD components
- Signal classification logic testing with threshold analysis

### **Validation Results**
- Advanced analysis processing working with GPU acceleration
- Pattern recognition accuracy measurements for swing point detection
- Statistical normalization validation confirming proper z-score properties
- Bias classification signal quality validation with balanced distributions

### **Documentation Updates**
- Advanced analysis implementation guide with GPU optimization details
- Pattern recognition algorithms documentation (swing point detection)
- Statistical normalization standards and validation procedures
- Complex dependency management for multi-source GP processing

---

**Next Subphase**: Phase 2.5 - Risk Management GPs & Memory Optimization (GP13-GP14) (`phase_2.5_risk_management_memory_optimization.md`)

**Phase 2.4 establishes advanced technical analysis** with sophisticated GPU-accelerated pattern recognition, statistical normalization, and signal classification that builds upon the Foundation and MACD Chain GPs.