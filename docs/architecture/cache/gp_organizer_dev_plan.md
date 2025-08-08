# GPOrganizer Development Plan - Array Batch Processor

## Overview

**Numpy Array Batch Processor**: Orchestrates 14 Generation Processes (GPs) using numpy array transformations with massive cache reuse. Each GP transforms arrays → arrays, enabling batch processing with 90%+ computation elimination through intelligent array caching.

## Core Responsibility

**Array Batch Processing**: Process ALL combinations through GP1 arrays, then ALL through GP2 arrays, etc.
**Array Cache Management**: Manage numpy array storage/retrieval with disk persistence
**Array Reuse Orchestration**: Enable massive array reuse (ATR(14) computed once, used by 50+ combinations)
**Dependency Management**: Handle array dependencies in GP1→GP14 order
**Array Assembly**: Assemble final results from cached numpy arrays

## Architecture

### **File Location**
`src/optimization/gp_organizer.py`

### **Simple GPOrganizer**
```python
from typing import Dict, Any
import numpy as np
import pandas as pd
from src.optimization.core_data_structures import StandardParameterExtractor

class GPOrganizer:
    """
    Numpy Array Batch Processor for massive computational efficiency
    
    Architecture: Array-focused batch processing with intelligent caching
    - Input: DataFrame with 'price' column
    - Processing: Each GP transforms numpy arrays → numpy arrays
    - Output: Assembled results with cached numpy arrays
    
    Array Types Per GP:
    - GP1: hist_candles(n,4), rt_candles(n,4)  # OHLC arrays
    - GP2: atr_array(n,)                       # ATR values  
    - GP3: ma_array(n,)                        # MA values per lookback
    - GP12: trading_signals(n,)                # (-1, 0, 1) signal array
    - GP14: sl_distances(n,), tp_distances(n,)  # Risk management arrays
    
    Massive Array Reuse:
    - ATR(14) array for 15min: Generated once, used by 50+ combinations
    - MA(12) array for 15min: Generated once, used as 'fast' by many combinations
    """
    
    def __init__(self, contract_name: str, max_cache_gb: float = 1000.0):
        # Array-based disk cache manager for numpy array storage
        from src.optimization.core_data_structures import DiskCacheManager, UltraSimpleDiskCacheManager
        
        self.contract_name = contract_name
        self.disk_cache_manager = DiskCacheManager(contract_name, max_cache_gb)
        self.memory_manager = UltraSimpleDiskCacheManager(self, contract_name, max_cache_gb)
        
        # Array processing GP types in dependency order
        self.array_gp_order = [
            'candles',              # GP1: No dependencies → {"hist_candles": array(n,4), "rt_candles": array(n,4)}
            'atr',                  # GP2: Depends on candles → atr_array(n,)
            'ma',                   # GP3: Depends on candles → ma_array(n,) per lookback period
            'macd_lines',           # GP4: Depends on ma → macd_line_array(n,) from ma_fast - ma_slow
            'macd_lines_candles',   # GP5: Depends on macd_lines → macd_values_array(n,)
            'macd_signal',          # GP6: Depends on macd_lines_candles → macd_signal_array(n,)
            'macd_hist',            # GP7: Depends on macd_lines + macd_signal → macd_hist_array(n,)
            'swing_points',         # GP8: Depends on candles → swing_high_array(n,), swing_low_array(n,)
            'price_position',       # GP9: Depends on swing_points + candles → price_position_array(n,)
            'norm_macd_line',       # GP10a: Depends on macd_lines + atr → norm_macd_line_array(n,)
            'norm_macd_hist',       # GP10b: Depends on macd_hist + atr → norm_macd_hist_array(n,)
            'bias_classification',  # GP11: Depends on norm_macd_* → bias_array(n,)
            'trading_signal',       # GP12: Depends on bias + price_position → trading_signal_array(n,) (-1,0,1)
            'tp_ratio',             # GP13: No dependencies → scalars (tp_ratio, sl_ratio)
            'sl_tp_values'          # GP14: Depends on tp_ratio + atr → sl_array(n,), tp_array(n,)
        ]
    
    def process_all_combinations(self, combinations: List[Dict[str, Any]], price_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Process ALL combinations using numpy array batch processing
        
        Array Batch Processing Flow:
        1. Extract unique array parameters across all combinations
        2. Batch process arrays: GP1→GP2→...→GP14 (all combinations per GP)
        3. Assemble individual results from cached numpy arrays
        
        Args:
            combinations: List of parameter combinations
            price_df: DataFrame with 'price' column and timestamp index
            
        Returns:
            List of complete results with numpy arrays, one per combination
        """
        
        print(f"🎯 Processing {len(combinations)} combinations using numpy array batch processing")
        
        # Store price DataFrame for array generation
        self.price_df = price_df
        
        # Phase 1: Extract unique array parameters across all combinations
        print("📊 Phase 1: Extracting unique array parameters across all combinations")
        all_params = self._extract_all_array_parameters(combinations)
        
        # Phase 2: Batch process all arrays in dependency order
        print("🔄 Phase 2: Batch processing arrays through GP1→GP14")
        self._process_all_arrays_batch_with_monitoring(all_params)
        
        # Phase 3: Assemble individual results from cached arrays
        print("🔗 Phase 3: Assembling individual results from cached numpy arrays")
        final_results = self._assemble_array_results_and_save(combinations)
        
        print(f"✅ Array batch processing complete: {len(combinations)} combinations processed with numpy arrays")
        return final_results
    
    def _process_all_arrays_batch_with_monitoring(self, all_params: Dict[str, Set]):
        """
        Process all arrays in dependency order with memory monitoring
        
        Array Processing Flow (GP1→GP14):
        - Foundation arrays: OHLC, ATR, MA
        - MACD chain arrays: MACD lines, signals, histograms
        - Trading analysis arrays: Swing points, positions, signals
        - Risk management arrays: SL/TP distances
        """
        
        # Memory check before each major array processing stage
        self.memory_manager.check_disk_cache_and_evict_if_needed()
        
        # Foundation Arrays (GP1-GP3)
        print("   Foundation Arrays (GP1-GP3): OHLC, ATR, MA")
        self._process_gp1_array_batch(all_params['granularities'])
        self._process_gp2_array_batch(all_params['atr_params'])
        self._process_gp3_array_batch(all_params['ma_params'])
        
        # Memory check after foundation arrays
        self.memory_manager.check_disk_cache_and_evict_if_needed()
        
        # MACD Chain Arrays (GP4-GP7)
        print("   MACD Chain Arrays (GP4-GP7): Lines, Signals, Histograms")
        self._process_gp4_array_batch(all_params['macd_line_params'])
        self._process_gp5_array_batch(all_params['macd_candle_params'])
        self._process_gp6_array_batch(all_params['macd_signal_params'])
        self._process_gp7_array_batch(all_params['macd_hist_params'])
        
        # Memory check after MACD arrays
        self.memory_manager.check_disk_cache_and_evict_if_needed()
        
        # Trading Analysis Arrays (GP8-GP12)
        print("   Trading Analysis Arrays (GP8-GP12): Swings, Positions, Signals")
        self._process_gp8_array_batch(all_params['swing_params'])
        self._process_gp9_array_batch(all_params['position_params'])
        self._process_gp10_array_batch(all_params['norm_macd_params'])
        self._process_gp11_array_batch(all_params['bias_params'])
        self._process_gp12_array_batch(all_params['signal_params'])
        
        # Memory check after trading arrays
        self.memory_manager.check_disk_cache_and_evict_if_needed()
        
        # Risk Management Arrays (GP13-GP14)
        print("   Risk Management Arrays (GP13-GP14): TP Ratios, SL/TP Distances")
        self._process_gp13_array_batch(all_params['tp_ratio_params'])
        self._process_gp14_array_batch(all_params['sl_tp_params'])
        
        print("   🚀 All arrays processed and cached to disk")
    
    def _extract_all_array_parameters(self, combinations: List[Dict[str, Any]]) -> Dict[str, Set]:
        """
        Extract all unique array parameters across all combinations
        
        This is the key to array batch processing efficiency:
        - Extract ATR(14) parameters once → generate atr_array(n,) once, reuse across 50+ combinations
        - Extract MA(12) parameters once → generate ma_array(n,) once, reuse across many combinations
        - Extract signal parameters once → generate trading_signal_array(n,) once, reuse across combinations
        - Each unique parameter set generates one numpy array, cached and reused
        """
        
        # Array parameter sets for batch processing
        all_params = {
            'granularities': set(),          # For OHLC array generation
            'atr_params': set(),             # For ATR array generation  
            'ma_params': set(),              # For MA array generation (individual lookback periods)
            'macd_line_params': set(),       # For MACD line array generation
            'macd_candle_params': set(),     # For MACD values array generation
            'macd_signal_params': set(),     # For MACD signal array generation
            'macd_hist_params': set(),       # For MACD histogram array generation
            'swing_params': set(),           # For swing point array generation
            'position_params': set(),        # For price position array generation
            'norm_macd_params': set(),       # For normalized MACD array generation
            'bias_params': set(),            # For bias classification array generation
            'signal_params': set(),          # For trading signal array generation
            'tp_ratio_params': set(),        # For TP ratio scalar generation
            'sl_tp_params': set()            # For SL/TP array generation
        }
        
        for combination in combinations:
            # Extract parameters using StandardParameterExtractor
            granularity = StandardParameterExtractor.get_granularity(combination)
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            atr_period = StandardParameterExtractor.get_atr_period(combination)
            bias_thresholds = StandardParameterExtractor.get_bias_thresholds(combination)
            position_thresholds = StandardParameterExtractor.get_position_thresholds(combination)
            sl_ratio = StandardParameterExtractor.get_sl_ratio(combination)
            sl_tp_ratio = StandardParameterExtractor.get_sl_tp_ratio(combination)
            
            # Add to array parameter sets (each becomes a unique numpy array to generate)
            all_params['granularities'].add(granularity)
            all_params['atr_params'].add((granularity, atr_period))
            # Individual MA lookback periods (not combined fast/slow)
            all_params['ma_params'].add((granularity, macd_params['fast']))  # MA fast array
            all_params['ma_params'].add((granularity, macd_params['slow']))  # MA slow array
            all_params['macd_line_params'].add((granularity, macd_params['fast'], macd_params['slow']))
            all_params['macd_candle_params'].add((granularity, macd_params['fast'], macd_params['slow']))
            all_params['macd_signal_params'].add((granularity, macd_params['fast'], macd_params['slow'], macd_params['signal']))
            all_params['macd_hist_params'].add((granularity, macd_params['fast'], macd_params['slow'], macd_params['signal']))
            all_params['swing_params'].add(granularity)
            all_params['position_params'].add(granularity)
            all_params['norm_macd_params'].add((granularity, macd_params['fast'], macd_params['slow'], macd_params['signal'], atr_period))
            all_params['bias_params'].add((granularity, macd_params['fast'], macd_params['slow'], macd_params['signal'], atr_period, tuple(bias_thresholds.items())))
            all_params['signal_params'].add((granularity, macd_params['fast'], macd_params['slow'], macd_params['signal'], atr_period, tuple(bias_thresholds.items()), tuple(position_thresholds.items())))
            all_params['tp_ratio_params'].add((sl_ratio, sl_tp_ratio))
            all_params['sl_tp_params'].add((granularity, atr_period, sl_ratio, sl_tp_ratio))
            
        print(f"   📋 Extracted {len(all_params['granularities'])} unique granularities for OHLC arrays")
        print(f"   📋 Extracted {len(all_params['atr_params'])} unique ATR parameter combinations for ATR arrays")
        print(f"   📋 Extracted {len(all_params['ma_params'])} unique MA parameter combinations for MA arrays")
        print(f"   📋 Extracted {len(all_params['signal_params'])} unique trading signal parameter combinations for signal arrays")
        print(f"   🚀 Array reuse efficiency: Each unique array will be generated once and reused across multiple combinations")
        
        return all_params
    
    def _process_gp1_array_batch(self, granularities: Set[str]):
        """
        GP1 Batch: Generate candles for ALL granularities
        
        Parallelization opportunity: Process 10-50 granularities in parallel
        Cache reuse: Each granularity generated once, used by many combinations
        
        CRITICAL: Implements exact input/output pattern from GP1 stub
        """
        
        for granularity in granularities:
            self._ensure_granularity_cache_exists(granularity)
            
            # Generate candles for this granularity
            cache_signature = f"candles_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'candles', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP1 stub)
                # Uses raw market data (stored in organizer)
                raw_market_data = self.raw_market_data
                
                # CALL ACTUAL GP1 COMPUTE FUNCTION
                # OUTPUT: hist_candles (pd.DataFrame[OHLC]), rt_candles (pd.DataFrame[OHLC])
                candles_result = self._compute_candles(raw_market_data, granularity)
                
                # CACHE STORAGE (exactly as in GP1 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'candles', cache_signature, candles_result)
                print(f"     Generated candles for {granularity}")
    
    def _process_gp2_array_batch(self, atr_params: Set[Tuple[str, int]]):
        """
        GP2 Batch: Generate ATR for ALL (granularity, period) combinations
        
        Parallelization opportunity: Process 100s of parameter combinations in parallel
        Cache reuse: ATR(14) for 15min generated once, used by many combinations
        
        CRITICAL: Implements exact input/output pattern from GP2 stub
        """
        
        for granularity, atr_period in atr_params:
            cache_signature = f"atr_period_{atr_period}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'atr', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP2 stub) - now from disk
                candles_signature = f"candles_{granularity}"
                candles_data = self.disk_cache_manager.load_gp_result(granularity, 'candles', candles_signature)
                
                # Extract hist_candles (as specified in GP2 stub)
                hist_candles = candles_data['hist_candles']
                
                # CALL ACTUAL GP2 COMPUTE FUNCTION
                atr_result = self._compute_atr(hist_candles, atr_period, granularity)
                
                # CACHE STORAGE (exactly as in GP2 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'atr', cache_signature, atr_result)
                print(f"     Generated ATR({atr_period}) for {granularity}")
    
    def _process_gp3_array_batch(self, ma_params: Set[Tuple[str, int]]):
        """
        GP3 Batch: Generate MA lines for ALL (granularity, fast, slow) combinations
        
        Massive cache reuse: MA(12,26) for 15min generated once, 
        used as 'fast' by some combos, 'slow' by others
        
        CRITICAL: Implements exact input/output pattern from GP3 stub
        """
        
        for granularity, fast, slow in ma_params:
            cache_signature = f"ma_se_{fast}_le_{slow}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'ma_lines', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP3 stub) - now from disk
                candles_signature = f"candles_{granularity}"
                candles_data = self.disk_cache_manager.load_gp_result(granularity, 'candles', candles_signature)
                
                # Extract hist_candles (as specified in GP3 stub)
                hist_candles = candles_data['hist_candles']
                
                # CALL ACTUAL GP3 COMPUTE FUNCTION
                ma_result = self._compute_ma_lines(hist_candles, fast, slow, granularity)
                
                # CACHE STORAGE (exactly as in GP3 stub) - now saved to disk
                # OUTPUT: se (np.ndarray[float]), le (np.ndarray[float])
                self.disk_cache_manager.save_gp_result(granularity, 'ma_lines', cache_signature, ma_result)
                print(f"     Generated MA({fast},{slow}) for {granularity}")
    
    def _process_gp4_batch(self, macd_line_params: Set):
        """
        GP4 Batch: MACD line = fast_ma - slow_ma for all combinations
        
        CRITICAL: Implements exact input/output pattern from GP4 stub
        """
        for granularity, fast, slow in macd_line_params:
            cache_signature = f"macd_se_{fast}_le_{slow}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'macd_lines', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP4 stub) - now from disk
                ma_signature = f"ma_se_{fast}_le_{slow}_gran_{granularity}"
                ma_lines = self.disk_cache_manager.load_gp_result(granularity, 'ma_lines', ma_signature)
                
                # Extract se, le (as specified in GP4 stub)
                se = ma_lines['se']
                le = ma_lines['le']
                
                # CALL ACTUAL GP4 COMPUTE FUNCTION
                # OUTPUT: macd_line (np.ndarray[float]) = se - le
                macd_result = self._compute_macd_lines(se, le, granularity)
                
                # CACHE STORAGE (exactly as in GP4 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'macd_lines', cache_signature, macd_result)
                print(f"     Generated MACD line({fast},{slow}) for {granularity}")
        
    def _process_gp5_batch(self, macd_candle_params: Set):
        """
        GP5 Batch: Extract MACD values as candles for all combinations
        
        CRITICAL: Implements exact input/output pattern from GP5 stub
        """
        for granularity, fast, slow in macd_candle_params:
            cache_signature = f"macd_candles_se_{fast}_le_{slow}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'macd_lines_candles', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP5 stub) - now from disk
                macd_signature = f"macd_se_{fast}_le_{slow}_gran_{granularity}"
                macd_line = self.disk_cache_manager.load_gp_result(granularity, 'macd_lines', macd_signature)
                
                # CALL ACTUAL GP5 COMPUTE FUNCTION
                # OUTPUT: historical_close (np.ndarray[float]), realtime_current (float)
                macd_candles_result = self._compute_macd_lines_candles(macd_line, granularity)
                
                # CACHE STORAGE (exactly as in GP5 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'macd_lines_candles', cache_signature, macd_candles_result)
                print(f"     Generated MACD candles({fast},{slow}) for {granularity}")
                
    def _process_gp6_batch(self, macd_signal_params: Set):
        """
        GP6 Batch: Generate MACD signal lines for all combinations
        
        CRITICAL: Implements exact input/output pattern from GP6 stub
        """
        for granularity, fast, slow, signal in macd_signal_params:
            cache_signature = f"macd_signal_se_{fast}_le_{slow}_signal_{signal}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'macd_signal', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP6 stub) - now from disk
                macd_candles_signature = f"macd_candles_se_{fast}_le_{slow}_gran_{granularity}"
                macd_candles = self.disk_cache_manager.load_gp_result(granularity, 'macd_lines_candles', macd_candles_signature)
                
                # Extract historical_close (as specified in GP6 stub)
                historical_close = macd_candles['historical_close']
                
                # CALL ACTUAL GP6 COMPUTE FUNCTION
                # OUTPUT: signal_line (np.ndarray[float]) - EMA of MACD line
                signal_result = self._compute_macd_signal(historical_close, signal, granularity)
                
                # CACHE STORAGE (exactly as in GP6 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'macd_signal', cache_signature, signal_result)
                print(f"     Generated MACD signal({fast},{slow},{signal}) for {granularity}")
                
    def _process_gp7_batch(self, macd_hist_params: Set):
        """
        GP7 Batch: Generate MACD histograms for all combinations
        
        CRITICAL: Implements exact input/output pattern from GP7 stub
        """
        for granularity, fast, slow, signal in macd_hist_params:
            cache_signature = f"macd_hist_se_{fast}_le_{slow}_signal_{signal}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'macd_hist', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP7 stub) - now from disk
                macd_signature = f"macd_se_{fast}_le_{slow}_gran_{granularity}"
                macd_line = self.disk_cache_manager.load_gp_result(granularity, 'macd_lines', macd_signature)
                
                signal_signature = f"macd_signal_se_{fast}_le_{slow}_signal_{signal}_gran_{granularity}"
                signal_line = self.disk_cache_manager.load_gp_result(granularity, 'macd_signal', signal_signature)
                
                # CALL ACTUAL GP7 COMPUTE FUNCTION
                # OUTPUT: macd_histogram (np.ndarray[float]) = MACD line - Signal line
                hist_result = self._compute_macd_hist(macd_line, signal_line, granularity)
                
                # CACHE STORAGE (exactly as in GP7 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'macd_hist', cache_signature, hist_result)
                print(f"     Generated MACD histogram({fast},{slow},{signal}) for {granularity}")
                
    def _process_gp8_batch(self, swing_params: Set):
        """
        GP8 Batch: Generate swing points for all granularities
        
        CRITICAL: Implements exact input/output pattern from GP8 stub
        """
        for granularity in swing_params:
            cache_signature = f"swing_points_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'swing_points', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP8 stub) - now from disk
                candles_signature = f"candles_{granularity}"
                candles = self.disk_cache_manager.load_gp_result(granularity, 'candles', candles_signature)
                
                # Extract hist_candles (as specified in GP8 stub)
                hist_candles = candles['hist_candles']
                
                # CALL ACTUAL GP8 COMPUTE FUNCTION
                # OUTPUT: swing_highs (np.ndarray[float]), swing_lows (np.ndarray[float])
                swing_result = self._compute_swing_points(hist_candles, granularity)
                
                # CACHE STORAGE (exactly as in GP8 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'swing_points', cache_signature, swing_result)
                print(f"     Generated swing points for {granularity}")
                
    def _process_gp9_batch(self, position_params: Set):
        """
        GP9 Batch: Generate price positions for all granularities
        
        CRITICAL: Implements exact input/output pattern from GP9 stub
        """
        for granularity in position_params:
            cache_signature = f"price_position_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'price_position', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP9 stub) - now from disk
                swing_signature = f"swing_points_gran_{granularity}"
                swing_points = self.disk_cache_manager.load_gp_result(granularity, 'swing_points', swing_signature)
                
                candles_signature = f"candles_{granularity}"
                candles = self.disk_cache_manager.load_gp_result(granularity, 'candles', candles_signature)
                
                # Extract swing_highs, swing_lows, hist_candles (as specified in GP9 stub)
                swing_highs = swing_points['swing_highs']
                swing_lows = swing_points['swing_lows']
                hist_candles = candles['hist_candles']
                
                # CALL ACTUAL GP9 COMPUTE FUNCTION
                # OUTPUT: price_position (np.ndarray[float]) - 0-1 position between swing high/low
                position_result = self._compute_price_position(swing_highs, swing_lows, hist_candles, granularity)
                
                # CACHE STORAGE (exactly as in GP9 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'price_position', cache_signature, position_result)
                print(f"     Generated price position for {granularity}")
                
    def _process_gp10_batch(self, norm_macd_params: Set):
        """
        GP10 Batch: Normalize MACD with ATR for all combinations
        
        CRITICAL: Implements exact input/output pattern from GP10 stub
        """
        for granularity, fast, slow, signal, atr_period in norm_macd_params:
            line_signature = f"norm_macd_line_se_{fast}_le_{slow}_atr_{atr_period}_gran_{granularity}"
            hist_signature = f"norm_macd_hist_se_{fast}_le_{slow}_signal_{signal}_atr_{atr_period}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'norm_macd_line', line_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP10 stub) - now from disk
                macd_signature = f"macd_se_{fast}_le_{slow}_gran_{granularity}"
                macd_line = self.disk_cache_manager.load_gp_result(granularity, 'macd_lines', macd_signature)
                
                hist_sig = f"macd_hist_se_{fast}_le_{slow}_signal_{signal}_gran_{granularity}"
                macd_hist = self.disk_cache_manager.load_gp_result(granularity, 'macd_hist', hist_sig)
                
                atr_signature = f"atr_period_{atr_period}_gran_{granularity}"
                atr = self.disk_cache_manager.load_gp_result(granularity, 'atr', atr_signature)
                
                # CALL ACTUAL GP10 COMPUTE FUNCTION
                # OUTPUT: normalized_macd_line (np.ndarray[float]), normalized_macd_hist (np.ndarray[float])
                norm_results = self._compute_norm_macd(macd_line, macd_hist, atr, granularity)
                
                # CACHE STORAGE (exactly as in GP10 stub - two separate signatures) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'norm_macd_line', line_signature, norm_results['normalized_macd_line'])
                self.disk_cache_manager.save_gp_result(granularity, 'norm_macd_hist', hist_signature, norm_results['normalized_macd_hist'])
                print(f"     Generated normalized MACD({fast},{slow},{signal}) with ATR({atr_period}) for {granularity}")
                
    def _process_gp11_batch(self, bias_params: Set):
        """
        GP11 Batch: Generate bias classifications for all combinations
        
        CRITICAL: Implements exact input/output pattern from GP11 stub
        """
        for param_tuple in bias_params:
            granularity, fast, slow, signal, atr_period, bias_thresholds_tuple = param_tuple
            bias_thresholds = dict(bias_thresholds_tuple)
            cache_signature = f"bias_se_{fast}_le_{slow}_signal_{signal}_atr_{atr_period}_bull_{bias_thresholds['bullish']}_bear_{bias_thresholds['bearish']}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'bias_classification', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP11 stub) - now from disk
                norm_line_signature = f"norm_macd_line_se_{fast}_le_{slow}_atr_{atr_period}_gran_{granularity}"
                normalized_macd_line = self.disk_cache_manager.load_gp_result(granularity, 'norm_macd_line', norm_line_signature)
                
                norm_hist_signature = f"norm_macd_hist_se_{fast}_le_{slow}_signal_{signal}_atr_{atr_period}_gran_{granularity}"
                normalized_macd_hist = self.disk_cache_manager.load_gp_result(granularity, 'norm_macd_hist', norm_hist_signature)
                
                # CALL ACTUAL GP11 COMPUTE FUNCTION
                # OUTPUT: bias_classification (np.ndarray[int]) - 1=bullish, -1=bearish, 0=neutral
                bias_result = self._compute_bias_classification(normalized_macd_line, normalized_macd_hist, bias_thresholds, granularity)
                
                # CACHE STORAGE (exactly as in GP11 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'bias_classification', cache_signature, bias_result)
                print(f"     Generated bias classification for {granularity} with thresholds {bias_thresholds}")
                
    def _process_gp12_batch(self, signal_params: Set):
        """
        GP12 Batch: Generate trading signals for all combinations
        
        CRITICAL: Implements exact input/output pattern from GP12 stub
        """
        for param_tuple in signal_params:
            granularity, fast, slow, signal, atr_period, bias_thresholds_tuple, position_thresholds_tuple = param_tuple
            bias_thresholds = dict(bias_thresholds_tuple)
            position_thresholds = dict(position_thresholds_tuple)
            cache_signature = f"signal_gran_{granularity}_se_{fast}_le_{slow}_signal_{signal}_atr_{atr_period}_bull_{bias_thresholds['bullish']}_bear_{bias_thresholds['bearish']}_pos_high_{position_thresholds['high']}_pos_low_{position_thresholds['low']}"
            
            if not self.disk_cache_manager.cache_exists(granularity, 'trading_signal', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP12 stub) - now from disk
                bias_signature = f"bias_se_{fast}_le_{slow}_signal_{signal}_atr_{atr_period}_bull_{bias_thresholds['bullish']}_bear_{bias_thresholds['bearish']}_gran_{granularity}"
                bias = self.disk_cache_manager.load_gp_result(granularity, 'bias_classification', bias_signature)
                
                position_signature = f"price_position_gran_{granularity}"
                position = self.disk_cache_manager.load_gp_result(granularity, 'price_position', position_signature)
                
                # CALL ACTUAL GP12 COMPUTE FUNCTION
                # OUTPUT: buy_signals, sell_signals, signal_strength, bias_component, position_component
                # CRITICAL: Combines bias and position analysis from same granularity for consistent signals
                signal_result = self._compute_trading_signal(bias, position, bias_thresholds, position_thresholds, granularity)
                
                # CACHE STORAGE (exactly as in GP12 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result(granularity, 'trading_signal', cache_signature, signal_result)
                print(f"     Generated trading signals for {granularity}")
                
    def _process_gp13_batch(self, tp_ratio_params: Set):
        """
        GP13 Batch: Calculate TP ratios for all parameter combinations
        
        CRITICAL: Implements exact input/output pattern from GP13 stub
        """
        for sl_ratio, sl_tp_ratio in tp_ratio_params:
            cache_signature = f"tp_ratio_sl_{sl_ratio}_sl_tp_{sl_tp_ratio}"
            
            if not self.disk_cache_manager.cache_exists('parameters', 'tp_ratio', cache_signature):
                # NO DEPENDENCY RETRIEVAL (parameter-only calculations as in GP13 stub)
                # CALL ACTUAL GP13 COMPUTE FUNCTION
                # OUTPUT: tp_ratio (float), sl_ratio (float), sl_tp_ratio (float), risk_reward_ratio (float)
                tp_result = self._compute_tp_ratio(sl_ratio, sl_tp_ratio)
                
                # CACHE STORAGE (exactly as in GP13 stub) - now saved to disk
                # GRANULARITY: Independent (parameters only)
                self.disk_cache_manager.save_gp_result('parameters', 'tp_ratio', cache_signature, tp_result)
                print(f"     Generated TP ratio for SL({sl_ratio}) SL_TP({sl_tp_ratio})")
                
    def _process_gp14_batch(self, sl_tp_params: Set):
        """
        GP14 Batch: Calculate SL/TP values for all combinations
        
        CRITICAL: Implements exact input/output pattern from GP14 stub
        """
        for granularity, atr_period, sl_ratio, sl_tp_ratio in sl_tp_params:
            cache_signature = f"sl_tp_values_atr_{atr_period}_sl_{sl_ratio}_sl_tp_{sl_tp_ratio}_gran_{granularity}"
            
            if not self.disk_cache_manager.cache_exists('parameters', 'sl_tp_values', cache_signature):
                # DEPENDENCY RETRIEVAL (exactly as in GP14 stub) - now from disk
                tp_ratio_signature = f"tp_ratio_sl_{sl_ratio}_sl_tp_{sl_tp_ratio}"
                tp_ratio_data = self.disk_cache_manager.load_gp_result('parameters', 'tp_ratio', tp_ratio_signature)
                
                atr_signature = f"atr_period_{atr_period}_gran_{granularity}"
                atr = self.disk_cache_manager.load_gp_result(granularity, 'atr', atr_signature)
                
                # CALL ACTUAL GP14 COMPUTE FUNCTION
                # OUTPUT: stop_loss_distance (float), take_profit_distance (float), position_size_multiplier (float), etc.
                # CRITICAL: Uses ATR from same granularity for risk calculations
                sl_tp_result = self._compute_sl_tp_values(tp_ratio_data, atr, atr_period, sl_ratio, sl_tp_ratio, granularity)
                
                # CACHE STORAGE (exactly as in GP14 stub) - now saved to disk
                self.disk_cache_manager.save_gp_result('parameters', 'sl_tp_values', cache_signature, sl_tp_result)
                print(f"     Generated SL/TP values for {granularity} ATR({atr_period})")
    
    def _assemble_array_results_and_save(self, combinations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Assemble individual combination results from cached numpy arrays
        
        Array Assembly Process:
        1. For each combination, fetch required arrays from disk cache
        2. Organize arrays into final result structure
        3. Save assembled results to data/ directory
        4. Return list of results for immediate use
        
        Array Result Structure:
        - All arrays are numpy arrays (no complex data structures)
        - GP1: OHLC arrays (n,4) for historical and realtime candles
        - GP2-GP14: Feature arrays (n,) or (n,k) for various indicators
        - Results ready for ML training, backtesting, or analysis
        """
        
        print(f"   📏 Assembling {len(combinations)} combination results from cached arrays")
        final_results = []
        
        for combination in combinations:
            # Assemble arrays for this specific combination from cache
            result = self._assemble_combination_arrays(combination)
            
            # Save individual result to data/ directory as pickle file
            combo_id = combination.get('combo_id', f"combo_{len(final_results)}")
            self.disk_cache_manager.save_assembled_arrays(result['arrays'], combo_id)
            final_results.append(result)
        
        # Save combinations metadata to contract directory
        self.disk_cache_manager.save_metadata(combinations)
        
        print(f"   💾 Saved {len(combinations)} assembled array results to data/ directory")
        return final_results
    
    def _assemble_combination_arrays(self, combination: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assemble numpy arrays for individual combination from batch-processed array cache
        
        Array Assembly:
        1. Fetch all required numpy arrays from disk cache using combination parameters
        2. Organize arrays into clean structure with array metadata
        3. No complex nested structures - just arrays and basic info
        
        Result Structure:
        - arrays: Dict[str, np.ndarray] - All numpy arrays for this combination
        - metadata: Basic information about combination parameters
        - array_info: Shape and type information for arrays
        """
        
        granularity = StandardParameterExtractor.get_granularity(combination)
        
        # Fetch all required arrays from disk cache
        arrays = {
            # Foundation arrays
            'hist_candles': self._get_array_for_combination('candles', combination)['hist_candles'],
            'rt_candles': self._get_array_for_combination('candles', combination)['rt_candles'],
            'atr': self._get_array_for_combination('atr', combination),
            
            # MACD arrays
            'ma_fast': self._get_array_for_combination('ma_fast', combination),
            'ma_slow': self._get_array_for_combination('ma_slow', combination),
            'macd_line': self._get_array_for_combination('macd_lines', combination),
            'macd_signal': self._get_array_for_combination('macd_signal', combination),
            'macd_hist': self._get_array_for_combination('macd_hist', combination),
            
            # Trading arrays
            'swing_highs': self._get_array_for_combination('swing_points', combination)['swing_highs'],
            'swing_lows': self._get_array_for_combination('swing_points', combination)['swing_lows'],
            'price_position': self._get_array_for_combination('price_position', combination),
            'bias_classification': self._get_array_for_combination('bias_classification', combination),
            'trading_signals': self._get_array_for_combination('trading_signal', combination),
            
            # Risk management arrays
            'sl_distances': self._get_array_for_combination('sl_tp_values', combination)['sl_distances'],
            'tp_distances': self._get_array_for_combination('sl_tp_values', combination)['tp_distances']
        }
        
        # Array metadata for inspection and validation
        array_info = {
            name: {'shape': arr.shape, 'dtype': str(arr.dtype)}
            for name, arr in arrays.items() if arr is not None
        }
        
        return {
            'arrays': arrays,  # All numpy arrays for this combination
            'metadata': {
                'combo_id': combination.get('combo_id'),
                'parameters': combination,
                'granularity': granularity,
                'processing_method': 'array_batch_processing'
            },
            'array_info': array_info  # Shape and type information
        }
    
    def _get_array_for_combination(self, array_type: str, combination: Dict[str, Any]) -> Any:
        """
        Get specific numpy array for this combination's parameters from array cache
        
        Array Retrieval:
        1. Construct array cache signature using combination parameters
        2. Load numpy array from disk cache using signature
        3. Return array (or dict of arrays for GP1 and some others)
        
        Array Types:
        - candles: {"hist_candles": array(n,4), "rt_candles": array(n,4)}
        - atr, ma_fast, ma_slow: array(n,)
        - trading_signals: array(n,) with (-1, 0, 1) values
        - sl_distances, tp_distances: array(n,) with distance values
        """
        
        granularity = StandardParameterExtractor.get_granularity(combination)
        
        try:
            if array_type == 'candles':
                signature = f"candles_{granularity}"
                return self.disk_cache_manager.load_array(granularity, 'candles', signature)
            elif array_type == 'atr':
                atr_period = StandardParameterExtractor.get_atr_period(combination)
                signature = f"atr_{atr_period}"
                return self.disk_cache_manager.load_array(granularity, 'atr', signature)
            elif array_type == 'ma_fast':
                macd_params = StandardParameterExtractor.get_macd_params(combination)
                signature = f"ma_{macd_params['fast']}"
                return self.disk_cache_manager.load_array(granularity, 'ma', signature)
            elif array_type == 'ma_slow':
                macd_params = StandardParameterExtractor.get_macd_params(combination)
                signature = f"ma_{macd_params['slow']}"
                return self.disk_cache_manager.load_array(granularity, 'ma', signature)
            elif array_type == 'trading_signal':
                # Use ArrayCacheSignatureGenerator for complex signatures
                from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
                signature = ArrayCacheSignatureGenerator.create_array_signature('trading_signal', granularity, **StandardParameterExtractor.extract_parameters_from_combination(combination))
                return self.disk_cache_manager.load_array(granularity, 'trading_signal', signature)
            elif array_type == 'sl_tp_values':
                sl_ratio = StandardParameterExtractor.get_sl_ratio(combination)
                sl_tp_ratio = StandardParameterExtractor.get_sl_tp_ratio(combination)
                atr_period = StandardParameterExtractor.get_atr_period(combination)
                signature = f"sl_tp_{sl_ratio}_{sl_tp_ratio}_{atr_period}"
                return self.disk_cache_manager.load_array('parameters', 'sl_tp_values', signature)
            # Add other array types as needed
            else:
                return None
        except Exception as e:
            print(f"⚠️  Failed to load {array_type} array from cache: {e}")
            return None
    
    def _ensure_granularity_cache_exists(self, granularity: str):
        """No longer needed - disk cache manager handles directory creation automatically"""
        pass
    
    def get_cache_summary(self) -> Dict[str, Dict[str, int]]:
        """Get disk cache statistics organized by granularity"""
        return self.memory_manager.get_cache_statistics()
    
    def clear_cache(self):
        """Clear all disk cached results"""
        self.disk_cache_manager.clear_cache()
        print("🧹 All disk cache cleared")
```

## Integration with Individual GPs

### **GP Function Interface**
Each GP will be implemented as separate functions with single-granularity interfaces:
- **Granularity Parameter**: All GPs use consistent single granularity
- **Input Data**: Required data from single-granularity cache
- **Parameters**: Specific parameters for this GP
- **Returns**: Computed result to store in single-granularity cache

```python
# Example GP array function interfaces:
def _compute_ohlc_arrays(price_df: pd.DataFrame, granularity: str) -> Dict[str, np.ndarray]:
    """GP1: Generate OHLC arrays from price data"""
    return {"hist_candles": np.array, "rt_candles": np.array}  # Both (n,4)

def _compute_atr_array(hist_candles_array: np.ndarray, atr_period: int) -> np.ndarray:
    """GP2: Compute ATR array from OHLC array"""
    return np.array  # (n,) with ATR values

def _compute_ma_array(hist_candles_array: np.ndarray, lookback: int) -> np.ndarray:
    """GP3: Compute MA array for specific lookback period"""
    return np.array  # (n,) with MA values

def _compute_trading_signal_array(
    bias_array: np.ndarray, 
    position_array: np.ndarray, 
    bias_thresholds: Dict[str, float],
    position_thresholds: Dict[str, float]
) -> np.ndarray:
    """GP12: Generate trading signal array from bias and position arrays"""
    return np.array  # (n,) with (-1, 0, 1) signal values
```

## Success Metrics

### **Array Processing Targets**
- ✅ **Numpy Array Batch Processor**: One GPOrganizer handles all 14 GPs with array transformations
- ✅ **Array Cache Efficiency**: 90%+ computation elimination through intelligent array reuse
- ✅ **Clean Array Interfaces**: Each GP transforms arrays → arrays with clear signatures
- ✅ **Massive Array Reuse**: ATR(14) array generated once, reused by 50+ combinations

### **Architecture Targets**
- ✅ **Array-Focused Design**: All features stored as numpy arrays (no complex data structures)
- ✅ **Disk-Based Array Caching**: Persistent numpy array storage with 1TB management
- ✅ **Dependency Management**: Array dependencies handled in GP1→GP14 order
- ✅ **Memory Efficiency**: 1D arrays for most features, (n,4) for OHLC only

### **Performance Targets**
- ✅ **Batch Processing Efficiency**: Process ALL combinations through GP1, then ALL through GP2, etc.
- ✅ **Array Assembly Speed**: Individual results assembled quickly from cached arrays
- ✅ **Scalable Architecture**: Array processing scales efficiently with combination count
- ✅ **GPU/CPU Ready**: Numpy arrays perfect for parallel processing and GPU acceleration

This numpy array batch processor achieves massive computational efficiency through intelligent array caching and reuse.