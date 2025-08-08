# Phase 1.3: ArrayCacheSignatureGenerator

## 🎯 Sub-Phase Objective

Implement robust cache signature generation system that creates unique, consistent, and collision-resistant identifiers for array cache entries. This is critical for ensuring correct array reuse across the batch processing system.

## 📋 Development Context

### **Architecture Context**
- **Position in System**: Bridge between combination parameters and disk cache storage
- **Data Flow**: CombinationParameters → Signature Generation → Cache Keys → DiskCacheManager
- **Critical Function**: Ensures same parameters always generate same signature
- **Performance Impact**: Called thousands of times during batch processing

### **Critical Requirements from Main Architecture**
- **Consistency**: Same parameters must always generate identical signatures
- **Collision Resistance**: Different parameters must generate different signatures
- **Performance**: Fast generation for 1000s of combinations
- **Debugging**: Signatures should be somewhat human-readable when possible
- **GP Coverage**: Support all 14 GP types with their specific parameter patterns

### **Cache Reuse Dependency**
This component is CRITICAL for achieving 90%+ computation elimination:
- ATR(14) for 15min must generate same signature across all combinations using it
- MA(12) for 15min must generate same signature whether used as fast or slow MA
- Complex trading signals must generate consistent signatures for identical parameter sets

## 🔧 Implementation Requirements

### **Core Signature Generation Class**
```python
# File: src/optimization/core_data_structures.py (continued from Phase 1.2)

import hashlib
from typing import Dict, Any, List, Tuple

class ArrayCacheSignatureGenerator:
    """
    Signature generation for array cache keys - optimized for batch processing
    
    CRITICAL DESIGN PRINCIPLES:
    1. Same parameters → Same signature (consistency)
    2. Different parameters → Different signatures (collision resistance)
    3. Human-readable signatures when possible (debugging)
    4. Fast generation for batch processing performance
    5. Support for all 14 GP parameter patterns
    
    SIGNATURE PATTERNS:
    - Simple GPs: Use parameter-based names (e.g., "atr_14", "ma_12")
    - Complex GPs: Use hash-based names (e.g., "signal_a3b7c2d9")
    - Granularity-only GPs: Use simple names (e.g., "candles", "swing", "position")
    """
    
    @staticmethod
    def create_array_signature(gp_type: str, granularity: str, **params) -> str:
        """
        Create array cache signature for disk storage
        
        CRITICAL: This method determines cache reuse efficiency
        Must generate identical signatures for identical parameter sets
        
        Args:
            gp_type: GP type identifier ('atr', 'candles', 'trading_signal', etc.)
            granularity: Time granularity ('15min', '30min', etc.)
            **params: All parameters needed for this GP type
            
        Returns:
            str: Unique cache signature for this parameter combination
        """
        if not gp_type or not isinstance(gp_type, str):
            raise ValueError("gp_type must be non-empty string")
        
        if not granularity or not isinstance(granularity, str):
            raise ValueError("granularity must be non-empty string")
        
        # Dispatch to specific signature generators based on GP type
        signature_generators = {
            # Foundation GPs (1-3)
            'candles': ArrayCacheSignatureGenerator._generate_candles_signature,
            'atr': ArrayCacheSignatureGenerator._generate_atr_signature,
            'ma': ArrayCacheSignatureGenerator._generate_ma_signature,
            
            # MACD Chain GPs (4-7)
            'macd_lines': ArrayCacheSignatureGenerator._generate_macd_lines_signature,
            'macd_lines_candles': ArrayCacheSignatureGenerator._generate_macd_candles_signature,
            'macd_signal': ArrayCacheSignatureGenerator._generate_macd_signal_signature,
            'macd_hist': ArrayCacheSignatureGenerator._generate_macd_hist_signature,
            
            # Swing Analysis GPs (8-9)
            'swing_points': ArrayCacheSignatureGenerator._generate_swing_signature,
            'price_position': ArrayCacheSignatureGenerator._generate_position_signature,
            
            # Advanced Analysis GPs (10-12)
            'norm_macd_line': ArrayCacheSignatureGenerator._generate_norm_macd_line_signature,
            'norm_macd_hist': ArrayCacheSignatureGenerator._generate_norm_macd_hist_signature,
            'bias_classification': ArrayCacheSignatureGenerator._generate_bias_signature,
            'trading_signal': ArrayCacheSignatureGenerator._generate_trading_signal_signature,
            
            # Risk Management GPs (13-14)
            'sl_distances': ArrayCacheSignatureGenerator._generate_sl_distances_signature,
            'tp_distances': ArrayCacheSignatureGenerator._generate_tp_distances_signature
        }
        
        generator = signature_generators.get(gp_type)
        if not generator:
            # Fallback for unknown GP types
            return ArrayCacheSignatureGenerator._generate_hash_signature(gp_type, granularity, **params)
        
        try:
            signature = generator(granularity, **params)
            
            # Validate signature format
            if not signature or not isinstance(signature, str):
                raise ValueError(f"Invalid signature generated for {gp_type}: {signature}")
            
            # Ensure signature is filesystem-safe
            if any(char in signature for char in '<>:"/\\|?*'):
                raise ValueError(f"Signature contains invalid filesystem characters: {signature}")
            
            return signature
            
        except Exception as e:
            raise RuntimeError(f"Failed to generate signature for {gp_type}: {e}")
    
    # Foundation GP Signature Generators
    @staticmethod
    def _generate_candles_signature(granularity: str, **params) -> str:
        """GP1: Candles signature - granularity handled by directory structure"""
        return "candles"
    
    @staticmethod
    def _generate_atr_signature(granularity: str, **params) -> str:
        """GP2: ATR signature - period only (granularity handled by directory structure)"""
        atr_period = params.get('atr_period')
        if atr_period is None:
            raise ValueError("atr_period required for ATR signature")
        return f"atr_{atr_period}"
    
    @staticmethod
    def _generate_ma_signature(granularity: str, **params) -> str:
        """GP3: MA signature - individual lookback period ONLY"""
        lookback = params.get('lookback')
        if lookback is None:
            raise ValueError("MA signature requires explicit 'lookback' parameter - do not pass MACD params")
        return f"ma_{lookback}"
    
    # MACD Chain Signature Generators
    @staticmethod
    def _generate_macd_lines_signature(granularity: str, **params) -> str:
        """GP4: MACD Lines signature - fast/slow combination"""
        fast = params.get('fast')
        slow = params.get('slow')
        if fast is None or slow is None:
            raise ValueError("fast and slow required for MACD lines signature")
        return f"macd_{fast}_{slow}"
    
    @staticmethod
    def _generate_macd_candles_signature(granularity: str, **params) -> str:
        """GP5: MACD Candles signature - same as MACD lines"""
        return ArrayCacheSignatureGenerator._generate_macd_lines_signature(granularity, **params)
    
    @staticmethod
    def _generate_macd_signal_signature(granularity: str, **params) -> str:
        """GP6: MACD Signal signature - fast/slow/signal combination"""
        fast = params.get('fast')
        slow = params.get('slow')
        signal = params.get('signal')
        if fast is None or slow is None or signal is None:
            raise ValueError("fast, slow, and signal required for MACD signal signature")
        return f"macd_signal_{fast}_{slow}_{signal}"
    
    @staticmethod
    def _generate_macd_hist_signature(granularity: str, **params) -> str:
        """GP7: MACD Histogram signature - same as MACD signal"""
        return ArrayCacheSignatureGenerator._generate_macd_signal_signature(granularity, **params)
    
    # Swing Analysis Signature Generators
    @staticmethod
    def _generate_swing_signature(granularity: str, **params) -> str:
        """GP8: Swing Points signature - granularity handled by directory structure"""
        return "swing"
    
    @staticmethod
    def _generate_position_signature(granularity: str, **params) -> str:
        """GP9: Price Position signature - granularity handled by directory structure"""
        return "position"
    
    # Advanced Analysis Signature Generators
    @staticmethod
    def _generate_norm_macd_line_signature(granularity: str, **params) -> str:
        """GP10a: Normalized MACD Line signature - MACD params + ATR period"""
        fast = params.get('fast')
        slow = params.get('slow')
        atr_period = params.get('atr_period')
        if fast is None or slow is None or atr_period is None:
            raise ValueError("fast, slow, and atr_period required for normalized MACD line signature")
        return f"norm_macd_line_{fast}_{slow}_{atr_period}"
    
    @staticmethod
    def _generate_norm_macd_hist_signature(granularity: str, **params) -> str:
        """GP10b: Normalized MACD Histogram signature - MACD params + signal + ATR"""
        fast = params.get('fast')
        slow = params.get('slow')
        signal = params.get('signal')
        atr_period = params.get('atr_period')
        if fast is None or slow is None or signal is None or atr_period is None:
            raise ValueError("fast, slow, signal, and atr_period required for normalized MACD hist signature")
        return f"norm_macd_hist_{fast}_{slow}_{signal}_{atr_period}"
    
    @staticmethod
    def _generate_bias_signature(granularity: str, **params) -> str:
        """GP11: Bias Classification signature - normalized MACD + bias thresholds"""
        # Get base normalized MACD parameters
        fast = params.get('fast')
        slow = params.get('slow')
        signal = params.get('signal')
        atr_period = params.get('atr_period')
        
        # Get bias thresholds
        bias_bullish = params.get('bias_bullish')
        bias_bearish = params.get('bias_bearish')
        
        if any(x is None for x in [fast, slow, signal, atr_period, bias_bullish, bias_bearish]):
            raise ValueError("fast, slow, signal, atr_period, bias_bullish, bias_bearish required for bias signature")
        
        # Use hash for complex parameter combinations
        param_str = f"bias_{fast}_{slow}_{signal}_{atr_period}_{bias_bullish}_{bias_bearish}"
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:8]
        return f"bias_{param_hash}"
    
    @staticmethod
    def _generate_trading_signal_signature(granularity: str, **params) -> str:
        """GP12: Trading Signal signature - all parameters (most complex)"""
        # Required parameters for trading signals
        required_params = [
            'fast', 'slow', 'signal', 'atr_period',
            'bias_bullish', 'bias_bearish', 'pos_high', 'pos_low'
        ]
        
        # Check all required parameters are present
        for param in required_params:
            if params.get(param) is None:
                raise ValueError(f"{param} required for trading signal signature")
        
        # Create deterministic parameter string
        param_values = [str(params[param]) for param in sorted(required_params)]
        param_str = f"signal_{'_'.join(param_values)}"
        
        # Use hash for manageable signature length
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:12]  # Longer hash for complex parameters
        return f"signal_{param_hash}"
    
    # Risk Management Signature Generators
    @staticmethod
    def _generate_sl_distances_signature(granularity: str, **params) -> str:
        """GP13: SL Distances signature - sl_ratio + ATR period"""
        sl_ratio = params.get('sl_ratio')
        atr_period = params.get('atr_period')
        if sl_ratio is None or atr_period is None:
            raise ValueError("sl_ratio and atr_period required for SL distances signature")
        
        # Format float consistently to avoid precision issues
        sl_str = f"{sl_ratio:.4f}".rstrip('0').rstrip('.')
        return f"sl_distances_{sl_str}_{atr_period}"
    
    @staticmethod
    def _generate_tp_distances_signature(granularity: str, **params) -> str:
        """GP14: TP Distances signature - sl_ratio + sl_tp_ratio + ATR period"""
        sl_ratio = params.get('sl_ratio')
        sl_tp_ratio = params.get('sl_tp_ratio')
        atr_period = params.get('atr_period')
        if sl_ratio is None or sl_tp_ratio is None or atr_period is None:
            raise ValueError("sl_ratio, sl_tp_ratio, and atr_period required for TP distances signature")
        
        # Format floats consistently
        sl_str = f"{sl_ratio:.4f}".rstrip('0').rstrip('.')
        sl_tp_str = f"{sl_tp_ratio:.4f}".rstrip('0').rstrip('.')
        return f"tp_distances_{sl_str}_{sl_tp_str}_{atr_period}"
    
    # Fallback Hash Generator
    @staticmethod
    def _generate_hash_signature(gp_type: str, granularity: str, **params) -> str:
        """Fallback hash-based signature for unknown GP types"""
        # Create deterministic parameter string
        param_items = sorted(params.items())
        param_str = f"{gp_type}_{granularity}_{'_'.join(f'{k}_{v}' for k, v in param_items)}"
        
        # Generate hash
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:10]
        return f"{gp_type}_{param_hash}"
```

### **Parameter Extraction Integration**
```python
class StandardParameterExtractor:
    """
    CRITICAL: Standardized parameter extraction to ensure consistent signatures
    
    This class bridges between user combination parameters and signature generation
    Must extract parameters in exactly the same way every time
    """
    
    @staticmethod
    def get_granularity(combination: Dict[str, Any]) -> str:
        """Get granularity with consistent default"""
        granularity = combination.get('granularity', '15min')
        if not isinstance(granularity, str):
            raise TypeError("granularity must be string")
        return granularity
    
    @staticmethod 
    def get_macd_params(combination: Dict[str, Any]) -> Dict[str, int]:
        """Get MACD parameters with consistent defaults and validation"""
        macd_params = combination.get('macd_params', {'fast': 12, 'slow': 26, 'signal': 9})
        
        if not isinstance(macd_params, dict):
            raise TypeError("macd_params must be dictionary")
        
        # Ensure all required keys present
        required_keys = {'fast', 'slow', 'signal'}
        if not required_keys.issubset(macd_params.keys()):
            raise ValueError(f"macd_params must contain keys: {required_keys}")
        
        # Ensure all values are integers
        for key, value in macd_params.items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"macd_params['{key}'] must be positive integer, got {value}")
        
        return macd_params
    
    @staticmethod
    def get_atr_period(combination: Dict[str, Any]) -> int:
        """Get ATR period with consistent default and validation"""
        atr_period = combination.get('atr_period', 14)
        
        if not isinstance(atr_period, int) or atr_period <= 0:
            raise ValueError(f"atr_period must be positive integer, got {atr_period}")
        
        return atr_period
    
    @staticmethod
    def get_bias_thresholds(combination: Dict[str, Any]) -> Dict[str, float]:
        """Get bias thresholds with consistent defaults and validation"""
        bias_thresholds = combination.get('bias_thresholds', {'bullish': 0.5, 'bearish': -0.5})
        
        if not isinstance(bias_thresholds, dict):
            raise TypeError("bias_thresholds must be dictionary")
        
        # Ensure required keys present
        required_keys = {'bullish', 'bearish'}
        if not required_keys.issubset(bias_thresholds.keys()):
            raise ValueError(f"bias_thresholds must contain keys: {required_keys}")
        
        # Validate values
        for key, value in bias_thresholds.items():
            if not isinstance(value, (int, float)):
                raise TypeError(f"bias_thresholds['{key}'] must be number, got {type(value)}")
        
        return bias_thresholds
    
    @staticmethod
    def get_position_thresholds(combination: Dict[str, Any]) -> Dict[str, float]:
        """Get position thresholds with consistent defaults and validation"""
        position_thresholds = combination.get('position_thresholds', {'high': 0.7, 'low': 0.3})
        
        if not isinstance(position_thresholds, dict):
            raise TypeError("position_thresholds must be dictionary")
        
        # Ensure required keys present
        required_keys = {'high', 'low'}
        if not required_keys.issubset(position_thresholds.keys()):
            raise ValueError(f"position_thresholds must contain keys: {required_keys}")
        
        # Validate values and logical ordering
        high_val = position_thresholds['high']
        low_val = position_thresholds['low']
        
        if not isinstance(high_val, (int, float)) or not isinstance(low_val, (int, float)):
            raise TypeError("position_thresholds values must be numbers")
        
        if high_val <= low_val:
            raise ValueError("position_thresholds['high'] must be > position_thresholds['low']")
        
        return position_thresholds
    
    @staticmethod
    def get_sl_ratio(combination: Dict[str, Any]) -> float:
        """Get stop loss ratio with consistent default and validation"""
        sl_ratio = combination.get('sl_ratio', 0.02)
        
        if not isinstance(sl_ratio, (int, float)) or sl_ratio <= 0:
            raise ValueError(f"sl_ratio must be positive number, got {sl_ratio}")
        
        return float(sl_ratio)  # Ensure float type
    
    @staticmethod
    def get_sl_tp_ratio(combination: Dict[str, Any]) -> float:
        """Get SL/TP ratio with consistent default and validation"""
        sl_tp_ratio = combination.get('sl_tp_ratio', 2.0)
        
        if not isinstance(sl_tp_ratio, (int, float)) or sl_tp_ratio <= 0:
            raise ValueError(f"sl_tp_ratio must be positive number, got {sl_tp_ratio}")
        
        return float(sl_tp_ratio)  # Ensure float type
    
    @staticmethod
    def extract_signature_parameters(gp_type: str, combination: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract all parameters needed for signature generation for specific GP type
        
        CRITICAL: This method determines which parameters are used for each GP signature
        Must be perfectly consistent to ensure cache reuse works correctly
        """
        granularity = StandardParameterExtractor.get_granularity(combination)
        
        # Base parameters always needed
        signature_params = {'granularity': granularity}
        
        # Add GP-specific parameters
        if gp_type in ['candles']:
            # GP1: Only granularity needed
            pass
            
        elif gp_type in ['atr', 'norm_macd_line', 'norm_macd_hist', 'sl_distances', 'tp_distances']:
            # GPs that need ATR period
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            
        # NOTE: 'ma' type is NOT handled here - MA signatures require specific lookback periods
        # MA signatures are generated directly during batch processing with individual periods:
        # create_array_signature('ma', granularity, lookback=12) → "ma_12"
        # create_array_signature('ma', granularity, lookback=26) → "ma_26"
            
        elif gp_type in ['macd_lines', 'macd_lines_candles']:
            # GP4, GP5: MACD lines need fast/slow
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            signature_params['fast'] = macd_params['fast']
            signature_params['slow'] = macd_params['slow']
            
        elif gp_type in ['macd_signal', 'macd_hist']:
            # GP6, GP7: MACD signal/hist need fast/slow/signal
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            signature_params.update(macd_params)
            
        elif gp_type in ['swing_points', 'price_position']:
            # GP8, GP9: Only granularity needed
            pass
            
        elif gp_type in ['norm_macd_line']:
            # GP10a: Normalized MACD line
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            signature_params['fast'] = macd_params['fast']
            signature_params['slow'] = macd_params['slow']
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            
        elif gp_type in ['norm_macd_hist']:
            # GP10b: Normalized MACD histogram
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            signature_params.update(macd_params)
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            
        elif gp_type in ['bias_classification']:
            # GP11: Bias classification
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            bias_thresholds = StandardParameterExtractor.get_bias_thresholds(combination)
            signature_params.update(macd_params)
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            signature_params['bias_bullish'] = bias_thresholds['bullish']
            signature_params['bias_bearish'] = bias_thresholds['bearish']
            
        elif gp_type in ['trading_signal']:
            # GP12: Trading signals (most complex)
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            bias_thresholds = StandardParameterExtractor.get_bias_thresholds(combination)
            position_thresholds = StandardParameterExtractor.get_position_thresholds(combination)
            
            signature_params.update(macd_params)
            signature_params['atr_period'] = StandardParameterExtractor.get_atr_period(combination)
            signature_params['bias_bullish'] = bias_thresholds['bullish']
            signature_params['bias_bearish'] = bias_thresholds['bearish']
            signature_params['pos_high'] = position_thresholds['high']
            signature_params['pos_low'] = position_thresholds['low']
            
        elif gp_type in ['sl_distances']:
            # GP13: SL distances
            signature_params['sl_ratio'] = StandardParameterExtractor.get_sl_ratio(combination)
            
        elif gp_type in ['tp_distances']:
            # GP14: TP distances
            signature_params['sl_ratio'] = StandardParameterExtractor.get_sl_ratio(combination)
            signature_params['sl_tp_ratio'] = StandardParameterExtractor.get_sl_tp_ratio(combination)
        
        return signature_params
```

## 🧪 Testing Requirements

### **Comprehensive Signature Testing**
```python
# File: tests/test_signature_generator.py

import pytest
from src.optimization.core_data_structures import (
    ArrayCacheSignatureGenerator, StandardParameterExtractor,
    InvalidParameterError
)

class TestArrayCacheSignatureGenerator:
    """Test signature generation consistency and collision resistance"""
    
    def test_signature_consistency(self):
        """Test same parameters generate same signatures"""
        # Test multiple times to ensure consistency
        for _ in range(10):
            signature1 = ArrayCacheSignatureGenerator.create_array_signature(
                'atr', '15min', atr_period=14
            )
            signature2 = ArrayCacheSignatureGenerator.create_array_signature(
                'atr', '15min', atr_period=14
            )
            assert signature1 == signature2
            assert signature1 == "atr_14"
    
    def test_signature_collision_resistance(self):
        """Test different parameters generate different signatures"""
        signatures = set()
        
        # Test ATR with different periods
        for period in [7, 14, 21, 28]:
            sig = ArrayCacheSignatureGenerator.create_array_signature(
                'atr', '15min', atr_period=period
            )
            assert sig not in signatures, f"Collision detected for ATR period {period}"
            signatures.add(sig)
        
        # Test MA with different lookbacks
        for lookback in [12, 26, 50]:
            sig = ArrayCacheSignatureGenerator.create_array_signature(
                'ma', '15min', lookback=lookback
            )
            assert sig not in signatures, f"Collision detected for MA lookback {lookback}"
            signatures.add(sig)
    
    def test_all_gp_signatures(self):
        """Test signature generation for all GP types"""
        base_combination = {
            'combo_id': 'test',
            'granularity': '15min',
            'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
            'atr_period': 14,
            'bias_thresholds': {'bullish': 0.5, 'bearish': -0.5},
            'position_thresholds': {'high': 0.7, 'low': 0.3},
            'sl_ratio': 0.02,
            'sl_tp_ratio': 2.0
        }
        
        # NOTE: 'ma' excluded from extract_signature_parameters test since MA requires specific periods
        gp_types = [
            'candles', 'atr', 'macd_lines', 'macd_lines_candles',
            'macd_signal', 'macd_hist', 'swing_points', 'price_position',
            'norm_macd_line', 'norm_macd_hist', 'bias_classification',
            'trading_signal', 'sl_distances', 'tp_distances'
        ]
        
        signatures = {}
        for gp_type in gp_types:
            params = StandardParameterExtractor.extract_signature_parameters(gp_type, base_combination)
            signature = ArrayCacheSignatureGenerator.create_array_signature(gp_type, **params)
            
            assert signature, f"Empty signature for {gp_type}"
            assert isinstance(signature, str), f"Non-string signature for {gp_type}"
            assert len(signature) > 0, f"Empty signature for {gp_type}"
            
            signatures[gp_type] = signature
        
        # Separately test MA signature generation with specific periods
        for lookback in [12, 26, 50]:
            ma_signature = ArrayCacheSignatureGenerator.create_array_signature('ma', '15min', lookback=lookback)
            
            assert ma_signature, f"Empty MA signature for lookback {lookback}"
            assert isinstance(ma_signature, str), f"Non-string MA signature for lookback {lookback}"
            assert len(ma_signature) > 0, f"Empty MA signature for lookback {lookback}"
            
            # Add MA signatures to main signatures dict for uniqueness check
            signatures[f'ma_{lookback}'] = ma_signature
        
        # Ensure all signatures are unique (including MA signatures)
        signature_values = list(signatures.values())
        assert len(signature_values) == len(set(signature_values)), "Duplicate signatures detected"
    
    def test_filesystem_safety(self):
        """Test signatures are filesystem-safe"""
        invalid_chars = '<>:"/\\|?*'
        
        # Test with various parameter combinations
        test_combinations = [
            {'gp_type': 'atr', 'params': {'atr_period': 14}},
            {'gp_type': 'trading_signal', 'params': {
                'fast': 12, 'slow': 26, 'signal': 9, 'atr_period': 14,
                'bias_bullish': 0.5, 'bias_bearish': -0.5,
                'pos_high': 0.7, 'pos_low': 0.3
            }},
            {'gp_type': 'sl_distances', 'params': {'sl_ratio': 0.02, 'atr_period': 14}},
            {'gp_type': 'tp_distances', 'params': {'sl_ratio': 0.02, 'sl_tp_ratio': 2.0, 'atr_period': 14}}
        ]
        
        for test_case in test_combinations:
            signature = ArrayCacheSignatureGenerator.create_array_signature(
                test_case['gp_type'], '15min', **test_case['params']
            )
            
            for char in invalid_chars:
                assert char not in signature, f"Invalid filesystem char '{char}' in signature: {signature}"

class TestStandardParameterExtractor:
    """Test parameter extraction consistency"""
    
    def test_parameter_extraction_consistency(self):
        """Test parameters extracted consistently"""
        combination = {
            'combo_id': 'test_123',
            'granularity': '30min',
            'macd_params': {'fast': 8, 'slow': 21, 'signal': 5},
            'atr_period': 21,
            'bias_thresholds': {'bullish': 0.7, 'bearish': -0.7},
            'position_thresholds': {'high': 0.8, 'low': 0.2},
            'sl_ratio': 0.03,
            'sl_tp_ratio': 2.5
        }
        
        # Extract same parameters multiple times
        for _ in range(5):
            granularity = StandardParameterExtractor.get_granularity(combination)
            macd_params = StandardParameterExtractor.get_macd_params(combination)
            atr_period = StandardParameterExtractor.get_atr_period(combination)
            
            assert granularity == '30min'
            assert macd_params['fast'] == 8
            assert macd_params['slow'] == 21
            assert macd_params['signal'] == 5
            assert atr_period == 21
    
    def test_signature_parameter_extraction(self):
        """Test signature parameter extraction for different GP types"""
        combination = {
            'granularity': '15min',
            'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
            'atr_period': 14,
            'bias_thresholds': {'bullish': 0.5, 'bearish': -0.5},
            'position_thresholds': {'high': 0.7, 'low': 0.3},
            'sl_ratio': 0.02,
            'sl_tp_ratio': 2.0
        }
        
        # Test ATR parameter extraction
        atr_params = StandardParameterExtractor.extract_signature_parameters('atr', combination)
        assert 'granularity' in atr_params
        assert 'atr_period' in atr_params
        assert atr_params['atr_period'] == 14
        
        # Test trading signal parameter extraction (most complex)
        signal_params = StandardParameterExtractor.extract_signature_parameters('trading_signal', combination)
        expected_keys = {
            'granularity', 'fast', 'slow', 'signal', 'atr_period',
            'bias_bullish', 'bias_bearish', 'pos_high', 'pos_low'
        }
        assert expected_keys.issubset(signal_params.keys())
```

## 🚨 Risk Mitigation

### **Critical Risks and Solutions**
1. **Signature Collisions**: Extensive testing with parameter variations
2. **Inconsistent Generation**: Deterministic parameter ordering and formatting
3. **Performance Issues**: Efficient hash algorithms and caching
4. **Filesystem Compatibility**: Character validation and testing
5. **Parameter Type Issues**: Strong validation in parameter extraction

## ✅ Success Criteria

### **Functional Requirements**
- [ ] Same parameters always generate identical signatures
- [ ] Different parameters generate different signatures (collision-free)
- [ ] All 14 GP types supported with appropriate signature patterns
- [ ] Signatures are filesystem-safe and human-readable when possible
- [ ] Parameter extraction is consistent and validated

### **Performance Requirements**
- [ ] Signature generation completes within 1ms for simple GPs
- [ ] Complex signature generation (trading_signal) completes within 5ms
- [ ] Parameter extraction adds minimal overhead to batch processing
- [ ] Hash operations are efficient for complex parameter combinations

### **Integration Requirements**
- [ ] Signatures integrate seamlessly with DiskCacheManager file operations
- [ ] Parameter extraction works correctly with all combination formats
- [ ] Error handling provides clear messages for debugging
- [ ] Collision resistance validated with large parameter sets

## 📊 Dependencies

### **Prerequisites**
- Phase 1.2: Array-Focused Data Classes (for parameter validation)
- Python packages: hashlib (built-in), typing
- Exception classes from Phase 1.2

### **Provides for Next Sub-Phases**
- Consistent cache key generation for all array operations
- Parameter extraction framework for batch processing
- Collision-resistant signature system for cache reuse
- Foundation for memory management decisions

---

**Next Sub-Phase**: Phase 1.4 - UltraSimpleDiskCacheManager