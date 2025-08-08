"""
Test suite for Phase 1.3 ArrayCacheSignatureGenerator and StandardParameterExtractor

Comprehensive testing of signature generation consistency, collision resistance,
and parameter extraction for all 14 GP types following TDD methodology.
"""

import pytest
import time
from src.optimization.core_data_structures import (
    InvalidParameterError
)


class TestArrayCacheSignatureGenerator:
    """Test signature generation consistency and collision resistance"""
    
    def test_signature_consistency(self):
        """Test same parameters always generate identical signatures"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test multiple times to ensure consistency (critical for cache reuse)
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
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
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
        
        # Test MACD with different combinations
        macd_combinations = [
            {'fast': 12, 'slow': 26},
            {'fast': 8, 'slow': 21},
            {'fast': 15, 'slow': 30}
        ]
        for macd_params in macd_combinations:
            sig = ArrayCacheSignatureGenerator.create_array_signature(
                'macd_lines', '15min', **macd_params
            )
            assert sig not in signatures, f"Collision detected for MACD {macd_params}"
            signatures.add(sig)
    
    def test_input_validation(self):
        """Test signature generator validates inputs correctly"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test empty gp_type
        with pytest.raises(ValueError, match="gp_type must be non-empty string"):
            ArrayCacheSignatureGenerator.create_array_signature('', '15min')
        
        # Test empty granularity
        with pytest.raises(ValueError, match="granularity must be non-empty string"):
            ArrayCacheSignatureGenerator.create_array_signature('atr', '')
        
        # Test non-string gp_type
        with pytest.raises(ValueError, match="gp_type must be non-empty string"):
            ArrayCacheSignatureGenerator.create_array_signature(None, '15min')
        
        # Test non-string granularity
        with pytest.raises(ValueError, match="granularity must be non-empty string"):
            ArrayCacheSignatureGenerator.create_array_signature('atr', None)
    
    def test_atr_signature_generation(self):
        """Test ATR signature generation (GP2)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test valid ATR signature
        signature = ArrayCacheSignatureGenerator.create_array_signature(
            'atr', '15min', atr_period=14
        )
        assert signature == "atr_14"
        
        # Test different ATR periods
        test_periods = [7, 14, 21, 28, 50]
        for period in test_periods:
            signature = ArrayCacheSignatureGenerator.create_array_signature(
                'atr', '15min', atr_period=period
            )
            assert signature == f"atr_{period}"
        
        # Test missing atr_period
        with pytest.raises(ValueError, match="atr_period required for ATR signature"):
            ArrayCacheSignatureGenerator.create_array_signature('atr', '15min')
    
    def test_ma_signature_generation(self):
        """Test MA signature generation (GP3)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test valid MA signature
        signature = ArrayCacheSignatureGenerator.create_array_signature(
            'ma', '15min', lookback=12
        )
        assert signature == "ma_12"
        
        # Test different MA lookbacks
        test_lookbacks = [5, 12, 20, 26, 50, 200]
        for lookback in test_lookbacks:
            signature = ArrayCacheSignatureGenerator.create_array_signature(
                'ma', '15min', lookback=lookback
            )
            assert signature == f"ma_{lookback}"
        
        # Test missing lookback
        with pytest.raises(ValueError, match="MA signature requires explicit 'lookback' parameter"):
            ArrayCacheSignatureGenerator.create_array_signature('ma', '15min')
        
        # Test with MACD params instead of lookback (should fail)
        with pytest.raises(ValueError, match="MA signature requires explicit 'lookback' parameter"):
            ArrayCacheSignatureGenerator.create_array_signature(
                'ma', '15min', fast=12, slow=26
            )
    
    def test_candles_signature_generation(self):
        """Test Candles signature generation (GP1)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test candles signature (granularity handled by directory structure)
        signature = ArrayCacheSignatureGenerator.create_array_signature('candles', '15min')
        assert signature == "candles"
        
        # Should be same regardless of granularity (handled by directory)
        signature_30min = ArrayCacheSignatureGenerator.create_array_signature('candles', '30min')
        assert signature_30min == "candles"
    
    def test_macd_lines_signature_generation(self):
        """Test MACD Lines signature generation (GP4)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test valid MACD lines signature
        signature = ArrayCacheSignatureGenerator.create_array_signature(
            'macd_lines', '15min', fast=12, slow=26
        )
        assert signature == "macd_12_26"
        
        # Test different MACD combinations
        test_combinations = [
            (8, 21), (12, 26), (15, 30), (10, 25)
        ]
        for fast, slow in test_combinations:
            signature = ArrayCacheSignatureGenerator.create_array_signature(
                'macd_lines', '15min', fast=fast, slow=slow
            )
            assert signature == f"macd_{fast}_{slow}"
        
        # Test missing parameters
        with pytest.raises(ValueError, match="fast and slow required for MACD lines signature"):
            ArrayCacheSignatureGenerator.create_array_signature('macd_lines', '15min', fast=12)
        
        with pytest.raises(ValueError, match="fast and slow required for MACD lines signature"):
            ArrayCacheSignatureGenerator.create_array_signature('macd_lines', '15min', slow=26)
    
    def test_macd_signal_signature_generation(self):
        """Test MACD Signal signature generation (GP6)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test valid MACD signal signature
        signature = ArrayCacheSignatureGenerator.create_array_signature(
            'macd_signal', '15min', fast=12, slow=26, signal=9
        )
        assert signature == "macd_signal_12_26_9"
        
        # Test different combinations
        test_combinations = [
            (8, 21, 5), (12, 26, 9), (15, 30, 7)
        ]
        for fast, slow, signal in test_combinations:
            signature = ArrayCacheSignatureGenerator.create_array_signature(
                'macd_signal', '15min', fast=fast, slow=slow, signal=signal
            )
            assert signature == f"macd_signal_{fast}_{slow}_{signal}"
        
        # Test missing parameters
        with pytest.raises(ValueError, match="fast, slow, and signal required"):
            ArrayCacheSignatureGenerator.create_array_signature(
                'macd_signal', '15min', fast=12, slow=26
            )
    
    def test_swing_and_position_signatures(self):
        """Test Swing Points and Price Position signature generation (GP8, GP9)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test swing points signature
        swing_signature = ArrayCacheSignatureGenerator.create_array_signature('swing_points', '15min')
        assert swing_signature == "swing"
        
        # Test price position signature  
        position_signature = ArrayCacheSignatureGenerator.create_array_signature('price_position', '15min')
        assert position_signature == "position"
        
        # Should be same regardless of granularity (handled by directory)
        swing_1h = ArrayCacheSignatureGenerator.create_array_signature('swing_points', '1h')
        position_1h = ArrayCacheSignatureGenerator.create_array_signature('price_position', '1h')
        assert swing_1h == "swing"
        assert position_1h == "position"
    
    def test_normalized_macd_signatures(self):
        """Test Normalized MACD signature generation (GP10a, GP10b)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test normalized MACD line signature
        norm_line_sig = ArrayCacheSignatureGenerator.create_array_signature(
            'norm_macd_line', '15min', fast=12, slow=26, atr_period=14
        )
        assert norm_line_sig == "norm_macd_line_12_26_14"
        
        # Test normalized MACD histogram signature
        norm_hist_sig = ArrayCacheSignatureGenerator.create_array_signature(
            'norm_macd_hist', '15min', fast=12, slow=26, signal=9, atr_period=14
        )
        assert norm_hist_sig == "norm_macd_hist_12_26_9_14"
        
        # Test missing parameters for norm_macd_line
        with pytest.raises(ValueError, match="fast, slow, and atr_period required"):
            ArrayCacheSignatureGenerator.create_array_signature(
                'norm_macd_line', '15min', fast=12, slow=26
            )
        
        # Test missing parameters for norm_macd_hist
        with pytest.raises(ValueError, match="fast, slow, signal, and atr_period required"):
            ArrayCacheSignatureGenerator.create_array_signature(
                'norm_macd_hist', '15min', fast=12, slow=26, atr_period=14
            )
    
    def test_bias_classification_signature(self):
        """Test Bias Classification signature generation (GP11)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test bias classification signature (uses hash due to complexity)
        signature = ArrayCacheSignatureGenerator.create_array_signature(
            'bias_classification', '15min',
            fast=12, slow=26, signal=9, atr_period=14,
            bias_bullish=0.5, bias_bearish=-0.5
        )
        
        # Should start with "bias_" and be 8 characters of hash
        assert signature.startswith("bias_")
        assert len(signature) == 13  # "bias_" + 8 chars
        
        # Test consistency - same parameters should generate same signature
        signature2 = ArrayCacheSignatureGenerator.create_array_signature(
            'bias_classification', '15min',
            fast=12, slow=26, signal=9, atr_period=14,
            bias_bullish=0.5, bias_bearish=-0.5
        )
        assert signature == signature2
        
        # Test missing parameters
        with pytest.raises(ValueError, match="fast, slow, signal, atr_period, bias_bullish, bias_bearish required"):
            ArrayCacheSignatureGenerator.create_array_signature(
                'bias_classification', '15min', fast=12, slow=26
            )
    
    def test_trading_signal_signature(self):
        """Test Trading Signal signature generation (GP12) - most complex"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test trading signal signature (uses hash due to complexity)
        signature = ArrayCacheSignatureGenerator.create_array_signature(
            'trading_signal', '15min',
            fast=12, slow=26, signal=9, atr_period=14,
            bias_bullish=0.5, bias_bearish=-0.5,
            pos_high=0.7, pos_low=0.3
        )
        
        # Should start with "signal_" and be 12 characters of hash
        assert signature.startswith("signal_")
        assert len(signature) == 19  # "signal_" + 12 chars
        
        # Test consistency
        signature2 = ArrayCacheSignatureGenerator.create_array_signature(
            'trading_signal', '15min',
            fast=12, slow=26, signal=9, atr_period=14,
            bias_bullish=0.5, bias_bearish=-0.5,
            pos_high=0.7, pos_low=0.3
        )
        assert signature == signature2
        
        # Test missing parameters
        required_params = ['fast', 'slow', 'signal', 'atr_period', 'bias_bullish', 'bias_bearish', 'pos_high', 'pos_low']
        for missing_param in required_params:
            incomplete_params = {
                'fast': 12, 'slow': 26, 'signal': 9, 'atr_period': 14,
                'bias_bullish': 0.5, 'bias_bearish': -0.5,
                'pos_high': 0.7, 'pos_low': 0.3
            }
            del incomplete_params[missing_param]
            
            with pytest.raises(ValueError, match=f"{missing_param} required for trading signal signature"):
                ArrayCacheSignatureGenerator.create_array_signature(
                    'trading_signal', '15min', **incomplete_params
                )
    
    def test_risk_management_signatures(self):
        """Test Risk Management signature generation (GP13, GP14)"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test SL distances signature
        sl_signature = ArrayCacheSignatureGenerator.create_array_signature(
            'sl_distances', '15min', sl_ratio=0.02, atr_period=14
        )
        assert sl_signature == "sl_distances_0.02_14"
        
        # Test TP distances signature
        tp_signature = ArrayCacheSignatureGenerator.create_array_signature(
            'tp_distances', '15min', sl_ratio=0.02, sl_tp_ratio=2.0, atr_period=14
        )
        assert tp_signature == "tp_distances_0.02_2_14"
        
        # Test float formatting (removes trailing zeros)
        sl_signature_clean = ArrayCacheSignatureGenerator.create_array_signature(
            'sl_distances', '15min', sl_ratio=1.0000, atr_period=14
        )
        assert sl_signature_clean == "sl_distances_1_14"
        
        # Test missing parameters
        with pytest.raises(ValueError, match="sl_ratio and atr_period required"):
            ArrayCacheSignatureGenerator.create_array_signature('sl_distances', '15min', sl_ratio=0.02)
        
        with pytest.raises(ValueError, match="sl_ratio, sl_tp_ratio, and atr_period required"):
            ArrayCacheSignatureGenerator.create_array_signature(
                'tp_distances', '15min', sl_ratio=0.02, atr_period=14
            )
    
    def test_unknown_gp_type_fallback(self):
        """Test fallback hash generation for unknown GP types"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test unknown GP type uses fallback
        signature = ArrayCacheSignatureGenerator.create_array_signature(
            'unknown_gp', '15min', param1='value1', param2=42
        )
        
        # Should start with gp_type and be followed by hash
        assert signature.startswith("unknown_gp_")
        assert len(signature) == 21  # "unknown_gp_" + 10 chars
        
        # Test consistency for unknown types
        signature2 = ArrayCacheSignatureGenerator.create_array_signature(
            'unknown_gp', '15min', param1='value1', param2=42
        )
        assert signature == signature2
    
    def test_filesystem_safety(self):
        """Test signatures are filesystem-safe"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        invalid_chars = '<>:"/\\|?*'
        
        # Test with various parameter combinations that might cause issues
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
            
            # Ensure signature is not empty and is string
            assert isinstance(signature, str)
            assert len(signature) > 0
    
    def test_all_gp_signatures_unique(self):
        """Test all GP types generate unique signatures"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Base parameters for testing
        base_params = {
            'fast': 12, 'slow': 26, 'signal': 9, 'atr_period': 14,
            'bias_bullish': 0.5, 'bias_bearish': -0.5,
            'pos_high': 0.7, 'pos_low': 0.3,
            'sl_ratio': 0.02, 'sl_tp_ratio': 2.0
        }
        
        # Test all GP types (except MA which requires specific lookback)
        gp_types = [
            'candles', 'atr', 'macd_lines', 'macd_lines_candles',
            'macd_signal', 'macd_hist', 'swing_points', 'price_position',
            'norm_macd_line', 'norm_macd_hist', 'bias_classification',
            'trading_signal', 'sl_distances', 'tp_distances'
        ]
        
        signatures = {}
        for gp_type in gp_types:
            # Filter parameters based on GP type requirements
            if gp_type in ['candles', 'swing_points', 'price_position']:
                params = {}
            elif gp_type == 'atr':
                params = {'atr_period': base_params['atr_period']}
            elif gp_type in ['macd_lines', 'macd_lines_candles']:
                params = {'fast': base_params['fast'], 'slow': base_params['slow']}
            elif gp_type in ['macd_signal', 'macd_hist']:
                params = {k: base_params[k] for k in ['fast', 'slow', 'signal']}
            elif gp_type == 'norm_macd_line':
                params = {k: base_params[k] for k in ['fast', 'slow', 'atr_period']}
            elif gp_type == 'norm_macd_hist':
                params = {k: base_params[k] for k in ['fast', 'slow', 'signal', 'atr_period']}
            elif gp_type == 'bias_classification':
                params = {k: base_params[k] for k in ['fast', 'slow', 'signal', 'atr_period', 'bias_bullish', 'bias_bearish']}
            elif gp_type == 'trading_signal':
                params = base_params.copy()
            elif gp_type == 'sl_distances':
                params = {k: base_params[k] for k in ['sl_ratio', 'atr_period']}
            elif gp_type == 'tp_distances':
                params = {k: base_params[k] for k in ['sl_ratio', 'sl_tp_ratio', 'atr_period']}
            
            signature = ArrayCacheSignatureGenerator.create_array_signature(gp_type, '15min', **params)
            signatures[gp_type] = signature
        
        # Test MA separately with different lookbacks
        ma_signatures = {}
        for lookback in [12, 26, 50]:
            signature = ArrayCacheSignatureGenerator.create_array_signature('ma', '15min', lookback=lookback)
            ma_signatures[f'ma_{lookback}'] = signature
        
        # Combine all signatures
        all_signatures = {**signatures, **ma_signatures}
        
        # Check for expected duplicate signatures (by design)
        expected_duplicates = {
            'macd_lines': signatures['macd_lines_candles'],  # GP5 same as GP4
            'macd_signal': signatures['macd_hist']  # GP7 same as GP6
        }
        
        # Verify expected duplicates
        assert signatures['macd_lines'] == expected_duplicates['macd_lines'], "MACD lines and candles should have same signature"
        assert signatures['macd_signal'] == expected_duplicates['macd_signal'], "MACD signal and hist should have same signature"
        
        # For uniqueness test, remove expected duplicates and check rest are unique
        unique_signatures = all_signatures.copy()
        del unique_signatures['macd_lines_candles']  # Remove duplicate of macd_lines
        del unique_signatures['macd_hist']  # Remove duplicate of macd_signal
        
        signature_values = list(unique_signatures.values())
        assert len(signature_values) == len(set(signature_values)), f"Unexpected duplicate signatures detected: {unique_signatures}"


class TestStandardParameterExtractor:
    """Test parameter extraction consistency and validation"""
    
    def test_granularity_extraction(self):
        """Test granularity extraction with defaults"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        # Test explicit granularity
        combination = {'granularity': '30min'}
        granularity = StandardParameterExtractor.get_granularity(combination)
        assert granularity == '30min'
        
        # Test default granularity
        empty_combination = {}
        granularity = StandardParameterExtractor.get_granularity(empty_combination)
        assert granularity == '15min'
        
        # Test invalid granularity type
        with pytest.raises(TypeError, match="granularity must be string"):
            StandardParameterExtractor.get_granularity({'granularity': 15})
    
    def test_macd_params_extraction(self):
        """Test MACD parameters extraction with validation"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        # Test explicit MACD params
        combination = {
            'macd_params': {'fast': 8, 'slow': 21, 'signal': 5}
        }
        macd_params = StandardParameterExtractor.get_macd_params(combination)
        assert macd_params['fast'] == 8
        assert macd_params['slow'] == 21
        assert macd_params['signal'] == 5
        
        # Test default MACD params
        empty_combination = {}
        macd_params = StandardParameterExtractor.get_macd_params(empty_combination)
        assert macd_params['fast'] == 12
        assert macd_params['slow'] == 26
        assert macd_params['signal'] == 9
        
        # Test missing keys
        with pytest.raises(ValueError, match="macd_params must contain keys"):
            StandardParameterExtractor.get_macd_params({
                'macd_params': {'fast': 12, 'slow': 26}  # Missing signal
            })
        
        # Test invalid value types
        with pytest.raises(ValueError, match="must be positive integer"):
            StandardParameterExtractor.get_macd_params({
                'macd_params': {'fast': 12.5, 'slow': 26, 'signal': 9}
            })
        
        # Test negative values
        with pytest.raises(ValueError, match="must be positive integer"):
            StandardParameterExtractor.get_macd_params({
                'macd_params': {'fast': -12, 'slow': 26, 'signal': 9}
            })
    
    def test_atr_period_extraction(self):
        """Test ATR period extraction with validation"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        # Test explicit ATR period
        combination = {'atr_period': 21}
        atr_period = StandardParameterExtractor.get_atr_period(combination)
        assert atr_period == 21
        
        # Test default ATR period
        empty_combination = {}
        atr_period = StandardParameterExtractor.get_atr_period(empty_combination)
        assert atr_period == 14
        
        # Test invalid ATR period
        with pytest.raises(ValueError, match="atr_period must be positive integer"):
            StandardParameterExtractor.get_atr_period({'atr_period': -14})
        
        with pytest.raises(ValueError, match="atr_period must be positive integer"):
            StandardParameterExtractor.get_atr_period({'atr_period': 0})
        
        with pytest.raises(ValueError, match="atr_period must be positive integer"):
            StandardParameterExtractor.get_atr_period({'atr_period': 14.5})
    
    def test_bias_thresholds_extraction(self):
        """Test bias thresholds extraction with validation"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        # Test explicit bias thresholds
        combination = {
            'bias_thresholds': {'bullish': 0.7, 'bearish': -0.7}
        }
        bias_thresholds = StandardParameterExtractor.get_bias_thresholds(combination)
        assert bias_thresholds['bullish'] == 0.7
        assert bias_thresholds['bearish'] == -0.7
        
        # Test default bias thresholds
        empty_combination = {}
        bias_thresholds = StandardParameterExtractor.get_bias_thresholds(empty_combination)
        assert bias_thresholds['bullish'] == 0.5
        assert bias_thresholds['bearish'] == -0.5
        
        # Test missing keys
        with pytest.raises(ValueError, match="bias_thresholds must contain keys"):
            StandardParameterExtractor.get_bias_thresholds({
                'bias_thresholds': {'bullish': 0.5}  # Missing bearish
            })
        
        # Test invalid value types
        with pytest.raises(TypeError, match="must be number"):
            StandardParameterExtractor.get_bias_thresholds({
                'bias_thresholds': {'bullish': '0.5', 'bearish': -0.5}
            })
    
    def test_position_thresholds_extraction(self):
        """Test position thresholds extraction with validation"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        # Test explicit position thresholds
        combination = {
            'position_thresholds': {'high': 0.8, 'low': 0.2}
        }
        position_thresholds = StandardParameterExtractor.get_position_thresholds(combination)
        assert position_thresholds['high'] == 0.8
        assert position_thresholds['low'] == 0.2
        
        # Test default position thresholds
        empty_combination = {}
        position_thresholds = StandardParameterExtractor.get_position_thresholds(empty_combination)
        assert position_thresholds['high'] == 0.7
        assert position_thresholds['low'] == 0.3
        
        # Test logical ordering validation
        with pytest.raises(ValueError, match="must be > "):
            StandardParameterExtractor.get_position_thresholds({
                'position_thresholds': {'high': 0.3, 'low': 0.7}  # Inverted
            })
        
        with pytest.raises(ValueError, match="must be > "):
            StandardParameterExtractor.get_position_thresholds({
                'position_thresholds': {'high': 0.5, 'low': 0.5}  # Equal
            })
    
    def test_risk_ratios_extraction(self):
        """Test risk management ratios extraction"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        # Test SL ratio
        combination = {'sl_ratio': 0.03}
        sl_ratio = StandardParameterExtractor.get_sl_ratio(combination)
        assert sl_ratio == 0.03
        assert isinstance(sl_ratio, float)
        
        # Test default SL ratio
        empty_combination = {}
        sl_ratio = StandardParameterExtractor.get_sl_ratio(empty_combination)
        assert sl_ratio == 0.02
        
        # Test SL/TP ratio
        combination = {'sl_tp_ratio': 2.5}
        sl_tp_ratio = StandardParameterExtractor.get_sl_tp_ratio(combination)
        assert sl_tp_ratio == 2.5
        assert isinstance(sl_tp_ratio, float)
        
        # Test default SL/TP ratio
        sl_tp_ratio = StandardParameterExtractor.get_sl_tp_ratio(empty_combination)
        assert sl_tp_ratio == 2.0
        
        # Test invalid ratios
        with pytest.raises(ValueError, match="sl_ratio must be positive number"):
            StandardParameterExtractor.get_sl_ratio({'sl_ratio': -0.02})
        
        with pytest.raises(ValueError, match="sl_tp_ratio must be positive number"):
            StandardParameterExtractor.get_sl_tp_ratio({'sl_tp_ratio': 0})
    
    def test_extract_signature_parameters_consistency(self):
        """Test signature parameter extraction for different GP types"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        # Base combination with all possible parameters
        combination = {
            'granularity': '15min',
            'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
            'atr_period': 14,
            'bias_thresholds': {'bullish': 0.5, 'bearish': -0.5},
            'position_thresholds': {'high': 0.7, 'low': 0.3},
            'sl_ratio': 0.02,
            'sl_tp_ratio': 2.0
        }
        
        # Test multiple extractions for consistency
        for _ in range(5):
            # Test ATR parameter extraction
            atr_params = StandardParameterExtractor.extract_signature_parameters('atr', combination)
            assert 'granularity' in atr_params
            assert 'atr_period' in atr_params
            assert atr_params['atr_period'] == 14
            assert atr_params['granularity'] == '15min'
            
            # Test trading signal parameter extraction (most complex)
            signal_params = StandardParameterExtractor.extract_signature_parameters('trading_signal', combination)
            expected_keys = {
                'granularity', 'fast', 'slow', 'signal', 'atr_period',
                'bias_bullish', 'bias_bearish', 'pos_high', 'pos_low'
            }
            assert expected_keys.issubset(signal_params.keys())
            assert signal_params['fast'] == 12
            assert signal_params['bias_bullish'] == 0.5
            assert signal_params['pos_high'] == 0.7
    
    def test_extract_signature_parameters_all_gp_types(self):
        """Test signature parameter extraction for all GP types"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        combination = {
            'granularity': '30min',
            'macd_params': {'fast': 8, 'slow': 21, 'signal': 5},
            'atr_period': 21,
            'bias_thresholds': {'bullish': 0.7, 'bearish': -0.7},
            'position_thresholds': {'high': 0.8, 'low': 0.2},
            'sl_ratio': 0.03,
            'sl_tp_ratio': 1.5
        }
        
        # Test parameter extraction for different GP types
        test_cases = [
            ('candles', {'granularity'}),
            ('atr', {'granularity', 'atr_period'}),
            ('macd_lines', {'granularity', 'fast', 'slow'}),
            ('macd_signal', {'granularity', 'fast', 'slow', 'signal'}),
            ('swing_points', {'granularity'}),
            ('price_position', {'granularity'}),
            ('norm_macd_line', {'granularity', 'fast', 'slow', 'atr_period'}),
            ('norm_macd_hist', {'granularity', 'fast', 'slow', 'signal', 'atr_period'}),
            ('bias_classification', {'granularity', 'fast', 'slow', 'signal', 'atr_period', 'bias_bullish', 'bias_bearish'}),
            ('trading_signal', {'granularity', 'fast', 'slow', 'signal', 'atr_period', 'bias_bullish', 'bias_bearish', 'pos_high', 'pos_low'}),
            ('sl_distances', {'granularity', 'sl_ratio', 'atr_period'}),
            ('tp_distances', {'granularity', 'sl_ratio', 'sl_tp_ratio', 'atr_period'})
        ]
        
        for gp_type, expected_keys in test_cases:
            params = StandardParameterExtractor.extract_signature_parameters(gp_type, combination)
            
            # Check all expected keys are present
            assert expected_keys.issubset(params.keys()), f"Missing keys for {gp_type}: {expected_keys - params.keys()}"
            
            # Check granularity is always present and correct
            assert params['granularity'] == '30min'


class TestSignatureGeneratorPerformance:
    """Test signature generation performance requirements"""
    
    def test_simple_signature_performance(self):
        """Test simple signature generation completes within 1ms"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test ATR signature performance (simple GP)
        start_time = time.perf_counter()
        
        for _ in range(100):  # Generate 100 signatures
            ArrayCacheSignatureGenerator.create_array_signature('atr', '15min', atr_period=14)
        
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        avg_duration_ms = duration_ms / 100
        
        # Should be well under 1ms per signature
        assert avg_duration_ms < 1.0, f"Simple signature generation took {avg_duration_ms:.3f}ms, requirement is <1ms"
    
    def test_complex_signature_performance(self):
        """Test complex signature generation completes within 5ms"""
        from src.optimization.core_data_structures import ArrayCacheSignatureGenerator
        
        # Test trading signal signature performance (most complex GP)
        complex_params = {
            'fast': 12, 'slow': 26, 'signal': 9, 'atr_period': 14,
            'bias_bullish': 0.5, 'bias_bearish': -0.5,
            'pos_high': 0.7, 'pos_low': 0.3
        }
        
        start_time = time.perf_counter()
        
        for _ in range(20):  # Generate 20 complex signatures
            ArrayCacheSignatureGenerator.create_array_signature('trading_signal', '15min', **complex_params)
        
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        avg_duration_ms = duration_ms / 20
        
        # Should be well under 5ms per signature
        assert avg_duration_ms < 5.0, f"Complex signature generation took {avg_duration_ms:.3f}ms, requirement is <5ms"
    
    def test_parameter_extraction_performance(self):
        """Test parameter extraction adds minimal overhead"""
        from src.optimization.core_data_structures import StandardParameterExtractor
        
        combination = {
            'granularity': '15min',
            'macd_params': {'fast': 12, 'slow': 26, 'signal': 9},
            'atr_period': 14,
            'bias_thresholds': {'bullish': 0.5, 'bearish': -0.5},
            'position_thresholds': {'high': 0.7, 'low': 0.3},
            'sl_ratio': 0.02,
            'sl_tp_ratio': 2.0
        }
        
        start_time = time.perf_counter()
        
        for _ in range(100):
            StandardParameterExtractor.extract_signature_parameters('trading_signal', combination)
        
        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000
        avg_duration_ms = duration_ms / 100
        
        # Parameter extraction should be very fast
        assert avg_duration_ms < 1.0, f"Parameter extraction took {avg_duration_ms:.3f}ms, should be <1ms"