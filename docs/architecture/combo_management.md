# Combo Management Architecture

## Parameter Space Overview

Based on analysis of `metadata_combo_generator.py` and `combo_generator.py`, the system works with the following parameter ranges:

### MACD Parameters
- **Short EMA**: 5, 6, 7, 8, 9, 10, 11, 12, 15, 19
- **Long EMA**: 18, 21, 24, 26, 27, 30, 33, 35, 39, 45  
- **Signal Period**: 5, 6, 7, 8, 9, 10, 11, 12

### ATR Parameters
- **ATR Period**: 21 (single option currently)

### Bias Classification Thresholds
- **MACD Line Pairs**: [(-2.5,2.5), (-2,2), (-1.5,1.5), (-1,1), (-0.5,0.5)]
- **MACD Histogram Pairs**: [(-1.25,1.25), (-1,1), (-0.75,0.75), (-0.5,0.5), (-0.25,0.25)]
- **Total Bias Combinations**: 5 × 5 = 25

### Trading Strategy Thresholds
- **Neutral Buy Bases**: [0.10, 0.15, 0.20, 0.25, 0.30]
- **Neutral Sell**: Calculated as (1.0 - buy_base) for proportional thresholds

### Position Adjustments (Legacy Pattern)
- **Strong Bullish Buy Adjustments**: [0.0, 0.05, 0.1, 0.15]
- **Strong Bearish Sell Adjustments**: [-0.15, -0.1, -0.05, 0.0]
- **Bullish Buy Adjustments**: [-0.05, 0.0, 0.05, 0.1]
- **Bearish Sell Adjustments**: [-0.1, -0.05, 0.0, 0.05]
- **Bearish Buy Adjustments**: [-0.15, -0.1, -0.05, 0.0]
- **Bullish Sell Adjustments**: [0.0, 0.05, 0.1, 0.15]

### Risk Management Parameters
- **Stop Loss Values**: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
- **SL/TP Ratios**: [1.0, 1.2, 1.5, 1.8, 2.0, 2.2]

### Dual-Granularity System Parameters
- **Predictor Granularities**: 
  - ATR/MACD: '15min' (default)
  - Swing: '30min' (default)
- **Swing Lookback**: 20 (default)

## Combination Explosion Problem

### Total Possible Combinations
With the current parameter space:
- MACD variations: ~10 unique combinations
- ATR periods: 1
- Bias thresholds: 25 combinations
- Neutral buy bases: 5
- Position adjustments: 4^6 = 4,096 combinations
- Stop loss values: 6
- SL/TP ratios: 6

**Theoretical Maximum**: 10 × 1 × 25 × 5 × 4,096 × 6 × 6 = ~184 million combinations

### Current Processing Challenge
Each combination requires:
1. Loading raw price data
2. Computing technical indicators (MACD, ATR, swing points)
3. Feature engineering and normalization  
4. Bias classification
5. Position signal generation
6. Risk management calculations
7. Saving processed results

This creates a massive computational bottleneck when processing thousands of combinations.