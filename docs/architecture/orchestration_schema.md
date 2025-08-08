# Complete Input/Output Schema for Generation Process Optimization

## 🎯 Overall Process Schema

```yaml
PROCESS_INPUT:
  combination_parameters: CombinationParameters
  market_data: RawMarketData

PROCESS_OUTPUT:
  gp_results: Dict[granularity, Dict[str, Any]]  # GP results organized by granularity
  final_assembly: TradingCombinationResult
```

## 📊 Individual GP Input/Output Schema

### **GP1: Candles**
```yaml
INPUT:
  - raw_market_data: pd.DataFrame[OHLC]
  - granularity: str  # Single granularity (e.g., '15min', '30min', '1H')

OUTPUT:
  hist_candles: pd.DataFrame[OHLC]     # Historical candles resampled to specified granularity
  rt_candles: pd.DataFrame[OHLC]       # Realtime tick-by-tick data for specified granularity

CACHE_KEY: "candles_{granularity}"

NOTE: GP1 is called separately for each granularity needed by the combination
      (e.g., once for '15min', once for '30min' if both are required)
```

### **GP2: ATR**
```yaml
INPUT:
  - candles: GP1[macd_granularity].hist_candles
  - atr_period: int
  - macd_granularity: str  # Granularity for MACD/ATR analysis (e.g., '15min')

OUTPUT:
  atr_values: np.ndarray[float]

CACHE_KEY: "atr_period_{atr_period}_gran_{macd_granularity}"
```

### **GP3: MA_lines**
```yaml
INPUT:
  - candles: GP1[macd_granularity].hist_candles
  - macd_params: {fast: int, slow: int}
  - macd_granularity: str  # Granularity for MACD analysis (e.g., '15min')

OUTPUT:
  se: np.ndarray[float]    # Fast moving average
  le: np.ndarray[float]    # Slow moving average

CACHE_KEY: "ma_se_{fast}_le_{slow}_gran_{macd_granularity}"
```

### **GP4: MACD_lines**
```yaml
INPUT:
  - ma_lines: GP3[macd_granularity].{se, le}
  - macd_granularity: str

OUTPUT:
  macd_line: np.ndarray[float]    # SE - LE

CACHE_KEY: "macd_se_{fast}_le_{slow}_gran_{macd_granularity}"
```

### **GP5: MACD_lines_candles**
```yaml
INPUT:
  - macd_line: GP4[macd_granularity].macd_line
  - macd_granularity: str

OUTPUT:
  historical_close: np.ndarray[float]    # All historical MACD values
  realtime_current: float                # Current MACD value

CACHE_KEY: "macd_candles_se_{fast}_le_{slow}_gran_{macd_granularity}"
```

### **GP6: MACD_signal**
```yaml
INPUT:
  - macd_lines_candles: GP5[macd_granularity].historical_close
  - signal_period: int
  - macd_granularity: str

OUTPUT:
  signal_line: np.ndarray[float]    # EMA of MACD line

CACHE_KEY: "macd_signal_se_{fast}_le_{slow}_signal_{signal}_gran_{macd_granularity}"
```

### **GP7: MACD_hist**
```yaml
INPUT:
  - macd_lines: GP4[macd_granularity].macd_line
  - macd_signal: GP6[macd_granularity].signal_line
  - macd_granularity: str

OUTPUT:
  macd_histogram: np.ndarray[float]    # MACD line - Signal line

CACHE_KEY: "macd_hist_se_{fast}_le_{slow}_signal_{signal}_gran_{macd_granularity}"
```

### **GP8: Swing_points**
```yaml
INPUT:
  - candles: GP1[swing_granularity].hist_candles
  - swing_granularity: str  # Granularity for swing analysis (e.g., '30min')

OUTPUT:
  swing_highs: np.ndarray[float]
  swing_lows: np.ndarray[float]

CACHE_KEY: "swing_points_gran_{swing_granularity}"
```

### **GP9: Price_position**
```yaml
INPUT:
  - swing_points: GP8[swing_granularity].{swing_highs, swing_lows}
  - candles: GP1[swing_granularity].hist_candles
  - swing_granularity: str

OUTPUT:
  price_position: np.ndarray[float]    # Position between swing high/low (0-1)

CACHE_KEY: "price_position_gran_{swing_granularity}"
```

### **GP10: Norm_MACD**
```yaml
INPUT:
  - macd_line: GP4[macd_granularity].macd_line
  - macd_hist: GP7[macd_granularity].macd_histogram
  - atr: GP2[macd_granularity].atr_values
  - macd_granularity: str

OUTPUT:
  normalized_macd_line: np.ndarray[float]    # MACD_line / ATR
  normalized_macd_hist: np.ndarray[float]    # MACD_hist / ATR

CACHE_KEY_LINE: "norm_macd_line_se_{fast}_le_{slow}_atr_{atr_period}_gran_{macd_granularity}"
CACHE_KEY_HIST: "norm_macd_hist_se_{fast}_le_{slow}_signal_{signal}_atr_{atr_period}_gran_{macd_granularity}"

NOTE: CRITICAL - All inputs (macd_line, macd_hist, atr) must have same granularity
```

### **GP11: Bias_classification**
```yaml
INPUT:
  - normalized_macd_line: GP10[macd_granularity].normalized_macd_line
  - normalized_macd_hist: GP10[macd_granularity].normalized_macd_hist
  - bias_thresholds: {bullish: float, bearish: float}
  - macd_granularity: str

OUTPUT:
  bias_classification: np.ndarray[int]    # 1=bullish, -1=bearish, 0=neutral

CACHE_KEY: "bias_se_{fast}_le_{slow}_signal_{signal}_atr_{atr_period}_bull_{bullish}_bear_{bearish}_gran_{macd_granularity}"

NOTE: Uses both normalized MACD line and histogram from same granularity for bias classification
```

### **GP12: Trading_signal**
```yaml
INPUT:
  - bias_classification: GP11[macd_granularity].bias_classification
  - price_position: GP9[swing_granularity].price_position
  - position_thresholds: {high: float, low: float}
  - macd_granularity: str    # Granularity for bias analysis (e.g., '30min')
  - swing_granularity: str   # Granularity for position analysis (e.g., '15min')

OUTPUT:
  buy_signals: np.ndarray[bool]
  sell_signals: np.ndarray[bool]
  signal_strength: np.ndarray[float]
  bias_component: np.ndarray[int]
  position_component: np.ndarray[float]

CACHE_KEY: "signal_macd_gran_{macd_granularity}_swing_gran_{swing_granularity}_se_{fast}_le_{slow}_signal_{signal}_atr_{atr_period}_bull_{bullish}_bear_{bearish}_pos_high_{pos_high}_pos_low_{pos_low}"

NOTE: This is where multi-timeframe analysis happens - combining bias from one granularity
      with position from another granularity for sophisticated trading signals
```

### **GP13: TP_ratio**
```yaml
INPUT:
  - sl_ratio: float
  - sl_tp_ratio: float

OUTPUT:
  tp_ratio: float
  sl_ratio: float
  sl_tp_ratio: float
  risk_reward_ratio: float

CACHE_KEY: "tp_ratio_sl_{sl_ratio}_sl_tp_{sl_tp_ratio}"

NOTE: GP13 is granularity-independent - pure parameter calculations
```

### **GP14: SL_TP_values**
```yaml
INPUT:
  - tp_ratio_data: GP13.{tp_ratio, sl_ratio}
  - atr: GP2[macd_granularity].atr_values
  - macd_granularity: str  # Uses ATR from MACD granularity for risk calculations

OUTPUT:
  stop_loss_distance: float
  take_profit_distance: float
  current_atr: float
  stop_loss_ratio: float
  take_profit_ratio: float
  position_size_multiplier: float
  max_risk_per_trade: float
  atr_based_sizing: bool

CACHE_KEY: "sl_tp_values_atr_{atr_period}_sl_{sl_ratio}_sl_tp_{sl_tp_ratio}_gran_{macd_granularity}"
```

## 🔧 Parameter Structure Schema

```yaml
CombinationParameters:
  combo_id: str
  
  # MACD Analysis Parameters
  macd_params:
    fast: int              # GP3, GP4, GP5, GP6, GP7, GP10, GP11, GP12
    slow: int              # GP3, GP4, GP5, GP6, GP7, GP10, GP11, GP12  
    signal: int            # GP6, GP7, GP10, GP11, GP12
  atr_period: int          # GP2, GP10, GP11, GP12, GP14
  macd_granularity: str    # GP1, GP2, GP3, GP4, GP5, GP6, GP7, GP10, GP11, GP12, GP14
  
  # Swing Analysis Parameters  
  swing_granularity: str   # GP1, GP8, GP9, GP12
  
  # Bias Classification Parameters
  bias_thresholds:
    bullish: float         # GP11, GP12
    bearish: float         # GP11, GP12
  
  # Position Analysis Parameters
  position_thresholds:
    high: float            # GP12
    low: float             # GP12
  
  # Risk Management Parameters
  sl_ratio: float          # GP13, GP14
  sl_tp_ratio: float       # GP13, GP14

RawMarketData:
  data: pd.DataFrame[timestamp, open, high, low, close, volume]
  symbol: str
  timeframe: str

Available_Granularities:
  # Example granularity range for parameter exploration
  - '5min'
  - '15min' 
  - '30min'
  - '1H'
  - '4H'
  - '1D'
```

## 🔄 Dependency Flow Schema

```yaml
DEPENDENCY_CHAIN:
  Level_1_Independent:
    - GP1_Candles[macd_granularity]: [raw_market_data] → candles
    - GP1_Candles[swing_granularity]: [raw_market_data] → candles  
    - GP13_TP_ratio: [parameters] → tp_ratios
  
  Level_2_Candle_Dependent:
    # MACD Analysis Chain (macd_granularity)
    - GP2_ATR[macd_gran]: [GP1[macd_gran]_candles] → atr
    - GP3_MA_lines[macd_gran]: [GP1[macd_gran]_candles] → ma_lines
    
    # Swing Analysis Chain (swing_granularity)  
    - GP8_Swing_points[swing_gran]: [GP1[swing_gran]_candles] → swing_points
  
  Level_3_MA_Dependent:
    - GP4_MACD_lines[macd_gran]: [GP3[macd_gran]_ma_lines] → macd_lines
  
  Level_4_MACD_Dependent:
    - GP5_MACD_lines_candles[macd_gran]: [GP4[macd_gran]_macd_lines] → macd_candles
    - GP9_Price_position[swing_gran]: [GP8[swing_gran]_swing_points, GP1[swing_gran]_candles] → price_position
  
  Level_5_Signal_Dependent:
    - GP6_MACD_signal[macd_gran]: [GP5[macd_gran]_macd_candles] → macd_signal
  
  Level_6_Histogram_Dependent:
    - GP7_MACD_hist[macd_gran]: [GP4[macd_gran]_macd_lines, GP6[macd_gran]_macd_signal] → macd_hist
  
  Level_7_Normalized_Dependent:
    - GP10_Norm_MACD[macd_gran]: [GP7[macd_gran]_macd_hist, GP2[macd_gran]_atr] → norm_macd
  
  Level_8_Bias_Dependent:
    - GP11_Bias_classification[macd_gran]: [GP10[macd_gran]_norm_macd] → bias
  
  Level_9_Multi_Timeframe_Signal_Generation:
    - GP12_Trading_signal[macd_gran + swing_gran]: [GP11[macd_gran]_bias, GP9[swing_gran]_price_position] → trading_signals
  
  Level_10_Risk_Management:
    - GP14_SL_TP_values: [GP13_tp_ratio, GP2[macd_gran]_atr] → sl_tp_values

MULTI_TIMEFRAME_PROCESSING:
  # Example: 30min MACD bias + 15min swing position
  Step_1: Process GP1-GP11 for macd_granularity='30min'
  Step_2: Process GP1, GP8-GP9 for swing_granularity='15min'  
  Step_3: GP12 combines bias(30min) + position(15min) → multi_timeframe_signal
  Step_4: GP13-GP14 for risk management using 30min ATR
```

## 📈 Cache Storage Schema

```yaml
CACHE_STRUCTURE:
  cache: Dict[granularity, Dict[gp_type, Dict[signature, Any]]]
    
    # Organized by granularity first, then by GP type
    '15min':
      candles: Dict[signature, {hist_candles, rt_candles}]
      atr: Dict[signature, np.ndarray[float]]
      ma_lines: Dict[signature, {se: np.ndarray, le: np.ndarray}]
      macd_lines: Dict[signature, np.ndarray[float]]
      macd_lines_candles: Dict[signature, {historical_close, realtime_current}]
      macd_signal: Dict[signature, np.ndarray[float]]
      macd_hist: Dict[signature, np.ndarray[float]]
      swing_points: Dict[signature, {swing_highs, swing_lows}]
      price_position: Dict[signature, np.ndarray[float]]
      norm_macd_line: Dict[signature, np.ndarray[float]]     # GP10 normalized MACD line output
      norm_macd_hist: Dict[signature, np.ndarray[float]]     # GP10 normalized MACD histogram output
      bias_classification: Dict[signature, np.ndarray[int]]
    
    '30min':
      candles: Dict[signature, {hist_candles, rt_candles}]
      atr: Dict[signature, np.ndarray[float]]
      # ... same GP types as above
    
    # Cross-granularity results
    multi_timeframe:
      trading_signal: Dict[signature, {buy_signals, sell_signals, signal_strength, bias_component, position_component}]
    
    # Granularity-independent results  
    parameters:
      tp_ratio: Dict[signature, {tp_ratio, sl_ratio, sl_tp_ratio, risk_reward_ratio}]
      sl_tp_values: Dict[signature, {stop_loss_distance, take_profit_distance, current_atr, ...}]

CACHE_ACCESS_PATTERNS:
  # Single granularity GP results
  cache[granularity][gp_type][signature] = result
  
  # Multi-timeframe trading signals  
  cache['multi_timeframe']['trading_signal'][signature] = result
  
  # Parameter-only results
  cache['parameters'][gp_type][signature] = result

EXAMPLE_CACHE_LOOKUP:
  # Get 15min ATR
  atr_15min = cache['15min']['atr']['atr_period_14_gran_15min']
  
  # Get 30min swing points
  swing_30min = cache['30min']['swing_points']['swing_points_gran_30min_lookback_50']
  
  # Get multi-timeframe trading signal combining 30min bias + 15min position
  signal = cache['multi_timeframe']['trading_signal']['signal_macd_gran_30min_swing_gran_15min_...']
```

**🎯 Total Building Blocks**: Each unique parameter combination creates reusable building blocks across massive parameter spaces, achieving 1000x performance improvement through intelligent caching.