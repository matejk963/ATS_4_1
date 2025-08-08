# Complete Combination Processing Data Flow
## ATS_3 comprehensive_parameter_combinations_test.py

**Document Version**: 1.0  
**Analysis Date**: 2025-08-02  
**Source File**: `source_repos/ATS_3/sandbox/experiments/comprehensive_parameter_combinations_test.py`  
**Total Lines**: 529

---

## Executive Summary

This document traces the **complete data processing pipeline** with every interim data structure created during the journey from raw price data to final ATR/MACD indicators. The pipeline transforms a single price time series into millions of technical indicator calculations across thousands of parameter combinations using parallel GPU processing.

---

## Complete Data Processing Pipeline Analysis

### Stage 1: Raw Data Ingestion & Validation

#### 1.1 Initial Data Load
```python
# load_real_market_data() [Lines 114-144]
df = pd.read_parquet(data_path)
```

**Raw Input Data Structure:**
```python
df: pd.DataFrame
├── Index: DatetimeIndex (e.g., 2024-01-01 09:00:00 to 2024-12-31 16:00:00)
├── price: float64 (e.g., 45.23, 45.25, 45.21, ...)
├── [potential other columns: volume, bid, ask, etc.]
└── Shape: (N_records, N_columns) # e.g., (525,600 records, 5 columns)
```

**Data Statistics Generated:**
```python
# Statistics computed and displayed
date_range = (df.index.min(), df.index.max())
price_stats = {
    'min': df['price'].min(),      # e.g., 42.15
    'max': df['price'].max(),      # e.g., 48.92
    'std': df['price'].std(),      # e.g., 1.23
    'count': len(df)               # e.g., 525,600
}
```

### Stage 2: Parameter Space Generation

#### 2.1 Combination Matrix Creation
```python
# generate_parameter_combinations() [Lines 146-182]
combinations = []
combo_id = 0

for granularity in range(5,61,5):      # 12 options: [5,10,15,20,25,30,35,40,45,50,55,60]
    for atr_period in range(7,21,1):   # 14 options: [7,8,9,10,11,12,13,14,15,16,17,18,19,20]
        for se in range(8,15,1):       # 7 options:  [8,9,10,11,12,13,14]
            for le in range(16,51,1):  # 35 options: [16,17,18,...,49,50]
                for signal in range(6,31,1): # 25 options: [6,7,8,...,29,30]
                    combinations.append({...})
```

**Generated Combination Structure:**
```python
# Example combination #12345
combination = {
    'combo_id': 12345,
    'candle_granularity': '15min',
    'atr_period': 14,
    'macd_params': {
        'se': 12,  # Short EMA
        'le': 26,  # Long EMA  
        'signal': 9 # Signal periods
    },
    'granularity_minutes': 15
}

# Total combinations: 12 × 14 × 7 × 35 × 25 = 1,029,000 combinations
```

### Stage 3: Batch Processing Setup

#### 3.1 Batch Organization
```python
# Batch control [Lines 392-438]
batch_size = 5000  # SINGLE CONTROL POINT
test_combinations = combinations[:max(batch_size, 1000)]

# For each batch iteration
for batch_start in range(0, len(test_combinations), batch_size):
    batch_combinations = test_combinations[batch_start:batch_end]
    # batch_combinations contains 5000 combinations (or remaining)
```

### Stage 4: Individual Combination Data Preparation

For **each combination** in the batch, `prepare_data_for_combination()` creates interim data:

#### 4.1 Raw Data Preparation
```python
# prepare_data_for_combination() [Lines 200-240]
granularity_minutes = combo['granularity_minutes']  # e.g., 15
freq = f'{granularity_minutes}min'                   # '15min'

# Create working copy of market data
sample_data = market_data.copy()
```

**Interim Data: Working Copy**
```python
sample_data: pd.DataFrame (identical to original)
├── Index: DatetimeIndex (525,600 timestamps)
├── price: float64 (525,600 price values)
└── [other columns...]
```

#### 4.2 DateTime Index Validation
```python
# Ensure datetime index
if not isinstance(sample_data.index, pd.DatetimeIndex):
    sample_data.index = pd.to_datetime(sample_data.index)
```

#### 4.3 Trades DataFrame Creation
```python
# Create trades DataFrame (tick data format)
trades_df = sample_data.reset_index()
trades_df = trades_df.rename(columns={'index': 'datetime'})

# Add required trading metadata
trades_df['tradeid'] = [f'trade_{i:06d}' for i in range(len(trades_df))]
trades_df['nanotime'] = [int(t.timestamp() * 1e9) for t in trades_df['datetime']]
```

**Interim Data: Trades DataFrame**
```python
trades_df: pd.DataFrame
├── datetime: datetime64[ns] (525,600 entries) # 2024-01-01 09:00:00, 2024-01-01 09:01:00, ...
├── price: float64 (525,600 entries)          # 45.23, 45.25, 45.21, ...
├── tradeid: object (525,600 entries)         # 'trade_000000', 'trade_000001', ...
├── nanotime: int64 (525,600 entries)         # 1704099600000000000, 1704099660000000000, ...
├── [other original columns...]
└── Shape: (525,600, N_columns+3)
```

#### 4.4 Historical Candles Creation (CRITICAL TRANSFORMATION)
```python
# Resample to create OHLC candles at specified granularity
historical_candles = historical_data['price'].resample(freq).agg({
    'open': 'first',    # First price in each period
    'high': 'max',      # Maximum price in each period
    'low': 'min',       # Minimum price in each period
    'close': 'last'     # Last price in each period
}).dropna()
```

**Interim Data: OHLC Candles**
```python
# Example for 15-minute granularity
historical_candles: pd.DataFrame
├── Index: DatetimeIndex (35,040 entries) # 525,600 minutes ÷ 15 = 35,040 candles
├── open: float64                         # 45.23, 45.31, 45.28, ...
├── high: float64                         # 45.25, 45.35, 45.32, ...
├── low: float64                          # 45.21, 45.29, 45.26, ...
├── close: float64                        # 45.24, 45.33, 45.30, ...
└── Shape: (35,040, 4)
```

#### 4.5 Combination Data Package
```python
# Package for GPU processing
combination_data = {
    'combo_id': combo['combo_id'],
    'parameters': combo,
    'tick_data': trades_df,                    # 525,600 records
    'historical_candles': historical_candles, # 35,040 candles (for 15min)
    'atr_period': combo['atr_period'],         # 14
    'macd_params': combo['macd_params'],       # {'se': 12, 'le': 26, 'signal': 9}
    'candle_granularity': combo['candle_granularity'] # '15min'
}
```

### Stage 5: GPU Batch Processing Architecture

#### 5.1 Batch Preparation
```python
# process_combinations_batch_gpu() [Lines 242-365]
prepared_combinations = []  # List of 5000 combination_data structures
for combo in combinations_batch:
    combination_data = prepare_data_for_combination(market_data, combo)
    prepared_combinations.append(combination_data)
```

**Interim Data: Prepared Batch**
```python
prepared_combinations: List[Dict]
├── Length: 5000 combinations
├── Each combination contains:
│   ├── tick_data: DataFrame (525,600 × N_columns)
│   ├── historical_candles: DataFrame (varies by granularity)
│   └── parameters: Dict
└── Total memory: ~5000 × 8MB = ~40GB
```

#### 5.2 GPU Processing Engine
```python
# Import Phase 2 GPU processor
from src.feature_engineering.gpu_technical_indicators_batch import GPUTechnicalIndicatorsBatch
from src.feature_engineering.array_backend import ArrayBackend

backend = ArrayBackend(backend='cupy')
gpu_batch_processor = GPUTechnicalIndicatorsBatch(backend)

# TRUE parallel GPU processing
gpu_batch_results = gpu_batch_processor.process_combinations_batch(prepared_combinations)
```

**GPU Processing (Internal Phase 2 Architecture):**
```python
# For EACH combination simultaneously on GPU:
# 1. OHLC data → GPU memory (CuPy arrays)
# 2. ATR calculation using CUDA kernels
# 3. MACD calculation using CUDA kernels  
# 4. Results → GPU memory → CPU memory (pandas DataFrames)
```

### Stage 6: Technical Indicator Generation

#### 6.1 ATR Calculation Results
```python
# For each combination, ATR processor generates:
atr_result: pd.DataFrame
├── Index: DatetimeIndex (aligned with candles)     # 35,040 entries for 15min
├── atr: float64                                    # ATR values: [0.12, 0.13, 0.11, ...]
├── timestamp: datetime64[ns]                       # Timestamp for each ATR value
├── high_low_diff: float64                          # (H-L) components
├── high_close_diff: float64                        # abs(H-C_prev) components  
├── low_close_diff: float64                         # abs(L-C_prev) components
├── true_range: float64                             # True Range values
└── Shape: (35,040, 7)
```

**ATR Statistics Generated:**
```python
atr_stats = {
    'min': float(atr_result['atr'].min()),      # e.g., 0.08
    'max': float(atr_result['atr'].max()),      # e.g., 0.45
    'mean': float(atr_result['atr'].mean()),    # e.g., 0.18
    'std': float(atr_result['atr'].std())       # e.g., 0.06
}
```

#### 6.2 MACD Calculation Results
```python
# For each combination, MACD processor generates:
macd_result: pd.DataFrame
├── Index: DatetimeIndex (aligned with candles)     # 35,040 entries for 15min  
├── macd: float64                                   # MACD line values
├── signal: float64                                 # Signal line values
├── histogram: float64                              # MACD - Signal
├── ema_short: float64                              # Short EMA (e.g., 12-period)
├── ema_long: float64                               # Long EMA (e.g., 26-period)
├── timestamp: datetime64[ns]                       # Timestamp alignment
└── Shape: (35,040, 7)
```

**MACD Statistics Generated:**
```python
macd_stats = {
    'macd_min': float(macd_result['macd'].min()),           # e.g., -0.15
    'macd_max': float(macd_result['macd'].max()),           # e.g., 0.22
    'signal_min': float(macd_result['signal'].min()),       # e.g., -0.12
    'signal_max': float(macd_result['signal'].max()),       # e.g., 0.18
    'histogram_min': float(macd_result['histogram'].min()), # e.g., -0.08
    'histogram_max': float(macd_result['histogram'].max())  # e.g., 0.09
}
```

### Stage 7: Results Processing & File Output

#### 7.1 GPU Batch Results Structure
```python
# gpu_batch_processor returns for entire batch:
gpu_batch_results: List[Dict]
├── Length: 5000 results (one per combination)
├── Each result contains:
│   ├── combo_id: int
│   ├── atr_results: DataFrame (35,040 × 7)
│   ├── macd_results: DataFrame (35,040 × 7)
│   ├── processing_time_seconds: float
│   └── parameters: Dict
└── Total results: 5000 × 2 = 10,000 DataFrames
```

#### 7.2 File Output Generation
```python
# For each batch result:
for i, batch_result in enumerate(gpu_batch_results):
    combo_id = batch_result.get('combo_id', i)
    
    # Extract processed indicators
    atr_result = batch_result['atr_results']    # DataFrame (35,040 × 7)
    macd_result = batch_result['macd_results']  # DataFrame (35,040 × 7)
    
    # Save to parquet files
    atr_file = output_base / "atr_results" / f"atr_combo_{combo_id:04d}.parquet"
    macd_file = output_base / "macd_results" / f"macd_combo_{combo_id:04d}.parquet"
    
    atr_result.to_parquet(atr_file)     # ~2MB per file
    macd_result.to_parquet(macd_file)   # ~2MB per file
```

#### 7.3 Summary Metadata Creation
```python
# Comprehensive summary for each combination:
summary = {
    'combo_id': combo_id,
    'parameters': batch_result.get('parameters', combinations_batch[i]),
    'processing_time_seconds': batch_result.get('processing_time_seconds', 0),
    'backend_used': 'true_gpu_batch_processor_phase2',
    'gpu_batch_processing': True,
    'data_stats': {
        'trades_count': len(atr_result),        # 35,040
        'atr_records': len(atr_result),         # 35,040
        'macd_records': len(macd_result)        # 35,040
    },
    'atr_stats': atr_stats,
    'macd_stats': macd_stats,
    'status': 'success',
    'files': {
        'atr_file': str(atr_file),
        'macd_file': str(macd_file)
    }
}
```

### Stage 8: Complete Output Inventory

#### 8.1 File System Output
```python
# For 5000 combinations processed:
interim_test/
├── atr_results/
│   ├── atr_combo_0000.parquet          # 2MB, 35,040 × 7 DataFrame
│   ├── atr_combo_0001.parquet          # 2MB, 35,040 × 7 DataFrame
│   └── ... (5000 files)                # Total: ~10GB
├── macd_results/  
│   ├── macd_combo_0000.parquet         # 2MB, 35,040 × 7 DataFrame
│   ├── macd_combo_0001.parquet         # 2MB, 35,040 × 7 DataFrame
│   └── ... (5000 files)                # Total: ~10GB
├── combinations_metadata/
│   ├── comprehensive_results.json      # 50MB, full processing metadata
│   └── test_summary.json               # 1MB, aggregate statistics
└── performance_logs/
```

#### 8.2 Total Data Processing Summary

**Input:**
- 1 parquet file: ~50MB (525,600 price records)

**Interim Data Created:**
- 5000 × trades_df: ~200GB total memory
- 5000 × historical_candles: ~50GB total memory  
- GPU memory utilization: ~40GB

**Output Generated:**
- 10,000 parquet files: ~20GB storage
- 2 JSON metadata files: ~51MB
- Total processing: 350,400,000 technical indicator calculations (35,040 × 2 indicators × 5000 combinations)

**Processing Metrics:**
- Raw data points processed: 525,600 price ticks
- OHLC candles generated: 175,200,000 (35,040 × 5000)
- ATR calculations: 175,200,000 values
- MACD calculations: 175,200,000 values  
- Total indicator values: 350,400,000

---

## Data Flow Visualization

```
┌─────────────────┐    ┌────────────────────┐    ┌─────────────────────┐
│ Raw Price Data  │───▶│ DateTime Validation │───▶│ Trades DF Creation  │
│ (Parquet)       │    │ + Index Cleanup     │    │ + Trading Metadata  │
│ 525,600 records │    │                     │    │ 525,600 × N cols   │
└─────────────────┘    └────────────────────┘    └─────────────────────┘
                                                             │
                                                             ▼
┌─────────────────┐    ┌────────────────────┐    ┌─────────────────────┐
│ OHLC Candles    │◀───│ Frequency Resampling│◀───│ Granularity Extract │
│ (Historical)    │    │ (first/max/min/last)│    │ from Parameters     │
│ 35,040 candles  │    │                     │    │ (5-60 minute bins)  │
└─────────────────┘    └────────────────────┘    └─────────────────────┘
         │
         ▼
┌─────────────────┐    ┌────────────────────┐    ┌─────────────────────┐
│ GPU Batch       │───▶│ Technical Indicator │───▶│ ATR/MACD Results    │
│ Processing      │    │ Calculation (CUDA)  │    │ (DataFrames)        │
│ 5000 combos    │    │ TRUE Parallel       │    │ 35,040 × 7 each    │
└─────────────────┘    └────────────────────┘    └─────────────────────┘
                                                             │
                                                             ▼
                                                 ┌─────────────────────┐
                                                 │ Parquet File Output │
                                                 │ + Statistical Summary│
                                                 │ 10,000 files total  │
                                                 └─────────────────────┘
```

## Memory Usage Profile

### Peak Memory Consumption
```python
# During batch processing:
├── Original market data: ~50MB
├── 5000 × working copies: ~250GB (sample_data copies)
├── 5000 × trades_df: ~200GB (tick data with metadata)
├── 5000 × historical_candles: ~50GB (OHLC resampled)
├── GPU memory: ~40GB (parallel processing)
├── Results storage: ~20GB (output DataFrames)
└── Total peak: ~610GB system memory + 40GB GPU memory
```

### Data Transformation Ratios
```python
# Compression/expansion ratios:
├── Raw → Trades: 1:1.6 (metadata overhead)
├── Raw → OHLC: 15:1 compression (15min granularity)
├── OHLC → ATR: 1:1.75 (additional calculated columns)
├── OHLC → MACD: 1:1.75 (additional calculated columns)
└── Overall: 1 input → 2 technical indicator datasets per combination
```

---

## Performance Characteristics

### Processing Throughput
- **Combinations per batch**: 5,000
- **Processing mode**: TRUE parallel GPU batch processing
- **Expected throughput**: 200-800 combinations/batch (hardware dependent)
- **Memory utilization**: ~90% GPU VRAM target
- **Average processing time**: <1 second/combination (batched)

### Scalability Metrics
- **Parameter space**: 1,029,000 total combinations possible
- **Batch scaling**: Linear with available GPU memory
- **File output scaling**: 2 files per combination (ATR + MACD)
- **Storage requirements**: ~4MB per combination processed

This represents a **massive data transformation pipeline** that converts a single price time series into millions of technical indicator calculations across thousands of parameter combinations using parallel GPU processing.