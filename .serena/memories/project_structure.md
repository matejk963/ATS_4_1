# ATS_4 Project Structure

## Root Directory
```
ATS_4/
├── source_repos/           # Main source code repositories
│   ├── ATS_3/             # Core ATS_3 implementation
│   └── EnergyTrading/     # Energy trading specific code
├── src/                   # ATS_4 specific source code
├── tests/                 # Test suite
├── docs/                  # Documentation
├── notebooks/             # Jupyter notebooks
├── backup/                # Archived code and examples
├── .serena/              # Serena configuration
└── .vscode/              # VS Code configuration
```

## ATS_3 Core Structure (`source_repos/ATS_3/`)
```
ATS_3/
├── src/
│   ├── core/                          # Core utilities
│   │   └── data_fetcher.py           # Market data fetching
│   ├── feature_engineering/           # Technical analysis pipeline
│   │   ├── unified_pipeline.py       # Main processing pipeline
│   │   ├── macd_calculator.py        # MACD computation
│   │   ├── atr_calculator.py         # ATR computation
│   │   ├── bias_classifier.py        # Market bias classification
│   │   ├── position_generator.py     # Trading signal generation
│   │   └── gpu_*.py                  # GPU-accelerated components
│   ├── gpu_parallel_processing/       # GPU optimization
│   │   ├── parameter_combinations.py # Parameter generation
│   │   ├── enhanced_gpu_processor.py # Enhanced GPU processing
│   │   └── contract_data_manager.py  # Data management
│   └── gpu_usage/                     # GPU utilities
├── examples/                          # Example scripts
│   ├── combo_generator.py            # Parameter combination generator
│   └── metadata_combo_generator.py   # Metadata-based generator
├── tests/                            # Comprehensive test suite
├── uat/                              # User acceptance tests
├── scripts/                          # Utility scripts
└── backup/examples_archive/          # Archived examples
```

## Key Components

### Processing Pipeline
- **unified_pipeline.py**: Main technical indicators pipeline
- **Technical Indicators**: MACD, ATR, swing detection
- **Feature Engineering**: Normalization and feature creation
- **Bias Classification**: ML-based market sentiment analysis
- **Position Generation**: Trading signal generation

### GPU Acceleration
- **GPU Memory Management**: Optimized memory pooling
- **Batch Processing**: Efficient batch operations
- **Performance Monitoring**: GPU utilization tracking
- **Array Backend**: Numpy/CuPy abstraction layer

### Configuration Files
- **environment.yml**: Conda environment specification
- **pytest.ini**: Testing configuration
- **package.json**: Node.js dependencies for MCP
- **MCP_SETUP.md**: MCP server configuration

### Data Flow
1. Raw market data → Data fetcher
2. Data fetcher → Technical indicators pipeline
3. Pipeline → Feature engineering
4. Features → Bias classification
5. Bias + Features → Position signals
6. Results → Risk management (ATR-based)

The structure supports both development and production environments with comprehensive testing and GPU optimization throughout.