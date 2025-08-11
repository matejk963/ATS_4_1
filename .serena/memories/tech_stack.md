# ATS_4 Tech Stack

## Programming Languages
- **Python 3.11**: Primary development language
- **JavaScript/Node.js**: MCP server support

## Core Dependencies (Conda Environment)
- **NumPy 2.0.1**: Numerical computing
- **Pandas 2.3.1**: Data manipulation and analysis
- **CuPy**: GPU acceleration (CUDA arrays)
- **Jupyter**: Development environment and notebooks

## Testing Framework
- **pytest 8.4.1**: Primary testing framework
- **Test structure**: Tests organized in `tests/` directory

## GPU Computing
- **CUDA**: GPU acceleration for technical indicators
- **CuPy**: GPU array processing
- **Memory Management**: Specialized GPU memory optimization

## Data Storage
- **Parquet**: Primary data format for market data and combinations
- **JSON**: Metadata and configuration storage

## Development Environment
- **Conda**: Environment management (`environment.yml`)
- **WSL2**: Windows Subsystem for Linux development
- **Cross-platform**: Supports both Windows and Linux paths

## Architecture
- **Modular Design**: Organized into feature engineering, GPU processing, and core modules
- **Pipeline-based**: Technical indicators processing pipeline
- **Batch Processing**: GPU-optimized batch processing for parameter combinations

## Key Libraries
- **Technical Analysis**: Custom GPU-accelerated implementations
- **Array Backend**: Flexible numpy/cupy backend switching
- **Memory Optimization**: Custom memory pooling and optimization
- **Performance Monitoring**: GPU utilization and performance tracking