# ATS_4 Code Style and Conventions

## Code Style Standards
- **Python Style**: Follows PEP 8 standards
- **Type Hints**: Extensive use of type hints throughout codebase
- **Docstrings**: Comprehensive docstrings for classes and functions
- **Comments**: Well-commented code especially for complex GPU operations

## Naming Conventions
- **Classes**: PascalCase (e.g., `GPUTechnicalIndicatorsPipeline`, `UnifiedTechnicalIndicatorsPipeline`)
- **Functions/Methods**: snake_case (e.g., `compute_all_indicators_features_bias_and_positions`)
- **Variables**: snake_case (e.g., `macd_params`, `bias_thresholds`)
- **Constants**: UPPER_SNAKE_CASE (e.g., `MACD_VARIATIONS`, `ATR_PERIODS`)
- **Private methods**: Leading underscore (e.g., `_validate_gpu_memory`)

## File Organization
- **Modules**: Clear separation by functionality (`feature_engineering/`, `gpu_parallel_processing/`)
- **Examples**: Separate `examples/` directory for demonstration scripts
- **Tests**: Comprehensive test coverage in `tests/` directory
- **Backup**: `backup/` directory for archived examples and old code

## Architecture Patterns
- **Pipeline Pattern**: Heavy use of processing pipelines for data flow
- **Configuration Classes**: Dataclasses for configuration objects (e.g., `ThresholdConfig`)
- **GPU/CPU Abstraction**: Backend-agnostic array processing
- **Error Handling**: Comprehensive error handling with fallback mechanisms

## Documentation Standards
- **Class Documentation**: Clear class purpose and usage examples
- **Function Documentation**: Parameters, return values, and examples
- **Configuration Documentation**: Detailed parameter explanations
- **Cross-platform Notes**: Windows/WSL path handling documentation

## GPU-Specific Conventions
- **Memory Management**: Explicit GPU memory management patterns
- **Array Backend**: Consistent numpy/cupy backend handling
- **Performance Monitoring**: Built-in GPU utilization tracking
- **Batch Processing**: Standardized batch processing patterns

## Import Organization
- Standard library imports first
- Third-party imports second
- Local imports last
- GPU imports with fallback handling (try/except patterns)