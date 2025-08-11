# ATS_4 Essential Commands

## Environment Setup
```bash
# Activate conda environment
conda activate ATS_4

# Check environment
pwsh -Command "python --version"
pwsh -Command "python -c 'import cupy; print(f\"GPU available: {cupy.cuda.is_available()}\")'"
```

## Testing Commands
```bash
# Run all tests
pwsh -Command "pytest tests/ -v"

# Run specific test modules
pwsh -Command "pytest tests/feature_engineering/ -v"
pwsh -Command "pytest tests/gpu_usage/ -v"

# Quick GPU validation
pwsh -Command "python tests/feature_engineering/test_gpu_quick_validation.py"
```

## Example Scripts
```bash
# Generate parameter combinations (1000 combinations)
pwsh -Command "python source_repos/ATS_3/examples/combo_generator.py --count 1000"

# Generate combinations from metadata
pwsh -Command "python source_repos/ATS_3/examples/metadata_combo_generator.py"

# Run UAT tests
pwsh -Command "python source_repos/ATS_3/uat/test_data_fetcher_uat.py"
```

## GPU Performance Testing
```bash
# Test GPU setup and capabilities
pwsh -Command "python source_repos/ATS_3/scripts/gpu_setup/validate_gpu_setup.py"

# Check GPU status
pwsh -Command "python source_repos/ATS_3/scripts/gpu_setup/check_gpu_status.py"

# Large dataset testing
pwsh -Command "python source_repos/ATS_3/scripts/test_500k_dataset.py"
```

## Data Processing
```bash
# Generate large test datasets
pwsh -Command "python source_repos/ATS_3/scripts/test_1m_dataset_with_progress.py"

# Memory usage analysis
pwsh -Command "python source_repos/ATS_3/scripts/analyze_memory_usage.py"
```

## Development Utilities
```bash
# Validate MCP setup
pwsh -Command "python mcp_validation.py"

# Quick parallel test
pwsh -Command "python source_repos/ATS_3/quick_parallel_test.py"

# GPU utilization test
pwsh -Command "python source_repos/ATS_3/test_gpu_utilization_fix.py"
```

## System Commands (Linux/WSL)
```bash
# File operations
ls -la
find . -name "*.py" -type f
grep -r "pattern" source_repos/

# Process monitoring
ps aux | grep python
htop
nvidia-smi  # GPU monitoring
```

## Important Notes
- **Always use PowerShell**: Commands should be run with `pwsh -Command` for cross-platform compatibility
- **Conda Environment**: Ensure ATS_4 environment is activated before running Python scripts
- **GPU Requirements**: Many scripts require CUDA-capable GPU for optimal performance
- **Data Paths**: Scripts use cross-platform path resolution for Windows/WSL compatibility