# ATS_4 Task Completion Workflow

## When a Task is Completed

### 1. Testing Requirements
- **Run Tests**: Always run `pwsh -Command "pytest tests/ -v"` after significant code changes
- **Specific Tests**: Run relevant test modules for the area modified
- **GPU Tests**: If GPU-related changes, run GPU validation tests
- **UAT Tests**: For pipeline changes, run user acceptance tests

### 2. Code Quality Checks
- **No Lint/Format Commands**: Project doesn't use formal linting tools
- **Manual Review**: Review code for PEP 8 compliance
- **Type Hints**: Ensure type hints are present for new functions
- **Documentation**: Update docstrings for modified functions/classes

### 3. Performance Validation
```bash
# GPU performance validation
pwsh -Command "python source_repos/ATS_3/scripts/gpu_setup/validate_gpu_setup.py"

# Memory usage check
pwsh -Command "python source_repos/ATS_3/scripts/analyze_memory_usage.py"

# Quick parallel processing test
pwsh -Command "python source_repos/ATS_3/quick_parallel_test.py"
```

### 4. Integration Testing
```bash
# Full pipeline test
pwsh -Command "python source_repos/ATS_3/examples/combo_generator.py --count 10"

# Technical indicators validation
pwsh -Command "python source_repos/ATS_3/uat/technical_indicators_simple_test.py"

# Data fetcher validation
pwsh -Command "python source_repos/ATS_3/uat/test_data_fetcher_uat.py"
```

### 5. Documentation Updates
- **Code Comments**: Ensure complex GPU operations are well-commented
- **Example Updates**: Update example scripts if API changes
- **Configuration**: Update hardcoded parameters documentation if modified

### 6. Git Workflow
- **Commit Changes**: Create descriptive commit messages
- **Branch Strategy**: Follow project branching strategy
- **No Auto-Push**: Only push when explicitly requested

### 7. Environment Verification
```bash
# Verify conda environment
conda activate ATS_4
pwsh -Command "python --version"

# Check GPU availability
pwsh -Command "python -c 'import cupy; print(f\"GPU: {cupy.cuda.is_available()}\")'"

# Validate MCP setup if modified
pwsh -Command "python mcp_validation.py"
```

### 8. Specific Validation by Component

#### Technical Indicators Changes
```bash
pwsh -Command "pytest tests/feature_engineering/test_macd_calculator.py -v"
pwsh -Command "pytest tests/feature_engineering/test_atr_calculator.py -v"
```

#### GPU Processing Changes
```bash
pwsh -Command "pytest tests/feature_engineering/test_gpu_memory_management.py -v"
pwsh -Command "python source_repos/ATS_3/test_gpu_utilization_fix.py"
```

#### Pipeline Changes
```bash
pwsh -Command "pytest tests/feature_engineering/test_unified_pipeline.py -v"
pwsh -Command "python source_repos/ATS_3/uat/corrected_tech_indicators_test.py"
```

### 9. Performance Benchmarks
- **Before/After**: Compare performance metrics if optimization changes
- **Memory Usage**: Monitor GPU memory utilization
- **Throughput**: Measure combinations/second processing rate

### 10. Final Checklist
- [ ] All tests pass
- [ ] No breaking changes to existing APIs
- [ ] Documentation updated
- [ ] Performance validated
- [ ] GPU compatibility maintained
- [ ] Cross-platform compatibility (Windows/WSL) preserved

This workflow ensures code quality, performance, and system stability after each development task.