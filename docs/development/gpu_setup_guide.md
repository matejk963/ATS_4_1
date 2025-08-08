# GPU Development Environment Setup Guide

## 🎯 Overview

This guide provides step-by-step instructions for setting up the ATS_4 development environment with GPU support for Phase 2.1.1 implementation.

## 📋 Prerequisites

### **Hardware Requirements**
- NVIDIA GPU with CUDA Compute Capability 7.0+ (recommended)
- 8GB+ GPU memory (recommended for development)
- 16GB+ system RAM

### **Software Requirements**
- Linux (Ubuntu 20.04+ recommended) or Windows with WSL2
- Anaconda or Miniconda
- Git
- NVIDIA GPU drivers (version 450.80.02+)

## 🔧 Installation Instructions

### **Option 1: GPU-Enabled Development Environment**

**Step 1: Verify GPU and Driver Setup**
```bash
# Check NVIDIA driver installation
nvidia-smi

# Expected output should show:
# - Driver version 450.80.02 or higher
# - CUDA version 11.0 or higher
# - GPU information and memory
```

**Step 2: Create GPU Environment**
```bash
# Clone repository
git clone <repository_url>
cd ATS_4

# Create GPU-enabled conda environment
conda env create -f environment_gpu.yml

# Activate environment
conda activate ATS_4_gpu
```

**Step 3: Verify GPU Setup**
```bash
# Test CuPy installation
python -c "import cupy as cp; print(f'CuPy version: {cp.__version__}')"
python -c "import cupy as cp; print(f'CUDA available: {cp.cuda.is_available()}')"
python -c "import cupy as cp; device = cp.cuda.Device(0); print(f'GPU: {device.compute_capability}')"

# Test basic GPU operation
python -c "import cupy as cp; a = cp.array([1,2,3]); print(f'GPU sum: {cp.sum(a)}')"
```

**Step 4: Run Development Tests**
```bash
# Install package in development mode
pip install -e .

# Run environment validation tests
pytest tests/test_environment_setup.py -v

# Run Phase 2.1.1 tests (when implemented)
pytest tests/test_phase_2_1_1/ -v
```

### **Option 2: CPU-Only Development Environment**

For developers without GPU hardware or CI/CD environments:

**Step 1: Create CPU Environment**
```bash
# Create CPU-only environment
conda env create -f environment_cpu.yml

# Activate environment
conda activate ATS_4_cpu
```

**Step 2: Verify CPU Setup**
```bash
# Verify environment variables are set
echo $ATS_GPU_FORCE_CPU_MODE  # Should show "true"
echo $ATS_GPU_DEVELOPMENT     # Should show "false"

# Test NumPy functionality
python -c "import numpy as np; print(f'NumPy version: {np.__version__}')"
python -c "import numpy as np; a = np.array([1,2,3]); print(f'CPU sum: {np.sum(a)}')"
```

**Step 3: Run CPU Tests**
```bash
# Install package in development mode
pip install -e .

# Run tests in CPU-only mode
pytest tests/ -v --disable-gpu-tests
```

## 🐛 Troubleshooting

### **Common GPU Setup Issues**

#### **Issue: CuPy installation fails**
```bash
# Solution 1: Install specific CUDA version
conda install cupy cudatoolkit=11.8 -c conda-forge

# Solution 2: Install from pip with specific CUDA version
pip install cupy-cuda11x  # For CUDA 11.x
pip install cupy-cuda12x  # For CUDA 12.x
```

#### **Issue: GPU not detected**
```bash
# Check NVIDIA driver
nvidia-smi

# Check CUDA installation
nvcc --version

# Reinstall CUDA toolkit if needed
conda install cudatoolkit=11.8 -c nvidia
```

#### **Issue: Out of memory errors during development**
```bash
# Reduce GPU memory fraction in environment
export ATS_GPU_MEMORY_FRACTION=0.5

# Or set in code
import cupy as cp
mempool = cp.get_default_memory_pool()
mempool.set_limit(size=4 * 1024**3)  # 4GB limit
```

### **Development Environment Issues**

#### **Issue: Import errors for Phase 1 components**
```bash
# Ensure PYTHONPATH includes source directory
export PYTHONPATH="${CONDA_PREFIX}/src:${PYTHONPATH}"

# Or install in development mode
pip install -e .
```

#### **Issue: Tests fail to find modules**
```bash
# Run tests from project root
cd ATS_4
pytest tests/ -v

# Or specify Python path
PYTHONPATH=. pytest tests/ -v
```

## 🧪 Development Testing Strategy

### **Testing GPU vs CPU Environments**

**GPU Environment Testing:**
```bash
# Activate GPU environment
conda activate ATS_4_gpu

# Run GPU-specific tests
pytest tests/test_phase_2_1_1/test_gpu_infrastructure.py -v

# Run performance benchmarks
pytest tests/test_phase_2_1_1/test_performance_validation.py -v

# Profile GPU memory usage
pytest tests/test_phase_2_1_1/ -v --profile-gpu-memory
```

**CPU Environment Testing:**
```bash
# Activate CPU environment  
conda activate ATS_4_cpu

# Run all tests in CPU fallback mode
pytest tests/test_phase_2_1_1/ -v

# Verify CPU fallback behavior
pytest tests/test_phase_2_1_1/test_gpu_fallback.py -v
```

### **Mock Testing for Development**

Create mock GPU environment for testing:
```python
# In test files
import pytest
from unittest.mock import patch

@pytest.fixture
def mock_gpu_unavailable():
    """Mock GPU unavailable for testing fallback"""
    with patch('cupy.array', side_effect=ImportError("CuPy not available")):
        with patch('cupy.cuda.is_available', return_value=False):
            yield

def test_cpu_fallback(mock_gpu_unavailable):
    """Test CPU fallback when GPU unavailable"""
    from src.optimization.gp_organizer import GPOrganizer
    organizer = GPOrganizer("TEST")
    assert organizer.use_gpu == False
    assert organizer.array_module == np
```

## 📊 Performance Monitoring

### **GPU Performance Monitoring**

**Monitor GPU usage during development:**
```bash
# Terminal 1: Run development code
python your_script.py

# Terminal 2: Monitor GPU usage
watch -n 1 nvidia-smi

# Or use gpustat for cleaner output
pip install gpustat
watch -n 1 gpustat
```

**Profile GPU memory usage:**
```python
import cupy as cp
from cupy.cuda import memory

def profile_gpu_operation():
    mempool = cp.get_default_memory_pool()
    
    print(f"Before: {mempool.used_bytes() / 1e6:.1f} MB used")
    
    # Your GPU operation
    large_array = cp.random.random((10000, 1000))
    result = cp.sum(large_array, axis=1)
    
    print(f"After: {mempool.used_bytes() / 1e6:.1f} MB used")
    
    # Cleanup
    del large_array, result
    mempool.free_all_blocks()
```

### **Development Performance Requirements**

Phase 2.1.1 performance targets:
- GPU detection: <500ms
- Array conversion (10k elements): <10ms
- Memory check: <5ms  
- Error recovery: <100ms
- Phase 1 operations: No degradation from baseline

## 🚀 Development Workflow

### **Recommended Development Cycle**

1. **Start Development Session:**
```bash
conda activate ATS_4_gpu  # or ATS_4_cpu
cd ATS_4
export PYTHONPATH="$(pwd)/src:${PYTHONPATH}"
```

2. **Run Tests Before Changes:**
```bash
pytest tests/test_phase_2_1_1/ -v
```

3. **Make Code Changes**
4. **Run Affected Tests:**
```bash
pytest tests/test_phase_2_1_1/test_specific_module.py -v
```

5. **Run Full Test Suite:**
```bash
pytest tests/ -v --cov=src/optimization --cov-report=html
```

6. **Check Performance:**
```bash
pytest tests/test_phase_2_1_1/test_performance_validation.py -v
```

### **Code Quality Checks**

```bash
# Format code
black src/ tests/

# Check linting
flake8 src/ tests/

# Type checking
mypy src/optimization/

# Run all quality checks
make lint  # If Makefile available
```

## 📚 Additional Resources

### **CUDA and CuPy Documentation**
- [CuPy Installation Guide](https://docs.cupy.dev/en/stable/install.html)
- [CUDA Toolkit Documentation](https://docs.nvidia.com/cuda/)
- [CuPy User Guide](https://docs.cupy.dev/en/stable/user_guide/index.html)

### **Development Tools**
- [pytest Documentation](https://docs.pytest.org/)
- [NVIDIA System Management Interface](https://developer.nvidia.com/nvidia-system-management-interface)
- [Memory Profiler](https://pypi.org/project/memory-profiler/)

### **Troubleshooting Resources**
- [NVIDIA Developer Forums](https://forums.developer.nvidia.com/)
- [CuPy GitHub Issues](https://github.com/cupy/cupy/issues)
- [CUDA Compatibility Guide](https://docs.nvidia.com/deploy/cuda-compatibility/)

---

## 🆘 Support

If you encounter issues during setup:

1. Check this troubleshooting guide first
2. Search existing GitHub issues
3. Create detailed issue report with:
   - Operating system and version
   - GPU model and driver version
   - Complete error messages
   - Steps to reproduce
   - Environment configuration

**Environment Information Collection:**
```bash
# Collect system information for support requests
python -c "import sys; print(f'Python: {sys.version}')"
conda list | grep -E "(cupy|cuda|numpy)"
nvidia-smi
```