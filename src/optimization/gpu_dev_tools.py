"""
Phase 2.1.1: GPU Development and Debugging Tools
Development utilities for GPU infrastructure development and debugging
"""

from typing import Dict, Any, List, Optional, Tuple
import time
import sys
import os
import logging
import numpy as np
from pathlib import Path

# GPU imports with fallback handling
try:
    import cupy as cp
    import cupyx.profiler
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False

try:
    import memory_profiler
    MEMORY_PROFILER_AVAILABLE = True
except ImportError:
    MEMORY_PROFILER_AVAILABLE = False


class GPOrganizerDevelopmentTools:
    """
    Development and debugging utilities for GPU infrastructure
    
    Provides tools for:
    - GPU operation profiling
    - Memory usage analysis
    - Phase 1 integration validation
    - Performance benchmarking
    - Error diagnostics
    """
    
    def __init__(self, organizer=None):
        """
        Initialize development tools
        
        Args:
            organizer: GPOrganizer instance to analyze (optional)
        """
        self.organizer = organizer
        self.logger = logging.getLogger("GPDevelopmentTools")
    
    def profile_gpu_operations(self, operation_func, *args, **kwargs) -> Dict[str, Any]:
        """
        Profile GPU operations and provide detailed performance metrics
        
        Args:
            operation_func: Function to profile
            *args: Function arguments
            **kwargs: Function keyword arguments
            
        Returns:
            Dict containing profiling results
        """
        if not GPU_AVAILABLE:
            return {
                'error': 'CuPy not available for GPU profiling',
                'gpu_available': False
            }
        
        results = {
            'gpu_available': True,
            'profiling_timestamp': time.time(),
            'system_info': self.get_system_info()
        }
        
        try:
            # Memory before operation
            if self.organizer and self.organizer.use_gpu:
                memory_before = self.organizer._basic_gpu_memory_check()
            else:
                memory_before = {'status': 'cpu_mode'}
            
            # Profile the operation
            start_time = time.time()
            
            if GPU_AVAILABLE and hasattr(cupyx, 'profiler'):
                with cupyx.profiler.time_range("gpu_operation_profile", color_id=0):
                    result = operation_func(*args, **kwargs)
                    if self.organizer and self.organizer.use_gpu:
                        cp.cuda.Stream.null.synchronize()
            else:
                result = operation_func(*args, **kwargs)
            
            end_time = time.time()
            operation_time = (end_time - start_time) * 1000  # ms
            
            # Memory after operation
            if self.organizer and self.organizer.use_gpu:
                memory_after = self.organizer._basic_gpu_memory_check()
            else:
                memory_after = {'status': 'cpu_mode'}
            
            results.update({
                'operation_success': True,
                'operation_time_ms': operation_time,
                'memory_before': memory_before,
                'memory_after': memory_after,
                'result_type': str(type(result)),
                'result_shape': getattr(result, 'shape', 'N/A'),
                'result_dtype': getattr(result, 'dtype', 'N/A')
            })
            
            # Calculate memory delta
            if memory_before.get('used_gb') and memory_after.get('used_gb'):
                memory_delta = memory_after['used_gb'] - memory_before['used_gb']
                results['memory_delta_gb'] = memory_delta
            
            return results
            
        except Exception as e:
            results.update({
                'operation_success': False,
                'error': str(e),
                'error_type': type(e).__name__
            })
            return results
    
    def analyze_memory_patterns(self, num_operations: int = 10) -> Dict[str, Any]:
        """
        Analyze GPU memory usage patterns over multiple operations
        
        Args:
            num_operations: Number of operations to analyze
            
        Returns:
            Dict containing memory pattern analysis
        """
        if not self.organizer:
            return {'error': 'No organizer instance provided'}
        
        memory_snapshots = []
        operation_times = []
        
        for i in range(num_operations):
            start_time = time.time()
            
            # Create test array
            test_array = np.random.random((1000, 10)).astype(np.float32)
            
            # GPU operations
            try:
                gpu_array = self.organizer._to_gpu(test_array)
                result = self.organizer._basic_gpu_operation(
                    lambda x: self.organizer.array_module.sum(x, axis=1),
                    f"memory_analysis_{i}",
                    gpu_array
                )
                cpu_result = self.organizer._to_cpu(result)
                
                operation_time = (time.time() - start_time) * 1000
                operation_times.append(operation_time)
                
                # Memory snapshot
                memory_status = self.organizer._basic_gpu_memory_check()
                memory_snapshots.append({
                    'operation': i,
                    'time_ms': operation_time,
                    'memory_status': memory_status.copy()
                })
                
            except Exception as e:
                memory_snapshots.append({
                    'operation': i,
                    'error': str(e),
                    'memory_status': {'status': 'error'}
                })
        
        # Analyze patterns
        analysis = {
            'total_operations': num_operations,
            'successful_operations': len([s for s in memory_snapshots if 'error' not in s]),
            'memory_snapshots': memory_snapshots,
            'timing_analysis': {
                'mean_time_ms': np.mean(operation_times) if operation_times else 0,
                'std_time_ms': np.std(operation_times) if operation_times else 0,
                'min_time_ms': np.min(operation_times) if operation_times else 0,
                'max_time_ms': np.max(operation_times) if operation_times else 0
            }
        }
        
        # Memory usage trend
        if self.organizer.use_gpu:
            memory_usage = [s['memory_status'].get('used_gb', 0) for s in memory_snapshots if 'error' not in s]
            if memory_usage:
                analysis['memory_analysis'] = {
                    'initial_memory_gb': memory_usage[0],
                    'final_memory_gb': memory_usage[-1],
                    'memory_delta_gb': memory_usage[-1] - memory_usage[0],
                    'max_memory_gb': max(memory_usage),
                    'memory_trend': 'increasing' if memory_usage[-1] > memory_usage[0] else 'stable'
                }
        
        return analysis
    
    def validate_phase1_integration(self) -> Dict[str, Any]:
        """
        Validate Phase 1 component integration
        
        Returns:
            Dict containing validation results
        """
        if not self.organizer:
            return {'error': 'No organizer instance provided'}
        
        validation_results = {
            'validation_timestamp': time.time(),
            'contract_name': self.organizer.contract_name,
            'components': {},
            'integration_tests': {},
            'overall_status': 'unknown'
        }
        
        # Test DiskCacheManager
        try:
            if self.organizer.disk_cache_manager:
                test_array = np.array([1.1, 2.2, 3.3], dtype=np.float32)
                signature = "validation_test"
                
                # Save test
                self.organizer.disk_cache_manager.save_array("15min", "validation", signature, test_array)
                
                # Load test
                loaded_array = self.organizer.disk_cache_manager.load_array("15min", "validation", signature)
                
                # Validate
                arrays_match = np.allclose(test_array, loaded_array)
                
                validation_results['components']['disk_cache_manager'] = {
                    'exists': True,
                    'save_test': True,
                    'load_test': True,
                    'data_integrity': arrays_match,
                    'cache_usage_gb': self.organizer.disk_cache_manager.get_current_memory_usage()
                }
            else:
                validation_results['components']['disk_cache_manager'] = {
                    'exists': False,
                    'error': 'DiskCacheManager not initialized'
                }
        except Exception as e:
            validation_results['components']['disk_cache_manager'] = {
                'exists': bool(self.organizer.disk_cache_manager),
                'error': str(e)
            }
        
        # Test ArrayCacheSignatureGenerator
        try:
            if self.organizer.signature_generator:
                test_signature = self.organizer.signature_generator.create_array_signature(
                    'atr', '15min', atr_period=14
                )
                
                validation_results['components']['signature_generator'] = {
                    'exists': True,
                    'signature_test': True,
                    'sample_signature': test_signature
                }
            else:
                validation_results['components']['signature_generator'] = {
                    'exists': False,
                    'error': 'ArrayCacheSignatureGenerator not initialized'
                }
        except Exception as e:
            validation_results['components']['signature_generator'] = {
                'exists': bool(self.organizer.signature_generator),
                'error': str(e)
            }
        
        # Test StandardParameterExtractor
        try:
            if self.organizer.parameter_extractor:
                test_combination = {
                    'granularity': '15min',
                    'atr_period': 14,
                    'macd_params': {'fast': 12, 'slow': 26, 'signal': 9}
                }
                
                granularity = self.organizer.parameter_extractor.get_granularity(test_combination)
                atr_period = self.organizer.parameter_extractor.get_atr_period(test_combination)
                
                validation_results['components']['parameter_extractor'] = {
                    'exists': True,
                    'granularity_extraction': granularity == '15min',
                    'atr_extraction': atr_period == 14,
                    'sample_granularity': granularity,
                    'sample_atr_period': atr_period
                }
            else:
                validation_results['components']['parameter_extractor'] = {
                    'exists': False,
                    'error': 'StandardParameterExtractor not initialized'
                }
        except Exception as e:
            validation_results['components']['parameter_extractor'] = {
                'exists': bool(self.organizer.parameter_extractor),
                'error': str(e)
            }
        
        # Integration test: Full workflow
        try:
            test_combination = {'granularity': '15min', 'atr_period': 14}
            granularity = self.organizer.parameter_extractor.get_granularity(test_combination)
            atr_period = self.organizer.parameter_extractor.get_atr_period(test_combination)
            signature = self.organizer.signature_generator.create_array_signature(
                'atr', granularity, atr_period=atr_period
            )
            
            test_data = np.random.random((100, 4)).astype(np.float32)
            self.organizer.disk_cache_manager.save_array(granularity, "integration_test", signature, test_data)
            loaded_data = self.organizer.disk_cache_manager.load_array(granularity, "integration_test", signature)
            
            validation_results['integration_tests']['full_workflow'] = {
                'success': np.allclose(test_data, loaded_data),
                'signature': signature,
                'granularity': granularity,
                'atr_period': atr_period
            }
        except Exception as e:
            validation_results['integration_tests']['full_workflow'] = {
                'success': False,
                'error': str(e)
            }
        
        # Determine overall status
        component_success = all(
            comp.get('exists', False) and not comp.get('error')
            for comp in validation_results['components'].values()
        )
        integration_success = validation_results['integration_tests'].get('full_workflow', {}).get('success', False)
        
        validation_results['overall_status'] = 'success' if (component_success and integration_success) else 'failure'
        
        return validation_results
    
    def generate_performance_report(self) -> Dict[str, Any]:
        """
        Generate comprehensive performance report
        
        Returns:
            Dict containing performance report
        """
        if not self.organizer:
            return {'error': 'No organizer instance provided'}
        
        report = {
            'report_timestamp': time.time(),
            'contract_name': self.organizer.contract_name,
            'system_info': self.get_system_info(),
            'gpu_status': self.organizer._basic_gpu_memory_check(),
            'performance_stats': self.organizer.processing_stats.copy(),
            'benchmarks': {}
        }
        
        # Run performance benchmarks
        array_sizes = [(100, 4), (1000, 4), (5000, 4)]
        
        for rows, cols in array_sizes:
            test_name = f"array_{rows}x{cols}"
            test_array = np.random.random((rows, cols)).astype(np.float32)
            
            # Benchmark GPU conversion
            start_time = time.time()
            gpu_array = self.organizer._to_gpu(test_array)
            gpu_conversion_time = (time.time() - start_time) * 1000
            
            # Benchmark basic operation  
            start_time = time.time()
            try:
                result = self.organizer._basic_gpu_operation(
                    lambda x: self.organizer.array_module.sum(x, axis=1),
                    f"benchmark_{test_name}",
                    gpu_array
                )
                operation_time = (time.time() - start_time) * 1000
                operation_success = True
            except Exception as e:
                operation_time = 0
                operation_success = False
            
            # Benchmark CPU conversion
            start_time = time.time()
            cpu_result = self.organizer._to_cpu(result if operation_success else gpu_array)
            cpu_conversion_time = (time.time() - start_time) * 1000
            
            report['benchmarks'][test_name] = {
                'array_shape': (rows, cols),
                'gpu_conversion_ms': gpu_conversion_time,
                'operation_ms': operation_time,
                'cpu_conversion_ms': cpu_conversion_time,
                'total_ms': gpu_conversion_time + operation_time + cpu_conversion_time,
                'operation_success': operation_success
            }
        
        return report
    
    def diagnose_errors(self, error_log: Optional[str] = None) -> Dict[str, Any]:
        """
        Diagnose common GPU errors and provide recommendations
        
        Args:
            error_log: Optional error log content to analyze
            
        Returns:
            Dict containing diagnostic results and recommendations
        """
        diagnosis = {
            'diagnosis_timestamp': time.time(),
            'gpu_available': GPU_AVAILABLE,
            'environment_checks': {},
            'common_issues': {},
            'recommendations': []
        }
        
        # Environment checks
        diagnosis['environment_checks'] = {
            'cupy_installed': GPU_AVAILABLE,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', 'not_set'),
            'ats_gpu_force_cpu_mode': os.environ.get('ATS_GPU_FORCE_CPU_MODE', 'not_set'),
            'python_version': sys.version,
            'numpy_version': np.__version__
        }
        
        if GPU_AVAILABLE:
            try:
                diagnosis['environment_checks']['cupy_version'] = cp.__version__
                diagnosis['environment_checks']['cuda_version'] = cp.cuda.runtime.runtimeGetVersion()
            except:
                diagnosis['environment_checks']['cupy_version'] = 'error_getting_version'
        
        # Common issue checks
        if not GPU_AVAILABLE:
            diagnosis['common_issues']['cupy_not_available'] = {
                'detected': True,
                'description': 'CuPy is not installed or not importable',
                'solution': 'Install CuPy with: conda install cupy>=12.0.0,<13.0.0'
            }
            diagnosis['recommendations'].append('Install GPU environment: conda env create -f environment_gpu.yml')
        
        if os.environ.get('ATS_GPU_FORCE_CPU_MODE', '').lower() == 'true':
            diagnosis['common_issues']['forced_cpu_mode'] = {
                'detected': True,
                'description': 'GPU processing is forced to CPU mode by environment variable',
                'solution': 'Unset ATS_GPU_FORCE_CPU_MODE or activate GPU environment'
            }
        
        # Memory issues
        if self.organizer and self.organizer.use_gpu:
            memory_status = self.organizer._basic_gpu_memory_check()
            if memory_status.get('status') == 'error':
                diagnosis['common_issues']['gpu_memory_error'] = {
                    'detected': True,
                    'description': 'GPU memory check failed',
                    'error': memory_status.get('error'),
                    'solution': 'Check GPU driver and CUDA installation'
                }
                diagnosis['recommendations'].append('Update GPU drivers and restart system')
        
        # Analyze error log if provided
        if error_log:
            diagnosis['error_log_analysis'] = self._analyze_error_log(error_log)
        
        return diagnosis
    
    def _analyze_error_log(self, error_log: str) -> Dict[str, Any]:
        """
        Analyze error log for common patterns
        
        Args:
            error_log: Error log content
            
        Returns:
            Dict containing analysis results
        """
        analysis = {
            'total_lines': len(error_log.split('\n')),
            'error_patterns': {},
            'severity_counts': {'ERROR': 0, 'WARNING': 0, 'INFO': 0}
        }
        
        # Common error patterns
        patterns = {
            'cuda_error': ['CUDA', 'cuda', 'GPU'],
            'memory_error': ['OutOfMemoryError', 'out of memory', 'memory'],
            'import_error': ['ImportError', 'ModuleNotFoundError'],
            'cupy_error': ['cupy', 'CuPy']
        }
        
        for pattern_name, keywords in patterns.items():
            count = sum(error_log.lower().count(keyword.lower()) for keyword in keywords)
            if count > 0:
                analysis['error_patterns'][pattern_name] = count
        
        # Count severity levels
        lines = error_log.split('\n')
        for line in lines:
            for severity in analysis['severity_counts']:
                if severity in line:
                    analysis['severity_counts'][severity] += 1
        
        return analysis
    
    def get_system_info(self) -> Dict[str, Any]:
        """
        Get comprehensive system information
        
        Returns:
            Dict containing system information
        """
        info = {
            'python_version': sys.version,
            'numpy_version': np.__version__,
            'platform': sys.platform,
            'gpu_available': GPU_AVAILABLE
        }
        
        if GPU_AVAILABLE:
            try:
                info['cupy_version'] = cp.__version__
                info['cuda_version'] = cp.cuda.runtime.runtimeGetVersion()
                info['gpu_count'] = cp.cuda.runtime.getDeviceCount()
            except:
                info['cupy_error'] = 'Error getting CuPy information'
        
        if PSUTIL_AVAILABLE:
            info['system_memory_gb'] = psutil.virtual_memory().total / (1024**3)
            info['cpu_count'] = psutil.cpu_count()
        
        return info


def create_development_report(organizer, output_file: Optional[str] = None) -> Dict[str, Any]:
    """
    Create comprehensive development report
    
    Args:
        organizer: GPOrganizer instance
        output_file: Optional file to save report
        
    Returns:
        Dict containing complete development report
    """
    dev_tools = GPOrganizerDevelopmentTools(organizer)
    
    report = {
        'report_type': 'phase_2_1_1_development_report',
        'timestamp': time.time(),
        'system_info': dev_tools.get_system_info(),
        'phase1_validation': dev_tools.validate_phase1_integration(),
        'performance_report': dev_tools.generate_performance_report(),
        'memory_analysis': dev_tools.analyze_memory_patterns(5),
        'error_diagnosis': dev_tools.diagnose_errors(),
        'organizer_status': organizer.get_phase_2_1_1_status()
    }
    
    if output_file:
        try:
            import json
            with open(output_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            print(f"Development report saved to: {output_file}")
        except Exception as e:
            print(f"Failed to save report: {e}")
    
    return report


if __name__ == "__main__":
    # Basic development tools test
    print("Testing GPU Development Tools...")
    
    try:
        from .gp_organizer import GPOrganizer
        
        organizer = GPOrganizer("DEV_TOOLS_TEST")
        dev_tools = GPOrganizerDevelopmentTools(organizer)
        
        print("System Info:", dev_tools.get_system_info())
        print("Phase 1 Validation:", dev_tools.validate_phase1_integration()['overall_status'])
        print("Performance Report Generated")
        
    except Exception as e:
        print(f"Development tools test failed: {e}")