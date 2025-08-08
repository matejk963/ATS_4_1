"""
Phase 2.1.2 Prerequisites Validation Framework

CRITICAL: Validates Phase 2.1.1 deliverables are complete before Phase 2.1.2 implementation

This module ensures that all Phase 2.1.1 components are operational and ready
before Phase 2.1.2 advanced diagnostics and memory management can be safely implemented.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import importlib.util
import subprocess

class Phase211PrerequisitesValidator:
    """
    Validates Phase 2.1.1 deliverables are complete and operational before Phase 2.1.2
    
    CRITICAL: Phase 2.1.2 implementation MUST NOT proceed if any validation fails
    """
    
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.validation_results = {}
        
    def validate_all_prerequisites(self) -> Dict[str, Any]:
        """
        Complete Phase 2.1.1 prerequisites validation
        
        Returns:
            Validation results with pass/fail for each requirement
            
        Raises:
            RuntimeError: If any critical prerequisites are missing
        """
        
        print("🔍 Validating Phase 2.1.1 Prerequisites for Phase 2.1.2 Implementation...")
        
        validations = {
            'gp_organizer_base_class': self._validate_gp_organizer_base_class(),
            'environment_setup_files': self._validate_environment_setup_files(),
            'phase1_integration_working': self._validate_phase1_integration(),
            'basic_gpu_infrastructure': self._validate_basic_gpu_infrastructure(),
            'testing_framework_operational': self._validate_testing_framework(),
            'development_environment_ready': self._validate_development_environment()
        }
        
        self.validation_results = validations
        
        # Check for critical failures
        failed_validations = [k for k, v in validations.items() if not v['passed']]
        
        if failed_validations:
            print(f"\n❌ CRITICAL: Phase 2.1.1 Prerequisites NOT MET")
            print(f"   Failed validations: {failed_validations}")
            print(f"   🚨 Phase 2.1.2 implementation CANNOT proceed")
            print(f"   Complete Phase 2.1.1 implementation first!")
            
            for failed in failed_validations:
                print(f"\n   ❌ {failed}:")
                print(f"      {validations[failed]['error']}")
                print(f"      Action: {validations[failed]['action']}")
            
            raise RuntimeError("Phase 2.1.1 prerequisites not met - cannot proceed with Phase 2.1.2")
        
        print(f"\n✅ Phase 2.1.1 Prerequisites Validation PASSED")
        print(f"   All required deliverables are operational")
        print(f"   Phase 2.1.2 implementation can proceed safely")
        
        return validations
    
    def _validate_gp_organizer_base_class(self) -> Dict[str, Any]:
        """Validate GPOrganizer base class exists with required Phase 2.1.1 functionality"""
        
        try:
            gp_organizer_path = self.project_root / "src/optimization/gp_organizer.py"
            
            if not gp_organizer_path.exists():
                return {
                    'passed': False,
                    'error': 'gp_organizer.py not found',
                    'action': 'Complete Phase 2.1.1 GPOrganizer implementation'
                }
            
            # Import and validate GPOrganizer class
            spec = importlib.util.spec_from_file_location("gp_organizer", gp_organizer_path)
            gp_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(gp_module)
            
            # Validate required classes exist
            required_classes = ['GPOrganizer', 'GPUProcessingConfig']
            for class_name in required_classes:
                if not hasattr(gp_module, class_name):
                    return {
                        'passed': False,
                        'error': f'Required class {class_name} not found',
                        'action': 'Complete Phase 2.1.1 class implementation'
                    }
            
            # Validate GPOrganizer has required Phase 2.1.1 methods
            gp_organizer = gp_module.GPOrganizer
            required_methods = [
                '_setup_gpu_infrastructure', '_basic_gpu_operation', 
                'get_phase_2_1_1_status', '_setup_phase1_integration',
                '_basic_gpu_memory_check', '_basic_gpu_memory_cleanup'
            ]
            
            for method in required_methods:
                if not hasattr(gp_organizer, method):
                    return {
                        'passed': False,
                        'error': f'Required method {method} not found in GPOrganizer',
                        'action': 'Complete Phase 2.1.1 GPOrganizer method implementation'
                    }
            
            return {'passed': True, 'message': 'GPOrganizer base class validated'}
            
        except Exception as e:
            return {
                'passed': False,
                'error': f'GPOrganizer validation failed: {str(e)}',
                'action': 'Fix Phase 2.1.1 GPOrganizer implementation errors'
            }
    
    def _validate_environment_setup_files(self) -> Dict[str, Any]:
        """Validate environment setup files from Phase 2.1.1 exist and are valid"""
        
        required_files = ['environment_gpu.yml', 'environment_cpu.yml']
        
        for env_file in required_files:
            env_path = self.project_root / env_file
            if not env_path.exists():
                return {
                    'passed': False,
                    'error': f'Environment file {env_file} not found',
                    'action': 'Complete Phase 2.1.1 environment setup files'
                }
            
            # Validate environment file structure
            try:
                with open(env_path, 'r') as f:
                    content = f.read()
                    
                # Check for required conda environment structure
                required_sections = ['name:', 'dependencies:', 'channels:']
                for section in required_sections:
                    if section not in content:
                        return {
                            'passed': False,
                            'error': f'{env_file} missing required section: {section}',
                            'action': 'Fix Phase 2.1.1 environment file structure'
                        }
                
            except Exception as e:
                return {
                    'passed': False,
                    'error': f'Cannot read {env_file}: {str(e)}',
                    'action': 'Fix Phase 2.1.1 environment file permissions/format'
                }
        
        return {'passed': True, 'message': 'Environment setup files validated'}
    
    def _validate_phase1_integration(self) -> Dict[str, Any]:
        """Validate Phase 1 integration is working from Phase 2.1.1"""
        
        try:
            # Check core_data_structures.py exists
            core_path = self.project_root / "src/optimization/core_data_structures.py"
            if not core_path.exists():
                return {
                    'passed': False,
                    'error': 'core_data_structures.py not found',
                    'action': 'Ensure Phase 1 infrastructure is available'
                }
            
            # Import and validate Phase 1 components
            spec = importlib.util.spec_from_file_location("core_data_structures", core_path)
            core_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(core_module)
            
            required_phase1_classes = [
                'DiskCacheManager', 'UltraSimpleDiskCacheManager',
                'ArrayCacheSignatureGenerator', 'StandardParameterExtractor'
            ]
            
            for class_name in required_phase1_classes:
                if not hasattr(core_module, class_name):
                    return {
                        'passed': False,
                        'error': f'Phase 1 class {class_name} not found',
                        'action': 'Ensure Phase 1 infrastructure is complete'
                    }
            
            return {'passed': True, 'message': 'Phase 1 integration validated'}
            
        except Exception as e:
            return {
                'passed': False,
                'error': f'Phase 1 integration validation failed: {str(e)}',
                'action': 'Fix Phase 1 integration issues in Phase 2.1.1'
            }
    
    def _validate_basic_gpu_infrastructure(self) -> Dict[str, Any]:
        """Validate basic GPU infrastructure from Phase 2.1.1 is operational"""
        
        try:
            # Test GPU infrastructure by creating GPOrganizer instance
            sys.path.insert(0, str(self.project_root / "src"))
            
            from optimization.gp_organizer import GPOrganizer, GPUProcessingConfig
            
            # Test GPU configuration creation
            gpu_config = GPUProcessingConfig(development_mode=True)
            
            # Test GPOrganizer creation (should not fail)
            organizer = GPOrganizer("VALIDATION_TEST", max_cache_gb=0.1, gpu_config=gpu_config)
            
            # Validate required attributes exist
            required_attrs = ['use_gpu', 'array_module', 'disk_cache_manager', 'gpu_config']
            for attr in required_attrs:
                if not hasattr(organizer, attr):
                    return {
                        'passed': False,
                        'error': f'GPOrganizer missing required attribute: {attr}',
                        'action': 'Complete Phase 2.1.1 GPOrganizer attributes'
                    }
            
            # Test Phase 2.1.1 status method
            status = organizer.get_phase_2_1_1_status()
            if not isinstance(status, dict):
                return {
                    'passed': False,
                    'error': 'get_phase_2_1_1_status() not returning dict',
                    'action': 'Fix Phase 2.1.1 status method implementation'
                }
            
            return {'passed': True, 'message': 'Basic GPU infrastructure validated'}
            
        except Exception as e:
            return {
                'passed': False,
                'error': f'GPU infrastructure validation failed: {str(e)}',
                'action': 'Fix Phase 2.1.1 GPU infrastructure implementation'
            }
    
    def _validate_testing_framework(self) -> Dict[str, Any]:
        """Validate Phase 2.1.1 testing framework is operational"""
        
        test_dir = self.project_root / "tests/test_phase_2_1_1"
        
        if not test_dir.exists():
            return {
                'passed': False,
                'error': 'Phase 2.1.1 test directory not found',
                'action': 'Complete Phase 2.1.1 testing framework implementation'
            }
        
        # Check for required test files
        required_test_files = [
            'test_gpu_infrastructure.py',
            'test_complete_integration.py'
        ]
        
        for test_file in required_test_files:
            test_path = test_dir / test_file
            if not test_path.exists():
                return {
                    'passed': False,
                    'error': f'Required test file {test_file} not found',
                    'action': 'Complete Phase 2.1.1 testing implementation'
                }
        
        # Try to run Phase 2.1.1 tests
        try:
            result = subprocess.run([
                'python', '-m', 'pytest', str(test_dir), '--collect-only', '-q'
            ], capture_output=True, text=True, cwd=self.project_root)
            
            if result.returncode != 0:
                return {
                    'passed': False,
                    'error': f'Phase 2.1.1 tests collection failed: {result.stderr}',
                    'action': 'Fix Phase 2.1.1 test implementation errors'
                }
            
        except Exception as e:
            return {
                'passed': False,
                'error': f'Cannot run Phase 2.1.1 tests: {str(e)}',
                'action': 'Fix Phase 2.1.1 testing environment setup'
            }
        
        return {'passed': True, 'message': 'Phase 2.1.1 testing framework validated'}
    
    def _validate_development_environment(self) -> Dict[str, Any]:
        """Validate development environment is ready for Phase 2.1.2"""
        
        # Check if conda environments can be created from Phase 2.1.1 files
        env_files = ['environment_gpu.yml', 'environment_cpu.yml']
        
        for env_file in env_files:
            env_path = self.project_root / env_file
            try:
                # Validate conda can parse the environment file
                result = subprocess.run([
                    'conda', 'env', 'create', '--dry-run', '-f', str(env_path)
                ], capture_output=True, text=True)
                
                if result.returncode != 0 and 'already exists' not in result.stderr:
                    return {
                        'passed': False,
                        'error': f'Conda environment validation failed for {env_file}: {result.stderr}',
                        'action': 'Fix Phase 2.1.1 environment file compatibility'
                    }
                    
            except FileNotFoundError:
                return {
                    'passed': False,
                    'error': 'Conda not found in PATH',
                    'action': 'Install conda/miniconda for Phase 2.1.2 development'
                }
            except Exception as e:
                return {
                    'passed': False,
                    'error': f'Environment validation failed: {str(e)}',
                    'action': 'Fix Phase 2.1.1 development environment setup'
                }
        
        return {'passed': True, 'message': 'Development environment validated'}

def validate_phase_211_prerequisites() -> bool:
    """
    Convenience function to validate Phase 2.1.1 prerequisites
    
    Returns:
        True if all prerequisites are met, raises RuntimeError otherwise
    """
    project_root = Path(__file__).parent.parent.parent
    validator = Phase211PrerequisitesValidator(project_root)
    validator.validate_all_prerequisites()
    return True