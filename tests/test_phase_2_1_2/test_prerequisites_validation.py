"""
Test Phase 2.1.1 Prerequisites Validation Framework

Tests the comprehensive validation system that ensures Phase 2.1.1
deliverables are complete before Phase 2.1.2 implementation.
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, mock_open
import tempfile
import subprocess

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from optimization.phase_validation import (
    Phase211PrerequisitesValidator,
    validate_phase_211_prerequisites
)


class TestPhase211PrerequisitesValidator:
    """Test Prerequisites Validation Framework"""
    
    @pytest.fixture
    def mock_project_root(self):
        """Create a mock project root directory"""
        return Path("/mock/project/root")
    
    @pytest.fixture
    def validator(self, mock_project_root):
        """Create validator instance for testing"""
        return Phase211PrerequisitesValidator(mock_project_root)
    
    def test_validator_initialization(self, validator, mock_project_root):
        """Test validator initializes correctly"""
        assert validator.project_root == mock_project_root
        assert validator.validation_results == {}
    
    def test_validate_gp_organizer_base_class_success(self, validator):
        """Test successful GPOrganizer base class validation"""
        
        # Mock file existence and module import
        mock_path = Mock()
        mock_path.exists.return_value = True
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        # Mock successful module import with required classes and methods
        mock_module = Mock()
        mock_gp_organizer = Mock()
        mock_gp_organizer_instance = Mock()
        
        # Set up required methods
        for method in ['_setup_gpu_infrastructure', '_basic_gpu_operation', 
                      'get_phase_2_1_1_status', '_setup_phase1_integration',
                      '_basic_gpu_memory_check', '_basic_gpu_memory_cleanup']:
            setattr(mock_gp_organizer, method, Mock())
        
        mock_module.GPOrganizer = mock_gp_organizer
        mock_module.GPUProcessingConfig = Mock()
        
        with patch('importlib.util.spec_from_file_location') as mock_spec_from_file:
            with patch('importlib.util.module_from_spec') as mock_module_from_spec:
                mock_spec = Mock()
                mock_spec.loader.exec_module = Mock()
                mock_spec_from_file.return_value = mock_spec
                mock_module_from_spec.return_value = mock_module
                
                result = validator._validate_gp_organizer_base_class()
        
        assert result['passed'] is True
        assert 'GPOrganizer base class validated' in result['message']
    
    def test_validate_gp_organizer_base_class_file_missing(self, validator):
        """Test GPOrganizer validation when file is missing"""
        
        # Mock file does not exist
        mock_path = Mock()
        mock_path.exists.return_value = False
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        result = validator._validate_gp_organizer_base_class()
        
        assert result['passed'] is False
        assert 'gp_organizer.py not found' in result['error']
        assert 'Complete Phase 2.1.1 GPOrganizer implementation' in result['action']
    
    def test_validate_gp_organizer_base_class_missing_class(self, validator):
        """Test GPOrganizer validation when required class is missing"""
        
        # Mock file existence
        mock_path = Mock()
        mock_path.exists.return_value = True
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        # Mock module without required class
        mock_module = Mock()
        # Only provide GPOrganizer, missing GPUProcessingConfig
        mock_module.GPOrganizer = Mock()
        
        with patch('importlib.util.spec_from_file_location') as mock_spec_from_file:
            with patch('importlib.util.module_from_spec') as mock_module_from_spec:
                mock_spec = Mock()
                mock_spec.loader.exec_module = Mock()
                mock_spec_from_file.return_value = mock_spec
                mock_module_from_spec.return_value = mock_module
                
                result = validator._validate_gp_organizer_base_class()
        
        assert result['passed'] is False
        assert 'Required class GPUProcessingConfig not found' in result['error']
    
    def test_validate_gp_organizer_base_class_missing_method(self, validator):
        """Test GPOrganizer validation when required method is missing"""
        
        # Mock file existence
        mock_path = Mock()
        mock_path.exists.return_value = True
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        # Mock module with class but missing method
        mock_module = Mock()
        mock_gp_organizer = Mock()
        
        # Provide some methods but not all required ones
        mock_gp_organizer._setup_gpu_infrastructure = Mock()
        # Missing _basic_gpu_operation and others
        
        mock_module.GPOrganizer = mock_gp_organizer
        mock_module.GPUProcessingConfig = Mock()
        
        with patch('importlib.util.spec_from_file_location') as mock_spec_from_file:
            with patch('importlib.util.module_from_spec') as mock_module_from_spec:
                mock_spec = Mock()
                mock_spec.loader.exec_module = Mock()
                mock_spec_from_file.return_value = mock_spec
                mock_module_from_spec.return_value = mock_module
                
                result = validator._validate_gp_organizer_base_class()
        
        assert result['passed'] is False
        assert 'Required method _basic_gpu_operation not found' in result['error']
    
    def test_validate_environment_setup_files_success(self, validator):
        """Test successful environment files validation"""
        
        # Mock both environment files exist with proper content
        def mock_file_exists(file_path):
            file_str = str(file_path)
            return file_str.endswith('environment_gpu.yml') or file_str.endswith('environment_cpu.yml')
        
        mock_path_gpu = Mock()
        mock_path_gpu.exists.return_value = True
        mock_path_cpu = Mock()
        mock_path_cpu.exists.return_value = True
        
        validator.project_root.__truediv__ = Mock(side_effect=[mock_path_gpu, mock_path_cpu])
        
        # Mock file content with required sections
        file_content = """
name: test_env
channels:
  - conda-forge
dependencies:
  - python=3.11
"""
        
        with patch('builtins.open', mock_open(read_data=file_content)):
            result = validator._validate_environment_setup_files()
        
        assert result['passed'] is True
        assert 'Environment setup files validated' in result['message']
    
    def test_validate_environment_setup_files_missing_file(self, validator):
        """Test environment files validation when file is missing"""
        
        # Mock first file missing
        mock_path = Mock()
        mock_path.exists.return_value = False
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        result = validator._validate_environment_setup_files()
        
        assert result['passed'] is False
        assert 'Environment file environment_gpu.yml not found' in result['error']
    
    def test_validate_environment_setup_files_invalid_structure(self, validator):
        """Test environment files validation with invalid structure"""
        
        # Mock file exists but has invalid content
        mock_path = Mock()
        mock_path.exists.return_value = True
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        # Mock file content missing required sections
        file_content = """
name: test_env
# Missing channels and dependencies sections
"""
        
        with patch('builtins.open', mock_open(read_data=file_content)):
            result = validator._validate_environment_setup_files()
        
        assert result['passed'] is False
        assert 'missing required section: channels:' in result['error']
    
    def test_validate_phase1_integration_success(self, validator):
        """Test successful Phase 1 integration validation"""
        
        # Mock core_data_structures.py exists
        mock_path = Mock()
        mock_path.exists.return_value = True
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        # Mock successful module import with required Phase 1 classes
        mock_module = Mock()
        mock_module.DiskCacheManager = Mock()
        mock_module.UltraSimpleDiskCacheManager = Mock()
        mock_module.ArrayCacheSignatureGenerator = Mock()
        mock_module.StandardParameterExtractor = Mock()
        
        with patch('importlib.util.spec_from_file_location') as mock_spec_from_file:
            with patch('importlib.util.module_from_spec') as mock_module_from_spec:
                mock_spec = Mock()
                mock_spec.loader.exec_module = Mock()
                mock_spec_from_file.return_value = mock_spec
                mock_module_from_spec.return_value = mock_module
                
                result = validator._validate_phase1_integration()
        
        assert result['passed'] is True
        assert 'Phase 1 integration validated' in result['message']
    
    def test_validate_phase1_integration_file_missing(self, validator):
        """Test Phase 1 integration validation when core file is missing"""
        
        # Mock core_data_structures.py does not exist
        mock_path = Mock()
        mock_path.exists.return_value = False
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        result = validator._validate_phase1_integration()
        
        assert result['passed'] is False
        assert 'core_data_structures.py not found' in result['error']
    
    def test_validate_basic_gpu_infrastructure_success(self, validator):
        """Test successful basic GPU infrastructure validation"""
        
        with patch('sys.path'):
            # Mock successful GPOrganizer import and instantiation
            mock_gp_organizer_class = Mock()
            mock_gp_organizer_instance = Mock()
            mock_gp_organizer_instance.use_gpu = True
            mock_gp_organizer_instance.array_module = Mock()
            mock_gp_organizer_instance.disk_cache_manager = Mock()
            mock_gp_organizer_instance.gpu_config = Mock()
            mock_gp_organizer_instance.get_phase_2_1_1_status.return_value = {
                'gpu_infrastructure': {'use_gpu': True}
            }
            
            mock_gp_organizer_class.return_value = mock_gp_organizer_instance
            
            mock_gpu_config_class = Mock()
            
            with patch.dict('sys.modules', {
                'optimization.gp_organizer': Mock(
                    GPOrganizer=mock_gp_organizer_class,
                    GPUProcessingConfig=mock_gpu_config_class
                )
            }):
                result = validator._validate_basic_gpu_infrastructure()
        
        assert result['passed'] is True
        assert 'Basic GPU infrastructure validated' in result['message']
    
    def test_validate_basic_gpu_infrastructure_import_failure(self, validator):
        """Test GPU infrastructure validation when import fails"""
        
        with patch('sys.path'):
            # Mock import failure
            with patch.dict('sys.modules', {}, clear=True):
                with patch('importlib.import_module', side_effect=ImportError("Module not found")):
                    result = validator._validate_basic_gpu_infrastructure()
        
        assert result['passed'] is False
        assert 'GPU infrastructure validation failed' in result['error']
    
    def test_validate_testing_framework_success(self, validator):
        """Test successful testing framework validation"""
        
        # Mock test directory exists
        mock_test_dir = Mock()
        mock_test_dir.exists.return_value = True
        validator.project_root.__truediv__ = Mock(return_value=mock_test_dir)
        
        # Mock required test files exist
        def mock_test_file_exists(test_file):
            return str(test_file).endswith(('.py',))
        
        mock_test_file1 = Mock()
        mock_test_file1.exists.return_value = True
        mock_test_file2 = Mock()
        mock_test_file2.exists.return_value = True
        
        mock_test_dir.__truediv__ = Mock(side_effect=[mock_test_file1, mock_test_file2])
        
        # Mock successful pytest collection
        mock_result = Mock()
        mock_result.returncode = 0
        
        with patch('subprocess.run', return_value=mock_result):
            result = validator._validate_testing_framework()
        
        assert result['passed'] is True
        assert 'Phase 2.1.1 testing framework validated' in result['message']
    
    def test_validate_testing_framework_directory_missing(self, validator):
        """Test testing framework validation when directory is missing"""
        
        # Mock test directory does not exist
        mock_test_dir = Mock()
        mock_test_dir.exists.return_value = False
        validator.project_root.__truediv__ = Mock(return_value=mock_test_dir)
        
        result = validator._validate_testing_framework()
        
        assert result['passed'] is False
        assert 'Phase 2.1.1 test directory not found' in result['error']
    
    def test_validate_testing_framework_test_file_missing(self, validator):
        """Test testing framework validation when test file is missing"""
        
        # Mock test directory exists
        mock_test_dir = Mock()
        mock_test_dir.exists.return_value = True
        validator.project_root.__truediv__ = Mock(return_value=mock_test_dir)
        
        # Mock first test file missing
        mock_test_file = Mock()
        mock_test_file.exists.return_value = False
        mock_test_dir.__truediv__ = Mock(return_value=mock_test_file)
        
        result = validator._validate_testing_framework()
        
        assert result['passed'] is False
        assert 'Required test file test_gpu_infrastructure.py not found' in result['error']
    
    def test_validate_development_environment_success(self, validator):
        """Test successful development environment validation"""
        
        # Mock environment files exist
        mock_path = Mock()
        mock_path.exists.return_value = True
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        # Mock successful conda validation
        mock_result = Mock()
        mock_result.returncode = 0
        
        with patch('subprocess.run', return_value=mock_result):
            result = validator._validate_development_environment()
        
        assert result['passed'] is True
        assert 'Development environment validated' in result['message']
    
    def test_validate_development_environment_conda_missing(self, validator):
        """Test development environment validation when conda is missing"""
        
        # Mock environment file exists
        mock_path = Mock()
        validator.project_root.__truediv__ = Mock(return_value=mock_path)
        
        # Mock conda command not found
        with patch('subprocess.run', side_effect=FileNotFoundError()):
            result = validator._validate_development_environment()
        
        assert result['passed'] is False
        assert 'Conda not found in PATH' in result['error']
    
    def test_validate_all_prerequisites_success(self, validator):
        """Test successful complete prerequisites validation"""
        
        # Mock all individual validations to pass
        validator._validate_gp_organizer_base_class = Mock(return_value={'passed': True, 'message': 'OK'})
        validator._validate_environment_setup_files = Mock(return_value={'passed': True, 'message': 'OK'})
        validator._validate_phase1_integration = Mock(return_value={'passed': True, 'message': 'OK'})
        validator._validate_basic_gpu_infrastructure = Mock(return_value={'passed': True, 'message': 'OK'})
        validator._validate_testing_framework = Mock(return_value={'passed': True, 'message': 'OK'})
        validator._validate_development_environment = Mock(return_value={'passed': True, 'message': 'OK'})
        
        result = validator.validate_all_prerequisites()
        
        # All validations should pass
        for validation_result in result.values():
            assert validation_result['passed'] is True
        
        # Should not raise exception
        assert len(result) == 6
    
    def test_validate_all_prerequisites_failure(self, validator):
        """Test complete prerequisites validation with failures"""
        
        # Mock some validations to fail
        validator._validate_gp_organizer_base_class = Mock(return_value={
            'passed': False, 
            'error': 'GPOrganizer missing',
            'action': 'Fix GPOrganizer'
        })
        validator._validate_environment_setup_files = Mock(return_value={'passed': True, 'message': 'OK'})
        validator._validate_phase1_integration = Mock(return_value={
            'passed': False,
            'error': 'Phase 1 missing', 
            'action': 'Fix Phase 1'
        })
        validator._validate_basic_gpu_infrastructure = Mock(return_value={'passed': True, 'message': 'OK'})
        validator._validate_testing_framework = Mock(return_value={'passed': True, 'message': 'OK'})
        validator._validate_development_environment = Mock(return_value={'passed': True, 'message': 'OK'})
        
        # Should raise RuntimeError due to failed validations
        with pytest.raises(RuntimeError, match="Phase 2.1.1 prerequisites not met"):
            validator.validate_all_prerequisites()


class TestValidatePhase211Prerequisites:
    """Test convenience function for prerequisites validation"""
    
    @patch('optimization.phase_validation.Phase211PrerequisitesValidator')
    def test_validate_phase_211_prerequisites_success(self, mock_validator_class):
        """Test successful prerequisites validation through convenience function"""
        
        # Mock validator instance
        mock_validator = Mock()
        mock_validator.validate_all_prerequisites.return_value = {'all': 'passed'}
        mock_validator_class.return_value = mock_validator
        
        # Should return True on success
        result = validate_phase_211_prerequisites()
        assert result is True
        
        # Verify validator was created with project root
        mock_validator_class.assert_called_once()
        mock_validator.validate_all_prerequisites.assert_called_once()
    
    @patch('optimization.phase_validation.Phase211PrerequisitesValidator')
    def test_validate_phase_211_prerequisites_failure(self, mock_validator_class):
        """Test failed prerequisites validation through convenience function"""
        
        # Mock validator instance that raises error
        mock_validator = Mock()
        mock_validator.validate_all_prerequisites.side_effect = RuntimeError("Prerequisites failed")
        mock_validator_class.return_value = mock_validator
        
        # Should raise RuntimeError on failure
        with pytest.raises(RuntimeError, match="Prerequisites failed"):
            validate_phase_211_prerequisites()
    
    def test_project_root_detection(self):
        """Test that project root is correctly detected from file location"""
        
        # The convenience function should detect project root from __file__ location
        with patch('pathlib.Path') as mock_path:
            mock_path_instance = Mock()
            mock_path_instance.parent.parent.parent.parent.parent = "/detected/project/root"
            mock_path.return_value = mock_path_instance
            
            with patch('optimization.phase_validation.Phase211PrerequisitesValidator') as mock_validator_class:
                mock_validator = Mock()
                mock_validator.validate_all_prerequisites.return_value = {}
                mock_validator_class.return_value = mock_validator
                
                validate_phase_211_prerequisites()
                
                # Verify project root detection logic
                mock_path.assert_called_once()
                mock_validator_class.assert_called_once()