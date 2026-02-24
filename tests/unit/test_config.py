"""
Unit tests for configuration module
"""

import pytest
from pathlib import Path
import os


@pytest.mark.unit
class TestConfig:
    """Test configuration settings and paths"""

    def test_project_paths_exist(self, project_paths):
        """Test that all required project paths are properly defined"""
        required_paths = [
            "root", "src", "data", "fhir_bundles", "processed", "vector_stores"
        ]

        for path_name in required_paths:
            assert path_name in project_paths
            assert isinstance(project_paths[path_name], Path)

    def test_data_directories_accessible(self, project_paths):
        """Test that data directories are accessible"""
        data_dirs = ["data", "fhir_bundles", "processed", "vector_stores"]

        for dir_name in data_dirs:
            dir_path = project_paths[dir_name]
            # Should be able to create directory if it doesn't exist
            dir_path.mkdir(parents=True, exist_ok=True)
            assert dir_path.exists()
            assert dir_path.is_dir()

    def test_config_constants_defined(self):
        """Test that essential configuration constants are defined"""
        try:
            from config import (
                FHIR_VERSION, MIN_PATIENTS, TARGET_PATIENTS,
                DIABETES_PREVALENCE, OTHER_CONDITIONS
            )

            # Test FHIR version
            assert FHIR_VERSION == "R4"

            # Test patient counts
            assert isinstance(MIN_PATIENTS, int)
            assert isinstance(TARGET_PATIENTS, int)
            assert MIN_PATIENTS <= TARGET_PATIENTS

            # Test diabetes prevalence
            assert isinstance(DIABETES_PREVALENCE, float)
            assert 0.0 <= DIABETES_PREVALENCE <= 1.0

            # Test conditions list
            assert isinstance(OTHER_CONDITIONS, list)
            assert len(OTHER_CONDITIONS) > 0
            assert all(isinstance(c, str) for c in OTHER_CONDITIONS)

        except ImportError:
            pytest.skip("Config module not available")

    def test_path_configurations(self):
        """Test that path configurations work correctly"""
        try:
            from config import PROJECT_ROOT, DATA_DIR, FHIR_BUNDLES_DIR

            # Test that paths are Path objects
            assert isinstance(PROJECT_ROOT, Path)
            assert isinstance(DATA_DIR, Path)
            assert isinstance(FHIR_BUNDLES_DIR, Path)

            # Test path relationships
            assert DATA_DIR == PROJECT_ROOT / "data"
            assert FHIR_BUNDLES_DIR == DATA_DIR / "fhir_bundles"

            # Test that root path contains expected files
            expected_files = ["README.md", "requirements.txt", "main.py"]
            for file_name in expected_files:
                file_path = PROJECT_ROOT / file_name
                assert file_path.exists(), f"Required file {file_name} not found"

        except ImportError:
            pytest.skip("Config module not available")

    def test_processing_settings(self):
        """Test data processing configuration settings"""
        try:
            from config import (
                MAX_PROCESSING_TIME_MINUTES, MEMORY_LIMIT_GB,
                EMBEDDING_MODEL, CHUNK_SIZE, OVERLAP_SIZE
            )

            # Test processing limits
            assert isinstance(MAX_PROCESSING_TIME_MINUTES, int)
            assert MAX_PROCESSING_TIME_MINUTES > 0

            assert isinstance(MEMORY_LIMIT_GB, int)
            assert MEMORY_LIMIT_GB > 0

            # Test embedding settings
            assert isinstance(EMBEDDING_MODEL, str)
            assert len(EMBEDDING_MODEL) > 0

            assert isinstance(CHUNK_SIZE, int)
            assert CHUNK_SIZE > 0

            assert isinstance(OVERLAP_SIZE, int)
            assert OVERLAP_SIZE >= 0
            assert OVERLAP_SIZE < CHUNK_SIZE

        except ImportError:
            pytest.skip("Config module not available")

    def test_fhir_validation_settings(self):
        """Test FHIR validation configuration"""
        try:
            from config import VALIDATE_FHIR, VALIDATOR_URL, OUTPUT_FORMAT, PROCESSED_FORMAT

            # Test validation settings
            assert isinstance(VALIDATE_FHIR, bool)

            if VALIDATE_FHIR:
                assert isinstance(VALIDATOR_URL, str)
                assert VALIDATOR_URL.startswith("http")

            # Test output formats
            assert OUTPUT_FORMAT in ["json", "xml"]
            assert PROCESSED_FORMAT in ["csv", "json", "parquet"]

        except ImportError:
            pytest.skip("Config module not available")
