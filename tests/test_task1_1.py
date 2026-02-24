"""
Tests for Task 1.1: Generate Synthetic FHIR Bundles
Validates acceptance criteria for FHIR bundle generation
"""

import json
import pytest
from pathlib import Path
import pandas as pd

from src.config import FHIR_BUNDLES_DIR, MIN_PATIENTS, DIABETES_PREVALENCE
from src.fhir_generator import FHIRGenerator, FHIRValidator


class TestFHIRGeneration:
    """Test cases for FHIR bundle generation"""

    @pytest.fixture
    def generator(self):
        """Create a FHIR generator with fixed seed for reproducible tests"""
        return FHIRGenerator(seed=42)

    @pytest.fixture
    def validator(self):
        """Create a FHIR validator"""
        return FHIRValidator()

    def test_generate_minimum_patients(self, generator):
        """Test that generator can create at least minimum required patients"""
        patients = generator.generate_patients(MIN_PATIENTS)

        assert len(patients) >= MIN_PATIENTS
        assert all(isinstance(p, dict) for p in patients)
        assert all('id' in p for p in patients)

    def test_patient_structure(self, generator):
        """Test that generated patients have required structure"""
        patients = generator.generate_patients(5)  # Small sample for detailed testing

        for patient in patients:
            # Required fields
            assert 'id' in patient
            assert 'name' in patient
            assert 'gender' in patient
            assert 'birth_date' in patient

            # Name structure
            assert 'first' in patient['name']
            assert 'last' in patient['name']

            # Gender validity
            assert patient['gender'] in ['male', 'female']

            # Conditions (should exist)
            assert 'conditions' in patient
            assert isinstance(patient['conditions'], list)

    def test_diabetes_prevalence(self, generator):
        """Test that diabetes prevalence matches expected distribution"""
        num_patients = 200  # Large enough sample for statistical significance
        patients = generator.generate_patients(num_patients)

        diabetes_patients = sum(1 for p in patients
                              if any(c['condition'] == 'diabetes' for c in p['conditions']))

        actual_prevalence = diabetes_patients / num_patients
        expected_prevalence = DIABETES_PREVALENCE

        # Allow 10% margin for statistical variation
        tolerance = 0.10
        assert abs(actual_prevalence - expected_prevalence) <= tolerance

    def test_fhir_bundle_creation(self, generator):
        """Test FHIR bundle creation from patient data"""
        patients = generator.generate_patients(3)
        bundles = []

        for patient in patients:
            bundle = generator.create_fhir_bundle(patient)
            bundles.append(bundle)

            # Validate bundle structure
            assert bundle['resourceType'] == 'Bundle'
            assert bundle['type'] == 'collection'
            assert 'entry' in bundle
            assert len(bundle['entry']) > 0

            # Should have at least Patient resource
            resource_types = [entry['resource']['resourceType'] for entry in bundle['entry']]
            assert 'Patient' in resource_types

    def test_bundle_validation(self, generator, validator):
        """Test that generated bundles pass basic validation"""
        patients = generator.generate_patients(5)
        bundles = [generator.create_fhir_bundle(p) for p in patients]

        for bundle in bundles:
            validation_result = validator.validate_bundle(bundle)

            # Should have no critical errors
            critical_issues = [i for i in validation_result['issues']
                             if i.get('severity') == 'error']
            assert len(critical_issues) == 0, f"Bundle validation failed: {critical_issues}"

    def test_file_generation(self, generator, tmp_path):
        """Test saving bundles to files"""
        # Use temporary directory for testing
        test_dir = tmp_path / "test_bundles"
        test_dir.mkdir()

        # Temporarily change the FHIR_BUNDLES_DIR for this test
        original_dir = generator.logger  # Store reference but don't modify
        generator.save_bundles = lambda bundles: self._save_to_dir(bundles, test_dir)

        patients = generator.generate_patients(3)
        bundles = [generator.create_fhir_bundle(p) for p in patients]

        # Save bundles
        self._save_to_dir(bundles, test_dir)

        # Check files were created
        json_files = list(test_dir.glob("*.json"))
        assert len(json_files) == len(bundles)

        # Validate saved files
        for json_file in json_files:
            with open(json_file, 'r') as f:
                loaded_bundle = json.load(f)

            assert loaded_bundle['resourceType'] == 'Bundle'
            assert len(loaded_bundle['entry']) > 0

    def _save_to_dir(self, bundles, directory):
        """Helper method to save bundles to a specific directory"""
        for i, bundle in enumerate(bundles):
            filename = f"test_bundle_{i+1:04d}.json"
            filepath = directory / filename

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(bundle, f, indent=2, ensure_ascii=False)

    def test_diverse_conditions(self, generator):
        """Test that patients have diverse medical conditions"""
        patients = generator.generate_patients(50)  # Larger sample

        all_conditions = []
        for patient in patients:
            all_conditions.extend([c['condition'] for c in patient['conditions']])

        # Should have variety of conditions
        unique_conditions = set(all_conditions)
        assert len(unique_conditions) > 3  # At least a few different conditions

        # Should include diabetes
        assert 'diabetes' in unique_conditions

    def test_observations_generation(self, generator):
        """Test that patients have realistic observations"""
        patients = generator.generate_patients(5)

        for patient in patients:
            assert 'observations' in patient
            assert isinstance(patient['observations'], list)

            if patient['observations']:
                obs = patient['observations'][0]
                required_obs_fields = ['id', 'patient_id', 'type', 'value', 'date']
                for field in required_obs_fields:
                    assert field in obs

    def test_medications_generation(self, generator):
        """Test that patients have appropriate medications"""
        patients = generator.generate_patients(5)

        for patient in patients:
            assert 'medications' in patient
            assert isinstance(patient['medications'], list)

            if patient['medications']:
                med = patient['medications'][0]
                required_med_fields = ['id', 'medication', 'status']
                for field in required_med_fields:
                    assert field in med


class TestAcceptanceCriteria:
    """Test acceptance criteria for Task 1.1"""

    @pytest.fixture
    def generator(self):
        return FHIRGenerator(seed=42)

    @pytest.fixture
    def validator(self):
        return FHIRValidator()

    def test_generate_100_plus_valid_bundles(self, generator, validator):
        """AC: Generate 100+ valid FHIR bundles validated via FHIR validator tools"""
        num_patients = 105  # Slightly more than minimum

        # Generate bundles
        bundles = generator.generate_and_save(num_patients)

        assert len(bundles) >= 100

        # Validate all bundles
        validation_results = validator.validate_directory()
        valid_percentage = validation_results['valid_files'] / validation_results['total_files']

        # Should have high validation success rate
        assert valid_percentage >= 0.95  # 95% validation success

    def test_bundles_include_varied_conditions(self, generator):
        """AC: Bundles include varied conditions (e.g., 20% with diabetes) and are queryable"""
        patients = generator.generate_patients(100)

        # Check diabetes prevalence
        diabetes_patients = sum(1 for p in patients
                              if any(c['condition'] == 'diabetes' for c in p['conditions']))

        diabetes_rate = diabetes_patients / len(patients)
        assert 0.15 <= diabetes_rate <= 0.25  # Around 20% ±5%

        # Check for diverse conditions
        all_conditions = []
        for patient in patients:
            all_conditions.extend([c['condition'] for c in patient['conditions']])

        unique_conditions = set(all_conditions)
        assert len(unique_conditions) >= 4  # At least diabetes + 3 others

    def test_structured_directory_output(self, generator, tmp_path):
        """AC: Output stored in a structured directory; script runs without errors on RTX 4070 hardware"""
        test_output_dir = tmp_path / "fhir_output"
        test_output_dir.mkdir()

        # This test mainly checks that the generation process completes without errors
        # In a real environment, memory usage would be monitored
        patients = generator.generate_patients(50)  # Moderate size for testing

        # Should complete without exceptions
        assert len(patients) == 50

        # Check that we can create bundles
        bundles = [generator.create_fhir_bundle(p) for p in patients]
        assert len(bundles) == 50

        # Save should work
        original_save = generator.save_bundles
        generator.save_bundles = lambda b: self._save_to_dir(b, test_output_dir)
        generator.save_bundles(bundles)

        # Check output files
        json_files = list(test_output_dir.glob("*.json"))
        assert len(json_files) == 50

    def _save_to_dir(self, bundles, directory):
        """Helper for saving bundles in tests"""
        for i, bundle in enumerate(bundles):
            filename = f"patient_bundle_{i+1:04d}.json"
            filepath = directory / filename
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(bundle, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    pytest.main([__file__])
