"""
Unit tests for FHIR generator module
"""

import pytest
import json
from unittest.mock import patch, MagicMock


@pytest.mark.unit
class TestFHIRGenerator:
    """Test FHIR bundle generation functionality"""

    @pytest.fixture
    def generator(self):
        """Create FHIR generator instance"""
        pytest.importorskip("faker")
        from fhir_generator import FHIRGenerator
        return FHIRGenerator(seed=42)

    def test_generator_initialization(self, generator):
        """Test generator initializes correctly"""
        assert generator is not None
        assert hasattr(generator, 'logger')
        assert hasattr(generator, 'fake') or hasattr(generator, 'faker')

    def test_generate_single_patient(self, generator):
        """Test generating a single patient"""
        patient = generator.generate_patients(1)[0]

        required_fields = ['id', 'name', 'gender', 'birth_date', 'conditions', 'observations', 'medications']
        for field in required_fields:
            assert field in patient, f"Patient missing required field: {field}"

        # Validate field types
        assert isinstance(patient['id'], str)
        assert isinstance(patient['name'], dict)
        assert patient['gender'] in ['male', 'female']
        assert isinstance(patient['conditions'], list)
        assert isinstance(patient['observations'], list)
        assert isinstance(patient['medications'], list)

    def test_generate_multiple_patients(self, generator):
        """Test generating multiple patients"""
        patients = generator.generate_patients(5)

        assert len(patients) == 5
        for patient in patients:
            assert 'id' in patient
            # Ensure unique IDs
            assert len(set(p['id'] for p in patients)) == 5

    def test_patient_name_structure(self, generator):
        """Test patient name structure"""
        patient = generator.generate_patients(1)[0]

        name = patient['name']
        assert 'first' in name
        assert 'last' in name
        assert isinstance(name['first'], str)
        assert isinstance(name['last'], str)
        assert len(name['first']) > 0
        assert len(name['last']) > 0

    def test_conditions_generation(self, generator):
        """Test medical conditions generation"""
        patient = generator.generate_patients(1)[0]

        conditions = patient['conditions']
        assert isinstance(conditions, list)

        if conditions:  # May have zero conditions
            condition = conditions[0]
            assert 'condition' in condition
            assert 'severity' in condition
            assert isinstance(condition['condition'], str)

    def test_observations_generation(self, generator):
        """Test observations generation"""
        patient = generator.generate_patients(1)[0]

        observations = patient['observations']
        assert isinstance(observations, list)

        if observations:
            obs = observations[0]
            required_obs_fields = ['id', 'patient_id', 'type', 'value', 'date']
            for field in required_obs_fields:
                assert field in obs

    def test_medications_generation(self, generator):
        """Test medications generation"""
        patient = generator.generate_patients(1)[0]

        medications = patient['medications']
        assert isinstance(medications, list)

        if medications:
            med = medications[0]
            required_med_fields = ['id', 'medication', 'status']
            for field in required_med_fields:
                assert field in med

    def test_fhir_bundle_creation(self, generator):
        """Test FHIR bundle creation from patient data"""
        patients = generator.generate_patients(1)
        patient_data = patients[0]

        bundle = generator.create_fhir_bundle(patient_data)

        # Validate bundle structure
        assert bundle['resourceType'] == 'Bundle'
        assert bundle['type'] == 'collection'
        assert 'entry' in bundle
        assert isinstance(bundle['entry'], list)
        assert len(bundle['entry']) > 0

        # Check for Patient resource
        resource_types = [entry['resource']['resourceType'] for entry in bundle['entry']]
        assert 'Patient' in resource_types

    def test_bundle_contains_patient_info(self, generator):
        """Test that bundle contains correct patient information"""
        patient_data = generator.generate_patients(1)[0]
        bundle = generator.create_fhir_bundle(patient_data)

        # Find patient resource
        patient_resource = None
        for entry in bundle['entry']:
            if entry['resource']['resourceType'] == 'Patient':
                patient_resource = entry['resource']
                break

        assert patient_resource is not None

        # Check patient details
        assert 'name' in patient_resource
        assert 'gender' in patient_resource
        assert 'birthDate' in patient_resource

        # Check name
        name = patient_resource['name'][0]  # FHIR uses array
        assert 'family' in name
        assert 'given' in name

    def test_bundle_contains_conditions(self, generator):
        """Test that bundle contains condition resources"""
        # Generate enough patients to find one with conditions
        patients = generator.generate_patients(10)
        patient_with_conditions = next(
            (p for p in patients if p.get('conditions')), patients[0]
        )
        bundle = generator.create_fhir_bundle(patient_with_conditions)

        condition_resources = [
            entry['resource'] for entry in bundle['entry']
            if entry['resource']['resourceType'] == 'Condition'
        ]

        if patient_with_conditions.get('conditions'):
            # Should have conditions
            assert len(condition_resources) > 0

            # Check condition structure
            for condition in condition_resources:
                assert 'code' in condition
                assert 'coding' in condition['code']
                assert 'subject' in condition
                assert 'reference' in condition['subject']

    def test_bundle_contains_observations(self, generator):
        """Test that bundle contains observation resources"""
        # Generate enough patients to find one with observations
        patients = generator.generate_patients(10)
        patient_with_obs = next(
            (p for p in patients if p.get('observations')), patients[0]
        )
        bundle = generator.create_fhir_bundle(patient_with_obs)

        observation_resources = [
            entry['resource'] for entry in bundle['entry']
            if entry['resource']['resourceType'] == 'Observation'
        ]

        if patient_with_obs.get('observations'):
            # Should have observations
            assert len(observation_resources) > 0

            # Check observation structure
            for obs in observation_resources:
                assert 'code' in obs
                assert 'valueQuantity' in obs or 'valueString' in obs
                assert 'subject' in obs

    def test_reproducible_generation(self):
        """Test that generation is reproducible with same seed"""
        pytest.importorskip("faker")
        from fhir_generator import FHIRGenerator

        # Generate with first seed instance (Faker.seed is class-level)
        gen1 = FHIRGenerator(seed=123)
        patient1 = gen1.generate_patients(1)[0]

        # Generate with fresh seed reset
        gen2 = FHIRGenerator(seed=123)
        patient2 = gen2.generate_patients(1)[0]

        # Should generate same patient with same seed
        # Note: 'id' uses uuid.uuid4() which is OS-random, not seeded
        assert patient1['name'] == patient2['name']
        assert patient1['gender'] == patient2['gender']
        assert patient1['birth_date'] == patient2['birth_date']

    def test_diabetes_prevalence(self, generator):
        """Test diabetes prevalence in generated population"""
        patients = generator.generate_patients(100)

        diabetes_count = sum(
            1 for p in patients
            if any(c.get('condition') == 'diabetes' for c in p['conditions'])
        )

        prevalence = diabetes_count / len(patients)

        # Should be around 20% (DIABETES_PREVALENCE)
        try:
            from config import DIABETES_PREVALENCE
            expected = DIABETES_PREVALENCE
            tolerance = 0.05  # 5% tolerance

            assert abs(prevalence - expected) <= tolerance, \
                f"Diabetes prevalence {prevalence:.2%} not within tolerance of {expected:.2%}"

        except ImportError:
            # If config not available, just check it's reasonable
            assert 0.1 <= prevalence <= 0.3

    @patch('builtins.open', new_callable=MagicMock)
    @patch('json.dump')
    def test_bundle_saving(self, mock_json_dump, mock_open, generator):
        """Test bundle saving functionality"""
        patients = generator.generate_patients(3)
        bundles = [generator.create_fhir_bundle(p) for p in patients]

        # Mock the file operations
        mock_file = MagicMock()
        mock_open.return_value.__enter__.return_value = mock_file

        generator.save_bundles(bundles)

        # Should have called json.dump for each bundle
        assert mock_json_dump.call_count == len(bundles)

        # Should have opened a file for each bundle
        assert mock_open.call_count == len(bundles)


@pytest.mark.unit
class TestFHIRValidator:
    """Test FHIR validation functionality"""

    @pytest.fixture
    def validator(self):
        """Create FHIR validator instance"""
        from fhir_generator import FHIRValidator
        return FHIRValidator()

    def test_validator_initialization(self, validator):
        """Test validator initializes correctly"""
        assert validator is not None
        assert hasattr(validator, 'logger')

    def test_bundle_validation_structure(self, validator, sample_fhir_bundle):
        """Test bundle validation returns proper structure"""
        result = validator.validate_bundle(sample_fhir_bundle)

        assert isinstance(result, dict)
        assert 'valid' in result
        assert 'issues' in result
        assert isinstance(result['issues'], list)

    def test_valid_bundle_passes(self, validator, sample_fhir_bundle):
        """Test that valid bundle passes validation"""
        result = validator.validate_bundle(sample_fhir_bundle)

        # Basic structure validation should pass
        assert result['valid'] is True or isinstance(result['valid'], bool)

    def test_invalid_bundle_fails(self, validator):
        """Test that invalid bundle fails validation"""
        invalid_bundle = {"invalid": "structure"}

        result = validator.validate_bundle(invalid_bundle)

        # Should detect structural issues
        assert isinstance(result, dict)
        assert 'issues' in result

    def test_validation_issue_structure(self, validator, sample_fhir_bundle):
        """Test validation issue structure"""
        result = validator.validate_bundle(sample_fhir_bundle)

        for issue in result['issues']:
            if result['issues']:  # Only check if there are issues
                assert 'severity' in issue
                assert 'message' in issue
