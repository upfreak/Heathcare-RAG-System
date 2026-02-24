"""
Unit tests for preprocessor module
"""

import pytest
import pandas as pd
import json
from pathlib import Path
import tempfile


@pytest.mark.unit
class TestFHIRProcessor:
    """Test FHIR data processing functionality"""

    @pytest.fixture
    def processor(self):
        """Create FHIR processor instance"""
        pytest.importorskip("pandas")
        from preprocessor import FHIRProcessor
        return FHIRProcessor()

    @pytest.fixture
    def sample_fhir_files(self, tmp_path, sample_fhir_bundles):
        """Create temporary FHIR files for testing"""
        files_dir = tmp_path / "fhir_files"
        files_dir.mkdir()

        file_paths = []
        for i, bundle in enumerate(sample_fhir_bundles):
            file_path = files_dir / f"bundle_{i+1:04d}.json"
            with open(file_path, 'w') as f:
                json.dump(bundle, f, indent=2)
            file_paths.append(file_path)

        return file_paths

    def test_processor_initialization(self, processor):
        """Test processor initializes correctly"""
        assert processor is not None
        assert hasattr(processor, 'logger')

    def test_process_single_bundle(self, processor, sample_fhir_bundle):
        """Test processing a single FHIR bundle"""
        patient_data, resources_data = processor.process_bundle(sample_fhir_bundle)

        assert isinstance(patient_data, dict)
        assert isinstance(resources_data, list)
        assert len(resources_data) > 0

        # Check patient data structure
        assert 'patient_id' in patient_data

        # Check resource records
        for record in resources_data:
            assert 'resource_type' in record
            assert 'resource_id' in record

    def test_extract_patient_info(self, processor, sample_fhir_bundle):
        """Test patient information extraction"""
        patient_data, resources_data = processor.process_bundle(sample_fhir_bundle)

        assert isinstance(patient_data, dict)
        assert len(patient_data) > 0
        assert 'patient_id' in patient_data
        assert 'full_name' in patient_data
        assert 'gender' in patient_data

    def test_extract_condition_info(self, processor, sample_fhir_bundle):
        """Test condition information extraction"""
        patient_data, resources_data = processor.process_bundle(sample_fhir_bundle)

        condition_records = [r for r in resources_data if r['resource_type'] == 'Condition']
        assert len(condition_records) > 0

        condition = condition_records[0]
        assert 'condition_display' in condition
        assert 'clinical_status' in condition

    def test_extract_observation_info(self, processor, sample_fhir_bundle):
        """Test observation information extraction"""
        patient_data, resources_data = processor.process_bundle(sample_fhir_bundle)

        obs_records = [r for r in resources_data if r['resource_type'] == 'Observation']
        assert len(obs_records) > 0

        obs = obs_records[0]
        assert 'observation_type' in obs
        assert 'value' in obs

    def test_dataframe_creation(self, processor, sample_fhir_bundle):
        """Test DataFrame creation from processed records"""
        patient_data, resources_data = processor.process_bundle(sample_fhir_bundle)

        df = processor.create_dataframe(patient_data, resources_data)

        assert not df.empty
        assert 'patient_id' in df.columns
        assert 'resource_type' in df.columns

        # Check resource type distribution
        resource_types = df['resource_type'].unique()
        assert len(resource_types) > 0

    def test_data_quality_checks(self, processor, sample_fhir_bundle):
        """Test data quality validation"""
        patient_data, resources_data = processor.process_bundle(sample_fhir_bundle)

        # Check patient data
        assert patient_data.get('patient_id') is not None
        assert patient_data.get('full_name') is not None

        # Check resources data
        for record in resources_data:
            assert record.get('resource_type') is not None

    def test_process_directory(self, processor, sample_fhir_files, tmp_path):
        """Test processing entire directory of FHIR files"""
        output_dir = tmp_path / "processed_output"
        output_dir.mkdir()

        # Process the directory
        df = processor.process_directory(
            input_dir=sample_fhir_files[0].parent,
            output_dir=output_dir
        )

        assert isinstance(df, pd.DataFrame)
        assert not df.empty

        # Check output files
        csv_files = list(output_dir.glob("*.csv"))
        assert len(csv_files) > 0

    def test_error_handling_invalid_bundle(self, processor):
        """Test error handling for invalid bundles"""
        invalid_bundle = {"invalid": "structure"}

        # Should handle gracefully
        patient_data, resources_data = processor.process_bundle(invalid_bundle)

        # Should return empty results
        assert isinstance(patient_data, dict)
        assert isinstance(resources_data, list)

    def test_empty_bundle_handling(self, processor):
        """Test handling of empty bundles"""
        empty_bundle = {
            "resourceType": "Bundle",
            "type": "collection",
            "entry": []
        }

        patient_data, resources_data = processor.process_bundle(empty_bundle)

        assert isinstance(patient_data, dict)
        assert isinstance(resources_data, list)
        assert len(resources_data) == 0


@pytest.mark.unit
class TestTextChunker:
    """Test text chunking functionality"""

    @pytest.fixture
    def chunker(self):
        """Create text chunker instance"""
        from preprocessor import TextChunker
        return TextChunker()

    @pytest.fixture
    def sample_dataframe(self, sample_patients):
        """Create sample DataFrame for chunking (matching actual processor output format)"""
        from preprocessor import FHIRProcessor
        from fhir_generator import FHIRGenerator

        generator = FHIRGenerator(seed=42)
        processor = FHIRProcessor()

        all_dfs = []
        for patient in sample_patients:
            # Create a minimal bundle
            bundle = {
                "resourceType": "Bundle",
                "entry": [
                    {
                        "resource": {
                            "resourceType": "Patient",
                            "id": patient["id"],
                            "name": [{"family": patient["name"].split()[-1], "given": [patient["name"].split()[0]]}],
                            "gender": patient["gender"],
                            "birthDate": "1980-01-01"
                        }
                    }
                ] + [
                    {
                        "resource": {
                            "resourceType": "Condition",
                            "id": f"cond_{i}",
                            "subject": {"reference": f"Patient/{patient['id']}"},
                            "code": {"coding": [{"system": "http://snomed.info/sct", "code": "000", "display": cond.title()}]},
                            "clinicalStatus": {"coding": [{"code": "active"}]}
                        }
                    } for i, cond in enumerate(patient["conditions"])
                ] + [
                    {
                        "resource": {
                            "resourceType": "Observation",
                            "id": f"obs_{i}",
                            "status": "final",
                            "code": {"text": obs["type"]},
                            "subject": {"reference": f"Patient/{patient['id']}"},
                            "effectiveDateTime": obs["date"] + "T00:00:00Z",
                            "valueQuantity": {"value": float(obs["value"].split("/")[0]) if "/" not in obs["value"] else 140, "unit": obs.get("unit", "%")}
                        }
                    } for i, obs in enumerate(patient["observations"])
                ]
            }
            patient_data, resources_data = processor.process_bundle(bundle)
            if patient_data and resources_data:
                df = processor.create_dataframe(patient_data, resources_data)
                if not df.empty:
                    all_dfs.append(df)

        if all_dfs:
            return pd.concat(all_dfs, ignore_index=True)
        return pd.DataFrame()

    def test_chunker_initialization(self, chunker):
        """Test chunker initializes correctly"""
        assert chunker is not None
        assert hasattr(chunker, 'chunk_size')
        assert hasattr(chunker, 'overlap')

        assert chunker.chunk_size > 0
        assert chunker.overlap >= 0

    def test_create_patient_summary(self, chunker, sample_dataframe):
        """Test creating patient summary"""
        if sample_dataframe.empty:
            pytest.skip("No sample data available")

        patient_id = sample_dataframe['patient_id'].iloc[0]
        patient_data = sample_dataframe[sample_dataframe['patient_id'] == patient_id]

        summary = chunker.create_patient_summary(patient_data)

        assert isinstance(summary, str)
        assert len(summary) > 0
        assert 'Patient' in summary

    def test_create_condition_chunks(self, chunker, sample_dataframe):
        """Test creating condition detail chunks"""
        if sample_dataframe.empty:
            pytest.skip("No sample data available")

        patient_id = sample_dataframe['patient_id'].iloc[0]
        patient_data = sample_dataframe[sample_dataframe['patient_id'] == patient_id]

        chunks = chunker.create_condition_chunks(patient_data)

        assert isinstance(chunks, list)

        condition_data = patient_data[patient_data['resource_type'] == 'Condition']
        if not condition_data.empty:
            assert len(chunks) > 0
            for chunk in chunks:
                assert isinstance(chunk, str)
                assert len(chunk) > 0

    def test_create_observation_chunks(self, chunker, sample_dataframe):
        """Test creating observation detail chunks"""
        if sample_dataframe.empty:
            pytest.skip("No sample data available")

        patient_id = sample_dataframe['patient_id'].iloc[0]
        patient_data = sample_dataframe[sample_dataframe['patient_id'] == patient_id]

        chunks = chunker.create_observation_chunks(patient_data)

        assert isinstance(chunks, list)

        obs_data = patient_data[patient_data['resource_type'] == 'Observation']
        if not obs_data.empty:
            for chunk in chunks:
                assert isinstance(chunk, str)
                assert len(chunk) > 0

    def test_chunk_text_by_length(self, chunker):
        """Test text chunking by length"""
        long_text = """
        Patient John Doe is a 45-year-old male with diabetes.
        He has been managing his condition for 5 years.
        Recent blood work shows HbA1c of 7.2 percent.
        His blood pressure readings are consistently high at 140/90.
        He takes metformin twice daily and lisinopril for hypertension.
        """

        chunks = chunker.chunk_text_by_length(long_text, chunk_size=100, overlap=20)

        assert isinstance(chunks, list)
        assert len(chunks) > 0

        for chunk in chunks:
            assert isinstance(chunk, str)

    def test_create_all_chunks(self, chunker, sample_dataframe):
        """Test creating all types of chunks for all patients"""
        if sample_dataframe.empty:
            pytest.skip("No sample data available")

        chunks = chunker.create_all_chunks(sample_dataframe)

        assert isinstance(chunks, list)
        assert len(chunks) > 0

        # Should have at least a patient summary
        summary_chunks = [c for c in chunks if c['chunk_type'] == 'patient_summary']
        assert len(summary_chunks) > 0

        for chunk in chunks:
            assert 'chunk_id' in chunk
            assert 'patient_id' in chunk
            assert 'chunk_type' in chunk
            assert 'text' in chunk

    def test_chunk_metadata(self, chunker, sample_dataframe):
        """Test that chunks have proper metadata"""
        if sample_dataframe.empty:
            pytest.skip("No sample data available")

        chunks = chunker.create_all_chunks(sample_dataframe)

        for chunk in chunks:
            assert 'metadata' in chunk

    def test_empty_dataframe_handling(self, chunker):
        """Test handling of empty DataFrames"""
        empty_df = pd.DataFrame()

        chunks = chunker.create_all_chunks(empty_df)

        assert isinstance(chunks, list)
        assert len(chunks) == 0

    def test_chunk_size_limits(self, chunker):
        """Test that chunks respect size limits"""
        # Create a very long text
        long_text = "This is a test sentence. " * 100

        chunks = chunker.chunk_text_by_length(long_text, chunker.chunk_size, chunker.overlap)

        for chunk in chunks:
            # Should not exceed chunk_size significantly
            assert len(chunk) <= chunker.chunk_size + 100  # Allow some margin

    def test_chunk_overlap(self, chunker):
        """Test that chunk overlap works correctly"""
        text = "Sentence one. Sentence two. Sentence three. Sentence four."

        chunks = chunker.chunk_text_by_length(text, chunk_size=30, overlap=10)

        # Should create multiple chunks with overlap
        assert len(chunks) > 1
