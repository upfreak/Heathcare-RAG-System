"""
Tests for Task 1.2: Preprocess FHIR Data for RAG
Validates acceptance criteria for data preprocessing
"""

import json
import pytest
import pandas as pd
from pathlib import Path
import time

from src.config import PROCESSED_DATA_DIR, MIN_PATIENTS, MAX_PROCESSING_TIME_MINUTES
from src.preprocessor import FHIRProcessor, TextChunker
from src.fhir_generator import FHIRGenerator


class TestFHIRProcessing:
    """Test cases for FHIR data processing"""

    @pytest.fixture
    def sample_bundles(self, tmp_path):
        """Create sample FHIR bundles for testing"""
        generator = FHIRGenerator(seed=42)

        # Generate small set of test bundles
        patients = generator.generate_patients(5)
        bundles = [generator.create_fhir_bundle(p) for p in patients]

        # Save to temporary directory
        bundle_dir = tmp_path / "test_bundles"
        bundle_dir.mkdir()

        for i, bundle in enumerate(bundles):
            filename = f"patient_bundle_{i+1:04d}.json"
            filepath = bundle_dir / filename
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(bundle, f, indent=2, ensure_ascii=False)

        return bundle_dir

    @pytest.fixture
    def processor(self):
        """Create a FHIR processor"""
        return FHIRProcessor()

    @pytest.fixture
    def chunker(self):
        """Create a text chunker"""
        return TextChunker()

    def test_process_single_bundle(self, processor):
        """Test processing a single FHIR bundle"""
        generator = FHIRGenerator(seed=42)
        patients = generator.generate_patients(1)
        bundle = generator.create_fhir_bundle(patients[0])

        patient_data, resources_data = processor.process_bundle(bundle)

        assert isinstance(patient_data, dict)
        assert isinstance(resources_data, list)
        assert len(resources_data) > 0

        # Check patient data structure
        required_patient_fields = ['patient_id', 'first_name', 'last_name', 'gender', 'birth_date']
        for field in required_patient_fields:
            assert field in patient_data

    def test_dataframe_creation(self, processor):
        """Test creating DataFrame from processed data"""
        generator = FHIRGenerator(seed=42)
        patients = generator.generate_patients(2)
        bundles = [generator.create_fhir_bundle(p) for p in patients]

        # Process first bundle
        patient_data, resources_data = processor.process_bundle(bundles[0])
        df = processor.create_dataframe(patient_data, resources_data)

        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert len(df) > 0

        # Check required columns
        required_cols = ['patient_id', 'resource_type']
        for col in required_cols:
            assert col in df.columns

    def test_process_directory(self, processor, sample_bundles):
        """Test processing all bundles in a directory"""
        start_time = time.time()
        processed_df = processor.process_directory(input_dir=sample_bundles)
        processing_time = time.time() - start_time

        assert isinstance(processed_df, pd.DataFrame)
        assert not processed_df.empty

        # Should process within time limits (scaled for test size)
        max_test_time = MAX_PROCESSING_TIME_MINUTES * 60 * 0.1  # 10% of max time for small test
        assert processing_time <= max_test_time

    def test_data_validation(self, processor, sample_bundles):
        """Test data validation functionality"""
        processed_df = processor.process_directory(input_dir=sample_bundles)
        validation_results = processor.validate_processed_data(processed_df)

        assert isinstance(validation_results, dict)

        # Should have basic validation results
        expected_keys = ['has_required_columns', 'min_records', 'has_patient_info',
                        'has_conditions', 'has_observations', 'has_medications', 'data_quality_score']
        for key in expected_keys:
            assert key in validation_results

        # Data quality should be reasonable
        assert validation_results['data_quality_score'] >= 0.5

    def test_patient_summary_creation(self, chunker, sample_bundles):
        """Test creating patient summaries"""
        processor = FHIRProcessor()
        processed_df = processor.process_directory(input_dir=sample_bundles)

        if not processed_df.empty:
            # Get first patient
            first_patient_id = processed_df['patient_id'].iloc[0]
            patient_df = processed_df[processed_df['patient_id'] == first_patient_id]

            summary = chunker.create_patient_summary(patient_df)

            assert isinstance(summary, str)
            assert len(summary) > 0
            assert 'Patient' in summary  # Should contain patient info

    def test_condition_chunks(self, chunker, sample_bundles):
        """Test creating condition-specific chunks"""
        processor = FHIRProcessor()
        processed_df = processor.process_directory(input_dir=sample_bundles)

        if not processed_df.empty:
            # Get first patient
            first_patient_id = processed_df['patient_id'].iloc[0]
            patient_df = processed_df[processed_df['patient_id'] == first_patient_id]

            condition_chunks = chunker.create_condition_chunks(patient_df)

            assert isinstance(condition_chunks, list)

            # If patient has conditions, should create chunks
            conditions = patient_df[patient_df['resource_type'] == 'Condition']
            if not conditions.empty:
                assert len(condition_chunks) > 0
                for chunk in condition_chunks:
                    assert isinstance(chunk, str)
                    assert len(chunk) > 0

    def test_observation_chunks(self, chunker, sample_bundles):
        """Test creating observation-specific chunks"""
        processor = FHIRProcessor()
        processed_df = processor.process_directory(input_dir=sample_bundles)

        if not processed_df.empty:
            # Get first patient
            first_patient_id = processed_df['patient_id'].iloc[0]
            patient_df = processed_df[processed_df['patient_id'] == first_patient_id]

            observation_chunks = chunker.create_observation_chunks(patient_df)

            assert isinstance(observation_chunks, list)

            # If patient has observations, should create chunks
            observations = patient_df[patient_df['resource_type'] == 'Observation']
            if not observations.empty:
                # May or may not create chunks depending on grouping
                for chunk in observation_chunks:
                    assert isinstance(chunk, str)
                    assert len(chunk) > 0

    def test_text_chunking_by_length(self, chunker):
        """Test basic text chunking functionality"""
        long_text = "This is a long piece of text. " * 50  # Create long text
        chunks = chunker.chunk_text_by_length(long_text, chunk_size=100, overlap=20)

        assert isinstance(chunks, list)
        assert len(chunks) > 1  # Should split into multiple chunks

        for chunk in chunks:
            assert isinstance(chunk, str)
            assert len(chunk) <= 120  # Allow some flexibility for word boundaries

        # Check overlap - adjacent chunks should share some content
        if len(chunks) > 1:
            # This is a basic check - in practice, overlap validation is complex
            total_original_length = len(long_text)
            total_chunked_length = sum(len(chunk) for chunk in chunks)
            # Due to overlap, total chunked length should be greater than original
            assert total_chunked_length >= total_original_length

    def test_create_all_chunks(self, chunker, sample_bundles):
        """Test creating all types of chunks from processed data"""
        processor = FHIRProcessor()
        processed_df = processor.process_directory(input_dir=sample_bundles)

        chunks = chunker.create_all_chunks(processed_df)

        assert isinstance(chunks, list)

        if not processed_df.empty:
            assert len(chunks) > 0

            for chunk in chunks:
                assert isinstance(chunk, dict)
                required_keys = ['chunk_id', 'patient_id', 'chunk_type', 'text']
                for key in required_keys:
                    assert key in chunk
                assert isinstance(chunk['text'], str)
                assert len(chunk['text']) > 0

    def test_chunk_validation(self, chunker, sample_bundles):
        """Test chunk validation functionality"""
        processor = FHIRProcessor()
        processed_df = processor.process_directory(input_dir=sample_bundles)

        chunks = chunker.create_all_chunks(processed_df)
        validation_results = chunker.validate_chunks(chunks)

        assert isinstance(validation_results, dict)

        expected_keys = ['total_chunks', 'unique_patients', 'chunk_types',
                        'avg_chunk_length', 'max_chunk_length', 'min_chunk_length',
                        'chunks_with_metadata']
        for key in expected_keys:
            assert key in validation_results

        if chunks:
            assert validation_results['total_chunks'] == len(chunks)
            assert validation_results['avg_chunk_length'] > 0


class TestAcceptanceCriteria:
    """Test acceptance criteria for Task 1.2"""

    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample data for testing acceptance criteria"""
        # Generate test bundles
        generator = FHIRGenerator(seed=42)
        patients = generator.generate_patients(MIN_PATIENTS)
        bundles = [generator.create_fhir_bundle(p) for p in patients]

        # Save to temporary directory
        bundle_dir = tmp_path / "bundles"
        bundle_dir.mkdir()

        for i, bundle in enumerate(bundles):
            filename = f"patient_bundle_{i+1:04d}.json"
            filepath = bundle_dir / filename
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(bundle, f, indent=2, ensure_ascii=False)

        return bundle_dir

    def test_processed_dataframe_columns(self, sample_data):
        """AC: Processed DataFrame with at least 5 columns (e.g., patient_id, condition_text, history)"""
        processor = FHIRProcessor()
        processed_df = processor.process_directory(input_dir=sample_data)

        assert isinstance(processed_df, pd.DataFrame)
        assert not processed_df.empty

        # Should have at least 5 columns
        assert len(processed_df.columns) >= 5

        # Should have key columns
        key_columns = ['patient_id', 'resource_type']
        for col in key_columns:
            assert col in processed_df.columns

        # Should have patient demographic information
        patient_cols = [col for col in processed_df.columns if col.startswith('patient_')]
        assert len(patient_cols) >= 3  # At least id, name, age/gender

    def test_text_chunks_generated(self, sample_data, tmp_path):
        """AC: Text chunks generated and saved (e.g., as CSV or JSON); sample checks confirm no data loss"""
        processor = FHIRProcessor()
        chunker = TextChunker()

        # Process data
        processed_df = processor.process_directory(input_dir=sample_data)

        # Create chunks
        chunks = chunker.create_all_chunks(processed_df)

        assert len(chunks) > 0

        # Save chunks
        output_dir = tmp_path / "chunks"
        output_dir.mkdir()
        chunker.save_chunks(chunks, output_dir)

        # Check files were created
        json_files = list(output_dir.glob("*.json"))
        csv_files = list(output_dir.glob("*.csv"))

        assert len(json_files) >= 1
        assert len(csv_files) >= 1

        # Validate saved JSON
        with open(json_files[0], 'r') as f:
            saved_chunks = json.load(f)

        assert len(saved_chunks) == len(chunks)

        # Check data integrity
        for original, saved in zip(chunks, saved_chunks):
            assert original['chunk_id'] == saved['chunk_id']
            assert original['patient_id'] == saved['patient_id']
            assert original['chunk_type'] == saved['chunk_type']
            assert original['text'] == saved['text']

    def test_end_to_end_processing(self, sample_data):
        """AC: Script executes end-to-end without crashes"""
        processor = FHIRProcessor()
        chunker = TextChunker()

        start_time = time.time()

        try:
            # Process bundles
            processed_df = processor.process_directory(input_dir=sample_data)
            assert not processed_df.empty

            # Create chunks
            chunks = chunker.create_all_chunks(processed_df)
            assert len(chunks) > 0

            # Validate results
            df_validation = processor.validate_processed_data(processed_df)
            chunk_validation = chunker.validate_chunks(chunks)

            assert df_validation['data_quality_score'] >= 0.6  # Reasonable quality
            assert chunk_validation['total_chunks'] > 0

            processing_time = time.time() - start_time

            # Should complete within reasonable time (scaled for test data)
            max_reasonable_time = 30  # 30 seconds for test data
            assert processing_time <= max_reasonable_time

            print("SUCCESS: End-to-end test passed successfully")
            print(f"   Processing time: {processing_time:.2f}s")
            print(f"   Records processed: {len(processed_df)}")
            print(f"   Chunks created: {len(chunks)}")

        except Exception as e:
            pytest.fail(f"End-to-end processing failed: {str(e)}")

    def test_data_quality_checks(self, sample_data):
        """Test data quality and completeness"""
        processor = FHIRProcessor()
        processed_df = processor.process_directory(input_dir=sample_data)

        # Basic quality checks
        assert not processed_df.empty
        assert len(processed_df) >= MIN_PATIENTS  # At least one record per patient

        # Check for required data types
        resource_types = processed_df['resource_type'].unique()
        expected_types = ['Patient', 'Condition', 'Observation', 'MedicationRequest']

        # Should have at least some of the expected resource types
        found_types = set(resource_types)
        expected_set = set(expected_types)
        overlap = found_types.intersection(expected_set)
        assert len(overlap) >= 2  # At least 2 different resource types

        # Check patient ID consistency
        patient_ids = processed_df['patient_id'].dropna().unique()
        assert len(patient_ids) >= MIN_PATIENTS  # Should have expected number of patients

        # Check for reasonable data completeness
        completeness_checks = {
            'patient_id': 0.9,  # 90% non-null
            'resource_type': 0.9,
        }

        for column, threshold in completeness_checks.items():
            if column in processed_df.columns:
                completeness = processed_df[column].notna().mean()
                assert completeness >= threshold, f"Column {column} has low completeness: {completeness:.2%}"


if __name__ == "__main__":
    pytest.main([__file__])
