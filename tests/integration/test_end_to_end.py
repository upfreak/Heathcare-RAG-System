"""
Integration tests for end-to-end FHIR RAG system
"""

import pytest
import json
import tempfile
from pathlib import Path
import pandas as pd


@pytest.mark.integration
class TestEndToEndPipeline:
    """Test complete end-to-end pipeline from FHIR generation to RAG queries"""

    @pytest.fixture
    def temp_data_dirs(self, tmp_path):
        """Create temporary data directories"""
        data_dir = tmp_path / "data"
        fhir_dir = data_dir / "fhir_bundles"
        processed_dir = data_dir / "processed"
        vector_dir = data_dir / "vector_stores"

        for dir_path in [fhir_dir, processed_dir, vector_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        return {
            "data": data_dir,
            "fhir": fhir_dir,
            "processed": processed_dir,
            "vector": vector_dir
        }

    def test_complete_fhir_to_rag_pipeline(self, temp_data_dirs):
        """Test complete pipeline: FHIR generation -> processing -> RAG setup -> query"""
        # Skip if dependencies not available
        pytest.importorskip("faker")
        pytest.importorskip("pandas")

        from fhir_generator import FHIRGenerator
        from preprocessor import FHIRProcessor, TextChunker
        from rag_system import FHIRVectorStore, RAGPipeline
        from llm_finetuning import LLMSetup

        # Step 1: Generate FHIR bundles
        generator = FHIRGenerator(seed=42)
        patients = generator.generate_patients(5)  # Small test set
        bundles = [generator.create_fhir_bundle(p) for p in patients]

        # Save bundles
        bundle_files = []
        for i, bundle in enumerate(bundles):
            filename = f"test_bundle_{i+1:04d}.json"
            filepath = temp_data_dirs["fhir"] / filename
            with open(filepath, 'w') as f:
                json.dump(bundle, f, indent=2)
            bundle_files.append(filepath)

        assert len(bundle_files) == 5

        # Step 2: Process FHIR data
        processor = FHIRProcessor()
        all_dfs = []

        for bundle_file in bundle_files:
            with open(bundle_file, 'r') as f:
                bundle = json.load(f)
            patient_data, resources_data = processor.process_bundle(bundle)
            if patient_data and resources_data:
                bundle_df = processor.create_dataframe(patient_data, resources_data)
                if not bundle_df.empty:
                    all_dfs.append(bundle_df)

        # Convert to DataFrame
        df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
        assert not df.empty
        assert 'patient_id' in df.columns
        assert 'resource_type' in df.columns

        # Step 3: Create text chunks
        chunker = TextChunker()
        chunks = chunker.create_all_chunks(df)

        assert len(chunks) > 0

        # Save chunks
        chunks_file = temp_data_dirs["processed"] / "text_chunks.json"
        with open(chunks_file, 'w') as f:
            json.dump(chunks, f, indent=2)

        # Step 4: Build vector store with the generated chunks
        vector_store = FHIRVectorStore()
        success = vector_store.build_vectorstore(chunks=chunks, save_to_disk=False)

        assert success is True
        assert vector_store.is_built is True

        # Step 5: Set up RAG pipeline
        llm_setup = LLMSetup("local_healthcare_assistant")
        llm_setup.load_model()

        rag_pipeline = RAGPipeline(
            vector_store=vector_store,
            llm_setup=llm_setup
        )

        success = rag_pipeline.initialize()
        assert success is True

        # Step 6: Test queries
        test_queries = [
            "What medical conditions are present?",
            "Tell me about the patients",
            "What observations are recorded?"
        ]

        successful_queries = 0
        for query in test_queries:
            result = rag_pipeline.query(query)

            assert isinstance(result, dict)
            assert 'answer' in result
            assert 'success' in result

            if result['success']:
                successful_queries += 1
                assert len(result['answer']) > 0

        # At least some queries should succeed
        assert successful_queries > 0, "No queries succeeded"

    def test_fhir_processing_pipeline(self, temp_data_dirs, sample_fhir_bundles):
        """Test FHIR processing pipeline from bundles to DataFrames"""
        pytest.importorskip("pandas")

        from preprocessor import FHIRProcessor

        # Save sample bundles
        bundle_files = []
        for i, bundle in enumerate(sample_fhir_bundles):
            filename = f"sample_bundle_{i+1:04d}.json"
            filepath = temp_data_dirs["fhir"] / filename
            with open(filepath, 'w') as f:
                json.dump(bundle, f, indent=2)
            bundle_files.append(filepath)

        # Process bundles
        processor = FHIRProcessor()
        all_records = []

        for bundle_file in bundle_files:
            with open(bundle_file, 'r') as f:
                bundle = json.load(f)
            patient_data, records = processor.process_bundle(bundle)

            # Add patient data as a record
            if patient_data:
                patient_record = {
                    'resource_type': 'Patient',
                    'resource_id': patient_data.get('patient_id', ''),
                    'patient_id': patient_data.get('patient_id', ''),
                    'patient_name': patient_data.get('full_name', ''),
                    'patient_gender': patient_data.get('gender', ''),
                    'patient_age': patient_data.get('age', '')
                }
                all_records.append(patient_record)

            all_records.extend(records)

        # Convert to DataFrame
        df = pd.DataFrame(all_records)

        # Validate processing results
        assert not df.empty
        assert len(df) > 0

        # Check required columns
        required_columns = ['patient_id', 'resource_type']
        for col in required_columns:
            assert col in df.columns

        # Check resource types
        resource_types = df['resource_type'].unique()
        assert len(resource_types) > 0

        # Should have patient data
        patient_records = df[df['resource_type'] == 'Patient']
        assert len(patient_records) > 0

        # Check data completeness
        completeness_checks = [
            ('patient_name', patient_records),
            ('patient_gender', patient_records),
            ('patient_age', patient_records)
        ]

        for field, records in completeness_checks:
            if not records.empty:
                non_null_count = records[field].notna().sum()
                completeness = non_null_count / len(records)
                assert completeness > 0.8, f"Low completeness for {field}: {completeness:.2%}"

    def test_rag_query_integration(self, text_chunks):
        """Test RAG query integration with pre-built components"""
        from rag_system import FHIRVectorStore, RAGPipeline
        from llm_finetuning import LLMSetup

        # Set up components
        vector_store = FHIRVectorStore()
        vector_store.local_store.add_documents(text_chunks)
        vector_store.is_built = True

        llm_setup = LLMSetup("local_healthcare_assistant")
        llm_setup.load_model()

        rag_pipeline = RAGPipeline(
            vector_store=vector_store,
            llm_setup=llm_setup
        )
        rag_pipeline.initialize()

        # Test various query types
        test_cases = [
            {
                "query": "What is diabetes?",
                "expected_contains": ["diabetes", "blood sugar", "chronic", "insulin"],
                "should_have_sources": True
            },
            {
                "query": "Tell me about patient conditions",
                "expected_contains": ["condition", "patient", "medical", "health"],
                "should_have_sources": True
            },
            {
                "query": "What observations are recorded?",
                "expected_contains": ["observation", "blood", "pressure", "patient"],
                "should_have_sources": True
            }
        ]

        successful_queries = 0
        for test_case in test_cases:
            result = rag_pipeline.query(test_case["query"])

            assert isinstance(result, dict)
            assert "success" in result
            assert "answer" in result

            if result["success"]:
                successful_queries += 1
                assert len(result["answer"]) > 0

                # Check content relevance (at least one expected term should appear)
                answer_lower = result["answer"].lower()
                found_expected = any(term in answer_lower for term in test_case["expected_contains"])
                assert found_expected, f"None of {test_case['expected_contains']} found in answer: {result['answer']}"

        # At least some queries should succeed
        assert successful_queries > 0, "No queries succeeded"

    def test_data_consistency_through_pipeline(self, sample_fhir_bundles):
        """Test data consistency from FHIR bundles through RAG system"""
        pytest.importorskip("pandas")

        from preprocessor import FHIRProcessor, TextChunker
        from rag_system import LocalVectorStore

        # Process bundles to DataFrames
        processor = FHIRProcessor()
        all_dfs = []

        for bundle in sample_fhir_bundles:
            patient_data, resources_data = processor.process_bundle(bundle)
            if patient_data and resources_data:
                bundle_df = processor.create_dataframe(patient_data, resources_data)
                if not bundle_df.empty:
                    all_dfs.append(bundle_df)

        df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

        # Create chunks
        chunker = TextChunker()
        chunks = chunker.create_all_chunks(df)

        # Add to vector store
        vector_store = LocalVectorStore()
        vector_store.add_documents(chunks)

        # Test data consistency
        assert len(chunks) > 0
        assert len(vector_store.documents) == len(chunks)

        # Check that patient IDs are preserved
        chunk_patient_ids = set(chunk['patient_id'] for chunk in chunks)
        df_patient_ids = set(df['patient_id'].unique())

        assert chunk_patient_ids.issubset(df_patient_ids)

        # Test search consistency
        if chunks:  # If we have chunks
            first_patient = list(chunk_patient_ids)[0]
            results = vector_store.similarity_search(f"patient {first_patient}")

            assert len(results) > 0

    def test_error_handling_integration(self):
        """Test error handling across integrated components"""
        from rag_system import RAGPipeline

        # Test with uninitialized pipeline
        rag_pipeline = RAGPipeline()

        result = rag_pipeline.query("test query")
        assert result["success"] is False
        assert "error" in result

        # Test with partial initialization
        rag_pipeline.vector_store = None
        rag_pipeline.llm_setup = None

        result = rag_pipeline.query("test query")
        assert result["success"] is False

    def test_performance_integration(self, text_chunks, performance_monitor):
        """Test performance characteristics of integrated pipeline"""
        from rag_system import FHIRVectorStore, RAGPipeline
        from llm_finetuning import LLMSetup

        # Set up full pipeline
        vector_store = FHIRVectorStore()
        vector_store.local_store.add_documents(text_chunks)
        vector_store.is_built = True

        llm_setup = LLMSetup("local_healthcare_assistant")
        llm_setup.load_model()

        rag_pipeline = RAGPipeline(
            vector_store=vector_store,
            llm_setup=llm_setup
        )
        rag_pipeline.initialize()

        # Test query performance
        performance_monitor.start()

        result = rag_pipeline.query("What is diabetes?")

        metrics = performance_monitor.stop()

        # Should complete successfully
        assert result["success"] is True

        # Should complete in reasonable time (< 5 seconds for local processing)
        assert metrics["elapsed_time"] < 5.0, f"Query too slow: {metrics['elapsed_time']:.2f}s"

        # Memory usage should be reasonable (can be negative due to GC)
        assert metrics["memory_delta"] > -100 * 1024 * 1024  # Should not drop more than 100MB
