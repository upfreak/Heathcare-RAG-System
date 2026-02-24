"""
Performance benchmarking tests for RTX 4070
"""

import pytest
import time
import psutil
import os
from pathlib import Path


@pytest.mark.performance
class TestPerformanceBenchmarking:
    """Performance tests for the healthcare RAG system"""

    @pytest.fixture
    def performance_monitor(self):
        """Performance monitoring fixture"""
        class PerformanceMonitor:
            def __init__(self):
                self.start_time = None
                self.start_memory = None
                self.start_cpu = None
                self.process = psutil.Process()

            def start(self):
                """Start performance monitoring"""
                self.start_time = time.perf_counter()
                self.start_memory = self.process.memory_info().rss
                self.start_cpu = self.process.cpu_percent(interval=None)

            def stop(self):
                """Stop monitoring and return metrics"""
                end_time = time.perf_counter()
                end_memory = self.process.memory_info().rss
                end_cpu = self.process.cpu_percent(interval=None)

                return {
                    "elapsed_time": end_time - self.start_time,
                    "memory_delta": end_memory - self.start_memory,
                    "memory_peak": self.process.memory_info().rss,
                    "avg_cpu_percent": (self.start_cpu + end_cpu) / 2,
                    "cpu_percent": end_cpu
                }

        return PerformanceMonitor()

    def test_baseline_performance(self, performance_monitor):
        """Test baseline system performance"""
        performance_monitor.start()
        time.sleep(0.1)  # Minimal operation
        metrics = performance_monitor.stop()

        assert metrics["elapsed_time"] > 0
        assert isinstance(metrics["memory_delta"], int)
        assert metrics["elapsed_time"] < 1.0  # Should be very fast

    def test_fhir_generation_performance(self, performance_monitor):
        """Test FHIR bundle generation performance"""
        pytest.importorskip("faker")

        from fhir_generator import FHIRGenerator

        generator = FHIRGenerator(seed=42)

        # Test with different patient counts
        patient_counts = [10, 50, 100]

        for count in patient_counts:
            performance_monitor.start()
            patients = generator.generate_patients(count)
            bundles = [generator.create_fhir_bundle(p) for p in patients]
            metrics = performance_monitor.stop()

            # Validate results
            assert len(patients) == count
            assert len(bundles) == count

            # Performance assertions
            assert metrics["elapsed_time"] < 30.0, f"Generation too slow for {count} patients: {metrics['elapsed_time']:.2f}s"

            print(f"Generated {count} patients in {metrics['elapsed_time']:.2f}s")

    def test_fhir_processing_performance(self, performance_monitor, sample_fhir_bundles):
        """Test FHIR processing performance"""
        pytest.importorskip("pandas")
        import pandas as pd

        from preprocessor import FHIRProcessor

        processor = FHIRProcessor()

        performance_monitor.start()
        all_dfs = []

        for bundle in sample_fhir_bundles:
            patient_data, resources_data = processor.process_bundle(bundle)
            if patient_data and resources_data:
                bundle_df = processor.create_dataframe(patient_data, resources_data)
                if not bundle_df.empty:
                    all_dfs.append(bundle_df)

        df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
        metrics = performance_monitor.stop()

        # Validate results
        assert not df.empty
        assert len(df) > 0

        # Performance assertions
        assert metrics["elapsed_time"] < 10.0, f"Processing too slow: {metrics['elapsed_time']:.2f}s"

        print(f"Processed {len(sample_fhir_bundles)} bundles into {len(df)} records in {metrics['elapsed_time']:.2f}s")

    def test_text_chunking_performance(self, performance_monitor, sample_patients):
        """Test text chunking performance"""
        pytest.importorskip("pandas")
        import pandas as pd

        from preprocessor import FHIRProcessor, TextChunker

        # Process patients to DataFrame
        processor = FHIRProcessor()
        all_dfs = []

        for patient in sample_patients:
            # Create bundle with patient and conditions for processing
            entries = [
                {
                    "resource": {
                        "resourceType": "Patient",
                        "id": patient["id"],
                        "name": [{"family": patient["name"].split()[-1], "given": [patient["name"].split()[0]]}],
                        "gender": patient["gender"],
                        "birthDate": "1980-01-01"
                    }
                }
            ]
            # Add conditions
            for i, cond in enumerate(patient.get("conditions", [])):
                entries.append({
                    "resource": {
                        "resourceType": "Condition",
                        "id": f"cond-{patient['id']}-{i}",
                        "subject": {"reference": f"Patient/{patient['id']}"},
                        "code": {"coding": [{"display": cond}]},
                        "clinicalStatus": {"coding": [{"code": "active"}]}
                    }
                })
            bundle = {"resourceType": "Bundle", "entry": entries}
            patient_data, resources_data = processor.process_bundle(bundle)
            if patient_data and resources_data:
                bundle_df = processor.create_dataframe(patient_data, resources_data)
                if not bundle_df.empty:
                    all_dfs.append(bundle_df)

        df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

        # Test chunking performance
        chunker = TextChunker()

        performance_monitor.start()
        chunks = chunker.create_all_chunks(df)
        metrics = performance_monitor.stop()

        # Validate results
        assert len(chunks) > 0

        # Performance assertions
        assert metrics["elapsed_time"] < 5.0, f"Chunking too slow: {metrics['elapsed_time']:.2f}s"

        print(f"Created {len(chunks)} chunks in {metrics['elapsed_time']:.2f}s")

    def test_vector_store_performance(self, performance_monitor, text_chunks):
        """Test vector store build and search performance"""
        from rag_system import LocalVectorStore

        # Test build performance
        vector_store = LocalVectorStore()

        performance_monitor.start()
        vector_store.add_documents(text_chunks)
        build_metrics = performance_monitor.stop()

        assert len(vector_store.documents) == len(text_chunks)

        # Performance assertions for building
        assert build_metrics["elapsed_time"] < 5.0, f"Vector store build too slow: {build_metrics['elapsed_time']:.2f}s"

        # Test search performance
        performance_monitor.start()
        results = vector_store.similarity_search("diabetes", k=5)
        search_metrics = performance_monitor.stop()

        assert len(results) > 0

        # Performance assertions for search
        assert search_metrics["elapsed_time"] < 1.0, f"Vector search too slow: {search_metrics['elapsed_time']:.2f}s"

        print(f"Built vector store with {len(text_chunks)} docs in {build_metrics['elapsed_time']:.2f}s")
        print(f"Vector search completed in {search_metrics['elapsed_time']:.2f}s")

    def test_llm_inference_performance(self, performance_monitor):
        """Test LLM inference performance"""
        from llm_finetuning import LocalHealthcareAssistant

        assistant = LocalHealthcareAssistant()

        test_queries = [
            "What is diabetes?",
            "What are hypertension symptoms?",
            "How is blood pressure measured?"
        ]

        total_time = 0
        successful_responses = 0

        for query in test_queries:
            performance_monitor.start()
            response = assistant.generate_response(query)
            metrics = performance_monitor.stop()

            if response and len(response) > 0:
                successful_responses += 1
                total_time += metrics["elapsed_time"]

        # Performance assertions
        if successful_responses > 0:
            avg_time = total_time / successful_responses
            assert avg_time < 1.0, f"LLM inference too slow: {avg_time:.2f}s per query"

        print(f"LLM processed {successful_responses}/{len(test_queries)} queries, avg {avg_time:.3f}s per query")

    def test_rag_pipeline_performance(self, performance_monitor, text_chunks):
        """Test full RAG pipeline performance"""
        from rag_system import FHIRVectorStore, RAGPipeline
        from llm_finetuning import LLMSetup

        # Set up pipeline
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
        test_queries = [
            "What is diabetes?",
            "What observations are recorded?",
            "Tell me about patient conditions"
        ]

        total_time = 0
        successful_queries = 0

        for query in test_queries:
            performance_monitor.start()
            result = rag_pipeline.query(query)
            metrics = performance_monitor.stop()

            if result.get("success"):
                successful_queries += 1
                total_time += metrics["elapsed_time"]

        # Performance assertions
        if successful_queries > 0:
            avg_time = total_time / successful_queries
            assert avg_time < 5.0, f"RAG queries too slow: {avg_time:.2f}s per query"

        print(f"RAG pipeline: {successful_queries}/{len(test_queries)} queries successful, avg {avg_time:.2f}s per query")

    def test_memory_usage_stability(self, performance_monitor, text_chunks):
        """Test memory usage stability during operations"""
        from rag_system import LocalVectorStore

        vector_store = LocalVectorStore()

        # Monitor memory during document addition
        initial_memory = psutil.virtual_memory().used

        performance_monitor.start()
        vector_store.add_documents(text_chunks)
        metrics = performance_monitor.stop()

        final_memory = psutil.virtual_memory().used

        # Memory should not grow excessively
        memory_growth_mb = (final_memory - initial_memory) / (1024 * 1024)
        assert memory_growth_mb < 500, f"Excessive memory growth: {memory_growth_mb:.1f} MB"

        print(f"Memory growth during vector store build: {memory_growth_mb:.1f} MB")

    def test_concurrent_query_performance(self, performance_monitor, text_chunks):
        """Test performance with multiple sequential queries"""
        from rag_system import FHIRVectorStore, RAGPipeline
        from llm_finetuning import LLMSetup

        # Set up pipeline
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

        # Run multiple queries
        num_queries = 10
        query_times = []

        for i in range(num_queries):
            query = f"What is diabetes? (query {i+1})"

            performance_monitor.start()
            result = rag_pipeline.query(query)
            metrics = performance_monitor.stop()

            if result.get("success"):
                query_times.append(metrics["elapsed_time"])

        # Performance analysis
        if query_times:
            avg_time = sum(query_times) / len(query_times)
            max_time = max(query_times)
            min_time = min(query_times)

            # Assert reasonable performance
            assert avg_time < 3.0, f"Average query time too slow: {avg_time:.2f}s"
            assert max_time < 5.0, f"Max query time too slow: {max_time:.2f}s"

            print(f"Concurrent queries: {len(query_times)}/{num_queries} successful")
            print(f"  Average: {avg_time:.3f}s, Min: {min_time:.3f}s, Max: {max_time:.3f}s")

    @pytest.mark.slow
    def test_stress_test_large_dataset(self, performance_monitor):
        """Stress test with larger dataset (marked as slow)"""
        pytest.importorskip("faker")

        from fhir_generator import FHIRGenerator
        from preprocessor import FHIRProcessor, TextChunker
        from rag_system import LocalVectorStore

        # Generate larger dataset
        generator = FHIRGenerator(seed=42)

        performance_monitor.start()
        patients = generator.generate_patients(200)  # Stress test size
        gen_metrics = performance_monitor.stop()

        assert len(patients) == 200
        assert gen_metrics["elapsed_time"] < 60.0, f"Large generation too slow: {gen_metrics['elapsed_time']:.2f}s"

        # Process all patients
        processor = FHIRProcessor()

        import pandas as pd
        performance_monitor.start()
        all_dfs = []

        for patient in patients:
            bundle = generator.create_fhir_bundle(patient)
            patient_data, resources_data = processor.process_bundle(bundle)
            if patient_data and resources_data:
                bundle_df = processor.create_dataframe(patient_data, resources_data)
                if not bundle_df.empty:
                    all_dfs.append(bundle_df)

        df = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()
        proc_metrics = performance_monitor.stop()

        assert len(df) > 0
        assert proc_metrics["elapsed_time"] < 120.0, f"Large processing too slow: {proc_metrics['elapsed_time']:.2f}s"

        # Create chunks
        chunker = TextChunker()

        performance_monitor.start()
        chunks = chunker.create_all_chunks(df)
        chunk_metrics = performance_monitor.stop()

        assert len(chunks) > 0
        assert chunk_metrics["elapsed_time"] < 30.0, f"Large chunking too slow: {chunk_metrics['elapsed_time']:.2f}s"

        # Build vector store
        vector_store = LocalVectorStore()

        performance_monitor.start()
        vector_store.add_documents(chunks)
        vector_metrics = performance_monitor.stop()

        assert len(vector_store.documents) == len(chunks)
        assert vector_metrics["elapsed_time"] < 20.0, f"Large vector build too slow: {vector_metrics['elapsed_time']:.2f}s"

        print(f"Stress test completed:")
        print(f"  Generated: {len(patients)} patients in {gen_metrics['elapsed_time']:.2f}s")
        print(f"  Processed: {len(df)} records in {proc_metrics['elapsed_time']:.2f}s")
        print(f"  Chunked: {len(chunks)} chunks in {chunk_metrics['elapsed_time']:.2f}s")
        print(f"  Vector store: {len(vector_store.documents)} docs in {vector_metrics['elapsed_time']:.2f}s")
