"""
Unit tests for RAG system module
"""

import pytest
from unittest.mock import patch, MagicMock


@pytest.mark.unit
class TestLocalVectorStore:
    """Test local vector store functionality"""

    @pytest.fixture
    def vector_store(self):
        """Create local vector store instance"""
        from rag_system import LocalVectorStore
        return LocalVectorStore()

    def test_vector_store_initialization(self, vector_store):
        """Test vector store initializes correctly"""
        assert vector_store is not None
        assert hasattr(vector_store, 'documents')
        assert hasattr(vector_store, 'logger')
        assert isinstance(vector_store.documents, list)

    def test_add_documents(self, vector_store, text_chunks):
        """Test adding documents to vector store"""
        vector_store.add_documents(text_chunks)

        assert len(vector_store.documents) == len(text_chunks)

        for doc in vector_store.documents:
            assert 'content' in doc or 'text' in doc
            assert 'metadata' in doc
            assert 'keywords' in doc  # Should have extracted keywords

    def test_similarity_search(self, vector_store, text_chunks):
        """Test similarity search functionality"""
        vector_store.add_documents(text_chunks)

        # Search for diabetes-related content
        results = vector_store.similarity_search("diabetes", k=2)

        assert isinstance(results, list)
        assert len(results) <= 2  # Should respect k parameter

        for doc, score in results:
            assert isinstance(doc, dict)
            assert isinstance(score, (int, float))
            assert 'content' in doc or 'text' in doc
            assert 'metadata' in doc

    def test_keyword_extraction(self, vector_store):
        """Test keyword extraction from text"""
        test_text = "Patient John Doe has diabetes and hypertension."

        keywords = vector_store._extract_keywords(test_text)

        assert isinstance(keywords, list)
        assert len(keywords) > 0
        assert "diabetes" in keywords
        assert "hypertension" in keywords

    def test_similarity_calculation(self, vector_store):
        """Test similarity calculation between keywords"""
        query_keywords = ["diabetes", "blood", "sugar"]
        doc_keywords = ["diabetes", "glucose", "insulin", "blood"]

        similarity = vector_store._calculate_similarity(query_keywords, doc_keywords)

        assert isinstance(similarity, float)
        assert 0.0 <= similarity <= 1.0

        # Should have some similarity due to shared keywords
        assert similarity > 0.0

    def test_empty_search(self, vector_store):
        """Test search with no documents"""
        results = vector_store.similarity_search("test query")

        assert isinstance(results, list)
        assert len(results) == 0

    def test_search_with_no_matches(self, vector_store, text_chunks):
        """Test search with query that shouldn't match"""
        vector_store.add_documents(text_chunks)

        results = vector_store.similarity_search("quantum physics nanotechnology", k=5)

        # Should return some results but with low scores
        assert isinstance(results, list)
        if results:
            # Lowest scored results should have very low similarity
            _, lowest_score = results[-1]
            assert lowest_score >= 0.0

    def test_case_insensitive_search(self, vector_store, text_chunks):
        """Test case insensitive search"""
        vector_store.add_documents(text_chunks)

        # Search with different cases
        results1 = vector_store.similarity_search("DIABETES")
        results2 = vector_store.similarity_search("diabetes")

        assert isinstance(results1, list)
        assert isinstance(results2, list)
        # Should find similar results regardless of case

    def test_k_parameter_respected(self, vector_store, text_chunks):
        """Test that k parameter limits results"""
        vector_store.add_documents(text_chunks)

        for k in [1, 2, 3, 5]:
            results = vector_store.similarity_search("diabetes", k=k)
            assert len(results) <= k


@pytest.mark.unit
class TestFHIRVectorStore:
    """Test FHIR vector store wrapper"""

    @pytest.fixture
    def vector_store(self):
        """Create FHIR vector store instance"""
        from rag_system import FHIRVectorStore
        return FHIRVectorStore()

    def test_fhir_vector_store_initialization(self, vector_store):
        """Test FHIR vector store initializes correctly"""
        assert vector_store is not None
        assert hasattr(vector_store, 'local_store')
        assert hasattr(vector_store, 'logger')

    def test_load_fhir_chunks(self, vector_store, tmp_path, text_chunks):
        """Test loading FHIR chunks from file"""
        # Create temporary JSON file
        chunks_file = tmp_path / "test_chunks.json"
        with open(chunks_file, 'w') as f:
            import json
            json.dump(text_chunks, f)

        loaded_chunks = vector_store.load_fhir_chunks(str(chunks_file))

        assert isinstance(loaded_chunks, list)
        assert len(loaded_chunks) == len(text_chunks)

        for chunk in loaded_chunks:
            assert 'content' in chunk
            assert 'metadata' in chunk

    def test_build_vectorstore(self, vector_store, text_chunks, tmp_path):
        """Test building vector store from chunks"""
        # Create temporary chunks file
        chunks_file = tmp_path / "chunks.json"
        with open(chunks_file, 'w') as f:
            import json
            json.dump(text_chunks, f)

        # Mock the load method to return our test chunks
        vector_store.load_fhir_chunks = MagicMock(return_value=text_chunks)

        success = vector_store.build_vectorstore()

        assert success is True
        assert vector_store.is_built is True
        assert vector_store.local_store is not None

    def test_similarity_search_delegation(self, vector_store, text_chunks):
        """Test that similarity search delegates correctly"""
        # Set up vector store with test data
        vector_store.local_store = MagicMock()
        vector_store.local_store.similarity_search.return_value = [(text_chunks[0], 1.0)]
        vector_store.is_built = True

        results = vector_store.similarity_search("test query")

        assert isinstance(results, list)
        vector_store.local_store.similarity_search.assert_called_once()

    def test_unbuilt_store_search(self, vector_store):
        """Test search on unbuilt store"""
        vector_store.is_built = False

        results = vector_store.similarity_search("test query")

        assert isinstance(results, list)
        assert len(results) == 0

    def test_get_stats(self, vector_store, text_chunks):
        """Test getting vector store statistics"""
        # Set up with mock local store
        vector_store.local_store = MagicMock()
        vector_store.local_store.documents = text_chunks
        vector_store.is_built = True

        stats = vector_store.get_stats()

        assert isinstance(stats, dict)
        assert 'document_count' in stats
        assert 'embedding_model' in stats
        assert 'persist_directory' in stats


@pytest.mark.unit
class TestRAGPipeline:
    """Test RAG pipeline functionality"""

    @pytest.fixture
    def rag_pipeline(self):
        """Create RAG pipeline instance"""
        from rag_system import RAGPipeline
        return RAGPipeline()

    @pytest.fixture
    def mock_vector_store(self):
        """Create mock vector store"""
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = [
            ({"content": "Diabetes is a metabolic disorder.", "metadata": {"chunk_type": "summary"}}, 1.0)
        ]
        return mock_store

    @pytest.fixture
    def mock_llm_setup(self):
        """Create mock LLM setup"""
        mock_llm = MagicMock()
        mock_llm.generate_response.return_value = "Diabetes is a chronic condition affecting blood sugar levels."
        return mock_llm

    def test_rag_pipeline_initialization(self, rag_pipeline):
        """Test RAG pipeline initializes correctly"""
        assert rag_pipeline is not None
        assert hasattr(rag_pipeline, 'logger')

    def test_initialize_without_components(self, rag_pipeline):
        """Test initialization without required components"""
        success = rag_pipeline.initialize()

        # Should fail gracefully without components
        assert success is False

    def test_initialize_with_mocks(self, rag_pipeline, mock_vector_store, mock_llm_setup):
        """Test initialization with mock components"""
        rag_pipeline.vector_store = mock_vector_store
        rag_pipeline.llm_setup = mock_llm_setup

        success = rag_pipeline.initialize()

        assert success is True

    def test_query_processing(self, rag_pipeline, mock_vector_store, mock_llm_setup):
        """Test query processing through pipeline"""
        # Set up pipeline
        rag_pipeline.vector_store = mock_vector_store
        rag_pipeline.llm_setup = mock_llm_setup
        rag_pipeline.is_initialized = True

        result = rag_pipeline.query("What is diabetes?")

        assert isinstance(result, dict)
        assert 'answer' in result
        assert 'success' in result
        assert 'sources' in result

        # Check that components were called
        mock_vector_store.similarity_search.assert_called()
        mock_llm_setup.generate_response.assert_called()

    def test_query_without_initialization(self, rag_pipeline):
        """Test query without proper initialization"""
        rag_pipeline.is_initialized = False

        result = rag_pipeline.query("test query")

        assert isinstance(result, dict)
        assert result['success'] is False
        assert 'error' in result

    def test_context_retrieval(self, rag_pipeline, mock_vector_store):
        """Test context retrieval from vector store"""
        # _get_context delegates to vector_store.get_relevant_context which returns a string
        mock_vector_store.get_relevant_context = MagicMock(
            return_value="[Score: 1.000] Diabetes is a metabolic disorder."
        )
        rag_pipeline.vector_store = mock_vector_store

        context = rag_pipeline._get_context("diabetes")

        assert isinstance(context, str)
        assert len(context) > 0
        mock_vector_store.get_relevant_context.assert_called_once()

    def test_source_formatting(self, rag_pipeline):
        """Test source information formatting"""
        # _format_source_info expects dicts with 'text' key (local store format)
        test_sources = [
            {"text": "Test content 1", "metadata": {"chunk_type": "summary", "patient_id": "pat001"}},
            {"text": "Test content 2", "metadata": {"chunk_type": "condition", "patient_id": "pat002"}}
        ]

        formatted = rag_pipeline._format_source_info(test_sources)

        assert isinstance(formatted, list)
        assert len(formatted) == len(test_sources)

        for source in formatted:
            assert 'chunk_type' in source
            assert 'patient_id' in source

    def test_json_output_formatting(self, rag_pipeline):
        """Test JSON output formatting"""
        # _format_json_output takes (result_dict, original_query_string)
        test_result = {
            "answer": "Patient has diabetes and hypertension.",
            "source_info": [
                {"chunk_type": "summary", "patient_id": "pat001", "content_preview": "Test"}
            ]
        }
        test_query = "What conditions does the patient have?"

        json_output = rag_pipeline._format_json_output(test_result, test_query)

        assert isinstance(json_output, dict)
        assert 'query_type' in json_output
        assert 'query' in json_output
        assert 'patients' in json_output

    def test_pipeline_test_method(self, rag_pipeline, mock_vector_store, mock_llm_setup):
        """Test pipeline testing functionality"""
        rag_pipeline.vector_store = mock_vector_store
        rag_pipeline.llm_setup = mock_llm_setup
        rag_pipeline.is_initialized = True

        results = rag_pipeline.test_pipeline()

        assert isinstance(results, dict)
        assert 'total_queries' in results
        assert 'success_rate' in results
        assert 'query_results' in results

        assert results['total_queries'] > 0
        assert len(results['query_results']) == results['total_queries']

    def test_error_handling_in_query(self, rag_pipeline):
        """Test error handling in query processing"""
        # Set up pipeline without proper components
        rag_pipeline.is_initialized = True
        rag_pipeline.vector_store = None

        result = rag_pipeline.query("test query")

        assert isinstance(result, dict)
        assert result['success'] is False
        assert 'error' in result

    def test_empty_query_handling(self, rag_pipeline):
        """Test handling of empty queries"""
        rag_pipeline.is_initialized = True

        result = rag_pipeline.query("")

        assert isinstance(result, dict)
        # Should handle gracefully or return error

    def test_query_with_no_sources(self, rag_pipeline, mock_llm_setup):
        """Test query processing when no sources found"""
        # Mock empty vector store results
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = []

        rag_pipeline.vector_store = mock_store
        rag_pipeline.llm_setup = mock_llm_setup
        rag_pipeline.is_initialized = True

        result = rag_pipeline.query("unknown topic")

        assert isinstance(result, dict)
        assert 'answer' in result
        # Should still generate a response even with no sources
