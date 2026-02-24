"""
Unit tests for LLM module
"""

import pytest
from unittest.mock import patch, MagicMock


@pytest.mark.unit
class TestLocalHealthcareAssistant:
    """Test local healthcare assistant functionality"""

    @pytest.fixture
    def assistant(self):
        """Create local healthcare assistant instance"""
        from llm_finetuning import LocalHealthcareAssistant
        return LocalHealthcareAssistant()

    def test_assistant_initialization(self, assistant):
        """Test assistant initializes correctly"""
        assert assistant is not None
        assert hasattr(assistant, 'knowledge_base')
        assert hasattr(assistant, 'logger')
        assert assistant.is_loaded

    def test_knowledge_base_structure(self, assistant):
        """Test knowledge base has expected structure"""
        kb = assistant.knowledge_base

        assert isinstance(kb, dict)
        assert len(kb) > 0

        # Check for key medical topics
        expected_topics = ['diabetes', 'hypertension', 'asthma', 'fhir', 'vital_signs']
        for topic in expected_topics:
            assert topic in kb, f"Missing knowledge topic: {topic}"

    def test_topic_knowledge_structure(self, assistant):
        """Test individual topic knowledge structure"""
        diabetes_info = assistant.knowledge_base['diabetes']

        assert 'definition' in diabetes_info
        assert 'types' in diabetes_info
        assert 'symptoms' in diabetes_info
        assert 'management' in diabetes_info

        # Check symptoms is a list
        assert isinstance(diabetes_info['symptoms'], list)
        assert len(diabetes_info['symptoms']) > 0

    def test_generate_response_basic(self, assistant):
        """Test basic response generation"""
        response = assistant.generate_response("What is diabetes?")

        assert isinstance(response, str)
        assert len(response) > 0
        assert "diabetes" in response.lower()

    def test_generate_response_different_topics(self, assistant):
        """Test responses for different medical topics"""
        test_queries = [
            ("What is hypertension?", ["hypertension", "blood pressure"]),
            ("Tell me about asthma", ["asthma"]),
            ("What are vital signs?", ["vital signs", "vital"]),
            ("Explain FHIR", ["fhir"])
        ]

        for query, expected_keywords in test_queries:
            response = assistant.generate_response(query)
            assert isinstance(response, str)
            assert len(response) > 0
            assert any(kw in response.lower() for kw in expected_keywords), \
                f"None of {expected_keywords} found in response for '{query}': {response}"

    def test_question_pattern_recognition(self, assistant):
        """Test recognition of different question patterns"""
        # What questions
        response = assistant.generate_response("What are the symptoms of diabetes?")
        assert "symptoms" in response.lower() or "diabetes" in response.lower()

        # How questions
        response = assistant.generate_response("How is blood pressure measured?")
        assert "blood pressure" in response.lower() or "measured" in response.lower()

    def test_generic_response_fallback(self, assistant):
        """Test generic response for unrecognized queries"""
        response = assistant.generate_response("What is the weather like?")

        assert isinstance(response, str)
        assert len(response) > 0
        # Should contain generic healthcare disclaimer
        assert "healthcare" in response.lower() or "professional" in response.lower()

    def test_response_consistency(self, assistant):
        """Test that same query gives consistent response structure"""
        query = "What is diabetes?"

        response1 = assistant.generate_response(query)
        response2 = assistant.generate_response(query)

        # Responses might vary slightly but should have similar structure
        assert isinstance(response1, str)
        assert isinstance(response2, str)
        assert len(response1) > 0
        assert len(response2) > 0

    def test_empty_query_handling(self, assistant):
        """Test handling of empty or None queries"""
        response = assistant.generate_response("")
        assert isinstance(response, str)

        response = assistant.generate_response(None)
        assert isinstance(response, str)

    def test_case_insensitive_matching(self, assistant):
        """Test case insensitive topic matching"""
        queries = [
            "WHAT IS DIABETES?",
            "what is diabetes?",
            "What Is Diabetes?",
            "DIABETES"
        ]

        for query in queries:
            response = assistant.generate_response(query)
            assert isinstance(response, str)
            assert len(response) > 0

    def test_test_basic_inference(self, assistant):
        """Test the basic inference testing functionality"""
        results = assistant.test_basic_inference()

        assert isinstance(results, dict)
        assert 'success' in results
        assert 'total_prompts' in results
        assert 'successful_responses' in results
        assert 'responses' in results

        # Should have tested some prompts
        assert results['total_prompts'] > 0
        assert len(results['responses']) == results['total_prompts']

        # Check response structure
        for resp in results['responses']:
            assert 'prompt' in resp
            assert 'response' in resp
            assert 'inference_time' in resp
            assert 'success' in resp

    def test_medical_accuracy(self, assistant):
        """Test medical accuracy of responses"""
        # Test diabetes information accuracy
        response = assistant.generate_response("What is diabetes?")

        # Should contain key diabetes information
        response_lower = response.lower()
        key_terms = ["chronic", "blood sugar", "insulin", "metabolic"]

        found_terms = sum(1 for term in key_terms if term in response_lower)
        assert found_terms >= 2, f"Response missing key diabetes terms: {response}"

    def test_response_length_appropriate(self, assistant):
        """Test that responses are appropriately sized"""
        queries = [
            "What is diabetes?",
            "What are vital signs?",
            "Explain hypertension"
        ]

        for query in queries:
            response = assistant.generate_response(query)

            # Should be substantial but not too long
            assert 50 <= len(response) <= 1000, f"Response length {len(response)} inappropriate for query: {query}"

    def test_no_hallucinations(self, assistant):
        """Test that responses don't contain fabricated information"""
        response = assistant.generate_response("What medications treat diabetes?")

        # Should mention real diabetes medications
        response_lower = response.lower()
        real_medications = ["metformin", "insulin", "oral medications"]

        found_real_meds = any(med in response_lower for med in real_medications)

        if "medications" in response_lower or "treat" in response_lower:
            assert found_real_meds, f"Response contains medication info but no real medications: {response}"


@pytest.mark.unit
class TestLLMSetup:
    """Test LLM setup functionality"""

    @pytest.fixture
    def llm_setup(self):
        """Create LLM setup instance"""
        from llm_finetuning import LLMSetup
        return LLMSetup("local_healthcare_assistant")

    def test_llm_setup_initialization(self, llm_setup):
        """Test LLM setup initializes correctly"""
        assert llm_setup is not None
        assert hasattr(llm_setup, 'model_id')
        assert llm_setup.model_id == "local_healthcare_assistant"
        assert llm_setup.use_local_assistant is True

    def test_local_assistant_available(self, llm_setup):
        """Test that local assistant is available via client or directly"""
        # LLMSetup uses either llm_client or local_assistant depending on imports
        has_assistant = (
            (hasattr(llm_setup, 'llm_client') and llm_setup.llm_client is not None) or
            (hasattr(llm_setup, 'local_assistant') and llm_setup.local_assistant is not None)
        )
        assert has_assistant

    def test_generate_response_delegation(self, llm_setup):
        """Test that generate_response delegates to local assistant"""
        response = llm_setup.generate_response("What is diabetes?")

        assert isinstance(response, str)
        assert len(response) > 0
        assert "diabetes" in response.lower()

    def test_model_info_for_local(self, llm_setup):
        """Test model info for local assistant"""
        info = llm_setup.get_model_info()

        assert isinstance(info, dict)
        # Info may come from LLMClient (service/fallback) or LocalHealthcareAssistant
        # Both should return a dict with some identifying information
        assert len(info) > 0

    def test_test_basic_inference_delegation(self, llm_setup):
        """Test that test_basic_inference delegates to local assistant"""
        results = llm_setup.test_basic_inference()

        assert isinstance(results, dict)
        assert 'total_prompts' in results
        assert 'successful_responses' in results
        assert results['total_prompts'] > 0

    @patch('llm_finetuning.model_setup.HAS_TRANSFORMERS', False)
    def test_fallback_to_local_when_no_transformers(self):
        """Test fallback to local assistant when transformers not available"""
        from llm_finetuning import LLMSetup

        # This should automatically use local assistant
        llm_setup = LLMSetup("some_model")

        assert llm_setup.use_local_assistant is True
        # Should have either llm_client or local_assistant
        has_assistant = (
            (hasattr(llm_setup, 'llm_client') and llm_setup.llm_client is not None) or
            (hasattr(llm_setup, 'local_assistant') and llm_setup.local_assistant is not None)
        )
        assert has_assistant

    def test_is_loaded_property(self, llm_setup):
        """Test is_loaded property"""
        # Should be True for local assistant
        assert llm_setup.is_loaded is True

    def test_config_for_local_assistant(self, llm_setup):
        """Test configuration for local assistant"""
        config = llm_setup.config

        assert isinstance(config, dict)
        assert 'model_id' in config
        assert config['model_id'] == "local_healthcare_assistant"

    def test_device_setting(self, llm_setup):
        """Test device setting for local assistant"""
        # Local assistant should work on any device
        assert hasattr(llm_setup, 'device')
        # Device can be any value for local assistant
