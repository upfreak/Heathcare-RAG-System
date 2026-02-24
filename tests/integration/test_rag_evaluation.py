"""
RAG evaluation tests using adapted metrics for local testing
"""

import pytest


@pytest.mark.rag_eval
class TestRAGEvaluation:
    """Test RAG evaluation metrics adapted for local use"""

    @pytest.fixture
    def rag_evaluator(self):
        """Create RAG evaluator instance"""
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from conftest import RAGEvaluator
        return RAGEvaluator()

    @pytest.fixture
    def sample_qa_pairs(self):
        """Sample Q&A pairs for evaluation"""
        return [
            {
                "question": "What is diabetes?",
                "answer": "Diabetes mellitus is a chronic metabolic disorder characterized by persistently high blood sugar levels due to insufficient insulin production or ineffective insulin utilization.",
                "context": [
                    "Diabetes is a chronic condition affecting blood sugar regulation.",
                    "Diabetes mellitus involves high blood glucose levels.",
                    "Insulin deficiency or resistance causes diabetes."
                ],
                "expected_keywords": ["diabetes", "chronic", "blood sugar", "insulin"]
            },
            {
                "question": "What are the symptoms of hypertension?",
                "answer": "High blood pressure is a condition where the force of blood against artery walls is consistently too high. Common symptoms may include headaches, dizziness, and nosebleeds.",
                "context": [
                    "Hypertension involves elevated blood pressure.",
                    "Symptoms of high blood pressure include headaches and dizziness.",
                    "Hypertension can cause nosebleeds and vision problems."
                ],
                "expected_keywords": ["blood pressure", "headaches", "dizziness", "high"]
            },
            {
                "question": "How is blood pressure measured?",
                "answer": "Blood pressure is measured using a sphygmomanometer (blood pressure cuff) and stethoscope. The cuff is placed around the upper arm and inflated until blood flow stops, then slowly deflated while listening for sounds.",
                "context": [
                    "Blood pressure measurement uses a cuff and stethoscope.",
                    "The sphygmomanometer inflates to stop blood flow.",
                    "Korotkoff sounds are listened for during deflation."
                ],
                "expected_keywords": ["sphygmomanometer", "cuff", "stethoscope", "inflated"]
            }
        ]

    def test_faithfulness_evaluation(self, rag_evaluator, sample_qa_pairs):
        """Test faithfulness evaluation metric"""
        for qa_pair in sample_qa_pairs:
            faithfulness = rag_evaluator.evaluate_faithfulness(
                qa_pair["question"],
                qa_pair["answer"],
                qa_pair["context"]
            )

            assert isinstance(faithfulness, float)
            assert 0.0 <= faithfulness <= 1.0

            # Should have reasonable faithfulness scores
            assert faithfulness > 0.0, f"Zero faithfulness for: {qa_pair['question']}"

    def test_relevance_evaluation(self, rag_evaluator, sample_qa_pairs):
        """Test answer relevance evaluation"""
        for qa_pair in sample_qa_pairs:
            relevance = rag_evaluator.evaluate_relevance(
                qa_pair["question"],
                qa_pair["answer"]
            )

            assert isinstance(relevance, float)
            assert 0.0 <= relevance <= 1.0

    def test_completeness_evaluation(self, rag_evaluator, sample_qa_pairs):
        """Test answer completeness evaluation"""
        for qa_pair in sample_qa_pairs:
            completeness = rag_evaluator.evaluate_completeness(
                qa_pair["question"],
                qa_pair["answer"],
                qa_pair["expected_keywords"]
            )

            assert isinstance(completeness, float)
            assert 0.0 <= completeness <= 1.0

    def test_faithfulness_with_irrelevant_context(self, rag_evaluator):
        """Test faithfulness with irrelevant context"""
        question = "What is diabetes?"
        answer = "Diabetes is a metabolic disorder."
        irrelevant_context = [
            "The weather is sunny today.",
            "Python is a programming language.",
            "Cats are popular pets."
        ]

        faithfulness = rag_evaluator.evaluate_faithfulness(question, answer, irrelevant_context)

        # Should have low faithfulness due to irrelevant context
        assert faithfulness < 0.5

    def test_relevance_with_off_topic_answer(self, rag_evaluator):
        """Test relevance with off-topic answer"""
        question = "What is diabetes?"
        off_topic_answer = "The capital of France is Paris. It has many museums including the Louvre."

        relevance = rag_evaluator.evaluate_relevance(question, off_topic_answer)

        # Should have low relevance (may have some overlap on common words like "is")
        assert relevance < 0.5

    def test_completeness_with_missing_keywords(self, rag_evaluator):
        """Test completeness with missing expected keywords"""
        question = "What are diabetes symptoms?"
        incomplete_answer = "Diabetes can cause some health issues."
        expected_keywords = ["thirst", "frequent urination", "fatigue", "blurred vision"]

        completeness = rag_evaluator.evaluate_completeness(
            question, incomplete_answer, expected_keywords
        )

        # Should have low completeness due to missing key symptoms
        assert completeness < 0.5

    def test_completeness_with_all_keywords(self, rag_evaluator):
        """Test completeness with all expected keywords present"""
        question = "What are diabetes symptoms?"
        complete_answer = "Diabetes symptoms include frequent urination, excessive thirst, unexplained weight loss, increased hunger, fatigue, slow-healing wounds, frequent infections, blurred vision, and tingling in hands/feet."
        expected_keywords = ["frequent urination", "thirst", "fatigue", "blurred vision"]

        completeness = rag_evaluator.evaluate_completeness(
            question, complete_answer, expected_keywords
        )

        # Should have high completeness
        assert completeness > 0.8

    def test_evaluation_with_empty_inputs(self, rag_evaluator):
        """Test evaluation with empty or minimal inputs"""
        # Empty answer
        relevance = rag_evaluator.evaluate_relevance("What is diabetes?", "")
        assert relevance == 0.0

        # Empty context
        faithfulness = rag_evaluator.evaluate_faithfulness("Question", "Answer", [])
        assert faithfulness == 0.0

        # Empty expected keywords
        completeness = rag_evaluator.evaluate_completeness("Question", "Answer", [])
        assert completeness == 1.0  # No keywords to find = complete

    def test_evaluation_with_unicode_content(self, rag_evaluator):
        """Test evaluation with Unicode content"""
        question = "What is naïve?"
        answer = "Naïve means showing a lack of experience or sophistication."
        context = ["Naïve refers to innocence or lack of experience."]

        # Should handle Unicode without errors
        faithfulness = rag_evaluator.evaluate_faithfulness(question, answer, context)
        assert isinstance(faithfulness, float)

        relevance = rag_evaluator.evaluate_relevance(question, answer)
        assert isinstance(relevance, float)


@pytest.mark.rag_eval
class TestRAGSystemEvaluation:
    """Test RAG system evaluation with real components"""

    def test_end_to_end_rag_evaluation(self, text_chunks, rag_evaluator):
        """Test end-to-end RAG evaluation with real system components"""
        from rag_system import FHIRVectorStore, RAGPipeline
        from llm_finetuning import LLMSetup

        # Set up RAG system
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

        # Test queries and evaluate
        test_queries = [
            {
                "query": "What is diabetes?",
                "expected_context_terms": ["diabetes", "chronic", "blood sugar"],
                "expected_answer_terms": ["diabetes", "metabolic", "insulin"]
            },
            {
                "query": "What observations are recorded?",
                "expected_context_terms": ["observation", "blood pressure", "hba1c"],
                "expected_answer_terms": ["observation", "recorded", "measurement"]
            }
        ]

        evaluation_results = []

        for test_case in test_queries:
            # Get RAG response
            result = rag_pipeline.query(test_case["query"])

            if result["success"]:
                # Evaluate faithfulness (answer vs retrieved context)
                context_texts = []
                if hasattr(rag_pipeline, '_get_context'):
                    ctx = rag_pipeline._get_context(test_case["query"])
                    # _get_context returns a string; wrap in list for evaluator
                    context_texts = [ctx] if isinstance(ctx, str) and ctx else []

                faithfulness = rag_evaluator.evaluate_faithfulness(
                    test_case["query"],
                    result["answer"],
                    context_texts
                )

                # Evaluate relevance (answer vs question)
                relevance = rag_evaluator.evaluate_relevance(
                    test_case["query"],
                    result["answer"]
                )

                # Evaluate completeness
                completeness = rag_evaluator.evaluate_completeness(
                    test_case["query"],
                    result["answer"],
                    test_case["expected_answer_terms"]
                )

                evaluation_results.append({
                    "query": test_case["query"],
                    "faithfulness": faithfulness,
                    "relevance": relevance,
                    "completeness": completeness,
                    "success": True
                })
            else:
                evaluation_results.append({
                    "query": test_case["query"],
                    "success": False,
                    "error": result.get("error", "Unknown error")
                })

        # Validate evaluation results
        successful_evaluations = [r for r in evaluation_results if r["success"]]

        assert len(successful_evaluations) > 0, "No successful RAG evaluations"

        for eval_result in successful_evaluations:
            assert 0.0 <= eval_result["faithfulness"] <= 1.0
            assert 0.0 <= eval_result["relevance"] <= 1.0
            assert 0.0 <= eval_result["completeness"] <= 1.0

            # Basic quality thresholds
            assert eval_result["relevance"] > 0.0, f"Zero relevance for: {eval_result['query']}"

    def test_rag_evaluation_metrics_consistency(self, rag_evaluator):
        """Test that evaluation metrics are consistent across multiple runs"""
        question = "What is hypertension?"
        answer = "Hypertension is high blood pressure that can lead to serious health issues."
        context = ["Hypertension involves elevated blood pressure.", "High blood pressure damages arteries."]

        # Run evaluation multiple times
        results = []
        for _ in range(5):
            faithfulness = rag_evaluator.evaluate_faithfulness(question, answer, context)
            relevance = rag_evaluator.evaluate_relevance(question, answer)
            results.append((faithfulness, relevance))

        # Check consistency (should be identical for deterministic evaluation)
        faithfulness_scores = [r[0] for r in results]
        relevance_scores = [r[1] for r in results]

        # All scores should be identical (deterministic evaluation)
        assert len(set(faithfulness_scores)) == 1, "Faithfulness scores not consistent"
        assert len(set(relevance_scores)) == 1, "Relevance scores not consistent"

    def test_evaluation_error_handling(self, rag_evaluator):
        """Test evaluation error handling with problematic inputs"""
        # Very long inputs
        long_question = "What is " + "diabetes " * 1000 + "?"
        long_answer = "Diabetes is " + "chronic " * 1000 + "."
        long_context = ["Context " * 1000] * 10

        # Should handle without errors
        faithfulness = rag_evaluator.evaluate_faithfulness(long_question, long_answer, long_context)
        assert isinstance(faithfulness, float)

        relevance = rag_evaluator.evaluate_relevance(long_question, long_answer)
        assert isinstance(relevance, float)

        # None inputs
        faithfulness_none = rag_evaluator.evaluate_faithfulness(None, None, None)
        assert isinstance(faithfulness_none, float)

        relevance_none = rag_evaluator.evaluate_relevance(None, None)
        assert isinstance(relevance_none, float)
