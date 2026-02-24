"""
Pytest configuration and shared fixtures for Component 5 testing
"""

import pytest
import sys
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import psutil
import json

# Add src to path for all tests
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

# Import project modules with graceful fallbacks
try:
    from config import *
    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False

try:
    from fhir_generator import FHIRGenerator, FHIRValidator
    FHIR_AVAILABLE = True
except ImportError:
    FHIR_AVAILABLE = False

try:
    from preprocessor import FHIRProcessor, TextChunker
    PREPROCESSOR_AVAILABLE = True
except ImportError:
    PREPROCESSOR_AVAILABLE = False

try:
    from llm_finetuning import LLMSetup, LocalHealthcareAssistant
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False

try:
    from rag_system import FHIRVectorStore, RAGPipeline
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False


@pytest.fixture(scope="session")
def project_paths():
    """Provide project directory paths"""
    return {
        "root": project_root,
        "src": src_path,
        "data": project_root / "data",
        "tests": project_root / "tests",
        "fhir_bundles": project_root / "data" / "fhir_bundles",
        "processed": project_root / "data" / "processed",
        "vector_stores": project_root / "data" / "vector_stores"
    }


@pytest.fixture(scope="session")
def temp_data_dir(tmp_path_factory):
    """Create a temporary data directory for tests"""
    return tmp_path_factory.mktemp("test_data")


@pytest.fixture
def sample_fhir_bundle():
    """Sample FHIR bundle for testing"""
    return {
        "resourceType": "Bundle",
        "id": "test-bundle-123",
        "type": "collection",
        "timestamp": "2024-01-01T00:00:00Z",
        "entry": [
            {
                "fullUrl": "urn:uuid:patient-123",
                "resource": {
                    "resourceType": "Patient",
                    "id": "patient-123",
                    "name": [{"family": "Doe", "given": ["John"]}],
                    "gender": "male",
                    "birthDate": "1980-01-01"
                }
            },
            {
                "fullUrl": "urn:uuid:condition-456",
                "resource": {
                    "resourceType": "Condition",
                    "id": "condition-456",
                    "subject": {"reference": "Patient/patient-123"},
                    "code": {
                        "coding": [{
                            "system": "http://snomed.info/sct",
                            "code": "44054006",
                            "display": "Diabetes mellitus type 2"
                        }]
                    },
                    "clinicalStatus": {"coding": [{"code": "active"}]}
                }
            },
            {
                "fullUrl": "urn:uuid:observation-789",
                "resource": {
                    "resourceType": "Observation",
                    "id": "observation-789",
                    "status": "final",
                    "code": {"text": "Blood Pressure"},
                    "subject": {"reference": "Patient/patient-123"},
                    "effectiveDateTime": "2024-01-15T10:00:00Z",
                    "valueQuantity": {"value": 140, "unit": "mmHg"}
                }
            }
        ]
    }


@pytest.fixture
def sample_patients():
    """Sample patient data for testing"""
    return [
        {
            "id": "pat001",
            "name": "John Doe",
            "age": 45,
            "gender": "male",
            "conditions": ["diabetes", "hypertension"],
            "observations": [
                {"type": "blood_pressure", "value": "140/90", "date": "2024-01-01"},
                {"type": "hba1c", "value": "7.2", "date": "2024-01-01"}
            ],
            "medications": ["metformin", "lisinopril"]
        },
        {
            "id": "pat002",
            "name": "Jane Smith",
            "age": 52,
            "gender": "female",
            "conditions": ["asthma"],
            "observations": [
                {"type": "weight", "value": "150", "date": "2024-01-01"}
            ],
            "medications": ["albuterol"]
        }
    ]


@pytest.fixture
def sample_fhir_bundles(sample_patients):
    """Generate sample FHIR bundles from patient data"""
    if not FHIR_AVAILABLE:
        pytest.skip("FHIR generator not available")

    generator = FHIRGenerator(seed=42)
    bundles = []

    for patient_data in sample_patients:
        # Convert to generator format
        patient = {
            'id': patient_data['id'],
            'name': {
                'first': patient_data['name'].split()[0],
                'last': patient_data['name'].split()[1]
            },
            'gender': patient_data['gender'],
            'birth_date': f"19{80 - patient_data['age']:02d}-01-01",
            'conditions': [
                {
                    'id': f"cond_{i}",
                    'condition': c,
                    'onset_date': '2020-01-01',
                    'status': 'active'
                }
                for i, c in enumerate(patient_data['conditions'])
            ],
            'observations': [
                {
                    'id': f"obs_{i}",
                    'patient_id': patient_data['id'],
                    'type': obs['type'],
                    'value': obs['value'],
                    'unit': obs.get('unit', '%'),
                    'date': obs['date']
                }
                for i, obs in enumerate(patient_data['observations'])
            ],
            'medications': [
                {
                    'id': f"med_{i}",
                    'medication': med,
                    'status': 'active',
                    'dosage': 'As directed',
                    'start_date': '2020-01-01'
                }
                for i, med in enumerate(patient_data['medications'])
            ]
        }

        bundle = generator.create_fhir_bundle(patient)
        bundles.append(bundle)

    return bundles


@pytest.fixture
def text_chunks():
    """Sample text chunks for testing"""
    return [
        {
            "chunk_id": "pat001_summary",
            "patient_id": "pat001",
            "chunk_type": "patient_summary",
            "content": "Patient John Doe, male, age 45. Medical conditions: diabetes, hypertension.",
            "metadata": {"chunk_type": "patient_summary", "patient_id": "pat001"}
        },
        {
            "chunk_id": "pat001_condition_diabetes",
            "patient_id": "pat001",
            "chunk_type": "condition_detail",
            "content": "Diabetes mellitus type 2 - chronic condition affecting blood sugar regulation.",
            "metadata": {"chunk_type": "condition_detail", "patient_id": "pat001", "condition": "diabetes"}
        },
        {
            "chunk_id": "pat002_summary",
            "patient_id": "pat002",
            "chunk_type": "patient_summary",
            "content": "Patient Jane Smith, female, age 52. Medical conditions: asthma.",
            "metadata": {"chunk_type": "patient_summary", "patient_id": "pat002"}
        }
    ]


@pytest.fixture
def local_llm():
    """Local healthcare assistant for testing"""
    if not LLM_AVAILABLE:
        pytest.skip("LLM components not available")

    return LocalHealthcareAssistant()


@pytest.fixture
def performance_monitor():
    """Performance monitoring fixture"""
    class PerformanceMonitor:
        def __init__(self):
            self.start_time = None
            self.start_memory = None
            self.start_cpu = None

        def start(self):
            """Start performance monitoring"""
            self.start_time = time.time()
            self.start_memory = psutil.virtual_memory().used
            self.start_cpu = psutil.cpu_percent(interval=None)

        def stop(self):
            """Stop monitoring and return metrics"""
            end_time = time.time()
            end_memory = psutil.virtual_memory().used
            end_cpu = psutil.cpu_percent(interval=None)

            return {
                "elapsed_time": end_time - self.start_time,
                "memory_delta": end_memory - self.start_memory,
                "avg_cpu_percent": (self.start_cpu + end_cpu) / 2,
                "peak_memory": psutil.virtual_memory().used
            }

    return PerformanceMonitor()


class RAGEvaluator:
    """RAG evaluation metrics for local testing"""

    def __init__(self):
        self.metrics = {}

    def evaluate_faithfulness(self, question: str, answer: str, context: List[str]) -> float:
        """Evaluate faithfulness - how well answer is supported by context"""
        if not question or not answer or not context:
            return 0.0
        # Simple keyword matching for local evaluation
        question_keywords = set(question.lower().split())
        answer_keywords = set(answer.lower().split())
        context_text = " ".join(context).lower()
        context_keywords = set(context_text.split())

        # Answer should contain relevant keywords from question
        question_relevance = len(question_keywords.intersection(answer_keywords)) / len(question_keywords) if question_keywords else 0

        # Answer should be supported by context
        context_support = len(answer_keywords.intersection(context_keywords)) / len(answer_keywords) if answer_keywords else 0

        faithfulness = (question_relevance + context_support) / 2
        return min(faithfulness, 1.0)

    def evaluate_relevance(self, question: str, answer: str) -> float:
        """Evaluate answer relevance to question"""
        if not question or not answer:
            return 0.0
        question_words = set(question.lower().split())
        answer_words = set(answer.lower().split())

        # Simple overlap metric
        overlap = len(question_words.intersection(answer_words))
        relevance = overlap / len(question_words) if question_words else 0

        return min(relevance, 1.0)

    def evaluate_completeness(self, question: str, answer: str, expected_keywords: List[str]) -> float:
        """Evaluate answer completeness"""
        if not answer:
            return 0.0
        answer_lower = answer.lower()
        found_keywords = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
        completeness = found_keywords / len(expected_keywords) if expected_keywords else 1.0
        return completeness


@pytest.fixture
def rag_evaluator():
    """RAG evaluation fixture adapted for local use"""
    return RAGEvaluator()


# Custom markers for different test types
def pytest_configure(config):
    """Configure custom pytest markers"""
    config.addinivalue_line("markers", "unit: Unit tests for individual components")
    config.addinivalue_line("markers", "integration: Integration tests for component interactions")
    config.addinivalue_line("markers", "performance: Performance and benchmarking tests")
    config.addinivalue_line("markers", "rag_eval: RAG evaluation tests")
    config.addinivalue_line("markers", "acceptance: Acceptance criteria validation tests")
    config.addinivalue_line("markers", "slow: Slow-running tests")


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on path"""
    for item in items:
        # Add markers based on test file location
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        elif "performance" in str(item.fspath):
            item.add_marker(pytest.mark.performance)
        elif "rag_eval" in str(item.fspath):
            item.add_marker(pytest.mark.rag_eval)
        elif "acceptance" in str(item.fspath):
            item.add_marker(pytest.mark.acceptance)
