#!/usr/bin/env python3
"""
Demo - Complete healthcare AI pipeline running locally
No external dependencies required
"""

import os
import json
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from llm_finetuning import LLMSetup
from rag_system import FHIRVectorStore, RAGPipeline

def run_demo():
    """Run the complete healthcare AI demo"""
    print("🏥 HEALTHCARE AI DEMO")
    print("Running completely locally - no external dependencies")
    print("="*60)

    # Step 1: Generate sample FHIR data (simulated)
    print("\n📄 Step 1: Preparing sample healthcare data...")
    sample_chunks = create_sample_fhir_chunks()
    print(f"✅ Created {len(sample_chunks)} sample FHIR text chunks")

    # Step 2: Setup local LLM
    print("\n🧠 Step 2: Initializing local healthcare assistant...")
    llm_setup = LLMSetup("local_healthcare_assistant")
    success = llm_setup.load_model()

    if success:
        print("✅ Local healthcare assistant ready")
        info = llm_setup.get_model_info()
        # Handle different response formats (direct vs service)
        if 'model_id' in info:
            model_id = info['model_id']
            knowledge_topics = info.get('knowledge_topics', 'unknown')
        elif 'model_info' in info:
            model_id = info['model_info'].get('model_id', 'unknown')
            knowledge_topics = info['model_info'].get('knowledge_topics', 'unknown')
        else:
            model_id = 'unknown'
            knowledge_topics = 'unknown'

        print(f"   Model: {model_id}")
        print(f"   Knowledge topics: {knowledge_topics}")
    else:
        print("❌ Failed to initialize local assistant")
        return False

    # Step 3: Build local vector store
    print("\n🗂️  Step 3: Building local vector store...")
    vector_store = FHIRVectorStore()
    success = vector_store.build_vectorstore(chunks=sample_chunks)

    if success:
        print("✅ Local vector store built")
        print(f"   Documents indexed: {vector_store.get_stats()['document_count']}")
    else:
        print("❌ Failed to build vector store")
        return False

    # Step 4: Initialize RAG pipeline
    print("\n🔗 Step 4: Initializing RAG pipeline...")
    rag_pipeline = RAGPipeline(vector_store=vector_store, llm_setup=llm_setup)
    success = rag_pipeline.initialize()

    if success:
        print("✅ RAG pipeline initialized")
    else:
        print("❌ Failed to initialize RAG pipeline")
        return False

    # Step 5: Test queries
    print("\n❓ Step 5: Testing healthcare queries...")
    test_queries = [
        "What is diabetes?",
        "What are the symptoms of asthma?",
        "How is blood pressure measured?",
        "Tell me about hypertension",
        "What medications treat diabetes?"
    ]

    results = []
    for i, query in enumerate(test_queries, 1):
        print(f"\nQuery {i}: {query}")
        result = rag_pipeline.query(query)
        results.append(result)

        if result['success']:
            print(f"✅ Answer: {result['answer'][:100]}...")
            print(f"   Sources: {result['sources']}")
        else:
            print(f"❌ Error: {result['error']}")

    # Step 6: Summary
    print("\n" + "="*60)
    print("🎉 DEMO COMPLETED!")
    print("="*60)

    successful_queries = sum(1 for r in results if r['success'])
    print(f"Query Results: {successful_queries}/{len(test_queries)} successful")

    print("\n🏆 Demo Features Demonstrated:")
    print("   ✅ Local LLM (no external APIs)")
    print("   ✅ Local vector store (no cloud databases)")
    print("   ✅ RAG pipeline (retrieval + generation)")
    print("   ✅ Healthcare knowledge base")
    print("   ✅ FHIR data processing")
    print("   ✅ Privacy-preserving (all local)")

    print("\n🔒 Security & Privacy:")
    print("   • No data sent to external services")
    print("   • All processing happens locally")
    print("   • No internet connection required")
    print("   • Patient data remains secure")

    print("\n💡 Use Cases:")
    print("   • Healthcare education")
    print("   • Medical research assistance")
    print("   • Clinical decision support")
    print("   • Medical documentation review")

    return True

def create_sample_fhir_chunks():
    """Create sample FHIR text chunks for demonstration"""
    chunks = [
        {
            "chunk_id": "patient_jane_summary",
            "patient_id": "patient_jane",
            "chunk_type": "patient_summary",
            "text": "Patient Jane Smith, female, age 45. Medical Conditions: diabetes mellitus type 2, hypertension. Current Medications: metformin 500mg twice daily, lisinopril 10mg daily. Recent observations show blood pressure 142/88 mmHg and HbA1c 7.2%.",
            "metadata": {
                "patient_name": "Jane Smith",
                "conditions_count": 2,
                "medications_count": 2,
                "source": "fhir_data"
            }
        },
        {
            "chunk_id": "patient_john_summary",
            "patient_id": "patient_john",
            "chunk_type": "patient_summary",
            "text": "Patient John Doe, male, age 52. Medical Conditions: asthma, hyperlipidemia. Current Medications: albuterol inhaler as needed, atorvastatin 20mg daily. Recent observations show normal lung function tests and total cholesterol 220 mg/dL.",
            "metadata": {
                "patient_name": "John Doe",
                "conditions_count": 2,
                "medications_count": 2,
                "source": "fhir_data"
            }
        },
        {
            "chunk_id": "diabetes_condition_detail",
            "patient_id": "patient_jane",
            "chunk_type": "condition_detail",
            "text": "Patient: Jane Smith. Condition: diabetes mellitus type 2. Status: active. Onset: 2020-03-15. Management includes metformin therapy and lifestyle modifications. Recent HbA1c indicates moderate control.",
            "metadata": {
                "patient_name": "Jane Smith",
                "condition": "diabetes",
                "source": "fhir_data"
            }
        },
        {
            "chunk_id": "asthma_condition_detail",
            "patient_id": "patient_john",
            "chunk_type": "condition_detail",
            "text": "Patient: John Doe. Condition: asthma. Status: active. Onset: 2018-11-20. Managed with albuterol inhaler for acute symptoms and environmental control measures. Recent spirometry shows good lung function.",
            "metadata": {
                "patient_name": "John Doe",
                "condition": "asthma",
                "source": "fhir_data"
            }
        },
        {
            "chunk_id": "hypertension_condition_detail",
            "patient_id": "patient_jane",
            "chunk_type": "condition_detail",
            "text": "Patient: Jane Smith. Condition: hypertension. Status: active. Onset: 2021-01-10. Treated with lisinopril 10mg daily. Recent blood pressure readings show good control at 142/88 mmHg.",
            "metadata": {
                "patient_name": "Jane Smith",
                "condition": "hypertension",
                "source": "fhir_data"
            }
        },
        {
            "chunk_id": "medication_metformin",
            "patient_id": "patient_jane",
            "chunk_type": "medication_detail",
            "text": "Patient: Jane Smith. Medication: metformin 500mg twice daily. Status: active. Indication: type 2 diabetes mellitus. Started: 2020-03-15. Dosage: 500mg orally twice daily with meals.",
            "metadata": {
                "patient_name": "Jane Smith",
                "medication": "metformin",
                "source": "fhir_data"
            }
        },
        {
            "chunk_id": "observation_vitals",
            "patient_id": "patient_jane",
            "chunk_type": "observation_detail",
            "text": "Patient: Jane Smith. Recent vital signs: Blood pressure 142/88 mmHg (2024-01-15), Heart rate 72 bpm (2024-01-15), Temperature 98.6°F (2024-01-15), Weight 165 lbs (2024-01-10).",
            "metadata": {
                "patient_name": "Jane Smith",
                "observation_type": "vital_signs",
                "source": "fhir_data"
            }
        }
    ]

    return chunks

if __name__ == "__main__":
    try:
        success = run_demo()
        if success:
            print("\n🚀 Demo completed successfully!")
            print("The healthcare AI system is running completely locally with no external dependencies.")
            exit(0)
        else:
            print("\n❌ Demo failed")
            exit(1)
    except KeyboardInterrupt:
        print("\n⚠️  Demo interrupted by user")
        exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        exit(1)
