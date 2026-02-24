#!/usr/bin/env python3
"""
Run Component 3: RAG Setup with LangChain
Main script for vector store and RAG pipeline
"""

import argparse
import json
import logging
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_system import FHIRVectorStore, RAGPipeline
from llm_finetuning import LLMSetup

def setup_logging(verbose: bool = False):
    """Setup logging"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def run_vector_store_setup(args):
    """Run Task 3.1: Vector Store Setup"""
    print("="*60)
    print("EPIC 3 - TASK 3.1: VECTOR STORE SETUP")
    print("="*60)

    # Initialize vector store
    vector_store = FHIRVectorStore(
        embedding_model=args.embedding_model
    )

    # Build vector store
    print("Building vector store from FHIR text chunks...")

    if vector_store.build_vectorstore():
        print("✅ Vector store built successfully")

        # Get stats
        stats = vector_store.get_stats()
        print(f"Vector Store Statistics:")
        print(f"  - Embedding model: {stats['embedding_model']}")
        print(f"  - Documents indexed: {stats.get('document_count', 'unknown')}")
        print(f"  - Persisted to: {stats['persist_directory']}")

        # Test basic search
        print("\nTesting vector store search...")
        test_queries = [
            "diabetes",
            "patient conditions",
            "medications"
        ]

        for query in test_queries:
            results = vector_store.similarity_search(query, k=2)
            print(f"Query '{query}': Found {len(results)} results")

            if results:
                doc, score = results[0]
                # Handle both LangChain Document objects and local dict objects
                if hasattr(doc, 'metadata'):
                    # LangChain Document
                    chunk_type = doc.metadata.get('chunk_type', 'unknown')
                    content = doc.page_content[:50]
                else:
                    # Local dict format
                    chunk_type = doc.get('chunk_type', 'unknown')
                    content = doc.get('content', '')[:50]
                print(f"  Top result: {chunk_type} "
                      f"(score: {score:.3f}, preview: {content}...)")

        return vector_store
    else:
        print("❌ Failed to build vector store")
        return None

def run_rag_pipeline_setup(args, vector_store):
    """Run Task 3.2: RAG Pipeline Setup"""
    print("\n" + "="*60)
    print("EPIC 3 - TASK 3.2: RAG PIPELINE SETUP")
    print("="*60)

    # Load LLM
    print("Loading LLM for RAG pipeline...")
    llm_setup = LLMSetup(args.llm_model)

    if not llm_setup.load_model(use_quantization=args.quantize):
        print("❌ Failed to load LLM")
        return None

    print("✅ LLM loaded successfully")

    # Initialize RAG pipeline
    rag_pipeline = RAGPipeline(
        vector_store=vector_store,
        llm_setup=llm_setup
    )

    # Initialize pipeline
    print("Initializing RAG pipeline...")

    if rag_pipeline.initialize():
        print("✅ RAG pipeline initialized successfully")

        # Test pipeline
        print("\nTesting RAG pipeline...")
        test_results = rag_pipeline.test_pipeline()

        print("Pipeline Test Results:")
        print(f"  - Queries tested: {test_results['total_queries']}")
        print(f"  - Success rate: {test_results['success_rate']:.1%}")
        print(f"  - Average response length: {test_results['average_response_length']:.1f} chars")
        # Show sample successful query
        successful_queries = [r for r in test_results['query_results'] if r['success']]
        if successful_queries:
            sample = successful_queries[0]
            print(f"\nSample Query: '{sample['query']}'")
            print(f"Response length: {sample['response_length']} characters")

            # Test JSON output formatting
            print("\n🧪 Testing JSON Output Formatting...")
            json_test_result = rag_pipeline.query("Find patients with diabetes")
            if json_test_result.get('success') and 'json_output' in json_test_result:
                json_out = json_test_result['json_output']
                print("✅ JSON Output Generated:")
                print(f"   Query Type: {json_out.get('query_type')}")
                print(f"   Patients Found: {json_out.get('total_patients')}")
                if json_out.get('patients'):
                    print(f"   Sample Patient: {json_out['patients'][0].get('id')}")

        return rag_pipeline
    else:
        print("❌ Failed to initialize RAG pipeline")
        return None

def interactive_query(rag_pipeline):
    """Run interactive query mode"""
    print("\n" + "="*40)
    print("INTERACTIVE QUERY MODE")
    print("="*40)
    print("Enter healthcare queries (type 'quit' to exit)")
    print("Examples:")
    print("  - What medical conditions does the patient have?")
    print("  - Find patients with diabetes")
    print("  - What medications are prescribed?")
    print()

    while True:
        try:
            query = input("Query: ").strip()

            if query.lower() in ['quit', 'exit', 'q']:
                break

            if not query:
                continue

            print("Processing query...")
            result = rag_pipeline.query(query)

            print(f"\nAnswer: {result['answer']}")

            if result.get('sources', 0) > 0:
                print(f"Sources used: {result['sources']}")
                # Show first source info
                if result.get('source_info') and len(result['source_info']) > 0:
                    source = result['source_info'][0]
                    print(f"Top source: {source['chunk_type']} from patient {source['patient_id']}")

            print("-" * 50)

        except KeyboardInterrupt:
            print("\nExiting interactive mode...")
            break
        except Exception as e:
            print(f"Error processing query: {e}")
            print("-" * 50)

def demo_queries(rag_pipeline):
    """Run demonstration queries"""
    print("\n" + "="*40)
    print("DEMONSTRATION QUERIES")
    print("="*40)

    demo_queries_list = [
        "What medical conditions are present in the patient records?",
        "Find information about diabetes in the records",
        "What medications are mentioned?",
        "Show me details about patient conditions",
        "Are there any patients with hypertension?"
    ]

    results = []

    for i, query in enumerate(demo_queries_list, 1):
        print(f"\nQuery {i}: {query}")
        print("-" * 50)

        result = rag_pipeline.query(query)

        if result['success']:
            print(f"✅ Answer: {result['answer'][:200]}{'...' if len(result['answer']) > 200 else ''}")
        else:
            print(f"❌ Error: {result.get('error', 'Unknown error')}")

        results.append(result)

    # Summary
    successful = sum(1 for r in results if r['success'])
    print("\nDEMO SUMMARY")
    print(f"  - Total queries: {len(results)}")
    print(f"  - Successful: {successful}")
    print(f"  - Success rate: {successful/len(results)*100:.1f}%")
    return results

def main():
    parser = argparse.ArgumentParser(description="Component 3: RAG Setup with LangChain")
    parser.add_argument("--embedding-model", type=str,
                       default="sentence-transformers/all-MiniLM-L6-v2",
                       help="Embedding model for vector store")
    parser.add_argument("--llm-model", type=str, default="local_healthcare_assistant",
                       choices=["local_healthcare_assistant", "qwen-7b", "deepseek-coder-6.7b", "microsoft-dialoGPT", "distilgpt2"],
                       help="LLM model for RAG generation (default: local_healthcare_assistant)")
    parser.add_argument("--quantize", action="store_true",
                       help="Use 4-bit quantization for LLM")
    parser.add_argument("--rebuild-vectorstore", action="store_true",
                       help="Rebuild vector store from scratch")
    parser.add_argument("--interactive", action="store_true",
                       help="Run interactive query mode")
    parser.add_argument("--demo", action="store_true",
                       help="Run demonstration queries")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")

    args = parser.parse_args()

    setup_logging(args.verbose)

    print("🚀 EPIC 3: RAG SETUP WITH LANGCHAIN")
    print("="*60)

    # Task 3.1: Vector Store Setup
    vector_store = run_vector_store_setup(args)

    if not vector_store:
        print("\n❌ Component 3 failed at Task 3.1")
        return 1

    # Task 3.2: RAG Pipeline Setup
    rag_pipeline = run_rag_pipeline_setup(args, vector_store)

    if not rag_pipeline:
        print("\n❌ Component 3 failed at Task 3.2")
        return 1

    # Optional: Run demos or interactive mode
    if args.demo:
        demo_queries(rag_pipeline)

    if args.interactive:
        interactive_query(rag_pipeline)

    print("\n" + "="*60)
    print("🎉 EPIC 3 COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("✅ Task 3.1: Vector store built and functional")
    print("✅ Task 3.2: RAG pipeline operational")

    if not (args.demo or args.interactive):
        print("\n💡 Try these options for more functionality:")
        print("   --demo          : Run demonstration queries")
        print("   --interactive   : Enter interactive query mode")
        print("   --rebuild-vectorstore : Rebuild vector store from scratch")

    return 0

if __name__ == "__main__":
    exit(main())
