"""
RAG Pipeline Implementation
Task 3.2: Build RAG Pipeline
"""

import json
import logging
from typing import List, Dict, Any, Optional, Union
from pathlib import Path

# Try to import optional dependencies
try:
    from langchain.chains import RetrievalQA
    from langchain.prompts import PromptTemplate
    from langchain.schema import BaseLanguageModel, Document
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False
    print("Warning: LangChain not available, RAG functionality disabled")

# Import with fallback for relative import issues
from .vector_store import FHIRVectorStore
try:
    from ..llm_finetuning.model_setup import LLMSetup
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "llm_finetuning"))
    from model_setup import LLMSetup

class RAGPipeline:
    """RAG Pipeline combining retrieval and generation for healthcare queries"""

    def __init__(self, vector_store: Optional[FHIRVectorStore] = None,
                 llm_setup: Optional[LLMSetup] = None):
        self.logger = logging.getLogger(__name__)

        # Components
        self.vector_store = vector_store
        self.llm_setup = llm_setup
        self.qa_chain = None
        self.is_initialized = False

        # Default settings
        self.default_k = 5
        self.max_context_length = 2000  # Characters

    def initialize(self) -> bool:
        """Initialize the RAG pipeline"""
        if not self.vector_store or not self.vector_store.is_built:
            self.logger.error("Vector store not available or not built")
            return False

        if not self.llm_setup or not self.llm_setup.is_loaded:
            self.logger.error("LLM not available or not loaded")
            return False

        try:
            # Use LangChain RAG chain if available, otherwise simplified approach
            if HAS_LANGCHAIN and not self.vector_store.using_local:
                self._initialize_langchain_rag()
            else:
                self.logger.info("Using simplified RAG approach (LangChain not available)")
                self.is_initialized = True

            self.logger.info("RAG pipeline initialized successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to initialize RAG pipeline: {e}")
            return False

    def _initialize_langchain_rag(self):
        """Initialize proper LangChain RAG pipeline"""
        try:
            # Create LangChain-compatible LLM
            langchain_llm = self._create_langchain_llm()

            # Create retriever from vector store
            retriever = self.vector_store.vectorstore.as_retriever(
                search_kwargs={"k": self.default_k}
            )

            # Create the specified prompt template
            prompt_template = PromptTemplate(
                template="Based on retrieved context: {context}, answer: {question}",
                input_variables=["context", "question"]
            )

            # Create RetrievalQA chain
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=langchain_llm,
                chain_type="stuff",  # Simple concatenation of retrieved docs
                retriever=retriever,
                chain_type_kwargs={"prompt": prompt_template},
                return_source_documents=True,
                verbose=False  # Reduce logging
            )

            self.logger.info("LangChain RAG pipeline initialized with RetrievalQA chain")

        except Exception as e:
            self.logger.warning(f"Failed to initialize LangChain RAG, falling back to simplified: {e}")
            # Will fall back to simplified approach

    def _create_langchain_llm(self) -> Any:
        """Create a LangChain-compatible LLM wrapper"""
        try:
            from langchain.llms.base import BaseLLM
            from langchain.schema import LLMResult, Generation

            class FHIRLLM(BaseLLM):
                """Custom LangChain LLM wrapper for our FHIR LLM"""

                model_setup: LLMSetup

                def __init__(self, model_setup: LLMSetup):
                    super().__init__()
                    self.model_setup = model_setup

                @property
                def _llm_type(self) -> str:
                    return "fhir_llm"

                def _generate(self, prompts: List[str], stop: Optional[List[str]] = None) -> LLMResult:
                    generations = []

                    for prompt in prompts:
                        try:
                            response = self.model_setup.generate_response(
                                prompt,
                                max_new_tokens=512,
                                temperature=0.3  # Lower temperature for factual responses
                            )

                            if response:
                                # Apply stop words if provided
                                if stop:
                                    for stop_word in stop:
                                        if stop_word in response:
                                            response = response.split(stop_word)[0]

                                generation = Generation(text=response)
                            else:
                                generation = Generation(text="I apologize, but I cannot generate a response at this time.")

                            generations.append([generation])

                        except Exception as e:
                            self.logger.error(f"Error generating response: {e}")
                            generations.append([Generation(text="An error occurred during generation.")])

                    return LLMResult(generations=generations)

            return FHIRLLM(self.llm_setup)

        except Exception as e:
            self.logger.error(f"Failed to create LangChain LLM: {e}")
            raise

    def _create_prompt_template(self) -> Any:
        """Create the RAG prompt template"""
        template = """You are a helpful healthcare assistant with access to patient medical records. Use the following retrieved context to answer the user's question accurately and professionally.

Retrieved patient information:
{context}

Question: {question}

Instructions:
- Base your answer only on the provided context
- If the context doesn't contain enough information to fully answer, say so clearly
- Be professional, accurate, and concise
- Do not make up medical information
- If discussing treatment or diagnosis, emphasize consulting healthcare providers
- Format patient-specific information clearly

Answer:"""

        return PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

    def query(self, question: str, k: Optional[int] = None,
              filter_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute a RAG query"""
        if not self.is_initialized:
            return {
                "success": False,
                "error": "RAG pipeline not initialized",
                "answer": "The system is not ready to process queries."
            }

        try:
            # Use LangChain chain if available
            if self.qa_chain and HAS_LANGCHAIN:
                result = self._query_with_langchain(question)
            else:
                result = self._query_simplified(question, k, filter_dict)

            # Add JSON formatting post-processing
            if result["success"]:
                result["json_output"] = self._format_json_output(result, question)

            return result

        except Exception as e:
            self.logger.error(f"Query failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "answer": "An error occurred while processing your query."
            }

    def _query_with_langchain(self, question: str) -> Dict[str, Any]:
        """Query using LangChain RetrievalQA chain"""
        try:
            # Run the chain
            chain_result = self.qa_chain({"query": question})

            answer = chain_result.get("result", "").strip()
            source_docs = chain_result.get("source_documents", [])

            return {
                "success": True,
                "answer": answer,
                "context_used": len(source_docs) > 0,
                "sources": len(source_docs),
                "source_info": self._format_source_info(source_docs),
                "chain_type": "langchain_retrievalqa"
            }

        except Exception as e:
            self.logger.warning(f"LangChain query failed, falling back to simplified: {e}")
            return self._query_simplified(question)

    def _query_simplified(self, question: str, k: Optional[int] = None,
                         filter_dict: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Simplified query method for fallback"""
        # Get relevant context
        context = self._get_context(question, k=k or self.default_k, filter_dict=filter_dict)

        if not context:
            return {
                "success": False,
                "error": "No relevant context found",
                "answer": "I couldn't find relevant patient information to answer your question."
            }

        # Format prompt manually for more control
        prompt = self._create_query_prompt(context, question)

        # Generate response using local LLM
        response = self.llm_setup.generate_response(
            prompt,
            max_new_tokens=512,
            temperature=0.3
        )

        if not response:
            return {
                "success": False,
                "error": "Failed to generate response",
                "answer": "I apologize, but I cannot generate a response at this time."
            }

        # Get source documents for transparency
        source_docs = self._get_source_documents(question, k=k or self.default_k, filter_dict=filter_dict)

        return {
            "success": True,
            "answer": response.strip(),
            "context_used": len(context) > 0,
            "sources": len(source_docs),
            "source_info": self._format_source_info(source_docs),
            "chain_type": "simplified_rag"
        }

    def _get_context(self, question: str, k: int = 5,
                    filter_dict: Optional[Dict[str, Any]] = None) -> str:
        """Get relevant context for the query"""
        if not self.vector_store:
            return ""

        return self.vector_store.get_relevant_context(question, k=k, filter_dict=filter_dict)

    def _get_source_documents(self, question: str, k: int = 5,
                            filter_dict: Optional[Dict[str, Any]] = None) -> List[Any]:
        """Get source documents for transparency"""
        if not self.vector_store:
            return []

        results = self.vector_store.similarity_search(question, k=k, filter_dict=filter_dict)
        # Handle both LangChain documents and local store dictionaries
        documents = []
        for result, score in results:
            if self.vector_store.using_local:
                # Local store returns dictionaries directly
                documents.append(result)
            else:
                # LangChain store returns Document objects
                documents.append(result)
        return documents

    def _create_query_prompt(self, context: str, question: str) -> str:
        """Create the query prompt with context"""
        prompt = f"""You are a helpful healthcare assistant with access to patient medical records. Use the following retrieved context to answer the user's question accurately and professionally.

Retrieved patient information:
{context}

Question: {question}

Instructions:
- Base your answer only on the provided context
- If the context doesn't contain enough information to fully answer, say so clearly
- Be professional, accurate, and concise
- Do not make up medical information
- If discussing treatment or diagnosis, emphasize consulting healthcare providers
- Format patient-specific information clearly

Answer:"""

        return prompt

    def _format_source_info(self, source_docs: List[Any]) -> List[Dict[str, Any]]:
        """Format source document information for response"""
        sources = []

        for doc in source_docs:
            # Handle both LangChain documents and local store dictionaries
            if hasattr(doc, 'metadata') and hasattr(doc, 'page_content'):
                # LangChain Document
                metadata = doc.metadata
                content = doc.page_content
            elif isinstance(doc, dict) and 'metadata' in doc and 'text' in doc:
                # Local store format
                metadata = doc['metadata']
                content = doc['text']
            else:
                # Fallback
                continue

            source_info = {
                "chunk_id": metadata.get("chunk_id", ""),
                "patient_id": metadata.get("patient_id", ""),
                "chunk_type": metadata.get("chunk_type", ""),
                "content_preview": content[:100] + "..." if len(content) > 100 else content
            }
            sources.append(source_info)

        return sources

    def _format_json_output(self, result: Dict[str, Any], original_query: str) -> Dict[str, Any]:
        """Format query results as structured JSON output"""
        try:
            # Extract patient information from answer and sources
            patients = []
            answer_text = result.get("answer", "")
            source_info = result.get("source_info", [])

            # Look for patient mentions in the answer and sources
            patient_mentions = self._extract_patient_mentions(answer_text, source_info)

            # Format each patient
            for patient_data in patient_mentions:
                patient_entry = {
                    "id": patient_data.get("id", "unknown"),
                    "details": patient_data.get("details", ""),
                    "confidence": patient_data.get("confidence", 0.0)
                }
                patients.append(patient_entry)

            # If no specific patients found, provide general response
            if not patients:
                patients.append({
                    "id": "general",
                    "details": answer_text[:200] + "..." if len(answer_text) > 200 else answer_text,
                    "confidence": 0.5
                })

            # Create structured JSON output
            json_output = {
                "query": original_query,
                "patients": patients,
                "total_patients": len(patients),
                "response_summary": answer_text[:100] + "..." if len(answer_text) > 100 else answer_text,
                "sources_used": len(source_info),
                "query_type": self._classify_query_type(original_query)
            }

            return json_output

        except Exception as e:
            self.logger.warning(f"JSON formatting failed: {e}")
            return {
                "query": original_query,
                "patients": [],
                "error": "Failed to format JSON output"
            }

    def _extract_patient_mentions(self, answer: str, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract patient mentions from answer and sources"""
        patients = []

        # Extract from sources first (more reliable)
        for source in sources:
            patient_id = source.get("patient_id", "")
            chunk_type = source.get("chunk_type", "")
            content = source.get("content_preview", "")

            if patient_id and patient_id != "":
                # Check if we already have this patient
                existing_patient = next((p for p in patients if p["id"] == patient_id), None)

                if existing_patient:
                    # Add more details
                    existing_patient["details"] += f" {content}"
                    existing_patient["confidence"] = min(1.0, existing_patient["confidence"] + 0.2)
                else:
                    # New patient
                    patients.append({
                        "id": patient_id,
                        "details": f"{chunk_type}: {content}",
                        "confidence": 0.8 if "summary" in chunk_type else 0.6
                    })

        # If no patients found in sources, try to extract from answer
        if not patients:
            # Look for patterns like "Patient X" or "patient with ID"
            import re
            patient_patterns = [
                r'patient\s+(\w+)',
                r'Patient\s+(\w+)',
                r'patient\s+ID\s*(\w+)',
                r'ID\s*(\w+)'
            ]

            for pattern in patient_patterns:
                matches = re.findall(pattern, answer, re.IGNORECASE)
                for match in matches:
                    if len(match) > 2:  # Avoid short matches
                        patients.append({
                            "id": match,
                            "details": answer[:150] + "..." if len(answer) > 150 else answer,
                            "confidence": 0.4
                        })

        return patients

    def _classify_query_type(self, query: str) -> str:
        """Classify the type of query for JSON output"""
        query_lower = query.lower()

        if any(word in query_lower for word in ["find", "search", "show", "list"]):
            if "patient" in query_lower:
                return "patient_search"
            return "information_retrieval"

        elif any(word in query_lower for word in ["what", "how", "explain", "define"]):
            return "factual_query"

        elif any(word in query_lower for word in ["diabetes", "hypertension", "asthma", "condition"]):
            return "medical_condition_query"

        else:
            return "general_query"

    def batch_query(self, questions: List[str], k: int = 5) -> List[Dict[str, Any]]:
        """Process multiple queries in batch"""
        results = []

        for question in questions:
            result = self.query(question, k=k)
            results.append(result)

        return results

    def query_by_patient(self, patient_id: str, question: str) -> Dict[str, Any]:
        """Query specifically about a patient"""
        return self.query(question, filter_dict={"patient_id": patient_id})

    def find_similar_patients(self, description: str, k: int = 5) -> List[Dict[str, Any]]:
        """Find patients similar to a description"""
        if not self.vector_store:
            return []

        results = self.vector_store.find_similar_patients(description, k=k)

        patients = []
        for doc, score in results:
            patient_info = {
                "patient_id": doc.metadata.get("patient_id", ""),
                "similarity_score": score,
                "matching_content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "chunk_type": doc.metadata.get("chunk_type", "")
            }
            patients.append(patient_info)

        return patients

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Get pipeline statistics"""
        stats = {
            "is_initialized": self.is_initialized,
            "has_vector_store": self.vector_store is not None,
            "has_llm": self.llm_setup is not None,
            "default_k": self.default_k,
            "max_context_length": self.max_context_length
        }

        if self.vector_store:
            stats["vector_store_stats"] = self.vector_store.get_stats()

        if self.llm_setup:
            stats["llm_stats"] = self.llm_setup.get_model_info()

        return stats

    def save_pipeline(self, directory: str) -> bool:
        """Save the pipeline configuration"""
        try:
            save_dir = Path(directory)
            save_dir.mkdir(parents=True, exist_ok=True)

            config = {
                "pipeline_type": "fhir_rag",
                "default_k": self.default_k,
                "max_context_length": self.max_context_length,
                "vector_store_config": self.vector_store.get_stats() if self.vector_store else None,
                "llm_config": self.llm_setup.get_model_info() if self.llm_setup else None
            }

            config_file = save_dir / "rag_pipeline_config.json"
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)

            self.logger.info(f"Pipeline configuration saved to {config_file}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to save pipeline: {e}")
            return False

    def load_pipeline(self, directory: str) -> bool:
        """Load pipeline from saved configuration"""
        try:
            config_file = Path(directory) / "rag_pipeline_config.json"

            if not config_file.exists():
                self.logger.error(f"Pipeline config not found: {config_file}")
                return False

            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)

            self.default_k = config.get("default_k", 5)
            self.max_context_length = config.get("max_context_length", 2000)

            self.logger.info(f"Pipeline configuration loaded from {config_file}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to load pipeline: {e}")
            return False

    def test_pipeline(self) -> Dict[str, Any]:
        """Test the pipeline with sample queries"""
        test_queries = [
            "What medical conditions does the patient have?",
            "Find patients with diabetes",
            "What medications are prescribed?",
            "Show me patient information"
        ]

        self.logger.info("Testing RAG pipeline with sample queries...")

        results = []
        for query in test_queries:
            result = self.query(query)
            results.append({
                "query": query,
                "success": result["success"],
                "response_length": len(result.get("answer", ""))
            })

        success_rate = sum(1 for r in results if r["success"]) / len(results)

        test_results = {
            "total_queries": len(test_queries),
            "successful_queries": sum(1 for r in results if r["success"]),
            "success_rate": success_rate,
            "average_response_length": sum(r["response_length"] for r in results) / len(results),
            "query_results": results
        }

        self.logger.info(f"Pipeline test completed: {success_rate:.1%} success rate")
        return test_results

    def cleanup(self):
        """Clean up pipeline resources"""
        if self.qa_chain:
            del self.qa_chain
            self.qa_chain = None

        if self.vector_store:
            self.vector_store.cleanup()

        if self.llm_setup:
            self.llm_setup.unload_model()

        self.is_initialized = False
        self.logger.info("RAG pipeline resources cleaned up")
