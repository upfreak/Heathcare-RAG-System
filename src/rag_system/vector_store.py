"""
FHIR Vector Store Implementation
Task 3.1: Implement Vector Store for FHIR Data
"""

import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

# Try to import optional dependencies
try:
    from langchain_community.vectorstores import FAISS
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_huggingface import HuggingFaceEmbeddings as HuggingFaceEmbeddingsHF
    from langchain.schema import Document
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False
    print("Warning: LangChain not available, using local vector store")

# Import config with fallback for relative import issues
try:
    from ..config import PROCESSED_DATA_DIR, VECTOR_STORES_DIR
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    VECTOR_STORES_DIR = DATA_DIR / "vector_stores"


class LocalVectorStore:
    """Simple local vector store using keyword-based search"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.documents = []
        self.is_built = False

    def add_texts(self, texts: List[str], metadatas: Optional[List[Dict[str, Any]]] = None) -> None:
        """Add texts to the local store"""
        if metadatas is None:
            metadatas = [{}] * len(texts)

        for text, metadata in zip(texts, metadatas):
            self.documents.append({
                "text": text,
                "content": text,
                "metadata": metadata,
                "keywords": self._extract_keywords(text)
            })

        self.is_built = True

    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """Add documents (dicts with content/text and metadata) to the store"""
        for doc in documents:
            text = doc.get("content") or doc.get("text", "")
            metadata = doc.get("metadata", {})
            self.documents.append({
                "text": text,
                "content": text,
                "metadata": metadata,
                "keywords": self._extract_keywords(text)
            })
        self.is_built = True

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract keywords from text for simple matching"""
        # Simple keyword extraction
        words = text.lower().split()
        keywords = []

        # Medical terms and synonyms to look for
        medical_terms = [
            # Conditions
            "diabetes", "hypertension", "asthma", "cancer", "heart", "stroke",
            # Body parts
            "blood", "pressure", "heart", "lung", "respiratory", "brain",
            # Symptoms and issues
            "symptoms", "pain", "fever", "cough", "fatigue", "nausea",
            # Treatments
            "treatment", "medication", "drug", "therapy", "surgery", "injection",
            "medicine", "prescription", "pill", "tablet", "capsule",
            # General medical
            "patient", "condition", "diagnosis", "observation", "vital",
            "health", "medical", "clinical", "hospital", "doctor"
        ]

        for word in words:
            word = word.strip('.,!?()[]')
            # Include words that are in our medical dictionary or are longer than 3 chars
            if word in medical_terms or (len(word) > 3 and any(term in word for term in medical_terms)):
                keywords.append(word)

        # Also include original words that might be medical terms
        for word in words:
            word = word.strip('.,!?()[]')
            if len(word) > 4:  # Include longer words that might be medical
                keywords.append(word)

        return list(set(keywords))  # Remove duplicates

    def similarity_search(self, query: str, k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """Simple similarity search using keyword matching"""
        query_keywords = self._extract_keywords(query.lower())
        results = []

        for doc in self.documents:
            score = self._calculate_similarity(query_keywords, doc["keywords"])
            if score > 0:
                results.append((doc, score))

        # Sort by score and return top k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]

    def _calculate_similarity(self, query_keywords: List[str], doc_keywords: List[str]) -> float:
        """Calculate similarity score between query and document keywords"""
        if not query_keywords:
            return 0.0

        matches = 0
        for qk in query_keywords:
            if qk in doc_keywords:
                matches += 1

        return matches / len(query_keywords)

    def as_retriever(self, search_kwargs: Optional[Dict[str, Any]] = None):
        """Return a retriever-like interface"""
        search_kwargs = search_kwargs or {}
        k = search_kwargs.get("k", 5)

        class LocalRetriever:
            def __init__(self, vectorstore, k):
                self.vectorstore = vectorstore
                self.k = k

            def get_relevant_documents(self, query: str):
                results = self.vectorstore.similarity_search(query, k=self.k)
                # Convert to Document-like objects
                docs = []
                for doc_data, score in results:
                    doc = type('Document', (), {
                        'page_content': doc_data['text'],
                        'metadata': doc_data['metadata']
                    })()
                    docs.append(doc)
                return docs

        return LocalRetriever(self, k)


class FHIRVectorStore:
    """Vector store for FHIR data using LangChain and FAISS or local fallback"""

    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 persist_directory: Optional[str] = None):
        self.embedding_model = embedding_model
        self.persist_directory = Path(persist_directory) if persist_directory else VECTOR_STORES_DIR / "fhir_faiss"

        self.logger = logging.getLogger(__name__)

        # Components
        self.embeddings = None
        self.vectorstore = None
        self.local_store = None
        self.is_built = False
        self.using_local = False

        # Initialize based on available dependencies
        if HAS_LANGCHAIN:
            self._initialize_embeddings()
        else:
            self.logger.info("Using local vector store (no external dependencies)")
            self.local_store = LocalVectorStore()
            self.using_local = True

    def _initialize_embeddings(self):
        """Initialize the embedding model"""
        try:
            # Try the newer HuggingFace embeddings first
            try:
                self.embeddings = HuggingFaceEmbeddingsHF(
                    model_name=self.embedding_model,
                    model_kwargs={'device': 'cpu'},  # Use CPU to avoid GPU memory issues
                    encode_kwargs={'normalize_embeddings': True}
                )
            except ImportError:
                # Fall back to community version
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=self.embedding_model,
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )

            self.logger.info(f"Initialized embeddings with model: {self.embedding_model}")

        except Exception as e:
            self.logger.error(f"Failed to initialize embeddings: {e}")
            self.embeddings = None

    def load_fhir_chunks(self, chunks_file: Optional[str] = None) -> List[Dict[str, Any]]:
        """Load FHIR text chunks from file"""
        if chunks_file is None:
            # Look for text chunks in processed data
            chunks_files = list(PROCESSED_DATA_DIR.glob("text_chunks*.json"))
            if not chunks_files:
                self.logger.error("No text chunks files found in processed data directory")
                return []

            # Use the most recent file (by modification time)
            chunks_file = max(chunks_files, key=lambda f: f.stat().st_mtime)
        else:
            chunks_file = Path(chunks_file)

        try:
            with open(chunks_file, 'r', encoding='utf-8') as f:
                chunks = json.load(f)

            self.logger.info(f"Loaded {len(chunks)} text chunks from {chunks_file}")
            return chunks

        except Exception as e:
            self.logger.error(f"Failed to load chunks from {chunks_file}: {e}")
            return []

    def create_documents(self, chunks: List[Dict[str, Any]]) -> List[Any]:
        """Convert FHIR chunks to LangChain Documents"""
        documents = []

        for chunk in chunks:
            # Create document content
            content = chunk.get("text", "")

            # Create metadata
            metadata = {
                "chunk_id": chunk.get("chunk_id", ""),
                "patient_id": chunk.get("patient_id", ""),
                "chunk_type": chunk.get("chunk_type", ""),
                "source": "fhir_data"
            }

            # Add any additional metadata
            if "metadata" in chunk:
                metadata.update(chunk["metadata"])

            # Create LangChain Document
            doc = Document(
                page_content=content,
                metadata=metadata
            )

            documents.append(doc)

        self.logger.info(f"Created {len(documents)} LangChain documents")
        return documents

    def build_vectorstore(self, chunks: Optional[List[Dict[str, Any]]] = None,
                         save_to_disk: bool = True) -> bool:
        """Build the vector store from FHIR chunks"""
        # Load chunks if not provided
        if chunks is None:
            chunks = self.load_fhir_chunks()

        if not chunks:
            self.logger.error("No chunks available to build vector store")
            return False

        # Use local store if LangChain not available
        if not HAS_LANGCHAIN or self.using_local:
            return self._build_local_vectorstore(chunks)

        # Use LangChain FAISS store

        if not self.embeddings:
            self.logger.error("Embeddings not initialized")
            return False

        try:
            # Load chunks if not provided
            if chunks is None:
                chunks = self.load_fhir_chunks()

            if not chunks:
                self.logger.error("No chunks available to build vector store")
                return False

            # Create documents
            documents = self.create_documents(chunks)

            if not documents:
                self.logger.error("No documents created from chunks")
                return False

            # Build FAISS vector store
            self.logger.info("Building FAISS vector store...")

            self.vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )

            if save_to_disk:
                self.save_vectorstore()

            self.is_built = True
            self.logger.info(f"Successfully built vector store with {len(documents)} documents")
            return True

        except Exception as e:
            self.logger.error(f"Failed to build vector store: {e}")
            return False

    def _build_local_vectorstore(self, chunks: List[Dict[str, Any]]) -> bool:
        """Build local vector store from FHIR chunks"""
        try:
            texts = []
            metadatas = []

            for chunk in chunks:
                texts.append(chunk.get("text", ""))
                metadata = {
                    "chunk_id": chunk.get("chunk_id", ""),
                    "patient_id": chunk.get("patient_id", ""),
                    "chunk_type": chunk.get("chunk_type", ""),
                    "source": "fhir_data"
                }
                # Add any additional metadata
                if "metadata" in chunk:
                    metadata.update(chunk["metadata"])
                metadatas.append(metadata)

            if self.local_store:
                self.local_store.add_texts(texts, metadatas)

            self.is_built = True
            self.logger.info(f"Successfully built local vector store with {len(texts)} documents")
            return True

        except Exception as e:
            self.logger.error(f"Failed to build local vector store: {e}")
            return False

    def load_vectorstore(self, directory: Optional[str] = None) -> bool:
        """Load vector store from disk"""
        if not HAS_LANGCHAIN:
            return False

        load_dir = Path(directory) if directory else self.persist_directory

        try:
            if not load_dir.exists():
                self.logger.warning(f"Vector store directory {load_dir} does not exist")
                return False

            self.logger.info(f"Loading vector store from {load_dir}")

            self.vectorstore = FAISS.load_local(
                str(load_dir),
                self.embeddings,
                allow_dangerous_deserialization=True
            )

            self.is_built = True
            self.logger.info("Vector store loaded successfully")
            return True

        except Exception as e:
            self.logger.error(f"Failed to load vector store: {e}")
            return False

    def save_vectorstore(self, directory: Optional[str] = None) -> bool:
        """Save vector store to disk"""
        if not self.vectorstore:
            self.logger.error("No vector store to save")
            return False

        save_dir = Path(directory) if directory else self.persist_directory

        try:
            save_dir.mkdir(parents=True, exist_ok=True)

            self.vectorstore.save_local(str(save_dir))
            self.logger.info(f"Vector store saved to {save_dir}")
            return True

        except Exception as e:
            self.logger.error(f"Failed to save vector store: {e}")
            return False

    def similarity_search(self, query: str, k: int = 5,
                         filter_dict: Optional[Dict[str, Any]] = None) -> List[Tuple[Any, float]]:
        """Perform similarity search on the vector store"""
        if not self.is_built:
            self.logger.error("Vector store not built")
            return []

        try:
            # Use local store if available
            if self.using_local and self.local_store:
                results = self.local_store.similarity_search(query, k=k)
                # Apply filtering if needed
                if filter_dict:
                    filtered_results = []
                    for doc_data, score in results:
                        if self._matches_filter(doc_data["metadata"], filter_dict):
                            filtered_results.append((doc_data, score))
                            if len(filtered_results) >= k:
                                break
                    return filtered_results[:k]
                return results

            # Use LangChain store
            if not self.vectorstore:
                self.logger.error("LangChain vector store not available")
                return []

            # Perform search
            if filter_dict:
                # FAISS doesn't support metadata filtering directly
                # We'll do it post-search
                docs_and_scores = self.vectorstore.similarity_search_with_score(query, k=k*2)  # Get more results

                # Apply filter
                filtered_results = []
                for doc, score in docs_and_scores:
                    if self._matches_filter(doc.metadata, filter_dict):
                        filtered_results.append((doc, score))
                        if len(filtered_results) >= k:
                            break

                return filtered_results[:k]
            else:
                return self.vectorstore.similarity_search_with_score(query, k=k)

        except Exception as e:
            self.logger.error(f"Similarity search failed: {e}")
            return []

    def as_retriever(self, search_kwargs: Optional[Dict[str, Any]] = None):
        """Return a retriever-like interface"""
        search_kwargs = search_kwargs or {}
        k = search_kwargs.get("k", 5)

        class FHIRRetriever:
            def __init__(self, vectorstore, k):
                self.vectorstore = vectorstore
                self.k = k

            def get_relevant_documents(self, query: str):
                results = self.vectorstore.similarity_search(query, k=self.k)
                # Convert results to Document-like objects
                docs = []
                for result, score in results:
                    if self.vectorstore.using_local:
                        # Local store returns dict
                        doc = type('Document', (), {
                            'page_content': result['text'],
                            'metadata': result['metadata']
                        })()
                    else:
                        # LangChain store returns Document objects
                        doc = result
                    docs.append(doc)
                return docs

        return FHIRRetriever(self, k)

    def _matches_filter(self, metadata: Dict[str, Any], filter_dict: Dict[str, Any]) -> bool:
        """Check if document metadata matches filter criteria"""
        for key, value in filter_dict.items():
            if key not in metadata or metadata[key] != value:
                return False
        return True

    def get_relevant_context(self, query: str, k: int = 5,
                           filter_dict: Optional[Dict[str, Any]] = None) -> str:
        """Get concatenated relevant context for a query"""
        results = self.similarity_search(query, k=k, filter_dict=filter_dict)

        if not results:
            return ""

        # Concatenate the content of relevant documents
        contexts = []
        for doc, score in results:
            # Handle both LangChain documents and local store dictionaries
            if self.using_local:
                content = doc.get('text', '')
            else:
                content = doc.page_content
            context = f"[Score: {score:.3f}] {content}"
            contexts.append(context)

        combined_context = "\n\n".join(contexts)
        return combined_context

    def add_documents(self, documents: List[Any]) -> bool:
        """Add new documents to the vector store"""
        if not self.vectorstore:
            self.logger.error("Vector store not initialized")
            return False

        try:
            self.vectorstore.add_documents(documents)
            self.logger.info(f"Added {len(documents)} documents to vector store")
            return True

        except Exception as e:
            self.logger.error(f"Failed to add documents: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        stats = {
            "is_built": self.is_built,
            "embedding_model": self.embedding_model,
            "persist_directory": str(self.persist_directory),
            "has_langchain": HAS_LANGCHAIN,
            "using_local": self.using_local
        }

        # Get document count based on store type
        if self.using_local and self.local_store:
            stats["document_count"] = len(self.local_store.documents)
        elif self.vectorstore:
            try:
                # Get approximate document count for LangChain store
                stats["document_count"] = len(self.vectorstore.index_to_docstore_id) if hasattr(self.vectorstore, 'index_to_docstore_id') else "unknown"
            except:
                stats["document_count"] = "unknown"
        else:
            stats["document_count"] = 0

        return stats

    def search_by_patient(self, patient_id: str, k: int = 10) -> List[Tuple[Any, float]]:
        """Search for documents related to a specific patient"""
        return self.similarity_search(
            query=f"information about patient {patient_id}",
            k=k,
            filter_dict={"patient_id": patient_id}
        )

    def search_by_condition(self, condition: str, k: int = 10) -> List[Tuple[Any, float]]:
        """Search for documents related to a specific medical condition"""
        return self.similarity_search(
            query=f"patients with {condition}",
            k=k
        )

    def find_similar_patients(self, patient_description: str, k: int = 5) -> List[Tuple[Any, float]]:
        """Find patients with similar conditions or profiles"""
        return self.similarity_search(
            query=f"patients similar to: {patient_description}",
            k=k
        )

    def cleanup(self):
        """Clean up vector store resources"""
        if self.vectorstore:
            del self.vectorstore
            self.vectorstore = None

        if self.embeddings:
            del self.embeddings
            self.embeddings = None

        self.is_built = False
        self.logger.info("Vector store resources cleaned up")
