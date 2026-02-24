# FHIR RAG Healthcare AI - Architecture Documentation

## Overview

This document describes the architecture of the FHIR RAG Healthcare AI system, a comprehensive healthcare data processing and retrieval-augmented generation (RAG) platform designed for privacy-preserving medical AI applications.

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    FHIR RAG Healthcare AI                       │
│                     System Architecture                         │
└─────────────────┬───────────────────────────────────────────────┘
                  │
        ┌─────────┴─────────┐
        │   Data Layer      │
        │                   │
        │ • FHIR Bundles    │
        │ • Processed Data  │
        │ • Vector Stores   │
        └───────────────────┘
                  │
        ┌─────────┼─────────┐
        │   Processing      │
        │   Pipeline        │
        └─────────┼─────────┘
                  │
        ┌─────────┴─────────┐
        │  AI/ML Layer      │
        │                   │
        │ • Local LLM       │
        │ • RAG Pipeline    │
        │ • Evaluation      │
        └───────────────────┘
                  │
        ┌─────────┼─────────┐
        │  Application      │
        │  Interface        │
        └─────────┼─────────┘
                  │
        ┌─────────┴─────────┐
        │   Testing &       │
        │   Deployment      │
        │                   │
        │ • Unit Tests      │
        │ • Docker          │
        │ • Performance     │
        └───────────────────┘
```

## Detailed Component Architecture

### 1. Data Layer

#### FHIR Data Sources
- **Input**: Synthetic FHIR bundles in JSON format
- **Structure**: Patient, Condition, Observation, Medication resources
- **Volume**: Scalable from 100 to 1000+ patient records
- **Storage**: Local filesystem with structured directories

#### Processed Data
- **Format**: Pandas DataFrames with normalized medical data
- **Features**: Patient demographics, medical conditions, observations
- **Indexing**: Patient ID, resource type, timestamps
- **Persistence**: CSV format with metadata

#### Vector Stores
- **Technology**: Local keyword-based search (fallback implementation)
- **Embeddings**: Sentence transformers (when available)
- **Indexing**: Text chunks with metadata
- **Query**: Semantic and keyword-based retrieval

### 2. Processing Pipeline

#### FHIR Generator (`src/fhir_generator/`)
```
FHIRGenerator
├── generate_patients() → List[Patient]
├── create_fhir_bundle() → FHIR Bundle JSON
├── save_bundles() → File persistence
└── generate_and_save() → Generate and persist to disk

FHIRValidator
├── validate_bundle() → Schema validation
├── validate_directory() → Batch validation
└── print_validation_report() → Report output
```

#### Data Processor (`src/preprocessor/`)
```
FHIRProcessor
├── process_bundle() → Normalized records
├── process_directory() → Batch processing
└── create_dataframe() → Pandas DataFrame
```

#### Text Chunker (`src/preprocessor/`)
```
TextChunker
├── create_patient_summary() → Patient text segments
├── create_condition_chunks() → Medical condition chunks
├── create_observation_chunks() → Observation chunks
├── chunk_text_by_length() → Text segmentation
├── create_all_chunks() → Generate all chunk types
└── validate_chunks() → Chunk quality validation
```

### 3. AI/ML Layer

#### Local Healthcare Assistant (`src/llm_finetuning/`)
```
LocalHealthcareAssistant
├── knowledge_base: Dict[str, Any]
├── generate_response() → Healthcare answers
├── test_basic_inference() → Performance validation
└── _match_healthcare_topic() → Topic classification
```

#### RAG Pipeline (`src/rag_system/`)
```
RAGPipeline
├── initialize() → Component setup
├── query() → RAG processing
├── batch_query() → Bulk query processing
├── query_by_patient() → Patient-specific queries
├── test_pipeline() → Performance evaluation
└── get_pipeline_stats() → Pipeline metrics
```

#### Vector Store (`src/rag_system/`)
```
LocalVectorStore
├── add_texts() → Add text documents
├── add_documents() → Index building
├── similarity_search() → Keyword-based retrieval
└── as_retriever() → LangChain-compatible retriever

FHIRVectorStore
├── build_vectorstore() → Create FAISS/local index
├── load_fhir_chunks() → Load processed data
├── similarity_search() → Semantic retrieval
├── search_by_patient() → Patient-specific search
├── search_by_condition() → Condition-specific search
└── get_stats() → Index statistics
```

### 4. Application Interface

#### CLI Application (`cli_app.py`)
```
FHIRCLIApp
├── initialize() → System startup
├── run_query() → RAG queries
└── run_analytics_query() → Data analytics
```

#### Streamlit Web Application (`app.py`)
```
main() → Application entry point
├── initialize_components() → System startup
├── query_tab() → Q&A interface
├── analytics_tab() → Data visualizations
├── patients_tab() → Patient browser
└── about_tab() → System information
```

#### API Structure
- Command-line arguments parsing
- Query processing pipeline
- Analytics computation
- Error handling and logging

### 5. Testing Infrastructure

#### Unit Tests (`tests/unit/`)
- Component-level testing
- Mock dependencies for isolation
- Edge case validation
- Performance benchmarks

#### Integration Tests (`tests/integration/`)
- End-to-end pipeline validation
- Component interaction testing
- RAG evaluation metrics
- Cross-module dependencies

#### Performance Tests (`tests/performance/`)
- Benchmarking suite
- Memory usage monitoring
- Latency measurements
- Scalability testing

## Data Flow Architecture

### 1. Data Ingestion Flow

```
Raw FHIR Bundles
        ↓
FHIR Validator → Schema Validation
        ↓
FHIR Processor → Normalized Records
        ↓
DataFrame Creation → Structured Data
        ↓
Text Chunker → RAG Chunks
        ↓
Vector Store → Indexed Documents
```

### 2. Query Processing Flow

```
User Query
        ↓
Query Parser → Intent Classification
        ↓
RAG Pipeline → Context Retrieval
        ↓
Local LLM → Answer Generation
        ↓
Response Formatter → Structured Output
        ↓
Analytics Engine → Data Insights
```

### 3. Testing Flow

```
Test Suite
        ↓
Unit Tests → Component Validation
        ↓
Integration Tests → Pipeline Validation
        ↓
Performance Tests → Benchmarking
        ↓
RAG Evaluation → Quality Metrics
        ↓
Coverage Reports → Quality Assurance
```

## Security and Privacy Architecture

### Data Protection
- **Local Processing**: All data remains on local machine
- **No External APIs**: No data sent to cloud services
- **Encryption**: Optional local encryption for sensitive data
- **Access Control**: File system permissions

### Privacy Considerations
- **HIPAA Compliance**: Designed for healthcare data handling
- **Anonymization**: Synthetic data generation
- **Audit Logging**: Query and access logging
- **Data Minimization**: Only necessary data retention

## Deployment Architecture

### Docker Containerization

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["python", "demo.py"]
```

### Docker Compose Services

```yaml
services:
  healthcare-rag-ai:
    build: .
    volumes:
      - ./data:/app/data
    ports:
      - "8501:8501"
    healthcheck:
      test: ["CMD", "python", "-c", "import sys; sys.path.insert(0, 'src'); from config import *"]
```

### Local Development Setup

```
Project Root
├── src/                    # Source code
├── tests/                  # Test suites
├── data/                   # Data storage
├── docs/                   # Documentation
├── requirements.txt        # Dependencies
├── Dockerfile             # Container config
├── docker-compose.yml     # Orchestration
└── deploy.sh             # Deployment script
```

## Performance Characteristics

### Target Metrics
- **Query Latency**: < 5 seconds for complex queries
- **Memory Usage**: < 8GB RAM for RTX 4070
- **Storage**: < 5GB total container size
- **Startup Time**: < 30 seconds container initialization

### Scaling Considerations
- **Data Volume**: 100-1000+ patient records
- **Query Load**: 10-50 queries per minute
- **Concurrent Users**: 1-5 simultaneous users
- **Response Time**: Sub-second for simple queries

## Monitoring and Observability

### Logging Architecture
- **Structured Logging**: JSON format with timestamps
- **Log Levels**: DEBUG, INFO, WARNING, ERROR
- **Component Isolation**: Separate logs per module
- **Performance Metrics**: Query timing and resource usage

### Health Checks
- **Container Health**: Docker health checks
- **Component Status**: Individual module validation
- **Data Integrity**: Checksum validation for stored data
- **Performance Monitoring**: Real-time metrics collection

## Future Extensibility

### Modular Design Benefits
- **Plugin Architecture**: New LLM models can be added
- **Data Source Integration**: Additional healthcare data formats
- **UI Frameworks**: Web interface (Streamlit) integration
- **API Endpoints**: REST API for external integration

### Scaling Opportunities
- **Distributed Processing**: Multi-container deployment
- **Cloud Migration**: Optional cloud deployment paths
- **Advanced RAG**: Multi-modal retrieval and generation
- **Federated Learning**: Privacy-preserving model training

---

## Component Interaction Diagram

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   CLI App       │────│   RAG Pipeline   │────│  Local Vector   │
│                 │    │                  │    │    Store        │
│ • Query Input   │    │ • Context Retr.  │    │                 │
│ • Analytics     │    │ • LLM Generation │    │ • Document      │
│ • Display       │    │ • Response Format│    │   Indexing      │
└─────────────────┘    └──────────────────┘    └─────────────────┘
         │                        │                        │
         └────────────────────────┼────────────────────────┘
                                  │
                    ┌─────────────┴─────────────┐
                    │     Local Healthcare     │
                    │       Assistant          │
                    │                          │
                    │ • Medical Knowledge      │
                    │ • Response Generation    │
                    │ • Fallback Processing    │
                    └───────────────────────────┘
```

This architecture ensures a robust, scalable, and privacy-preserving healthcare AI system that can run completely locally while maintaining high performance and extensibility.
