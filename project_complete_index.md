# 🏥 Healthcare AI Project - Complete System Index & Architecture

## 📋 Project Overview

This is a comprehensive **Healthcare AI Assistant** system built with 6 interconnected components that provide end-to-end healthcare data processing, AI model fine-tuning, RAG-based Q&A, web/CLI interfaces, comprehensive testing, and production deployment.

## 🏗️ System Architecture

### **High-Level Architecture**
```
┌─────────────────────────────────────────────────────────────────────┐
│                    Healthcare AI Assistant System                    │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐   │
│  │Component│  │Component│  │Component│  │Component│  │Component│   │
│  │   1     │  │   2     │  │   3     │  │   4     │  │   5     │   │
│  │Data Proc│  │LLM Fine-│  │  RAG    │  │Application│ │Testing &│   │
│  │         │  │ Tuning  │  │ Pipeline│  │          │ │Evaluation│   │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘  └─────────┘   │
│           ┌─────────────────────────────────────────────────┐       │
│           │              Component 6: Deployment            │       │
│           │           Docker + Orchestration                │       │
│           └─────────────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Complete File Structure & Organization

### **Root Directory Files**
| File | Purpose | Key Methods |
|------|---------|-------------|
| `main.py` | Data processing entry point | `run_task_1_1()`, `run_task_1_2()` |
| `run_component2.py` | LLM fine-tuning entry point | `run_llm_setup()`, `run_fine_tuning()` |
| `run_component3.py` | RAG setup entry point | `run_vector_store_setup()`, `run_rag_pipeline_setup()` |
| `run_component5_tests.py` | Testing orchestration | `main()` - runs all test suites |
| `demo.py` | End-to-end demonstration | Complete pipeline demo |
| `app.py` | Streamlit web application | `main()` - web interface |
| `cli_app.py` | Command-line interface | `main()` - CLI interface |
| `llm_service.py` | LLM microservice | `initialize_llm()`, `query()` |

### **Source Code Structure (`src/`)**
```
src/
├── config.py                           # Shared configuration
├── fhir_generator/
│   ├── __init__.py
│   ├── generator.py                    # FHIRGenerator class
│   └── validator.py                    # FHIRValidator class
├── llm_finetuning/
│   ├── __init__.py
│   ├── model_setup.py                  # LLMSetup, LocalHealthcareAssistant
│   ├── fine_tuner.py                   # LLMFineTuner class
│   ├── llm_client.py                   # LLMClient for service communication
│   └── dataset_prep.py                 # HealthcareDataset class
├── preprocessor/
│   ├── __init__.py
│   ├── processor.py                    # FHIRProcessor class
│   └── text_chunker.py                 # TextChunker class
└── rag_system/
    ├── __init__.py
    ├── rag_pipeline.py                 # RAGPipeline class
    └── vector_store.py                 # LocalVectorStore, FHIRVectorStore
```

### **Testing Structure (`tests/`)**
```
tests/
├── conftest.py                         # Pytest fixtures and configuration
├── unit/                               # Unit tests
│   ├── test_config.py
│   ├── test_fhir_generator.py
│   ├── test_llm.py
│   ├── test_preprocessor.py
│   └── test_rag_system.py
├── integration/                        # Integration tests
│   ├── test_end_to_end.py
│   └── test_rag_evaluation.py
└── performance/                        # Performance tests
    └── test_benchmarking.py
```

### **Data Directory Structure**
```
data/
├── fhir_bundles/                       # Raw FHIR JSON files (200 files)
├── processed/                          # Processed CSV and JSON
│   ├── processed_fhir_data_*.csv       # Structured patient data
│   └── text_chunks_*.json              # RAG-ready text chunks
├── llm/                                # LLM training data and models
│   ├── datasets/                       # Training datasets
│   └── fine_tuned/                     # Fine-tuned model checkpoints
│       ├── healthcare_assistant/       # Original fine-tuned model
│       └── qwen_healthcare/            # Qwen fine-tuned model
├── vector_stores/                      # FAISS vector indices
└── rag_models/                         # RAG model artifacts
```

### **Documentation Structure (`docs/`)**
```
docs/
├── architecture.md                     # Technical architecture details
├── setup_guide.md                      # Installation and usage guide
└── portfolio.md                        # Project showcase and metrics
```

---

## 🔄 Component 1: Data Processing - Detailed Workflow

### **Files Involved:**
- `main.py` - Entry point and orchestration
- `src/config.py` - Configuration constants
- `src/fhir_generator/generator.py` - Synthetic data creation
- `src/fhir_generator/validator.py` - FHIR compliance checking
- `src/preprocessor/processor.py` - Data extraction and structuring
- `src/preprocessor/text_chunker.py` - Text segmentation for RAG

### **Data Flow:**
```
Raw Input → FHIRGenerator → Validation → FHIRProcessor → TextChunker → Storage
    ↓            ↓              ↓            ↓              ↓          ↓
main.py → generator.py → validator.py → processor.py → chunker.py → JSON/CSV
```

### **Key Methods & Classes:**

#### **FHIRGenerator (`src/fhir_generator/generator.py`)**
- `__init__(seed=None)` - Initialize with random seed
- `generate_patient()` - Create single patient record
- `generate_patients(num_patients)` - Create multiple patients
- `generate_and_save(num_patients)` - Generate and persist to disk
- `create_patient_bundle(patient_data)` - Create FHIR bundle

#### **FHIRValidator (`src/fhir_generator/validator.py`)**
- `validate_bundle(bundle)` - Check FHIR compliance
- `validate_patient(patient)` - Validate patient resource
- `check_required_fields(resource)` - Field validation
- `validate_references(bundle)` - Cross-reference validation

#### **FHIRProcessor (`src/preprocessor/processor.py`)**
- `__init__()` - Initialize processor
- `process_bundle(bundle)` - Extract structured data
- `extract_patient_data(bundle)` - Patient information extraction
- `extract_condition_data(bundle)` - Medical condition extraction
- `extract_observation_data(bundle)` - Vital signs extraction
- `extract_medication_data(bundle)` - Medication extraction

#### **TextChunker (`src/preprocessor/text_chunker.py`)**
- `__init__(chunk_size=512, overlap=50)` - Initialize chunker
- `chunk_text(text, method='sentence')` - Split text into chunks
- `create_chunks_from_patients(patient_data)` - Patient-based chunking
- `save_chunks(chunks, filename)` - Persist chunks to disk
- `load_chunks(filename)` - Load chunks from disk

### **Execution Flow:**
1. `main.py` calls `run_task_1_1()` for data generation
2. `FHIRGenerator` creates synthetic patient data
3. `FHIRValidator` ensures data compliance
4. `main.py` calls `run_task_1_2()` for processing
5. `FHIRProcessor` extracts structured information
6. `TextChunker` creates RAG-ready text segments

---

## 🤖 Component 2: LLM Fine-tuning - Detailed Workflow

### **Files Involved:**
- `run_component2.py` - Entry point
- `src/llm_finetuning/model_setup.py` - Model management (LLMSetup, LocalHealthcareAssistant)
- `src/llm_finetuning/fine_tuner.py` - Training orchestration (LLMFineTuner)
- `src/llm_finetuning/llm_client.py` - Service communication (LLMClient, LLMServiceClient, FallbackLLMClient)
- `src/llm_finetuning/dataset_prep.py` - Training data preparation (HealthcareDataset)

### **Model Types:**
```
LLMSetup (model_setup.py)
├── LocalHealthcareAssistant - Rule-based Q&A system
├── Qwen models (qwen-7b) - Transformer-based LLM
├── DistilGPT-2 - Lightweight alternative
└── LLMClient - Service communication layer
```

### **Key Methods & Classes:**

#### **LLMSetup (`src/llm_finetuning/model_setup.py`)**
- `__init__(model_name, device)` - Initialize model setup
- `load_model(use_quantization)` - Load transformer model
- `generate_response(prompt)` - Generate text response
- `check_system_requirements()` - GPU/memory validation
- `setup_quantization_config()` - 4-bit quantization setup

#### **LocalHealthcareAssistant (same file)**
- `__init__()` - Load healthcare knowledge base
- `generate_response(query)` - Rule-based answer generation
- `get_model_info()` - Model metadata
- `test_basic_inference()` - Response validation
- `_build_knowledge_base()` - Medical knowledge compilation

#### **LLMFineTuner (`src/llm_finetuning/fine_tuner.py`)**
- `__init__(base_model_name, output_dir)` - Initialize trainer
- `prepare_model_for_training()` - LoRA setup
- `fine_tune(train_dataset)` - Execute training
- `tokenize_dataset(dataset)` - Data preprocessing
- `setup_training_arguments()` - Training configuration
- `create_healthcare_dataset()` - Training data generation

#### **LLMClient (`src/llm_finetuning/llm_client.py`)**
- `__init__(service_url)` - Initialize client
- `query(question)` - Send query to LLM service
- `health_check()` - Service availability check
- `get_info()` - Model information retrieval

### **Training Pipeline:**
```
Dataset Creation → Model Loading → LoRA Setup → Tokenization → Training → Evaluation → Saving
      ↓                ↓              ↓            ↓          ↓          ↓          ↓
dataset_prep.py → LLMSetup → LLMFineTuner → tokenize → Trainer → Metrics → save_model
```

---

## 🔍 Component 3: RAG System - Detailed Workflow

### **Files Involved:**
- `run_component3.py` - Entry point
- `src/rag_system/rag_pipeline.py` - Main RAG logic
- `src/rag_system/vector_store.py` - Document storage and retrieval

### **Architecture:**
```
Query → Retrieval → Context → Generation → Response
   ↓        ↓          ↓          ↓          ↓
Input → Vector Store → Ranking → LLM → Formatting
```

### **Key Methods & Classes:**

#### **RAGPipeline (`src/rag_system/rag_pipeline.py`)**
- `__init__(vector_store, llm_setup)` - Initialize pipeline
- `initialize()` - Setup components
- `query(question)` - Main query interface
- `retrieve_context(query, k)` - Document retrieval
- `generate_response(context, query)` - Answer generation
- `format_with_sources(response, sources)` - Response formatting

#### **LocalVectorStore (`src/rag_system/vector_store.py`)**
- `__init__()` - Initialize keyword-based store
- `add_texts(texts, metadatas)` - Add documents
- `similarity_search(query, k)` - Keyword matching
- `_extract_keywords(text)` - Text analysis
- `load_fhir_chunks(filename)` - Load processed data

#### **FHIRVectorStore (same file)**
- `__init__(embedding_model)` - Initialize semantic search
- `build_vectorstore(chunks)` - Create FAISS/local index
- `load_fhir_chunks(filename)` - Load processed data
- `similarity_search(query)` - Semantic retrieval
- `search_by_patient(patient_id)` - Patient-specific search
- `search_by_condition(condition)` - Condition-specific search
- `save_vectorstore(directory)` - Persist index
- `get_stats()` - Index statistics

### **Query Processing Flow:**
1. User query received by `RAGPipeline.query()`
2. Query sent to vector store for retrieval
3. Top-k relevant documents retrieved
4. Documents + query sent to LLM for generation
5. Response formatted with source attribution

---

## 💻 Component 4: Applications - Detailed Workflow

### **Files Involved:**
- `app.py` - Streamlit web application
- `cli_app.py` - Command-line interface
- `demo.py` - Demonstration script

### **Interface Architecture:**
```
User Input → Validation → Processing → RAG Query → Formatting → Display
     ↓           ↓            ↓            ↓            ↓          ↓
UI Events → Sanitization → Business Logic → AI Response → Templates → Rendering
```

### **Key Methods & Classes:**

#### **Streamlit App (`app.py`)**
- `main()` - Application entry point
- `initialize_components()` - Component setup
- `query_tab()` - Q&A interface
- `analytics_tab()` - Data visualization and statistics
- `patients_tab()` - Patient browser and details
- `about_tab()` - System information
- `generate_analytics_data()` - Analytics data generation
- `run_analytics_query()` - Analytics query execution

#### **CLI App (`cli_app.py`)**
- `main()` - CLI entry point with argparse
- `FHIRCLIApp` class:
  - `initialize()` - System startup
  - `run_query(query)` - RAG query processing
  - `run_analytics_query(query)` - Analytics execution

#### **Demo Script (`demo.py`)**
- `run_demo()` - Complete end-to-end demonstration
- `create_sample_fhir_chunks()` - Sample data creation
- All components integration testing
- Performance metrics collection

### **UI Components (Streamlit Tabs):**
- **Query Tab**: Text input, search button, RAG-powered response display with sources
- **Analytics Tab**: Condition distribution, age distribution, gender stats, analytics queries
- **Patients Tab**: Patient selector, medical summary, detailed JSON view
- **About Tab**: System overview, features, and technical architecture

---

## 🧪 Component 5: Testing & Evaluation - Detailed Workflow

### **Files Involved:**
- `run_component5_tests.py` - Test orchestration
- `test_*.py` - Individual test files
- `tests/conftest.py` - Test fixtures
- `pytest.ini` - Test configuration

### **Test Categories:**
```
Unit Tests → Integration Tests → Performance Tests → E2E Tests
    ↓              ↓                  ↓                ↓
Functions → Component Interaction → Speed/Memory → User Workflows
```

### **Key Test Files:**

#### **Unit Tests (`tests/unit/`)**
- `test_config.py` - Configuration validation
- `test_fhir_generator.py` - Data generation testing
- `test_llm.py` - Model functionality testing
- `test_preprocessor.py` - Data processing validation
- `test_rag_system.py` - RAG component testing

#### **Integration Tests (`tests/integration/`)**
- `test_end_to_end.py` - Complete pipeline testing
- `test_rag_evaluation.py` - RAG quality assessment

#### **Performance Tests (`tests/performance/`)**
- `test_benchmarking.py` - Speed and resource testing

#### **Test Infrastructure:**
- `conftest.py` - Shared fixtures and setup
- `pytest.ini` - Test runner configuration
- `test_reports/` - Test result storage

---

## 🐳 Component 6: Deployment & Documentation - Detailed Workflow

### **Files Involved:**
- `Dockerfile` - Main application container
- `Dockerfile.llm` - LLM service container
- `docker-compose.yml` - Multi-service orchestration
- `deploy.sh` - Deployment automation
- `Makefile` - Build commands
- `docs/` - Documentation files

### **Container Architecture:**
```
┌─────────────────┐    ┌──────────────────┐
│  healthcare-    │    │  healthcare-llm- │
│  rag-main       │◄──►│  qwen            │
│  (Port 8501)    │    │  (Port 5001)     │
└─────────────────┘    └──────────────────┘
       │                       │
       └───────────────────────┘
            Docker Network
```

### **Deployment Scripts:**
- `deploy.sh`: Automated build and deployment
- `Makefile`: Development build commands
- `docker-compose.yml`: Service orchestration

### **Documentation:**
- `README.md`: Project overview and quick start
- `docs/architecture.md`: Technical architecture
- `docs/setup_guide.md`: Installation guide
- `docs/portfolio.md`: Project showcase

---

## 🔄 Complete System Workflow

### **End-to-End Data Flow:**
```
User Query → Interface Layer → RAG Pipeline → Vector Retrieval → LLM Generation → Response
                              ↓
                    Fine-tuned Healthcare Model
                              ↓
                    Training Data (Q&A Pairs)
                              ↓
                   FHIR Patient Records
                              ↓
                    Raw Healthcare Data
```

### **Component Interdependencies:**
- **Component 1** → Provides data for Components 2 & 3
- **Component 2** → Enhances Component 3 with fine-tuned models
- **Component 3** → Powers Component 4's AI capabilities
- **Component 5** → Validates all components
- **Component 6** → Deploys Components 1-4

### **Execution Order:**
1. **Data Generation** (Component 1)
2. **Parallel Development**: Fine-tuning (Component 2) + RAG Setup (Component 3)
3. **Application Development** (Component 4)
4. **Continuous Testing** (Component 5)
5. **Production Deployment** (Component 6)

### **Key Integration Points:**
- **Data Pipeline**: FHIR → Processing → Chunks → Vector Store
- **AI Pipeline**: Model → Fine-tuning → RAG → Applications
- **Testing Pipeline**: Unit → Integration → E2E → Performance
- **Deployment Pipeline**: Build → Container → Orchestrate → Monitor

This comprehensive architecture provides a production-ready healthcare AI system with complete separation of concerns, extensive testing, and scalable deployment capabilities.

