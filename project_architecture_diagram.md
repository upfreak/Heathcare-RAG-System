# Healthcare AI Project - Complete Architectural Diagram

```mermaid
graph TB
    %% External Interfaces
    subgraph "User Interfaces"
        UI1[Streamlit Web App<br/>app.py]
        UI2[CLI Application<br/>cli_app.py]
        UI3[Demo Script<br/>demo.py]
    end

    %% Main Entry Points
    subgraph "Entry Points"
        EP1[main.py<br/>Data Processing]
        EP2[run_component2.py<br/>LLM Fine-tuning]
        EP3[run_component3.py<br/>RAG Setup]
        EP4[test_component4_app.py<br/>App Testing]
        EP5[run_component5_tests.py<br/>Full Testing]
        EP6[Fine-tuning Scripts<br/>fine_tune_*.py]
    end

    %% Component 1: Data Processing
    subgraph "Component 1: Data Processing"
        subgraph "Core Modules"
            C1M1[src/config.py<br/>DATA_DIR, MIN_PATIENTS]
            C1M2[src/fhir_generator/generator.py<br/>FHIRGenerator.generate_and_save()]
            C1M3[src/fhir_generator/validator.py<br/>FHIRValidator.validate_bundle()]
            C1M4[src/preprocessor/processor.py<br/>FHIRProcessor.process_bundle()]
            C1M5[src/preprocessor/text_chunker.py<br/>TextChunker.chunk_text()]
        end

        subgraph "Data Flow"
            DF1[(Raw FHIR Bundles)] --> C1M2
            C1M2 --> DF2[(Processed CSV)]
            DF2 --> C1M4
            C1M4 --> DF3[(Text Chunks JSON)]
            C1M4 --> DF4[(Patient Records)]
        end

        subgraph "Task Execution"
            T1_1[Task 1.1: Generate Bundles<br/>run_task_1_1()]
            T1_2[Task 1.2: Process Data<br/>run_task_1_2()]
            T1_1 --> C1M2
            T1_2 --> C1M4
        end
    end

    %% Component 2: LLM Fine-tuning
    subgraph "Component 2: LLM Fine-tuning"
        subgraph "Core Modules"
            C2M1[src/llm_finetuning/model_setup.py<br/>LLMSetup.__init__()]
            C2M2[src/llm_finetuning/model_setup.py<br/>LocalHealthcareAssistant]
            C2M3[src/llm_finetuning/fine_tuner.py<br/>LLMFineTuner.fine_tune()]
            C2M4[src/llm_finetuning/llm_client.py<br/>LLMClient.query()]
        end

        subgraph "Model Types"
            MT1[Local Healthcare Assistant<br/>Rule-based Q&A]
            MT2[Qwen Models<br/>qwen-7b, etc.]
            MT3[DistilGPT-2<br/>Lightweight Transformer]
        end

        subgraph "Training Pipeline"
            TP1[Dataset Creation<br/>create_healthcare_dataset()]
            TP2[Model Preparation<br/>prepare_model_for_training()]
            TP3[Tokenization<br/>tokenize_dataset()]
            TP4[Training Loop<br/>Trainer.train()]
            TP5[Model Saving<br/>save_model()]
        end

        subgraph "Task Execution"
            T2_1[Task 2.1: LLM Setup<br/>run_llm_setup()]
            T2_2[Task 2.2: Fine-tuning<br/>run_fine_tuning()]
            T2_1 --> C2M1
            T2_2 --> C2M3
        end
    end

    %% Component 3: RAG System
    subgraph "Component 3: RAG Setup"
        subgraph "Core Modules"
            C3M1[src/rag_system/vector_store.py<br/>LocalVectorStore]
            C3M2[src/rag_system/vector_store.py<br/>FHIRVectorStore]
            C3M3[src/rag_system/rag_pipeline.py<br/>RAGPipeline]
        end

        subgraph "Vector Store Types"
            VS1[Local Keyword Search<br/>add_texts(), similarity_search()]
            VS2[FAISS Semantic Search<br/>build_vectorstore()]
        end

        subgraph "RAG Pipeline"
            RP1[Query Processing<br/>query() → retrieve()]
            RP2[Context Retrieval<br/>similarity_search()]
            RP3[Answer Generation<br/>generate_response()]
            RP4[Response Formatting<br/>format_with_sources()]
        end

        subgraph "Task Execution"
            T3_1[Task 3.1: Vector Store<br/>run_vector_store_setup()]
            T3_2[Task 3.2: RAG Pipeline<br/>run_rag_pipeline_setup()]
            T3_1 --> C3M1
            T3_2 --> C3M3
        end
    end

    %% Component 4: Applications
    subgraph "Component 4: Application Development"
        subgraph "Web Interface"
            WI1[Streamlit App<br/>app.py]
            WI2[Page Configuration<br/>set_page_config()]
            WI3[Session Management<br/>st.session_state]
            WI4[UI Components<br/>st.text_input, st.button]
        end

        subgraph "CLI Interface"
            CI1[CLI App<br/>cli_app.py]
            CI2[Argument Parser<br/>argparse.ArgumentParser]
            CI3[Query Processing<br/>process_query()]
            CI4[Analytics Engine<br/>run_analytics()]
        end

        subgraph "Common Components"
            CC1[System Initialization<br/>initialize_system()]
            CC2[RAG Integration<br/>query_rag_system()]
            CC3[Data Visualization<br/>plot_analytics()]
            CC4[Error Handling<br/>handle_errors()]
        end
    end

    %% Component 5: Testing
    subgraph "Component 5: Testing & Evaluation"
        subgraph "Test Categories"
            TC1[Unit Tests<br/>tests/unit/]
            TC2[Integration Tests<br/>tests/integration/]
            TC3[Performance Tests<br/>tests/performance/]
            TC4[E2E Tests<br/>test_end_to_end.py]
        end

        subgraph "Test Runners"
            TR1[Component Tests<br/>run_component5_tests.py]
            TR2[App Tests<br/>test_component4_app.py]
            TR3[RAG Tests<br/>test_rag_langchain.py]
            TR4[Integration Tests<br/>test_components23.py]
        end

        subgraph "Test Infrastructure"
            TI1[pytest Configuration<br/>pytest.ini]
            TI2[Test Fixtures<br/>tests/conftest.py]
            TI3[Test Reports<br/>test_reports/]
            TI4[Coverage Analysis<br/>pytest-cov]
        end
    end

    %% Component 6: Deployment
    subgraph "Component 6: Deployment & Documentation"
        subgraph "Docker Setup"
            DS1[Dockerfile<br/>Python 3.10 Base]
            DS2[Dockerfile.llm<br/>LLM Service Container]
            DS3[docker-compose.yml<br/>Multi-service Orchestration]
            DS4[Container Health Checks<br/>/health endpoint]
        end

        subgraph "Deployment Scripts"
            DP1[deploy.sh<br/>Automated Deployment]
            DP2[Makefile<br/>Build Commands]
            DP3[Requirements Management<br/>requirements.txt]
        end

        subgraph "Documentation"
            DOC1[README.md<br/>Project Overview]
            DOC2[docs/architecture.md<br/>System Architecture]
            DOC3[docs/setup_guide.md<br/>Installation Guide]
            DOC4[docs/portfolio.md<br/>Project Showcase]
        end
    end

    %% Data Flow Connections
    C1M4 --> DF3
    DF3 --> C3M1
    C2M3 --> RP3
    C3M3 --> CC2
    WI1 --> CC1
    CI1 --> CC1
    EP1 --> T1_1
    EP2 --> T2_1
    EP3 --> T3_1
    EP4 --> TR2
    EP5 --> TR1

    %% User Interface Connections
    UI1 --> WI1
    UI2 --> CI1
    UI3 --> EP1

    %% Cross-Component Dependencies
    C1M5 --> C3M1
    C2M1 --> C3M3
    C3M3 --> WI1
    C3M3 --> CI1
    C1M2 --> C1M4
    C2M3 --> C2M4

    %% External Data Sources
    EXT1[(FHIR Data)] --> C1M2
    EXT2[(HuggingFace Models)] --> C2M1
    EXT3[(Training Data)] --> C2M3
    EXT4[(User Queries)] --> UI1
    EXT4 --> UI2
    EXT4 --> UI3

    %% Output Destinations
    DF2 --> EXT5[(Processed Data)]
    DF3 --> EXT6[(Vector Store)]
    TP5 --> EXT7[(Fine-tuned Models)]
    WI4 --> EXT8[(Web Interface)]
    CI4 --> EXT9[(CLI Output)]
    TI3 --> EXT10[(Test Reports)]

    %% Styling
    classDef componentClass fill:#e1f5fe,stroke:#01579b,stroke-width:2px
    classDef moduleClass fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef dataClass fill:#e8f5e8,stroke:#1b5e20,stroke-width:2px
    classDef uiClass fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef testClass fill:#fce4ec,stroke:#880e4f,stroke-width:2px
    classDef deployClass fill:#f3e5f5,stroke:#311b92,stroke-width:2px

    class C1M1,C1M2,C1M3,C1M4,C1M5,C2M1,C2M2,C2M3,C2M4,C3M1,C3M2,C3M3 componentClass
    class WI1,WI2,WI3,WI4,CI1,CI2,CI3,CI4,CC1,CC2,CC3,CC4 uiClass
    class TC1,TC2,TC3,TC4,TR1,TR2,TR3,TR4,TI1,TI2,TI3,TI4 testClass
    class DS1,DS2,DS3,DS4,DP1,DP2,DP3,DOC1,DOC2,DOC3,DOC4 deployClass
    class DF1,DF2,DF3,DF4,EXT1,EXT2,EXT3,EXT4,EXT5,EXT6,EXT7,EXT8,EXT9,EXT10 dataClass
```

## Detailed Workflow Architecture

### **Component 1: Data Processing Pipeline**
```
Raw Data → FHIR Generation → Validation → Processing → Chunking → Storage
    ↓           ↓              ↓           ↓           ↓          ↓
main.py → generator.py → validator.py → processor.py → chunker.py → JSON/CSV
```

**Key Methods:**
- `FHIRGenerator.generate_and_save(num_patients)` - Creates synthetic patient data
- `FHIRValidator.validate_bundle(bundle)` - Ensures FHIR compliance
- `FHIRProcessor.process_bundle(bundle)` - Extracts structured data
- `TextChunker.chunk_text(text, chunk_size)` - Splits text for RAG

### **Component 2: LLM Fine-tuning Pipeline**
```
Model Selection → Dataset Prep → Tokenization → Training → Evaluation → Saving
      ↓              ↓              ↓            ↓          ↓          ↓
LLMSetup → Dataset → tokenize_dataset → Trainer → Metrics → save_model
```

**Key Methods:**
- `LLMSetup.load_model()` - Initializes transformer models
- `LLMFineTuner.prepare_model_for_training()` - Sets up LoRA
- `LLMFineTuner.fine_tune()` - Executes training loop
- `LocalHealthcareAssistant.generate_response()` - Rule-based Q&A

### **Component 3: RAG System Pipeline**
```
Query → Retrieval → Context → Generation → Formatting → Response
   ↓        ↓          ↓          ↓            ↓          ↓
Input → similarity_search → Rank → generate_response → Sources → Output
```

**Key Methods:**
- `RAGPipeline.query(question)` - Main query interface
- `LocalVectorStore.similarity_search(query)` - Keyword matching
- `RAGPipeline.retrieve_context()` - Context gathering
- `LLMSetup.generate_response()` - Answer generation

### **Component 4: Application Interfaces**
```
User Input → Processing → RAG Query → Analytics → Display
     ↓           ↓            ↓          ↓          ↓
UI Events → Validation → query_rag_system → Charts → Rendering
```

**Key Methods:**
- `app.py.initialize_system()` - Component initialization
- `cli_app.py.process_query()` - CLI command processing
- `app.py.run_analytics()` - Data visualization
- `app.py.handle_errors()` - Error management

### **Component 5: Testing Framework**
```
Test Discovery → Setup → Execution → Assertion → Reporting
      ↓           ↓        ↓          ↓          ↓
pytest → conftest.py → test_*.py → assert → Coverage
```

**Key Methods:**
- `run_component5_tests.py.main()` - Test orchestration
- `tests/conftest.py.fixtures` - Test data setup
- `test_end_to_end.py.test_full_pipeline()` - E2E validation

### **Component 6: Deployment Infrastructure**
```
Code → Build → Container → Compose → Orchestration → Monitoring
  ↓      ↓        ↓          ↓            ↓            ↓
Source → Docker → Images → Services → Networking → Health Checks
```

**Key Methods:**
- `deploy.sh.build_image()` - Container building
- `docker-compose.yml.services` - Service definition
- `llm_service.py.health_check()` - Service monitoring

## File Dependencies and Interactions

### **Core Dependencies:**
- **src/config.py** → All components (shared configuration)
- **src/llm_finetuning/model_setup.py** → Components 2, 3, 4
- **src/rag_system/rag_pipeline.py** → Components 3, 4
- **src/preprocessor/processor.py** → Components 1, 3

### **Entry Point Dependencies:**
- **main.py** → src/fhir_generator/, src/preprocessor/
- **run_component2.py** → src/llm_finetuning/
- **run_component3.py** → src/rag_system/, src/llm_finetuning/
- **app.py** → src/rag_system/, src/llm_finetuning/, src/preprocessor/

### **Data Flow:**
```
FHIR Bundles → Text Chunks → Vector Store → RAG Pipeline → LLM → Response
     ↓             ↓            ↓            ↓          ↓        ↓
Raw JSON → Processed Data → Embeddings → Retrieval → Generation → UI
```

### **Testing Coverage:**
- **Unit Tests**: Individual functions and classes
- **Integration Tests**: Component interactions
- **E2E Tests**: Complete user workflows
- **Performance Tests**: Speed and resource usage

This architecture provides a complete, modular healthcare AI system with clear separation of concerns, comprehensive testing, and production-ready deployment capabilities.

