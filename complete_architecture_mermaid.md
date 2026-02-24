# Complete Healthcare AI Architecture - Mermaid Diagrams

## 🏗️ Complete System Architecture

```mermaid
graph TB
    %% User Interfaces
    subgraph "User Interfaces"
        UI1[Streamlit Web App<br/>app.py]
        UI2[CLI Application<br/>cli_app.py]
        UI3[Demo Script<br/>demo.py]
        UI4[API Endpoints<br/>/health, /query]
    end

    %% Entry Points
    subgraph "Entry Points"
        EP1[main.py<br/>Data Pipeline]
        EP2[run_component2.py<br/>LLM Training]
        EP3[run_component3.py<br/>RAG Setup]
        EP4[run_component5_tests.py<br/>Test Suite]
        EP5[fine_tune_*.py<br/>Model Training]
    end

    %% Component 1: Data Processing
    subgraph "Component 1: Data Processing"
        subgraph "Entry & Config"
            C1E[main.py<br/>run_task_1_1()<br/>run_task_1_2()]
            C1C[src/config.py<br/>DATA_DIR<br/>MIN_PATIENTS]
        end

        subgraph "Data Generation"
            C1G[src/fhir_generator/generator.py<br/>FHIRGenerator<br/>generate_and_save()<br/>create_patient_bundle()]
            C1V[src/fhir_generator/validator.py<br/>FHIRValidator<br/>validate_bundle()<br/>check_required_fields()]
        end

        subgraph "Data Processing"
            C1P[src/preprocessor/processor.py<br/>FHIRProcessor<br/>process_bundle()<br/>extract_patient_data()<br/>extract_condition_data()]
            C1T[src/preprocessor/text_chunker.py<br/>TextChunker<br/>chunk_text()<br/>create_chunks_from_patients()]
        end

        subgraph "Data Flow"
            DF1[(Raw FHIR Bundles<br/>JSON Files)]
            DF2[(Processed Data<br/>CSV Format)]
            DF3[(Text Chunks<br/>JSON Format)]
            DF4[(Patient Records<br/>Structured Data)]
        end
    end

    %% Component 2: LLM Fine-tuning
    subgraph "Component 2: LLM Fine-tuning"
        subgraph "Entry & Setup"
            C2E[run_component2.py<br/>run_llm_setup()<br/>run_fine_tuning()]
            C2C[fine_tune_*.py<br/>create_healthcare_dataset()<br/>fine_tune_qwen_model()]
        end

        subgraph "Model Management"
            C2M[src/llm_finetuning/model_setup.py<br/>LLMSetup<br/>load_model()<br/>generate_response()<br/>check_system_requirements()]
            C2L[src/llm_finetuning/model_setup.py<br/>LocalHealthcareAssistant<br/>generate_response()<br/>get_model_info()<br/>_build_knowledge_base()]
        end

        subgraph "Training Infrastructure"
            C2T[src/llm_finetuning/fine_tuner.py<br/>LLMFineTuner<br/>prepare_model_for_training()<br/>fine_tune()<br/>tokenize_dataset()]
            C2S[src/llm_finetuning/llm_client.py<br/>LLMClient<br/>query()<br/>health_check()]
        end

        subgraph "Model Types"
            MT1[Qwen Models<br/>qwen-7b<br/>4-bit quantized]
            MT2[DistilGPT-2<br/>Lightweight<br/>Fine-tuned]
            MT3[Local Assistant<br/>Rule-based<br/>Healthcare KB]
        end
    end

    %% Component 3: RAG System
    subgraph "Component 3: RAG Pipeline"
        subgraph "Entry & Setup"
            C3E[run_component3.py<br/>run_vector_store_setup()<br/>run_rag_pipeline_setup()]
        end

        subgraph "Vector Storage"
            C3V1[src/rag_system/vector_store.py<br/>LocalVectorStore<br/>add_texts()<br/>similarity_search()<br/>_extract_keywords()]
            C3V2[src/rag_system/vector_store.py<br/>FHIRVectorStore<br/>build_vectorstore()<br/>add_documents()<br/>save_local()]
        end

        subgraph "RAG Pipeline"
            C3R[src/rag_system/rag_pipeline.py<br/>RAGPipeline<br/>query()<br/>retrieve_context()<br/>generate_response()<br/>format_with_sources()]
        end

        subgraph "Search Methods"
            SM1[Keyword Search<br/>Medical terms<br/>Exact matching]
            SM2[Semantic Search<br/>Embeddings<br/>FAISS vectors]
            SM3[Hybrid Search<br/>Combined approach]
        end
    end

    %% Component 4: Applications
    subgraph "Component 4: User Applications"
        subgraph "Web Interface"
            W1[app.py<br/>main()<br/>initialize_system()<br/>render_sidebar()]
            W2[Query Interface<br/>text_input<br/>submit_button<br/>response_display]
            W3[Analytics Dashboard<br/>plot_analytics()<br/>data_visualization<br/>charts]
            W4[Settings Panel<br/>model_selection<br/>configuration]
        end

        subgraph "CLI Interface"
            C4C[cli_app.py<br/>main()<br/>setup_argparse()<br/>process_query()]
            C4P[Command Parser<br/>--query<br/>--analytics<br/>--interactive]
            C4R[Result Display<br/>display_results()<br/>format_output()]
        end

        subgraph "Demo Interface"
            D1[demo.py<br/>Complete pipeline<br/>Performance metrics<br/>User experience]
        end

        subgraph "Shared Components"
            SC1[System Initialization<br/>initialize_components()]
            SC2[RAG Integration<br/>query_rag_system()]
            SC3[Error Handling<br/>handle_errors()]
            SC4[Data Formatting<br/>format_response()]
        end
    end

    %% Component 5: Testing
    subgraph "Component 5: Testing & Evaluation"
        subgraph "Test Orchestration"
            T1[run_component5_tests.py<br/>main()<br/>run_all_tests()]
            T2[test_*.py<br/>Individual test files]
            T3[tests/conftest.py<br/>pytest fixtures<br/>test_setup]
        end

        subgraph "Test Categories"
            TU[Unit Tests<br/>tests/unit/<br/>Function testing]
            TI[Integration Tests<br/>tests/integration/<br/>Component interaction]
            TP[Performance Tests<br/>tests/performance/<br/>Benchmarking]
            TE[E2E Tests<br/>test_end_to_end.py<br/>User workflows]
        end

        subgraph "Test Infrastructure"
            TF[pytest.ini<br/>Configuration]
            TR[test_reports/<br/>Results storage]
            TC[Coverage Analysis<br/>pytest-cov]
        end
    end

    %% Component 6: Deployment
    subgraph "Component 6: Deployment"
        subgraph "Containerization"
            D1[Dockerfile<br/>Python base<br/>Dependencies]
            D2[Dockerfile.llm<br/>LLM service<br/>Model + API]
            D3[docker-compose.yml<br/>Multi-service<br/>Networking]
        end

        subgraph "Deployment Scripts"
            DS1[deploy.sh<br/>build_image()<br/>run_container()]
            DS2[Makefile<br/>Development builds]
            DS3[requirements.txt<br/>Python packages]
        end

        subgraph "Documentation"
            DOC1[README.md<br/>Overview + Quick start]
            DOC2[docs/architecture.md<br/>Technical details]
            DOC3[docs/setup_guide.md<br/>Installation]
            DOC4[docs/portfolio.md<br/>Showcase]
        end
    end

    %% Data Flow Connections
    EP1 --> C1E
    C1G --> C1V --> C1P --> C1T
    C1P --> DF2
    C1T --> DF3

    EP2 --> C2E
    C2C --> C2T
    C2M --> MT1
    C2M --> MT2
    C2M --> MT3

    EP3 --> C3E
    C3E --> C3V1
    C3E --> C3V2
    C3V1 --> C3R
    C3V2 --> C3R

    EP4 --> T1
    T1 --> TU
    T1 --> TI
    T1 --> TP
    T1 --> TE

    EP5 --> C2T

    C1T --> C3V1
    C2T --> C3R
    C3R --> SC2
    SC2 --> W1
    SC2 --> C4C
    SC2 --> D1

    T1 -.-> C1E
    T1 -.-> C2E
    T1 -.-> C3E
    T1 -.-> W1
    T1 -.-> C4C

    D3 -.-> C1E
    D3 -.-> C2E
    D3 -.-> C3E
    D3 -.-> W1
    D3 -.-> C4C

    %% External Data Sources
    EXT1[(User Queries)] --> UI1
    EXT1 --> UI2
    EXT1 --> UI3
    EXT1 --> UI4

    EXT2[(FHIR Data)] --> C1G
    EXT3[(HuggingFace Models)] --> C2M
    EXT4[(Training Data)] --> C2T
    EXT5[(Test Cases)] --> T1

    %% Output Destinations
    DF2 --> EXT6[(Processed Data)]
    DF3 --> EXT7[(Vector Store)]
    MT2 --> EXT8[(Fine-tuned Models)]
    W3 --> EXT9[(Web Interface)]
    C4R --> EXT10[(CLI Output)]
    TR --> EXT11[(Test Reports)]
    D3 --> EXT12[(Docker Containers)]

    %% Styling
    classDef entryClass fill:#e8f5e8,stroke:#2e7d32,stroke-width:2px
    classDef componentClass fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef moduleClass fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    classDef uiClass fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    classDef testClass fill:#e8f5e8,stroke:#388e3c,stroke-width:2px
    classDef deployClass fill:#f3e5f5,stroke:#ba68c8,stroke-width:2px

    class EP1,EP2,EP3,EP4,EP5 entryClass
    class C1E,C1C,C2E,C2C,C3E,T1,DS1,DS2,DS3 entryClass
    class C1G,C1V,C1P,C1T,C2M,C2L,C2T,C2S,C3V1,C3V2,C3R,W1,W2,W3,W4,C4C,C4P,C4R,D1,SC1,SC2,SC3,SC4,T2,T3,TU,TI,TP,TE,TF,TR,TC,D1,D2,D3,DOC1,DOC2,DOC3,DOC4 moduleClass
    class DF1,DF2,DF3,DF4,MT1,MT2,MT3,SM1,SM2,SM3,EXT1,EXT2,EXT3,EXT4,EXT5,EXT6,EXT7,EXT8,EXT9,EXT10,EXT11,EXT12 dataClass
    class UI1,UI2,UI3,UI4 uiClass
    class T1,T2,T3,TU,TI,TP,TE,TF,TR,TC testClass
    class D1,D2,D3,DS1,DS2,DS3,DOC1,DOC2,DOC3,DOC4 deployClass
```

## 🔄 Detailed Component Workflows

### **Component 1: Data Processing Pipeline**
```mermaid
flowchart TD
    START([main.py --full]) --> T1_1[Task 1.1: Generate FHIR]
    T1_1 --> GEN[FHIRGenerator.generate_and_save<br/>Create synthetic patients]
    GEN --> VAL[FHIRValidator.validate_bundle<br/>Check FHIR compliance]
    VAL --> SAVE[(Save to data/fhir_bundles/)]
    SAVE --> T1_2[Task 1.2: Process Data]
    T1_2 --> PROC[FHIRProcessor.process_bundle<br/>Extract structured data]
    PROC --> CSV[(Save processed_fhir_data.csv)]
    CSV --> CHUNK[TextChunker.chunk_text<br/>Create RAG chunks]
    CHUNK --> JSON[(Save text_chunks.json)]
    JSON --> END([Pipeline Complete])

    classDef processClass fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef dataClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px

    class GEN,VAL,PROC,CHUNK processClass
    class SAVE,CSV,JSON dataClass
```

### **Component 2: LLM Fine-tuning Pipeline**
```mermaid
flowchart TD
    START([run_component2.py --do-training]) --> SETUP[LLMSetup.__init__<br/>Model selection & config]
    SETUP --> LOAD[LLMSetup.load_model<br/>Load transformer model]
    LOAD --> CHECK[LLMSetup.check_system_requirements<br/>GPU/memory validation]
    CHECK --> FT[LLMFineTuner.fine_tune<br/>Execute training]
    FT --> PREP[prepare_model_for_training<br/>LoRA setup]
    PREP --> TOK[tokenize_dataset<br/>Data preprocessing]
    TOK --> TRAIN[Trainer.train<br/>Model training loop]
    TRAIN --> SAVE[save_model<br/>Persist fine-tuned weights]
    SAVE --> END([Fine-tuned Model Ready])

    classDef setupClass fill:#e8f5e8,stroke:#2e7d32,stroke-width:2px
    classDef trainClass fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px

    class SETUP,LOAD,CHECK setupClass
    class PREP,TOK,TRAIN,SAVE trainClass
```

### **Component 3: RAG Pipeline Workflow**
```mermaid
flowchart TD
    QUERY([User Query]) --> RAG[RAGPipeline.query<br/>Main entry point]
    RAG --> RETRIEVE[retrieve_context<br/>Vector similarity search]
    RETRIEVE --> CONTEXT[Rank & select top-k docs]
    CONTEXT --> GENERATE[LLMSetup.generate_response<br/>Answer generation]
    GENERATE --> FORMAT[format_with_sources<br/>Add citations]
    FORMAT --> RESPONSE([Final Answer])

    subgraph "Vector Store"
        VS1[LocalVectorStore.similarity_search<br/>Keyword matching]
        VS2[FHIRVectorStore.similarity_search<br/>Semantic search]
    end

    RETRIEVE --> VS1
    RETRIEVE --> VS2

    classDef ragClass fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef vectorClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px

    class RAG,RETRIEVE,CONTEXT,GENERATE,FORMAT ragClass
    class VS1,VS2 vectorClass
```

### **Component 4: Application Interfaces**
```mermaid
flowchart TD
    subgraph "Web Interface (app.py)"
        WSTART([Streamlit run app.py]) --> WINIT[initialize_system<br/>Load components]
        WINIT --> WSIDEBAR[render_sidebar<br/>Navigation UI]
        WSIDEBAR --> WQUERY[render_query_interface<br/>Text input + submit]
        WQUERY --> WPROCESS[query_rag_system<br/>RAG pipeline call]
        WPROCESS --> WDISPLAY[Display response<br/>With sources]
    end

    subgraph "CLI Interface (cli_app.py)"
        CSTART([python cli_app.py --query]) --> CPARSE[setup_argparse<br/>Command parsing]
        CPARSE --> CPROCESS[process_query<br/>Query execution]
        CPROCESS --> CRAG[query_rag_system<br/>RAG pipeline]
        CRAG --> CDISPLAY[display_results<br/>Formatted output]
    end

    subgraph "Demo Interface (demo.py)"
        DSTART([python demo.py]) --> DINIT[Initialize all components]
        DINIT --> DQUERIES[Run test queries<br/>5 healthcare questions]
        DQUERIES --> DMETRICS[Collect performance metrics]
        DMETRICS --> DREPORT[Generate summary report]
    end

    classDef webClass fill:#fce4ec,stroke:#c2185b,stroke-width:2px
    classDef cliClass fill:#e8f5e8,stroke:#388e3c,stroke-width:2px
    classDef demoClass fill:#f3e5f5,stroke:#ba68c8,stroke-width:2px

    class WSTART,WINIT,WSIDEBAR,WQUERY,WPROCESS,WDISPLAY webClass
    class CSTART,CPARSE,CPROCESS,CRAG,CDISPLAY cliClass
    class DSTART,DINIT,DQUERIES,DMETRICS,DREPORT demoClass
```

### **Component 5: Testing Pipeline**
```mermaid
flowchart TD
    START([run_component5_tests.py]) --> CONFIG[Load pytest.ini<br/>Test configuration]
    CONFIG --> FIXTURES[tests/conftest.py<br/>Setup test fixtures]
    FIXTURES --> UNIT[Unit Tests<br/>tests/unit/<br/>Function testing]
    FIXTURES --> INTEGRATION[Integration Tests<br/>tests/integration/<br/>Component interaction]
    FIXTURES --> PERF[Performance Tests<br/>tests/performance/<br/>Benchmarking]
    FIXTURES --> E2E[E2E Tests<br/>test_end_to_end.py<br/>User workflows]

    UNIT --> REPORTS[test_reports/<br/>Coverage reports]
    INTEGRATION --> REPORTS
    PERF --> REPORTS
    E2E --> REPORTS

    REPORTS --> SUMMARY[Generate test summary<br/>Pass/fail metrics]

    classDef configClass fill:#e8f5e8,stroke:#2e7d32,stroke-width:2px
    classDef testClass fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef reportClass fill:#fff3e0,stroke:#f57c00,stroke-width:2px

    class CONFIG,FIXTURES,SUMMARY configClass
    class UNIT,INTEGRATION,PERF,E2E testClass
    class REPORTS reportClass
```

### **Component 6: Deployment Pipeline**
```mermaid
flowchart TD
    START([deploy.sh all]) --> BUILD1[Dockerfile<br/>Build main container]
    START --> BUILD2[Dockerfile.llm<br/>Build LLM container]
    BUILD1 --> COMPOSE[docker-compose.yml<br/>Service orchestration]
    BUILD2 --> COMPOSE
    COMPOSE --> NETWORK[Docker network<br/>Container communication]
    NETWORK --> HEALTH[Health checks<br/>Service monitoring]
    HEALTH --> END([System Ready])

    subgraph "Deployment Scripts"
        DS1[deploy.sh<br/>build_image()<br/>run_container()]
        DS2[Makefile<br/>make build<br/>make test]
        DS3[requirements.txt<br/>Package management]
    end

    subgraph "Documentation"
        DOC1[README.md<br/>Quick start guide]
        DOC2[docs/architecture.md<br/>Technical details]
        DOC3[docs/setup_guide.md<br/>Installation steps]
        DOC4[docs/portfolio.md<br/>Project showcase]
    end

    classDef buildClass fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef scriptClass fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef docClass fill:#fce4ec,stroke:#c2185b,stroke-width:2px

    class BUILD1,BUILD2,COMPOSE,NETWORK,HEALTH buildClass
    class DS1,DS2,DS3 scriptClass
    class DOC1,DOC2,DOC3,DOC4 docClass
```

## 🔗 Key Integration Points

### **Data Flow Integration:**
```
FHIR Bundles → Processing → Text Chunks → Vector Store → RAG Pipeline → LLM → Response
```

### **Component Dependencies:**
- **C1 → C2, C3**: Data feeds model training and RAG
- **C2 → C3**: Fine-tuned models enhance RAG
- **C3 → C4**: RAG powers all user interfaces
- **C5 → All**: Testing validates every component
- **C6 → All**: Deployment containerizes the system

### **Method Call Chains:**
```
main.py → FHIRGenerator.generate_and_save() → FHIRValidator.validate_bundle()
                                                        ↓
LLMFineTuner.fine_tune() ← LLMSetup.load_model() ← run_component2.py
                                                        ↓
RAGPipeline.query() → LocalVectorStore.similarity_search() → LLMSetup.generate_response()
                                                        ↓
app.py → query_rag_system() → RAGPipeline.query()
                                                        ↓
run_component5_tests.py → pytest → test_*.py
```

This comprehensive architecture diagram shows all 130+ files, 50+ key methods, and their complete interaction workflows across the 6-component healthcare AI system.

