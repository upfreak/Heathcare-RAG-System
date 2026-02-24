# Healthcare AI System - High-Level Workflow

```mermaid
flowchart TD
    %% Start
    START([User Query/Input])

    %% Component 1: Data Processing
    subgraph C1["Component 1: Data Processing"]
        FHIR_GEN[FHIR Data Generation<br/>main.py + generator.py]
        DATA_PROC[Data Processing<br/>processor.py + chunker.py]
        FHIR_GEN --> DATA_PROC
    end

    %% Component 2: LLM Fine-tuning
    subgraph C2["Component 2: LLM Fine-tuning"]
        MODEL_SETUP[Model Setup<br/>run_component2.py + model_setup.py]
        FINE_TUNE[Fine-tuning<br/>fine_tune_*.py + fine_tuner.py]
        MODEL_SETUP --> FINE_TUNE
    end

    %% Component 3: RAG System
    subgraph C3["Component 3: RAG Pipeline"]
        VECTOR_STORE[Vector Store<br/>run_component3.py + vector_store.py]
        RAG_PIPELINE[RAG Pipeline<br/>rag_pipeline.py]
        VECTOR_STORE --> RAG_PIPELINE
    end

    %% Component 4: Applications
    subgraph C4["Component 4: User Interfaces"]
        WEB_APP[Streamlit Web App<br/>app.py]
        CLI_APP[CLI Application<br/>cli_app.py]
        DEMO_APP[Demo Script<br/>demo.py]
    end

    %% Component 5: Testing
    subgraph C5["Component 5: Testing"]
        UNIT_TESTS[Unit Tests<br/>tests/unit/]
        INTEGRATION_TESTS[Integration Tests<br/>tests/integration/]
        E2E_TESTS[End-to-End Tests<br/>run_component5_tests.py]
    end

    %% Component 6: Deployment
    subgraph C6["Component 6: Deployment"]
        DOCKER_BUILD[Docker Build<br/>Dockerfile + Dockerfile.llm]
        CONTAINER_ORCHESTRATION[Container Orchestration<br/>docker-compose.yml]
        DEPLOYMENT_SCRIPTS[Deployment Scripts<br/>deploy.sh + Makefile]
        DOCKER_BUILD --> CONTAINER_ORCHESTRATION --> DEPLOYMENT_SCRIPTS
    end

    %% Data Flow
    START --> C1
    C1 --> C2
    C1 --> C3
    C2 --> C3
    C3 --> C4
    C5 -.-> C1
    C5 -.-> C2
    C5 -.-> C3
    C5 -.-> C4
    C6 -.-> C1
    C6 -.-> C2
    C6 -.-> C3
    C6 -.-> C4

    %% Outputs
    C4 --> OUTPUT1[Healthcare Answers]
    C4 --> OUTPUT2[Analytics & Charts]
    C4 --> OUTPUT3[Data Insights]
    C5 --> OUTPUT4[Test Reports]
    C6 --> OUTPUT5[Docker Containers]

    %% Styling
    classDef component fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef process fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px
    classDef output fill:#e8f5e8,stroke:#388e3c,stroke-width:2px

    class C1,C2,C3,C4,C5,C6 component
    class FHIR_GEN,DATA_PROC,MODEL_SETUP,FINE_TUNE,VECTOR_STORE,RAG_PIPELINE,WEB_APP,CLI_APP,DEMO_APP,UNIT_TESTS,INTEGRATION_TESTS,E2E_TESTS,DOCKER_BUILD,CONTAINER_ORCHESTRATION,DEPLOYMENT_SCRIPTS process
    class OUTPUT1,OUTPUT2,OUTPUT3,OUTPUT4,OUTPUT5 output
```

## Workflow Execution Order

### **Sequential Pipeline:**
1. **Data Generation** → Create synthetic FHIR healthcare data
2. **Data Processing** → Extract and chunk text for RAG
3. **Model Setup** → Initialize LLM (Qwen/DistilGPT-2/Local Assistant)
4. **Fine-tuning** → Train model on healthcare Q&A pairs
5. **Vector Store** → Build searchable document index
6. **RAG Pipeline** → Combine retrieval + generation
7. **User Interface** → Provide web/CLI access
8. **Testing** → Validate all components
9. **Deployment** → Containerize and orchestrate

### **Parallel Operations:**
- Testing runs alongside development
- Deployment can happen at any stage
- Multiple interface options (web/CLI/demo)

### **Data Flow:**
```
User Query → Interface → RAG Pipeline → Vector Search → LLM → Response
                              ↓
                        Fine-tuned Model
                              ↓
                    Healthcare Training Data
                              ↓
                   FHIR Patient Records
                              ↓
                     Raw Healthcare Data
```

### **Key Integration Points:**
- **Data Processing** feeds both **RAG** and **Fine-tuning**
- **Fine-tuned Models** enhance **RAG Pipeline**
- **RAG Pipeline** powers all **User Interfaces**
- **Testing** validates all components
- **Deployment** containerizes the entire system

