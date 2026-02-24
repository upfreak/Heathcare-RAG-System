# Healthcare RAG System

A privacy-preserving healthcare AI system that generates synthetic FHIR patient data, processes it through a RAG (Retrieval-Augmented Generation) pipeline, and serves medical Q&A through a local LLM — all running entirely offline.

Built on the HL7 FHIR R4 standard with LangChain, FAISS vector search, and a local healthcare assistant that requires zero external API calls.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Data Pipeline](#data-pipeline)
  - [RAG System](#rag-system)
  - [Application Interfaces](#application-interfaces)
  - [Docker Deployment](#docker-deployment)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Synthetic FHIR Data Generation** — Produces 100–1000+ realistic patient records with conditions, observations, and medications using configurable prevalence rates (e.g., 20% diabetes).
- **FHIR R4 Compliance** — Generates valid HL7 FHIR R4 bundles with SNOMED CT and LOINC coded resources (Patient, Condition, Observation, MedicationRequest).
- **RAG Pipeline** — Combines FAISS/local vector search with LLM generation via LangChain for context-aware medical Q&A.
- **Local Healthcare LLM** — Rule-based medical knowledge assistant that works without GPU, external APIs, or internet access.
- **Complete Privacy** — All data generation, processing, and inference happen locally. No patient data ever leaves the system.
- **Docker Ready** — Microservices architecture with Docker Compose, health checks, and one-command deployment.

## Architecture

```
FHIR Generation ─> Data Processing ─> Text Chunking ─> Vector Store ─> RAG Pipeline ─> App/CLI
     |                   |                  |                |               |
 FHIRGenerator     FHIRProcessor      TextChunker     FAISS/Local     RAGPipeline
 FHIRValidator                                        VectorStore     LLMSetup
```

The system is organized into six components:

| Component | Purpose |
|-----------|---------|
| **Data Preparation** | Generate synthetic FHIR bundles and preprocess into text chunks |
| **LLM Fine-Tuning** | Local healthcare assistant with built-in medical knowledge |
| **RAG Setup** | Vector store indexing and retrieval-augmented generation |
| **Application** | Streamlit web app, CLI interface, and analytics dashboard |
| **Testing** | Unit, integration, performance, and RAG evaluation tests |
| **Deployment** | Docker containerization with orchestration and monitoring |

For detailed architecture documentation, see [`docs/architecture.md`](docs/architecture.md).

## Prerequisites

- **Python** 3.10+
- **pip** (Python package manager)
- **Git**
- **Docker** and **Docker Compose** (optional, for containerized deployment)
- **NVIDIA GPU** with CUDA (optional, for accelerated LLM inference — tested on RTX 4070)

## Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/healthcare-rag-system.git
   cd healthcare-rag-system
   ```

2. **Create a virtual environment** (recommended)

   ```bash
   python -m venv venv

   # Linux / macOS
   source venv/bin/activate

   # Windows
   venv\Scripts\activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   > **Note:** The core pipeline (data generation, processing, local RAG) works with minimal dependencies (`faker`, `pandas`, `numpy`, `psutil`). GPU-dependent packages (`torch`, `transformers`, `bitsandbytes`) are only needed for accelerated LLM inference and fine-tuning.

4. **Windows users** — set UTF-8 encoding to avoid console output issues:

   ```bash
   set PYTHONIOENCODING=utf-8
   ```

## Quick Start

Run the complete data pipeline and verify everything works in under two minutes:

```bash
# Generate 100 synthetic patients, process into FHIR bundles, and create RAG-ready text chunks
python main.py --full --patients 100
```

Expected output:
```
TASK 1.1: GENERATING SYNTHETIC FHIR BUNDLES
  Generated 100 patients...
  All bundles passed validation!

TASK 1.2: PREPROCESSING FHIR DATA FOR RAG
  Bundles processed: 100
  Text chunks created successfully!

PIPELINE COMPLETED SUCCESSFULLY!
```

Then try an interactive query:

```bash
python cli_app.py --query "What is diabetes?"
```

## Usage

### Data Pipeline

The data pipeline generates synthetic FHIR bundles and processes them into text chunks suitable for vector embedding.

```bash
# Run the full pipeline (generate + process)
python main.py --full

# Generate only (Task 1.1) — creates FHIR bundles in data/fhir_bundles/
python main.py --task1 --patients 200

# Process only (Task 1.2) — reads existing bundles, outputs text chunks to data/processed/
python main.py --task2

# Skip FHIR validation for faster execution
python main.py --full --no-validate

# Enable debug logging
python main.py --full --verbose
```

**CLI options:**

| Flag | Description | Default |
|------|-------------|---------|
| `--full` | Run complete pipeline (generate + process) | — |
| `--task1` | Generate FHIR bundles only | — |
| `--task2` | Process existing bundles only | — |
| `--patients N` | Number of patients to generate | 200 |
| `--validate` / `--no-validate` | Enable/disable FHIR validation | enabled |
| `--verbose` | Enable debug-level logging | off |

### RAG System

Build the vector store and query the RAG pipeline:

```bash
# Build RAG system and run demo queries
python run_component3.py --demo

# Interactive healthcare Q&A mode
python run_component3.py --interactive

# Specify models (requires GPU)
python run_component3.py --llm-model qwen-7b --embedding-model sentence-transformers/all-MiniLM-L6-v2 --quantize
```

### Application Interfaces

**Web Application** (requires Streamlit):

```bash
streamlit run app.py
```

**Command-Line Interface:**

```bash
# Single query
python cli_app.py --query "What medical conditions are most common?"

# Analytics query
python cli_app.py --analytics "count patients with diabetes"

# Interactive mode
python cli_app.py --interactive
```

**Isolated Demo** (zero external dependencies):

```bash
python demo.py
```

### Docker Deployment

Deploy the full system as microservices:

```bash
# One-command build, start, and test
./deploy.sh all

# Or step by step
docker-compose up -d
docker-compose logs -f

# Run tests inside the container
docker-compose --profile test run --rm test-runner

# Tear down
docker-compose down
```

The Docker setup runs two services:
- **Main App** — RAG pipeline, data processing, API endpoints
- **LLM Service** — Dedicated healthcare LLM with REST API and health checks

See [`docs/setup_guide.md`](docs/setup_guide.md) for advanced deployment options.

## Testing

The project includes 149 tests across four categories:

```bash
# Run all tests
pytest

# Run by category
pytest tests/unit/ -v               # Unit tests
pytest tests/integration/ -v        # Integration tests
pytest tests/performance/ -v        # Performance benchmarks
pytest -m rag_eval -v               # RAG evaluation metrics

# Run with coverage report
pytest --cov=src --cov-report=html
# Open htmlcov/index.html to view the report

# Run only fast tests (skip stress tests)
pytest -m "not slow"
```

**Test markers:**

| Marker | Description |
|--------|-------------|
| `unit` | Isolated component tests |
| `integration` | End-to-end pipeline tests |
| `performance` | Benchmarking and memory profiling |
| `rag_eval` | RAG quality metrics (faithfulness, relevance, completeness) |
| `slow` | Long-running stress tests |

## Project Structure

```
.
├── src/
│   ├── config.py                  # Global configuration
│   ├── fhir_generator/            # FHIR bundle generation and validation
│   │   ├── generator.py
│   │   └── validator.py
│   ├── preprocessor/              # Data processing and text chunking
│   │   ├── processor.py
│   │   └── text_chunker.py
│   ├── rag_system/                # Vector store and RAG pipeline
│   │   ├── vector_store.py
│   │   └── rag_pipeline.py
│   └── llm_finetuning/           # LLM setup, client, and local assistant
│       ├── model_setup.py
│       └── llm_client.py
├── tests/
│   ├── conftest.py                # Shared fixtures and test utilities
│   ├── unit/                      # Unit tests
│   ├── integration/               # Integration and RAG evaluation tests
│   └── performance/               # Benchmarking tests
├── data/
│   ├── fhir_bundles/              # Generated FHIR JSON bundles
│   └── processed/                 # Text chunks and processed DataFrames
├── docs/
│   ├── architecture.md            # System architecture documentation
│   ├── setup_guide.md             # Detailed setup and deployment guide
│   └── portfolio.md               # Project showcase and metrics
├── main.py                        # Data pipeline entry point
├── app.py                         # Streamlit web application
├── cli_app.py                     # Command-line interface
├── run_component2.py              # LLM setup and fine-tuning runner
├── run_component3.py              # RAG system runner
├── deploy.sh                      # Deployment automation script
├── docker-compose.yml             # Docker service orchestration
├── Dockerfile                     # Main application container
├── Dockerfile.llm                 # LLM service container
├── Makefile                       # Build and management shortcuts
├── pytest.ini                     # Test configuration
└── requirements.txt               # Python dependencies
```

## Configuration

Key settings are in `src/config.py`:

```python
# Patient generation
TARGET_PATIENTS = 200
DIABETES_PREVALENCE = 0.20        # 20% prevalence rate

# Processing
MAX_PROCESSING_TIME_MINUTES = 5
MEMORY_LIMIT_GB = 16              # RTX 4070 VRAM

# Embedding
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 512
OVERLAP_SIZE = 50
```

## Troubleshooting

**`UnicodeEncodeError` on Windows**

Set the encoding environment variable before running:

```bash
set PYTHONIOENCODING=utf-8
```

**Out of memory during LLM inference**

Use 4-bit quantization to reduce VRAM usage:

```bash
python run_component2.py --quantize
```

**Tests fail with `ModuleNotFoundError`**

Ensure the `src` directory is on the Python path. The test configuration in `pytest.ini` handles this automatically when running via `pytest` from the project root.

**Slow FHIR validation**

Skip validation for faster iteration:

```bash
python main.py --full --no-validate
```

**Docker build fails**

Verify Docker and Docker Compose are installed, then try a clean build:

```bash
docker-compose build --no-cache
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Make your changes, following the existing code style
4. Add or update tests for new functionality
5. Run the test suite and ensure all tests pass (`pytest`)
6. Commit your changes (`git commit -m "Add your feature"`)
7. Push to your branch (`git push origin feature/your-feature`)
8. Open a Pull Request

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
