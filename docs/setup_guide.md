# FHIR RAG Healthcare AI - Setup and Usage Guide

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Quick Start with Docker](#quick-start-with-docker)
3. [Manual Installation](#manual-installation)
4. [Running the Application](#running-the-application)
5. [Testing and Validation](#testing-and-validation)
6. [Troubleshooting](#troubleshooting)
7. [Advanced Configuration](#advanced-configuration)

## Prerequisites

### System Requirements
- **Operating System**: Windows 10/11, macOS 10.15+, Ubuntu 18.04+
- **RAM**: Minimum 8GB, Recommended 16GB
- **Storage**: 5GB free space
- **GPU**: NVIDIA RTX 4070 or equivalent (optional, for optimal performance)

### Software Dependencies
- **Docker**: Version 20.10+ (recommended)
- **Docker Compose**: Version 2.0+ (recommended)
- **Python**: Version 3.10+ (if running without Docker)
- **Git**: For cloning the repository

### Hardware Recommendations
- **CPU**: Intel i5/AMD Ryzen 5 or better
- **GPU**: NVIDIA RTX 30-series or better (with CUDA support)
- **Storage**: SSD with at least 10GB free space

## Quick Start with Docker

### Option 1: Using Deployment Script (Recommended)

```bash
# Clone the repository
git clone <repository-url>
cd healthcare-rag-ai

# Make deployment script executable
chmod +x deploy.sh

# Run complete deployment (build, run, test)
./deploy.sh all
```

### Option 2: Using Make Commands

```bash
# Clone and enter project directory
git clone <repository-url>
cd healthcare-rag-ai

# Build and run
make all

# Or step by step:
make build    # Build Docker image
make run      # Start application
make test     # Run test suite
```

### Option 3: Using Docker Compose Directly

```bash
# Build and run
docker-compose up --build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f

# Run tests
docker-compose --profile test run --rm test-runner
```

### What Happens in Quick Start

1. **Docker Build**: Creates container with all dependencies
2. **Data Generation**: Generates synthetic FHIR healthcare data
3. **Model Setup**: Initializes local healthcare AI assistant
4. **RAG Pipeline**: Sets up retrieval-augmented generation system
5. **Testing**: Runs comprehensive test suite
6. **Demo**: Executes healthcare query demonstrations

## Manual Installation

### Step 1: Clone Repository

```bash
git clone <repository-url>
cd healthcare-rag-ai
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Initialize Data

```bash
# Generate synthetic healthcare data
python main.py --full --patients 200

# This creates:
# - data/fhir_bundles/ (200 FHIR patient bundles)
# - data/processed/ (processed data and text chunks)
# - data/vector_stores/ (indexed documents)
```

### Step 5: Run Application

```bash
# Run isolated demo
python demo.py

# Or use CLI interface
python cli_app.py --interactive
```

## Running the Application

### CLI Interface

```bash
# Single query
python cli_app.py --query "What is diabetes?"

# Analytics query
python cli_app.py --analytics "count patients with diabetes"

# Interactive mode
python cli_app.py --interactive
```

### Available CLI Commands

```
usage: cli_app.py [-h] [--init-only] [--query QUERY] [--analytics ANALYTICS] [--interactive]

FHIR Data RAG CLI Application

options:
  -h, --help            show this help message and exit
  --init-only           Initialize system and exit (for testing startup time)
  --query QUERY         Run a single RAG query
  --analytics ANALYTICS Run an analytics query
  --interactive         Run in interactive mode
```

### Interactive Mode Commands

```
🤖 FHIR RAG Interactive Mode
============================================================
Enter queries (type 'quit' to exit)
Examples:
  - What is diabetes?
  - Find patients with diabetes
  - count patients with diabetes (analytics)
```

### Docker Operations

```bash
# Start services
docker-compose up -d

# View application logs
docker-compose logs -f healthcare-rag-ai

# Stop services
docker-compose down

# Run tests
docker-compose --profile test run --rm test-runner

# Access container shell
docker-compose exec healthcare-rag-ai bash
```

## Testing and Validation

### Run Complete Test Suite

```bash
# Using deployment script
./deploy.sh test

# Using make
make test

# Direct pytest execution
python -m pytest tests/ -v
```

### Test Categories

```bash
# Unit tests only
python -m pytest tests/unit/ -v

# Integration tests
python -m pytest tests/integration/ -v

# Performance tests
python -m pytest tests/performance/ -v

# RAG evaluation
python -m pytest tests/integration/test_rag_evaluation.py -v
```

### Test Results

After running tests, check:
- `test_reports/coverage.xml` - Coverage report
- `test_reports/test_summary.json` - Test results summary
- `htmlcov/index.html` - HTML coverage report

### Performance Benchmarks

```bash
# Run performance tests
python -m pytest tests/performance/ -v --durations=10

# Expected results:
# - Query latency: < 5 seconds
# - Memory usage: < 8GB
# - CPU usage: Monitored during execution
```

## Troubleshooting

### Common Issues

#### Docker Build Failures

**Issue**: `ERROR: Could not install packages due to an OSError`

**Solution**:
```bash
# Clear Docker cache
docker system prune -a

# Rebuild without cache
docker-compose build --no-cache

# Or use deployment script
./deploy.sh clean
./deploy.sh build
```

#### Memory Issues

**Issue**: `MemoryError` or slow performance

**Solutions**:
```bash
# Reduce dataset size
python main.py --full --patients 100

# Increase Docker memory limit
# In Docker Desktop: Settings > Resources > Memory > Increase to 8GB+

# Run with reduced parallelism
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest tests/unit/ -n 1
```

#### Import Errors

**Issue**: `ModuleNotFoundError` for optional dependencies

**Solution**: The application is designed to work without optional dependencies. Check that core requirements are installed:

```bash
pip install pandas numpy faker requests
```

#### Port Conflicts

**Issue**: Port 8501 already in use

**Solution**:
```bash
# Change port in docker-compose.yml
ports:
  - "8502:8501"  # Change host port to 8502
```

### Performance Optimization

#### For RTX 4070 GPU

```bash
# Ensure CUDA is available
python -c "import torch; print(torch.cuda.is_available())"

# Monitor GPU usage during execution
nvidia-smi --loop=1 --filename=gpu_log.csv
```

#### Memory Optimization

```bash
# Use smaller batch sizes
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Clear cache periodically
python -c "import torch; torch.cuda.empty_cache()"
```

### Data Issues

#### Regenerate Data

```bash
# Clean old data
rm -rf data/

# Regenerate
python main.py --full --patients 200
```

#### Validate Data Integrity

```bash
# Check data files exist
ls -la data/
ls -la data/processed/
ls -la data/vector_stores/

# Validate JSON files
python -c "import json; json.load(open('data/processed/text_chunks.json'))"
```

## Advanced Configuration

### Environment Variables

```bash
# Set custom data directory
export DATA_DIR=/custom/path/to/data

# Configure logging level
export LOG_LEVEL=DEBUG

# Set custom ports
export STREAMLIT_PORT=8502

# Configure model settings
export MAX_TOKENS=512
export TEMPERATURE=0.7
```

### Custom Configuration

Override settings in `src/config.py`:

```python
# Configuration overrides (edit src/config.py)
TARGET_PATIENTS = 500               # Increase patient count
CHUNK_SIZE = 256                    # Adjust chunk size
OVERLAP_SIZE = 32                   # Adjust chunk overlap
MAX_PROCESSING_TIME_MINUTES = 10    # Allow more processing time
```

### Scaling Configuration

#### Large Dataset Processing

```python
# In config.py or custom config
TARGET_PATIENTS = 1000  # Increase for larger datasets
MAX_PROCESSING_TIME_MINUTES = 10  # Allow more processing time
MEMORY_LIMIT_GB = 32  # Increase memory limit
```

#### High-Performance Setup

```python
# Optimize for RTX 4070
CHUNK_SIZE = 512
BATCH_SIZE = 8
USE_GPU = True
PARALLEL_WORKERS = 4
```

### Monitoring and Logging

#### Enable Detailed Logging

```python
# In config or environment
LOG_LEVEL = "DEBUG"
ENABLE_PERFORMANCE_LOGGING = True
LOG_TO_FILE = True
LOG_FILE_PATH = "logs/healthcare_rag.log"
```

#### Performance Monitoring

```bash
# Monitor system resources
python -c "
import psutil
import time

for _ in range(10):
    print(f'CPU: {psutil.cpu_percent()}%, Memory: {psutil.virtual_memory().percent}%')
    time.sleep(1)
"
```

## API Reference

### Core Classes

#### FHIRGenerator
```python
from src.fhir_generator import FHIRGenerator

generator = FHIRGenerator(seed=42)
bundles = generator.generate_and_save(num_patients=100)
```

#### FHIRProcessor
```python
from src.preprocessor import FHIRProcessor

processor = FHIRProcessor()
processed_df = processor.process_directory()  # Process all bundles in data/fhir_bundles/
stats = processor.get_processing_stats()
```

#### LLMSetup and LocalHealthcareAssistant
```python
from src.llm_finetuning import LLMSetup

llm_setup = LLMSetup("local_healthcare_assistant")
llm_setup.load_model()
response = llm_setup.generate_response("What is diabetes?")
```

#### RAGPipeline
```python
from src.rag_system import RAGPipeline, FHIRVectorStore
from src.llm_finetuning import LLMSetup

vector_store = FHIRVectorStore()
vector_store.build_vectorstore(chunks=chunks)

llm_setup = LLMSetup("local_healthcare_assistant")
llm_setup.load_model()

pipeline = RAGPipeline(vector_store=vector_store, llm_setup=llm_setup)
pipeline.initialize()
result = pipeline.query("Find patients with diabetes")
```

### CLI Programmatic Usage

```python
from cli_app import FHIRCLIApp

app = FHIRCLIApp()
app.initialize()
result = app.run_query("What is diabetes?")
print(result['answer'])
```

## Support and Contributing

### Getting Help

1. Check this documentation first
2. Review the troubleshooting section
3. Check existing issues on GitHub
4. Run diagnostics: `python demo.py`

### Development Setup

```bash
# Install all dependencies (includes dev/test packages)
pip install -r requirements.txt

# Run tests with coverage
pytest --cov=src --cov-report=html
```

### Contributing Guidelines

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

---

## Quick Reference

### Essential Commands

```bash
# Docker deployment
./deploy.sh all              # Complete deployment
./deploy.sh logs             # View logs
./deploy.sh stop             # Stop services

# Local development
python demo.py  # Run demo
python cli_app.py --interactive  # CLI interface
python run_component5_tests.py    # Run tests

# Data management
python main.py --full        # Generate data
python main.py --task2       # Process existing data
```

### File Structure

```
healthcare-rag-ai/
├── src/                     # Source code
├── tests/                   # Test suites
├── data/                    # Generated data
├── docs/                    # Documentation
├── Dockerfile              # Container config
├── docker-compose.yml      # Orchestration
├── requirements.txt        # Dependencies
└── deploy.sh              # Deployment script
```

This setup guide provides comprehensive instructions for deploying and using the FHIR RAG Healthcare AI system in both Docker and local environments.
