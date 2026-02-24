"""
Configuration settings for FHIR Data Preparation and RAG Project
Component 1: Data Preparation and FHIR Handling
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
FHIR_BUNDLES_DIR = DATA_DIR / "fhir_bundles"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LLM_DIR = DATA_DIR / "llm"
RAG_MODELS_DIR = DATA_DIR / "rag_models"
VECTOR_STORES_DIR = DATA_DIR / "vector_stores"

# FHIR Configuration
FHIR_VERSION = "R4"
MIN_PATIENTS = 100
TARGET_PATIENTS = 200  # For scalability testing up to 1000

# Data generation settings
DIABETES_PREVALENCE = 0.20  # 20% of patients have diabetes
OTHER_CONDITIONS = [
    "Hypertension", "Asthma", "Depression", "Arthritis",
    "Heart Disease", "Chronic Kidney Disease", "Obesity"
]

# Processing settings
MAX_PROCESSING_TIME_MINUTES = 5
MEMORY_LIMIT_GB = 16  # For RTX 4070 VRAM consideration

# Embedding settings (for future integration)
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 512
OVERLAP_SIZE = 50

# Validation settings
VALIDATE_FHIR = True
VALIDATOR_URL = "https://validator.fhir.org/validate"

# Output formats
OUTPUT_FORMAT = "json"
PROCESSED_FORMAT = "csv"
