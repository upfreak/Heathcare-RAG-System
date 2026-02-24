#!/usr/bin/env python3
"""
Main execution script for FHIR Data Preparation and RAG Project
Component 1: Data Preparation and FHIR Handling
"""

import argparse
import logging
import time
from pathlib import Path

from src.config import MIN_PATIENTS, TARGET_PATIENTS
from src.fhir_generator import FHIRGenerator, FHIRValidator
from src.preprocessor import FHIRProcessor, TextChunker


def setup_logging(level=logging.INFO):
    """Configure logging for the application"""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('fhir_project.log'),
            logging.StreamHandler()
        ]
    )


def run_task_1_1(num_patients: int = TARGET_PATIENTS, validate: bool = True):
    """Execute Task 1.1: Generate Synthetic FHIR Bundles"""
    print("="*60)
    print("TASK 1.1: GENERATING SYNTHETIC FHIR BUNDLES")
    print("="*60)

    start_time = time.time()

    try:
        # Initialize generator
        generator = FHIRGenerator(seed=42)  # Use fixed seed for reproducibility

        # Generate and save bundles
        bundles = generator.generate_and_save(num_patients)

        generation_time = time.time() - start_time
        print(f"Generation time: {generation_time:.2f} seconds")

        # Validate bundles if requested
        if validate:
            print("\nValidating generated bundles...")
            validator = FHIRValidator()
            validation_results = validator.validate_directory()

            validator.print_validation_report(validation_results)

            if validation_results["valid_files"] == validation_results["total_files"]:
                print("✅ All bundles passed validation!")
            else:
                print(f"⚠️  {validation_results['invalid_files']} bundles had validation issues")

        return len(bundles) >= MIN_PATIENTS

    except Exception as e:
        print(f"❌ Error in Task 1.1: {str(e)}")
        logging.error(f"Task 1.1 failed: {str(e)}")
        return False


def run_task_1_2(validate: bool = True):
    """Execute Task 1.2: Preprocess FHIR Data for RAG"""
    print("="*60)
    print("TASK 1.2: PREPROCESSING FHIR DATA FOR RAG")
    print("="*60)

    start_time = time.time()

    try:
        # Initialize processor
        processor = FHIRProcessor()

        # Process all bundles in the data directory
        processed_df = processor.process_directory()

        processing_time = time.time() - start_time
        print(f"Processing time: {processing_time:.2f} seconds")

        if processed_df.empty:
            print("❌ No data was processed")
            return False

        # Display processing statistics
        stats = processor.get_processing_stats()
        print("\nProcessing Statistics:")
        print(f"  - Bundles processed: {stats['bundles_processed']}")
        print(f"  - Patients extracted: {stats['patients_extracted']}")
        print(f"  - Conditions extracted: {stats['conditions_extracted']}")
        print(f"  - Observations extracted: {stats['observations_extracted']}")
        print(f"  - Medications extracted: {stats['medications_extracted']}")
        print(f"  - Total records: {len(processed_df)}")

        # Validate processed data
        if validate:
            validation_results = processor.validate_processed_data(processed_df)
            print("\nData Validation:")
            print(f"  - Has required columns: {validation_results['has_required_columns']}")
            print(f"  - Minimum records: {validation_results['min_records']}")
            print(f"  - Has patient info: {validation_results['has_patient_info']}")
            print(f"  - Has conditions: {validation_results['has_conditions']}")
            print(f"  - Has observations: {validation_results['has_observations']}")
            print(f"  - Has medications: {validation_results['has_medications']}")
            print(f"  - Data quality: {validation_results['data_quality_score']:.1%}")

            if validation_results['data_quality_score'] >= 0.8:
                print("✅ Data quality is good!")
            else:
                print("⚠️  Data quality could be improved")

        # Create text chunks for RAG
        print("\nCreating text chunks for RAG...")
        chunker = TextChunker()
        text_chunks = chunker.create_all_chunks(processed_df)

        if text_chunks:
            chunker.save_chunks(text_chunks)

            # Validate chunks
            chunk_validation = chunker.validate_chunks(text_chunks)
            print("\nText Chunking Results:")
            print(f"  - Total chunks created: {chunk_validation['total_chunks']}")
            print(f"  - Unique patients: {chunk_validation['unique_patients']}")
            print(f"  - Chunk types: {chunk_validation['chunk_types']}")
            print(f"  - Average chunk length: {chunk_validation['avg_chunk_length']:.0f} characters")
            print(f"  - Chunks with metadata: {chunk_validation['chunks_with_metadata']}")

            if chunk_validation['total_chunks'] > 0:
                print("✅ Text chunks created successfully!")
                return True
            else:
                print("❌ No text chunks were created")
                return False
        else:
            print("❌ Failed to create text chunks")
            return False

    except Exception as e:
        print(f"❌ Error in Task 1.2: {str(e)}")
        logging.error(f"Task 1.2 failed: {str(e)}")
        return False


def run_full_pipeline(num_patients: int = TARGET_PATIENTS, validate: bool = True):
    """Run the complete pipeline (both tasks)"""
    print("🚀 STARTING FHIR DATA PREPARATION AND RAG PIPELINE")
    print("="*60)

    setup_logging()

    # Run Task 1.1
    task1_success = run_task_1_1(num_patients, validate)

    if not task1_success:
        print("\n❌ Pipeline failed at Task 1.1")
        return False

    # Run Task 1.2
    task2_success = run_task_1_2(validate)

    if task2_success:
        print("\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print("Generated FHIR bundles and processed data are ready for RAG applications.")
        return True
    else:
        print("\n❌ Pipeline failed at Task 1.2")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="FHIR Data Preparation and RAG Project - Component 1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --full                    # Run complete pipeline
  python main.py --task1 --patients 150    # Generate 150 patients
  python main.py --task2                   # Process existing data
  python main.py --full --no-validate      # Skip validation for speed
        """
    )

    parser.add_argument('--full', action='store_true',
                       help='Run the complete pipeline (Tasks 1.1 and 1.2)')
    parser.add_argument('--task1', action='store_true',
                       help='Run only Task 1.1 (Generate FHIR bundles)')
    parser.add_argument('--task2', action='store_true',
                       help='Run only Task 1.2 (Process FHIR data)')
    parser.add_argument('--patients', type=int, default=TARGET_PATIENTS,
                       help=f'Number of patients to generate (default: {TARGET_PATIENTS})')
    parser.add_argument('--validate', action='store_true', default=True,
                       help='Enable validation (default: True)')
    parser.add_argument('--no-validate', action='store_false', dest='validate',
                       help='Disable validation for faster execution')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')

    args = parser.parse_args()

    # Set logging level
    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(log_level)

    # Validate arguments
    if not any([args.full, args.task1, args.task2]):
        print("❌ Please specify --full, --task1, or --task2")
        parser.print_help()
        return 1

    if args.patients < MIN_PATIENTS:
        print(f"⚠️  Warning: {args.patients} patients is below minimum ({MIN_PATIENTS})")

    success = False

    try:
        if args.full:
            success = run_full_pipeline(args.patients, args.validate)
        elif args.task1:
            success = run_task_1_1(args.patients, args.validate)
        elif args.task2:
            success = run_task_1_2(args.validate)

        return 0 if success else 1

    except KeyboardInterrupt:
        print("\n⚠️  Operation cancelled by user")
        return 1
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")
        logging.error(f"Unexpected error: {str(e)}")
        return 1


if __name__ == "__main__":
    exit(main())
