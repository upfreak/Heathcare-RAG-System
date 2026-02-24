#!/usr/bin/env python3
"""
Run Component 2: LLM Fine-Tuning
Main script for LLM setup and fine-tuning
"""

import argparse
import json
import logging
from pathlib import Path

# Add src to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from llm_finetuning import LLMSetup, LLMFineTuner, HealthcareDataset

def setup_logging(verbose: bool = False):
    """Setup logging"""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

def run_llm_setup(args):
    """Run Task 2.1: LLM Setup"""
    print("="*60)
    print("EPIC 2 - TASK 2.1: LLM SETUP")
    print("="*60)

    # Use local healthcare assistant by default for isolation
    model_name = "local_healthcare_assistant"
    print(f"Using local healthcare assistant (isolated, no external dependencies)")

    # Initialize LLM setup
    llm_setup = LLMSetup(model_name)

    # Check system requirements
    print("Checking system requirements...")
    requirements = llm_setup.check_system_requirements()

    print(f"CUDA Available: {requirements['cuda_available']}")
    if requirements['cuda_available']:
        print(f"GPU: {requirements['gpu_name']}")
        print(f"GPU Memory: {requirements['gpu_memory_gb']:.1f} GB")
        print(f"Model Supported: {requirements['model_supported']}")
    print(f"CPU Cores: {requirements['cpu_count']}")

    if not requirements['model_supported']:
        print("⚠️  Warning: Selected model may not be optimal for your hardware")

    # Load model
    print(f"\nLoading model: {args.model}")
    if llm_setup.load_model(use_quantization=args.quantize):
        print("✅ Model loaded successfully")
        print(f"Model info: {json.dumps(llm_setup.get_model_info(), indent=2)}")

        # Test inference
        print("\nTesting inference with healthcare prompts...")
        test_results = llm_setup.test_basic_inference()

        print(f"Test Results:")
        print(f"  - Successful responses: {test_results['successful_responses']}/{test_results['total_prompts']}")
        if test_results['average_inference_time'] > 0:
            print(f"  - Average inference time: {test_results['average_inference_time']:.2f}s")
        # Show sample responses
        for i, response in enumerate(test_results['responses'][:2]):  # Show first 2
            print(f"\nSample Response {i+1}:")
            print(f"  Q: {response['prompt']}")
            print(f"  A: {response['response'][:100]}...")
            print(f"  Time: {response['inference_time']:.2f}s")

        return llm_setup
    else:
        print("❌ Failed to load model")
        return None

def run_fine_tuning(args, llm_setup=None):
    """Run Task 2.2: Fine-tuning"""
    print("\n" + "="*60)
    print("EPIC 2 - TASK 2.2: LLM FINE-TUNING")
    print("="*60)

    if not llm_setup:
        print("Loading base model for fine-tuning...")
        llm_setup = LLMSetup(args.model)
        if not llm_setup.load_model():
            print("❌ Failed to load base model")
            return None

    # Initialize fine-tuner
    fine_tuner = LLMFineTuner(base_model_name=args.model)

    # Create dataset
    print("Creating healthcare training dataset...")
    dataset = fine_tuner.create_healthcare_dataset()

    if not dataset:
        print("❌ Failed to create training dataset")
        return None

    print(f"✅ Created dataset with {len(dataset)} examples")

    # Fine-tune (this will take time)
    if args.do_training:
        print("\nStarting fine-tuning process...")
        print("⚠️  This may take 1-2 hours depending on your hardware")

        success = fine_tuner.fine_tune(train_dataset=dataset)

        if success:
            print("✅ Fine-tuning completed successfully")

            # Get training stats
            stats = fine_tuner.get_training_stats()
            print(f"Training Statistics:")
            print(f"  - Training time: {stats.get('training_time_hours', 0):.2f} hours")
            print(f"  - Final loss: {stats.get('final_train_loss', 'N/A')}")
            print(f"  - Epochs completed: {stats.get('epochs_completed', 0)}")
            print(f"  - Model saved to: {stats.get('model_save_path', 'N/A')}")

            # Evaluate
            print("\nEvaluating fine-tuned model...")
            eval_results = fine_tuner.evaluate_model()

            if eval_results and 'eval_loss' in eval_results:
                print(f"Evaluation Results:")
                print(f"  - Validation Loss: {eval_results['eval_loss']:.4f}")
                if 'perplexity' in eval_results:
                    print(f"  - Perplexity: {eval_results['perplexity']:.2f}")

            return fine_tuner
        else:
            print("❌ Fine-tuning failed")
            return None
    else:
        print("Skipping actual training (--do-training not specified)")
        return fine_tuner

def benchmark_model(llm_setup):
    """Benchmark model performance"""
    if not llm_setup:
        return

    print("\n" + "="*40)
    print("MODEL BENCHMARKING")
    print("="*40)

    results = llm_setup.benchmark_inference(num_runs=3)

    if results.get('average_time'):
        print("Benchmark Results:")
        print(f"  - Average time: {results.get('average_time', 0):.2f}s")
        print(f"  - Min time: {results.get('min_time', 0):.2f}s")
        print(f"  - Max time: {results.get('max_time', 0):.2f}s")
        print(f"Successful runs: {results.get('successful_runs', 0)}/{results.get('total_runs', 0)}")

        if results['average_time'] < 10:
            print("✅ Inference time within acceptable limits (< 10 seconds)")
        else:
            print("⚠️  Inference time exceeds recommended limit")
    else:
        print("❌ Benchmarking failed")

def main():
    parser = argparse.ArgumentParser(description="Component 2: LLM Fine-Tuning")
    parser.add_argument("--model", type=str, default="local_healthcare_assistant",
                       choices=["local_healthcare_assistant", "qwen-7b", "deepseek-coder-6.7b", "microsoft-dialoGPT", "distilgpt2"],
                       help="Model to use (default: local_healthcare_assistant)")
    parser.add_argument("--quantize", action="store_true",
                       help="Use 4-bit quantization (recommended for RTX 4070)")
    parser.add_argument("--do-training", action="store_true",
                       help="Actually perform fine-tuning (takes 1-2 hours)")
    parser.add_argument("--benchmark", action="store_true",
                       help="Run performance benchmarking")
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")

    args = parser.parse_args()

    setup_logging(args.verbose)

    print("🚀 EPIC 2: LLM FINE-TUNING")
    print("="*60)

    # Task 2.1: LLM Setup
    llm_setup = run_llm_setup(args)

    if not llm_setup:
        print("\n❌ Component 2 failed at Task 2.1")
        return 1

    # Task 2.2: Fine-tuning
    fine_tuner = run_fine_tuning(args, llm_setup)

    if not fine_tuner:
        print("\n❌ Component 2 failed at Task 2.2")
        return 1

    # Optional benchmarking
    if args.benchmark:
        benchmark_model(llm_setup)

    print("\n" + "="*60)
    print("🎉 EPIC 2 COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("✅ Task 2.1: LLM setup and inference testing completed")
    print("✅ Task 2.2: Fine-tuning framework ready (training optional)")

    if not args.do_training:
        print("\n💡 To perform actual fine-tuning, run with --do-training")
        print("   Note: This requires significant compute resources (1-2 hours)")

    return 0

if __name__ == "__main__":
    exit(main())
