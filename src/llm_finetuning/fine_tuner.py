"""
LLM Fine-Tuning Implementation
Task 2.2: Fine-Tune LLM on Healthcare Datasets
"""

import os
import json
import time
import torch
import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

# Try to import optional dependencies
try:
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM,
        TrainingArguments, Trainer, DataCollatorForLanguageModeling,
        EarlyStoppingCallback
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset
    try:
        from datasets import load_metric
        HAS_LOAD_METRIC = True
    except ImportError:
        HAS_LOAD_METRIC = False
    HAS_TRAINING_DEPS = True
except ImportError:
    HAS_TRAINING_DEPS = False
    print("Warning: Training dependencies not available, fine-tuning disabled")

from .model_setup import LLMSetup, MODEL_CONFIGS
# Import config with fallback for relative import issues
try:
    from ..config import DATA_DIR
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"

class LLMFineTuner:
    """Handles fine-tuning of LLM on healthcare datasets"""

    def __init__(self, base_model_name: str = "qwen-7b", output_dir: Optional[str] = None):
        self.base_model_name = base_model_name
        self.output_dir = Path(output_dir) if output_dir else DATA_DIR / "rag_models" / "fine_tuned"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(__name__)

        # Model components
        self.base_model = None
        self.tokenizer = None
        self.peft_model = None
        self.trainer = None

        # Training state
        self.is_trained = False
        self.training_stats = {}

    def prepare_model_for_training(self) -> bool:
        """Prepare the base model for LoRA fine-tuning"""
        if not HAS_TRAINING_DEPS:
            self.logger.error("Training dependencies not available")
            return False

        try:
            # Load base model setup
            model_setup = LLMSetup(self.base_model_name)
            if not model_setup.load_model():
                return False

            self.base_model = model_setup.model
            self.tokenizer = model_setup.tokenizer

            # Prepare model for k-bit training (if quantized)
            self.base_model = prepare_model_for_kbit_training(self.base_model)

            # Configure LoRA - different target modules for different architectures
            if "distil" in self.base_model_name.lower():
                # DistilGPT-2 architecture
                target_modules = ["c_attn", "c_proj", "c_fc"]
            else:
                # LLaMA-style architectures
                target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

            lora_config = LoraConfig(
                r=16,  # Rank
                lora_alpha=32,
                target_modules=target_modules,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM"
            )

            # Get PEFT model
            self.peft_model = get_peft_model(self.base_model, lora_config)

            self.logger.info("Model prepared for LoRA fine-tuning")
            self.logger.info(f"Trainable parameters: {self.peft_model.get_nb_trainable_parameters()}")

            return True

        except Exception as e:
            self.logger.error(f"Failed to prepare model for training: {e}")
            return False

    def create_healthcare_dataset(self) -> Optional[Any]:
        """Create a healthcare-focused fine-tuning dataset"""
        try:
            # Healthcare Q&A pairs
            healthcare_qa = [
                {
                    "instruction": "What is diabetes mellitus?",
                    "response": "Diabetes mellitus is a chronic metabolic disorder characterized by elevated blood glucose levels due to insufficient insulin production, ineffective insulin utilization, or both. It can lead to serious complications affecting the eyes, kidneys, nerves, and cardiovascular system."
                },
                {
                    "instruction": "Explain hypertension and its risks.",
                    "response": "Hypertension, or high blood pressure, is a condition where the force of blood against artery walls is consistently too high. It increases risk of heart disease, stroke, kidney damage, and vision loss. Risk factors include obesity, smoking, stress, and family history."
                },
                {
                    "instruction": "What are common symptoms of asthma?",
                    "response": "Common asthma symptoms include wheezing, shortness of breath, chest tightness, and coughing, especially at night or early morning. Symptoms can be triggered by allergens, exercise, cold air, or respiratory infections."
                },
                {
                    "instruction": "How is blood pressure measured?",
                    "response": "Blood pressure is measured using a sphygmomanometer. The systolic pressure (top number) measures pressure during heartbeats, while diastolic pressure (bottom number) measures pressure between beats. Normal is less than 120/80 mmHg."
                },
                {
                    "instruction": "What is a FHIR bundle?",
                    "response": "A FHIR bundle is a collection of FHIR resources packaged together for transmission. It contains entries with fullUrl and resource elements, and can be used to represent search results, history, batches, or document collections."
                },
                {
                    "instruction": "Explain the difference between type 1 and type 2 diabetes.",
                    "response": "Type 1 diabetes is an autoimmune condition where the pancreas produces little or no insulin, usually diagnosed in childhood. Type 2 diabetes occurs when the body becomes resistant to insulin or doesn't produce enough, often related to lifestyle factors."
                },
                {
                    "instruction": "What are vital signs in healthcare?",
                    "response": "Vital signs include blood pressure, heart rate, respiratory rate, temperature, and oxygen saturation. They provide essential information about a patient's basic bodily functions and help assess overall health status."
                },
                {
                    "instruction": "Describe a typical FHIR Patient resource.",
                    "response": "A FHIR Patient resource contains demographic information including name, gender, birth date, address, and contact details. It may also include identifiers, marital status, and links to other resources like conditions or medications."
                },
                {
                    "instruction": "What is HbA1c and why is it important?",
                    "response": "HbA1c measures average blood glucose levels over the past 2-3 months by assessing glycated hemoglobin. It's important for diabetes management as it provides a long-term view of blood sugar control, helping guide treatment decisions."
                },
                {
                    "instruction": "Explain medication adherence.",
                    "response": "Medication adherence is the extent to which patients take medications as prescribed. Poor adherence can lead to treatment failure, disease progression, and increased healthcare costs. Factors affecting adherence include complexity, side effects, and patient understanding."
                }
            ]

            # FHIR-specific examples
            fhir_examples = [
                {
                    "instruction": "Extract patient conditions from this FHIR bundle.",
                    "input": '{"resourceType": "Bundle", "entry": [{"resource": {"resourceType": "Condition", "code": {"text": "diabetes"}, "subject": {"reference": "Patient/123"}}}, {"resource": {"resourceType": "Condition", "code": {"text": "hypertension"}, "subject": {"reference": "Patient/123"}}}]}"',
                    "response": "Patient 123 has the following conditions: diabetes, hypertension."
                },
                {
                    "instruction": "What medications are prescribed in this FHIR bundle?",
                    "input": '{"resourceType": "Bundle", "entry": [{"resource": {"resourceType": "MedicationRequest", "medicationCodeableConcept": {"text": "metformin"}, "subject": {"reference": "Patient/123"}}}, {"resource": {"resourceType": "MedicationRequest", "medicationCodeableConcept": {"text": "lisinopril"}, "subject": {"reference": "Patient/123"}}}]}"',
                    "response": "Patient 123 is prescribed: metformin, lisinopril."
                },
                {
                    "instruction": "Summarize patient observations from FHIR data.",
                    "input": '{"resourceType": "Bundle", "entry": [{"resource": {"resourceType": "Observation", "code": {"text": "blood_pressure"}, "valueString": "140/90"}}, {"resource": {"resourceType": "Observation", "code": {"text": "weight"}, "valueString": "180"}}]}"',
                    "response": "Patient observations: Blood pressure is 140/90 mmHg, weight is 180 lbs."
                }
            ]

            # Combine datasets
            all_examples = healthcare_qa + fhir_examples

            # Duplicate to reach minimum training size
            while len(all_examples) < 100:  # Minimum for meaningful training
                all_examples.extend(healthcare_qa[:10])

            # Format for different model types
            formatted_data = []
            for example in all_examples:
                if "qwen" in self.base_model_name.lower():
                    formatted_text = f"<|im_start|>user\n{example['instruction']}"
                    if 'input' in example:
                        formatted_text += f"\n\nInput: {example['input']}"
                    formatted_text += f"<|im_end|>\n<|im_start|>assistant\n{example['response']}<|im_end|>\n"
                elif "deepseek" in self.base_model_name.lower():
                    formatted_text = f"### Instruction:\n{example['instruction']}"
                    if 'input' in example:
                        formatted_text += f"\n\nInput: {example['input']}"
                    formatted_text += f"\n\n### Response:\n{example['response']}\n"
                else:
                    formatted_text = f"Instruction: {example['instruction']}\n"
                    if 'input' in example:
                        formatted_text += f"Input: {example['input']}\n"
                    formatted_text += f"Response: {example['response']}\n"

                formatted_data.append({"text": formatted_text})

            # Create dataset
            dataset = Dataset.from_list(formatted_data)

            self.logger.info(f"Created dataset with {len(dataset)} examples")
            return dataset

        except Exception as e:
            self.logger.error(f"Failed to create healthcare dataset: {e}")
            return None

    def tokenize_dataset(self, dataset: Any) -> Any:
        """Tokenize the dataset for training"""
        def tokenize_function(examples):
            # Handle different dataset formats
            if "text" in examples:
                # Standard text format
                text = examples["text"]
            elif "instruction" in examples and "output" in examples:
                # Instruction-response format
                text = [f"Instruction: {instr}\nResponse: {out}" for instr, out in zip(examples["instruction"], examples["output"])]
            else:
                # Fallback to first column
                first_col = list(examples.keys())[0]
                text = examples[first_col]

            return self.tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=512
            )

        # Determine which columns to remove
        if "text" in dataset.column_names:
            remove_columns = ["text"]
        elif "instruction" in dataset.column_names and "output" in dataset.column_names:
            remove_columns = ["instruction", "output"]
        else:
            remove_columns = []

        tokenized_dataset = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=remove_columns
        )

        return tokenized_dataset

    def setup_training_arguments(self) -> Any:
        """Setup training arguments for fine-tuning"""
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=3,
            per_device_train_batch_size=4,
            per_device_eval_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=1e-4,
            weight_decay=0.01,
            warmup_steps=100,
            logging_steps=10,
            save_steps=200,
            eval_strategy="steps",
            eval_steps=200,
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=True,  # Use mixed precision
            dataloader_pin_memory=False,
            report_to="none"  # Disable wandb/tensorboard
        )

        return training_args

    def fine_tune(self, train_dataset: Optional[Any] = None, eval_dataset: Optional[Any] = None) -> bool:
        """Execute the fine-tuning process"""
        if not HAS_TRAINING_DEPS:
            self.logger.error("Training dependencies not available")
            return False

        start_time = time.time()

        try:
            # Prepare model
            if not self.prepare_model_for_training():
                return False

            # Get or create dataset
            if train_dataset is None:
                train_dataset = self.create_healthcare_dataset()
                if train_dataset is None:
                    return False

            # Split for train/eval if no eval dataset provided
            if eval_dataset is None:
                train_test_split = train_dataset.train_test_split(test_size=0.1, seed=42)
                train_dataset = train_test_split["train"]
                eval_dataset = train_test_split["test"]

            # Tokenize datasets
            self.logger.info("Tokenizing datasets...")
            tokenized_train = self.tokenize_dataset(train_dataset)
            tokenized_eval = self.tokenize_dataset(eval_dataset)

            # Setup data collator
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=self.tokenizer,
                mlm=False  # Causal LM, not masked
            )

            # Setup training arguments
            training_args = self.setup_training_arguments()

            # Setup early stopping
            early_stopping = EarlyStoppingCallback(
                early_stopping_patience=3,
                early_stopping_threshold=0.01
            )

            # Create trainer
            self.trainer = Trainer(
                model=self.peft_model,
                args=training_args,
                train_dataset=tokenized_train,
                eval_dataset=tokenized_eval,
                data_collator=data_collator,
                callbacks=[early_stopping]
            )

            # Start training
            self.logger.info("Starting fine-tuning...")
            train_result = self.trainer.train()

            # Save model
            self.trainer.save_model(str(self.output_dir / "final_model"))
            self.tokenizer.save_pretrained(str(self.output_dir / "final_model"))

            # Training statistics
            training_time = time.time() - start_time

            self.training_stats = {
                "training_time_hours": training_time / 3600,
                "final_train_loss": getattr(train_result, 'training_loss', 'unknown'),
                "epochs_completed": 3,  # We set num_train_epochs=3
                "model_save_path": str(self.output_dir / "final_model"),
                "train_samples": len(tokenized_train),
                "eval_samples": len(tokenized_eval)
            }

            self.is_trained = True
            self.logger.info(f"Fine-tuning completed in {training_time:.2f} hours")
            return True

        except Exception as e:
            self.logger.error(f"Fine-tuning failed: {e}")
            return False

    def evaluate_model(self, test_dataset: Optional[Any] = None) -> Dict[str, Any]:
        """Evaluate the fine-tuned model"""
        if not self.is_trained or not self.trainer:
            return {"error": "Model not trained"}

        try:
            # Use trainer's eval_dataset or create a test set
            if test_dataset is None:
                # Create a small test set
                test_data = self.create_healthcare_dataset()
                if test_data:
                    test_split = test_data.train_test_split(test_size=0.2, seed=123)
                    test_dataset = test_split["test"]

            if test_dataset:
                # Tokenize test dataset
                tokenized_test = self.tokenize_dataset(test_dataset)

                # Evaluate
                eval_results = self.trainer.evaluate(tokenized_test)

                # Calculate perplexity if possible
                try:
                    perplexity = torch.exp(torch.tensor(eval_results["eval_loss"]))
                    eval_results["perplexity"] = perplexity.item()
                except:
                    eval_results["perplexity"] = None

                return eval_results
            else:
                return {"error": "No test dataset available"}

        except Exception as e:
            self.logger.error(f"Evaluation failed: {e}")
            return {"error": str(e)}

    def load_fine_tuned_model(self) -> Optional[LLMSetup]:
        """Load the fine-tuned model for inference"""
        if not self.is_trained:
            return None

        try:
            model_path = self.output_dir / "final_model"

            # Create a new LLM setup instance with the fine-tuned model
            fine_tuned_setup = LLMSetup(self.base_model_name)
            fine_tuned_setup.model_id = str(model_path)
            fine_tuned_setup.config = MODEL_CONFIGS.get(self.base_model_name, MODEL_CONFIGS["distilgpt2"])

            if fine_tuned_setup.load_model():
                self.logger.info("Fine-tuned model loaded successfully")
                return fine_tuned_setup
            else:
                return None

        except Exception as e:
            self.logger.error(f"Failed to load fine-tuned model: {e}")
            return None

    def get_training_stats(self) -> Dict[str, Any]:
        """Get training statistics"""
        return self.training_stats.copy()

    def cleanup(self):
        """Clean up training resources"""
        if self.trainer:
            del self.trainer
        if self.peft_model:
            del self.peft_model
        if self.base_model:
            del self.base_model
        if self.tokenizer:
            del self.tokenizer

        # Force garbage collection
        import gc
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.logger.info("Training resources cleaned up")
