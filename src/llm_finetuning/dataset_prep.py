"""
Healthcare Dataset Preparation
Creates fine-tuning datasets from healthcare sources
"""

import json
import random
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

# Try to import optional dependencies
try:
    from datasets import Dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False
    print("Warning: datasets library not available, using basic data structures")

# Import config with fallback for relative import issues
try:
    from ..config import DATA_DIR
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"

class HealthcareDataset:
    """Creates and manages healthcare datasets for LLM fine-tuning"""

    def __init__(self, output_dir: Optional[str] = None):
        self.output_dir = Path(output_dir) if output_dir else DATA_DIR / "llm" / "datasets"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger(__name__)

    def create_medical_qa_dataset(self) -> List[Dict[str, Any]]:
        """Create a comprehensive medical Q&A dataset"""
        qa_pairs = [
            # Diabetes
            {
                "question": "What is diabetes mellitus?",
                "answer": "Diabetes mellitus is a chronic metabolic disorder characterized by persistently high blood sugar levels. It occurs when the pancreas doesn't produce enough insulin or when the body can't effectively use the insulin it produces."
            },
            {
                "question": "What are the main types of diabetes?",
                "answer": "The main types of diabetes are: Type 1 diabetes (autoimmune condition requiring insulin), Type 2 diabetes (insulin resistance, often lifestyle-related), and gestational diabetes (during pregnancy)."
            },
            {
                "question": "What are common symptoms of diabetes?",
                "answer": "Common symptoms include frequent urination, excessive thirst, unexplained weight loss, increased hunger, fatigue, slow-healing wounds, frequent infections, blurred vision, and tingling or numbness in hands/feet."
            },

            # Hypertension
            {
                "question": "What is hypertension?",
                "answer": "Hypertension, or high blood pressure, is a condition where the force of blood against artery walls is consistently too high. It can lead to serious health problems like heart disease, stroke, and kidney damage."
            },
            {
                "question": "What is considered normal blood pressure?",
                "answer": "Normal blood pressure is less than 120/80 mmHg. Elevated blood pressure is 120-129 systolic and less than 80 diastolic. Stage 1 hypertension is 130-139/80-89, and Stage 2 is 140+/90+."
            },

            # Asthma
            {
                "question": "What is asthma?",
                "answer": "Asthma is a chronic respiratory condition characterized by inflammation and narrowing of the airways, causing breathing difficulties. It can cause wheezing, coughing, chest tightness, and shortness of breath."
            },
            {
                "question": "What triggers asthma attacks?",
                "answer": "Common asthma triggers include allergens (pollen, dust mites, pet dander), respiratory infections, exercise, cold air, smoke, air pollution, stress, and certain medications."
            },

            # FHIR Concepts
            {
                "question": "What is a FHIR resource?",
                "answer": "A FHIR resource is a basic building block of FHIR, representing a specific healthcare concept like Patient, Condition, Observation, or MedicationRequest. Each resource has a defined structure and can be identified by a URL."
            },
            {
                "question": "What is a FHIR bundle?",
                "answer": "A FHIR bundle is a collection of FHIR resources packaged together for transmission. It can represent search results, history, batches, or documents. Bundles have a type (searchset, history, batch, etc.) and contain entries with resources."
            },
            {
                "question": "What are FHIR resource types?",
                "answer": "Common FHIR resource types include: Patient (demographics), Condition (diagnoses), Observation (vital signs, lab results), MedicationRequest (prescriptions), Encounter (visits), and Organization (healthcare facilities)."
            },

            # Clinical Concepts
            {
                "question": "What are vital signs?",
                "answer": "Vital signs are measurements of basic body functions: blood pressure, heart rate, respiratory rate, temperature, and oxygen saturation. They provide essential information about a patient's physiological status."
            },
            {
                "question": "What is HbA1c?",
                "answer": "HbA1c is a blood test that measures average blood glucose levels over the past 2-3 months. It's used to monitor long-term diabetes control and assess the risk of diabetes-related complications."
            },
            {
                "question": "What is BMI and why is it important?",
                "answer": "BMI (Body Mass Index) is a measure of body fat based on height and weight. It's used to categorize individuals as underweight, normal weight, overweight, or obese, and helps assess health risks related to body weight."
            }
        ]

        # Add more diverse examples
        extended_qa = self._add_extended_qa_pairs(qa_pairs)

        self.logger.info(f"Created medical Q&A dataset with {len(extended_qa)} pairs")
        return extended_qa

    def _add_extended_qa_pairs(self, base_pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add more diverse Q&A pairs"""
        additional_pairs = [
            # Medication-related
            {
                "question": "What is metformin used for?",
                "answer": "Metformin is a medication primarily used to treat type 2 diabetes. It helps lower blood sugar levels by improving insulin sensitivity and reducing glucose production in the liver."
            },
            {
                "question": "What are beta-blockers?",
                "answer": "Beta-blockers are medications that block the effects of adrenaline on beta receptors. They're used to treat high blood pressure, heart conditions, migraines, and anxiety by slowing heart rate and reducing blood pressure."
            },

            # Diagnostic procedures
            {
                "question": "What is an ECG?",
                "answer": "An ECG (electrocardiogram) is a test that records the electrical activity of the heart. It can detect heart rhythm problems, heart attacks, and other cardiac conditions by measuring the heart's electrical signals."
            },
            {
                "question": "What is spirometry?",
                "answer": "Spirometry is a pulmonary function test that measures how much air you can breathe in and out, and how quickly. It's used to diagnose and monitor lung conditions like asthma, COPD, and cystic fibrosis."
            },

            # Preventive care
            {
                "question": "What are health screenings?",
                "answer": "Health screenings are tests performed on asymptomatic individuals to detect diseases early. Common screenings include blood pressure checks, cholesterol tests, mammograms, colonoscopies, and diabetes screening."
            },
            {
                "question": "What is vaccination?",
                "answer": "Vaccination is the administration of a vaccine to stimulate the immune system to develop immunity against specific diseases. Vaccines contain weakened or inactivated pathogens or their components to train the body to recognize and fight them."
            }
        ]

        return base_pairs + additional_pairs

    def create_fhir_extraction_dataset(self) -> List[Dict[str, Any]]:
        """Create dataset for FHIR data extraction tasks"""
        extraction_examples = [
            {
                "instruction": "Extract all medical conditions from this patient data.",
                "input": "Patient John Doe has diabetes mellitus type 2, hypertension, and osteoarthritis. He takes metformin, lisinopril, and ibuprofen.",
                "output": "Medical conditions: diabetes mellitus type 2, hypertension, osteoarthritis."
            },
            {
                "instruction": "List all medications mentioned.",
                "input": "The patient is prescribed metformin 500mg twice daily, lisinopril 10mg daily, atorvastatin 20mg daily, and aspirin 81mg daily.",
                "output": "Medications: metformin 500mg twice daily, lisinopril 10mg daily, atorvastatin 20mg daily, aspirin 81mg daily."
            },
            {
                "instruction": "Extract vital signs from the clinical note.",
                "input": "Patient assessment: Blood pressure 142/88 mmHg, heart rate 78 bpm, respiratory rate 16/min, temperature 98.6°F, oxygen saturation 97% on room air.",
                "output": "Vital signs: Blood pressure 142/88 mmHg, heart rate 78 bpm, respiratory rate 16/min, temperature 98.6°F, oxygen saturation 97%."
            },
            {
                "instruction": "Summarize the patient's allergies.",
                "input": "Patient reports allergies to penicillin (causes rash), sulfa drugs (causes hives), and latex (causes contact dermatitis). No known food allergies.",
                "output": "Allergies: penicillin (rash), sulfa drugs (hives), latex (contact dermatitis). No food allergies."
            },
            {
                "instruction": "Extract diagnosis information.",
                "input": "Primary diagnosis: Acute myocardial infarction. Secondary diagnoses: Hypertension, Type 2 diabetes mellitus, Hyperlipidemia.",
                "output": "Diagnoses: Primary - Acute myocardial infarction. Secondary - Hypertension, Type 2 diabetes mellitus, Hyperlipidemia."
            }
        ]

        # Expand with more examples
        expanded_examples = self._expand_fhir_examples(extraction_examples)

        self.logger.info(f"Created FHIR extraction dataset with {len(expanded_examples)} examples")
        return expanded_examples

    def _expand_fhir_examples(self, base_examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Add more FHIR extraction examples"""
        additional_examples = [
            {
                "instruction": "Identify all FHIR resource types mentioned.",
                "input": "The bundle contains Patient, Condition, Observation, MedicationRequest, and Encounter resources.",
                "output": "FHIR resource types: Patient, Condition, Observation, MedicationRequest, Encounter."
            },
            {
                "instruction": "Extract patient identifiers.",
                "input": "Patient ID: 12345, MRN: 67890, SSN: XXX-XX-1234, Insurance ID: ABC123.",
                "output": "Patient identifiers: ID 12345, MRN 67890, Insurance ID ABC123."
            },
            {
                "instruction": "Summarize laboratory results.",
                "input": "Lab results: Glucose 145 mg/dL (high), HbA1c 7.8% (elevated), Total cholesterol 220 mg/dL (high), HDL 35 mg/dL (low), LDL 160 mg/dL (high).",
                "output": "Laboratory results summary: Elevated glucose (145 mg/dL) and HbA1c (7.8%), high total cholesterol (220 mg/dL), low HDL (35 mg/dL), high LDL (160 mg/dL)."
            }
        ]

        return base_examples + additional_examples

    def create_medical_reasoning_dataset(self) -> List[Dict[str, Any]]:
        """Create dataset for medical reasoning tasks"""
        reasoning_examples = [
            {
                "instruction": "Based on these symptoms, what condition might this patient have?",
                "input": "Symptoms: frequent urination, excessive thirst, unexplained weight loss, fatigue, blurred vision. Duration: 3 months.",
                "output": "Based on the classic symptoms of polyuria (frequent urination), polydipsia (excessive thirst), weight loss, fatigue, and visual changes, this presentation is highly suggestive of diabetes mellitus, likely type 2 given the insidious onset."
            },
            {
                "instruction": "What would you recommend for this patient?",
                "input": "45-year-old male, BMI 32, blood pressure 148/92, fasting glucose 126 mg/dL, total cholesterol 245 mg/dL. No symptoms reported.",
                "output": "This patient has multiple cardiovascular risk factors including obesity (BMI 32), hypertension (BP 148/92), impaired fasting glucose (126 mg/dL), and dyslipidemia (cholesterol 245 mg/dL). I would recommend lifestyle modifications (diet, exercise, weight loss), blood pressure management, statin therapy for cholesterol, and regular monitoring of blood glucose."
            },
            {
                "instruction": "Interpret these test results.",
                "input": "HbA1c: 8.5%, Blood pressure: 152/94 mmHg, eGFR: 45 mL/min/1.73m², Urine albumin: 150 mg/g creatinine.",
                "output": "These results indicate poor glycemic control (HbA1c 8.5%), uncontrolled hypertension (152/94 mmHg), moderate chronic kidney disease (eGFR 45 mL/min/1.73m²), and diabetic nephropathy (albuminuria 150 mg/g). This represents advanced diabetes with multiple end-organ complications requiring aggressive management."
            }
        ]

        self.logger.info(f"Created medical reasoning dataset with {len(reasoning_examples)} examples")
        return reasoning_examples

    def combine_datasets(self) -> List[Dict[str, Any]]:
        """Combine all healthcare datasets"""
        qa_dataset = self.create_medical_qa_dataset()
        extraction_dataset = self.create_fhir_extraction_dataset()
        reasoning_dataset = self.create_medical_reasoning_dataset()

        combined = qa_dataset + extraction_dataset + reasoning_dataset

        # Shuffle to mix different types
        random.shuffle(combined)

        self.logger.info(f"Combined dataset: {len(qa_dataset)} Q&A, {len(extraction_dataset)} extraction, {len(reasoning_dataset)} reasoning = {len(combined)} total examples")

        return combined

    def format_for_training(self, examples: List[Dict[str, Any]], model_type: str = "qwen") -> List[Dict[str, str]]:
        """Format examples for LLM training"""
        formatted_examples = []

        for example in examples:
            if "question" in example:  # Q&A format
                instruction = example["question"]
                response = example["answer"]
            elif "instruction" in example:  # Instruction format
                instruction = example["instruction"]
                if "input" in example:
                    instruction += f"\n\nInput: {example['input']}"
                response = example.get("output", example.get("answer", ""))
            else:
                continue

            # Format based on model type
            if "qwen" in model_type.lower():
                formatted_text = f"<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>\n"
            elif "deepseek" in model_type.lower():
                formatted_text = f"### Instruction:\n{instruction}\n\n### Response:\n{response}\n"
            else:
                formatted_text = f"Instruction: {instruction}\nResponse: {response}\n"

            formatted_examples.append({"text": formatted_text})

        return formatted_examples

    def save_dataset(self, dataset: List[Dict[str, Any]], filename: str = "healthcare_training_data.json"):
        """Save dataset to file"""
        filepath = self.output_dir / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Saved dataset with {len(dataset)} examples to {filepath}")

        return filepath

    def load_dataset(self, filename: str = "healthcare_training_data.json") -> List[Dict[str, Any]]:
        """Load dataset from file"""
        filepath = self.output_dir / filename

        if not filepath.exists():
            self.logger.warning(f"Dataset file {filepath} not found")
            return []

        with open(filepath, 'r', encoding='utf-8') as f:
            dataset = json.load(f)

        self.logger.info(f"Loaded dataset with {len(dataset)} examples from {filepath}")
        return dataset

    def create_huggingface_dataset(self, examples: List[Dict[str, Any]]) -> Optional[Any]:
        """Create HuggingFace Dataset object if available"""
        if not HAS_DATASETS:
            return None

        try:
            dataset = Dataset.from_list(examples)
            return dataset
        except Exception as e:
            self.logger.error(f"Failed to create HuggingFace dataset: {e}")
            return None

    def get_dataset_stats(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Get statistics about the dataset"""
        stats = {
            "total_examples": len(dataset),
            "avg_instruction_length": 0,
            "avg_response_length": 0,
            "max_instruction_length": 0,
            "max_response_length": 0,
            "unique_instructions": set()
        }

        total_inst_len = 0
        total_resp_len = 0

        for example in dataset:
            # Handle different formats
            if "question" in example:
                instruction = example["question"]
                response = example["answer"]
            elif "instruction" in example:
                instruction = example["instruction"]
                response = example.get("output", example.get("answer", ""))
            else:
                continue

            inst_len = len(instruction)
            resp_len = len(response)

            total_inst_len += inst_len
            total_resp_len += resp_len

            stats["max_instruction_length"] = max(stats["max_instruction_length"], inst_len)
            stats["max_response_length"] = max(stats["max_response_length"], resp_len)

            stats["unique_instructions"].add(instruction)

        if dataset:
            stats["avg_instruction_length"] = total_inst_len / len(dataset)
            stats["avg_response_length"] = total_resp_len / len(dataset)

        stats["unique_instructions"] = len(stats["unique_instructions"])

        return stats
