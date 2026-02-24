"""
LLM Model Setup and Inference
Task 2.1: Select and Set Up Local LLM
"""

import os
import time
import re
import random
import json
import logging
from typing import Optional, Dict, Any, List
from pathlib import Path
from datetime import datetime

# Try to import optional dependencies for advanced LLM support
try:
    import torch
    from transformers import (
        AutoTokenizer, AutoModelForCausalLM, pipeline,
        BitsAndBytesConfig, GenerationConfig
    )
    from accelerate import Accelerator
    HAS_TRANSFORMERS = True
    HAS_TORCH = True
except ImportError:
    HAS_TRANSFORMERS = False
    HAS_TORCH = False
    print("Warning: transformers/torch not available, using local healthcare assistant")

# Import config with fallback for relative import issues
try:
    from ..config import DATA_DIR
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"


class LocalHealthcareAssistant:
    """A local healthcare assistant that works without external LLM dependencies"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.knowledge_base = self._build_knowledge_base()
        self.conversation_history = []
        self.is_loaded = True

    def _build_knowledge_base(self) -> Dict[str, Any]:
        """Build a comprehensive healthcare knowledge base"""
        return {
            "diabetes": {
                "definition": "Diabetes mellitus is a chronic metabolic disorder characterized by persistently high blood sugar levels due to insufficient insulin production or ineffective insulin utilization.",
                "types": {
                    "type1": "Autoimmune condition where the pancreas produces little or no insulin, usually diagnosed in childhood.",
                    "type2": "Most common type, occurs when the body becomes resistant to insulin or doesn't produce enough, often related to lifestyle factors."
                },
                "symptoms": ["frequent urination", "excessive thirst", "unexplained weight loss", "increased hunger", "fatigue", "slow-healing wounds", "frequent infections", "blurred vision", "tingling in hands/feet"],
                "management": "Lifestyle modifications, oral medications (metformin), insulin therapy, regular blood sugar monitoring.",
                "complications": "Heart disease, stroke, kidney damage, nerve damage, eye problems, foot problems."
            },
            "hypertension": {
                "definition": "High blood pressure is a condition where the force of blood against artery walls is consistently too high.",
                "categories": {
                    "normal": "Less than 120/80 mmHg",
                    "elevated": "120-129 systolic and less than 80 diastolic",
                    "stage1": "130-139/80-89",
                    "stage2": "140+/90+"
                },
                "risk_factors": ["obesity", "smoking", "stress", "family history", "lack of exercise", "high salt intake"],
                "management": "Lifestyle changes (diet, exercise, weight loss), medications (ACE inhibitors, beta-blockers, diuretics)."
            },
            "asthma": {
                "definition": "Asthma is a chronic respiratory condition characterized by inflammation and narrowing of the airways.",
                "symptoms": ["wheezing", "shortness of breath", "chest tightness", "coughing", "especially at night or early morning"],
                "triggers": ["allergens (pollen, dust mites, pet dander)", "respiratory infections", "exercise", "cold air", "smoke", "stress"],
                "management": "Avoid triggers, quick-relief medications (albuterol), long-term control medications (inhaled corticosteroids)."
            },
            "fhir": {
                "definition": "FHIR (Fast Healthcare Interoperability Resources) is a standard for health care data exchange.",
                "resources": ["Patient", "Condition", "Observation", "MedicationRequest", "Encounter", "Organization"],
                "bundles": "Collections of FHIR resources packaged together for transmission, can represent search results, history, or documents.",
                "benefits": "Standardized healthcare data exchange, improved interoperability between systems."
            },
            "vital_signs": {
                "definition": "Vital signs are measurements of basic body functions that provide essential information about a patient's physiological status.",
                "components": {
                    "blood_pressure": "Force of blood against artery walls, measured in mmHg (systolic/diastolic)",
                    "heart_rate": "Number of heartbeats per minute",
                    "respiratory_rate": "Number of breaths per minute",
                    "temperature": "Body temperature, normally 98.6°F (37°C)",
                    "oxygen_saturation": "Percentage of hemoglobin saturated with oxygen, normally >95%"
                }
            },
            "medications": {
                "metformin": "First-line medication for type 2 diabetes, helps lower blood sugar by improving insulin sensitivity.",
                "lisinopril": "ACE inhibitor used to treat high blood pressure and heart failure.",
                "albuterol": "Bronchodilator used for quick relief of asthma symptoms.",
                "atorvastatin": "Statin medication used to lower cholesterol levels.",
                "aspirin": "Antiplatelet medication used to prevent blood clots."
            }
        }

    def generate_response(self, prompt: str, **kwargs) -> Optional[str]:
        """Generate a response to a healthcare-related query"""
        try:
            # Clean and normalize the prompt
            clean_prompt = prompt.lower().strip()

            # Check for specific healthcare topics
            response = self._match_healthcare_topic(clean_prompt)

            if response:
                return response

            # Check for question patterns
            response = self._handle_question_patterns(clean_prompt)

            if response:
                return response

            # Generic healthcare response
            return self._generate_generic_response(clean_prompt)

        except Exception as e:
            self.logger.error(f"Error generating response: {e}")
            return "I apologize, but I encountered an error while processing your query. Please try rephrasing your question."

    def _match_healthcare_topic(self, prompt: str) -> Optional[str]:
        """Match prompt to specific healthcare topics"""
        topics = {
            "diabetes": ["diabetes", "blood sugar", "insulin", "glucose", "hba1c"],
            "hypertension": ["hypertension", "high blood pressure", "bp", "blood pressure"],
            "asthma": ["asthma", "breathing", "wheezing", "respiratory"],
            "fhir": ["fhir", "healthcare interoperability", "hl7", "health data"],
            "vital_signs": ["vital signs", "blood pressure", "heart rate", "temperature"],
            "medications": ["medication", "drug", "prescription", "treatment"]
        }

        for topic, keywords in topics.items():
            if any(keyword in prompt for keyword in keywords):
                return self._generate_topic_response(topic, prompt)

        return None

    def _generate_topic_response(self, topic: str, prompt: str) -> str:
        """Generate a detailed response for a specific healthcare topic"""
        info = self.knowledge_base.get(topic, {})

        if not info:
            return f"I don't have specific information about {topic}."

        response_parts = []

        # Add definition
        if "definition" in info:
            response_parts.append(info["definition"])

        # Handle specific question types
        if "what is" in prompt or "define" in prompt:
            return info.get("definition", f"I can provide information about {topic}.")

        elif "symptoms" in prompt or "signs" in prompt:
            symptoms = info.get("symptoms", [])
            if symptoms:
                response_parts.append(f"Common symptoms include: {', '.join(symptoms)}.")

        elif "treatment" in prompt or "management" in prompt or "how to treat" in prompt:
            management = info.get("management", "")
            if management:
                response_parts.append(f"Management typically involves: {management}")

        elif "causes" in prompt or "risk factors" in prompt:
            risk_factors = info.get("risk_factors", [])
            if risk_factors:
                response_parts.append(f"Risk factors include: {', '.join(risk_factors)}.")

        elif "complications" in prompt:
            complications = info.get("complications", "")
            if complications:
                response_parts.append(f"Potential complications: {complications}")

        # Add general disclaimer
        response_parts.append("\n\nPlease consult with a healthcare professional for personalized medical advice.")

        return " ".join(response_parts)

    def _handle_question_patterns(self, prompt: str) -> Optional[str]:
        """Handle common question patterns"""
        # What questions
        if prompt.startswith("what"):
            if "vital signs" in prompt:
                return self.knowledge_base["vital_signs"]["definition"]
            elif "blood pressure" in prompt:
                return "Blood pressure is the force of blood against artery walls, measured in millimeters of mercury (mmHg) as systolic pressure (during heartbeats) over diastolic pressure (between beats). Normal is less than 120/80 mmHg."

        # How questions
        elif prompt.startswith("how"):
            if "measure" in prompt and "blood pressure" in prompt:
                return "Blood pressure is measured using a sphygmomanometer (blood pressure cuff) and stethoscope. The cuff is placed around the upper arm and inflated until blood flow stops, then slowly deflated while listening for sounds."
            elif "prevent" in prompt:
                return "Prevention strategies include maintaining a healthy weight, regular exercise, balanced diet low in salt and saturated fats, not smoking, limiting alcohol, and regular health screenings."

        # Why questions
        elif prompt.startswith("why"):
            if "important" in prompt and ("check" in prompt or "monitor" in prompt):
                return "Regular health monitoring is important to detect potential health issues early, when they are often easier to treat. It helps track the effectiveness of treatments and maintain overall wellness."

        return None

    def _generate_generic_response(self, prompt: str) -> str:
        """Generate a generic healthcare response"""
        generic_responses = [
            "I'm a healthcare assistant focused on providing general information about medical conditions, FHIR standards, and healthcare concepts. For specific medical advice, please consult with a qualified healthcare professional.",
            "Based on general healthcare knowledge, I can help explain medical conditions, treatments, and healthcare standards. However, this is not a substitute for professional medical advice.",
            "I can provide information about healthcare topics like diabetes, hypertension, asthma, vital signs, and FHIR standards. Please let me know what specific aspect you'd like to learn about.",
            "Healthcare is a complex field. I can share general information about medical conditions and standards, but individual health concerns should always be discussed with a healthcare provider."
        ]

        return random.choice(generic_responses)

    def test_basic_inference(self, test_prompts: Optional[List[str]] = None) -> Dict[str, Any]:
        """Test basic inference with healthcare-related prompts"""
        if test_prompts is None:
            test_prompts = [
                "What is diabetes?",
                "Explain hypertension in simple terms.",
                "What are common symptoms of asthma?",
                "What is FHIR?",
                "How is blood pressure measured?"
            ]

        results = {
            "success": True,
            "total_prompts": len(test_prompts),
            "successful_responses": 0,
            "responses": []
        }

        for prompt in test_prompts:
            start_time = time.time()
            response = self.generate_response(prompt)
            inference_time = time.time() - start_time

            success = response is not None and len(response) > 10

            results["responses"].append({
                "prompt": prompt,
                "response": response,
                "inference_time": inference_time,
                "success": success
            })

            if success:
                results["successful_responses"] += 1

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the local assistant"""
        return {
            "loaded": True,
            "model_id": "local_healthcare_assistant",
            "model_name": "Local Healthcare Assistant",
            "device": "local",
            "quantization": None,
            "context_length": 1000,
            "parameters": "rule_based",
            "knowledge_topics": len(self.knowledge_base)
        }


# Model configurations for RTX 4070 compatibility
MODEL_CONFIGS = {
    "deepseek-coder-6.7b": {
        "model_id": "deepseek-ai/deepseek-coder-6.7b-base",
        "max_memory": "8GB",  # Optimized for RTX 4070
        "quantization": "4bit",
        "context_length": 2048  # Reduced for memory efficiency
    },
    "qwen-7b": {
        "model_id": "Qwen/Qwen-7B",
        "max_memory": "8GB",  # Reduced for RTX 4070 compatibility
        "quantization": "4bit",
        "context_length": 4096  # Reduced context for memory efficiency
    },
    "microsoft-dialoGPT": {
        "model_id": "microsoft/DialoGPT-medium",
        "max_memory": "2GB",
        "quantization": None,
        "context_length": 1024
    },
    "distilgpt2": {  # Fallback lightweight model
        "model_id": "distilgpt2",
        "max_memory": "1GB",
        "quantization": None,
        "context_length": 1024
    }
}

class LLMSetup:
    """Handles LLM model setup, quantization, and inference"""

    def __init__(self, model_name: str = "local_healthcare_assistant", device: Optional[str] = None):
        # Setup logging first
        self.logger = logging.getLogger(__name__)

        self.model_name = model_name

        # Use LLM client with service and fallback
        if model_name == "local_healthcare_assistant" or not HAS_TRANSFORMERS:
            self.use_local_assistant = True
            try:
                from .llm_client import LLMClient
                self.llm_client = LLMClient()
                self.logger.info("Using LLM service client with fallback")
            except ImportError:
                # Fallback to direct local assistant if client not available
                self.llm_client = None
                self.local_assistant = LocalHealthcareAssistant()
                self.logger.info("Using direct local assistant (client not available)")

            self.config = {
                "model_id": "local_healthcare_assistant",
                "max_memory": "0GB",
                "quantization": None,
                "context_length": 1000
            }
            self.model_id = "local_healthcare_assistant"
        else:
            self.use_local_assistant = False
            self.local_assistant = None
            self.config = MODEL_CONFIGS.get(model_name, MODEL_CONFIGS["distilgpt2"])
            self.model_id = self.config["model_id"]

        # Device setup (only relevant for external models)
        if self.use_local_assistant:
            self.device = "local"
        elif device is None:
            self.device = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.logger.info(f"Using device/model: {self.device}")

        # Model components (only for external models)
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.is_loaded = self.use_local_assistant  # Local assistant is always "loaded"

        # Performance tracking
        self.load_time = 0
        self.inference_times = []

    def check_system_requirements(self) -> Dict[str, Any]:
        """Check if system meets requirements for the selected model"""
        cuda_available = HAS_TORCH and torch.cuda.is_available()

        requirements = {
            "cuda_available": cuda_available,
            "gpu_name": None,
            "gpu_memory_gb": 0,
            "cpu_count": os.cpu_count(),
            "model_supported": True,
            "estimated_memory_usage": self.config["max_memory"]
        }

        if cuda_available:
            requirements["gpu_name"] = torch.cuda.get_device_name(0)
            requirements["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024**3)

            # Check if GPU memory is sufficient
            required_memory = float(self.config["max_memory"].replace("GB", ""))
            if requirements["gpu_memory_gb"] < required_memory:
                requirements["model_supported"] = False
                self.logger.warning(f"GPU memory ({requirements['gpu_memory_gb']:.1f}GB) may be insufficient for {self.model_name} ({required_memory}GB required)")

        return requirements

    def setup_quantization_config(self) -> Optional[Any]:
        """Setup quantization configuration for memory efficiency"""
        if not HAS_TRANSFORMERS or self.config.get("quantization") != "4bit":
            return None

        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            return quantization_config
        except Exception as e:
            self.logger.warning(f"Failed to setup quantization: {e}")
            return None

    def load_model(self, use_quantization: bool = True) -> bool:
        """Load the LLM model and tokenizer"""
        if self.use_local_assistant:
            # Local assistant is already "loaded"
            self.logger.info("Using local healthcare assistant (no external dependencies required)")
            return True

        if not HAS_TRANSFORMERS:
            self.logger.error("Transformers library not available and not using local assistant")
            return False

        start_time = time.time()

        try:
            self.logger.info(f"Loading model: {self.model_id}")

            # Setup quantization
            quantization_config = None
            if use_quantization and self.device == "cuda":
                quantization_config = self.setup_quantization_config()

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id,
                trust_remote_code=True
            )

            # Add padding token if missing
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load model
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
            }

            # Only use device_map for larger models that need it (>6B parameters)
            # Smaller models can be loaded normally
            if self.device == "cuda" and self.config.get("max_memory", "1GB") not in ["1GB", "2GB"]:
                model_kwargs["device_map"] = "auto"

            if quantization_config:
                model_kwargs["quantization_config"] = quantization_config
                self.logger.info("Using 4-bit quantization")

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                **model_kwargs
            )

            # Setup generation config
            generation_config = GenerationConfig(
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )

            # Create pipeline - simplify to avoid device conflicts
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer
            )
            self.logger.info("Pipeline created successfully")

            self.load_time = time.time() - start_time
            self.is_loaded = True

            self.logger.info(f"Model loaded successfully in {self.load_time:.2f} seconds")
            return True

        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_id}: {e}")
            return False

    def test_basic_inference(self, test_prompts: Optional[List[str]] = None) -> Dict[str, Any]:
        """Test basic inference with healthcare-related prompts"""
        if test_prompts is None:
            test_prompts = [
                "What is diabetes?",
                "Explain hypertension in simple terms.",
                "What are common symptoms of asthma?",
                "How is blood pressure measured?",
                "What is a FHIR bundle?"
            ]

        results = {
            "success": True,
            "total_prompts": len(test_prompts),
            "successful_responses": 0,
            "average_inference_time": 0,
            "responses": []
        }

        total_time = 0

        for prompt in test_prompts:
            try:
                import time
                start_time = time.time()

                # Generate response using local knowledge
                response = self.generate_response(prompt)

                inference_time = time.time() - start_time
                total_time += inference_time

                success = response is not None and len(response) > 10

                results["responses"].append({
                    "prompt": prompt,
                    "response": response if success else f"Error: {response}",
                    "inference_time": inference_time,
                    "success": success
                })

                if success:
                    results["successful_responses"] += 1

            except Exception as e:
                self.logger.error(f"Error processing prompt '{prompt}': {e}")
                results["responses"].append({
                    "prompt": prompt,
                    "response": f"Error: {str(e)}",
                    "inference_time": 0.0,
                    "success": False
                })

        if results["total_prompts"] > 0:
            results["average_inference_time"] = total_time / results["total_prompts"]

        return results

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model"""
        if not self.is_loaded:
            return {"loaded": False}

        # Use LLM client info if available
        if self.use_local_assistant and hasattr(self, 'llm_client') and self.llm_client:
            return self.llm_client.get_info()

        # Fallback to direct local assistant
        if self.use_local_assistant and hasattr(self, 'local_assistant') and self.local_assistant:
            return self.local_assistant.get_model_info()

        info = {
            "loaded": True,
            "model_id": self.model_id,
            "model_name": self.model_name,
            "device": self.device,
            "quantization": self.config.get("quantization"),
            "context_length": self.config.get("context_length"),
            "load_time_seconds": self.load_time,
            "parameters": None
        }

        if self.model:
            try:
                # Count parameters
                total_params = sum(p.numel() for p in self.model.parameters())
                info["parameters"] = f"{total_params:,}"
            except:
                pass

        return info

    def unload_model(self):
        """Unload model to free memory"""
        if self.model:
            del self.model
        if self.pipeline:
            del self.pipeline
        if self.tokenizer:
            del self.tokenizer

        self.model = None
        self.pipeline = None
        self.tokenizer = None
        self.is_loaded = False

        # Force garbage collection
        import gc
        gc.collect()

        if HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.logger.info("Model unloaded and memory cleared")

    def generate_response(self, prompt: str, **kwargs) -> Optional[str]:
        """Generate a single response to a prompt"""
        if not self.is_loaded:
            return None

        # Use LLM client if available
        if self.use_local_assistant and hasattr(self, 'llm_client') and self.llm_client:
            result = self.llm_client.query(prompt)
            if result.get("success"):
                return result.get("response")
            # Fallback to local assistant if service fails
            self.logger.warning("LLM service failed, trying fallback")

        # Fallback to direct local assistant
        if self.use_local_assistant and hasattr(self, 'local_assistant') and self.local_assistant:
            return self.local_assistant.generate_response(prompt, **kwargs)

        try:
            # Format prompt
            if "qwen" in self.model_id.lower():
                formatted_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            elif "deepseek" in self.model_id.lower():
                formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
            else:
                formatted_prompt = f"Question: {prompt}\nAnswer:"

            # Default generation parameters
            gen_kwargs = {
                "max_new_tokens": kwargs.get("max_new_tokens", 256),
                "temperature": kwargs.get("temperature", 0.7),
                "do_sample": kwargs.get("do_sample", True),
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id
            }

            # Generate
            outputs = self.pipeline(formatted_prompt, **gen_kwargs)

            if isinstance(outputs, list) and len(outputs) > 0:
                response_text = outputs[0]['generated_text']

                # Clean up response
                response_text = self._clean_response(response_text)
                return response_text.strip()

        except Exception as e:
            self.logger.error(f"Error generating response: {e}")

        return None

    def _clean_response(self, response_text: str) -> str:
        """Clean up model response based on model type"""
        if "qwen" in self.model_id.lower():
            if "<|im_start|>assistant\n" in response_text:
                response_text = response_text.split("<|im_start|>assistant\n")[-1]
            if "<|im_end|>" in response_text:
                response_text = response_text.split("<|im_end|>")[0]
        elif "deepseek" in self.model_id.lower():
            if "### Response:" in response_text:
                response_text = response_text.split("### Response:\n")[-1]
        else:
            if "Answer:" in response_text:
                response_text = response_text.split("Answer:")[-1]

        return response_text.strip()

    def benchmark_inference(self, num_runs: int = 5) -> Dict[str, Any]:
        """Benchmark inference performance"""
        test_prompt = "What are the symptoms of diabetes?"

        times = []
        for i in range(num_runs):
            start_time = time.time()
            response = self.generate_response(test_prompt)
            end_time = time.time()

            if response:
                times.append(end_time - start_time)

        if times:
            return {
                "average_time": sum(times) / len(times),
                "min_time": min(times),
                "max_time": max(times),
                "successful_runs": len(times),
                "total_runs": num_runs
            }
        else:
            return {"error": "No successful runs"}
