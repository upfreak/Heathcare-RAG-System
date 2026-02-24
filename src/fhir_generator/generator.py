"""
Synthetic FHIR Bundle Generator
Generates realistic FHIR bundles for RAG testing and development
"""

import json
import uuid
import random
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
from pathlib import Path
import logging

# Try to import external dependencies, fall back to basic functionality if not available
try:
    from faker import Faker
    HAS_FAKER = True
except ImportError:
    HAS_FAKER = False
    print("Warning: faker not available, using basic data generation")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("Warning: numpy not available, using basic random functions")

try:
    from fhir.resources.bundle import Bundle
    from fhir.resources.patient import Patient
    from fhir.resources.condition import Condition
    from fhir.resources.observation import Observation
    from fhir.resources.medicationrequest import MedicationRequest
    HAS_FHIR_RESOURCES = True
except ImportError:
    HAS_FHIR_RESOURCES = False
    print("Warning: fhir.resources not available, using JSON templates")

# Import config with fallback for relative import issues
try:
    from ..config import (
        FHIR_BUNDLES_DIR, MIN_PATIENTS, TARGET_PATIENTS,
        DIABETES_PREVALENCE, OTHER_CONDITIONS, FHIR_VERSION
    )
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    FHIR_BUNDLES_DIR = DATA_DIR / "fhir_bundles"
    MIN_PATIENTS = 100
    TARGET_PATIENTS = 200
    DIABETES_PREVALENCE = 0.20
    OTHER_CONDITIONS = [
        "Hypertension", "Asthma", "Depression", "Arthritis",
        "Heart Disease", "Chronic Kidney Disease", "Obesity"
    ]
    FHIR_VERSION = "R4"


class FHIRGenerator:
    """Generates synthetic FHIR bundles with realistic healthcare data"""

    def __init__(self, seed: Optional[int] = None):
        if HAS_FAKER:
            self.fake = Faker()
            if seed:
                Faker.seed(seed)
        else:
            self.fake = None

        if seed:
            random.seed(seed)
            if HAS_NUMPY:
                np.random.seed(seed)

        self.setup_logging()

        # Healthcare data constants
        self.conditions_data = self._load_conditions_data()
        self.medications_data = self._load_medications_data()

        # Ensure output directory exists
        FHIR_BUNDLES_DIR.mkdir(parents=True, exist_ok=True)

    def setup_logging(self):
        """Configure logging for the generator"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def _load_conditions_data(self) -> Dict[str, Any]:
        """Load condition templates and SNOMED codes"""
        return {
            "diabetes": {
                "code": "44054006",
                "display": "Diabetes mellitus type 2",
                "system": "http://snomed.info/sct"
            },
            "hypertension": {
                "code": "38341003",
                "display": "Hypertensive disorder",
                "system": "http://snomed.info/sct"
            },
            "asthma": {
                "code": "195967001",
                "display": "Asthma",
                "system": "http://snomed.info/sct"
            },
            "depression": {
                "code": "370143000",
                "display": "Major depressive disorder",
                "system": "http://snomed.info/sct"
            }
        }

    def _load_medications_data(self) -> Dict[str, Any]:
        """Load medication templates"""
        return {
            "metformin": {
                "code": "317935006",
                "display": "Metformin",
                "system": "http://snomed.info/sct"
            },
            "insulin": {
                "code": "67866001",
                "display": "Insulin",
                "system": "http://snomed.info/sct"
            },
            "lisinopril": {
                "code": "386873009",
                "display": "Lisinopril",
                "system": "http://snomed.info/sct"
            }
        }

    def generate_patients(self, num_patients: int = TARGET_PATIENTS) -> List[Dict[str, Any]]:
        """Generate synthetic patient data"""
        self.logger.info(f"Generating {num_patients} synthetic patients")

        patients = []
        diabetes_count = int(num_patients * DIABETES_PREVALENCE)

        for i in range(num_patients):
            patient_id = str(uuid.uuid4())

            # Assign conditions with controlled distribution
            has_diabetes = i < diabetes_count
            conditions = self._generate_conditions(has_diabetes)

            patient_data = {
                "id": patient_id,
                "name": self._generate_name(),
                "gender": random.choice(["male", "female"]),
                "birth_date": self._generate_birth_date(),
                "conditions": conditions,
                "observations": self._generate_observations(patient_id, conditions),
                "medications": self._generate_medications(conditions),
                "created_at": datetime.now().isoformat()
            }

            patients.append(patient_data)

        self.logger.info(f"Generated {len(patients)} patients with {diabetes_count} having diabetes")
        return patients

    def _generate_name(self) -> Dict[str, str]:
        """Generate realistic patient name"""
        if HAS_FAKER:
            first = self.fake.first_name()
            last = self.fake.last_name()
        else:
            # Basic fallback names
            first_names = ["John", "Jane", "Michael", "Sarah", "David", "Lisa", "Robert", "Emily"]
            last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis"]
            first = random.choice(first_names)
            last = random.choice(last_names)

        return {
            "first": first,
            "last": last,
            "full": f"{first} {last}"
        }

    def _generate_birth_date(self) -> str:
        """Generate realistic birth date (18-90 years old)"""
        today = datetime.now()
        age_years = random.randint(18, 90)
        birth_date = today - timedelta(days=age_years * 365 + random.randint(0, 364))
        return birth_date.date().isoformat()

    def _generate_conditions(self, has_diabetes: bool = False) -> List[Dict[str, Any]]:
        """Generate medical conditions for a patient"""
        conditions = []

        # Always include diabetes if assigned
        if has_diabetes:
            conditions.append({
                "id": str(uuid.uuid4()),
                "condition": "diabetes",
                "onset_date": self._generate_condition_onset(),
                "severity": random.choice(["mild", "moderate", "severe"]),
                "status": "active"
            })

        # Add 0-3 additional conditions randomly
        num_additional = random.randint(0, 3)
        available_conditions = [c for c in OTHER_CONDITIONS if c.lower() != "diabetes"]

        for condition in random.sample(available_conditions, min(num_additional, len(available_conditions))):
            conditions.append({
                "id": str(uuid.uuid4()),
                "condition": condition.lower().replace(" ", "_"),
                "onset_date": self._generate_condition_onset(),
                "severity": random.choice(["mild", "moderate", "severe"]),
                "status": "active"
            })

        return conditions

    def _generate_condition_onset(self) -> str:
        """Generate realistic condition onset date"""
        today = datetime.now()
        # Conditions onset from 1-20 years ago
        onset_days = random.randint(365, 365 * 20)
        onset_date = today - timedelta(days=onset_days)
        return onset_date.date().isoformat()

    def _generate_observations(self, patient_id: str, conditions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate observations based on patient conditions"""
        observations = []

        # Generate vital signs for all patients
        observations.extend(self._generate_vital_signs(patient_id))

        # Generate condition-specific observations
        for condition in conditions:
            if condition["condition"] == "diabetes":
                observations.extend(self._generate_diabetes_observations(patient_id))
            elif condition["condition"] == "hypertension":
                observations.extend(self._generate_bp_observations(patient_id))

        return observations

    def _generate_vital_signs(self, patient_id: str) -> List[Dict[str, Any]]:
        """Generate basic vital signs"""
        vitals = []

        # Generate 3-5 recent vital sign measurements
        for _ in range(random.randint(3, 5)):
            measurement_date = datetime.now() - timedelta(days=random.randint(0, 365))

            vitals.append({
                "id": str(uuid.uuid4()),
                "patient_id": patient_id,
                "type": "blood_pressure",
                "value": f"{random.randint(110, 140)}/{random.randint(70, 90)}",
                "unit": "mmHg",
                "date": measurement_date.isoformat()
            })

            vitals.append({
                "id": str(uuid.uuid4()),
                "patient_id": patient_id,
                "type": "weight",
                "value": str(random.randint(140, 250)),
                "unit": "lbs",
                "date": measurement_date.isoformat()
            })

        return vitals

    def _generate_diabetes_observations(self, patient_id: str) -> List[Dict[str, Any]]:
        """Generate diabetes-specific observations (HbA1c, glucose)"""
        observations = []

        # Generate 2-4 HbA1c measurements over time
        for _ in range(random.randint(2, 4)):
            measurement_date = datetime.now() - timedelta(days=random.randint(0, 730))

            observations.append({
                "id": str(uuid.uuid4()),
                "patient_id": patient_id,
                "type": "hba1c",
                "value": str(round(random.uniform(6.0, 12.0), 1)),
                "unit": "%",
                "date": measurement_date.isoformat()
            })

        return observations

    def _generate_bp_observations(self, patient_id: str) -> List[Dict[str, Any]]:
        """Generate blood pressure observations for hypertension"""
        observations = []

        # Generate elevated BP readings
        for _ in range(random.randint(2, 3)):
            measurement_date = datetime.now() - timedelta(days=random.randint(0, 365))

            systolic = random.randint(140, 180)
            diastolic = random.randint(90, 110)

            observations.append({
                "id": str(uuid.uuid4()),
                "patient_id": patient_id,
                "type": "blood_pressure",
                "value": f"{systolic}/{diastolic}",
                "unit": "mmHg",
                "date": measurement_date.isoformat()
            })

        return observations

    def _generate_medications(self, conditions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Generate medication requests based on conditions"""
        medications = []

        for condition in conditions:
            if condition["condition"] == "diabetes":
                medications.extend([
                    {
                        "id": str(uuid.uuid4()),
                        "medication": "metformin",
                        "dosage": "500mg twice daily",
                        "status": "active",
                        "start_date": condition["onset_date"]
                    },
                    {
                        "id": str(uuid.uuid4()),
                        "medication": "insulin",
                        "dosage": "as directed",
                        "status": "active",
                        "start_date": condition["onset_date"]
                    }
                ])
            elif condition["condition"] == "hypertension":
                medications.append({
                    "id": str(uuid.uuid4()),
                    "medication": "lisinopril",
                    "dosage": "10mg daily",
                    "status": "active",
                    "start_date": condition["onset_date"]
                })

        return medications

    def create_fhir_bundle(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create a FHIR Bundle from patient data"""
        bundle = {
            "resourceType": "Bundle",
            "id": str(uuid.uuid4()),
            "type": "collection",
            "timestamp": datetime.now().isoformat(),
            "entry": []
        }

        # Add Patient resource
        patient_resource = self._create_patient_resource(patient_data)
        bundle["entry"].append({
            "fullUrl": f"urn:uuid:{patient_resource['id']}",
            "resource": patient_resource
        })

        # Add Condition resources
        for condition in patient_data["conditions"]:
            condition_resource = self._create_condition_resource(condition, patient_resource["id"])
            bundle["entry"].append({
                "fullUrl": f"urn:uuid:{condition_resource['id']}",
                "resource": condition_resource
            })

        # Add Observation resources
        for observation in patient_data["observations"]:
            observation_resource = self._create_observation_resource(observation, patient_resource["id"])
            bundle["entry"].append({
                "fullUrl": f"urn:uuid:{observation_resource['id']}",
                "resource": observation_resource
            })

        # Add MedicationRequest resources
        for medication in patient_data["medications"]:
            med_resource = self._create_medication_resource(medication, patient_resource["id"])
            bundle["entry"].append({
                "fullUrl": f"urn:uuid:{med_resource['id']}",
                "resource": med_resource
            })

        return bundle

    def _create_patient_resource(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """Create FHIR Patient resource"""
        return {
            "resourceType": "Patient",
            "id": patient_data["id"],
            "name": [{
                "family": patient_data["name"]["last"],
                "given": [patient_data["name"]["first"]]
            }],
            "gender": patient_data["gender"],
            "birthDate": patient_data["birth_date"]
        }

    def _create_condition_resource(self, condition: Dict[str, Any], patient_id: str) -> Dict[str, Any]:
        """Create FHIR Condition resource"""
        condition_info = self.conditions_data.get(condition["condition"], {})

        return {
            "resourceType": "Condition",
            "id": condition["id"],
            "subject": {"reference": f"Patient/{patient_id}"},
            "code": {
                "coding": [{
                    "system": condition_info.get("system", "http://snomed.info/sct"),
                    "code": condition_info.get("code", "unknown"),
                    "display": condition_info.get("display", condition["condition"])
                }]
            },
            "onsetDateTime": condition["onset_date"],
            "clinicalStatus": {"coding": [{"code": condition["status"]}]}
        }

    def _create_observation_resource(self, observation: Dict[str, Any], patient_id: str) -> Dict[str, Any]:
        """Create FHIR Observation resource"""
        return {
            "resourceType": "Observation",
            "id": observation["id"],
            "status": "final",
            "subject": {"reference": f"Patient/{patient_id}"},
            "code": {
                "text": observation["type"]
            },
            "valueString" if observation["type"] in ["blood_pressure"] else "valueQuantity": {
                "value": observation["value"],
                "unit": observation["unit"]
            } if observation["type"] not in ["blood_pressure"] else None,
            "valueString": observation["value"] if observation["type"] == "blood_pressure" else None,
            "effectiveDateTime": observation["date"]
        }

    def _create_medication_resource(self, medication: Dict[str, Any], patient_id: str) -> Dict[str, Any]:
        """Create FHIR MedicationRequest resource"""
        med_info = self.medications_data.get(medication["medication"], {})

        return {
            "resourceType": "MedicationRequest",
            "id": medication["id"],
            "status": "active",
            "intent": "order",
            "subject": {"reference": f"Patient/{patient_id}"},
            "medicationCodeableConcept": {
                "coding": [{
                    "system": med_info.get("system", "http://snomed.info/sct"),
                    "code": med_info.get("code", "unknown"),
                    "display": med_info.get("display", medication["medication"])
                }]
            },
            "dosageInstruction": [{
                "text": medication["dosage"]
            }],
            "authoredOn": medication["start_date"]
        }

    def save_bundles(self, bundles: List[Dict[str, Any]]) -> None:
        """Save FHIR bundles to JSON files"""
        self.logger.info(f"Saving {len(bundles)} FHIR bundles to {FHIR_BUNDLES_DIR}")

        for i, bundle in enumerate(bundles):
            filename = f"patient_bundle_{i+1:04d}.json"
            filepath = FHIR_BUNDLES_DIR / filename

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(bundle, f, indent=2, ensure_ascii=False)

        self.logger.info(f"Successfully saved {len(bundles)} bundles")

    def generate_and_save(self, num_patients: int = TARGET_PATIENTS) -> List[Dict[str, Any]]:
        """Generate patients, create FHIR bundles, and save to files"""
        self.logger.info("Starting FHIR bundle generation process")

        # Generate patient data
        patients = self.generate_patients(num_patients)

        # Create FHIR bundles
        bundles = []
        for patient in patients:
            bundle = self.create_fhir_bundle(patient)
            bundles.append(bundle)

        # Save bundles
        self.save_bundles(bundles)

        self.logger.info(f"Successfully generated and saved {len(bundles)} FHIR bundles")
        return bundles


if __name__ == "__main__":
    # Quick test generation
    generator = FHIRGenerator(seed=42)
    bundles = generator.generate_and_save(MIN_PATIENTS)
    print(f"Generated {len(bundles)} FHIR bundles successfully!")
