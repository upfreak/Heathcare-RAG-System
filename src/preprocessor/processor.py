"""
FHIR Data Processor
Parses FHIR bundles and converts to DataFrames for RAG processing
"""

import json
import time
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Import config with fallback for relative import issues
try:
    from ..config import (
        FHIR_BUNDLES_DIR, PROCESSED_DATA_DIR, MAX_PROCESSING_TIME_MINUTES,
        PROCESSED_FORMAT, MIN_PATIENTS
    )
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    FHIR_BUNDLES_DIR = DATA_DIR / "fhir_bundles"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MAX_PROCESSING_TIME_MINUTES = 5
    PROCESSED_FORMAT = "csv"
    MIN_PATIENTS = 100


class FHIRProcessor:
    """Processes FHIR bundles into structured DataFrames for RAG"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.setup_logging()

        # Ensure output directory exists
        PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

        # Processing statistics
        self.stats = {
            "bundles_processed": 0,
            "patients_extracted": 0,
            "conditions_extracted": 0,
            "observations_extracted": 0,
            "medications_extracted": 0,
            "processing_time_seconds": 0
        }

    def setup_logging(self):
        """Configure logging for the processor"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def process_bundle(self, bundle: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Process a single FHIR bundle and extract structured data"""
        patient_data = {}
        resources_data = []

        try:
            entries = bundle.get("entry", [])

            for entry in entries:
                resource = entry.get("resource", {})
                resource_type = resource.get("resourceType")

                if resource_type == "Patient":
                    patient_data = self._extract_patient_data(resource)
                elif resource_type == "Condition":
                    condition_data = self._extract_condition_data(resource)
                    if condition_data:
                        resources_data.append(condition_data)
                elif resource_type == "Observation":
                    observation_data = self._extract_observation_data(resource)
                    if observation_data:
                        resources_data.append(observation_data)
                elif resource_type == "MedicationRequest":
                    medication_data = self._extract_medication_data(resource)
                    if medication_data:
                        resources_data.append(medication_data)

        except Exception as e:
            self.logger.error(f"Error processing bundle: {str(e)}")
            return {}, []

        return patient_data, resources_data

    def _extract_patient_data(self, patient: Dict[str, Any]) -> Dict[str, Any]:
        """Extract patient demographic information"""
        try:
            name_info = patient.get("name", [{}])[0] if patient.get("name") else {}

            return {
                "patient_id": patient.get("id", ""),
                "first_name": name_info.get("given", [""])[0] if name_info.get("given") else "",
                "last_name": name_info.get("family", ""),
                "full_name": f"{name_info.get('given', [''])[0]} {name_info.get('family', '')}".strip(),
                "gender": patient.get("gender", ""),
                "birth_date": patient.get("birthDate", ""),
                "age": self._calculate_age(patient.get("birthDate"))
            }
        except Exception as e:
            self.logger.warning(f"Error extracting patient data: {str(e)}")
            return {}

    def _calculate_age(self, birth_date: Optional[str]) -> Optional[int]:
        """Calculate age from birth date"""
        if not birth_date:
            return None

        try:
            birth = datetime.fromisoformat(birth_date.replace('Z', '+00:00'))
            today = datetime.now()
            age = today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))
            return age
        except:
            return None

    def _extract_condition_data(self, condition: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Extract condition information"""
        try:
            patient_ref = condition.get("subject", {}).get("reference", "")
            patient_id = patient_ref.replace("Patient/", "") if patient_ref.startswith("Patient/") else ""

            code_info = condition.get("code", {}).get("coding", [{}])[0] if condition.get("code", {}).get("coding") else {}

            return {
                "resource_type": "Condition",
                "resource_id": condition.get("id", ""),
                "patient_id": patient_id,
                "condition_code": code_info.get("code", ""),
                "condition_display": code_info.get("display", ""),
                "condition_system": code_info.get("system", ""),
                "clinical_status": condition.get("clinicalStatus", {}).get("coding", [{}])[0].get("code", ""),
                "onset_date": condition.get("onsetDateTime", ""),
                "recorded_date": condition.get("recordedDate", ""),
                "severity": condition.get("severity", {}).get("coding", [{}])[0].get("display", "")
            }
        except Exception as e:
            self.logger.warning(f"Error extracting condition data: {str(e)}")
            return None

    def _extract_observation_data(self, observation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Extract observation information"""
        try:
            patient_ref = observation.get("subject", {}).get("reference", "")
            patient_id = patient_ref.replace("Patient/", "") if patient_ref.startswith("Patient/") else ""

            code_info = observation.get("code", {}).get("text", "")

            # Extract value based on type
            value_info = self._extract_observation_value(observation)

            return {
                "resource_type": "Observation",
                "resource_id": observation.get("id", ""),
                "patient_id": patient_id,
                "observation_type": code_info,
                "value": value_info["value"],
                "unit": value_info["unit"],
                "status": observation.get("status", ""),
                "effective_date": observation.get("effectiveDateTime", ""),
                "interpretation": observation.get("interpretation", {}).get("coding", [{}])[0].get("display", "")
            }
        except Exception as e:
            self.logger.warning(f"Error extracting observation data: {str(e)}")
            return None

    def _extract_observation_value(self, observation: Dict[str, Any]) -> Dict[str, str]:
        """Extract observation value and unit"""
        value_info = {"value": "", "unit": ""}

        # Check different value types
        if "valueQuantity" in observation:
            qty = observation["valueQuantity"]
            value_info["value"] = str(qty.get("value", ""))
            value_info["unit"] = qty.get("unit", "")
        elif "valueString" in observation:
            value_info["value"] = observation["valueString"]
        elif "valueCodeableConcept" in observation:
            coding = observation["valueCodeableConcept"].get("coding", [{}])[0]
            value_info["value"] = coding.get("display", "")
        elif "valueBoolean" in observation:
            value_info["value"] = str(observation["valueBoolean"])
        elif "valueInteger" in observation:
            value_info["value"] = str(observation["valueInteger"])
        elif "valueRange" in observation:
            low = observation["valueRange"].get("low", {}).get("value", "")
            high = observation["valueRange"].get("high", {}).get("value", "")
            value_info["value"] = f"{low}-{high}"

        return value_info

    def _extract_medication_data(self, medication: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Extract medication request information"""
        try:
            patient_ref = medication.get("subject", {}).get("reference", "")
            patient_id = patient_ref.replace("Patient/", "") if patient_ref.startswith("Patient/") else ""

            med_info = medication.get("medicationCodeableConcept", {}).get("coding", [{}])[0]

            dosage_text = ""
            if medication.get("dosageInstruction"):
                dosage_text = medication["dosageInstruction"][0].get("text", "")

            return {
                "resource_type": "MedicationRequest",
                "resource_id": medication.get("id", ""),
                "patient_id": patient_id,
                "medication_code": med_info.get("code", ""),
                "medication_display": med_info.get("display", ""),
                "medication_system": med_info.get("system", ""),
                "status": medication.get("status", ""),
                "intent": medication.get("intent", ""),
                "dosage_text": dosage_text,
                "authored_date": medication.get("authoredOn", "")
            }
        except Exception as e:
            self.logger.warning(f"Error extracting medication data: {str(e)}")
            return None

    def create_dataframe(self, patient_data: Dict[str, Any], resources_data: List[Dict[str, Any]]) -> pd.DataFrame:
        """Create a DataFrame from patient and resource data"""
        if not patient_data or not resources_data:
            return pd.DataFrame()

        try:
            # Create base DataFrame with patient info repeated for each resource
            df = pd.DataFrame(resources_data)

            # Add patient demographic information
            for key, value in patient_data.items():
                df[f"patient_{key}"] = value

            # Add derived columns
            df["resource_date"] = df.apply(self._extract_resource_date, axis=1)
            df["is_diabetes_related"] = df.apply(self._check_diabetes_related, axis=1)

            return df

        except Exception as e:
            self.logger.error(f"Error creating DataFrame: {str(e)}")
            return pd.DataFrame()

    def _extract_resource_date(self, row: pd.Series) -> str:
        """Extract the most relevant date from a resource row"""
        date_columns = ["onset_date", "recorded_date", "effective_date", "authored_date"]
        for col in date_columns:
            if col in row.index and pd.notna(row[col]) and row[col]:
                return str(row[col])
        return ""

    def _check_diabetes_related(self, row: pd.Series) -> bool:
        """Check if a resource is diabetes-related"""
        diabetes_keywords = ["diabetes", "insulin", "metformin", "hba1c", "glucose"]
        text_fields = ["condition_display", "medication_display", "observation_type"]

        for field in text_fields:
            if field in row.index and pd.notna(row[field]):
                text = str(row[field]).lower()
                if any(keyword in text for keyword in diabetes_keywords):
                    return True
        return False

    def process_directory(self, input_dir: Path = FHIR_BUNDLES_DIR,
                         output_dir: Path = PROCESSED_DATA_DIR) -> pd.DataFrame:
        """Process all FHIR bundles in a directory"""
        start_time = time.time()

        self.logger.info(f"Processing FHIR bundles from {input_dir}")

        all_dataframes = []

        if not input_dir.exists():
            self.logger.error(f"Input directory {input_dir} does not exist")
            return pd.DataFrame()

        json_files = list(input_dir.glob("*.json"))
        self.logger.info(f"Found {len(json_files)} JSON files to process")

        for json_file in json_files:
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    bundle = json.load(f)

                patient_data, resources_data = self.process_bundle(bundle)

                if patient_data and resources_data:
                    df = self.create_dataframe(patient_data, resources_data)
                    if not df.empty:
                        all_dataframes.append(df)
                        self.stats["bundles_processed"] += 1
                        self.stats["patients_extracted"] += 1 if patient_data else 0
                        self.stats["conditions_extracted"] += len([r for r in resources_data if r.get("resource_type") == "Condition"])
                        self.stats["observations_extracted"] += len([r for r in resources_data if r.get("resource_type") == "Observation"])
                        self.stats["medications_extracted"] += len([r for r in resources_data if r.get("resource_type") == "MedicationRequest"])

            except Exception as e:
                self.logger.error(f"Error processing {json_file}: {str(e)}")
                continue

        # Combine all DataFrames
        if all_dataframes:
            combined_df = pd.concat(all_dataframes, ignore_index=True)
        else:
            combined_df = pd.DataFrame()

        processing_time = time.time() - start_time
        self.stats["processing_time_seconds"] = processing_time

        # Check processing time constraint
        if processing_time > MAX_PROCESSING_TIME_MINUTES * 60:
            self.logger.warning(f"Processing time ({processing_time:.2f}s) exceeded limit ({MAX_PROCESSING_TIME_MINUTES * 60}s)")

        self.logger.info(f"Processing complete: {len(combined_df)} total records extracted")

        # Save processed data
        self.save_processed_data(combined_df, output_dir)

        return combined_df

    def save_processed_data(self, df: pd.DataFrame, output_dir: Path) -> None:
        """Save processed data in specified format"""
        if df.empty:
            self.logger.warning("No data to save")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"processed_fhir_data_{timestamp}.{PROCESSED_FORMAT}"
        filepath = output_dir / filename

        try:
            if PROCESSED_FORMAT == "csv":
                df.to_csv(filepath, index=False)
            elif PROCESSED_FORMAT == "json":
                df.to_json(filepath, orient="records", indent=2)
            else:
                df.to_csv(filepath, index=False)  # Default to CSV

            self.logger.info(f"Saved processed data to {filepath}")

            # Also save summary statistics
            stats_file = output_dir / f"processing_stats_{timestamp}.json"
            with open(stats_file, 'w') as f:
                json.dump(self.stats, f, indent=2)

        except Exception as e:
            self.logger.error(f"Error saving processed data: {str(e)}")

    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return self.stats.copy()

    def validate_processed_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate the processed DataFrame meets requirements"""
        validation_results = {
            "has_required_columns": False,
            "min_records": len(df) >= MIN_PATIENTS,
            "has_patient_info": False,
            "has_conditions": False,
            "has_observations": False,
            "has_medications": False,
            "data_quality_score": 0.0
        }

        if df.empty:
            return validation_results

        # Check required columns
        required_cols = ["patient_id", "resource_type", "patient_full_name"]
        validation_results["has_required_columns"] = all(col in df.columns for col in required_cols)

        # Check data types
        validation_results["has_patient_info"] = "patient_full_name" in df.columns and df["patient_full_name"].notna().any()
        validation_results["has_conditions"] = (df["resource_type"] == "Condition").any()
        validation_results["has_observations"] = (df["resource_type"] == "Observation").any()
        validation_results["has_medications"] = (df["resource_type"] == "MedicationRequest").any()

        # Calculate data quality score
        quality_checks = [
            validation_results["has_required_columns"],
            validation_results["min_records"],
            validation_results["has_patient_info"],
            validation_results["has_conditions"],
            validation_results["has_observations"],
            validation_results["has_medications"],
            df["patient_id"].notna().mean() > 0.9,  # 90% non-null patient IDs
            len(df) > 0  # Has data
        ]

        validation_results["data_quality_score"] = sum(quality_checks) / len(quality_checks)

        return validation_results
