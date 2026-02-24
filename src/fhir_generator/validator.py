"""
FHIR Bundle Validator
Validates generated FHIR bundles against FHIR R4 specifications
"""

import json
import requests
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path

# Import config with fallback for relative import issues
try:
    from ..config import VALIDATE_FHIR, VALIDATOR_URL, FHIR_BUNDLES_DIR
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    FHIR_BUNDLES_DIR = DATA_DIR / "fhir_bundles"
    VALIDATE_FHIR = True
    VALIDATOR_URL = "https://validator.fhir.org/validate"


class FHIRValidator:
    """Validates FHIR bundles using online validator or schema validation"""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.validation_enabled = VALIDATE_FHIR
        self.validator_url = VALIDATOR_URL

    def validate_bundle(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """Validate a single FHIR bundle"""
        if not self.validation_enabled:
            self.logger.info("FHIR validation disabled, skipping")
            return {"valid": True, "issues": []}

        try:
            # Basic structural validation
            issues = self._validate_structure(bundle)

            if issues:
                return {"valid": False, "issues": issues}

            # Online validation (optional, may be slow)
            online_result = self._validate_online(bundle)
            issues.extend(online_result.get("issues", []))

            return {
                "valid": len(issues) == 0,
                "issues": issues
            }

        except Exception as e:
            self.logger.error(f"Validation error: {str(e)}")
            return {"valid": False, "issues": [{"severity": "error", "message": str(e)}]}

    def _validate_structure(self, bundle: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Basic structural validation of FHIR bundle"""
        issues = []

        # Check required bundle fields
        required_fields = ["resourceType", "type", "entry"]
        for field in required_fields:
            if field not in bundle:
                issues.append({
                    "severity": "error",
                    "message": f"Missing required field: {field}"
                })

        if bundle.get("resourceType") != "Bundle":
            issues.append({
                "severity": "error",
                "message": "resourceType must be 'Bundle'"
            })

        # Validate entries
        entries = bundle.get("entry", [])
        if not entries:
            issues.append({
                "severity": "warning",
                "message": "Bundle contains no entries"
            })

        for i, entry in enumerate(entries):
            entry_issues = self._validate_entry(entry, i)
            issues.extend(entry_issues)

        return issues

    def _validate_entry(self, entry: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
        """Validate a single bundle entry"""
        issues = []

        if "resource" not in entry:
            issues.append({
                "severity": "error",
                "message": f"Entry {index}: Missing resource field"
            })
            return issues

        resource = entry["resource"]
        resource_type = resource.get("resourceType")

        if not resource_type:
            issues.append({
                "severity": "error",
                "message": f"Entry {index}: Resource missing resourceType"
            })
            return issues

        # Validate specific resource types
        if resource_type == "Patient":
            issues.extend(self._validate_patient(resource, index))
        elif resource_type == "Condition":
            issues.extend(self._validate_condition(resource, index))
        elif resource_type == "Observation":
            issues.extend(self._validate_observation(resource, index))
        elif resource_type == "MedicationRequest":
            issues.extend(self._validate_medication_request(resource, index))

        return issues

    def _validate_patient(self, patient: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
        """Validate Patient resource"""
        issues = []

        required_fields = ["id", "name", "gender", "birthDate"]
        for field in required_fields:
            if field not in patient:
                issues.append({
                    "severity": "error",
                    "message": f"Patient {index}: Missing required field {field}"
                })

        # Validate gender
        if patient.get("gender") not in ["male", "female", "other", "unknown"]:
            issues.append({
                "severity": "warning",
                "message": f"Patient {index}: Invalid gender value"
            })

        return issues

    def _validate_condition(self, condition: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
        """Validate Condition resource"""
        issues = []

        required_fields = ["id", "subject", "code"]
        for field in required_fields:
            if field not in condition:
                issues.append({
                    "severity": "error",
                    "message": f"Condition {index}: Missing required field {field}"
                })

        return issues

    def _validate_observation(self, observation: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
        """Validate Observation resource"""
        issues = []

        required_fields = ["id", "status", "subject", "code"]
        for field in required_fields:
            if field not in observation:
                issues.append({
                    "severity": "error",
                    "message": f"Observation {index}: Missing required field {field}"
                })

        return issues

    def _validate_medication_request(self, med_request: Dict[str, Any], index: int) -> List[Dict[str, Any]]:
        """Validate MedicationRequest resource"""
        issues = []

        required_fields = ["id", "status", "intent", "subject", "medicationCodeableConcept"]
        for field in required_fields:
            if field not in med_request:
                issues.append({
                    "severity": "error",
                    "message": f"MedicationRequest {index}: Missing required field {field}"
                })

        return issues

    def _validate_online(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        """Validate bundle using online FHIR validator (if available)"""
        try:
            # Convert bundle to JSON string
            bundle_json = json.dumps(bundle, indent=2)

            # This is a simplified version - actual online validation would require
            # proper API integration with the FHIR validator service
            self.logger.debug("Online validation not implemented in this version")

            return {"issues": []}

        except Exception as e:
            self.logger.warning(f"Online validation failed: {str(e)}")
            return {"issues": []}

    def validate_directory(self, directory: Path = FHIR_BUNDLES_DIR) -> Dict[str, Any]:
        """Validate all FHIR bundles in a directory"""
        self.logger.info(f"Validating FHIR bundles in {directory}")

        results = {
            "total_files": 0,
            "valid_files": 0,
            "invalid_files": 0,
            "total_issues": 0,
            "files_with_issues": []
        }

        if not directory.exists():
            self.logger.error(f"Directory {directory} does not exist")
            return results

        for json_file in directory.glob("*.json"):
            results["total_files"] += 1

            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    bundle = json.load(f)

                validation_result = self.validate_bundle(bundle)

                if validation_result["valid"]:
                    results["valid_files"] += 1
                else:
                    results["invalid_files"] += 1
                    results["total_issues"] += len(validation_result["issues"])
                    results["files_with_issues"].append({
                        "file": str(json_file.name),
                        "issues": validation_result["issues"]
                    })

            except Exception as e:
                results["invalid_files"] += 1
                results["files_with_issues"].append({
                    "file": str(json_file.name),
                    "issues": [{"severity": "error", "message": f"Parse error: {str(e)}"}]
                })

        self.logger.info(f"Validation complete: {results['valid_files']}/{results['total_files']} files valid")
        return results

    def print_validation_report(self, results: Dict[str, Any]) -> None:
        """Print a formatted validation report"""
        print("\n" + "="*60)
        print("FHIR BUNDLE VALIDATION REPORT")
        print("="*60)
        print(f"Total files processed: {results['total_files']}")
        print(f"Valid files: {results['valid_files']}")
        print(f"Invalid files: {results['invalid_files']}")
        print(f"Total issues found: {results['total_issues']}")

        if results['files_with_issues']:
            print("\nFiles with issues:")
            for file_info in results['files_with_issues'][:10]:  # Show first 10
                print(f"  - {file_info['file']}: {len(file_info['issues'])} issues")
                for issue in file_info['issues'][:3]:  # Show first 3 issues per file
                    print(f"    * {issue['severity'].upper()}: {issue['message']}")

            if len(results['files_with_issues']) > 10:
                print(f"  ... and {len(results['files_with_issues']) - 10} more files")

        print("="*60)
