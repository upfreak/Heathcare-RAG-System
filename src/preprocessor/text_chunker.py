"""
Text Chunker for RAG
Converts processed FHIR data into text chunks for embedding
"""

import logging
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

# Import config with fallback for relative import issues
try:
    from ..config import PROCESSED_DATA_DIR, CHUNK_SIZE, OVERLAP_SIZE
except ImportError:
    # Fallback for when relative imports fail (e.g., in top-level scripts)
    import sys
    from pathlib import Path
    PROJECT_ROOT = Path(__file__).parent.parent.parent
    DATA_DIR = PROJECT_ROOT / "data"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    CHUNK_SIZE = 512
    OVERLAP_SIZE = 50


class TextChunker:
    """Creates text chunks from processed FHIR data for RAG applications"""

    def __init__(self, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP_SIZE):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.logger = logging.getLogger(__name__)

    def create_patient_summary(self, patient_df: pd.DataFrame) -> str:
        """Create a comprehensive patient summary from their data"""
        if patient_df.empty:
            return ""

        try:
            # Get patient demographic info (should be the same for all rows)
            patient_info = patient_df.iloc[0]

            summary_parts = []

            # Basic demographics
            demographics = f"Patient {patient_info.get('patient_full_name', 'Unknown')}"
            if patient_info.get('patient_age'):
                demographics += f", Age {patient_info.get('patient_age')}"
            if patient_info.get('patient_gender'):
                demographics += f", {patient_info.get('patient_gender').title()}"
            summary_parts.append(demographics)

            # Conditions
            conditions = patient_df[patient_df['resource_type'] == 'Condition']
            if not conditions.empty:
                condition_list = []
                for _, condition in conditions.iterrows():
                    cond_text = condition.get('condition_display', 'Unknown condition')
                    if condition.get('onset_date'):
                        try:
                            onset_year = datetime.fromisoformat(condition['onset_date'].replace('Z', '+00:00')).year
                            cond_text += f" (since {onset_year})"
                        except:
                            pass
                    condition_list.append(cond_text)

                if condition_list:
                    summary_parts.append(f"Medical Conditions: {', '.join(condition_list)}")

            # Current medications
            medications = patient_df[patient_df['resource_type'] == 'MedicationRequest']
            if not medications.empty:
                med_list = []
                for _, med in medications.iterrows():
                    med_text = med.get('medication_display', 'Unknown medication')
                    if med.get('dosage_text'):
                        med_text += f" ({med['dosage_text']})"
                    med_list.append(med_text)

                if med_list:
                    summary_parts.append(f"Current Medications: {', '.join(med_list)}")

            # Recent observations (last 6 months)
            observations = patient_df[patient_df['resource_type'] == 'Observation']
            if not observations.empty:
                # Sort by date and get recent ones
                observations = observations.copy()
                observations['date'] = pd.to_datetime(observations['effective_date'], errors='coerce')
                observations = observations.dropna(subset=['date']).sort_values('date', ascending=False)

                recent_obs = observations.head(10)  # Last 10 observations
                if not recent_obs.empty:
                    obs_list = []
                    for _, obs in recent_obs.iterrows():
                        obs_text = f"{obs.get('observation_type', 'Unknown')}: {obs.get('value', '')}"
                        if obs.get('unit'):
                            obs_text += f" {obs['unit']}"
                        obs_list.append(obs_text)

                    if obs_list:
                        summary_parts.append(f"Recent Observations: {', '.join(obs_list[:5])}")  # Limit to 5

            return ". ".join(summary_parts)

        except Exception as e:
            self.logger.error(f"Error creating patient summary: {str(e)}")
            return f"Patient data processing error: {str(e)}"

    def create_condition_chunks(self, patient_df: pd.DataFrame) -> List[str]:
        """Create focused chunks for each medical condition"""
        chunks = []

        conditions = patient_df[patient_df['resource_type'] == 'Condition']
        if conditions.empty:
            return chunks

        patient_info = patient_df.iloc[0]

        for _, condition in conditions.iterrows():
            try:
                chunk_parts = [
                    f"Patient: {patient_info.get('patient_full_name', 'Unknown')}",
                    f"Condition: {condition.get('condition_display', 'Unknown')}",
                    f"Status: {condition.get('clinical_status', 'Unknown')}"
                ]

                if condition.get('onset_date'):
                    chunk_parts.append(f"Onset: {condition['onset_date']}")

                if condition.get('severity'):
                    chunk_parts.append(f"Severity: {condition['severity']}")

                # Add related observations
                related_obs = self._get_related_observations(patient_df, condition)
                if related_obs:
                    chunk_parts.append(f"Related findings: {related_obs}")

                # Add related medications
                related_meds = self._get_related_medications(patient_df, condition)
                if related_meds:
                    chunk_parts.append(f"Treatment: {related_meds}")

                chunk_text = ". ".join(chunk_parts)
                chunks.append(chunk_text)

            except Exception as e:
                self.logger.warning(f"Error creating condition chunk: {str(e)}")
                continue

        return chunks

    def _get_related_observations(self, patient_df: pd.DataFrame, condition: pd.Series) -> str:
        """Get observations related to a specific condition"""
        observations = patient_df[patient_df['resource_type'] == 'Observation']

        if observations.empty:
            return ""

        condition_name = condition.get('condition_display', '').lower()

        # Define relationships between conditions and observations
        relationships = {
            'diabetes': ['hba1c', 'glucose', 'blood_pressure', 'weight'],
            'hypertension': ['blood_pressure'],
            'asthma': ['peak flow', 'oxygen saturation'],
            'depression': ['mood', 'anxiety']
        }

        related_types = []
        for key, obs_types in relationships.items():
            if key in condition_name:
                related_types.extend(obs_types)

        if not related_types:
            return ""

        # Get matching observations
        related_obs = observations[
            observations['observation_type'].str.lower().str.contains('|'.join(related_types), na=False)
        ]

        if related_obs.empty:
            return ""

        obs_texts = []
        for _, obs in related_obs.head(3).iterrows():  # Limit to 3 most recent
            obs_text = f"{obs.get('observation_type')}: {obs.get('value')} {obs.get('unit', '')}".strip()
            obs_texts.append(obs_text)

        return ", ".join(obs_texts)

    def _get_related_medications(self, patient_df: pd.DataFrame, condition: pd.Series) -> str:
        """Get medications related to a specific condition"""
        medications = patient_df[patient_df['resource_type'] == 'MedicationRequest']

        if medications.empty:
            return ""

        condition_name = condition.get('condition_display', '').lower()

        # Define relationships between conditions and medications
        relationships = {
            'diabetes': ['metformin', 'insulin'],
            'hypertension': ['lisinopril', 'amlodipine'],
            'depression': ['sertraline', 'fluoxetine'],
            'asthma': ['albuterol', 'fluticasone']
        }

        related_meds = []
        for key, med_types in relationships.items():
            if key in condition_name:
                related_meds.extend(med_types)

        if not related_meds:
            return ""

        # Get matching medications
        matching_meds = medications[
            medications['medication_display'].str.lower().str.contains('|'.join(related_meds), na=False)
        ]

        if matching_meds.empty:
            return ""

        med_texts = []
        for _, med in matching_meds.iterrows():
            med_text = med.get('medication_display', 'Unknown')
            if med.get('dosage_text'):
                med_text += f" ({med['dosage_text']})"
            med_texts.append(med_text)

        return ", ".join(med_texts)

    def create_observation_chunks(self, patient_df: pd.DataFrame) -> List[str]:
        """Create chunks for observation data grouped by type"""
        chunks = []

        observations = patient_df[patient_df['resource_type'] == 'Observation']
        if observations.empty:
            return chunks

        patient_info = patient_df.iloc[0]

        # Group observations by type
        obs_groups = observations.groupby('observation_type')

        for obs_type, group in obs_groups:
            try:
                # Sort by date
                group = group.copy()
                group['date'] = pd.to_datetime(group['effective_date'], errors='coerce')
                group = group.dropna(subset=['date']).sort_values('date', ascending=False)

                if group.empty:
                    continue

                # Create chunk with recent values
                recent_obs = group.head(5)  # Last 5 observations of this type

                values = []
                for _, obs in recent_obs.iterrows():
                    value_text = f"{obs.get('value', '')} {obs.get('unit', '')}".strip()
                    if obs.get('effective_date'):
                        try:
                            obs_date = datetime.fromisoformat(obs['effective_date'].replace('Z', '+00:00'))
                            value_text += f" ({obs_date.strftime('%Y-%m-%d')})"
                        except:
                            pass
                    values.append(value_text)

                if values:
                    chunk_text = f"Patient: {patient_info.get('patient_full_name', 'Unknown')}. {obs_type}: {', '.join(values)}"
                    chunks.append(chunk_text)

            except Exception as e:
                self.logger.warning(f"Error creating observation chunk for {obs_type}: {str(e)}")
                continue

        return chunks

    def chunk_text_by_length(self, text: str, chunk_size: Optional[int] = None,
                           overlap: Optional[int] = None) -> List[str]:
        """Split text into chunks of specified length with overlap"""
        if chunk_size is None:
            chunk_size = self.chunk_size
        if overlap is None:
            overlap = self.overlap

        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size

            # Find word boundary if possible
            if end < len(text):
                # Look for sentence endings first
                sentence_endings = ['. ', '! ', '? ']
                boundary_found = False

                for ending in sentence_endings:
                    last_ending = text.rfind(ending, start, end)
                    if last_ending != -1:
                        end = last_ending + len(ending)
                        boundary_found = True
                        break

                # If no sentence ending, look for word boundary
                if not boundary_found:
                    space_pos = text.rfind(' ', start, end)
                    if space_pos != -1:
                        end = space_pos + 1

            chunk = text[start:end].strip()
            if chunk:  # Only add non-empty chunks
                chunks.append(chunk)

            # Move start position with overlap
            start = end - overlap

            # Prevent infinite loop
            if start >= len(text) or end <= start:
                break

        return chunks

    def create_all_chunks(self, processed_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Create all types of text chunks from processed FHIR data"""
        all_chunks = []

        if processed_df.empty:
            return all_chunks

        # Group by patient
        patient_groups = processed_df.groupby('patient_id')

        for patient_id, patient_df in patient_groups:
            try:
                # Patient summary chunk
                summary = self.create_patient_summary(patient_df)
                if summary:
                    all_chunks.append({
                        "chunk_id": f"{patient_id}_summary",
                        "patient_id": patient_id,
                        "chunk_type": "patient_summary",
                        "text": summary,
                        "metadata": {
                            "patient_name": patient_df.iloc[0].get('patient_full_name'),
                            "conditions_count": len(patient_df[patient_df['resource_type'] == 'Condition']),
                            "medications_count": len(patient_df[patient_df['resource_type'] == 'MedicationRequest'])
                        }
                    })

                # Condition-specific chunks
                condition_chunks = self.create_condition_chunks(patient_df)
                for i, chunk_text in enumerate(condition_chunks):
                    all_chunks.append({
                        "chunk_id": f"{patient_id}_condition_{i}",
                        "patient_id": patient_id,
                        "chunk_type": "condition_detail",
                        "text": chunk_text,
                        "metadata": {
                            "patient_name": patient_df.iloc[0].get('patient_full_name')
                        }
                    })

                # Observation chunks
                observation_chunks = self.create_observation_chunks(patient_df)
                for i, chunk_text in enumerate(observation_chunks):
                    all_chunks.append({
                        "chunk_id": f"{patient_id}_observation_{i}",
                        "patient_id": patient_id,
                        "chunk_type": "observation_detail",
                        "text": chunk_text,
                        "metadata": {
                            "patient_name": patient_df.iloc[0].get('patient_full_name')
                        }
                    })

            except Exception as e:
                self.logger.error(f"Error creating chunks for patient {patient_id}: {str(e)}")
                continue

        self.logger.info(f"Created {len(all_chunks)} text chunks from {len(patient_groups)} patients")
        return all_chunks

    def save_chunks(self, chunks: List[Dict[str, Any]], output_dir: Path = PROCESSED_DATA_DIR) -> None:
        """Save text chunks to file"""
        if not chunks:
            self.logger.warning("No chunks to save")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"text_chunks_{timestamp}.json"
        filepath = output_dir / filename

        try:
            # Save as JSON
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(chunks, f, indent=2, ensure_ascii=False)

            # Also save as CSV for easier inspection
            chunks_df = pd.DataFrame(chunks)
            csv_filename = f"text_chunks_{timestamp}.csv"
            csv_filepath = output_dir / csv_filename
            chunks_df.to_csv(csv_filepath, index=False)

            self.logger.info(f"Saved {len(chunks)} chunks to {filepath}")

        except Exception as e:
            self.logger.error(f"Error saving chunks: {str(e)}")

    def validate_chunks(self, chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Validate text chunks meet requirements"""
        validation_results = {
            "total_chunks": len(chunks),
            "unique_patients": len(set(chunk.get('patient_id', '') for chunk in chunks)),
            "chunk_types": {},
            "avg_chunk_length": 0,
            "max_chunk_length": 0,
            "min_chunk_length": float('inf'),
            "chunks_with_metadata": 0
        }

        if not chunks:
            return validation_results

        total_length = 0
        lengths = []

        for chunk in chunks:
            # Count chunk types
            chunk_type = chunk.get('chunk_type', 'unknown')
            validation_results['chunk_types'][chunk_type] = validation_results['chunk_types'].get(chunk_type, 0) + 1

            # Analyze text length
            text = chunk.get('text', '')
            text_length = len(text)
            lengths.append(text_length)
            total_length += text_length

            # Check metadata
            if chunk.get('metadata'):
                validation_results['chunks_with_metadata'] += 1

        if lengths:
            validation_results['avg_chunk_length'] = total_length / len(lengths)
            validation_results['max_chunk_length'] = max(lengths)
            validation_results['min_chunk_length'] = min(lengths)

        return validation_results
