"""
Synthetic Record Lookup RAG for Call 2 Enhancement
Retrieves similar synthetic patient records based on lab values
to provide context for improving extraction accuracy
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any
from dataclasses import dataclass
from scipy.spatial.distance import euclidean, cosine


@dataclass
class SimilarRecord:
    """Represents a similar synthetic record retrieved by RAG"""
    record_id: str
    patient_name: str
    diagnosis: str
    similarity_score: float
    lab_values: Dict[str, float]
    medications: List[str]
    notes: str


class SyntheticRAG:
    """
    Retrieves similar synthetic records to augment Call 2 extraction
    Uses lab values (eGFR, UPCR, Creatinine, PTH) for similarity matching
    """
    
    def __init__(self, synthetic_dataset_path: str = None):
        """
        Initialize RAG with synthetic dataset
        
        Args:
            synthetic_dataset_path: Path to synthetic_dataset.json
        """
        self.synthetic_dataset_path = synthetic_dataset_path or 'synthetic_dataset.json'
        self.records = []
        self.indexed_features = []
        self.record_ids = []
        self.load_and_index()
    
    def load_and_index(self):
        """Load synthetic dataset and create searchable index"""
        print(f"Loading synthetic dataset from {self.synthetic_dataset_path}...")
        
        try:
            with open(self.synthetic_dataset_path, 'r') as f:
                all_records = json.load(f)
        except FileNotFoundError:
            # Try alternate path
            alt_path = Path('synthetic_data_creator') / 'synthetic_dataset.json'
            with open(alt_path, 'r') as f:
                all_records = json.load(f)
        
        self.records = all_records
        print(f"  ✅ Loaded {len(self.records)} synthetic records")
        
        # Extract and index lab features
        self.indexed_features = []
        self.record_ids = []
        
        for i, record in enumerate(self.records):
            extraction_data = record.get('extraction_data', {})
            
            # Extract key lab values (normalize for comparison)
            features = {
                'egfr': float(extraction_data.get('egfr', 50.0)),
                'upcr': float(extraction_data.get('upcr', 1.0)),
                'creatinine': float(extraction_data.get('laboratory_results', {}).get('Cr', 1.0)),
                'pth': float(extraction_data.get('lab_results', [{}])[0].get('value', 70) if extraction_data.get('lab_results') else 70),
                'proteinuria': float(extraction_data.get('proteinuria', 1.0))
            }
            
            # Normalize features for better comparison
            normalized = self._normalize_features(features)
            self.indexed_features.append(normalized)
            self.record_ids.append(i)
        
        print(f"  ✅ Indexed {len(self.indexed_features)} records for similarity search")
    
    @staticmethod
    def _normalize_features(features: Dict[str, float]) -> np.ndarray:
        """
        Normalize lab values to comparable scale
        Uses clinical ranges to normalize
        """
        # Clinical normal ranges
        ranges = {
            'egfr': (90, 15),      # Normal to severe CKD
            'upcr': (0.2, 50),     # Normal to nephrotic
            'creatinine': (0.6, 4),  # Normal to severe
            'pth': (15, 1200),     # Normal to severe
            'proteinuria': (0, 50)
        }
        
        normalized = []
        for key, value in features.items():
            if key in ranges:
                min_val, max_val = ranges[key]
                # Clip to range and normalize to 0-1
                clipped = max(min(value, max_val), min_val)
                norm = (clipped - min_val) / (max_val - min_val) if max_val > min_val else 0
                normalized.append(norm)
            else:
                normalized.append(0)
        
        return np.array(normalized)
    
    def retrieve_similar(self, partial_json: Dict[str, Any], k: int = 3) -> List[SimilarRecord]:
        """
        Find k most similar synthetic records based on lab values
        
        Args:
            partial_json: Partial extraction output from Call 1
            k: Number of similar records to retrieve (default 3-5)
        
        Returns:
            List of SimilarRecord objects ranked by similarity (highest first)
        """
        
        # Extract lab features from partial JSON (use actual values, not normalized)
        query_features = {
            'egfr': float(partial_json.get('egfr', 50.0)) if partial_json.get('egfr') else 50.0,
            'upcr': float(partial_json.get('upcr', 1.0)) if partial_json.get('upcr') else 1.0,
            'creatinine': float(partial_json.get('creatinine', 1.0)) if partial_json.get('creatinine') else 1.0,
            'pth': float(partial_json.get('pth', 70)) if partial_json.get('pth') else 70,
            'proteinuria': float(partial_json.get('proteinuria', 1.0)) if partial_json.get('proteinuria') else 1.0
        }
        
        # Calculate similarity to all records using ACTUAL lab values
        # This gives better differentiation than normalized values
        similarities = []
        
        for i, record in enumerate(self.records):
            extraction_data = record.get('extraction_data', {})
            
            # Get actual lab values from record
            record_features = {
                'egfr': float(extraction_data.get('egfr', 50.0)),
                'upcr': float(extraction_data.get('upcr', 1.0)),
                'creatinine': float(extraction_data.get('laboratory_results', {}).get('Cr', 1.0)),
                'pth': float(extraction_data.get('lab_results', [{}])[0].get('value', 70) if extraction_data.get('lab_results') else 70),
                'proteinuria': float(extraction_data.get('proteinuria', 1.0))
            }
            
            # Calculate weighted Euclidean distance
            # Weight factors: eGFR and UPCR are most clinically important
            weights = {
                'egfr': 1.5,      # Most important
                'upcr': 1.5,      # Most important
                'creatinine': 1.0,
                'pth': 0.8,
                'proteinuria': 1.0
            }
            
            distance = 0.0
            for key in query_features.keys():
                q_val = query_features[key]
                r_val = record_features[key]
                weight = weights.get(key, 1.0)
                
                # Avoid division by zero
                if q_val == 0:
                    q_val = 0.1
                if r_val == 0:
                    r_val = 0.1
                
                # Percentage difference (more clinically relevant than absolute)
                pct_diff = abs(q_val - r_val) / max(q_val, r_val)
                distance += weight * (pct_diff ** 2)
            
            # Convert distance to similarity score (0-1, higher = more similar)
            # Use exponential decay so close matches are clearly better
            similarity = np.exp(-distance)
            
            similarities.append((i, similarity, extraction_data.get('patient_name', 'Unknown'), extraction_data.get('diagnosis', 'Unknown')))
        
        # Sort by similarity (highest first)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        print(f"[DEBUG RAG] Top similarity scores: {[f'{s[1]:.4f}' for s in similarities[:10]]}")
        
        # Retrieve top k
        similar_records = []
        for record_idx, sim_score, patient_name, diagnosis in similarities[:k]:
            record = self.records[record_idx]
            extraction_data = record.get('extraction_data', {})
            
            similar = SimilarRecord(
                record_id=extraction_data.get('synthetic_metadata', {}).get('synthetic_scenario_id', f'REC-{record_idx}'),
                patient_name=extraction_data.get('patient_name', 'Unknown'),
                diagnosis=extraction_data.get('diagnosis', 'Not specified'),
                similarity_score=float(sim_score),
                lab_values={
                    'egfr': extraction_data.get('egfr', None),
                    'upcr': extraction_data.get('upcr', None),
                    'creatinine': extraction_data.get('laboratory_results', {}).get('Cr', None),
                    'proteinuria': extraction_data.get('proteinuria', None)
                },
                medications=extraction_data.get('medication_list', []),
                notes=extraction_data.get('notes', '')
            )
            similar_records.append(similar)
        
        return similar_records
    
    def format_for_prompt(self, similar_records: List[SimilarRecord]) -> str:
        """
        Format retrieved records as context string for Call 2 prompt
        
        Args:
            similar_records: List of SimilarRecord objects
        
        Returns:
            Formatted string to append to Call 2 prompt
        """
        
        if not similar_records:
            return ""
        
        context = "\n\n=== SIMILAR PATIENT EXAMPLES (Retrieved from Synthetic Dataset) ===\n"
        context += "Based on clinical labs, here are similar patients that can help complete this extraction:\n\n"
        
        for i, record in enumerate(similar_records, 1):
            context += f"Example {i} (Similarity: {record.similarity_score:.1%}):\n"
            context += f"  Patient: {record.patient_name}\n"
            context += f"  Diagnosis: {record.diagnosis}\n"
            context += f"  Lab Values:\n"
            context += f"    - eGFR: {record.lab_values.get('egfr', 'N/A')}\n"
            context += f"    - UPCR: {record.lab_values.get('upcr', 'N/A')}\n"
            context += f"    - Creatinine: {record.lab_values.get('creatinine', 'N/A')}\n"
            context += f"  Medications: {', '.join(record.medications) if record.medications else 'None'}\n"
            context += f"  Clinical Notes: {record.notes[:150]}{'...' if len(record.notes) > 150 else ''}\n\n"
        
        context += "Use these examples to infer missing fields, especially diagnosis.\n"
        context += "=== END SIMILAR EXAMPLES ===\n"
        
        return context
    
    def retrieve_and_format(self, partial_json: Dict[str, Any], k: int = 3) -> Tuple[List[SimilarRecord], str]:
        """
        Retrieve similar records and format for prompt in one call
        
        Args:
            partial_json: Partial extraction from Call 1
            k: Number of records to retrieve
        
        Returns:
            Tuple of (similar_records, formatted_context_string)
        """
        similar = self.retrieve_similar(partial_json, k=k)
        context = self.format_for_prompt(similar)
        return similar, context


# Test the RAG
if __name__ == '__main__':
    print("\n" + "="*70)
    print("TESTING SYNTHETIC RECORD LOOKUP RAG")
    print("="*70 + "\n")
    
    # Initialize RAG
    rag = SyntheticRAG()
    
    # Simulate partial JSON from Call 1 (missing diagnosis)
    partial_json = {
        'egfr': 45.0,
        'upcr': 3.5,
        'creatinine': 1.8,
        'pth': 120,
        'proteinuria': 3.5,
        'patient_name': 'Unknown Patient'
    }
    
    print("Query (Partial JSON from Call 1):")
    print(json.dumps(partial_json, indent=2))
    
    # Retrieve similar records
    print("\n" + "-"*70)
    print("Retrieving 3 most similar patients...")
    print("-"*70 + "\n")
    
    similar_records, context = rag.retrieve_and_format(partial_json, k=3)
    
    # Display similar records
    for i, record in enumerate(similar_records, 1):
        print(f"\nSimilar Record {i}:")
        print(f"  Similarity Score: {record.similarity_score:.1%}")
        print(f"  Patient Name: {record.patient_name}")
        print(f"  Diagnosis: {record.diagnosis}")
        print(f"  eGFR: {record.lab_values['egfr']}")
        print(f"  UPCR: {record.lab_values['upcr']}")
        print(f"  Medications: {', '.join(record.medications[:3])}...")
    
    # Show formatted context
    print("\n" + "-"*70)
    print("Formatted Context for Call 2 Prompt:")
    print("-"*70)
    print(context)
    
    print("\n" + "="*70)
    print("✅ RAG Test Complete")
    print("="*70 + "\n")
