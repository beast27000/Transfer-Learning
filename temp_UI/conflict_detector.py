"""
Conflict Detector Module
Detects discrepancies between new extracted data and existing patient records
"""

from typing import Dict, List, Tuple
from enum import Enum


class ConflictSeverity(Enum):
    """Severity levels for detected conflicts"""
    LOW = "low"           # Minor discrepancy
    MEDIUM = "medium"     # Important discrepancy
    HIGH = "high"         # Critical discrepancy
    CRITICAL = "critical" # Must review manually


class ConflictDetector:
    """Detect conflicts between new and existing patient data"""
    
    # Thresholds for conflict detection
    LAB_VARIANCE_THRESHOLD = 0.15  # 15% variance is OK
    
    def __init__(self):
        """Initialize conflict detector"""
        self.conflicts = []
    
    def detect_conflicts(self, new_data: Dict, existing_patient: Dict) -> Tuple[List[Dict], bool]:
        """
        Detect conflicts between new extracted data and existing patient
        
        Args:
            new_data: Data from extraction (Step 1)
            existing_patient: Data from patient database
        
        Returns:
            (conflicts_list, has_critical_conflict)
        """
        self.conflicts = []
        
        # Check diagnosis conflict
        self._check_diagnosis_conflict(new_data, existing_patient)
        
        # Check lab value conflicts
        self._check_lab_conflicts(new_data, existing_patient)
        
        # Check medication conflicts
        self._check_medication_conflicts(new_data, existing_patient)
        
        # Determine if any critical conflicts
        has_critical = any(c['severity'] == ConflictSeverity.CRITICAL.value 
                          for c in self.conflicts)
        
        return self.conflicts, has_critical
    
    def _check_diagnosis_conflict(self, new_data: Dict, existing_patient: Dict):
        """Check for diagnosis conflicts"""
        new_diagnosis = new_data.get('diagnosis')
        existing_diagnosis = existing_patient.get('diagnosis')
        
        # Both have diagnosis but they're different
        if new_diagnosis and existing_diagnosis and new_diagnosis != existing_diagnosis:
            self.conflicts.append({
                'field': 'diagnosis',
                'new_value': new_diagnosis,
                'existing_value': existing_diagnosis,
                'severity': ConflictSeverity.CRITICAL.value,
                'reason': 'Diagnosis mismatch - requires manual review',
                'recommendation': 'Verify correct diagnosis from medical record'
            })
        
        # New data has diagnosis but patient had none
        elif new_diagnosis and not existing_diagnosis:
            self.conflicts.append({
                'field': 'diagnosis',
                'new_value': new_diagnosis,
                'existing_value': existing_diagnosis,
                'severity': ConflictSeverity.MEDIUM.value,
                'reason': 'New diagnosis being added',
                'recommendation': 'Verify diagnosis matches chart'
            })
    
    def _check_lab_conflicts(self, new_data: Dict, existing_patient: Dict):
        """Check for lab value conflicts"""
        lab_fields = ['egfr', 'upcr', 'creatinine', 'pth']
        
        for field in lab_fields:
            new_val = new_data.get(field)
            existing_val = existing_patient.get(field)
            
            if new_val is not None and existing_val is not None:
                # Check if values differ significantly
                variance = abs(new_val - existing_val) / existing_val
                
                if variance > self.LAB_VARIANCE_THRESHOLD:
                    severity = ConflictSeverity.HIGH.value if variance > 0.30 else ConflictSeverity.MEDIUM.value
                    
                    self.conflicts.append({
                        'field': field.upper(),
                        'new_value': new_val,
                        'existing_value': existing_val,
                        'variance': f"{variance:.1%}",
                        'severity': severity,
                        'reason': f'{field.upper()} varies by {variance:.1%}',
                        'recommendation': 'Verify correct lab value - may indicate new test date'
                    })
    
    def _check_medication_conflicts(self, new_data: Dict, existing_patient: Dict):
        """Check for medication conflicts"""
        new_meds = set(new_data.get('medications', []) or [])
        existing_meds = set(existing_patient.get('medications', []) or [])
        
        # Check for medications no longer being taken
        discontinued = existing_meds - new_meds
        if discontinued:
            self.conflicts.append({
                'field': 'medications_discontinued',
                'new_value': list(discontinued),
                'existing_value': list(existing_meds),
                'severity': ConflictSeverity.MEDIUM.value,
                'reason': 'Medications appear to have been discontinued',
                'recommendation': 'Confirm medication changes with patient'
            })
        
        # Check for new medications not in existing record
        new_meds_added = new_meds - existing_meds
        if new_meds_added:
            self.conflicts.append({
                'field': 'medications_new',
                'new_value': list(new_meds_added),
                'existing_value': list(existing_meds),
                'severity': ConflictSeverity.LOW.value,
                'reason': 'New medications detected',
                'recommendation': 'Update medication list if confirmed'
            })
    
    def get_summary(self) -> Dict:
        """Get conflict summary"""
        if not self.conflicts:
            return {
                'total': 0,
                'critical': 0,
                'high': 0,
                'medium': 0,
                'low': 0,
                'has_issues': False
            }
        
        critical_count = sum(1 for c in self.conflicts if c['severity'] == ConflictSeverity.CRITICAL.value)
        high_count = sum(1 for c in self.conflicts if c['severity'] == ConflictSeverity.HIGH.value)
        medium_count = sum(1 for c in self.conflicts if c['severity'] == ConflictSeverity.MEDIUM.value)
        low_count = sum(1 for c in self.conflicts if c['severity'] == ConflictSeverity.LOW.value)
        
        return {
            'total': len(self.conflicts),
            'critical': critical_count,
            'high': high_count,
            'medium': medium_count,
            'low': low_count,
            'has_issues': len(self.conflicts) > 0,
            'requires_review': critical_count > 0 or high_count > 0
        }


# Test
if __name__ == '__main__':
    detector = ConflictDetector()
    
    new_data = {
        'patient_name': 'John Doe',
        'diagnosis': 'FSGS',
        'egfr': 40.0,
        'upcr': 3.5,
        'medications': ['ACE Inhibitor', 'Statin']
    }
    
    existing = {
        'patient_name': 'John Doe',
        'diagnosis': 'CKD Stage 3b',
        'egfr': 45.0,
        'upcr': 3.5,
        'medications': ['ACE Inhibitor']
    }
    
    conflicts, has_critical = detector.detect_conflicts(new_data, existing)
    
    print("Detected Conflicts:")
    for c in conflicts:
        print(f"  - {c['field']}: {c['reason']} [Severity: {c['severity']}]")
    
    print("\nSummary:", detector.get_summary())
