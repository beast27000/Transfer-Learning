"""
Audit Logger Module
Logs all patient data decisions with reasoning and timestamps
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import os


class AuditLogger:
    """Log all decisions with audit trail for compliance"""
    
    def __init__(self, log_file: str = None):
        """Initialize audit logger"""
        if log_file is None:
            log_file = str(Path(__file__).parent / 'audit_log.json')
        
        self.log_file = log_file
        self._ensure_log_file()
    
    def _ensure_log_file(self):
        """Create log file if it doesn't exist"""
        if not os.path.exists(self.log_file):
            with open(self.log_file, 'w') as f:
                json.dump([], f, indent=2)
    
    def log_patient_lookup(self, patient_name: str, found: bool, confidence: float, 
                          patient_id: Optional[int] = None):
        """Log patient lookup action"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'action': 'patient_lookup',
            'patient_name': patient_name,
            'found': found,
            'confidence': confidence,
            'patient_id': patient_id,
            'status': 'success'
        }
        self._write_log(entry)
    
    def log_patient_added(self, patient_data: Dict, patient_id: int):
        """Log new patient addition"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'action': 'patient_added',
            'patient_id': patient_id,
            'patient_name': patient_data.get('patient_name'),
            'data': {
                'diagnosis': patient_data.get('diagnosis'),
                'egfr': patient_data.get('egfr'),
                'upcr': patient_data.get('upcr')
            },
            'status': 'success'
        }
        self._write_log(entry)
    
    def log_patient_updated(self, patient_id: int, old_data: Dict, new_data: Dict, 
                           reason: str = ""):
        """Log patient update"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'action': 'patient_updated',
            'patient_id': patient_id,
            'reason': reason,
            'old_values': old_data,
            'new_values': new_data,
            'status': 'success'
        }
        self._write_log(entry)
    
    def log_conflicts_detected(self, patient_id: int, patient_name: str, 
                              conflicts: list, severity_summary: Dict):
        """Log conflict detection"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'action': 'conflicts_detected',
            'patient_id': patient_id,
            'patient_name': patient_name,
            'conflict_count': severity_summary.get('total', 0),
            'critical_conflicts': severity_summary.get('critical', 0),
            'requires_review': severity_summary.get('requires_review', False),
            'conflicts': conflicts,
            'status': 'flagged_for_review'
        }
        self._write_log(entry)
    
    def log_conflict_resolved(self, patient_id: int, conflict_id: str, 
                             resolution: str, approved_by: str = ""):
        """Log conflict resolution"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'action': 'conflict_resolved',
            'patient_id': patient_id,
            'conflict_id': conflict_id,
            'resolution': resolution,
            'approved_by': approved_by,
            'status': 'resolved'
        }
        self._write_log(entry)
    
    def log_rag_suggestion(self, patient_name: str, similar_records: list, 
                          suggested_diagnosis: str, confidence: float):
        """Log RAG diagnosis suggestion"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'action': 'rag_suggestion',
            'patient_name': patient_name,
            'similar_patients': len(similar_records),
            'suggested_diagnosis': suggested_diagnosis,
            'confidence': confidence,
            'similar_diagnoses': [r.get('diagnosis') for r in similar_records],
            'status': 'suggestion_made'
        }
        self._write_log(entry)
    
    def log_error(self, error_type: str, error_message: str, context: Dict = None):
        """Log error for debugging"""
        entry = {
            'timestamp': datetime.now().isoformat(),
            'action': 'error',
            'error_type': error_type,
            'error_message': error_message,
            'context': context or {},
            'status': 'error'
        }
        self._write_log(entry)
    
    def _write_log(self, entry: Dict):
        """Write entry to log file"""
        try:
            with open(self.log_file, 'r') as f:
                logs = json.load(f)
            
            logs.append(entry)
            
            with open(self.log_file, 'w') as f:
                json.dump(logs, f, indent=2)
            
            print(f"[AUDIT] {entry['action']}: {entry.get('status', 'recorded')}")
        
        except Exception as e:
            print(f"[ERROR] Failed to write audit log: {e}")
    
    def get_patient_history(self, patient_id: int) -> list:
        """Get all audit entries for a patient"""
        try:
            with open(self.log_file, 'r') as f:
                logs = json.load(f)
            
            patient_logs = [log for log in logs if log.get('patient_id') == patient_id]
            return patient_logs
        
        except:
            return []
    
    def get_recent_entries(self, limit: int = 20) -> list:
        """Get recent audit log entries"""
        try:
            with open(self.log_file, 'r') as f:
                logs = json.load(f)
            
            return logs[-limit:]
        
        except:
            return []
    
    def export_report(self, output_file: str = None) -> str:
        """Export audit log as readable report"""
        if output_file is None:
            output_file = str(Path(__file__).parent / 'audit_report.txt')
        
        try:
            with open(self.log_file, 'r') as f:
                logs = json.load(f)
            
            report = f"AUDIT LOG REPORT\n"
            report += f"Generated: {datetime.now().isoformat()}\n"
            report += f"Total Entries: {len(logs)}\n"
            report += "=" * 80 + "\n\n"
            
            # Group by action
            actions = {}
            for log in logs:
                action = log.get('action')
                actions[action] = actions.get(action, 0) + 1
            
            report += "SUMMARY BY ACTION:\n"
            for action, count in sorted(actions.items()):
                report += f"  {action}: {count}\n"
            
            report += "\n" + "=" * 80 + "\n"
            report += "RECENT ENTRIES:\n\n"
            
            for log in logs[-10:]:
                report += f"[{log.get('timestamp')}] {log.get('action')}\n"
                report += f"  Status: {log.get('status')}\n"
                if log.get('patient_name'):
                    report += f"  Patient: {log.get('patient_name')}\n"
                report += "\n"
            
            with open(output_file, 'w') as f:
                f.write(report)
            
            print(f"[AUDIT] Report exported to {output_file}")
            return output_file
        
        except Exception as e:
            print(f"[ERROR] Failed to export report: {e}")
            return ""


# Test
if __name__ == '__main__':
    logger = AuditLogger()
    
    # Log lookup
    logger.log_patient_lookup('John Doe', found=False, confidence=0.0)
    
    # Log addition
    logger.log_patient_added({
        'patient_name': 'John Doe',
        'diagnosis': 'CKD Stage 3b',
        'egfr': 45.0
    }, patient_id=1)
    
    # Log conflicts
    logger.log_conflicts_detected(
        patient_id=1,
        patient_name='John Doe',
        conflicts=[],
        severity_summary={'total': 2, 'critical': 1}
    )
    
    # Export report
    logger.export_report()
    
    print("\nRecent entries:")
    for entry in logger.get_recent_entries(3):
        print(f"  - {entry['timestamp']}: {entry['action']}")
