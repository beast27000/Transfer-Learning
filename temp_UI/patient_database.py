"""
Patient Database Module
Manages patient lookup, storage, and retrieval
"""

import sqlite3
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional, List
from difflib import SequenceMatcher


class PatientDatabase:
    """Manage patient records and lookups"""
    
    def __init__(self, db_path: str = None):
        """Initialize patient database"""
        if db_path is None:
            db_path = str(Path(__file__).parent / 'patients.db')
        
        self.db_path = db_path
        self.init_db()
    
    def init_db(self):
        """Initialize database schema"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create patients table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT NOT NULL,
                dob TEXT,
                mrn TEXT,
                diagnosis TEXT,
                egfr REAL,
                upcr REAL,
                creatinine REAL,
                pth REAL,
                medications TEXT,
                last_visit TEXT,
                created_at TEXT,
                updated_at TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def find_patient(self, patient_name: str, dob: str = None) -> Tuple[bool, Optional[Dict], float]:
        """
        Find patient by name and optionally DOB
        
        Returns:
            (found, patient_record, confidence_score)
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Exact match first
        cursor.execute(
            'SELECT * FROM patients WHERE patient_name = ? LIMIT 1',
            (patient_name,)
        )
        row = cursor.fetchone()
        
        if row:
            patient = self._row_to_dict(row, cursor.description)
            conn.close()
            return True, patient, 1.0  # Exact match = 100% confidence
        
        # Fuzzy match if no exact match
        cursor.execute('SELECT * FROM patients')
        rows = cursor.fetchall()
        
        best_match = None
        best_confidence = 0.0
        
        for row in rows:
            patient_dict = self._row_to_dict(row, cursor.description)
            similarity = SequenceMatcher(None, patient_name.lower(), 
                                       patient_dict['patient_name'].lower()).ratio()
            
            if similarity > best_confidence and similarity > 0.8:
                best_match = patient_dict
                best_confidence = similarity
        
        conn.close()
        
        if best_match:
            return True, best_match, best_confidence
        
        return False, None, 0.0
    
    def add_patient(self, patient_data: Dict) -> int:
        """
        Add new patient to database
        
        Returns:
            patient_id
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        now = datetime.now().isoformat()
        
        cursor.execute('''
            INSERT INTO patients 
            (patient_name, dob, mrn, diagnosis, egfr, upcr, creatinine, pth, medications, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            patient_data.get('patient_name'),
            patient_data.get('dob'),
            patient_data.get('mrn'),
            patient_data.get('diagnosis'),
            patient_data.get('egfr'),
            patient_data.get('upcr'),
            patient_data.get('creatinine'),
            patient_data.get('pth'),
            json.dumps(patient_data.get('medications', [])),
            now,
            now
        ))
        
        patient_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        print(f"[DB] Added new patient: {patient_data.get('patient_name')} (ID: {patient_id})")
        return patient_id
    
    def update_patient(self, patient_id: int, patient_data: Dict) -> bool:
        """Update existing patient record"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        now = datetime.now().isoformat()
        
        cursor.execute('''
            UPDATE patients 
            SET diagnosis = ?, egfr = ?, upcr = ?, creatinine = ?, pth = ?, 
                medications = ?, last_visit = ?, updated_at = ?
            WHERE id = ?
        ''', (
            patient_data.get('diagnosis'),
            patient_data.get('egfr'),
            patient_data.get('upcr'),
            patient_data.get('creatinine'),
            patient_data.get('pth'),
            json.dumps(patient_data.get('medications', [])),
            now,
            now,
            patient_id
        ))
        
        conn.commit()
        success = cursor.rowcount > 0
        conn.close()
        
        if success:
            print(f"[DB] Updated patient ID: {patient_id}")
        
        return success
    
    def get_patient(self, patient_id: int) -> Optional[Dict]:
        """Get patient by ID"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM patients WHERE id = ?', (patient_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return self._row_to_dict(row, cursor.description)
        return None
    
    def list_all_patients(self) -> List[Dict]:
        """Get all patients"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM patients')
        rows = cursor.fetchall()
        conn.close()
        
        return [self._row_to_dict(row, cursor.description) for row in rows]
    
    def _row_to_dict(self, row, description) -> Dict:
        """Convert database row to dictionary"""
        d = {}
        for i, col in enumerate(description):
            col_name = col[0]
            value = row[i]
            
            # Parse JSON fields
            if col_name == 'medications' and value:
                try:
                    value = json.loads(value)
                except:
                    value = []
            
            d[col_name] = value
        
        return d


# Test
if __name__ == '__main__':
    db = PatientDatabase()
    
    # Add test patient
    test_patient = {
        'patient_name': 'John Doe',
        'dob': '1985-05-15',
        'diagnosis': 'CKD Stage 3b',
        'egfr': 45.0,
        'upcr': 3.5,
        'medications': ['ACE Inhibitor', 'Statin']
    }
    
    patient_id = db.add_patient(test_patient)
    print(f"Added patient with ID: {patient_id}")
    
    # Look up patient
    found, patient, confidence = db.find_patient('John Doe')
    print(f"Found: {found}, Confidence: {confidence:.1%}")
    print(json.dumps(patient, indent=2, default=str))
