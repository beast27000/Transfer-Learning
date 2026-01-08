"""
Phase 3: RAG Error Detection & Correction
Validates extraction for: spelling errors, date formats, patient info inconsistencies, diagnosis issues
"""

import json
from difflib import SequenceMatcher
from datetime import datetime

class RAGErrorDetector:
    """Detects and corrects extraction errors using RAG database as reference"""
    
    def __init__(self, patient_db, rag_lookup):
        """
        Args:
            patient_db: PatientDatabase instance
            rag_lookup: RAGSyntheticLookup instance with 10k records
        """
        self.patient_db = patient_db
        self.rag_lookup = rag_lookup
        self.errors_found = []
        
    def detect_errors(self, extracted_data):
        """
        Detect all types of extraction errors
        
        Args:
            extracted_data (dict): Data from GPT Call 1 extraction
            
        Returns:
            dict: {
                'has_errors': bool,
                'errors': [
                    {'type': 'spelling', 'field': 'patient_name', 'value': 'Jhn', 'suggestion': 'John'},
                    {'type': 'date_format', 'field': 'dob', 'value': '1990/01/15', 'suggestion': '1990-01-15'},
                    ...
                ],
                'corrected_data': dict (auto-corrected),
                'confidence': float (0-1)
            }
        """
        self.errors_found = []
        corrected = extracted_data.copy()
        
        # 1. Check spelling errors in patient name
        self._check_spelling_errors(extracted_data, corrected)
        
        # 2. Check date format consistency
        self._check_date_formats(extracted_data, corrected)
        
        # 3. Check patient info consistency (against DB)
        self._check_patient_info_consistency(extracted_data, corrected)
        
        # 4. Check diagnosis validity (against RAG database)
        self._check_diagnosis_validity(extracted_data, corrected)
        
        # 5. Check lab value ranges (sanity check)
        self._check_lab_value_ranges(extracted_data, corrected)
        
        # Calculate confidence score
        confidence = self._calculate_confidence()
        
        return {
            'has_errors': len(self.errors_found) > 0,
            'error_count': len(self.errors_found),
            'errors': self.errors_found,
            'corrected_data': corrected,
            'confidence': confidence,
            'summary': self._generate_summary()
        }
    
    def _check_spelling_errors(self, original, corrected):
        """Check for spelling errors in patient name"""
        if 'patient_name' not in original:
            return
            
        name = original['patient_name']
        
        # Check against existing patients in database
        found, existing_patient, match_score = self.patient_db.find_patient(name, None)
        
        if found and match_score < 1.0:  # Found similar but not exact
            suggestion = existing_patient['patient_name']
            self.errors_found.append({
                'type': 'spelling',
                'severity': 'HIGH',
                'field': 'patient_name',
                'value': name,
                'suggestion': suggestion,
                'confidence': match_score,
                'reason': f'Similar patient "{suggestion}" found in database'
            })
            corrected['patient_name'] = suggestion
    
    def _check_date_formats(self, original, corrected):
        """Check date format consistency (DOB, extraction_date, etc.)"""
        date_fields = ['dob', 'extraction_date', 'visit_date']
        expected_format = '%Y-%m-%d'
        
        for field in date_fields:
            if field not in original:
                continue
                
            value = original[field]
            if not value:
                continue
            
            # Try to parse and detect format issues
            parsed_date, format_used = self._parse_flexible_date(value)
            
            if parsed_date is None:
                self.errors_found.append({
                    'type': 'date_format',
                    'severity': 'HIGH',
                    'field': field,
                    'value': value,
                    'suggestion': 'Invalid date format',
                    'reason': 'Could not parse date'
                })
            elif format_used != expected_format:
                corrected_value = parsed_date.strftime(expected_format)
                self.errors_found.append({
                    'type': 'date_format',
                    'severity': 'MEDIUM',
                    'field': field,
                    'value': value,
                    'suggestion': corrected_value,
                    'reason': f'Converted from {format_used} to {expected_format}'
                })
                corrected[field] = corrected_value
    
    def _check_patient_info_consistency(self, original, corrected):
        """Check patient info (name, DOB, MRN) consistency against DB"""
        name = original.get('patient_name')
        dob = original.get('dob')
        mrn = original.get('mrn')
        
        if not name:
            return
        
        # Check if patient exists
        found, patient, confidence = self.patient_db.find_patient(name, dob)
        
        if found:
            # Check for DOB mismatch
            if dob and patient.get('dob') and dob != patient['dob']:
                self.errors_found.append({
                    'type': 'patient_info',
                    'severity': 'CRITICAL',
                    'field': 'dob',
                    'value': dob,
                    'suggestion': patient['dob'],
                    'reason': 'DOB mismatch with existing patient record'
                })
                corrected['dob'] = patient['dob']
            
            # Check for MRN mismatch
            if mrn and patient.get('mrn') and mrn != patient['mrn']:
                self.errors_found.append({
                    'type': 'patient_info',
                    'severity': 'CRITICAL',
                    'field': 'mrn',
                    'value': mrn,
                    'suggestion': patient['mrn'],
                    'reason': 'MRN mismatch with existing patient record'
                })
                corrected['mrn'] = patient['mrn']
    
    def _check_diagnosis_validity(self, original, corrected):
        """Check diagnosis against RAG database"""
        diagnosis = original.get('diagnosis')
        if not diagnosis:
            return
        
        # Get similar patients from RAG
        query_features = self._extract_features(original)
        similar_patients = self.rag_lookup.retrieve_similar(query_features, k=5)
        
        if similar_patients:
            # Check if diagnosis exists in similar cases
            diagnoses_in_db = [p['diagnosis'] for p in similar_patients]
            
            # Fuzzy match diagnosis
            best_match = None
            best_score = 0.0
            
            for db_diagnosis in diagnoses_in_db:
                score = SequenceMatcher(None, diagnosis.lower(), db_diagnosis.lower()).ratio()
                if score > best_score:
                    best_score = score
                    best_match = db_diagnosis
            
            if best_score < 0.95:  # Not exact match
                self.errors_found.append({
                    'type': 'diagnosis',
                    'severity': 'MEDIUM',
                    'field': 'diagnosis',
                    'value': diagnosis,
                    'suggestion': best_match if best_match else 'Check against RAG database',
                    'confidence': best_score,
                    'reason': f'Possible spelling error or unusual diagnosis'
                })
                if best_match and best_score > 0.8:
                    corrected['diagnosis'] = best_match
    
    def _check_lab_value_ranges(self, original, corrected):
        """Sanity check for lab values"""
        lab_ranges = {
            'egfr': {'min': 0, 'max': 150, 'unit': 'mL/min/1.73m²'},
            'creatinine': {'min': 0.5, 'max': 15, 'unit': 'mg/dL'},
            'upcr': {'min': 0, 'max': 20, 'unit': 'g/g'},
            'pth': {'min': 5, 'max': 500, 'unit': 'pg/mL'},
        }
        
        for field, range_info in lab_ranges.items():
            if field not in original:
                continue
            
            try:
                value = float(original[field])
                if value < range_info['min'] or value > range_info['max']:
                    self.errors_found.append({
                        'type': 'lab_value',
                        'severity': 'HIGH',
                        'field': field,
                        'value': value,
                        'suggestion': f"Valid range: {range_info['min']}-{range_info['max']} {range_info['unit']}",
                        'reason': 'Value outside normal clinical range'
                    })
            except (ValueError, TypeError):
                self.errors_found.append({
                    'type': 'lab_value',
                    'severity': 'HIGH',
                    'field': field,
                    'value': original[field],
                    'suggestion': 'Must be numeric',
                    'reason': 'Invalid data type for lab value'
                })
    
    def _extract_features(self, data):
        """Extract features for RAG query"""
        return {
            'egfr': float(data.get('egfr', 50)),
            'upcr': float(data.get('upcr', 1.0)),
            'creatinine': float(data.get('creatinine', 1.2)),
            'pth': float(data.get('pth', 80)),
        }
    
    def _parse_flexible_date(self, date_string):
        """Try to parse date with multiple formats"""
        formats = ['%Y-%m-%d', '%Y/%m/%d', '%m/%d/%Y', '%d/%m/%Y', '%m-%d-%Y']
        
        for fmt in formats:
            try:
                parsed = datetime.strptime(date_string, fmt)
                return parsed, fmt
            except ValueError:
                continue
        
        return None, None
    
    def _calculate_confidence(self):
        """Calculate overall data quality confidence (0-1)"""
        if not self.errors_found:
            return 1.0
        
        # Count by severity
        critical_count = len([e for e in self.errors_found if e['severity'] == 'CRITICAL'])
        high_count = len([e for e in self.errors_found if e['severity'] == 'HIGH'])
        medium_count = len([e for e in self.errors_found if e['severity'] == 'MEDIUM'])
        
        # Penalize confidence
        penalty = (critical_count * 0.3) + (high_count * 0.15) + (medium_count * 0.05)
        return max(0.0, 1.0 - penalty)
    
    def _generate_summary(self):
        """Generate human-readable error summary"""
        if not self.errors_found:
            return "✅ No errors detected - Data extraction is clean"
        
        by_type = {}
        for error in self.errors_found:
            error_type = error['type']
            by_type[error_type] = by_type.get(error_type, 0) + 1
        
        summary_parts = []
        for error_type, count in by_type.items():
            summary_parts.append(f"{count} {error_type.replace('_', ' ')} error(s)")
        
        return f"⚠️ Found: {', '.join(summary_parts)}"
