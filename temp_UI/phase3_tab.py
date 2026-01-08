"""
Phase 3 Tab: RAG Error Detection & Validation Pipeline
PDF → GPT Call 1 (Extract) → RAG (Error Detection) → GPT Call 2 (Validate) → Database
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import json
from datetime import datetime
from rag_error_detector import RAGErrorDetector
from patient_database import PatientDatabase
from conflict_detector import ConflictDetector
from audit_logger import AuditLogger
import requests

class Phase3Tab:
    """Phase 3: RAG Error Detection & Validation Pipeline"""
    
    def __init__(self, parent, rag_lookup, patient_db=None, conflict_detector=None, audit_logger=None):
        self.parent = parent
        self.rag_lookup = rag_lookup
        self.patient_db = patient_db or PatientDatabase()
        self.conflict_detector = conflict_detector or ConflictDetector()
        self.audit_logger = audit_logger or AuditLogger()
        self.error_detector = RAGErrorDetector(self.patient_db, self.rag_lookup)
        
        # LLM config
        self.llm_endpoint = "http://localhost:8000/v1"  # Qwen/LM Studio
        
        # Current data
        self.extracted_data = {}
        self.validated_data = {}
        self.selected_pdf = None
        
        self.setup_ui()
    
    def setup_ui(self):
        """Create Phase 3 UI"""
        # Main container
        main_frame = ttk.Frame(self.parent)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title = ttk.Label(main_frame, text="Phase 3: RAG Error Detection & Validation Pipeline", 
                         font=('Arial', 14, 'bold'))
        title.pack(pady=10)
        
        # Step indicator
        steps_frame = ttk.Frame(main_frame)
        steps_frame.pack(fill=tk.X, pady=10)
        
        step_labels = [
            "1️⃣ Select PDF",
            "2️⃣ GPT Call 1 (Extract)",
            "3️⃣ RAG Error Check",
            "4️⃣ GPT Call 2 (Validate)",
            "5️⃣ Save to DB"
        ]
        
        for i, step in enumerate(step_labels):
            ttk.Label(steps_frame, text=step, font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
            if i < len(step_labels) - 1:
                ttk.Label(steps_frame, text="→", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        
        # Control buttons
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(button_frame, text="📄 Select PDF", command=self.select_pdf).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="▶️ Run Phase 3 Pipeline", command=self.run_pipeline).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="💾 Save to Database", command=self.save_to_db).pack(side=tk.LEFT, padx=5)
        
        # Status label
        self.status_label = ttk.Label(main_frame, text="Ready", foreground="blue")
        self.status_label.pack(pady=5)
        
        # Notebook for tabs
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Tab 1: Extracted Data
        self.extract_frame = ttk.Frame(notebook)
        notebook.add(self.extract_frame, text="Extracted Data (Step 2)")
        self.setup_extract_tab()
        
        # Tab 2: RAG Error Detection
        self.error_frame = ttk.Frame(notebook)
        notebook.add(self.error_frame, text="RAG Error Detection (Step 3)")
        self.setup_error_tab()
        
        # Tab 3: Validated Data
        self.validate_frame = ttk.Frame(notebook)
        notebook.add(self.validate_frame, text="Validated Data (Step 4)")
        self.setup_validate_tab()
        
        # Tab 4: Audit Log
        self.audit_frame = ttk.Frame(notebook)
        notebook.add(self.audit_frame, text="Audit Log")
        self.setup_audit_tab()
    
    def setup_extract_tab(self):
        """GPT Call 1 Extraction Results"""
        # Text area for extracted JSON
        text_frame = ttk.Frame(self.extract_frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        ttk.Label(text_frame, text="Extracted Data from PDF:").pack(anchor='w')
        
        scrollbar = ttk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.extract_text = tk.Text(text_frame, height=15, width=70, yscrollcommand=scrollbar.set)
        self.extract_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.extract_text.yview)
    
    def setup_error_tab(self):
        """RAG Error Detection Results"""
        error_frame = ttk.Frame(self.error_frame)
        error_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Summary
        self.error_summary_label = ttk.Label(error_frame, text="", font=('Arial', 11, 'bold'))
        self.error_summary_label.pack(anchor='w', pady=5)
        
        # Confidence
        self.confidence_label = ttk.Label(error_frame, text="", font=('Arial', 10))
        self.confidence_label.pack(anchor='w', pady=5)
        
        # Errors list
        ttk.Label(error_frame, text="Detected Errors:").pack(anchor='w')
        
        scrollbar = ttk.Scrollbar(error_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.error_text = tk.Text(error_frame, height=12, width=70, yscrollcommand=scrollbar.set)
        self.error_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.error_text.yview)
    
    def setup_validate_tab(self):
        """GPT Call 2 Validation Results"""
        text_frame = ttk.Frame(self.validate_frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        ttk.Label(text_frame, text="Validated & Corrected Data:").pack(anchor='w')
        
        scrollbar = ttk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.validate_text = tk.Text(text_frame, height=15, width=70, yscrollcommand=scrollbar.set)
        self.validate_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.validate_text.yview)
    
    def setup_audit_tab(self):
        """Audit Log"""
        text_frame = ttk.Frame(self.audit_frame)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        ttk.Label(text_frame, text="Action Log:").pack(anchor='w')
        
        scrollbar = ttk.Scrollbar(text_frame)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.audit_text = tk.Text(text_frame, height=15, width=70, yscrollcommand=scrollbar.set)
        self.audit_text.pack(fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.audit_text.yview)
    
    def select_pdf(self):
        """Select PDF file"""
        filename = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if filename:
            self.selected_pdf = filename
            self.update_status(f"Selected: {filename.split('/')[-1]}")
    
    def run_pipeline(self):
        """Run Phase 3 Pipeline"""
        if not self.selected_pdf:
            messagebox.showerror("Error", "Please select a PDF file first")
            return
        
        try:
            self.update_status("🔄 Step 2: Calling GPT1 for extraction...")
            self.parent.update()
            
            # Step 2: GPT Call 1 - Extract from PDF
            self.extracted_data = self.gpt_call_1_extract()
            self.display_extracted_data()
            
            self.update_status("🔄 Step 3: Running RAG Error Detection...")
            self.parent.update()
            
            # Step 3: RAG Error Detection
            error_result = self.error_detector.detect_errors(self.extracted_data)
            self.display_error_detection(error_result)
            
            self.update_status("🔄 Step 4: Calling GPT2 for validation...")
            self.parent.update()
            
            # Step 4: GPT Call 2 - Validate
            self.validated_data = self.gpt_call_2_validate(error_result['corrected_data'])
            self.display_validated_data()
            
            self.update_status("✅ Pipeline complete! Ready to save.")
            
            # Log the pipeline run
            self.audit_logger.log_rag_suggestion(
                extraction=self.extracted_data,
                errors_found=error_result['error_count'],
                confidence=error_result['confidence']
            )
            self.refresh_audit_log()
            
        except Exception as e:
            messagebox.showerror("Error", f"Pipeline failed: {str(e)}")
            self.update_status(f"❌ Error: {str(e)}")
    
    def gpt_call_1_extract(self):
        """GPT Call 1: Extract data from PDF"""
        # In real implementation, this would:
        # 1. Read PDF
        # 2. Send to Qwen/GPT via LM Studio
        # 3. Get structured JSON response
        
        # For now, return mock data
        return {
            'patient_name': 'John Doe',
            'dob': '1980-05-15',
            'mrn': 'MRN-12345',
            'egfr': 45.0,
            'upcr': 3.5,
            'creatinine': 1.8,
            'pth': 120,
            'diagnosis': 'CKD Stage 3b',
            'extraction_date': datetime.now().strftime('%Y-%m-%d')
        }
    
    def gpt_call_2_validate(self, corrected_data):
        """GPT Call 2: Validate and ensure data quality"""
        # In real implementation, this would:
        # 1. Take corrected data from RAG
        # 2. Send validation prompt to GPT
        # 3. Get final validated data
        
        # For now, return the corrected data as-is
        return corrected_data
    
    def display_extracted_data(self):
        """Display extracted data"""
        self.extract_text.delete(1.0, tk.END)
        self.extract_text.insert(tk.END, json.dumps(self.extracted_data, indent=2))
    
    def display_error_detection(self, error_result):
        """Display RAG error detection results"""
        self.error_summary_label.config(text=error_result['summary'])
        
        confidence_pct = error_result['confidence'] * 100
        color = 'green' if error_result['confidence'] > 0.8 else 'orange' if error_result['confidence'] > 0.5 else 'red'
        self.confidence_label.config(text=f"Data Quality Confidence: {confidence_pct:.1f}%", foreground=color)
        
        # Display errors
        self.error_text.delete(1.0, tk.END)
        if error_result['errors']:
            for error in error_result['errors']:
                text = f"[{error['severity']}] {error['type'].upper()}\n"
                text += f"  Field: {error['field']}\n"
                text += f"  Value: {error['value']}\n"
                text += f"  Suggestion: {error['suggestion']}\n"
                text += f"  Reason: {error['reason']}\n\n"
                self.error_text.insert(tk.END, text)
        else:
            self.error_text.insert(tk.END, "✅ No errors detected!\n")
    
    def display_validated_data(self):
        """Display validated data"""
        self.validate_text.delete(1.0, tk.END)
        self.validate_text.insert(tk.END, json.dumps(self.validated_data, indent=2))
    
    def refresh_audit_log(self):
        """Refresh audit log display"""
        self.audit_text.delete(1.0, tk.END)
        
        # Get latest entries from audit log
        try:
            with open('audit_log.json', 'r') as f:
                logs = json.load(f)
                recent = logs[-5:] if logs else []  # Show last 5
                
                for entry in recent:
                    text = f"[{entry['timestamp']}] {entry['action']}\n"
                    if 'details' in entry:
                        text += f"  {json.dumps(entry['details'], indent=2)}\n\n"
                    self.audit_text.insert(tk.END, text)
        except:
            self.audit_text.insert(tk.END, "No audit log found yet")
    
    def save_to_db(self):
        """Save validated data to database"""
        if not self.validated_data:
            messagebox.showerror("Error", "No validated data to save. Run pipeline first.")
            return
        
        try:
            # Add to patient database
            patient_id = self.patient_db.add_patient(self.validated_data)
            
            # Log the action
            self.audit_logger.log_patient_added(self.validated_data, patient_id)
            self.refresh_audit_log()
            
            self.update_status(f"✅ Patient saved with ID: {patient_id}")
            messagebox.showinfo("Success", f"Patient saved with ID: {patient_id}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save: {str(e)}")
            self.update_status(f"❌ Save failed: {str(e)}")
    
    def update_status(self, message):
        """Update status label"""
        self.status_label.config(text=message)
