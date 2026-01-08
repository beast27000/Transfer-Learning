"""
Transfer Learning Tab for Tkinter UI
Allows testing RAG model with PDF uploads and Call 1/Call 2 comparison
Now integrated with patient database, conflict detection, and audit logging
"""

import tkinter as tk
from tkinter import ttk, filedialog, scrolledtext, messagebox
import json
import threading
from pathlib import Path
import sys

# Add synthetic_data_creator to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'synthetic_data_creator'))

from rag_synthetic_lookup import SyntheticRAG
from rag_integration import RAGPipeline, create_call2_prompt_with_rag
from patient_database import PatientDatabase
from conflict_detector import ConflictDetector
from audit_logger import AuditLogger


class TransferLearningTab:
    """UI Tab for Transfer Learning RAG Testing"""
    
    def __init__(self, parent_notebook):
        """
        Initialize Transfer Learning Tab
        
        Args:
            parent_notebook: ttk.Notebook parent
        """
        self.notebook = parent_notebook
        self.frame = ttk.Frame(parent_notebook)
        parent_notebook.add(self.frame, text="Transfer Learning RAG")
        
        self.rag_pipeline = None
        self.current_pdf_path = None
        self.call1_output = None
        self.rag_ready = False  # Flag to track RAG initialization
        
        # Initialize new modules
        self.patient_db = PatientDatabase()
        self.conflict_detector = ConflictDetector()
        self.audit_logger = AuditLogger()
        self.existing_patient = None  # Track if patient was found in database
        self.patient_id = None  # Track patient ID from database
        self.conflicts = []  # Track detected conflicts
        
        self.setup_ui()
        self.initialize_rag()
    
    def setup_ui(self):
        """Setup UI components"""
        
        # Main container
        main_container = ttk.PanedWindow(self.frame, orient=tk.HORIZONTAL)
        main_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left panel: Input & Controls
        left_panel = ttk.Frame(main_container)
        main_container.add(left_panel, weight=1)
        
        # Right panel: Results
        right_panel = ttk.Frame(main_container)
        main_container.add(right_panel, weight=2)
        
        # ===== LEFT PANEL =====
        self.setup_left_panel(left_panel)
        
        # ===== RIGHT PANEL =====
        self.setup_right_panel(right_panel)
    
    def setup_left_panel(self, parent):
        """Setup left control panel"""
        
        # Title
        title = ttk.Label(parent, text="Transfer Learning RAG Tester", font=("Arial", 12, "bold"))
        title.pack(pady=10)
        
        # PDF Selection
        pdf_frame = ttk.LabelFrame(parent, text="1. Select Test PDF", padding=10)
        pdf_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.pdf_label = ttk.Label(pdf_frame, text="No PDF selected", foreground="gray")
        self.pdf_label.pack(fill=tk.X, pady=5)
        
        browse_btn = ttk.Button(pdf_frame, text="Browse Test PDFs", command=self.browse_pdf)
        browse_btn.pack(fill=tk.X)
        
        # RAG Settings
        rag_frame = ttk.LabelFrame(parent, text="2. RAG Settings", padding=10)
        rag_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.rag_enabled = tk.BooleanVar(value=True)
        rag_check = ttk.Checkbutton(rag_frame, text="Enable RAG", variable=self.rag_enabled)
        rag_check.pack(anchor=tk.W)
        
        ttk.Label(rag_frame, text="Similar Records:").pack(anchor=tk.W, pady=(10, 0))
        self.k_var = tk.IntVar(value=3)
        k_spinbox = ttk.Spinbox(rag_frame, from_=1, to=10, textvariable=self.k_var, width=5)
        k_spinbox.pack(anchor=tk.W)
        
        # Extraction Controls
        extract_frame = ttk.LabelFrame(parent, text="3. Extract & Test", padding=10)
        extract_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.extract_btn = ttk.Button(extract_frame, text="Step 1: Simulate Call 1", command=self.simulate_call1, state=tk.DISABLED)
        self.extract_btn.pack(fill=tk.X, pady=3)
        
        self.rag_btn = ttk.Button(extract_frame, text="Step 2: Retrieve RAG Context", command=self.retrieve_rag_context, state=tk.DISABLED)
        self.rag_btn.pack(fill=tk.X, pady=3)
        
        self.call2_btn = ttk.Button(extract_frame, text="Step 3: Generate Call 2 Prompt", command=self.generate_call2_prompt, state=tk.DISABLED)
        self.call2_btn.pack(fill=tk.X, pady=3)
        
        # Database Actions
        db_frame = ttk.LabelFrame(parent, text="4. Database Action", padding=10)
        db_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.db_btn = ttk.Button(db_frame, text="Add/Update Patient in DB", command=self.add_patient_action, state=tk.DISABLED)
        self.db_btn.pack(fill=tk.X, pady=3)
        status_frame = ttk.LabelFrame(parent, text="Status", padding=10)
        status_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.status_text = ttk.Label(status_frame, text="Ready", foreground="blue", wraplength=200)
        self.status_text.pack(fill=tk.X, pady=5)
        
        # Retry button (hidden until error occurs)
        self.retry_btn = ttk.Button(status_frame, text="🔄 Retry RAG Initialization", command=self.initialize_rag, state=tk.DISABLED)
        self.retry_btn.pack(fill=tk.X, pady=3)
    
    def setup_right_panel(self, parent):
        """Setup right results panel with tabs"""
        
        # Tabbed results
        results_notebook = ttk.Notebook(parent)
        results_notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Tab 1: Call 1 Output
        call1_frame = ttk.Frame(results_notebook)
        results_notebook.add(call1_frame, text="Call 1 Output")
        
        ttk.Label(call1_frame, text="Partial Extraction (with missing fields):", font=("Arial", 9, "bold")).pack(anchor=tk.NW, padx=5, pady=5)
        self.call1_text = scrolledtext.ScrolledText(call1_frame, height=15, width=60, font=("Courier", 9))
        self.call1_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Tab 2: RAG Context
        rag_frame = ttk.Frame(results_notebook)
        results_notebook.add(rag_frame, text="RAG Similar Records")
        
        ttk.Label(rag_frame, text="Retrieved Similar Patients:", font=("Arial", 9, "bold")).pack(anchor=tk.NW, padx=5, pady=5)
        self.rag_text = scrolledtext.ScrolledText(rag_frame, height=15, width=60, font=("Courier", 9))
        self.rag_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Tab 3: Call 2 Prompt
        call2_frame = ttk.Frame(results_notebook)
        results_notebook.add(call2_frame, text="Call 2 Enhanced Prompt")
        
        ttk.Label(call2_frame, text="Enhanced Prompt (with RAG context):", font=("Arial", 9, "bold")).pack(anchor=tk.NW, padx=5, pady=5)
        self.call2_text = scrolledtext.ScrolledText(call2_frame, height=15, width=60, font=("Courier", 9))
        self.call2_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        copy_btn = ttk.Button(call2_frame, text="Copy Prompt", command=self.copy_to_clipboard)
        copy_btn.pack(pady=5)
    
    def initialize_rag(self):
        """Initialize RAG in background"""
        # Disable retry button while initializing
        self.retry_btn.config(state=tk.DISABLED)
        
        def init():
            try:
                print("[DEBUG] Starting RAG initialization...")
                self.update_status("Initializing RAG (loading 10k records)...", "blue")
                
                # Try to load RAG
                print("[DEBUG] Creating RAGPipeline...")
                self.rag_pipeline = RAGPipeline(enable_rag=True)
                
                self.rag_ready = True  # Mark RAG as ready
                print("[DEBUG] RAG initialization complete!")
                self.update_status("✅ RAG Ready! Select a PDF to test.", "green")
            except Exception as e:
                print(f"[ERROR] RAG initialization failed: {str(e)}")
                import traceback
                traceback.print_exc()
                self.rag_ready = False
                self.rag_pipeline = None
                error_msg = f"RAG Error: {str(e)[:100]}"
                self.update_status(f"❌ {error_msg}", "red")
                # Enable retry button on error
                self.retry_btn.config(state=tk.NORMAL)
                messagebox.showerror("RAG Initialization Failed", f"Error: {str(e)}\n\nCheck the console for details.")
        
        thread = threading.Thread(target=init, daemon=True)
        thread.start()
        
        # Also allow manual retry
        print("[INFO] RAG initialization started in background...")
    
    def browse_pdf(self):
        """Browse and select a test PDF"""
        pdf_dir = Path('C:/Transfer Learning/synthetic_data_creator/test_pdfs')
        
        if not pdf_dir.exists():
            messagebox.showerror("Error", "test_pdfs folder not found!")
            return
        
        file_path = filedialog.askopenfilename(
            initialdir=str(pdf_dir),
            filetypes=[("PDF files", "*.pdf"), ("All files", "*.*")],
            title="Select Test PDF"
        )
        
        if file_path:
            self.current_pdf_path = file_path
            filename = Path(file_path).name
            self.pdf_label.config(text=filename, foreground="black")
            self.update_status(f"Selected: {filename}", "green")
            
            # Enable Call 1 button
            self.extract_btn.config(state=tk.NORMAL)
    
    def simulate_call1(self):
        """Simulate Call 1 extraction (partial JSON with missing diagnosis)"""
        
        if not self.current_pdf_path:
            messagebox.showwarning("Warning", "Please select a PDF first!")
            return
        
        if not self.rag_ready:
            messagebox.showwarning("Warning", "RAG is still initializing... Please wait a moment and try again.")
            return
        
        self.update_status("Step 1: Simulating Call 1 extraction...", "blue")
        
        # For now, simulate with partial data
        # In real implementation, this would call the actual extraction
        self.call1_output = {
            'patient_name': 'Test Patient',
            'diagnosis': None,  # Missing - what RAG will help with
            'date': '01/15/2025',
            'egfr': 45.0,
            'upcr': 3.5,
            'creatinine': 1.8,
            'pth': 120,
            'proteinuria': 3.5,
            'medication_list': ['ACE Inhibitor'],
            'notes': 'Patient presents with proteinuria and reduced renal function'
        }
        
        # STEP 1A: Check if patient already exists in database
        patient_name = self.call1_output.get('patient_name')
        found, existing_patient, confidence = self.patient_db.find_patient(patient_name)
        
        # Log the lookup
        self.audit_logger.log_patient_lookup(patient_name, found, confidence)
        
        # Display Call 1 output with patient lookup result
        self.call1_text.delete(1.0, tk.END)
        
        display_text = "=== CALL 1 OUTPUT ===\n\n"
        display_text += json.dumps(self.call1_output, indent=2)
        display_text += "\n\n=== PATIENT DATABASE CHECK ===\n"
        
        if found:
            display_text += f"✅ Patient FOUND in database (Confidence: {confidence:.1%})\n"
            display_text += f"   Patient ID: {existing_patient.get('id')}\n"
            display_text += f"   Existing Diagnosis: {existing_patient.get('diagnosis')}\n"
            display_text += f"   Existing eGFR: {existing_patient.get('egfr')}\n"
            display_text += f"   Last Visit: {existing_patient.get('updated_at', 'Unknown')}\n"
            
            # Store for later
            self.existing_patient = existing_patient
            self.patient_id = existing_patient.get('id')
            
            # STEP 1B: Check for conflicts
            display_text += "\n=== CONFLICT DETECTION ===\n"
            self.conflicts, has_critical = self.conflict_detector.detect_conflicts(
                self.call1_output, existing_patient
            )
            
            conflict_summary = self.conflict_detector.get_summary()
            
            if self.conflicts:
                display_text += f"⚠️  {conflict_summary['total']} conflict(s) detected:\n\n"
                
                for conflict in self.conflicts:
                    severity_icon = "🔴" if conflict['severity'] == 'critical' else "🟠" if conflict['severity'] == 'high' else "🟡"
                    display_text += f"{severity_icon} {conflict['field']}\n"
                    display_text += f"   New: {conflict.get('new_value')}\n"
                    display_text += f"   Existing: {conflict.get('existing_value')}\n"
                    display_text += f"   Reason: {conflict.get('reason')}\n"
                    display_text += f"   Recommendation: {conflict.get('recommendation')}\n\n"
                
                # Log conflicts
                self.audit_logger.log_conflicts_detected(
                    self.patient_id, patient_name, self.conflicts, conflict_summary
                )
            else:
                display_text += "✅ No conflicts detected\n"
        else:
            display_text += f"ℹ️  Patient NOT found in database\n"
            display_text += f"   This appears to be a NEW patient\n"
            display_text += f"   Will use RAG for diagnosis suggestion\n"
            self.existing_patient = None
            self.patient_id = None
        
        self.call1_text.insert(1.0, display_text)
        
        self.update_status("✅ Call 1 complete. Patient lookup & conflict check done.", "green")
        self.rag_btn.config(state=tk.NORMAL)
    
    def retrieve_rag_context(self):
        """Retrieve similar records from RAG"""
        
        if not self.call1_output:
            messagebox.showwarning("Warning", "Run Step 1 (Call 1) first!")
            return
        
        if not self.rag_ready:
            messagebox.showwarning("Warning", "RAG is still initializing... Please wait a moment and try again.")
            return
        
        if not self.rag_pipeline:
            messagebox.showerror("Error", "RAG initialization failed. Check logs.")
            return
        
        # If patient exists and has conflicts, ask for action
        if self.existing_patient and self.conflicts:
            msg = f"Patient exists with {len(self.conflicts)} conflict(s).\n\nUse RAG to suggest resolution?"
            if messagebox.askyesno("Patient Exists", msg):
                self.update_status("Step 2: Retrieving similar patients for conflict resolution...", "blue")
            else:
                self.update_status("⚠️  Skipped RAG. Conflicts must be reviewed manually.", "orange")
                return
        else:
            self.update_status("Step 2: Retrieving similar patients...", "blue")
        
        k = self.k_var.get()
        similar_records, context = self.rag_pipeline.rag.retrieve_and_format(self.call1_output, k=k)
        
        # Display similar records
        self.rag_text.delete(1.0, tk.END)
        
        display_text = f"Retrieved {len(similar_records)} Similar Patients:\n"
        display_text += "="*60 + "\n\n"
        
        display_text += "⚠️  PURPOSE: Use these similar cases as reference\n"
        
        if self.existing_patient:
            display_text += "   - Patient exists: Verify diagnosis matches\n"
            display_text += "   - Compare lab values to check for updates\n"
        else:
            display_text += "   - Patient is NEW: Suggest likely diagnosis\n"
            display_text += "   - Consider these similar cases for inference\n"
        
        display_text += "\n" + "="*60 + "\n\n"
        
        for i, record in enumerate(similar_records, 1):
            display_text += f"Record {i} (Similarity: {record.similarity_score:.1%})\n"
            display_text += f"  Patient: {record.patient_name}\n"
            display_text += f"  Diagnosis: {record.diagnosis}\n"
            display_text += f"  eGFR: {record.lab_values['egfr']}\n"
            display_text += f"  UPCR: {record.lab_values['upcr']}\n"
            display_text += f"  Medications: {', '.join(record.medications[:2])}\n"
            display_text += "\n"
        
        self.rag_text.insert(1.0, display_text)
        
        # Log RAG suggestion - convert SimilarRecord objects to dicts
        similar_records_dicts = [
            {
                'patient_name': r.patient_name,
                'diagnosis': r.diagnosis,
                'similarity_score': r.similarity_score
            }
            for r in similar_records
        ]
        diagnoses = [r.diagnosis for r in similar_records]
        self.audit_logger.log_rag_suggestion(
            self.call1_output.get('patient_name'),
            similar_records_dicts,
            diagnoses[0] if diagnoses else "Unknown",
            float(similar_records[0].similarity_score) if similar_records else 0.0
        )
        
        self.update_status(f"✅ Retrieved {len(similar_records)} similar patients.", "green")
        self.call2_btn.config(state=tk.NORMAL)
    
    def generate_call2_prompt(self):
        """Generate enhanced Call 2 prompt with RAG context"""
        
        if not self.call1_output:
            messagebox.showwarning("Warning", "Run Step 1 (Call 1) first!")
            return
        
        if not self.rag_ready:
            messagebox.showwarning("Warning", "RAG is still initializing... Please wait a moment and try again.")
            return
        
        if not self.rag_pipeline:
            messagebox.showerror("Error", "RAG initialization failed. Check logs.")
            return
        
        self.update_status("Step 3: Generating enhanced prompt with decision guidance...", "blue")
        
        enhanced_prompt = create_call2_prompt_with_rag(
            self.call1_output,
            self.rag_pipeline
        )
        
        # Add decision guidance based on patient status
        decision_section = "\n\n=== DECISION GUIDANCE ===\n"
        
        if self.existing_patient:
            decision_section += f"PATIENT STATUS: EXISTING (ID: {self.patient_id})\n\n"
            
            if self.conflicts:
                decision_section += f"⚠️  CONFLICTS DETECTED ({len(self.conflicts)}):\n"
                for conflict in self.conflicts:
                    decision_section += f"  - {conflict['field']}: {conflict['reason']}\n"
                    decision_section += f"    Recommendation: {conflict['recommendation']}\n"
                decision_section += "\n✓ ACTION: Review conflicts and update record\n"
                decision_section += "✓ Use similar cases to verify correct values\n"
            else:
                decision_section += "✅ NO CONFLICTS DETECTED\n"
                decision_section += "✓ ACTION: Confirm existing record is correct\n"
                decision_section += "✓ Update any new lab values\n"
        else:
            decision_section += "PATIENT STATUS: NEW (Not in database)\n\n"
            decision_section += "✓ ACTION: Review RAG suggestions\n"
            decision_section += "✓ Infer diagnosis from similar cases\n"
            decision_section += "✓ Then add patient to database\n"
        
        # Display enhanced prompt with decision guidance
        self.call2_text.delete(1.0, tk.END)
        self.call2_text.insert(1.0, enhanced_prompt + decision_section)
        
        self.update_status("✅ Call 2 prompt ready with decision guidance!", "green")
        self.db_btn.config(state=tk.NORMAL)  # Enable database action button
    
    def add_patient_action(self):
        """Add or update patient in database"""
        if not self.call1_output:
            messagebox.showwarning("Warning", "Run Step 1 first!")
            return
        
        if self.existing_patient:
            # Offer to update existing
            if messagebox.askyesno("Update Patient", 
                                   f"Update existing patient (ID: {self.patient_id})?"):
                self.patient_db.update_patient(self.patient_id, self.call1_output)
                
                # If diagnosis was inferred, add it
                diagnosis = self.call1_output.get('diagnosis')
                if diagnosis:
                    self.patient_db.update_patient(
                        self.patient_id,
                        {'diagnosis': diagnosis}
                    )
                    self.audit_logger.log_patient_updated(
                        self.patient_id,
                        self.existing_patient,
                        self.call1_output,
                        reason="Updated from extraction"
                    )
                
                messagebox.showinfo("Success", "Patient updated!")
                self.update_status("✅ Patient updated in database", "green")
        else:
            # Add new patient
            if messagebox.askyesno("Add Patient", "Add this as a new patient?"):
                patient_id = self.patient_db.add_patient(self.call1_output)
                self.patient_id = patient_id
                
                self.audit_logger.log_patient_added(self.call1_output, patient_id)
                
                messagebox.showinfo("Success", f"Patient added! ID: {patient_id}")
                self.update_status("✅ New patient added to database", "green")
    
    def copy_to_clipboard(self):
        """Copy Call 2 prompt to clipboard"""
        prompt_text = self.call2_text.get(1.0, tk.END)
        self.frame.clipboard_clear()
        self.frame.clipboard_append(prompt_text)
        messagebox.showinfo("Success", "Prompt copied to clipboard!")
    
    def update_status(self, message: str, color: str = "black"):
        """Update status label"""
        self.status_text.config(text=message, foreground=color)


# Test the tab
if __name__ == '__main__':
    root = tk.Tk()
    root.title("Transfer Learning RAG Tester")
    root.geometry("1200x700")
    
    notebook = ttk.Notebook(root)
    notebook.pack(fill=tk.BOTH, expand=True)
    
    tab = TransferLearningTab(notebook)
    
    root.mainloop()
