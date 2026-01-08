import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import json
import sqlite3
import sys
import os
import logging
from datetime import datetime
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'llm_extractor'))
from extractor import run_extraction, LLMAdapter

try:
    from transfer_learning_tab import TransferLearningTab
    TRANSFER_LEARNING_AVAILABLE = True
except ImportError:
    TRANSFER_LEARNING_AVAILABLE = False

try:
    from phase3_tab import Phase3Tab
    from synthetic_data_creator.rag_synthetic_lookup import RAGSyntheticLookup
    from patient_database import PatientDatabase
    PHASE3_AVAILABLE = True
except ImportError:
    PHASE3_AVAILABLE = False

class ClinicalExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Clinical Document Extractor")
        self.root.geometry("900x650")

        # Setup directories and logging
        self.base_dir = os.path.dirname(__file__)
        self.setup_directories()
        self.setup_logging()

        # Database setup
        self.db_path = os.path.join(self.base_dir, 'extractions.db')
        self.init_db()

        # LLM Adapter
        self.adapter = LLMAdapter()

        self.logger.info("Application started")

        # UI Elements
        self.create_widgets()

    def setup_directories(self):
        """Create necessary directories for logs and output files."""
        self.logs_dir = os.path.join(self.base_dir, 'logs')
        self.output_dir = os.path.join(self.base_dir, 'output')
        
        for directory in [self.logs_dir, self.output_dir]:
            if not os.path.exists(directory):
                os.makedirs(directory)
    
    def setup_logging(self):
        """Configure logging to file and console."""
        log_file = os.path.join(self.logs_dir, f"extraction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.DEBUG)
        
        # File handler
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)

    def init_db(self):
        try:
            self.conn = sqlite3.connect(self.db_path)
            
            # Drop old table if it exists without processing_time column
            cursor = self.conn.execute("PRAGMA table_info(extractions)")
            columns = [column[1] for column in cursor.fetchall()]
            
            if 'extractions' in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()[0] if self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() else []:
                if 'processing_time' not in columns:
                    self.logger.info("Migrating database schema...")
                    self.conn.execute("DROP TABLE extractions")
            
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS extractions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT,
                    data TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    processing_time REAL,
                    status TEXT
                )
            ''')
            self.conn.commit()
            self.logger.info("Database initialized successfully")
        except Exception as e:
            self.logger.error(f"Database initialization error: {str(e)}")

    def create_widgets(self):
        # Create notebook for tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Tab 1: Original Document Extraction
        self.extraction_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.extraction_frame, text="Document Extraction")
        self.create_extraction_widgets()
        
        # Tab 2: Transfer Learning RAG (if available)
        if TRANSFER_LEARNING_AVAILABLE:
            TransferLearningTab(self.notebook)
        
        # Tab 3: Phase 3 - RAG Error Detection (if available)
        if PHASE3_AVAILABLE:
            try:
                rag_lookup = RAGSyntheticLookup()
                patient_db = PatientDatabase()
                Phase3Tab(self.notebook, rag_lookup, patient_db)
            except Exception as e:
                self.logger.warning(f"Phase 3 tab not available: {str(e)}")
        
        # Status label (outside notebook)
        self.status_label = tk.Label(self.root, text="", font=("Arial", 10), fg="blue")
        self.status_label.pack(pady=5)

    def create_extraction_widgets(self):
        """Create widgets for document extraction tab"""
        # Title
        title_label = tk.Label(self.extraction_frame, text="Clinical Document Extractor", font=("Arial", 16, "bold"))
        title_label.pack(pady=10)

        # Upload button
        upload_frame = tk.Frame(self.extraction_frame)
        upload_frame.pack(pady=10)

        self.upload_btn = tk.Button(upload_frame, text="Upload PDF", command=self.upload_pdf, font=("Arial", 12))
        self.upload_btn.pack()

        self.file_label = tk.Label(upload_frame, text="No file selected", font=("Arial", 10))
        self.file_label.pack(pady=5)

        # Process button
        self.process_btn = tk.Button(self.extraction_frame, text="Extract Information", command=self.process_pdf, state=tk.DISABLED, font=("Arial", 12))
        self.process_btn.pack(pady=10)

        # Results display
        results_frame = tk.Frame(self.extraction_frame)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Treeview for results
        self.tree = ttk.Treeview(results_frame, columns=("Field", "Value", "Source"), show="headings")
        self.tree.heading("Field", text="Field")
        self.tree.heading("Value", text="Value")
        self.tree.heading("Source", text="Source")
        self.tree.column("Field", width=200)
        self.tree.column("Value", width=250)
        self.tree.column("Source", width=350)

        scrollbar = ttk.Scrollbar(results_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)

        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.pdf_path = None

    def upload_pdf(self):
        file_path = filedialog.askopenfilename(filetypes=[("PDF files", "*.pdf")])
        if file_path:
            self.pdf_path = file_path
            self.file_label.config(text=os.path.basename(file_path))
            self.process_btn.config(state=tk.NORMAL)
            self.status_label.config(text="PDF uploaded. Click 'Extract Information' to process.")
            self.logger.info(f"PDF selected: {file_path}")

    def process_pdf(self):
        if not self.pdf_path:
            messagebox.showerror("Error", "Please upload a PDF first.")
            return

        self.status_label.config(text="Processing... Please wait.")
        self.root.update()

        try:
            start_time = datetime.now()
            self.logger.info(f"Starting extraction for file: {self.pdf_path}")
            
            # Run extraction
            result = run_extraction(self.pdf_path, self.adapter)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            self.logger.info(f"Extraction completed in {processing_time:.2f} seconds")

            # Clear previous results
            for item in self.tree.get_children():
                self.tree.delete(item)

            # Display results
            for key, value in result.items():
                source = ""
                if isinstance(value, dict) and "source" in value:
                    source = str(value["source"])
                display_value = str(value) if not isinstance(value, dict) else json.dumps(value, indent=2)
                self.tree.insert("", tk.END, values=(key, display_value, source))

            # Store in database and JSON file
            filename = os.path.basename(self.pdf_path)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # JSON file storage
            json_filename = f"{timestamp}_{filename.split('.')[0]}_extraction.json"
            json_filepath = os.path.join(self.output_dir, json_filename)
            
            with open(json_filepath, 'w') as f:
                json.dump({
                    "filename": filename,
                    "timestamp": timestamp,
                    "processing_time": processing_time,
                    "extraction_data": result
                }, f, indent=2)
            
            self.logger.info(f"Results saved to JSON: {json_filepath}")
            
            # Database storage
            self.conn.execute(
                "INSERT INTO extractions (filename, data, processing_time, status) VALUES (?, ?, ?, ?)",
                (filename, json.dumps(result), processing_time, "success")
            )
            self.conn.commit()
            
            self.logger.info(f"Results stored in database for: {filename}")
            self.status_label.config(text=f"✓ Extraction completed in {processing_time:.2f}s. Stored in DB and JSON.", fg="green")

        except Exception as e:
            self.logger.error(f"Extraction error: {str(e)}", exc_info=True)
            messagebox.showerror("Error", f"Extraction failed: {str(e)}")
            self.status_label.config(text="Extraction failed. Check logs for details.", fg="red")
            
            # Log error to database
            filename = os.path.basename(self.pdf_path)
            self.conn.execute(
                "INSERT INTO extractions (filename, data, status) VALUES (?, ?, ?)",
                (filename, str(e), "error")
            )
            self.conn.commit()

    def __del__(self):
        if hasattr(self, 'conn'):
            self.conn.close()
        if hasattr(self, 'logger'):
            self.logger.info("Application closed")

if __name__ == "__main__":
    root = tk.Tk()
    app = ClinicalExtractorApp(root)
    try:
        root.mainloop()
    except Exception as e:
        if hasattr(app, 'logger'):
            app.logger.critical(f"Application crashed: {str(e)}", exc_info=True)
        raise