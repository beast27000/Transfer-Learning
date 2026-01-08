import io
import json
import base64
import requests
import copy
import traceback
from io import BytesIO
from engine import ml_models
from pymongo import MongoClient
from datetime import datetime
import fitz
from engine.processors.base import Processor
from engine.processors.llm.genai_base import GenAIBase
from engine.framework.api_client import PredigleAPIClient
from engine.framework.fabrix.fabrixdata import FabrixData
from engine.framework.fabrix_data_parser import FabrixParser
from engine.framework.storages.storage import StorageManager
from engine.framework.logger import log_execution_time_and_cpu_usage
from engine.processors.pi.algo.extract.clinical_fields_extraction.structure_derive_fieldsv2 import StructureDeriveFields
from engine.processors.pi.algo.extract.clinical_fields_extraction.azure_ai_foundry_utils import DocumentIntelligenceUtils, AzureOpenAIUtils


class ClinicalInformationExtractor(Processor):

    def __init__(self, bot_id, bot_run, logger):
        super().__init__(bot_id=bot_id, bot_run=bot_run, logger=logger)
        self.final_output = None
        self.secondary_schema = None
        self.description_prompt = None
        self.file_lookup = None
        self.path_to_folder = None
        self.out_data = {}
        self.files_to_process = []
        self.page_descriptions = []
        self.storage_options = {}
        self.storage_type = None
        self.schema = ""
        self.definitions = ""
        self.base_fields = ["biopsy performed", "igan therapy", "steroid drugs", "acei arb drugs", "upcr", "egfr",
                            "proteinuria", "uacr", "medication list", "genetic testing", "patient first seen",
                            "transplant performed", "Insurance name", "Policy ID", "Group ID", "PCN Number",
                            "BIN Number", "Phone number", "Policy holder name", "Policy holder dob"]
        self.model = "gpt-4o"
        self.input_tokens = []
        self.output_tokens = []
        self.control_ref_dict = {}
        self.interaction_api = None
        self.order_api = None

    def normalize_derived_output(self,data):
        normalized = {}

        for field, value in data.items():

            # Case 1: Value is a list of 1 element (your structured fields)
            if isinstance(value, list):
                if len(value) == 0:
                    normalized[field] = None
                    continue

                first = value[0]

                # If the list contains None
                if first is None:
                    normalized[field] = None
                    continue

                # Convert single-item list to proper payload
                normalized[field] = self.normalize_single_entry(first)

            # Case 2: Value is a dict directly
            elif isinstance(value, dict):
                normalized[field] = self.normalize_single_entry(value)

            # Anything else → store as is
            else:
                normalized[field] = value

        return normalized

    def normalize_single_entry(self,entry):
        """
        Converts each derived entry into the correct structure.
        Ensures:
        - value stays under "value"
        - source becomes a LIST of dictionaries
        - coordinates always exist (empty list if missing)
        """

        output = {}

        # Keep value as-is
        if "value" in entry:
            output["value"] = entry["value"]

        # Copy date if present
        if "date" in entry:
            output["date"] = entry["date"]

        # Normalize source format
        src = entry.get("source")

        if src is None:
            output["source"] = None

        else:
            # If source is already a list → keep it
            if isinstance(src, list):
                output["source"] = [self.normalize_source_item(s) for s in src]

            # If it's a single dict → wrap in list
            elif isinstance(src, dict):
                output["source"] = [self.normalize_source_item(src)]

            else:
                output["source"] = None

        return output

    def normalize_source_item(self,src):
        """
        Ensures each source object has:
        - source_line
        - file_name
        - page_number
        - coordinates (ALWAYS list)
        """
        normalized = {
            "source_line": src.get("source_line"),
            "file_name": src.get("file_name"),
            "page_number": src.get("page_number"),
            "coordinates": []
        }

        # Keep existing coordinates if present
        coords = src.get("coordinates")
        if isinstance(coords, list):
            normalized["coordinates"] = coords

        return normalized

    @log_execution_time_and_cpu_usage("pre_processing")
    def pre_processing(self):
        super().pre_processing()

        if not self.fabrix_data:
            self.bot_logger.info("No Fabrix provided")
            raise ValueError("Fabrix configuration not provided")

        if self.fabrix_data is not None:
            fabrix = FabrixData(fabrix_id=self.fabrix_id)
            if fabrix.get_fabix_config(config_id=self.fabrix_data["config_ref"]):
                try:
                    parser = FabrixParser(fabrix_data=self.fabrix_data)
                    all_rules = parser.get_scopes_with_tag()
                    for rule in all_rules:
                        cohort_name = rule.get("cohort_name", "unknown")
                        match_string = rule.get("dimension", {}).get("match_string", "")
                        control_ref = rule.get("control_ref", "unknown")
                        chapter_ref = rule.get("chapter_ref", [])
                        input_ref = rule.get("input_ref", [])
                        processor_type = rule["action"][1]["action_value"]
                        self.model = processor_type if processor_type else self.model

                        if cohort_name == "Description prompt":
                            self.description_prompt = match_string
                            print("Description prompt")
                            print(self.description_prompt)

                        if cohort_name == "Second Schema":
                            self.secondary_schema = match_string
                            print("Secondary schema")
                            print(self.secondary_schema)

                        if cohort_name.lower() == "schema":
                            self.schema = match_string
                        else:
                            key = match_string.split(":", 1)[0].strip() if ":" in match_string else match_string.strip()
                            if control_ref != "":
                                self.control_ref_dict[key.lower()] = {
                                    "control_ref": control_ref,
                                    "chapter_ref": chapter_ref,
                                    "input_ref": input_ref
                                }
                            if key.lower() in self.base_fields:
                                self.definitions += "\n" + match_string

                    self.bot_logger.info("Fabrix data loaded successfully")
                except Exception as e:
                    self.bot_logger.error(f"Error during fabrix data extraction: {e}")
                    raise Exception(e)

    @log_execution_time_and_cpu_usage('extract')
    def extract(self):
        try:
            if next((p.get("value") for p in self.params if p.get("key") == "path_to_folder"), None):
                source_ref = next((p.get("value") for p in self.params if p.get("key") == "source_ref"), None)
                source = self.get_connection_from_ref(source_ref)
                is_azure = next((p.get("value") for p in self.params if p.get("key") == "is_azure"), False)
                if is_azure:
                    config_type = "azure_blob"
                else:
                    config_type = source.get("connection_config", {}).get("config_type", None)

                if config_type not in ["google_bucket", "sharepoint", "azure_blob"]:
                    raise KeyError(f"Invalid storage type: {config_type}")

                self.bot_logger.info(f"Cloud Config type {config_type}")

                config_options = source.get("connection_config", {}).get("config_options", [])
                if not config_type and not config_options:
                    raise ValueError("Either config value or config options should be provided for the source")

                for obj in config_options:
                    value = obj['value']
                    if obj.get('type', '').lower() == 'json':
                        try:
                            value = json.loads(obj['value'])
                        except json.JSONDecodeError as err:
                            raise Exception(f"Invalid JSON provided in config options: {err}")
                    self.storage_options[obj['name']] = value

                self.storage_type = config_type
                self.path_to_folder = next((p.get("value") for p in self.params if p.get("key") == "path_to_folder"),
                                           None)
            else:
                self.path_to_folder = next(
                    (p.get("value") for p in self.params if p.get("key") == "clinical_documents"), None)

            self.path_to_folder = self.path_to_folder.rstrip('/')
            storage = StorageManager(
                storage_type=self.storage_type,
                storage_options=self.storage_options,
                singleton=False
            )
            self.files_to_process = storage.get_file_paths_by_dir_path(path=self.path_to_folder)
            if not self.files_to_process:
                raise ValueError("No files found to process")
            self.bot_logger.info(
                f"Processor config loading completed successfully. Found {len(self.files_to_process)} files to process")

            self.file_lookup = {}
            for file_path in self.files_to_process:
                try:
                    file_extension = file_path.split('.')[-1].lower()
                    if file_extension not in ["pdf"]:
                        self.bot_logger.warning(f"Skipping unsupported file type: {file_extension} for {file_path}")
                        continue

                    buffered_file = storage.load_file(file_path)

                    if isinstance(buffered_file, io.BytesIO):
                        file_buffer = buffered_file
                    else:
                        if hasattr(buffered_file, 'seek'):
                            buffered_file.seek(0)
                        file_buffer = io.BytesIO(buffered_file.read())

                    if self.storage_type == "azure_blob":
                        sas_url = storage.generate_sas_url(file_path, expiry_minutes=525600)
                        self.file_lookup[sas_url] = {
                            "pages": file_buffer
                        }
                    elif self.storage_type == "google_bucket":
                        signed_url = storage.get_signed_url(file_path, expiration_minutes=10080)
                        self.file_lookup[signed_url] = {
                            "pages": file_buffer
                        }
                    else:
                        self.file_lookup[file_path] = {
                            "pages": file_buffer
                        }

                except Exception as file_error:
                    self.bot_logger.error(f"Error during loading file: {str(file_error)}")
                    continue

            if not self.file_lookup:
                raise ValueError("No valid files were processed")

        except Exception as e:
            self.bot_logger.error(f"Error during processor config extraction: {e}")
            raise Exception(e)

    def append_merge(self, partial, consolidated):
        """
        Appends values from partial_results into consolidated_results
        for matching keys. No smart merge, no matching. Just append.
        """

        merged = copy.deepcopy(consolidated)

        for key, p_val in partial.items():

            # If consolidated doesn't have the key → add it
            if key not in merged:
                merged[key] = p_val
                continue

            c_val = merged[key]

            # Case: both are lists → append items
            if isinstance(c_val, list) and isinstance(p_val, list):
                merged[key] = c_val + p_val
                continue

            # Case: consolidated is list but partial is single dict → append
            if isinstance(c_val, list) and isinstance(p_val, dict):
                merged[key] = c_val + [p_val]
                continue

            # Case: both are dicts → wrap into list and append
            if isinstance(c_val, dict) and isinstance(p_val, dict):
                merged[key] = [c_val, p_val]
                continue

            # Case: consolidated null, partial provided → assign
            if c_val is None and p_val is not None:
                merged[key] = p_val
                continue

            # Case: both not lists and not dicts → keep consolidated and ignore partial OR replace?
            # You said "append", so wrap in list:
            if not isinstance(c_val, list):
                merged[key] = [c_val, p_val]
                continue

        return merged

    def prune_to_schema(self, data, allowed):
        return {k: v for k, v in data.items() if k in allowed}


    @log_execution_time_and_cpu_usage("transform")
    def transform(self):
        try:
            file_output = {}
            for file_name, value in self.file_lookup.items():

                genai_obj = None
                model = None
                pages = []

                if "gemibench" in self.model.lower():
                    self.bot_logger.info(f"Processing using GPT-4o")
                    genai_obj = AzureOpenAIUtils(self.bot_logger)
                    model = genai_obj.initialize_gpt_model()
                    pages = genai_obj.to_base64_pages(value["pages"])
                    value["pages"] = pages

                elif "gpt-4o" in self.model.lower():
                    self.bot_logger.info(f"Processing using GPT-4o")
                    genai_obj = AzureOpenAIUtils(self.bot_logger)
                    model = genai_obj.initialize_gpt_model()
                    pages = genai_obj.to_base64_pages(value["pages"])
                    value["pages"] = pages

                for page_no, page in enumerate(pages):
                    response = None
                    system_prompt = f"""
                        You are a medical document understanding and data extraction expert.
                        Your role is to extract structured information from unstructured medical text strictly according to the field definitions and schema provided.

                        Core Instructions:
                        1. Follow the provided field definitions exactly — each field will specify:
                           - The field name
                           - A short description
                           - Extraction rules or examples
                           ------------------
                           {self.definitions}
                           ------------------

                        2. Never assume or hallucinate information.
                           Note: when extracting contact numbers, only extract the numerical digits, ignore special characters. for example, 123-456-789, becomes 123456789. apply this for all contact numbers.
                           - Only extract values that are explicitly mentioned in the provided text context.
                           - If a field's information is missing or unclear, return it as null.

                        3. IMPORTANT DATE INSTRUCTION:
                           - Do NOT use dates found in the top or bottom margins of the document (such as headers, footers, timestamps like "3/26/25, 2:26 PM"). 
                           - These represent document creation or printing times.
                           - Only use the date that appears near the actual lab test results or values.
                           - Only extract complete dates, if its partial, dont assume; leave it empty
                           - If the only visible date is at the top or bottom of the document and not within the medical content area, ignore it completely and leave the date field empty.

                        4. INSURANCE CARD DETAIL INSTRUCTION:
                            - Only extract the member service number as the contact number.
                            - Look ONLY at the scanned insurance card copy if present.
                            - Ignore all other text on the page (doctor notes, labs, prescriptions, biopsy headers, clinical report titles, etc.).
                            - Do NOT infer or guess from unrelated content.
                            - Return only the insurance details exactly as shown on the card.

                        5. Respect the schema format strictly.
                           - Your output must match the schema exactly.
                           - Do not include explanations, reasoning, or additional commentary.
                           - Return ONLY JSON (no markdown, no explanations)
                           - All text must be on single lines
                           - Escape special characters: \\n for newlines, \\t for tabs, \\" for quotes
                           - Use null for missing values (not None)
                           - Use true/false (not True/False)

                        6. Attach the source metadata for every extracted value under `source` key as a dict:
                           - "source":{{"source_line": <the exact line or sentence from which the data was extracted>}}
                           - Only add a specific line that shows the evidence; not different lines from different parts of the page attached together.
                           - We will use this to sequence match with the raw content we get from Document Intelligence, so ensure you provide exact single line from the image.
                           - If there is no value to extract or the value is null; No need to populate the source line.
                           - Do not fabricate source line, only populate the exact words from the source
                           - DO NOT ADD `DOUBLE QUOTES` OR `BACK SLASH` or NON-ASCII CHARACTERS ON YOUR OWN.

                        7. Output Format:
                           Always return a single JSON object structured as:
                           ```
                           {self.schema}
                           ```
                           NO NEED FOR INTENDATIONS OR SPACES, PROPER FORMAT IS ALL THAT IS REQUIRED.

                        8. If multiple values exist for a field, return them as a list of such structured objects under that field name.

                        9. If no relevant fields are found, return all defined keys with "value": null and "source": null.

                        Output:
                        Return ONLY the JSON object — no explanation, reasoning, or extra text.
                                                    """

                    if "gemibench" in self.model.lower():
                        result, tokens = genai_obj.get_gpt_response(model, system_prompt, page)
                        response = GenAIBase(model=None, logger=self.bot_logger).extract_json(result)
                        print("raw output of llm call 1")
                        print(response)
                        self.input_tokens.append(tokens[0])
                        self.output_tokens.append(tokens[1])
                    elif "gpt-4o" in self.model.lower():
                        result, tokens = genai_obj.get_gpt_response(model, system_prompt, page)
                        response = GenAIBase(model=None, logger=self.bot_logger).extract_json(result)
                        print("raw output of llm call 1")
                        print(response)
                        self.input_tokens.append(tokens[0])
                        self.output_tokens.append(tokens[1])

                    desc_response = None

                    # --- Initialize DI client only once ---
                    if not hasattr(self, "_di_client"):
                        di_utils = DocumentIntelligenceUtils(logger=self.bot_logger)
                        self._di_client = di_utils.initialize_model()
                        self._di_utils = di_utils

                    # --- Decode page ---
                    page_bytes = base64.b64decode(page)

                    # --- Run DI ---
                    di_result = self._di_utils.extract_page(self._di_client, io.BytesIO(page_bytes))

                    # --- Parse DI ---
                    parsed = self._di_utils.parse_result(di_result)
                    self.bot_logger.info(f"Parsed DI output for page %s, {page_no + 1}")

                    # --- Extract useful fields ---
                    page_index = page_no + 1

                    page_info = parsed.get("pages", {}).get(page_index, {})
                    full_text = page_info.get("full_text", parsed.get("full_text", ""))

                    # --- Store EVERYTHING needed later for coordinate lookup ---
                    self.page_descriptions.append({
                        "page": page_index,
                        "description": full_text,  # TEXT content
                        "raw_content": parsed.get("raw_content"),  # Entire OCR dump
                        "lines": parsed.get("lines", []),  # Each line with polygon
                        "words": parsed.get("words", []),  # Each word with polygon
                        "width": page_info.get("width"),  # Needed for pixel conversion
                        "height": page_info.get("height"),  # Needed for pixel conversion
                    })
                    # pp={p["page"]: p["description"] for p in self.page_descriptions}
                    # print(pp)

                    self.bot_logger.info(f"Processing Page number {page_no}")

                    null_false_notdict = []
                    for field, extracted_value in response.items():
                        if not extracted_value:
                            null_false_notdict.append(field)
                            continue
                        values = extracted_value if isinstance(extracted_value, list) else [extracted_value]

                        valid_values = []
                        for v in values:
                            if not isinstance(v, dict):
                                null_false_notdict.append(field)
                                continue
                            if v.get("value") is None or v.get("source") is None or v.get("value") in ("null", "Null",
                                                                                                       "None", "none"):
                                null_false_notdict.append(field)
                                continue
                            v["source"]["file_name"] = file_name
                            v["source"]["page_number"] = page_no + 1
                            valid_values.append(v)

                        if valid_values:
                            if field not in file_output or not isinstance(file_output[field], list):
                                file_output[field] = []
                            file_output[field].extend(valid_values)
                        else:
                            if field not in file_output:
                                file_output[field] = None
                    self.bot_logger.warning(
                        f"Fields that are not dictionary/null/false: {', '.join(null_false_notdict)}")

            self.bot_logger.info(f"LLM Extracted {len(file_output)} fields")
            self.bot_logger.debug(json.dumps(file_output, ensure_ascii=True))
            print("structured step 1 output")
            # print(file_output)

            try:
                raw_prompt = """
            You are a clinical document extraction agent.

Your inputs are:
- partial_json: a partially filled structured extraction containing all lab values detected so far.
- page_descriptions: detailed descriptions of each page.

Your task is to COMPLETE the partial_json using ONLY the information found inside the page_descriptions, following these rules:

1. Core rule:
   - The partial_json ALWAYS contains the full set of lab values. You must RETAIN all of them exactly as they appear.
   - Your job is to ADD missing dates, missing values, and missing sources using the page_descriptions.
   - Never remove, rewrite, or alter values already present in the partial_json.

2. Lab value logic:
   - The partial_json contains all extracted UPCR, eGFR, UACR, and Proteinuria values.
   - For each of those values, fill the "date" field by searching the page_descriptions.
   - Use ONLY dates associated with medical content: specimen collection date, result date, encounter date.
   - If the value appears on page N but the date appears on page N-1 or N+1, use that date.
   - Never use header/footer/fax/printed-on timestamps.
   - Do not mix dates between different artifacts.
   - If no valid date is found, set date = null.

3. Measurement vs Range:
   - Identify the measurement result (primary value) separately from the reference range.
   - Never replace a measurement with a reference range or vice versa.

4. Merging values:
   - If page_descriptions contain new lab values that are NOT in partial_json, add them.
   - If the same value appears multiple times across pages, merge all occurrences into a list.
   - For medications, merge all medication names + all their source lines from all pages.

5. Artifact boundaries:
   - Do not mix content between different document artifacts.
   - If a lab value belongs to a specific artifact, use dates only from within that artifact’s pages.

6. Source metadata:
   - Every extracted value must include:
     {
       "source": { "source_line": "<exact snippet from page_descriptions>" }
     }
   - The snippet MUST be copied verbatim.
   - No paraphrasing, no fabrication, no invented text.
   - If a value is null → source = null.

7. Output rules:
   - Use ONLY the schema provided in {SCHEMA}.
   - Preserve all fields already present in partial_json.
   - Add missing fields but never delete existing ones.
   - Return STRICT JSON:
     - no markdown
     - no comments
     - no explanations
     - no trailing commas
     - no multi-line strings
   - All outputs must be traceable to the page_descriptions.

8. If a field cannot be found:
   - Keep its value = null
   - Keep its source = null

Your output must be ONLY the final JSON object that merges:
- existing values from partial_json (unchanged)
- additional values and dates found in page_descriptions

here are the definitions you must use as guidelines to extract the values:
{DEFS}

            """
                final_system_prompt = raw_prompt.replace("{DEFS}",
                                                         json.dumps(self.definitions, ensure_ascii=False)).replace(
                    "{SCHEMA}", json.dumps(self.secondary_schema, ensure_ascii=False))
                print(final_system_prompt)
                genai_obj = AzureOpenAIUtils(self.bot_logger)
                model = genai_obj.initialize_gpt_model()
                if isinstance(self.secondary_schema, str):
                    self.secondary_schema = json.loads(self.secondary_schema)
                allowed_fields = set(self.secondary_schema.keys())
                print("allowed_fields")
                print(allowed_fields)
                unprocessed = self.prune_to_schema(file_output, allowed_fields)
                print("unprocessed")

                payload = {"partial_json": unprocessed, "page_descriptions": {p["page"]: p["description"] for p in self.page_descriptions}}
                print("step 2 input")
                # print(payload)

                page = json.dumps(payload, ensure_ascii=False)
                final_result, final_tokens = genai_obj.get_text_only_gpt_response(model=model,
                                                                                  prompt=final_system_prompt, page=page)
                # print("final result")
                # print(final_result)
                # self.bot_logger.info(final_result)

                final_response = GenAIBase(model=None, logger=self.bot_logger).extract_json(final_result)
                # print("final response")
                # print(final_response)
                # normalized_dict = json.dumps(final_response)
                # print("normalized dict")
                # print(normalized_dict)
                # combined = self.append_merge(unprocessed, normalized_dict)
                # print("combined")
                # print(combined)
                checker = StructureDeriveFields(self.bot_logger, self.control_ref_dict)
                final_response_structured=checker.structure_output(final_response)
                print("FINAL STRUCTURED")
                final_response_derived=checker.derive_fields(final_response_structured)
                print("FINAL DERIVED")
                final_response_derived = checker.inject_dummy_coordinates(final_response_derived)
                print("FINAL dummy coord")
                normalized_for_wrapper =self.normalize_derived_output(final_response_derived)
                print("normalized")
                self.out_data = checker.wrap_control_ref(normalized_for_wrapper)
                print("FINAL CONTROL")
                print(self.out_data)

                try:
                    self.input_tokens.append(final_tokens[0])
                    self.output_tokens.append(final_tokens[1])
                except:
                    pass

                self.bot_logger.info("Final correlation completed.")


            except Exception as e:

                import traceback
                self.bot_logger.error(f"Final correlation LLM failed: {e}")
                print("\n--- ERROR TRACEBACK START ---")
                traceback.print_exc()
                print("--- ERROR TRACEBACK END ---\n")

                raise  # <-- IMPORTANT: re-raise so you see where it dies

        except Exception as e:
            self.bot_logger.error(f"Error during combined processing: {e}")
            raise Exception(e)
        self.bot_logger.info(f"Processor transformation completed successfully.")
        self.bot_logger.info(f"Input Token consumption {', '.join(str(x) for x in self.input_tokens)}")
        self.bot_logger.info(f"Total Input Tokens consumed: {sum(self.input_tokens)}")
        self.bot_logger.info(f"Output Token consumed {', '.join(str(x) for x in self.output_tokens)}")
        self.bot_logger.info(f"Total Output Tokens consumed: {sum(self.output_tokens)}")
        print(f"Processor transformation completed successfully.")
        print(f"Input Token consumption {', '.join(str(x) for x in self.input_tokens)}")
        print(f"Total Input Tokens consumed: {sum(self.input_tokens)}")
        print(f"Output Token consumed {', '.join(str(x) for x in self.output_tokens)}")
        print(f"Total Output Tokens consumed: {sum(self.output_tokens)}")

    @log_execution_time_and_cpu_usage("load")
    def load(self):
        params = self.params
        try:
            if getattr(self, "process_terminated", False):
                self.bot_logger.info("Process terminated — unsupported input type. Skipping load.")
                self._categorize_destinations()
                self._update_order(order_id=params.get("order_data", {}).get("order_id", "default_order_id"),
                                   payload={"external_order_id": params.get("order_data", {}).get("external_order_id",
                                                                                                  "default_order_id"),
                                            "status": [{"name": "rejected", "progress": 0}]})
                print("Error here***********")
                return
            self.api_client = PredigleAPIClient()
            self._categorize_destinations()

        except Exception as e:
            self.bot_logger.error(f'Error saving the output file: {str(e)}')

    def _update_order(self, order_id, payload):
        if not self.order_api:
            return
        try:
            api_url = f"{self.order_api}{order_id}/"
            response = self.api_client.request(
                'PATCH',
                api_url,
                json=payload
            )

            if response.status_code in [200, 201]:
                response_data = response.json()
                self.bot_logger.info(f"Order updated successfully: {response_data}")
                print("order response", response_data)
            else:
                print(f"Failed to update order: {response.status_code} - {response.text}")
                self.bot_logger.info(f"failed to update order: {response.status_code} - {response.text}")
        except requests.exceptions.RequestException as e:
            print(f"Request error creating order: {str(e)}")
        except Exception as e:
            print(f"Error creating order: {str(e)}")

    def _categorize_destinations(self):
        # Store destinations for later processing
        api_destinations = []
        json_destinations = []

        # First, categorize destinations
        for destination in self.destinations:
            dest_file_type = destination["connection_config"]["config_type"]

            if dest_file_type == "api":
                api_destinations.append(destination)
            elif dest_file_type == "json":
                json_destinations.append(destination)

        self._process_api_destinations(destinations=api_destinations)
        self._process_json_destinations(destinations=json_destinations)

    def _process_api_destinations(self, destinations):
        params = self.params
        print("API DESTINATIONS", destinations)
        for destination in destinations:
            api_url = destination["connection_config"]["config_value"]

            if "interactions" in api_url.lower():
                self.interaction_api = api_url
            if "orders" in api_url.lower():
                self.order_api = api_url

        if not getattr(self, "process_terminated", False):
            if self.interaction_api:
                self._process_precog_response(data=self.out_data)
            if self.order_api:
                self.bot_logger.info(f"Inside order destination")
                self._update_order(order_id=params.get("order_data", {}).get("order_id", "default_order_id"),
                                   payload={"status": [{"name": "pending for cc review", "progress": 0}]})

    def _process_json_destinations(self, destinations):
        if getattr(self, "process_terminated", False):
            return
        for destination in destinations:
            output_file_directory = f'resources/bot_run/{str(self.bot_id)}/{str(self.bot_run["_id"])}/outputs'
            dest_file_name = destination["connection_config"]["config_value"]

            StorageManager(output_file_directory).save(
                file=self.out_data,
                file_name=f"{dest_file_name.split('.')[0]}",
                file_format="json"
            )
            self.record_count["loaded"] = len(self.out_data)
            self.bot_logger.info(f"Number of records after loading - {self.record_count['loaded']}")

        self.bot_run["output"] = json.dumps(self.out_data)
        self.bot_run["status"] = "completed"

    def _process_precog_response(self, data):
        params = self.params
        results = self._load_precog_response(data)

        interactions = []
        for item in results:
            payload = self._create_interaction_payload(
                client_id=params.get("client_id", {}).get("value", "685e56ddca79cddf18d14d6a"),
                precog_item=item,
                user_id=params.get("user_id", {}).get("value", "default_user"),
                engagement_slug=params.get("engagement_slug", {}).get("value", "0a297dda2dd6469e8ee5ad7aee604e22"),
                order_data=params.get("order_data", {
                    "order_id": "default_id",
                    "external_order_id": "default_external_id"
                },
                                      ))
            if payload:
                interactions.append(payload)
        try:
            response = self.api_client.request(
                'POST',
                self.interaction_api,
                json={"interactions": interactions}  # Send the wrapped payload
            )

            if response.status_code in [200, 201]:
                response_data = response.json()
            else:
                print(f"Failed to create interactions: {response.status_code} - {response.text}")

        except requests.exceptions.RequestException as e:
            print(f"Request error creating interactions: {str(e)}")
        except Exception as e:
            print(f"Error creating interactions: {str(e)}")

    def _load_precog_response(self, res):
        assets = []

        for asset_key, entry in res.items():
            output_items = entry.get("output", [])
            if not isinstance(output_items, list):
                continue

            for item in output_items:
                value = item.get("value")
                if value is None:
                    continue

                assets.append({
                    "asset_key": asset_key or None,
                    "cohort_name": entry.get("cohort_name", ""),
                    "field_name": entry.get("field_name", ""),
                    "chapter_ref": item.get("chapter_ref", ""),
                    "section_name": item.get("section_name") or entry.get("section_name", ""),
                    "value": value,
                    "confidence": item.get("confidence_category"),
                    "explanation": item.get("explanation", ""),
                    "source": item.get("source", []),
                })

        return assets

    def _load_evidences(self, item):
        sources = item.get("source", [])
        if not sources:
            return []

        evidences = []
        for src in sources:
            if not src:
                continue

            coordinates = src.get("coordinates", [])
            best_match = None
            if coordinates:
                best_match = max(coordinates, key=lambda c: c.get("similarity", 0))

            evidence = {
                "image_url": src.get("file_name", ""),
                "path": src.get("page_number", ""),
                "description": src.get("source_line", ""),
                "plugins": [
                    {"name": plugin}
                    for plugin in (best_match.get("norm_bbox", []) if best_match else [])
                ],
            }
            evidences.append(evidence)

        return evidences

    def _create_interaction_payload(self, client_id, precog_item, user_id, engagement_slug, order_data):
        if not precog_item.get("asset_key"):
            return None

        payload = {
            "engagement_ref": engagement_slug,
            "asset_ref": precog_item["asset_key"],
            "description": str(precog_item["value"]),
            "details": [
                {"type": "user_id", "value": user_id},
                {"type": "request_id", "value": order_data.get("order_id", "")},
            ],
            "tags": [
                {"type": "type", "name": "vote"},
                *([{"type": "confidence_score", "name": precog_item["confidence"]}]
                  if precog_item.get("confidence") is not None else []),
            ],
            "chapter_ref": precog_item.get("chapter_ref", ""),
            "name": order_data.get("external_order_id", ""),
            "assessment_readiness_findings": precog_item.get("section_name", ""),
            "assessment_readiness_recommendations": precog_item.get("explanation", ""),
            "client_id": client_id,
            "evidences": self._load_evidences(precog_item),
            "custom_chapter": {
                "hidden": False,
                "deleted_status": "N",
                "default": False,
                "name": precog_item.get("chapter_ref") or str(precog_item["value"]),
            },
        }

        return payload
