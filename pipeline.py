import os
import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Any, Optional
import json
import re
from utils import calculate_iou, normalize_text, validate_date_format, calculate_confidence_score

class DocumentProcessor:
    """Main document processing pipeline class"""
    
    def __init__(self):
        """Initialize all OCR engines and NLP models"""
        print("Initializing DocumentProcessor...")
        
        # Initialize OCR engines with error handling
        self.paddle_ocr = None
        try:
            from paddleocr import PaddleOCR
            self.paddle_ocr = PaddleOCR(use_angle_cls=True, lang='en')
            print("PaddleOCR initialized successfully")
        except ImportError:
            print("Warning: PaddleOCR not available. Install paddlepaddle and paddleocr for full functionality.")
        except Exception as e:
            print(f"Warning: Failed to initialize PaddleOCR: {e}")
        
        self.easy_ocr = None
        try:
            import easyocr
            self.easy_ocr = easyocr.Reader(['en'])
            print("EasyOCR initialized successfully")
        except ImportError:
            print("Warning: EasyOCR not available. Install easyocr for additional OCR functionality.")
        except Exception as e:
            print(f"Warning: Failed to initialize EasyOCR: {e}")
        
        self.nlp = None
        try:
            import spacy
            try:
                self.nlp = spacy.load("en_core_web_trf")
                print("spaCy transformer model loaded successfully")
            except OSError:
                print("Warning: spaCy transformer model not found. Using smaller model.")
                try:
                    self.nlp = spacy.load("en_core_web_sm")
                    print("spaCy small model loaded successfully")
                except OSError:
                    print("Warning: No spaCy model found. NER functionality will be limited.")
            except Exception as e:
                print(f"Warning: Failed to load spaCy model: {e}")
        except ImportError:
            print("Warning: spaCy not available. Install spacy for NLP functionality.")
        
        # Try to import pdf2image
        self.pdf2image_available = True
        try:
            from pdf2image import convert_from_path
            self.convert_from_path = convert_from_path
        except ImportError:
            print("Warning: pdf2image not available. PDF processing will be disabled.")
            self.pdf2image_available = False
        
        # Try to import pytesseract
        self.pytesseract_available = True
        try:
            import pytesseract
            self.pytesseract = pytesseract
        except ImportError:
            print("Warning: pytesseract not available. Tesseract OCR will be disabled.")
            self.pytesseract_available = False
        
        # Initialize image classifier (placeholder)
        self.image_classifier = None
        
        # State name mappings
        self.state_mappings = {
            'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas',
            'CA': 'California', 'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware',
            'FL': 'Florida', 'GA': 'Georgia', 'HI': 'Hawaii', 'ID': 'Idaho',
            'IL': 'Illinois', 'IN': 'Indiana', 'IA': 'Iowa', 'KS': 'Kansas',
            'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland',
            'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota', 'MS': 'Mississippi',
            'MO': 'Missouri', 'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada',
            'NH': 'New Hampshire', 'NJ': 'New Jersey', 'NM': 'New Mexico', 'NY': 'New York',
            'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio', 'OK': 'Oklahoma',
            'OR': 'Oregon', 'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina',
            'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah',
            'VT': 'Vermont', 'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia',
            'WI': 'Wisconsin', 'WY': 'Wyoming',
            'Alabama': 'Alabama', 'Alaska': 'Alaska', 'Arizona': 'Arizona', 'Arkansas': 'Arkansas',
            'California': 'California', 'Colorado': 'Colorado', 'Connecticut': 'Connecticut', 
            'Delaware': 'Delaware', 'Florida': 'Florida', 'Georgia': 'Georgia', 'Hawaii': 'Hawaii',
            'Idaho': 'Idaho', 'Illinois': 'Illinois', 'Indiana': 'Indiana', 'Iowa': 'Iowa',
            'Kansas': 'Kansas', 'Kentucky': 'Kentucky', 'Louisiana': 'Louisiana', 'Maine': 'Maine',
            'Maryland': 'Maryland', 'Massachusetts': 'Massachusetts', 'Michigan': 'Michigan',
            'Minnesota': 'Minnesota', 'Mississippi': 'Mississippi', 'Missouri': 'Missouri',
            'Montana': 'Montana', 'Nebraska': 'Nebraska', 'Nevada': 'Nevada', 'New Hampshire': 'New Hampshire',
            'New Jersey': 'New Jersey', 'New Mexico': 'New Mexico', 'New York': 'New York',
            'North Carolina': 'North Carolina', 'North Dakota': 'North Dakota', 'Ohio': 'Ohio',
            'Oklahoma': 'Oklahoma', 'Oregon': 'Oregon', 'Pennsylvania': 'Pennsylvania',
            'Rhode Island': 'Rhode Island', 'South Carolina': 'South Carolina', 'South Dakota': 'South Dakota',
            'Tennessee': 'Tennessee', 'Texas': 'Texas', 'Utah': 'Utah', 'Vermont': 'Vermont',
            'Virginia': 'Virginia', 'Washington': 'Washington', 'West Virginia': 'West Virginia',
            'Wisconsin': 'Wisconsin', 'Wyoming': 'Wyoming'
        }

    def pdf_to_images(self, pdf_path: str, dpi: int = 300) -> List[Image.Image]:
        """
        Convert PDF pages to high-quality images
        
        Args:
            pdf_path: Path to the PDF file
            dpi: Resolution for conversion (default 300)
            
        Returns:
            List of PIL Images
        """
        if not self.pdf2image_available:
            print("Error: pdf2image not available. Cannot convert PDF to images.")
            return []
        
        try:
            images = self.convert_from_path(pdf_path, dpi=dpi)
            return images
        except Exception as e:
            print(f"Error converting PDF to images: {e}")
            return []

    def preprocess_image(self, image: Image.Image) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Preprocess image: deskew, crop, denoise, enhance
        
        Args:
            image: PIL Image to preprocess
            
        Returns:
            Tuple of (processed_image, metadata)
        """
        try:
            # Convert PIL to OpenCV format
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Deskew image
            coords = np.column_stack(np.where(cv_image > 0))
            angle = cv2.minAreaRect(coords)[-1]
            
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
                
            (h, w) = cv_image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            deskewed = cv2.warpAffine(cv_image, M, (w, h), 
                                      flags=cv2.INTER_CUBIC, 
                                      borderMode=cv2.BORDER_REPLICATE)
            
            # Auto-crop document boundary
            gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edged = cv2.Canny(blur, 50, 150)
            
            contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(largest_contour)
                cropped = deskewed[y:y+h, x:x+w]
            else:
                cropped = deskewed
                
            # Denoise and enhance contrast
            enhanced = cv2.fastNlMeansDenoisingColored(cropped, None, 10, 10, 7, 21)
            lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            # Convert back to PIL
            processed_image = Image.fromarray(cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB))
            
            metadata = {
                "deskew_angle": angle,
                "dimensions": processed_image.size,
                "preprocessing_steps": ["deskew", "crop", "denoise", "contrast_enhance"]
            }
            
            return processed_image, metadata
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return image, {"error": str(e)}

    def classify_document(self, image: Image.Image) -> Dict[str, Any]:
        """
        Classify document type using image classifier
        
        Args:
            image: PIL Image to classify
            
        Returns:
            Classification result with confidence scores
        """
        # Placeholder for actual classification
        # In practice, this would use CLIP/ViT model
        return {
            "document_type": "unknown",
            "confidence": 0.0,
            "issuing_state": "unknown",
            "state_confidence": 0.0
        }

    def kosmos_ocr(self, image: Image.Image) -> Dict[str, Any]:
        """
        Run Kosmos-2.5 OCR on image (placeholder implementation)
        
        Args:
            image: PIL Image to process
            
        Returns:
            OCR results with structured output
        """
        # Placeholder for Kosmos-2.5 integration
        # In practice, this would call the Kosmos model with appropriate prompts
        return {
            "text_blocks": [],
            "classification": {
                "document_type": "unknown",
                "issuing_state": "unknown"
            },
            "extracted_fields": {
                "last_name": "",
                "first_name": "",
                "dob": "",
                "gender": "",
                "id_number": "",
                "issuer": "",
                "state": ""
            },
            "confidence_scores": {}
        }

    def paddle_ocr_extraction(self, image: Image.Image) -> List[Dict[str, Any]]:
        """
        Extract text using PaddleOCR
        
        Args:
            image: PIL Image to process
            
        Returns:
            List of text blocks with coordinates and confidence
        """
        # Check if PaddleOCR is available
        if self.paddle_ocr is None:
            print("Warning: PaddleOCR not initialized. Returning empty results.")
            return []
            
        try:
            # Convert PIL to OpenCV format
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Run PaddleOCR
            result = self.paddle_ocr.ocr(cv_image, cls=True)
            
            text_blocks = []
            if result[0] is not None:
                for line in result[0]:
                    box = line[0]
                    text = line[1][0]
                    confidence = line[1][1]
                    
                    text_blocks.append({
                        "text": text,
                        "bbox": box,
                        "confidence": confidence
                    })
                    
            return text_blocks
        except Exception as e:
            print(f"Error running PaddleOCR: {e}")
            return []

    def easy_ocr_extraction(self, image: Image.Image) -> List[Dict[str, Any]]:
        """
        Extract text using EasyOCR
        
        Args:
            image: PIL Image to process
            
        Returns:
            List of text blocks with coordinates and confidence
        """
        # Check if EasyOCR is available
        if self.easy_ocr is None:
            print("Warning: EasyOCR not initialized. Returning empty results.")
            return []
            
        try:
            # Convert PIL to numpy array
            np_image = np.array(image)
            
            # Run EasyOCR
            results = self.easy_ocr.readtext(np_image)
            
            text_blocks = []
            for (bbox, text, confidence) in results:
                text_blocks.append({
                    "text": text,
                    "bbox": bbox,
                    "confidence": confidence
                })
                
            return text_blocks
        except Exception as e:
            print(f"Error running EasyOCR: {e}")
            return []

    def tesseract_ocr_extraction(self, image: Image.Image) -> List[Dict[str, Any]]:
        """
        Extract text using Tesseract OCR
        
        Args:
            image: PIL Image to process
            
        Returns:
            List of text blocks with coordinates and confidence
        """
        # Check if pytesseract is available
        if not self.pytesseract_available:
            print("Warning: pytesseract not available. Returning empty results.")
            return []
            
        try:
            # Convert PIL to OpenCV format
            cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Run Tesseract
            data = self.pytesseract.image_to_data(cv_image, output_type=self.pytesseract.Output.DICT)
            
            text_blocks = []
            n_boxes = len(data['text'])
            for i in range(n_boxes):
                if int(data['conf'][i]) > 0:  # Only include confident detections
                    text_blocks.append({
                        "text": data['text'][i],
                        "bbox": [
                            (data['left'][i], data['top'][i]),
                            (data['left'][i] + data['width'][i], data['top'][i]),
                            (data['left'][i] + data['width'][i], data['top'][i] + data['height'][i]),
                            (data['left'][i], data['top'][i] + data['height'][i])
                        ],
                        "confidence": data['conf'][i] / 100.0
                    })
                    
            return text_blocks
        except Exception as e:
            print(f"Error running Tesseract OCR: {e}")
            return []

    def merge_ocr_results(self, kosmos_result: Dict, paddle_result: List[Dict], 
                         easy_result: List[Dict], tesseract_result: List[Dict]) -> Dict[str, Any]:
        """
        Merge results from multiple OCR engines
        
        Args:
            kosmos_result: Results from Kosmos-2.5
            paddle_result: Results from PaddleOCR
            easy_result: Results from EasyOCR
            tesseract_result: Results from Tesseract
            
        Returns:
            Merged OCR results with confidence scores
        """
        try:
            # Combine all results with source tags
            all_blocks = []
            
            for block in paddle_result:
                block["source"] = "paddle"
                all_blocks.append(block)
                
            for block in easy_result:
                block["source"] = "easy"
                all_blocks.append(block)
                
            for block in tesseract_result:
                block["source"] = "tesseract"
                all_blocks.append(block)
                
            # Add Kosmos results
            for block in kosmos_result.get("text_blocks", []):
                block["source"] = "kosmos"
                all_blocks.append(block)
                
            # Merge overlapping blocks based on IoU
            merged_text_blocks = []
            processed_indices = set()
            
            for i, block1 in enumerate(all_blocks):
                if i in processed_indices:
                    continue
                    
                # Start with current block
                merged_block = block1.copy()
                merged_sources = {block1["source"]}
                
                # Check for overlapping blocks
                for j, block2 in enumerate(all_blocks):
                    if j <= i or j in processed_indices:
                        continue
                        
                    # Calculate IoU
                    if "bbox" in block1 and "bbox" in block2:
                        try:
                            iou = calculate_iou(block1["bbox"], block2["bbox"])
                            if iou > 0.5:  # IoU threshold for merging
                                # Merge text based on confidence
                                if block2.get("confidence", 0) > merged_block.get("confidence", 0):
                                    merged_block["text"] = block2["text"]
                                    merged_block["confidence"] = block2["confidence"]
                                
                                # Add source to set
                                merged_sources.add(block2["source"])
                                processed_indices.add(j)
                        except Exception as e:
                            print(f"Warning: Error calculating IoU: {e}")
                
                # Add merged sources info
                merged_block["sources"] = list(merged_sources)
                merged_text_blocks.append(merged_block)
                processed_indices.add(i)
                
            return {
                "text_blocks": merged_text_blocks,
                "kosmos_fields": kosmos_result.get("extracted_fields", {}),
                "confidence_scores": kosmos_result.get("confidence_scores", {})
            }
        except Exception as e:
            print(f"Error merging OCR results: {e}")
            return {
                "text_blocks": [],
                "kosmos_fields": {},
                "confidence_scores": {}
            }

    def extract_fields(self, merged_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract structured fields using rule-based and ML approaches
        
        Args:
            merged_results: Merged OCR results
            
        Returns:
            Structured field extraction results
        """
        try:
            extracted_fields = {
                "last_name": "",
                "first_name": "",
                "dob": "",
                "gender": "",
                "id_number": "",
                "issuer": "",
                "state": "",
                "full_text": ""
            }
            
            # Extract full text
            text_blocks = merged_results.get("text_blocks", [])
            full_text = " ".join([block["text"] for block in text_blocks])
            extracted_fields["full_text"] = full_text
            
            # Enhanced name extraction
            # Look for patterns like "Patient Name: Bond; Jerry" or "Name: Bond, Jerry"
            name_patterns = [
                r'(?:Patient\s+)?Name\s*[:\-]?\s*([A-Za-z]+)\s*[;,]\s*([A-Za-z]+)',
                r'(?:Patient\s+)?Name\s*[:\-]?\s*([A-Za-z]+)\s+([A-Za-z]+)',
                r'Name\s*[:\-]?\s*([A-Za-z]+)\s*[;,]\s*([A-Za-z]+)',
                r'Name\s*[:\-]?\s*([A-Za-z]+)\s+([A-Za-z]+)'
            ]
            
            for pattern in name_patterns:
                matches = re.findall(pattern, full_text, re.IGNORECASE)
                if matches:
                    # Found a match, use the first one
                    last_name = matches[0][0].strip()
                    first_name = matches[0][1].strip()
                    extracted_fields["last_name"] = last_name
                    extracted_fields["first_name"] = first_name
                    break
            
            # Use NLP for named entity recognition as fallback
            if (not extracted_fields["first_name"] or not extracted_fields["last_name"]) and self.nlp:
                try:
                    doc = self.nlp(full_text)
                    persons = [ent for ent in doc.ents if ent.label_ == "PERSON"]
                    if persons:
                        # Simple heuristic: assume first person is the name
                        name_parts = persons[0].text.split()
                        if len(name_parts) >= 2:
                            extracted_fields["first_name"] = name_parts[0]
                            extracted_fields["last_name"] = " ".join(name_parts[1:])
                except Exception as e:
                    print(f"Warning: Error in NLP processing: {e}")
            
            # Apply regex patterns for specific fields
            # DOB patterns
            dob_patterns = [
                r'\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b',
                r'\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',
                r'DOB\s*[:\-]?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
            ]
            
            for pattern in dob_patterns:
                matches = re.findall(pattern, full_text, re.IGNORECASE)
                if matches:
                    # Validate date format
                    if validate_date_format(matches[0]):
                        extracted_fields["dob"] = matches[0]
                    break
                    
            # Gender patterns
            gender_patterns = {
                r'\b(M|F|Male|Female)\b': {'M': 'M', 'F': 'F', 'Male': 'M', 'Female': 'F'},
                r'Gender\s*[:\-]?\s*(M|F|Male|Female)': {'M': 'M', 'F': 'F', 'Male': 'M', 'Female': 'F'}
            }
            
            for pattern, mapping in gender_patterns.items():
                matches = re.findall(pattern, full_text, re.IGNORECASE)
                if matches:
                    extracted_fields["gender"] = mapping.get(matches[0], matches[0])
                    break
                    
            # ID number patterns (SSN pattern)
            id_patterns = [
                r'\b(\d{3}-\d{2}-\d{4})\b',  # SSN pattern
                r'(?:SSN|MRN)\s*[:\-]?\s*(\d{3}-\d{2}-\d{4})',
                r'(?:Last\s+4\s+of\s+SSN|SSN)\s*[;:]\s*xxx-xx-(\d{4})'
            ]
            
            for pattern in id_patterns:
                matches = re.findall(pattern, full_text, re.IGNORECASE)
                if matches:
                    extracted_fields["id_number"] = matches[0]
                    break
                    
            # Try to detect state
            extracted_fields["state"] = self.detect_state(full_text)
            
            # Merge with Kosmos fields
            kosmos_fields = merged_results.get("kosmos_fields", {})
            for key, value in kosmos_fields.items():
                if key in extracted_fields and not extracted_fields[key]:
                    extracted_fields[key] = value
                    
            return extracted_fields
        except Exception as e:
            print(f"Error extracting fields: {e}")
            return {
                "last_name": "",
                "first_name": "",
                "dob": "",
                "gender": "",
                "id_number": "",
                "issuer": "",
                "state": "",
                "full_text": ""
            }

    def detect_state(self, text: str) -> str:
        """
        Detect issuing state from text
        
        Args:
            text: Full text to analyze
            
        Returns:
            Detected state name or abbreviation
        """
        try:
            # Look for state names or abbreviations in the text
            for abbrev, full_name in self.state_mappings.items():
                if abbrev in text or full_name in text:
                    return full_name
                    
            return "Unknown"
        except Exception as e:
            print(f"Error detecting state: {e}")
            return "Unknown"

    def postprocess_results(self, extracted_fields: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize and validate extracted fields
        
        Args:
            extracted_fields: Raw extracted fields
            
        Returns:
            Normalized and validated fields
        """
        try:
            processed_fields = extracted_fields.copy()
            
            # Normalize names
            if processed_fields["last_name"]:
                processed_fields["last_name"] = processed_fields["last_name"].title().strip()
                
            if processed_fields["first_name"]:
                processed_fields["first_name"] = processed_fields["first_name"].title().strip()
                
            # Normalize DOB to ISO format
            if processed_fields["dob"]:
                # Simple normalization - in practice, would use date parsing library
                dob = processed_fields["dob"]
                # Try to convert MM/DD/YYYY or DD/MM/YYYY to YYYY-MM-DD
                if '/' in dob:
                    parts = dob.split('/')
                    if len(parts) == 3:
                        if len(parts[2]) == 4:  # YYYY-MM-DD format
                            processed_fields["dob"] = f"{parts[2]}-{parts[0].zfill(2)}-{parts[1].zfill(2)}"
                        else:  # MM/DD/YY format
                            year = f"19{parts[2]}" if int(parts[2]) > 50 else f"20{parts[2]}"
                            processed_fields["dob"] = f"{year}-{parts[0].zfill(2)}-{parts[1].zfill(2)}"
                            
            # Normalize gender
            gender = processed_fields["gender"].lower()
            if gender in ['m', 'male']:
                processed_fields["gender"] = "M"
            elif gender in ['f', 'female']:
                processed_fields["gender"] = "F"
            elif gender:
                processed_fields["gender"] = gender.upper()
                
            return processed_fields
        except Exception as e:
            print(f"Error postprocessing results: {e}")
            return extracted_fields

    def process_document(self, file_path: str) -> Dict[str, Any]:
        """
        Main pipeline function to process a document
        
        Args:
            file_path: Path to PDF or image file
            
        Returns:
            Complete processing results
        """
        print(f"Processing document: {file_path}")
        
        results = {
            "document_path": file_path,
            "pages": []
        }
        
        # Handle PDF conversion
        if file_path.lower().endswith('.pdf'):
            if not self.pdf2image_available:
                print("Error: PDF processing not available. pdf2image is not installed.")
                return results
                
            try:
                images = self.pdf_to_images(file_path)
                print(f"Converted PDF to {len(images)} images")
            except Exception as e:
                print(f"Error converting PDF to images: {e}")
                return results
        else:
            # Assume it's an image file
            try:
                images = [Image.open(file_path)]
                print(f"Loaded image file: {file_path}")
            except Exception as e:
                print(f"Error opening image file: {e}")
                return results
            
        # Process each page
        for i, image in enumerate(images):
            print(f"Processing page {i+1}")
            page_result = {
                "page_number": i + 1,
                "original_dimensions": image.size
            }
            
            # Preprocess image
            try:
                processed_image, preprocessing_metadata = self.preprocess_image(image)
                page_result["preprocessing"] = preprocessing_metadata
            except Exception as e:
                print(f"Error preprocessing image: {e}")
                page_result["preprocessing"] = {}
                processed_image = image  # Use original image if preprocessing fails
            
            # Classify document
            try:
                classification = self.classify_document(processed_image)
                page_result["classification"] = classification
            except Exception as e:
                print(f"Error classifying document: {e}")
                page_result["classification"] = {
                    "document_type": "unknown",
                    "confidence": 0.0,
                    "issuing_state": "unknown",
                    "state_confidence": 0.0
                }
            
            # Run OCR engines
            kosmos_result = self.kosmos_ocr(processed_image)
            
            # Only run PaddleOCR if available
            if self.paddle_ocr:
                try:
                    paddle_result = self.paddle_ocr_extraction(processed_image)
                    print(f"PaddleOCR found {len(paddle_result)} text blocks")
                except Exception as e:
                    print(f"Error running PaddleOCR: {e}")
                    paddle_result = []
            else:
                paddle_result = []
                print("Skipping PaddleOCR (not available)")
                
            # Run EasyOCR if available
            if self.easy_ocr:
                try:
                    easy_result = self.easy_ocr_extraction(processed_image)
                    print(f"EasyOCR found {len(easy_result)} text blocks")
                except Exception as e:
                    print(f"Error running EasyOCR: {e}")
                    easy_result = []
            else:
                easy_result = []
                print("Skipping EasyOCR (not available)")
                
            # Run Tesseract OCR if available
            if self.pytesseract_available:
                try:
                    tesseract_result = self.tesseract_ocr_extraction(processed_image)
                    print(f"Tesseract OCR found {len(tesseract_result)} text blocks")
                except Exception as e:
                    print(f"Error running Tesseract OCR: {e}")
                    tesseract_result = []
            else:
                tesseract_result = []
                print("Skipping Tesseract OCR (not available)")
            
            page_result["ocr_results"] = {
                "kosmos": kosmos_result,
                "paddle": paddle_result,
                "easy": easy_result,
                "tesseract": tesseract_result
            }
            
            # Merge OCR results
            try:
                merged_results = self.merge_ocr_results(
                    kosmos_result, paddle_result, easy_result, tesseract_result
                )
                page_result["merged_ocr"] = merged_results
                print(f"Merged OCR results: {len(merged_results.get('text_blocks', []))} text blocks")
            except Exception as e:
                print(f"Error merging OCR results: {e}")
                page_result["merged_ocr"] = {
                    "text_blocks": [],
                    "kosmos_fields": {},
                    "confidence_scores": {}
                }
            
            # Extract fields
            try:
                extracted_fields = self.extract_fields(merged_results)
                page_result["extracted_fields"] = extracted_fields
            except Exception as e:
                print(f"Error extracting fields: {e}")
                page_result["extracted_fields"] = {}
            
            # Postprocess results
            try:
                processed_fields = self.postprocess_results(extracted_fields)
                page_result["processed_fields"] = processed_fields
            except Exception as e:
                print(f"Error postprocessing results: {e}")
                page_result["processed_fields"] = {}
            
            results["pages"].append(page_result)
            
        # Aggregate multi-page results
        if len(results["pages"]) > 1:
            try:
                results["aggregated_fields"] = self.aggregate_multi_page_results(results["pages"])
            except Exception as e:
                print(f"Error aggregating multi-page results: {e}")
                results["aggregated_fields"] = {}
        else:
            results["aggregated_fields"] = results["pages"][0]["processed_fields"] if results["pages"] else {}
            
        print("Document processing completed")
        return results

    def aggregate_multi_page_results(self, pages: List[Dict]) -> Dict[str, Any]:
        """
        Aggregate results from multiple pages
        
        Args:
            pages: List of page results
            
        Returns:
            Aggregated fields
        """
        try:
            # Simple aggregation - take the most confident non-empty values
            aggregated = {}
            fields = ["last_name", "first_name", "dob", "gender", "id_number", "issuer", "state"]
            
            for field in fields:
                # Collect all non-empty values for this field
                values = [page["processed_fields"].get(field, "") for page in pages]
                non_empty_values = [v for v in values if v]
                
                if non_empty_values:
                    # For now, just take the first non-empty value
                    # In practice, would implement more sophisticated aggregation
                    aggregated[field] = non_empty_values[0]
                else:
                    aggregated[field] = ""
                    
            return aggregated
        except Exception as e:
            print(f"Error aggregating multi-page results: {e}")
            return {}

# Example usage
if __name__ == "__main__":
    processor = DocumentProcessor()
    # results = processor.process_document("path/to/document.pdf")
    # print(json.dumps(results, indent=2))