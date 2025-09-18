# Document Processing Pipeline

A robust, practical, end-to-end pipeline for extracting structured information from ID cards, insurance cards, and medical face sheets.

---

## Overview

This pipeline is designed to automate the extraction of structured data from various document types, such as ID cards, insurance cards, and medical face sheets. It leverages a hybrid approach combining state-of-the-art multimodal models, traditional OCR engines, and rule-based/ML field extraction to maximize accuracy and reliability.

---

## How It Works: Detailed Pipeline Description

### 1. **Document Ingestion**
   - **Supported Formats:** PDF, JPG, PNG.
   - **PDF Handling:** PDFs are converted to high-quality images (300 DPI) using libraries such as `pdf2image` or `PyMuPDF`.
   - **Image Handling:** Images are loaded directly.

### 2. **Preprocessing**
   - **Deskewing:** Corrects rotated or skewed images using OpenCV or PIL.
   - **Cropping:** Optionally crops out borders or irrelevant regions.
   - **Denoising & Enhancement:** Applies filters to reduce noise and enhance contrast for better OCR accuracy.

### 3. **Document Classification**
   - **Purpose:** Determines the document type (driver license, insurance card, facesheet, or other).
   - **Method:** Uses a vision transformer (ViT) or CLIP model for fast, accurate classification.
   - **State Detection:** For IDs, a classifier predicts the issuing state.

### 4. **Primary OCR Extraction**
   - **Model:** Kosmos-2.5 (Microsoft) - a multimodal large language model.
   - **Function:** Extracts text and spatial coordinates (bounding boxes) for each detected field.
   - **Advantage:** Structured output, robust to layout variations, and can reason about ambiguous fields.

### 5. **Secondary OCR Extraction**
   - **Engines:** PaddleOCR (primary traditional OCR), EasyOCR, and Tesseract (fallbacks).
   - **Purpose:** Provides redundancy and cross-verification for text extraction.
   - **Process:** Each engine processes the image; results are compared for consistency.

### 6. **Result Merging**
   - **IoU-Based Matching:** Text boxes from different OCR engines are matched using Intersection-over-Union (IoU).
   - **Voting:** For overlapping boxes, the most confident or most frequent text is selected.
   - **Confidence Scoring:** Each field is assigned a confidence score based on OCR agreement and model certainty.

### 7. **Field Extraction**
   - **Hybrid Approach:** Combines rule-based parsing (regex, keyword matching) with ML-based Named Entity Recognition (spaCy transformer pipeline).
   - **Fields Extracted:** Last name, first name, DOB, gender, ID number, policy number, etc.
   - **Normalization:** Dates, names, and numbers are standardized for downstream use.

### 8. **Postprocessing & Validation**
   - **Validation:** Checks for valid date formats, ID patterns, and cross-field consistency.
   - **Final Confidence:** Aggregates confidence scores and flags low-confidence fields for review.

---

## Features

- Multi-format document support (PDF, JPG, PNG)
- Hybrid OCR approach using multiple engines:
  - Kosmos-2.5 (primary multimodal OCR)
  - PaddleOCR (traditional OCR)
  - EasyOCR (fallback OCR)
  - Tesseract (fallback OCR)
- Document classification (driver license, insurance card, facesheet, other)
- Issuing state detection
- Structured field extraction (last name, first name, DOB, gender, ID number, etc.)
- Confidence scoring and validation
- RESTful API for easy integration

---

## Dependencies

- **Python 3.8+**
- **FastAPI**: REST API framework
- **pdf2image** or **PyMuPDF**: PDF to image conversion
- **Pillow (PIL)**: Image processing
- **OpenCV**: Image preprocessing (deskew, denoise)
- **PaddleOCR**: Traditional OCR engine
- **EasyOCR**: Fallback OCR engine
- **Tesseract**: Fallback OCR engine (requires `tesseract-ocr` system package)
- **Kosmos-2.5**: Multimodal LLM (requires access to model weights or API)
- **spaCy**: NLP and NER (with `en_core_web_trf` transformer model)
- **CLIP/ViT**: Document classification (via `transformers` or `open_clip`)
- **NumPy, scikit-learn**: Utility functions, confidence scoring
- **uvicorn**: ASGI server for FastAPI
- **python-dotenv**: Environment variable management

Install all dependencies with:
```bash
pip install -r requirements.txt
```
and for spaCy transformer model:
```bash
python -m spacy download en_core_web_trf
```

---

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Mortaza76/Text-Extraction.git
   cd Text-Extraction
   ```

2. **Activate the virtual environment:**
   ```bash
   source bell/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download spaCy model** (optional but recommended):
   ```bash
   python -m spacy download en_core_web_trf
   ```

---

## Usage

### Running the API Server

```bash
python api.py
```

The API will be available at `http://localhost:8080`

### API Endpoints

- `GET /` - Root endpoint
- `GET /health` - Health check
- `POST /process-document` - Process a single document
- `POST /process-batch` - Process multiple documents

### Example API Call

```bash
curl -X POST "http://localhost:8080/process-document" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@path/to/document.pdf"
```

### Direct Pipeline Usage

```python
from pipeline import DocumentProcessor

processor = DocumentProcessor()
results = processor.process_document("path/to/document.pdf")
print(results)
```

---

## Model Recommendations

- **Primary OCR**: Kosmos-2.5 (Microsoft) - for structured output and reasoning
- **Traditional OCR**: PaddleOCR - for robust character recognition
- **Fallback OCR**: EasyOCR or Tesseract - for specific failure modes
- **Classification**: CLIP/ViT - for document type and state detection
- **NER**: spaCy with transformer pipeline - for field classification

---

## Configuration

The application can be configured using environment variables. See [config.py](config.py) for available options.

---

## Evaluation Metrics

- Character Error Rate (CER) and Word Error Rate (WER) for raw OCR
- Field-level accuracy for structured extraction
- State extraction accuracy
- End-to-end automation rate

---

## Privacy & Compliance

All documents are treated as sensitive personal data:
- Encryption at rest/in transit
- Limited retention
- Access logging
- Consider on-prem or VPC deployment for regulated data

---

## Development

### Project Structure

```
.
├── api.py              # FastAPI application
├── pipeline.py         # Main document processing pipeline
├── utils.py            # Utility functions
├── config.py           # Configuration settings
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

### Adding New Features

1. Extend the pipeline in [pipeline.py](pipeline.py)
2. Add new endpoints in [api.py](api.py) if needed
3. Update [requirements.txt](requirements.txt) for new dependencies

---

This project is free to use and explore, dm me on my website Mortaza76.github.io for collaboration or any queries I might be able to entertain.
