"""
Test script for the document processing pipeline
"""

import os
import sys
import json

def test_pipeline():
    """Test the document processing pipeline"""
    print("Testing Document Processing Pipeline")
    print("=" * 40)
    
    # Try to import the DocumentProcessor
    try:
        from pipeline import DocumentProcessor
        print("Successfully imported DocumentProcessor")
    except Exception as e:
        print(f"Error importing DocumentProcessor: {e}")
        return
    
    # Initialize processor
    try:
        processor = DocumentProcessor()
        print("Successfully initialized DocumentProcessor")
    except Exception as e:
        print(f"Error initializing DocumentProcessor: {e}")
        return
    
    # Test preprocessing functions
    print("\n1. Testing preprocessing functions...")
    
    # Test state detection
    try:
        test_text = "California Driver License Department of Motor Vehicles"
        detected_state = processor.detect_state(test_text)
        print(f"   Detected state: {detected_state}")
    except Exception as e:
        print(f"   Error in state detection: {e}")
    
    # Test field extraction with sample text
    print("\n2. Testing field extraction...")
    sample_results = {
        "text_blocks": [
            {"text": "John Doe", "bbox": [[0, 0], [100, 0], [100, 50], [0, 50]], "confidence": 0.95},
            {"text": "DOB: 01/15/1980", "bbox": [[0, 60], [100, 60], [100, 110], [0, 110]], "confidence": 0.90},
            {"text": "Gender: M", "bbox": [[0, 120], [100, 120], [100, 170], [0, 170]], "confidence": 0.85}
        ],
        "kosmos_fields": {},
        "confidence_scores": {}
    }
    
    try:
        extracted_fields = processor.extract_fields(sample_results)
        print("   Extracted fields:")
        for field, value in extracted_fields.items():
            print(f"     {field}: {value}")
    except Exception as e:
        print(f"   Error in field extraction: {e}")
    
    # Test postprocessing
    print("\n3. Testing postprocessing...")
    try:
        processed_fields = processor.postprocess_results(extracted_fields)
        print("   Processed fields:")
        for field, value in processed_fields.items():
            print(f"     {field}: {value}")
    except Exception as e:
        print(f"   Error in postprocessing: {e}")
    
    print("\nPipeline test completed!")

if __name__ == "__main__":
    test_pipeline()