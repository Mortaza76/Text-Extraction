"""
Test script for NER functionality in the document processing pipeline
"""

def test_ner_functionality():
    """Test NER functionality in the pipeline"""
    print("Testing NER functionality in document processing pipeline")
    print("=" * 55)
    
    try:
        from pipeline import DocumentProcessor
        print("✓ Successfully imported DocumentProcessor")
        
        # Create an instance
        processor = DocumentProcessor()
        print("✓ Successfully created DocumentProcessor instance")
        
        # Test field extraction with sample text that includes names
        print("\nTesting field extraction with names...")
        sample_results = {
            "text_blocks": [
                {"text": "John Doe", "bbox": [[0, 0], [100, 0], [100, 50], [0, 50]], "confidence": 0.95},
                {"text": "DOB: 01/15/1980", "bbox": [[0, 60], [100, 60], [100, 110], [0, 110]], "confidence": 0.90},
                {"text": "Gender: M", "bbox": [[0, 120], [100, 120], [100, 170], [0, 170]], "confidence": 0.85},
                {"text": "ID: S12345678", "bbox": [[0, 180], [100, 180], [100, 230], [0, 230]], "confidence": 0.92}
            ],
            "kosmos_fields": {},
            "confidence_scores": {}
        }
        
        extracted_fields = processor.extract_fields(sample_results)
        print("Extracted fields:")
        for field, value in extracted_fields.items():
            print(f"  {field}: {value}")
            
        # Check if name extraction worked
        if extracted_fields.get("first_name") or extracted_fields.get("last_name"):
            print("\n✓ Name extraction is working!")
        else:
            print("\n⚠ Name extraction is not working")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_ner_functionality()