"""
Test script to verify name extraction functionality
"""

from pipeline import DocumentProcessor

def test_name_extraction():
    """Test the name extraction with sample text"""
    processor = DocumentProcessor()
    
    # Sample text similar to what you provided
    sample_text = "ORLANDO HEALTH OH MELBOURNE HOSPITAL Orlando Health Melbourne Hospital Wound Center 250 N WICKHAM RD ZND FLR MELBOURNE FL 32935-8625 321-752-2786 Dept Fax: 321-633-7709 Patient Name: Bond; Jerry MRN: 5007733889 DOB: 10/17/1951 (73 y.o.) CSN: 200152177159 Last 4 of SSN; xxx-xx-9142"
    
    # Create a mock merged_results structure
    merged_results = {
        "text_blocks": [{"text": sample_text}],
        "kosmos_fields": {},
        "confidence_scores": {}
    }
    
    # Test field extraction
    extracted_fields = processor.extract_fields(merged_results)
    
    print("Extracted Fields:")
    print(f"  First Name: {extracted_fields['first_name']}")
    print(f"  Last Name: {extracted_fields['last_name']}")
    print(f"  DOB: {extracted_fields['dob']}")
    print(f"  Gender: {extracted_fields['gender']}")
    print(f"  State: {extracted_fields['state']}")
    print(f"  Full Text Length: {len(extracted_fields['full_text'])} characters")
    
    # Verify the results
    assert extracted_fields['first_name'] == 'Jerry', f"Expected 'Jerry', got '{extracted_fields['first_name']}'"
    assert extracted_fields['last_name'] == 'Bond', f"Expected 'Bond', got '{extracted_fields['last_name']}'"
    assert extracted_fields['dob'] == '10/17/1951', f"Expected '10/17/1951', got '{extracted_fields['dob']}'"
    
    print("\n✓ All tests passed!")

if __name__ == "__main__":
    test_name_extraction()