"""
Test script for the document processing API
"""

import requests
import json

def test_api():
    """Test the document processing API"""
    print("Testing Document Processing API")
    print("=" * 35)
    
    # Test health endpoint
    try:
        response = requests.get("http://localhost:8080/health")
        print(f"Health check: {response.status_code} - {response.json()}")
    except Exception as e:
        print(f"Health check failed: {e}")
        return
    
    # Test root endpoint
    try:
        response = requests.get("http://localhost:8080/")
        print(f"Root endpoint: {response.status_code} - {response.json()}")
    except Exception as e:
        print(f"Root endpoint failed: {e}")
    
    print("\nAPI tests completed!")
    print("\nTo test document processing, you can use curl:")
    print("curl -X POST \"http://localhost:8080/process-document\" \\")
    print("     -H \"accept: application/json\" \\")
    print("     -H \"Content-Type: multipart/form-data\" \\")
    print("     -F \"file=@path/to/your/document.pdf\"")

if __name__ == "__main__":
    test_api()