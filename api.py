"""
FastAPI application for document processing pipeline
"""

import os
from typing import List
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import tempfile
import shutil
from pipeline import DocumentProcessor

app = FastAPI(
    title="Document Processing API",
    description="API for extracting structured information from ID, insurance, and medical documents",
    version="1.0.0"
)

# Initialize document processor
processor = DocumentProcessor()

class ProcessingResponse(BaseModel):
    """Response model for document processing"""
    success: bool
    document_path: str
    aggregated_fields: dict
    page_count: int
    message: str = None

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Document Processing API is running"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.post("/process-document", response_model=ProcessingResponse)
async def process_document(file: UploadFile = File(...)):
    """
    Process a document file (PDF, JPG, PNG) and extract structured information
    
    Args:
        file: Uploaded document file
        
    Returns:
        Processing results with extracted fields
    """
    # Validate file type
    allowed_extensions = ['.pdf', '.jpg', '.jpeg', '.png']
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Allowed types: {', '.join(allowed_extensions)}"
        )
    
    # Save uploaded file temporarily
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp_file:
            shutil.copyfileobj(file.file, tmp_file)
            tmp_file_path = tmp_file.name
            
        # Process document
        results = processor.process_document(tmp_file_path)
        
        # Clean up temporary file
        os.unlink(tmp_file_path)
        
        return ProcessingResponse(
            success=True,
            document_path=file.filename,
            aggregated_fields=results.get("aggregated_fields", {}),
            page_count=len(results.get("pages", [])),
            message="Document processed successfully"
        )
        
    except Exception as e:
        # Clean up temporary file in case of error
        if 'tmp_file_path' in locals():
            try:
                os.unlink(tmp_file_path)
            except:
                pass
                
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )

@app.post("/process-batch")
async def process_batch(files: List[UploadFile] = File(...)):
    """
    Process multiple document files
    
    Args:
        files: List of uploaded document files
        
    Returns:
        List of processing results
    """
    results = []
    
    for file in files:
        try:
            result = await process_document(file)
            results.append(result)
        except Exception as e:
            results.append({
                "success": False,
                "document_path": file.filename,
                "error": str(e)
            })
            
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8082)