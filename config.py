"""
Configuration settings for the document processing pipeline
"""

import os
from typing import Optional

class Config:
    """Application configuration"""
    
    # API settings
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", 8080))
    
    # Processing settings
    DEFAULT_DPI: int = int(os.getenv("DEFAULT_DPI", 300))
    ENABLE_KOSMOS: bool = os.getenv("ENABLE_KOSMOS", "false").lower() == "true"
    ENABLE_PADDLE_OCR: bool = os.getenv("ENABLE_PADDLE_OCR", "true").lower() == "true"
    ENABLE_EASY_OCR: bool = os.getenv("ENABLE_EASY_OCR", "true").lower() == "true"
    ENABLE_TESSERACT: bool = os.getenv("ENABLE_TESSERACT", "true").lower() == "true"
    
    # Model paths (if using local models)
    KOSMOS_MODEL_PATH: Optional[str] = os.getenv("KOSMOS_MODEL_PATH")
    PADDLE_OCR_MODEL_PATH: Optional[str] = os.getenv("PADDLE_OCR_MODEL_PATH")
    
    # Processing thresholds
    CONFIDENCE_THRESHOLD_AUTO_ACCEPT: float = float(os.getenv("CONFIDENCE_THRESHOLD_AUTO_ACCEPT", 0.95))
    CONFIDENCE_THRESHOLD_REVIEW: float = float(os.getenv("CONFIDENCE_THRESHOLD_REVIEW", 0.80))
    
    # Storage settings
    TEMP_DIR: str = os.getenv("TEMP_DIR", "/tmp/docproc")
    OUTPUT_DIR: str = os.getenv("OUTPUT_DIR", "./output")
    
    # Security settings
    MAX_FILE_SIZE: int = int(os.getenv("MAX_FILE_SIZE", 10 * 1024 * 1024))  # 10MB
    ALLOWED_ORIGINS: list = os.getenv("ALLOWED_ORIGINS", "*").split(",")

# Create config instance
config = Config()