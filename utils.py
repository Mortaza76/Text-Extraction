"""
Utility functions for the document processing pipeline
"""

import re
import json
from typing import Dict, List, Any, Tuple
import cv2
import numpy as np

def calculate_iou(box1: List[Tuple[float, float]], box2: List[Tuple[float, float]]) -> float:
    """
    Calculate Intersection over Union (IoU) of two bounding boxes
    
    Args:
        box1: First bounding box as list of 4 (x,y) tuples
        box2: Second bounding box as list of 4 (x,y) tuples
        
    Returns:
        IoU value between 0 and 1
    """
    # Convert to numpy arrays
    box1 = np.array(box1)
    box2 = np.array(box2)
    
    # Get rectangle coordinates
    x1_min, y1_min = np.min(box1, axis=0)
    x1_max, y1_max = np.max(box1, axis=0)
    
    x2_min, y2_min = np.min(box2, axis=0)
    x2_max, y2_max = np.max(box2, axis=0)
    
    # Calculate intersection
    inter_x_min = max(x1_min, x2_min)
    inter_y_min = max(y1_min, y2_min)
    inter_x_max = min(x1_max, x2_max)
    inter_y_max = min(y1_max, y2_max)
    
    # Check if there's an intersection
    if inter_x_min >= inter_x_max or inter_y_min >= inter_y_max:
        return 0.0
    
    # Calculate areas
    inter_area = (inter_x_max - inter_x_min) * (inter_y_max - inter_y_min)
    area1 = (x1_max - x1_min) * (y1_max - y1_min)
    area2 = (x2_max - x2_min) * (y2_max - y2_min)
    
    # Calculate IoU
    union_area = area1 + area2 - inter_area
    iou = inter_area / union_area if union_area > 0 else 0.0
    
    return iou

def normalize_text(text: str) -> str:
    """
    Normalize text by removing extra whitespace and special characters
    
    Args:
        text: Input text to normalize
        
    Returns:
        Normalized text
    """
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text.strip())
    
    # Remove special characters but keep alphanumeric, spaces, and common punctuation
    text = re.sub(r'[^\w\s\-.,/]', '', text)
    
    return text

def validate_date_format(date_str: str) -> bool:
    """
    Validate if string matches common date formats
    
    Args:
        date_str: Date string to validate
        
    Returns:
        True if valid date format, False otherwise
    """
    date_patterns = [
        r'^\d{1,2}/\d{1,2}/\d{2,4}$',  # MM/DD/YYYY or DD/MM/YYYY
        r'^\d{1,2}-\d{1,2}-\d{2,4}$',  # MM-DD-YYYY or DD-MM-YYYY
        r'^\d{4}/\d{1,2}/\d{1,2}$',    # YYYY/MM/DD
        r'^\d{4}-\d{1,2}-\d{1,2}$',    # YYYY-MM-DD
    ]
    
    for pattern in date_patterns:
        if re.match(pattern, date_str):
            return True
            
    return False

def validate_ssn(ssn: str) -> bool:
    """
    Validate if string matches SSN format
    
    Args:
        ssn: SSN string to validate
        
    Returns:
        True if valid SSN format, False otherwise
    """
    # Remove any non-digit characters for checking
    digits_only = re.sub(r'\D', '', ssn)
    
    # Check if it's 9 digits
    if len(digits_only) != 9:
        return False
        
    # Check for invalid patterns
    if digits_only == '000000000' or digits_only == '111111111' or digits_only == '222222222':
        return False
        
    # Check for area number 666 or 900-999
    area_number = int(digits_only[:3])
    if area_number == 666 or (area_number >= 900 and area_number <= 999):
        return False
        
    return True

def calculate_confidence_score(ocr_confidence: float, format_match: bool, 
                              context_match: bool) -> float:
    """
    Calculate combined confidence score based on multiple factors
    
    Args:
        ocr_confidence: Confidence from OCR engine (0-1)
        format_match: Whether the extracted text matches expected format
        context_match: Whether the text matches contextual expectations
        
    Returns:
        Combined confidence score (0-1)
    """
    # Weighted combination of factors
    weights = {
        'ocr': 0.6,
        'format': 0.25,
        'context': 0.15
    }
    
    score = (ocr_confidence * weights['ocr'] + 
             (1.0 if format_match else 0.0) * weights['format'] + 
             (1.0 if context_match else 0.0) * weights['context'])
             
    return min(1.0, max(0.0, score))

def format_field_for_output(field_name: str, field_value: str) -> str:
    """
    Format field value based on field type
    
    Args:
        field_name: Name of the field
        field_value: Value of the field
        
    Returns:
        Formatted field value
    """
    if field_name == 'dob':
        # Try to format DOB consistently
        if validate_date_format(field_value):
            # In a real implementation, we would parse and reformat the date
            return field_value
            
    elif field_name == 'gender':
        # Normalize gender values
        gender_map = {
            'm': 'M', 'male': 'M',
            'f': 'F', 'female': 'F'
        }
        return gender_map.get(field_value.lower(), field_value)
        
    elif field_name in ['last_name', 'first_name']:
        # Title case names
        return field_value.title()
        
    return field_value

def merge_text_blocks(blocks: List[Dict[str, Any]], iou_threshold: float = 0.5) -> List[Dict[str, Any]]:
    """
    Merge overlapping text blocks based on IoU threshold
    
    Args:
        blocks: List of text blocks with bbox information
        iou_threshold: IoU threshold for merging
        
    Returns:
        List of merged text blocks
    """
    if not blocks:
        return []
        
    # Sort blocks by confidence (descending)
    sorted_blocks = sorted(blocks, key=lambda x: x.get('confidence', 0), reverse=True)
    merged_blocks = []
    
    while sorted_blocks:
        current_block = sorted_blocks.pop(0)
        merged_text = current_block['text']
        merged_bbox = current_block['bbox']
        max_confidence = current_block.get('confidence', 0)
        
        # Check for overlapping blocks
        i = 0
        while i < len(sorted_blocks):
            other_block = sorted_blocks[i]
            iou = calculate_iou(merged_bbox, other_block['bbox'])
            
            if iou >= iou_threshold:
                # Merge blocks
                other_text = other_block['text']
                other_confidence = other_block.get('confidence', 0)
                
                # Simple concatenation - in practice, would consider spatial arrangement
                if other_confidence > max_confidence:
                    merged_text = other_text + ' ' + merged_text
                    max_confidence = other_confidence
                else:
                    merged_text = merged_text + ' ' + other_text
                    
                # Update bounding box to encompass both
                merged_bbox = merge_bounding_boxes(merged_bbox, other_block['bbox'])
                
                # Remove merged block
                sorted_blocks.pop(i)
            else:
                i += 1
                
        # Add merged block to results
        current_block['text'] = merged_text
        current_block['bbox'] = merged_bbox
        current_block['confidence'] = max_confidence
        merged_blocks.append(current_block)
        
    return merged_blocks

def merge_bounding_boxes(box1: List[Tuple[float, float]], box2: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """
    Merge two bounding boxes into one that encompasses both
    
    Args:
        box1: First bounding box
        box2: Second bounding box
        
    Returns:
        Merged bounding box
    """
    # Convert to numpy arrays for easier manipulation
    box1 = np.array(box1)
    box2 = np.array(box2)
    
    # Find min and max coordinates
    min_coords = np.minimum(np.min(box1, axis=0), np.min(box2, axis=0))
    max_coords = np.maximum(np.max(box1, axis=0), np.max(box2, axis=0))
    
    # Return as list of tuples [(x1,y1), (x2,y1), (x2,y2), (x1,y2)]
    return [
        (min_coords[0], min_coords[1]),
        (max_coords[0], min_coords[1]),
        (max_coords[0], max_coords[1]),
        (min_coords[0], max_coords[1])
    ]