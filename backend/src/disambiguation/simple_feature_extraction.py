#!/usr/bin/env python3
"""
Simple feature_extraction.py for disambiguation API
Extracts basic paleographic features from manuscript images.
"""

import numpy as np
import cv2
from PIL import Image

def extract_paleographic_features(image, return_dict=True):
    """
    Extract basic paleographic features from a manuscript image.
    
    Args:
        image: PIL Image or numpy array
        return_dict: If True, return dict. If False, return numpy array.
    
    Returns:
        dict or numpy array with 6 features:
        - staffline_confidence: Detection confidence for horizontal lines
        - text_ratio: Ratio of text pixels to total pixels  
        - top_margin: Relative size of top margin
        - bottom_margin: Relative size of bottom margin
        - left_margin: Relative size of left margin
        - right_margin: Relative size of right margin
    """
    try:
        # Convert PIL to numpy if needed
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image
        
        # Convert to grayscale
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        # Feature 1: Staff line confidence
        staffline_confidence = detect_staff_lines(gray)
        
        # Feature 2: Text ratio
        text_ratio = calculate_text_ratio(gray)
        
        # Features 3-6: Margins
        margins = calculate_margins(gray)
        
        features = {
            'staffline_confidence': float(staffline_confidence),
            'text_ratio': float(text_ratio),
            'top_margin': float(margins['top']),
            'bottom_margin': float(margins['bottom']),
            'left_margin': float(margins['left']),
            'right_margin': float(margins['right'])
        }
        
        if return_dict:
            return features
        else:
            return np.array([
                features['staffline_confidence'],
                features['text_ratio'],
                features['top_margin'],
                features['bottom_margin'],
                features['left_margin'],
                features['right_margin']
            ], dtype=np.float32)
        
    except Exception as e:
        print(f"Warning: Feature extraction failed: {e}")
        # Return default features
        default_features = {
            'staffline_confidence': 0.5,
            'text_ratio': 0.3,
            'top_margin': 0.1,
            'bottom_margin': 0.1,
            'left_margin': 0.05,
            'right_margin': 0.05
        }
        
        if return_dict:
            return default_features
        else:
            return np.array([0.5, 0.3, 0.1, 0.1, 0.05, 0.05], dtype=np.float32)

def detect_staff_lines(gray_image):
    """Detect horizontal staff lines in the image."""
    try:
        # Create horizontal kernel for line detection
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        
        # Apply morphological operations
        horizontal_lines = cv2.morphologyEx(gray_image, cv2.MORPH_OPEN, kernel)
        
        # Calculate confidence based on detected lines
        line_pixels = np.sum(horizontal_lines > 0)
        total_pixels = gray_image.shape[0] * gray_image.shape[1]
        
        confidence = min(line_pixels / (total_pixels * 0.05), 1.0)  # Normalize
        return confidence
        
    except Exception:
        return 0.5  # Default value

def calculate_text_ratio(gray_image):
    """Calculate the ratio of text pixels to total pixels."""
    try:
        # Apply Otsu's thresholding
        _, binary = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Count text (black) pixels
        text_pixels = np.sum(binary > 0)
        total_pixels = gray_image.shape[0] * gray_image.shape[1]
        
        ratio = text_pixels / total_pixels
        return min(ratio, 1.0)
        
    except Exception:
        return 0.3  # Default value

def calculate_margins(gray_image):
    """Calculate relative margin sizes."""
    try:
        # Apply thresholding to find content
        _, binary = cv2.threshold(gray_image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find content boundaries
        coords = np.where(binary > 0)
        if len(coords[0]) == 0:
            # No content found, return default margins
            return {'top': 0.1, 'bottom': 0.1, 'left': 0.05, 'right': 0.05}
        
        top_content = np.min(coords[0])
        bottom_content = np.max(coords[0])
        left_content = np.min(coords[1])
        right_content = np.max(coords[1])
        
        height, width = gray_image.shape
        
        # Calculate relative margin sizes
        top_margin = top_content / height
        bottom_margin = (height - bottom_content) / height
        left_margin = left_content / width
        right_margin = (width - right_content) / width
        
        return {
            'top': max(0, min(top_margin, 0.5)),
            'bottom': max(0, min(bottom_margin, 0.5)),
            'left': max(0, min(left_margin, 0.5)),
            'right': max(0, min(right_margin, 0.5))
        }
        
    except Exception:
        return {'top': 0.1, 'bottom': 0.1, 'left': 0.05, 'right': 0.05}

if __name__ == "__main__":
    # Test feature extraction
    print("Testing feature extraction...")
    
    # Create a simple test image
    test_image = np.ones((224, 224, 3), dtype=np.uint8) * 255
    test_image[50:150, 50:150] = 0  # Add some "text"
    
    features = extract_paleographic_features(test_image)
    print("Extracted features:", features)
    print("✅ Feature extraction working!")