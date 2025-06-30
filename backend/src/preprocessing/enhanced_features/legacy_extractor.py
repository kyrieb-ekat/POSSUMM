#!/usr/bin/env python3
"""
Legacy Feature Extractor for POSSUMM
Maintains compatibility with original 6-feature extraction
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Any
import logging

from .base_extractor import BaseFeatureExtractor

logger = logging.getLogger(__name__)

class LegacyFeatureExtractor(BaseFeatureExtractor):
    """
    Legacy feature extractor that maintains compatibility with original POSSUMM features
    Extracts the original 6 paleographic features for backward compatibility
    """
    
    def _load_config(self, **kwargs) -> Dict[str, Any]:
        """Load configuration for legacy extractor"""
        return {
            'num_features': 6,
            'feature_type': 'legacy',
            'description': 'Original 6-feature paleographic analysis'
        }
    
    def _initialize_feature_names(self) -> List[str]:
        """Initialize feature names for legacy extractor"""
        return [
            'staffline_confidence',
            'text_ratio', 
            'top_margin',
            'bottom_margin',
            'left_margin',
            'right_margin'
        ]
    
    def extract_features(self, img: Image.Image) -> Dict[str, float]:
        """
        Extract the original 6 paleographic features
        
        Args:
            img: PIL Image in RGB format
            
        Returns:
            Dictionary with 6 feature values
        """
        try:
            # Prepare image
            gray, binary = self._prepare_image(img)
            height, width = gray.shape
            
            # 1. Staff line confidence
            staffline_confidence = self._detect_staffline_confidence(gray)
            
            # 2. Text ratio
            text_ratio = np.sum(binary > 0) / (height * width)
            
            # 3-6. Margin measurements
            margins = self._calculate_margins(binary)
            
            features = {
                'staffline_confidence': staffline_confidence,
                'text_ratio': text_ratio,
                'top_margin': margins['top'],
                'bottom_margin': margins['bottom'],
                'left_margin': margins['left'],
                'right_margin': margins['right']
            }
            
            return self._validate_features(features)
            
        except Exception as e:
            logger.error(f"Legacy feature extraction failed: {e}")
            return {name: 0.0 for name in self.feature_names}
    
    def _detect_staffline_confidence(self, gray: np.ndarray) -> float:
        """
        Detect horizontal staff lines and return confidence score
        Original implementation from feature_extraction.py
        """
        try:
            # Use Hough Line Transform to detect horizontal lines
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=80)
            
            if lines is not None:
                # Count nearly horizontal lines
                horizontal_lines = 0
                for line in lines:
                    rho, theta = line[0]
                    angle = theta * 180 / np.pi
                    if abs(angle) < 10 or abs(angle - 180) < 10:  # Nearly horizontal
                        horizontal_lines += 1
                
                # Normalize by image width (expected staff lines per unit width)
                confidence = min(1.0, horizontal_lines / (gray.shape[1] / 100))
                return confidence
            return 0.0
        except Exception as e:
            logger.warning(f"Staff line detection failed: {e}")
            return 0.0
    
    def _calculate_margins(self, binary: np.ndarray) -> Dict[str, float]:
        """
        Calculate relative margin sizes
        Original implementation from feature_extraction.py
        """
        try:
            height, width = binary.shape
            
            # Find content bounds
            coords = np.column_stack(np.where(binary > 0))
            if len(coords) == 0:
                return {'top': 0.0, 'bottom': 0.0, 'left': 0.0, 'right': 0.0}
            
            min_row, min_col = coords.min(axis=0)
            max_row, max_col = coords.max(axis=0)
            
            return {
                'top': min_row / height,
                'bottom': (height - max_row - 1) / height,
                'left': min_col / width,
                'right': (width - max_col - 1) / width
            }
        except Exception as e:
            logger.warning(f"Margin calculation failed: {e}")
            return {'top': 0.0, 'bottom': 0.0, 'left': 0.0, 'right': 0.0}


# Backward compatibility function
def extract_paleographic_features(img: Image.Image, return_dict: bool = False):
    """
    Backward compatible function that returns original 6 features
    Maintains compatibility with existing code
    
    Args:
        img: PIL Image in RGB format
        return_dict: Whether to return dict or list
        
    Returns:
        List of 6 feature values or dictionary with feature names
    """
    extractor = LegacyFeatureExtractor()
    
    if return_dict:
        return extractor.extract_features(img)
    else:
        return extractor.get_feature_vector(img)