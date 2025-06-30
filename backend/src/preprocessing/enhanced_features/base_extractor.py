#!/usr/bin/env python3
"""
Base Feature Extractor for POSSUMM Enhanced Features
Provides abstract interface and common utilities for all feature extractors
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Union, Optional, Any
from PIL import Image
import numpy as np
import cv2
import logging

logger = logging.getLogger(__name__)

class BaseFeatureExtractor(ABC):
    """
    Abstract base class for all paleographic feature extractors
    Defines the interface and provides common utilities
    """
    
    def __init__(self, dataset_type: str = 'global', **kwargs):
        self.dataset_type = dataset_type
        self.config = self._load_config(**kwargs)
        self.feature_names = self._initialize_feature_names()
        
        # Validation
        if dataset_type not in ['global', 'local']:
            raise ValueError(f"dataset_type must be 'global' or 'local', got {dataset_type}")
    
    @abstractmethod
    def extract_features(self, img: Image.Image) -> Dict[str, float]:
        """
        Extract features from image
        
        Args:
            img: PIL Image in RGB format
            
        Returns:
            Dictionary mapping feature names to float values
        """
        pass
    
    @abstractmethod
    def _initialize_feature_names(self) -> List[str]:
        """
        Initialize the ordered list of feature names for this extractor
        
        Returns:
            List of feature names in extraction order
        """
        pass
    
    @abstractmethod
    def _load_config(self, **kwargs) -> Dict[str, Any]:
        """
        Load configuration specific to this extractor
        
        Returns:
            Configuration dictionary
        """
        pass
    
    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names"""
        return self.feature_names.copy()
    
    def get_feature_count(self) -> int:
        """Get total number of features"""
        return len(self.feature_names)
    
    def get_feature_vector(self, img: Image.Image) -> List[float]:
        """
        Extract features and return as ordered list
        
        Args:
            img: PIL Image in RGB format
            
        Returns:
            List of feature values in order of feature_names
        """
        features_dict = self.extract_features(img)
        return [features_dict.get(name, 0.0) for name in self.feature_names]
    
    def extract_with_metadata(self, img: Image.Image, 
                            additional_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Extract features with comprehensive metadata
        
        Args:
            img: PIL Image in RGB format
            additional_metadata: Optional additional metadata to include
            
        Returns:
            Dictionary with features, metadata, and extraction info
        """
        import time
        from datetime import datetime
        
        start_time = time.time()
        
        try:
            features_dict = self.extract_features(img)
            features_vector = self.get_feature_vector(img)
            extraction_time = time.time() - start_time
            success = True
            error_message = None
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            features_dict = {name: 0.0 for name in self.feature_names}
            features_vector = [0.0] * len(self.feature_names)
            extraction_time = time.time() - start_time
            success = False
            error_message = str(e)
        
        result = {
            'features_dict': features_dict,
            'features_vector': features_vector,
            'feature_names': self.feature_names,
            'extractor_type': self.__class__.__name__,
            'dataset_type': self.dataset_type,
            'num_features': len(self.feature_names),
            'extraction_success': success,
            'extraction_time_seconds': extraction_time,
            'extraction_timestamp': datetime.now().isoformat(),
            'image_size': img.size,
            'image_mode': img.mode
        }
        
        if error_message:
            result['error_message'] = error_message
        
        if additional_metadata:
            result.update(additional_metadata)
        
        return result
    
    # Common utility methods available to all extractors
    
    def _prepare_image(self, img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert PIL image to OpenCV formats (grayscale and binary)
        
        Args:
            img: PIL Image in RGB format
            
        Returns:
            Tuple of (grayscale_array, binary_array)
        """
        # Convert to OpenCV format
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        
        # Create binary image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        return gray, binary
    
    def _validate_features(self, features: Dict[str, float]) -> Dict[str, float]:
        """
        Validate and clean feature values
        
        Args:
            features: Dictionary of feature values
            
        Returns:
            Cleaned feature dictionary
        """
        cleaned = {}
        for key, value in features.items():
            if np.isnan(value) or np.isinf(value):
                cleaned[key] = 0.0
                logger.warning(f"Invalid feature value for {key}: {value}, setting to 0.0")
            else:
                cleaned[key] = float(value)
        return cleaned
    
    def _safe_divide(self, numerator: float, denominator: float, default: float = 0.0) -> float:
        """
        Safe division with default value for zero denominator
        
        Args:
            numerator: Numerator value
            denominator: Denominator value  
            default: Default value if denominator is zero
            
        Returns:
            Division result or default value
        """
        if abs(denominator) < 1e-10:
            return default
        return numerator / denominator
    
    def _normalize_to_range(self, value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
        """
        Normalize value to specified range
        
        Args:
            value: Value to normalize
            min_val: Minimum value of range
            max_val: Maximum value of range
            
        Returns:
            Normalized value clamped to [min_val, max_val]
        """
        return max(min_val, min(max_val, value))
    
    def validate_implementation(self) -> bool:
        """
        Validate that the extractor implementation is correct
        
        Returns:
            True if implementation is valid
        """
        try:
            # Create a test image
            test_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            test_img = Image.fromarray(test_array)
            
            # Test feature extraction
            features = self.extract_features(test_img)
            feature_vector = self.get_feature_vector(test_img)
            
            # Validate output structure
            if not isinstance(features, dict):
                logger.error("extract_features must return a dictionary")
                return False
            
            if len(feature_vector) != len(self.feature_names):
                logger.error(f"Feature vector length {len(feature_vector)} != feature names length {len(self.feature_names)}")
                return False
            
            # Validate all features are numbers
            for name, value in features.items():
                if not isinstance(value, (int, float)) or np.isnan(value) or np.isinf(value):
                    logger.error(f"Invalid feature value for {name}: {value}")
                    return False
            
            logger.info(f"{self.__class__.__name__} validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return False
    
    def __str__(self) -> str:
        return f"{self.__class__.__name__}(dataset_type='{self.dataset_type}', num_features={len(self.feature_names)})"
    
    def __repr__(self) -> str:
        return self.__str__()


class FeatureExtractorFactory:
    """
    Factory class for creating feature extractors
    """
    
    _extractors = {}
    
    @classmethod
    def register_extractor(cls, name: str, extractor_class: type):
        """Register a new extractor type"""
        if not issubclass(extractor_class, BaseFeatureExtractor):
            raise ValueError(f"Extractor must inherit from BaseFeatureExtractor")
        cls._extractors[name] = extractor_class
    
    @classmethod
    def create_extractor(cls, name: str, dataset_type: str = 'global', **kwargs) -> BaseFeatureExtractor:
        """Create an extractor instance by name"""
        if name not in cls._extractors:
            available = list(cls._extractors.keys())
            raise ValueError(f"Unknown extractor '{name}'. Available: {available}")
        
        extractor_class = cls._extractors[name]
        return extractor_class(dataset_type=dataset_type, **kwargs)
    
    @classmethod
    def list_extractors(cls) -> List[str]:
        """List available extractor names"""
        return list(cls._extractors.keys())


# Utility function for backward compatibility
def extract_features_with_extractor(img: Image.Image, 
                                   extractor_name: str = 'realistic',
                                   dataset_type: str = 'global',
                                   return_dict: bool = False,
                                   **kwargs) -> Union[List[float], Dict[str, float]]:
    """
    Extract features using specified extractor (backward compatibility function)
    
    Args:
        img: PIL Image in RGB format
        extractor_name: Name of extractor to use
        dataset_type: 'global' or 'local'
        return_dict: Whether to return dict or list
        **kwargs: Additional arguments for extractor
        
    Returns:
        Feature dictionary or list depending on return_dict
    """
    extractor = FeatureExtractorFactory.create_extractor(
        extractor_name, dataset_type, **kwargs
    )
    
    if return_dict:
        return extractor.extract_features(img)
    else:
        return extractor.get_feature_vector(img)