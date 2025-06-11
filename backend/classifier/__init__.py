"""
POSSUMM CLassifier Module

Core classification system for medieval manuscript analysis 
"""
from .classification import ModernizedClassifier, CLASS_NAMES
from .classification.feature_extraction import extract_paleographic_features

__version__ = "1.0.0"
__all__ = ["ModernizedClassifier", "CLASS_NAMES", "extract_paleographic_features"]
