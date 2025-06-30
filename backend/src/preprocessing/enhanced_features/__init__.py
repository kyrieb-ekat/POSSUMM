#!/usr/bin/env python3
"""
Enhanced Features Package for POSSUMM
Modular paleographic feature extraction system
"""

from .base_extractor import BaseFeatureExtractor, FeatureExtractorFactory, extract_features_with_extractor
from .realistic_extractor import RealisticPaleographicExtractor
from .legacy_extractor import LegacyFeatureExtractor

# Register extractors with factory
FeatureExtractorFactory.register_extractor('realistic', RealisticPaleographicExtractor)
FeatureExtractorFactory.register_extractor('legacy', LegacyFeatureExtractor)

# Convenience functions for backward compatibility
def extract_features(img, extractor_type='realistic', dataset_type='global', return_dict=False, **kwargs):
    """
    Main feature extraction function with extractor selection
    
    Args:
        img: PIL Image in RGB format
        extractor_type: 'realistic', 'legacy', or other registered extractor
        dataset_type: 'global' or 'local'
        return_dict: Whether to return dict or list
        **kwargs: Additional arguments passed to extractor
        
    Returns:
        Feature dictionary or list
    """
    return extract_features_with_extractor(
        img, extractor_type, dataset_type, return_dict, **kwargs
    )

def get_available_extractors():
    """Get list of available feature extractors"""
    return FeatureExtractorFactory.list_extractors()

def get_feature_info(extractor_type='realistic', dataset_type='global'):
    """
    Get information about features for a specific extractor
    
    Args:
        extractor_type: Type of extractor
        dataset_type: 'global' or 'local'
        
    Returns:
        Dictionary with feature information
    """
    extractor = FeatureExtractorFactory.create_extractor(extractor_type, dataset_type)
    
    return {
        'extractor_name': extractor.__class__.__name__,
        'dataset_type': dataset_type,
        'num_features': extractor.get_feature_count(),
        'feature_names': extractor.get_feature_names(),
        'extractor_config': extractor.config
    }

# Package metadata
__version__ = "1.0.0"
__author__ = "POSSUMM Team"
__description__ = "Enhanced paleographic feature extraction for medieval manuscript analysis"

# Export main classes and functions
__all__ = [
    'BaseFeatureExtractor',
    'FeatureExtractorFactory', 
    'RealisticPaleographicExtractor',
    'LegacyFeatureExtractor',
    'extract_features',
    'extract_features_with_extractor',
    'get_available_extractors',
    'get_feature_info'
]