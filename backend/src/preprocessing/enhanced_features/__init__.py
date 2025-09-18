#!/usr/bin/env python3
"""
Enhanced Features Package for POSSUMM
Modular paleographic feature extraction system
"""

from __future__ import annotations

from typing import Dict, List, Any
from PIL import Image

from .base_extractor import (
    BaseFeatureExtractor,
    FeatureExtractorFactory,
    extract_features_with_extractor,
)

# Optional imports (keep package robust if some extractors are not present)
try:
    from .realistic_extractor import RealisticPaleographicExtractor
except Exception:
    RealisticPaleographicExtractor = None  # type: ignore

try:
    from .legacy_extractor import LegacyFeatureExtractor
except Exception:
    LegacyFeatureExtractor = None  # type: ignore


def _safe_register(name: str, cls) -> None:
    """Register extractor only if available and not already registered."""
    if cls is None:
        return
    current = FeatureExtractorFactory.list_extractors()
    if name not in current:
        FeatureExtractorFactory.register_extractor(name, cls)


# Register extractors with factory (idempotent)
_safe_register('realistic', RealisticPaleographicExtractor)
_safe_register('legacy', LegacyFeatureExtractor)


# Convenience functions for backward compatibility
def extract_features(
    img: Image.Image,
    extractor_type: str = 'realistic',
    dataset_type: str = 'global',
    return_dict: bool = False,
    **kwargs: Any
):
    """
    Main feature extraction function with extractor selection.

    Args:
        img: PIL Image (RGB recommended)
        extractor_type: 'realistic', 'legacy', or other registered extractor
        dataset_type: 'global' or 'local'
        return_dict: Whether to return dict or list
        **kwargs: Passed through to extractor constructor
    """
    return extract_features_with_extractor(
        img, extractor_type, dataset_type, return_dict, **kwargs
    )


def get_available_extractors() -> List[str]:
    """Get list of available feature extractors."""
    return FeatureExtractorFactory.list_extractors()


def get_feature_info(
    extractor_type: str = 'realistic',
    dataset_type: str = 'global'
) -> Dict[str, Any]:
    """
    Get feature info for a specific extractor/dataset_type.
    """
    extractor = FeatureExtractorFactory.create_extractor(extractor_type, dataset_type)
    return {
        'extractor_name': extractor.__class__.__name__,
        'dataset_type': dataset_type,
        'num_features': extractor.get_feature_count(),
        'feature_names': extractor.get_feature_names(),
        'extractor_config': extractor.config,
    }


def get_feature_schema(
    extractor_type: str = 'realistic',
    dataset_type: str = 'global'
) -> Dict[str, Any]:
    """
    Return a minimal schema (ordered names + count) for downstream assertions.
    """
    extractor = FeatureExtractorFactory.create_extractor(extractor_type, dataset_type)
    names = extractor.get_feature_names()
    return {'dataset_type': dataset_type, 'count': len(names), 'names': names}


def validate_extractor(
    extractor_type: str = 'realistic',
    dataset_type: str = 'global'
) -> bool:
    """
    Run the extractor's light self-test to catch environment issues early.
    """
    extractor = FeatureExtractorFactory.create_extractor(extractor_type, dataset_type)
    return extractor.validate_implementation()


# Package metadata
__version__ = "1.0.1"  # bumped for realistic_extractor & base_extractor revisions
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
    'get_feature_info',
    'get_feature_schema',
    'validate_extractor',
    '__version__',
    '__author__',
    '__description__',
]
