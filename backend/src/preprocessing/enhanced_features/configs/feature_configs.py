#!/usr/bin/env python3
"""
Feature Configuration for Enhanced Features Package
Centralized configuration for different feature extraction approaches
"""

from typing import Dict, Any, List

# Feature extractor configurations
EXTRACTOR_CONFIGS = {
    'realistic': {
        'description': 'Script-tradition focused feature extraction with curvelet analysis',
        'global': {
            'num_features': 30,
            'include_layout': True,
            'include_curvelet': True,
            'focus': 'script_tradition_discrimination'
        },
        'local': {
            'num_features': 28,
            'include_layout': False,
            'include_curvelet': True,
            'focus': 'neume_level_analysis'
        }
    },
    'legacy': {
        'description': 'Original 6-feature paleographic analysis',
        'global': {
            'num_features': 6,
            'include_layout': False,
            'include_curvelet': False,
            'focus': 'backward_compatibility'
        },
        'local': {
            'num_features': 6,
            'include_layout': False,
            'include_curvelet': False,
            'focus': 'backward_compatibility'
        }
    }
}

# Feature categories and their purposes
FEATURE_CATEGORIES = {
    'core': {
        'description': 'Basic structural features (margins, ink density, line detection)',
        'count': 6,
        'robust_to_condition': True
    },
    'texture': {
        'description': 'Texture analysis focused on writing style',
        'count': 3,
        'robust_to_condition': True,
        'note': 'Removed GLCM features due to condition dependency'
    },
    'component': {
        'description': 'Connected component analysis for shape characteristics',
        'count': 6,
        'robust_to_condition': True
    },
    'spatial': {
        'description': 'Spatial pattern and organization analysis',
        'count': 5,
        'robust_to_condition': True
    },
    'stroke': {
        'description': 'Stroke orientation and morphological analysis',
        'count': 5,
        'robust_to_condition': True,
        'note': 'Includes stroke_orientation_variance for script tradition analysis'
    },
    'curvelet': {
        'description': 'Multi-scale directional pattern analysis',
        'count': 3,
        'robust_to_condition': True,
        'note': 'NEW: Advanced directional analysis for script discrimination'
    },
    'layout': {
        'description': 'Page-level layout analysis (global only)',
        'count': 2,
        'robust_to_condition': True,
        'global_only': True
    }
}

# Script discrimination expectations
SCRIPT_DISCRIMINATION_PROFILES = {
    'st_gall': {
        'horizontal_line_density': 'low',
        'stroke_orientation_variance': 'high',
        'angular_vs_curved_ratio': 'low',
        'curvelet_directional_energy': 'low',
        'edge_density': 'medium'
    },
    'square': {
        'horizontal_line_density': 'high',
        'stroke_orientation_variance': 'low',
        'angular_vs_curved_ratio': 'medium-high',
        'curvelet_directional_energy': 'high',
        'edge_density': 'high'
    },
    'beneventan': {
        'horizontal_line_density': 'medium',
        'stroke_orientation_variance': 'low-medium',
        'angular_vs_curved_ratio': 'high',
        'curvelet_directional_energy': 'high',
        'edge_density': 'high'
    },
    'hispanic': {
        'horizontal_line_density': 'medium',
        'stroke_orientation_variance': 'medium',
        'angular_vs_curved_ratio': 'medium',
        'curvelet_directional_energy': 'medium',
        'edge_density': 'medium'
    }
}

def get_extractor_config(extractor_type: str, dataset_type: str) -> Dict[str, Any]:
    """
    Get configuration for specific extractor and dataset type
    
    Args:
        extractor_type: 'realistic' or 'legacy'
        dataset_type: 'global' or 'local'
        
    Returns:
        Configuration dictionary
    """
    if extractor_type not in EXTRACTOR_CONFIGS:
        raise ValueError(f"Unknown extractor type: {extractor_type}")
    
    if dataset_type not in ['global', 'local']:
        raise ValueError(f"Dataset type must be 'global' or 'local', got {dataset_type}")
    
    return EXTRACTOR_CONFIGS[extractor_type][dataset_type]

def get_expected_features_for_script(script_name: str) -> Dict[str, str]:
    """
    Get expected feature characteristics for a script
    
    Args:
        script_name: Name of script ('st_gall', 'square', 'beneventan', 'hispanic')
        
    Returns:
        Dictionary of feature expectations
    """
    return SCRIPT_DISCRIMINATION_PROFILES.get(script_name, {})

def list_available_extractors() -> List[str]:
    """List available extractor types"""
    return list(EXTRACTOR_CONFIGS.keys())

def get_feature_category_info() -> Dict[str, Dict[str, Any]]:
    """Get information about feature categories"""
    return FEATURE_CATEGORIES

def validate_configuration() -> bool:
    """Validate that all configurations are consistent"""
    
    # Check that feature counts match
    realistic_global_count = sum([
        cat['count'] for cat in FEATURE_CATEGORIES.values()
        if not cat.get('global_only', False)
    ]) + FEATURE_CATEGORIES['layout']['count']
    
    realistic_local_count = sum([
        cat['count'] for cat in FEATURE_CATEGORIES.values()
        if not cat.get('global_only', False)
    ])
    
    expected_global = EXTRACTOR_CONFIGS['realistic']['global']['num_features']
    expected_local = EXTRACTOR_CONFIGS['realistic']['local']['num_features']
    
    if realistic_global_count != expected_global:
        print(f"Error: Global feature count mismatch: {realistic_global_count} != {expected_global}")
        return False
    
    if realistic_local_count != expected_local:
        print(f"Error: Local feature count mismatch: {realistic_local_count} != {expected_local}")
        return False
    
    print("✅ Configuration validation passed")
    return True

if __name__ == "__main__":
    print("Enhanced Features Configuration")
    print("=" * 40)
    
    # Validate configuration
    validate_configuration()
    
    # Show available extractors
    print(f"\nAvailable extractors: {list_available_extractors()}")
    
    # Show feature breakdown
    print(f"\nFeature categories:")
    for category, info in FEATURE_CATEGORIES.items():
        global_only = " (global only)" if info.get('global_only') else ""
        print(f"  {category}: {info['count']} features{global_only}")
        if 'note' in info:
            print(f"    Note: {info['note']}")
    
    # Show script profiles
    print(f"\nScript discrimination profiles:")
    for script, profile in SCRIPT_DISCRIMINATION_PROFILES.items():
        print(f"  {script}:")
        for feature, expectation in list(profile.items())[:3]:
            print(f"    {feature}: {expectation}")