#!/usr/bin/env python3
"""
Enhanced Configuration Module for POSSUMM Features
Manages enhanced feature extraction configuration separately from main config.
"""

import os
import pickle
from typing import Dict, List, Tuple

# Import feature extraction utilities
try:
    from enhanced_feature_extraction import get_feature_count, get_feature_order, FEATURE_CONFIGS
    ENHANCED_EXTRACTION_AVAILABLE = True
except ImportError:
    print("⚠️ Enhanced feature extraction not available")
    ENHANCED_EXTRACTION_AVAILABLE = False

# Default configuration
DEFAULT_ENHANCED_FEATURES = True
DEFAULT_DATASET_TYPE = 'global'

class FeatureConfig:
    """Manages feature configuration for POSSUMM models."""
    
    def __init__(self):
        self.enhanced_features = DEFAULT_ENHANCED_FEATURES
        self.dataset_type = DEFAULT_DATASET_TYPE
        self.feature_dimension = 6  # Default to legacy
        self.feature_names = []
        
        if ENHANCED_EXTRACTION_AVAILABLE and self.enhanced_features:
            self.update_for_enhanced_features()
    
    def update_for_enhanced_features(self, dataset_type: str = None):
        """Update configuration for enhanced features."""
        if not ENHANCED_EXTRACTION_AVAILABLE:
            print("⚠️ Enhanced features not available, using legacy configuration")
            return
        
        if dataset_type:
            self.dataset_type = dataset_type
            
        self.feature_dimension = get_feature_count(self.dataset_type)
        self.feature_names = get_feature_order(self.dataset_type)
        self.enhanced_features = True
        
        print(f"🔧 Enhanced features configured:")
        print(f"   Dataset type: {self.dataset_type}")
        print(f"   Feature dimension: {self.feature_dimension}")
    
    def update_for_legacy_features(self):
        """Update configuration for legacy 6-feature extraction."""
        self.feature_dimension = 6
        self.feature_names = [
            "staffline_confidence", "text_ratio", "top_margin",
            "bottom_margin", "left_margin", "right_margin"
        ]
        self.enhanced_features = False
        
        print(f"🔧 Legacy features configured:")
        print(f"   Feature dimension: {self.feature_dimension}")
    
    def auto_detect_from_database(self, features_db_path: str):
        """Auto-detect configuration from existing features database."""
        if not os.path.exists(features_db_path):
            print(f"📁 No existing database found, using default enhanced configuration")
            if ENHANCED_EXTRACTION_AVAILABLE:
                self.update_for_enhanced_features()
            return
        
        try:
            with open(features_db_path, 'rb') as f:
                features_db = pickle.load(f)
            
            if not features_db:
                print(f"📁 Empty database, using default configuration")
                return
            
            # Analyze first sample
            sample_key = next(iter(features_db))
            sample_data = features_db[sample_key]
            
            if 'features_vector' in sample_data:
                detected_dim = len(sample_data['features_vector'])
                
                if detected_dim == 6:
                    print(f"📁 Detected legacy 6-feature database")
                    self.update_for_legacy_features()
                elif ENHANCED_EXTRACTION_AVAILABLE:
                    # Map dimension to dataset type
                    dim_to_type = {16: 'local', 20: 'global', 24: 'combined'}
                    dataset_type = dim_to_type.get(detected_dim, 'global')
                    
                    print(f"📁 Detected enhanced {detected_dim}-feature database ({dataset_type})")
                    self.update_for_enhanced_features(dataset_type)
                else:
                    print(f"📁 Unknown feature dimension: {detected_dim}")
                    
        except Exception as e:
            print(f"⚠️ Could not analyze database: {e}")
    
    def validate_compatibility(self, features_db_path: str) -> bool:
        """Validate database compatibility with current configuration."""
        if not os.path.exists(features_db_path):
            return False
        
        try:
            with open(features_db_path, 'rb') as f:
                features_db = pickle.load(f)
            
            if not features_db:
                return False
            
            sample_key = next(iter(features_db))
            sample_data = features_db[sample_key]
            detected_dim = len(sample_data.get('features_vector', []))
            
            if detected_dim != self.feature_dimension:
                print(f"⚠️ Dimension mismatch: expected {self.feature_dimension}, got {detected_dim}")
                return False
            
            print(f"✅ Database compatible: {detected_dim} features")
            return True
            
        except Exception as e:
            print(f"❌ Validation failed: {e}")
            return False
    
    def get_config_summary(self) -> Dict:
        """Get current configuration summary."""
        return {
            'enhanced_features': self.enhanced_features,
            'dataset_type': self.dataset_type,
            'feature_dimension': self.feature_dimension,
            'num_feature_names': len(self.feature_names),
            'available_types': list(FEATURE_CONFIGS.keys()) if ENHANCED_EXTRACTION_AVAILABLE else ['legacy']
        }

# Global instance
feature_config = FeatureConfig()

# Convenience functions
def configure_features(dataset_type: str = 'global', enhanced: bool = True, features_db_path: str = None):
    """Configure features with optional auto-detection."""
    global feature_config
    
    if features_db_path:
        feature_config.auto_detect_from_database(features_db_path)
    elif enhanced and ENHANCED_EXTRACTION_AVAILABLE:
        feature_config.update_for_enhanced_features(dataset_type)
    else:
        feature_config.update_for_legacy_features()

def get_feature_dimension() -> int:
    """Get current feature dimension."""
    return feature_config.feature_dimension

def get_feature_names() -> List[str]:
    """Get current feature names."""
    return feature_config.feature_names.copy()

def is_enhanced_features() -> bool:
    """Check if enhanced features are enabled."""
    return feature_config.enhanced_features

def validate_features_database(features_db_path: str) -> bool:
    """Validate features database compatibility."""
    return feature_config.validate_compatibility(features_db_path)

# Auto-configure on import
if __name__ != "__main__":
    # Try to auto-detect from environment or use defaults
    pass
