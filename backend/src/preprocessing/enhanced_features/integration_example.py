#!/usr/bin/env python3
"""
Integration Example for Enhanced Features Package
Shows how to integrate the modular feature extraction system with existing preprocessing
"""

import os
import sys
from pathlib import Path
from PIL import Image
import argparse

# Add the parent directory to the path to import enhanced_features
sys.path.append(str(Path(__file__).parent.parent))

# Import the enhanced features package
from enhanced_features import (
    extract_features, 
    get_available_extractors, 
    get_feature_info,
    FeatureExtractorFactory
)

def demonstrate_usage():
    """Demonstrate various ways to use the enhanced features package"""
    
    print("🚀 Enhanced Features Package Demo")
    print("=" * 50)
    
    # Create a test image
    import numpy as np
    test_array = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
    
    # Add some structure to make it manuscript-like
    test_array[100:102, :, :] = 0  # Horizontal lines
    test_array[150:152, :, :] = 0
    test_array[200:202, :, :] = 0
    
    test_img = Image.fromarray(test_array)
    
    # 1. Show available extractors
    print("\n📋 Available Feature Extractors:")
    extractors = get_available_extractors()
    for extractor in extractors:
        print(f"  - {extractor}")
    
    # 2. Extract features using different extractors
    print("\n🔍 Feature Extraction Comparison:")
    
    for extractor_type in ['legacy', 'realistic']:
        print(f"\n--- {extractor_type.upper()} Extractor ---")
        
        # Get feature info
        info = get_feature_info(extractor_type, 'global')
        print(f"Features: {info['num_features']}")
        
        # Extract features (dictionary format)
        features_dict = extract_features(
            test_img, 
            extractor_type=extractor_type, 
            dataset_type='global',
            return_dict=True
        )
        
        # Show first few features
        feature_items = list(features_dict.items())[:5]
        for name, value in feature_items:
            print(f"  {name}: {value:.4f}")
        
        if len(feature_items) < len(features_dict):
            print(f"  ... and {len(features_dict) - 5} more features")
    
    # 3. Direct extractor usage
    print("\n🔧 Direct Extractor Usage:")
    
    # Create extractor instance
    extractor = FeatureExtractorFactory.create_extractor('realistic', 'global')
    print(f"Created: {extractor}")
    
    # Extract with metadata
    result = extractor.extract_with_metadata(test_img)
    print(f"Extraction time: {result['extraction_time_seconds']:.3f}s")
    print(f"Success: {result['extraction_success']}")
    print(f"Feature count: {result['num_features']}")
    
    # 4. Global vs Local comparison
    print("\n🌍 Global vs Local Feature Sets:")
    
    for dataset_type in ['global', 'local']:
        features = extract_features(
            test_img,
            extractor_type='realistic',
            dataset_type=dataset_type,
            return_dict=False  # Get as list
        )
        print(f"  {dataset_type}: {len(features)} features")


def integration_with_preprocessing():
    """Show how to integrate with existing preprocessing workflow"""
    
    print("\n🔗 Preprocessing Integration Example")
    print("=" * 40)
    
    # This is how you would modify your preprocessing script
    example_code = '''
# In your existing preprocess.py or ManuscriptPreprocessor class:

from enhanced_features import extract_features, get_feature_info

class EnhancedManuscriptPreprocessor(ManuscriptPreprocessor):
    def __init__(self, dataset_dir, output_dir, **kwargs):
        # Extract enhanced feature settings
        self.feature_extractor_type = kwargs.pop('feature_extractor', 'realistic')
        self.enhanced_features = kwargs.pop('enhanced_features', True)
        
        # Initialize parent
        super().__init__(dataset_dir, output_dir, **kwargs)
        
        # Configure features
        if self.enhanced_features:
            feature_info = get_feature_info(self.feature_extractor_type, self.dataset_type)
            self.num_features = feature_info['num_features']
            self.feature_names = feature_info['feature_names']
            print(f"Using {self.feature_extractor_type} extractor: {self.num_features} features")
        else:
            # Use legacy 6 features
            self.feature_extractor_type = 'legacy'
            self.num_features = 6
    
    def _extract_single_image_features(self, img_path, class_dir, subset):
        try:
            img = Image.open(img_path).convert('RGB')
            
            # Extract features using selected extractor
            features_dict = extract_features(
                img,
                extractor_type=self.feature_extractor_type,
                dataset_type=self.dataset_type,
                return_dict=True
            )
            
            features_vector = extract_features(
                img,
                extractor_type=self.feature_extractor_type,
                dataset_type=self.dataset_type,
                return_dict=False
            )
            
            # Store with metadata
            feature_data = {
                'features_vector': features_vector,
                'features_dict': features_dict,
                'feature_names': self.feature_names,
                'extractor_type': self.feature_extractor_type,
                'num_features': len(features_vector),
                'class_name': class_dir.lower(),
                # ... other metadata
            }
            
            self.features_db[os.path.basename(img_path)] = feature_data
            
        except Exception as e:
            logger.error(f"Feature extraction failed for {img_path}: {e}")
'''
    
    print("Example integration code:")
    print(example_code)


def command_line_interface():
    """Show command line interface integration"""
    
    print("\n💻 Command Line Integration")
    print("=" * 30)
    
    example_cli = '''
# Updated preprocessing command line arguments:

python preprocess.py \\
  --dataset_dir /path/to/dataset \\
  --output_dir /path/to/output \\
  --dataset_type global \\
  --enhanced_features \\
  --feature_extractor realistic \\
  --extract_features

# Command line options:
  --enhanced_features          # Enable enhanced feature extraction
  --feature_extractor STR      # Choose extractor: 'realistic', 'legacy'
  --dataset_type STR           # 'global' or 'local'
  
# Backward compatibility:
  # If --enhanced_features not specified, defaults to legacy 6 features
  # If --feature_extractor not specified, defaults to 'realistic'
'''
    
    print("Example command line usage:")
    print(example_cli)


def main():
    """Main demo function"""
    
    parser = argparse.ArgumentParser(description="Enhanced Features Package Demo")
    parser.add_argument('--demo_type', choices=['usage', 'integration', 'cli', 'all'], 
                       default='all', help='Type of demo to run')
    
    args = parser.parse_args()
    
    if args.demo_type in ['usage', 'all']:
        demonstrate_usage()
    
    if args.demo_type in ['integration', 'all']:
        integration_with_preprocessing()
    
    if args.demo_type in ['cli', 'all']:
        command_line_interface()
    
    print("\n✅ Demo completed!")
    print("\n📁 To use this in your project:")
    print("1. Copy the enhanced_features/ directory to your preprocessing/ folder")
    print("2. Update your preprocess.py to import from enhanced_features")
    print("3. Add command line arguments for feature extractor selection")
    print("4. Update your config.py to handle different feature counts")


if __name__ == "__main__":
    main()