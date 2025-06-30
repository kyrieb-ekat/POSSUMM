#!/usr/bin/env python3
"""
Enhanced Preprocessing Integration for POSSUMM
Integrates the enhanced feature extraction with your existing preprocessing pipeline.
"""

import os
import pickle
import argparse
from pathlib import Path
from typing import Dict, Any
from PIL import Image

# Import your enhanced feature extraction
from enhanced_feature_extraction import (
    extract_enhanced_paleographic_features, 
    get_feature_count,
    get_feature_order,
    FEATURE_CONFIGS
)

# Import your existing preprocessing modules
import config
from preprocess import ManuscriptPreprocessor 

class FeatureEnhancedPreprocessor(ManuscriptPreprocessor):
    """
    Extended preprocessor that uses enhanced feature extraction.
    Inherits from your existing EnhancedPreprocessor but overrides feature extraction.
    """
    
    def __init__(self, dataset_dir: str, output_dir: str, **kwargs):
        # Filter out our custom kwargs before passing to parent
        enhanced_features = kwargs.pop('enhanced_features', True)
        dataset_type = kwargs.get('dataset_type', 'global')
        
        # Pass only the kwargs that ManuscriptPreprocessor expects
        super().__init__(dataset_dir, output_dir, **kwargs)
        
        # Set our enhanced features flag
        self.enhanced_features = enhanced_features
        self.dataset_type = dataset_type
        
        # Override feature configuration based on dataset type
        self.enhanced_features = kwargs.get('enhanced_features', True)
        if self.enhanced_features:
            feature_count = get_feature_count(self.dataset_type)
            print(f"🔧 Enhanced features enabled: {feature_count} features for {self.dataset_type}")
            # Update config to match new feature count
            config.EXPECTED_FEATURE_DIM = feature_count
            config.FEATURE_NAMES = get_feature_order(self.dataset_type)
        else:
            print("🔧 Using legacy 6-feature extraction")
    
    def _extract_single_image_features(self, img_path: str, class_dir: str, subset: str) -> None:
        """
        ENHANCED: Extract features using the new enhanced feature extraction.
        Overrides the parent method to use enhanced features.
        """
        try:
            # Load image
            img = Image.open(img_path).convert('RGB')
            
            if self.enhanced_features:
                # Use enhanced feature extraction
                features_dict = extract_enhanced_paleographic_features(
                    img, self.dataset_type, return_dict=True
                )
                features_vector = extract_enhanced_paleographic_features(
                    img, self.dataset_type, return_dict=False
                )
                
                # Store both formats for compatibility
                feature_data = {
                    'features_vector': features_vector,
                    'features_dict': features_dict,  # Named features for analysis
                    'class': class_dir.lower(),
                    'subset': subset,
                    'num_features': len(features_vector),
                    'feature_names': get_feature_order(self.dataset_type)
                }
            else:
                # Fall back to legacy feature extraction
                from feature_extraction import extract_paleographic_features
                features_vector = extract_paleographic_features(img)
                
                feature_data = {
                    'features_vector': features_vector,
                    'class': class_dir.lower(),
                    'subset': subset,
                    'num_features': len(features_vector)
                }
            
            # Add class index for training
            if class_dir.lower() in self.class_mapping:
                feature_data['class_index'] = self.class_mapping[class_dir.lower()]
                feature_data['class_name'] = class_dir.lower()
            
            # Store in database using filename as key
            img_filename = os.path.basename(img_path)
            self.features_db[img_filename] = feature_data
            
            if len(self.features_db) % 100 == 0:
                print(f"   Processed {len(self.features_db)} images...")
                
        except Exception as e:
            print(f"   ⚠️ Failed to extract features from {img_path}: {e}")

    def generate_feature_analysis_report(self) -> None:
        """
        Generate a comprehensive report on the extracted features.
        """
        if not self.features_db or not self.enhanced_features:
            print("No enhanced features to analyze")
            return
        
        print("\n📊 ENHANCED FEATURE ANALYSIS REPORT")
        print("=" * 50)
        
        # Get feature statistics
        feature_names = get_feature_order(self.dataset_type)
        feature_stats = {name: [] for name in feature_names}
        class_feature_stats = {}
        
        # Collect feature values by class
        for img_path, data in self.features_db.items():
            if 'features_dict' not in data:
                continue
                
            class_name = data.get('class', 'unknown')
            if class_name not in class_feature_stats:
                class_feature_stats[class_name] = {name: [] for name in feature_names}
            
            for feature_name, value in data['features_dict'].items():
                if feature_name in feature_stats:
                    feature_stats[feature_name].append(value)
                    class_feature_stats[class_name][feature_name].append(value)
        
        # Print overall statistics
        print(f"\n🔍 Overall Feature Statistics:")
        print(f"Total samples: {len(self.features_db)}")
        print(f"Feature dimension: {len(feature_names)}")
        
        # Most discriminative features
        import numpy as np
        feature_discrimination = {}
        
        for feature_name in feature_names:
            if feature_name not in feature_stats or len(feature_stats[feature_name]) == 0:
                continue
                
            # Calculate inter-class variance vs intra-class variance
            overall_mean = np.mean(feature_stats[feature_name])
            overall_var = np.var(feature_stats[feature_name])
            
            # Inter-class variance
            class_means = []
            for class_name in class_feature_stats:
                if feature_name in class_feature_stats[class_name] and class_feature_stats[class_name][feature_name]:
                    class_means.append(np.mean(class_feature_stats[class_name][feature_name]))
            
            if len(class_means) > 1:
                inter_class_var = np.var(class_means)
                # Discrimination score (higher = more discriminative)
                discrimination = inter_class_var / (overall_var + 1e-8)
                feature_discrimination[feature_name] = discrimination
        
        # Sort features by discrimination power
        sorted_features = sorted(feature_discrimination.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\n🎯 Most Discriminative Features (top 10):")
        for i, (feature_name, score) in enumerate(sorted_features[:10]):
            print(f"   {i+1:2d}. {feature_name}: {score:.4f}")
        
        # Class-specific analysis
        print(f"\n📋 Class-Specific Feature Analysis:")
        for class_name in sorted(class_feature_stats.keys()):
            if class_name == 'unknown':
                continue
            print(f"\n   {class_name.upper()}:")
            
            # Find distinctive features for this class
            class_distinctive = []
            for feature_name in feature_names:
                if (feature_name in class_feature_stats[class_name] and 
                    class_feature_stats[class_name][feature_name] and
                    feature_name in feature_stats and feature_stats[feature_name]):
                    
                    class_mean = np.mean(class_feature_stats[class_name][feature_name])
                    overall_mean = np.mean(feature_stats[feature_name])
                    difference = abs(class_mean - overall_mean)
                    class_distinctive.append((feature_name, difference, class_mean))
            
            # Show top 3 distinctive features for this class
            class_distinctive.sort(key=lambda x: x[1], reverse=True)
            for feature_name, diff, mean_val in class_distinctive[:3]:
                print(f"      {feature_name}: {mean_val:.3f} (diff: {diff:.3f})")
        
        # Save detailed report
        report_path = os.path.join(self.output_dir, "enhanced_feature_analysis.txt")
        with open(report_path, 'w') as f:
            f.write("ENHANCED FEATURE ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Dataset Type: {self.dataset_type}\n")
            f.write(f"Total Features: {len(feature_names)}\n")
            f.write(f"Total Samples: {len(self.features_db)}\n\n")
            
            f.write("FEATURE DISCRIMINATION RANKING:\n")
            f.write("-" * 30 + "\n")
            for i, (feature_name, score) in enumerate(sorted_features):
                f.write(f"{i+1:2d}. {feature_name}: {score:.6f}\n")
            
            f.write(f"\nCLASS-SPECIFIC ANALYSIS:\n")
            f.write("-" * 25 + "\n")
            for class_name in sorted(class_feature_stats.keys()):
                if class_name == 'unknown':
                    continue
                f.write(f"\n{class_name.upper()}:\n")
                for feature_name in feature_names:
                    if (feature_name in class_feature_stats[class_name] and 
                        class_feature_stats[class_name][feature_name]):
                        values = class_feature_stats[class_name][feature_name]
                        f.write(f"  {feature_name}: mean={np.mean(values):.4f}, std={np.std(values):.4f}\n")
        
        print(f"\n📄 Detailed report saved to: {report_path}")


def main():
    """Enhanced preprocessing with feature analysis."""
    parser = argparse.ArgumentParser(
        description="Enhanced POSSUMM Preprocessing with Advanced Feature Extraction"
    )
    
    # Dataset paths
    parser.add_argument("--dataset_dir", type=str, required=True,
                       help="Path to raw dataset directory")
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Path to output directory")
    
    # Processing options
    parser.add_argument("--edge_crop", action="store_true",
                       help="Enable edge detection cropping")
    parser.add_argument("--extract_features", action="store_true",
                       help="Extract features during preprocessing")
    parser.add_argument("--enhanced_features", action="store_true", default=True,
                       help="Use enhanced feature extraction (default: True)")
    parser.add_argument("--dataset_type", type=str, 
                       choices=["global", "local", "combined"], default="global",
                       help="Type of dataset being processed")
    parser.add_argument("--exclude_ambiguous", action="store_true", default=True,
                       help="Exclude ambiguous class from training")
    
    # Analysis options
    parser.add_argument("--feature_analysis", action="store_true",
                       help="Generate detailed feature analysis report")
    
    args = parser.parse_args()
    
    print("🚀 ENHANCED POSSUMM PREPROCESSING PIPELINE")
    print("=" * 60)
    print(f"Input: {args.dataset_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Dataset type: {args.dataset_type}")
    print(f"Enhanced features: {'✅ ENABLED' if args.enhanced_features else '❌ Using legacy'}")
    
    if args.enhanced_features:
        feature_count = get_feature_count(args.dataset_type)
        print(f"Feature count: {feature_count} features")
        print("Feature categories:")
        config_info = FEATURE_CONFIGS[args.dataset_type]
        if config_info['include_layout']:
            print("  ✅ Layout features (margins, symmetry, spacing)")
        if config_info['include_texture']:
            print("  ✅ Texture features (GLCM, LBP)")
        if config_info['include_contours']:
            print("  ✅ Contour features (shape analysis)")
        print("  ✅ Script features (ink variation, stroke consistency)")
        if args.dataset_type in ['global', 'combined']:
            print("  ✅ Paleographic features (medieval characteristics)")
    
    # Create enhanced preprocessor
    preprocessor = FeatureEnhancedPreprocessor(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        dataset_type=args.dataset_type,
        exclude_ambiguous=args.exclude_ambiguous,
        enable_edge_crop=args.edge_crop,
        extract_features=args.extract_features,
        enhanced_features=args.enhanced_features
    )
    
    try:
        # Run preprocessing
        preprocessor.preprocess_dataset()
        
        # Generate feature analysis if requested
        if args.feature_analysis and args.enhanced_features:
            print("\n📊 Generating feature analysis...")
            preprocessor.generate_feature_analysis_report()
        
        print(f"\n🎉 ENHANCED PREPROCESSING COMPLETE!")
        
        if args.enhanced_features:
            feature_file = os.path.join(args.output_dir, f"features_db_{args.dataset_type}.pkl")
            print(f"📁 Enhanced features saved to: {feature_file}")
            print(f"🔢 Feature dimension: {get_feature_count(args.dataset_type)}")
            
            # Show sample features
            if preprocessor.features_db:
                sample_key = next(iter(preprocessor.features_db))
                sample_data = preprocessor.features_db[sample_key]
                if 'features_dict' in sample_data:
                    print(f"\n📋 Sample features from {sample_key}:")
                    for i, (name, value) in enumerate(list(sample_data['features_dict'].items())[:5]):
                        print(f"   {name}: {value:.4f}")
                    print(f"   ... and {len(sample_data['features_dict']) - 5} more")
        
    except Exception as e:
        print(f"\n❌ Preprocessing failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())