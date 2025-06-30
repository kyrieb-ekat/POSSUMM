#!/usr/bin/env python3
"""
Holdout Dataset Analysis Script for 8ktestrun Models
Analyzes models against external holdout dataset with results saved locally.
"""

import os
import sys
import argparse
from pathlib import Path

# Add project paths
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from comprehensive_model_analysis import POSSUMMAnalyzer, detect_model_type

def setup_holdout_analysis(external_drive_path, results_dir="backend/dataset/holdout_dataset/results"):
    """
    Configure paths for holdout analysis with external drive images.
    
    Args:
        external_drive_path: Path to your external drive holdout dataset
        results_dir: Local directory to save analysis results
    """
    
    # Verify external drive path exists
    if not os.path.exists(external_drive_path):
        raise FileNotFoundError(f"External drive path not found: {external_drive_path}")
    
    # Expected structure on external drive:
    # /Volumes/YourDrive/holdout_dataset/
    # ├── test/
    # │   ├── St. Gall/
    # │   ├── Hispanic/
    # │   ├── Beneventan/
    # │   └── Square/
    # └── features_db.pkl
    
    external_test_dir = os.path.join(external_drive_path, "test")
    external_features_db = os.path.join(external_drive_path, "features_db.pkl")
    
    # Verify external structure
    if not os.path.exists(external_test_dir):
        raise FileNotFoundError(f"Test directory not found: {external_test_dir}")
    
    if not os.path.exists(external_features_db):
        print(f"⚠️ Warning: Features database not found: {external_features_db}")
        print("   You may need to create one using your preprocess.py script")
    
    # Create local results directory
    os.makedirs(results_dir, exist_ok=True)
    
    # Override config to point to external data but local results
    config.PROCESSED_DATA_ROOT = external_drive_path
    config.TEST_DIR = external_test_dir
    config.FEATURES_DB_PATH = external_features_db
    
    print(f"🔧 Configured holdout analysis:")
    print(f"   📂 Reading test data from: {external_test_dir}")
    print(f"   🗄️ Features database: {external_features_db}")
    print(f"   📊 Results will be saved to: {results_dir}")
    
    return results_dir

def run_holdout_analysis(
    external_drive_path,
    models_pattern="*model_fold*_best.weights.h5",
    force_dataset_type=None,
    max_models=5,
    results_dir="backend/dataset/holdout_dataset/results"
):
    """
    Run comprehensive analysis on holdout dataset.
    
    Args:
        external_drive_path: Path to external drive with holdout data
        models_pattern: Pattern to match model files
        force_dataset_type: Force 'global' or 'local' model type
        max_models: Maximum number of models to analyze
        results_dir: Local directory for results
    """
    
    print("🎯 HOLDOUT DATASET ANALYSIS FOR 8KTESTRUN MODELS")
    print("=" * 60)
    
    # Setup paths
    try:
        results_path = setup_holdout_analysis(external_drive_path, results_dir)
    except Exception as e:
        print(f"❌ Setup failed: {e}")
        return False
    
    # Find model files in current directory
    model_files = []
    for file in os.listdir("."):
        if "best.weights.h5" in file and ("model_fold" in file or "global_model_fold" in file):
            model_files.append(file)
    
    model_files = sorted(model_files)[:max_models]
    
    if not model_files:
        print("❌ No model files found!")
        print("   Expected patterns:")
        print("   - model_fold*_best.weights.h5 (regular models)")
        print("   - global_model_fold*_best.weights.h5 (global models)")
        print("   Make sure you're in the directory with trained models")
        return False
    
    print(f"📁 Found {len(model_files)} model files:")
    for f in model_files:
        print(f"   - {f}")
    
    # Auto-detect model type if not forced
    if force_dataset_type:
        force_type = force_dataset_type
        print(f"🔧 Manual override: forcing {force_type} configuration")
    else:
        force_type = detect_model_type(model_files)
        print(f"🔍 Auto-detected model type: {force_type}")
    
    # Initialize analyzer with forced configuration
    analyzer = POSSUMMAnalyzer(
        output_dir=results_path, 
        force_dataset_type=force_type
    )
    
    # Prepare test data from external drive
    print("\n📂 Loading holdout test data from external drive...")
    test_dataset, test_image_paths, test_labels, test_features = analyzer.prepare_test_data()
    
    if len(test_labels) == 0:
        print("❌ No test data found! Check external drive structure:")
        print(f"   Expected: {config.TEST_DIR}/[class_name]/[images]")
        return False
    
    print(f"✅ Loaded {len(test_labels)} holdout samples")
    
    # Count samples per class
    class_counts = {}
    for idx, label in enumerate(test_labels):
        class_name = config.CLASS_NAMES[label]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
    
    print("📊 Holdout dataset composition:")
    for class_name, count in class_counts.items():
        print(f"   {class_name}: {count} samples")
    
    # Evaluate all models
    print(f"\n🔍 Evaluating models against holdout dataset...")
    results_list = []
    
    for model_file in model_files:
        try:
            model = analyzer.load_model_weights(model_file)
            model_name = model_file.replace('.weights.h5', '').replace('model_', '')
            
            results = analyzer.evaluate_single_model(
                model, test_dataset, test_labels, model_name
            )
            results_list.append(results)
            
        except Exception as e:
            print(f"   ⚠️ Failed to load {model_file}: {e}")
    
    if not results_list:
        print("❌ No models could be loaded successfully!")
        return False
    
    print(f"\n🎯 HOLDOUT ANALYSIS RESULTS:")
    for results in results_list:
        print(f"   {results['model_name']}: {results['accuracy']:.4f} accuracy")
    
    # Create comprehensive analysis
    print(f"\n🔍 Creating comprehensive visualizations...")
    print(f"   (Images read from external drive, results saved locally)")
    
    # 1. Confusion matrices
    analyzer.create_confusion_matrices(results_list, test_labels)
    
    # 2. Misclassification analysis
    best_model_results = max(results_list, key=lambda x: x['accuracy'])
    misclassifications = analyzer.analyze_misclassifications(
        best_model_results, test_image_paths, test_labels
    )
    
    # 3. Confidence analysis
    analyzer.analyze_confidence_distribution(results_list, test_labels)
    
    # 4. Dataset composition analysis
    dataset_stats = analyzer.analyze_dataset_composition()
    
    # 5. Generate comprehensive report
    analyzer.generate_comprehensive_report(results_list, test_labels, misclassifications)
    
    print(f"\n🎉 HOLDOUT ANALYSIS COMPLETE!")
    print(f"📁 All results saved to: {results_path}")
    print(f"📊 Key files:")
    print(f"   - confusion_matrices/all_confusion_matrices.png")
    print(f"   - misclassifications/misclassifications_grid.png") 
    print(f"   - confidence_analysis.png")
    print(f"   - dataset_analysis/dataset_composition.png")
    print(f"   - comprehensive_analysis_report.txt")
    
    # Summary insights
    import numpy as np
    avg_accuracy = np.mean([r['accuracy'] for r in results_list])
    std_accuracy = np.std([r['accuracy'] for r in results_list])
    
    print(f"\n💡 HOLDOUT PERFORMANCE INSIGHTS:")
    print(f"   📈 Average holdout accuracy: {avg_accuracy:.3f} ± {std_accuracy:.3f}")
    
    if std_accuracy < 0.05:
        print(f"   ✅ Excellent model consistency on holdout data!")
    elif std_accuracy < 0.1:
        print(f"   👍 Good model consistency")
    else:
        print(f"   ⚠️ High model variance - check for overfitting")
    
    if avg_accuracy > 0.75:
        print(f"   🏆 Excellent holdout performance!")
    elif avg_accuracy > 0.65:
        print(f"   👍 Good holdout performance")
    else:
        print(f"   📈 Moderate holdout performance - may indicate overfitting")
    
    return True

def main():
    """Main function with command line interface."""
    parser = argparse.ArgumentParser(description="POSSUMM Holdout Dataset Analysis")
    parser.add_argument('external_drive_path', 
                       help='Path to external drive with holdout dataset')
    parser.add_argument('--models_pattern', type=str, default="*model_fold*_best.weights.h5",
                       help='Pattern to match model files')
    parser.add_argument('--results_dir', type=str, 
                       default="backend/dataset/holdout_dataset/results",
                       help='Local directory for analysis results')
    parser.add_argument('--max_models', type=int, default=5,
                       help='Maximum number of models to analyze')
    parser.add_argument('--force_dataset_type', type=str, 
                       choices=['global', 'local'], default=None,
                       help='Force dataset type (global=10 features, local=8 features)')
    
    args = parser.parse_args()
    
    success = run_holdout_analysis(
        external_drive_path=args.external_drive_path,
        models_pattern=args.models_pattern,
        force_dataset_type=args.force_dataset_type,
        max_models=args.max_models,
        results_dir=args.results_dir
    )
    
    if success:
        print("\n✅ Holdout analysis completed successfully!")
    else:
        print("\n❌ Holdout analysis failed!")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())