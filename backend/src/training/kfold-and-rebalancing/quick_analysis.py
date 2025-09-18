#!/usr/bin/env python3
"""
Quick Analysis Launcher for POSSUMM Models
Simple interface to run comprehensive analysis on your trained models.
"""

import os
import glob
from datetime import datetime

def find_latest_models():
    """Find the most recent set of trained models."""
    print("🔍 Searching for trained models...")
    
    # Look for model files
    model_patterns = [
        "model_fold*_best.weights.h5",
        "model_fold*_final.weights.h5", 
        "*best*.weights.h5"
    ]
    
    all_models = []
    for pattern in model_patterns:
        models = glob.glob(pattern)
        all_models.extend(models)
    
    if not all_models:
        print("❌ No model files found!")
        print("💡 Expected files like: model_fold1_20250619_184048_best.weights.h5")
        return []
    
    # Group by timestamp to find latest training run
    model_groups = {}
    for model in all_models:
        if "_best.weights.h5" in model:
            # Extract timestamp: model_fold1_20250619_184048_best.weights.h5
            parts = model.split('_')
            if len(parts) >= 4:
                timestamp = f"{parts[-3]}_{parts[-2]}"  # 20250619_184048
                if timestamp not in model_groups:
                    model_groups[timestamp] = []
                model_groups[timestamp].append(model)
    
    if not model_groups:
        print(f"📁 Found {len(all_models)} model files (ungrouped)")
        return sorted(all_models)
    
    # Get latest timestamp
    latest_timestamp = max(model_groups.keys())
    latest_models = sorted(model_groups[latest_timestamp])
    
    print(f"📁 Found {len(latest_models)} models from latest training ({latest_timestamp}):")
    for model in latest_models:
        print(f"   - {model}")
    
    return latest_models

def check_test_data():
    """Check if test data is available."""
    import backend.src.training.possumm_config as possumm_config
    
    test_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, "test")
    
    if not os.path.exists(test_dir):
        print("⚠️ No test directory found!")
        print(f"   Expected: {test_dir}")
        return False
    
    test_samples = 0
    for class_name in possumm_config.CLASS_NAMES:
        class_dir = os.path.join(test_dir, class_name)
        if os.path.exists(class_dir):
            files = [f for f in os.listdir(class_dir) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            test_samples += len(files)
    
    if test_samples == 0:
        print("⚠️ No test samples found!")
        return False
    
    print(f"✅ Found {test_samples} test samples")
    return True

def main():
    """Quick analysis launcher."""
    print("🎯 POSSUMM QUICK MODEL ANALYSIS")
    print("=" * 40)
    
    # Find models
    models = find_latest_models()
    if not models:
        print("\n❌ Cannot proceed without trained models!")
        print("💡 Train models first using:")
        print("   python fixed_robust_training_safe_callbacks.py --extended_cv")
        return
    
    # Check test data
    if not check_test_data():
        print("\n⚠️ Test data issues detected!")
        print("💡 You can still run analysis, but results may be limited")
        response = input("Continue anyway? (y/n): ").lower()
        if response != 'y':
            return
    
    # Ask user what type of analysis
    print(f"\n🔍 Analysis Options:")
    print(f"   1. Quick analysis (confusion matrices + basic stats)")
    print(f"   2. Comprehensive analysis (everything + misclassifications)")
    print(f"   3. Dataset analysis only")
    
    choice = input("Choose option (1-3, default=2): ").strip() or "2"
    
    output_dir = f"analysis_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Run analysis
    if choice == "1":
        print(f"\n🚀 Running quick analysis...")
        cmd = f"python comprehensive_model_analysis.py --output_dir {output_dir} --max_models 3"
        
    elif choice == "3":
        print(f"\n🔬 Running dataset analysis only...")
        # Create minimal script for dataset-only analysis
        from comprehensive_model_analysis import POSSUMMAnalyzer
        analyzer = POSSUMMAnalyzer(output_dir=output_dir)
        analyzer.analyze_dataset_composition()
        print(f"✅ Dataset analysis complete! Check {output_dir}/dataset_analysis/")
        return
        
    else:  # choice == "2" or default
        print(f"\n🔬 Running comprehensive analysis...")
        cmd = f"python comprehensive_model_analysis.py --output_dir {output_dir}"
    
    print(f"📁 Results will be saved to: {output_dir}")
    print(f"🎯 Command: {cmd}")
    
    # Execute analysis
    os.system(cmd)
    
    print(f"\n🎉 Analysis complete!")
    print(f"📊 Check these key files:")
    print(f"   📁 {output_dir}/")
    print(f"   📈 confusion_matrices/all_confusion_matrices.png")
    print(f"   🔍 misclassifications/misclassifications_grid.png")
    print(f"   📊 confidence_analysis.png")
    print(f"   📋 comprehensive_analysis_report.txt")

if __name__ == "__main__":
    main()