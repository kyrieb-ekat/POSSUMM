#!/usr/bin/env python3
"""
Generated test script for POSSUMM disambiguation.
Run this script to test disambiguation with your sample images.
"""

from updated_iterative_disambiguation import (
    DisambiguationConfig, 
    DisambiguationIntegratedClassifier,
    run_disambiguation_test
)
from PIL import Image
import os
from pathlib import Path

def find_trained_model():
    """Find available trained models."""
    model_paths = [
        "../src/models/dual_pathway/final_model_fold2_20250610_202001.h5",
        "../src/models/dual_pathway/",
        "models/",
        "../models/"
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            if model_path.endswith('.h5'):
                return model_path
            else:
                # Look for .h5 files in directory
                h5_files = list(Path(model_path).glob("*.h5"))
                if h5_files:
                    return str(h5_files[0])
    return None

def main():
    """Run disambiguation test."""
    print("🎯 POSSUMM Disambiguation Test")
    print("=" * 40)
    
    # Configuration
    sample_dir = "/Users/ekaterina/Documents/POSSUMM/backend/src/disambiguation/sample_images"
    
    # Find trained model
    trained_model = find_trained_model()
    if trained_model:
        print(f"✅ Found trained model: {trained_model}")
    else:
        print("⚠️  No trained model found, using random weights")
    
    # Test configurations
    test_modes = [
        {
            "name": "Testing Mode (Random Weights)",
            "model_path": None,
            "always_disambiguate": True,
            "description": "Tests disambiguation logic with random predictions"
        },
        {
            "name": "Production Mode (Trained Model)", 
            "model_path": trained_model,
            "always_disambiguate": True,
            "description": "Tests with your trained model, always disambiguate"
        },
        {
            "name": "Real Usage (Trained Model, Conditional)",
            "model_path": trained_model,
            "always_disambiguate": False,
            "description": "Normal usage: disambiguate only when confidence < 65%"
        }
    ]
    
    for i, mode in enumerate(test_modes):
        if mode["model_path"] is None and i > 0:
            continue  # Skip trained model tests if no model found
        
        print(f"\n==================================================")
        print(f"Test {i+1}: {mode['name']}")
        print(f"{mode['description']}")
        print('='*50)
        
        config = DisambiguationConfig(
            num_classes=4,
            confidence_threshold=0.9,
            max_iterations=3,
            images_per_class=2,
            always_disambiguate=mode['always_disambiguate'],
            sample_dir=sample_dir
        )
        
        classifier = DisambiguationIntegratedClassifier(
            config=config,
            model_path=mode['model_path'],
            use_features=True
        )
        
        # Test with multiple images
        test_images = [
            {"color": (128, 128, 128), "name": "gray_test"},
            {"color": (200, 150, 100), "name": "brown_test"},
            {"color": (100, 150, 200), "name": "blue_test"}
        ]
        
        for j, img_info in enumerate(test_images):
            print(f"\n  --- Image {j+1}: {img_info['name']} ---")
            
            test_img = Image.new('RGB', (224, 224), color=img_info['color'])
            
            results = classifier.classify_image(
                test_img,
                save_visualization=True,
                image_path=f"test_mode{i+1}_img{j+1}_{img_info['name']}.jpg",
                enable_disambiguation=True
            )
            
            print(f"    Initial: {results.get('disambiguation_details', {}).get('initial_confidence', 'N/A')}")
            print(f"    Final: {results['display_name']} ({results['confidence']:.3f})")
            print(f"    Disambiguation: {results.get('disambiguation_used', False)}")
            
            if results.get('disambiguation_used', False):
                details = results['disambiguation_details']
                print(f"    Iterations: {details.get('iterations', 0)}")
                print(f"    Trigger: {details.get('trigger_reason', 'unknown')}")
    
    print("\n🎉 All tests completed!")
    print("\nFiles created:")
    print("  - Test images with _classified suffix")
    print("  - Disambiguation logs with _disambiguation_log.txt suffix")

if __name__ == "__main__":
    main()
