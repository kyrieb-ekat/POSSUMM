#!/usr/bin/env python3
# setup_disambiguation_testing.py
"""
Setup script for POSSUMM disambiguation testing.
This script helps you set up and test the disambiguation system with your sample directories.
"""

import os
import sys
from pathlib import Path
from PIL import Image
import argparse

def check_environment():
    """Check if the environment is set up correctly."""
    print("🔧 Checking environment setup...")
    
    # Check current directory
    current_dir = Path.cwd()
    print(f"Current directory: {current_dir}")
    
    # Check for classification module
    try:
        from classification import ModernizedClassifier
        print("✅ ModernizedClassifier import successful")
        classifier_available = True
    except ImportError as e:
        print(f"⚠️  ModernizedClassifier import failed: {e}")
        print("   Disambiguation will run in mock mode")
        classifier_available = False
    
    return classifier_available

def find_sample_directories():
    """Find potential sample directories."""
    print("\n🔍 Looking for sample directories...")
    
    potential_dirs = [
        "sample_images",
        "samples", 
        "reference_images",
        "disambiguation_samples",
        "../sample_images",
        "../samples",
        "../reference_images"
    ]
    
    found_dirs = []
    for dir_path in potential_dirs:
        full_path = Path(dir_path)
        if full_path.exists():
            print(f"✅ Found directory: {full_path.absolute()}")
            found_dirs.append(str(full_path.absolute()))
        else:
            print(f"❌ Not found: {dir_path}")
    
    return found_dirs

def check_sample_directory_structure(sample_dir: str):
    """Check if sample directory has the expected structure."""
    print(f"\n📁 Checking structure of: {sample_dir}")
    
    sample_path = Path(sample_dir)
    expected_subdirs = ["st_gall", "hispanic", "beneventan", "square"]
    
    structure_ok = True
    class_counts = {}
    
    for subdir in expected_subdirs:
        subdir_path = sample_path / subdir
        if subdir_path.exists():
            # Count image files in main directory and subdirectories
            image_files = []
            image_extensions = ['.jpg', '.jpeg', '.png', '.tiff', '.tif']
            
            # Check main class directory
            for ext in image_extensions:
                image_files.extend(list(subdir_path.glob(f"*{ext}")))
                image_files.extend(list(subdir_path.glob(f"*{ext.upper()}")))
            
            # Check subdirectories (global, local, mixed, etc.)
            for possible_subdir in ["global", "local", "mixed", "global_samples", "local_samples"]:
                sub_subdir = subdir_path / possible_subdir
                if sub_subdir.exists():
                    print(f"    Found subdirectory: {possible_subdir}")
                    for ext in image_extensions:
                        sub_images = (
                            list(sub_subdir.glob(f"*{ext}")) + 
                            list(sub_subdir.glob(f"*{ext.upper()}"))
                        )
                        image_files.extend(sub_images)
                        if sub_images:
                            print(f"      {len(sub_images)} {ext} files in {possible_subdir}")
            
            # Remove duplicates
            image_files = list(set(image_files))
            count = len(image_files)
            class_counts[subdir] = count
            print(f"  ✅ {subdir}: {count} total images")
            
            if count == 0:
                print(f"    ⚠️  Warning: No images found in {subdir} or its subdirectories")
            else:
                # Show example files
                print(f"    Example files:")
                for i, img_file in enumerate(image_files[:2]):
                    rel_path = img_file.relative_to(subdir_path)
                    print(f"      {rel_path}")
                if len(image_files) > 2:
                    print(f"      ... and {len(image_files) - 2} more")
        else:
            print(f"  ❌ Missing: {subdir}")
            structure_ok = False
    
    total_images = sum(class_counts.values())
    print(f"\nTotal sample images: {total_images}")
    
    if total_images == 0:
        print("⚠️  No sample images found. Disambiguation will use mock samples.")
        structure_ok = False
    elif total_images < 8:
        print("⚠️  Very few sample images. Consider adding more for better disambiguation.")
    else:
        print("✅ Good number of sample images found!")
    
    return structure_ok, class_counts

def create_mock_sample_directory(base_dir: str = "mock_samples"):
    """Create a mock sample directory structure for testing."""
    print(f"\n🏗️  Creating mock sample directory: {base_dir}")
    
    base_path = Path(base_dir)
    subdirs = ["st_gall", "hispanic", "beneventan", "square"]
    
    for subdir in subdirs:
        subdir_path = base_path / subdir
        subdir_path.mkdir(parents=True, exist_ok=True)
        
        # Create mock image files (just placeholders)
        for i in range(3):
            mock_img_path = subdir_path / f"mock_{subdir}_sample_{i+1}.jpg"
            if not mock_img_path.exists():
                # Create a simple colored image
                colors = {
                    "st_gall": (255, 200, 200),      # Light red
                    "hispanic": (200, 255, 200),     # Light green  
                    "beneventan": (200, 200, 255),   # Light blue
                    "square": (255, 255, 200)        # Light yellow
                }
                color = colors.get(subdir, (128, 128, 128))
                
                mock_img = Image.new('RGB', (224, 224), color=color)
                mock_img.save(mock_img_path)
        
        print(f"  Created mock samples in: {subdir}")
    
    print(f"✅ Mock sample directory created: {base_path.absolute()}")
    return str(base_path.absolute())

def interactive_setup():
    """Interactive setup for disambiguation testing."""
    print("🎯 POSSUMM DISAMBIGUATION SETUP")
    print("=" * 50)
    
    # Check environment
    classifier_available = check_environment()
    
    # Find sample directories
    found_dirs = find_sample_directories()
    
    # Get sample directory from user
    sample_dir = None
    if found_dirs:
        print(f"\nFound {len(found_dirs)} potential sample directories:")
        for i, dir_path in enumerate(found_dirs):
            print(f"  {i+1}. {dir_path}")
        
        try:
            choice = input(f"\nSelect a directory (1-{len(found_dirs)}) or 'c' to create mock samples: ")
            if choice.lower() == 'c':
                sample_dir = create_mock_sample_directory()
            else:
                idx = int(choice) - 1
                if 0 <= idx < len(found_dirs):
                    sample_dir = found_dirs[idx]
                else:
                    print("Invalid choice, creating mock samples...")
                    sample_dir = create_mock_sample_directory()
        except (ValueError, KeyboardInterrupt):
            print("\nCreating mock samples...")
            sample_dir = create_mock_sample_directory()
    else:
        print("\nNo sample directories found. Creating mock samples...")
        sample_dir = create_mock_sample_directory()
    
    # Check sample directory structure
    if sample_dir:
        structure_ok, class_counts = check_sample_directory_structure(sample_dir)
        
        if not structure_ok:
            print("\n⚠️  Sample directory structure issues detected.")
            create_mock = input("Create mock samples instead? (y/n): ")
            if create_mock.lower() == 'y':
                sample_dir = create_mock_sample_directory()
    
    return sample_dir, classifier_available

def run_basic_test(sample_dir: str):
    """Run a basic disambiguation test."""
    print(f"\n🧪 RUNNING BASIC DISAMBIGUATION TEST")
    print("=" * 50)
    
    try:
        # Import the updated disambiguation system
        from updated_iterative_disambiguation import (
            DisambiguationConfig,
            DisambiguationIntegratedClassifier,
            run_disambiguation_test
        )
        
        # Run the test
        results = run_disambiguation_test(sample_dir)
        
        if results:
            print("\n🎉 Basic test completed successfully!")
            return True
        else:
            print("\n❌ Basic test failed.")
            return False
            
    except ImportError as e:
        print(f"❌ Could not import disambiguation modules: {e}")
        print("Make sure the updated_iterative_disambiguation.py file is in the current directory.")
        return False
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

def create_test_script(sample_dir: str, classifier_available: bool):
    """Create a test script for future use."""
    script_content = f'''#!/usr/bin/env python3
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
    sample_dir = "{sample_dir}"
    
    # Find trained model
    trained_model = find_trained_model()
    if trained_model:
        print(f"✅ Found trained model: {{trained_model}}")
    else:
        print("⚠️  No trained model found, using random weights")
    
    # Test configurations
    test_modes = [
        {{
            "name": "Testing Mode (Random Weights)",
            "model_path": None,
            "always_disambiguate": True,
            "description": "Tests disambiguation logic with random predictions"
        }},
        {{
            "name": "Production Mode (Trained Model)", 
            "model_path": trained_model,
            "always_disambiguate": True,
            "description": "Tests with your trained model, always disambiguate"
        }},
        {{
            "name": "Real Usage (Trained Model, Conditional)",
            "model_path": trained_model,
            "always_disambiguate": False,
            "description": "Normal usage: disambiguate only when confidence < 65%"
        }}
    ]
    
    for i, mode in enumerate(test_modes):
        if mode["model_path"] is None and i > 0:
            continue  # Skip trained model tests if no model found
        
        print(f"\\n{'='*50}")
        print(f"Test {{i+1}}: {{mode['name']}}")
        print(f"{{mode['description']}}")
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
            {{"color": (128, 128, 128), "name": "gray_test"}},
            {{"color": (200, 150, 100), "name": "brown_test"}},
            {{"color": (100, 150, 200), "name": "blue_test"}}
        ]
        
        for j, img_info in enumerate(test_images):
            print(f"\\n  --- Image {{j+1}}: {{img_info['name']}} ---")
            
            test_img = Image.new('RGB', (224, 224), color=img_info['color'])
            
            results = classifier.classify_image(
                test_img,
                save_visualization=True,
                image_path=f"test_mode{{i+1}}_img{{j+1}}_{{img_info['name']}}.jpg",
                enable_disambiguation=True
            )
            
            print(f"    Initial: {{results.get('disambiguation_details', {{}}).get('initial_confidence', 'N/A')}}")
            print(f"    Final: {{results['display_name']}} ({{results['confidence']:.3f}})")
            print(f"    Disambiguation: {{results.get('disambiguation_used', False)}}")
            
            if results.get('disambiguation_used', False):
                details = results['disambiguation_details']
                print(f"    Iterations: {{details.get('iterations', 0)}}")
                print(f"    Trigger: {{details.get('trigger_reason', 'unknown')}}")
    
    print("\\n🎉 All tests completed!")
    print("\\nFiles created:")
    print("  - Test images with _classified suffix")
    print("  - Disambiguation logs with _disambiguation_log.txt suffix")

if __name__ == "__main__":
    main()
'''
    
    script_path = "test_disambiguation.py"
    with open(script_path, 'w') as f:
        f.write(script_content)
    
    print(f"\n📝 Created test script: {script_path}")
    print("   You can run this anytime with: python test_disambiguation.py")

def main():
    """Main setup function."""
    parser = argparse.ArgumentParser(description="Setup POSSUMM disambiguation testing")
    parser.add_argument("--sample-dir", help="Path to sample images directory")
    parser.add_argument("--create-mock", action="store_true", help="Create mock sample directory")
    parser.add_argument("--test", action="store_true", help="Run test after setup")
    args = parser.parse_args()
    
    if args.create_mock:
        sample_dir = create_mock_sample_directory()
        classifier_available = check_environment()
    elif args.sample_dir:
        sample_dir = args.sample_dir
        classifier_available = check_environment()
        if os.path.exists(sample_dir):
            check_sample_directory_structure(sample_dir)
        else:
            print(f"❌ Sample directory does not exist: {sample_dir}")
            return
    else:
        # Interactive setup
        sample_dir, classifier_available = interactive_setup()
    
    if not sample_dir:
        print("❌ No sample directory available. Setup failed.")
        return
    
    # Create test script
    create_test_script(sample_dir, classifier_available)
    
    # Run test if requested
    if args.test:
        success = run_basic_test(sample_dir)
        if success:
            print("\n🎉 Setup and testing completed successfully!")
        else:
            print("\n⚠️  Setup completed but testing had issues.")
    else:
        print(f"\n✅ Setup completed! Sample directory: {sample_dir}")
        print("\nNext steps:")
        print("1. Save the updated_iterative_disambiguation.py file to your current directory")
        print("2. Run: python test_disambiguation.py")
        print("3. Or run: python setup_disambiguation_testing.py --test")

if __name__ == "__main__":
    main()