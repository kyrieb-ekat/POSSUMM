#!/usr/bin/env python3
"""
POSSUMM Batch Image Tester - IMPROVED VERSION
Test model against all images in directory and subdirectories with proper class analysis.
DIRECTLY USES the functions from the working classifier script.

Key improvements:
- Prioritizes image-only architecture detection for manifest models
- Better parameter validation and error handling
- Enhanced progress reporting and confidence analysis
- Improved class name mapping for case-insensitive matching
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np
import tensorflow as tf
from PIL import Image
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')  # Force CPU usage

# Add paths for imports
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir / "classifier"))
sys.path.insert(0, str(script_dir / "src" / "training"))

# Import the functions from the working script
try:
    from fixed_basic_classifier import (
        create_model_for_single_test_robust,
        classify_with_anti_overfitting_global_architecture
    )
    print("✅ Successfully imported functions from fixed_basic_classifier.py")
except ImportError as e:
    print(f"❌ Error importing from fixed_basic_classifier.py: {e}")
    print("Make sure fixed_basic_classifier.py is in the same directory as this script.")
    sys.exit(1)

# Import model creation function
try:
    from working_dual_pathway import create_dual_pathway_model
    print("✅ Successfully imported create_dual_pathway_model")
except ImportError as e:
    print(f"❌ Error importing create_dual_pathway_model: {e}")
    print("Make sure working_dual_pathway.py is accessible in your Python path.")

# Set TensorFlow to be quieter
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def create_model_for_single_test_robust_improved(model_path):
    """
    IMPROVED VERSION: Create a model with intelligent architecture detection.
    Prioritizes image-only models first, then tries feature-based variants.
    """
    configurations = [
        # Image-only FIRST - matches your trained manifest models
        {"use_features": False, "num_features": 0, "architecture": "working_dual_pathway", "name": "image_only_manifest"},
        
        # Feature-based models (in order of likelihood)
        {"use_features": True, "num_features": 6, "architecture": "working_dual_pathway", "name": "standard_6feat"},
        {"use_features": True, "num_features": 8, "architecture": "working_dual_pathway", "name": "standard_8feat"},
        {"use_features": True, "num_features": 10, "architecture": "working_dual_pathway", "name": "standard_10feat"},
        {"use_features": True, "num_features": 6, "architecture": "alternative", "name": "standard_alternative"},
        {"use_features": True, "num_features": 6, "architecture": "legacy", "name": "legacy"},
    ]
    
    # Expected parameter count from training logs
    expected_params = 24863620
    
    for config in configurations:
        try:
            print(f"   🔄 Trying {config['name']}: {config['num_features']} features, {config['architecture']} architecture")
            
            # Create model with exact training parameters
            if config["name"] == "image_only_manifest":
                model = create_dual_pathway_model(
                    architecture="resnet50",      # matches training
                    use_features=False,           # matches training
                    num_features=None,           # matches training (not 0)
                    num_classes=4,               # matches training
                    input_shape=(224, 224, 3)    # matches training
                )
            else:
                # For feature-based models, configure appropriately
                dataset_type = "local" if config["num_features"] == 8 else "global" if config["num_features"] == 10 else "standard"
                
                # Set up configuration (minimal version)
                import training.possumm_config as possumm_config
                if dataset_type == "local":
                    possumm_config.FEATURE_DIM = 8
                elif dataset_type == "global":
                    possumm_config.FEATURE_DIM = 10
                else:
                    possumm_config.FEATURE_DIM = 6
                
                model = create_dual_pathway_model(
                    architecture=config["architecture"] if config["architecture"] != "working_dual_pathway" else "resnet50",
                    use_features=config["use_features"],
                    num_features=config["num_features"],
                    num_classes=4,
                    input_shape=(224, 224, 3)
                )
            
            if model is None:
                print(f"      ❌ Model creation failed for {config['name']}")
                continue
                
            # Validate parameter count
            actual_params = model.count_params()
            param_diff = abs(actual_params - expected_params)
            
            print(f"      📊 Parameter count: {actual_params:,} (expected: {expected_params:,})")
            
            if param_diff > 10000:  # Allow reasonable variance
                print(f"      ⚠️  Parameter count mismatch too large: {param_diff:,} difference")
                continue
            
            # Try loading weights
            try:
                model.load_weights(model_path)
                print(f"      ✅ Weights loaded successfully with {config['name']}")
                return model, config["num_features"], config["name"]
                
            except Exception as e:
                error_msg = str(e)
                if "could not be loaded" in error_msg and "objects" in error_msg:
                    # Extract number of failed objects for cleaner output
                    import re
                    match = re.search(r'(\d+) objects could not be loaded', error_msg)
                    if match:
                        failed_objects = match.group(1)
                        print(f"      ❌ Weight loading failed: {failed_objects} objects could not be loaded")
                    else:
                        print(f"      ❌ Weight loading failed: {error_msg[:100]}...")
                else:
                    print(f"      ❌ Weight loading failed: {error_msg}")
                continue
                
        except Exception as e:
            print(f"      ❌ Configuration failed: {e}")
            continue
    
    print(f"   ❌ All configurations failed for {os.path.basename(model_path)}")
    return None, None, None

def find_all_images(images_dir, extensions=None, unique=True):
    """Find all image files in directory and subdirectories."""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.jp2']
    
    images_path = Path(images_dir)
    image_files = []
    
    for ext in extensions:
        # Search recursively for images with case-insensitive extensions
        image_files.extend(list(images_path.rglob(f"*{ext.lower()}")))
        image_files.extend(list(images_path.rglob(f"*{ext.upper()}")))
    
    # Filter out hidden files and Mac OS metadata files
    filtered_files = []
    for img_path in image_files:
        # Skip files starting with "." or "._" (Mac OS metadata)
        if not os.path.basename(img_path).startswith("."):
            filtered_files.append(str(img_path))
    
    # Ensure no duplicates
    if unique:
        filtered_files = list(set(filtered_files))
    
    return sorted(filtered_files)

def extract_class_from_path(image_path, base_dir):
    """Extract the class from image path based on subdirectory structure."""
    path = Path(image_path)
    base_path = Path(base_dir)
    
    try:
        # Get the relative path
        rel_path = path.relative_to(base_path)
        
        # The first directory in the relative path is the class
        if len(rel_path.parts) > 1:
            return rel_path.parts[0]
        else:
            return "unknown"
    except ValueError:
        # If path is not relative to base_dir
        return "unknown"

def classify_image_batch_improved(model, image_path, num_features):
    """IMPROVED: Classify a single image with better input handling and error reporting."""
    try:
        # Load and preprocess image
        img = Image.open(image_path).convert("RGB")
        img_resized = img.resize((224, 224))  # Match training size exactly
        img_array = np.array(img_resized) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Prepare model input based on actual model structure
        if num_features == 0 or len(model.inputs) == 1:
            # Image-only model
            model_input = img_batch
        else:
            # Dual-pathway model with features
            dummy_features = np.zeros((1, num_features), dtype=np.float32)
            model_input = [img_batch, dummy_features]
        
        # Make prediction
        predictions = model.predict(model_input, verbose=0)[0]
        
        # Convert to class probabilities
        class_names = ["St. Gall", "Hispanic", "Beneventan", "Square"]
        results = {
            'success': True,
            'predictions': {
                class_names[i]: float(predictions[i]) 
                for i in range(len(class_names))
            },
            'predicted_class': class_names[int(np.argmax(predictions))],
            'confidence': float(np.max(predictions))
        }
        
        return results
        
    except Exception as e:
        import traceback
        return {
            'success': False,
            'error': str(e),
            'predictions': {},
            'predicted_class': 'ERROR',
            'confidence': 0.0,
            'traceback': traceback.format_exc()
        }

def batch_test_model_improved(model_path, images_dir, output_file=None, max_images=None, verbose=True, use_features=True):
    """IMPROVED: Test a model on all images with better error handling and reporting."""
    
    if verbose:
        print("🎯 POSSUMM BATCH TESTER - IMPROVED VERSION")
        print("=" * 55)
        print(f"Model: {os.path.basename(model_path)}")
        print(f"Images directory: {images_dir}")
        print(f"Features: {'Enabled' if use_features else 'Disabled'}")
    
    # Validate model file
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return None
    
    # Find all images
    if verbose:
        print("\n🔍 Finding images...")
    
    image_files = find_all_images(images_dir)
    
    if max_images and len(image_files) > max_images:
        if verbose:
            print(f"   Limiting to {max_images} images (from {len(image_files)} found)")
        image_files = image_files[:max_images]
    
    if verbose:
        print(f"   Found {len(image_files)} images to test")
    
    if len(image_files) == 0:
        print("❌ No images found!")
        return None
    
    # Load model with improved architecture detection
    if verbose:
        print(f"\n🔧 Loading model with improved architecture detection...")
    
    model, num_features, architecture_used = create_model_for_single_test_robust_improved(model_path)
    
    if model is None:
        print(f"❌ Failed to create compatible model architecture")
        print(f"   This model may use a very different or outdated architecture")
        return None
    
    if verbose:
        print(f"✅ Model loaded successfully!")
        print(f"   Architecture used: {architecture_used}")
        print(f"   Features: {num_features}")
        print(f"   Parameters: {model.count_params():,}")
        print(f"   Input shape: {[inp.shape for inp in model.inputs]}")
    
    # Extract subdirectory (class) information
    subdirectories = set()
    for img_path in image_files:
        subdir = extract_class_from_path(img_path, images_dir)
        subdirectories.add(subdir)
    
    # IMPROVED: Better class name mapping with case handling
    class_name_mapping = {
        "st_gall": "St. Gall",
        "St_Gall": "St. Gall", 
        "ST_GALL": "St. Gall",
        "stgall": "St. Gall",
        "hispanic": "Hispanic",
        "Hispanic": "Hispanic",
        "HISPANIC": "Hispanic",
        "beneventan": "Beneventan",
        "Beneventan": "Beneventan", 
        "BENEVENTAN": "Beneventan",
        "square": "Square",
        "Square": "Square",
        "SQUARE": "Square",
        "unknown": "Unknown",
    }
    
    if verbose:
        print(f"   Found {len(subdirectories)} classes/subdirectories: {', '.join(sorted(subdirectories))}")
    
    # Test on all images
    if verbose:
        print(f"\n🔮 Testing model on {len(image_files)} images...")
    
    all_results = []
    start_time = time.time()
    error_count = 0
    
    for img_idx, image_path in enumerate(image_files, 1):
        image_name = os.path.basename(image_path)
        image_class = extract_class_from_path(image_path, images_dir)
        
        # IMPROVED: Show progress more frequently
        if verbose and (img_idx % 5 == 0 or img_idx == len(image_files) or img_idx == 1):
            elapsed = time.time() - start_time
            rate = img_idx / elapsed if elapsed > 0 else 0
            print(f"   Processing {img_idx}/{len(image_files)}: {image_name} (Class: {image_class}) ({rate:.1f} img/sec)")
        
        # Classify image
        result = classify_image_batch_improved(model, image_path, num_features)
        
        if not result['success']:
            error_count += 1
            if verbose and error_count <= 3:  # Show first 3 errors
                print(f"   ⚠️  Error processing {image_name}: {result['error']}")
        
        # Get the expected class name in the model's format
        expected_model_class = class_name_mapping.get(image_class, image_class)
        
        # Store results
        result_entry = {
            'image_index': img_idx,
            'image_name': image_name,
            'image_path': image_path,
            'subdirectory': image_class,
            'expected_class': expected_model_class,
            'model_name': os.path.basename(model_path),
            'architecture_used': architecture_used,
            'num_features': num_features,
            'model_path': model_path,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            **result
        }
        
        all_results.append(result_entry)
    
    total_time = time.time() - start_time
    
    if error_count > 3 and verbose:
        print(f"   ⚠️  Total errors: {error_count} (showing first 3)")
    
    # Generate output filename if not provided
    if output_file is None:
        model_name = os.path.basename(model_path).replace('.weights.h5', '').replace('.h5', '')
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        output_file = f"batch_test_{model_name}_{timestamp}.json"
    
    # Save results
    if verbose:
        print(f"\n💾 Saving results...")
    
    # Save JSON
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    if verbose:
        print(f"   📄 JSON saved: {output_file}")
    
    # Save CSV
    csv_file = output_file.replace('.json', '.csv')
    csv_data = []
    
    for result in all_results:
        row = {
            'image_index': result['image_index'],
            'image_name': result['image_name'],
            'image_path': result['image_path'],
            'subdirectory': result['subdirectory'],
            'expected_class': result['expected_class'],
            'predicted_class': result['predicted_class'],
            'confidence': result['confidence'],
            'success': result['success'],
            'correct_prediction': result['predicted_class'] == result['expected_class'] if result['success'] else False
        }
        
        # Add class probabilities
        if 'predictions' in result and result['predictions']:
            row['st_gall_prob'] = result['predictions'].get('St. Gall', 0.0)
            row['hispanic_prob'] = result['predictions'].get('Hispanic', 0.0)
            row['beneventan_prob'] = result['predictions'].get('Beneventan', 0.0)
            row['square_prob'] = result['predictions'].get('Square', 0.0)
        else:
            row['st_gall_prob'] = 0.0
            row['hispanic_prob'] = 0.0
            row['beneventan_prob'] = 0.0
            row['square_prob'] = 0.0
        
        if not result['success']:
            row['error'] = result.get('error', 'Unknown error')
        
        csv_data.append(row)
    
    df = pd.DataFrame(csv_data)
    df = df.sort_values('image_index')
    df.to_csv(csv_file, index=False)
    
    if verbose:
        print(f"   📊 CSV saved: {csv_file}")
    
    # Create detailed summary with improved confidence analysis
    summary_file = output_file.replace('.json', '_summary.txt')
    
    # Calculate key metrics
    successful = sum(1 for r in all_results if r['success'])
    correct = sum(1 for r in all_results if r['success'] and r['predicted_class'] == r['expected_class'])
    accuracy = correct / successful if successful > 0 else 0
    
    with open(summary_file, 'w') as f:
        f.write(f"POSSUMM BATCH TEST SUMMARY - IMPROVED\n")
        f.write(f"=" * 40 + "\n\n")
        f.write(f"Model: {os.path.basename(model_path)}\n")
        f.write(f"Architecture Used: {architecture_used}\n")
        f.write(f"Features: {num_features}\n")
        f.write(f"Images Tested: {len(image_files)}\n")
        f.write(f"Total Time: {total_time/60:.1f} minutes\n")
        f.write(f"Average Time per Image: {total_time/len(image_files):.2f} seconds\n\n")
        
        # Success rate
        f.write(f"Success Rate: {successful}/{len(all_results)} ({successful/len(all_results)*100:.1f}%)\n")
        if error_count > 0:
            f.write(f"Error Count: {error_count}\n")
        f.write(f"\n")
        
        # Accuracy (if subdirectories match class names)
        if successful > 0:
            f.write(f"Overall Accuracy: {correct}/{successful} ({accuracy*100:.1f}%)\n\n")
        
        # IMPROVED: Better confidence analysis
        if successful > 0:
            confidences = [r['confidence'] for r in all_results if r['success']]
            f.write(f"CONFIDENCE STATISTICS:\n")
            f.write(f"-" * 25 + "\n")
            f.write(f"Mean: {np.mean(confidences):.3f}\n")
            f.write(f"Std:  {np.std(confidences):.3f}\n")
            f.write(f"Min:  {np.min(confidences):.3f}\n")
            f.write(f"Max:  {np.max(confidences):.3f}\n")
            
            # Confidence ranges
            high_conf = sum(1 for c in confidences if c > 0.8)
            med_conf = sum(1 for c in confidences if 0.5 <= c <= 0.8)
            low_conf = sum(1 for c in confidences if c < 0.5)
            
            f.write(f"High confidence (>80%): {high_conf}/{len(confidences)} ({high_conf/len(confidences)*100:.1f}%)\n")
            f.write(f"Medium confidence (50-80%): {med_conf}/{len(confidences)} ({med_conf/len(confidences)*100:.1f}%)\n")
            f.write(f"Low confidence (<50%): {low_conf}/{len(confidences)} ({low_conf/len(confidences)*100:.1f}%)\n\n")
        
        # Per-class results
        f.write("CLASS-WISE RESULTS:\n")
        f.write("-" * 25 + "\n")
        
        for class_name in sorted(subdirectories):
            expected_model = class_name_mapping.get(class_name, class_name)
            class_samples = [r for r in all_results if r['expected_class'] == expected_model and r['success']]
            class_correct = [r for r in class_samples if r['predicted_class'] == expected_model]
            
            if len(class_samples) > 0:
                accuracy = len(class_correct) / len(class_samples) * 100
                avg_conf = np.mean([r['confidence'] for r in class_samples])
                f.write(f"{class_name} ({len(class_samples)} samples):\n")
                f.write(f"  Accuracy: {len(class_correct)}/{len(class_samples)} ({accuracy:.1f}%)\n")
                f.write(f"  Avg Confidence: {avg_conf:.1%}\n")
                
                # Show confusion details
                if len(class_samples) - len(class_correct) > 0:
                    f.write(f"  Misclassifications:\n")
                    for predicted in ["St. Gall", "Hispanic", "Beneventan", "Square"]:
                        if predicted != expected_model:
                            misclass = [r for r in class_samples if r['predicted_class'] == predicted]
                            if len(misclass) > 0:
                                avg_misclass_conf = np.mean([r['confidence'] for r in misclass])
                                f.write(f"    As {predicted}: {len(misclass)} ({len(misclass)/len(class_samples)*100:.1f}%) [avg conf: {avg_misclass_conf:.2f}]\n")
                
                f.write("\n")
    
    if verbose:
        print(f"   📋 Summary saved: {summary_file}")
    
    # Final summary with improved reporting
    if verbose:
        print(f"\n🎉 BATCH TESTING COMPLETE!")
        print(f"   Total time: {total_time/60:.1f} minutes")
        print(f"   Images processed: {len(all_results)}")
        print(f"   Success rate: {successful}/{len(all_results)} ({successful/len(all_results)*100:.1f}%)")
        
        if error_count > 0:
            print(f"   Errors: {error_count}")
        
        if successful > 0:
            print(f"   Overall accuracy: {correct}/{successful} ({accuracy*100:.1f}%)")
            avg_confidence = np.mean([r['confidence'] for r in all_results if r['success']])
            print(f"   Average confidence: {avg_confidence:.1%}")
            
            # Show confidence distribution
            confidences = [r['confidence'] for r in all_results if r['success']]
            high_conf = sum(1 for c in confidences if c > 0.8)
            print(f"   High confidence predictions (>80%): {high_conf}/{len(confidences)} ({high_conf/len(confidences)*100:.1f}%)")
    
    return all_results

def main():
    parser = argparse.ArgumentParser(description="IMPROVED: Batch test POSSUMM model on images with better architecture detection")
    parser.add_argument('--model', '-m', type=str, required=True,
                       help='Path to the model weights file (.weights.h5)')
    parser.add_argument('--images_dir', '-i', type=str, required=True,
                       help='Directory containing images to test (will search subdirectories)')
    parser.add_argument('--output', '-o', type=str,
                       help='Output file prefix for results (auto-generated if not specified)')
    parser.add_argument('--max_images', type=int,
                       help='Maximum number of images to test')
    parser.add_argument('--no-features', action='store_true',
                       help='Disable feature extraction (image-only mode)')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    use_features = not args.no_features
    
    print(f"🔧 Configuration:")
    print(f"   Model: {args.model}")
    print(f"   Images directory: {args.images_dir}")
    print(f"   Output file: {args.output or 'Auto-generated'}")
    print(f"   Max images: {args.max_images or 'All'}")
    print(f"   Features: {'Enabled' if use_features else 'Disabled'}")
    print(f"   Verbose: {not args.quiet}")
    
    # Run improved batch testing
    results = batch_test_model_improved(
        model_path=args.model,
        images_dir=args.images_dir,
        output_file=args.output,
        max_images=args.max_images,
        verbose=not args.quiet,
        use_features=use_features
    )
    
    if results:
        print(f"\n✅ Testing completed successfully!")
    else:
        print(f"\n❌ Testing failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()