#!/usr/bin/env python3
"""
Single Model Batch Image Tester for POSSUMM
Test one specific model against all images in a directory and its subdirectories.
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
import glob

# Add paths for imports
script_dir = Path(__file__).parent
project_root = Path("/Users/kyriebouressa/Documents/POSSUMM/backend")  # Hardcode the known path
training_dir = project_root / "src" / "training"

# Add paths in specific order
sys.path.insert(0, str(training_dir))  # Add the specific training directory first
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(script_dir))

# Debug path information
print(f"📚 Script directory: {script_dir}")
print(f"📚 Project root: {project_root}")
print(f"📚 Training directory: {training_dir}")
print(f"📚 Python path:")
for p in sys.path:
    print(f"   - {p}")

# Check specifically for the working_dual_pathway.py file
target_file = training_dir / "working_dual_pathway.py"
if target_file.exists():
    print(f"✅ Found working_dual_pathway.py at: {target_file}")
else:
    print(f"❌ working_dual_pathway.py NOT found at: {target_file}")

# If we have access to the file, check if it's importable
if target_file.exists():
    print("📋 Attempting direct import...")
    try:
        import working_dual_pathway
        print(f"✅ Successfully imported working_dual_pathway module")
        print(f"   Module path: {working_dual_pathway.__file__}")
    except ImportError as e:
        print(f"❌ Import failed: {e}")
    except Exception as e:
        print(f"❌ Other error during import: {e}")

def find_all_images(images_dir, extensions=None):
    """Find all image files in directory and subdirectories."""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.png', '.jp2']
    
    image_files = []
    images_path = Path(images_dir)
    
    for ext in extensions:
        # Search recursively for images
        image_files.extend(images_path.rglob(f"*{ext}"))
        image_files.extend(images_path.rglob(f"*{ext.upper()}"))
    
    return sorted([str(img) for img in image_files])

def extract_class_from_path(image_path, base_dir):
    """Extract the class from image path based on subdirectory structure."""
    path = Path(image_path)
    base_path = Path(base_dir)
    
    # Get the relative path
    rel_path = path.relative_to(base_path)
    
    # The first directory in the relative path is the class
    if len(rel_path.parts) > 1:
        return rel_path.parts[0]
    else:
        return "unknown"

def detect_model_type(model_path):
    """Detect if model is global, local, or standard."""
    model_name = os.path.basename(model_path).lower()
    if 'global' in model_name:
        return 'global'
    elif 'local' in model_name:
        return 'local'
    else:
        return 'standard'

def create_model_for_single_test(model_path):
    """Create the appropriate model architecture for the specific model with robust fallbacks."""
    model_name = os.path.basename(model_path)
    print(f"🔧 Analyzing model: {model_name}")
    
    # Strategy 1: Try based on filename detection
    model_type = detect_model_type(model_path)
    
    # Strategy 2: Try different architecture configurations in order of likelihood
    configurations_to_try = []
    
    if model_type == 'global':
        configurations_to_try = [
            ('global_standard', 10, 'working_dual_pathway'),
            ('global_alternative', 10, 'alternative'),
            ('global_reduced', 8, 'working_dual_pathway'),
            ('standard_fallback', 6, 'working_dual_pathway'),
        ]
    elif model_type == 'local':
        configurations_to_try = [
            ('local_standard', 8, 'working_dual_pathway'),
            ('local_alternative', 8, 'alternative'),
            ('local_expanded', 10, 'working_dual_pathway'),
            ('standard_fallback', 6, 'working_dual_pathway'),
        ]
    else:
        # Standard models - try most common configurations
        configurations_to_try = [
            ('standard_6feat', 6, 'working_dual_pathway'),
            ('standard_alternative', 6, 'alternative'),
            ('standard_8feat', 8, 'working_dual_pathway'),
            ('standard_10feat', 10, 'working_dual_pathway'),
            ('image_only', 0, 'image_only'),
        ]
    
    # Try each configuration until one works
    for config_name, num_features, arch_type in configurations_to_try:
        print(f"   🔄 Trying {config_name}: {num_features} features, {arch_type} architecture")
        
        try:
            model = create_model_with_architecture(arch_type, num_features)
            
            if model is None:
                print(f"      ❌ Could not create model")
                continue
            
            # Test if weights can be loaded
            try:
                model.load_weights(model_path)
                print(f"      ✅ SUCCESS! Weights loaded with {config_name}")
                return model, num_features, config_name
                
            except Exception as weight_error:
                print(f"      ❌ Weight loading failed: {str(weight_error)[:100]}...")
                del model
                tf.keras.backend.clear_session()
                continue
                
        except Exception as model_error:
            print(f"      ❌ Model creation failed: {str(model_error)[:100]}...")
            continue
    
    print(f"   ❌ All configurations failed for {model_name}")
    return None, None, None

def create_model_with_architecture(arch_type, num_features):
    """Create model with specific architecture type."""
    
    if arch_type == 'working_dual_pathway':
        return create_working_dual_pathway_model(num_features)
    elif arch_type == 'alternative':
        return create_alternative_model_architecture(num_features)
    elif arch_type == 'image_only':
        return create_image_only_model()
    else:
        raise ValueError(f"Unknown architecture type: {arch_type}")

def create_working_dual_pathway_model(num_features):
    """Create model using the current working_dual_pathway architecture."""
    try:
        print(f"      📝 Creating dual pathway model directly (without imports)")
        sys.stdout.flush()
        
        from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Concatenate
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.models import Model
        
        # Configure based on features
        print(f"      📝 Configuring for {num_features} features")
        
        # Image pathway
        image_input = Input(shape=(224, 224, 3), name="image_input")
        
        backbone = ResNet50(
            include_top=False,
            weights="imagenet",
            input_tensor=image_input,
            pooling=None,
        )
        backbone.trainable = False
        
        image_features = GlobalAveragePooling2D(name="image_global_average_pooling")(
            backbone.output
        )
        
        # Feature pathway
        if num_features > 0:
            feature_input = Input(shape=(num_features,), name="feature_input")
            
            x_features = Dense(256, activation="relu", name="feature_dense_1")(feature_input)
            x_features = BatchNormalization(name="feature_bn_1")(x_features)
            x_features = Dropout(0.5, name="feature_dropout_1")(x_features)
            x_features = Dense(128, activation="relu", name="feature_dense_2")(x_features)
            x_features = BatchNormalization(name="feature_bn_2")(x_features)
            x_features = Dropout(0.5, name="feature_dropout_2")(x_features)
            
            combined_features = Concatenate(name="combined_features")(
                [image_features, x_features]
            )
            inputs_list = [image_input, feature_input]
        else:
            combined_features = image_features
            inputs_list = [image_input]
        
        # Classification head
        x = Dense(512, activation="relu", name="classification_dense_1")(combined_features)
        x = BatchNormalization(name="classification_bn_1")(x)
        x = Dropout(0.5, name="classification_dropout_1")(x)
        x = Dense(256, activation="relu", name="classification_dense_2")(x)
        x = BatchNormalization(name="classification_bn_2")(x)
        x = Dropout(0.5, name="classification_dropout_2")(x)
        
        predictions = Dense(4, activation="softmax", name="predictions")(x)
        
        model = Model(inputs=inputs_list, outputs=predictions, name="dual_pathway_model")
        
        print(f"      📝 Compiling model")
        sys.stdout.flush()
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"      📝 Model created successfully: {model.name}")
        sys.stdout.flush()
        return model
        
    except Exception as e:
        print(f"      ❌ Error in create_working_dual_pathway_model: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def create_alternative_model_architecture(num_features):
    """Create alternative architecture for older models with different layer names."""
    try:
        from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Concatenate
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.models import Model
        
        # Image pathway
        image_input = Input(shape=(224, 224, 3), name="image_input")
        
        backbone = ResNet50(
            include_top=False,
            weights="imagenet",
            input_tensor=image_input,
            pooling=None
        )
        backbone.trainable = False
        
        image_features = GlobalAveragePooling2D(name="image_global_average_pooling")(backbone.output)
        
        # Feature pathway with alternative naming conventions
        if num_features > 0:
            feature_input = Input(shape=(num_features,), name="feature_input")
            
            # Try alternative layer names that might match older models
            x_features = Dense(256, activation="relu", name="features_dense_1")(feature_input)  # Alternative naming
            x_features = BatchNormalization(name="features_bn_1")(x_features)
            x_features = Dropout(0.5, name="features_dropout_1")(x_features)
            x_features = Dense(128, activation="relu", name="features_dense_2")(x_features)
            x_features = BatchNormalization(name="features_bn_2")(x_features)
            x_features = Dropout(0.5, name="features_dropout_2")(x_features)
            
            combined_features = Concatenate(name="combined_features")([image_features, x_features])
            inputs_list = [image_input, feature_input]
        else:
            combined_features = image_features
            inputs_list = [image_input]
        
        # Classification head
        x = Dense(512, activation="relu", name="classification_dense_1")(combined_features)
        x = BatchNormalization(name="classification_bn_1")(x)
        x = Dropout(0.5, name="classification_dropout_1")(x)
        x = Dense(256, activation="relu", name="classification_dense_2")(x)
        x = BatchNormalization(name="classification_bn_2")(x)
        x = Dropout(0.5, name="classification_dropout_2")(x)
        
        predictions = Dense(4, activation="softmax", name="predictions")(x)
        
        model = Model(inputs=inputs_list, outputs=predictions, name="alternative_dual_pathway")
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',  # Fixed typo here
            metrics=['accuracy']
        )
        
        return model
        
    except Exception as e:
        print(f"      Alternative architecture failed: {e}")
        return None

def create_image_only_model():
    """Create image-only model (no features) as last resort."""
    try:
        from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.models import Model
        
        # Image-only pathway
        image_input = Input(shape=(224, 224, 3), name="image_input")
        
        backbone = ResNet50(
            include_top=False,
            weights="imagenet",
            input_tensor=image_input,
            pooling=None
        )
        backbone.trainable = False
        
        image_features = GlobalAveragePooling2D(name="image_global_average_pooling")(backbone.output)
        
        # Simple classification head
        x = Dense(512, activation="relu", name="classification_dense_1")(image_features)
        x = BatchNormalization(name="classification_bn_1")(x)
        x = Dropout(0.5, name="classification_dropout_1")(x)
        x = Dense(256, activation="relu", name="classification_dense_2")(x)
        x = BatchNormalization(name="classification_bn_2")(x)
        x = Dropout(0.5, name="classification_dropout_2")(x)
        
        predictions = Dense(4, activation="softmax", name="predictions")(x)
        
        model = Model(inputs=image_input, outputs=predictions, name="image_only_model")
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
        
    except Exception as e:
        print(f"      Image-only model failed: {e}")
        return None

def create_legacy_model_architecture(num_features):
    """Create legacy architecture for very old models."""
    try:
        from tensorflow.keras.layers import Input, Dense, Dropout, BatchNormalization, GlobalAveragePooling2D, Concatenate
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.models import Model
        
        # Very basic legacy architecture
        image_input = Input(shape=(224, 224, 3), name="image_input")
        
        backbone = ResNet50(
            include_top=False,
            weights="imagenet",
            input_tensor=image_input,
            pooling='avg'  # Different pooling approach
        )
        backbone.trainable = False
        
        image_features = backbone.output
        
        if num_features > 0:
            feature_input = Input(shape=(num_features,), name="feature_input")
            
            # Very simple feature processing
            x_features = Dense(128, activation="relu", name="feature_dense_1")(feature_input)  # Different naming
            x_features = Dropout(0.3, name="feature_dropout_1")(x_features)
            
            combined_features = Concatenate(name="concatenate")([image_features, x_features])
            inputs_list = [image_input, feature_input]
        else:
            combined_features = image_features
            inputs_list = [image_input]
        
        # Simple classification
        x = Dense(256, activation="relu", name="dense_1")(combined_features)
        x = Dropout(0.5, name="dropout_1")(x)
        predictions = Dense(4, activation="softmax", name="predictions")(x)
        
        model = Model(inputs=inputs_list, outputs=predictions, name="legacy_model")
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
        
    except Exception as e:
        print(f"      Legacy architecture failed: {e}")
        return None

def classify_image_with_model(model, image_path, num_features):
    """Classify a single image with the model."""
    try:
        # Load and preprocess image
        img = Image.open(image_path).convert("RGB")
        img_resized = img.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)
        
        # Prepare model input
        if len(model.inputs) == 1:
            model_input = img_batch
        else:
            dummy_features = np.zeros((1, num_features))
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
        return {
            'success': False,
            'error': str(e),
            'predictions': {},
            'predicted_class': 'ERROR',
            'confidence': 0.0
        }

def test_single_model_on_images(model_path, images_dir, output_file=None, max_images=None):
    """Test a single model on all images in a directory."""
    
    print("🎯 POSSUMM SINGLE MODEL BATCH TESTER")
    print("=" * 50)
    print(f"Model: {os.path.basename(model_path)}")
    print(f"Images directory: {images_dir}")
    
    # Validate model file
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return None
    
    # Find all images
    print("\n🔍 Finding images...")
    image_files = find_all_images(images_dir)
    
    if max_images:
        image_files = image_files[:max_images]
    
    print(f"   Found {len(image_files)} images to test")
    
    if len(image_files) == 0:
        print("❌ No images found!")
        return None
    
    # Create and load model with robust fallbacks
    print(f"\n🔧 Loading model with intelligent architecture detection...")
    model, num_features, architecture_used = create_model_for_single_test(model_path)
    
    if model is None:
        print(f"❌ Failed to create compatible model architecture")
        print(f"   Tried multiple configurations but none matched the saved weights")
        print(f"   This model may use a very different or outdated architecture")
        return None
    
    print(f"✅ Model loaded successfully!")
    print(f"   Architecture used: {architecture_used}")
    print(f"   Features: {num_features}")
    print(f"   Parameters: {model.count_params():,}")
    print(f"   Input shape: {[inp.shape for inp in model.inputs]}")
    
    # Test on all images
    print(f"\n🔮 Testing model on {len(image_files)} images...")
    
    all_results = []
    start_time = time.time()
    
    # Extract subdirectory (class) information
    subdirectories = set()
    for img_path in image_files:
        subdir = extract_class_from_path(img_path, images_dir)
        subdirectories.add(subdir)
    
    print(f"   Found {len(subdirectories)} classes/subdirectories: {', '.join(sorted(subdirectories))}")
    
    for img_idx, image_path in enumerate(image_files, 1):
        image_name = os.path.basename(image_path)
        image_class = extract_class_from_path(image_path, images_dir)
        
        # Show progress
        if img_idx % 10 == 0 or img_idx == len(image_files):
            elapsed = time.time() - start_time
            rate = img_idx / elapsed if elapsed > 0 else 0
            print(f"   Processing {img_idx}/{len(image_files)}: {image_name} (Class: {image_class}) ({rate:.1f} img/sec)")
        
        # Classify image
        result = classify_image_with_model(model, image_path, num_features)
        
        # Store results
        result_entry = {
            'image_index': img_idx,
            'image_name': image_name,
            'image_path': image_path,
            'subdirectory': image_class,
            'expected_class': image_class,  # Assuming subdirectory name matches class name
            'model_name': os.path.basename(model_path),
            'architecture_used': architecture_used,
            'num_features': num_features,
            'model_path': model_path,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            **result
        }
        
        all_results.append(result_entry)
    
    total_time = time.time() - start_time
    
    # Generate output filename if not provided
    if output_file is None:
        model_name = os.path.basename(model_path).replace('.weights.h5', '').replace('.h5', '')
        output_file = f"single_model_test_{model_name}_results.json"
    
    # Save results
    print(f"\n💾 Saving results...")
    
    # Save JSON
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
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
            'correct_prediction': result['predicted_class'] == result['expected_class'] if 'expected_class' in result else 'unknown'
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
    print(f"   📊 CSV saved: {csv_file}")
    
    # Create confusion matrix
    confusion_df = pd.DataFrame(columns=['expected', 'predicted', 'count'])
    for expected in sorted(subdirectories):
        for predicted in ["St. Gall", "Hispanic", "Beneventan", "Square", "ERROR"]:
            count = sum(1 for r in all_results if r['subdirectory'] == expected and r['predicted_class'] == predicted)
            if count > 0:
                confusion_df = pd.concat([confusion_df, pd.DataFrame([{'expected': expected, 'predicted': predicted, 'count': count}])], ignore_index=True)
    
    confusion_csv = output_file.replace('.json', '_confusion.csv')
    confusion_df.to_csv(confusion_csv, index=False)
    print(f"   📊 Confusion matrix saved: {confusion_csv}")
    
    # Create detailed summary
    summary_file = output_file.replace('.json', '_summary.txt')
    with open(summary_file, 'w') as f:
        f.write(f"SINGLE MODEL TEST SUMMARY\n")
        f.write(f"=" * 30 + "\n\n")
        f.write(f"Model: {os.path.basename(model_path)}\n")
        f.write(f"Architecture Used: {architecture_used}\n")
        f.write(f"Features: {num_features}\n")
        f.write(f"Images Tested: {len(image_files)}\n")
        f.write(f"Total Time: {total_time/60:.1f} minutes\n")
        f.write(f"Average Time per Image: {total_time/len(image_files):.2f} seconds\n\n")
        
        # Success rate
        successful = sum(1 for r in all_results if r['success'])
        f.write(f"Success Rate: {successful}/{len(all_results)} ({successful/len(all_results)*100:.1f}%)\n\n")
        
        # Accuracy (if subdirectories match class names)
        correct = sum(1 for r in all_results if r['success'] and r['predicted_class'] == r['subdirectory'])
        if successful > 0:
            f.write(f"Accuracy: {correct}/{successful} ({correct/successful*100:.1f}%)\n\n")
        
        # Per-class results
        f.write("CLASS-WISE RESULTS:\n")
        f.write("-" * 25 + "\n")
        
        # Per-class accuracy
        for class_name in sorted(subdirectories):
            class_samples = [r for r in all_results if r['subdirectory'] == class_name and r['success']]
            class_correct = [r for r in class_samples if r['predicted_class'] == class_name]
            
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
                        if predicted != class_name:
                            misclass = [r for r in class_samples if r['predicted_class'] == predicted]
                            if len(misclass) > 0:
                                f.write(f"    As {predicted}: {len(misclass)} ({len(misclass)/len(class_samples)*100:.1f}%)\n")
                
                f.write("\n")
        
        # Prediction distribution
        if successful > 0:
            pred_dist = {}
            confidences = []
            for result in all_results:
                if result['success']:
                    pred_class = result['predicted_class']
                    pred_dist[pred_class] = pred_dist.get(pred_class, 0) + 1
                    confidences.append(result['confidence'])
            
            f.write("\nOVERALL PREDICTION DISTRIBUTION:\n")
            f.write("-" * 25 + "\n")
            for class_name, count in sorted(pred_dist.items()):
                percentage = (count / successful) * 100
                f.write(f"{class_name}: {count} ({percentage:.1f}%)\n")
            
            f.write(f"\nCONFIDENCE STATISTICS:\n")
            f.write(f"-" * 20 + "\n")
            f.write(f"Mean: {np.mean(confidences):.3f}\n")
            f.write(f"Std:  {np.std(confidences):.3f}\n")
            f.write(f"Min:  {np.min(confidences):.3f}\n")
            f.write(f"Max:  {np.max(confidences):.3f}\n")
            
            high_conf = sum(1 for c in confidences if c > 0.8)
            f.write(f"High confidence (>80%): {high_conf}/{len(confidences)} ({high_conf/len(confidences)*100:.1f}%)\n")
    
    print(f"   📋 Summary saved: {summary_file}")
    
    # Final summary
    print(f"\n🎉 SINGLE MODEL TESTING COMPLETE!")
    print(f"   Total time: {total_time/60:.1f} minutes")
    print(f"   Images processed: {len(all_results)}")
    print(f"   Success rate: {successful}/{len(all_results)} ({successful/len(all_results)*100:.1f}%)")
    
    if successful > 0:
        print(f"   Accuracy: {correct}/{successful} ({correct/successful*100:.1f}%)")
        avg_confidence = np.mean([r['confidence'] for r in all_results if r['success']])
        print(f"   Average confidence: {avg_confidence:.1%}")
        
        # Show per-class accuracy
        print(f"\n   CLASS-WISE ACCURACY:")
        for class_name in sorted(subdirectories):
            class_samples = [r for r in all_results if r['subdirectory'] == class_name and r['success']]
            if len(class_samples) > 0:
                class_correct = [r for r in class_samples if r['predicted_class'] == class_name]
                accuracy = len(class_correct) / len(class_samples) * 100
                print(f"      {class_name}: {len(class_correct)}/{len(class_samples)} ({accuracy:.1f}%)")
    
    return all_results

def main():
    parser = argparse.ArgumentParser(description="Test a single model on all images in a directory")
    parser.add_argument('--model', '-m', type=str, required=True,
                       help='Path to the specific model file to test')
    parser.add_argument('--images_dir', '-i', type=str, required=True,
                       help='Directory containing images to test')
    parser.add_argument('--output', '-o', type=str,
                       help='Output file for results (auto-generated if not specified)')
    parser.add_argument('--max_images', type=int,
                       help='Maximum number of images to test')
    
    args = parser.parse_args()
    
    print(f"🔧 Configuration:")
    print(f"   Model: {args.model}")
    print(f"   Images directory: {args.images_dir}")
    print(f"   Output file: {args.output or 'Auto-generated'}")
    print(f"   Max images: {args.max_images or 'All'}")
    
    # Run single model testing
    results = test_single_model_on_images(
        model_path=args.model,
        images_dir=args.images_dir,
        output_file=args.output,
        max_images=args.max_images
    )
    
    if results:
        print(f"\n✅ Testing completed successfully!")
    else:
        print(f"\n❌ Testing failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()