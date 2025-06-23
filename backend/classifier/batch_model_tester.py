#!/usr/bin/env python3
"""
Batch Model and Image Tester for POSSUMM
Test all models against all images and generate comprehensive results.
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
sys.path.insert(0, str(script_dir))
sys.path.insert(0, str(script_dir / "src" / "training"))

def find_all_models(models_dir, patterns=None):
    """Find all model files matching the patterns."""
    if patterns is None:
        patterns = [
            "*model*best.weights.h5",
            "*model*final.weights.h5", 
            "*global_model*.weights.h5",
            "*local_model*.weights.h5",
            "*.h5"
        ]
    
    model_files = []
    for pattern in patterns:
        pattern_path = os.path.join(models_dir, pattern)
        found_files = glob.glob(pattern_path)
        model_files.extend(found_files)
    
    # Remove duplicates and sort
    model_files = sorted(list(set(model_files)))
    return model_files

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

def detect_model_type(model_path):
    """Detect if model is global, local, or standard with better detection logic."""
    model_name = os.path.basename(model_path).lower()
    
    # Check for explicit keywords first
    if 'global' in model_name:
        return 'global'
    elif 'local' in model_name:
        return 'local'
    
    # Check for date patterns that might indicate model generation
    # Newer dates (2025) are likely global, older dates might be local/standard
    if '2025' in model_name:
        if 'fold' in model_name:
            # Recent fold models are likely global anti-overfitting models
            return 'global'
    elif ('2019' in model_name or '2020' in model_name or '2021' in model_name):
        # Older models are likely standard architecture
        return 'standard'
    
    # Default fallback based on common patterns
    if any(keyword in model_name for keyword in ['anti', 'overfitting', 'global']):
        return 'global'
    elif any(keyword in model_name for keyword in ['local', 'neume', 'detail']):
        return 'local'
    else:
        return 'standard'

def create_model_for_type(model_type, model_path):
    """Create the appropriate model architecture for the model type with robust fallbacks."""
    model_name = os.path.basename(model_path)
    print(f"   🔧 Analyzing model: {model_name}")
    
    # Strategy: Try different architecture configurations in order of likelihood
    configurations_to_try = []
    
    if model_type == 'global':
        configurations_to_try = [
            ('global_standard', 10, 'working_dual_pathway'),
            ('global_alternative', 10, 'alternative'),
            ('global_reduced', 8, 'working_dual_pathway'),
            ('standard_fallback', 6, 'working_dual_pathway'),
            ('legacy', 6, 'legacy'),
        ]
    elif model_type == 'local':
        configurations_to_try = [
            ('local_standard', 8, 'working_dual_pathway'),
            ('local_alternative', 8, 'alternative'),
            ('local_expanded', 10, 'working_dual_pathway'),
            ('standard_fallback', 6, 'working_dual_pathway'),
            ('legacy', 6, 'legacy'),
        ]
    else:
        # Standard models - try most common configurations
        configurations_to_try = [
            ('standard_6feat', 6, 'working_dual_pathway'),
            ('standard_alternative', 6, 'alternative'),
            ('standard_8feat', 8, 'working_dual_pathway'),
            ('standard_10feat', 10, 'working_dual_pathway'),
            ('legacy', 6, 'legacy'),
            ('image_only', 0, 'image_only'),
        ]
    
    # Try each configuration until one works
    for config_name, num_features, arch_type in configurations_to_try:
        print(f"      🔄 Trying {config_name}: {num_features} features, {arch_type} architecture")
        
        try:
            model = create_model_with_architecture(arch_type, num_features)
            
            if model is None:
                print(f"         ❌ Could not create model")
                continue
            
            # Test if weights can be loaded
            try:
                model.load_weights(model_path)
                print(f"         ✅ SUCCESS! Weights loaded with {config_name}")
                return model, num_features
                
            except Exception as weight_error:
                print(f"         ❌ Weight loading failed: {str(weight_error)[:80]}...")
                del model
                tf.keras.backend.clear_session()
                continue
                
        except Exception as model_error:
            print(f"         ❌ Model creation failed: {str(model_error)[:80]}...")
            continue
    
    print(f"      ❌ All configurations failed for {model_name}")
    return None, None

def create_model_with_architecture(arch_type, num_features):
    """Create model with specific architecture type."""
    
    if arch_type == 'working_dual_pathway':
        return create_working_dual_pathway_model(num_features)
    elif arch_type == 'alternative':
        return create_alternative_model_architecture(num_features)
    elif arch_type == 'legacy':
        return create_legacy_model_architecture(num_features)
    elif arch_type == 'image_only':
        return create_image_only_model()
    else:
        raise ValueError(f"Unknown architecture type: {arch_type}")

def create_working_dual_pathway_model(num_features):
    """Create model using the current working_dual_pathway architecture."""
    try:
        from working_dual_pathway import create_dual_pathway_model
        import config
        
        # Configure based on features
        if num_features == 10:
            config.configure_for_dataset_type('global')
        elif num_features == 8:
            config.configure_for_dataset_type('local')
        
        model = create_dual_pathway_model(
            architecture="resnet50",
            use_features=(num_features > 0),
            num_features=num_features,
            num_classes=4,
            input_shape=(224, 224, 3)
        )
        
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
        
    except Exception as e:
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
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
        
    except Exception as e:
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
            
            # Very simple feature processing with different naming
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
        return None

def classify_image_with_model(model, image_path, num_features):
    """Classify a single image with a model."""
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

def batch_test_models_and_images(models_dir, images_dir, output_file="batch_test_results.json", 
                                max_models=None, max_images=None, save_csv=True):
    """Test all models against all images."""
    
    print("🚀 POSSUMM BATCH MODEL & IMAGE TESTER")
    print("=" * 60)
    
    # Find all models and images
    print("🔍 Finding models and images...")
    model_files = find_all_models(models_dir)
    image_files = find_all_images(images_dir)
    
    if max_models:
        model_files = model_files[:max_models]
    if max_images:
        image_files = image_files[:max_images]
    
    print(f"   Found {len(model_files)} models")
    print(f"   Found {len(image_files)} images")
    print(f"   Total combinations: {len(model_files) * len(image_files)}")
    
    # Check for no models found
    if len(model_files) == 0:
        print(f"\n❌ No models found in {models_dir}")
        print(f"   Searched for patterns: {[pattern for pattern in ['*model*best.weights.h5', '*model*final.weights.h5', '*global_model*.weights.h5', '*local_model*.weights.h5', '*.h5']]}")
        print(f"   Try checking:")
        print(f"      ls {models_dir}/*.h5")
        print(f"      ls {models_dir}/*model*.weights.h5")
        return []
    
    # Check for no images found  
    if len(image_files) == 0:
        print(f"\n❌ No images found in {images_dir}")
        return []
    
    # Initialize results storage
    all_results = []
    current_model = None
    current_model_name = None
    
    # Process each model
    for model_idx, model_path in enumerate(model_files, 1):
        model_name = os.path.basename(model_path)
        model_type = detect_model_type(model_path)
        
        print(f"\n📊 MODEL {model_idx}/{len(model_files)}: {model_name}")
        print(f"   Type: {model_type}")
        
        # Create/load model
        try:
            model, num_features = create_model_for_type(model_type, model_path)
            if model is None:
                print(f"   ❌ Skipping model due to creation failure")
                continue
                
            model.load_weights(model_path)
            print(f"   ✅ Model loaded successfully")
            current_model = model
            current_model_name = model_name
            
        except Exception as e:
            print(f"   ❌ Failed to load model: {e}")
            continue
        
        # Test against all images
        print(f"   🔮 Testing against {len(image_files)} images...")
        
        for img_idx, image_path in enumerate(image_files, 1):
            image_name = os.path.basename(image_path)
            
            # Show progress every 10 images
            if img_idx % 10 == 0 or img_idx == len(image_files):
                print(f"      Image {img_idx}/{len(image_files)}: {image_name}")
            
            # Classify image
            result = classify_image_with_model(current_model, image_path, num_features)
            
            # Store results
            result_entry = {
                'model_index': model_idx,
                'model_name': model_name,
                'model_type': model_type,
                'model_path': model_path,
                'image_index': img_idx,
                'image_name': image_name,
                'image_path': image_path,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                **result
            }
            
            all_results.append(result_entry)
        
        # Clear model from memory
        del model
        tf.keras.backend.clear_session()
        print(f"   ✅ Completed model {model_name}")
    
    # Save results
    print(f"\n💾 Saving results...")
    
    # Save JSON
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"   📄 JSON saved: {output_file}")
    
    # Save CSV if requested and we have results
    if save_csv and all_results:
        csv_file = output_file.replace('.json', '.csv')
        
        # Create the main results CSV with the format you requested
        csv_data = []
        for result in all_results:
            row = {
                'model_index': result.get('model_index', 0),
                'model_name': result.get('model_name', 'unknown'),
                'model_type': result.get('model_type', 'unknown'),
                'model_path': result.get('model_path', ''),
                'image_index': result.get('image_index', 0), 
                'image_name': result.get('image_name', 'unknown'),
                'image_path': result.get('image_path', ''),
                'predicted_class': result.get('predicted_class', 'ERROR'),
                'confidence': result.get('confidence', 0.0),
                'success': result.get('success', False),
                'timestamp': result.get('timestamp', '')
            }
            
            # Add individual class probabilities (the main thing you wanted!)
            if 'predictions' in result and result['predictions']:
                row['st_gall_prob'] = result['predictions'].get('St. Gall', 0.0)
                row['hispanic_prob'] = result['predictions'].get('Hispanic', 0.0) 
                row['beneventan_prob'] = result['predictions'].get('Beneventan', 0.0)
                row['square_prob'] = result['predictions'].get('Square', 0.0)
            else:
                # Fill with zeros if no predictions
                row['st_gall_prob'] = 0.0
                row['hispanic_prob'] = 0.0
                row['beneventan_prob'] = 0.0
                row['square_prob'] = 0.0
            
            # Add error info if failed
            if not result['success']:
                row['error'] = result.get('error', 'Unknown error')
            
            csv_data.append(row)
        
        if csv_data:  # Only create CSV if we have data
            df = pd.DataFrame(csv_data)
            
            # Sort by model then image for easy reading (with safe fallback)
            sort_columns = []
            if 'model_index' in df.columns:
                sort_columns.append('model_index')
            if 'image_index' in df.columns:
                sort_columns.append('image_index')
            
            if sort_columns:
                df = df.sort_values(sort_columns)
            else:
                # Fallback sorting
                df = df.sort_values(['model_name', 'image_name'])
            
            df.to_csv(csv_file, index=False)
            print(f"   📊 Main results CSV saved: {csv_file}")
            print(f"       Format: Model → Image → Class Probabilities")
            print(f"       Columns: model_name, image_name, predicted_class, st_gall_prob, hispanic_prob, beneventan_prob, square_prob")
            
            # Also create a simplified view CSV
            simple_csv = csv_file.replace('.csv', '_simple.csv')
            simple_df = df[['model_name', 'image_name', 'predicted_class', 'confidence', 
                           'st_gall_prob', 'hispanic_prob', 'beneventan_prob', 'square_prob']].copy()
            simple_df.to_csv(simple_csv, index=False)
            print(f"   📋 Simplified CSV saved: {simple_csv}")
            print(f"       Easier to read format with just essential columns")
        else:
            print(f"   ⚠️ No data to save to CSV")
    elif not all_results:
        print(f"   ⚠️ No results to save")
    
    return all_results

def generate_summary_report(results, output_dir="batch_test_analysis"):
    """Generate summary analysis of the batch test results."""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n📋 Generating summary report...")
    
    # Convert to DataFrame for analysis
    df_data = []
    for result in results:
        if result['success']:
            row = {
                'model_name': result['model_name'],
                'model_type': result['model_type'],
                'image_name': result['image_name'],
                'predicted_class': result['predicted_class'],
                'confidence': result['confidence']
            }
            
            # Add class probabilities
            if 'predictions' in result:
                for class_name, prob in result['predictions'].items():
                    row[f'{class_name.replace(" ", "_")}_prob'] = prob
            
            df_data.append(row)
    
    df = pd.DataFrame(df_data)
    
    # Generate various summaries
    summaries = {}
    
    # 1. Model performance summary
    model_performance = df.groupby('model_name').agg({
        'confidence': ['mean', 'std', 'min', 'max', 'count']
    }).round(4)
    summaries['model_performance'] = model_performance
    
    # 2. Per-model prediction distribution
    model_predictions = df.groupby(['model_name', 'predicted_class']).size().unstack(fill_value=0)
    summaries['model_prediction_distribution'] = model_predictions
    
    # 3. Per-image results (how consistent are predictions across models)
    image_consistency = df.groupby('image_name')['predicted_class'].agg(['count', lambda x: len(x.unique())])
    image_consistency.columns = ['models_tested', 'unique_predictions']
    image_consistency['consistency_ratio'] = image_consistency['unique_predictions'] / image_consistency['models_tested']
    summaries['image_consistency'] = image_consistency.sort_values('consistency_ratio')
    
    # 4. High confidence predictions
    high_conf = df[df['confidence'] > 0.8]
    if not high_conf.empty:
        high_conf_summary = high_conf.groupby(['model_name', 'predicted_class']).size().unstack(fill_value=0)
        summaries['high_confidence_predictions'] = high_conf_summary
    
    # Save summaries
    summary_file = os.path.join(output_dir, "batch_test_summary.txt")
    with open(summary_file, 'w') as f:
        f.write("POSSUMM BATCH TEST SUMMARY REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Total Results: {len(results)}\n")
        f.write(f"Successful Classifications: {len(df)}\n")
        f.write(f"Unique Models: {df['model_name'].nunique()}\n")
        f.write(f"Unique Images: {df['image_name'].nunique()}\n\n")
        
        for summary_name, summary_data in summaries.items():
            f.write(f"{summary_name.upper().replace('_', ' ')}\n")
            f.write("-" * 40 + "\n")
            f.write(str(summary_data))
            f.write("\n\n")
    
    print(f"   📄 Summary report: {summary_file}")
    
    # Save detailed CSV summaries
    for summary_name, summary_data in summaries.items():
        csv_file = os.path.join(output_dir, f"{summary_name}.csv")
        if hasattr(summary_data, 'to_csv'):
            summary_data.to_csv(csv_file)
            print(f"   📊 {summary_name}: {csv_file}")

def main():
    parser = argparse.ArgumentParser(description="Batch test all models against all images")
    parser.add_argument('--models_dir', type=str, 
                       default="./src/training",
                       help='Directory containing model files')
    parser.add_argument('--images_dir', type=str,
                       default="./classifier/new_images", 
                       help='Directory containing images to test')
    parser.add_argument('--output', type=str,
                       default="batch_test_results.json",
                       help='Output file for results')
    parser.add_argument('--max_models', type=int,
                       help='Maximum number of models to test')
    parser.add_argument('--max_images', type=int,
                       help='Maximum number of images to test') 
    parser.add_argument('--no_csv', action='store_true',
                       help='Skip CSV output generation')
    parser.add_argument('--no_summary', action='store_true',
                       help='Skip summary report generation')
    
    args = parser.parse_args()
    
    print(f"🔧 Configuration:")
    print(f"   Models directory: {args.models_dir}")
    print(f"   Images directory: {args.images_dir}")
    print(f"   Output file: {args.output}")
    print(f"   Max models: {args.max_models or 'All'}")
    print(f"   Max images: {args.max_images or 'All'}")
    
    # Run batch testing
    start_time = time.time()
    
    results = batch_test_models_and_images(
        models_dir=args.models_dir,
        images_dir=args.images_dir,
        output_file=args.output,
        max_models=args.max_models,
        max_images=args.max_images,
        save_csv=not args.no_csv
    )
    
    elapsed_time = time.time() - start_time
    
    # Generate summary if requested
    if not args.no_summary and results:
        generate_summary_report(results)
    
    # Final summary
    print(f"\n🎉 BATCH TESTING COMPLETE!")
    print(f"   Total time: {elapsed_time/60:.1f} minutes")
    print(f"   Results processed: {len(results)}")
    print(f"   Average time per classification: {elapsed_time/len(results):.2f} seconds")
    
    if results:
        successful = sum(1 for r in results if r['success'])
        print(f"   Success rate: {successful}/{len(results)} ({successful/len(results)*100:.1f}%)")

if __name__ == "__main__":
    main()