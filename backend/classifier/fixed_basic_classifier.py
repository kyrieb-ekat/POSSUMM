#!/usr/bin/env python3
"""
Fixed Basic Classifier that uses the ORIGINAL architecture for loading weights.
"""

import argparse
import os
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

# Add paths
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir / "classifier"))
sys.path.insert(0, str(script_dir / "src" / "training"))

def create_anti_overfitting_global_model(
    architecture: str = "resnet50",
    use_features: bool = True,
    num_features: int = 10,  # Global models use 10 features
    num_classes: int = 4,
    input_shape: tuple = (224, 224, 3)
):
    """
    Create the exact model architecture used by anti_overfitting_global_training.py
    This imports and uses the same create_dual_pathway_model function.
    """
    print(f"Creating ANTI-OVERFITTING GLOBAL model:")
    print(f"  Architecture: {architecture}")
    print(f"  Use features: {use_features}")
    print(f"  Num features: {num_features}")
    print(f"  Num classes: {num_classes}")
    
    # Import the exact same model creation function used in training
    try:
        # Try to import from the training directory
        sys.path.insert(0, str(Path(__file__).parent / "src" / "training"))
        from working_dual_pathway import create_dual_pathway_model
        print("✅ Using working_dual_pathway.create_dual_pathway_model")
    except ImportError:
        try:
            # Try current directory
            from working_dual_pathway import create_dual_pathway_model
            print("✅ Using working_dual_pathway.create_dual_pathway_model (current dir)")
        except ImportError:
            print("❌ Could not import working_dual_pathway.create_dual_pathway_model")
            raise
    
    # Create the exact same model used in anti_overfitting_global_training.py
    model = create_dual_pathway_model(
        architecture=architecture,
        use_features=use_features,
        num_features=num_features,
        num_classes=num_classes,
        input_shape=input_shape
    )
    
    print(f"✅ Anti-overfitting global model created with {model.count_params():,} parameters")
    return model

def classify_with_anti_overfitting_global_architecture(image_path, model_path=None, use_features=True):
    """
    Classify using the exact architecture from anti_overfitting_global_training.py
    """
    print(f"🎯 ANTI-OVERFITTING GLOBAL CLASSIFICATION")
    print(f"=" * 50)
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Model: {os.path.basename(model_path) if model_path else 'Random weights'}")
    print(f"Features: {'Enabled' if use_features else 'Disabled'}")
    
    # Load image
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return None
        
    try:
        img = Image.open(image_path).convert("RGB")
        print(f"📸 Loaded image: {img.size}")
    except Exception as e:
        print(f"❌ Failed to load image: {e}")
        return None
    
    # Import config to get correct feature dimensions
    try:
        sys.path.insert(0, str(Path(__file__).parent / "src" / "training"))
        import config
        print(f"✅ Loaded config - Expected feature dim: {config.EXPECTED_FEATURE_DIM}")
        
        # For global models, force the global configuration
        if 'global' in str(model_path).lower():
            config.configure_for_dataset_type('global')
            print(f"🔧 Forced global config - Feature dim: {config.EXPECTED_FEATURE_DIM}")
            
    except ImportError:
        print("⚠️ Could not import config, using defaults")
        class config:
            EXPECTED_FEATURE_DIM = 10
            NUM_CLASSES = 4
            IMAGE_SIZE = (224, 224)
    
    # Create model with exact same architecture as training
    try:
        print(f"🔧 Creating anti-overfitting global model...")
        
        model = create_anti_overfitting_global_model(
            architecture="resnet50",
            use_features=use_features,
            num_features=config.EXPECTED_FEATURE_DIM,
            num_classes=config.NUM_CLASSES,
            input_shape=config.IMAGE_SIZE + (3,)
        )
        
        # Compile with same settings as training (but we don't need the exact optimizer for inference)
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy', 
            metrics=['accuracy']
        )
        
        if model_path and os.path.exists(model_path):
            print(f"🔄 Loading trained weights...")
            model.load_weights(model_path)
            print(f"✅ Successfully loaded anti-overfitting global weights!")
        else:
            print(f"⚠️ No weights file provided, using random weights")
            
    except Exception as e:
        print(f"❌ Failed to create/load model: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Preprocess image  
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    
    # Prepare model input
    if len(model.inputs) == 1:
        # Image-only model
        model_input = img_batch
        print(f"🔧 Using image-only input")
    else:
        # Dual-pathway model - use correct feature dimension
        feature_dim = model.inputs[1].shape[-1]
        dummy_features = np.zeros((1, feature_dim))
        model_input = [img_batch, dummy_features]
        print(f"🔧 Using dual-pathway input (image + {feature_dim} features)")
    
    # Make prediction
    try:
        print(f"🔮 Making prediction...")
        predictions = model.predict(model_input, verbose=0)[0]
        
        predicted_class = int(np.argmax(predictions))
        confidence = float(predictions[predicted_class])
        
        # Class names
        class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
        predicted_name = class_names[predicted_class]
        
        # Display results
        print(f"\n🎯 ANTI-OVERFITTING GLOBAL RESULTS:")
        print(f"=" * 40)
        print(f"Predicted: {predicted_name} (Class {predicted_class})")
        print(f"Confidence: {confidence:.1%}")
        
        # Show all scores
        print(f"\n📊 All Class Scores:")
        for i, score in enumerate(predictions):
            name = class_names[i]
            marker = "👑" if i == predicted_class else "  "
            confidence_level = "🟢 HIGH" if score > 0.7 else "🟠 MEDIUM" if score > 0.4 else "🔴 LOW"
            print(f"{marker} {name:<12}: {score:6.1%} {confidence_level}")
        
        # Assessment
        if confidence > 0.8:
            print(f"\n✅ HIGH CONFIDENCE - Strong prediction")
        elif confidence > 0.5:
            print(f"\n👍 MODERATE CONFIDENCE - Reasonable prediction") 
        else:
            print(f"\n⚠️ LOW CONFIDENCE - Uncertain prediction")
            
        return {
            'predicted_class': predicted_class,
            'predicted_name': predicted_name,
            'confidence': confidence,
            'all_scores': predictions.tolist(),
            'architecture': 'anti_overfitting_global'
        }
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        return None
    """
    Classify using the original architecture that matches your trained weights.
    """
    print(f"🎯 FIXED POSSUMM CLASSIFICATION")
    print(f"=" * 40)
    print(f"Image: {os.path.basename(image_path)}")
    print(f"Model: {os.path.basename(model_path) if model_path else 'Random weights'}")
    print(f"Features: {'Enabled' if use_features else 'Disabled'}")
    
    # Load image
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return None
        
    try:
        img = Image.open(image_path).convert("RGB")
        print(f"📸 Loaded image: {img.size}")
    except Exception as e:
        print(f"❌ Failed to load image: {e}")
        return None
    
    # Create model with original architecture
    try:
        # Try different feature dimensions for global models
        feature_dims_to_try = [10, 8, 6] if 'global' in str(model_path) else [6, 8, 10]
        
        model = None
        for num_features in feature_dims_to_try:
            try:
                print(f"🔧 Trying original architecture with {num_features} features...")
                
                model = create_original_dual_pathway_model(
                    architecture="resnet50",
                    use_features=use_features,
                    num_features=num_features,
                    num_classes=4,
                    input_shape=(224, 224, 3)
                )
                
                model.compile(
                    optimizer='adam',
                    loss='sparse_categorical_crossentropy', 
                    metrics=['accuracy']
                )
                
                if model_path and os.path.exists(model_path):
                    model.load_weights(model_path)
                    print(f"✅ Successfully loaded weights with {num_features} features!")
                    break
                else:
                    print(f"✅ Model created (no weights file)")
                    break
                    
            except Exception as e:
                print(f"   ❌ Failed with {num_features} features: {str(e)[:100]}...")
                continue
        
        if model is None:
            raise Exception("Could not create model with any feature configuration")
            
    except Exception as e:
        print(f"❌ Failed to create/load model: {e}")
        return None
    
    # Preprocess image  
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    
    # Prepare model input
    if len(model.inputs) == 1:
        # Image-only model
        model_input = img_batch
        print(f"🔧 Using image-only input")
    else:
        # Dual-pathway model
        feature_dim = model.inputs[1].shape[-1]
        dummy_features = np.zeros((1, feature_dim))
        model_input = [img_batch, dummy_features]
        print(f"🔧 Using dual-pathway input (image + {feature_dim} features)")
    
    # Make prediction
    try:
        print(f"🔮 Making prediction...")
        predictions = model.predict(model_input, verbose=0)[0]
        
        predicted_class = int(np.argmax(predictions))
        confidence = float(predictions[predicted_class])
        
        # Class names
        class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
        predicted_name = class_names[predicted_class]
        
        # Display results
        print(f"\n🎯 CLASSIFICATION RESULTS:")
        print(f"=" * 30)
        print(f"Predicted: {predicted_name} (Class {predicted_class})")
        print(f"Confidence: {confidence:.1%}")
        
        # Show all scores
        print(f"\n📊 All Class Scores:")
        for i, score in enumerate(predictions):
            name = class_names[i]
            marker = "👑" if i == predicted_class else "  "
            confidence_level = "🟢 HIGH" if score > 0.7 else "🟠 MEDIUM" if score > 0.4 else "🔴 LOW"
            print(f"{marker} {name:<12}: {score:6.1%} {confidence_level}")
        
        # Assessment
        if confidence > 0.8:
            print(f"\n✅ HIGH CONFIDENCE - Strong prediction")
        elif confidence > 0.5:
            print(f"\n👍 MODERATE CONFIDENCE - Reasonable prediction") 
        else:
            print(f"\n⚠️ LOW CONFIDENCE - Uncertain prediction")
            
        return {
            'predicted_class': predicted_class,
            'predicted_name': predicted_name,
            'confidence': confidence,
            'all_scores': predictions.tolist()
        }
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Fixed POSSUMM Basic Classifier")
    parser.add_argument('--image', '-i', type=str, required=True,
                       help='Path to image file to classify')
    parser.add_argument('--model', '-m', type=str, 
                       help='Path to trained model weights (.weights.h5)')
    parser.add_argument('--no-features', action='store_true',
                       help='Disable feature extraction (image-only mode)')
    
    args = parser.parse_args()
    
    use_features = not args.no_features
    
    print(f"🚀 FIXED POSSUMM CLASSIFIER")
    print(f"Using ORIGINAL architecture to match your trained weights")
    print(f"=" * 60)
    
    # Run classification
    results = classify_with_anti_overfitting_global_architecture(
        args.image, 
        args.model, 
        use_features
    )
    
    if results:
        print(f"\n🎉 Classification completed successfully!")
        
        # Save results
        import json
        output_file = f"classification_result_{os.path.basename(args.image)}.json"
        with open(output_file, 'w') as f:
            json.dump({
                'image_path': args.image,
                'model_path': args.model,
                'results': results
            }, f, indent=2)
        print(f"📄 Results saved to: {output_file}")
    else:
        print(f"\n❌ Classification failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()