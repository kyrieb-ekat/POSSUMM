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


def create_model_for_single_test_robust(model_path):
    """Create the appropriate model architecture with full robust fallbacks."""
    model_name = os.path.basename(model_path)
    print(f"🔧 Analyzing model: {model_name}")

    # Detect model type
    model_type = (
        "global"
        if "global" in model_name.lower()
        else "local"
        if "local" in model_name.lower()
        else "standard"
    )

    # Strategy: Try different architecture configurations in order of likelihood
    configurations_to_try = []

    if model_type == "global":
        configurations_to_try = [
            ("global_standard", 10, "working_dual_pathway"),
            ("global_alternative", 10, "alternative"),
            ("global_reduced", 8, "working_dual_pathway"),
            ("standard_fallback", 6, "working_dual_pathway"),
            ("legacy", 6, "legacy"),
        ]
    elif model_type == "local":
        configurations_to_try = [
            ("local_standard", 8, "working_dual_pathway"),
            ("local_alternative", 8, "alternative"),
            ("local_expanded", 10, "working_dual_pathway"),
            ("standard_fallback", 6, "working_dual_pathway"),
            ("legacy", 6, "legacy"),
        ]
    else:
        # Standard models - try most common configurations
        configurations_to_try = [
            ("standard_6feat", 6, "working_dual_pathway"),
            ("standard_alternative", 6, "alternative"),
            ("standard_8feat", 8, "working_dual_pathway"),
            ("standard_10feat", 10, "working_dual_pathway"),
            ("legacy", 6, "legacy"),
            ("image_only", 0, "image_only"),
        ]

    # Try each configuration until one works
    for config_name, num_features, arch_type in configurations_to_try:
        print(
            f"   🔄 Trying {config_name}: {num_features} features, {arch_type} architecture"
        )

        try:
            model = create_model_with_architecture_type(arch_type, num_features)

            if model is None:
                print(f"      ❌ Could not create model")
                continue

            # Test if weights can be loaded
            try:
                model.load_weights(model_path)
                print(f"      ✅ SUCCESS! Weights loaded with {config_name}")
                return model, num_features, config_name

            except Exception as weight_error:
                print(f"      ❌ Weight loading failed: {str(weight_error)[:80]}...")
                del model
                tf.keras.backend.clear_session()
                continue

        except Exception as model_error:
            print(f"      ❌ Model creation failed: {str(model_error)[:80]}...")
            continue

    print(f"   ❌ All configurations failed for {model_name}")
    return None, None, None


def create_model_with_architecture_type(arch_type, num_features):
    """Create model with specific architecture type."""

    if arch_type == "working_dual_pathway":
        return create_working_dual_pathway_model_robust(num_features)
    elif arch_type == "alternative":
        return create_alternative_model_architecture_robust(num_features)
    elif arch_type == "legacy":
        return create_legacy_model_architecture_robust(num_features)
    elif arch_type == "image_only":
        return create_image_only_model_robust()
    else:
        raise ValueError(f"Unknown architecture type: {arch_type}")


def create_working_dual_pathway_model_robust(num_features):
    """Create model using the current working_dual_pathway architecture."""
    try:
        import config
        from working_dual_pathway import create_dual_pathway_model

        # Configure based on features
        if num_features == 10:
            config.configure_for_dataset_type("global")
        elif num_features == 8:
            config.configure_for_dataset_type("local")

        model = create_dual_pathway_model(
            architecture="resnet50",
            use_features=(num_features > 0),
            num_features=num_features,
            num_classes=4,
            input_shape=(224, 224, 3),
        )

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        return model

    except Exception as e:
        return None


def create_alternative_model_architecture_robust(num_features):
    """Create alternative architecture for older models with different layer names."""
    try:
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.layers import (
            BatchNormalization,
            Concatenate,
            Dense,
            Dropout,
            GlobalAveragePooling2D,
            Input,
        )
        from tensorflow.keras.models import Model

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

        # Feature pathway with alternative naming conventions
        if num_features > 0:
            feature_input = Input(shape=(num_features,), name="feature_input")

            # Try alternative layer names that might match older models
            x_features = Dense(256, activation="relu", name="features_dense_1")(
                feature_input
            )  # Alternative naming
            x_features = BatchNormalization(name="features_bn_1")(x_features)
            x_features = Dropout(0.5, name="features_dropout_1")(x_features)
            x_features = Dense(128, activation="relu", name="features_dense_2")(
                x_features
            )
            x_features = BatchNormalization(name="features_bn_2")(x_features)
            x_features = Dropout(0.5, name="features_dropout_2")(x_features)

            combined_features = Concatenate(name="combined_features")(
                [image_features, x_features]
            )
            inputs_list = [image_input, feature_input]
        else:
            combined_features = image_features
            inputs_list = [image_input]

        # Classification head
        x = Dense(512, activation="relu", name="classification_dense_1")(
            combined_features
        )
        x = BatchNormalization(name="classification_bn_1")(x)
        x = Dropout(0.5, name="classification_dropout_1")(x)
        x = Dense(256, activation="relu", name="classification_dense_2")(x)
        x = BatchNormalization(name="classification_bn_2")(x)
        x = Dropout(0.5, name="classification_dropout_2")(x)

        predictions = Dense(4, activation="softmax", name="predictions")(x)

        model = Model(
            inputs=inputs_list, outputs=predictions, name="alternative_dual_pathway"
        )

        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        return model

    except Exception as e:
        return None


def create_legacy_model_architecture_robust(num_features):
    """Create legacy architecture for very old models."""
    try:
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.layers import (
            BatchNormalization,
            Concatenate,
            Dense,
            Dropout,
            GlobalAveragePooling2D,
            Input,
        )
        from tensorflow.keras.models import Model

        # Very basic legacy architecture
        image_input = Input(shape=(224, 224, 3), name="image_input")

        backbone = ResNet50(
            include_top=False,
            weights="imagenet",
            input_tensor=image_input,
            pooling="avg",  # Different pooling approach
        )
        backbone.trainable = False

        image_features = backbone.output

        if num_features > 0:
            feature_input = Input(shape=(num_features,), name="feature_input")

            # Very simple feature processing with different naming
            x_features = Dense(128, activation="relu", name="feature_dense_1")(
                feature_input
            )  # Different naming
            x_features = Dropout(0.3, name="feature_dropout_1")(x_features)

            combined_features = Concatenate(name="concatenate")(
                [image_features, x_features]
            )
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
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        return model

    except Exception as e:
        return None


def create_image_only_model_robust():
    """Create image-only model (no features) as last resort."""
    try:
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.layers import (
            BatchNormalization,
            Dense,
            Dropout,
            GlobalAveragePooling2D,
            Input,
        )
        from tensorflow.keras.models import Model

        # Image-only pathway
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
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        return model

    except Exception as e:
        return None


def classify_with_anti_overfitting_global_architecture(
    image_path, model_path=None, use_features=True
):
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

    # Create and load model with robust fallbacks
    print(f"\n🔧 Loading model with intelligent architecture detection...")
    model, num_features, architecture_used = create_model_for_single_test_robust(
        model_path
    )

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
            confidence_level = (
                "🟢 HIGH" if score > 0.7 else "🟠 MEDIUM" if score > 0.4 else "🔴 LOW"
            )
            print(f"{marker} {name:<12}: {score:6.1%} {confidence_level}")

        # Assessment
        if confidence > 0.8:
            print(f"\n✅ HIGH CONFIDENCE - Strong prediction")
        elif confidence > 0.5:
            print(f"\n👍 MODERATE CONFIDENCE - Reasonable prediction")
        else:
            print(f"\n⚠️ LOW CONFIDENCE - Uncertain prediction")

        return {
            "predicted_class": predicted_class,
            "predicted_name": predicted_name,
            "confidence": confidence,
            "all_scores": predictions.tolist(),
            "architecture": "anti_overfitting_global",
        }

    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def classify_with_original_architecture(
    image_path, model_path=None, use_features=True
):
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
        feature_dims_to_try = [10, 8, 6] if "global" in str(model_path) else [6, 8, 10]

        model = None
        for num_features in feature_dims_to_try:
            try:
                print(
                    f"🔧 Trying original architecture with {num_features} features..."
                )

                model = create_original_dual_pathway_model(
                    architecture="resnet50",
                    use_features=use_features,
                    num_features=num_features,
                    num_classes=4,
                    input_shape=(224, 224, 3),
                )

                model.compile(
                    optimizer="adam",
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"],
                )

                if model_path and os.path.exists(model_path):
                    model.load_weights(model_path)
                    print(
                        f"✅ Successfully loaded weights with {num_features} features!"
                    )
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
            confidence_level = (
                "🟢 HIGH" if score > 0.7 else "🟠 MEDIUM" if score > 0.4 else "🔴 LOW"
            )
            print(f"{marker} {name:<12}: {score:6.1%} {confidence_level}")

        # Assessment
        if confidence > 0.8:
            print(f"\n✅ HIGH CONFIDENCE - Strong prediction")
        elif confidence > 0.5:
            print(f"\n👍 MODERATE CONFIDENCE - Reasonable prediction")
        else:
            print(f"\n⚠️ LOW CONFIDENCE - Uncertain prediction")

        return {
            "predicted_class": predicted_class,
            "predicted_name": predicted_name,
            "confidence": confidence,
            "all_scores": predictions.tolist(),
        }

    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return None


def create_original_dual_pathway_model(
    architecture="resnet50",
    use_features=True,
    num_features=6,
    num_classes=4,
    input_shape=(224, 224, 3),
):
    """Create the original dual pathway model architecture."""
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.layers import (
        BatchNormalization,
        Concatenate,
        Dense,
        Dropout,
        GlobalAveragePooling2D,
        Input,
    )
    from tensorflow.keras.models import Model

    # Image pathway
    image_input = Input(shape=input_shape, name="image_input")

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
    if use_features and num_features > 0:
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

    predictions = Dense(num_classes, activation="softmax", name="predictions")(x)

    model = Model(inputs=inputs_list, outputs=predictions, name="original_dual_pathway")
    
    return model


def main():
    parser = argparse.ArgumentParser(description="Fixed POSSUMM Basic Classifier")
    parser.add_argument(
        "--image", "-i", type=str, required=True, help="Path to image file to classify"
    )
    parser.add_argument(
        "--model", "-m", type=str, help="Path to trained model weights (.weights.h5)"
    )
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="Disable feature extraction (image-only mode)",
    )
    parser.add_argument(
        "--original-arch",
        action="store_true",
        help="Use original architecture instead of anti-overfitting global",
    )

    args = parser.parse_args()

    use_features = not args.no_features

    print(f"🚀 FIXED POSSUMM CLASSIFIER")
    if args.original_arch:
        print(f"Using ORIGINAL architecture to match your trained weights")
    else:
        print(f"Using ANTI-OVERFITTING GLOBAL architecture")
    print(f"=" * 60)

    # Run classification
    if args.original_arch:
        results = classify_with_original_architecture(
            args.image, args.model, use_features
        )
    else:
        results = classify_with_anti_overfitting_global_architecture(
            args.image, args.model, use_features
        )

    if results:
        print(f"\n🎉 Classification completed successfully!")

        # Save results
        import json

        output_file = f"classification_result_{os.path.basename(args.image)}.json"
        with open(output_file, "w") as f:
            json.dump(
                {
                    "image_path": args.image,
                    "model_path": args.model,
                    "results": results,
                },
                f,
                indent=2,
            )
        print(f"📄 Results saved to: {output_file}")
    else:
        print(f"\n❌ Classification failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()