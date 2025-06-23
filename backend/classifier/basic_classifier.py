#!/usr/bin/env python3
"""
Basic Classifier Runner for POSSUMM
Shows predictions with confidence levels for all classes.
"""

import argparse
import os
import sys
from pathlib import Path

from PIL import Image

# Add the classifier directory to the path
script_dir = Path(__file__).parent
classifier_dir = script_dir / "classifier"
sys.path.insert(0, str(classifier_dir))

try:
    from classification import ModernizedClassifier

    print("✅ Successfully imported ModernizedClassifier")
except ImportError as e:
    print(f"❌ Failed to import classifier: {e}")
    print("Make sure you're running this from the POSSUMM/backend directory")
    sys.exit(1)


def classify_single_image(image_path, model_path=None, use_features=True):
    """
    Classify a single image and show confidence for all classes.
    """
    # Validate image path
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return None

    # Load image
    try:
        img = Image.open(image_path).convert("RGB")
        print(f"📸 Loaded image: {os.path.basename(image_path)}")
        print(f"    Size: {img.size}")
    except Exception as e:
        print(f"❌ Failed to load image: {e}")
        return None

    # Create classifier
    try:
        if model_path and os.path.exists(model_path):
            print(
                f"🔧 Loading classifier with trained model: {os.path.basename(model_path)}"
            )
            classifier = ModernizedClassifier(
                model_path=model_path,
                use_features=use_features,
                confidence_threshold=0.65,
                disambiguation_enabled=False,
            )
        else:
            print("🔧 Creating classifier with random weights (no trained model)")
            if model_path:
                print(f"    Model path not found: {model_path}")
            classifier = ModernizedClassifier(
                use_features=use_features,
                confidence_threshold=0.65,
                disambiguation_enabled=False,
            )
    except Exception as e:
        print(f"❌ Failed to create classifier: {e}")
        return None

    # Classify the image
    try:
        print(f"🔍 Classifying image...")
        results = classifier.classify_image(
            img, save_visualization=True, image_path=image_path
        )

        return results
    except Exception as e:
        print(f"❌ Classification failed: {e}")
        return None


def print_results(results):
    """
    Print classification results in a nice format.
    """
    if not results:
        return

    print("\n" + "=" * 60)
    print("📊 CLASSIFICATION RESULTS")
    print("=" * 60)

    # Main prediction
    print(f"🎯 PREDICTION: {results['display_name']}")
    print(f"📈 CONFIDENCE: {results['confidence']:.1%}")
    print(f"🛤️  PATHWAY: {results['pathway']}")

    # All class confidences
    print(f"\n📋 ALL CLASS CONFIDENCES:")
    print("-" * 40)

    # Sort by confidence (highest first)
    sorted_scores = sorted(
        results["confidence_scores"].items(), key=lambda x: x[1], reverse=True
    )

    for class_name, confidence in sorted_scores:
        # Add crown emoji for the predicted class
        marker = "👑" if class_name == results["class_name"] else "  "

        # Color-code confidence levels
        if confidence >= 0.8:
            level = "🟢 HIGH"
        elif confidence >= 0.65:
            level = "🟡 MEDIUM"
        elif confidence >= 0.5:
            level = "🟠 LOW"
        else:
            level = "🔴 VERY LOW"

        print(f"{marker} {class_name:12} : {confidence:6.1%} {level}")

    # Feature information if available
    if results.get("extracted_features"):
        features = results["extracted_features"]
        print(f"\n📏 EXTRACTED FEATURES:")
        print("-" * 40)
        print(f"   Staff lines confidence: {features['staffline_confidence']:.3f}")
        print(f"   Text ratio:             {features['text_ratio']:.3f}")
        print(f"   Top margin:             {features['top_margin']:.3f}")
        print(f"   Bottom margin:          {features['bottom_margin']:.3f}")
        print(f"   Left margin:            {features['left_margin']:.3f}")
        print(f"   Right margin:           {features['right_margin']:.3f}")

    # Additional info
    print(f"\n📝 ADDITIONAL INFO:")
    print("-" * 40)
    print(f"   Features used: {results.get('features_used', 'Unknown')}")
    print(f"   Needs review: {results.get('needs_disambiguation', False)}")

    if results.get("needs_disambiguation"):
        print(f"   ⚠️  Low confidence - consider human review")

    print("=" * 60)


def find_reference_images():
    """
    Find available reference images for testing.
    """
    reference_dir = Path("reference_images")
    if not reference_dir.exists():
        return []

    image_extensions = [".jpg", ".jpeg", ".png", ".jp2"]
    images = []
    for ext in image_extensions:
        images.extend(reference_dir.glob(f"*{ext}"))
        images.extend(reference_dir.glob(f"*{ext.upper()}"))

    return sorted(images)


def find_model_files():
    """
    Find available trained model files.
    """
    model_dir = Path("src/models/dual_pathway")
    if not model_dir.exists():
        return []

    return sorted(model_dir.glob("*.h5"))


def main():
    parser = argparse.ArgumentParser(description="POSSUMM Basic Classifier")
    parser.add_argument(
        "--image", "-i", type=str, help="Path to image file to classify"
    )
    parser.add_argument(
        "--model", "-m", type=str, help="Path to trained model file (.h5)"
    )
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="Disable feature extraction (image-only mode)",
    )
    parser.add_argument(
        "--list-references", action="store_true", help="List available reference images"
    )
    parser.add_argument(
        "--list-models", action="store_true", help="List available model files"
    )

    args = parser.parse_args()

    # List available files if requested
    if args.list_references:
        print("📁 Available reference images:")
        ref_images = find_reference_images()
        if ref_images:
            for img in ref_images:
                print(f"   {img}")
        else:
            print("   No reference images found in reference_images/")
        return

    if args.list_models:
        print("🧠 Available model files:")
        models = find_model_files()
        if models:
            for model in models:
                print(f"   {model}")
        else:
            print("   No model files found in src/models/dual_pathway/")
        return

    # Determine image to classify
    image_path = args.image
    if not image_path:
        # Try to find a reference image
        ref_images = find_reference_images()
        if ref_images:
            image_path = str(ref_images[0])
            print(f"🔍 No image specified, using reference image: {image_path}")
        else:
            print("❌ No image specified and no reference images found.")
            print("Use --image path/to/image.jpg or place images in reference_images/")
            return

    # Determine model to use
    model_path = args.model
    if not model_path:
        models = find_model_files()
        if models:
            model_path = str(models[0])
            print(f"🧠 No model specified, using: {model_path}")

    # Use features unless disabled
    use_features = not args.no_features

    print(f"\n🚀 Starting POSSUMM Classification")
    print(f"   Image: {image_path}")
    print(f"   Model: {model_path or 'Random weights'}")
    print(f"   Features: {'Enabled' if use_features else 'Disabled'}")

    # Run classification
    results = classify_single_image(image_path, model_path, use_features)

    if results:
        print_results(results)

        # Show visualization info
        if results.get("visualization_saved"):
            vis_path = image_path.replace(".", "_classified.")
            print(f"\n💾 Visualization saved to: {vis_path}")
    else:
        print("❌ Classification failed")


if __name__ == "__main__":
    main()
