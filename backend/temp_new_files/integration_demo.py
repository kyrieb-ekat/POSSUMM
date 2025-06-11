#!/usr/bin/env python3
"""
POSSUMM Integration Demo

This script demonstrates how to integrate the modernized classification system
with your existing dual-pathway training pipeline. It shows how to:

1. Load your trained dual-pathway model
2. Use the modernized classifier for inference
3. Implement confidence-based disambiguation
4. Prepare for neume-spotting integration

Usage:
    python integration_demo.py --model_path models/dual_path_model_latest.h5 --test_image path/to/manuscript.jpg
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import tensorflow as tf
from PIL import Image

# Add your project modules to path
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

# Import your modernized components
try:
    from feature_extraction import (
        extract_paleographic_features,
        visualize_feature_extraction,
    )
    from modernized_classifier import ModernizedClassifier, classify_new_image
    from working_dual_pathway import create_dual_pathway_model
except ImportError as e:
    print(f"Import error: {e}")
    print("Make sure all modernized modules are available")
    sys.exit(1)


class POSSUMMIntegration:
    """
    Integration wrapper for POSSUMM classification system.
    Combines dual-pathway model, feature extraction, and disambiguation.
    """

    def __init__(
        self,
        model_path: str = None,
        confidence_threshold: float = 0.65,
        enable_disambiguation: bool = True,
        reference_images_dir: str = None,
    ):
        """
        Initialize POSSUMM integration system.

        Args:
            model_path: Path to trained dual-pathway model
            confidence_threshold: Confidence threshold for disambiguation trigger
            enable_disambiguation: Whether to enable disambiguation system
            reference_images_dir: Directory with reference images for disambiguation
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.enable_disambiguation = enable_disambiguation

        print("🎼 POSSUMM Classification System")
        print("=" * 50)

        # Initialize the modernized classifier
        print("Initializing modernized classifier...")
        self.classifier = ModernizedClassifier(
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            use_features=True,
            num_features=6,
            disambiguation_enabled=enable_disambiguation,
            reference_images_dir=reference_images_dir,
        )

        print(f"✅ POSSUMM system ready!")
        print(f"   Model: {model_path or 'Default architecture'}")
        print(f"   Classes: {list(self.classifier.CLASS_NAMES.values())}")
        print(f"   Confidence threshold: {confidence_threshold}")
        print(f"   Disambiguation: {enable_disambiguation}")

    def classify_manuscript(
        self, image_path: str, save_analysis: bool = True, detailed_output: bool = True
    ) -> Dict[str, Any]:
        """
        Classify a medieval manuscript image with full analysis.

        Args:
            image_path: Path to manuscript image
            save_analysis: Whether to save feature analysis visualization
            detailed_output: Whether to include detailed feature analysis

        Returns:
            Complete classification results
        """
        print(f"\n🔍 Analyzing manuscript: {os.path.basename(image_path)}")

        # Load and validate image
        try:
            img = Image.open(image_path).convert("RGB")
            print(f"   Image size: {img.size}")
        except Exception as e:
            raise ValueError(f"Could not load image: {e}")

        # Start timing
        start_time = time.time()

        # Classify with modernized system
        results = self.classifier.classify_image(
            img=img,
            save_visualization=save_analysis,
            image_path=image_path,
            enable_disambiguation=self.enable_disambiguation,
        )

        # Calculate processing time
        processing_time = time.time() - start_time
        results["processing_time"] = processing_time

        # Add detailed feature analysis if requested
        if detailed_output:
            try:
                from feature_extraction import extract_enhanced_features

                enhanced_features = extract_enhanced_features(img)
                results["enhanced_analysis"] = enhanced_features
            except Exception as e:
                print(f"Warning: Could not extract enhanced features: {e}")

        # Create feature visualization if requested
        if save_analysis:
            try:
                vis_path = image_path.replace(".", "_features.")
                vis_img = visualize_feature_extraction(img, vis_path)
                results["feature_visualization"] = vis_path
                print(f"   Feature analysis saved to: {vis_path}")
            except Exception as e:
                print(f"Warning: Could not save feature visualization: {e}")

        # Print results summary
        self._print_results_summary(results)

        return results

    def _print_results_summary(self, results: Dict[str, Any]) -> None:
        """Print a formatted summary of classification results."""

        print(f"\n📊 Classification Results:")
        print(f"   Predicted class: {results['display_name']}")
        print(f"   Confidence: {results['confidence']:.1%}")
        print(f"   Pathway used: {results['pathway']}")
        print(f"   Processing time: {results['processing_time']:.3f}s")

        # Show confidence scores for all classes
        print(f"\n   Confidence breakdown:")
        confidence_scores = results["confidence_scores"]
        for class_name, confidence in confidence_scores.items():
            indicator = "👑" if class_name == results["class_name"] else "  "
            print(f"   {indicator} {class_name}: {confidence:.1%}")

        # Disambiguation information
        if results.get("disambiguation_used", False):
            print(f"\n🤔 Disambiguation applied:")
            original = results["original_prediction"]
            print(
                f"   Original: {original['class_name']} ({original['confidence']:.1%})"
            )
            print(f"   Final: {results['class_name']} ({results['confidence']:.1%})")
            print(f"   Iterations: {results.get('disambiguation_iterations', 0)}")
        elif results["needs_disambiguation"]:
            print(f"\n⚠️  Low confidence - disambiguation recommended")

        # Feature information
        if results.get("features_used", False) and "extracted_features" in results:
            features = results["extracted_features"]
            print(f"\n📏 Paleographic Features:")
            print(f"   Staff line confidence: {features['staffline_confidence']:.3f}")
            print(f"   Text ratio: {features['text_ratio']:.3f}")
            print(
                f"   Margins: T:{features['top_margin']:.2f} B:{features['bottom_margin']:.2f} L:{features['left_margin']:.2f} R:{features['right_margin']:.2f}"
            )

        # Enhanced analysis
        if "enhanced_analysis" in results:
            enhanced = results["enhanced_analysis"]
            contour = enhanced.get("contour_analysis", {})
            line = enhanced.get("line_analysis", {})

            print(f"\n🔬 Advanced Analysis:")
            print(f"   Neume candidates: {contour.get('neume_candidates', 0)}")
            print(f"   Horizontal lines: {line.get('horizontal_lines', 0)}")
            print(f"   Contour density: {contour.get('contour_density', 0):.4f}")

    def batch_classify(
        self, image_dir: str, output_file: str = None, file_pattern: str = "*.jpg"
    ) -> List[Dict[str, Any]]:
        """
        Classify multiple manuscript images in batch.

        Args:
            image_dir: Directory containing manuscript images
            output_file: Optional CSV file to save results
            file_pattern: File pattern to match (e.g., "*.jpg", "*.png")

        Returns:
            List of classification results for each image
        """
        import csv
        from pathlib import Path

        print(f"\n📁 Batch processing: {image_dir}")

        # Find all matching images
        image_paths = list(Path(image_dir).glob(file_pattern))
        if not image_paths:
            print(f"No images found matching pattern: {file_pattern}")
            return []

        print(f"Found {len(image_paths)} images to process")

        # Process each image
        all_results = []
        for i, image_path in enumerate(image_paths, 1):
            print(f"\n[{i}/{len(image_paths)}] Processing: {image_path.name}")

            try:
                results = self.classify_manuscript(
                    str(image_path),
                    save_analysis=False,  # Skip individual visualizations for batch
                    detailed_output=False,
                )
                results["filename"] = image_path.name
                all_results.append(results)

            except Exception as e:
                print(f"   ❌ Error processing {image_path.name}: {e}")
                error_result = {
                    "filename": image_path.name,
                    "error": str(e),
                    "class_name": "ERROR",
                    "confidence": 0.0,
                }
                all_results.append(error_result)

        # Save results to CSV if requested
        if output_file:
            self._save_batch_results(all_results, output_file)

        # Print batch summary
        self._print_batch_summary(all_results)

        return all_results

    def _save_batch_results(
        self, results: List[Dict[str, Any]], output_file: str
    ) -> None:
        """Save batch results to CSV file."""
        import csv

        if not results:
            return

        # Define CSV columns
        columns = [
            "filename",
            "class_name",
            "display_name",
            "confidence",
            "pathway",
            "processing_time",
            "needs_disambiguation",
            "disambiguation_used",
            "features_used",
        ]

        # Add confidence score columns
        if "confidence_scores" in results[0]:
            class_names = list(results[0]["confidence_scores"].keys())
            columns.extend(
                [f"conf_{name.lower().replace(' ', '_')}" for name in class_names]
            )

        try:
            with open(output_file, "w", newline="", encoding="utf-8") as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=columns)
                writer.writeheader()

                for result in results:
                    # Create row with basic info
                    row = {col: result.get(col, "") for col in columns}

                    # Add confidence scores
                    if "confidence_scores" in result:
                        for class_name, confidence in result[
                            "confidence_scores"
                        ].items():
                            col_name = f"conf_{class_name.lower().replace(' ', '_')}"
                            if col_name in columns:
                                row[col_name] = confidence

                    writer.writerow(row)

            print(f"✅ Batch results saved to: {output_file}")

        except Exception as e:
            print(f"❌ Could not save batch results: {e}")

    def _print_batch_summary(self, results: List[Dict[str, Any]]) -> None:
        """Print summary statistics for batch processing."""
        if not results:
            return

        print(f"\n📈 Batch Processing Summary:")
        print(f"   Total images: {len(results)}")

        # Count successful classifications
        successful = [r for r in results if "error" not in r]
        errors = len(results) - len(successful)

        print(f"   Successful: {len(successful)}")
        if errors > 0:
            print(f"   Errors: {errors}")

        if successful:
            # Class distribution
            class_counts = {}
            confidence_sum = 0
            disambiguation_count = 0

            for result in successful:
                class_name = result.get("class_name", "Unknown")
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
                confidence_sum += result.get("confidence", 0)
                if result.get("disambiguation_used", False):
                    disambiguation_count += 1

            print(f"\n   Class distribution:")
            for class_name, count in sorted(class_counts.items()):
                percentage = count / len(successful) * 100
                print(f"     {class_name}: {count} ({percentage:.1f}%)")

            avg_confidence = confidence_sum / len(successful)
            print(f"\n   Average confidence: {avg_confidence:.1%}")

            if disambiguation_count > 0:
                print(
                    f"   Disambiguation used: {disambiguation_count} images ({disambiguation_count / len(successful) * 100:.1f}%)"
                )

            # Processing time statistics
            times = [
                r.get("processing_time", 0)
                for r in successful
                if r.get("processing_time", 0) > 0
            ]
            if times:
                avg_time = sum(times) / len(times)
                print(f"   Average processing time: {avg_time:.3f}s")


def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description="POSSUMM Integration Demo")
    parser.add_argument(
        "--model_path", type=str, help="Path to trained dual-pathway model"
    )
    parser.add_argument("--test_image", type=str, help="Path to test manuscript image")
    parser.add_argument("--batch_dir", type=str, help="Directory for batch processing")
    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.65,
        help="Confidence threshold for disambiguation",
    )
    parser.add_argument("--reference_dir", type=str, help="Reference images directory")
    parser.add_argument("--output_csv", type=str, help="Output CSV for batch results")
    parser.add_argument(
        "--disable_disambiguation",
        action="store_true",
        help="Disable disambiguation system",
    )

    args = parser.parse_args()

    # Validate arguments
    if not args.test_image and not args.batch_dir:
        print("Please provide either --test_image or --batch_dir")
        return

    # Check if model path exists
    if args.model_path and not os.path.exists(args.model_path):
        print(f"Warning: Model path not found: {args.model_path}")
        print("Will create model with random weights for demonstration")

    try:
        # Initialize POSSUMM integration system
        system = POSSUMMIntegration(
            model_path=args.model_path,
            confidence_threshold=args.confidence_threshold,
            enable_disambiguation=not args.disable_disambiguation,
            reference_images_dir=args.reference_dir,
        )

        # Single image classification
        if args.test_image:
            if not os.path.exists(args.test_image):
                print(f"Test image not found: {args.test_image}")
                return

            print(f"\n🎯 Single Image Classification Demo")
            results = system.classify_manuscript(
                args.test_image, save_analysis=True, detailed_output=True
            )

            # Save detailed results
            results_file = args.test_image.replace(".", "_results.txt")
            save_detailed_results(results, results_file)
            print(f"\n💾 Detailed results saved to: {results_file}")

        # Batch processing
        if args.batch_dir:
            if not os.path.exists(args.batch_dir):
                print(f"Batch directory not found: {args.batch_dir}")
                return

            print(f"\n📦 Batch Processing Demo")
            batch_results = system.batch_classify(
                args.batch_dir,
                output_file=args.output_csv
                or f"{args.batch_dir}/classification_results.csv",
            )

            print(f"\n✅ Batch processing completed!")

        print(f"\n🎉 POSSUMM Integration Demo completed successfully!")

    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback

        traceback.print_exc()


def save_detailed_results(results: Dict[str, Any], output_file: str) -> None:
    """Save detailed classification results to a text file."""
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("POSSUMM Classification Results\n")
            f.write("=" * 50 + "\n\n")

            # Basic classification info
            f.write(f"Predicted Class: {results['display_name']}\n")
            f.write(f"Confidence: {results['confidence']:.1%}\n")
            f.write(f"Class Index: {results['class_index']}\n")
            f.write(f"Pathway Used: {results['pathway']}\n")
            f.write(f"Processing Time: {results['processing_time']:.3f}s\n\n")

            # Confidence scores
            f.write("Confidence Scores:\n")
            for class_name, confidence in results["confidence_scores"].items():
                marker = " ★" if class_name == results["class_name"] else "  "
                f.write(f"{marker} {class_name}: {confidence:.1%}\n")
            f.write("\n")

            # Disambiguation info
            if results.get("disambiguation_used", False):
                f.write("Disambiguation Applied:\n")
                original = results["original_prediction"]
                f.write(
                    f"  Original Prediction: {original['class_name']} ({original['confidence']:.1%})\n"
                )
                f.write(
                    f"  Final Prediction: {results['class_name']} ({results['confidence']:.1%})\n"
                )
                f.write(
                    f"  Iterations: {results.get('disambiguation_iterations', 0)}\n\n"
                )
            elif results["needs_disambiguation"]:
                f.write("Low Confidence - Disambiguation Recommended\n\n")

            # Feature analysis
            if results.get("features_used", False) and "extracted_features" in results:
                features = results["extracted_features"]
                f.write("Paleographic Features:\n")
                f.write(
                    f"  Staff Line Confidence: {features['staffline_confidence']:.4f}\n"
                )
                f.write(f"  Text Ratio: {features['text_ratio']:.4f}\n")
                f.write(f"  Top Margin: {features['top_margin']:.4f}\n")
                f.write(f"  Bottom Margin: {features['bottom_margin']:.4f}\n")
                f.write(f"  Left Margin: {features['left_margin']:.4f}\n")
                f.write(f"  Right Margin: {features['right_margin']:.4f}\n\n")

            # Enhanced analysis
            if "enhanced_analysis" in results:
                enhanced = results["enhanced_analysis"]

                f.write("Enhanced Analysis:\n")

                # Contour analysis
                contour = enhanced.get("contour_analysis", {})
                f.write("  Contour Analysis:\n")
                f.write(f"    Total Contours: {contour.get('num_contours', 0)}\n")
                f.write(f"    Average Area: {contour.get('avg_area', 0):.2f}\n")
                f.write(f"    Neume Candidates: {contour.get('neume_candidates', 0)}\n")
                f.write(
                    f"    Contour Density: {contour.get('contour_density', 0):.6f}\n"
                )

                # Line analysis
                line = enhanced.get("line_analysis", {})
                f.write("  Line Analysis:\n")
                f.write(f"    Horizontal Lines: {line.get('horizontal_lines', 0)}\n")
                f.write(f"    Vertical Lines: {line.get('vertical_lines', 0)}\n")
                f.write(f"    Line Coverage: {line.get('line_coverage', 0):.4f}\n")
                f.write(
                    f"    Average Line Length: {line.get('avg_line_length', 0):.2f}\n"
                )

                # Texture analysis
                texture = enhanced.get("texture_analysis", {})
                f.write("  Texture Analysis:\n")
                f.write(f"    Contrast: {texture.get('contrast', 0):.2f}\n")
                f.write(f"    Edge Density: {texture.get('edge_density', 0):.4f}\n")
                f.write(
                    f"    Texture Variation: {texture.get('texture_variation', 0):.2f}\n"
                )
                f.write(f"    Entropy: {texture.get('entropy', 0):.2f}\n\n")

            # System info
            f.write("System Configuration:\n")
            f.write(
                f"  Confidence Threshold: {results.get('confidence_threshold', 'N/A')}\n"
            )
            f.write(
                f"  Disambiguation Enabled: {results.get('disambiguation_enabled', 'N/A')}\n"
            )

            if "feature_visualization" in results:
                f.write(
                    f"  Feature Visualization: {results['feature_visualization']}\n"
                )

    except Exception as e:
        print(f"Could not save detailed results: {e}")


def demo_model_loading():
    """Demonstrate different ways to load the dual-pathway model."""
    print("\n🔧 Model Loading Demo")
    print("-" * 30)

    # Method 1: Load complete saved model
    print("1. Loading complete saved model...")
    try:
        # This would work if you have a complete .h5 model file
        # model = tf.keras.models.load_model('path/to/complete_model.h5')
        print("   ✅ Complete model loading (example)")
    except Exception as e:
        print(f"   ❌ Complete model loading failed: {e}")

    # Method 2: Create architecture and load weights
    print("2. Creating architecture and loading weights...")
    try:
        model = create_dual_pathway_model(
            architecture="resnet50", use_features=True, num_features=6, num_classes=4
        )

        # This would load weights from your training
        # model.load_weights('path/to/model_weights.h5')

        print(f"   ✅ Model created: {model.count_params():,} parameters")
        print(f"   ✅ Architecture: dual-pathway with features")

    except Exception as e:
        print(f"   ❌ Architecture creation failed: {e}")

    # Method 3: Load specific fold model
    print("3. Loading fold-specific model...")
    try:
        # Your training script saves models per fold
        # model.load_weights('models/dual_pathway/model_fold1_timestamp.weights.h5')
        print("   ✅ Fold model loading (example)")

    except Exception as e:
        print(f"   ❌ Fold model loading failed: {e}")


def demo_confidence_analysis():
    """Demonstrate confidence analysis and threshold tuning."""
    print("\n📊 Confidence Analysis Demo")
    print("-" * 30)

    # Simulate different confidence scenarios
    scenarios = [
        {"name": "High Confidence St. Gall", "probs": [0.89, 0.05, 0.03, 0.03]},
        {"name": "Medium Confidence Hispanic", "probs": [0.15, 0.67, 0.12, 0.06]},
        {"name": "Low Confidence Ambiguous", "probs": [0.28, 0.25, 0.24, 0.23]},
        {"name": "Clear Beneventan", "probs": [0.02, 0.08, 0.85, 0.05]},
    ]

    class_names = ["St. Gall", "Hispanic", "Beneventan", "Square"]
    thresholds = [0.5, 0.65, 0.8, 0.9]

    print("Confidence scenarios and disambiguation triggers:")
    print()

    for scenario in scenarios:
        probs = np.array(scenario["probs"])
        top_class = np.argmax(probs)
        top_confidence = probs[top_class]

        print(f"Scenario: {scenario['name']}")
        print(f"  Prediction: {class_names[top_class]} ({top_confidence:.1%})")

        for threshold in thresholds:
            trigger = "🔴 TRIGGER" if top_confidence < threshold else "✅ OK"
            print(f"  Threshold {threshold:.0%}: {trigger}")

        print()


if __name__ == "__main__":
    # Run the main demo
    main()

    # Additional demos if running directly
    if len(sys.argv) == 1:  # No arguments provided
        print("\n" + "=" * 70)
        print("ADDITIONAL DEMOS")
        print("=" * 70)

        demo_model_loading()
        demo_confidence_analysis()

        print("\n🎯 Usage Examples:")
        print("=" * 50)
        print("# Single image classification:")
        print(
            "python integration_demo.py --test_image manuscript.jpg --model_path models/latest.h5"
        )
        print()
        print("# Batch processing:")
        print(
            "python integration_demo.py --batch_dir test_images/ --output_csv results.csv"
        )
        print()
        print("# With disambiguation disabled:")
        print(
            "python integration_demo.py --test_image test.jpg --disable_disambiguation"
        )
        print()
        print("# Custom confidence threshold:")
        print(
            "python integration_demo.py --test_image test.jpg --confidence_threshold 0.8"
        )
        print()
        print("🔗 Next Steps:")
        print("-" * 20)
        print("1. Train your dual-pathway model using dual_path_training.py")
        print("2. Test the integration with your manuscript images")
        print("3. Adjust confidence thresholds based on your data")
        print("4. Implement neume-spotting features")
        print("5. Deploy to production with FastAPI integration")
        print()
        print("📚 For more information, see the project documentation.")
