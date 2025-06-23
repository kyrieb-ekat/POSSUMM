#!/usr/bin/env python3
"""
Batch Classifier for POSSUMM
Process multiple images and save results to CSV.
"""

import argparse
import csv
import os
import sys
from datetime import datetime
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


class BatchClassifier:
    def __init__(self, model_path=None, use_features=True, confidence_threshold=0.65):
        """
        Initialize the batch classifier.
        """
        self.model_path = model_path
        self.use_features = use_features
        self.confidence_threshold = confidence_threshold
        self.classifier = None
        self.results = []

    def initialize_classifier(self):
        """
        Initialize the classifier once for batch processing.
        """
        try:
            if self.model_path and os.path.exists(self.model_path):
                print(
                    f"🔧 Loading classifier with trained model: {os.path.basename(self.model_path)}"
                )
                self.classifier = ModernizedClassifier(
                    model_path=self.model_path,
                    use_features=self.use_features,
                    confidence_threshold=self.confidence_threshold,
                    disambiguation_enabled=False,
                )
            else:
                print("🔧 Creating classifier with random weights (no trained model)")
                if self.model_path:
                    print(f"    Model path not found: {self.model_path}")
                self.classifier = ModernizedClassifier(
                    use_features=self.use_features,
                    confidence_threshold=self.confidence_threshold,
                    disambiguation_enabled=False,
                )
            return True
        except Exception as e:
            print(f"❌ Failed to create classifier: {e}")
            return False

    def classify_image(self, image_path):
        """
        Classify a single image and return results.
        """
        if not self.classifier:
            return None

        try:
            # Load image
            img = Image.open(image_path).convert("RGB")

            # Classify
            results = self.classifier.classify_image(
                img,
                save_visualization=False,  # Disable for batch processing
                image_path=image_path,
            )

            # Add image path to results
            results["image_path"] = image_path
            results["image_name"] = os.path.basename(image_path)

            return results

        except Exception as e:
            print(f"❌ Failed to classify {image_path}: {e}")
            return None

    def process_directory(self, directory_path, recursive=False):
        """
        Process all images in a directory.
        """
        directory = Path(directory_path)
        if not directory.exists():
            print(f"❌ Directory not found: {directory_path}")
            return False

        # Find image files
        image_extensions = [".jpg", ".jpeg", ".png", ".jp2"]
        image_files = []

        if recursive:
            for ext in image_extensions:
                image_files.extend(directory.rglob(f"*{ext}"))
                image_files.extend(directory.rglob(f"*{ext.upper()}"))
        else:
            for ext in image_extensions:
                image_files.extend(directory.glob(f"*{ext}"))
                image_files.extend(directory.glob(f"*{ext.upper()}"))

        if not image_files:
            print(f"❌ No image files found in {directory_path}")
            return False

        print(f"📂 Found {len(image_files)} images to process")

        # Process each image
        successful = 0
        failed = 0

        for i, image_path in enumerate(image_files, 1):
            print(f"🔍 Processing {i}/{len(image_files)}: {image_path.name}")

            results = self.classify_image(str(image_path))

            if results:
                self.results.append(results)
                successful += 1

                # Show quick result
                conf = results["confidence"]
                pred = results["display_name"]
                print(f"    ✅ {pred} ({conf:.1%})")
            else:
                failed += 1
                print(f"    ❌ Failed")

        print(f"\n📊 Batch processing complete:")
        print(f"    ✅ Successful: {successful}")
        print(f"    ❌ Failed: {failed}")

        return True

    def save_results_csv(self, output_path):
        """
        Save results to a CSV file.
        """
        if not self.results:
            print("❌ No results to save")
            return False

        try:
            with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
                # Determine fieldnames from first result
                first_result = self.results[0]

                # Basic fields
                fieldnames = [
                    "image_name",
                    "image_path",
                    "predicted_class",
                    "display_name",
                    "confidence",
                    "pathway",
                    "needs_review",
                ]

                # Add confidence scores for all classes
                for class_name in first_result["confidence_scores"].keys():
                    fieldnames.append(f"confidence_{class_name}")

                # Add feature fields if available
                if first_result.get("extracted_features"):
                    feature_fields = [
                        "staffline_confidence",
                        "text_ratio",
                        "top_margin",
                        "bottom_margin",
                        "left_margin",
                        "right_margin",
                    ]
                    fieldnames.extend(feature_fields)

                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()

                # Write results
                for result in self.results:
                    row = {
                        "image_name": result["image_name"],
                        "image_path": result["image_path"],
                        "predicted_class": result["class_name"],
                        "display_name": result["display_name"],
                        "confidence": result["confidence"],
                        "pathway": result["pathway"],
                        "needs_review": result.get("needs_disambiguation", False),
                    }

                    # Add confidence scores
                    for class_name, confidence in result["confidence_scores"].items():
                        row[f"confidence_{class_name}"] = confidence

                    # Add features if available
                    if result.get("extracted_features"):
                        features = result["extracted_features"]
                        row.update(
                            {
                                "staffline_confidence": features[
                                    "staffline_confidence"
                                ],
                                "text_ratio": features["text_ratio"],
                                "top_margin": features["top_margin"],
                                "bottom_margin": features["bottom_margin"],
                                "left_margin": features["left_margin"],
                                "right_margin": features["right_margin"],
                            }
                        )

                    writer.writerow(row)

            print(f"💾 Results saved to: {output_path}")
            return True

        except Exception as e:
            print(f"❌ Failed to save CSV: {e}")
            return False

    def print_summary(self):
        """
        Print a summary of the batch processing results.
        """
        if not self.results:
            print("❌ No results to summarize")
            return

        print("\n" + "=" * 60)
        print("📊 BATCH PROCESSING SUMMARY")
        print("=" * 60)

        # Overall stats
        total = len(self.results)
        high_conf = sum(1 for r in self.results if r["confidence"] >= 0.8)
        medium_conf = sum(1 for r in self.results if 0.65 <= r["confidence"] < 0.8)
        low_conf = sum(1 for r in self.results if r["confidence"] < 0.65)

        print(f"📈 CONFIDENCE DISTRIBUTION:")
        print(f"   🟢 High (≥80%):    {high_conf:3d} ({high_conf / total:.1%})")
        print(f"   🟡 Medium (65-80%): {medium_conf:3d} ({medium_conf / total:.1%})")
        print(f"   🔴 Low (<65%):      {low_conf:3d} ({low_conf / total:.1%})")

        # Class distribution
        from collections import Counter

        class_counts = Counter(r["class_name"] for r in self.results)

        print(f"\n🎯 PREDICTED CLASSES:")
        for class_name, count in class_counts.most_common():
            print(f"   {class_name:12}: {count:3d} ({count / total:.1%})")

        # Average confidence by class
        print(f"\n📊 AVERAGE CONFIDENCE BY CLASS:")
        for class_name in class_counts.keys():
            class_results = [r for r in self.results if r["class_name"] == class_name]
            avg_conf = sum(r["confidence"] for r in class_results) / len(class_results)
            print(f"   {class_name:12}: {avg_conf:.1%}")

        # Pathway usage
        pathway_counts = Counter(r["pathway"] for r in self.results)
        print(f"\n🛤️  PATHWAY USAGE:")
        for pathway, count in pathway_counts.items():
            print(f"   {pathway:12}: {count:3d} ({count / total:.1%})")

        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="POSSUMM Batch Classifier")
    parser.add_argument(
        "--directory",
        "-d",
        type=str,
        required=True,
        help="Directory containing images to classify",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="Output CSV file (default: results_TIMESTAMP.csv)",
    )
    parser.add_argument(
        "--model", "-m", type=str, help="Path to trained model file (.h5)"
    )
    parser.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="Process subdirectories recursively",
    )
    parser.add_argument(
        "--no-features",
        action="store_true",
        help="Disable feature extraction (image-only mode)",
    )
    parser.add_argument(
        "--confidence-threshold",
        "-t",
        type=float,
        default=0.65,
        help="Confidence threshold for review flagging (default: 0.65)",
    )

    args = parser.parse_args()

    # Generate output filename if not specified
    if not args.output:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"classification_results_{timestamp}.csv"

    # Use features unless disabled
    use_features = not args.no_features

    print(f"🚀 Starting POSSUMM Batch Classification")
    print(f"   Directory: {args.directory}")
    print(f"   Recursive: {args.recursive}")
    print(f"   Model: {args.model or 'Random weights'}")
    print(f"   Features: {'Enabled' if use_features else 'Disabled'}")
    print(f"   Confidence threshold: {args.confidence_threshold}")
    print(f"   Output: {args.output}")

    # Initialize batch classifier
    batch_classifier = BatchClassifier(
        model_path=args.model,
        use_features=use_features,
        confidence_threshold=args.confidence_threshold,
    )

    if not batch_classifier.initialize_classifier():
        print("❌ Failed to initialize classifier")
        return

    # Process directory
    if batch_classifier.process_directory(args.directory, args.recursive):
        # Save results
        batch_classifier.save_results_csv(args.output)

        # Print summary
        batch_classifier.print_summary()
    else:
        print("❌ Batch processing failed")


if __name__ == "__main__":
    main()
