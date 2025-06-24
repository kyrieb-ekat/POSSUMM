#!/usr/bin/env python3
"""
Enhanced POSSUMM Analyzer for Unseen Data Evaluation
Specifically designed to test model performance on completely new, unseen images.
"""

import os
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class UnseenDataAnalyzer(POSSUMMAnalyzer):
    """Specialized analyzer for evaluating models on unseen data."""

    def __init__(
        self,
        unseen_data_dir,
        models_dir=".",
        output_dir="unseen_analysis",
        force_dataset_type=None,
        include_original_test=True,
    ):
        """
        Initialize analyzer for unseen data evaluation.

        Args:
            unseen_data_dir: Path to directory with completely unseen images
            include_original_test: Whether to also test on original test set for comparison
        """
        super().__init__(models_dir, output_dir, force_dataset_type)

        self.test_directories = {"unseen": unseen_data_dir}

        # Optionally include original test set for comparison
        if include_original_test:
            original_test = os.path.join(config.PROCESSED_DATA_ROOT, "test")
            if os.path.exists(original_test):
                self.test_directories["original"] = original_test
                print("✅ Will compare against original test set")

        print(f"🎯 Unseen Data Analyzer initialized")
        print(f"   Unseen data: {unseen_data_dir}")
        print(f"   Test sets: {list(self.test_directories.keys())}")

    def validate_unseen_data(self):
        """Validate that unseen data directory has proper structure."""
        unseen_dir = self.test_directories["unseen"]

        print(f"🔍 Validating unseen data structure...")
        issues = []
        class_counts = {}

        if not os.path.exists(unseen_dir):
            issues.append(f"Unseen data directory not found: {unseen_dir}")
            return False, issues, {}

        for class_name in self.class_names:
            class_dir = os.path.join(unseen_dir, class_name)
            if not os.path.exists(class_dir):
                issues.append(f"Missing class directory: {class_name}")
                class_counts[class_name] = 0
            else:
                files = [
                    f
                    for f in os.listdir(class_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
                class_counts[class_name] = len(files)

                if len(files) == 0:
                    issues.append(f"No images in {class_name} directory")

        # Print validation results
        if issues:
            print("⚠️ Validation issues found:")
            for issue in issues:
                print(f"   - {issue}")
        else:
            print("✅ Validation passed!")

        print("📊 Unseen data distribution:")
        total_images = 0
        for class_name, count in class_counts.items():
            print(f"   {class_name}: {count} images")
            total_images += count
        print(f"   Total: {total_images} images")

        return len(issues) == 0, issues, class_counts

    def analyze_data_characteristics(self):
        """Analyze characteristics of unseen vs. original data."""
        print("🔬 Analyzing data characteristics...")

        characteristics = {}

        for test_name, test_dir in self.test_directories.items():
            print(f"\n📊 Analyzing {test_name} dataset...")

            # Count images per class
            class_counts = {}
            image_sizes = []
            file_formats = Counter()

            for class_name in self.class_names:
                class_dir = os.path.join(test_dir, class_name)
                if not os.path.exists(class_dir):
                    class_counts[class_name] = 0
                    continue

                files = [
                    f
                    for f in os.listdir(class_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
                class_counts[class_name] = len(files)

                # Analyze a sample of images for characteristics
                for i, filename in enumerate(files[:10]):  # Sample first 10
                    file_path = os.path.join(class_dir, filename)
                    try:
                        from PIL import Image

                        with Image.open(file_path) as img:
                            image_sizes.append(img.size)
                            file_formats[img.format] += 1
                    except Exception as e:
                        print(f"   ⚠️ Could not analyze {filename}: {e}")

            characteristics[test_name] = {
                "class_counts": class_counts,
                "total_images": sum(class_counts.values()),
                "avg_image_size": np.mean(image_sizes, axis=0) if image_sizes else None,
                "file_formats": dict(file_formats),
                "class_balance": self._calculate_balance_score(class_counts),
            }

        return characteristics

    def _calculate_balance_score(self, class_counts):
        """Calculate how balanced the class distribution is (0=perfectly balanced, 1=completely imbalanced)."""
        counts = list(class_counts.values())
        if sum(counts) == 0:
            return 1.0

        max_count = max(counts)
        min_count = min([c for c in counts if c > 0])

        if max_count == 0:
            return 1.0

        return 1 - (min_count / max_count)

    def run_unseen_evaluation(self, model_files=None):
        """Run comprehensive evaluation on unseen data."""
        print("🚀 STARTING UNSEEN DATA EVALUATION")
        print("=" * 60)

        # Validate unseen data first
        is_valid, issues, class_counts = self.validate_unseen_data()
        if not is_valid:
            print("❌ Cannot proceed due to validation issues!")
            return None

        # Analyze data characteristics
        characteristics = self.analyze_data_characteristics()

        # Find model files if not provided
        if model_files is None:
            model_files = []
            for file in os.listdir(self.models_dir):
                if "best.weights.h5" in file and (
                    "model_fold" in file or "global_model_fold" in file
                ):
                    model_files.append(file)

            if not model_files:
                print("❌ No model files found!")
                return None

        print(f"📁 Found {len(model_files)} model files")

        # Run the comprehensive analysis
        all_results = self.run_comprehensive_analysis(model_files)

        # Generate unseen-specific analysis
        self.generate_unseen_analysis_report(all_results, characteristics)

        # Create performance comparison visualizations
        self.create_unseen_vs_original_plots(all_results)

        return all_results

    def generate_unseen_analysis_report(self, all_results, characteristics):
        """Generate specialized report for unseen data analysis."""
        report_path = os.path.join(self.output_dir, "unseen_data_report.txt")

        with open(report_path, "w") as f:
            f.write("POSSUMM UNSEEN DATA EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")

            # Data characteristics
            f.write("DATA CHARACTERISTICS:\n")
            f.write("-" * 30 + "\n")
            for test_name, chars in characteristics.items():
                f.write(f"\n{test_name.upper()}:\n")
                f.write(f"  Total images: {chars['total_images']}\n")
                f.write(f"  Class balance score: {chars['class_balance']:.3f}\n")
                f.write(f"  Class distribution:\n")
                for class_name, count in chars["class_counts"].items():
                    percentage = (
                        (count / chars["total_images"] * 100)
                        if chars["total_images"] > 0
                        else 0
                    )
                    f.write(f"    {class_name}: {count} ({percentage:.1f}%)\n")

            # Performance comparison
            f.write(f"\nPERFORMANCE ANALYSIS:\n")
            f.write("-" * 30 + "\n")

            if "unseen" in all_results and "original" in all_results:
                f.write("\nGeneralization Analysis (Original vs Unseen):\n")

                for i, result in enumerate(all_results["original"]["results"]):
                    model_name = result["model_name"].replace("_original", "")
                    original_acc = result["accuracy"]

                    # Find corresponding unseen result
                    unseen_acc = None
                    for unseen_result in all_results["unseen"]["results"]:
                        if model_name in unseen_result["model_name"]:
                            unseen_acc = unseen_result["accuracy"]
                            break

                    if unseen_acc is not None:
                        performance_drop = original_acc - unseen_acc
                        drop_percentage = (
                            (performance_drop / original_acc * 100)
                            if original_acc > 0
                            else 0
                        )

                        f.write(f"\n{model_name}:\n")
                        f.write(f"  Original test: {original_acc:.4f}\n")
                        f.write(f"  Unseen data:   {unseen_acc:.4f}\n")
                        f.write(
                            f"  Performance drop: {performance_drop:.4f} ({drop_percentage:.1f}%)\n"
                        )

                        if drop_percentage > 20:
                            f.write(
                                f"  ⚠️ SIGNIFICANT PERFORMANCE DROP - Possible overfitting\n"
                            )
                        elif drop_percentage > 10:
                            f.write(
                                f"  📊 Moderate performance drop - Expected for unseen data\n"
                            )
                        else:
                            f.write(f"  ✅ Good generalization to unseen data\n")

            # Recommendations
            f.write(f"\nRECOMMENDATIONS:\n")
            f.write("-" * 30 + "\n")

            if "unseen" in all_results:
                unseen_results = all_results["unseen"]["results"]
                if unseen_results:
                    best_unseen = max(unseen_results, key=lambda x: x["accuracy"])
                    avg_unseen = np.mean([r["accuracy"] for r in unseen_results])

                    if avg_unseen < 0.5:
                        f.write("🚨 CRITICAL: Very poor performance on unseen data\n")
                        f.write("  - Consider collecting more diverse training data\n")
                        f.write(
                            "  - Review data preprocessing and feature extraction\n"
                        )
                        f.write("  - Investigate domain adaptation techniques\n")
                    elif avg_unseen < 0.7:
                        f.write("📈 MODERATE: Room for improvement on unseen data\n")
                        f.write("  - Implement data augmentation strategies\n")
                        f.write("  - Consider ensemble methods\n")
                        f.write("  - Add regularization to reduce overfitting\n")
                    else:
                        f.write("✅ GOOD: Strong performance on unseen data\n")
                        f.write("  - Models generalize well\n")
                        f.write("  - Consider deployment for production use\n")
                        f.write("  - Monitor performance on additional unseen data\n")

        print(f"📄 Unseen data report saved: {report_path}")

    def create_unseen_vs_original_plots(self, all_results):
        """Create visualizations comparing unseen vs original performance."""
        if "unseen" not in all_results:
            return

        plt.style.use("default")

        # Performance comparison plot
        if "original" in all_results:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

            # Accuracy comparison
            models = []
            original_accs = []
            unseen_accs = []

            for result in all_results["original"]["results"]:
                model_name = result["model_name"].replace("_original", "")
                original_acc = result["accuracy"]

                # Find corresponding unseen result
                for unseen_result in all_results["unseen"]["results"]:
                    if model_name in unseen_result["model_name"]:
                        models.append(model_name)
                        original_accs.append(original_acc)
                        unseen_accs.append(unseen_result["accuracy"])
                        break

            if models:
                x = np.arange(len(models))
                width = 0.35

                ax1.bar(
                    x - width / 2,
                    original_accs,
                    width,
                    label="Original Test",
                    alpha=0.8,
                )
                ax1.bar(
                    x + width / 2, unseen_accs, width, label="Unseen Data", alpha=0.8
                )
                ax1.set_xlabel("Models")
                ax1.set_ylabel("Accuracy")
                ax1.set_title("Performance: Original vs Unseen Data")
                ax1.set_xticks(x)
                ax1.set_xticklabels(models, rotation=45)
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                # Performance drop plot
                drops = [
                    orig - unseen for orig, unseen in zip(original_accs, unseen_accs)
                ]
                colors = [
                    "red" if drop > 0.2 else "orange" if drop > 0.1 else "green"
                    for drop in drops
                ]

                ax2.bar(models, drops, color=colors, alpha=0.7)
                ax2.set_xlabel("Models")
                ax2.set_ylabel("Performance Drop")
                ax2.set_title("Performance Drop on Unseen Data")
                ax2.tick_params(axis="x", rotation=45)
                ax2.grid(True, alpha=0.3)
                ax2.axhline(
                    y=0.1, color="orange", linestyle="--", alpha=0.7, label="10% drop"
                )
                ax2.axhline(
                    y=0.2, color="red", linestyle="--", alpha=0.7, label="20% drop"
                )
                ax2.legend()

        else:
            # Just unseen performance
            fig, ax1 = plt.subplots(1, 1, figsize=(10, 6))

            models = [
                r["model_name"].replace("_unseen", "")
                for r in all_results["unseen"]["results"]
            ]
            accs = [r["accuracy"] for r in all_results["unseen"]["results"]]

            ax1.bar(models, accs, alpha=0.8)
            ax1.set_xlabel("Models")
            ax1.set_ylabel("Accuracy")
            ax1.set_title("Performance on Unseen Data")
            ax1.tick_params(axis="x", rotation=45)
            ax1.grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = os.path.join(self.output_dir, "unseen_performance_comparison.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"📊 Performance comparison plot saved: {plot_path}")


def quick_unseen_evaluation(unseen_data_dir, force_dataset_type="global"):
    """Quick function to run unseen data evaluation."""
    print("🎯 QUICK UNSEEN DATA EVALUATION")
    print("=" * 50)

    # Create analyzer
    analyzer = UnseenDataAnalyzer(
        unseen_data_dir=unseen_data_dir,
        output_dir="unseen_evaluation_results",
        force_dataset_type=force_dataset_type,
        include_original_test=True,
    )

    # Run evaluation
    results = analyzer.run_unseen_evaluation()

    if results:
        print("\n🎉 Evaluation completed successfully!")
        print(f"📁 Results saved in: {analyzer.output_dir}")

        # Quick summary
        if "unseen" in results:
            unseen_accs = [r["accuracy"] for r in results["unseen"]["results"]]
            print(f"📊 Unseen data performance:")
            print(f"   Best:    {max(unseen_accs):.4f}")
            print(f"   Average: {np.mean(unseen_accs):.4f}")
            print(f"   Worst:   {min(unseen_accs):.4f}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate POSSUMM models on unseen data"
    )
    parser.add_argument("unseen_dir", help="Directory containing unseen test images")
    parser.add_argument(
        "--dataset_type",
        choices=["global", "local"],
        default="global",
        help="Dataset type configuration",
    )
    parser.add_argument(
        "--output_dir",
        default="unseen_evaluation_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--no_original",
        action="store_true",
        help="Skip comparison with original test set",
    )

    args = parser.parse_args()

    # Run evaluation
    analyzer = UnseenDataAnalyzer(
        unseen_data_dir=args.unseen_dir,
        output_dir=args.output_dir,
        force_dataset_type=args.dataset_type,
        include_original_test=not args.no_original,
    )

    results = analyzer.run_unseen_evaluation()
