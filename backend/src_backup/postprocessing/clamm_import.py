#!/usr/bin/env python3
"""
CLaMM Dataset Downloader and Preprocessor for POSSUMM

This script downloads, processes, and prepares the CLaMM (Classification of Latin
Medieval Manuscripts) dataset for integration with the POSSUMM training pipeline.

CLaMM provides additional training data for generalization and can be used for:
- Augmenting existing class samples
- Testing generalization across different manuscript sources
- Optional inclusion in fine-tuning for improved robustness

Key Features:
- Automatic dataset download from official sources
- Class mapping to POSSUMM's 4-class system
- Edge detection and cropping integration
- Feature extraction for dual-pathway training
- Format standardization for seamless integration
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.request import urlretrieve

import cv2
import numpy as np
import requests
from PIL import Image
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Try to import edge detection cropper from preprocess.py
try:
    # First try importing from the preprocessing directory
    sys.path.append(
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "preprocessing")
    )
    from preprocess import EdgeDetectionCropper

    EDGE_CROPPER_AVAILABLE = True
    print("✅ Successfully imported EdgeDetectionCropper from preprocess.py")
except ImportError:
    try:
        # Try importing from the current directory level
        from ..preprocessing.preprocess import EdgeDetectionCropper

        EDGE_CROPPER_AVAILABLE = True
        print("✅ Successfully imported EdgeDetectionCropper from preprocessing module")
    except ImportError:
        print(
            "⚠️ Warning: EdgeDetectionCropper not found in preprocess.py. Edge cropping will be disabled."
        )
        EDGE_CROPPER_AVAILABLE = False

        # Create a dummy EdgeDetectionCropper class
        class EdgeDetectionCropper:
            def __init__(self, *args, **kwargs):
                pass

            def crop_image(self, input_path, output_path=None):
                # Just copy the file if edge cropping is not available
                if output_path and input_path != output_path:
                    shutil.copy2(input_path, output_path)
                return True


class CLaMMDownloader:
    """
    Downloads and preprocesses the CLaMM dataset for POSSUMM integration.
    """

    # CLaMM dataset information based on actual sources
    CLAMM_URLS = {
        # Main competition dataset from Zenodo (validation + test sets)
        "competition_dataset": "https://doi.org/10.5281/zenodo.3262372",
        # ICFHR2016 training dataset (requires registration but may be available)
        "icfhr2016_training": "https://clamm.irht.cnrs.fr/icfhr2016-clamm/download/",
        # Additional validation corpus
        "validation_corpus": "https://faubox.rrze.uni-erlangen.de/dl/fiDbCEE4qLU1LYx1uS1sdNgt/wi_comp_19_validation.zip",
        # Test corpus (20,000 images)
        "test_corpus": "https://faubox.rrze.uni-erlangen.de/dl/fiCb7MhhW8nyM9Vy8d9KUxZu/wi_comp_19_test.zip",
    }

    # Mapping from CLaMM classes to POSSUMM classes
    # Based on CLaMM's 12 script classes: Caroline, Semi-uncial, Uncial, Humanistic,
    # Textualis, Cursiva, Half-uncial, Praegothica, Antiqua, Hybrida, Rotunda, etc.
    CLASS_MAPPING = {
        # CLaMM class name -> POSSUMM class name
        "caroline": "st_gall",  # Caroline minuscule -> St. Gall tradition
        "semi-uncial": "st_gall",  # Early medieval scripts
        "uncial": "st_gall",  # Ancient book hands
        "half-uncial": "st_gall",  # Pre-Caroline scripts
        "praegothica": "st_gall",  # Transitional scripts (11th-12th c.)
        "textualis": "square",  # Gothic textualis -> Square notation period
        "rotunda": "square",  # Southern Gothic (textualis meridionalis)
        "antiqua": "square",  # Renaissance book scripts
        "humanistic": "square",  # 15th-16th century humanistic scripts
        "cursiva": "hispanic",  # Gothic cursive -> Hispanic tradition
        "hybrida": "hispanic",  # Mixed Gothic scripts
        "gothic": "hispanic",  # General Gothic (if not otherwise specified)
        "beneventan": "beneventan",  # Direct mapping
        # Additional mappings for common variations
        "textualis_formata": "square",
        "textualis_currens": "hispanic",
        "cursiva_antiquior": "hispanic",
        "semitextualis": "hispanic",
        "semihybrida": "hispanic",
    }

    def __init__(
        self,
        download_dir: str = "./clamm_dataset",
        output_dir: str = "./clamm_processed",
        include_additional: bool = True,
        target_classes: List[str] = None,
        enable_edge_crop: bool = True,
        min_samples_per_class: int = 100,
        max_samples_per_class: int = 2000,
    ):
        """
        Initialize CLaMM downloader.

        Args:
            download_dir: Directory to download raw CLaMM data
            output_dir: Directory for processed POSSUMM-compatible data
            include_additional: Whether to download additional CLaMM samples
            target_classes: POSSUMM classes to generate data for
            enable_edge_crop: Apply edge detection cropping
            min_samples_per_class: Minimum samples to collect per class
            max_samples_per_class: Maximum samples to collect per class
        """
        self.download_dir = Path(download_dir)
        self.output_dir = Path(output_dir)
        self.include_additional = include_additional
        self.target_classes = target_classes or [
            "st_gall",
            "hispanic",
            "beneventan",
            "square",
        ]
        self.enable_edge_crop = enable_edge_crop and EDGE_CROPPER_AVAILABLE
        self.min_samples_per_class = min_samples_per_class
        self.max_samples_per_class = max_samples_per_class

        # Create directories
        self.download_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize edge cropper if needed and available
        if self.enable_edge_crop:
            self.edge_cropper = EdgeDetectionCropper()
            print(f"✅ Edge detection cropping enabled")
        else:
            self.edge_cropper = None
            if enable_edge_crop and not EDGE_CROPPER_AVAILABLE:
                print(
                    f"⚠️ Edge cropping requested but EdgeDetectionCropper not available"
                )

        print(f"🔽 CLaMM Downloader initialized")
        print(f"   Download directory: {self.download_dir}")
        print(f"   Output directory: {self.output_dir}")
        print(f"   Target classes: {self.target_classes}")
        print(
            f"   Edge cropping: {'✅ Enabled' if self.enable_edge_crop else '❌ Disabled'}"
        )

    def download_with_progress(self, url: str, filename: str) -> bool:
        """
        Download file with progress bar.

        Args:
            url: URL to download from
            filename: Local filename to save to

        Returns:
            True if download successful
        """
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()

            total_size = int(response.headers.get("content-length", 0))
            filepath = self.download_dir / filename

            with (
                open(filepath, "wb") as f,
                tqdm(
                    desc=filename,
                    total=total_size,
                    unit="iB",
                    unit_scale=True,
                    unit_divisor=1024,
                ) as pbar,
            ):
                for chunk in response.iter_content(chunk_size=8192):
                    size = f.write(chunk)
                    pbar.update(size)

            print(f"✅ Downloaded: {filename}")
            return True

        except Exception as e:
            print(f"❌ Download failed for {filename}: {e}")
            return False

    def download_clamm_dataset(self) -> bool:
        """
        Download the CLaMM dataset from official sources.

        Note: The main CLaMM competition datasets require registration.
        This method attempts to download publicly available portions.

        Returns:
            True if download successful
        """
        print("🔽 Downloading CLaMM dataset...")
        print(
            "📝 Note: Full CLaMM datasets require registration at https://clamm.irht.cnrs.fr/"
        )

        # Try to download validation corpus (publicly available)
        validation_file = "wi_comp_19_validation.zip"
        if not (self.download_dir / validation_file).exists():
            if not self.download_with_progress(
                self.CLAMM_URLS["validation_corpus"], validation_file
            ):
                print("⚠️ Could not download validation corpus")
        else:
            print(f"✅ Validation corpus already exists: {validation_file}")

        # Try to download test corpus (may require authentication)
        test_file = "wi_comp_19_test.zip"
        if not (self.download_dir / test_file).exists():
            print(
                "🔄 Attempting to download test corpus (may require authentication)..."
            )
            if not self.download_with_progress(
                self.CLAMM_URLS["test_corpus"], test_file
            ):
                print("⚠️ Test corpus download failed (likely requires authentication)")
                print("📋 Manual download required from: https://clamm.irht.cnrs.fr/")
        else:
            print(f"✅ Test corpus already exists: {test_file}")

        # Check if we have at least one dataset
        validation_exists = (self.download_dir / validation_file).exists()
        test_exists = (self.download_dir / test_file).exists()

        if not validation_exists and not test_exists:
            print("❌ No CLaMM datasets available.")
            print(
                "📋 Please register at https://clamm.irht.cnrs.fr/ and download manually:"
            )
            print(
                "   1. Validation corpus: https://faubox.rrze.uni-erlangen.de/dl/fiDbCEE4qLU1LYx1uS1sdNgt/wi_comp_19_validation.zip"
            )
            print(
                "   2. Test corpus: https://faubox.rrze.uni-erlangen.de/dl/fiCb7MhhW8nyM9Vy8d9KUxZu/wi_comp_19_test.zip"
            )
            print("   3. Competition dataset: https://doi.org/10.5281/zenodo.3262372")
            return False

        print(
            f"✅ CLaMM datasets available: validation={validation_exists}, test={test_exists}"
        )
        return True

    def extract_datasets(self) -> bool:
        """
        Extract downloaded ZIP files.

        Returns:
            True if extraction successful
        """
        print("📦 Extracting CLaMM datasets...")

        extracted_dir = self.download_dir / "extracted"
        extracted_dir.mkdir(exist_ok=True)

        success = False

        # Extract validation dataset
        validation_zip = self.download_dir / "wi_comp_19_validation.zip"
        if validation_zip.exists():
            try:
                with zipfile.ZipFile(validation_zip, "r") as zip_ref:
                    zip_ref.extractall(extracted_dir / "validation")
                print("✅ Validation dataset extracted")
                success = True
            except Exception as e:
                print(f"❌ Failed to extract validation dataset: {e}")

        # Extract test dataset
        test_zip = self.download_dir / "wi_comp_19_test.zip"
        if test_zip.exists():
            try:
                with zipfile.ZipFile(test_zip, "r") as zip_ref:
                    zip_ref.extractall(extracted_dir / "test")
                print("✅ Test dataset extracted")
                success = True
            except Exception as e:
                print(f"❌ Failed to extract test dataset: {e}")

        if not success:
            print("❌ No datasets were successfully extracted")

        return success

    def analyze_clamm_structure(self) -> Dict[str, List[Path]]:
        """
        Analyze the structure of extracted CLaMM dataset.

        Note: CLaMM uses writer-based organization rather than script-type directories.
        Each image may have metadata indicating the script class (1-12 categories).

        Returns:
            Dictionary mapping script classes to image file paths
        """
        print("🔍 Analyzing CLaMM dataset structure...")
        print("📝 Note: CLaMM organizes by writer IDs, not script types")

        extracted_dir = self.download_dir / "extracted"
        script_files = {}

        # CLaMM has 12 script classes as defined in the competitions
        clamm_script_classes = [
            "caroline",
            "semi-uncial",
            "uncial",
            "humanistic",
            "textualis",
            "cursiva",
            "half-uncial",
            "praegothica",
            "antiqua",
            "hybrida",
            "rotunda",
            "beneventan",
        ]

        # Look for images and associated metadata
        for root_dir in extracted_dir.rglob("*"):
            if root_dir.is_dir():
                # Look for image files
                image_files = (
                    list(root_dir.glob("*.jpg"))
                    + list(root_dir.glob("*.png"))
                    + list(root_dir.glob("*.jpeg"))
                    + list(root_dir.glob("*.tiff"))
                )

                # Look for CSV metadata files that contain script classifications
                csv_files = list(root_dir.glob("*.csv"))

                if image_files:
                    # For now, assign to a general category until we parse metadata
                    dir_name = root_dir.name.lower()

                    # Try to infer script type from directory structure or filename patterns
                    script_type = "unknown"
                    for script in clamm_script_classes:
                        if script in dir_name:
                            script_type = script
                            break

                    if script_type not in script_files:
                        script_files[script_type] = []
                    script_files[script_type].extend(image_files)

                if csv_files:
                    print(f"📊 Found metadata file: {csv_files[0]}")
                    # TODO: Parse CSV files to get actual script classifications
                    # CLaMM CSV files contain columns like: image_name, script_class, writer_id, etc.

        # Report findings
        print("📊 CLaMM dataset structure (preliminary analysis):")
        total_images = 0
        for script_type, files in script_files.items():
            print(f"   {script_type}: {len(files)} images")
            total_images += len(files)

        print(f"   Total images found: {total_images}")

        if total_images == 0:
            print("⚠️ No images found. CLaMM may use different organization.")
            print("📋 Check for CSV metadata files to understand structure.")

        return script_files

    def map_clamm_to_possumm(
        self, clamm_classes: Dict[str, List[Path]]
    ) -> Dict[str, List[Path]]:
        """
        Map CLaMM classes to POSSUMM classes.

        Args:
            clamm_classes: Dictionary of CLaMM class names to file paths

        Returns:
            Dictionary of POSSUMM class names to file paths
        """
        print("🗺️ Mapping CLaMM classes to POSSUMM classes...")

        possumm_classes = {class_name: [] for class_name in self.target_classes}

        for clamm_class, files in clamm_classes.items():
            # Try to find mapping
            possumm_class = None

            # Direct mapping
            if clamm_class in self.CLASS_MAPPING:
                possumm_class = self.CLASS_MAPPING[clamm_class]
            else:
                # Fuzzy matching for variations
                clamm_lower = clamm_class.lower()
                if "carolina" in clamm_lower or "caroling" in clamm_lower:
                    possumm_class = "st_gall"
                elif "beneven" in clamm_lower:
                    possumm_class = "beneventan"
                elif "visigoth" in clamm_lower or "hispa" in clamm_lower:
                    possumm_class = "hispanic"
                elif (
                    "gothic" in clamm_lower
                    or "textu" in clamm_lower
                    or "square" in clamm_lower
                ):
                    possumm_class = "square"
                elif "insular" in clamm_lower:
                    possumm_class = "st_gall"

            if possumm_class and possumm_class in self.target_classes:
                possumm_classes[possumm_class].extend(files)
                print(f"   {clamm_class} -> {possumm_class}: {len(files)} images")
            else:
                print(f"   {clamm_class} -> UNMAPPED: {len(files)} images")

        # Report final mapping
        print("\n📊 Final POSSUMM class distribution from CLaMM:")
        for class_name, files in possumm_classes.items():
            print(f"   {class_name}: {len(files)} images")

        return possumm_classes

    def process_images(self, possumm_classes: Dict[str, List[Path]]) -> bool:
        """
        Process and copy images to POSSUMM-compatible format.

        Args:
            possumm_classes: Dictionary of POSSUMM classes to image paths

        Returns:
            True if processing successful
        """
        print("🎨 Processing images for POSSUMM compatibility...")

        # Create output class directories
        for class_name in self.target_classes:
            class_dir = self.output_dir / class_name
            class_dir.mkdir(exist_ok=True)

        total_processed = 0
        total_errors = 0

        for class_name, image_paths in possumm_classes.items():
            if not image_paths:
                continue

            print(f"\nProcessing {class_name} class...")

            # Limit samples per class
            if len(image_paths) > self.max_samples_per_class:
                # Randomly sample
                import random

                image_paths = random.sample(image_paths, self.max_samples_per_class)
                print(
                    f"   Randomly sampled {self.max_samples_per_class} from {len(image_paths)} available"
                )

            class_dir = self.output_dir / class_name
            processed_count = 0

            for i, img_path in enumerate(
                tqdm(image_paths, desc=f"Processing {class_name}")
            ):
                try:
                    # Generate output filename
                    output_filename = f"clamm_{class_name}_{i:04d}.jpg"
                    output_path = class_dir / output_filename

                    # Load and process image
                    success = self._process_single_image(img_path, output_path)

                    if success:
                        processed_count += 1
                        total_processed += 1
                    else:
                        total_errors += 1

                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
                    total_errors += 1

            print(f"   ✅ Processed {processed_count} images for {class_name}")

            # Check if we have minimum samples
            if processed_count < self.min_samples_per_class:
                print(
                    f"   ⚠️ Warning: Only {processed_count} samples for {class_name} "
                    f"(minimum: {self.min_samples_per_class})"
                )

        print(f"\n📊 Processing complete:")
        print(f"   Total processed: {total_processed}")
        print(f"   Total errors: {total_errors}")

        return total_errors < total_processed * 0.1  # Allow up to 10% error rate

    def _process_single_image(self, input_path: Path, output_path: Path) -> bool:
        """
        Process a single image for POSSUMM compatibility.

        Args:
            input_path: Path to input image
            output_path: Path to save processed image

        Returns:
            True if processing successful
        """
        try:
            # Load image
            img = cv2.imread(str(input_path))
            if img is None:
                return False

            # Apply edge cropping if enabled
            if self.enable_edge_crop and self.edge_cropper:
                # Save to temporary file for edge cropper
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    cv2.imwrite(tmp.name, img)
                    success = self.edge_cropper.crop_image(tmp.name)
                    if success:
                        img = cv2.imread(tmp.name)
                    os.unlink(tmp.name)

            # Resize to POSSUMM standard size (224x224)
            img_resized = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)

            # Apply basic normalization
            # Convert to grayscale and back to maintain 3 channels
            gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            normalized = clahe.apply(gray)
            img_final = cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)

            # Save processed image
            cv2.imwrite(str(output_path), img_final)
            return True

        except Exception as e:
            print(f"Error in _process_single_image: {e}")
            return False

    def create_possumm_integration_info(self) -> bool:
        """
        Create integration information file for POSSUMM.

        Returns:
            True if file created successfully
        """
        info_file = self.output_dir / "clamm_integration_info.txt"

        # Count processed samples
        class_counts = {}
        total_samples = 0

        for class_name in self.target_classes:
            class_dir = self.output_dir / class_name
            if class_dir.exists():
                count = len(list(class_dir.glob("*.jpg")))
                class_counts[class_name] = count
                total_samples += count
            else:
                class_counts[class_name] = 0

        # Write info file
        with open(info_file, "w") as f:
            f.write("CLaMM Dataset Integration Information\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Processing date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total samples: {total_samples}\n")
            f.write(f"Edge cropping applied: {self.enable_edge_crop}\n\n")

            f.write("Class distribution:\n")
            for class_name, count in class_counts.items():
                f.write(f"  {class_name}: {count} samples\n")

            f.write(f"\nIntegration instructions:\n")
            f.write(f"1. Add {self.output_dir} to your training data paths\n")
            f.write(f"2. Use --include_clamm flag in end_to_end_finetuning.py\n")
            f.write(f"3. Consider class balancing due to additional samples\n")

            # Calculate recommended class weights
            if total_samples > 0:
                max_count = max(class_counts.values())
                f.write(f"\nRecommended class weight adjustments:\n")
                for class_name, count in class_counts.items():
                    if count > 0:
                        weight_adjustment = max_count / count
                        f.write(
                            f"  {class_name}: reduce weight by {weight_adjustment:.2f}x due to CLaMM augmentation\n"
                        )

        print(f"✅ Created integration info: {info_file}")
        return True

    def download_and_process(self) -> bool:
        """
        Complete pipeline: download, extract, map, and process CLaMM dataset.

        Returns:
            True if entire process successful
        """
        print("🚀 Starting CLaMM dataset download and processing...")

        # Step 1: Download
        if not self.download_clamm_dataset():
            print("❌ Download failed")
            return False

        # Step 2: Extract
        if not self.extract_datasets():
            print("❌ Extraction failed")
            return False

        # Step 3: Analyze structure
        clamm_classes = self.analyze_clamm_structure()
        if not clamm_classes:
            print("❌ No valid CLaMM data found")
            return False

        # Step 4: Map to POSSUMM classes
        possumm_classes = self.map_clamm_to_possumm(clamm_classes)

        # Step 5: Process images
        if not self.process_images(possumm_classes):
            print("❌ Image processing failed")
            return False

        # Step 6: Create integration info
        if not self.create_possumm_integration_info():
            print("❌ Integration info creation failed")
            return False

        print("🎉 CLaMM dataset successfully downloaded and processed!")
        print(f"📁 Processed data available at: {self.output_dir}")
        print("🔗 Ready for integration with POSSUMM training pipeline")

        return True


def main():
    """
    Main entry point for CLaMM downloader.
    """
    parser = argparse.ArgumentParser(
        description="Download and preprocess CLaMM dataset for POSSUMM integration"
    )

    parser.add_argument(
        "--download_dir",
        type=str,
        default="./clamm_raw",
        help="Directory to download raw CLaMM data",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="./clamm_processed",
        help="Directory for processed POSSUMM-compatible data",
    )

    parser.add_argument(
        "--include_additional",
        action="store_true",
        default=True,
        help="Download additional CLaMM samples",
    )

    parser.add_argument(
        "--target_classes",
        nargs="+",
        default=["st_gall", "hispanic", "beneventan", "square"],
        help="POSSUMM classes to generate data for",
    )

    parser.add_argument(
        "--enable_edge_crop",
        action="store_true",
        default=True,
        help="Apply edge detection cropping to remove artifacts",
    )

    parser.add_argument(
        "--min_samples",
        type=int,
        default=100,
        help="Minimum samples to collect per class",
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=2000,
        help="Maximum samples to collect per class",
    )

    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Analyze dataset structure without downloading",
    )

    args = parser.parse_args()

    print("🔽 CLaMM Dataset Downloader for POSSUMM")
    print("=" * 60)
    print(f"Download directory: {args.download_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Target classes: {args.target_classes}")
    print(f"Sample range: {args.min_samples} - {args.max_samples} per class")
    print(f"Edge cropping: {'✅ Enabled' if args.enable_edge_crop else '❌ Disabled'}")

    if args.dry_run:
        print("\n🧪 DRY RUN MODE - Analysis only")

    # Create downloader
    downloader = CLaMMDownloader(
        download_dir=args.download_dir,
        output_dir=args.output_dir,
        include_additional=args.include_additional,
        target_classes=args.target_classes,
        enable_edge_crop=args.enable_edge_crop,
        min_samples_per_class=args.min_samples,
        max_samples_per_class=args.max_samples,
    )

    if args.dry_run:
        # Just analyze existing data
        extracted_dir = Path(args.download_dir) / "extracted"
        if extracted_dir.exists():
            clamm_classes = downloader.analyze_clamm_structure()
            possumm_classes = downloader.map_clamm_to_possumm(clamm_classes)
            print("\n✅ Dry run analysis complete")
        else:
            print("\n❌ No extracted data found for analysis")
    else:
        # Full download and processing
        success = downloader.download_and_process()

        if success:
            print("\n🎉 CLaMM integration ready!")
            print("\nNext steps:")
            print("1. Add CLaMM data to your training configuration")
            print("2. Use --include_clamm flag in end_to_end_finetuning.py")
            print("3. Consider class weight adjustments due to additional samples")
            print("4. Monitor training for improved generalization")
        else:
            print("\n❌ CLaMM processing failed. Check error messages above.")
            return 1

    return 0


if __name__ == "__main__":
    exit(main())
