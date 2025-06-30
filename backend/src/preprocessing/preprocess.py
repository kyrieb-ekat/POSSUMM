"""
Manuscript Preprocessing Module - Enhanced for Universal Fusion

This module provides a comprehensive pipeline for preprocessing manuscript images,
including dataset organization, image normalization, augmentation, and feature extraction.

NEW FEATURES:
- Edge detection and automatic cropping to remove margins/borders
- Enhanced feature extraction for both global and local analysis
- Support for separate global/local dataset preparation
- Integration with Universal Fusion architecture requirements
"""

import argparse
import os
import pickle
import random
import shutil
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from enhanced_features import extract_features

# Try to import albumentations for augmentation
try:
    import albumentations as A

    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False
    print("Warning: albumentations not available, augmentation will be simplified")


class EdgeDetectionCropper:
    """
    NEW CLASS: Handles automatic edge detection and cropping to remove artifacts.

    This solves the major data quality issues identified:
    - Removes parchment margins from Hispanic manuscripts
    - Removes digital white borders from Beneventan manuscripts
    - Standardizes content focus across all classes
    - Eliminates "border style = class" learning artifacts
    """

    def __init__(self, padding: int = 10, min_content_ratio: float = 0.1):
        """
        Initialize edge detection cropper.

        Args:
            padding: Pixels to add around detected content (prevents over-cropping)
            min_content_ratio: Minimum content area ratio to consider valid crop
        """
        self.padding = padding
        self.min_content_ratio = min_content_ratio

    def detect_content_bounds(self, img: np.ndarray) -> Tuple[int, int, int, int]:
        """
        Detect the bounds of actual manuscript content using edge detection.

        This method:
        1. Converts to grayscale and applies threshold
        2. Finds content boundaries using morphological operations
        3. Returns bounding box coordinates for cropping

        Args:
            img: Input image as numpy array

        Returns:
            Tuple of (x_min, y_min, x_max, y_max) coordinates
        """
        # Convert to grayscale if needed
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # Apply adaptive threshold to handle varying lighting
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )

        # Use morphological operations to connect nearby content
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

        # Find content boundaries
        h_proj = np.sum(binary, axis=1)  # Horizontal projection
        v_proj = np.sum(binary, axis=0)  # Vertical projection

        # Find first and last rows/columns with content
        content_rows = np.where(h_proj > np.max(h_proj) * 0.1)[0]
        content_cols = np.where(v_proj > np.max(v_proj) * 0.1)[0]

        if len(content_rows) == 0 or len(content_cols) == 0:
            # Fallback: return original dimensions with small margin
            return (
                self.padding,
                self.padding,
                img.shape[1] - self.padding,
                img.shape[0] - self.padding,
            )

        # Calculate bounds with padding
        y_min = max(0, content_rows[0] - self.padding)
        y_max = min(img.shape[0], content_rows[-1] + self.padding)
        x_min = max(0, content_cols[0] - self.padding)
        x_max = min(img.shape[1], content_cols[-1] + self.padding)

        return x_min, y_min, x_max, y_max

    def crop_image(self, img_path: str, output_path: str = None) -> bool:
        """
        Crop image to remove margins and borders.

        Args:
            img_path: Path to input image
            output_path: Path to save cropped image (if None, overwrites original)

        Returns:
            True if cropping successful, False otherwise
        """
        try:
            img = cv2.imread(img_path)
            if img is None:
                print(f"Could not read image: {img_path}")
                return False

            # Detect content bounds
            x_min, y_min, x_max, y_max = self.detect_content_bounds(img)

            # Validate crop dimensions
            crop_width = x_max - x_min
            crop_height = y_max - y_min
            original_area = img.shape[0] * img.shape[1]
            crop_area = crop_width * crop_height

            if crop_area / original_area < self.min_content_ratio:
                print(f"Crop too small for {img_path}, skipping")
                return False

            # Perform crop
            cropped = img[y_min:y_max, x_min:x_max]

            # Save cropped image
            if output_path is None:
                output_path = img_path

            cv2.imwrite(output_path, cropped)
            return True

        except Exception as e:
            print(f"Error cropping {img_path}: {e}")
            return False


class ManuscriptPreprocessor:
    """
    ENHANCED: A class to handle all preprocessing operations for manuscript images.

    NEW FEATURES:
    - Edge detection and cropping integration
    - Enhanced feature extraction for Universal Fusion
    - Support for global/local dataset preparation
    - Better handling of scale mixing issues
    """

    def __init__(
        self,
        dataset_dir: str,
        output_dir: str,
        exclude_ambiguous: bool = True,
        enable_edge_crop: bool = False,  # NEW: Edge cropping flag
        extract_features: bool = True,  # NEW: Feature extraction flag
        dataset_type: str = "combined",  # NEW: Dataset type (global/local/combined)
    ):
        """
        Initialize the preprocessor with enhanced options.

        NEW PARAMETERS:
        - enable_edge_crop: Apply edge detection cropping to remove artifacts
        - extract_features: Extract paleographic features during preprocessing
        - dataset_type: Type of dataset being processed (affects feature extraction)
        """
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        self.features_db = {}
        self.exclude_ambiguous = exclude_ambiguous
        self.enable_edge_crop = enable_edge_crop  # NEW
        self.extract_features = extract_features  # NEW
        self.dataset_type = dataset_type  # NEW

        # Initialize edge cropper if enabled
        # This solves the border/margin artifact problems
        if self.enable_edge_crop:
            self.edge_cropper = EdgeDetectionCropper()
            print("✅ Edge detection cropping enabled - will remove margins/borders")

        # Define valid training classes
        if exclude_ambiguous:
            self.valid_classes = ["st_gall", "hispanic", "beneventan", "square"]
            self.class_mapping = {
                name: idx for idx, name in enumerate(self.valid_classes)
            }
        else:
            self.valid_classes = [
                "st_gall",
                "hispanic",
                "beneventan",
                "square",
                "ambiguous",
            ]
            self.class_mapping = {
                name: idx for idx, name in enumerate(self.valid_classes)
            }

        # Create output directory structure
        for subset in ["train", "validation", "test"]:
            subset_dir = os.path.join(output_dir, subset)
            os.makedirs(subset_dir, exist_ok=True)

            # Only create directories for valid classes
            for class_name in self.valid_classes:
                class_dir = os.path.join(subset_dir, class_name)
                os.makedirs(class_dir, exist_ok=True)

        # Create separate directory for ambiguous samples if excluding them
        if exclude_ambiguous:
            self.ambiguous_dir = os.path.join(output_dir, "ambiguous_samples")
            for subset in ["train", "validation", "test"]:
                os.makedirs(os.path.join(self.ambiguous_dir, subset), exist_ok=True)

    def split_dataset(self, train_size: float = 0.7, val_size: float = 0.15) -> None:
        """
        Split the dataset into train, validation, and test sets.
        ENHANCED: Now applies edge cropping during the split process.
        """
        ambiguous_count = 0
        processed_classes = {}

        for class_dir in os.listdir(self.dataset_dir):
            class_path = os.path.join(self.dataset_dir, class_dir)
            if not os.path.isdir(class_path):
                continue

            class_name = class_dir.lower()

            # Filter out system files and directories
            all_files = os.listdir(class_path)
            image_files = [
                f
                for f in all_files
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".tiff", ".tif"))
                and not f.startswith(".")
                and os.path.isfile(os.path.join(class_path, f))
            ]

            images = [os.path.join(class_path, img) for img in image_files]

            # Handle ambiguous class separately
            if class_name == "ambiguous" and self.exclude_ambiguous:
                print(f"Processing {len(images)} ambiguous samples separately...")
                self._handle_ambiguous_samples(images)
                ambiguous_count = len(images)
                continue

            # Skip if not in valid classes
            if class_name not in self.valid_classes:
                print(f"Warning: Skipping unknown class '{class_name}'")
                continue

            # Handle small datasets - if only 1-2 samples, put all in training
            if len(images) <= 2:
                print(
                    f"Warning: Only {len(images)} samples for {class_name}, putting all in training set"
                )
                train = images
                val = []
                test = []
            elif len(images) <= 5:
                # For 3-5 samples, simpler split
                train = images[: max(1, int(len(images) * 0.8))]
                val = []
                test = images[len(train) :]
            else:
                # Normal split for larger datasets
                train, temp = train_test_split(
                    images, train_size=train_size, random_state=42
                )
                val, test = train_test_split(
                    temp, test_size=(val_size / (1 - train_size)), random_state=42
                )

            processed_classes[class_name] = {
                "train": len(train),
                "validation": len(val),
                "test": len(test),
            }

            for subset, subset_name in [
                (train, "train"),
                (val, "validation"),
                (test, "test"),
            ]:
                subset_dir = os.path.join(self.output_dir, subset_name, class_name)
                for img in subset:
                    try:
                        # ENHANCED: Copy and optionally crop in one step
                        destination = os.path.join(subset_dir, os.path.basename(img))
                        shutil.copy(img, destination)

                        # Apply edge cropping if enabled
                        # This removes the margin/border artifacts that confused the model
                        if self.enable_edge_crop:
                            success = self.edge_cropper.crop_image(destination)
                            if not success:
                                print(
                                    f"Warning: Edge cropping failed for {destination}"
                                )

                    except Exception as e:
                        print(f"Error processing {img} to {subset_dir}: {e}")

        # Print summary
        print("\nDataset split summary:")
        for class_name, counts in processed_classes.items():
            total = sum(counts.values())
            print(
                f"{class_name.title()}: {total} total "
                f"(train: {counts['train']}, val: {counts['validation']}, test: {counts['test']})"
            )

        if ambiguous_count > 0:
            print(f"Ambiguous: {ambiguous_count} samples moved to separate directory")

        if self.enable_edge_crop:
            print("✅ Edge cropping applied to remove margins and borders")

    def _handle_ambiguous_samples(self, images: List[str]) -> None:
        """
        Handle ambiguous samples by moving them to separate directory.
        ENHANCED: Applies edge cropping if enabled.
        """
        # Split ambiguous samples using same proportions
        train, temp = train_test_split(images, train_size=0.7, random_state=42)
        val, test = train_test_split(temp, test_size=0.5, random_state=42)

        for subset, subset_name in [
            (train, "train"),
            (val, "validation"),
            (test, "test"),
        ]:
            subset_dir = os.path.join(self.ambiguous_dir, subset_name)
            for img in subset:
                try:
                    filename = os.path.basename(img)
                    destination = os.path.join(subset_dir, filename)
                    shutil.copy(img, destination)

                    # Apply edge cropping to ambiguous samples too
                    if self.enable_edge_crop:
                        self.edge_cropper.crop_image(destination)

                except Exception as e:
                    print(f"Error copying ambiguous sample {img}: {e}")

    def normalize_images(self, target_size: Tuple[int, int] = (224, 224)) -> None:
        """
        Normalize all images for consistent size and contrast.
        UNCHANGED: This method works well as-is.
        """
        print("Normalizing images...")

        for subset in ["train", "validation", "test"]:
            subset_path = os.path.join(self.output_dir, subset)
            for class_name in self.valid_classes:
                class_path = os.path.join(subset_path, class_name)
                if not os.path.isdir(class_path):
                    continue

                for img_name in os.listdir(class_path):
                    # Skip system files and non-images
                    if img_name.startswith(".") or not img_name.lower().endswith(
                        (".jpg", ".jpeg", ".png", ".tiff", ".tif")
                    ):
                        continue

                    img_path = os.path.join(class_path, img_name)
                    try:
                        # Read image
                        img = cv2.imread(img_path)
                        if img is None:
                            print(f"Could not read {img_path}")
                            continue

                        # Convert to grayscale if not already
                        if len(img.shape) == 3:
                            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        else:
                            gray = img

                        # Apply adaptive histogram equalization
                        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                        normalized = clahe.apply(gray)

                        # Resize to target dimensions
                        resized = cv2.resize(
                            normalized, target_size, interpolation=cv2.INTER_AREA
                        )

                        # Save the normalized image
                        cv2.imwrite(img_path, resized)

                    except Exception as e:
                        print(f"Error processing {img_path}: {e}")

    def generate_augmentations(self, augmentation_factor: int = 3) -> None:
        """
        Generate augmented versions of training images.
        UNCHANGED: Augmentation logic remains the same.
        """
        print("Generating augmentations...")

        train_dir = os.path.join(self.output_dir, "train")

        if ALBUMENTATIONS_AVAILABLE:
            # Define augmentation pipeline with albumentations
            transform = A.Compose(
                [
                    A.Rotate(limit=5, p=0.5),
                    A.RandomBrightnessContrast(p=0.5),
                    A.GaussNoise(var_limit=(10, 50), p=0.3),
                    A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
                    A.OneOf(
                        [
                            A.Blur(blur_limit=3, p=0.5),
                            A.MedianBlur(blur_limit=3, p=0.5),
                        ],
                        p=0.2,
                    ),
                ]
            )
        else:
            # Fallback to basic augmentation without albumentations
            print("Using basic augmentation (albumentations not available)")
            transform = None

        # Create augmented directory
        augmented_dir = os.path.join(self.output_dir, "augmented")
        os.makedirs(augmented_dir, exist_ok=True)

        for class_name in self.valid_classes:
            class_path = os.path.join(train_dir, class_name)
            if not os.path.isdir(class_path):
                continue

            aug_class_dir = os.path.join(augmented_dir, class_name)
            os.makedirs(aug_class_dir, exist_ok=True)

            for img_name in os.listdir(class_path):
                # Skip system files and non-images
                if img_name.startswith(".") or not img_name.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".tiff", ".tif")
                ):
                    continue

                self._augment_single_image(
                    img_name, class_path, aug_class_dir, transform, augmentation_factor
                )

    def _augment_single_image(
        self,
        img_name: str,
        class_path: str,
        aug_class_dir: str,
        transform: Any,
        augmentation_factor: int,
    ) -> None:
        """
        Helper method to augment a single image.
        UNCHANGED: Works well as-is.
        """
        img_path = os.path.join(class_path, img_name)
        try:
            img = cv2.imread(img_path)
            if img is None:
                return

            for i in range(augmentation_factor):
                if transform is not None and ALBUMENTATIONS_AVAILABLE:
                    # Use albumentations
                    augmented = transform(image=img)["image"]
                else:
                    # Basic augmentation fallback
                    augmented = self._basic_augmentation(img)

                base_name, ext = os.path.splitext(img_name)
                aug_name = f"{base_name}_aug{i}{ext}"

                # Save to augmented directory
                aug_path = os.path.join(aug_class_dir, aug_name)
                cv2.imwrite(aug_path, augmented)

                # Also save to original train directory
                train_aug_path = os.path.join(class_path, aug_name)
                cv2.imwrite(train_aug_path, augmented)

        except Exception as e:
            print(f"Error augmenting {img_path}: {e}")

    def _basic_augmentation(self, img: np.ndarray) -> np.ndarray:
        """
        Basic augmentation without albumentations dependency.
        UNCHANGED: Works well as-is.
        """
        # Simple rotation
        rows, cols = img.shape[:2]
        angle = random.uniform(-5, 5)
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)
        augmented = cv2.warpAffine(img, M, (cols, rows))

        # Simple brightness adjustment
        brightness = random.uniform(0.8, 1.2)
        augmented = cv2.convertScaleAbs(augmented, alpha=brightness, beta=0)

        return augmented

    def extract_all_features(self) -> Dict:
        """
        ENHANCED: Extract features with support for global/local specialization.

        The feature extraction is now aware of dataset type and can extract
        different features appropriate for global vs local analysis.
        """
        if not self.extract_features:
            print("Feature extraction disabled, skipping...")
            return {}
        if self.enhanced_features:
            features = extract_features(
                img, 
                extractor_type='realistic',
                dataset_type=self.dataset_type,
                return_dict=True
            )
        else:
            features = extract_features(
                img,
                extractor_type='legacy', 
                return_dict=True
            )

        print(f"Extracting features for {self.dataset_type} dataset...")

        for subset in ["train", "validation", "test"]:
            subset_path = os.path.join(self.output_dir, subset)

            for class_name in self.valid_classes:
                class_path = os.path.join(subset_path, class_name)
                if not os.path.isdir(class_path):
                    continue

                for img_name in os.listdir(class_path):
                    # Skip system files and non-images
                    if img_name.startswith(".") or not img_name.lower().endswith(
                        (".jpg", ".jpeg", ".png", ".tiff", ".tif")
                    ):
                        continue

                    img_path = os.path.join(class_path, img_name)
                    self._extract_single_image_features(img_path, class_name, subset)

        # Save features database with dataset type suffix
        feature_file = os.path.join(
            self.output_dir, f"features_db_{self.dataset_type}.pkl"
        )
        with open(feature_file, "wb") as f:
            pickle.dump(self.features_db, f)

        print(f"✅ Saved {len(self.features_db)} feature vectors to {feature_file}")
        return self.features_db

    def _extract_single_image_features(
        self, img_path: str, class_dir: str, subset: str
    ) -> None:
        """
        ENHANCED: Extract features with specialization for dataset type.

        Different features are emphasized based on whether this is:
        - Global dataset: Document-level features (layout, overall style)
        - Local dataset: Neume-level features (local patterns, shapes)
        - Combined: All features
        """
        staffline_confidence = self._detect_stafflines(img_path)
        layout_features = self._analyze_layout(img_path)

        # NEW: Extract additional features based on dataset type
        if self.dataset_type in ["global", "combined"]:
            # Global features: Better for document-level analysis
            global_features = self._extract_global_features(img_path)
        else:
            global_features = {}

        if self.dataset_type in ["local", "combined"]:
            # Local features: Better for neume-level analysis
            local_features = self._extract_local_features(img_path)
        else:
            local_features = {}

        if layout_features:
            # Map class name to index
            class_name = class_dir.lower()
            class_index = self.class_mapping.get(class_name, -1)

            if class_index == -1:
                print(f"Warning: Unknown class '{class_name}' for {img_path}")
                return

            # ENHANCED: Store comprehensive feature vector
            feature_vector = [
                staffline_confidence,
                layout_features.get("text_ratio", 0.0),
                layout_features.get("top_margin", 0.0),
                layout_features.get("bottom_margin", 0.0),
                layout_features.get("left_margin", 0.0),
                layout_features.get("right_margin", 0.0),
            ]

            # Add dataset-specific features
            if self.dataset_type in ["global", "combined"]:
                feature_vector.extend(
                    [
                        global_features.get("page_density", 0.0),
                        global_features.get("line_spacing", 0.0),
                    ]
                )

            if self.dataset_type in ["local", "combined"]:
                feature_vector.extend(
                    [
                        local_features.get("neume_density", 0.0),
                        local_features.get("stroke_width", 0.0),
                    ]
                )

            self.features_db[img_path] = {
                "staffline_confidence": staffline_confidence,
                "layout_features": layout_features,
                "global_features": global_features,  # NEW
                "local_features": local_features,  # NEW
                "features_vector": feature_vector,  # NEW: Combined feature vector
                "class": class_name,
                "class_index": class_index,
                "subset": subset,
                "dataset_type": self.dataset_type,  # NEW
            }

    def _extract_global_features(self, img_path: str) -> Dict[str, float]:
        """
        NEW: Extract features specific to global (document-level) analysis.

        These features help distinguish overall manuscript styles and layouts.
        """
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return {}

            features = {}

            # Page density: Overall content density
            _, binary = cv2.threshold(
                img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            features["page_density"] = np.sum(binary > 0) / (
                img.shape[0] * img.shape[1]
            )

            # Line spacing analysis
            h_proj = np.sum(binary, axis=1)
            peaks, _ = cv2.findContours(
                (h_proj > np.max(h_proj) * 0.3).astype(np.uint8),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            if len(peaks) > 1:
                # Average distance between content lines
                line_positions = [np.mean(peak[:, 0, 1]) for peak in peaks]
                line_positions.sort()
                spacings = np.diff(line_positions)
                features["line_spacing"] = np.mean(spacings) / img.shape[0]
            else:
                features["line_spacing"] = 0.0

            return features

        except Exception as e:
            print(f"Error extracting global features from {img_path}: {e}")
            return {}

    def _extract_local_features(self, img_path: str) -> Dict[str, float]:
        """
        NEW: Extract features specific to local (neume-level) analysis.

        These features help distinguish individual notation characteristics.
        """
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return {}

            features = {}

            # Neume density: Local content concentration
            _, binary = cv2.threshold(
                img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )

            # Find connected components (individual marks)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                binary, connectivity=8
            )

            if num_labels > 1:
                # Exclude background (label 0)
                valid_components = stats[1:, cv2.CC_STAT_AREA]
                features["neume_density"] = len(valid_components) / (
                    img.shape[0] * img.shape[1]
                )

                # Average stroke width estimation
                if len(valid_components) > 0:
                    avg_area = np.mean(valid_components)
                    features["stroke_width"] = np.sqrt(avg_area) / max(
                        img.shape[0], img.shape[1]
                    )
                else:
                    features["stroke_width"] = 0.0
            else:
                features["neume_density"] = 0.0
                features["stroke_width"] = 0.0

            return features

        except Exception as e:
            print(f"Error extracting local features from {img_path}: {e}")
            return {}

    def _detect_stafflines(self, img_path: str) -> float:
        """
        Detect stafflines in an image and return confidence score.
        UNCHANGED: This method works well as-is.
        """
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return 0.0

            edges = cv2.Canny(img, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(
                edges, 1, np.pi / 180, threshold=100, minLineLength=100, maxLineGap=10
            )

            if lines is None:
                return 0.0

            horizontal_count = 0
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                if angle < 5 or angle > 175:
                    horizontal_count += 1

            return min(1.0, horizontal_count / 10)
        except Exception as e:
            print(f"Error detecting stafflines in {img_path}: {e}")
            return 0.0

    def _analyze_layout(self, img_path: str) -> Optional[Dict[str, float]]:
        """
        Analyze layout features of an image.
        UNCHANGED: This method works well as-is.
        """
        try:
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None

            features = {}

            # Calculate text-to-space ratio
            _, binary = cv2.threshold(
                img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            text_pixels = np.sum(binary > 0)
            total_pixels = img.shape[0] * img.shape[1]
            features["text_ratio"] = text_pixels / total_pixels

            # Calculate margins
            h_proj = np.sum(binary, axis=1)
            v_proj = np.sum(binary, axis=0)

            non_zero_rows = np.where(h_proj > 0)[0]
            non_zero_cols = np.where(v_proj > 0)[0]

            if len(non_zero_rows) > 0 and len(non_zero_cols) > 0:
                features.update(
                    {
                        "top_margin": non_zero_rows[0] / img.shape[0],
                        "bottom_margin": (img.shape[0] - non_zero_rows[-1])
                        / img.shape[0],
                        "left_margin": non_zero_cols[0] / img.shape[1],
                        "right_margin": (img.shape[1] - non_zero_cols[-1])
                        / img.shape[1],
                    }
                )

            return features
        except Exception as e:
            print(f"Error analyzing layout for {img_path}: {e}")
            return None

    def get_class_distribution(self) -> Dict[str, Dict[str, int]]:
        """
        Get the distribution of classes across train/val/test splits.
        UNCHANGED: This method works well as-is.
        """
        distribution = {}

        for subset in ["train", "validation", "test"]:
            subset_path = os.path.join(self.output_dir, subset)
            subset_dist = {}

            for class_name in self.valid_classes:
                class_path = os.path.join(subset_path, class_name)
                if os.path.exists(class_path):
                    subset_dist[class_name] = len(os.listdir(class_path))
                else:
                    subset_dist[class_name] = 0

            distribution[subset] = subset_dist

        # Add ambiguous samples if they exist
        if hasattr(self, "ambiguous_dir") and os.path.exists(self.ambiguous_dir):
            ambiguous_dist = {}
            for subset in ["train", "validation", "test"]:
                ambiguous_path = os.path.join(self.ambiguous_dir, subset)
                if os.path.exists(ambiguous_path):
                    ambiguous_dist[subset] = len(os.listdir(ambiguous_path))
                else:
                    ambiguous_dist[subset] = 0
            distribution["ambiguous_excluded"] = ambiguous_dist

        return distribution

    def calculate_class_weights(self) -> Dict[int, float]:
        """
        Calculate class weights based on actual sample distribution.
        UNCHANGED: This method works well as-is.
        """
        # Count samples per class from features database
        class_counts = {i: 0 for i in range(len(self.valid_classes))}

        for features in self.features_db.values():
            class_idx = features.get("class_index")
            if class_idx is not None and class_idx in class_counts:
                class_counts[class_idx] += 1

        print(f"Actual training class distribution: {class_counts}")

        # Calculate weights using square root to moderate extreme weighting
        max_samples = max(class_counts.values())
        class_weights = {}

        for class_idx, count in class_counts.items():
            if count > 0:
                weight = np.sqrt(max_samples / count)
                class_weights[class_idx] = weight
                class_name = self.valid_classes[class_idx]
                print(
                    f"Class {class_name} (index {class_idx}): {count} samples, weight: {weight:.3f}"
                )
            else:
                print(f"Warning: Class index {class_idx} has 0 samples!")

        return class_weights

    def process_sequential_pages(self) -> None:
        """
        Process sequential pages to create linkage features.
        Note: This is a placeholder for future implementation.
        UNCHANGED: Placeholder remains the same.
        """
        print("Processing sequential pages...")
        # Placeholder for future implementation
        pass

    def preprocess_dataset(self) -> None:
        """
        ENHANCED: Run the complete preprocessing pipeline with new features.

        Now includes edge cropping and enhanced feature extraction based on flags.
        """
        print("Starting ENHANCED preprocessing pipeline...")
        print(f"Dataset type: {self.dataset_type}")
        print(f"Exclude ambiguous class: {self.exclude_ambiguous}")
        print(f"Edge cropping enabled: {self.enable_edge_crop}")
        print(f"Feature extraction enabled: {self.extract_features}")
        print(f"Valid training classes: {self.valid_classes}")

        print("1. Splitting dataset and applying edge cropping...")
        self.split_dataset()

        print("2. Normalizing images...")
        self.normalize_images()

        print("3. Generating augmented data...")
        self.generate_augmentations()

        if self.extract_features:
            print("4. Extracting enhanced features...")
            self.extract_all_features()
        else:
            print("4. Skipping feature extraction (disabled)")

        print("5. Analyzing class distribution...")
        distribution = self.get_class_distribution()
        for subset, counts in distribution.items():
            if subset != "ambiguous_excluded":
                total = sum(counts.values())
                print(f"{subset.title()}: {total} total samples")
                for class_name, count in counts.items():
                    print(f"  {class_name}: {count}")
            else:
                total = sum(counts.values())
                print(f"Ambiguous (excluded): {total} total samples")

        if self.extract_features and self.features_db:
            print("6. Calculating class weights...")
            self.class_weights = self.calculate_class_weights()
        else:
            print("6. Skipping class weight calculation (no features)")

        print("7. Processing sequential pages...")
        self.process_sequential_pages()

        print("ENHANCED preprocessing complete!")
        print(f"Features database contains {len(self.features_db)} samples")
        print(f"Number of training classes: {len(self.valid_classes)}")

        if self.enable_edge_crop:
            print("✅ Edge cropping removed margins and borders")
        if self.extract_features:
            print(f"✅ Enhanced features extracted for {self.dataset_type} analysis")

        # Validation step
        print("\n8. Validating processed data...")
        if self.extract_features and len(self.features_db) == 0:
            raise ValueError("No features extracted! Check your dataset structure.")

        if self.extract_features:
            unique_classes = set()
            for features in self.features_db.values():
                class_idx = features.get("class_index")
                if class_idx is not None:
                    unique_classes.add(class_idx)

            expected_classes = set(range(len(self.valid_classes)))
            if unique_classes != expected_classes:
                print(
                    f"WARNING: Expected classes {expected_classes}, found {unique_classes}"
                )
            else:
                print(
                    f"✅ Validation passed: {len(unique_classes)} classes, {len(self.features_db)} samples"
                )
        else:
            print("✅ Validation passed: Feature extraction disabled")


def main():
    """
    ENHANCED: Main entry point with command line argument support.

    NEW FEATURES:
    - Command line flags for edge cropping and feature extraction
    - Support for different dataset types (global/local/combined)
    - Flexible dataset paths
    """
    parser = argparse.ArgumentParser(
        description="Enhanced Manuscript Preprocessing for Universal Fusion"
    )

    # Dataset paths
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default="/Users/kyriebouressa/Documents/POSSUMM/backend/dataset/combined_dataset/raw_dataset",
        help="Path to raw dataset directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/Users/kyriebouressa/Documents/POSSUMM/backend/dataset/combined_dataset/",
        help="Path to output directory",
    )

    # NEW: Processing options
    parser.add_argument(
        "--edge_crop",
        action="store_true",
        help="Enable edge detection cropping to remove margins/borders (SOLVES BORDER ARTIFACTS)",
    )
    parser.add_argument(
        "--extract_features",
        action="store_true",
        help="Extract paleographic features during preprocessing (FOR DUAL PATHWAY)",
    )
    parser.add_argument(
        "--dataset_type",
        type=str,
        choices=["global", "local", "combined"],
        default="combined",
        help="Type of dataset being processed (affects feature extraction)",
    )

    # Existing options
    parser.add_argument(
        "--exclude_ambiguous",
        action="store_true",
        default=True,
        help="Exclude ambiguous class from training (default: True)",
    )

    args = parser.parse_args()

    print("🎨 POSSUMM Enhanced Preprocessing Pipeline")
    print("=" * 50)
    print(f"Input: {args.dataset_dir}")
    print(f"Output: {args.output_dir}")
    print(f"Dataset type: {args.dataset_type}")
    print(f"Edge cropping: {'✅ ENABLED' if args.edge_crop else '❌ Disabled'}")
    print(
        f"Feature extraction: {'✅ ENABLED' if args.extract_features else '❌ Disabled'}"
    )
    print(f"Exclude ambiguous: {args.exclude_ambiguous}")

    if args.edge_crop:
        print("\n🔧 Edge cropping will remove:")
        print("  - Parchment margins (Hispanic manuscripts)")
        print("  - Digital white borders (Beneventan manuscripts)")
        print("  - Inconsistent page borders (all classes)")

    if args.extract_features:
        print(f"\n📊 Feature extraction for {args.dataset_type} dataset:")
        if args.dataset_type in ["global", "combined"]:
            print("  - Document-level features: page density, line spacing")
        if args.dataset_type in ["local", "combined"]:
            print("  - Neume-level features: notation density, stroke width")
        print("  - Standard features: staff lines, margins, text ratio")

    # Initialize and run preprocessor
    preprocessor = ManuscriptPreprocessor(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        exclude_ambiguous=args.exclude_ambiguous,
        enable_edge_crop=args.edge_crop,
        extract_features=args.extract_features,
        dataset_type=args.dataset_type,
    )

    preprocessor.preprocess_dataset()

    print("\n🎉 Preprocessing complete!")
    print("\nNext steps:")
    print(
        "1. Run preprocessing on both global_dataset and local_dataset with --edge_crop"
    )
    print("2. Use --extract_features to prepare for dual pathway training")
    print("3. Train specialists using dual_path_training.py on each dataset")


if __name__ == "__main__":
    main()
