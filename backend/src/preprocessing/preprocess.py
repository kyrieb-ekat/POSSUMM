"""
Manuscript Preprocessing Module

This module provides a comprehensive pipeline for preprocessing manuscript images,
including dataset organization, image normalization, augmentation, and feature extraction.
"""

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

# Try to import albumentations for augmentation
try:
    import albumentations as A

    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False
    print("Warning: albumentations not available, augmentation will be simplified")


class ManuscriptPreprocessor:
    """
    A class to handle all preprocessing operations for manuscript images.

    This class provides methods for:
    - Dataset organization and splitting
    - Image normalization and standardization
    - Data augmentation
    - Feature extraction
    - Layout analysis
    """

    def __init__(
        self, dataset_dir: str, output_dir: str, exclude_ambiguous: bool = True
    ):
        """
        Initialize the preprocessor with input and output directories.

        Args:
            dataset_dir: Path to the raw dataset directory
            output_dir: Path where processed data will be saved
            exclude_ambiguous: Whether to exclude ambiguous class from training
        """
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        self.features_db = {}
        self.exclude_ambiguous = exclude_ambiguous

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
        Now handles ambiguous class exclusion.

        Args:
            train_size: Proportion of data for training (default: 0.7)
            val_size: Proportion of data for validation (default: 0.15)
        """
        ambiguous_count = 0
        processed_classes = {}

        for class_dir in os.listdir(self.dataset_dir):
            class_path = os.path.join(self.dataset_dir, class_dir)
            if not os.path.isdir(class_path):
                continue

            class_name = class_dir.lower()
            images = [os.path.join(class_path, img) for img in os.listdir(class_path)]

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

            # Split dataset into train, validation, and test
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
                        shutil.copy(img, subset_dir)
                    except Exception as e:
                        print(f"Error copying {img} to {subset_dir}: {e}")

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

    def _handle_ambiguous_samples(self, images: List[str]) -> None:
        """
        Handle ambiguous samples by moving them to separate directory.

        Args:
            images: List of image paths for ambiguous class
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
                    shutil.copy(img, os.path.join(subset_dir, filename))
                except Exception as e:
                    print(f"Error copying ambiguous sample {img}: {e}")

    def normalize_images(self, target_size: Tuple[int, int] = (224, 224)) -> None:
        """
        Normalize all images for consistent size and contrast.

        Args:
            target_size: Tuple of (width, height) for output images
        """
        print("Normalizing images...")

        for subset in ["train", "validation", "test"]:
            subset_path = os.path.join(self.output_dir, subset)
            for class_name in self.valid_classes:
                class_path = os.path.join(subset_path, class_name)
                if not os.path.isdir(class_path):
                    continue

                for img_name in os.listdir(class_path):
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

        Args:
            augmentation_factor: Number of augmented versions to create per image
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

    def extract_features(self) -> Dict:
        """
        Extract features from all images and save to features database.

        Returns:
            Dict containing extracted features for all images
        """
        print("Extracting features...")

        for subset in ["train", "validation", "test"]:
            subset_path = os.path.join(self.output_dir, subset)

            for class_name in self.valid_classes:
                class_path = os.path.join(subset_path, class_name)
                if not os.path.isdir(class_path):
                    continue

                for img_name in os.listdir(class_path):
                    img_path = os.path.join(class_path, img_name)
                    self._extract_single_image_features(img_path, class_name, subset)

        # Save features database
        feature_file = os.path.join(self.output_dir, "features_db.pkl")
        with open(feature_file, "wb") as f:
            pickle.dump(self.features_db, f)

        return self.features_db

    def _extract_single_image_features(
        self, img_path: str, class_dir: str, subset: str
    ) -> None:
        """
        Helper method to extract features from a single image.
        Updated to handle new class mapping.
        """
        staffline_confidence = self._detect_stafflines(img_path)
        layout_features = self._analyze_layout(img_path)

        if layout_features:
            # Map class name to index
            class_name = class_dir.lower()
            class_index = self.class_mapping.get(class_name, -1)

            if class_index == -1:
                print(f"Warning: Unknown class '{class_name}' for {img_path}")
                return

            self.features_db[img_path] = {
                "staffline_confidence": staffline_confidence,
                "layout_features": layout_features,
                "class": class_name,
                "class_index": class_index,
                "subset": subset,
            }

    def _detect_stafflines(self, img_path: str) -> float:
        """
        Detect stafflines in an image and return confidence score.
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

        Returns:
            Dictionary with class distribution information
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

        Returns:
            Dictionary mapping class index to weight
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
        """
        print("Processing sequential pages...")
        # Placeholder for future implementation
        pass

    def preprocess_dataset(self) -> None:
        """
        Run the complete preprocessing pipeline with ambiguous class handling.
        """
        print("Starting preprocessing pipeline...")
        print(f"Exclude ambiguous class: {self.exclude_ambiguous}")
        print(f"Valid training classes: {self.valid_classes}")

        print("1. Splitting dataset into train, validation, and test sets...")
        self.split_dataset()

        print("2. Normalizing images...")
        self.normalize_images()

        print("3. Generating augmented data...")
        self.generate_augmentations()

        print("4. Extracting features...")
        self.extract_features()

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

        print("6. Calculating class weights...")
        self.class_weights = self.calculate_class_weights()

        print("7. Processing sequential pages...")
        self.process_sequential_pages()

        print("Preprocessing complete!")
        print(f"Features database contains {len(self.features_db)} samples")
        print(f"Number of training classes: {len(self.valid_classes)}")

        # Validation step
        print("\n8. Validating processed data...")
        if len(self.features_db) == 0:
            raise ValueError("No features extracted! Check your dataset structure.")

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


def main():
    """Main entry point for preprocessing pipeline."""
    dataset_dir = "/Users/ekaterina/Documents/POSSUMM/backend/dataset/combined_dataset/raw_dataset"
    output_dir = "/Users/ekaterina/Documents/POSSUMM/backend/dataset/combined_dataset/"

    preprocessor = ManuscriptPreprocessor(
        dataset_dir, output_dir, exclude_ambiguous=True
    )
    preprocessor.preprocess_dataset()


if __name__ == "__main__":
    main()
