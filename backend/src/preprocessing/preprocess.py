"""
Manuscript Preprocessing Module

This module provides a comprehensive pipeline for preprocessing manuscript images,
including dataset organization, image normalization, augmentation, and feature extraction.
"""

import os
import shutil
import random
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from PIL import Image
import matplotlib.pyplot as plt
import albumentations as A
import pickle
from typing import Dict, List, Optional, Tuple, Any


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
    
    def __init__(self, dataset_dir: str, output_dir: str):
        """
        Initialize the preprocessor with input and output directories.
        
        Args:
            dataset_dir: Path to the raw dataset directory
            output_dir: Path where processed data will be saved
        """
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        self.features_db = {}
        
        # Create output directory structure if it doesn't exist
        for subset in ['train', 'validation', 'test']:
            subset_dir = os.path.join(output_dir, subset)
            os.makedirs(subset_dir, exist_ok=True)

    def split_dataset(self, train_size: float = 0.7, val_size: float = 0.15) -> None:
        """
        Split the dataset into train, validation, and test sets.
        
        Args:
            train_size: Proportion of data for training (default: 0.7)
            val_size: Proportion of data for validation (default: 0.15)
            
        Note: test_size will be automatically calculated as 1 - (train_size + val_size)
        """
        for class_dir in os.listdir(self.dataset_dir):
            class_path = os.path.join(self.dataset_dir, class_dir)
            if not os.path.isdir(class_path):
                continue
            
            images = [os.path.join(class_path, img) for img in os.listdir(class_path)]
            
            # Split dataset into train, validation, and test
            train, temp = train_test_split(images, train_size=train_size, random_state=42)
            val, test = train_test_split(temp, test_size=(val_size / (1 - train_size)), random_state=42)
            
            for subset, subset_name in [(train, "train"), (val, "validation"), (test, "test")]:
                subset_dir = os.path.join(self.output_dir, subset_name, class_dir)
                os.makedirs(subset_dir, exist_ok=True)
                for img in subset:
                    try:
                        shutil.copy(img, subset_dir)
                    except Exception as e:
                        print(f"Error copying {img} to {subset_dir}: {e}")

    def normalize_images(self, target_size: Tuple[int, int] = (512, 512)) -> None:
        """
        Normalize all images for consistent size and contrast.
        
        Args:
            target_size: Tuple of (width, height) for output images
        """
        for subset in ['train', 'validation', 'test']:
            subset_path = os.path.join(self.output_dir, subset)
            for class_dir in os.listdir(subset_path):
                class_path = os.path.join(subset_path, class_dir)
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
                        resized = cv2.resize(normalized, target_size, interpolation=cv2.INTER_AREA)
                        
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
        train_dir = os.path.join(self.output_dir, 'train')
        
        # Define augmentation pipeline
        transform = A.Compose([
            A.RandomRotate(limit=5, p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.GaussNoise(var_limit=(10, 50), p=0.3),
            A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.3),
            A.OneOf([
                A.Blur(blur_limit=3, p=0.5),
                A.MedianBlur(blur_limit=3, p=0.5),
            ], p=0.2),
        ])
        
        # Create augmented directory
        augmented_dir = os.path.join(self.output_dir, 'augmented')
        os.makedirs(augmented_dir, exist_ok=True)
        
        for class_dir in os.listdir(train_dir):
            class_path = os.path.join(train_dir, class_dir)
            if not os.path.isdir(class_path):
                continue
                
            aug_class_dir = os.path.join(augmented_dir, class_dir)
            os.makedirs(aug_class_dir, exist_ok=True)
            
            for img_name in os.listdir(class_path):
                self._augment_single_image(img_name, class_path, aug_class_dir, transform, augmentation_factor)

    def _augment_single_image(self, img_name: str, class_path: str, aug_class_dir: str, 
                            transform: A.Compose, augmentation_factor: int) -> None:
        """
        Helper method to augment a single image.
        """
        img_path = os.path.join(class_path, img_name)
        try:
            img = cv2.imread(img_path)
            if img is None:
                return
            
            for i in range(augmentation_factor):
                augmented = transform(image=img)['image']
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

    def extract_features(self) -> Dict:
        """
        Extract features from all images and save to features database.
        
        Returns:
            Dict containing extracted features for all images
        """
        for subset in ['train', 'validation', 'test']:
            subset_path = os.path.join(self.output_dir, subset)
            for class_dir in os.listdir(subset_path):
                class_path = os.path.join(subset_path, class_dir)
                if not os.path.isdir(class_path):
                    continue
                    
                for img_name in os.listdir(class_path):
                    img_path = os.path.join(class_path, img_name)
                    self._extract_single_image_features(img_path, class_dir, subset)
        
        # Save features database
        feature_file = os.path.join(self.output_dir, 'features_db.pkl')
        with open(feature_file, 'wb') as f:
            pickle.dump(self.features_db, f)
        
        return self.features_db

    def _extract_single_image_features(self, img_path: str, class_dir: str, subset: str) -> None:
        """
        Helper method to extract features from a single image.
        """
        staffline_confidence = self._detect_stafflines(img_path)
        layout_features = self._analyze_layout(img_path)
        
        if layout_features:
            self.features_db[img_path] = {
                'staffline_confidence': staffline_confidence,
                'layout_features': layout_features,
                'class': class_dir,
                'subset': subset
            }

    def _detect_stafflines(self, img_path: str) -> float:
        """
        Detect stafflines in an image and return confidence score.
        """
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return 0.0
            
        edges = cv2.Canny(img, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                               minLineLength=100, maxLineGap=10)
        
        if lines is None:
            return 0.0
            
        horizontal_count = 0
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            if angle < 5 or angle > 175:
                horizontal_count += 1
        
        return min(1.0, horizontal_count / 10)

    def _analyze_layout(self, img_path: str) -> Optional[Dict[str, float]]:
        """
        Analyze layout features of an image.
        """
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
            
        features = {}
        
        # Calculate text-to-space ratio
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        text_pixels = np.sum(binary > 0)
        total_pixels = img.shape[0] * img.shape[1]
        features['text_ratio'] = text_pixels / total_pixels
        
        # Calculate margins
        h_proj = np.sum(binary, axis=1)
        v_proj = np.sum(binary, axis=0)
        
        non_zero_rows = np.where(h_proj > 0)[0]
        non_zero_cols = np.where(v_proj > 0)[0]
        
        if len(non_zero_rows) > 0 and len(non_zero_cols) > 0:
            features.update({
                'top_margin': non_zero_rows[0] / img.shape[0],
                'bottom_margin': (img.shape[0] - non_zero_rows[-1]) / img.shape[0],
                'left_margin': non_zero_cols[0] / img.shape[1],
                'right_margin': (img.shape[1] - non_zero_cols[-1]) / img.shape[1]
            })
        
        return features

    def process_sequential_pages(self) -> None:
        """
        Process sequential pages to create linkage features.
        Note: This is a placeholder for future implementation.
        """
        pass

    def preprocess_dataset(self) -> None:
        """
        Run the complete preprocessing pipeline.
        """
        print("Starting preprocessing pipeline...")
        
        print("1. Splitting dataset into train, validation, and test sets...")
        self.split_dataset()
        
        print("2. Normalizing images...")
        self.normalize_images()
        
        print("3. Generating augmented data...")
        self.generate_augmentations()
        
        print("4. Extracting features...")
        self.extract_features()
        
        print("5. Processing sequential pages...")
        self.process_sequential_pages()
        
        print("Preprocessing complete!")


def main():
    """Main entry point for preprocessing pipeline."""
    dataset_dir = '/path/to/raw_dataset'
    output_dir = '/path/to/output'
    
    preprocessor = ManuscriptPreprocessor(dataset_dir, output_dir)
    preprocessor.preprocess_dataset()


if __name__ == "__main__":
    main()