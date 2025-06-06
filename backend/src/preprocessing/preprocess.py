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
    
    # Updated sections for manuscript_preprocessor.py
# Add these methods to your ManuscriptPreprocessor class

def __init__(self, dataset_dir: str, output_dir: str, exclude_ambiguous: bool = True):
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
        self.valid_classes = ['st_gall', 'hispanic', 'beneventan', 'square']
        self.class_mapping = {name: idx for idx, name in enumerate(self.valid_classes)}
    else:
        self.valid_classes = ['st_gall', 'hispanic', 'beneventan', 'square', 'ambiguous']
        self.class_mapping = {name: idx for idx, name in enumerate(self.valid_classes)}
    
    # Create output directory structure
    for subset in ['train', 'validation', 'test']:
        subset_dir = os.path.join(output_dir, subset)
        os.makedirs(subset_dir, exist_ok=True)
        
        # Only create directories for valid classes
        for class_name in self.valid_classes:
            class_dir = os.path.join(subset_dir, class_name)
            os.makedirs(class_dir, exist_ok=True)
    
    # Create separate directory for ambiguous samples if excluding them
    if exclude_ambiguous:
        self.ambiguous_dir = os.path.join(output_dir, 'ambiguous_samples')
        for subset in ['train', 'validation', 'test']:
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
        if class_name == 'ambiguous' and self.exclude_ambiguous:
            print(f"Processing {len(images)} ambiguous samples separately...")
            self._handle_ambiguous_samples(images)
            ambiguous_count = len(images)
            continue
        
        # Skip if not in valid classes
        if class_name not in self.valid_classes:
            print(f"Warning: Skipping unknown class '{class_name}'")
            continue
        
        # Split dataset into train, validation, and test
        train, temp = train_test_split(images, train_size=train_size, random_state=42)
        val, test = train_test_split(temp, test_size=(val_size / (1 - train_size)), random_state=42)
        
        processed_classes[class_name] = {
            'train': len(train),
            'validation': len(val), 
            'test': len(test)
        }
        
        for subset, subset_name in [(train, "train"), (val, "validation"), (test, "test")]:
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
        print(f"{class_name.title()}: {total} total "
              f"(train: {counts['train']}, val: {counts['validation']}, test: {counts['test']})")
    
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
    
    for subset, subset_name in [(train, "train"), (val, "validation"), (test, "test")]:
        subset_dir = os.path.join(self.ambiguous_dir, subset_name)
        for img in subset:
            try:
                filename = os.path.basename(img)
                shutil.copy(img, os.path.join(subset_dir, filename))
            except Exception as e:
                print(f"Error copying ambiguous sample {img}: {e}")

def _extract_single_image_features(self, img_path: str, class_dir: str, subset: str) -> None:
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
            'staffline_confidence': staffline_confidence,
            'layout_features': layout_features,
            'class': class_name,
            'class_index': class_index,
            'subset': subset
        }

def get_class_distribution(self) -> Dict[str, Dict[str, int]]:
    """
    Get the distribution of classes across train/val/test splits.
    
    Returns:
        Dictionary with class distribution information
    """
    distribution = {}
    
    for subset in ['train', 'validation', 'test']:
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
    if hasattr(self, 'ambiguous_dir') and os.path.exists(self.ambiguous_dir):
        ambiguous_dist = {}
        for subset in ['train', 'validation', 'test']:
            ambiguous_path = os.path.join(self.ambiguous_dir, subset)
            if os.path.exists(ambiguous_path):
                ambiguous_dist[subset] = len(os.listdir(ambiguous_path))
            else:
                ambiguous_dist[subset] = 0
        distribution['ambiguous_excluded'] = ambiguous_dist
    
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
        class_idx = features.get('class_index')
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
            print(f"Class {class_name} (index {class_idx}): {count} samples, weight: {weight:.3f}")
        else:
            print(f"Warning: Class index {class_idx} has 0 samples!")
    
    return class_weights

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
        if subset != 'ambiguous_excluded':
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