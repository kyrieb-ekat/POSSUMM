# ambiguous_class_handler.py
"""
Handler for Ambiguous class samples in POSSUMM system.
Since Ambiguous class has 0 local training samples, we exclude it from training
and use it only for confidence threshold validation.
"""

import os
import shutil
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path

class AmbiguousClassHandler:
    """
    Handles the Ambiguous class samples separately from main training pipeline.
    """
    
    def __init__(self, dataset_dir: str, output_dir: str):
        self.dataset_dir = dataset_dir
        self.output_dir = output_dir
        self.ambiguous_samples_dir = os.path.join(output_dir, 'ambiguous_validation')
        self.logger = logging.getLogger(__name__)
        
        # Create directory for ambiguous samples
        os.makedirs(self.ambiguous_samples_dir, exist_ok=True)
        
        # Define valid training classes (excluding Ambiguous)
        self.training_classes = {
            'st_gall': 0,
            'hispanic': 1, 
            'beneventan': 2,
            'square': 3
        }
        
        # Reverse mapping for class indices to names
        self.class_names = {v: k for k, v in self.training_classes.items()}
    
    def separate_ambiguous_samples(self) -> Dict[str, int]:
        """
        Separate ambiguous samples from training/validation sets.
        
        Returns:
            Dictionary with counts of moved samples
        """
        moved_counts = {'train': 0, 'validation': 0, 'test': 0}
        
        for subset in ['train', 'validation', 'test']:
            subset_dir = os.path.join(self.output_dir, subset)
            ambiguous_class_dir = os.path.join(subset_dir, 'ambiguous')
            
            if os.path.exists(ambiguous_class_dir):
                # Move ambiguous samples to separate directory
                target_dir = os.path.join(self.ambiguous_samples_dir, subset)
                os.makedirs(target_dir, exist_ok=True)
                
                # Count and move files
                ambiguous_files = os.listdir(ambiguous_class_dir)
                moved_counts[subset] = len(ambiguous_files)
                
                for file in ambiguous_files:
                    src_path = os.path.join(ambiguous_class_dir, file)
                    dst_path = os.path.join(target_dir, file)
                    shutil.move(src_path, dst_path)
                
                # Remove empty ambiguous directory
                os.rmdir(ambiguous_class_dir)
                
                self.logger.info(f"Moved {moved_counts[subset]} ambiguous samples from {subset}")
        
        return moved_counts
    
    def update_features_db(self, features_db: Dict) -> Dict:
        """
        Update features database to exclude ambiguous samples and remap class indices.
        
        Args:
            features_db: Original features database
            
        Returns:
            Updated features database with only training classes
        """
        updated_db = {}
        
        for img_path, features in features_db.items():
            class_name = features.get('class', '').lower()
            
            # Skip ambiguous samples
            if class_name == 'ambiguous':
                continue
                
            # Update class index for training classes
            if class_name in self.training_classes:
                updated_features = features.copy()
                updated_features['class_index'] = self.training_classes[class_name]
                updated_features['class_name'] = class_name
                updated_db[img_path] = updated_features
            else:
                self.logger.warning(f"Unknown class '{class_name}' for {img_path}")
        
        self.logger.info(f"Updated features DB: {len(updated_db)} samples for training")
        return updated_db
    
    def create_training_class_weights(self, features_db: Dict) -> Dict[int, float]:
        """
        Calculate class weights based on actual training sample distribution.
        
        Args:
            features_db: Updated features database (ambiguous excluded)
            
        Returns:
            Dictionary mapping class index to weight
        """
        # Count actual samples per class
        class_counts = {i: 0 for i in range(4)}
        
        for features in features_db.values():
            class_idx = features.get('class_index')
            if class_idx is not None and class_idx in class_counts:
                class_counts[class_idx] += 1
        
        self.logger.info(f"Training class distribution: {class_counts}")
        
        # Calculate weights using square root to reduce extreme weighting
        max_samples = max(class_counts.values())
        class_weights = {}
        
        for class_idx, count in class_counts.items():
            if count > 0:
                # Apply square root to moderate the weighting
                weight = np.sqrt(max_samples / count)
                class_weights[class_idx] = weight
            else:
                self.logger.warning(f"Class {class_idx} has 0 samples!")
        
        self.logger.info(f"Calculated class weights: {class_weights}")
        return class_weights
    
    def validate_training_data(self, features_db: Dict) -> bool:
        """
        Validate that training data is properly prepared.
        
        Args:
            features_db: Features database to validate
            
        Returns:
            True if validation passes, False otherwise
        """
        # Check that we have exactly 4 classes
        unique_classes = set()
        for features in features_db.values():
            class_idx = features.get('class_index')
            if class_idx is not None:
                unique_classes.add(class_idx)
        
        if len(unique_classes) != 4:
            self.logger.error(f"Expected 4 classes, found {len(unique_classes)}: {unique_classes}")
            return False
        
        if unique_classes != {0, 1, 2, 3}:
            self.logger.error(f"Expected classes {0, 1, 2, 3}, found {unique_classes}")
            return False
        
        # Check minimum samples per class
        class_counts = {i: 0 for i in range(4)}
        for features in features_db.values():
            class_idx = features.get('class_index')
            if class_idx is not None:
                class_counts[class_idx] += 1
        
        min_samples = 100  # Minimum viable samples per class
        for class_idx, count in class_counts.items():
            if count < min_samples:
                self.logger.warning(
                    f"Class {self.class_names[class_idx]} has only {count} samples "
                    f"(minimum recommended: {min_samples})"
                )
        
        self.logger.info("Training data validation passed")
        return True
    
    def prepare_ambiguous_validation_set(self, model_output_dir: str) -> str:
        """
        Prepare ambiguous samples for confidence threshold validation.
        
        Args:
            model_output_dir: Directory where model artifacts are saved
            
        Returns:
            Path to prepared ambiguous validation set
        """
        validation_dir = os.path.join(model_output_dir, 'ambiguous_confidence_test')
        os.makedirs(validation_dir, exist_ok=True)
        
        # Copy ambiguous samples for testing
        ambiguous_source = os.path.join(self.ambiguous_samples_dir, 'test')
        if os.path.exists(ambiguous_source):
            ambiguous_target = os.path.join(validation_dir, 'ambiguous')
            if os.path.exists(ambiguous_target):
                shutil.rmtree(ambiguous_target)
            shutil.copytree(ambiguous_source, ambiguous_target)
            
            sample_count = len(os.listdir(ambiguous_target))
            self.logger.info(f"Prepared {sample_count} ambiguous samples for confidence testing")
        
        return validation_dir


# Integration functions for existing codebase

def update_preprocessing_pipeline(preprocessor_instance):
    """
    Update the ManuscriptPreprocessor to handle ambiguous class properly.
    
    Args:
        preprocessor_instance: Instance of ManuscriptPreprocessor
    """
    # Add ambiguous handler to preprocessor
    preprocessor_instance.ambiguous_handler = AmbiguousClassHandler(
        preprocessor_instance.dataset_dir,
        preprocessor_instance.output_dir
    )
    
    # Override the preprocess_dataset method
    original_preprocess = preprocessor_instance.preprocess_dataset
    
    def enhanced_preprocess_dataset():
        """Enhanced preprocessing that handles ambiguous class."""
        # Run original preprocessing
        original_preprocess()
        
        # Handle ambiguous class
        moved_counts = preprocessor_instance.ambiguous_handler.separate_ambiguous_samples()
        print(f"Moved ambiguous samples: {moved_counts}")
        
        # Update features database
        preprocessor_instance.features_db = preprocessor_instance.ambiguous_handler.update_features_db(
            preprocessor_instance.features_db
        )
        
        # Validate training data
        if not preprocessor_instance.ambiguous_handler.validate_training_data(preprocessor_instance.features_db):
            raise ValueError("Training data validation failed!")
        
        # Calculate and store class weights
        preprocessor_instance.class_weights = preprocessor_instance.ambiguous_handler.create_training_class_weights(
            preprocessor_instance.features_db
        )
        
        print("Enhanced preprocessing complete with ambiguous class handling!")
    
    # Replace the method
    preprocessor_instance.preprocess_dataset = enhanced_preprocess_dataset


def update_training_pipeline(training_function):
    """
    Decorator to update training pipeline for ambiguous class handling.
    
    Args:
        training_function: Original training function
    """
    def enhanced_training(*args, **kwargs):
        """Enhanced training that uses corrected class information."""
        
        # Update number of classes to 4 (excluding ambiguous)
        if 'num_classes' in kwargs:
            kwargs['num_classes'] = 4
        
        # Use updated features database and class weights
        # These should be provided by the enhanced preprocessing
        
        print("Starting training with 4 classes (ambiguous excluded)")
        return training_function(*args, **kwargs)
    
    return enhanced_training


# Example usage and testing
if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Example usage
    handler = AmbiguousClassHandler('/path/to/dataset', '/path/to/output')
    
    # Test the separation process
    moved_counts = handler.separate_ambiguous_samples()
    print(f"Moved samples: {moved_counts}")
    
    # Test features database update
    # (In real usage, this would come from your preprocessing pipeline)
    sample_features_db = {
        'img1.jpg': {'class': 'st_gall', 'subset': 'train'},
        'img2.jpg': {'class': 'ambiguous', 'subset': 'train'},  # Will be excluded
        'img3.jpg': {'class': 'hispanic', 'subset': 'validation'},
    }
    
    updated_db = handler.update_features_db(sample_features_db)
    print(f"Updated features DB: {len(updated_db)} samples")
    
    # Test class weights calculation
    class_weights = handler.create_training_class_weights(updated_db)
    print(f"Class weights: {class_weights}")
    
    # Validate the data
    is_valid = handler.validate_training_data(updated_db)
    print(f"Data validation: {'PASSED' if is_valid else 'FAILED'}")