#!/usr/bin/env python3
"""
Test training script with config overrides for 4-class testing.
"""

import os
import sys

import backend.src.training.possumm_config as possumm_config

# Override config before importing other modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and modify config


# Override config for testing
print("Overriding config for 4-class testing...")

# Update paths to point to test data
possumm_config.DATASET_DIR = "/Users/kyriebouressa/documents/possumm/backend/dataset/test_output"
possumm_config.TRAIN_DIR = os.path.join(possumm_config.DATASET_DIR, "train")
possumm_config.VAL_DIR = os.path.join(possumm_config.DATASET_DIR, "validation")
possumm_config.TEST_DIR = os.path.join(possumm_config.DATASET_DIR, "test")
possumm_config.OUTPUT_DIR = possumm_config.DATASET_DIR
possumm_config.FEATURES_DB = os.path.join(possumm_config.DATASET_DIR, "features_db.pkl")

# Update for 4-class system
possumm_config.NUM_CLASSES = 4
possumm_config.EXPECTED_CLASSES = ["0", "1", "2", "3"]  # Indices for 4 classes
possumm_config.CLASS_NAMES = [
    "St. Gall",
    "Hispanic",
    "Beneventan",
    "Square",
]  # Removed Ambiguous

# Testing parameters
possumm_config.EPOCHS = 2  # Short for testing
possumm_config.NUM_FOLDS = 2  # Just 2 folds for testing
possumm_config.BATCH_SIZE = 8  # Smaller batch for testing

print("Updated config:")
print(f"  TRAIN_DIR: {possumm_config.TRAIN_DIR}")
print(f"  NUM_CLASSES: {possumm_config.NUM_CLASSES}")
print(f"  CLASS_NAMES: {possumm_config.CLASS_NAMES}")
print(f"  EPOCHS: {possumm_config.EPOCHS}")

# Now import the training script
from dual_path_training import train_dual_pathway_with_kfold


def main():
    """Run test training with overridden config."""

    # Check if test data exists
    if not os.path.exists(possumm_config.TRAIN_DIR):
        print(f"ERROR: Test training directory not found: {possumm_config.TRAIN_DIR}")
        print("Make sure you've run the preprocessing step first!")
        return

    # Load features database
    features_db = None
    if os.path.exists(possumm_config.FEATURES_DB):
        import pickle

        with open(possumm_config.FEATURES_DB, "rb") as f:
            features_db = pickle.load(f)
        print(f"Loaded features database with {len(features_db)} samples")
    else:
        print("No features database found")

    print("\nStarting test training...")
    print("=" * 50)

    try:
        # Run training with test parameters
        models = train_dual_pathway_with_kfold(
            architecture="resnet50",
            use_features=True,
            features_db=features_db,
            n_folds=possumm_config.NUM_FOLDS,
            epochs=possumm_config.EPOCHS,
            learning_rate=0.001,  # Slightly higher for faster testing
            fine_tuning=False,  # Skip fine-tuning for quick test
            num_classes=possumm_config.NUM_CLASSES,
        )

        print(f"\n🎉 Test training completed!")
        print(f"Trained {len(models)} models")

    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
