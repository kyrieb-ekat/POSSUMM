#!/usr/bin/env python3
"""
Test training script with config overrides for 4-class testing.
"""

import os
import sys

import config

# Override config before importing other modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import and modify config


# Override config for testing
print("Overriding config for 4-class testing...")

# Update paths to point to test data
config.DATASET_DIR = "/Users/kyriebouressa/documents/possumm/backend/dataset/test_output"
config.TRAIN_DIR = os.path.join(config.DATASET_DIR, "train")
config.VAL_DIR = os.path.join(config.DATASET_DIR, "validation")
config.TEST_DIR = os.path.join(config.DATASET_DIR, "test")
config.OUTPUT_DIR = config.DATASET_DIR
config.FEATURES_DB = os.path.join(config.DATASET_DIR, "features_db.pkl")

# Update for 4-class system
config.NUM_CLASSES = 4
config.EXPECTED_CLASSES = ["0", "1", "2", "3"]  # Indices for 4 classes
config.CLASS_NAMES = [
    "St. Gall",
    "Hispanic",
    "Beneventan",
    "Square",
]  # Removed Ambiguous

# Testing parameters
config.EPOCHS = 2  # Short for testing
config.NUM_FOLDS = 2  # Just 2 folds for testing
config.BATCH_SIZE = 8  # Smaller batch for testing

print("Updated config:")
print(f"  TRAIN_DIR: {config.TRAIN_DIR}")
print(f"  NUM_CLASSES: {config.NUM_CLASSES}")
print(f"  CLASS_NAMES: {config.CLASS_NAMES}")
print(f"  EPOCHS: {config.EPOCHS}")

# Now import the training script
from dual_path_training import train_dual_pathway_with_kfold


def main():
    """Run test training with overridden config."""

    # Check if test data exists
    if not os.path.exists(config.TRAIN_DIR):
        print(f"ERROR: Test training directory not found: {config.TRAIN_DIR}")
        print("Make sure you've run the preprocessing step first!")
        return

    # Load features database
    features_db = None
    if os.path.exists(config.FEATURES_DB):
        import pickle

        with open(config.FEATURES_DB, "rb") as f:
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
            n_folds=config.NUM_FOLDS,
            epochs=config.EPOCHS,
            learning_rate=0.001,  # Slightly higher for faster testing
            fine_tuning=False,  # Skip fine-tuning for quick test
            num_classes=config.NUM_CLASSES,
        )

        print(f"\n🎉 Test training completed!")
        print(f"Trained {len(models)} models")

    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
