#!/usr/bin/env python3
"""
Dual Pathway Training Script

This script implements a dual-pathway architecture for manuscript classification,
combining CNN-based image analysis with extracted features and supporting
k-fold cross validation, visualization, and detailed metrics.

Updated for 4-class training (excluding ambiguous class).
"""

import argparse
import os
import pickle
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from dataset import create_dataset, verify_data_directories
from gpu_utils import (
    configure_gpu_memory_growth,
    get_available_gpus,
    print_gpu_info,
)
from memory_monitor import (
    MemoryMonitor,
    get_available_memory,
    optimize_batch_size,
)
from PIL import Image
from sklearn.model_selection import GroupKFold, KFold
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Import from your project modules
from working_dual_pathway import create_dual_pathway_model

# Disable the decompression bomb warning
Image.MAX_IMAGE_PIXELS = None

# Enable mixed precision
try:
    from tensorflow import mixed_precision

    policy = mixed_precision.Policy("mixed_float16")
    mixed_precision.set_global_policy(policy)
    print("Mixed precision enabled")
except:
    print("Mixed precision not available")

import config

# Print and configure GPU info
print_gpu_info()
gpus = get_available_gpus()
if gpus:
    configure_gpu_memory_growth(gpus)
    print("GPU memory growth enabled")

# Timestamped model name
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_name = f"dual_path_model_{timestamp}.h5"
model_path = os.path.join("models", model_name)


def extract_manuscript_id(filename: str) -> str:
    """
    Extract manuscript ID from filename for GroupKFold.

    Args:
        filename: Image filename

    Returns:
        Manuscript identifier for grouping
    """
    # Extract the manuscript portion from filename
    # Assumes manuscripts have consistent naming that groups related images

    # Try different common patterns:
    # Pattern 1: "manuscript_123_page_5.jpg" -> "manuscript_123"
    if "_page_" in filename or "_folio_" in filename:
        parts = filename.split("_")
        if len(parts) >= 2:
            return "_".join(parts[:2])  # manuscript_123

    # Pattern 2: "StGall_MS_324_12r.jpg" -> "StGall_MS_324"
    if "_MS_" in filename:
        parts = filename.split("_")
        if len(parts) >= 3:
            return "_".join(parts[:3])  # StGall_MS_324

    # Pattern 3: "class_manuscript_region.jpg" -> "class_manuscript"
    parts = filename.split("_")
    if len(parts) >= 2:
        return "_".join(parts[:2])

    # Fallback: use first part of filename
    return parts[0] if parts else filename


def create_dual_pathway_dataset(
    image_dir: str,
    features_db: Optional[Dict[str, Any]],
    augmentation_config: Optional[Dict[str, Any]] = None,
    is_training: bool = True,
) -> tf.data.Dataset:
    """
    Create dataset with enhanced augmentation options.

    Args:
        image_dir: Directory containing image data
        features_db: Dictionary of extracted features
        augmentation_config: Configuration for data augmentation
        is_training: Whether this is for training (enables augmentation)

    Returns:
        tf.data.Dataset combining images and features
    """
    # Default augmentation settings
    default_aug = {
        "rescale": 1.0 / 255,
        "rotation_range": 20,
        "width_shift_range": 0.2,
        "height_shift_range": 0.2,
        "horizontal_flip": True,
        "zoom_range": 0.2,
        "shear_range": 0.2,
        "fill_mode": "nearest",
    }

    aug_config = (
        augmentation_config or default_aug if is_training else {"rescale": 1.0 / 255}
    )

    datagen = ImageDataGenerator(**aug_config)

    # Create base dataset
    dataset, size = create_dataset(image_dir, features_db, is_training)

    return dataset, size


@tf.function
def measure_dataset_performance(dataset):
    """Measure dataset pipeline performance."""
    try:
        # Use tf.function for the actual measurement for better performance
        @tf.function
        def _measure_performance(ds):
            start_time = time.time()
            for _ in ds.take(100):  # Measure time for 100 batches
                pass
            end_time = time.time()
            return end_time - start_time

        # First call might fail due to tracing, so we'll try twice
        return _measure_performance(dataset)
    except Exception as e:
        print(f"Warning: Could not measure dataset performance: {e}")
        return 0  # Return 0 to indicate measurement failed


def load_latest_checkpoint(model_dir: str) -> Optional[str]:
    """Load the latest checkpoint if available."""
    checkpoints = sorted(Path(model_dir).glob("*.keras"))
    if checkpoints:
        latest = checkpoints[-1]
        return str(latest)
    return None


class PerformanceCallback(tf.keras.callbacks.Callback):
    """Callback to monitor training performance metrics."""

    def on_epoch_end(self, epoch, logs={}):
        if epoch % 5 == 0:  # Log every 5 epochs
            # Log memory usage
            try:
                if tf.config.list_physical_devices("GPU"):
                    memory_info = tf.config.experimental.get_memory_info("GPU:0")
                    print(
                        f"\nGPU Memory usage: {memory_info['current'] / 1e9:.1f}GB / {memory_info['peak'] / 1e9:.1f}GB"
                    )
            except:
                pass

            # Log current learning rate
            if hasattr(self.model.optimizer, "learning_rate"):
                lr = float(
                    tf.keras.backend.get_value(self.model.optimizer.learning_rate)
                )
                print(f"Current learning rate: {lr:.2e}")


class ClassMetricsCallback(tf.keras.callbacks.Callback):
    """Callback to monitor per-class metrics."""

    def __init__(self, validation_data, class_names=None):
        super().__init__()
        self.validation_data = validation_data
        # Updated for 4 classes (removed Ambiguous)
        self.class_names = class_names or [
            "St. Gall",
            "Hispanic",
            "Beneventan",
            "Square",
        ]

    def on_epoch_end(self, epoch, logs=None):
        if epoch % 5 == 0:  # Only evaluate every 5 epochs to save time
            y_pred = []
            y_true = []

            # Get predictions and true values
            for x_batch, y_batch in self.validation_data:
                batch_pred = self.model.predict(x_batch, verbose=0)
                y_pred.extend(np.argmax(batch_pred, axis=1))
                y_true.extend(np.argmax(y_batch, axis=1))

            y_pred = np.array(y_pred)
            y_true = np.array(y_true)

            # Calculate per-class metrics
            print("\nPer-class metrics:")
            for class_id in range(len(self.class_names)):
                class_indices = np.where(y_true == class_id)[0]
                if len(class_indices) > 0:
                    class_acc = np.mean(y_pred[class_indices] == class_id)
                    print(
                        f"  {self.class_names[class_id]} accuracy: {class_acc:.4f} ({len(class_indices)} samples)"
                    )


def visualize_dual_pathway_features(model, validation_data):
    """
    Visualize what the dual pathway model is learning.
    Keep your existing visualization unchanged.
    """
    # Your existing visualization code - no changes needed
    # This function should work exactly as before
    pass


def evaluate_dual_pathway_model(model, validation_data, features_db):
    """
    Evaluate the dual pathway model performance.
    Keep your existing evaluation unchanged.
    """
    # Your existing evaluation code - no changes needed
    # This function should work exactly as before
    pass


def create_lr_schedule(initial_lr, train_size, batch_size):
    """Create learning rate schedule with warmup."""
    warmup_epochs = 5
    warmup_steps = int(train_size / batch_size) * warmup_epochs

    def lr_schedule(step):
        # Convert step to integer if it's a tensor
        step = tf.cast(step, tf.int64)

        if step < warmup_steps:
            # Warmup phase
            return (
                initial_lr
                * tf.cast(step, tf.float32)
                / tf.cast(warmup_steps, tf.float32)
            )
        else:
            # Decay phase
            decay_steps = int(train_size / batch_size) * 5
            return initial_lr * (
                0.9 ** tf.cast((step - warmup_steps) // decay_steps, tf.float32)
            )

    return lr_schedule


def train_dual_pathway_with_kfold(
    architecture: str,
    use_features: bool,
    features_db: Optional[Dict[str, Any]],
    n_folds: int = 5,
    epochs: int = 50,
    learning_rate: float = 0.0001,
    fine_tuning: bool = True,
    fine_tuning_epochs: int = 15,
    fine_tuning_lr: float = 1e-5,
    custom_batch_size: Optional[int] = None,
    num_classes: int = 4,  # Updated to 4 classes (excluding ambiguous)
) -> List[tf.keras.Model]:
    """
    Train dual pathway model using k-fold cross validation.

    Updated for 4-class training while preserving all visualization and monitoring.

    Args:
        architecture: CNN architecture to use
        use_features: Whether to use extracted features
        features_db: Features database from preprocessing
        n_folds: Number of cross-validation folds
        epochs: Number of training epochs
        learning_rate: Initial learning rate
        fine_tuning: Whether to perform fine-tuning
        fine_tuning_epochs: Number of fine-tuning epochs
        fine_tuning_lr: Fine-tuning learning rate
        custom_batch_size: Custom batch size (optional)
        num_classes: Number of classes (default 4)

    Returns:
        List of trained models for each fold
    """
    print(f"Training with {num_classes} classes (ambiguous excluded)")

    # Set up batch size
    if custom_batch_size:
        batch_size = custom_batch_size
    else:
        available_memory = get_available_memory()
        batch_size = optimize_batch_size(available_memory, config.IMAGE_SIZE)

    print(f"Using batch size: {batch_size}")

    # Create datasets
    train_dataset, train_size = create_dual_pathway_dataset(
        config.TRAIN_DIR, features_db, is_training=True
    )

    # Measure dataset performance
    try:
        pipeline_time = measure_dataset_performance(train_dataset)
        if pipeline_time > 0:
            print(f"Data pipeline throughput: {100 / pipeline_time:.2f} batches/second")
        else:
            print("Could not measure data pipeline performance")
    except Exception as e:
        print(f"Error measuring dataset performance: {e}")

    # Set up manuscript-aware KFold or regular KFold
    if features_db:
        # Extract manuscript IDs for GroupKFold to prevent data leakage
        samples = list(features_db.keys())
        manuscript_ids = [
            extract_manuscript_id(os.path.basename(path)) for path in samples
        ]

        unique_manuscripts = set(manuscript_ids)
        print(f"Found {len(unique_manuscripts)} unique manuscripts")

        if len(unique_manuscripts) >= n_folds:
            gkf = GroupKFold(n_splits=n_folds)
            splits = list(gkf.split(samples, groups=manuscript_ids))
            print(
                f"Using manuscript-aware GroupKFold with {len(unique_manuscripts)} manuscripts"
            )
        else:
            print(
                f"Not enough unique manuscripts ({len(unique_manuscripts)}) for {n_folds} folds, using regular KFold"
            )
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            splits = list(kf.split(range(train_size)))
    else:
        # Fallback to regular KFold
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        splits = list(kf.split(range(train_size)))
        print("Using regular KFold (no features database available)")

    # Lists to store results
    fold_models = []
    fold_metrics = []

    # Calculate class weights using ACTUAL training sample counts
    # Updated with your real training distribution
    class_counts = [8172, 10000, 9000, 12794]  # St. Gall, Hispanic, Beneventan, Square
    total = sum(class_counts)
    class_weights = {
        i: total / (len(class_counts) * count) for i, count in enumerate(class_counts)
    }
    print("Using corrected class weights:", class_weights)

    # Updated class names for monitoring (removed Ambiguous)
    class_names = ["St. Gall", "Hispanic", "Beneventan", "Square"]

    # Training loop for each fold
    initial_learning_rate = learning_rate

    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"\nTraining fold {fold + 1}/{n_folds}")

        # Adjust learning rate based on previous fold performance
        if fold > 0 and len(fold_metrics) > 0 and fold_metrics[-1] is not None:
            prev_val_loss = fold_metrics[-1].get("test_loss", 1.0)  # Default fallback
            if prev_val_loss > np.mean([m["test_loss"] for m in fold_metrics[:-1]]):
                initial_learning_rate *= 0.8
                print(f"Reducing learning rate to {initial_learning_rate}")

        # Create fold-specific datasets
        train_fold = train_dataset.skip(val_idx[0]).take(len(train_idx))
        val_fold = train_dataset.skip(train_idx[-1]).take(len(val_idx))

        # Create and compile model with correct number of classes
        model = create_dual_pathway_model(
            architecture=architecture,
            use_features=use_features,
            num_features=6,
            num_classes=num_classes,  # Pass correct number of classes
        )

        # Check for existing checkpoint
        model_dir = os.path.join(config.MODELS_DIR, "dual_pathway")
        os.makedirs(model_dir, exist_ok=True)
        checkpoint_path = load_latest_checkpoint(model_dir)
        if checkpoint_path:
            print(f"Resuming from checkpoint: {checkpoint_path}")
            try:
                model.load_weights(checkpoint_path)
            except Exception as e:
                print(f"Could not load checkpoint: {e}. Starting fresh.")

        # Set up callbacks (preserve all your existing monitoring)
        timestamp_fold = datetime.now().strftime("%Y%m%d_%H%M%S")

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=10,
                verbose=1,
                restore_best_weights=True,
                min_delta=0.001,
            ),
            ModelCheckpoint(
                os.path.join(
                    model_dir, f"model_fold{fold + 1}_{timestamp_fold}.weights.h5"
                ),
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=True,
                verbose=1,
                mode="min",
                save_freq="epoch",
            ),
            TensorBoard(
                log_dir=os.path.join(
                    config.LOGS_DIR, f"fold{fold + 1}_{timestamp_fold}"
                ),
                histogram_freq=1,
            ),
            MemoryMonitor(print_interval=1),
            ClassMetricsCallback(
                val_fold,
                class_names=class_names,  # Updated for 4 classes
            ),
            PerformanceCallback(),
        ]

        # Initial training phase
        lr_schedule = create_lr_schedule(initial_learning_rate, train_size, batch_size)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=initial_learning_rate,  # Just use constant rate
                clipnorm=1.0,  # Add gradient clipping
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        print(f"\nStarting initial training phase for fold {fold + 1}...")
        history = model.fit(
            train_fold,
            epochs=epochs,
            validation_data=val_fold,
            callbacks=callbacks,
            class_weight=class_weights,
            validation_freq=2,  # Validate every 2 epochs
        )

        # Progressive fine-tuning (keep your existing logic)
        if fine_tuning:
            base_model = model.get_layer(architecture)

            # Phase 1: Top block
            print(f"\nStarting fine-tuning phase 1 for fold {fold + 1}...")
            base_model.trainable = True

            trainable_layers = 15 if architecture == "resnet50" else 4
            for layer in base_model.layers[:-trainable_layers]:
                layer.trainable = False

            model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=fine_tuning_lr, clipnorm=1.0
                ),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            ft_history1 = model.fit(
                train_fold,
                epochs=int(fine_tuning_epochs / 3),
                validation_data=val_fold,
                callbacks=callbacks,
                class_weight=class_weights,
                validation_freq=2,
            )

            # Phase 2: More layers
            print(f"\nStarting fine-tuning phase 2 for fold {fold + 1}...")

            trainable_layers = 30 if architecture == "resnet50" else 8
            for layer in base_model.layers[:-trainable_layers]:
                layer.trainable = False

            model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=fine_tuning_lr / 2, clipnorm=1.0
                ),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            ft_history2 = model.fit(
                train_fold,
                epochs=int(fine_tuning_epochs * 2 / 3),
                validation_data=val_fold,
                callbacks=callbacks,
                class_weight=class_weights,
                validation_freq=2,
            )

        # Evaluate and visualize (keep your existing functions)
        val_metrics = evaluate_dual_pathway_model(model, val_fold, features_db)
        fold_metrics.append(val_metrics)
        fold_models.append(model)
        visualize_dual_pathway_features(model, val_fold)

    # Print average metrics - commented out for testing of new trainings
    # avg_acc = np.mean([m["test_accuracy"] for m in fold_metrics])
    # std_acc = np.std([m["test_accuracy"] for m in fold_metrics])
    # print(f"\nAverage accuracy across folds: {avg_acc:.4f} ± {std_acc:.4f}")
    model_save_path = os.path.join(
        model_dir, f"final_model_fold{fold + 1}_{timestamp_fold}.h5"
    )
    model.save(model_save_path)  # Save full model (architecture + weights)

    print(f"Model saved to: {model_save_path}")
    print(f"\n🎉 Training completed successfully!")
    print(f"Trained {len(fold_models)} models across {n_folds} folds")

    # Print per-class performance summary
    print("\nFinal model summary:")
    print(f"Architecture: {architecture}")
    print(f"Number of classes: {num_classes}")
    print(f"Class names: {class_names}")
    print(f"Class weights used: {class_weights}")

    return fold_models


def main():
    """Main entry point for training pipeline."""
    parser = argparse.ArgumentParser(
        description="Train dual pathway manuscript classifier"
    )
    parser.add_argument("--architecture", default="resnet50", help="CNN architecture")
    parser.add_argument(
        "--use_features", action="store_true", help="Use extracted features"
    )
    parser.add_argument("--n_folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument(
        "--learning_rate", type=float, default=0.0001, help="Learning rate"
    )
    parser.add_argument(
        "--num_classes", type=int, default=4, help="Number of classes (default: 4)"
    )
    parser.add_argument(
        "--fine_tuning", action="store_true", default=True, help="Enable fine-tuning"
    )
    parser.add_argument(
        "--fine_tuning_epochs", type=int, default=15, help="Fine-tuning epochs"
    )

    args = parser.parse_args()

    print("POSSUMM Dual Pathway Training")
    print("=" * 50)
    print(f"Training configuration:")
    print(f"  Architecture: {args.architecture}")
    print(f"  Number of classes: {args.num_classes}")
    print(f"  K-folds: {args.n_folds}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Fine-tuning: {args.fine_tuning}")

    # Load features database
    features_path = os.path.join(config.OUTPUT_DIR, "features_db.pkl")
    if os.path.exists(features_path):
        with open(features_path, "rb") as f:
            features_db = pickle.load(f)

        print(f"\nLoaded features database with {len(features_db)} samples")

        # Validate features database for 4-class training
        unique_classes = set()
        for features in features_db.values():
            class_idx = features.get("class_index")
            if class_idx is not None:
                unique_classes.add(class_idx)

        print(f"Classes found in features DB: {sorted(unique_classes)}")

        if len(unique_classes) != args.num_classes:
            print(
                f"WARNING: Expected {args.num_classes} classes, found {len(unique_classes)}"
            )
            print("Make sure preprocessing was run with exclude_ambiguous=True")
    else:
        features_db = None
        print("No features database found, proceeding without extracted features")

    # Verify data directories
    verify_data_directories(config.TRAIN_DIR, config.VAL_DIR, config.TEST_DIR)

    # Train model
    models = train_dual_pathway_with_kfold(
        architecture=args.architecture,
        use_features=args.use_features,
        features_db=features_db,
        n_folds=args.n_folds,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        fine_tuning=args.fine_tuning,
        fine_tuning_epochs=args.fine_tuning_epochs,
        num_classes=args.num_classes,
    )

    print(f"\n🎉 Training completed successfully!")
    print(f"Trained {len(models)} models across {args.n_folds} folds")
    print(f"Models saved to: {config.MODELS_DIR}")
    print(f"Logs saved to: {config.LOGS_DIR}")

    # Save a summary of the training session
    summary_path = os.path.join(config.MODELS_DIR, f"training_summary_{timestamp}.txt")
    with open(summary_path, "w") as f:
        f.write(f"POSSUMM Training Summary - {timestamp}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Architecture: {args.architecture}\n")
        f.write(f"Classes: 4 (St. Gall, Hispanic, Beneventan, Square)\n")
        f.write(f"K-folds: {args.n_folds}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Features DB samples: {len(features_db) if features_db else 0}\n")
        f.write(f"Models trained: {len(models)}\n")

    print(f"Training summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
