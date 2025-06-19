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
import gpu_utils
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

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
from tensorflow.keras.preprocessing.image import (
    ImageDataGenerator,  # Still here but not directly used by new dataset loader
)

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


@tf.function
def measure_dataset_performance(dataset):
    """Measure dataset pipeline performance."""
    try:

        @tf.function
        def _measure_performance(ds):
            start_time = time.time()
            for _ in ds.take(100):
                pass
            end_time = time.time()
            return end_time - start_time

        return _measure_performance(dataset)
    except Exception as e:
        print(f"Warning: Could not measure dataset performance: {e}")
        return 0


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
        if epoch % 5 == 0:
            try:
                if tf.config.list_physical_devices("GPU"):
                    memory_info = tf.config.experimental.get_memory_info("GPU:0")
                    print(
                        f"\nGPU Memory usage: {memory_info['current'] / 1e9:.1f}GB / {memory_info['peak'] / 1e9:.1f}GB"
                    )
            except:
                pass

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
        self.class_names = class_names or config.CLASS_NAMES  # Use config.CLASS_NAMES

    def on_epoch_end(self, epoch, logs=None):
        if epoch % 5 == 0:
            y_pred = []
            y_true = []

            for x_batch, y_batch in self.validation_data:
                batch_pred = self.model.predict(x_batch, verbose=0)
                y_pred.extend(np.argmax(batch_pred, axis=1))
                if y_batch.ndim > 1:
                    y_true.extend(np.argmax(y_batch, axis=1))
                else:
                    y_true.extend(y_batch)

            y_pred = np.array(y_pred)
            y_true = np.array(y_true)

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
    pass


def evaluate_dual_pathway_model(model, validation_data, features_db):
    """
    Evaluate the dual pathway model performance.
    Keep your existing evaluation unchanged.
    """
    pass


def create_lr_schedule(initial_lr, train_size, batch_size):
    """Create learning rate schedule with warmup."""
    warmup_epochs = 5
    warmup_steps = int(train_size / batch_size) * warmup_epochs

    def lr_schedule(step):
        step = tf.cast(step, tf.int64)

        if step < warmup_steps:
            return (
                initial_lr
                * tf.cast(step, tf.float32)
                / tf.cast(warmup_steps, tf.float32)
            )
        else:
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
    epochs: int = 10,
    learning_rate: float = 0.0001,
    fine_tuning: bool = True,
    fine_tuning_epochs: int = 5,
    fine_tuning_lr: float = 1e-5,
    custom_batch_size: Optional[int] = None,
    num_classes: int = 4,
) -> List[tf.keras.Model]:
    dataset_type = (
        "global" if "global_dataset" in config.PROCESSED_DATA_ROOT else "local"
    )
    print(f"Training with {num_classes} classes (ambiguous excluded)")

    if custom_batch_size:
        batch_size = custom_batch_size
    else:
        available_memory = get_available_memory()
        batch_size = optimize_batch_size(available_memory, config.IMAGE_SIZE)
    config.BATCH_SIZE = batch_size
    print(f"Using batch size: {batch_size}")

    # --- Determine the number of features dynamically ---
    effective_num_features: Optional[int] = None
    if use_features:
        if features_db:
            # Try to infer feature dimension from the first entry if available
            first_key = next(iter(features_db), None)
            if first_key and "features_vector" in features_db[first_key]:
                effective_num_features = len(features_db[first_key]["features_vector"])
                print(
                    f"Inferred {effective_num_features} features from the loaded features database."
                )
            else:
                print(
                    "Warning: Features database found but no feature vectors could be inferred. Setting num_features to 0."
                )
                effective_num_features = 0
        else:
            print(
                "Warning: use_features is True but no features database loaded. Setting num_features to 0."
            )
            effective_num_features = 0
    else:
        effective_num_features = 0  # No features pathway

    # This ensures that even if use_features is True, but no actual features are present,
    # the dataset creation and model building will correctly handle a zero-dimension feature input.
    if (
        effective_num_features is None
    ):  # Should not happen with the above logic, but safety check
        effective_num_features = 0

    # --- Load ALL raw data metadata ONCE before the K-fold loop ---
    print("\nLoading all training data metadata for K-fold splitting...")
    (
        all_train_image_paths,
        all_train_labels,
        all_train_features_data,
        total_train_samples_raw,
    ) = create_dataset(
        source_data=config.TRAIN_DIR,
        features_db=features_db,
        is_training=False,
        use_features=use_features,
        num_features=effective_num_features,  # <--- PASSING effective_num_features
        return_raw_data_metadata=True,
    )

    if total_train_samples_raw == 0:
        raise ValueError(
            f"No training samples found in {config.TRAIN_DIR}. Please check data path and structure."
        )

    all_train_labels = np.array(all_train_labels, dtype=np.int32)
    if all_train_features_data is not None:
        all_train_features_data = np.array(all_train_features_data, dtype=np.float32)
    else:  # If use_features is True but no features were loaded, create an empty array of correct (0) shape
        all_train_features_data = np.empty(
            (len(all_train_labels), effective_num_features if use_features else 0),
            dtype=np.float32,
        )

    kf_split_input = all_train_image_paths

    if (
        features_db and use_features and effective_num_features > 0
    ):  # Only use GroupKFold if features are actually used
        manuscript_ids = [
            extract_manuscript_id(os.path.basename(path))
            for path in all_train_image_paths
        ]
        unique_manuscripts = set(manuscript_ids)
        print(f"Found {len(unique_manuscripts)} unique manuscripts")

        if len(unique_manuscripts) >= n_folds:
            gkf = GroupKFold(n_splits=n_folds)
            splits = list(
                gkf.split(kf_split_input, all_train_labels, groups=manuscript_ids)
            )
            print(
                f"Using manuscript-aware GroupKFold with {len(unique_manuscripts)} manuscripts"
            )
        else:
            print(
                f"Not enough unique manuscripts ({len(unique_manuscripts)}) for {n_folds} folds, using regular KFold"
            )
            kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            splits = list(kf.split(kf_split_input))
    else:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        splits = list(kf.split(kf_split_input))
        print(
            "Using regular KFold (no features database available or use_features is False/0 features inferred)"
        )

    fold_models = []
    fold_metrics = []
    class_names = config.CLASS_NAMES  # Use config.CLASS_NAMES

    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"\n===== Training fold {fold + 1}/{n_folds} =====")

        fold_train_paths = np.array(all_train_image_paths)[train_idx].tolist()
        fold_train_labels = all_train_labels[train_idx]
        fold_train_features = all_train_features_data[train_idx]

        fold_val_paths = np.array(all_train_image_paths)[val_idx].tolist()
        fold_val_labels = all_train_labels[val_idx]
        fold_val_features = all_train_features_data[val_idx]

        # Calculate class distribution for this fold
        unique_labels, counts = np.unique(fold_train_labels, return_counts=True)
        current_class_counts = dict(zip(unique_labels, counts))
        current_total_train_samples = len(fold_train_labels)

        # Calculate much more aggressive class weights
        max_count = max(current_class_counts.values())
        current_class_weights = {}
        for i in range(num_classes):
            count = current_class_counts.get(i, 1)
            # Use square root of the ratio to moderate but still emphasize minority classes
            weight = np.sqrt(max_count / count)
            # Then scale up the entire range
            current_class_weights[i] = (
                weight * 3.0
            )  # Scale factor to make weights more impactful

        print("Using AGGRESSIVE class weights for this fold:", current_class_weights)

        train_fold_dataset, current_train_size = create_dataset(
            source_data=(
                fold_train_paths,
                fold_train_labels.tolist(),
                fold_train_features.tolist()
                if use_features and effective_num_features > 0
                else None,
            ),
            features_db=features_db,
            is_training=True,
            batch_size=batch_size,
            use_features=use_features,
            num_features=effective_num_features,  # <--- PASSING effective_num_features
            return_raw_data_metadata=False,
        )

        val_fold_dataset, current_val_size = create_dataset(
            source_data=(
                fold_val_paths,
                fold_val_labels.tolist(),
                fold_val_features.tolist()
                if use_features and effective_num_features > 0
                else None,
            ),
            features_db=features_db,
            is_training=False,
            batch_size=batch_size,
            use_features=use_features,
            num_features=effective_num_features,  # <--- PASSING effective_num_features
            return_raw_data_metadata=False,
        )

        if current_val_size == 0:
            print(
                f"WARNING: Validation set for fold {fold + 1} is empty. Skipping this fold."
            )
            fold_metrics.append(None)
            fold_models.append(None)
            continue

        print(
            f"Fold {fold + 1} - Training samples: {current_train_size}, Validation samples: {current_val_size}"
        )

        train_steps_per_epoch = int(np.ceil(current_train_size / batch_size))
        val_steps_per_epoch = int(np.ceil(current_val_size / batch_size))
        if train_steps_per_epoch == 0 and current_train_size > 0:
            train_steps_per_epoch = 1
        if val_steps_per_epoch == 0 and current_val_size > 0:
            val_steps_per_epoch = 1

        # Create and compile model
        model = create_dual_pathway_model(
            architecture=architecture,
            use_features=use_features,
            num_features=effective_num_features
            if use_features
            else None,  # Pass num_features to model creator
            num_classes=num_classes,
            input_shape=config.IMAGE_SIZE + (3,),
        )

        model_dir = os.path.join(config.MODELS_DIR, "dual_pathway")
        os.makedirs(model_dir, exist_ok=True)
        checkpoint_path = load_latest_checkpoint(model_dir)
        if checkpoint_path:
            print(f"Resuming from checkpoint: {checkpoint_path}")
            try:
                model.load_weights(checkpoint_path)
            except Exception as e:
                print(f"Could not load checkpoint: {e}. Starting fresh.")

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
                    model_dir,
                    f"{dataset_type}_model_fold{fold + 1}_{timestamp_fold}.weights.h5",
                ),
                monitor="val_loss",  # ✅ These parameters need to be INSIDE ModelCheckpoint
                save_best_only=True,  # ✅ Not after the closing parenthesis
                save_weights_only=True,
                verbose=1,
                mode="min",
                save_freq="epoch",
            ),
            TensorBoard(
                log_dir=os.path.join(
                    config.LOGS_DIR,
                    f"{dataset_type}_fold{fold + 1}_{timestamp_fold}",  # Also add dataset_type here
                ),
                histogram_freq=1,
            ),
            MemoryMonitor(print_interval=1),
            ClassMetricsCallback(
                val_fold_dataset,
                class_names=class_names,
            ),
            PerformanceCallback(),
        ]
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=learning_rate,
                clipnorm=1.0,
            ),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

        print(f"\nStarting initial training phase for fold {fold + 1}...")
        history = model.fit(
            train_fold_dataset,
            epochs=epochs,
            steps_per_epoch=train_steps_per_epoch,
            validation_data=val_fold_dataset,
            validation_steps=val_steps_per_epoch,
            callbacks=callbacks,
            class_weight=current_class_weights,
            validation_freq=2,
            verbose=1,
        )

        # FIXED FINE-TUNING SECTION
        if fine_tuning:
            # Access backbone through the document model
            print(f"Model attributes: {dir(model)}")
            print(f"Has document_model: {hasattr(model, 'document_model')}")
            print(f"Has document_pathway: {hasattr(model, 'document_pathway')}")
            backbone = model.document_model.backbone

            print(f"\nStarting fine-tuning phase 1 for fold {fold + 1}...")
            backbone.trainable = True

            # Find all ResNet50 layers by name pattern (they start with 'conv')
            resnet_layers = [
                layer for layer in backbone.layers if layer.name.startswith("conv")
            ]

            if not resnet_layers:
                print(
                    "Warning: No ResNet layers found for fine-tuning. Skipping fine-tuning."
                )
            else:
                print(f"Found {len(resnet_layers)} ResNet layers for fine-tuning")

                # Phase 1: Fine-tune top layers
                print(f"\nStarting fine-tuning phase 1 for fold {fold + 1}...")

                trainable_layers = 15 if architecture == "resnet50" else 4

                # First, freeze all ResNet layers
                for layer in resnet_layers:
                    layer.trainable = False

                # Then unfreeze the top N layers
                for layer in resnet_layers[-trainable_layers:]:
                    layer.trainable = True

                model.compile(
                    optimizer=tf.keras.optimizers.Adam(
                        learning_rate=fine_tuning_lr, clipnorm=1.0
                    ),
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"],
                )

                ft_history1 = model.fit(
                    train_fold_dataset,
                    epochs=int(fine_tuning_epochs / 3),
                    steps_per_epoch=train_steps_per_epoch,
                    validation_data=val_fold_dataset,
                    validation_steps=val_steps_per_epoch,
                    callbacks=callbacks,
                    class_weight=current_class_weights,
                    validation_freq=2,
                    verbose=1,
                )

                # Phase 2: Fine-tune more layers
                print(f"\nStarting fine-tuning phase 2 for fold {fold + 1}...")

                trainable_layers = 30 if architecture == "resnet50" else 8

                # Freeze all ResNet layers first
                for layer in resnet_layers:
                    layer.trainable = False

                # Then unfreeze more layers
                for layer in resnet_layers[-trainable_layers:]:
                    layer.trainable = True

                model.compile(
                    optimizer=tf.keras.optimizers.Adam(
                        learning_rate=fine_tuning_lr / 2, clipnorm=1.0
                    ),
                    loss="sparse_categorical_crossentropy",
                    metrics=["accuracy"],
                )

                ft_history2 = model.fit(
                    train_fold_dataset,
                    epochs=int(fine_tuning_epochs * 2 / 3),
                    steps_per_epoch=train_steps_per_epoch,
                    validation_data=val_fold_dataset,
                    validation_steps=val_steps_per_epoch,
                    callbacks=callbacks,
                    class_weight=current_class_weights,
                    validation_freq=2,
                    verbose=1,
                )

        val_metrics = evaluate_dual_pathway_model(model, val_fold_dataset, features_db)
        fold_metrics.append(val_metrics)
        fold_models.append(model)
        visualize_dual_pathway_features(model, val_fold_dataset)

    print(f"\n🎉 Training completed successfully!")
    print(f"Trained {len(fold_models)} models across {n_folds} folds")

    print("\nFinal training summary:")
    print(f"Architecture: {architecture}")
    print(f"Number of classes: {num_classes}")
    print(f"Class names: {class_names}")

    if fold_metrics and all(m is not None for m in fold_metrics):
        test_accuracies = [
            m.get("test_accuracy")
            for m in fold_metrics
            if m is not None and "test_accuracy" in m
        ]
        test_losses = [
            m.get("test_loss")
            for m in fold_metrics
            if m is not None and "test_loss" in m
        ]

        if test_accuracies:
            avg_test_accuracy = np.mean(test_accuracies)
            std_test_accuracy = np.std(test_accuracies)
            print(
                f"\nAverage test accuracy across folds: {avg_test_accuracy:.4f} ± {std_test_accuracy:.4f}"
            )
        if test_losses:
            avg_test_loss = np.mean(test_losses)
            print(f"Average test loss across folds: {avg_test_loss:.4f}")
    else:
        print("\nNo valid fold metrics to average.")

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
    parser.add_argument(
        "--n_folds", type=int, default=3, help="Number of CV folds"
    )  # return to 5 for full scale run
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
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
        "--fine_tuning_epochs",
        type=int,
        default=3,
        help="Fine-tuning epochs",
    )
    parser.add_argument(
        "--dataset_type",
        default="global",
        choices=["global", "local"],
        help="Dataset type (global or local)",
    )

    args = parser.parse_args()

    # Configure paths based on dataset type
    if args.dataset_type == "global":
        data_root = os.path.join(
            config.POSSUMM_ROOT, "dataset", "global_dataset", "cropped_raw"
        )
        expected_features = 10
    else:  # local
        data_root = os.path.join(
            config.POSSUMM_ROOT, "dataset", "local_dataset", "cropped_raw"
        )
        expected_features = 8

    # Validate dataset exists
    if not os.path.exists(data_root):
        print(f"❌ Dataset not found: {data_root}")
        print(f"Make sure you've run preprocessing for {args.dataset_type} dataset")
        sys.exit(1)

    # Override config paths
    config.PROCESSED_DATA_ROOT = data_root
    config.TRAIN_DIR = os.path.join(data_root, "train")
    config.VAL_DIR = os.path.join(data_root, "validation")
    config.TEST_DIR = os.path.join(data_root, "test")
    config.FEATURES_DB_PATH = os.path.join(data_root, "features_db.pkl")

    # Update model/log naming
    dataset_type = args.dataset_type

    print("POSSUMM Dual Pathway Training")
    print("=" * 50)
    print(f"Training configuration:")
    print(f"  Dataset type: {args.dataset_type}")  # ✅ ADD THIS LINE
    print(f"  Data root: {data_root}")  # ✅ ADD THIS LINE
    print(f"  Architecture: {args.architecture}")
    print(f"  Number of classes: {args.num_classes}")
    print(f"  K-folds: {args.n_folds}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Fine-tuning: {args.fine_tuning}")
    print(f"  Expected features: {expected_features}")  # ✅ ADD THIS LINE

    # Load features database
    features_path = config.FEATURES_DB_PATH
    features_db = None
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

    summary_path = os.path.join(config.MODELS_DIR, f"training_summary_{timestamp}.txt")
    with open(summary_path, "w") as f:
        f.write(f"POSSUMM Training Summary - {timestamp}\n")
        f.write("=" * 50 + "\n")
        f.write(f"Architecture: {args.architecture}\n")
        f.write(
            f"Classes: {args.num_classes} ({', '.join(config.CLASS_NAMES)})\n"
        )  # Use config.CLASS_NAMES here
        f.write(f"K-folds: {args.n_folds}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Features DB samples: {len(features_db) if features_db else 0}\n")
        f.write(f"Models trained: {len(models)}\n")

    print(f"Training summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
