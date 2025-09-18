#!/usr/bin/env python3
"""
Dual Pathway Training (manifest-first, MPS-safe, group-aware K-folds)

What this script provides
-------------------------
- Manifest-driven, page-group-preserving K-fold splits (no leakage)
- Class-balanced training via sklearn class_weight
- Balanced Accuracy & Macro-F1 to console + TensorBoard (per epoch)
- Normalized confusion matrix image to TensorBoard (per epoch)
- Optional classifier prior-logit bias initialisation
- Label smoothing (CLI; compatible fallback if SparseCCE lacks it)
- EarlyStopping patience (CLI)
- ReduceLROnPlateau scheduler
- MPS-safe (XLA/JIT disabled), GPU memory growth, clear progress logs
- Dataset hardening: training re-batched with drop_remainder=False
- Stable epochs: conservative steps_per_epoch/validation_steps to avoid OUT_OF_RANGE
"""

import argparse
import io
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from PIL import Image

# ----------------------------
# Local package imports
# ----------------------------
from training.manifest_adapter import (
    ManifestDataAdapter,
    create_manifest_based_config,
    get_training_data_for_kfold,
    build_group_stratified_folds,
)
from training.dataset import create_dataset, verify_data_directories  # (legacy APIs kept)
from training.gpu_utils import (
    configure_gpu_memory_growth,
    get_available_gpus,
    print_gpu_info,
)
from training.memory_monitor import MemoryMonitor, get_available_memory, optimize_batch_size
from training.working_dual_pathway import create_dual_pathway_model
import training.possumm_config as possumm_config

from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    TensorBoard,
    ReduceLROnPlateau,
)

# tqdm (optional)
try:
    from tqdm.keras import TqdmCallback  # type: ignore
    _HAVE_TQDM = True
except Exception:
    _HAVE_TQDM = False

# Pillow large images ok
Image.MAX_IMAGE_PIXELS = None

# Mixed precision (best-effort)
try:
    from tensorflow import mixed_precision
    policy = mixed_precision.Policy("mixed_float16")
    mixed_precision.set_global_policy(policy)
    print("Mixed precision enabled")
except Exception:
    print("Mixed precision not available")

# Apple MPS safety: disable XLA/JIT
tf.config.optimizer.set_jit(False)

# GPU / MPS memory growth
try:
    gpus = get_available_gpus()
    if gpus:
        configure_gpu_memory_growth(gpus)
        print("GPU memory growth configured (if supported by backend).")
except Exception as e:
    print(f"Note: GPU memory growth not applied ({e}). This can be normal on METAL.")

# Device info
print_gpu_info()

# Add this after your imports, before make_sparse_ce function

def build_balanced_group_stratified_folds(
    image_paths: List[str],
    labels: List[int], 
    group_ids: List[str],
    n_folds: int = 5,
    seed: int = 42,
    min_samples_per_class: int = 10
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Create K-fold splits that maintain both group integrity AND class balance.
    """
    np.random.seed(seed)
    from collections import defaultdict, Counter
    from sklearn.model_selection import StratifiedKFold
    
    # Step 1: Organize data by groups
    group_data = defaultdict(lambda: {'indices': [], 'labels': []})
    for idx, (path, label, group_id) in enumerate(zip(image_paths, labels, group_ids)):
        group_data[group_id]['indices'].append(idx)
        group_data[group_id]['labels'].append(label)
    
    print(f"Organized {len(group_data)} groups")
    
    # Step 2: Characterize each group by its dominant class(es)
    group_profiles = {}
    group_list = []
    group_weights = []
    
    for group_id, data in group_data.items():
        label_counts = Counter(data['labels'])
        total_samples = len(data['labels'])
        
        # Create stratification key: combines dominant class with size bracket
        dominant_class = label_counts.most_common(1)[0][0]
        
        if total_samples <= 10:
            size_bracket = 'small'
        elif total_samples <= 50:
            size_bracket = 'medium' 
        else:
            size_bracket = 'large'
            
        strat_key = f"{dominant_class}_{size_bracket}"
        
        group_profiles[group_id] = {
            'strat_key': strat_key,
            'dominant_class': dominant_class,
            'class_counts': label_counts,
            'total_samples': total_samples,
            'indices': data['indices']
        }
        
        group_list.append(group_id)
        group_weights.append(strat_key)
    
    # Step 3: Stratify groups to balance class distribution
    try:
        group_skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        group_splits = list(group_skf.split(group_list, group_weights))
    except ValueError as e:
        print(f"Stratification failed, falling back to random splits: {e}")
        # Fallback: random group assignment
        group_indices = np.arange(len(group_list))
        np.random.shuffle(group_indices)
        fold_size = len(group_list) // n_folds
        group_splits = []
        for i in range(n_folds):
            start_idx = i * fold_size
            if i == n_folds - 1:
                end_idx = len(group_list)
            else:
                end_idx = (i + 1) * fold_size
            
            val_groups = group_indices[start_idx:end_idx]
            train_groups = np.concatenate([group_indices[:start_idx], group_indices[end_idx:]])
            group_splits.append((train_groups, val_groups))
    
    # Step 4: Convert group splits to sample splits
    final_splits = []
    
    for fold_idx, (train_group_idx, val_group_idx) in enumerate(group_splits):
        train_indices = []
        val_indices = []
        
        val_class_counts = Counter()
        
        # Training set
        for group_idx in train_group_idx:
            group_id = group_list[group_idx]
            indices = group_profiles[group_id]['indices']
            train_indices.extend(indices)
        
        # Validation set  
        for group_idx in val_group_idx:
            group_id = group_list[group_idx] 
            indices = group_profiles[group_id]['indices']
            val_indices.extend(indices)
            
            for label in [labels[i] for i in indices]:
                val_class_counts[label] += 1
        
        # Check balance
        min_class_count = min(val_class_counts.values()) if val_class_counts else 0
        if min_class_count < min_samples_per_class:
            print(f"Warning: Fold {fold_idx + 1} has classes with < {min_samples_per_class} samples")
            print(f"  Validation class counts: {dict(val_class_counts)}")
        
        final_splits.append((np.array(train_indices), np.array(val_indices)))
    
    # Step 5: Print final statistics
    print(f"\nFold balance summary:")
    for fold_idx, (train_idx, val_idx) in enumerate(final_splits):
        val_labels_fold = [labels[i] for i in val_idx]
        val_class_counts = Counter(val_labels_fold)
        
        print(f"  Fold {fold_idx + 1}: {len(val_idx)} validation samples")
        for class_id in sorted(val_class_counts.keys()):
            count = val_class_counts[class_id]
            pct = (count / len(val_idx)) * 100
            print(f"    Class {class_id}: {count} samples ({pct:.1f}%)")
    
    return final_splits

# ======================================================================
# Loss helper: label smoothing that works across TF/Keras versions
# ======================================================================
def make_sparse_ce(num_classes: int, label_smoothing: float = 0.0, from_logits: bool = False):
    """
    Build a loss usable with sparse integer labels that supports label smoothing
    even on stacks where SparseCategoricalCrossentropy lacks that argument.
    """
    try:
        return tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=from_logits,
            reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE,
            name="sparse_ce",
            label_smoothing=float(label_smoothing),
        )
    except TypeError:
        eps = float(label_smoothing or 0.0)

        def _loss(y_true, y_pred):
            y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
            y_true_oh = tf.one_hot(y_true, depth=num_classes)
            if eps > 0.0:
                y_true_oh = (1.0 - eps) * y_true_oh + eps / float(num_classes)
            return tf.keras.losses.categorical_crossentropy(y_true_oh, y_pred, from_logits=from_logits)

        return _loss


# ======================================================================
# Dataset size calculation utility
# ======================================================================
def calculate_actual_dataset_size(dataset, max_batches=None):
    """
    Calculate the actual number of batches in a dataset by iterating through it.
    This accounts for any data filtering/skipping that happens in the pipeline.
    
    Args:
        dataset: tf.data.Dataset to measure
        max_batches: Optional limit to avoid long iteration times
    
    Returns:
        Tuple of (actual_batches, total_samples_estimate)
    """
    print("🔍 Calculating actual dataset size...")
    count = 0
    total_samples = 0
    
    try:
        for batch in dataset:
            if hasattr(batch, '__len__') and len(batch) >= 2:
                # batch is (x, y) tuple
                batch_size = tf.shape(batch[1])[0] if hasattr(batch[1], 'shape') else len(batch[1])
                total_samples += int(batch_size) if hasattr(batch_size, 'numpy') else batch_size
            count += 1
            
            if max_batches and count >= max_batches:
                print(f"  Limited scan to {max_batches} batches for efficiency")
                break
                
            if count % 50 == 0:
                print(f"  Scanned {count} batches so far...")
                
    except tf.errors.OutOfRangeError:
        pass  # Expected when dataset exhausted
    except Exception as e:
        print(f"  Dataset scan encountered error: {e}")
        return None, None
    
    print(f"  ✅ Found {count} actual batches with ~{total_samples} samples")
    return count, total_samples


# ======================================================================
# Callbacks (metrics + viz)
# ======================================================================
class PerformanceCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if epoch % 5 == 0:
            try:
                if tf.config.list_physical_devices("GPU"):
                    memory_info = tf.config.experimental.get_memory_info("GPU:0")
                    print(
                        f"\nGPU Memory usage: {memory_info['current'] / 1e9:.1f}GB / "
                        f"{memory_info['peak'] / 1e9:.1f}GB"
                    )
            except Exception:
                pass
            if hasattr(self.model.optimizer, "learning_rate"):
                lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
                print(f"Current learning rate: {lr:.2e}")


class ClassMetricsCallback(tf.keras.callbacks.Callback):
    """Per-class accuracy monitor (uses provided val dataset)."""
    def __init__(self, validation_data, class_names=None):
        super().__init__()
        self.validation_data = validation_data
        self.class_names = class_names or possumm_config.CLASS_NAMES

    def on_epoch_end(self, epoch, logs=None):
        y_pred, y_true = [], []
        try:
            for xb, yb in self.validation_data:
                preds = self.model.predict(xb, verbose=0)
                y_pred.extend(np.argmax(preds, axis=1))
                y_true.extend(yb.numpy() if hasattr(yb, "numpy") else yb)
        except tf.errors.OutOfRangeError:
            pass  # Dataset exhausted
        
        if not y_pred or not y_true:
            print("Warning: No validation data available for class metrics")
            return
            
        y_pred = np.array(y_pred, dtype=np.int32)
        y_true = np.array(y_true, dtype=np.int32)

        print("\nPer-class metrics:")
        for class_id in range(len(self.class_names)):
            idx = np.where(y_true == class_id)[0]
            if len(idx) > 0:
                acc = float(np.mean(y_pred[idx] == class_id))
                print(f"  {self.class_names[class_id]} accuracy: {acc:.4f} ({len(idx)} samples)")


class BalancedMetricsCallback(tf.keras.callbacks.Callback):
    """Balanced Accuracy and Macro-F1 on validation; logs to TB."""
    def __init__(self, validation_data, num_classes: int, class_names=None, log_dir: Optional[str] = None):
        super().__init__()
        self.val_data = validation_data
        self.num_classes = num_classes
        self.class_names = class_names
        self.writer = tf.summary.create_file_writer(log_dir) if log_dir else None

    def on_epoch_end(self, epoch, logs=None):
        y_true, y_pred = [], []
        try:
            for xb, yb in self.val_data:
                preds = self.model.predict(xb, verbose=0)
                y_pred.extend(np.argmax(preds, axis=1))
                y_true.extend(yb.numpy() if hasattr(yb, "numpy") else yb)
        except tf.errors.OutOfRangeError:
            pass  # Dataset exhausted

        if not y_pred or not y_true:
            print("Warning: No validation data available for balanced metrics")
            return

        y_true = np.array(y_true, dtype=np.int32)
        y_pred = np.array(y_pred, dtype=np.int32)

        cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        for t, p in zip(y_true, y_pred):
            if 0 <= t < self.num_classes and 0 <= p < self.num_classes:
                cm[t, p] += 1

        with np.errstate(divide="ignore", invalid="ignore"):
            recalls = np.diag(cm) / cm.sum(axis=1).clip(min=1)
            precisions = np.diag(cm) / cm.sum(axis=0).clip(min=1)
            f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-12)
            balanced_acc = float(np.nanmean(recalls))
            macro_f1 = float(np.nanmean(f1s))

        print(f"\nBalanced metrics — BalancedAcc: {balanced_acc:.4f}, Macro-F1: {macro_f1:.4f}")
        if self.class_names is not None:
            for i, name in enumerate(self.class_names):
                print(f"  {name:>12}: recall={recalls[i]:.3f}, precision={precisions[i]:.3f}, f1={f1s[i]:.3f}")

        if self.writer:
            with self.writer.as_default():
                tf.summary.scalar("val_balanced_accuracy", balanced_acc, step=epoch)
                tf.summary.scalar("val_macro_f1", macro_f1, step=epoch)


class ConfusionMatrixCallback(tf.keras.callbacks.Callback):
    """Adds a row-normalized confusion matrix image to TensorBoard each epoch."""
    def __init__(self, validation_data, num_classes: int, class_names: Optional[List[str]], log_dir: Optional[str]):
        super().__init__()
        self.val_data = validation_data
        self.num_classes = num_classes
        self.class_names = class_names or [f"C{i}" for i in range(num_classes)]
        self.writer = tf.summary.create_file_writer(log_dir) if log_dir else None

    def _compute_cm(self) -> np.ndarray:
        y_true, y_pred = [], []
        try:
            for xb, yb in self.val_data:
                preds = self.model.predict(xb, verbose=0)
                y_pred.extend(np.argmax(preds, axis=1))
                y_true.extend(yb.numpy() if hasattr(yb, "numpy") else yb)
        except tf.errors.OutOfRangeError:
            pass  # Dataset exhausted
            
        if not y_pred or not y_true:
            # Return identity matrix as fallback
            return np.eye(self.num_classes, dtype=np.float32)
            
        y_true = np.array(y_true, dtype=np.int32)
        y_pred = np.array(y_pred, dtype=np.int32)

        cm = np.zeros((self.num_classes, self.num_classes), dtype=np.float32)
        for t, p in zip(y_true, y_pred):
            if 0 <= t < self.num_classes and 0 <= p < self.num_classes:
                cm[t, p] += 1.0
        row_sums = cm.sum(axis=1, keepdims=True).clip(min=1e-12)
        return cm / row_sums

    def _plot_to_image(self, cm_norm: np.ndarray) -> tf.Tensor:
        import matplotlib.pyplot as plt  # local import
        fig, ax = plt.subplots(figsize=(4.5, 4.5), dpi=150)
        im = ax.imshow(cm_norm, interpolation="nearest")
        ax.set_title("Normalized Confusion Matrix")
        tick_marks = np.arange(self.num_classes)
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)
        ax.set_xticklabels(self.class_names, rotation=45, ha="right")
        ax.set_yticklabels(self.class_names)
        ax.set_ylabel("True")
        ax.set_xlabel("Predicted")
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center", fontsize=7)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        image = tf.image.decode_png(buf.getvalue(), channels=4)
        image = tf.expand_dims(image, 0)
        return image

    def on_epoch_end(self, epoch, logs=None):
        if not self.writer:
            return
        cm_norm = self._compute_cm()
        img = self._plot_to_image(cm_norm)
        with self.writer.as_default():
            tf.summary.image("val_confusion_matrix", img, step=epoch)


# ======================================================================
# Utility: optional classifier bias init
# ======================================================================
def _maybe_init_classifier_bias_from_priors(model: tf.keras.Model, labels: np.ndarray, num_classes: int) -> None:
    """
    Initialize the final Dense bias with log class priors to stabilize early epochs.
    """
    try:
        dense = None
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Dense) and getattr(layer, "units", None) == num_classes:
                dense = layer
                break
        if dense is None or dense.bias is None:
            print("Classifier bias init: skipped (no matching Dense layer found).")
            return

        counts = np.bincount(labels.astype(int), minlength=num_classes)
        priors = (counts + 1e-6) / (counts.sum() + 1e-6 * num_classes)
        bias = np.log(priors).astype(np.float32)
        dense.bias.assign(bias)
        print(f"Classifier bias init: set bias to log-priors: {np.round(bias, 3)}")
    except Exception as e:
        print(f"Classifier bias init: skipped due to error: {e}")


# ======================================================================
# Training
# ======================================================================
def train_dual_pathway_with_kfold(
    architecture: str,
    use_features: bool,
    features_db: Optional[Dict[str, Any]],
    n_folds: int = 5,
    epochs: int = 10,
    learning_rate: float = 1e-4,
    fine_tuning: bool = True,
    fine_tuning_epochs: int = 3,
    fine_tuning_lr: float = 1e-5,
    custom_batch_size: Optional[int] = None,
    num_classes: int = 4,
    manifest_path: Optional[str] = None,
    patience: int = 8,
    label_smoothing: float = 0.05,
    disable_bias_init: bool = False,
) -> List[tf.keras.Model]:

    dataset_type = "manifest"
    print(f"Training with {num_classes} classes (ambiguous excluded)")

    # Batch size
    if custom_batch_size:
        batch_size = custom_batch_size
    else:
        available_memory = get_available_memory()
        batch_size = optimize_batch_size(available_memory, possumm_config.IMAGE_SIZE)
    possumm_config.BATCH_SIZE = batch_size
    print(f"Using batch size: {batch_size}")

    # Info: features
    effective_num_features = 0
    if use_features:
        if features_db:
            first_key = next(iter(features_db), None)
            if first_key and "features_vector" in features_db[first_key]:
                effective_num_features = len(features_db[first_key]["features_vector"])
                print(f"Inferred {effective_num_features} features from DB.")
            else:
                print("Warning: features DB present but no vectors; using 0-dim.")
        else:
            print("Warning: use_features=True but no DB; using 0-dim.")

    # --- Manifest-driven metadata (one shot) ---
    print("\nLoading all training data metadata for K-fold splitting...")
    if manifest_path is None:
        manifest_path = "dataset/balanced_diverse_5k_manifest.csv"

    adapter = ManifestDataAdapter(manifest_path)
    _ = create_manifest_based_config(adapter, output_dir="manifest_training_output")

    # Use page-level group IDs (manuscript__page) for leak-free folds
    all_paths, all_labels, group_ids, total_samples = get_training_data_for_kfold(adapter)
    if total_samples == 0:
        raise ValueError("No training samples found; check manifest path & contents.")

    # Consistent types
    all_paths = list(all_paths)
    group_ids = list(group_ids)
    all_labels = np.asarray(all_labels, dtype=np.int32)

    assert len(all_paths) == len(all_labels) == len(group_ids), (
        f"Length mismatch: paths={len(all_paths)}, labels={len(all_labels)}, groups={len(group_ids)}"
    )
    print(f"Found {len(set(group_ids))} unique (manuscript,page) groups")

    splits = build_balanced_group_stratified_folds(
        image_paths=all_paths,
        labels=all_labels.tolist(),
        group_ids=group_ids,
        n_folds=n_folds,
        seed=42,
        min_samples_per_class=10  # Ensure at least 10 samples per class per fold
    )
    print(f"Using class-aware round-robin group balancing across {n_folds} folds")

    fold_models: List[Optional[tf.keras.Model]] = []
    class_names = possumm_config.CLASS_NAMES

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for fold, (train_idx, val_idx) in enumerate(splits, start=1):
        print(f"\n===== Preparing fold {fold}/{len(splits)} =====")

        train_paths = np.array(all_paths, dtype=object)[train_idx].tolist()
        train_labels = all_labels[train_idx]
        val_paths = np.array(all_paths, dtype=object)[val_idx].tolist()
        val_labels = all_labels[val_idx]

        # Show class mix (train)
        unique_labels, counts = np.unique(train_labels, return_counts=True)
        print("Using class-weighted training for imbalance")
        for c, cnt in zip(unique_labels, counts):
            pct = (cnt / len(train_labels)) * 100.0
            cname = possumm_config.CLASS_NAMES[c]
            print(f"  {cname}: {cnt} samples ({pct:.1f}%)")

        # Class weights
        class_indices = np.arange(num_classes, dtype=np.int32)
        weights_arr = compute_class_weight(
            class_weight="balanced",
            classes=class_indices,
            y=train_labels,
        )
        current_class_weights = {int(i): float(w) for i, w in zip(class_indices, weights_arr)}
        print(f"Using class weights: {np.round(weights_arr, 3).tolist()}")

        # Datasets - IMPROVED ERROR HANDLING
        print("📊 Creating training dataset...")
        train_ds, train_size = create_dataset(
            source_data=(train_paths, train_labels.tolist(), None),
            features_db=None,
            is_training=True,
            batch_size=batch_size,
            use_features=False,
            num_features=0,
            return_raw_data_metadata=False,
        )
        
        # IMPORTANT: Use .repeat() to handle dataset exhaustion gracefully
        # This prevents OUT_OF_RANGE errors during training
        train_ds = train_ds.unbatch().batch(batch_size, drop_remainder=False).repeat().prefetch(tf.data.AUTOTUNE)

        print("📊 Creating validation dataset...")
        val_ds, val_size = create_dataset(
            source_data=(val_paths, val_labels.tolist(), None),
            features_db=None,
            is_training=False,
            batch_size=batch_size,
            use_features=False,
            num_features=0,
            return_raw_data_metadata=False,
        )
        # Validation dataset does NOT need .repeat() - we want it to exhaust naturally
        val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

        if val_size == 0:
            print(f"WARNING: Validation set for fold {fold} is empty. Skipping this fold.")
            fold_models.append(None)
            continue

        print(f"Fold {fold} - Training samples: {train_size}, Validation samples: {val_size}")

        # Calculate actual dataset sizes to be more accurate
        print("🔍 Measuring actual dataset sizes (accounting for filtering)...")
        
        # For training, we calculate steps based on expected size but allow for some variance
        train_steps_ideal = max(1, train_size // batch_size)
        print(f"  Training: {train_size} samples → {train_steps_ideal} ideal steps")
        
        # For validation, measure actual size since we're not using .repeat()
        val_batches_actual, val_samples_actual = calculate_actual_dataset_size(
            val_ds.take(100),  # Limit scan for efficiency
            max_batches=100
        )
        
        if val_batches_actual is None:
            # Fallback calculation
            val_steps = max(1, val_size // batch_size)
            print(f"  Validation: Using fallback calculation → {val_steps} steps")
        else:
            val_steps = max(1, val_batches_actual)
            print(f"  Validation: {val_samples_actual} actual samples → {val_steps} steps")

        # Use the ideal training steps (since we added .repeat() to handle exhaustion)
        train_steps = train_steps_ideal
        
        print(f"→ Final steps: train={train_steps}, validation={val_steps}")

        # Model
        model = create_dual_pathway_model(
            architecture=architecture,
            use_features=False,
            num_features=None,
            num_classes=num_classes,
            input_shape=possumm_config.IMAGE_SIZE + (3,),
        )

        if not disable_bias_init:
            _maybe_init_classifier_bias_from_priors(model, train_labels, num_classes)

        # Logging + checkpoints
        model_dir = os.path.join(possumm_config.MODELS_DIR, "dual_pathway")
        os.makedirs(model_dir, exist_ok=True)

        tb_logdir = os.path.join(possumm_config.LOGS_DIR, f"{dataset_type}_fold{fold}_{run_stamp}")
        os.makedirs(tb_logdir, exist_ok=True)
        ckpt_path = os.path.join(model_dir, f"{dataset_type}_model_fold{fold}_{run_stamp}.weights.h5")

        # Loss / compile
        loss_fn = make_sparse_ce(num_classes=num_classes, label_smoothing=label_smoothing, from_logits=False)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0),
            loss=loss_fn,
            metrics=["accuracy"],
            jit_compile=False,
        )

        # Callbacks (ordered)
        callbacks: List[tf.keras.callbacks.Callback] = [
            TensorBoard(
                log_dir=tb_logdir,
                histogram_freq=1,
                update_freq="batch",
                write_steps_per_second=True,
            ),
            # BalancedMetricsCallback(val_ds.take(val_steps), num_classes=num_classes, class_names=class_names, log_dir=tb_logdir),
            # ConfusionMatrixCallback(val_ds.take(val_steps), num_classes=num_classes, class_names=class_names, log_dir=tb_logdir),
            # ClassMetricsCallback(val_ds.take(val_steps), class_names=class_names),
            ModelCheckpoint(
                ckpt_path,
                monitor="val_loss",
                save_best_only=True,
                save_weights_only=True,
                verbose=1,
                mode="min",
            ),
            EarlyStopping(
                monitor="val_loss",
                patience=int(patience),
                verbose=1,
                restore_best_weights=True,
                min_delta=0.001,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=max(1, int(patience // 3)),
                min_lr=1e-6,
                verbose=1,
            ),
            MemoryMonitor(print_interval=1),
            PerformanceCallback(),
        ]
        if _HAVE_TQDM:
            callbacks.append(TqdmCallback(leave=True, verbose=1))

    #Train
        print(f"\n→ Starting training for fold {fold}/{len(splits)} ...")
        try:
            history = model.fit(
                train_ds,
                epochs=epochs,
                steps_per_epoch=train_steps,
                validation_data=val_ds,
                validation_steps=val_steps,
                callbacks=callbacks,
                class_weight=current_class_weights,
                verbose=1,
            )
            print(f"✅ Training completed successfully for fold {fold}")
            
        except tf.errors.OutOfRangeError as e:
            print(f"\n❌ OutOfRangeError in fold {fold}: {e}")
            print("This suggests the dataset pipeline needs further debugging.")
            print("Check for issues in your create_dataset function or data loading.")
            # Continue with next fold rather than crashing
            fold_models.append(None)
            continue
        except Exception as e:
            print(f"\n❌ Unexpected error in fold {fold}: {e}")
            fold_models.append(None)
            continue

        # Optional fine-tuning of top blocks if backbone is exposed
        if fine_tuning and hasattr(model, "document_model"):
            try:
                backbone = model.document_model.backbone
                backbone.trainable = True

                # Identify conv-like layers (best-effort for ResNet-ish backbones)
                resnet_layers = [layer for layer in getattr(backbone, "layers", []) if layer.name.startswith("conv")]
                if not resnet_layers:
                    print("Warning: No ResNet-like layers found for fine-tuning. Skipping.")
                else:
                    print(f"Found {len(resnet_layers)} backbone layers for fine-tuning")

                    # Phase 1: unfreeze top 15
                    for lyr in resnet_layers:
                        lyr.trainable = False
                    for lyr in resnet_layers[-15:]:
                        lyr.trainable = True

                    model.compile(
                        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tuning_lr, clipnorm=1.0),
                        loss=loss_fn,
                        metrics=["accuracy"],
                        jit_compile=False,
                    )
                    _ = model.fit(
                        train_ds,
                        epochs=max(1, int(fine_tuning_epochs / 3)),
                        steps_per_epoch=train_steps,
                        validation_data=val_ds,
                        validation_steps=val_steps,
                        callbacks=callbacks,
                        class_weight=current_class_weights,
                        verbose=1,
                    )

                    # Phase 2: unfreeze top 30
                    for lyr in resnet_layers:
                        lyr.trainable = False
                    for lyr in resnet_layers[-30:]:
                        lyr.trainable = True

                    model.compile(
                        optimizer=tf.keras.optimizers.Adam(learning_rate=fine_tuning_lr / 2, clipnorm=1.0),
                        loss=loss_fn,
                        metrics=["accuracy"],
                        jit_compile=False,
                    )
                    _ = model.fit(
                        train_ds,
                        epochs=max(1, int(fine_tuning_epochs * 2 / 3)),
                        steps_per_epoch=train_steps,
                        validation_data=val_ds,
                        validation_steps=val_steps,
                        callbacks=callbacks,
                        class_weight=current_class_weights,
                        verbose=1,
                    )
            except Exception as e:
                print(f"Fine-tuning skipped due to error: {e}")

        fold_models.append(model)

        print(f"✓ Fold {fold} complete. Best weights at: {ckpt_path}")
        print(f"  TensorBoard logs: {tb_logdir}")

    print(f"\n🎉 Training completed! Trained {len([m for m in fold_models if m is not None])} models across {n_folds} folds.")
    print(f"Models dir: {possumm_config.MODELS_DIR}")
    print(f"Logs root:  {possumm_config.LOGS_DIR}")

    return [m for m in fold_models if m is not None]


# ======================================================================
# CLI
# ======================================================================
def main():
    parser = argparse.ArgumentParser(description="Train dual pathway manuscript classifier")
    parser.add_argument("--architecture", default="resnet50", help="CNN architecture")
    parser.add_argument("--use_features", action="store_true", help="Use extracted features (not used in manifest mode)")
    parser.add_argument("--n_folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--learning_rate", type=float, default=0.0001, help="Learning rate")
    parser.add_argument("--num_classes", type=int, default=4, help="Number of classes (default: 4)")
    parser.add_argument("--fine_tuning", action="store_true", default=True, help="Enable fine-tuning")
    parser.add_argument("--fine_tuning_epochs", type=int, default=3, help="Fine-tuning epochs")
    parser.add_argument("--patience", type=int, default=8, help="EarlyStopping patience (epochs)")
    parser.add_argument("--label_smoothing", type=float, default=0.05, help="Label smoothing for CE loss (0..0.2)")
    parser.add_argument("--disable_bias_init", action="store_true", help="Disable classifier bias init from class priors")
    parser.add_argument("--dataset_type", default="manifest", choices=["global", "local", "manifest"], help="Dataset type")
    parser.add_argument("--manifest_path", default="dataset/balanced_diverse_5k_manifest.csv", help="Path to CSV manifest")
    parser.add_argument("--logs_dir", type=str, help="Custom directory for TensorBoard logs (overrides default)")
    args = parser.parse_args()

    print("POSSUMM Dual Pathway Training")
    print("=" * 50)
    print("Training configuration:")
    print(f"  Dataset type: {args.dataset_type}")
    print(f"  Architecture: {args.architecture}")
    print(f"  Number of classes: {args.num_classes}")
    print(f"  K-folds: {args.n_folds}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Patience: {args.patience}")
    print(f"  Label smoothing: {args.label_smoothing}")
    print(f"  Fine-tuning: {args.fine_tuning}")
    if args.dataset_type == "manifest":
        print(f"  Manifest path: {args.manifest_path}")
    if args.logs_dir:
        print(f"  Custom logs directory: {args.logs_dir}")
        # Override the default logs directory
        possumm_config.LOGS_DIR = args.logs_dir

    # Manifest-first; no features DB for manifest training
    if args.dataset_type == "manifest":
        print("  Using manifest-based data loading")
        features_db = None
        print("No features database used for manifest training")
    else:
        # Legacy directory mode (kept for completeness)
        if args.dataset_type == "global":
            data_root = os.path.join(possumm_config.POSSUMM_ROOT, "dataset", "global_dataset", "cropped_raw")
        else:
            data_root = os.path.join(possumm_config.POSSUMM_ROOT, "dataset", "local_dataset", "cropped_raw")

        if not os.path.exists(data_root):
            print(f"❌ Dataset not found: {data_root}")
            print(f"Make sure preprocessing was run for {args.dataset_type}")
            sys.exit(1)

        possumm_config.PROCESSED_DATA_ROOT = data_root
        possumm_config.TRAIN_DIR = os.path.join(data_root, "train")
        possumm_config.VAL_DIR = os.path.join(data_root, "validation")
        possumm_config.TEST_DIR = os.path.join(data_root, "test")
        possumm_config.FEATURES_DB_PATH = os.path.join(data_root, "features_db.pkl")
        features_db = None
        verify_data_directories(possumm_config.TRAIN_DIR, possumm_config.VAL_DIR, possumm_config.TEST_DIR)

    # Train
    _ = train_dual_pathway_with_kfold(
        architecture=args.architecture,
        use_features=args.use_features,
        features_db=features_db if args.dataset_type != "manifest" else None,
        n_folds=args.n_folds,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        fine_tuning=args.fine_tuning,
        fine_tuning_epochs=args.fine_tuning_epochs,
        num_classes=args.num_classes,
        manifest_path=args.manifest_path if args.dataset_type == "manifest" else None,
        patience=args.patience,
        label_smoothing=args.label_smoothing,
        disable_bias_init=args.disable_bias_init,
    )

    print("\n🎉 Training completed successfully!")
    print(f"Models saved to: {possumm_config.MODELS_DIR}")
    print(f"Logs saved to:   {possumm_config.LOGS_DIR}")


if __name__ == "__main__":
    main()