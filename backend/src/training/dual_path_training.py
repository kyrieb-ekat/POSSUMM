#!/usr/bin/env python3
"""
Dual Pathway Training Script

This script implements a dual-pathway architecture for manuscript classification,
combining CNN-based image analysis with extracted features and supporting
k-fold cross validation, visualization, and detailed metrics.
"""

import os
import time
import argparse
import pickle
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from datetime import datetime
from PIL import Image

# Disable the decompression bomb warning
Image.MAX_IMAGE_PIXELS = None

# Enable mixed precision
try:
    from tensorflow.keras import mixed_precision
    policy = mixed_precision.Policy('mixed_float16')
    mixed_precision.set_global_policy(policy)
    print("Mixed precision enabled")
except:
    print("Mixed precision not available")

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
from sklearn.model_selection import KFold
from sklearn.manifold import TSNE

# Import from your project modules
from models.dual_pathway import create_dual_pathway_model
from training.dataset import create_dataset, verify_data_directories
from utils.memory_monitor import MemoryMonitor, optimize_batch_size, get_available_memory
from utils.gpu_utils import get_available_gpus, configure_gpu_memory_growth, print_gpu_info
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

# Example model creation (to be replaced later in script with training logic)
# model = create_dual_pathway_model(...)
# model.save(model_path)  # Save the trained model


def create_dual_pathway_dataset(
    image_dir: str,
    features_db: Optional[Dict[str, Any]],
    augmentation_config: Optional[Dict[str, Any]] = None,
    is_training: bool = True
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
        'rescale': 1./255,
        'rotation_range': 20,
        'width_shift_range': 0.2,
        'height_shift_range': 0.2,
        'horizontal_flip': True,
        'zoom_range': 0.2,
        'shear_range': 0.2,
        'fill_mode': 'nearest'
    }
    
    aug_config = augmentation_config or default_aug if is_training else {'rescale': 1./255}
    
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
    checkpoints = sorted(Path(model_dir).glob('*.keras'))
    if checkpoints:
        latest = checkpoints[-1]
        return str(latest)
    return None

class PerformanceCallback(tf.keras.callbacks.Callback):
    """Callback to monitor training performance metrics."""
    def on_epoch_end(self, epoch, logs={}):
        if epoch % 5 == 0:  # Log every 5 epochs
            # Log memory usage
            memory_usage = tf.config.experimental.get_memory_info()
            print(f"\nMemory usage: {memory_usage}")
            
            # Log current learning rate
            if hasattr(self.model.optimizer, 'learning_rate'):
                lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
                print(f"Current learning rate: {lr:.2e}")

class ClassMetricsCallback(tf.keras.callbacks.Callback):
    """Callback to monitor per-class metrics."""
    def __init__(self, validation_data, class_names=None):
        super().__init__()
        self.validation_data = validation_data
        self.class_names = class_names or [f"Class {i}" for i in range(5)]
        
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
                    print(f"  {self.class_names[class_id]} accuracy: {class_acc:.4f} ({len(class_indices)} samples)")

[Previous functions remain unchanged: visualize_dual_pathway_features, evaluate_dual_pathway_model]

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
    custom_batch_size: Optional[int] = None
) -> List[tf.keras.Model]:
    """
    Train dual pathway model using k-fold cross validation.
    
    Args:
        [Previous args remain unchanged]
    
    Returns:
        List of trained models for each fold
    """
    # Set up batch size
    if custom_batch_size:
        batch_size = custom_batch_size
    else:
        available_memory = get_available_memory()
        batch_size = optimize_batch_size(available_memory, config.IMAGE_SIZE)
    
    print(f"Using batch size: {batch_size}")
    
    # Create datasets
    train_dataset, train_size = create_dual_pathway_dataset(
        config.TRAIN_DIR, features_db, is_training=True)
    
  # Measure dataset performance
    try:
        pipeline_time = measure_dataset_performance(train_dataset)
        if pipeline_time > 0:
            print(f"Data pipeline throughput: {100/pipeline_time:.2f} batches/second")
        else:
            print("Could not measure data pipeline performance")
    except Exception as e:
        print(f"Error measuring dataset performance: {e}")
    
    # Set up KFold
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    # Lists to store results
    fold_models = []
    fold_metrics = []
    
    # Calculate class weights
    # Class counts [St. Gall, Hispanic, Beneventan, Square, Ambiguous]
    class_counts = [986, 432, 385, 394, 295]  
    total = sum(class_counts)
    class_weights = {i: total/(len(class_counts)*count) for i, count in enumerate(class_counts)}
    print("Using class weights:", class_weights)
    
    # Set up learning rate schedule with warmup
    warmup_epochs = 5
    warmup_steps = int(train_size/batch_size) * warmup_epochs
    
    def create_lr_schedule(initial_lr):
        warmup_schedule = tf.keras.optimizers.schedules.PiecewiseConstantDecay(
            boundaries=[warmup_steps],
            values=[initial_lr * 0.1, initial_lr]
        )
        
        decay_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            initial_lr,
            decay_steps=int(train_size/batch_size) * 5,  # Decay every 5 epochs
            decay_rate=0.9,
            staircase=True
        )
        
        def lr_schedule(step):
            if step < warmup_steps:
                return warmup_schedule(step)
            return decay_schedule(step - warmup_steps)
            
        return lr_schedule
    
    # Training loop for each fold
    initial_learning_rate = learning_rate
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(range(train_size))):
        print(f"\nTraining fold {fold+1}/{n_folds}")
        
        # Adjust learning rate based on previous fold performance
        if fold > 0:
            prev_val_loss = fold_metrics[-1]['test_loss']
            if prev_val_loss > np.mean([m['test_loss'] for m in fold_metrics[:-1]]):
                initial_learning_rate *= 0.8
                print(f"Reducing learning rate to {initial_learning_rate}")
        
        # Create fold-specific datasets
        train_fold = train_dataset.take(train_idx)
        val_fold = train_dataset.take(val_idx)
        
        # Create and compile model
        model = create_dual_pathway_model(
            architecture=architecture,
            use_features=use_features,
            num_features=6
        )
        
        # Check for existing checkpoint
        model_dir = os.path.join(config.MODELS_DIR, 'dual_pathway')
        os.makedirs(model_dir, exist_ok=True)
        checkpoint_path = load_latest_checkpoint(model_dir)
        if checkpoint_path:
            print(f"Resuming from checkpoint: {checkpoint_path}")
            model.load_weights(checkpoint_path)
        
        # Set up callbacks
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                verbose=1,
                restore_best_weights=True,
                min_delta=0.001
            ),
            ModelCheckpoint(
                os.path.join(model_dir, f'model_fold{fold+1}_{timestamp}.keras'),
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=True,
                verbose=1,
                mode='min',
                save_freq='epoch'
            ),
            TensorBoard(
                log_dir=os.path.join(config.LOGS_DIR, f'fold{fold+1}_{timestamp}'),
                histogram_freq=1
            ),
            MemoryMonitor(print_interval=1),
            ClassMetricsCallback(
                val_fold,
                class_names=["St. Gall", "Hispanic", "Beneventan", "Square", "Ambiguous"]
            ),
            PerformanceCallback()
        ]
        
        # Initial training phase
        lr_schedule = create_lr_schedule(initial_learning_rate)
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=lr_schedule,
                clipnorm=1.0  # Add gradient clipping
            ),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"\nStarting initial training phase for fold {fold+1}...")
        history = model.fit(
            train_fold,
            epochs=epochs,
            validation_data=val_fold,
            callbacks=callbacks,
            class_weight=class_weights,
            validation_freq=2  # Validate every 2 epochs
        )
        
        # Progressive fine-tuning
        if fine_tuning:
            base_model = model.get_layer(architecture)
            
            # Phase 1: Top block
            print(f"\nStarting fine-tuning phase 1 for fold {fold+1}...")
            base_model.trainable = True
            
            trainable_layers = 15 if architecture == 'resnet50' else 4
            for layer in base_model.layers[:-trainable_layers]:
                layer.trainable = False
            
            model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=fine_tuning_lr,
                    clipnorm=1.0
                ),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            ft_history1 = model.fit(
                train_fold,
                epochs=int(fine_tuning_epochs/3),
                validation_data=val_fold,
                callbacks=callbacks,
                class_weight=class_weights,
                validation_freq=2
            )
            
            # Phase 2: More layers
            print(f"\nStarting fine-tuning phase 2 for fold {fold+1}...")
            
            trainable_layers = 30 if architecture == 'resnet50' else 8
            for layer in base_model.layers[:-trainable_layers]:
                layer.trainable = False
            
            model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=fine_tuning_lr/2,
                    clipnorm=1.0
                ),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            ft_history2 = model.fit(
                train_fold,
                epochs=int(fine_tuning_epochs*2/3),
                validation_data=val_fold,
                callbacks=callbacks,
                class_weight=class_weights,
                validation_freq=2
            )
        
        # Evaluate and visualize
        val_metrics = evaluate_dual_pathway_model(model, val_fold, features_db)
        fold_metrics.append(val_metrics)
        fold_models.append(model)
        visualize_dual_pathway_features(model, val_fold)
    
    # Print average metrics
    avg_acc = np.mean([m['test_accuracy'] for m in fold_metrics])
    std_acc = np.std([m['test_accuracy'] for m in fold_metrics])
    print(f"\nAverage accuracy across folds: {avg_acc:.4f} ± {std_acc:.4f}")
    
    return fold_models

[Main function remains unchanged]

if __name__ == "__main__":
    main()