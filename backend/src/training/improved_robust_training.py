#!/usr/bin/env python3
"""
Improved Robust Training Script for POSSUMM
Uses StratifiedKFold and handles rebalanced data properly.

Key differences from robust_training.py:
✅ StratifiedKFold instead of GroupKFold
✅ Validates rebalanced data before training
✅ Enhanced monitoring with better callbacks
✅ Moderate class weights (capped at 2x)
✅ Improved error detection for training issues
✅ Better fold validation to ensure all classes represented


"""

import argparse
import os
import pickle
import time
import warnings
from datetime import datetime
from pathlib import Path
from datetime import datetime

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold

# Import your modules
import backend.src.training.possumm_config as possumm_config
from dataset import create_dataset
from gpu_utils import configure_gpu_memory_growth, get_available_gpus, print_gpu_info
from memory_monitor import MemoryMonitor, optimize_batch_size, get_available_memory
from working_dual_pathway import create_dual_pathway_model

# Configure GPU properly at startup
print("🔧 Configuring GPU setup...")
gpus = get_available_gpus()
if gpus:
    configure_gpu_memory_growth(gpus)
    print(f"✅ Configured {len(gpus)} GPU(s)")
else:
    print("⚠️ No GPUs found, using CPU")

print_gpu_info()

# Suppress excessive warnings
warnings.filterwarnings('ignore', category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'

class ImprovedTrainingCallback(tf.keras.callbacks.Callback):
    """Enhanced callback with better monitoring for rebalanced data."""
    
    def __init__(self, validation_data=None, class_names=None):
        super().__init__()
        self.validation_data = validation_data
        self.class_names = class_names or possumm_config.CLASS_NAMES
        self.epoch_times = []
        self.suspicious_patterns = []
        self.val_accuracies = []
        
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()
        
    def on_epoch_end(self, epoch, logs=None):
        epoch_time = time.time() - self.epoch_start_time
        self.epoch_times.append(epoch_time)
        
        val_accuracy = logs.get('val_accuracy', 0)
        self.val_accuracies.append(val_accuracy)
        
        # Log detailed metrics every 5 epochs
        if epoch % 5 == 0 or epoch < 3:
            self._log_detailed_metrics(epoch, logs, epoch_time)
            self._check_training_health(epoch, logs)
    
    def _log_detailed_metrics(self, epoch, logs, epoch_time):
        """Log detailed training metrics."""
        print(f"\n📊 Epoch {epoch} Detailed Metrics:")
        print(f"   Time: {epoch_time:.1f}s")
        print(f"   Loss: {logs.get('loss', 0):.4f}")
        print(f"   Accuracy: {logs.get('accuracy', 0):.4f}")
        print(f"   Val Loss: {logs.get('val_loss', 0):.4f}")
        print(f"   Val Accuracy: {logs.get('val_accuracy', 0):.4f}")
        
        # Learning rate
        try:
            lr = float(self.model.optimizer.learning_rate)
            print(f"   Learning Rate: {lr:.2e}")
        except:
            pass
        
        # GPU utilization
        try:
            if tf.config.list_physical_devices('GPU'):
                memory_info = tf.config.experimental.get_memory_info('GPU:0')
                gpu_usage = memory_info['current'] / (1024 * 1024)  # MB
                print(f"   GPU Memory: {gpu_usage:.1f} MB")
        except:
            print(f"   GPU Memory: Unable to check")
    
    def _check_training_health(self, epoch, logs):
        """Check for signs of problematic training."""
        loss = logs.get('loss', float('inf'))
        accuracy = logs.get('accuracy', 0)
        val_loss = logs.get('val_loss', float('inf'))
        val_accuracy = logs.get('val_accuracy', 0)
        
        # Check for overfitting
        if accuracy - val_accuracy > 0.2:
            print(f"   ⚠️ Overfitting detected: train acc {accuracy:.3f} vs val acc {val_accuracy:.3f}")
        
        # Check for learning stagnation
        if epoch >= 5:
            recent_val_acc = self.val_accuracies[-5:]
            if max(recent_val_acc) - min(recent_val_acc) < 0.01:
                print(f"   ⚠️ Learning stagnation: validation accuracy not improving")
        
        # Check for validation accuracy plateau
        if epoch >= 10:
            recent_improvement = self.val_accuracies[-1] - self.val_accuracies[-10]
            if recent_improvement < 0.01:
                print(f"   ⚠️ Validation plateau: minimal improvement in 10 epochs")
        
        # Check for reasonable training time
        if len(self.epoch_times) > 0:
            avg_time = np.mean(self.epoch_times[-3:])
            if avg_time < 5:  # Very fast epochs might indicate data issues
                print(f"   ⚠️ Suspiciously fast training: {avg_time:.1f}s/epoch")
    
    def on_train_end(self, logs=None):
        """Summary at end of training."""
        if self.val_accuracies:
            final_val_acc = self.val_accuracies[-1]
            best_val_acc = max(self.val_accuracies)
            print(f"\n📈 Training Summary:")
            print(f"   Final validation accuracy: {final_val_acc:.4f}")
            print(f"   Best validation accuracy: {best_val_acc:.4f}")
            print(f"   Average epoch time: {np.mean(self.epoch_times):.1f}s")

def validate_rebalanced_data():
    """Validate that data has been properly rebalanced."""
    print("🔍 Validating Rebalanced Data")
    print("=" * 50)
    
    # Check class distribution
    class_counts = {}
    manuscript_counts = {}
    
    def extract_manuscript_id(filename):
        """Extract manuscript ID from filename."""
        base_name = filename
        if '_aug' in base_name:
            base_name = base_name.split('_aug')[0]
        if '_rebalance_aug' in base_name:
            base_name = base_name.split('_rebalance_aug')[0]
        
        if '.jp2_' in base_name:
            return base_name.split('.jp2_')[0] + '.jp2'
        
        parts = base_name.replace('.jpg', '').split('_')
        if len(parts) >= 2 and '-' in parts[1]:
            return '_'.join(parts[:2])
        
        return parts[0] if parts else base_name
    
    # Count files and manuscripts per class
    for subset in ['train', 'validation', 'test']:
        subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
        if not os.path.exists(subset_dir):
            continue
            
        for class_name in possumm_config.CLASS_NAMES:
            class_dir = os.path.join(subset_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            
            files = [f for f in os.listdir(class_dir) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            if class_name not in class_counts:
                class_counts[class_name] = 0
                manuscript_counts[class_name] = set()
            
            class_counts[class_name] += len(files)
            
            for filename in files:
                manuscript_id = extract_manuscript_id(filename)
                manuscript_counts[class_name].add(manuscript_id)
    
    print("📊 Post-Rebalancing Distribution:")
    total_regions = sum(class_counts.values())
    min_regions = min(class_counts.values()) if class_counts else 0
    max_regions = max(class_counts.values()) if class_counts else 0
    
    for class_name in possumm_config.CLASS_NAMES:
        regions = class_counts.get(class_name, 0)
        manuscripts = len(manuscript_counts.get(class_name, set()))
        percentage = (regions / total_regions * 100) if total_regions > 0 else 0
        avg_regions = regions / manuscripts if manuscripts > 0 else 0
        
        print(f"   {class_name}: {regions} regions ({percentage:.1f}%), {manuscripts} manuscripts (avg: {avg_regions:.1f})")
    
    # Check balance
    if max_regions > 0:
        imbalance_ratio = max_regions / min_regions if min_regions > 0 else float('inf')
        print(f"\n📈 Balance Analysis:")
        print(f"   Imbalance ratio: {imbalance_ratio:.1f}:1")
        
        if imbalance_ratio <= 3:
            print(f"   ✅ Good balance achieved")
        elif imbalance_ratio <= 5:
            print(f"   ⚠️ Moderate imbalance - acceptable for training")
        else:
            print(f"   ❌ Still severe imbalance - may need more rebalancing")
    
    # Check augmented samples
    augmented_counts = {}
    for class_name in possumm_config.CLASS_NAMES:
        augmented_counts[class_name] = 0
        
        for subset in ['train', 'validation', 'test']:
            subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
            class_dir = os.path.join(subset_dir, class_name)
            
            if os.path.exists(class_dir):
                augmented_files = [f for f in os.listdir(class_dir) 
                                 if 'aug' in f and f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                augmented_counts[class_name] += len(augmented_files)
    
    print(f"\n🎨 Augmentation Summary:")
    for class_name, count in augmented_counts.items():
        original_count = class_counts.get(class_name, 0) - count
        aug_ratio = count / original_count if original_count > 0 else 0
        print(f"   {class_name}: {count} augmented ({aug_ratio:.1f}x original)")
    
    return imbalance_ratio <= 5 if max_regions > 0 else True

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues, xticks_rotation=45)
    plt.title("Validation Confusion Matrix")
    plt.tight_layout()
    plt.show()


def improved_train_fold(fold_idx, train_indices, val_indices, all_image_paths, all_labels, all_features, features_db):
    """Train a single fold with improved monitoring and validation."""
    print(f"\n{'='*60}")
    print(f"Training Fold {fold_idx + 1}")
    print(f"{'='*60}")
    
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Create fold datasets
    fold_train_paths = [all_image_paths[i] for i in train_indices]
    fold_train_labels = [all_labels[i] for i in train_indices]
    fold_train_features = [all_features[i] for i in train_indices] if all_features is not None else None
    
    fold_val_paths = [all_image_paths[i] for i in val_indices]
    fold_val_labels = [all_labels[i] for i in val_indices]
    fold_val_features = [all_features[i] for i in val_indices] if all_features is not None else None
    
    print(f"📊 Fold {fold_idx + 1} Data Distribution:")
    print(f"   Training samples: {len(fold_train_paths)}")
    print(f"   Validation samples: {len(fold_val_paths)}")
    
    # Detailed class distribution analysis
    from collections import Counter
    train_class_dist = Counter(fold_train_labels)
    val_class_dist = Counter(fold_val_labels)
    
    print("   Training class distribution:")
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = train_class_dist.get(class_idx, 0)
        percentage = (count / len(fold_train_labels)) * 100 if fold_train_labels else 0
        class_name = possumm_config.CLASS_NAMES[class_idx]
        print(f"      {class_name}: {count} ({percentage:.1f}%)")
    
    print("   Validation class distribution:")
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = val_class_dist.get(class_idx, 0)
        percentage = (count / len(fold_val_labels)) * 100 if fold_val_labels else 0
        class_name = possumm_config.CLASS_NAMES[class_idx]
        print(f"      {class_name}: {count} ({percentage:.1f}%)")
    
    # Check fold balance
    train_min = min(train_class_dist.values()) if train_class_dist else 1
    train_max = max(train_class_dist.values()) if train_class_dist else 1
    fold_imbalance = train_max / train_min if train_min > 0 else 1
    
    if fold_imbalance > 3:
        print(f"   ⚠️ Fold imbalance: {fold_imbalance:.1f}:1 - this may affect training")
    else:
        print(f"   ✅ Good fold balance: {fold_imbalance:.1f}:1")
    
    # Create datasets
    train_dataset, train_size = create_dataset(
        source_data=(fold_train_paths, fold_train_labels, fold_train_features),
        features_db=features_db,
        batch_size=possumm_config.BATCH_SIZE,
        is_training=True,
        use_features=True,
        num_features=possumm_config.EXPECTED_FEATURE_DIM
    )
    
    val_dataset, val_size = create_dataset(
        source_data=(fold_val_paths, fold_val_labels, fold_val_features),
        features_db=features_db,
        batch_size=possumm_config.BATCH_SIZE,
        is_training=False,
        use_features=True,
        num_features=possumm_config.EXPECTED_FEATURE_DIM
    )
    
    if train_size == 0 or val_size == 0:
        print(f"❌ Fold {fold_idx + 1} has no data, skipping")
        return None
    
    # Calculate steps
    train_steps = max(1, train_size // possumm_config.BATCH_SIZE)
    val_steps = max(1, val_size // possumm_config.BATCH_SIZE)
    
    print(f"   Training steps per epoch: {train_steps}")
    print(f"   Validation steps per epoch: {val_steps}")
    
    # Create model
    model = create_dual_pathway_model(
        architecture="resnet50",
        use_features=True,
        num_features=possumm_config.EXPECTED_FEATURE_DIM,
        num_classes=possumm_config.NUM_CLASSES,
        input_shape=possumm_config.IMAGE_SIZE + (3,)
    )
    
    # Calculate balanced class weights (less aggressive than before)
    max_count = max(train_class_dist.values()) if train_class_dist else 1
    class_weights = {}
    
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = train_class_dist.get(class_idx, 1)
        # Use moderate weighting - cap at 2x instead of extreme weights
        weight = min(2.0, np.sqrt(max_count / count))
        class_weights[class_idx] = weight
        class_name = possumm_config.CLASS_NAMES[class_idx]
        print(f"      {class_name} weight: {weight:.3f} (count: {count})")
    
    # Compile model with improved optimizer settings
    import tensorflow as tf

    # Estimate steps per epoch if not already defined
    steps_per_epoch = max(1, train_size // possumm_config.BATCH_SIZE) # adjust to your actual var

    clr_schedule = tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=1e-3,            # max learning rate
        first_decay_steps=steps_per_epoch * 2,  # restart every 2 epochs
        t_mul=2.0,                             # optional: double the cycle length each time
        m_mul=1.0,
        alpha=1e-5 / 1e-3                      # min LR = 1e-5
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=clr_schedule,
            clipnorm=1.0,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8
        ),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Define LR callback first
    lr_callback = tf.keras.callbacks.LearningRateScheduler(
        lambda epoch: float(clr_schedule(epoch * steps_per_epoch))
    )


    # Then build your callback list
    callbacks = [
        lr_callback,  # Ensure lr_callback is included here
        ImprovedTrainingCallback(
            validation_data=val_dataset,
            class_names=possumm_config.CLASS_NAMES
        ),
        
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(possumm_config.MODELS_DIR, f"fold{fold_idx + 1}_{timestamp}_epoch{{epoch:02d}}.weights.h5"),
            save_weights_only=True,
            save_best_only=True,
            monitor='val_accuracy',
            mode='max',
            verbose=1
        ),
        
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=possumm_config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
            min_delta=0.001
        ),
        
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=possumm_config.REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1,
            cooldown=2
        ),
        
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(possumm_config.LOGS_DIR, f"fold{fold_idx + 1}_{timestamp}"),
            histogram_freq=5,
            write_graph=True,
            write_images=False
        ),
    
        
        MemoryMonitor(print_interval=10)
    ]

    # Train model
    print(f"\n🏋️ Starting training for fold {fold_idx + 1}...")
    print(f"   Class weights: {class_weights}")
    print(f"   Epochs: {possumm_config.EPOCHS}")
    print(f"   Learning rate: {possumm_config.LEARNING_RATE}")
    
    start_time = time.time()
    
    history = model.fit(
        train_dataset,
        epochs=possumm_config.EPOCHS,
        steps_per_epoch=train_steps,
        validation_data=val_dataset,
        callbacks=[callbacks],  # Combine callbacks and lr_callback properly
        class_weight=class_weights,
        verbose=1
    )
    training_time = time.time() - start_time
    
    # Evaluate final performance
    print(f"\n📊 Fold {fold_idx + 1} Training Complete:")
    print(f"   Training time: {training_time:.1f} seconds ({training_time/60:.1f} minutes)")
    print(f"   Epochs completed: {len(history.history['loss'])}")
    
    # Get final metrics
    final_metrics = {
        'fold': fold_idx + 1,
        'training_time': training_time,
        'epochs_completed': len(history.history['loss']),
        'final_train_loss': history.history['loss'][-1],
        'final_train_accuracy': history.history['accuracy'][-1],
        'final_val_loss': history.history['val_loss'][-1],
        'final_val_accuracy': history.history['val_accuracy'][-1],
        'best_val_accuracy': max(history.history['val_accuracy']),
        'class_weights': class_weights,
        'train_samples': train_size,
        'val_samples': val_size,
        'fold_imbalance': fold_imbalance,
        'train_class_distribution': dict(train_class_dist),
        'val_class_distribution': dict(val_class_dist)
    }
    
    print(f"   Final training accuracy: {final_metrics['final_train_accuracy']:.4f}")
    print(f"   Final validation accuracy: {final_metrics['final_val_accuracy']:.4f}")
    print(f"   Best validation accuracy: {final_metrics['best_val_accuracy']:.4f}")
    
    # Check for potential issues
    train_val_gap = final_metrics['final_train_accuracy'] - final_metrics['final_val_accuracy']
    if train_val_gap > 0.15:
        print(f"   ⚠️ Large train/val gap: {train_val_gap:.3f} - possible overfitting")
    
    # Save final model
    final_model_path = os.path.join(possumm_config.MODELS_DIR, f"final_model_fold{fold_idx + 1}_{timestamp}.weights.h5")
    model.save_weights(final_model_path)
    print(f"   Model saved: {final_model_path}")
    
    return model, final_metrics, history

def improved_kfold_training(
    architecture="resnet50",
    use_features=True,
    n_folds=5,
    epochs=50,
    learning_rate=0.0001
):
    """Main K-fold training function with improved handling of rebalanced data."""
    
    print("🚀 Starting Improved K-Fold Training on Rebalanced Data")
    print("=" * 70)
    
    # Validate rebalanced data first
    if not validate_rebalanced_data():
        print("❌ Data validation failed - consider running rebalancing first")
        return None, None
    
    # Update config
    possumm_config.EPOCHS = epochs
    possumm_config.LEARNING_RATE = learning_rate
    
    # Load features database
    features_db = None
    if os.path.exists(possumm_config.FEATURES_DB_PATH):
        with open(possumm_config.FEATURES_DB_PATH, 'rb') as f:
            features_db = pickle.load(f)
        print(f"✅ Loaded features database: {len(features_db)} samples")
    else:
        print(f"⚠️ No features database found at {possumm_config.FEATURES_DB_PATH}")
    
    # Load all training data
    print("📊 Loading training data...")
    
    try:
        all_image_paths, all_labels, all_features, total_samples = create_dataset(
            source_data=possumm_config.TRAIN_DIR,
            features_db=features_db,
            use_features=use_features,
            num_features=possumm_config.EXPECTED_FEATURE_DIM,
            return_raw_data_metadata=True
        )
        
        print(f"✅ Loaded {total_samples} training samples")
        
        if total_samples == 0:
            print("❌ No training data found!")
            return None, None
            
    except Exception as e:
        print(f"❌ Error loading training data: {e}")
        return None, None
    
    # Print data distribution
    from collections import Counter
    class_distribution = Counter(all_labels)
    print(f"\n📊 Overall Training Data Distribution:")
    total_samples = len(all_labels)
    
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = class_distribution.get(class_idx, 0)
        percentage = (count / total_samples) * 100 if total_samples > 0 else 0
        class_name = possumm_config.CLASS_NAMES[class_idx]
        print(f"   {class_name}: {count} ({percentage:.1f}%)")
    
    # Setup StratifiedKFold (better for rebalanced data)
    print(f"\n🔀 Setting up {n_folds}-fold Stratified cross validation...")
    print("   Using StratifiedKFold for balanced class distribution per fold")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    splits = list(skf.split(all_image_paths, all_labels))
    
    # Validate splits
    print(f"   Validating fold splits...")
    for fold_idx, (train_indices, val_indices) in enumerate(splits):
        fold_train_labels = [all_labels[i] for i in train_indices]
        fold_val_labels = [all_labels[i] for i in val_indices]
        
        train_dist = Counter(fold_train_labels)
        val_dist = Counter(fold_val_labels)
        
        print(f"   Fold {fold_idx + 1}: Train {len(train_indices)}, Val {len(val_indices)}")
        
        # Check if all classes are represented
        missing_train_classes = [i for i in range(possumm_config.NUM_CLASSES) if train_dist.get(i, 0) == 0]
        missing_val_classes = [i for i in range(possumm_config.NUM_CLASSES) if val_dist.get(i, 0) == 0]
        
        if missing_train_classes:
            print(f"      ⚠️ Missing training classes: {missing_train_classes}")
        if missing_val_classes:
            print(f"      ⚠️ Missing validation classes: {missing_val_classes}")
    
    # Train each fold
    fold_results = []
    all_models = []
    
    for fold_idx, (train_indices, val_indices) in enumerate(splits):
        try:
            model, metrics, history = improved_train_fold(
                fold_idx, train_indices, val_indices,
                all_image_paths, all_labels, all_features, features_db
            )
            
            if model is not None:
                fold_results.append(metrics)
                all_models.append(model)
            else:
                print(f"⚠️ Fold {fold_idx + 1} failed")
                
        except Exception as e:
            print(f"❌ Error in fold {fold_idx + 1}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Summary of all folds
    if fold_results:
        print(f"\n🎉 Training Complete! Results Summary:")
        print("=" * 70)
        
        val_accuracies = [r['final_val_accuracy'] for r in fold_results]
        best_val_accuracies = [r['best_val_accuracy'] for r in fold_results]
        training_times = [r['training_time'] for r in fold_results]
        
        print(f"📊 Cross-Validation Results:")
        print(f"   Folds completed: {len(fold_results)}/{n_folds}")
        print(f"   Average final validation accuracy: {np.mean(val_accuracies):.4f} ± {np.std(val_accuracies):.4f}")
        print(f"   Average best validation accuracy: {np.mean(best_val_accuracies):.4f} ± {np.std(best_val_accuracies):.4f}")
        print(f"   Average training time: {np.mean(training_times):.1f}s ({np.mean(training_times)/60:.1f}min)")
        print(f"   Total training time: {sum(training_times)/60:.1f} minutes")
        
        # Individual fold results
        print(f"\n📋 Individual Fold Results:")
        for result in fold_results:
            train_val_gap = result['final_train_accuracy'] - result['final_val_accuracy']
            print(f"   Fold {result['fold']}: Val Acc {result['final_val_accuracy']:.4f} "
                  f"(Best: {result['best_val_accuracy']:.4f}) "
                  f"Gap: {train_val_gap:.3f} "
                  f"Time: {result['training_time']/60:.1f}min")
        
        # Quality analysis
        print(f"\n🔍 Training Quality Analysis:")
        
        # Check consistency across folds
        val_acc_std = np.std(val_accuracies)
        if val_acc_std < 0.05:
            print(f"   ✅ Consistent performance across folds (std: {val_acc_std:.3f})")
        elif val_acc_std < 0.10:
            print(f"   ⚠️ Moderate variation across folds (std: {val_acc_std:.3f})")
        else:
            print(f"   ❌ High variation across folds (std: {val_acc_std:.3f}) - check data quality")
        
        # Check for overfitting
        avg_train_val_gap = np.mean([r['final_train_accuracy'] - r['final_val_accuracy'] for r in fold_results])
        if avg_train_val_gap < 0.10:
            print(f"   ✅ Good generalization (avg train/val gap: {avg_train_val_gap:.3f})")
        elif avg_train_val_gap < 0.20:
            print(f"   ⚠️ Moderate overfitting (avg train/val gap: {avg_train_val_gap:.3f})")
        else:
            print(f"   ❌ Significant overfitting (avg train/val gap: {avg_train_val_gap:.3f})")
        
        # Save summary
        summary_path = os.path.join(possumm_config.OUTPUT_DIR, f"improved_training_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        import json
        with open(summary_path, 'w') as f:
            json.dump({
                'config': {
                    'dataset_type': possumm_config.DATASET_TYPE,
                    'architecture': architecture,
                    'epochs': epochs,
                    'learning_rate': learning_rate,
                    'n_folds': n_folds,
                    'batch_size': possumm_config.BATCH_SIZE,
                    'cross_validation': 'StratifiedKFold',
                    'rebalanced_data': True
                },
                'results': fold_results,
                'summary_stats': {
                    'mean_val_accuracy': float(np.mean(val_accuracies)),
                    'std_val_accuracy': float(np.std(val_accuracies)),
                    'mean_best_val_accuracy': float(np.mean(best_val_accuracies)),
                    'mean_train_val_gap': float(avg_train_val_gap),
                    'total_training_time_minutes': float(sum(training_times)/60)
                }
            }, f, indent=2, default=str)
        
        print(f"\n💾 Summary saved to: {summary_path}")
        
        return all_models, fold_results
    else:
        print("❌ No folds completed successfully!")
        return None, None

def visualize_misclassifications(images, y_true, y_pred, class_names, max_samples=25):
    misclassified_idxs = [i for i, (t, p) in enumerate(zip(y_true, y_pred)) if t != p]
    num_to_show = min(max_samples, len(misclassified_idxs))
    
    plt.figure(figsize=(12, 12))
    for i in range(num_to_show):
        idx = misclassified_idxs[i]
        plt.subplot(5, 5, i + 1)
        plt.imshow(images[idx])  # images as np.array or PIL.Image
        plt.title(f"True: {class_names[y_true[idx]]}\nPred: {class_names[y_pred[idx]]}", fontsize=8)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

# Optional: print a few learning rates for inspection
#for step in range(0, steps_per_epoch * 10, steps_per_epoch):
#    print(f"Step {step}: LR = {clr_schedule(step).numpy():.6f}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Improved POSSUMM Training with Rebalanced Data")
    
    parser.add_argument('--architecture', default='resnet50', help='CNN architecture')
    parser.add_argument('--use_features', action='store_true', default=True, help='Use extracted features')
    parser.add_argument('--n_folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--dataset_type', choices=['global', 'local'], help='Override dataset type')
    parser.add_argument('--quick_test', action='store_true', help='Quick test with reduced epochs/folds')
    parser.add_argument('--validate_only', action='store_true', help='Only validate rebalanced data')
    
    args = parser.parse_args()
    
    # Override config if specified
    if args.dataset_type:
        possumm_config.configure_for_dataset_type(args.dataset_type)
    
    if args.batch_size:
        possumm_config.BATCH_SIZE = args.batch_size
    
    if args.quick_test:
        args.epochs = 5
        args.n_folds = 2
        print("🧪 Quick test mode: 5 epochs, 2 folds")
    
    if args.validate_only:
        print("🔍 Validation only mode")
        if validate_rebalanced_data():
            print("✅ Data validation passed")
            return 0
        else:
            print("❌ Data validation failed")
            return 1
    
    print("🎯 POSSUMM Improved Training with Rebalanced Data")
    print("=" * 70)
    print(f"Dataset: {possumm_config.DATASET_TYPE}")
    print(f"Architecture: {args.architecture}")
    print(f"Epochs: {args.epochs}")
    print(f"Folds: {args.n_folds}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Batch size: {possumm_config.BATCH_SIZE}")
    print(f"Expected features: {possumm_config.EXPECTED_FEATURE_DIM}")
    print(f"Cross-validation: StratifiedKFold")
    
    # Run training
    models, results = improved_kfold_training(
        architecture=args.architecture,
        use_features=args.use_features,
        n_folds=args.n_folds,
        epochs=args.epochs,
        learning_rate=args.learning_rate
    )
    
    if results:
        print(f"\n🎉 Training completed successfully!")
        print(f"Next steps:")
        print(f"1. Review the training summary and individual fold results")
        print(f"2. Check for consistent performance across folds")
        print(f"3. Compare with previous training runs to see improvements")
        print(f"4. If satisfied, run full training with more epochs")
        return 0
    else:
        print(f"\n❌ Training failed! Check the logs above for details.")
        return 1

if __name__ == "__main__":
    exit(main())