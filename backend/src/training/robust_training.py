#!/usr/bin/env python3
"""
Robust Training Script for POSSUMM with Proper GPU Setup
Fixes common issues that cause artificial high accuracy and poor GPU utilization.
"""

import argparse
import os
import pickle
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, KFold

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

class RobustTrainingCallback(tf.keras.callbacks.Callback):
    """Enhanced callback for monitoring training health."""
    
    def __init__(self, validation_data=None):
        super().__init__()
        self.validation_data = validation_data
        self.epoch_times = []
        self.suspicious_patterns = []
        
    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start_time = time.time()
        
    def on_epoch_end(self, epoch, logs=None):
        epoch_time = time.time() - self.epoch_start_time
        self.epoch_times.append(epoch_time)
        
        # Log detailed metrics
        if epoch % 5 == 0:
            self._log_detailed_metrics(epoch, logs, epoch_time)
            self._check_suspicious_patterns(epoch, logs)
    
    def _log_detailed_metrics(self, epoch, logs, epoch_time):
        """Log detailed training metrics."""
        print(f"\n📊 Epoch {epoch} Detailed Metrics:")
        print(f"   Time: {epoch_time:.1f}s")
        print(f"   Loss: {logs.get('loss', 0):.4f}")
        print(f"   Accuracy: {logs.get('accuracy', 0):.4f}")
        print(f"   Val Loss: {logs.get('val_loss', 0):.4f}")
        print(f"   Val Accuracy: {logs.get('val_accuracy', 0):.4f}")
        
        # Check GPU utilization
        try:
            if tf.config.list_physical_devices('GPU'):
                memory_info = tf.config.experimental.get_memory_info('GPU:0')
                gpu_usage = memory_info['current'] / (1024 * 1024)  # MB
                print(f"   GPU Memory: {gpu_usage:.1f} MB")
        except:
            print(f"   GPU Memory: Unable to check")
    
    def _check_suspicious_patterns(self, epoch, logs):
        """Check for patterns that suggest problems."""
        loss = logs.get('loss', float('inf'))
        accuracy = logs.get('accuracy', 0)
        val_loss = logs.get('val_loss', float('inf'))
        val_accuracy = logs.get('val_accuracy', 0)
        
        # Pattern 1: Too fast convergence
        if epoch < 3 and accuracy > 0.8:
            self.suspicious_patterns.append(f"Epoch {epoch}: Suspiciously high accuracy ({accuracy:.3f}) too early")
        
        # Pattern 2: Perfect training accuracy
        if accuracy > 0.99:
            self.suspicious_patterns.append(f"Epoch {epoch}: Perfect training accuracy - possible overfitting")
        
        # Pattern 3: Very low loss
        if loss < 0.01:
            self.suspicious_patterns.append(f"Epoch {epoch}: Extremely low loss ({loss:.6f}) - check data")
        
        # Pattern 4: Validation much worse than training
        if accuracy - val_accuracy > 0.3:
            self.suspicious_patterns.append(f"Epoch {epoch}: Large train/val gap - possible overfitting")
        
        # Pattern 5: Too fast epochs
        if len(self.epoch_times) > 0:
            avg_time = np.mean(self.epoch_times[-5:])  # Last 5 epochs
            if avg_time < 10:  # Less than 10 seconds per epoch is suspicious for real data
                self.suspicious_patterns.append(f"Epoch {epoch}: Very fast training ({avg_time:.1f}s/epoch) - check dataset size")
    
    def on_train_end(self, logs=None):
        """Report any suspicious patterns found."""
        if self.suspicious_patterns:
            print(f"\n⚠️ Suspicious Training Patterns Detected:")
            for pattern in self.suspicious_patterns:
                print(f"   • {pattern}")
            print(f"\nRecommended actions:")
            print(f"   1. Check data integrity with data_integrity_check.py")
            print(f"   2. Verify you have enough training data")
            print(f"   3. Check for data leakage between train/val/test")
            print(f"   4. Consider reducing learning rate")

def setup_training_environment():
    """Set up proper training environment."""
    print("🔧 Setting up training environment...")
    
    # 1. Configure GPU memory growth
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ GPU memory growth enabled for {len(gpus)} GPU(s)")
        except RuntimeError as e:
            print(f"⚠️ GPU configuration error: {e}")
    
    # 2. Set TensorFlow logging
    tf.get_logger().setLevel('INFO')
    
    # 3. Enable mixed precision if available
    try:
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        print("✅ Mixed precision enabled")
    except:
        print("⚠️ Mixed precision not available")
    
    print("✅ Training environment ready")

def validate_training_setup():
    """Validate training setup before starting."""
    print("🔍 Validating training setup...")
    
    # Check config
    if not possumm_config.validate_config():
        print("❌ Configuration validation failed")
        return False
    
    # Check GPU availability for training
    if tf.config.list_physical_devices('GPU'):
        print("✅ GPU available for training")
    else:
        print("⚠️ No GPU available - training will be slow")
    
    # Test model creation
    try:
        test_model = create_dual_pathway_model(
            architecture="resnet50",
            use_features=True,
            num_features=possumm_config.EXPECTED_FEATURE_DIM,
            num_classes=possumm_config.NUM_CLASSES,
            input_shape=possumm_config.IMAGE_SIZE + (3,)
        )
        print(f"✅ Model creation successful: {test_model.count_params():,} parameters")
        del test_model  # Clean up
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False
    
    print("✅ Training setup validation passed")
    return True

def robust_train_fold(fold_idx, train_indices, val_indices, all_image_paths, all_labels, all_features, features_db):
    """Train a single fold with robust monitoring."""
    print(f"\n{'='*60}")
    print(f"Training Fold {fold_idx + 1}")
    print(f"{'='*60}")
    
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
    
    # Check class distribution
    from collections import Counter
    train_class_dist = Counter(fold_train_labels)
    val_class_dist = Counter(fold_val_labels)
    
    print("   Training class distribution:")
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = train_class_dist.get(class_idx, 0)
        percentage = (count / len(fold_train_labels)) * 100 if fold_train_labels else 0
        class_name = possumm_config.CLASS_NAMES[class_idx]
        print(f"      {class_name}: {count} ({percentage:.1f}%)")
    
    # Check for extreme class imbalance in this fold
    min_class_count = min(train_class_dist.values()) if train_class_dist else 1
    max_class_count = max(train_class_dist.values()) if train_class_dist else 1
    imbalance_ratio = max_class_count / min_class_count if min_class_count > 0 else 1
    
    if imbalance_ratio > 10:
        print(f"   ⚠️ WARNING: Extreme class imbalance in fold {fold_idx + 1}: {imbalance_ratio:.1f}:1 ratio")
        print(f"   📋 This may indicate problems with fold splitting strategy")
    
    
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
    
    # Calculate class weights for imbalanced data
    max_count = max(train_class_dist.values()) if train_class_dist else 1
    class_weights = {}
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = train_class_dist.get(class_idx, 1)
        # Use square root to moderate extreme weighting
        weight = min(2.0, np.sqrt(max_count / count))  # Cap at 2x max
        class_weights[class_idx] = weight
        class_name = possumm_config.CLASS_NAMES[class_idx]
        print(f"      {class_name} weight: {weight:.3f}")
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=possumm_config.LEARNING_RATE,
            clipnorm=1.0  # Gradient clipping for stability
        ),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    callbacks = [
        RobustTrainingCallback(validation_data=val_dataset),
        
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
            verbose=1
        ),
        
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=possumm_config.REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1
        ),
        
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(possumm_config.LOGS_DIR, f"fold{fold_idx + 1}_{timestamp}"),
            histogram_freq=1,
            write_graph=True,
            write_images=False
        ),
        
        MemoryMonitor(print_interval=5)
    ]
    
    # Train model
    print(f"\n🏋️ Starting training for fold {fold_idx + 1}...")
    print(f"   Using class weights: {class_weights}")
    
    start_time = time.time()
    
    history = model.fit(
        train_dataset,
        epochs=possumm_config.EPOCHS,
        steps_per_epoch=train_steps,
        validation_data=val_dataset,
        validation_steps=val_steps,
        callbacks=callbacks,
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
        'val_samples': val_size
    }
    
    print(f"   Final training accuracy: {final_metrics['final_train_accuracy']:.4f}")
    print(f"   Final validation accuracy: {final_metrics['final_val_accuracy']:.4f}")
    print(f"   Best validation accuracy: {final_metrics['best_val_accuracy']:.4f}")
    
    # Save final model
    final_model_path = os.path.join(possumm_config.MODELS_DIR, f"final_model_fold{fold_idx + 1}_{timestamp}.weights.h5")
    model.save_weights(final_model_path)
    print(f"   Model saved: {final_model_path}")
    
    return model, final_metrics, history

def robust_kfold_training(
    architecture="resnet50",
    use_features=True,
    n_folds=5,
    epochs=50,
    learning_rate=0.0001
):
    """Main K-fold training function with robust monitoring."""
    
    print("🚀 Starting Robust K-Fold Training")
    print("=" * 60)
    
    # Setup environment
    setup_training_environment()
    
    if not validate_training_setup():
        print("❌ Training setup validation failed")
        return None
    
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
            return None
            
    except Exception as e:
        print(f"❌ Error loading training data: {e}")
        return None
    
    # Print data distribution
    from collections import Counter
    class_distribution = Counter(all_labels)
    print(f"\n📊 Overall Data Distribution:")
    total_samples = len(all_labels)
    
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = class_distribution.get(class_idx, 0)
        percentage = (count / total_samples) * 100 if total_samples > 0 else 0
        class_name = possumm_config.CLASS_NAMES[class_idx]
        print(f"   {class_name}: {count} ({percentage:.1f}%)")
    
    # Check for minimum samples per class
    min_samples = min(class_distribution.values()) if class_distribution else 0
    if min_samples < possumm_config.MIN_SAMPLES_PER_CLASS:
        print(f"⚠️ Warning: Minimum class has only {min_samples} samples")
        print(f"   Recommended minimum: {possumm_config.MIN_SAMPLES_PER_CLASS}")
        print(f"   Consider collecting more data or reducing n_folds")
    
    # Setup K-fold cross validation
    print(f"\n🔀 Setting up {n_folds}-fold cross validation...")
    
    # Try to use StratifiedKFold if we can extract manuscript IDs
    def extract_manuscript_id(image_path):
        filename = os.path.basename(image_path)
        # Simple extraction - take first two parts separated by underscores
        parts = filename.split('_')
        return '_'.join(parts[:2]) if len(parts) > 1 else parts[0]
    
    try:
        manuscript_ids = [extract_manuscript_id(path) for path in all_image_paths]
        unique_manuscripts = set(manuscript_ids)
        
        if len(unique_manuscripts) >= n_folds:
            print(f"   Using StratifiedKFold with {len(unique_manuscripts)} manuscripts")
            kfold = StratifiedKFold(n_splits=n_folds)
            splits = list(kfold.split(all_image_paths, all_labels, groups=manuscript_ids))
        else:
            print(f"   Not enough manuscripts for StratifiedKFold, using regular KFold")
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            splits = list(kfold.split(all_image_paths, all_labels))
    except Exception as e:
        print(f"   StratifiedKFold failed, using regular KFold: {e}")
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        splits = list(kfold.split(all_image_paths, all_labels))
    
    # Train each fold
    fold_results = []
    all_models = []
    
    for fold_idx, (train_indices, val_indices) in enumerate(splits):
        try:
            model, metrics, history = robust_train_fold(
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
        print("=" * 60)
        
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
            print(f"   Fold {result['fold']}: Val Acc {result['final_val_accuracy']:.4f} "
                  f"(Best: {result['best_val_accuracy']:.4f}) "
                  f"Time: {result['training_time']/60:.1f}min")
        
        # Save summary
        summary_path = os.path.join(possumm_config.OUTPUT_DIR, f"training_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        import json
        with open(summary_path, 'w') as f:
            json.dump({
                'config': {
                    'dataset_type': possumm_config.DATASET_TYPE,
                    'architecture': architecture,
                    'epochs': epochs,
                    'learning_rate': learning_rate,
                    'n_folds': n_folds,
                    'batch_size': possumm_config.BATCH_SIZE
                },
                'results': fold_results
            }, f, indent=2)
        
        print(f"\n💾 Summary saved to: {summary_path}")
        
        return all_models, fold_results
    else:
        print("❌ No folds completed successfully!")
        return None, None

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Robust POSSUMM Training")
    
    parser.add_argument('--architecture', default='resnet50', help='CNN architecture')
    parser.add_argument('--use_features', action='store_true', default=True, help='Use extracted features')
    parser.add_argument('--n_folds', type=int, default=3, help='Number of CV folds')
    parser.add_argument('--epochs', type=int, default=20, help='Training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--dataset_type', choices=['global', 'local'], help='Override dataset type')
    parser.add_argument('--quick_test', action='store_true', help='Quick test with 2 epochs')
    
    args = parser.parse_args()
    
    # Override config if specified
    if args.dataset_type:
        possumm_config.configure_for_dataset_type(args.dataset_type)
    
    if args.batch_size:
        possumm_config.BATCH_SIZE = args.batch_size
    
    if args.quick_test:
        args.epochs = 2
        args.n_folds = 2
        print("🧪 Quick test mode: 2 epochs, 2 folds")
    
    # Update config
    possumm_config.EPOCHS = args.epochs
    possumm_config.LEARNING_RATE = args.learning_rate
    
    print("🎯 POSSUMM Robust Training")
    print("=" * 60)
    print(f"Dataset: {possumm_config.DATASET_TYPE}")
    print(f"Architecture: {args.architecture}")
    print(f"Epochs: {args.epochs}")
    print(f"Folds: {args.n_folds}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Batch size: {possumm_config.BATCH_SIZE}")
    print(f"Expected features: {possumm_config.EXPECTED_FEATURE_DIM}")
    
    # Run training
    models, results = robust_kfold_training(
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
        print(f"2. Check for any suspicious patterns flagged during training")
        print(f"3. Run evaluation on test set to assess generalization")
        print(f"4. Consider ensemble predictions from multiple folds")
    else:
        print(f"\n❌ Training failed! Check the logs above for details.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())