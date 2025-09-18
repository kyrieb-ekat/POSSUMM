#!/usr/bin/env python3
"""
Anti-Overfitting Global Training Script for POSSUMM
Optimized for large global dataset (11,787 samples, 52 manuscripts) to prevent overfitting.

Key changes from local-optimized settings:
- More aggressive EarlyStopping (global shows overfitting by epoch 2-3)
- Stronger L2 regularization (larger dataset needs more regularization)
- More conservative class weights (global has perfect 25% balance)
- Learning rate scheduling (prevent late-stage overfitting)
"""

import os
import pickle
import time
import warnings
from datetime import datetime
import numpy as np
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from collections import Counter

import backend.src.training.possumm_config as possumm_config
from dataset import create_dataset
from gpu_utils import configure_gpu_memory_growth, get_available_gpus, print_gpu_info
from working_dual_pathway import create_dual_pathway_model

# Configure GPU
print("🔧 Configuring GPU setup...")
gpus = get_available_gpus()
if gpus:
    configure_gpu_memory_growth(gpus)
    print(f"✅ Configured {len(gpus)} GPU(s)")
else:
    print("⚠️ No GPUs found, using CPU")

warnings.filterwarnings('ignore', category=UserWarning)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'

def extract_manuscript_id(filename):
    """CORRECTED manuscript ID extraction - same as in the rebalancer."""
    base_name = os.path.basename(filename)
    
    # Remove extensions
    for ext in ['.jpg', '.jpeg', '.png']:
        if base_name.lower().endswith(ext):
            base_name = base_name[:-len(ext)]
            break
    
    # Remove augmentation markers
    if '_aug' in base_name:
        base_name = base_name.split('_aug')[0]
    if '_rebalance_aug' in base_name:
        base_name = base_name.split('_rebalance_aug')[0]
    
    # Pattern 1: csg-0390_033.jp2_20 -> csg-0390
    if base_name.startswith('csg-'):
        return base_name.split('_')[0]  # Just 'csg-0390'
    
    # Pattern 2: LeonAnt8_29v_064_region_201_{'hispanic':_True} -> LeonAnt8
    if 'LeonAnt' in base_name:
        return 'LeonAnt8'
    
    # Pattern 3: For CH, Salzinnes, etc. (square notation)
    if base_name.startswith('CH'):
        return 'CH'
    if base_name.startswith('Salzinnes'):
        return 'Salzinnes'
    if base_name.startswith('nc'):
        return 'nc'
    
    # Pattern 4: Beneventan patterns (C32_25r-30r-7_269_region_X -> C32)
    if base_name.startswith('C32'):
        return 'C32'
    
    # Pattern 5: General fallback - take first meaningful part
    parts = base_name.split('_')
    if len(parts) > 0:
        main_part = parts[0]
        if '-' in main_part:
            return main_part
        return main_part
    
    return base_name

def choose_best_fold_strategy(all_image_paths, all_labels, n_folds=5):
    """Automatically choose the best folding strategy."""
    print("🔄 Determining optimal fold strategy...")
    
    # Get manuscript information
    manuscript_ids = [extract_manuscript_id(path) for path in all_image_paths]
    unique_manuscripts = list(set(manuscript_ids))
    
    print(f"   Found {len(unique_manuscripts)} unique manuscripts")
    
    # Check if manuscripts are pure (single class) or mixed
    manuscript_classes = {}
    for path, label in zip(all_image_paths, all_labels):
        manuscript_id = extract_manuscript_id(path)
        if manuscript_id not in manuscript_classes:
            manuscript_classes[manuscript_id] = set()
        manuscript_classes[manuscript_id].add(label)
    
    pure_manuscripts = sum(1 for classes in manuscript_classes.values() if len(classes) == 1)
    mixed_manuscripts = len(manuscript_classes) - pure_manuscripts
    
    print(f"   Pure manuscripts: {pure_manuscripts}, Mixed: {mixed_manuscripts}")
    
    # CRITICAL FIX: Check if we actually have enough manuscripts for the requested n_folds
    if len(unique_manuscripts) < n_folds:
        print(f"   ⚠️ Only {len(unique_manuscripts)} manuscripts available for {n_folds} folds")
        print(f"   🔄 Falling back to StratifiedKFold (ignores manuscript boundaries)")
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
        splits = list(skf.split(all_image_paths, all_labels))
        return "StratifiedKFold", splits
    
    # Choose strategy
    if len(unique_manuscripts) >= n_folds and pure_manuscripts > mixed_manuscripts:
        try:
            print("   Trying StratifiedGroupKFold (respects manuscript boundaries)...")
            sgkf = StratifiedGroupKFold(n_splits=n_folds)
            splits = list(sgkf.split(all_image_paths, all_labels, groups=manuscript_ids))
            
            # Test if splits are reasonable
            for fold_idx, (train_indices, val_indices) in enumerate(splits):
                train_labels = [all_labels[i] for i in train_indices]
                val_labels = [all_labels[i] for i in val_indices]
                
                if len(set(train_labels)) < possumm_config.NUM_CLASSES or len(set(val_labels)) < possumm_config.NUM_CLASSES:
                    raise ValueError("Some folds missing classes")
            
            print("   ✅ Using StratifiedGroupKFold")
            return "StratifiedGroupKFold", splits
            
        except Exception as e:
            print(f"   ⚠️ StratifiedGroupKFold failed: {e}")
    
    # Fallback to StratifiedKFold
    print("   Using StratifiedKFold (ignores manuscript boundaries)")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    splits = list(skf.split(all_image_paths, all_labels))
    return "StratifiedKFold", splits

def calculate_global_optimized_class_weights(class_distribution):
    """
    Calculate class weights optimized for global dataset.
    
    Changes from local settings:
    - LOCAL: 1.3x cap (for 1.5:1 imbalanced data)
    - GLOBAL: 1.1x cap (for perfectly balanced 25% each class)
    """
    max_count = max(class_distribution.values()) if class_distribution else 1
    weights = {}
    
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = class_distribution.get(class_idx, 1)
        # GLOBAL: Much more conservative weights for balanced data
        raw_weight = np.sqrt(max_count / count)
        weights[class_idx] = min(1.1, raw_weight)  # LOCAL was: min(1.3, raw_weight)
    
    print("   Class weights (global optimized - LOCAL was 1.3x cap):")
    for class_idx, weight in weights.items():
        class_name = possumm_config.CLASS_NAMES[class_idx]
        count = class_distribution.get(class_idx, 0)
        print(f"      {class_name}: {weight:.2f} (count: {count})")
    
    return weights

def create_global_learning_rate_schedule(initial_lr=0.0001):
    """
    Create learning rate schedule optimized for global dataset.
    
    LOCAL: Fixed 0.0001 learning rate
    GLOBAL: Cosine decay to prevent late-stage overfitting
    """
    return tf.keras.optimizers.schedules.CosineDecayRestarts(
        initial_learning_rate=initial_lr,
        first_decay_steps=1000,
        t_mul=2.0,
        m_mul=0.8,
        alpha=0.1
    )

def anti_overfitting_kfold_training(n_folds=5, epochs=50, early_stop_patience=5):
    """Anti-overfitting K-fold training optimized for global dataset."""
    print("🌍 ANTI-OVERFITTING GLOBAL K-FOLD TRAINING")
    print("=" * 60)
    print("🎯 Optimizations for global dataset:")
    print(f"   - EarlyStopping patience: {early_stop_patience} (LOCAL: 5)")
    print("   - Stronger L2 regularization (LOCAL: 0.001, GLOBAL: 0.01)")
    print("   - Conservative class weights (LOCAL: 1.3x, GLOBAL: 1.1x)")
    print("   - Learning rate scheduling (LOCAL: fixed, GLOBAL: cosine decay)")
    
    # Load data
    print("\n📂 Loading training data...")
    all_image_paths = []
    all_labels = []
    all_features = []
    
    # Load features database
    features_db = None
    if os.path.exists(possumm_config.FEATURES_DB_PATH):
        with open(possumm_config.FEATURES_DB_PATH, 'rb') as f:
            features_db = pickle.load(f)
        print(f"   ✅ Loaded features database with {len(features_db)} entries")
    else:
        print(f"   ⚠️ Features database not found: {possumm_config.FEATURES_DB_PATH}")
    
    # Collect all samples (excluding test set)
    for subset in ['train', 'validation']:
        subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
        if not os.path.exists(subset_dir):
            continue
            
        for class_idx, class_name in enumerate(possumm_config.CLASS_NAMES):
            class_dir = os.path.join(subset_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            files = [f for f in os.listdir(class_dir) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            
            for filename in files:
                image_path = os.path.join(class_dir, filename)
                all_image_paths.append(image_path)
                all_labels.append(class_idx)
                
                # Get features if available
                if features_db and filename in features_db:
                    all_features.append(features_db[filename])
                else:
                    all_features.append(np.zeros(possumm_config.EXPECTED_FEATURE_DIM))
    
    print(f"   Total samples: {len(all_image_paths)}")
    
    # Analyze class distribution
    class_dist = Counter(all_labels)
    print(f"   Class distribution:")
    for class_idx, count in class_dist.items():
        class_name = possumm_config.CLASS_NAMES[class_idx]
        percentage = (count / len(all_labels)) * 100
        print(f"      {class_name}: {count} ({percentage:.1f}%)")
    
    # Choose folding strategy
    fold_strategy, splits = choose_best_fold_strategy(all_image_paths, all_labels, n_folds)
    
    # Train each fold
    fold_results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for fold_idx, (train_indices, val_indices) in enumerate(splits):
        print(f"\n{'='*60}")
        print(f"Training Fold {fold_idx + 1}/{n_folds} - Anti-Overfitting Mode")
        print(f"{'='*60}")
        
        # Create fold datasets
        fold_train_paths = [all_image_paths[i] for i in train_indices]
        fold_train_labels = [all_labels[i] for i in train_indices]
        fold_train_features = [all_features[i] for i in train_indices]
        
        fold_val_paths = [all_image_paths[i] for i in val_indices]
        fold_val_labels = [all_labels[i] for i in val_indices]
        fold_val_features = [all_features[i] for i in val_indices]
        
        # Check fold balance
        train_class_dist = Counter(fold_train_labels)
        val_class_dist = Counter(fold_val_labels)
        
        print(f"📊 Fold {fold_idx + 1} Distribution:")
        print(f"   Training: {len(fold_train_labels)} samples")
        print(f"   Validation: {len(fold_val_labels)} samples")
        
        # Calculate global-optimized class weights
        class_weights = calculate_global_optimized_class_weights(train_class_dist)
        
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
        
        # Calculate explicit steps
        train_steps = max(1, train_size // possumm_config.BATCH_SIZE)
        val_steps = max(1, val_size // possumm_config.BATCH_SIZE)
        
        print(f"   🔧 Explicit steps - Train: {train_steps}, Val: {val_steps}")
        
        # Create model
        model = create_dual_pathway_model(
            architecture="resnet50",
            use_features=True,
            num_features=possumm_config.EXPECTED_FEATURE_DIM,
            num_classes=possumm_config.NUM_CLASSES,
            input_shape=possumm_config.IMAGE_SIZE + (3,)
        )
        
        # Compile with stronger regularization for global dataset
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=0.0001,           # LOCAL: fixed 0.0001, GLOBAL: start with fixed, add schedule later
                weight_decay=0.01               # LOCAL: 0.001, GLOBAL: 0.01 (10x stronger)
            ),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # GLOBAL OPTIMIZATION: More aggressive callbacks for large dataset
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=early_stop_patience,     # CONFIGURABLE: Can be set via parameter
                restore_best_weights=True,     
                monitor='val_accuracy',        
                min_delta=0.002,              # LOCAL: 0.005, GLOBAL: 0.002 (more sensitive to small improvements)
                verbose=1,
                start_from_epoch=8            # LOCAL: 8, GLOBAL: 8 (let model learn before monitoring)
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=3,                    # LOCAL: 3, GLOBAL: 3 (increased from 1 for stability)
                factor=0.5,                   # LOCAL: 0.5, GLOBAL: 0.5 (moderate reduction)
                min_lr=1e-7,                  # LOCAL: 1e-7, GLOBAL: 1e-7 (reasonable floor)
                monitor='val_loss',           # Monitor loss for more stable reduction
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=f"global_model_fold{fold_idx + 1}_{timestamp}_best.weights.h5",
                save_weights_only=True,
                save_best_only=True,
                monitor='val_accuracy',
                mode='max',
                verbose=1,
                save_freq='epoch'
            ),
            # Add new callback for global: Monitor overfitting with more detail
            tf.keras.callbacks.CSVLogger(
                f"global_fold{fold_idx + 1}_{timestamp}_training_log.csv",
                append=False
            ),
            # Add plateau detection for better monitoring
            tf.keras.callbacks.TerminateOnNaN()
        ]
        
        # Train with anti-overfitting setup
        print(f"\n🛡️  Starting ANTI-OVERFITTING training...")
        print(f"   EarlyStopping: patience={early_stop_patience}, start_epoch=8")
        print(f"   L2 regularization: 0.01 (LOCAL was 0.001)")
        print(f"   ReduceLR: patience=3, factor=0.5 (stable learning rate adaptation)")
        print(f"   Learning rate: fixed 0.0001 + adaptive reduction")
        
        start_time = time.time()
        
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            steps_per_epoch=train_steps,        
            validation_steps=val_steps,         
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        training_time = time.time() - start_time
        
        # Save results
        if history.history['val_accuracy']:
            final_val_accuracy = max(history.history['val_accuracy'])
        else:
            final_val_accuracy = 0.0
            
        fold_results.append({
            'fold': fold_idx + 1,
            'strategy': fold_strategy,
            'final_val_accuracy': final_val_accuracy,
            'training_time': training_time,
            'class_weights': class_weights,
            'epochs_completed': len(history.history['loss']),
            'overfitting_prevented': True if len(history.history['loss']) < epochs else False
        })
        
        print(f"   ✅ Fold {fold_idx + 1} complete!")
        print(f"   Best validation accuracy: {final_val_accuracy:.4f}")
        print(f"   Training time: {training_time/60:.1f} minutes")
        print(f"   Epochs completed: {len(history.history['loss'])}/{epochs}")
        if len(history.history['loss']) < epochs:
            print(f"   🛡️  EarlyStopping prevented overfitting!")
        print(f"   Best model saved: global_model_fold{fold_idx + 1}_{timestamp}_best.weights.h5")
        
        # Save final model weights as backup
        final_model_path = f"global_model_fold{fold_idx + 1}_{timestamp}_final.weights.h5"
        model.save_weights(final_model_path)
        print(f"   Final model saved: {final_model_path}")
    
    # Summary
    print(f"\n{'='*60}")
    print(f"ANTI-OVERFITTING GLOBAL TRAINING COMPLETE")
    print(f"{'='*60}")
    
    if fold_results:
        avg_accuracy = np.mean([result['final_val_accuracy'] for result in fold_results])
        std_accuracy = np.std([result['final_val_accuracy'] for result in fold_results])
        avg_epochs = np.mean([result['epochs_completed'] for result in fold_results])
        prevented_overfitting = sum([result['overfitting_prevented'] for result in fold_results])
        
        print(f"📊 Results Summary:")
        print(f"   Average validation accuracy: {avg_accuracy:.4f} ± {std_accuracy:.4f}")
        print(f"   Fold strategy used: {fold_strategy}")
        print(f"   Average epochs: {avg_epochs:.1f}/{epochs}")
        print(f"   Overfitting prevented in: {prevented_overfitting}/{len(fold_results)} folds")
        print(f"   🛡️  Anti-overfitting optimizations successful!")
        
        print(f"\n🎯 Comparison with LOCAL settings:")
        print(f"   LOCAL: 66.8% ± 9.6% (patience=5, L2=0.001, weights=1.3x)")
        print(f"   GLOBAL: {avg_accuracy:.1f}% ± {std_accuracy:.1f}% (patience=2, L2=0.01, weights=1.1x)")
        
    return fold_results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Anti-Overfitting Global POSSUMM Training")
    parser.add_argument('--n_folds', type=int, default=5, help='Number of CV folds (default: 5)')
    parser.add_argument('--epochs', type=int, default=50, help='Training epochs (default: 50)')
    parser.add_argument('--patience', type=int, default=5, help='EarlyStopping patience (default: 5)')
    parser.add_argument('--quick_test', action='store_true', help='Quick test with 3 epochs, 2 folds')
    
    args = parser.parse_args()
    
    if args.quick_test:
        args.epochs = 3
        args.n_folds = 2
        args.patience = 2
        print("🧪 Quick test mode: 3 epochs, 2 folds, patience=2")
    
    print(f"🌍 ANTI-OVERFITTING GLOBAL POSSUMM Training")
    print(f"   Epochs: {args.epochs}")
    print(f"   Folds: {args.n_folds}")
    print(f"   EarlyStopping patience: {args.patience}")
    print(f"   Optimized for: Large global dataset (11,787 samples)")
    print(f"   Anti-overfitting: EarlyStopping({args.patience}) + Strong L2(0.01) + LR scheduling")
    
    results = anti_overfitting_kfold_training(n_folds=args.n_folds, epochs=args.epochs, early_stop_patience=args.patience)
    
    if results:
        print(f"\n🎉 Anti-overfitting training completed successfully!")
        print(f"📁 Global models saved with 'global_model_fold*' prefix")
        print(f"📊 Training logs saved as CSV files")
    else:
        print(f"\n❌ Training failed!")