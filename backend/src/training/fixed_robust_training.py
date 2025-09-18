#!/usr/bin/env python3
"""
FIXED Robust Training Script for POSSUMM - SAFE CALLBACKS VERSION
Addresses balance and redistribution issues with callbacks that don't hang.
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

def choose_best_fold_strategy(all_image_paths, all_labels, n_folds=2):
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

def calculate_conservative_class_weights(class_distribution):
    """Calculate MORE conservative class weights to reduce overfitting."""
    max_count = max(class_distribution.values()) if class_distribution else 1
    weights = {}
    
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = class_distribution.get(class_idx, 1)
        # MORE conservative: cap at 1.3x and use sqrt to reduce impact
        raw_weight = np.sqrt(max_count / count)
        weights[class_idx] = min(1.3, raw_weight)
    
    print("   Class weights (more conservative):")
    for class_idx, weight in weights.items():
        class_name = possumm_config.CLASS_NAMES[class_idx]
        count = class_distribution.get(class_idx, 0)
        print(f"      {class_name}: {weight:.2f} (count: {count})")
    
    return weights

def fixed_kfold_training(n_folds=2, epochs=20):
    """Fixed K-fold training with safe callbacks only."""
    print("🚀 FIXED K-FOLD TRAINING - SAFE CALLBACKS")
    print("=" * 60)
    
    # Load data
    print("📂 Loading training data...")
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
        print(f"Training Fold {fold_idx + 1}/{n_folds}")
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
        
        # Calculate conservative class weights
        class_weights = calculate_conservative_class_weights(train_class_dist)
        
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
        
        # Compile with L2 regularization to reduce overfitting
        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=0.0001,
                weight_decay=0.001            # L2 regularization
            ),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # ✅ PRODUCTION CALLBACKS (stable + model saving)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=5,                    
                restore_best_weights=True,     
                monitor='val_accuracy',        
                min_delta=0.005,              
                verbose=1,
                start_from_epoch=8            
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=3,                    
                factor=0.5,
                min_lr=1e-7,
                monitor='val_loss',           
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=f"model_fold{fold_idx + 1}_{timestamp}_best.weights.h5",
                save_weights_only=True,
                save_best_only=True,
                monitor='val_accuracy',
                mode='max',
                verbose=1,
                save_freq='epoch'
            ),
            
            # 🧪 TEST THESE NEXT (should be safe now)
            # tf.keras.callbacks.ModelCheckpoint(
            #     filepath=f"model_fold{fold_idx + 1}_{timestamp}_best.weights.h5",
            #     save_weights_only=True,
            #     save_best_only=True,
            #     monitor='val_accuracy',
            #     mode='max',
            #     verbose=1,
            #     save_freq='epoch'
            # ),
            
            # ⚠️ LIKELY PROBLEMATIC (test last)
            # tf.keras.callbacks.TensorBoard(
            #     log_dir=f"logs/fold{fold_idx + 1}_{timestamp}",
            #     histogram_freq=1,     # <-- This often causes hangs
            #     write_graph=True,
            #     write_images=False
            # ),
        ]
        
        # Train with explicit steps to prevent hanging
        print(f"\n🚀 Starting training with SAFE callbacks...")
        start_time = time.time()
        
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            steps_per_epoch=train_steps,        # ✅ EXPLICIT STEPS
            validation_steps=val_steps,         # ✅ EXPLICIT STEPS
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        training_time = time.time() - start_time
        
        # Save results
        final_val_accuracy = max(history.history['val_accuracy'])
        fold_results.append({
            'fold': fold_idx + 1,
            'strategy': fold_strategy,
            'final_val_accuracy': final_val_accuracy,
            'training_time': training_time,
            'class_weights': class_weights
        })
        
        print(f"   ✅ Fold {fold_idx + 1} complete!")
        print(f"   Best validation accuracy: {final_val_accuracy:.4f}")
        print(f"   Training time: {training_time/60:.1f} minutes")
        print(f"   Best model saved: model_fold{fold_idx + 1}_{timestamp}_best.weights.h5")
        
        # Save final model weights as backup
        final_model_path = f"model_fold{fold_idx + 1}_{timestamp}_final.weights.h5"
        model.save_weights(final_model_path)
        print(f"   Final model saved: {final_model_path}")
    
    # Summary
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE - SAFE CALLBACKS")
    print(f"{'='*60}")
    
    avg_accuracy = np.mean([result['final_val_accuracy'] for result in fold_results])
    std_accuracy = np.std([result['final_val_accuracy'] for result in fold_results])
    
    print(f"Average validation accuracy: {avg_accuracy:.4f} ± {std_accuracy:.4f}")
    print(f"Fold strategy used: {fold_strategy}")
    print(f"No callback hangs occurred! ✅")
    
    print(f"\n🧪 NEXT STEPS:")
    print(f"1. If satisfied with results, uncomment ModelCheckpoint and test")
    print(f"2. Test TensorBoard callback carefully (likely to hang)")
    print(f"3. Avoid custom callbacks until debugged")
    
    return fold_results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fixed POSSUMM Training - Safe Callbacks")
    parser.add_argument('--n_folds', type=int, default=5, help='Number of CV folds (default: 5)')
    parser.add_argument('--epochs', type=int, default=25, help='Training epochs (default: 25)')
    parser.add_argument('--quick_test', action='store_true', help='Quick test with 2 epochs, 2 folds')
    parser.add_argument('--extended_cv', action='store_true', help='Extended 5-fold cross-validation')
    
    args = parser.parse_args()
    
    if args.quick_test:
        args.epochs = 2
        args.n_folds = 2
        print("🧪 Quick test mode: 2 epochs, 2 folds")
    
    print(f"🎯 FIXED POSSUMM Training - Safe Callbacks")
    print(f"   Epochs: {args.epochs}")
    print(f"   Folds: {args.n_folds}")
    print(f"   Callbacks: EarlyStopping + ReduceLR only (safe)")
    
    results = fixed_kfold_training(n_folds=args.n_folds, epochs=args.epochs)
    
    if results:
        print(f"\n🎉 Training completed successfully with safe callbacks!")
    else:
        print(f"\n❌ Training failed!")