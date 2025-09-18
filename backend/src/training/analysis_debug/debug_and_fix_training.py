#!/usr/bin/env python3
"""
Debug and Fix Training Issues for POSSUMM
Comprehensive debugging tool to identify and fix balance/redistribution problems.
"""

import os
import sys
import pickle
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

# Import your modules
import backend.src.training.possumm_config as possumm_config
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

class TrainingDebugger:
    """Comprehensive debugging for POSSUMM training issues."""
    
    def __init__(self):
        self.manuscript_stats = defaultdict(lambda: defaultdict(int))
        self.class_counts = defaultdict(int)
        self.total_files = 0
        self.issues_found = []
        self.recommendations = []
    
    def extract_manuscript_id(self, filename):
        """CORRECTED manuscript ID extraction - same as in the rebalancer."""
        base_name = filename
        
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
    
    def analyze_data_distribution(self):
        """Analyze current data distribution and identify issues."""
        print("🔍 COMPREHENSIVE DATA ANALYSIS")
        print("=" * 60)
        
        # Collect all file statistics
        for subset in ['train', 'validation', 'test']:
            subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
            if not os.path.exists(subset_dir):
                self.issues_found.append(f"Missing subset directory: {subset_dir}")
                continue
                
            for class_name in possumm_config.CLASS_NAMES:
                class_dir = os.path.join(subset_dir, class_name)
                if not os.path.exists(class_dir):
                    self.issues_found.append(f"Missing class directory: {class_dir}")
                    continue
                    
                files = [f for f in os.listdir(class_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                for filename in files:
                    manuscript_id = self.extract_manuscript_id(filename)
                    self.manuscript_stats[manuscript_id][class_name] += 1
                    self.class_counts[class_name] += 1
                    self.total_files += 1
        
        self._print_distribution_summary()
        self._check_balance_issues()
        self._check_manuscript_issues()
        self._check_augmentation_issues()
        
        return self.issues_found, self.recommendations
    
    def _print_distribution_summary(self):
        """Print detailed distribution summary."""
        print(f"📊 DISTRIBUTION SUMMARY")
        print(f"   Total files: {self.total_files}")
        print(f"   Total manuscripts: {len(self.manuscript_stats)}")
        print(f"   Total classes: {len(self.class_counts)}")
        
        # Class distribution
        print(f"\n📋 Class Distribution:")
        total_regions = sum(self.class_counts.values())
        for class_name in possumm_config.CLASS_NAMES:
            count = self.class_counts.get(class_name, 0)
            percentage = (count / total_regions * 100) if total_regions > 0 else 0
            print(f"   {class_name}: {count} regions ({percentage:.1f}%)")
        
        # Manuscript distribution
        print(f"\n📖 Manuscript Distribution:")
        class_manuscript_counts = defaultdict(int)
        for manuscript_id, class_counts in self.manuscript_stats.items():
            for class_name, count in class_counts.items():
                if count > 0:
                    class_manuscript_counts[class_name] += 1
        
        for class_name in possumm_config.CLASS_NAMES:
            count = class_manuscript_counts.get(class_name, 0)
            print(f"   {class_name}: {count} manuscripts")
    
    def _check_balance_issues(self):
        """Check for class balance issues."""
        print(f"\n⚖️ BALANCE ANALYSIS")
        
        if not self.class_counts:
            self.issues_found.append("No class data found")
            return
        
        min_count = min(self.class_counts.values())
        max_count = max(self.class_counts.values())
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        
        print(f"   Imbalance ratio: {imbalance_ratio:.1f}:1")
        
        if imbalance_ratio > 10:
            self.issues_found.append(f"Severe class imbalance: {imbalance_ratio:.1f}:1")
            self.recommendations.append("Run corrected_manuscript_rebalancer.py with --max_regions 300")
        elif imbalance_ratio > 5:
            self.issues_found.append(f"Moderate class imbalance: {imbalance_ratio:.1f}:1")
            self.recommendations.append("Consider further rebalancing or more aggressive class weights")
        else:
            print(f"   ✅ Good balance achieved")
    
    def _check_manuscript_issues(self):
        """Check for manuscript-related issues."""
        print(f"\n📖 MANUSCRIPT ANALYSIS")
        
        # Check for mixed-class manuscripts
        pure_manuscripts = 0
        mixed_manuscripts = 0
        large_manuscripts = []
        
        for manuscript_id, class_counts in self.manuscript_stats.items():
            active_classes = sum(1 for count in class_counts.values() if count > 0)
            total_regions = sum(class_counts.values())
            
            if active_classes == 1:
                pure_manuscripts += 1
            else:
                mixed_manuscripts += 1
                self.issues_found.append(f"Mixed-class manuscript: {manuscript_id} ({active_classes} classes)")
            
            if total_regions > 500:
                large_manuscripts.append((manuscript_id, total_regions))
        
        print(f"   Pure manuscripts: {pure_manuscripts}")
        print(f"   Mixed manuscripts: {mixed_manuscripts}")
        
        if mixed_manuscripts > 0:
            self.issues_found.append(f"{mixed_manuscripts} manuscripts span multiple classes")
            self.recommendations.append("Consider StratifiedGroupKFold instead of StratifiedKFold")
        
        if large_manuscripts:
            print(f"   Large manuscripts (>500 regions):")
            for manuscript_id, count in large_manuscripts:
                print(f"      {manuscript_id}: {count} regions")
            self.recommendations.append("Consider reducing --max_regions to 300 or 250")
    
    def _check_augmentation_issues(self):
        """Check for augmentation-related issues."""
        print(f"\n🎨 AUGMENTATION ANALYSIS")
        
        augmented_counts = defaultdict(int)
        original_counts = defaultdict(int)
        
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
                
                for filename in files:
                    if 'aug' in filename:
                        augmented_counts[class_name] += 1
                    else:
                        original_counts[class_name] += 1
        
        for class_name in possumm_config.CLASS_NAMES:
            aug_count = augmented_counts.get(class_name, 0)
            orig_count = original_counts.get(class_name, 0)
            aug_ratio = aug_count / orig_count if orig_count > 0 else 0
            
            print(f"   {class_name}: {aug_count} augmented / {orig_count} original (ratio: {aug_ratio:.1f}x)")
            
            if aug_ratio > 3:
                self.issues_found.append(f"Excessive augmentation in {class_name}: {aug_ratio:.1f}x")
    
    def test_fold_splitting(self):
        """Test different fold splitting strategies."""
        print(f"\n🔄 FOLD SPLITTING TEST")
        
        # Load data for fold testing
        all_image_paths = []
        all_labels = []
        
        for subset in ['train', 'validation']:  # Don't include test in k-fold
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
                    all_image_paths.append(os.path.join(class_dir, filename))
                    all_labels.append(class_idx)
        
        if not all_image_paths:
            print("   ❌ No data found for fold testing")
            return
        
        print(f"   Testing with {len(all_image_paths)} samples")
        
        # Test StratifiedKFold
        try:
            skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
            folds = list(skf.split(all_image_paths, all_labels))
            self._analyze_fold_balance("StratifiedKFold", folds, all_labels)
        except Exception as e:
            self.issues_found.append(f"StratifiedKFold failed: {e}")
        
        # Test StratifiedGroupKFold if possible
        try:
            manuscript_ids = [self.extract_manuscript_id(os.path.basename(path)) for path in all_image_paths]
            unique_manuscripts = list(set(manuscript_ids))
            
            if len(unique_manuscripts) >= 2:
                sgkf = StratifiedGroupKFold(n_splits=2)
                folds = list(sgkf.split(all_image_paths, all_labels, groups=manuscript_ids))
                self._analyze_fold_balance("StratifiedGroupKFold", folds, all_labels)
            else:
                print("   ⚠️ Not enough manuscripts for StratifiedGroupKFold")
        except Exception as e:
            print(f"   ⚠️ StratifiedGroupKFold not available or failed: {e}")
    
    def _analyze_fold_balance(self, method_name, folds, all_labels):
        """Analyze balance in fold splits."""
        print(f"\n   {method_name} Results:")
        
        for fold_idx, (train_indices, val_indices) in enumerate(folds):
            train_labels = [all_labels[i] for i in train_indices]
            val_labels = [all_labels[i] for i in val_indices]
            
            train_dist = Counter(train_labels)
            val_dist = Counter(val_labels)
            
            # Check balance
            train_min = min(train_dist.values()) if train_dist else 1
            train_max = max(train_dist.values()) if train_dist else 1
            train_imbalance = train_max / train_min
            
            val_min = min(val_dist.values()) if val_dist else 1
            val_max = max(val_dist.values()) if val_dist else 1
            val_imbalance = val_max / val_min
            
            print(f"      Fold {fold_idx + 1}:")
            print(f"         Train imbalance: {train_imbalance:.1f}:1")
            print(f"         Val imbalance: {val_imbalance:.1f}:1")
            
            if train_imbalance > 5 or val_imbalance > 5:
                self.issues_found.append(f"{method_name} Fold {fold_idx + 1} has poor balance")

def create_fixed_training_script():
    """Create a fixed version of the training script."""
    
    fixed_script = '''#!/usr/bin/env python3
"""
FIXED Robust Training Script for POSSUMM
Addresses balance and redistribution issues identified by debugging.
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

import config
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
                
                if len(set(train_labels)) < config.NUM_CLASSES or len(set(val_labels)) < config.NUM_CLASSES:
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
    """Calculate conservative class weights to avoid overfitting."""
    max_count = max(class_distribution.values()) if class_distribution else 1
    weights = {}
    
    for class_idx in range(config.NUM_CLASSES):
        count = class_distribution.get(class_idx, 1)
        # Very conservative: cap at 1.5x and use sqrt to reduce impact
        raw_weight = np.sqrt(max_count / count)
        weights[class_idx] = min(1.5, raw_weight)
    
    print("   Class weights (conservative):")
    for class_idx, weight in weights.items():
        class_name = config.CLASS_NAMES[class_idx]
        count = class_distribution.get(class_idx, 0)
        print(f"      {class_name}: {weight:.2f} (count: {count})")
    
    return weights

def fixed_kfold_training(n_folds=2, epochs=20):
    """Fixed K-fold training with proper balance handling."""
    print("🚀 FIXED K-FOLD TRAINING")
    print("=" * 60)
    
    # Load data
    print("📂 Loading training data...")
    all_image_paths = []
    all_labels = []
    all_features = []
    
    # Load features database
    features_db = None
    if os.path.exists(config.FEATURES_DB_PATH):
        with open(config.FEATURES_DB_PATH, 'rb') as f:
            features_db = pickle.load(f)
        print(f"   ✅ Loaded features database with {len(features_db)} entries")
    else:
        print(f"   ⚠️ Features database not found: {config.FEATURES_DB_PATH}")
    
    # Collect all samples (excluding test set)
    for subset in ['train', 'validation']:
        subset_dir = os.path.join(config.PROCESSED_DATA_ROOT, subset)
        if not os.path.exists(subset_dir):
            continue
            
        for class_idx, class_name in enumerate(config.CLASS_NAMES):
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
                    all_features.append(np.zeros(config.EXPECTED_FEATURE_DIM))
    
    print(f"   Total samples: {len(all_image_paths)}")
    
    # Analyze class distribution
    class_dist = Counter(all_labels)
    print(f"   Class distribution:")
    for class_idx, count in class_dist.items():
        class_name = config.CLASS_NAMES[class_idx]
        percentage = (count / len(all_labels)) * 100
        print(f"      {class_name}: {count} ({percentage:.1f}%)")
    
    # Choose folding strategy
    fold_strategy, splits = choose_best_fold_strategy(all_image_paths, all_labels, n_folds)
    
    # Train each fold
    fold_results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for fold_idx, (train_indices, val_indices) in enumerate(splits):
        print(f"\\n{'='*60}")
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
            batch_size=config.BATCH_SIZE,
            is_training=True,
            use_features=True,
            num_features=config.EXPECTED_FEATURE_DIM
        )
        
        val_dataset, val_size = create_dataset(
            source_data=(fold_val_paths, fold_val_labels, fold_val_features),
            features_db=features_db,
            batch_size=config.BATCH_SIZE,
            is_training=False,
            use_features=True,
            num_features=config.EXPECTED_FEATURE_DIM
        )
        
        # Create model
        model = create_dual_pathway_model(
            architecture="resnet50",
            use_features=True,
            num_features=config.EXPECTED_FEATURE_DIM,
            num_classes=config.NUM_CLASSES,
            input_shape=config.IMAGE_SIZE + (3,)
        )
        
        # Compile with conservative settings
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Train
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                patience=10,
                restore_best_weights=True,
                monitor='val_accuracy'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                patience=5,
                factor=0.5,
                min_lr=1e-7
            )
        ]
        
        start_time = time.time()
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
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
        
        print(f"   Best validation accuracy: {final_val_accuracy:.4f}")
        
        # Save model
        model_path = os.path.join(config.MODELS_DIR, f"fixed_model_fold{fold_idx + 1}_{timestamp}.weights.h5")
        model.save_weights(model_path)
        print(f"   Model saved: {model_path}")
    
    # Summary
    print(f"\\n{'='*60}")
    print(f"TRAINING COMPLETE")
    print(f"{'='*60}")
    
    avg_accuracy = np.mean([result['final_val_accuracy'] for result in fold_results])
    std_accuracy = np.std([result['final_val_accuracy'] for result in fold_results])
    
    print(f"Average validation accuracy: {avg_accuracy:.4f} ± {std_accuracy:.4f}")
    print(f"Fold strategy used: {fold_strategy}")
    
    return fold_results

if __name__ == "__main__":
    results = fixed_kfold_training(n_folds=2, epochs=20)
'''
    
    return fixed_script

def main():
    """Main debugging function."""
    print("🚨 POSSUMM TRAINING DEBUGGER")
    print("=" * 60)
    
    debugger = TrainingDebugger()
    issues, recommendations = debugger.analyze_data_distribution()
    
    # Test fold splitting
    debugger.test_fold_splitting()
    
    # Print summary
    print(f"\n🚨 ISSUES FOUND ({len(debugger.issues_found)}):")
    for issue in debugger.issues_found:
        print(f"   ❌ {issue}")
    
    print(f"\n💡 RECOMMENDATIONS ({len(debugger.recommendations)}):")
    for rec in debugger.recommendations:
        print(f"   ✅ {rec}")
    
    # Create fixed script
    print(f"\n🔧 CREATING FIXED TRAINING SCRIPT...")
    fixed_script = create_fixed_training_script()
    
    fixed_path = "fixed_robust_training.py"
    with open(fixed_path, 'w') as f:
        f.write(fixed_script)
    
    print(f"   ✅ Created: {fixed_path}")
    
    print(f"\n🎯 NEXT STEPS:")
    print(f"   1. Review the issues and recommendations above")
    print(f"   2. Run: python {fixed_path}")
    print(f"   3. Monitor training for realistic validation accuracy (60-75%)")
    print(f"   4. If issues persist, consider further data rebalancing")

if __name__ == "__main__":
    main()