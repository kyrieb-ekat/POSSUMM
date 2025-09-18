#!/usr/bin/env python3
"""
Minimal training test with NO callbacks to isolate callback issues
"""

import os
import pickle
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold
from collections import Counter
import backend.src.training.possumm_config as possumm_config
from dataset import create_dataset
from working_dual_pathway import create_dual_pathway_model

def minimal_training_test():
    """Minimal training with zero callbacks to test for callback hang."""
    print("🧪 MINIMAL TRAINING TEST (NO CALLBACKS)")
    print("=" * 50)
    
    # Load data (same as fixed script)
    all_image_paths = []
    all_labels = []
    all_features = []
    
    # Load features database
    if os.path.exists(possumm_config.FEATURES_DB_PATH):
        with open(possumm_config.FEATURES_DB_PATH, 'rb') as f:
            features_db = pickle.load(f)
        print(f"✅ Loaded features database: {len(features_db)} entries")
    else:
        print("❌ No features database found")
        return
    
    # Collect samples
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
                
                if features_db and filename in features_db:
                    all_features.append(features_db[filename])
                else:
                    all_features.append([0.0] * possumm_config.EXPECTED_FEATURE_DIM)
    
    print(f"📊 Total samples: {len(all_image_paths)}")
    
    # Create one simple fold
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
    train_indices, val_indices = next(skf.split(all_image_paths, all_labels))
    
    # Create datasets
    fold_train_paths = [all_image_paths[i] for i in train_indices]
    fold_train_labels = [all_labels[i] for i in train_indices]
    fold_train_features = [all_features[i] for i in train_indices]
    
    fold_val_paths = [all_image_paths[i] for i in val_indices]
    fold_val_labels = [all_labels[i] for i in val_indices]
    fold_val_features = [all_features[i] for i in val_indices]
    
    print(f"📊 Training samples: {len(fold_train_labels)}")
    print(f"📊 Validation samples: {len(fold_val_labels)}")
    
    # Create datasets with explicit steps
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
    
    print(f"📊 Train steps per epoch: {train_steps}")
    print(f"📊 Val steps per epoch: {val_steps}")
    
    # Create model
    model = create_dual_pathway_model(
        architecture="resnet50",
        use_features=True,
        num_features=possumm_config.EXPECTED_FEATURE_DIM,
        num_classes=possumm_config.NUM_CLASSES,
        input_shape=possumm_config.IMAGE_SIZE + (3,)
    )
    
    # Simple class weights
    train_class_dist = Counter(fold_train_labels)
    max_count = max(train_class_dist.values())
    class_weights = {}
    for class_idx in range(possumm_config.NUM_CLASSES):
        count = train_class_dist.get(class_idx, 1)
        class_weights[class_idx] = min(1.5, max_count / count)
    
    print(f"📊 Class weights: {class_weights}")
    
    # Compile model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"\n🚀 Starting MINIMAL training (NO CALLBACKS)...")
    print(f"   Epochs: 2")
    print(f"   Steps per epoch: {train_steps}")
    print(f"   Validation steps: {val_steps}")
    
    # Train with ZERO callbacks and explicit steps
    try:
        history = model.fit(
            train_dataset,
            epochs=2,
            steps_per_epoch=train_steps,      # EXPLICIT
            validation_data=val_dataset,
            validation_steps=val_steps,       # EXPLICIT
            callbacks=[],                     # ZERO CALLBACKS
            class_weight=class_weights,
            verbose=1
        )
        
        print(f"\n✅ SUCCESS! Training completed without hanging.")
        print(f"Final validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
        print(f"\n🎯 CONCLUSION: The hang was caused by CALLBACKS")
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        print(f"🎯 CONCLUSION: The hang is NOT caused by callbacks")
        print(f"   Issue is likely in dataset creation or model architecture")

if __name__ == "__main__":
    minimal_training_test()