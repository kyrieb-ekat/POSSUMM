#!/usr/bin/env python3
"""
Data Integrity Check for POSSUMM Training
Check for common issues that cause artificially high accuracy.
"""

import os
import pickle
import numpy as np
from collections import Counter, defaultdict
import backend.src.training.possumm_config as possumm_config

def check_data_integrity():
    """Check for data issues that could cause artificial high accuracy."""
    print("🔍 POSSUMM Data Integrity Check")
    print("=" * 50)
    
    # Load config and print current setup
    print(f"Dataset type: {possumm_config.DATASET_TYPE}")
    print(f"Data root: {possumm_config.PROCESSED_DATA_ROOT}")
    print(f"Expected features: {possumm_config.EXPECTED_FEATURE_DIM}")
    
    # 1. Check directory structure
    print("\n📁 Directory Structure Check:")
    for subset in ['train', 'validation', 'test']:
        subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
        if os.path.exists(subset_dir):
            print(f"✅ {subset}: {subset_dir}")
            
            # Count samples per class
            for class_name in possumm_config.CLASS_NAMES:
                class_dir = os.path.join(subset_dir, class_name)
                if os.path.exists(class_dir):
                    count = len([f for f in os.listdir(class_dir) 
                               if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                    print(f"   {class_name}: {count} images")
                else:
                    print(f"   ❌ {class_name}: directory missing")
        else:
            print(f"❌ {subset}: directory missing")
    
    # 2. Check features database
    print(f"\n🗄️ Features Database Check:")
    features_db_path = possumm_config.FEATURES_DB_PATH
    
    if os.path.exists(features_db_path):
        print(f"✅ Features DB found: {features_db_path}")
        
        try:
            with open(features_db_path, 'rb') as f:
                features_db = pickle.load(f)
            
            print(f"   Total samples: {len(features_db)}")
            
            # Check feature dimensions
            feature_dims = []
            class_distribution = Counter()
            subset_distribution = Counter()
            
            for sample_path, sample_data in features_db.items():
                if 'features_vector' in sample_data:
                    feature_dims.append(len(sample_data['features_vector']))
                
                if 'class' in sample_data:
                    class_distribution[sample_data['class']] += 1
                
                if 'subset' in sample_data:
                    subset_distribution[sample_data['subset']] += 1
            
            # Feature dimension analysis
            unique_dims = set(feature_dims)
            print(f"   Feature dimensions found: {unique_dims}")
            if len(unique_dims) > 1:
                print(f"   ⚠️ Warning: Inconsistent feature dimensions!")
                dim_counts = Counter(feature_dims)
                for dim, count in dim_counts.items():
                    print(f"      {dim} features: {count} samples")
            elif len(unique_dims) == 1:
                actual_dim = list(unique_dims)[0]
                if actual_dim != possumm_config.EXPECTED_FEATURE_DIM:
                    print(f"   ⚠️ Warning: Expected {possumm_config.EXPECTED_FEATURE_DIM}, found {actual_dim}")
                else:
                    print(f"   ✅ Feature dimension correct: {actual_dim}")
            
            # Class distribution analysis
            print(f"   Class distribution: {dict(class_distribution)}")
            total_samples = sum(class_distribution.values())
            for class_name, count in class_distribution.items():
                percentage = (count / total_samples) * 100
                print(f"      {class_name}: {count} ({percentage:.1f}%)")
            
            # Check for severe class imbalance
            if class_distribution:
                max_count = max(class_distribution.values())
                min_count = min(class_distribution.values())
                imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
                
                if imbalance_ratio > 10:
                    print(f"   ⚠️ Severe class imbalance detected: {imbalance_ratio:.1f}:1")
                    print(f"      This could cause artificially high accuracy on majority class")
                elif imbalance_ratio > 3:
                    print(f"   ⚠️ Moderate class imbalance: {imbalance_ratio:.1f}:1")
                else:
                    print(f"   ✅ Class balance reasonable: {imbalance_ratio:.1f}:1")
            
            # Subset distribution
            print(f"   Subset distribution: {dict(subset_distribution)}")
            
        except Exception as e:
            print(f"   ❌ Error loading features DB: {e}")
    else:
        print(f"❌ Features DB not found: {features_db_path}")
    
    # 3. Check for duplicate images (potential data leakage)
    print(f"\n🔍 Duplicate Image Check:")
    check_for_duplicates()
    
    # 4. Check if train/val/test sets overlap
    print(f"\n🔀 Train/Val/Test Overlap Check:")
    check_dataset_overlap()

def check_for_duplicates():
    """Check for duplicate images across train/val/test sets."""
    import hashlib
    
    def get_file_hash(filepath):
        """Get MD5 hash of file."""
        hash_md5 = hashlib.md5()
        try:
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except:
            return None
    
    # Collect all image files with their hashes
    file_hashes = defaultdict(list)
    
    for subset in ['train', 'validation', 'test']:
        subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
        if not os.path.exists(subset_dir):
            continue
            
        for class_name in possumm_config.CLASS_NAMES:
            class_dir = os.path.join(subset_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filepath = os.path.join(class_dir, filename)
                    file_hash = get_file_hash(filepath)
                    if file_hash:
                        file_hashes[file_hash].append(f"{subset}/{class_name}/{filename}")
    
    # Find duplicates
    duplicates = {h: files for h, files in file_hashes.items() if len(files) > 1}
    
    if duplicates:
        print(f"   ⚠️ Found {len(duplicates)} duplicate image groups:")
        for i, (hash_val, files) in enumerate(duplicates.items()):
            if i < 5:  # Show first 5
                print(f"      Duplicate group {i+1}: {files}")
            elif i == 5:
                print(f"      ... and {len(duplicates)-5} more duplicate groups")
                break
        print(f"   This could cause data leakage and artificial high accuracy!")
    else:
        print(f"   ✅ No duplicate images found")

def check_dataset_overlap():
    """Check if the same manuscripts appear in train/val/test."""
    def extract_manuscript_id(filename):
        """Extract manuscript identifier from filename."""
        # Common patterns: manuscript_id_page, StGall_MS_324_12r, etc.
        parts = filename.replace('.jpg', '').replace('.jpeg', '').replace('.png', '').split('_')
        
        # Try different patterns
        if 'MS' in filename:
            # Pattern: StGall_MS_324_12r -> StGall_MS_324
            try:
                ms_idx = parts.index('MS')
                if ms_idx + 1 < len(parts):
                    return '_'.join(parts[:ms_idx+2])
            except:
                pass
        
        # Pattern: manuscript_123_page_5 -> manuscript_123
        if len(parts) >= 2:
            return '_'.join(parts[:2])
        
        return parts[0] if parts else filename
    
    # Collect manuscript IDs by subset
    manuscript_by_subset = {subset: set() for subset in ['train', 'validation', 'test']}
    
    for subset in ['train', 'validation', 'test']:
        subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
        if not os.path.exists(subset_dir):
            continue
            
        for class_name in possumm_config.CLASS_NAMES:
            class_dir = os.path.join(subset_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    manuscript_id = extract_manuscript_id(filename)
                    manuscript_by_subset[subset].add(manuscript_id)
    
    # Check for overlaps
    overlaps_found = False
    
    for subset1 in ['train', 'validation', 'test']:
        for subset2 in ['train', 'validation', 'test']:
            if subset1 >= subset2:  # Avoid duplicate checks
                continue
                
            overlap = manuscript_by_subset[subset1] & manuscript_by_subset[subset2]
            if overlap:
                overlaps_found = True
                print(f"   ⚠️ {subset1}/{subset2} overlap: {len(overlap)} manuscripts")
                if len(overlap) <= 5:
                    print(f"      Overlapping IDs: {list(overlap)}")
                else:
                    print(f"      Sample overlapping IDs: {list(overlap)[:5]}...")
    
    if not overlaps_found:
        print(f"   ✅ No manuscript overlaps between subsets")
    else:
        print(f"   This could cause data leakage and inflated accuracy!")

def suggest_fixes():
    """Suggest fixes based on findings."""
    print(f"\n💡 Suggested Actions:")
    print("1. Run this check and address any warnings above")
    print("2. If duplicates found, remove them from validation/test sets")
    print("3. If severe class imbalance, consider:")
    print("   - Collecting more data for minority classes")
    print("   - Using class weights in training")
    print("   - Data augmentation for minority classes")
    print("4. If manuscript overlap found, re-split data properly")
    print("5. After fixes, re-run preprocessing and training")

if __name__ == "__main__":
    check_data_integrity()
    suggest_fixes()