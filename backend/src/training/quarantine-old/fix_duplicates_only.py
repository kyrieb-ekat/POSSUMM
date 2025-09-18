#!/usr/bin/env python3
"""
Targeted Fix for POSSUMM Dataset - Remove Only Actual Duplicates
Preserves manuscript overlap (which is good for script classification)
Only removes identical images and augmentation duplicates.
"""

import os
import shutil
import pickle
import hashlib
from collections import defaultdict, Counter
from pathlib import Path
import backend.src.training.possumm_config as possumm_config

def backup_current_dataset():
    """Create backup of current dataset."""
    backup_dir = possumm_config.PROCESSED_DATA_ROOT + "_backup_before_duplicate_fix"
    
    if os.path.exists(backup_dir):
        print(f"⚠️ Backup already exists: {backup_dir}")
        response = input("Overwrite existing backup? (y/N): ")
        if response.lower() != 'y':
            print("Aborting to preserve existing backup")
            return False
            
    print(f"📦 Creating backup: {backup_dir}")
    shutil.copytree(possumm_config.PROCESSED_DATA_ROOT, backup_dir)
    print(f"✅ Backup created successfully")
    return True

def find_duplicate_images():
    """Find only actual duplicate images (same hash)."""
    print("🔍 Finding actual duplicate images...")
    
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
    
    file_hashes = defaultdict(list)
    total_files = 0
    
    # Scan all files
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
                        file_info = {
                            'path': filepath,
                            'filename': filename,
                            'subset': subset,
                            'class': class_name
                        }
                        file_hashes[file_hash].append(file_info)
                        total_files += 1
    
    # Find duplicates
    duplicates = {h: files for h, files in file_hashes.items() if len(files) > 1}
    
    print(f"   Total files scanned: {total_files}")
    print(f"   Duplicate groups found: {len(duplicates)}")
    
    # Analyze duplicate types
    augmentation_duplicates = 0
    cross_subset_duplicates = 0
    same_subset_duplicates = 0
    
    for hash_val, file_list in duplicates.items():
        # Check if these are augmentation duplicates
        base_names = set()
        for file_info in file_list:
            base_name = file_info['filename']
            if '_aug' in base_name:
                base_name = base_name.split('_aug')[0]
            base_names.add(base_name)
        
        if len(base_names) == 1:
            augmentation_duplicates += 1
        
        # Check subset distribution
        subsets = set(f['subset'] for f in file_list)
        if len(subsets) > 1:
            cross_subset_duplicates += 1
        else:
            same_subset_duplicates += 1
    
    print(f"   Augmentation duplicates: {augmentation_duplicates}")
    print(f"   Cross-subset duplicates: {cross_subset_duplicates}")
    print(f"   Same-subset duplicates: {same_subset_duplicates}")
    
    return duplicates

def smart_duplicate_removal(duplicates):
    """Intelligently remove duplicates with priority system."""
    print("🗑️ Removing duplicates with smart prioritization...")
    
    removed_count = 0
    kept_count = 0
    
    for hash_val, file_list in duplicates.items():
        if len(file_list) <= 1:
            continue
        
        # Priority system:
        # 1. Keep training data over validation/test
        # 2. Keep original over augmented
        # 3. Keep validation over test if no training
        
        def priority_score(file_info):
            score = 0
            
            # Subset priority: train=30, validation=20, test=10
            if file_info['subset'] == 'train':
                score += 30
            elif file_info['subset'] == 'validation':
                score += 20
            else:  # test
                score += 10
            
            # Original vs augmented: original=10, augmented=0
            if '_aug' not in file_info['filename']:
                score += 10
            
            return score
        
        # Sort by priority (highest first)
        sorted_files = sorted(file_list, key=priority_score, reverse=True)
        
        # Keep the highest priority file
        file_to_keep = sorted_files[0]
        files_to_remove = sorted_files[1:]
        
        print(f"   Keeping: {file_to_keep['subset']}/{file_to_keep['class']}/{file_to_keep['filename']}")
        kept_count += 1
        
        # Remove lower priority files
        for file_info in files_to_remove:
            try:
                os.remove(file_info['path'])
                removed_count += 1
                if removed_count <= 10:  # Show first 10
                    print(f"   Removed: {file_info['subset']}/{file_info['class']}/{file_info['filename']}")
                elif removed_count == 11:
                    print(f"   ... removing more duplicates ...")
            except Exception as e:
                print(f"   Error removing {file_info['path']}: {e}")
    
    print(f"✅ Kept {kept_count} files, removed {removed_count} duplicates")
    return removed_count

def update_features_database_after_removal():
    """Update features database to remove entries for deleted files."""
    print("🗄️ Updating features database...")
    
    features_path = possumm_config.FEATURES_DB_PATH
    
    if not os.path.exists(features_path):
        print("   No features database found, skipping update")
        return
    
    with open(features_path, 'rb') as f:
        features_db = pickle.load(f)
    
    original_count = len(features_db)
    print(f"   Original features DB: {original_count} samples")
    
    # Remove entries for files that no longer exist
    updated_features_db = {}
    
    for file_path, features in features_db.items():
        # Check if file still exists
        if os.path.exists(file_path):
            updated_features_db[file_path] = features
        else:
            # Try to find the file by filename in current structure
            filename = os.path.basename(file_path)
            found = False
            
            for subset in ['train', 'validation', 'test']:
                for class_name in possumm_config.CLASS_NAMES:
                    potential_path = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset, class_name, filename)
                    if os.path.exists(potential_path):
                        # Update the path and subset info
                        updated_features = features.copy()
                        updated_features['subset'] = subset
                        updated_features['class'] = class_name
                        updated_features_db[potential_path] = updated_features
                        found = True
                        break
                if found:
                    break
    
    # Save updated database
    with open(features_path, 'wb') as f:
        pickle.dump(updated_features_db, f)
    
    final_count = len(updated_features_db)
    removed_features = original_count - final_count
    
    print(f"   Updated features DB: {final_count} samples")
    print(f"   Removed {removed_features} entries for deleted files")

def verify_fix():
    """Verify the duplicate removal worked."""
    print("🔍 Verifying duplicate removal...")
    
    # Re-run duplicate check
    duplicates = find_duplicate_images()
    
    if len(duplicates) == 0:
        print("   ✅ No duplicates found after fix!")
    else:
        print(f"   ⚠️ Still have {len(duplicates)} duplicate groups")
        # Show a few remaining duplicates
        for i, (hash_val, file_list) in enumerate(duplicates.items()):
            if i < 3:
                print(f"      Group {i+1}: {[f['filename'] for f in file_list]}")
    
    # Count final dataset size
    print("\n📊 Final dataset sizes:")
    total_files = 0
    
    for subset in ['train', 'validation', 'test']:
        subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
        subset_total = 0
        
        for class_name in possumm_config.CLASS_NAMES:
            class_dir = os.path.join(subset_dir, class_name)
            if os.path.exists(class_dir):
                count = len([f for f in os.listdir(class_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                subset_total += count
                print(f"   {subset}/{class_name}: {count} images")
        
        print(f"   {subset} total: {subset_total} images")
        total_files += subset_total
    
    print(f"   Overall total: {total_files} images")

def main():
    """Main targeted duplicate removal pipeline."""
    print("🛠️ POSSUMM Targeted Duplicate Fix")
    print("=" * 50)
    print(f"Dataset: {possumm_config.PROCESSED_DATA_ROOT}")
    print("\nThis fix will:")
    print("✅ Remove identical duplicate images")
    print("✅ Prioritize keeping training data")
    print("✅ Prioritize keeping original over augmented")
    print("✅ Preserve manuscript overlap (good for script classification)")
    print("❌ Will NOT re-split by manuscript")
    
    response = input("\nProceed with targeted duplicate removal? (y/N): ")
    if response.lower() != 'y':
        print("Aborted by user")
        return
    
    # Step 1: Create backup
    if not backup_current_dataset():
        return
    
    # Step 2: Find duplicates
    duplicates = find_duplicate_images()
    
    if len(duplicates) == 0:
        print("✅ No duplicates found - dataset is already clean!")
        return
    
    # Step 3: Remove duplicates intelligently
    removed_count = smart_duplicate_removal(duplicates)
    
    # Step 4: Update features database
    update_features_database_after_removal()
    
    # Step 5: Verify fix
    verify_fix()
    
    print(f"\n🎉 Targeted duplicate fix completed!")
    print(f"\nSummary:")
    print(f"✅ Removed {removed_count} duplicate images")
    print(f"✅ Preserved manuscript overlap for script learning")
    print(f"✅ Updated features database")
    print(f"✅ Backup created for safety")
    
    print(f"\nNext steps:")
    print(f"1. Run data_integrity_check.py to verify")
    print(f"2. Run training - expect more realistic accuracy")
    print(f"3. Model should still learn script patterns well")

if __name__ == "__main__":
    main()