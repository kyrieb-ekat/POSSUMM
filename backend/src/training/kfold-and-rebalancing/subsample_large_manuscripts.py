#!/usr/bin/env python3
"""
Sub-sample large manuscripts to create more balanced representation
while preserving script characteristics.
"""

import os
import shutil
import random
from collections import defaultdict, Counter
from pathlib import Path
import backend.src.training.possumm_config as possumm_config

def analyze_manuscript_sizes():
    """Analyze current manuscript size distribution."""
    manuscript_stats = defaultdict(lambda: defaultdict(int))
    
    def extract_manuscript_id(filename):
        base_name = filename
        if '_aug' in base_name:
            base_name = base_name.split('_aug')[0]
        
        if '.jp2_' in base_name:
            return base_name.split('.jp2_')[0] + '.jp2'
        
        parts = base_name.replace('.jpg', '').split('_')
        if len(parts) >= 2 and '-' in parts[1]:
            return '_'.join(parts[:2])
        
        return parts[0] if parts else base_name
    
    # Collect manuscript stats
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
                    manuscript_stats[manuscript_id][class_name] += 1
    
    return manuscript_stats

def create_subsampling_strategy(manuscript_stats, target_max_per_manuscript=500):
    """Create strategy for sub-sampling large manuscripts."""
    
    print(f"📊 Sub-sampling Strategy (max {target_max_per_manuscript} regions per manuscript):")
    print("=" * 60)
    
    subsampling_plan = {}
    total_before = 0
    total_after = 0
    
    for manuscript_id, class_counts in manuscript_stats.items():
        total_regions = sum(class_counts.values())
        total_before += total_regions
        
        if total_regions > target_max_per_manuscript:
            # Calculate sub-sampling ratio
            subsample_ratio = target_max_per_manuscript / total_regions
            
            new_counts = {}
            for class_name, count in class_counts.items():
                new_count = max(1, int(count * subsample_ratio))  # At least 1
                new_counts[class_name] = new_count
            
            subsampling_plan[manuscript_id] = {
                'original_total': total_regions,
                'new_total': sum(new_counts.values()),
                'ratio': subsample_ratio,
                'original_counts': class_counts,
                'new_counts': new_counts,
                'action': 'subsample'
            }
            
            total_after += sum(new_counts.values())
            
            print(f"📚 {manuscript_id}:")
            print(f"   Original: {total_regions} → New: {sum(new_counts.values())} (ratio: {subsample_ratio:.3f})")
            for class_name in class_counts:
                if class_counts[class_name] > 0:
                    print(f"      {class_name}: {class_counts[class_name]} → {new_counts.get(class_name, 0)}")
        else:
            # Keep as-is
            subsampling_plan[manuscript_id] = {
                'original_total': total_regions,
                'new_total': total_regions,
                'ratio': 1.0,
                'original_counts': class_counts,
                'new_counts': class_counts,
                'action': 'keep'
            }
            total_after += total_regions
    
    print(f"\n📊 Overall Impact:")
    print(f"   Before sub-sampling: {total_before} regions")
    print(f"   After sub-sampling: {total_after} regions")
    print(f"   Reduction: {total_before - total_after} regions ({(total_before - total_after)/total_before*100:.1f}%)")
    
    return subsampling_plan

def apply_subsampling(subsampling_plan, dry_run=True):
    """Apply the sub-sampling plan to the dataset."""
    
    if dry_run:
        print(f"\n🧪 DRY RUN - No files will be modified")
        return
    
    print(f"\n🔧 Applying sub-sampling...")
    
    # Create backup
    backup_dir = possumm_config.PROCESSED_DATA_ROOT + "_backup_before_subsampling"
    if not os.path.exists(backup_dir):
        shutil.copytree(possumm_config.PROCESSED_DATA_ROOT, backup_dir)
        print(f"📦 Backup created: {backup_dir}")
    
    def extract_manuscript_id(filename):
        base_name = filename
        if '_aug' in base_name:
            base_name = base_name.split('_aug')[0]
        
        if '.jp2_' in base_name:
            return base_name.split('.jp2_')[0] + '.jp2'
        
        parts = base_name.replace('.jpg', '').split('_')
        if len(parts) >= 2 and '-' in parts[1]:
            return '_'.join(parts[:2])
        
        return parts[0] if parts else base_name
    
    # Apply sub-sampling
    random.seed(42)  # Reproducible sampling
    
    for manuscript_id, plan in subsampling_plan.items():
        if plan['action'] == 'keep':
            continue
            
        print(f"📚 Sub-sampling {manuscript_id}...")
        
        # Collect all files for this manuscript
        manuscript_files = defaultdict(list)
        
        for subset in ['train', 'validation', 'test']:
            subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
            
            for class_name in possumm_config.CLASS_NAMES:
                class_dir = os.path.join(subset_dir, class_name)
                if not os.path.exists(class_dir):
                    continue
                
                for filename in os.listdir(class_dir):
                    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                        file_manuscript_id = extract_manuscript_id(filename)
                        if file_manuscript_id == manuscript_id:
                            full_path = os.path.join(class_dir, filename)
                            manuscript_files[class_name].append(full_path)
        
        # Sub-sample files for each class
        for class_name, file_list in manuscript_files.items():
            if not file_list:
                continue
                
            target_count = plan['new_counts'].get(class_name, 0)
            if target_count >= len(file_list):
                continue  # Keep all files
            
            # Randomly select files to keep
            files_to_keep = random.sample(file_list, target_count)
            files_to_remove = [f for f in file_list if f not in files_to_keep]
            
            # Remove excess files
            for file_path in files_to_remove:
                os.remove(file_path)
            
            print(f"   {class_name}: {len(file_list)} → {len(files_to_keep)} files")

def update_features_database_after_subsampling():
    """Update features database to match sub-sampled files."""
    
    features_path = possumm_config.FEATURES_DB_PATH
    if not os.path.exists(features_path):
        print("No features database to update")
        return
    
    print(f"🗄️ Updating features database...")
    
    import pickle
    
    with open(features_path, 'rb') as f:
        features_db = pickle.load(f)
    
    original_count = len(features_db)
    
    # Remove entries for files that no longer exist
    updated_features_db = {}
    
    for file_path, features in features_db.items():
        if os.path.exists(file_path):
            updated_features_db[file_path] = features
        else:
            # Try to find by filename in current structure
            filename = os.path.basename(file_path)
            found = False
            
            for subset in ['train', 'validation', 'test']:
                for class_name in possumm_config.CLASS_NAMES:
                    potential_path = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset, class_name, filename)
                    if os.path.exists(potential_path):
                        features_copy = features.copy()
                        features_copy['subset'] = subset
                        features_copy['class'] = class_name
                        updated_features_db[potential_path] = features_copy
                        found = True
                        break
                if found:
                    break
    
    # Save updated database
    with open(features_path, 'wb') as f:
        pickle.dump(updated_features_db, f)
    
    print(f"   Updated: {original_count} → {len(updated_features_db)} entries")

def main():
    """Main sub-sampling pipeline."""
    
    print("📚 POSSUMM Manuscript Sub-sampling Tool")
    print("=" * 60)
    
    # Analyze current state
    manuscript_stats = analyze_manuscript_sizes()
    
    # Create sub-sampling strategy
    subsampling_plan = create_subsampling_strategy(
        manuscript_stats, 
        target_max_per_manuscript=500  # Adjustable parameter
    )
    
    # Show what would be affected
    manuscripts_to_subsample = [mid for mid, plan in subsampling_plan.items() 
                               if plan['action'] == 'subsample']
    
    if not manuscripts_to_subsample:
        print("✅ No manuscripts need sub-sampling!")
        return
    
    print(f"\n🎯 Summary:")
    print(f"   Manuscripts to sub-sample: {len(manuscripts_to_subsample)}")
    print(f"   Manuscripts to keep as-is: {len(subsampling_plan) - len(manuscripts_to_subsample)}")
    
    # Ask for confirmation
    print(f"\n❓ Proceed with sub-sampling?")
    print(f"   This will reduce dataset size and modify files")
    print(f"   A backup will be created first")
    
    response = input("Proceed? (y/N): ")
    
    if response.lower() == 'y':
        apply_subsampling(subsampling_plan, dry_run=False)
        update_features_database_after_subsampling()
        print(f"\n🎉 Sub-sampling complete!")
        print(f"   Run data_integrity_check.py to verify results")
    else:
        print(f"Aborted - no changes made")

if __name__ == "__main__":
    main()