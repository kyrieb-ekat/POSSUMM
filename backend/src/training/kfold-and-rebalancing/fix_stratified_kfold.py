#!/usr/bin/env python3
"""
Quick fix to replace GroupKFold with StratifiedKFold in robust_training.py
"""

import os
import shutil

def backup_and_fix_training_script():
    """Backup current training script and apply StratifiedKFold fix."""
    
    training_script = "robust_training.py"
    backup_script = "robust_training_backup.py"
    
    # Create backup
    if os.path.exists(training_script):
        shutil.copy2(training_script, backup_script)
        print(f"✅ Backup created: {backup_script}")
    
    # Read current file
    with open(training_script, 'r') as f:
        content = f.read()
    
    # Apply fixes
    fixes_applied = []
    
    # Fix 1: Replace GroupKFold with StratifiedKFold
    if "GroupKFold" in content:
        content = content.replace(
            "from sklearn.model_selection import GroupKFold, KFold",
            "from sklearn.model_selection import StratifiedKFold, KFold"
        )
        content = content.replace("GroupKFold", "StratifiedKFold")
        fixes_applied.append("Replaced GroupKFold with StratifiedKFold")
    
    # Fix 2: Remove manuscript ID extraction logic
    groupkfold_section = """    # Try to use GroupKFold if we can extract manuscript IDs
    def extract_manuscript_id(image_path):
        filename = os.path.basename(image_path)
        # Simple extraction - take first two parts separated by underscores
        parts = filename.split('_')
        return '_'.join(parts[:2]) if len(parts) > 1 else parts[0]
    
    try:
        manuscript_ids = [extract_manuscript_id(path) for path in all_image_paths]
        unique_manuscripts = set(manuscript_ids)
        
        if len(unique_manuscripts) >= n_folds:
            print(f"   Using GroupKFold with {len(unique_manuscripts)} manuscripts")
            kfold = GroupKFold(n_splits=n_folds)
            splits = list(kfold.split(all_image_paths, all_labels, groups=manuscript_ids))
        else:
            print(f"   Not enough manuscripts for GroupKFold, using regular KFold")
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
            splits = list(kfold.split(all_image_paths, all_labels))
    except Exception as e:
        print(f"   GroupKFold failed, using regular KFold: {e}")
        kfold = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        splits = list(kfold.split(all_image_paths, all_labels))"""
    
    stratified_section = """    # Use StratifiedKFold for balanced class distribution per fold
    print(f"   Using StratifiedKFold for balanced class distribution")
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    splits = list(kfold.split(all_image_paths, all_labels))"""
    
    if groupkfold_section.strip() in content:
        content = content.replace(groupkfold_section, stratified_section)
        fixes_applied.append("Replaced GroupKFold logic with StratifiedKFold")
    
    # Fix 3: Cap extreme class weights
    old_weight_calc = "weight = np.sqrt(max_count / count)"
    new_weight_calc = "weight = min(2.0, np.sqrt(max_count / count))  # Cap at 2x max"
    
    if old_weight_calc in content:
        content = content.replace(old_weight_calc, new_weight_calc)
        fixes_applied.append("Capped class weights at 2.0x maximum")
    
    # Fix 4: Add warning about extreme imbalance
    warning_code = '''    
    # Check for extreme class imbalance in this fold
    min_class_count = min(train_class_dist.values()) if train_class_dist else 1
    max_class_count = max(train_class_dist.values()) if train_class_dist else 1
    imbalance_ratio = max_class_count / min_class_count if min_class_count > 0 else 1
    
    if imbalance_ratio > 10:
        print(f"   ⚠️ WARNING: Extreme class imbalance in fold {fold_idx + 1}: {imbalance_ratio:.1f}:1 ratio")
        print(f"   📋 This may indicate problems with fold splitting strategy")
    '''
    
    # Insert warning after class distribution printing
    insertion_point = "        print(f\"      {class_name}: {count} ({percentage:.1f}%)\")"
    if insertion_point in content and warning_code.strip() not in content:
        content = content.replace(
            insertion_point + "\n",
            insertion_point + "\n" + warning_code + "\n"
        )
        fixes_applied.append("Added extreme imbalance warning")
    
    # Write fixed file
    with open(training_script, 'w') as f:
        f.write(content)
    
    print(f"\n🔧 Applied fixes to {training_script}:")
    for fix in fixes_applied:
        print(f"   ✅ {fix}")
    
    if not fixes_applied:
        print(f"   ⚠️ No fixes applied - file may already be updated")
    
    print(f"\n📋 Next steps:")
    print(f"   1. Run the fixed training script")
    print(f"   2. Expect much more balanced folds")
    print(f"   3. Should see more stable training behavior")

if __name__ == "__main__":
    backup_and_fix_training_script()