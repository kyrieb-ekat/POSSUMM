#!/usr/bin/env python3
"""
Aggressive Square Class Rebalancer
Specifically targets Square class reduction to achieve better balance.
"""

import os
import shutil
import random
from collections import defaultdict, Counter
from pathlib import Path
import backend.src.training.possumm_config as possumm_config

def analyze_current_distribution():
    """Analyze current class distribution."""
    print("📊 CURRENT DISTRIBUTION ANALYSIS")
    print("=" * 50)
    
    class_counts = defaultdict(int)
    class_files = defaultdict(list)
    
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
            
            class_counts[class_name] += len(files)
            class_files[class_name].extend([os.path.join(class_dir, f) for f in files])
    
    total_files = sum(class_counts.values())
    
    print("Current Distribution:")
    for class_name in possumm_config.CLASS_NAMES:
        count = class_counts[class_name]
        percentage = (count / total_files * 100) if total_files > 0 else 0
        print(f"   {class_name}: {count} files ({percentage:.1f}%)")
    
    # Calculate current imbalance
    counts = [class_counts[name] for name in possumm_config.CLASS_NAMES]
    if counts and min(counts) > 0:
        imbalance = max(counts) / min(counts)
        print(f"\nCurrent imbalance ratio: {imbalance:.1f}:1")
        
        if imbalance > 2.0:
            print(f"❌ Still significant imbalance")
        else:
            print(f"✅ Good balance")
    
    return class_counts, class_files

def calculate_target_distribution(class_counts, target_ratio=1.5):
    """Calculate target distribution with aggressive Square reduction."""
    print(f"\n🎯 CALCULATING TARGET DISTRIBUTION")
    print("=" * 50)
    
    # Find the median count (excluding Square)
    other_counts = [class_counts[name] for name in possumm_config.CLASS_NAMES if name != 'square']
    median_count = sorted(other_counts)[len(other_counts)//2] if other_counts else 400
    
    # Target: Square should be at most target_ratio * median
    target_square = int(median_count * target_ratio)
    
    targets = {}
    for class_name in possumm_config.CLASS_NAMES:
        if class_name == 'square':
            targets[class_name] = min(target_square, class_counts[class_name])
        else:
            targets[class_name] = class_counts[class_name]  # Keep others as-is
    
    print(f"Target Distribution (max ratio {target_ratio}:1):")
    total_target = sum(targets.values())
    for class_name in possumm_config.CLASS_NAMES:
        target = targets[class_name]
        current = class_counts[class_name]
        percentage = (target / total_target * 100) if total_target > 0 else 0
        reduction = current - target
        
        if reduction > 0:
            print(f"   {class_name}: {target} files ({percentage:.1f}%) [REDUCE by {reduction}]")
        else:
            print(f"   {class_name}: {target} files ({percentage:.1f}%) [keep current]")
    
    # Calculate new imbalance
    target_counts = list(targets.values())
    if target_counts and min(target_counts) > 0:
        new_imbalance = max(target_counts) / min(target_counts)
        print(f"\nTarget imbalance ratio: {new_imbalance:.1f}:1")
    
    return targets

def extract_manuscript_id(filename):
    """Extract manuscript ID for preservation."""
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
    
    # Square manuscript patterns
    if base_name.startswith('CH'):
        return 'CH'
    if base_name.startswith('Salzinnes'):
        return 'Salzinnes'
    if base_name.startswith('nc'):
        return 'nc'
    
    # Other patterns
    if base_name.startswith('csg-'):
        return base_name.split('_')[0]
    if 'LeonAnt' in base_name:
        return 'LeonAnt8'
    if base_name.startswith('C32'):
        return 'C32'
    
    # Fallback
    parts = base_name.split('_')
    return parts[0] if parts else base_name

def smart_square_reduction(class_files, targets, class_counts):
    """Intelligently reduce Square class while preserving manuscript diversity."""
    print(f"\n🎯 SMART SQUARE REDUCTION")
    print("=" * 50)
    
    square_files = class_files['square']
    current_count = len(square_files)
    target_count = targets['square']
    reduction_needed = current_count - target_count
    
    if reduction_needed <= 0:
        print(f"   ✅ Square class already at target size")
        return []
    
    print(f"   Current Square files: {current_count}")
    print(f"   Target Square files: {target_count}")
    print(f"   Files to remove: {reduction_needed}")
    
    # Group files by manuscript
    manuscript_files = defaultdict(list)
    for file_path in square_files:
        manuscript_id = extract_manuscript_id(file_path)
        manuscript_files[manuscript_id].append(file_path)
    
    print(f"\n   Square manuscripts breakdown:")
    for manuscript_id, files in manuscript_files.items():
        print(f"      {manuscript_id}: {len(files)} files")
    
    # Strategy: Remove proportionally from each manuscript to preserve diversity
    files_to_remove = []
    
    for manuscript_id, files in manuscript_files.items():
        # Calculate how many to remove from this manuscript
        manuscript_proportion = len(files) / current_count
        manuscript_reduction = int(reduction_needed * manuscript_proportion)
        
        # Don't remove more than 70% from any manuscript
        max_removable = int(len(files) * 0.7)
        manuscript_reduction = min(manuscript_reduction, max_removable)
        
        if manuscript_reduction > 0:
            # Prefer removing augmented files first
            augmented_files = [f for f in files if 'aug' in os.path.basename(f)]
            original_files = [f for f in files if 'aug' not in os.path.basename(f)]
            
            to_remove_from_manuscript = []
            
            # Remove augmented files first
            if len(augmented_files) >= manuscript_reduction:
                to_remove_from_manuscript = random.sample(augmented_files, manuscript_reduction)
            else:
                # Remove all augmented, then some originals
                to_remove_from_manuscript = augmented_files.copy()
                remaining_needed = manuscript_reduction - len(augmented_files)
                if remaining_needed > 0 and original_files:
                    additional = random.sample(original_files, min(remaining_needed, len(original_files)))
                    to_remove_from_manuscript.extend(additional)
            
            files_to_remove.extend(to_remove_from_manuscript)
            print(f"      Removing {len(to_remove_from_manuscript)} from {manuscript_id}")
    
    # If we haven't removed enough, randomly remove more
    if len(files_to_remove) < reduction_needed:
        remaining_files = [f for f in square_files if f not in files_to_remove]
        additional_needed = reduction_needed - len(files_to_remove)
        if remaining_files:
            additional_removals = random.sample(remaining_files, min(additional_needed, len(remaining_files)))
            files_to_remove.extend(additional_removals)
    
    print(f"   Total files selected for removal: {len(files_to_remove)}")
    return files_to_remove

def perform_aggressive_rebalancing(target_ratio=1.5, backup=True):
    """Perform aggressive rebalancing focused on Square reduction."""
    print("🔥 AGGRESSIVE SQUARE REBALANCING")
    print("=" * 60)
    
    if backup:
        # Create backup
        backup_dir = os.path.join(os.path.dirname(possumm_config.PROCESSED_DATA_ROOT), 
                                 f"backup_before_aggressive_{target_ratio}x")
        if not os.path.exists(backup_dir):
            print(f"📦 Creating backup: {backup_dir}")
            shutil.copytree(possumm_config.PROCESSED_DATA_ROOT, backup_dir)
            print(f"   ✅ Backup created")
        else:
            print(f"   📦 Backup already exists: {backup_dir}")
    
    # Analyze current state
    class_counts, class_files = analyze_current_distribution()
    
    # Calculate targets
    targets = calculate_target_distribution(class_counts, target_ratio)
    
    # Perform rebalancing
    total_removed = 0
    
    for class_name in possumm_config.CLASS_NAMES:
        current_count = class_counts[class_name]
        target_count = targets[class_name]
        
        if current_count > target_count:
            if class_name == 'square':
                # Use smart reduction for Square
                files_to_remove = smart_square_reduction(class_files, targets, class_counts)
            else:
                # Simple random reduction for other classes (if needed)
                reduction_needed = current_count - target_count
                files_to_remove = random.sample(class_files[class_name], reduction_needed)
            
            # Remove the files
            for file_path in files_to_remove:
                try:
                    os.remove(file_path)
                    total_removed += 1
                except OSError as e:
                    print(f"   ⚠️ Failed to remove {file_path}: {e}")
    
    print(f"\n✅ REBALANCING COMPLETE")
    print(f"   Total files removed: {total_removed}")
    
    # Verify results
    print(f"\n📊 VERIFICATION")
    new_counts, _ = analyze_current_distribution()
    
    return new_counts

def main():
    """Main function with different target ratios."""
    print("🎯 Choose target balance ratio:")
    print("   1. Conservative (1.5:1) - Recommended")
    print("   2. Moderate (1.3:1)")
    print("   3. Aggressive (1.1:1)")
    print("   4. Custom ratio")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        target_ratio = 1.5
    elif choice == "2":
        target_ratio = 1.3
    elif choice == "3":
        target_ratio = 1.1
    elif choice == "4":
        try:
            target_ratio = float(input("Enter custom ratio (e.g., 1.2): "))
        except ValueError:
            print("Invalid input, using 1.5")
            target_ratio = 1.5
    else:
        print("Invalid choice, using conservative 1.5:1")
        target_ratio = 1.5
    
    print(f"\n🚀 Starting aggressive rebalancing with {target_ratio}:1 target...")
    
    # Set random seed for reproducibility
    random.seed(42)
    
    # Perform rebalancing
    final_counts = perform_aggressive_rebalancing(target_ratio=target_ratio)
    
    print(f"\n🎉 REBALANCING COMPLETE!")
    print(f"   Target ratio: {target_ratio}:1")
    print(f"   Ready for training with much better balance")
    print(f"\n🚀 Next step: python fixed_robust_training.py")

if __name__ == "__main__":
    main()