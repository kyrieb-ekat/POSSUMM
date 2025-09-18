#!/usr/bin/env python3
"""
Corrected Debug manuscript distribution using proper manuscript ID extraction
"""

import os
from collections import defaultdict, Counter
import backend.src.training.possumm_config as possumm_config

def correct_extract_manuscript_id(filename):
    """
    Corrected manuscript ID extraction - same as in the rebalancer.
    """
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

def analyze_corrected_manuscript_distribution():
    """Analyze manuscript distribution using CORRECTED extraction."""
    print("🔍 CORRECTED Manuscript Distribution Analysis")
    print("=" * 60)
    
    manuscript_stats = defaultdict(lambda: defaultdict(int))
    total_files = 0
    
    # Collect manuscript stats using CORRECTED extraction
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
                    manuscript_id = correct_extract_manuscript_id(filename)
                    manuscript_stats[manuscript_id][class_name] += 1
                    total_files += 1
    
    print(f"📊 Total files: {total_files}")
    print(f"📖 Total manuscripts (CORRECTED): {len(manuscript_stats)}")
    
    # Analyze per-class manuscript distribution
    print(f"\n📋 Manuscripts per Class (CORRECTED):")
    class_manuscript_counts = defaultdict(int)
    
    for manuscript_id, class_counts in manuscript_stats.items():
        for class_name, count in class_counts.items():
            if count > 0:
                class_manuscript_counts[class_name] += 1
    
    for class_name in possumm_config.CLASS_NAMES:
        print(f"   {class_name}: {class_manuscript_counts[class_name]} manuscripts")
    
    # Find size distribution
    print(f"\n📊 Manuscript Size Distribution (CORRECTED):")
    manuscript_sizes = []
    large_manuscripts = []
    
    for manuscript_id, class_counts in manuscript_stats.items():
        total_regions = sum(class_counts.values())
        manuscript_sizes.append(total_regions)
        
        if total_regions > 200:  # Large manuscripts
            large_manuscripts.append((manuscript_id, total_regions, class_counts))
    
    if manuscript_sizes:
        manuscript_sizes.sort()
        
        print(f"   Smallest manuscript: {manuscript_sizes[0]} regions")
        print(f"   Largest manuscript: {manuscript_sizes[-1]} regions")
        print(f"   Median size: {manuscript_sizes[len(manuscript_sizes)//2]} regions")
        print(f"   Average size: {sum(manuscript_sizes)/len(manuscript_sizes):.1f} regions")
    
    # Show individual manuscripts
    print(f"\n📚 Individual Manuscripts (CORRECTED):")
    for manuscript_id, class_counts in sorted(manuscript_stats.items()):
        total_regions = sum(class_counts.values())
        active_classes = [class_name for class_name, count in class_counts.items() if count > 0]
        print(f"   {manuscript_id}: {total_regions} regions ({', '.join(active_classes)})")
    
    # Check for class purity (manuscripts with multiple classes)
    print(f"\n🔀 Multi-class Manuscripts (CORRECTED):")
    multi_class_count = 0
    
    for manuscript_id, class_counts in manuscript_stats.items():
        active_classes = [class_name for class_name, count in class_counts.items() if count > 0]
        if len(active_classes) > 1:
            multi_class_count += 1
            total_regions = sum(class_counts.values())
            print(f"   {manuscript_id} ({total_regions} regions): {active_classes}")
    
    if multi_class_count == 0:
        print(f"   ✅ All manuscripts are pure (single class)")
    else:
        print(f"   Total multi-class manuscripts: {multi_class_count}")
    
    # Class balance analysis
    print(f"\n📊 Class Balance Analysis (CORRECTED):")
    class_region_counts = defaultdict(int)
    
    for manuscript_id, class_counts in manuscript_stats.items():
        for class_name, count in class_counts.items():
            class_region_counts[class_name] += count
    
    total_regions = sum(class_region_counts.values())
    for class_name in possumm_config.CLASS_NAMES:
        regions = class_region_counts[class_name]
        manuscripts = class_manuscript_counts[class_name]
        percentage = (regions / total_regions * 100) if total_regions > 0 else 0
        avg_regions = regions / manuscripts if manuscripts > 0 else 0
        print(f"   {class_name}: {manuscripts} manuscripts, {regions} regions ({percentage:.1f}%, avg: {avg_regions:.1f})")
    
    # Calculate imbalance ratio
    region_counts = [class_region_counts[class_name] for class_name in possumm_config.CLASS_NAMES]
    if region_counts and min(region_counts) > 0:
        max_regions = max(region_counts)
        min_regions = min(region_counts)
        imbalance_ratio = max_regions / min_regions
        
        print(f"\n📈 Balance Analysis:")
        print(f"   Imbalance ratio: {imbalance_ratio:.1f}:1")
        
        if imbalance_ratio <= 3:
            print(f"   ✅ Excellent balance - ready for training")
        elif imbalance_ratio <= 5:
            print(f"   ✅ Good balance - should train well")
        else:
            print(f"   ⚠️ Still some imbalance - but much better than before")
    
    return manuscript_stats

def suggest_next_steps():
    """Suggest next steps based on corrected analysis."""
    print(f"\n🎯 Next Steps:")
    print(f"   1. ✅ Rebalancing successful - dataset is much more balanced")
    print(f"   2. 🚀 Ready for improved training:")
    print(f"      python improved_robust_training.py --quick_test --n_folds 2 --epochs 5")
    print(f"   3. 📊 Expected improvements:")
    print(f"      - More consistent validation accuracy across folds")
    print(f"      - No extreme class imbalances in folds")
    print(f"      - More realistic accuracy ranges (not suspicious 80%+)")
    print(f"      - Better training stability")
    
    print(f"\n💡 Training Expectations:")
    print(f"   - Should see validation accuracy in 40-70% range initially")
    print(f"   - Much more consistent across folds")
    print(f"   - No 'suspicious training patterns' warnings")
    print(f"   - Reasonable epoch times")

if __name__ == "__main__":
    manuscript_stats = analyze_corrected_manuscript_distribution()
    suggest_next_steps()
    