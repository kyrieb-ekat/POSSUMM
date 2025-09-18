#!/usr/bin/env python3
"""
Corrected Manuscript Rebalancer for POSSUMM
Uses proper manuscript ID extraction based on actual filename patterns.
"""

import os
import shutil
import random
import pickle
import numpy as np
from collections import defaultdict, Counter
from pathlib import Path
import backend.src.training.possumm_config as possumm_config

def correct_extract_manuscript_id(filename):
    """
    Corrected manuscript ID extraction based on actual POSSUMM filename patterns.
    
    Based on the investigation, your filenames follow these patterns:
    - St. Gall: csg-0390_033.jp2_20_aug2.jpg -> csg-0390
    - Hispanic: LeonAnt8_29v_064_region_201_{'hispanic':_True}_aug2.jpg -> LeonAnt8  
    - Others: Similar patterns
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
        return 'C32'  # This might be one of your 2 Beneventan manuscripts
    
    # Pattern 5: General fallback - take first meaningful part
    parts = base_name.split('_')
    if len(parts) > 0:
        # For other patterns, take the first part before underscore
        main_part = parts[0]
        
        # If it contains a dash, might be a compound identifier
        if '-' in main_part:
            # For patterns like "manuscript-id_page", take the whole manuscript-id part
            return main_part
        
        return main_part
    
    return base_name

class CorrectedManuscriptRebalancer:
    """Corrected rebalancer using proper manuscript identification."""
    
    def __init__(self, max_regions_per_manuscript=400):
        """
        Initialize with corrected manuscript identification.
        
        Args:
            max_regions_per_manuscript: Cap large manuscripts at this many regions
        """
        self.max_regions_per_manuscript = max_regions_per_manuscript
        self.manuscript_stats = None
        self.rebalancing_plan = None
        
    def analyze_corrected_distribution(self):
        """Analyze manuscript distribution using corrected extraction."""
        print("🔍 Analyzing CORRECTED Manuscript Distribution")
        print("=" * 60)
        
        self.manuscript_stats = defaultdict(lambda: defaultdict(int))
        
        # Collect manuscript stats with corrected extraction
        total_files = 0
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
                        self.manuscript_stats[manuscript_id][class_name] += 1
                        total_files += 1
        
        # Analyze corrected distribution
        print(f"📊 Corrected Analysis:")
        print(f"   Total files: {total_files}")
        print(f"   Total manuscripts (corrected): {len(self.manuscript_stats)}")
        
        # Per-class manuscript counts
        class_manuscript_counts = defaultdict(int)
        class_region_counts = defaultdict(int)
        
        for manuscript_id, class_counts in self.manuscript_stats.items():
            for class_name, count in class_counts.items():
                if count > 0:
                    class_manuscript_counts[class_name] += 1
                    class_region_counts[class_name] += count
        
        print(f"\n📋 CORRECTED Per-Class Distribution:")
        for class_name in possumm_config.CLASS_NAMES:
            manuscripts = class_manuscript_counts[class_name]
            regions = class_region_counts[class_name]
            avg_regions = regions / manuscripts if manuscripts > 0 else 0
            print(f"   {class_name}: {manuscripts} manuscripts, {regions} regions (avg: {avg_regions:.1f})")
        
        # Show individual manuscripts
        print(f"\n📚 Individual Manuscripts:")
        for manuscript_id, class_counts in sorted(self.manuscript_stats.items()):
            total_regions = sum(class_counts.values())
            active_classes = [class_name for class_name, count in class_counts.items() if count > 0]
            print(f"   {manuscript_id}: {total_regions} regions ({', '.join(active_classes)})")
            
            # Show breakdown if multiple classes
            if len(active_classes) > 1:
                for class_name, count in class_counts.items():
                    if count > 0:
                        print(f"      {class_name}: {count}")
        
        # Size analysis
        manuscript_sizes = [sum(class_counts.values()) for class_counts in self.manuscript_stats.values()]
        if manuscript_sizes:
            print(f"\n📊 Manuscript Size Distribution:")
            print(f"   Smallest: {min(manuscript_sizes)} regions")
            print(f"   Largest: {max(manuscript_sizes)} regions")
            print(f"   Average: {np.mean(manuscript_sizes):.1f} regions")
            print(f"   Median: {np.median(manuscript_sizes):.1f} regions")
        
        return class_manuscript_counts, class_region_counts
    
    def create_corrected_rebalancing_plan(self):
        """Create rebalancing plan based on corrected manuscript identification."""
        print(f"\n🎯 Creating CORRECTED Rebalancing Plan")
        print("=" * 60)
        
        if self.manuscript_stats is None:
            self.analyze_corrected_distribution()
        
        self.rebalancing_plan = {
            'manuscript_subsampling': {},
            'class_analysis': {},
            'summary': {}
        }
        
        # 1. Identify manuscripts that need subsampling
        print(f"1. Manuscripts exceeding {self.max_regions_per_manuscript} regions:")
        
        total_regions_before = 0
        total_regions_after = 0
        
        for manuscript_id, class_counts in self.manuscript_stats.items():
            total_regions = sum(class_counts.values())
            total_regions_before += total_regions
            
            if total_regions > self.max_regions_per_manuscript:
                # Calculate subsampling ratio
                ratio = self.max_regions_per_manuscript / total_regions
                
                new_counts = {}
                for class_name, count in class_counts.items():
                    if count > 0:
                        new_count = max(1, int(count * ratio))
                        new_counts[class_name] = new_count
                
                self.rebalancing_plan['manuscript_subsampling'][manuscript_id] = {
                    'original_total': total_regions,
                    'new_total': sum(new_counts.values()),
                    'ratio': ratio,
                    'original_counts': class_counts.copy(),
                    'new_counts': new_counts
                }
                
                total_regions_after += sum(new_counts.values())
                
                print(f"   📚 {manuscript_id}: {total_regions} → {sum(new_counts.values())} regions (ratio: {ratio:.3f})")
                for class_name, count in class_counts.items():
                    if count > 0:
                        new_count = new_counts.get(class_name, 0)
                        print(f"      {class_name}: {count} → {new_count}")
            else:
                total_regions_after += total_regions
        
        # 2. Calculate post-subsampling class distribution
        print(f"\n2. Post-Subsampling Class Distribution:")
        
        post_subsample_counts = defaultdict(int)
        post_subsample_manuscripts = defaultdict(int)
        
        for manuscript_id, class_counts in self.manuscript_stats.items():
            if manuscript_id in self.rebalancing_plan['manuscript_subsampling']:
                counts_to_use = self.rebalancing_plan['manuscript_subsampling'][manuscript_id]['new_counts']
            else:
                counts_to_use = class_counts
            
            for class_name, count in counts_to_use.items():
                if count > 0:
                    post_subsample_counts[class_name] += count
                    post_subsample_manuscripts[class_name] += 1
        
        for class_name in possumm_config.CLASS_NAMES:
            manuscripts = post_subsample_manuscripts[class_name]
            regions = post_subsample_counts[class_name]
            avg_regions = regions / manuscripts if manuscripts > 0 else 0
            
            self.rebalancing_plan['class_analysis'][class_name] = {
                'manuscripts': manuscripts,
                'regions': regions,
                'avg_regions_per_manuscript': avg_regions
            }
            
            print(f"   {class_name}: {manuscripts} manuscripts, {regions} regions (avg: {avg_regions:.1f})")
        
        # 3. Calculate class balance
        region_counts = [post_subsample_counts[class_name] for class_name in possumm_config.CLASS_NAMES]
        if region_counts and min(region_counts) > 0:
            max_regions = max(region_counts)
            min_regions = min(region_counts)
            imbalance_ratio = max_regions / min_regions
            
            print(f"\n📊 Class Balance Analysis:")
            print(f"   Imbalance ratio: {imbalance_ratio:.1f}:1")
            
            if imbalance_ratio <= 3:
                print(f"   ✅ Good balance - no augmentation needed")
                augmentation_needed = False
            elif imbalance_ratio <= 5:
                print(f"   ⚠️ Moderate imbalance - light augmentation recommended")
                augmentation_needed = True
            else:
                print(f"   ❌ Severe imbalance - aggressive augmentation needed")
                augmentation_needed = True
        else:
            imbalance_ratio = float('inf')
            augmentation_needed = True
        
        # 4. Summary
        self.rebalancing_plan['summary'] = {
            'manuscripts_to_subsample': len(self.rebalancing_plan['manuscript_subsampling']),
            'total_regions_before': total_regions_before,
            'total_regions_after': total_regions_after,
            'regions_removed': total_regions_before - total_regions_after,
            'imbalance_ratio': imbalance_ratio,
            'augmentation_needed': augmentation_needed
        }
        
        print(f"\n📋 Rebalancing Summary:")
        print(f"   Manuscripts to subsample: {self.rebalancing_plan['summary']['manuscripts_to_subsample']}")
        print(f"   Total regions: {total_regions_before} → {total_regions_after}")
        print(f"   Regions removed: {self.rebalancing_plan['summary']['regions_removed']}")
        print(f"   Final imbalance ratio: {imbalance_ratio:.1f}:1")
        print(f"   Augmentation needed: {augmentation_needed}")
        
        return self.rebalancing_plan
    
    def apply_corrected_subsampling(self, dry_run=True):
        """Apply subsampling using corrected manuscript identification."""
        if not self.rebalancing_plan or not self.rebalancing_plan['manuscript_subsampling']:
            print("✅ No subsampling needed!")
            return True
        
        print(f"\n🔧 Applying Corrected Subsampling (dry_run={dry_run})")
        print("=" * 60)
        
        if not dry_run:
            # Create backup
            backup_dir = possumm_config.PROCESSED_DATA_ROOT + "_backup_before_corrected_rebalancing"
            if not os.path.exists(backup_dir):
                shutil.copytree(possumm_config.PROCESSED_DATA_ROOT, backup_dir)
                print(f"📦 Backup created: {backup_dir}")
        
        random.seed(42)  # Reproducible sampling
        
        for manuscript_id, plan in self.rebalancing_plan['manuscript_subsampling'].items():
            print(f"\n📚 Processing {manuscript_id}:")
            print(f"   {plan['original_total']} → {plan['new_total']} regions")
            
            if dry_run:
                for class_name, new_count in plan['new_counts'].items():
                    original_count = plan['original_counts'][class_name]
                    if original_count > 0:
                        print(f"   {class_name}: {original_count} → {new_count}")
                continue
            
            # Collect all files for this manuscript using corrected extraction
            manuscript_files = defaultdict(list)
            
            for subset in ['train', 'validation', 'test']:
                subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
                
                for class_name in possumm_config.CLASS_NAMES:
                    class_dir = os.path.join(subset_dir, class_name)
                    if not os.path.exists(class_dir):
                        continue
                    
                    for filename in os.listdir(class_dir):
                        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                            file_manuscript_id = correct_extract_manuscript_id(filename)
                            if file_manuscript_id == manuscript_id:
                                full_path = os.path.join(class_dir, filename)
                                manuscript_files[class_name].append(full_path)
            
            # Subsample files for each class
            for class_name, file_list in manuscript_files.items():
                if not file_list:
                    continue
                    
                target_count = plan['new_counts'].get(class_name, 0)
                original_count = len(file_list)
                
                print(f"   {class_name}: found {original_count} files, target {target_count}")
                
                if target_count >= original_count:
                    print(f"      Keeping all {original_count} files")
                    continue  # Keep all files
                
                # Randomly select files to keep
                files_to_keep = random.sample(file_list, target_count)
                files_to_remove = [f for f in file_list if f not in files_to_keep]
                
                # Remove excess files
                for file_path in files_to_remove:
                    os.remove(file_path)
                
                print(f"      Removed {len(files_to_remove)} files, kept {len(files_to_keep)}")
        
        return True
    
    def update_features_database_corrected(self):
        """Update features database after corrected rebalancing."""
        print(f"\n🗄️ Updating Features Database")
        print("=" * 60)
        
        features_path = possumm_config.FEATURES_DB_PATH
        if not os.path.exists(features_path):
            print("No features database to update")
            return True
        
        with open(features_path, 'rb') as f:
            features_db = pickle.load(f)
        
        original_count = len(features_db)
        print(f"Original features DB: {original_count} entries")
        
        # Remove entries for files that no longer exist
        updated_features_db = {}
        removed_count = 0
        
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
                
                if not found:
                    removed_count += 1
        
        # Save updated database
        with open(features_path, 'wb') as f:
            pickle.dump(updated_features_db, f)
        
        print(f"Updated features DB:")
        print(f"   Removed: {removed_count} entries")
        print(f"   Final total: {len(updated_features_db)} entries")
        
        return True
    
    def run_corrected_rebalancing(self, dry_run=True):
        """Run the complete corrected rebalancing pipeline."""
        print("🚀 POSSUMM Corrected Manuscript Rebalancing")
        print("=" * 80)
        
        if dry_run:
            print("🧪 DRY RUN MODE - No files will be modified")
        
        # Step 1: Analyze with corrected extraction
        print("\n" + "="*80)
        self.analyze_corrected_distribution()
        
        # Step 2: Create corrected rebalancing plan
        print("\n" + "="*80)
        self.create_corrected_rebalancing_plan()
        
        # Step 3: Apply subsampling
        print("\n" + "="*80)
        if not self.apply_corrected_subsampling(dry_run=dry_run):
            print("❌ Subsampling failed")
            return False
        
        # Step 4: Update features database
        if not dry_run:
            print("\n" + "="*80)
            if not self.update_features_database_corrected():
                print("❌ Features database update failed")
                return False
        
        # Step 5: Final summary
        if not dry_run:
            print(f"\n🎉 Corrected Rebalancing Complete!")
            print("=" * 80)
            print("✅ Results should now show:")
            print("   - St. Gall: 1 manuscript (csg-0390)")
            print("   - Hispanic: 1 manuscript (LeonAnt8)")  
            print("   - Beneventan: ~2 manuscripts")
            print("   - Square: ~3 manuscripts")
            print("\nNext steps:")
            print("1. Run debug_manuscript_distribution.py to verify corrections")
            print("2. Run improved_robust_training.py for balanced training")
        else:
            print(f"\n✅ Dry run complete!")
            print("The corrected analysis should match your actual manuscript count.")
            print("Run with --apply to make the changes.")
        
        return True

def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Corrected POSSUMM manuscript rebalancing")
    parser.add_argument('--dry_run', action='store_true', default=True, help='Dry run mode (default)')
    parser.add_argument('--apply', action='store_true', help='Actually apply changes')
    parser.add_argument('--max_regions', type=int, default=400, help='Max regions per manuscript')
    parser.add_argument('--analyze_only', action='store_true', help='Only analyze, no rebalancing')
    
    args = parser.parse_args()
    
    # Create corrected rebalancer
    rebalancer = CorrectedManuscriptRebalancer(
        max_regions_per_manuscript=args.max_regions
    )
    
    if args.analyze_only:
        print("🔍 Analysis Only Mode")
        rebalancer.analyze_corrected_distribution()
        return 0
    
    # Run corrected rebalancing
    dry_run = not args.apply
    success = rebalancer.run_corrected_rebalancing(dry_run=dry_run)
    
    if success:
        print(f"\n🎯 Next Steps:")
        print(f"1. If the analysis looks correct, run with --apply")
        print(f"2. Test with improved_robust_training.py --quick_test")
        print(f"3. Compare results with previous training runs")
        return 0
    else:
        return 1

if __name__ == "__main__":
    exit(main())