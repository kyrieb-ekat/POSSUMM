#!/usr/bin/env python3
"""
Analyze the type of overlap we have - are these different crops or identical regions?
"""

import os
from collections import defaultdict
import backend.src.training.possumm_config as possumm_config

def extract_detailed_info(filename):
    """Extract detailed information from filename."""
    # Remove extension
    base_name = filename.replace('.jpg', '').replace('.jpeg', '').replace('.png', '')
    
    # Remove augmentation suffix
    if '_aug' in base_name:
        base_name = base_name.split('_aug')[0]
    
    info = {
        'filename': filename,
        'base_name': base_name,
        'manuscript_id': None,
        'page_id': None,
        'region_id': None
    }
    
    # Pattern 1: csg-0390_149.jp2_234
    if '.jp2_' in base_name:
        parts = base_name.split('.jp2_')
        info['manuscript_id'] = parts[0]  # csg-0390_149.jp2
        info['page_id'] = parts[0]  # Same as manuscript for single page
        info['region_id'] = parts[1] if len(parts) > 1 else None  # 234
        
    # Pattern 2: Salzinnes_022r_123
    elif '_' in base_name:
        parts = base_name.split('_')
        if len(parts) >= 2:
            info['manuscript_id'] = parts[0]  # Salzinnes
            info['page_id'] = f"{parts[0]}_{parts[1]}"  # Salzinnes_022r
            info['region_id'] = parts[2] if len(parts) > 2 else None  # 123
    
    # Pattern 3: Simple case
    else:
        info['manuscript_id'] = base_name
        info['page_id'] = base_name
        info['region_id'] = None
    
    return info

def analyze_overlap_patterns():
    """Analyze what kind of overlap we have."""
    print("🔍 Analyzing Overlap Patterns")
    print("=" * 50)
    
    # Collect all files by subset
    files_by_subset = defaultdict(list)
    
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
                    file_info = extract_detailed_info(filename)
                    file_info['subset'] = subset
                    file_info['class'] = class_name
                    file_info['full_path'] = os.path.join(class_dir, filename)
                    files_by_subset[subset].append(file_info)
    
    print("📊 Dataset Overview:")
    for subset, files in files_by_subset.items():
        print(f"   {subset}: {len(files)} files")
    
    # Group by different levels
    manuscript_groups = defaultdict(list)
    page_groups = defaultdict(list)
    region_groups = defaultdict(list)
    
    for subset, files in files_by_subset.items():
        for file_info in files:
            if file_info['manuscript_id']:
                manuscript_groups[file_info['manuscript_id']].append(file_info)
            if file_info['page_id']:
                page_groups[file_info['page_id']].append(file_info)
            if file_info['region_id']:
                region_key = f"{file_info['page_id']}_{file_info['region_id']}"
                region_groups[region_key].append(file_info)
    
    # Analyze manuscript overlap
    print("\n📖 Manuscript Level Analysis:")
    manuscript_overlaps = {group_id: files for group_id, files in manuscript_groups.items() 
                          if len(set(f['subset'] for f in files)) > 1}
    
    print(f"   Total manuscripts: {len(manuscript_groups)}")
    print(f"   Manuscripts spanning multiple subsets: {len(manuscript_overlaps)}")
    
    if len(manuscript_overlaps) > 0:
        print("   Sample manuscript overlaps:")
        for i, (manuscript_id, files) in enumerate(list(manuscript_overlaps.items())[:5]):
            subsets = set(f['subset'] for f in files)
            subset_counts = {subset: len([f for f in files if f['subset'] == subset]) 
                           for subset in subsets}
            print(f"      {manuscript_id}: {subset_counts}")
    
    # Analyze page overlap
    print("\n📄 Page Level Analysis:")
    page_overlaps = {group_id: files for group_id, files in page_groups.items() 
                    if len(set(f['subset'] for f in files)) > 1}
    
    print(f"   Total pages: {len(page_groups)}")
    print(f"   Pages spanning multiple subsets: {len(page_overlaps)}")
    
    if len(page_overlaps) > 0:
        print("   Sample page overlaps:")
        for i, (page_id, files) in enumerate(list(page_overlaps.items())[:10]):
            subsets = set(f['subset'] for f in files)
            subset_counts = {subset: len([f for f in files if f['subset'] == subset]) 
                           for subset in subsets}
            print(f"      {page_id}: {subset_counts}")
    
    # Analyze region overlap (most concerning for data leakage)
    print("\n🎯 Region Level Analysis:")
    region_overlaps = {group_id: files for group_id, files in region_groups.items() 
                      if len(set(f['subset'] for f in files)) > 1}
    
    print(f"   Total unique regions: {len(region_groups)}")
    print(f"   Regions spanning multiple subsets: {len(region_overlaps)}")
    
    if len(region_overlaps) > 0:
        print("   Sample region overlaps (THESE ARE CONCERNING):")
        for i, (region_id, files) in enumerate(list(region_overlaps.items())[:10]):
            subsets = set(f['subset'] for f in files)
            subset_counts = {subset: len([f for f in files if f['subset'] == subset]) 
                           for subset in subsets}
            print(f"      {region_id}: {subset_counts}")
            
            # Show actual filenames for first few
            if i < 3:
                print(f"         Files: {[f['filename'] for f in files]}")
    
    # Check for exact filename matches across subsets
    print("\n🔍 Exact Filename Analysis:")
    filename_groups = defaultdict(list)
    
    for subset, files in files_by_subset.items():
        for file_info in files:
            # Use base name (without augmentation)
            base_filename = file_info['base_name'] + '.jpg'
            filename_groups[base_filename].append(file_info)
    
    exact_filename_overlaps = {filename: files for filename, files in filename_groups.items() 
                              if len(set(f['subset'] for f in files)) > 1}
    
    print(f"   Exact filename matches across subsets: {len(exact_filename_overlaps)}")
    
    if len(exact_filename_overlaps) > 0:
        print("   Sample exact filename overlaps (DEFINITE DATA LEAKAGE):")
        for i, (filename, files) in enumerate(list(exact_filename_overlaps.items())[:10]):
            subsets = [f['subset'] for f in files]
            print(f"      {filename}: {subsets}")
    
    # Summary and recommendations
    print(f"\n💡 Data Leakage Assessment:")
    
    leakage_severity = "LOW"
    
    if len(exact_filename_overlaps) > 10:
        leakage_severity = "HIGH"
        print(f"   🚨 HIGH LEAKAGE: {len(exact_filename_overlaps)} exact filename matches")
    elif len(region_overlaps) > 50:
        leakage_severity = "MEDIUM"
        print(f"   ⚠️ MEDIUM LEAKAGE: {len(region_overlaps)} region overlaps")
    elif len(page_overlaps) > 100:
        leakage_severity = "LOW-MEDIUM"
        print(f"   ⚠️ LOW-MEDIUM: {len(page_overlaps)} page overlaps (might be OK for script classification)")
    else:
        print(f"   ✅ LOW LEAKAGE: Mostly manuscript-level overlap (good for script classification)")
    
    print(f"\n🎯 Recommendations:")
    
    if len(exact_filename_overlaps) > 0:
        print(f"   1. 🚨 URGENT: Remove exact filename duplicates ({len(exact_filename_overlaps)} cases)")
    
    if len(region_overlaps) > 20:
        print(f"   2. ⚠️ CONSIDER: Remove region-level overlaps ({len(region_overlaps)} cases)")
    
    if len(page_overlaps) > 50:
        print(f"   3. 💭 OPTIONAL: Consider page-level separation ({len(page_overlaps)} cases)")
        print(f"      (But this might be OK for script classification)")
    
    print(f"   4. ✅ KEEP: Manuscript-level overlap is beneficial for script learning")
    
    return {
        'leakage_severity': leakage_severity,
        'exact_filename_overlaps': len(exact_filename_overlaps),
        'region_overlaps': len(region_overlaps),
        'page_overlaps': len(page_overlaps),
        'manuscript_overlaps': len(manuscript_overlaps)
    }

def main():
    """Main analysis function."""
    results = analyze_overlap_patterns()
    
    print(f"\n🎯 CONCLUSION:")
    print(f"Current targeted fix (remove identical duplicates) will address: ")
    print(f"✅ Augmentation duplicates (major issue)")
    print(f"✅ Exact filename matches ({results['exact_filename_overlaps']} cases)")
    
    if results['leakage_severity'] in ['HIGH', 'MEDIUM']:
        print(f"❌ Will NOT fully address: {results['region_overlaps']} region overlaps")
        print(f"📋 Consider additional fix for region-level separation")
    else:
        print(f"✅ Should significantly reduce data leakage")
        print(f"📋 Remaining manuscript overlap is beneficial for script classification")

if __name__ == "__main__":
    main()