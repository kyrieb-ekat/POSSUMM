#!/usr/bin/env python3
"""
Manuscript ID Extraction Investigator
Analyze actual filenames to understand the real manuscript organization.
"""

import os
import re
from collections import defaultdict, Counter
import backend.src.training.possumm_config as possumm_config

class ManuscriptIDInvestigator:
    """Investigate actual filename patterns to understand manuscript organization."""
    
    def __init__(self):
        self.filename_patterns = defaultdict(list)
        self.manuscript_candidates = defaultdict(set)
        self.all_files = []
        
    def collect_all_filenames(self):
        """Collect all filenames from the dataset."""
        print("🔍 Collecting All Filenames")
        print("=" * 50)
        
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
                        self.all_files.append({
                            'filename': filename,
                            'subset': subset,
                            'class': class_name,
                            'full_path': os.path.join(class_dir, filename)
                        })
        
        print(f"📊 Collected {len(self.all_files)} files")
        return self.all_files
    
    def analyze_filename_patterns(self):
        """Analyze patterns in filenames to understand structure."""
        print(f"\n📋 Analyzing Filename Patterns")
        print("=" * 50)
        
        # Different pattern categories
        patterns = {
            'contains_MS': [],
            'contains_jp2': [],
            'contains_dash': [],
            'contains_underscore': [],
            'starts_with_letter': [],
            'starts_with_number': [],
            'augmented': [],
            'simple_names': []
        }
        
        for file_info in self.all_files:
            filename = file_info['filename']
            
            # Remove extension for analysis
            base_name = filename
            for ext in ['.jpg', '.jpeg', '.png']:
                if base_name.lower().endswith(ext):
                    base_name = base_name[:-len(ext)]
                    break
            
            # Categorize by patterns
            if 'MS' in filename:
                patterns['contains_MS'].append(file_info)
            
            if '.jp2' in filename:
                patterns['contains_jp2'].append(file_info)
            
            if '-' in filename:
                patterns['contains_dash'].append(file_info)
            
            if '_' in filename:
                patterns['contains_underscore'].append(file_info)
            
            if filename[0].isalpha():
                patterns['starts_with_letter'].append(file_info)
            
            if filename[0].isdigit():
                patterns['starts_with_number'].append(file_info)
            
            if 'aug' in filename.lower():
                patterns['augmented'].append(file_info)
            
            # Simple names (no special separators)
            if '_' not in filename and '-' not in filename and 'MS' not in filename:
                patterns['simple_names'].append(file_info)
        
        # Report pattern frequencies
        print("📊 Pattern Frequencies:")
        for pattern_name, files in patterns.items():
            print(f"   {pattern_name}: {len(files)} files")
            if len(files) <= 10 and len(files) > 0:
                print(f"      Examples: {[f['filename'] for f in files[:5]]}")
            elif len(files) > 10:
                print(f"      Examples: {[f['filename'] for f in files[:3]]}...")
        
        return patterns
    
    def test_extraction_methods(self):
        """Test different manuscript ID extraction methods."""
        print(f"\n🧪 Testing Manuscript ID Extraction Methods")
        print("=" * 50)
        
        # Method 1: Current implementation
        def method1_current(filename):
            """Current method from the codebase."""
            base_name = filename
            if '_aug' in base_name:
                base_name = base_name.split('_aug')[0]
            
            if '.jp2_' in base_name:
                return base_name.split('.jp2_')[0] + '.jp2'
            
            parts = base_name.replace('.jpg', '').split('_')
            if len(parts) >= 2 and '-' in parts[1]:
                return '_'.join(parts[:2])
            
            return parts[0] if parts else base_name
        
        # Method 2: Focus on manuscript-like identifiers
        def method2_manuscript_focused(filename):
            """Focus on actual manuscript identifiers."""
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
            
            # Pattern: Something_MS_Number
            if '_MS_' in base_name:
                parts = base_name.split('_')
                try:
                    ms_idx = parts.index('MS')
                    if ms_idx + 1 < len(parts):
                        return '_'.join(parts[:ms_idx+2])  # Include up to MS_Number
                except:
                    pass
            
            # Pattern: Library-Manuscript-Page (e.g., "Bodleian-Library-MS-Canon-Liturg-342_00230_fol-112v")
            if 'Bodleian' in base_name or 'Library' in base_name:
                # Split by underscore and take meaningful parts
                parts = base_name.split('_')
                if len(parts) > 0:
                    # Take everything before page/folio indicators
                    main_part = parts[0]
                    if len(parts) > 1 and not any(x in parts[1] for x in ['fol', 'page', 'r', 'v']) and parts[1].isdigit():
                        main_part += '_' + parts[1]
                    return main_part
            
            # Pattern: Simple manuscript codes (CH, LeonAnt8, etc.)
            if len(base_name) <= 10 and not '_' in base_name:
                return base_name
            
            # Pattern: Complex with underscores - take first meaningful part
            parts = base_name.split('_')
            if len(parts) >= 2:
                # If second part looks like page/folio info, just take first part
                if any(indicator in parts[1].lower() for indicator in ['fol', 'page', 'r', 'v']) or parts[1].isdigit():
                    return parts[0]
                # Otherwise take first two parts
                return '_'.join(parts[:2])
            
            return parts[0] if parts else base_name
        
        # Method 3: Regular expression based
        def method3_regex(filename):
            """Use regex to identify manuscript patterns."""
            base_name = filename
            # Remove extensions and augmentation markers
            base_name = re.sub(r'\.(jpg|jpeg|png)$', '', base_name, flags=re.IGNORECASE)
            base_name = re.sub(r'_aug\d*$', '', base_name)
            base_name = re.sub(r'_rebalance_aug\d*$', '', base_name)
            
            # Pattern 1: Manuscript_MS_Number
            ms_match = re.match(r'([^_]+_MS_\d+)', base_name)
            if ms_match:
                return ms_match.group(1)
            
            # Pattern 2: Library names
            if re.match(r'(Bodleian|Library)', base_name):
                # Take everything before the first numeric part
                match = re.match(r'([^_]+(?:_[^_]*)*?)_\d+', base_name)
                if match:
                    return match.group(1)
            
            # Pattern 3: Simple codes
            if re.match(r'^[A-Za-z]+\d*$', base_name):
                return base_name
            
            # Pattern 4: Complex with folio/page info
            folio_match = re.match(r'([^_]+(?:_[^_]*)*?)_(?:\d+_)?(?:fol|page|r|v)', base_name, re.IGNORECASE)
            if folio_match:
                return folio_match.group(1)
            
            # Fallback: first part before underscore
            return base_name.split('_')[0]
        
        # Test all methods on sample files
        test_methods = [
            ("Current Method", method1_current),
            ("Manuscript Focused", method2_manuscript_focused),
            ("Regex Based", method3_regex)
        ]
        
        # Test on a diverse sample of files
        sample_files = []
        
        # Get examples of different patterns
        pattern_examples = {
            'MS_pattern': [f for f in self.all_files if 'MS' in f['filename']][:5],
            'Bodleian_pattern': [f for f in self.all_files if 'Bodleian' in f['filename']][:5],
            'simple_pattern': [f for f in self.all_files if len(f['filename'].split('_')) <= 2][:5],
            'complex_pattern': [f for f in self.all_files if len(f['filename'].split('_')) > 3][:5],
            'dash_pattern': [f for f in self.all_files if '-' in f['filename']][:5]
        }
        
        for pattern_name, files in pattern_examples.items():
            sample_files.extend(files)
        
        # Remove duplicates
        seen = set()
        unique_samples = []
        for f in sample_files:
            if f['filename'] not in seen:
                unique_samples.append(f)
                seen.add(f['filename'])
        
        print(f"🧪 Testing on {len(unique_samples)} sample files:")
        
        method_results = {method_name: defaultdict(list) for method_name, _ in test_methods}
        
        for file_info in unique_samples[:20]:  # Test on first 20
            filename = file_info['filename']
            print(f"\n📄 File: {filename}")
            print(f"   Class: {file_info['class']}")
            
            for method_name, method_func in test_methods:
                try:
                    manuscript_id = method_func(filename)
                    method_results[method_name][manuscript_id].append(filename)
                    print(f"   {method_name}: '{manuscript_id}'")
                except Exception as e:
                    print(f"   {method_name}: ERROR - {e}")
        
        # Analyze results
        print(f"\n📊 Method Comparison:")
        for method_name in method_results:
            unique_manuscripts = len(method_results[method_name])
            total_files = sum(len(files) for files in method_results[method_name].values())
            avg_files_per_manuscript = total_files / unique_manuscripts if unique_manuscripts > 0 else 0
            
            print(f"\n{method_name}:")
            print(f"   Unique manuscripts: {unique_manuscripts}")
            print(f"   Average files per manuscript: {avg_files_per_manuscript:.1f}")
            
            # Show manuscript distribution
            manuscript_sizes = [len(files) for files in method_results[method_name].values()]
            if manuscript_sizes:
                print(f"   Manuscript sizes: min={min(manuscript_sizes)}, max={max(manuscript_sizes)}, avg={sum(manuscript_sizes)/len(manuscript_sizes):.1f}")
            
            # Show some examples
            print(f"   Examples:")
            for manuscript_id, files in list(method_results[method_name].items())[:5]:
                print(f"      '{manuscript_id}': {len(files)} files")
                if len(files) <= 3:
                    print(f"         {files}")
                else:
                    print(f"         {files[:2]}... (+{len(files)-2} more)")
        
        return method_results
    
    def analyze_actual_manuscript_sources(self):
        """Try to understand the actual manuscript sources from filename patterns."""
        print(f"\n📚 Analyzing Actual Manuscript Sources")
        print("=" * 50)
        
        # Look for common manuscript/library patterns
        manuscript_indicators = {
            'library_patterns': [],
            'ms_patterns': [],
            'folio_patterns': [],
            'simple_codes': [],
            'unknown_patterns': []
        }
        
        for file_info in self.all_files:
            filename = file_info['filename']
            
            if 'Bodleian' in filename or 'Library' in filename:
                manuscript_indicators['library_patterns'].append(file_info)
            elif 'MS' in filename:
                manuscript_indicators['ms_patterns'].append(file_info)
            elif any(x in filename.lower() for x in ['fol', 'page', 'r', 'v']):
                manuscript_indicators['folio_patterns'].append(file_info)
            elif len(filename.split('_')) <= 2 and len(filename.split('-')) <= 2:
                manuscript_indicators['simple_codes'].append(file_info)
            else:
                manuscript_indicators['unknown_patterns'].append(file_info)
        
        print("📋 Manuscript Source Patterns:")
        for pattern_type, files in manuscript_indicators.items():
            print(f"\n{pattern_type}: {len(files)} files")
            
            if files:
                # Show unique examples
                unique_examples = list(set([f['filename'] for f in files[:10]]))
                for example in unique_examples[:5]:
                    print(f"   {example}")
                if len(unique_examples) > 5:
                    print(f"   ... and {len(unique_examples)-5} more unique patterns")
        
        return manuscript_indicators
    
    def recommend_best_extraction_method(self):
        """Recommend the best manuscript ID extraction method."""
        print(f"\n💡 Recommendations")
        print("=" * 50)
        
        # Analyze the data we've collected
        total_files = len(self.all_files)
        
        # Count different pattern types
        has_ms = len([f for f in self.all_files if 'MS' in f['filename']])
        has_bodleian = len([f for f in self.all_files if 'Bodleian' in f['filename']])
        has_simple = len([f for f in self.all_files if len(f['filename'].split('_')) <= 2])
        has_complex = total_files - has_simple
        
        print(f"📊 Dataset Composition:")
        print(f"   Files with 'MS': {has_ms} ({has_ms/total_files*100:.1f}%)")
        print(f"   Files with 'Bodleian': {has_bodleian} ({has_bodleian/total_files*100:.1f}%)")
        print(f"   Simple filenames: {has_simple} ({has_simple/total_files*100:.1f}%)")
        print(f"   Complex filenames: {has_complex} ({has_complex/total_files*100:.1f}%)")
        
        print(f"\n🎯 Recommended Approach:")
        
        if has_bodleian > total_files * 0.3:
            print(f"   - Many Bodleian Library manuscripts detected")
            print(f"   - Use library-aware extraction method")
        
        if has_ms > total_files * 0.3:
            print(f"   - Many MS-coded manuscripts detected")
            print(f"   - Use MS-pattern extraction method")
        
        if has_simple > total_files * 0.5:
            print(f"   - Many simple filenames detected")
            print(f"   - Use simple prefix extraction")
        
        print(f"\n🔧 Suggested improved extraction function:")
        print(f"""
def improved_extract_manuscript_id(filename):
    '''Improved manuscript ID extraction based on actual data patterns.'''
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
    
    # Method based on your data patterns:
    """)
        
        if has_bodleian > total_files * 0.2:
            print(f"""    # Handle Bodleian Library manuscripts
    if 'Bodleian' in base_name or 'Library' in base_name:
        parts = base_name.split('_')
        # Take main manuscript identifier, exclude page numbers
        if len(parts) > 1 and parts[1].isdigit():
            return parts[0]
        return '_'.join(parts[:2]) if len(parts) > 1 else parts[0]
    """)
        
        if has_ms > total_files * 0.2:
            print(f"""    # Handle MS-pattern manuscripts
    if '_MS_' in base_name:
        parts = base_name.split('_')
        try:
            ms_idx = parts.index('MS')
            return '_'.join(parts[:ms_idx+2])  # Include MS and number
        except:
            pass
    """)
        
        print(f"""    # Handle simple patterns
    parts = base_name.split('_')
    if len(parts) <= 2:
        return base_name
    
    # Handle complex patterns - take first meaningful part
    if len(parts) > 2:
        # If second part looks like page info, just take first
        if parts[1].isdigit() or any(x in parts[1].lower() for x in ['fol', 'page', 'r', 'v']):
            return parts[0]
        return '_'.join(parts[:2])
    
    return parts[0] if parts else base_name
        """)
    
    def run_full_investigation(self):
        """Run the complete investigation."""
        print("🔍 POSSUMM Manuscript ID Investigation")
        print("=" * 60)
        
        # Step 1: Collect all filenames
        self.collect_all_filenames()
        
        # Step 2: Analyze patterns
        patterns = self.analyze_filename_patterns()
        
        # Step 3: Test extraction methods
        method_results = self.test_extraction_methods()
        
        # Step 4: Analyze actual sources
        source_patterns = self.analyze_actual_manuscript_sources()
        
        # Step 5: Make recommendations
        self.recommend_best_extraction_method()
        
        return {
            'files': self.all_files,
            'patterns': patterns,
            'method_results': method_results,
            'source_patterns': source_patterns
        }

def main():
    """Main entry point."""
    investigator = ManuscriptIDInvestigator()
    results = investigator.run_full_investigation()
    
    print(f"\n🎉 Investigation Complete!")
    print(f"   Analyzed {len(results['files'])} files")
    print(f"   Found {len(results['patterns'])} pattern types")
    print(f"\nNext steps:")
    print(f"   1. Review the recommended extraction method above")
    print(f"   2. Update the manuscript ID extraction in your rebalancer")
    print(f"   3. Run the rebalancer with the improved method")
    print(f"   4. Verify the results make sense for your actual manuscript sources")

if __name__ == "__main__":
    main()