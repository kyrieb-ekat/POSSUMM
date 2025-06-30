#!/usr/bin/env python3
"""
Feature Database Migration Script
Migrate existing 6-feature databases to enhanced feature format.
"""

import os
import pickle
import argparse
from PIL import Image
from enhanced_feature_extraction import extract_enhanced_paleographic_features, get_feature_count

def migrate_features_database(old_db_path: str, output_path: str, dataset_type: str = 'global'):
    """
    Migrate an old features database to enhanced format.
    
    Args:
        old_db_path: Path to existing features database
        output_path: Path for new enhanced database
        dataset_type: Target dataset type ('global', 'local', 'combined')
    """
    
    print(f"🔄 Migrating features database...")
    print(f"   Input: {old_db_path}")
    print(f"   Output: {output_path}")
    print(f"   Target type: {dataset_type}")
    
    # Load old database
    with open(old_db_path, 'rb') as f:
        old_db = pickle.load(f)
    
    print(f"📊 Loaded {len(old_db)} samples from old database")
    
    # Track original directory structure to find images
    new_db = {}
    processed = 0
    errors = 0
    
    for img_filename, old_data in old_db.items():
        try:
            # Try to find the original image file to re-extract features
            # Look in common locations
            img_path = None
            old_class = old_data.get('class', 'unknown')
            old_subset = old_data.get('subset', 'train')
            
            # Common directory patterns
            possible_paths = [
                f"dataset/{dataset_type}_dataset/cropped_raw/{old_subset}/{old_class}/{img_filename}",
                f"dataset/combined_dataset/cropped_raw/{old_subset}/{old_class}/{img_filename}",
                f"backend/dataset/{dataset_type}_dataset/cropped_raw/{old_subset}/{old_class}/{img_filename}",
                f"{old_subset}/{old_class}/{img_filename}",
                img_filename  # If in current directory
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    img_path = path
                    break
            
            if img_path and os.path.exists(img_path):
                # Re-extract with enhanced features
                img = Image.open(img_path).convert('RGB')
                enhanced_features_dict = extract_enhanced_paleographic_features(
                    img, dataset_type, return_dict=True
                )
                enhanced_features_vector = extract_enhanced_paleographic_features(
                    img, dataset_type, return_dict=False
                )
                
                # Create new enhanced data entry
                new_data = {
                    # Enhanced feature data
                    'features_vector': enhanced_features_vector,
                    'features_dict': enhanced_features_dict,
                    'num_features': len(enhanced_features_vector),
                    'feature_names': list(enhanced_features_dict.keys()),
                    
                    # Preserve original metadata
                    'class': old_data.get('class'),
                    'subset': old_data.get('subset'),
                    'class_index': old_data.get('class_index'),
                    'class_name': old_data.get('class_name'),
                    
                    # Migration metadata
                    'migrated_from': '6-feature-database',
                    'original_features': old_data.get('features_vector', []),
                    'migration_dataset_type': dataset_type
                }
                
                new_db[img_filename] = new_data
                processed += 1
                
            else:
                # Can't find image file, preserve old data with placeholder enhanced features
                print(f"   ⚠️ Image not found for {img_filename}, using placeholder features")
                
                # Create placeholder enhanced features
                placeholder_features = [0.0] * get_feature_count(dataset_type)
                
                new_data = {
                    'features_vector': placeholder_features,
                    'features_dict': {f'feature_{i}': 0.0 for i in range(len(placeholder_features))},
                    'num_features': len(placeholder_features),
                    
                    # Preserve original metadata
                    'class': old_data.get('class'),
                    'subset': old_data.get('subset'),
                    'class_index': old_data.get('class_index'),
                    'class_name': old_data.get('class_name'),
                    
                    # Migration metadata
                    'migrated_from': '6-feature-database-placeholder',
                    'original_features': old_data.get('features_vector', []),
                    'migration_dataset_type': dataset_type,
                    'migration_warning': 'Original image not found, using placeholder features'
                }
                
                new_db[img_filename] = new_data
                errors += 1
            
            if processed % 50 == 0:
                print(f"   Processed {processed}/{len(old_db)} samples...")
                
        except Exception as e:
            print(f"   ❌ Failed to migrate {img_filename}: {e}")
            errors += 1
    
    # Save new database
    with open(output_path, 'wb') as f:
        pickle.dump(new_db, f)
    
    print(f"✅ Migration complete!")
    print(f"   Successfully migrated: {processed}")
    print(f"   Errors/placeholders: {errors}")
    print(f"   Total samples: {len(new_db)}")
    print(f"   New feature dimension: {get_feature_count(dataset_type)}")

def main():
    parser = argparse.ArgumentParser(description="Migrate POSSUMM features database to enhanced format")
    parser.add_argument('input_db', help='Path to existing features database')
    parser.add_argument('output_db', help='Path for new enhanced database')
    parser.add_argument('--dataset_type', choices=['global', 'local', 'combined'], 
                       default='global', help='Target dataset type')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input_db):
        print(f"❌ Input database not found: {args.input_db}")
        return 1
    
    migrate_features_database(args.input_db, args.output_db, args.dataset_type)
    return 0

if __name__ == "__main__":
    exit(main())
