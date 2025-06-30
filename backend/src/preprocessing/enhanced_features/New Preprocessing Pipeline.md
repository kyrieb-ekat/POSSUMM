


# Step 1: Verify Your Setup

✅ Confirm enhanced_features/ is in your preprocessing/ directory
✅ Test the import: python -c "from enhanced_features import extract_features; print('✅ Import successful')"
✅ Run quick validation: cd enhanced_features && python integration_example.py --demo_type usage

# Step 2: Prepare Your Dataset Structure
Ensure your raw dataset follows this structure:
```
/path/to/your_dataset/raw_dataset/
├── st_gall/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── hispanic/
├── beneventan/
└── square/
```

# Step 3: Run Enhanced Preprocessing
```
python src/preprocessing/preprocess.py \
  --dataset_dir /path/to/your_dataset/raw_dataset \
  --output_dir /path/to/your_dataset/processed \
  --dataset_type global \
  --enhanced_features \
  --feature_extractor realistic \
  --extract_features \
  --edge_crop \
  --exclude_ambiguous
  ```
Key parameters:

--enhanced_features: Enables new 30-feature extraction
--feature_extractor realistic: Uses curvelet + robust features (vs legacy for 6 features)
--dataset_type global: For full pages (use local for neume extractions)
--edge_crop: Removes border artifacts
--extract_features: Actually extracts features (essential!)

# Step 4: Verify Output Structure
After preprocessing, you should see:
```
/path/to/your_dataset/processed/
├── train/
│   ├── st_gall/
│   ├── hispanic/
│   ├── beneventan/
│   └── square/
├── validation/
├── test/
└── features_db.pkl  ← **CRITICAL: Contains 30 features per image**
``` 

#  Step 5: Validate Feature Extraction
```
# Quick validation
python -c "
import pickle
with open('/path/to/your_dataset/processed/features_db.pkl', 'rb') as f:
    features = pickle.load(f)
    
sample_key = next(iter(features))
sample_data = features[sample_key]
print(f'✅ Features loaded: {len(features)} images')
print(f'✅ Features per image: {len(sample_data[\"features_vector\"])}')
print(f'✅ Sample features: {list(sample_data[\"features_dict\"].keys())[:5]}')
"
```
**Expected output:**
```
✅ Features loaded: [number] images
✅ Features per image: 30
✅ Sample features: ['horizontal_line_density', 'ink_density_ratio', 'top_margin', 'bottom_margin', 'left_margin']
```

# Step 6: Update Your Training Configuration
In `src/config.py`
```
# Update these lines:
EXPECTED_FEATURE_DIM = 30  # Was 6, now 30 for realistic extractor
DATASET_TYPE = 'global'    # Or 'local' if using neume extractions

# Feature names for reference (optional)
FEATURE_NAMES = [
    'horizontal_line_density', 'ink_density_ratio', 'top_margin', 
    'bottom_margin', 'left_margin', 'right_margin',
    'edge_density', 'ink_region_intensity_variance', 'lbp_uniformity',
    # ... (all 30 feature names)
]
```

# Step 7: train
```
cd src/training/
python triplet_training_integration.py \
  --architecture resnet50 \
  --use_features \
  --embedding_dim 128 \
  --epochs 30 \
  --batch_size 16 \
  --dataset_type global
```

Or with classic/fewer features (6-10):
```
python dual_path_training.py \
  --use_features \
  --architecture resnet50 \
  --epochs 20 \
  --dataset_type global
```

# Step 7a: Troubleshooting:
Step 8: Troubleshooting Checklist
If you get import errors:

✅ Check enhanced_features/__init__.py exists
✅ Run from the directory containing enhanced_features/
✅ Verify Python path: sys.path.append('path/to/preprocessing')

If feature extraction fails:

✅ Check image format (should be RGB)
✅ Verify dataset structure (correct class folder names)
✅ Look for error messages in preprocessing output

If training fails:

✅ Verify features_db.pkl exists and has 30 features per image
✅ Check config.EXPECTED_FEATURE_DIM = 30
✅ Ensure dataset paths are correct in config

