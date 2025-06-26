# POSSUMM Classification & Testing Scripts - Quick Reference

## 🎯 Overview

This guide covers the enhanced classification and testing scripts for POSSUMM models with robust architecture detection.

---

## 📋 Script Summary

| Script                      | Purpose                              | Best For                   |
| --------------------------- | ------------------------------------ | -------------------------- |
| `fixed_basic_classifier.py` | Classify single image with one model | Quick testing, validation  |
| `single_model_tester.py`    | Test one model on all images         | Model performance analysis |
| `batch_model_tester.py`     | Test all models on all images        | Comprehensive comparison   |

---

## 🔧 Prerequisites

**Run from:** `/Users/kyriebouressa/Documents/POSSUMM/backend/classifier/`

**Required files in directory:**

- `working_dual_pathway.py` (copied from training directory)
- `config.py` (copied from training directory)

**Copy files if needed:**

```bash
cp ../src/training/working_dual_pathway.py .
cp ../src/training/config.py .
```

---

## 🎯 Single Image Classification

### `fixed_basic_classifier.py`

**Purpose:** Classify one image with your best model

#### Basic Usage:

```bash
python fixed_basic_classifier.py \
  --image /path/to/manuscript.jpg \
  --model /path/to/model.weights.h5
```

#### Examples:

```bash
# Test with your best global model
python fixed_basic_classifier.py \
  --image ./new_images/BodLit202_3r.jpg \
  --model ../src/training/global_model_fold1_20250620_131657_best.weights.h5

# Test without features (image-only)
python fixed_basic_classifier.py \
  --image ./new_images/manuscript.jpg \
  --model ../src/training/model.weights.h5 \
  --no-features
```

#### Output:

- Console display with prediction and confidence
- JSON file with detailed results
- Confidence scores for all 4 classes

---

## 📊 Single Model Testing

### `single_model_tester.py`

**Purpose:** Test one model against all images in a directory

#### Basic Usage:

```bash
python single_model_tester.py \
  --model /path/to/model.weights.h5 \ # /Users/ekaterina/Documents/POSSUMM/backend/models/good/model_fold1_20250619_201514_final.weights.h5
  --images_dir /path/to/images/ # /Users/ekaterina/Documents/POSSUMM/backend/mclassifier/new_images/shiny
```

#### Examples:

```bash
# Test best model on all new images
python single_model_tester.py \
  --model ../src/training/global_model_fold1_20250620_131657_best.weights.h5 \
  --images_dir ./new_images/shiny

python single_model_tester.py --model ../src/training/global_model_fold1_20250620_131657_best.weights.h5 --images_dir ./new_images/shiny

# Quick test (limit images)
python single_model_tester.py \
  --model ../src/training/global_model_fold1_20250620_131657_best.weights.h5 \
  --images_dir ./new_images \
  --max_images 5

# Custom output file
python single_model_tester.py \
  --model ../models/local/local_model.weights.h5 \
  --images_dir ./test_images \
  --output local_model_evaluation.json
```

#### Output Files:

- **CSV:** `single_model_test_[model]_results.csv` - Main results with all class probabilities
- **JSON:** `single_model_test_[model]_results.json` - Detailed data
- **Summary:** `single_model_test_[model]_summary.txt` - Performance statistics

---

## 🔄 Batch Model Testing

### `batch_model_tester.py`

**Purpose:** Test multiple models against multiple images

#### Basic Usage:

```bash
python batch_model_tester.py \
  --models_dir /path/to/models/ \
  --images_dir /path/to/images/
```

#### Examples:

```bash
# Test all models in training directory
python batch_model_tester.py \
  --models_dir ../src/training \
  --images_dir ./new_images

# Test models in separate directory
python batch_model_tester.py \
  --models_dir ../models/local \ # /Users/ekaterina/Documents/POSSUMM/backend/models/global
  --images_dir ./new_images \  # /Users/ekaterina/Documents/POSSUMM/backend/classifier/new_images/shiny
  --output ../models/global/testing/global_models_test2.json

  python batch_model_tester.py --models_dir ../models/global --images_dir ./new_images/shiny/ --output ../models/global/testing_global_models_test2.json

# Quick test run (limited models/images)
python batch_model_tester.py \
  --models_dir ../src/training \
  --images_dir ./new_images \
  --max_models 5 \
  --max_images 10

# Skip analysis reports for large runs
python batch_model_tester.py \
  --models_dir ../models \
  --images_dir ./large_image_collection \
  --no_summary
```

#### Output Files:

- **Main CSV:** `batch_test_results.csv` - Model × Image × Classifications
- **Simple CSV:** `batch_test_results_simple.csv` - Essential columns only
- **JSON:** `batch_test_results.json` - Full detailed data
- **Analysis Reports:** `batch_test_analysis/` directory with:
  - `model_performance.csv` - Average performance per model
  - `image_consistency.csv` - How much models agree per image
  - `model_prediction_distribution.csv` - What each model predicts most
  - `high_confidence_predictions.csv` - Reliable classifications

---

## 🔍 Understanding Output

### Main CSV Format:

| Column            | Description            | Example                              |
| ----------------- | ---------------------- | ------------------------------------ |
| `model_name`      | Model filename         | `global_model_fold1_best.weights.h5` |
| `image_name`      | Image filename         | `BodLit202_3r.jpg`                   |
| `predicted_class` | Top prediction         | `Beneventan`                         |
| `confidence`      | Prediction confidence  | `0.995`                              |
| `st_gall_prob`    | St. Gall probability   | `0.005`                              |
| `hispanic_prob`   | Hispanic probability   | `0.000`                              |
| `beneventan_prob` | Beneventan probability | `0.995`                              |
| `square_prob`     | Square probability     | `0.000`                              |

### Model Types Detected:

- **`global`** - Models with "global" in name or 2025 dates (anti-overfitting)
- **`local`** - Models with "local" in name (fixed_robust_training)
- **`standard`** - Older models or unclear type

---

## 🛡️ Robust Architecture Detection

All scripts automatically handle different model architectures:

### Architecture Fallbacks:

1. **Working dual-pathway** (current training architecture)
2. **Alternative** (older `features_dense_1` naming)
3. **Legacy** (very basic architecture)
4. **Image-only** (no features, last resort)

### Feature Dimension Detection:

- **Global models:** 10 features (anti-overfitting training)
- **Local models:** 8 features (fixed_robust_training)
- **Standard models:** 6 features (default)

### Example Console Output:

```
🔧 Analyzing model: model_fold1_20250619_201514_final.weights.h5
   🔄 Trying standard_6feat: 6 features, working_dual_pathway architecture
      ❌ Weight loading failed: Layer 'feature_dense_1' expected 2 variables...
   🔄 Trying standard_alternative: 6 features, alternative architecture
      ✅ SUCCESS! Weights loaded with standard_alternative
```

---

## 🎯 Common Use Cases

### 1. **Test Your Best Model**

```bash
python single_model_tester.py \
  --model ../src/training/global_model_fold1_20250620_131657_best.weights.h5 \
  --images_dir ./new_images
```

### 2. **Compare Global vs Local Models**

```bash
# Test all models, then filter CSV by model_type column
python batch_model_tester.py \
  --models_dir ../src/training \
  --images_dir ./new_images
```

### 3. **Validate Single Difficult Image**

```bash
python fixed_basic_classifier.py \
  --image ./problematic_manuscript.jpg \
  --model ../src/training/global_model_fold1_20250620_131657_best.weights.h5
```

### 4. **Quick Model Comparison**

```bash
python batch_model_tester.py \
  --models_dir ../src/training \
  --images_dir ./new_images \
  --max_models 3 \
  --max_images 5
```

---

## 🚨 Troubleshooting

### **No models found:**

- Check directory path
- Verify model file extensions (`.h5`, `.weights.h5`)
- Use `ls /path/to/models/*.h5` to check

### **No images found:**

- Check directory path
- Verify image extensions (`.jpg`, `.jpeg`, `.png`, `.jp2`)
- Script searches recursively in subdirectories

### **Architecture loading errors:**

- Scripts will try multiple architectures automatically
- Check console output for which architecture succeeded
- Copy `working_dual_pathway.py` and `config.py` to current directory

### **Memory issues:**

- Use `--max_models` and `--max_images` to limit scope
- Models are cleared from memory between tests

---

## 📊 Performance Interpretation

### **Confidence Levels:**

- **80%+**: High confidence ✅
- **65-80%**: Good confidence ⚠️
- **<65%**: Needs review ❌

### **Expected Accuracy:**

- **Global models:** 95%+ (anti-overfitting trained)
- **Local models:** Variable (depends on local features)
- **Older models:** 60-80% (earlier architectures)

### **Class Confusions (Normal):**

- **Beneventan ↔ Hispanic:** Regional script similarities
- **St. Gall ↔ Beneventan:** Complex early notation overlaps
- **Square:** Should be distinct from others

---

_Last updated: Based on enhanced robust architecture detection system_
