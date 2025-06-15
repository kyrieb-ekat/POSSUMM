# POSSUMM User Guide: Medieval Manuscript Classification

## 📖 Overview

POSSUMM is an AI system for classifying medieval manuscript notation styles. It uses a **dual-pathway approach** that analyzes both document-level features (overall layout) and neume-level features (individual notation elements) to achieve accurate classification.

**What POSSUMM classifies:**

- **St. Gall notation** - Germanic/Swiss manuscripts
- **Hispanic notation** - Iberian manuscripts
- **Beneventan notation** - Southern Italian manuscripts
- **Square notation** - Later medieval staff notation

## 🎯 Quick Start Summary

1. **Prepare your data** → Run preprocessing
2. **Train global specialist** → Analyzes document layout
3. **Train local specialist** → Analyzes individual notation elements
4. **Combine with fusion** → Gets best of both approaches

**Expected time:** 2-3 hours for full pipeline (mostly computer time)

---

## 📋 Prerequisites

### **System Requirements**

- **Python 3.9+** with pip
- **8GB+ RAM** (16GB recommended)
- **10GB+ disk space** for models and data
- **Optional:** GPU for faster training (not required)

### **Required Python Packages**

```bash
pip install tensorflow pillow numpy opencv-python scikit-learn matplotlib
```

### **Data Requirements**

You need two datasets in specific folder structures:

```
your_project/dataset/
├── global_dataset/raw_dataset/    # Document-level images
│   ├── st_gall/
│   ├── hispanic/
│   ├── beneventan/
│   └── square/
└── local_dataset/raw_dataset/     # Neume-level crops
    ├── st_gall/
    ├── hispanic/
    ├── beneventan/
    └── square/
```

---

## 🔧 Step-by-Step Tutorial

### **Step 1: Set Up Your Project**

1. **Download/clone POSSUMM** to your computer
2. **Navigate to the backend directory:**
   ```bash
   cd /path/to/POSSUMM/backend
   ```
3. **Create your dataset directories** (if not already done)

### **Step 2: Preprocess Global Dataset**

**What this does:** Prepares document-level images and extracts features like margins, text density, and staff line presence.

```bash
python src/preprocessing/preprocess.py \
  --dataset_dir /full/path/to/dataset/global_dataset/raw_dataset \
  --output_dir /full/path/to/dataset/global_dataset/cropped_raw \
  --extract_features \
  --edge_crop \
  --dataset_type global
```

**Parameters explained:**

- `--dataset_dir`: Where your raw manuscript images are stored
- `--output_dir`: Where processed data will be saved
- `--extract_features`: Extract paleographic features (text ratio, margins, etc.)
- `--edge_crop`: Remove borders and margins that could confuse the AI
- `--dataset_type global`: Process for document-level analysis

**What you'll see:**

```
📊 Dataset statistics for train:
   Total samples: 197
   st_gall: 47 (23.9%)
   hispanic: 56 (28.4%)
   beneventan: 38 (19.3%)
   square: 56 (28.4%)
✅ Saved 208 feature vectors to features_db_global.pkl
```

**⚠️ Important:** After this completes, rename the features file:

```bash
cd dataset/global_dataset/cropped_raw/
mv features_db_global.pkl features_db.pkl
```

### **Step 3: Train Global Specialist**

**What this does:** Trains an AI model that specializes in document-level manuscript analysis.

1. **Update config.py** to point to your global dataset:

   ```python
   # In src/training/config.py, change this line:
   PROCESSED_DATA_ROOT = os.path.join(
       POSSUMM_ROOT, "dataset", "global_dataset", "cropped_raw"
   )
   ```

2. **Run training:**
   ```bash
   cd src/training/
   python dual_path_training.py --use_features --architecture resnet50 --epochs 10
   ```

**Parameters explained:**

- `--use_features`: Use the extracted paleographic features
- `--architecture resnet50`: Use ResNet50 as the base neural network
- `--epochs 10`: Train for 10 learning cycles (increase for better results)

**What you'll see during training:**

```
✅ Loaded features database with 208 samples
📊 Created dual-pathway dataset with 10 features
🏗️  DualPathwayModel initialized: 24,897,124 parameters

===== Training fold 1/3 =====
Epoch 1/10: accuracy: 0.2604 - loss: 8.2112
Epoch 2/10: accuracy: 0.2448 - loss: 8.0797
...
✅ Model saved to: models/dual_pathway/model_fold1_*.weights.h5
```

**Expected results:**

- **Small datasets (like demo):** 25-45% accuracy (this is normal!)
- **Large datasets (1000+ per class):** 75-90% accuracy

### **Step 4: Preprocess Local Dataset**

**What this does:** Prepares neume-level images for close-up notation analysis.

```bash
python src/preprocessing/preprocess.py \
  --dataset_dir /full/path/to/dataset/local_dataset/raw_dataset \
  --output_dir /full/path/to/dataset/local_dataset/cropped_raw \
  --extract_features \
  --dataset_type local
```

**Note:** No `--edge_crop` for local data since these are already cropped notation elements.

**⚠️ Important:** After completion, rename the features file:

```bash
cd dataset/local_dataset/cropped_raw/
mv features_db_local.pkl features_db.pkl
```

### **Step 5: Train Local Specialist**

**What this does:** Trains an AI model that specializes in individual notation element analysis.

1. **Update config.py** to point to your local dataset:

   ```python
   # In src/training/config.py, change this line:
   PROCESSED_DATA_ROOT = os.path.join(
       POSSUMM_ROOT, "dataset", "local_dataset", "cropped_raw"
   )
   ```

2. **Run training:**
   ```bash
   python dual_path_training.py --use_features --architecture resnet50 --epochs 10
   ```

**What you'll see:**

```
✅ Loaded features database with 248 samples
📊 Created dual-pathway dataset with 8 features
Found 20 unique manuscripts
Using manuscript-aware GroupKFold
```

### **Step 6: Create Universal Fusion System**

**What this does:** Combines both specialists into a single intelligent system.

1. **Create the postprocessing directory:**

   ```bash
   mkdir -p src/postprocessing/
   ```

2. **Add the universal_fusion_system.py** (provided separately)

3. **Test the fusion system:**
   ```bash
   cd src/postprocessing/
   python universal_fusion_system.py
   ```

**What you'll see:**

```
🧪 Testing Universal Fusion System
✅ Loaded global specialist: path/to/global/model.h5
✅ Loaded local specialist: path/to/local/model.h5
✅ Universal Fusion System built: 49,794,248 parameters
```

---

## 📊 Understanding Your Results

### **Training Output Explained**

**Good signs during training:**

- ✅ **Loss decreasing:** Numbers getting smaller (8.2 → 6.5 → 4.1)
- ✅ **Accuracy increasing:** Percentages getting higher (25% → 35% → 45%)
- ✅ **All classes represented:** No classes completely ignored

**Normal behavior with small datasets:**

- ⚠️ **Low accuracy (25-45%):** Expected with <200 samples total
- ⚠️ **Some classes ignored:** Normal when one class has few examples
- ⚠️ **High loss values:** Also normal for small datasets

### **Model Performance Scale**

| Dataset Size (per class) | Expected Accuracy | Quality      |
| ------------------------ | ----------------- | ------------ |
| 50-100 samples           | 25-45%            | Demo/Testing |
| 200-500 samples          | 45-65%            | Research     |
| 500-1000 samples         | 65-80%            | Good         |
| 1000+ samples            | 75-90%            | Production   |

### **Fusion System Benefits**

**Why use fusion instead of just one model?**

- **Global specialist** sees overall page layout, staff positioning
- **Local specialist** sees detailed notation shapes, individual neumes
- **Fusion system** combines both perspectives for better accuracy
- **Confidence estimation** tells you when predictions are uncertain

---

## 🎯 Making Predictions

### **Using Individual Specialists**

```python
# Load your trained model
from tensorflow.keras.models import load_model
model = load_model('models/dual_pathway/your_model.h5')

# Prepare your image and features
# (preprocessing code needed here)

# Make prediction
prediction = model.predict([image, features])
class_id = np.argmax(prediction)
confidence = np.max(prediction)
```

### **Using Fusion System (Recommended)**

```python
from universal_fusion_system import create_fusion_system

# Create fusion system with your trained models
fusion_system = create_fusion_system(
    global_model_path="path/to/global/model.h5",
    local_model_path="path/to/local/model.h5",
    confidence_threshold=0.65
)

# Make intelligent prediction
result = fusion_system.predict_with_confidence(
    global_image=document_image,      # Full manuscript page
    global_features=global_features,  # Document-level features
    local_image=neume_crop,          # Close-up of notation
    local_features=local_features    # Neume-level features
)

# Use results
print(f"Prediction: {result['predicted_class_name']}")
print(f"Confidence: {result['confidence']:.1%}")
if result['needs_disambiguation']:
    print("⚠️ Low confidence - consider expert review")
```

### the CLAMM dataset

Can be implemented in the training phase and/or at the finetuning phase.

#### Option 1: Enhancing training

```
# 1. First, get CLaMM data
python clamm_downloader.py --enable_edge_crop --max_samples 1500

# 2. Preprocess your main dataset WITH CLaMM
python preprocess.py \
    --dataset_dir ./your_main_dataset \
    --output_dir ./enhanced_dataset \
    --enable_edge_crop \
    --extract_features \
    --clamm_data_dir ./clamm_processed

# 3. Train with enhanced dataset
python dual_path_training.py \
    --train_dir ./enhanced_dataset/train \
    --use_features \
    --epochs 50
```

### Option 2: Fine-Tuning

```
# 1. Train your base model first
python dual_path_training.py \
    --train_dir ./your_dataset/train \
    --epochs 50

# 2. Get CLaMM data
python clamm_downloader.py --enable_edge_crop

# 3. Fine-tune with CLaMM
python end_to_end_finetuning.py \
    --base_model ./models/your_trained_model.h5 \
    --include_clamm \
    --clamm_data_dir ./clamm_processed \
    --learning_rate 0.0001  # Lower LR for fine-tuning
```

### In context: full pipeline

```
# Phase 1: Core system (what you have)
- python dual_path_training.py --epochs 50
- universal_fusion_system.py

# Phase 2: Add CLaMM enhancement
python clamm_downloader.py
python end_to_end_finetuning.py --include_clamm

# Phase 3: Full pipeline with all enhancements
python end_to_end_finetuning.py \
    --include_clamm \
    --enable_edge_crop \
    --use_confidence_weighting \
    --hyperparameter_search
```

## the Evaluator

### Basic usage with your trained models

python multi_scale_evaluator.py \
 --global_model ./models/global_specialist.h5 \
 --local_model ./models/local_specialist.h5 \
 --fusion_model ./models/fusion_module.h5 \
 --hierarchical_model ./models/hierarchical_ensemble.h5 \
 --test_data ./dataset/test \
 --features_db ./dataset/features_db.pkl

### With custom settings

python multi_scale_evaluator.py \
 --global_model ./models/global_specialist.h5 \
 --local_model ./models/local_specialist.h5 \
 --fusion_model ./models/fusion_module.h5 \
 --hierarchical_model ./models/hierarchical_ensemble.h5 \
 --test_data ./dataset/test \
 --features_db ./dataset/features_db.pkl \
 --output_dir ./my_evaluation_results \
 --confidence_threshold 0.7 \
 --class_names "St. Gall" "Hispanic" "Beneventan" "Square"

### global evaluation

```
python multi_scale_evaluator.py \
    --global_model ./models/global_model_fold2_20250615_135939.weights.h5 \
    --local_model ./models/local_model_fold2_20250615_135939.weights.h5 \
    --test_data /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/test \
    --features_db /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/features_db.pkl \
    --specialist_only \
    --output_dir ./evaluation_global_fold2
```

### local evaluation

```
python multi_scale_evaluator.py \
    --global_model ./models/global_model_fold2_20250615_135939.weights.h5 \
    --local_model ./models/local_model_fold2_20250615_135939.weights.h5 \
    --test_data /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/test \
    --features_db /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/features_db.pkl \
    --specialist_only \
    --output_dir ./evaluation_local_fold2
```

---

## 🔧 Troubleshooting

### **Common Issues**

**"No features database found"**

- ✅ **Solution:** Make sure you renamed `features_db_global.pkl` to `features_db.pkl`
- ✅ **Check:** The file exists in your `cropped_raw/` directory

**"TypeError: create_dataset() got unexpected keyword argument"**

- ✅ **Solution:** Make sure you're using the updated `dataset.py` module
- ✅ **Check:** You're running from the correct directory

**"Model attributes: AttributeError: 'Functional' object has no attribute 'document_model'"**

- ✅ **Solution:** Make sure you're using the updated `working_dual_pathway.py`
- ✅ **Check:** The model creation includes backward compatibility

**Very low accuracy (5-15%)**

- ✅ **Check:** You have enough data per class (aim for 100+ samples)
- ✅ **Check:** Images are properly labeled in correct folders
- ✅ **Try:** Increasing `--epochs` to 20-50 for real training

**Training very slow**

- ✅ **Normal:** CPU training is slow but works
- ✅ **Speed up:** Reduce `--epochs` for testing
- ✅ **Upgrade:** GPU acceleration helps but not required

### **Getting Help**

**Before asking for help, provide:**

1. **Command you ran** (copy/paste)
2. **Error message** (full text)
3. **Dataset size** (how many images per class)
4. **Directory structure** (`ls -la` output)

---

## 🚀 Next Steps

### **Improving Performance**

1. **Collect more data** (aim for 500+ samples per class)
2. **Increase training epochs** (50-100 for production)
3. **Add data augmentation** (rotation, brightness changes)
4. **Fine-tune hyperparameters** (learning rate, batch size)

### **Production Deployment**

1. **Create evaluation scripts** to test on new manuscripts
2. **Build web interface** for easy manuscript upload
3. **Add confidence-based review** for uncertain predictions
4. **Implement active learning** to improve with user feedback

### **Advanced Features**

1. **Multi-language support** (add new notation styles)
2. **Temporal analysis** (date manuscripts based on style)
3. **Regional variation** (sub-classify within styles)
4. **Manuscript recommendation** (find similar manuscripts)

---

## 📚 Understanding the Technology

### **What is a "Dual Pathway" Model?**

Think of it like having two experts:

- **Document expert:** Looks at overall page layout, sees big picture
- **Detail expert:** Looks at individual notation marks, sees fine details
- **Final decision:** Combines both expert opinions

### **What are "Features"?**

Mathematical descriptions of image properties:

- **Staff line confidence:** How sure we are there are horizontal lines
- **Text ratio:** How much of the page is text vs empty space
- **Margins:** How much white space around the content
- **Example:** `[0.85, 0.23, 0.05, 0.03, 0.02, 0.04]`

### **What is "Cross-Validation"?**

A testing method to avoid cheating:

- **Split data** into 3 groups
- **Train on 2 groups,** test on 1 group
- **Repeat 3 times** with different combinations
- **Average results** for honest performance estimate

### **What is "Confidence"?**

How sure the AI is about its prediction:

- **90%+ confidence:** Very sure, probably correct
- **70-90% confidence:** Pretty sure, likely correct
- **50-70% confidence:** Uncertain, might be wrong
- **<50% confidence:** Very uncertain, probably wrong

---

## 🎉 Congratulations!

If you've made it this far, you now have:

- ✅ **Two trained specialist models** (global + local)
- ✅ **A fusion system** that combines them intelligently
- ✅ **Understanding** of how the system works
- ✅ **Tools** to improve and deploy your classifier

**You've built a complete AI system for medieval manuscript analysis!** 🏰📜

_Next: Explore advanced features, collect more data, or deploy to production!_
