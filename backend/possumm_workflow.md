# POSSUMM Training and Evaluation Workflow

## 🎯 Complete Pipeline Overview

This document outlines the complete POSSUMM training and evaluation pipeline, from raw data preprocessing through final deployment.

```
📁 Raw Dataset
       ↓
🔧 Preprocessing & Edge Detection
       ↓
🤖 Specialist Training (Global + Local)
       ↓
🔍 Multi-Scale Evaluation
       ↓
🎯 End-to-End Fine-Tuning
       ↓
📊 Final Evaluation & Deployment
```

---

## 📋 Phase 1: Data Preprocessing

### **Step 1.1: Preprocess Global Dataset**
```bash
cd /Users/ekaterina/Documents/POSSUMM/backend/src/training

python preprocess.py \
    --dataset_dir /path/to/your/raw_global_dataset \
    --output_dir /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw \
    --edge_crop \
    --extract_features \
    --dataset_type global \
    --exclude_ambiguous
```

**Purpose:** Remove margins/borders, extract document-level features  
**Output:** `global_dataset/cropped_raw/{train,validation,test}/` + `features_db.pkl`

### **Step 1.2: Preprocess Local Dataset**
```bash
python preprocess.py \
    --dataset_dir /path/to/your/raw_local_dataset \
    --output_dir /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw \
    --edge_crop \
    --extract_features \
    --dataset_type local \
    --exclude_ambiguous
```

**Purpose:** Remove margins/borders, extract neume-level features  
**Output:** `local_dataset/cropped_raw/{train,validation,test}/` + `features_db.pkl`

---

## 🤖 Phase 2: Specialist Training

### **Step 2.1: Train Global Specialist**
```bash
cd /Users/ekaterina/Documents/POSSUMM/backend/src/training

python dual_path_training.py \
    --train_dir /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/train \
    --val_dir /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/validation \
    --features_db /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/features_db.pkl \
    --architecture resnet50 \
    --use_features \
    --n_folds 3 \
    --epochs 50 \
    --model_prefix global_model
```

**Purpose:** Train document-level specialist  
**Output:** `models/dual_pathway/global_model_fold{1,2,3}_*.weights.h5`

### **Step 2.2: Train Local Specialist**
```bash
python dual_path_training.py \
    --train_dir /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/train \
    --val_dir /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/validation \
    --features_db /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/features_db.pkl \
    --architecture resnet50 \
    --use_features \
    --n_folds 3 \
    --epochs 50 \
    --model_prefix local_model
```

**Purpose:** Train neume-level specialist  
**Output:** `models/dual_pathway/local_model_fold{1,2,3}_*.weights.h5`

---

## 🔍 Phase 3: Multi-Scale Evaluation

### **Step 3.1: Evaluate on Global Dataset**
```bash
cd /Users/ekaterina/Documents/POSSUMM/backend/src/postprocessing

python multi_scale_evaluator.py \
    --global_model ../../models/dual_pathway/global_model_fold2_*.weights.h5 \
    --local_model ../../models/dual_pathway/local_model_fold2_*.weights.h5 \
    --test_data /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/test \
    --features_db /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/features_db.pkl \
    --specialist_only \
    --output_dir ./evaluation_results/baseline_global
```

**Purpose:** Baseline performance on document-level data  
**Output:** Confusion matrices, performance metrics, visualizations

### **Step 3.2: Evaluate on Local Dataset**
```bash
python multi_scale_evaluator.py \
    --global_model ../../models/dual_pathway/global_model_fold2_*.weights.h5 \
    --local_model ../../models/dual_pathway/local_model_fold2_*.weights.h5 \
    --test_data /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/test \
    --features_db /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/features_db.pkl \
    --specialist_only \
    --output_dir ./evaluation_results/baseline_local
```

**Purpose:** Baseline performance on neume-level data  
**Output:** Cross-dataset performance analysis

### **Step 3.3: Analyze Baseline Results**
```bash
# Review baseline performance
cat ./evaluation_results/baseline_global/evaluation_summary.txt
cat ./evaluation_results/baseline_local/evaluation_summary.txt

# Check visualizations
open ./evaluation_results/baseline_global/visualizations/
open ./evaluation_results/baseline_local/visualizations/
```

**Purpose:** Identify weaknesses and fine-tuning targets

---

## 🎯 Phase 4: End-to-End Fine-Tuning

### **Step 4.1: Universal Fusion Training (Phases 2-4)**
```bash
cd /Users/ekaterina/Documents/POSSUMM/backend/src/training

python end_to_end_finetuning.py \
    --global_specialist_weights ../../models/dual_pathway/global_model_fold2_*.weights.h5 \
    --local_specialist_weights ../../models/dual_pathway/local_model_fold2_*.weights.h5 \
    --global_train_dir /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/train \
    --local_train_dir /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/train \
    --global_features_db /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/features_db.pkl \
    --local_features_db /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/features_db.pkl \
    --epochs_phase2 20 \
    --epochs_phase3 30 \
    --epochs_phase4 10 \
    --include_clamm \
    --clamm_data_dir ./clamm_processed
```

**Purpose:** Train fusion module and hierarchical ensemble  
**Phases:**
- **Phase 2:** Fusion module training (frozen specialists)
- **Phase 3.1:** Fusion-focused fine-tuning
- **Phase 3.2:** Balanced end-to-end optimization  
- **Phase 4:** CLaMM generalization (optional)

**Output:** 
- `models/fusion/fusion_module_*.weights.h5`
- `models/hierarchical/hierarchical_ensemble_*.weights.h5`

### **Step 4.2: Hyperparameter Search (Optional)**
```bash
python end_to_end_finetuning.py \
    --global_specialist_weights ../../models/dual_pathway/global_model_fold2_*.weights.h5 \
    --local_specialist_weights ../../models/dual_pathway/local_model_fold2_*.weights.h5 \
    --global_train_dir /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/train \
    --local_train_dir /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/train \
    --global_features_db /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/features_db.pkl \
    --local_features_db /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/features_db.pkl \
    --hyperparameter_search \
    --search_space fusion_learning_rates \
    --num_trials 5
```

**Purpose:** Find optimal training parameters  
**Output:** Best hyperparameters and model weights

---

## 📊 Phase 5: Final Evaluation

### **Step 5.1: Complete System Evaluation**
```bash
cd /Users/ekaterina/Documents/POSSUMM/backend/src/postprocessing

python multi_scale_evaluator.py \
    --global_model ../../models/dual_pathway/global_model_fold2_*.weights.h5 \
    --local_model ../../models/dual_pathway/local_model_fold2_*.weights.h5 \
    --fusion_model ../../models/fusion/fusion_module_*.weights.h5 \
    --hierarchical_model ../../models/hierarchical/hierarchical_ensemble_*.weights.h5 \
    --test_data /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/test \
    --features_db /Users/ekaterina/documents/possumm/backend/dataset/global_dataset/cropped_raw/features_db.pkl \
    --output_dir ./evaluation_results/final_global
```

**Purpose:** Evaluate complete fusion system  
**Output:** Full multi-scale performance analysis

### **Step 5.2: Cross-Dataset Validation**
```bash
python multi_scale_evaluator.py \
    --global_model ../../models/dual_pathway/global_model_fold2_*.weights.h5 \
    --local_model ../../models/dual_pathway/local_model_fold2_*.weights.h5 \
    --fusion_model ../../models/fusion/fusion_module_*.weights.h5 \
    --hierarchical_model ../../models/hierarchical/hierarchical_ensemble_*.weights.h5 \
    --test_data /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/test \
    --features_db /Users/ekaterina/documents/possumm/backend/dataset/local_dataset/cropped_raw/features_db.pkl \
    --output_dir ./evaluation_results/final_local
```

**Purpose:** Validate generalization across data types

### **Step 5.3: Production Deployment**
```bash
cd /Users/ekaterina/Documents/POSSUMM/backend/src/postprocessing

python production_classifier.py \
    --hierarchical_model ../../models/hierarchical/hierarchical_ensemble_best.weights.h5 \
    --confidence_threshold 0.65 \
    --input_image /path/to/new/manuscript.jpg \
    --output_dir ./classification_results
```

**Purpose:** Deploy trained system for new manuscript classification

---

## 📈 Expected Performance Targets

### **Baseline (After Phase 2):**
- **Specialist accuracy:** 40-60% per specialist
- **Confidence:** 30-50% mean confidence
- **Disambiguation rate:** 60-80%

### **After Fine-Tuning (Phase 4):**
- **Fusion accuracy:** 75-90% target
- **High confidence accuracy:** 85-95%
- **Disambiguation rate:** 15-25%
- **Fusion improvement:** +10-20% over best specialist

### **Production Ready:**
- **Overall accuracy:** 80%+ on test sets
- **High confidence rate:** 70%+ predictions above threshold
- **Cross-dataset generalization:** <10% accuracy drop

---

## 🔧 Troubleshooting Common Issues

### **Import Errors:**
```bash
# Add to PYTHONPATH if needed
export PYTHONPATH="/Users/ekaterina/Documents/POSSUMM/backend/src/training:$PYTHONPATH"
```

### **Memory Issues:**
```bash
# Reduce batch size
--batch_size 16

# Use gradient checkpointing
--gradient_checkpointing
```

### **Model Loading Issues:**
```bash
# Use flexible weight loading
--skip_mismatch

# Check model architecture
python -c "from working_dual_pathway import create_dual_pathway_model; print('OK')"
```

### **Small Dataset Testing:**
```bash
# Quick test with minimal data
--epochs 2
--n_folds 2
--max_samples 100
```

---

## 📁 File Organization

```
POSSUMM/backend/
├── dataset/
│   ├── global_dataset/cropped_raw/          # Preprocessed global data
│   └── local_dataset/cropped_raw/           # Preprocessed local data
├── models/
│   ├── dual_pathway/                        # Specialist models
│   ├── fusion/                              # Fusion modules
│   └── hierarchical/                        # Complete ensembles
├── src/
│   ├── training/                            # Training scripts
│   └── postprocessing/                      # Evaluation scripts
└── evaluation_results/                      # All evaluation outputs
    ├── baseline_global/
    ├── baseline_local/
    ├── final_global/
    └── final_local/
```

---

## ⚡ Quick Start Commands

### **Minimal Test Run (Fast):**
```bash
# 1. Quick preprocessing test
python preprocess.py --dataset_dir ./test_data --output_dir ./test_output --epochs 2

# 2. Quick training test  
python dual_path_training.py --epochs 2 --n_folds 2

# 3. Quick evaluation test
python multi_scale_evaluator.py --specialist_only --output_dir ./quick_test
```

### **Full Production Run:**
```bash
# Run the complete pipeline
./scripts/run_full_pipeline.sh
```

### **Resume Training:**
```bash
# Continue from checkpoint
python end_to_end_finetuning.py --resume_from ./models/checkpoint_epoch_10.weights.h5
```

---

## 📊 Monitoring Training Progress

### **Training Logs:**
```bash
tail -f ./logs/training_*.log
```

### **TensorBoard:**
```bash
tensorboard --logdir ./logs/tensorboard
```

### **Performance Tracking:**
```bash
python scripts/plot_training_curves.py --log_dir ./logs
```

---

This workflow provides the complete pipeline from raw data to production deployment. Each phase builds on the previous one, with clear evaluation checkpoints to validate progress.
