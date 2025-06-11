# POSSUMM Classification - Quick Reference Card

## 🚀 Essential Commands

### **Navigate to Classifier**
```bash
cd /Users/ekaterina/Documents/POSSUMM/backend/classifier
```

### **Test Single Image (Your Trained Model)**
```bash
python -c "
from classification import ModernizedClassifier
from PIL import Image

img = Image.open('/Users/ekaterina/Documents/POSSUMM/backend/reference_images/YOUR_IMAGE.jpg').convert('RGB')
classifier = ModernizedClassifier(model_path='../src/models/dual_pathway/final_model_fold2_20250610_202001.h5', use_features=True)
results = classifier.classify_image(img, save_visualization=True)

print('Prediction:', results['display_name'])
print('Confidence: {:.1%}'.format(results['confidence']))
for class_name, conf in results['confidence_scores'].items():
    marker = '👑' if class_name == results['class_name'] else '  '
    print('{} {}: {:.1%}'.format(marker, class_name, conf))
"
```

### **Test with Integration Demo**
```bash
python integration_demo.py --test_image /path/to/image.jpg --model_path ../src/models/dual_pathway/final_model_fold2_20250610_202001.h5
```

### **Batch Process Directory**
```bash
python integration_demo.py --batch_dir /path/to/images/ --output_csv results.csv --model_path ../src/models/dual_pathway/final_model_fold2_20250610_202001.h5
```

### **Quick Import Test**
```bash
python -c "from classification import ModernizedClassifier; print('✅ Working!')"
```

## 📁 Key File Locations

- **Your trained models**: `../src/models/dual_pathway/`
- **Test images**: `../reference_images/`
- **Classification code**: `classifier/classification/`
- **Original training**: `../src/training/`

## 🎯 Quick Results Interpretation

### **Confidence Levels**
- **80%+**: High confidence ✅
- **65-80%**: Good confidence ⚠️  
- **<65%**: Needs review ❌

### **Expected Class Confusions (Normal)**
- **Beneventan ↔ Hispanic**: Regional scripts
- **St. Gall ↔ Beneventan**: Complex early notations
- **Square**: Should be distinct from others

## 🔧 Common Issues

### **"Module not found"**
```bash
cd /Users/ekaterina/Documents/POSSUMM/backend/classifier
ls -la classification/__init__.py  # Should exist
```

### **"Model not found"**
```bash
ls -la ../src/models/dual_pathway/  # Check your model files
```

### **"Random weights" warning**
- Check model path is correct
- Model will work but with poor accuracy

## 🎼 Class Mapping
- **0**: St. Gall
- **1**: Hispanic
- **2**: Beneventan  
- **3**: Square

---
*Keep this handy for daily testing!* 📝