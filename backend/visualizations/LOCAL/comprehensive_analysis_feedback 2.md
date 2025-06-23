annorlad) Mac-mini:training kyriebouressa$ python comprehensive_model_analysis.py
🔍 Auto-detected dataset type: local
🔧 Configuring for local dataset...
📁 Using dataset: /Users/kyriebouressa/Documents/POSSUMM/backend/dataset/local_dataset/cropped_raw
🔧 Feature configuration: 8 features for local dataset
Configuration loaded.
🎯 POSSUMM COMPREHENSIVE MODEL ANALYSIS
==================================================
📊 POSSUMM Analyzer initialized
   Output directory: analysis_results
   Classes: ['st_gall', 'hispanic', 'beneventan', 'square']
📁 Found 2 model files:
   - model_fold1_20250619_184048_best.weights.h5
   - model_fold2_20250619_184048_best.weights.h5
📂 Preparing test data...
   ✅ Loaded features database: 2226 entries
   📊 Test samples: 102
📊 DatasetManager initialized:
   Dataset type: combined
   Use features: True
   Feature dimension: 8
   Validation enabled: True
2025-06-19 18:52:53.804112: I metal_plugin/src/device/metal_device.cc:1154] Metal device set to: Apple M4 Pro
2025-06-19 18:52:53.804132: I metal_plugin/src/device/metal_device.cc:296] systemMemory: 48.00 GB
2025-06-19 18:52:53.804136: I metal_plugin/src/device/metal_device.cc:313] maxCacheSize: 18.00 GB
2025-06-19 18:52:53.804154: I tensorflow/core/common_runtime/pluggable_device/pluggable_device_factory.cc:305] Could not identify NUMA node of platform GPU ID 0, defaulting to 0. Your kernel may not have been built with NUMA support.
2025-06-19 18:52:53.804163: I tensorflow/core/common_runtime/pluggable_device/pluggable_device_factory.cc:271] Created TensorFlow device (/job:localhost/replica:0/task:0/device:GPU:0 with 0 MB memory) -> physical PluggableDevice (device: 0, name: METAL, pci bus id: <undefined>)
📊 Created dual-pathway dataset with 8 features
🔄 Loading model: model_fold1_20250619_184048_best.weights.h5
🏗️  DualPathwayModel initialized:
   Architecture: resnet50
   Use features: True
   Fusion type: simple
   Classes: 4
   Features: 8
🔨 Building dual pathway model...
   ✅ Built dual pathway with simple fusion
   ✅ Complete model built: 24,896,868 parameters
/opt/anaconda3/envs/annorlad/lib/python3.9/site-packages/keras/src/saving/saving_lib.py:757: UserWarning: Skipping variable loading for optimizer 'adam', because it has 2 variables whereas the saved optimizer has 78 variables.
  saveable.load_own_variables(weights_store.get(inner_path))
🔍 Evaluating fold1_20250619_184048_best...
2025-06-19 18:52:55.151189: I tensorflow/core/grappler/optimizers/custom_graph_optimizer_registry.cc:117] Plugin optimizer for device_type GPU is enabled.
   Accuracy: 0.6176
🔄 Loading model: model_fold2_20250619_184048_best.weights.h5
🏗️  DualPathwayModel initialized:
   Architecture: resnet50
   Use features: True
   Fusion type: simple
   Classes: 4
   Features: 8
🔨 Building dual pathway model...
   ✅ Built dual pathway with simple fusion
   ✅ Complete model built: 24,896,868 parameters
🔍 Evaluating fold2_20250619_184048_best...
   Accuracy: 0.9020

🎯 ANALYSIS RESULTS:
   fold1_20250619_184048_best: 0.6176 accuracy
   fold2_20250619_184048_best: 0.9020 accuracy

🔍 Creating comprehensive visualizations...
📊 Creating confusion matrices...
2025-06-19 18:53:13.699 python[60204:16372148] The class 'NSSavePanel' overrides the method identifier.  This method is implemented by class 'NSWindow'
🔍 Analyzing misclassifications...
   Total misclassifications: 10
📊 Analyzing confidence distributions...
🔬 Analyzing dataset composition...

💡 DATASET IMPROVEMENT RECOMMENDATIONS
==================================================
📊 Current class balance:
   st_gall: 359 samples (22.4%)
   hispanic: 375 samples (23.3%)
   beneventan: 363 samples (22.6%)
   square: 509 samples (31.7%)

⚖️ Imbalance ratio: 1.4:1
✅ Good class balance achieved!

🎨 Augmentation analysis:
   st_gall: 3.2x augmentation
      ⚠️ High augmentation - check for quality
   hispanic: 3.2x augmentation
      ⚠️ High augmentation - check for quality
   beneventan: 3.1x augmentation
      ⚠️ High augmentation - check for quality
   square: 1.2x augmentation

📖 Manuscript diversity:
   st_gall: 1 manuscripts
      🚨 CRITICAL: Only 1 manuscript(s) - need more diversity!
   hispanic: 2 manuscripts
      ⚠️ Limited diversity - consider adding more manuscripts
   beneventan: 1 manuscripts
      🚨 CRITICAL: Only 1 manuscript(s) - need more diversity!
   square: 3 manuscripts
      ⚠️ Limited diversity - consider adding more manuscripts

🎯 PRIORITY ACTIONS:
   Priority fixes needed:
   - st_gall: manuscript diversity, excessive augmentation, underrepresented
   - hispanic: excessive augmentation, underrepresented
   - beneventan: manuscript diversity, excessive augmentation, underrepresented
   - square: underrepresented
📋 Generating comprehensive report...
   📄 Report saved: analysis_results/comprehensive_analysis_report.txt

🎉 ANALYSIS COMPLETE!
📁 All results saved to: analysis_results
📊 Key files:
   - confusion_matrices/all_confusion_matrices.png
   - misclassifications/misclassifications_grid.png
   - confidence_analysis.png
   - dataset_analysis/dataset_composition.png
   - comprehensive_analysis_report.txt

💡 QUICK INSIGHTS:
   📈 Average model accuracy: 0.760 ± 0.142
   ⚠️ High model variance - check training stability
   🏆 Excellent performance for 4-class paleography!