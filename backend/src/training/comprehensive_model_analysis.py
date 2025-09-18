#!/usr/bin/env python3
"""
Comprehensive POSSUMM Model Analysis Suite
Visualize misclassifications, confusion matrices, and dataset insights for model improvement.
"""

import os
import sys
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
from pathlib import Path
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
import cv2

import possumm_config as possumm_config
from dataset import create_dataset
from working_dual_pathway import create_dual_pathway_model

class POSSUMMAnalyzer:
    """Comprehensive analysis of POSSUMM model performance and dataset."""
    
    def __init__(self, models_dir=".", output_dir="analysis_results", force_dataset_type=None):
        self.models_dir = models_dir
        self.output_dir = output_dir
        
        # FIXED: Force configuration based on model type
        if force_dataset_type:
            possumm_config.configure_for_dataset_type(force_dataset_type)
            print(f"🔧 Forced configuration to: {force_dataset_type}")
            print(f"🔧 Feature dimension: {possumm_config.EXPECTED_FEATURE_DIM}")
        
        self.class_names = possumm_config.CLASS_NAMES
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "misclassifications"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "confusion_matrices"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "dataset_analysis"), exist_ok=True)
        
        print(f"📊 POSSUMM Analyzer initialized")
        print(f"   Dataset type: {possumm_config.DATASET_TYPE}")
        print(f"   Output directory: {output_dir}")
        print(f"   Classes: {self.class_names}")
        print(f"   Feature dimension: {possumm_config.EXPECTED_FEATURE_DIM}")
    
    def load_model_weights(self, weights_path):
        """Load a trained model with weights."""
        print(f"🔄 Loading model: {weights_path}")
        
        model = create_dual_pathway_model(
            architecture="resnet50",
            use_features=True,
            num_features=possumm_config.EXPECTED_FEATURE_DIM,
            num_classes=possumm_config.NUM_CLASSES,
            input_shape=possumm_config.IMAGE_SIZE + (3,)
        )
        
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        model.load_weights(weights_path)
        return model
    
    def prepare_test_data(self):
        """Prepare test data for evaluation."""
        print("📂 Preparing test data...")
        
        # Load features database
        features_db = None
        if os.path.exists(possumm_config.FEATURES_DB_PATH):
            with open(possumm_config.FEATURES_DB_PATH, 'rb') as f:
                features_db = pickle.load(f)
            print(f"   ✅ Loaded features database: {len(features_db)} entries")
        
        # Collect test samples
        test_image_paths = []
        test_labels = []
        test_features = []
        
        test_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, "test")
        if os.path.exists(test_dir):
            for class_idx, class_name in enumerate(self.class_names):
                class_dir = os.path.join(test_dir, class_name)
                if not os.path.exists(class_dir):
                    continue
                    
                files = [f for f in os.listdir(class_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                for filename in files:
                    image_path = os.path.join(class_dir, filename)
                    test_image_paths.append(image_path)
                    test_labels.append(class_idx)
                    
                    # Get features
                    if features_db and filename in features_db:
                        test_features.append(features_db[filename])
                    else:
                        test_features.append(np.zeros(possumm_config.EXPECTED_FEATURE_DIM))
        
        print(f"   📊 Test samples: {len(test_image_paths)}")
        
        # Create test dataset
        test_dataset, test_size = create_dataset(
            source_data=(test_image_paths, test_labels, test_features),
            features_db=features_db,
            batch_size=32,
            is_training=False,
            use_features=True,
            num_features=possumm_config.EXPECTED_FEATURE_DIM
        )
        
        return test_dataset, test_image_paths, test_labels, test_features
    
    def evaluate_single_model(self, model, test_dataset, test_labels, model_name="model"):
        """Evaluate a single model and return predictions."""
        print(f"🔍 Evaluating {model_name}...")
        
        # Get predictions
        predictions = model.predict(test_dataset, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        confidence_scores = np.max(predictions, axis=1)
        
        # Calculate metrics
        accuracy = np.mean(predicted_classes == test_labels)
        print(f"   Accuracy: {accuracy:.4f}")
        
        return {
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'confidence_scores': confidence_scores,
            'accuracy': accuracy,
            'model_name': model_name
        }
    
    def create_confusion_matrices(self, results_list, test_labels):
        """Create comprehensive confusion matrices."""
        print("📊 Creating confusion matrices...")
        
        n_models = len(results_list)
        
        # Determine subplot layout
        if n_models == 1:
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            axes = [ax]
        elif n_models == 2:
            fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        elif n_models <= 4:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            axes = axes.flatten()
        else:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            axes = axes.flatten()
        
        fig.suptitle('POSSUMM Confusion Matrices Analysis', fontsize=16, fontweight='bold')
        
        # Individual model confusion matrices
        for idx, results in enumerate(results_list):
            if idx >= len(axes) - 1:  # Reserve last subplot for ensemble
                break
                
            ax = axes[idx]
            cm = confusion_matrix(test_labels, results['predicted_classes'])
            
            # Normalize confusion matrix
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(cm_normalized, annot=True, fmt='.3f', cmap='Blues',
                       xticklabels=self.class_names, yticklabels=self.class_names,
                       ax=ax, cbar_kws={'shrink': 0.8})
            
            ax.set_title(f'{results["model_name"]}\nAccuracy: {results["accuracy"]:.3f}')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
        
        # Ensemble confusion matrix (if multiple models)
        if len(results_list) > 1:
            # Average predictions across models
            ensemble_predictions = np.mean([r['predictions'] for r in results_list], axis=0)
            ensemble_predicted = np.argmax(ensemble_predictions, axis=1)
            ensemble_accuracy = np.mean(ensemble_predicted == test_labels)
            
            # Use last available subplot
            ensemble_idx = min(len(results_list), len(axes) - 1)
            ax = axes[ensemble_idx]
            
            cm_ensemble = confusion_matrix(test_labels, ensemble_predicted)
            cm_ensemble_norm = cm_ensemble.astype('float') / cm_ensemble.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(cm_ensemble_norm, annot=True, fmt='.3f', cmap='Greens',
                       xticklabels=self.class_names, yticklabels=self.class_names,
                       ax=ax, cbar_kws={'shrink': 0.8})
            
            ax.set_title(f'Ensemble Model\nAccuracy: {ensemble_accuracy:.3f}')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
        
        # Hide unused subplots
        used_subplots = min(len(results_list) + (1 if len(results_list) > 1 else 0), len(axes))
        for idx in range(used_subplots, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "confusion_matrices", "all_confusion_matrices.png"), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_misclassifications(self, results, test_image_paths, test_labels, max_per_class=5):
        """Analyze and visualize misclassifications."""
        print("🔍 Analyzing misclassifications...")
        
        predicted_classes = results['predicted_classes']
        confidence_scores = results['confidence_scores']
        
        # Find misclassifications
        misclassified_indices = np.where(predicted_classes != test_labels)[0]
        
        print(f"   Total misclassifications: {len(misclassified_indices)}")
        
        # Group misclassifications by true class
        misclass_by_true_class = defaultdict(list)
        
        for idx in misclassified_indices:
            true_class = test_labels[idx]
            pred_class = predicted_classes[idx]
            confidence = confidence_scores[idx]
            
            misclass_by_true_class[true_class].append({
                'idx': idx,
                'image_path': test_image_paths[idx],
                'true_class': true_class,
                'predicted_class': pred_class,
                'confidence': confidence
            })
        
        # Create misclassification visualization
        fig, axes = plt.subplots(len(self.class_names), max_per_class, 
                                figsize=(max_per_class * 3, len(self.class_names) * 3))
        fig.suptitle('POSSUMM Misclassifications Analysis', fontsize=16, fontweight='bold')
        
        for true_class_idx, class_name in enumerate(self.class_names):
            misclassifications = misclass_by_true_class[true_class_idx]
            
            # Sort by confidence (most confident wrong predictions first)
            misclassifications.sort(key=lambda x: x['confidence'], reverse=True)
            
            for col in range(max_per_class):
                ax = axes[true_class_idx, col]
                
                if col < len(misclassifications):
                    # Load and display image
                    misclass = misclassifications[col]
                    
                    try:
                        img = cv2.imread(misclass['image_path'])
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        
                        ax.imshow(img)
                        ax.set_title(f'True: {class_name}\n'
                                   f'Pred: {self.class_names[misclass["predicted_class"]]}\n'
                                   f'Conf: {misclass["confidence"]:.3f}', 
                                   fontsize=10)
                    except:
                        ax.text(0.5, 0.5, 'Image\nLoad\nError', 
                               ha='center', va='center', transform=ax.transAxes)
                else:
                    ax.text(0.5, 0.5, 'No\nMisclass.', 
                           ha='center', va='center', transform=ax.transAxes)
                
                ax.set_xticks([])
                ax.set_yticks([])
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "misclassifications", "misclassifications_grid.png"), 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        return misclass_by_true_class
    
    def analyze_confidence_distribution(self, results_list, test_labels):
        """Analyze confidence score distributions."""
        print("📊 Analyzing confidence distributions...")
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('POSSUMM Confidence Analysis', fontsize=16, fontweight='bold')
        
        # Overall confidence distribution
        ax = axes[0, 0]
        for results in results_list:
            ax.hist(results['confidence_scores'], bins=30, alpha=0.7, 
                   label=results['model_name'], density=True)
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Density')
        ax.set_title('Overall Confidence Distribution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Confidence by correctness
        ax = axes[0, 1]
        for results in results_list:
            correct_mask = results['predicted_classes'] == test_labels
            
            correct_conf = results['confidence_scores'][correct_mask]
            incorrect_conf = results['confidence_scores'][~correct_mask]
            
            ax.hist(correct_conf, bins=20, alpha=0.7, label=f'{results["model_name"]} Correct', 
                   color='green', density=True)
            ax.hist(incorrect_conf, bins=20, alpha=0.7, label=f'{results["model_name"]} Incorrect', 
                   color='red', density=True)
        
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Density')
        ax.set_title('Confidence: Correct vs Incorrect')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Confidence by class
        ax = axes[1, 0]
        for class_idx, class_name in enumerate(self.class_names):
            class_mask = np.array(test_labels) == class_idx
            if np.any(class_mask):
                class_confidences = []
                for results in results_list:
                    class_conf = results['confidence_scores'][class_mask]
                    class_confidences.extend(class_conf)
                
                ax.hist(class_confidences, bins=15, alpha=0.7, label=class_name, density=True)
        
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Density')
        ax.set_title('Confidence Distribution by Class')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Accuracy vs Confidence calibration
        ax = axes[1, 1]
        confidence_bins = np.linspace(0, 1, 11)
        
        for results in results_list:
            bin_accuracies = []
            bin_centers = []
            
            for i in range(len(confidence_bins) - 1):
                bin_mask = ((results['confidence_scores'] >= confidence_bins[i]) & 
                           (results['confidence_scores'] < confidence_bins[i + 1]))
                
                if np.any(bin_mask):
                    bin_accuracy = np.mean(results['predicted_classes'][bin_mask] == 
                                         np.array(test_labels)[bin_mask])
                    bin_accuracies.append(bin_accuracy)
                    bin_centers.append((confidence_bins[i] + confidence_bins[i + 1]) / 2)
            
            ax.plot(bin_centers, bin_accuracies, 'o-', label=results['model_name'], 
                   linewidth=2, markersize=6)
        
        # Perfect calibration line
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect Calibration')
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Accuracy')
        ax.set_title('Model Calibration')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "confidence_analysis.png"), 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_dataset_composition(self):
        """Analyze dataset composition and suggest improvements."""
        print("🔬 Analyzing dataset composition...")
        
        # Analyze each subset
        subset_stats = {}
        
        for subset in ['train', 'validation', 'test']:
            subset_dir = os.path.join(possumm_config.PROCESSED_DATA_ROOT, subset)
            if not os.path.exists(subset_dir):
                continue
            
            class_counts = {}
            manuscript_diversity = defaultdict(set)
            augmentation_ratios = {}
            
            for class_name in self.class_names:
                class_dir = os.path.join(subset_dir, class_name)
                if not os.path.exists(class_dir):
                    class_counts[class_name] = 0
                    continue
                
                files = [f for f in os.listdir(class_dir) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                class_counts[class_name] = len(files)
                
                # Count augmented vs original
                augmented = sum(1 for f in files if 'aug' in f)
                original = len(files) - augmented
                augmentation_ratios[class_name] = augmented / max(original, 1)
                
                # Manuscript diversity (simplified)
                for filename in files:
                    manuscript_id = filename.split('_')[0]  # Simplified extraction
                    manuscript_diversity[class_name].add(manuscript_id)
            
            subset_stats[subset] = {
                'class_counts': class_counts,
                'manuscript_diversity': {k: len(v) for k, v in manuscript_diversity.items()},
                'augmentation_ratios': augmentation_ratios
            }
        
        # Create dataset analysis plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('POSSUMM Dataset Composition Analysis', fontsize=16, fontweight='bold')
        
        # Class distribution across subsets
        ax = axes[0, 0]
        x = np.arange(len(self.class_names))
        width = 0.25
        
        for i, subset in enumerate(['train', 'validation', 'test']):
            if subset in subset_stats:
                counts = [subset_stats[subset]['class_counts'].get(c, 0) for c in self.class_names]
                ax.bar(x + i * width, counts, width, label=subset, alpha=0.8)
        
        ax.set_xlabel('Class')
        ax.set_ylabel('Number of Samples')
        ax.set_title('Class Distribution Across Subsets')
        ax.set_xticks(x + width)
        ax.set_xticklabels(self.class_names, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Class balance visualization
        ax = axes[0, 1]
        train_counts = [subset_stats['train']['class_counts'].get(c, 0) for c in self.class_names]
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
        wedges, texts, autotexts = ax.pie(train_counts, labels=self.class_names, autopct='%1.1f%%',
                                         colors=colors, startangle=90)
        ax.set_title('Training Set Class Balance')
        
        # Augmentation ratios
        ax = axes[1, 0]
        aug_ratios = [subset_stats['train']['augmentation_ratios'].get(c, 0) for c in self.class_names]
        bars = ax.bar(self.class_names, aug_ratios, color=colors, alpha=0.8)
        ax.set_xlabel('Class')
        ax.set_ylabel('Augmentation Ratio (aug/original)')
        ax.set_title('Data Augmentation by Class')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, ratio in zip(bars, aug_ratios):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                   f'{ratio:.1f}x', ha='center', va='bottom')
        
        # Manuscript diversity
        ax = axes[1, 1]
        diversity = [subset_stats['train']['manuscript_diversity'].get(c, 0) for c in self.class_names]
        bars = ax.bar(self.class_names, diversity, color=colors, alpha=0.8)
        ax.set_xlabel('Class')
        ax.set_ylabel('Number of Manuscripts')
        ax.set_title('Manuscript Diversity by Class')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, div in zip(bars, diversity):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                   f'{int(div)}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "dataset_analysis", "dataset_composition.png"), 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # Generate recommendations
        self.generate_dataset_recommendations(subset_stats)
        
        return subset_stats
    
    def generate_dataset_recommendations(self, subset_stats):
        """Generate recommendations for dataset improvement."""
        print("\n💡 DATASET IMPROVEMENT RECOMMENDATIONS")
        print("=" * 50)
        
        train_stats = subset_stats.get('train', {})
        class_counts = train_stats.get('class_counts', {})
        
        if not class_counts:
            print("❌ No training data found for analysis")
            return
        
        # Check class balance
        counts = list(class_counts.values())
        if counts:
            max_count = max(counts)
            min_count = min(counts)
            imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
            
            print(f"📊 Current class balance:")
            for class_name, count in class_counts.items():
                percentage = (count / sum(counts)) * 100 if sum(counts) > 0 else 0
                print(f"   {class_name}: {count} samples ({percentage:.1f}%)")
            
            print(f"\n⚖️ Imbalance ratio: {imbalance_ratio:.1f}:1")
            
            if imbalance_ratio > 2.0:
                print(f"🚨 RECOMMENDATION: Further balance classes")
                print(f"   - Target ratio: <2:1 for stable training")
                print(f"   - Consider reducing dominant classes or augmenting minority classes")
            else:
                print(f"✅ Good class balance achieved!")
        
        # Check augmentation ratios
        aug_ratios = train_stats.get('augmentation_ratios', {})
        print(f"\n🎨 Augmentation analysis:")
        for class_name, ratio in aug_ratios.items():
            print(f"   {class_name}: {ratio:.1f}x augmentation")
            
            if ratio > 3.0:
                print(f"      ⚠️ High augmentation - check for quality")
            elif ratio < 1.0:
                print(f"      📈 Could benefit from more augmentation")
        
        # Check manuscript diversity
        diversity = train_stats.get('manuscript_diversity', {})
        print(f"\n📖 Manuscript diversity:")
        for class_name, count in diversity.items():
            print(f"   {class_name}: {count} manuscripts")
            
            if count < 2:
                print(f"      🚨 CRITICAL: Only {count} manuscript(s) - need more diversity!")
            elif count < 5:
                print(f"      ⚠️ Limited diversity - consider adding more manuscripts")
        
        # Overall recommendations
        print(f"\n🎯 PRIORITY ACTIONS:")
        
        # Find classes with issues
        issues = []
        for class_name in self.class_names:
            class_issues = []
            
            if diversity.get(class_name, 0) < 2:
                class_issues.append("manuscript diversity")
            if aug_ratios.get(class_name, 0) > 3:
                class_issues.append("excessive augmentation")
            if class_counts.get(class_name, 0) < min(counts) * 1.5:
                class_issues.append("underrepresented")
            
            if class_issues:
                issues.append(f"{class_name}: {', '.join(class_issues)}")
        
        if issues:
            print(f"   Priority fixes needed:")
            for issue in issues:
                print(f"   - {issue}")
        else:
            print(f"   ✅ Dataset is well-balanced and diverse!")
            print(f"   📈 Ready for production training!")
    
    def generate_comprehensive_report(self, results_list, test_labels, misclassifications):
        """Generate a comprehensive analysis report."""
        print("📋 Generating comprehensive report...")
        
        report_path = os.path.join(self.output_dir, "comprehensive_analysis_report.txt")
        
        with open(report_path, 'w') as f:
            f.write("POSSUMM MODEL ANALYSIS COMPREHENSIVE REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            # Model performance summary
            f.write("📊 MODEL PERFORMANCE SUMMARY\n")
            f.write("-" * 30 + "\n")
            
            for results in results_list:
                f.write(f"{results['model_name']}:\n")
                f.write(f"  Accuracy: {results['accuracy']:.4f}\n")
                f.write(f"  Mean Confidence: {np.mean(results['confidence_scores']):.4f}\n")
                f.write(f"  Std Confidence: {np.std(results['confidence_scores']):.4f}\n\n")
            
            # Classification report
            if results_list:
                best_model = max(results_list, key=lambda x: x['accuracy'])
                f.write("🎯 DETAILED CLASSIFICATION REPORT (Best Model)\n")
                f.write("-" * 40 + "\n")
                
                report = classification_report(
                    test_labels, 
                    best_model['predicted_classes'],
                    target_names=self.class_names,
                    digits=4
                )
                f.write(report + "\n\n")
            
            # Misclassification analysis
            f.write("🔍 MISCLASSIFICATION ANALYSIS\n")
            f.write("-" * 30 + "\n")
            
            for true_class_idx, class_name in enumerate(self.class_names):
                misclass_count = len(misclassifications.get(true_class_idx, []))
                total_class = sum(1 for label in test_labels if label == true_class_idx)
                error_rate = misclass_count / max(total_class, 1)
                
                f.write(f"{class_name}:\n")
                f.write(f"  Misclassifications: {misclass_count}/{total_class} ({error_rate:.2%})\n")
                
                if misclass_count > 0:
                    # Most common confusions
                    confusions = Counter()
                    for misclass in misclassifications.get(true_class_idx, []):
                        pred_class = misclass['predicted_class']
                        confusions[self.class_names[pred_class]] += 1
                    
                    f.write(f"  Most confused with: {dict(confusions.most_common(3))}\n")
                f.write("\n")
            
            f.write("📈 RECOMMENDATIONS FOR MODEL IMPROVEMENT\n")
            f.write("-" * 40 + "\n")
            f.write("Based on the analysis above:\n\n")
            
            # Generate specific recommendations
            if results_list:
                avg_accuracy = np.mean([r['accuracy'] for r in results_list])
                if avg_accuracy < 0.6:
                    f.write("🚨 PRIORITY: Low overall accuracy\n")
                    f.write("  - Consider more training data\n")
                    f.write("  - Experiment with different architectures\n")
                    f.write("  - Review data quality and labeling\n\n")
                elif avg_accuracy < 0.8:
                    f.write("📈 MODERATE: Good but improvable accuracy\n")
                    f.write("  - Fine-tune hyperparameters\n")
                    f.write("  - Experiment with ensemble methods\n")
                    f.write("  - Add more diverse training data\n\n")
                else:
                    f.write("✅ EXCELLENT: High accuracy achieved\n")
                    f.write("  - Focus on reducing false positives\n")
                    f.write("  - Consider model compression for deployment\n")
                    f.write("  - Implement confidence thresholding\n\n")
        
        print(f"   📄 Report saved: {report_path}")

def detect_model_type(model_files):
    """Detect whether models are global or local based on filenames."""
    if any("global_model" in f for f in model_files):
        return "global"
    elif any("local_model" in f for f in model_files):
        return "local"
    else:
        # Default to global if ambiguous
        return "global"

def main():
    """Main analysis function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Comprehensive POSSUMM Model Analysis")
    parser.add_argument('--models_pattern', type=str, default="*model_fold*_best.weights.h5",
                       help='Pattern to match model files')
    parser.add_argument('--output_dir', type=str, default="analysis_results",
                       help='Output directory for analysis results')
    parser.add_argument('--max_models', type=int, default=5,
                       help='Maximum number of models to analyze')
    parser.add_argument('--force_dataset_type', type=str, choices=['global', 'local'], default=None,
                       help='Force dataset type (global=10 features, local=8 features)')
    
    args = parser.parse_args()
    
    print("🎯 POSSUMM COMPREHENSIVE MODEL ANALYSIS")
    print("=" * 50)
    
    # Find model files - now catches both regular and global models
    model_files = []
    for file in os.listdir("."):
        # Updated pattern to match both "model_fold" and "global_model_fold"
        if "best.weights.h5" in file and ("model_fold" in file or "global_model_fold" in file):
            model_files.append(file)
    
    model_files = sorted(model_files)[:args.max_models]
    
    if not model_files:
        print("❌ No model files found!")
        print("   Expected patterns:")
        print("   - model_fold*_best.weights.h5 (regular models)")
        print("   - global_model_fold*_best.weights.h5 (global models)")
        print("   Make sure you're in the directory with trained models")
        return
    
    print(f"📁 Found {len(model_files)} model files:")
    for f in model_files:
        print(f"   - {f}")
    
    # FIXED: Auto-detect model type and force correct configuration
    if args.force_dataset_type:
        force_type = args.force_dataset_type
        print(f"🔧 Manual override: forcing {force_type} configuration")
    else:
        force_type = detect_model_type(model_files)
        print(f"🔍 Auto-detected model type: {force_type}")
        print(f"🔧 Forcing configuration to match model type")
    
    # Initialize analyzer with forced configuration
    analyzer = POSSUMMAnalyzer(output_dir=args.output_dir, force_dataset_type=force_type)
    
    # Prepare test data
    test_dataset, test_image_paths, test_labels, test_features = analyzer.prepare_test_data()
    
    if len(test_labels) == 0:
        print("❌ No test data found! Make sure test set exists")
        return
    
    # Evaluate all models
    results_list = []
    
    for model_file in model_files:
        try:
            model = analyzer.load_model_weights(model_file)
            model_name = model_file.replace('.weights.h5', '').replace('model_', '')
            
            results = analyzer.evaluate_single_model(
                model, test_dataset, test_labels, model_name
            )
            results_list.append(results)
            
        except Exception as e:
            print(f"   ⚠️ Failed to load {model_file}: {e}")
    
    if not results_list:
        print("❌ No models could be loaded successfully!")
        return
    
    print(f"\n🎯 ANALYSIS RESULTS:")
    for results in results_list:
        print(f"   {results['model_name']}: {results['accuracy']:.4f} accuracy")
    
    # Create comprehensive analysis
    print(f"\n🔍 Creating comprehensive visualizations...")
    
    # 1. Confusion matrices
    analyzer.create_confusion_matrices(results_list, test_labels)
    
    # 2. Misclassification analysis
    best_model_results = max(results_list, key=lambda x: x['accuracy'])
    misclassifications = analyzer.analyze_misclassifications(
        best_model_results, test_image_paths, test_labels
    )
    
    # 3. Confidence analysis
    analyzer.analyze_confidence_distribution(results_list, test_labels)
    
    # 4. Dataset composition analysis
    dataset_stats = analyzer.analyze_dataset_composition()
    
    # 5. Generate comprehensive report
    analyzer.generate_comprehensive_report(results_list, test_labels, misclassifications)
    
    print(f"\n🎉 ANALYSIS COMPLETE!")
    print(f"📁 All results saved to: {args.output_dir}")
    print(f"📊 Key files:")
    print(f"   - confusion_matrices/all_confusion_matrices.png")
    print(f"   - misclassifications/misclassifications_grid.png") 
    print(f"   - confidence_analysis.png")
    print(f"   - dataset_analysis/dataset_composition.png")
    print(f"   - comprehensive_analysis_report.txt")
    
    # Summary recommendations
    print(f"\n💡 QUICK INSIGHTS:")
    
    avg_accuracy = np.mean([r['accuracy'] for r in results_list])
    std_accuracy = np.std([r['accuracy'] for r in results_list])
    
    print(f"   📈 Average model accuracy: {avg_accuracy:.3f} ± {std_accuracy:.3f}")
    
    if std_accuracy < 0.05:
        print(f"   ✅ Excellent model consistency!")
    elif std_accuracy < 0.1:
        print(f"   👍 Good model consistency")
    else:
        print(f"   ⚠️ High model variance - check training stability")
    
    if avg_accuracy > 0.75:
        print(f"   🏆 Excellent performance for 4-class paleography!")
    elif avg_accuracy > 0.65:
        print(f"   👍 Good performance - room for optimization")
    else:
        print(f"   📈 Moderate performance - consider data/architecture improvements")

if __name__ == "__main__":
    main()