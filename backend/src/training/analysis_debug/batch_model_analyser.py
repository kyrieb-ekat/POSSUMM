#!/usr/bin/env python3
"""
Enhanced POSSUMM Model Analysis Suite
Evaluate all models in a directory and identify top performers.
"""

import os
import sys
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
import cv2
import pandas as pd
import glob

import possumm_config  # or possumm_config if you renamed it
from dataset import create_dataset
from working_dual_pathway import create_dual_pathway_model

class EnhancedPOSSUMMAnalyzer:
    """Enhanced comprehensive analysis with automatic model ranking."""
    
    def __init__(self, models_dir=".", output_dir="analysis_results", force_dataset_type=None):
        self.models_dir = models_dir
        self.output_dir = output_dir
        
        # Force configuration based on model type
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
        os.makedirs(os.path.join(output_dir, "model_rankings"), exist_ok=True)
        
        print(f"📊 Enhanced POSSUMM Analyzer initialized")
        print(f"   Dataset type: {possumm_config.DATASET_TYPE}")
        print(f"   Output directory: {output_dir}")
        print(f"   Classes: {self.class_names}")
        print(f"   Feature dimension: {possumm_config.EXPECTED_FEATURE_DIM}")
    
    def find_all_models(self, model_patterns=None):
        """Find all model files in the directory based on patterns."""
        if model_patterns is None:
            model_patterns = [
                "*model_fold*_best.weights.h5",
                "*global_model_fold*_best.weights.h5",
                "*local_model_fold*_best.weights.h5",
                "*model*.h5",
                "*model*.weights.h5"
            ]
        
        model_files = []
        for pattern in model_patterns:
            pattern_path = os.path.join(self.models_dir, pattern)
            found_files = glob.glob(pattern_path)
            model_files.extend(found_files)
        
        # Remove duplicates and sort
        model_files = sorted(list(set(model_files)))
        
        print(f"🔍 Found {len(model_files)} model files:")
        for f in model_files:
            print(f"   - {os.path.basename(f)}")
        
        return model_files
    
    def detect_model_feature_dim(self, weights_path):
        """Detect the feature dimension of a model by examining its filename and trying different configurations."""
        filename = os.path.basename(weights_path).lower()
        
        # Try to detect from filename
        if "global" in filename:
            return 10  # Global models typically use 10 features
        elif "local" in filename:
            return 8   # Local models typically use 8 features
        else:
            # Default to current config, but we'll try both if loading fails
            return possumm_config.EXPECTED_FEATURE_DIM
    
    def load_model_weights(self, weights_path):
        """Load a trained model with weights, auto-detecting the correct architecture."""
        print(f"🔄 Loading model: {os.path.basename(weights_path)}")
        
        # First, try to detect the expected feature dimension
        detected_dim = self.detect_model_feature_dim(weights_path)
        
        # Try loading with detected dimension first
        feature_dims_to_try = [detected_dim]
        
        # Add other common dimensions as fallbacks
        common_dims = [6, 8, 10, 12]  # Common feature dimensions in POSSUMM
        for dim in common_dims:
            if dim not in feature_dims_to_try:
                feature_dims_to_try.append(dim)
        
        last_error = None
        
        for feature_dim in feature_dims_to_try:
            try:
                print(f"   🔍 Trying with {feature_dim} features...")
                
                model = create_dual_pathway_model(
                    architecture="resnet50",
                    use_features=True,
                    num_features=feature_dim,
                    num_classes=possumm_config.NUM_CLASSES,
                    input_shape=possumm_config.IMAGE_SIZE + (3,)
                )
                
                model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                    loss='sparse_categorical_crossentropy',
                    metrics=['accuracy']
                )
                
                # Try to load weights
                model.load_weights(weights_path)
                print(f"   ✅ Successfully loaded with {feature_dim} features")
                return model
                
            except Exception as e:
                last_error = e
                print(f"   ⚠️ Failed with {feature_dim} features: {str(e)[:100]}...")
                # Clear the failed model
                del model
                tf.keras.backend.clear_session()
                continue
        
        # If all attempts failed, try loading without features
        try:
            print(f"   🔍 Trying without features (image-only model)...")
            
            model = create_dual_pathway_model(
                architecture="resnet50",
                use_features=False,
                num_features=0,
                num_classes=possumm_config.NUM_CLASSES,
                input_shape=possumm_config.IMAGE_SIZE + (3,)
            )
            
            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            
            model.load_weights(weights_path)
            print(f"   ✅ Successfully loaded as image-only model")
            return model
            
        except Exception as e:
            print(f"   ❌ All loading attempts failed. Last error: {last_error}")
            raise last_error
    
    def prepare_test_data(self, feature_dim=None):
        """Prepare test data for evaluation with flexible feature dimensions."""
        print("📂 Preparing test data...")
        
        # Use provided feature_dim or fall back to config
        if feature_dim is None:
            feature_dim = possumm_config.EXPECTED_FEATURE_DIM
        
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
                    
                    # Get features - adapt to required dimension
                    if features_db and filename in features_db:
                        stored_features = features_db[filename]
                        if isinstance(stored_features, dict) and 'features_vector' in stored_features:
                            feature_vector = stored_features['features_vector']
                        else:
                            feature_vector = stored_features
                        
                        # Adapt feature vector to required dimension
                        if len(feature_vector) >= feature_dim:
                            # Truncate if too long
                            adapted_features = feature_vector[:feature_dim]
                        else:
                            # Pad with zeros if too short
                            adapted_features = feature_vector + [0.0] * (feature_dim - len(feature_vector))
                        
                        test_features.append(adapted_features)
                    else:
                        # No features available - use zeros
                        test_features.append([0.0] * feature_dim)
        
        print(f"   📊 Test samples: {len(test_image_paths)}")
        print(f"   🔧 Using feature dimension: {feature_dim}")
        
        return test_image_paths, test_labels, test_features
    
    def create_test_dataset_for_model(self, model, test_image_paths, test_labels, test_features):
        """Create a test dataset compatible with the given model's architecture."""
        
        # Determine if model uses features by checking its inputs
        model_inputs = model.inputs
        uses_features = len(model_inputs) > 1
        
        if uses_features:
            # Model expects both image and feature inputs
            feature_dim = model_inputs[1].shape[-1]  # Get feature dimension from model
            
            # Adapt test features to match model's expected dimension
            adapted_features = []
            for features in test_features:
                if len(features) >= feature_dim:
                    adapted_features.append(features[:feature_dim])
                else:
                    adapted_features.append(features + [0.0] * (feature_dim - len(features)))
            
            print(f"   🔧 Creating dataset with {feature_dim} features")
            
            # Create dataset with features
            test_dataset, _ = create_dataset(
                source_data=(test_image_paths, test_labels, adapted_features),
                features_db=None,  # We're providing features directly
                batch_size=32,
                is_training=False,
                use_features=True,
                num_features=feature_dim
            )
        else:
            # Model only expects image inputs
            print(f"   🔧 Creating image-only dataset")
            
            test_dataset, _ = create_dataset(
                source_data=(test_image_paths, test_labels, test_features),
                features_db=None,
                batch_size=32,
                is_training=False,
                use_features=False,
                num_features=0
            )
        
        return test_dataset
    def evaluate_single_model(self, model, test_image_paths, test_labels, test_features, model_name="model"):
        """Evaluate a single model and return comprehensive metrics."""
        print(f"🔍 Evaluating {model_name}...")
        
        # Create dataset compatible with this specific model
        test_dataset = self.create_test_dataset_for_model(model, test_image_paths, test_labels, test_features)
        
        # Get predictions
        predictions = model.predict(test_dataset, verbose=0)
        predicted_classes = np.argmax(predictions, axis=1)
        confidence_scores = np.max(predictions, axis=1)
        
        # Calculate comprehensive metrics
        accuracy = np.mean(predicted_classes == test_labels)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            test_labels, predicted_classes, average=None, zero_division=0
        )
        
        # Macro averages
        macro_precision = np.mean(precision)
        macro_recall = np.mean(recall)
        macro_f1 = np.mean(f1)
        
        # Confidence statistics
        mean_confidence = np.mean(confidence_scores)
        std_confidence = np.std(confidence_scores)
        
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   Macro F1: {macro_f1:.4f}")
        print(f"   Mean Confidence: {mean_confidence:.4f}")
        
        return {
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'confidence_scores': confidence_scores,
            'accuracy': accuracy,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'mean_confidence': mean_confidence,
            'std_confidence': std_confidence,
            'per_class_precision': precision,
            'per_class_recall': recall,
            'per_class_f1': f1,
            'per_class_support': support,
            'model_name': model_name,
            'model_path': model_name  # Store original path if needed
        }
    
    def evaluate_all_models(self, model_files, test_image_paths, test_labels, test_features, max_models=None):
        """Evaluate all models and return results."""
        if max_models:
            model_files = model_files[:max_models]
        
        all_results = []
        failed_models = []
        
        for model_file in model_files:
            try:
                model = self.load_model_weights(model_file)
                model_name = os.path.basename(model_file).replace('.weights.h5', '').replace('.h5', '')
                
                results = self.evaluate_single_model(
                    model, test_image_paths, test_labels, test_features, model_name
                )
                results['model_path'] = model_file
                all_results.append(results)
                
                # Clear model from memory
                del model
                tf.keras.backend.clear_session()
                
            except Exception as e:
                print(f"   ⚠️ Failed to load {os.path.basename(model_file)}: {e}")
                failed_models.append((model_file, str(e)))
        
        print(f"\n📊 Evaluation Summary:")
        print(f"   ✅ Successfully evaluated: {len(all_results)} models")
        print(f"   ❌ Failed: {len(failed_models)} models")
        
        return all_results, failed_models
    
    def rank_models(self, results_list, ranking_criteria="accuracy", top_k=5):
        """Rank models based on specified criteria."""
        print(f"🏆 Ranking models by {ranking_criteria} (top {top_k})...")
        
        # Available ranking criteria
        valid_criteria = [
            "accuracy", "macro_f1", "macro_precision", "macro_recall", 
            "mean_confidence", "combined_score"
        ]
        
        if ranking_criteria not in valid_criteria:
            print(f"⚠️ Invalid criteria '{ranking_criteria}'. Using 'accuracy'.")
            ranking_criteria = "accuracy"
        
        # Calculate combined score if needed
        if ranking_criteria == "combined_score":
            for result in results_list:
                # Weighted combination: 50% accuracy, 30% F1, 20% confidence
                combined = (0.5 * result['accuracy'] + 
                           0.3 * result['macro_f1'] + 
                           0.2 * result['mean_confidence'])
                result['combined_score'] = combined
        
        # Sort by criteria (descending)
        sorted_results = sorted(results_list, key=lambda x: x[ranking_criteria], reverse=True)
        top_models = sorted_results[:top_k]
        
        print(f"\n🥇 TOP {top_k} MODELS BY {ranking_criteria.upper()}:")
        print("-" * 60)
        
        for i, result in enumerate(top_models, 1):
            print(f"{i:2d}. {result['model_name']:<30} {result[ranking_criteria]:.4f}")
            if ranking_criteria == "accuracy":
                print(f"     F1: {result['macro_f1']:.4f}, Confidence: {result['mean_confidence']:.4f}")
        
        return top_models, sorted_results
    
    def create_model_comparison_plots(self, results_list, top_models):
        """Create comprehensive comparison plots."""
        print("📊 Creating model comparison visualizations...")
        
        # 1. Performance comparison bar chart
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        model_names = [r['model_name'][:20] for r in results_list]  # Truncate long names
        
        # Accuracy comparison
        accuracies = [r['accuracy'] for r in results_list]
        bars1 = axes[0, 0].bar(range(len(model_names)), accuracies, color='skyblue')
        axes[0, 0].set_title('Model Accuracy Comparison')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(range(len(model_names)))
        axes[0, 0].set_xticklabels(model_names, rotation=45, ha='right')
        
        # Highlight top performers by comparing model names
        top_model_names = [m['model_name'] for m in top_models[:3]]
        for i, result in enumerate(results_list):
            if result['model_name'] in top_model_names:
                color = 'gold' if result['model_name'] == top_models[0]['model_name'] else 'orange'
                bars1[i].set_color(color)
        
        # F1 Score comparison
        f1_scores = [r['macro_f1'] for r in results_list]
        bars2 = axes[0, 1].bar(range(len(model_names)), f1_scores, color='lightgreen')
        axes[0, 1].set_title('Model F1 Score Comparison')
        axes[0, 1].set_ylabel('Macro F1 Score')
        axes[0, 1].set_xticks(range(len(model_names)))
        axes[0, 1].set_xticklabels(model_names, rotation=45, ha='right')
        
        # Confidence comparison
        confidences = [r['mean_confidence'] for r in results_list]
        bars3 = axes[1, 0].bar(range(len(model_names)), confidences, color='salmon')
        axes[1, 0].set_title('Model Confidence Comparison')
        axes[1, 0].set_ylabel('Mean Confidence')
        axes[1, 0].set_xticks(range(len(model_names)))
        axes[1, 0].set_xticklabels(model_names, rotation=45, ha='right')
        
        # Accuracy vs F1 scatter plot
        scatter = axes[1, 1].scatter(accuracies, f1_scores, alpha=0.7, s=100)
        
        # Annotate top models
        top_model_names_set = set(m['model_name'] for m in top_models[:5])
        for i, result in enumerate(results_list):
            if result['model_name'] in top_model_names_set:
                axes[1, 1].annotate(result['model_name'][:15], 
                                   (result['accuracy'], result['macro_f1']),
                                   xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        axes[1, 1].set_xlabel('Accuracy')
        axes[1, 1].set_ylabel('Macro F1 Score')
        axes[1, 1].set_title('Accuracy vs F1 Score')
        
        # Add performance quality zones
        axes[1, 1].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Poor F1 (< 0.5)')
        axes[1, 1].axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Poor Accuracy (< 0.5)')
        axes[1, 1].axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='Good F1 (> 0.7)')
        axes[1, 1].axvline(x=0.7, color='green', linestyle='--', alpha=0.5, label='Good Accuracy (> 0.7)')
        axes[1, 1].legend(fontsize=8)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "model_rankings", "model_comparison.png"), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Detailed top models heatmap
        if len(top_models) >= 3:
            metrics_data = []
            metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'Confidence']
            
            for result in top_models[:10]:  # Top 10 for heatmap
                metrics_data.append([
                    result['accuracy'],
                    result['macro_precision'],
                    result['macro_recall'],
                    result['macro_f1'],
                    result['mean_confidence']
                ])
            
            fig, ax = plt.subplots(figsize=(8, max(6, len(top_models[:10]) * 0.5)))
            heatmap_data = np.array(metrics_data)
            
            im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
            
            # Set ticks and labels
            ax.set_xticks(range(len(metrics_names)))
            ax.set_xticklabels(metrics_names)
            ax.set_yticks(range(len(top_models[:10])))
            ax.set_yticklabels([m['model_name'][:25] for m in top_models[:10]])
            
            # Add text annotations
            for i in range(len(top_models[:10])):
                for j in range(len(metrics_names)):
                    color = "white" if heatmap_data[i, j] < 0.5 else "black"
                    text = ax.text(j, i, f'{heatmap_data[i, j]:.3f}',
                                 ha="center", va="center", color=color, fontsize=8)
            
            ax.set_title("Top Models Performance Heatmap")
            plt.colorbar(im, ax=ax)
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, "model_rankings", "top_models_heatmap.png"), 
                       dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Additional diagnostic plot: Confidence vs Performance
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Color points by F1 score
        scatter = ax.scatter(confidences, accuracies, c=f1_scores, cmap='viridis', s=100, alpha=0.7)
        
        # Add colorbar
        cbar = plt.colorbar(scatter)
        cbar.set_label('F1 Score')
        
        # Annotate all models
        for i, result in enumerate(results_list):
            ax.annotate(result['model_name'][:10], 
                       (result['mean_confidence'], result['accuracy']),
                       xytext=(5, 5), textcoords='offset points', fontsize=8, alpha=0.8)
        
        # Add diagonal line showing ideal confidence-accuracy relationship
        ax.plot([0, 1], [0, 1], 'r--', alpha=0.5, label='Ideal Confidence-Accuracy')
        
        ax.set_xlabel('Mean Confidence')
        ax.set_ylabel('Accuracy')
        ax.set_title('Model Calibration: Confidence vs Accuracy\n(Color indicates F1 Score)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "model_rankings", "confidence_vs_accuracy.png"), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   ✅ Visualizations saved to {os.path.join(self.output_dir, 'model_rankings')}")
    
    def generate_ranking_report(self, results_list, top_models, ranking_criteria, failed_models):
        """Generate comprehensive ranking report."""
        print("📋 Generating ranking report...")
        
        report_path = os.path.join(self.output_dir, "model_rankings", "model_ranking_report.txt")
        
        with open(report_path, 'w') as f:
            f.write("POSSUMM MODEL RANKING REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Ranking Criteria: {ranking_criteria.upper()}\n")
            f.write(f"Total Models Evaluated: {len(results_list)}\n")
            f.write(f"Failed Models: {len(failed_models)}\n\n")
            
            # Top performers section
            f.write("🏆 TOP PERFORMING MODELS\n")
            f.write("-" * 30 + "\n")
            
            for i, result in enumerate(top_models, 1):
                f.write(f"\n{i}. {result['model_name']}\n")
                f.write(f"   Path: {result['model_path']}\n")
                f.write(f"   Accuracy: {result['accuracy']:.4f}\n")
                f.write(f"   Macro F1: {result['macro_f1']:.4f}\n")
                f.write(f"   Precision: {result['macro_precision']:.4f}\n")
                f.write(f"   Recall: {result['macro_recall']:.4f}\n")
                f.write(f"   Mean Confidence: {result['mean_confidence']:.4f}\n")
                f.write(f"   Std Confidence: {result['std_confidence']:.4f}\n")
                
                # Per-class performance
                f.write(f"   Per-class F1: ")
                for j, class_name in enumerate(self.class_names):
                    f.write(f"{class_name}={result['per_class_f1'][j]:.3f} ")
                f.write("\n")
            
            # Statistical summary
            f.write(f"\n📊 STATISTICAL SUMMARY\n")
            f.write("-" * 25 + "\n")
            
            all_accuracies = [r['accuracy'] for r in results_list]
            all_f1s = [r['macro_f1'] for r in results_list]
            
            f.write(f"Accuracy Statistics:\n")
            f.write(f"  Mean: {np.mean(all_accuracies):.4f}\n")
            f.write(f"  Std:  {np.std(all_accuracies):.4f}\n")
            f.write(f"  Min:  {np.min(all_accuracies):.4f}\n")
            f.write(f"  Max:  {np.max(all_accuracies):.4f}\n\n")
            
            f.write(f"F1 Score Statistics:\n")
            f.write(f"  Mean: {np.mean(all_f1s):.4f}\n")
            f.write(f"  Std:  {np.std(all_f1s):.4f}\n")
            f.write(f"  Min:  {np.min(all_f1s):.4f}\n")
            f.write(f"  Max:  {np.max(all_f1s):.4f}\n\n")
            
            # Recommendations
            f.write("💡 RECOMMENDATIONS\n")
            f.write("-" * 20 + "\n")
            
            best_model = top_models[0]
            worst_model = sorted_results[-1] if sorted_results else None
            
            # Performance-based recommendations
            if best_model['accuracy'] < 0.5:
                f.write("🚨 CRITICAL: Very low accuracy detected\n")
                f.write("   - All models performing poorly (< 50%)\n")
                f.write("   - Check data quality and labeling\n")
                f.write("   - Verify preprocessing pipeline\n")
                f.write("   - Consider simpler baseline models\n")
                f.write("   - Review class balance and distribution\n\n")
            elif best_model['accuracy'] < 0.7:
                f.write("⚠️ MODERATE: Below-target accuracy\n")
                f.write("   - Models underperforming for production use\n")
                f.write("   - Consider data augmentation\n")
                f.write("   - Review hyperparameter tuning\n")
                f.write("   - Investigate architecture choices\n\n")
            
            # F1 score analysis
            if best_model['macro_f1'] < 0.3:
                f.write("🔍 SEVERE: Very low F1 scores\n")
                f.write("   - Poor precision/recall balance\n")
                f.write("   - Likely class imbalance issues\n")
                f.write("   - Consider class weighting or resampling\n")
                f.write("   - Review per-class performance\n\n")
            
            # Confidence calibration analysis
            if best_model['mean_confidence'] > 0.8 and best_model['accuracy'] < 0.6:
                f.write("⚠️ CALIBRATION: Overconfident models detected\n")
                f.write("   - High confidence with low accuracy suggests overfitting\n")
                f.write("   - Consider temperature scaling or calibration\n")
                f.write("   - Add more regularization during training\n")
                f.write("   - Increase dropout rates\n\n")
            
            f.write(f"🥇 Best Model: {best_model['model_name']}\n")
            f.write(f"   - Accuracy: {best_model['accuracy']:.4f}\n")
            f.write(f"   - F1 Score: {best_model['macro_f1']:.4f}\n")
            f.write(f"   - Confidence: {best_model['mean_confidence']:.4f}\n")
            
            if best_model['accuracy'] > 0.7:
                f.write("   ✅ Suitable for production deployment\n\n")
            elif best_model['accuracy'] > 0.5:
                f.write("   ⚠️ May need improvement before production\n\n")
            else:
                f.write("   ❌ Requires significant improvement\n\n")
            
            if len(top_models) >= 3:
                f.write("🔄 Model Ensemble Opportunity:\n")
                top3_avg = np.mean([m['accuracy'] for m in top_models[:3]])
                f.write(f"   - Average accuracy of top 3: {top3_avg:.4f}\n")
                if top3_avg > best_model['accuracy'] * 1.02:  # 2% improvement threshold
                    f.write("   ✅ Ensemble likely to improve performance\n\n")
                else:
                    f.write("   ⚠️ Limited ensemble benefit expected\n\n")
            
            if np.std(all_accuracies) > 0.05:
                f.write("⚠️ High Model Variance Detected:\n")
                f.write(f"   - Standard deviation: {np.std(all_accuracies):.4f}\n")
                f.write("   - Consider reviewing training procedures\n")
                f.write("   - Check for overfitting or unstable training\n")
                f.write("   - Verify consistent data preprocessing\n\n")
            
            # Specific analysis for your results
            f.write("🔬 SPECIFIC DIAGNOSTIC ANALYSIS\n")
            f.write("-" * 35 + "\n")
            
            # Check for identical models
            identical_groups = {}
            for result in results_list:
                acc_key = f"{result['accuracy']:.6f}_{result['macro_f1']:.6f}"
                if acc_key not in identical_groups:
                    identical_groups[acc_key] = []
                identical_groups[acc_key].append(result['model_name'])
            
            for group in identical_groups.values():
                if len(group) > 1:
                    f.write(f"📋 Identical Performance Group:\n")
                    for model in group:
                        f.write(f"   - {model}\n")
                    f.write("   → These models are likely from the same training run\n\n")
            
            # Check for inverse confidence-accuracy relationship
            high_conf_low_acc = [r for r in results_list if r['mean_confidence'] > 0.8 and r['accuracy'] < 0.5]
            if high_conf_low_acc:
                f.write("🚨 OVERCONFIDENT POOR PERFORMERS:\n")
                for result in high_conf_low_acc:
                    f.write(f"   - {result['model_name']}: {result['accuracy']:.3f} acc, {result['mean_confidence']:.3f} conf\n")
                f.write("   → These models show severe miscalibration\n\n")
            
            # Performance distribution analysis
            performance_ranges = {
                'excellent': [r for r in results_list if r['accuracy'] > 0.8],
                'good': [r for r in results_list if 0.6 < r['accuracy'] <= 0.8],
                'poor': [r for r in results_list if 0.4 < r['accuracy'] <= 0.6],
                'very_poor': [r for r in results_list if r['accuracy'] <= 0.4]
            }
            
            f.write("📊 PERFORMANCE DISTRIBUTION:\n")
            for category, models in performance_ranges.items():
                f.write(f"   {category.replace('_', ' ').title()}: {len(models)} models\n")
            f.write("\n")
            
            # Failed models
            if failed_models:
                f.write("❌ FAILED MODELS\n")
                f.write("-" * 15 + "\n")
                for model_path, error in failed_models:
                    f.write(f"{os.path.basename(model_path)}: {error[:100]}...\n")
                f.write("\n")
                
            f.write("🎯 NEXT STEPS:\n")
            f.write("-" * 12 + "\n")
            f.write("1. Investigate data quality and preprocessing\n")
            f.write("2. Check class balance and label accuracy\n")
            f.write("3. Try simpler baseline models for comparison\n")
            f.write("4. Review training logs for convergence issues\n")
            f.write("5. Consider different architectures or approaches\n")
        
        print(f"   📄 Report saved: {report_path}")
        
        # Also create CSV for easy analysis
        csv_path = os.path.join(self.output_dir, "model_rankings", "model_results.csv")
        
        # Convert results to DataFrame
        df_data = []
        for result in results_list:
            row = {
                'model_name': result['model_name'],
                'model_path': result['model_path'],
                'accuracy': result['accuracy'],
                'macro_f1': result['macro_f1'],
                'macro_precision': result['macro_precision'],
                'macro_recall': result['macro_recall'],
                'mean_confidence': result['mean_confidence'],
                'std_confidence': result['std_confidence']
            }
            
            # Add per-class metrics
            for i, class_name in enumerate(self.class_names):
                row[f'{class_name}_f1'] = result['per_class_f1'][i]
                row[f'{class_name}_precision'] = result['per_class_precision'][i]
                row[f'{class_name}_recall'] = result['per_class_recall'][i]
            
            df_data.append(row)
        
        df = pd.DataFrame(df_data)
        df = df.sort_values('accuracy', ascending=False)
        df.to_csv(csv_path, index=False)
        print(f"   📊 CSV results saved: {csv_path}")

def main():
    """Enhanced main analysis function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Enhanced POSSUMM Model Analysis with Ranking")
    parser.add_argument('--models_dir', type=str, default=".",
                       help='Directory containing model files')
    parser.add_argument('--output_dir', type=str, default="analysis_results",
                       help='Output directory for analysis results')
    parser.add_argument('--max_models', type=int, default=None,
                       help='Maximum number of models to analyze (None = all)')
    parser.add_argument('--top_k', type=int, default=5,
                       help='Number of top models to highlight')
    parser.add_argument('--ranking_criteria', type=str, default="accuracy",
                       choices=['accuracy', 'macro_f1', 'macro_precision', 'macro_recall', 
                               'mean_confidence', 'combined_score'],
                       help='Criteria for ranking models')
    parser.add_argument('--force_dataset_type', type=str, choices=['global', 'local'], default=None,
                       help='Force dataset type (global=10 features, local=8 features)')
    parser.add_argument('--model_patterns', type=str, nargs='+', default=None,
                       help='Custom patterns to search for model files')
    parser.add_argument('--evaluate_all', action='store_true',
                       help='Evaluate ALL models in directory and rank them')
    
    args = parser.parse_args()
    
    print("🎯 ENHANCED POSSUMM MODEL ANALYSIS & RANKING")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = EnhancedPOSSUMMAnalyzer(
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        force_dataset_type=args.force_dataset_type
    )
    
    # Find all models
    model_files = analyzer.find_all_models(args.model_patterns)
    
    if not model_files:
        print("❌ No model files found!")
        print("   Try adjusting --model_patterns or check the directory")
        return
    
    if not args.evaluate_all and len(model_files) > 10:
        print(f"⚠️ Found {len(model_files)} models. Use --evaluate_all to process all.")
        model_files = model_files[:10]
        print(f"   Processing first 10 models. Use --max_models to adjust.")
    
    # Prepare test data (flexible for different feature dimensions)
    test_image_paths, test_labels, test_features = analyzer.prepare_test_data()
    
    if len(test_labels) == 0:
        print("❌ No test data found! Make sure test set exists")
        return
    
    # Evaluate all models
    print(f"\n🔍 Evaluating {len(model_files)} models...")
    all_results, failed_models = analyzer.evaluate_all_models(
        model_files, test_image_paths, test_labels, test_features, args.max_models
    )
    
    if not all_results:
        print("❌ No models could be loaded successfully!")
        return
    
    # Rank models
    top_models, sorted_results = analyzer.rank_models(
        all_results, args.ranking_criteria, args.top_k
    )
    
    # Create visualizations
    analyzer.create_model_comparison_plots(all_results, top_models)
    
    # Generate comprehensive report
    analyzer.generate_ranking_report(
        sorted_results, top_models, args.ranking_criteria, failed_models
    )
    
    print(f"\n🎉 ANALYSIS COMPLETE!")
    print(f"📁 All results saved to: {args.output_dir}")
    print(f"📊 Key files:")
    print(f"   - model_rankings/model_comparison.png")
    print(f"   - model_rankings/top_models_heatmap.png")
    print(f"   - model_rankings/model_ranking_report.txt")
    print(f"   - model_rankings/model_results.csv")
    
    # Quick summary
    print(f"\n🏆 QUICK SUMMARY:")
    best_model = top_models[0]
    print(f"   🥇 Best Model: {best_model['model_name']}")
    print(f"   📈 Best {args.ranking_criteria}: {best_model[args.ranking_criteria]:.4f}")
    print(f"   📊 Total Models Evaluated: {len(all_results)}")
    
    if len(all_results) >= 3:
        performance_spread = max(r[args.ranking_criteria] for r in all_results) - min(r[args.ranking_criteria] for r in all_results)
        print(f"   📏 Performance Spread: {performance_spread:.4f}")
        
        if performance_spread < 0.02:
            print(f"   ✅ Very consistent model performance!")
        elif performance_spread < 0.05:
            print(f"   👍 Good model consistency")
        else:
            print(f"   ⚠️ High model variance - investigate training stability")

if __name__ == "__main__":
    main()