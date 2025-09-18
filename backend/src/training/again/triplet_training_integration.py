# triplet_training_integration.py
"""
Complete Triplet Loss Training Integration for POSSUMM
Optimized for global dataset with enhanced paleographic features
"""

import os
import sys
import argparse
import pickle
import numpy as np
import tensorflow as tf
from typing import Dict, List, Tuple, Optional, Any
import random
from collections import defaultdict
import logging
import time
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

# Add paths for existing modules
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from backend.src.training import possumm_config
from training.dataset import create_dataset
from enhanced_triplet_dual_pathway import (
    create_enhanced_triplet_model, 
    TripletTrainer,
    EnhancedTripletLoss
)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class TripletDatasetCreator:
    """
    Creates optimized datasets for triplet learning with paleographic features
    Ensures balanced sampling across manuscript styles
    """
    
    def __init__(self, image_paths: List[str], labels: List[int], 
                 features: Optional[np.ndarray] = None, 
                 use_features: bool = True):
        self.image_paths = np.array(image_paths)
        self.labels = np.array(labels)
        self.features = features
        self.use_features = use_features and features is not None
        
        # Build class statistics
        self.class_counts = {}
        self.class_indices = defaultdict(list)
        
        for idx, label in enumerate(self.labels):
            self.class_counts[label] = self.class_counts.get(label, 0) + 1
            self.class_indices[label].append(idx)
        
        logger.info(f"Dataset stats: {dict(self.class_counts)}")
        
        # Calculate balanced sampling weights
        max_count = max(self.class_counts.values())
        self.class_weights = {
            cls: max_count / count for cls, count in self.class_counts.items()
        }
        
    def create_balanced_triplet_dataset(self, batch_size: int = 16, 
                                      samples_per_epoch: int = 1000) -> tf.data.Dataset:
        """
        Create a balanced triplet dataset using tf.data for efficiency
        """
        def triplet_generator():
            """Generator function for triplet samples"""
            while True:
                # Sample anchor class with balanced probability
                classes = list(self.class_indices.keys())
                weights = [self.class_weights[cls] for cls in classes]
                anchor_class = np.random.choice(classes, p=np.array(weights)/sum(weights))
                
                # Ensure we have enough samples for triplet
                if len(self.class_indices[anchor_class]) < 2:
                    continue
                
                # Sample anchor and positive from same class
                anchor_idx, positive_idx = np.random.choice(
                    self.class_indices[anchor_class], 2, replace=False
                )
                
                # Sample negative from different class
                negative_classes = [c for c in classes if c != anchor_class]
                if not negative_classes:
                    continue
                    
                negative_class = np.random.choice(negative_classes)
                negative_idx = np.random.choice(self.class_indices[negative_class])
                
                # Load images
                anchor_img = self._load_and_preprocess_image(self.image_paths[anchor_idx])
                positive_img = self._load_and_preprocess_image(self.image_paths[positive_idx])
                negative_img = self._load_and_preprocess_image(self.image_paths[negative_idx])
                
                if self.use_features:
                    # Load features
                    anchor_feat = self.features[anchor_idx].astype(np.float32)
                    positive_feat = self.features[positive_idx].astype(np.float32)
                    negative_feat = self.features[negative_idx].astype(np.float32)
                    
                    yield (
                        (anchor_img, anchor_feat, anchor_class),
                        (positive_img, positive_feat, anchor_class),  # Same class as anchor
                        (negative_img, negative_feat, negative_class)
                    )
                else:
                    yield (
                        (anchor_img, anchor_class),
                        (positive_img, anchor_class),
                        (negative_img, negative_class)
                    )
        
        # Define output signature
        if self.use_features:
            output_signature = (
                (tf.TensorSpec(shape=possumm_config.IMAGE_SIZE + (3,), dtype=tf.float32),
                 tf.TensorSpec(shape=(possumm_config.EXPECTED_FEATURE_DIM,), dtype=tf.float32),
                 tf.TensorSpec(shape=(), dtype=tf.int32)),
                (tf.TensorSpec(shape=possumm_config.IMAGE_SIZE + (3,), dtype=tf.float32),
                 tf.TensorSpec(shape=(possumm_config.EXPECTED_FEATURE_DIM,), dtype=tf.float32),
                 tf.TensorSpec(shape=(), dtype=tf.int32)),
                (tf.TensorSpec(shape=possumm_config.IMAGE_SIZE + (3,), dtype=tf.float32),
                 tf.TensorSpec(shape=(possumm_config.EXPECTED_FEATURE_DIM,), dtype=tf.float32),
                 tf.TensorSpec(shape=(), dtype=tf.int32))
            )
        else:
            output_signature = (
                (tf.TensorSpec(shape=possumm_config.IMAGE_SIZE + (3,), dtype=tf.float32),
                 tf.TensorSpec(shape=(), dtype=tf.int32)),
                (tf.TensorSpec(shape=possumm_config.IMAGE_SIZE + (3,), dtype=tf.float32),
                 tf.TensorSpec(shape=(), dtype=tf.int32)),
                (tf.TensorSpec(shape=possumm_config.IMAGE_SIZE + (3,), dtype=tf.float32),
                 tf.TensorSpec(shape=(), dtype=tf.int32))
            )
        
        # Create dataset from generator
        dataset = tf.data.Dataset.from_generator(
            triplet_generator,
            output_signature=output_signature
        )
        
        # Process triplets into training format
        dataset = dataset.map(self._process_triplet, num_parallel_calls=tf.data.AUTOTUNE)
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        # Take specified number of samples per epoch
        dataset = dataset.take(samples_per_epoch // batch_size)
        
        return dataset
    
    def _process_triplet(self, anchor, positive, negative):
        """Process triplet into format expected by model"""
        if self.use_features:
            anchor_img, anchor_feat, anchor_label = anchor
            positive_img, positive_feat, positive_label = positive
            negative_img, negative_feat, negative_label = negative
            
            # Stack all images and features
            images = tf.stack([anchor_img, positive_img, negative_img])
            features = tf.stack([anchor_feat, positive_feat, negative_feat])
            labels = tf.stack([anchor_label, positive_label, negative_label])
            
            return (images, features), labels
        else:
            anchor_img, anchor_label = anchor
            positive_img, positive_label = positive
            negative_img, negative_label = negative
            
            images = tf.stack([anchor_img, positive_img, negative_img])
            labels = tf.stack([anchor_label, positive_label, negative_label])
            
            return images, labels
    
    def _load_and_preprocess_image(self, image_path: str) -> tf.Tensor:
        """Load and preprocess image for training"""
        image = tf.io.read_file(image_path)
        image = tf.image.decode_image(image, channels=3, expand_animations=False)
        image = tf.image.resize(image, possumm_config.IMAGE_SIZE[:2])
        image = tf.cast(image, tf.float32) / 255.0
        
        # Data augmentation for training
        if tf.random.uniform(()) > 0.5:
            image = tf.image.flip_left_right(image)
        
        # Random brightness and contrast
        image = tf.image.random_brightness(image, 0.1)
        image = tf.image.random_contrast(image, 0.9, 1.1)
        
        return image

class TripletEvaluator:
    """
    Evaluates triplet model performance using embedding quality metrics
    """
    
    def __init__(self, model, class_names: List[str] = None):
        self.model = model
        self.class_names = class_names or possumm_config.CLASS_NAMES
    
    def compute_embeddings(self, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
        """Compute embeddings for entire dataset"""
        embeddings = []
        labels = []
        
        for batch in dataset:
            if isinstance(batch, tuple) and len(batch) == 2:
                batch_data, batch_labels = batch
                batch_embeddings = self.model(batch_data, training=False)
            else:
                batch_embeddings = self.model(batch, training=False)
                batch_labels = None
            
            embeddings.append(batch_embeddings.numpy())
            if batch_labels is not None:
                labels.append(batch_labels.numpy())
        
        embeddings = np.vstack(embeddings)
        if labels:
            labels = np.concatenate(labels)
        else:
            labels = None
            
        return embeddings, labels
    
    def evaluate_embedding_quality(self, embeddings: np.ndarray, 
                                 labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate embedding quality using various metrics
        """
        from sklearn.metrics import silhouette_score
        from sklearn.neighbors import NearestNeighbors
        
        metrics = {}
        
        # Silhouette score (higher is better)
        if len(np.unique(labels)) > 1:
            silhouette = silhouette_score(embeddings, labels)
            metrics['silhouette_score'] = silhouette
        
        # Intra-class vs inter-class distance ratios
        intra_distances = []
        inter_distances = []
        
        for class_id in np.unique(labels):
            class_embeddings = embeddings[labels == class_id]
            other_embeddings = embeddings[labels != class_id]
            
            if len(class_embeddings) > 1:
                # Compute intra-class distances
                nbrs = NearestNeighbors(n_neighbors=2).fit(class_embeddings)
                distances, _ = nbrs.kneighbors(class_embeddings)
                intra_distances.extend(distances[:, 1])  # Exclude self (distance 0)
            
            if len(other_embeddings) > 0:
                # Compute inter-class distances
                nbrs = NearestNeighbors(n_neighbors=1).fit(other_embeddings)
                distances, _ = nbrs.kneighbors(class_embeddings)
                inter_distances.extend(distances[:, 0])
        
        if intra_distances and inter_distances:
            mean_intra = np.mean(intra_distances)
            mean_inter = np.mean(inter_distances)
            metrics['intra_inter_ratio'] = mean_intra / mean_inter  # Lower is better
            metrics['mean_intra_distance'] = mean_intra
            metrics['mean_inter_distance'] = mean_inter
        
        return metrics
    
    def plot_embedding_visualization(self, embeddings: np.ndarray, 
                                   labels: np.ndarray, 
                                   save_path: str = "embedding_visualization.png"):
        """
        Create t-SNE visualization of embeddings
        """
        from sklearn.manifold import TSNE
        
        # Reduce dimensionality for visualization
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings)//4))
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Create plot
        plt.figure(figsize=(12, 8))
        
        for class_id in np.unique(labels):
            mask = labels == class_id
            plt.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                       label=self.class_names[class_id], alpha=0.7, s=50)
        
        plt.legend()
        plt.title("t-SNE Visualization of Paleographic Embeddings")
        plt.xlabel("t-SNE Dimension 1")
        plt.ylabel("t-SNE Dimension 2")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Embedding visualization saved to {save_path}")

def train_triplet_model_complete(
    train_paths: List[str],
    train_labels: List[int],
    train_features: Optional[np.ndarray] = None,
    val_paths: Optional[List[str]] = None,
    val_labels: Optional[List[int]] = None,
    val_features: Optional[np.ndarray] = None,
    architecture: str = "resnet50",
    use_features: bool = True,
    embedding_dim: int = 128,
    batch_size: int = 16,
    epochs: int = 30,
    margin: float = 0.5,
    learning_rate: float = 1e-4,
    samples_per_epoch: int = 1000
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    """
    Complete training pipeline for triplet learning
    Enhanced for paleographic feature analysis with curvelet support
    """
    
    logger.info("🚀 Starting enhanced triplet learning training")
    
    # Detect enhanced features and adjust parameters
    enhanced_features = False
    feature_dim = 0
    if use_features and train_features is not None:
        feature_dim = train_features.shape[1] if len(train_features.shape) > 1 else 0
        enhanced_features = feature_dim >= 28  # 28+ indicates enhanced features
        
        if enhanced_features:
            logger.info(f"🔬 Enhanced {feature_dim}D features detected")
            logger.info("   Including: curvelet analysis, stroke consistency, angular/curved ratios")
            # Adjust parameters for richer feature space
            if embedding_dim < 256:
                embedding_dim = max(128, feature_dim // 2)  # Scale embedding with feature richness
                logger.info(f"   Adjusted embedding dimension to {embedding_dim} for enhanced features")
        else:
            logger.info(f"📊 Using {feature_dim}D features (legacy/basic)")
    
    # Create model with appropriate configuration
    model = create_enhanced_triplet_model(
        architecture=architecture,
        use_features=use_features,
        num_features=feature_dim,
        embedding_dim=embedding_dim
    )
    
    logger.info(f"Model created with {model.count_params():,} parameters")
    logger.info(f"Feature pathway: {feature_dim} features → {embedding_dim}D embeddings")
    
    # Enhanced margin selection for paleographic analysis
    if enhanced_features:
        # With richer features, we can use a slightly larger margin for better separation
        margin = max(margin, 0.6)
        logger.info(f"   Using enhanced margin {margin} for rich feature space")
    
    # Create datasets with manuscript-aware sampling
    train_dataset_creator = TripletDatasetCreator(
        train_paths, train_labels, train_features, use_features
    )
    
    # Adjust samples per epoch based on feature richness
    if enhanced_features and samples_per_epoch < 1500:
        samples_per_epoch = 1500  # More samples to leverage rich feature space
        logger.info(f"   Increased samples per epoch to {samples_per_epoch} for enhanced features")
    
    train_dataset = train_dataset_creator.create_balanced_triplet_dataset(
        batch_size=batch_size,
        samples_per_epoch=samples_per_epoch
    )
    
    val_dataset = None
    if val_paths and val_labels:
        val_dataset_creator = TripletDatasetCreator(
            val_paths, val_labels, val_features, use_features
        )
        val_dataset = val_dataset_creator.create_balanced_triplet_dataset(
            batch_size=batch_size,
            samples_per_epoch=min(200, len(val_paths))
        )
    
    # Create trainer with enhanced configuration
    trainer = TripletTrainer(
        model=model,
        margin=margin,
        learning_rate=learning_rate,
        early_stop_patience=12 if enhanced_features else 10,  # More patience for rich features
        reduce_lr_patience=6 if enhanced_features else 5,
        weight_decay=0.01 if enhanced_features else 0.005  # Stronger regularization for rich features
    )
    
    logger.info(f"Trainer configured:")
    logger.info(f"   Margin: {margin}")
    logger.info(f"   Learning rate: {learning_rate}")
    logger.info(f"   Early stopping patience: {trainer.early_stop_patience}")
    logger.info(f"   Weight decay: {trainer.optimizer.weight_decay}")
    
    # Train model
    trained_model = trainer.train(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        epochs=epochs,
        steps_per_epoch=samples_per_epoch // batch_size
    )
    
    # Enhanced evaluation for paleographic analysis
    evaluator = TripletEvaluator(trained_model)
    
    # Create evaluation dataset sample
    eval_size = min(100, len(train_paths))
    eval_indices = np.random.choice(len(train_paths), eval_size, replace=False)
    
    eval_paths = [train_paths[i] for i in eval_indices]
    eval_labels = [train_labels[i] for i in eval_indices]
    eval_features = train_features[eval_indices] if train_features is not None else None
    
    # Generate embeddings for evaluation
    try:
        if use_features and eval_features is not None:
            # Load sample images for embedding generation
            eval_images = []
            for path in eval_paths[:20]:  # Sample for efficiency
                try:
                    img = tf.io.read_file(path)
                    img = tf.image.decode_image(img, channels=3, expand_animations=False)
                    img = tf.image.resize(img, possumm_config.IMAGE_SIZE[:2])
                    img = tf.cast(img, tf.float32) / 255.0
                    eval_images.append(img)
                except:
                    continue
            
            if eval_images:
                eval_images_tensor = tf.stack(eval_images)
                eval_features_tensor = tf.constant(eval_features[:len(eval_images)], dtype=tf.float32)
                embeddings = trained_model([eval_images_tensor, eval_features_tensor], training=False)
                
                # Compute embedding quality metrics
                metrics = evaluator.evaluate_embedding_quality(
                    embeddings.numpy(), 
                    np.array(eval_labels[:len(eval_images)])
                )
                
                # Create visualization
                evaluator.plot_embedding_visualization(
                    embeddings.numpy(),
                    np.array(eval_labels[:len(eval_images)]),
                    f"triplet_embeddings_{feature_dim}d_features.png"
                )
                
                logger.info(f"✅ Embedding quality metrics: {metrics}")
            else:
                metrics = {'note': 'Could not load evaluation images'}
        else:
            metrics = {'note': 'No features available for evaluation'}
            
    except Exception as e:
        logger.warning(f"Evaluation failed: {e}")
        metrics = {'error': str(e)}
    
    training_results = {
        'model': trained_model,
        'metrics': metrics,
        'embedding_dim': embedding_dim,
        'architecture': architecture,
        'use_features': use_features,
        'feature_dim': feature_dim,
        'enhanced_features': enhanced_features,
        'training_config': {
            'margin': margin,
            'learning_rate': learning_rate,
            'samples_per_epoch': samples_per_epoch,
            'epochs_completed': trainer.training_history['epochs_completed'],
            'early_stopped': trainer.training_history.get('early_stopped', False),
            'best_epoch': trainer.training_history.get('best_epoch', epochs)
        }
    }
    
    logger.info("🎉 Enhanced triplet training completed!")
    if enhanced_features:
        logger.info(f"🔬 Leveraged {feature_dim}D enhanced features including curvelet analysis")
    logger.info(f"📊 Final metrics: {metrics}")
    
    return trained_model, training_results

def main():
    """Main entry point for triplet loss training"""
    parser = argparse.ArgumentParser(
        description="Enhanced Triplet Loss Training for Paleographic Features"
    )
    
    # Model configuration
    parser.add_argument('--architecture', default='resnet50', 
                       help='Base CNN architecture')
    parser.add_argument('--use_features', action='store_true', default=True,
                       help='Use enhanced paleographic features')
    parser.add_argument('--embedding_dim', type=int, default=128,
                       help='Embedding dimension for triplet learning')
    
    # Training configuration
    parser.add_argument('--epochs', type=int, default=30,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                       help='Batch size for triplet training')
    parser.add_argument('--margin', type=float, default=0.5,
                       help='Triplet loss margin')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Initial learning rate')
    parser.add_argument('--samples_per_epoch', type=int, default=1000,
                       help='Number of triplet samples per epoch')
    
    # Dataset configuration
    parser.add_argument('--dataset_type', default='global',
                       choices=['global', 'local'],
                       help='Dataset type for feature configuration')
    parser.add_argument('--validation_split', type=float, default=0.2,
                       help='Fraction of data to use for validation')
    
    # Output configuration
    parser.add_argument('--model_save_path', 
                       default='triplet_paleographic_model.h5',
                       help='Path to save trained model')
    parser.add_argument('--results_save_path',
                       default='triplet_training_results.pkl',
                       help='Path to save training results')
    
    args = parser.parse_args()
    
    logger.info("🎯 ENHANCED TRIPLET LOSS TRAINING FOR PALEOGRAPHIC FEATURES")
    logger.info("=" * 70)
    logger.info(f"Configuration:")
    logger.info(f"  Architecture: {args.architecture}")
    logger.info(f"  Dataset type: {args.dataset_type}")
    logger.info(f"  Use features: {args.use_features}")
    logger.info(f"  Embedding dimension: {args.embedding_dim}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Epochs: {args.epochs}")
    logger.info(f"  Margin: {args.margin}")
    logger.info(f"  Learning rate: {args.learning_rate}")
    logger.info(f"  Samples per epoch: {args.samples_per_epoch}")
    
    # Configure for dataset type
    possumm_config.configure_for_dataset_type(args.dataset_type)
    logger.info(f"Configured for {args.dataset_type} dataset with {possumm_config.EXPECTED_FEATURE_DIM} features")
    
    # Load features database
    features_path = os.path.join(possumm_config.OUTPUT_DIR, "features_db.pkl")
    features_db = None
    
    if os.path.exists(features_path):
        with open(features_path, "rb") as f:
            features_db = pickle.load(f)
        logger.info(f"✅ Loaded features database with {len(features_db)} samples")
        
        # Verify feature dimensions
        sample_features = next(iter(features_db.values()))
        if 'features_vector' in sample_features:
            actual_feature_dim = len(sample_features['features_vector'])
            if actual_feature_dim != possumm_config.EXPECTED_FEATURE_DIM:
                logger.warning(f"Feature dimension mismatch: expected {possumm_config.EXPECTED_FEATURE_DIM}, got {actual_feature_dim}")
                possumm_config.EXPECTED_FEATURE_DIM = actual_feature_dim
                logger.info(f"Updated feature dimension to {actual_feature_dim}")
    else:
        logger.warning("❌ No features database found")
        if args.use_features:
            logger.error("Cannot use features without features database. Run preprocessing first.")
            return 1
    
    # Load training data
    logger.info("📊 Loading training data...")
    
    try:
        # Get all training data metadata
        train_paths, train_labels, train_features, train_size = create_dataset(
            source_data=possumm_config.TRAIN_DIR,
            features_db=features_db,
            is_training=False,
            use_features=args.use_features,
            num_features=possumm_config.EXPECTED_FEATURE_DIM,
            return_raw_data_metadata=True
        )
        
        if train_size == 0:
            logger.error("❌ No training data found")
            return 1
        
        logger.info(f"✅ Loaded {train_size} training samples")
        
        # Convert to numpy arrays
        train_labels = np.array(train_labels)
        if train_features is not None:
            train_features = np.array(train_features)
        
        # Print class distribution
        unique_labels, counts = np.unique(train_labels, return_counts=True)
        logger.info("📈 Class distribution:")
        for label, count in zip(unique_labels, counts):
            class_name = possumm_config.CLASS_NAMES[label] if label < len(possumm_config.CLASS_NAMES) else f"Class_{label}"
            logger.info(f"  {class_name}: {count} samples ({count/train_size*100:.1f}%)")
        
        # Split data for validation if requested
        val_paths, val_labels, val_features = None, None, None
        
        if args.validation_split > 0:
            logger.info(f"🔀 Splitting data for validation ({args.validation_split*100:.0f}%)")
            
            if train_features is not None:
                train_paths, val_paths, train_labels, val_labels, train_features, val_features = train_test_split(
                    train_paths, train_labels, train_features,
                    test_size=args.validation_split,
                    stratify=train_labels,
                    random_state=42
                )
            else:
                train_paths, val_paths, train_labels, val_labels = train_test_split(
                    train_paths, train_labels,
                    test_size=args.validation_split,
                    stratify=train_labels,
                    random_state=42
                )
            
            logger.info(f"  Training: {len(train_paths)} samples")
            logger.info(f"  Validation: {len(val_paths)} samples")
        
    except Exception as e:
        logger.error(f"❌ Failed to load training data: {e}")
        return 1
    
    # Train model
    logger.info("🚀 Starting triplet loss training...")
    
    try:
        trained_model, results = train_triplet_model_complete(
            train_paths=train_paths,
            train_labels=train_labels,
            train_features=train_features,
            val_paths=val_paths,
            val_labels=val_labels,
            val_features=val_features,
            architecture=args.architecture,
            use_features=args.use_features,
            embedding_dim=args.embedding_dim,
            batch_size=args.batch_size,
            epochs=args.epochs,
            margin=args.margin,
            learning_rate=args.learning_rate,
            samples_per_epoch=args.samples_per_epoch
        )
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        return 1
    
    # Save model and results
    logger.info("💾 Saving model and results...")
    
    try:
        # Save model weights
        trained_model.save_weights(args.model_save_path)
        logger.info(f"✅ Model saved to: {args.model_save_path}")
        
        # Save results
        with open(args.results_save_path, 'wb') as f:
            pickle.dump(results, f)
        logger.info(f"✅ Results saved to: {args.results_save_path}")
        
        # Save model architecture for reference
        architecture_path = args.model_save_path.replace('.h5', '_architecture.json')
        with open(architecture_path, 'w') as f:
            f.write(trained_model.to_json())
        logger.info(f"✅ Architecture saved to: {architecture_path}")
        
    except Exception as e:
        logger.error(f"❌ Failed to save model: {e}")
        return 1
    
    # Print final summary
    logger.info("\n🎉 TRIPLET TRAINING COMPLETED SUCCESSFULLY!")
    logger.info("=" * 50)
    logger.info("📊 Final Results:")
    
    if 'metrics' in results:
        for metric_name, metric_value in results['metrics'].items():
            logger.info(f"  {metric_name}: {metric_value:.4f}")
    
    logger.info(f"\n📁 Output Files:")
    logger.info(f"  Model weights: {args.model_save_path}")
    logger.info(f"  Training results: {args.results_save_path}")
    logger.info(f"  Model architecture: {architecture_path}")
    logger.info(f"  Embedding visualization: triplet_embeddings_visualization.png")
    
    logger.info(f"\n🔬 Next Steps:")
    logger.info(f"  1. Evaluate embeddings on test set")
    logger.info(f"  2. Use embeddings for similarity search")
    logger.info(f"  3. Fine-tune classification head if needed")
    logger.info(f"  4. Deploy for manuscript analysis")
    
    return 0

# Utility functions for post-training analysis
def load_trained_triplet_model(model_path: str, 
                              architecture_path: Optional[str] = None,
                              **model_kwargs) -> tf.keras.Model:
    """
    Load a trained triplet model from saved weights
    """
    # Create model with same configuration
    model = create_enhanced_triplet_model(**model_kwargs)
    
    # Load weights
    model.load_weights(model_path)
    
    logger.info(f"✅ Loaded triplet model from {model_path}")
    return model

def extract_embeddings_from_paths(model: tf.keras.Model,
                                 image_paths: List[str],
                                 features: Optional[np.ndarray] = None,
                                 batch_size: int = 32) -> np.ndarray:
    """
    Extract embeddings for a list of image paths
    """
    embeddings = []
    
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        
        # Load and preprocess images
        batch_images = []
        for path in batch_paths:
            image = tf.io.read_file(path)
            image = tf.image.decode_image(image, channels=3)
            image = tf.image.resize(image, possumm_config.IMAGE_SIZE[:2])
            image = tf.cast(image, tf.float32) / 255.0
            batch_images.append(image)
        
        batch_images = tf.stack(batch_images)
        
        # Extract embeddings
        if features is not None:
            batch_features = features[i:i+batch_size]
            batch_embeddings = model([batch_images, batch_features], training=False)
        else:
            batch_embeddings = model(batch_images, training=False)
        
        embeddings.append(batch_embeddings.numpy())
    
    return np.vstack(embeddings)

if __name__ == "__main__":
    exit(main())