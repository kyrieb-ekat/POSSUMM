#!/usr/bin/env python3
# classify.py - Main classification script that calls interface modules

import argparse
import os
import sys
import pickle
import time
import tensorflow as tf
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

# Import utility modules
from utils.gpu_utils import get_available_gpus, configure_gpu_memory_growth, print_gpu_info
from utils.memory_monitor import log_memory_stats

# Import interface modules
from interface.classifier import classify_new_image
from training.iterative_disambiguation import BayesianQueryByExample
from interface.feedback import save_user_feedback
import config

def main() -> int:
    """Execute the manuscript classification process.
    
    This function handles:
    1. Loading a trained model
    2. Classifying the provided image
    3. Displaying confidence scores
    4. Managing user disambiguation for low-confidence predictions
    5. Saving user feedback for model improvement
    
    Returns:
        Exit code (0 for success, non-zero for errors)
    """
    parser = argparse.ArgumentParser(description='Classify manuscript images')
    parser.add_argument('--image', type=str, required=True,
                      help='Path to the image to classify')
    parser.add_argument('--model', type=str, default=None,
                      help='Path to the model file (defaults to latest in models directory)')
    parser.add_argument('--threshold', type=float, default=config.CONFIDENCE_THRESHOLD,
                      help='Confidence threshold for disambiguation')
    parser.add_argument('--features', type=str, default=config.FEATURES_DB,
                      help='Path to features database (defaults to configuration setting)')
    parser.add_argument('--save-visualization', action='store_true',
                      help='Save visualization of model decision process')
    parser.add_argument('--enable-gpu', action='store_true',
                      help='Enable GPU acceleration')
    parser.add_argument('--limit-memory', type=int, default=None,
                      help='Limit GPU memory usage (in MB)')
    parser.add_argument('--max-iterations', type=int, default=5,
                      help='Maximum number of disambiguation iterations')
    args = parser.parse_args()
    
    try:
        # Configure GPU if available and requested
        if args.enable_gpu:
            gpus = get_available_gpus()
            if gpus:
                print("GPU hardware detected.")
                configure_gpu_memory_growth(gpus)
                print("GPU memory growth enabled.")
                
                if args.limit_memory and args.limit_memory > 0:
                    try:
                        # Create virtual device with memory limit
                        tf.config.experimental.set_virtual_device_configuration(
                            gpus[0],
                            [tf.config.LogicalDeviceConfiguration(
                                memory_limit=args.limit_memory * 1024 * 1024)])
                        print(f"GPU memory limited to {args.limit_memory} MB")
                    except RuntimeError as e:
                        print(f"Error setting GPU memory limit: {e}")
            else:
                print("No GPU hardware detected. Using CPU.")
        else:
            # Disable GPU if not requested
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            print("GPU disabled by user. Using CPU.")
        
        # Print memory stats
        log_memory_stats()
        
        # Verify image exists
        if not os.path.exists(args.image):
            raise ValueError(f"Image file not found: {args.image}")
            
        # Find latest model if not specified
        if args.model is None:
            model_path = find_latest_model()
            if model_path is None:
                raise ValueError("No model files found in models directory")
            args.model = model_path
        
        # Load model
        print(f"Loading model from {args.model}...")
        try:
            model = tf.keras.models.load_model(args.model)
            # Print model summary with dual pathway information
            print("\nModel Summary:")
            model.summary(line_length=80, print_fn=lambda x: print(f"  {x}"))
        except Exception as e:
            raise ValueError(f"Failed to load model: {str(e)}")
        
        # Load features if available
        features_db = load_features_database(args.features)
        
        # Benchmark starting time
        start_time = time.time()
        
        # Classify image
        print(f"Classifying image {args.image}...")
        result = classify_new_image(
            model, 
            args.image, 
            features_db, 
            args.threshold,
            save_visualization=args.save_visualization
        )
        
        # Calculate processing time
        processing_time = time.time() - start_time
        print(f"Classification completed in {processing_time:.2f} seconds.")
        
        # Print results with class descriptions
        display_classification_results(result)
        
        # Handle disambiguation if needed
        if result['needs_user_input']:
            updated_result = handle_disambiguation_process(
                model, 
                args.image, 
                features_db,
                result['confidence_scores'],
                args.threshold,
                max_iterations=args.max_iterations
            )
            
            if updated_result:
                print("\nUpdated classification after user feedback:")
                display_classification_results(updated_result)
        
        print("\nClassification complete!")
        return 0
        
    except Exception as e:
        print(f"Error during classification: {str(e)}", file=sys.stderr)
        return 1

def find_latest_model() -> Optional[str]:
    """Find the most recently created model file.
    
    Returns:
        Path to the latest model file or None if no models found
    """
    if not os.path.exists(config.MODELS_DIR):
        return None
        
    model_files = []
    
    # Look in dual_pathway subdirectory if it exists
    dual_pathway_dir = os.path.join(config.MODELS_DIR, 'dual_pathway')
    if os.path.exists(dual_pathway_dir):
        model_files.extend([
            os.path.join(dual_pathway_dir, f) 
            for f in os.listdir(dual_pathway_dir) 
            if f.endswith(('.keras', '.h5'))
        ])
    
    # Also look in main models directory
    model_files.extend([
        os.path.join(config.MODELS_DIR, f) 
        for f in os.listdir(config.MODELS_DIR) 
        if f.endswith(('.keras', '.h5'))
    ])
    
    if not model_files:
        return None
        
    # Sort by modification time, most recent last
    model_files.sort(key=os.path.getmtime)
    return model_files[-1]

def load_features_database(features_path: str) -> Optional[Dict[str, Any]]:
    """Load the features database if available.
    
    Args:
        features_path: Path to the features database file
        
    Returns:
        Dictionary of extracted features or None if unavailable
    """
    features_db = None
    if os.path.exists(features_path):
        print(f"Loading features database from {features_path}...")
        try:
            with open(features_path, 'rb') as f:
                features_db = pickle.load(f)
            print(f"Loaded features for {len(features_db)} images")
        except Exception as e:
            print(f"Warning: Failed to load features database: {str(e)}")
            print("Continuing without extracted features.")
    else:
        print("Features database not found. Continuing without extracted features.")
    
    return features_db

def display_classification_results(result: Dict[str, Any]) -> None:
    """Display the classification results in a user-friendly format.
    
    Args:
        result: Classification result dictionary
    """
    class_name = result['class_name']
    confidence = result['confidence']
    
    print("\n======= Classification Results =======")
    print(f"Predicted class: {class_name}")
    
    # Map class index to tradition name
    class_names = ["St. Gall", "Hispanic", "Beneventan", "Square", "Ambiguous"]
    
    # Get class display name
    if isinstance(class_name, str) and class_name.isdigit():
        idx = int(class_name)
        if 0 <= idx < len(class_names):
            tradition_name = class_names[idx]
            print(f"Tradition: {tradition_name}")
    
    # Print class description if available
    description = config.CLASS_DESCRIPTIONS.get(str(class_name), "")
    if description:
        print(f"Description: {description}")
        
    print(f"Confidence: {confidence:.2f}")
    
    print("\nConfidence scores for all classes:")
    # Sort by confidence score, highest first
    sorted_scores = sorted(
        result['confidence_scores'].items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    for class_idx, score in sorted_scores:
        # Convert class index to integer if it's a string
        if isinstance(class_idx, str) and class_idx.isdigit():
            class_idx = int(class_idx)
            
        # Get class name if available
        if isinstance(class_idx, int) and 0 <= class_idx < len(class_names):
            tradition_name = class_names[class_idx]
        else:
            tradition_name = f"Class {class_idx}"
            
        description = config.CLASS_DESCRIPTIONS.get(str(class_idx), "")
        print(f"  {tradition_name}: {score:.4f}" + (f" - {description}" if description else ""))
    
    print("=====================================")

def get_similar_examples(
    model: tf.keras.Model,
    image_path: str,
    features_db: Optional[Dict[str, Any]],
    class_probabilities: Dict[str, float]
) -> List[Tuple[str, str]]:
    """Get similar example images for each class.
    
    Args:
        model: The trained model
        image_path: Path to the input image
        features_db: Feature database
        class_probabilities: Current class probabilities
        
    Returns:
        List of tuples (class_idx, example_path)
    """
    # This is a placeholder - in a real implementation, you would:
    # 1. Load representative examples for each class
    # 2. Select examples based on similarity to the input image
    # 3. Return paths to these examples
    
    # For now, return mock examples
    class_names = ["St. Gall", "Hispanic", "Beneventan", "Square", "Ambiguous"]
    examples = []
    
    for class_idx in range(len(class_names)):
        # In a real implementation, you would find actual examples
        # For now, just use the class name as a placeholder
        examples.append((str(class_idx), class_names[class_idx]))
    
    return examples

def handle_disambiguation_process(
    model: tf.keras.Model, 
    img_path: str,
    features_db: Optional[Dict[str, Any]],
    initial_confidence_scores: Dict[str, float],
    confidence_threshold: float = 0.9,
    max_iterations: int = 5
) -> Optional[Dict[str, Any]]:
    """Handle the Bayesian disambiguation process for low-confidence predictions.
    
    Args:
        model: The trained model
        img_path: Path to the image file
        features_db: Optional dictionary of extracted features
        initial_confidence_scores: Initial confidence scores from the model
        confidence_threshold: Threshold for early stopping
        max_iterations: Maximum number of iterations
        
    Returns:
        Updated classification result or None if process was aborted
    """
    print("\nConfidence below threshold. Starting Bayesian disambiguation...")
    
    # Initialize BayesianQueryByExample system
    num_classes = 5  # Assuming 5 classes: 0-4
    system = BayesianQueryByExample(
        num_classes=num_classes,
        confidence_threshold=confidence_threshold,
        max_iterations=max_iterations
    )
    
    # Map class indices to tradition names
    class_names = ["St. Gall", "Hispanic", "Beneventan", "Square", "Ambiguous"]
    
    # Convert initial confidence scores to numpy array
    initial_probs = np.zeros(num_classes)
    for class_idx, score in initial_confidence_scores.items():
        if isinstance(class_idx, str) and class_idx.isdigit():
            idx = int(class_idx)
            if 0 <= idx < num_classes:
                initial_probs[idx] = score
    
    # Normalize if needed
    if np.sum(initial_probs) > 0:
        initial_probs = initial_probs / np.sum(initial_probs)
    
    # Print initial probabilities
    print("\nInitial class probabilities:")
    for idx, prob in enumerate(initial_probs):
        print(f"  {class_names[idx]}: {prob:.4f}")
    
    # Define query callback
    def query_callback(probabilities):
        # Get examples for each class
        examples = get_similar_examples(model, img_path, features_db, probabilities)
        return examples
    
    # Define feedback callback
    def feedback_callback(examples):
        print("\nPlease select the most similar example:")
        for i, (class_idx, example_name) in enumerate(examples):
            print(f"  {i+1}. {example_name}")
        
        try:
            selected = int(input("\nEnter your selection (1-" + str(len(examples)) + "): ")) - 1
            if 0 <= selected < len(examples):
                class_idx = examples[selected][0]
                return int(class_idx) if class_idx.isdigit() else 0
            else:
                print("Invalid selection. Using first option.")
                return int(examples[0][0]) if examples[0][0].isdigit() else 0
        except (ValueError, IndexError):
            print("Invalid input. Using first option.")
            return int(examples[0][0]) if examples[0][0].isdigit() else 0
    
    # Run disambiguation
    try:
        final_class, confidence, history = system.run_disambiguation(
            initial_probs,
            query_callback,
            feedback_callback
        )
        
        # Create updated result
        updated_confidence_scores = {str(i): float(history[-1]['probabilities'][i]) 
                                    for i in range(num_classes)}
        
        updated_result = {
            'class_name': str(final_class),
            'confidence': float(confidence),
            'confidence_scores': updated_confidence_scores,
            'needs_user_input': False
        }
        
        # Save user feedback
        save_user_feedback(img_path, str(final_class))
        
        return updated_result
        
    except KeyboardInterrupt:
        print("\nDisambiguation process aborted by user.")
        return None
        
    except Exception as e:
        print(f"\nError during disambiguation: {str(e)}")
        return None

if __name__ == "__main__":
    sys.exit(main())