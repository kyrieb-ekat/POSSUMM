#!/usr/bin/env python3
# generate_examples.py - Generate reference examples for POSSUMM query-by-example

import os
import sys
import argparse
import shutil
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple
import tensorflow as tf
import numpy as np
from PIL import Image

import config

def extract_representative_examples(
    dataset_dir: str, 
    output_dir: str,
    num_examples: int = 10,
    model_path: str = None,
    min_confidence: float = 0.9
) -> Dict[int, List[str]]:
    """Extract representative examples for each class.
    
    Args:
        dataset_dir: Path to the dataset directory
        output_dir: Path to save representative examples
        num_examples: Number of examples to extract per class
        model_path: Path to the classification model
        min_confidence: Minimum confidence score for examples
        
    Returns:
        Dictionary mapping class indices to lists of example paths
    """
    # Load model if provided
    model = None
    if model_path and os.path.exists(model_path):
        print(f"Loading model from {model_path}")
        model = tf.keras.models.load_model(model_path)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Get class directories
    class_dirs = [d for d in os.listdir(dataset_dir) 
                 if os.path.isdir(os.path.join(dataset_dir, d)) and d.isdigit()]
    
    examples = {}
    
    for class_dir in class_dirs:
        class_idx = int(class_dir)
        examples[class_idx] = []
        
        # Create output class directory
        class_output_dir = os.path.join(output_dir, class_dir)
        os.makedirs(class_output_dir, exist_ok=True)
        
        # Get all images in this class
        image_files = [f for f in os.listdir(os.path.join(dataset_dir, class_dir)) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            print(f"Warning: No images found for class {class_idx}")
            continue
        
        # If model provided, filter by confidence
        if model:
            high_confidence_images = []
            for img_file in image_files:
                img_path = os.path.join(dataset_dir, class_dir, img_file)
                
                # Load and preprocess image
                img = tf.keras.preprocessing.image.load_img(
                    img_path, target_size=(224, 224))
                img_array = tf.keras.preprocessing.image.img_to_array(img)
                img_array = np.expand_dims(img_array, axis=0) / 255.0
                
                # Predict
                prediction = model.predict(img_array, verbose=0)
                confidence = prediction[0][class_idx]
                
                if confidence >= min_confidence:
                    high_confidence_images.append((img_file, confidence))
            
            # Sort by confidence (highest first) and take top examples
            high_confidence_images.sort(key=lambda x: x[1], reverse=True)
            selected_images = [img for img, _ in high_confidence_images[:num_examples]]
        else:
            # Randomly select examples
            selected_images = random.sample(image_files, min(num_examples, len(image_files)))
        
        # Copy selected images to output directory
        for i, img_file in enumerate(selected_images):
            src_path = os.path.join(dataset_dir, class_dir, img_file)
            dst_path = os.path.join(class_output_dir, f"example_{i:02d}_{img_file}")
            shutil.copy2(src_path, dst_path)
            examples[class_idx].append(dst_path)
            print(f"Added example for class {class_idx}: {dst_path}")
    
    return examples

def main() -> int:
    """Main entry point for example generation."""
    parser = argparse.ArgumentParser(description='Generate reference examples for POSSUMM')
    parser.add_argument('--dataset', type=str, default=os.path.join(config.DATASET_DIR, 'train'),
                       help='Path to dataset directory')
    parser.add_argument('--output', type=str, default=os.path.join(config.DATA_DIR, 'reference_examples'),
                       help='Output directory for reference examples')
    parser.add_argument('--num-examples', type=int, default=10,
                       help='Number of examples per class')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to classification model (if None, selects randomly)')
    parser.add_argument('--min-confidence', type=float, default=0.9,
                       help='Minimum confidence score for examples (only if model provided)')
    parser.add_argument('--clear', action='store_true',
                       help='Clear output directory before generating examples')
    args = parser.parse_args()
    
    try:
        # Clear output directory if requested
        if args.clear and os.path.exists(args.output):
            print(f"Clearing output directory: {args.output}")
            shutil.rmtree(args.output)
        
        # Extract representative examples
        examples = extract_representative_examples(
            args.dataset,
            args.output,
            args.num_examples,
            args.model,
            args.min_confidence
        )
        
        # Print summary
        print("\nGenerated reference examples:")
        for class_idx, paths in examples.items():
            print(f"Class {class_idx}: {len(paths)} examples")
        
        return 0
    except Exception as e:
        print(f"Error generating examples: {str(e)}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())