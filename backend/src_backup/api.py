#!/usr/bin/env python3
# api.py - API layer connecting front-end to POSSUMM model backend

import os
import sys
import json
import base64
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import numpy as np
from PIL import Image
import io
import tensorflow as tf

# Import your existing modules
from interface.classifier import classify_new_image
from training.iterative_disambiguation import BayesianQueryByExample
import config

class POSSUMMApi:
    """API layer for POSSUMM classification system."""
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize the API with model path.
        
        Args:
            model_path: Path to the model file (if None, uses latest model)
        """
        # Find and load model
        self.model_path = model_path or self._find_latest_model()
        print(f"Loading model from {self.model_path}...")
        self.model = tf.keras.models.load_model(self.model_path)
        
        # Cache for example images
        self.example_cache = {}
        
        # Class names mapping
        self.class_names = ["St. Gall", "Hispanic", "Beneventan", "Square", "Ambiguous"]
        
        # Initialize Bayesian system for disambiguation
        self.bayesian_system = BayesianQueryByExample(
            num_classes=len(self.class_names),
            confidence_threshold=config.CONFIDENCE_THRESHOLD,
            max_iterations=5
        )
        
        # Load reference examples if available
        self.reference_examples = self._load_reference_examples()
        
        print("POSSUMM API initialized successfully")
    
    def _find_latest_model(self) -> str:
        """Find the most recent model file.
        
        Returns:
            Path to the most recent model file
        """
        # Look in dual_pathway subdirectory first
        dual_pathway_dir = os.path.join(config.MODELS_DIR, 'dual_pathway')
        if os.path.exists(dual_pathway_dir):
            models = [os.path.join(dual_pathway_dir, f) 
                     for f in os.listdir(dual_pathway_dir) 
                     if f.endswith(('.keras', '.h5'))]
            if models:
                return max(models, key=os.path.getmtime)
        
        # Fall back to main models directory
        models = [os.path.join(config.MODELS_DIR, f) 
                 for f in os.listdir(config.MODELS_DIR) 
                 if f.endswith(('.keras', '.h5'))]
        if models:
            return max(models, key=os.path.getmtime)
        
        raise ValueError("No model files found")
    
    def _load_reference_examples(self) -> Dict[int, List[str]]:
        """Load reference examples for each class.
        
        Returns:
            Dictionary mapping class indices to lists of example image paths
        """
        reference_examples: Dict[int, List[str]] = {}
        
        # Check if reference directory exists
        reference_dir = os.path.join(config.DATA_DIR, 'reference_images')
        if not os.path.exists(reference_dir):
            print("Warning: Reference examples directory not found")
            return reference_examples
        
        # Load examples for each class
        for class_idx in range(len(self.class_names)):
            class_dir = os.path.join(reference_dir, str(class_idx))
            if os.path.exists(class_dir):
                examples = [os.path.join(class_dir, f) 
                           for f in os.listdir(class_dir) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                reference_examples[class_idx] = examples
                print(f"Loaded {len(examples)} reference examples for {self.class_names[class_idx]}")
            else:
                reference_examples[class_idx] = []
                print(f"No reference examples found for {self.class_names[class_idx]}")
        
        return reference_examples
    
    def classify_image(self, 
                      image_data: Union[str, bytes, np.ndarray],
                      return_confidence: bool = True) -> Dict[str, Any]:
        """Classify a manuscript image.
        
        Args:
            image_data: Can be a file path, base64 encoded string, or numpy array
            return_confidence: Whether to return confidence scores
            
        Returns:
            Classification result with class, confidence, etc.
        """
        # Convert input to image path or numpy array
        image_path = None
        if isinstance(image_data, str):
            if os.path.exists(image_data):
                # It's a file path
                image_path = image_data
            else:
                # It's likely a base64 string
                try:
                    image_bytes = base64.b64decode(image_data.split(',')[1] 
                                                  if ',' in image_data else image_data)
                    img = Image.open(io.BytesIO(image_bytes))
                    # Save to temporary file
                    tmp_path = os.path.join(config.TEMP_DIR, 'temp_input.jpg')
                    os.makedirs(config.TEMP_DIR, exist_ok=True)
                    img.save(tmp_path)
                    image_path = tmp_path
                except Exception as e:
                    raise ValueError(f"Invalid image data: {str(e)}")
        elif isinstance(image_data, bytes):
            # It's image bytes
            try:
                img = Image.open(io.BytesIO(image_data))
                # Save to temporary file
                tmp_path = os.path.join(config.TEMP_DIR, 'temp_input.jpg')
                os.makedirs(config.TEMP_DIR, exist_ok=True)
                img.save(tmp_path)
                image_path = tmp_path
            except Exception as e:
                raise ValueError(f"Invalid image bytes: {str(e)}")
        elif isinstance(image_data, np.ndarray):
            # It's a numpy array - convert to image
            try:
                img = Image.fromarray(image_data)
                # Save to temporary file
                tmp_path = os.path.join(config.TEMP_DIR, 'temp_input.jpg')
                os.makedirs(config.TEMP_DIR, exist_ok=True)
                img.save(tmp_path)
                image_path = tmp_path
            except Exception as e:
                raise ValueError(f"Invalid numpy array: {str(e)}")
        else:
            raise TypeError("image_data must be a file path, base64 string, or numpy array")
        
        # Perform classification
        result = classify_new_image(
            self.model,
            image_path,
            features_db=None,  # You can add feature database support if needed
            confidence_threshold=config.CONFIDENCE_THRESHOLD,
            save_visualization=False
        )
        
        # Format result for API
        api_result = {
            'class_idx': result['class_name'],
            'class_name': self.class_names[int(result['class_name'])] 
                          if result['class_name'].isdigit() and 
                             int(result['class_name']) < len(self.class_names) 
                          else result['class_name'],
            'confidence': float(result['confidence']),
            'needs_disambiguation': result['needs_user_input']
        }
        
        if return_confidence and 'confidence_scores' in result:
            api_result['confidence_scores'] = {
                self.class_names[int(k)] if k.isdigit() and int(k) < len(self.class_names) else k: 
                float(v) for k, v in result['confidence_scores'].items()
            }
        
        return api_result
    
    def get_disambiguation_examples(self, 
                                   image_path: str,
                                   initial_probs: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """Get examples for disambiguation.
        
        Args:
            image_path: Path to the image being classified
            initial_probs: Initial probability distribution (if None, uses model prediction)
            
        Returns:
            Dictionary with example images for each class
        """
        # If no initial probabilities provided, classify the image first
        if initial_probs is None:
            result = self.classify_image(image_path)
            if 'confidence_scores' in result:
                initial_probs = {
                    str(i): result['confidence_scores'].get(name, 0.0)
                    for i, name in enumerate(self.class_names)
                }
            else:
                # Use uniform distribution if no scores available
                initial_probs = {str(i): 1.0 / len(self.class_names) 
                                for i in range(len(self.class_names))}
        
        # Convert to numpy array if needed
        if isinstance(initial_probs, dict):
            prob_array = np.zeros(len(self.class_names))
            for k, v in initial_probs.items():
                if k.isdigit() and int(k) < len(self.class_names):
                    prob_array[int(k)] = float(v)
            prob_array = prob_array / np.sum(prob_array) if np.sum(prob_array) > 0 else prob_array
        else:
            prob_array = initial_probs
        
        # Select examples based on probabilities
        examples = self._select_examples_for_disambiguation(prob_array)
        
        # Format result for API
        result = {
            'query_image': image_path,
            'examples': examples
        }
        
        return result
    
    def _select_examples_for_disambiguation(self, probabilities: np.ndarray) -> List[Dict[str, Any]]:
        """Select the most informative examples for disambiguation.
        
        Args:
            probabilities: Current probability distribution
            
        Returns:
            List of example dictionaries with class, image path, etc.
        """
        examples = []
        
        # For each class, select the most representative example
        for class_idx in range(len(self.class_names)):
            if class_idx in self.reference_examples and self.reference_examples[class_idx]:
                # Sort examples by similarity (for now, just pick the first one)
                # In a more sophisticated implementation, you could use embeddings to find
                # the most similar example to the query image
                example_path = self.reference_examples[class_idx][0]
                
                examples.append({
                    'class_idx': class_idx,
                    'class_name': self.class_names[class_idx],
                    'probability': float(probabilities[class_idx]),
                    'image_path': example_path
                })
            else:
                # No examples available for this class
                examples.append({
                    'class_idx': class_idx,
                    'class_name': self.class_names[class_idx],
                    'probability': float(probabilities[class_idx]),
                    'image_path': None
                })
        
        # Sort by descending probability
        examples.sort(key=lambda x: x['probability'], reverse=True)
        
        return examples
    
    def update_disambiguation(self,
                             query_image: str,
                             selected_class: int,
                             current_probs: Dict[str, float]) -> Dict[str, Any]:
        """Update probabilities based on user selection.
        
        Args:
            query_image: Path to the query image
            selected_class: Class selected by the user
            current_probs: Current probability distribution
            
        Returns:
            Updated probabilities and new examples
        """
        # Convert dictionary to numpy array
        prob_array = np.zeros(len(self.class_names))
        for k, v in current_probs.items():
            if isinstance(k, str) and k.isdigit() and int(k) < len(self.class_names):
                prob_array[int(k)] = float(v)
            elif isinstance(k, int) and k < len(self.class_names):
                prob_array[k] = float(v)
        
        # Normalize
        prob_array = prob_array / np.sum(prob_array) if np.sum(prob_array) > 0 else prob_array
        
        # Calculate likelihood
        likelihood = self.bayesian_system.calculate_likelihood_matrix(selected_class)
        
        # Apply Bayes' rule
        updated_probs = prob_array * likelihood
        
        # Normalize
        updated_probs = updated_probs / np.sum(updated_probs) if np.sum(updated_probs) > 0 else updated_probs
        
        # Select new examples
        examples = self._select_examples_for_disambiguation(updated_probs)
        
        # Format result
        result = {
            'query_image': query_image,
            'selected_class': selected_class,
            'selected_class_name': self.class_names[selected_class] if selected_class < len(self.class_names) else "Unknown",
            'updated_probabilities': {str(i): float(p) for i, p in enumerate(updated_probs)},
            'examples': examples,
            'finished': np.max(updated_probs) >= config.CONFIDENCE_THRESHOLD
        }
        
        if result['finished']:
            result['final_class'] = int(np.argmax(updated_probs))
            result['final_class_name'] = self.class_names[result['final_class']]
            result['final_confidence'] = float(np.max(updated_probs))
        
        return result

# Simple REST server if run directly
if __name__ == "__main__":
    import argparse
    from flask import Flask, request, jsonify
    from flask_cors import CORS
    
    parser = argparse.ArgumentParser(description='Run POSSUMM API server')
    parser.add_argument('--port', type=int, default=5000, help='Server port')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Server host')
    parser.add_argument('--model', type=str, default=None, help='Path to model file')
    args = parser.parse_args()
    
    app = Flask(__name__)
    CORS(app)  # Enable CORS for all routes
    
    # Initialize API
    api = POSSUMMApi(model_path=args.model)
    
    @app.route('/api/classify', methods=['POST'])
    def classify():
        """Classify an image."""
        if 'image' not in request.files and 'image_data' not in request.json:
            return jsonify({'error': 'No image provided'}), 400
        
        try:
            if 'image' in request.files:
                # File upload
                image_file = request.files['image']
                image_data = image_file.read()
                result = api.classify_image(image_data)
            else:
                # Base64 image
                image_data = request.json['image_data']
                result = api.classify_image(image_data)
            
            return jsonify(result)
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/disambiguation/start', methods=['POST'])
    def start_disambiguation():
        """Get examples for disambiguation."""
        if 'image_path' not in request.json and 'image_data' not in request.json:
            return jsonify({'error': 'No image provided'}), 400
        
        try:
            if 'image_path' in request.json:
                image_path = request.json['image_path']
            else:
                # Save base64 image to temporary file
                image_data = request.json['image_data']
                img_bytes = base64.b64decode(image_data.split(',')[1] if ',' in image_data else image_data)
                img = Image.open(io.BytesIO(img_bytes))
                tmp_path = os.path.join(config.TEMP_DIR, 'temp_input.jpg')
                os.makedirs(config.TEMP_DIR, exist_ok=True)
                img.save(tmp_path)
                image_path = tmp_path
            
            initial_probs = request.json.get('initial_probabilities', None)
            result = api.get_disambiguation_examples(image_path, initial_probs)
            
            return jsonify(result)
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    @app.route('/api/disambiguation/update', methods=['POST'])
    def update_disambiguation():
        """Update disambiguation based on user selection."""
        if not all(k in request.json for k in ['query_image', 'selected_class', 'current_probabilities']):
            return jsonify({'error': 'Missing required parameters'}), 400
        
        try:
            query_image = request.json['query_image']
            selected_class = int(request.json['selected_class'])
            current_probs = request.json['current_probabilities']
            
            result = api.update_disambiguation(query_image, selected_class, current_probs)
            
            return jsonify(result)
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    print(f"Starting POSSUMM API server on {args.host}:{args.port}...")
    app.run(host=args.host, port=args.port)