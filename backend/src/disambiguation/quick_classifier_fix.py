#!/usr/bin/env python3
"""
Quick fix for dual input classification.
This creates a simple wrapper that handles dual inputs correctly.
"""

import numpy as np
import tensorflow as tf
from PIL import Image
from feature_extraction import extract_paleographic_features
from working_dual_pathway import create_dual_pathway_model

class SimpleClassifier:
    """
    Simple classifier that handles dual inputs correctly.
    """
    
    CLASS_NAMES = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
    
    def __init__(self, model_path=None, use_features=True):
        self.model_path = model_path
        self.use_features = use_features
        self.model = None
        self.load_model()
    
    def load_model(self):
        """Load the model with weights."""
        try:
            # Create model architecture
            self.model = create_dual_pathway_model(
                use_features=self.use_features,
                num_features=6,
                num_classes=4,
                input_shape=(224, 224, 3)
            )
            
            # Compile model
            self.model.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )
            
            # Load weights if provided
            if self.model_path and os.path.exists(self.model_path):
                print(f"Loading weights from: {self.model_path}")
                self.model.load_weights(self.model_path)
                print("✅ Weights loaded successfully")
            else:
                print("⚠️ No weights loaded - using random weights")
                
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise
    
    def preprocess_image(self, image):
        """Preprocess image for model input."""
        # Resize image
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized, dtype=np.float32)
        
        # Normalize to [0, 1]
        img_array = img_array / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def extract_features(self, image):
        """Extract features from image."""
        try:
            features = extract_paleographic_features(image, return_dict=False)
            # Add batch dimension
            features = np.expand_dims(features, axis=0)
            return features
        except Exception as e:
            print(f"Feature extraction failed: {e}")
            # Return default features
            default_features = np.array([[0.5, 0.3, 0.1, 0.1, 0.05, 0.05]], dtype=np.float32)
            return default_features
    
    def classify_image(self, image, **kwargs):
        """
        Classify an image and return results.
        """
        try:
            # Preprocess image
            img_tensor = self.preprocess_image(image)
            
            if self.use_features:
                # Extract features
                feature_tensor = self.extract_features(image)
                
                # Predict with both inputs
                predictions = self.model.predict([img_tensor, feature_tensor])
            else:
                # Single input prediction
                predictions = self.model.predict(img_tensor)
            
            # Get class probabilities
            probabilities = predictions[0]
            predicted_class = np.argmax(probabilities)
            confidence = float(probabilities[predicted_class])
            
            # Create confidence scores dict
            confidence_scores = {}
            for i, class_name in self.CLASS_NAMES.items():
                confidence_scores[class_name] = float(probabilities[i])
            
            # Return results in expected format
            results = {
                "class_name": self.CLASS_NAMES[predicted_class],
                "display_name": self.CLASS_NAMES[predicted_class],
                "class_index": int(predicted_class),
                "confidence": confidence,
                "confidence_scores": confidence_scores,
                "pathway": "dual" if self.use_features else "single",
                "features_used": self.use_features,
                "needs_disambiguation": confidence < 0.65
            }
            
            # Add extracted features if available
            if self.use_features:
                try:
                    feature_dict = extract_paleographic_features(image, return_dict=True)
                    results["extracted_features"] = feature_dict
                except:
                    pass
            
            return results
            
        except Exception as e:
            print(f"❌ Classification failed: {e}")
            raise

if __name__ == "__main__":
    # Test the classifier
    print("Testing SimpleClassifier...")
    
    # Test with random weights
    classifier = SimpleClassifier(use_features=True)
    
    # Create test image
    test_image = Image.new('RGB', (300, 300), color='white')
    
    # Test classification
    results = classifier.classify_image(test_image)
    print("Test results:", results)
    print("✅ SimpleClassifier working!")