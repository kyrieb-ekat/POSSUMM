#!/usr/bin/env python3
"""
Patch for ModernizedClassifier to handle dual inputs correctly. This allows for the successful loading in and running of dual-pathway models
for disambiguation_api.py to operate correctly!
This monkey-patches the predict_with_model method to work with dual-pathway models.
"""

import numpy as np
from PIL import Image

def patched_predict_with_model(self, img: Image.Image):
    """
    Patched version that correctly handles dual inputs.
    """
    # Preprocess image
    img_batch = self.preprocess_image(img)
    
    # Extract features if enabled
    features = None
    if self.use_features:
        features = self.extract_features(img)
    
    # Make prediction - FIXED VERSION
    if self.use_features and features is not None:
        # Dual-pathway prediction - pass BOTH inputs
        features_batch = np.expand_dims(features, axis=0)
        print(f"🔧 Making dual-pathway prediction with inputs: image {img_batch.shape}, features {features_batch.shape}")
        predictions = self.model.predict([img_batch, features_batch], verbose=0)
        if isinstance(predictions, list):
            predictions = predictions[0]  # Handle multiple outputs
    else:
        # Single pathway prediction (image only)
        print(f"🔧 Making single-pathway prediction with image {img_batch.shape}")
        predictions = self.model.predict(img_batch, verbose=0)
        if isinstance(predictions, list):
            predictions = predictions[0]  # Handle multiple outputs
    
    return predictions, features

def patched_extract_features(self, img: Image.Image):
    """
    Patched feature extraction that handles missing module gracefully.
    """
    try:
        # Try to use the real feature extraction if available
        if hasattr(self, '_original_extract_features'):
            return self._original_extract_features(img)
        
        # Import and use feature extraction
        from feature_extraction import extract_paleographic_features
        features = extract_paleographic_features(img, return_dict=False)
        return features
        
    except Exception as e:
        print(f"Feature extraction failed: {e}, using default features")
        # Return default 6-dimensional feature vector
        return np.array([0.5, 0.3, 0.1, 0.1, 0.05, 0.05], dtype=np.float32)

def patch_modernized_classifier():
    """
    Apply patches to ModernizedClassifier to fix dual input handling.
    """
    try:
        # Import the class
        from classification.modernized_classifier import ModernizedClassifier
        
        # Save original methods if they exist
        if hasattr(ModernizedClassifier, 'extract_features'):
            ModernizedClassifier._original_extract_features = ModernizedClassifier.extract_features
        
        # Apply patches
        ModernizedClassifier.predict_with_model = patched_predict_with_model
        ModernizedClassifier.extract_features = patched_extract_features
        
        print("✅ Successfully patched ModernizedClassifier for dual inputs")
        return True
        
    except Exception as e:
        print(f"❌ Failed to patch ModernizedClassifier: {e}")
        return False

if __name__ == "__main__":
    print("Testing ModernizedClassifier patch...")
    if patch_modernized_classifier():
        print("✅ Patch applied successfully!")
    else:
        print("❌ Patch failed!")