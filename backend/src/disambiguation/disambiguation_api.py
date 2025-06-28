"""
Complete API pipeline for POSSUMM classification with disambiguation.
Handles: Upload → Classify → Disambiguate → Final Result
WITH DYNAMIC MODEL LOADING AND ROBUST ARCHITECTURE DETECTION!
"""

import argparse
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel
from typing import List, Dict, Optional, Any
import os
import uuid
import json
import shutil
import sys
from pathlib import Path
from PIL import Image
import uvicorn
import asyncio
import numpy as np
from datetime import datetime
import tensorflow as tf
from keras import backend as K
import keras


# Add classifier directory to path
SCRIPT_DIR = Path(__file__).parent
CLASSIFIER_DIR = SCRIPT_DIR / "classifier"
sys.path.insert(0, str(CLASSIFIER_DIR))
sys.path.insert(0, str(SCRIPT_DIR / "src" / "training"))  # For config and model imports
# ------------------------------
# Test Mode Global Flag
# ------------------------------
TEST_MODE = os.getenv("TEST_MODE", "false").lower() in {"1", "true", "yes"}

# ------------------------------
# Input Preparation Helper
def prepare_inputs(model: keras.Model,
                   image: np.ndarray,
                   *,
                   extracted_features: np.ndarray | None = None):
    """
    Build the input list/array for model.predict.
    Build the input list/array for model.predict.

    Handles both single-input and dual-input (image + features) models.

    Parameters
    ----------
    model : tf.keras.Model
        The classifier (may have 1 or 2 inputs).
    image : np.ndarray
        Image array of shape (H, W, 3).
    extracted_features : np.ndarray | None
        Optional vector of features. If not provided, feature
        extraction is attempted unless TEST_MODE is on.

    Returns
    -------
    np.ndarray | list[np.ndarray]
        Inputs for model.predict()
    """
    inputs = prepare_inputs(self.model, image)
    
    if len(model.inputs) == 1:
        return image_batch

    if extracted_features is None:
        try:
            from feature_extraction import extract_paleographic_features
            extracted_features = extract_paleographic_features(image)
        except Exception as exc:
            if not TEST_MODE:
                raise RuntimeError("Missing or broken feature extractor") from exc
            # --- TEST MODE fallback: dummy features ---
            feat_len = K.int_shape(model.inputs[1])[1] or 6
            extracted_features = np.zeros((feat_len,), dtype=np.float32)

    if extracted_features.ndim == 1:
        extracted_features = np.expand_dims(extracted_features, 0)

    return [image_batch, extracted_features]


# Import your trained model system
# Try multiple import paths to find your ModernizedClassifier
try:
    from classification.modernized_classifier import ModernizedClassifier
    print("✅ Successfully imported from classification.modernized_classifier")
    CLASSIFIER_AVAILABLE = True
except ImportError:
    try:
        from modernized_classifier import ModernizedClassifier
        print("✅ Successfully imported from modernized_classifier")
        CLASSIFIER_AVAILABLE = True
    except ImportError:
        try:
            sys.path.insert(0, str(SCRIPT_DIR))
            from modernized_classifier import ModernizedClassifier
            print("✅ Successfully imported from root directory")
            CLASSIFIER_AVAILABLE = True
        except ImportError as e:
            print(f"❌ Could not import ModernizedClassifier: {e}")
            print(f"Searched in: {CLASSIFIER_DIR}")
            print(f"Current directory: {SCRIPT_DIR}")
            CLASSIFIER_AVAILABLE = False

# Import your disambiguation system
try:
    from updated_iterative_disambiguation import (
        DisambiguationConfig,
        DisambiguationIntegratedClassifier,
        BayesianQueryByExample,
        SampleDirectoryManager
    )
    DISAMBIGUATION_AVAILABLE = True
    print("✅ Successfully imported disambiguation system")
except ImportError as e:
    print(f"❌ Could not import disambiguation system: {e}")
    DISAMBIGUATION_AVAILABLE = False

# Parse command line arguments for test mode
parser = argparse.ArgumentParser(description="POSSUMM Disambiguation API")
parser.add_argument("--test", action="store_true", help="Use random weights for testing")
parser.add_argument("--model", type=str, help="Path to model file")
parser.add_argument("--port", type=int, default=8000, help="Port to run the server on")

# Configuration
DEFAULT_MODEL_PATH = "/Users/ekaterina/Documents/POSSUMM/backend/models/good/model_fold1_20250619_201514_final.weights.h5"
UPLOAD_DIR = Path("uploads")
SAMPLE_DIR = Path("sample_images")
STATIC_DIR = Path("static")
MODELS_DIR = Path("uploaded_models")

# Ensure directories exist
UPLOAD_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# Global state for model management
current_model_info = {
    "path": None,
    "name": "No model loaded",
    "loaded_at": None,
    "status": "not_loaded",
    "test_mode": False
}

current_classifier = None

# Pydantic models for API
class ClassificationRequest(BaseModel):
    always_disambiguate: bool = True
    confidence_threshold: float = 0.85
    max_iterations: int = 4

class ModelChangeRequest(BaseModel):
    model_path: str
    model_name: Optional[str] = None

class DisambiguationFeedback(BaseModel):
    session_id: str
    selected_class: int
    iteration: int

class ClassificationResult(BaseModel):
    session_id: str
    status: str  # "initial", "disambiguating", "complete"
    initial_prediction: Dict[str, Any]
    current_iteration: int = 0
    max_iterations: int = 4
    reference_images: List[Dict[str, str]] = []
    final_result: Optional[Dict[str, Any]] = None
    disambiguation_history: List[Dict[str, Any]] = []

# Initialize FastAPI
app = FastAPI(title="POSSUMM Disambiguation API with Dynamic Model Management", version="2.0.0")

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for development
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# Global storage for active sessions
active_sessions: Dict[str, Dict] = {}

# Mount static files for serving images
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")

# Add route to serve sample images directly
@app.get("/sample/{class_name}/{filename}")
async def serve_sample_image(class_name: str, filename: str):
    """Serve sample images directly from the sample directories."""
    sample_path = SAMPLE_DIR / class_name / filename
    
    # Also check subdirectories
    if not sample_path.exists():
        for subdir in ['global', 'local', 'mixed']:
            test_path = SAMPLE_DIR / class_name / subdir / filename
            if test_path.exists():
                sample_path = test_path
                break
    
    if sample_path.exists():
        return FileResponse(sample_path)
    else:
        raise HTTPException(status_code=404, detail="Sample image not found")

# ROBUST MODEL LOADING FUNCTIONS (from fixed_basic_classifier.py approach)
def create_model_for_api_robust(model_path=None, test_mode=False):
    """
    Create model using the robust approach from fixed_basic_classifier.py
    """
    if test_mode:
        print("🧪 TEST MODE: Creating model with random weights")
        try:
            # Import model creation functions
            from working_dual_pathway import create_dual_pathway_model
            
            model = create_dual_pathway_model(
                architecture="resnet50",
                use_features=True,
                num_features=6,
                num_classes=4,
                input_shape=(224, 224, 3)
            )
            
            model.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )
            
            print("✅ Test model created with random weights")
            return model, 6, "test_random_weights"
            
        except Exception as e:
            print(f"❌ Failed to create test model: {e}")
            return None, None, None
    
    if not model_path or not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return None, None, None
    
    model_name = os.path.basename(model_path)
    print(f"🔧 Analyzing model: {model_name}")
    
    # Detect model type (following your fixed_basic_classifier logic)
    model_type = (
        "global" if "global" in model_name.lower()
        else "local" if "local" in model_name.lower()
        else "standard"
    )
    
    # Strategy: Try different architecture configurations in order of likelihood
    configurations_to_try = []
    
    if model_type == "global":
        configurations_to_try = [
            ("global_standard", 10, "working_dual_pathway"),
            ("global_alternative", 10, "alternative"),
            ("global_reduced", 8, "working_dual_pathway"),
            ("standard_fallback", 6, "working_dual_pathway"),
        ]
    elif model_type == "local":
        configurations_to_try = [
            ("local_standard", 8, "working_dual_pathway"),
            ("local_alternative", 8, "alternative"),
            ("local_expanded", 10, "working_dual_pathway"),
            ("standard_fallback", 6, "working_dual_pathway"),
        ]
    else:
        # Standard models - try most common configurations
        configurations_to_try = [
            ("standard_6feat", 6, "working_dual_pathway"),
            ("standard_alternative", 6, "alternative"),
            ("standard_8feat", 8, "working_dual_pathway"),
            ("standard_10feat", 10, "working_dual_pathway"),
        ]
    
    # Try each configuration until one works
    for config_name, num_features, arch_type in configurations_to_try:
        print(f"   🔄 Trying {config_name}: {num_features} features, {arch_type} architecture")
        
        try:
            model = create_model_with_architecture_type(arch_type, num_features)
            
            if model is None:
                print(f"      ❌ Could not create model")
                continue
            
            # Test if weights can be loaded
            try:
                model.load_weights(model_path)
                print(f"      ✅ SUCCESS! Weights loaded correctly with {config_name}")
                return model, num_features, config_name
                
            except Exception as e:
                print(f"      ❌ Failed to load weights: {str(e)[:100]}")
                continue
                
        except Exception as e:
            print(f"      ❌ Config creation error: {str(e)[:100]}")
            continue
    
    # If we got here, all configurations failed
    # Try loading as a complete model as a last resort
    if model_path.endswith('.h5') and not model_path.endswith('.weights.h5'):
        try:
            print("   🔄 Last resort: Loading as complete saved model...")
            model = tf.keras.models.load_model(model_path, compile=False)
            
            # Detect features from model structure
            try:
                num_features = 6  # Default
                if len(model.inputs) > 1:
                    # If it's a dual-pathway model, get feature dimension
                    num_features = model.inputs[1].shape[-1]
                    print(f"   ✓ Detected feature dimension: {num_features}")
                
                model.compile(
                    optimizer="adam",
                    loss="sparse_categorical_crossentropy", 
                    metrics=["accuracy"]
                )
                
                print("   ✅ Complete model loaded as last resort")
                return model, num_features, "complete_model"
                
            except Exception as e:
                print(f"   ❌ Feature detection failed: {e}")
                # Still return the model if we have it
                return model, 6, "complete_model_with_default_features"
                
        except Exception as e:
            print(f"   ❌ Complete model loading failed: {e}")
    
    # If all else fails
    print("❌ All model loading strategies failed")
    return None, None, None


def create_model_with_architecture_type(arch_type, num_features):
    """Create the appropriate model architecture."""
    if arch_type == "working_dual_pathway":
        return create_working_dual_pathway_model_robust(num_features)
    elif arch_type == "alternative":
        return create_alternative_model_robust(num_features)
    else:
        return create_working_dual_pathway_model_robust(num_features)


def create_working_dual_pathway_model_robust(num_features):
    """Create the standard dual-pathway model with specified number of features."""
    try:
        from working_dual_pathway import create_dual_pathway_model
        
        model = create_dual_pathway_model(
            architecture="resnet50",
            use_features=True,
            num_features=num_features,
            num_classes=4,
            input_shape=(224, 224, 3)
        )
        
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        return model
        
    except Exception as e:
        print(f"      ❌ Working dual pathway model creation failed: {e}")
        return None


def create_alternative_model_robust(num_features):
    """Create the alternative model architecture."""
    try:
        from alternative_architecture import create_alternative_model
        
        model = create_alternative_model(
            num_features=num_features,
            num_classes=4
        )
        
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        return model
        
    except Exception as e:
        print(f"      ❌ Alternative model creation failed: {e}")
        return None


def create_image_only_model_fallback():
    """
    Create an image-only model as a fallback when dual-pathway doesn't work.
    """
    try:
        from working_dual_pathway import create_dual_pathway_model
        
        model = create_dual_pathway_model(
            architecture="resnet50",
            use_features=False,
            num_features=None,
            num_classes=4,
            input_shape=(224, 224, 3)
        )
        
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        return model
        
    except Exception as e:
        print(f"      Image-only model creation failed: {e}")
        return None


def try_flexible_weight_loading(model_path, model_name):
    """
    Last resort: Try flexible weight loading that allows partial matches.
    """
    try:
        print("   🔄 Attempting flexible weight loading...")
        
        # Create a standard model
        model = create_working_dual_pathway_model_robust(6)
        if model is None:
            return None, None, None
        
        # Try to load weights with skip_mismatch=True (if available in your TF version)
        try:
            # This requires TensorFlow 2.11+
            model.load_weights(model_path, skip_mismatch=True)
            print("   ⚠️ Weights loaded with skip_mismatch (some layers may be randomly initialized)")
            return model, 6, "flexible_loading"
            
        except TypeError:
            # Fall back to regular loading
            print("   ❌ Flexible loading not available in this TensorFlow version")
            return None, None, None
            
    except Exception as e:
        print(f"   ❌ Flexible loading failed: {e}")
        return None, None, None


class EnhancedRobustClassifier:
    """
    Enhanced robust classifier with better weights file support.
    """
    
    CLASS_NAMES = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
    
    def __init__(self, model_path=None, test_mode=False, confidence_threshold=0.65):
        self.model_path = model_path
        self.test_mode = test_mode
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.num_features = 6
        self.architecture_used = None
        self.load_model()
    
    def load_model(self):
        """Load model using enhanced robust loading."""
        try:
            result = create_model_for_api_robust(self.model_path, self.test_mode)
            self.model, self.num_features, self.architecture_used = result
            
            if self.model is None:
                raise Exception("Could not create compatible model architecture")
                
            print(f"✅ Enhanced robust classifier loaded successfully!")
            print(f"   Architecture: {self.architecture_used}")
            print(f"   Features: {self.num_features}")
            
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise
    
    def classify_image(self, img_path=None, img=None, save_visualization=False):
        """
        Classify an image with robust error handling.
        
        Args:
            img_path: Path to image file
            img: PIL Image object (alternative to img_path)
            save_visualization: Whether to save a visualization
        """
        try:
            # Load image if path provided
            if img is None and img_path is not None:
                from PIL import Image
                img = Image.open(img_path).convert("RGB")
            
            if img is None:
                raise ValueError("No image provided")
            
            # Resize to expected dimensions
            img = img.resize((224, 224))
            
            # Convert to array
            image = np.array(img)
            
            # Normalize
            image = image / 255.0
            
            # Extract features if needed
            if len(self.model.inputs) > 1:
                try:
                    from feature_extraction import extract_paleographic_features
                    features = extract_paleographic_features(image)
                    features = np.array(features).reshape(1, -1)
                    
                    # Prepare batch
                    image_batch = np.expand_dims(image, axis=0)
                    
                    # Make prediction
                    predictions = self.model.predict([image_batch, features], verbose=0)
                    
                except Exception as e:
                    print(f"❌ Feature extraction failed: {e}")
                    print("⚠️ Falling back to image-only classification")
                    
                    # Use only the first input (image pathway)
                    image_batch = np.expand_dims(image, axis=0)
                    predictions = self.model.predict(image_batch, verbose=0)
            else:
                # Single input model
                image_batch = np.expand_dims(image, axis=0)
                predictions = self.model.predict(image_batch, verbose=0)
            
            # Process predictions
            probabilities = predictions[0] if len(predictions.shape) > 1 else predictions
            predicted_class = np.argmax(probabilities)
            confidence = float(probabilities[predicted_class])
            
            # Create confidence scores dict
            confidence_scores = {}
            for i, class_name in self.CLASS_NAMES.items():
                confidence_scores[class_name] = float(probabilities[i])
            
            # Return results in expected format
            results = {
                "class_name": self.CLASS_NAMES[int(predicted_class)],
                "display_name": self.CLASS_NAMES[int(predicted_class)],
                "class_index": int(predicted_class),
                "confidence": confidence,
                "confidence_scores": confidence_scores,
                "pathway": "dual" if len(self.model.inputs) > 1 else "single",
                "features_used": len(self.model.inputs) > 1,
                "needs_disambiguation": confidence < 0.65,
                "model_info": {
                    "architecture": self.architecture_used,
                    "num_features": self.num_features,
                    "test_mode": self.test_mode
                }
            }
            
            # Add extracted features if available
            if len(self.model.inputs) > 1:
                try:
                    from feature_extraction import extract_paleographic_features
                    feature_dict = extract_paleographic_features(image, return_dict=True)
                    results["extracted_features"] = feature_dict
                except:
                    pass
            
            # Save visualization if requested
            if save_visualization:
                self._save_visualization(img, results["class_name"], confidence)
            
            return results
            
        except Exception as e:
            print(f"❌ Classification failed: {e}")
            raise
    
    def _save_visualization(self, image, class_name, confidence):
        """Save a visualization of the classified image."""
        try:
            from PIL import ImageDraw, ImageFont
            
            # Create a copy for annotation
            annotated_img = image.copy()
            draw = ImageDraw.Draw(annotated_img)
            
            # Try to use a nice font, fall back to default
            try:
                font = ImageFont.truetype("arial.ttf", 24)
            except:
                try:
                    font = ImageFont.load_default()
                except:
                    font = None
            
            # Add prediction text
            text = f"Prediction: {class_name}\nConfidence: {confidence:.1%}\nArchitecture: {self.architecture_used}"
            
            # Position text
            if font:
                draw.text((10, 10), text, fill="red", font=font)
            else:
                # Fallback without font
                lines = text.split('\n')
                for i, line in enumerate(lines):
                    draw.text((10, 10 + i*20), line, fill="red")
            
            # Save visualization
            vis_path = str(image_path).replace(".", "_classified.")
            annotated_img.save(vis_path)
            print(f"   💾 Visualization saved: {vis_path}")
            
        except Exception as e:
            print(f"   ⚠️ Visualization save failed: {e}")

# =============================================================================
# UPDATED load_classifier FUNCTION
# Replace your existing load_classifier with this enhanced version
# =============================================================================

def load_classifier(model_path: str = None, force_reload: bool = False, test_mode: bool = False):
    """
    Load or reload the classifier with enhanced robust architecture detection.
    """
    global current_classifier, current_model_info
    
    if model_path is None and not test_mode:
        model_path = current_model_info.get("path")
    
    # Check if we need to reload
    if (not force_reload and 
        current_classifier is not None and 
        current_model_info.get("path") == model_path and 
        current_model_info.get("status") == "loaded" and
        current_model_info.get("test_mode") == test_mode):
        print(f"✅ Classifier already loaded")
        return current_classifier
    
    # Mark as loading while we attempt to load the model
    current_model_info.update({
        "status": "loading",
        "name": os.path.basename(model_path) if model_path and not test_mode else "Random Weights (Test Mode)",
        "loaded_at": datetime.now().isoformat(),
        "test_mode": test_mode
    })
    
    try:
        if test_mode:
            print(f"🧪 Loading classifier in TEST MODE (random weights)")
        else:
            print(f"🔄 Loading classifier with model: {model_path}")
        
        # Check if model file exists (unless in test mode)
        if not test_mode and (not model_path or not os.path.exists(model_path)):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Try Enhanced Robust Classifier first
        try:
            print("🔧 Using Enhanced Robust Classifier with systematic architecture detection...")
            new_classifier = EnhancedRobustClassifier(
                model_path=model_path if not test_mode else None,
                test_mode=test_mode,
                confidence_threshold=0.65
            )
            print("✅ EnhancedRobustClassifier loaded successfully")
            
        except Exception as e:
            print(f"EnhancedRobustClassifier failed: {e}")
            print("🔧 Falling back to ModernizedClassifier...")
            
            # Fallback to ModernizedClassifier
            new_classifier = ModernizedClassifier(
                model_path=model_path if not test_mode else None,
                use_features=True,
                confidence_threshold=0.65,
                disambiguation_enabled=False
            )
            print("✅ ModernizedClassifier loaded successfully")
        
        # Update global state
        current_classifier = new_classifier
        current_model_info.update({
            "path": model_path if not test_mode else None,
            "name": os.path.basename(model_path) if model_path and not test_mode else "Random Weights (Test Mode)",
            "loaded_at": datetime.now().isoformat(),
            "status": "loaded",
            "test_mode": test_mode
        })
        
        print(f"✅ Successfully loaded classifier: {current_model_info['name']}")
        return current_classifier
        
    except Exception as e:
        print(f"❌ Failed to load classifier: {e}")
        current_model_info.update({
            "status": "error",
            "error": str(e)
        })
        raise HTTPException(status_code=500, detail=f"Failed to load classifier: {e}")

@app.on_event("startup")
async def startup_event():
    """Initialize the classifier on startup."""
    global args
    
    # Parse command line arguments
    import sys
    if '--test' in sys.argv:
        args = parser.parse_args(['--test'])
    else:
        try:
            args = parser.parse_args()
        except:
            # If run through uvicorn, create default args
            args = argparse.Namespace(test=False, model=None, port=8000)
    
    print(f"🚀 Starting POSSUMM Disambiguation API")
    
    if args.test:
        print(f"🧪 TEST MODE: Using random weights for testing")
        try:
            # Load in the background to not block the API startup
            asyncio.create_task(load_model_async(test_mode=True))
            print("✅ API started - model will load in background")
        except Exception as e:
            print(f"⚠️ Could not start test classifier loading: {e}")
    else:
        model_path = args.model or DEFAULT_MODEL_PATH
        print(f"📂 Production mode - Model: {model_path}")
        
        try:
            # Load in the background to not block the API startup
            asyncio.create_task(load_model_async(model_path))
            print("✅ API started - model will load in background")
        except Exception as e:
            print(f"⚠️ Could not start model loading: {e}")
            print("💡 You can set a different model using the /model/change endpoint")
            print("💡 Or use --test flag for testing with random weights")

async def load_model_async(model_path=None, test_mode=False):
    """Load model asynchronously to avoid blocking API startup"""
    try:
        await asyncio.to_thread(load_classifier, model_path, False, test_mode)
        print("✅ Background model loading complete!")
    except Exception as e:
        print(f"❌ Background model loading failed: {e}")
        # Update model status to error
        current_model_info.update({
            "status": "error",
            "error": str(e)
        })

# Model Management Endpoints
@app.get("/model/status")
async def get_model_status():
    """Get current model information."""
    return {
        "current_model": current_model_info,
        "classifier_available": CLASSIFIER_AVAILABLE,
        "disambiguation_available": DISAMBIGUATION_AVAILABLE
    }

@app.post("/model/change")
async def change_model(request: ModelChangeRequest):
    """Change the current model."""
    try:
        # Validate model path
        if not os.path.exists(request.model_path):
            raise HTTPException(status_code=404, detail=f"Model file not found: {request.model_path}")
        
        # Update status to loading before starting the process
        current_model_info.update({
            "status": "loading",
            "name": request.model_name or os.path.basename(request.model_path)
        })
        
        # Load new model in the background
        asyncio.create_task(load_model_async(request.model_path))
        
        return {
            "message": "Model loading started",
            "previous_model": current_model_info["name"],
            "new_model": {
                "path": request.model_path,
                "name": request.model_name or os.path.basename(request.model_path),
                "status": "loading"
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to change model: {e}")

@app.post("/model/test_mode")
async def enable_test_mode():
    """Enable test mode with random weights."""
    try:
        # Update status to loading
        current_model_info.update({
            "status": "loading",
            "name": "Random Weights (Test Mode)"
        })
        
        # Start loading in background
        asyncio.create_task(load_model_async(test_mode=True))
        
        return {
            "message": "Test mode loading started",
            "model": current_model_info
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to enable test mode: {e}")

@app.post("/model/reload")
async def reload_current_model():
    """Reload the current model (useful if model file was updated)."""
    try:
        # Update status to loading
        current_model_info.update({
            "status": "loading"
        })
        
        # Start loading in background
        asyncio.create_task(load_model_async(current_model_info.get("path"), 
                                           current_model_info.get("test_mode", False)))
        
        return {
            "message": "Model reloading started",
            "model": current_model_info
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to reload model: {e}")

@app.post("/model/upload")
async def upload_model(file: UploadFile = File(...)):
    """Upload a new model file."""
    try:
        # Validate file extension
        if not file.filename.endswith(('.h5', '.weights.h5')):
            raise HTTPException(status_code=400, detail="Only .h5 and .weights.h5 files are supported")
        
        # Save uploaded file
        file_path = MODELS_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        return {
            "message": "Model uploaded successfully",
            "file_path": str(file_path),
            "filename": file.filename,
            "note": "Use /model/change to activate this model"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload model: {e}")

@app.get("/model/list")
async def list_available_models():
    """List all available model files."""
    models = []
    
    # Check default model
    if os.path.exists(DEFAULT_MODEL_PATH):
        models.append({
            "path": DEFAULT_MODEL_PATH,
            "name": os.path.basename(DEFAULT_MODEL_PATH),
            "type": "default",
            "size": os.path.getsize(DEFAULT_MODEL_PATH)
        })
    
    # Check uploaded models
    if MODELS_DIR.exists():
        for model_file in MODELS_DIR.glob("*.h5"):
            models.append({
                "path": str(model_file),
                "name": model_file.name,
                "type": "uploaded",
                "size": model_file.stat().st_size
            })
        for model_file in MODELS_DIR.glob("*.weights.h5"):
            models.append({
                "path": str(model_file),
                "name": model_file.name,
                "type": "uploaded",
                "size": model_file.stat().st_size
            })
    
    return {
        "current_model": current_model_info,
        "available_models": models
    }

# Health Check Endpoint
@app.get("/health")
async def health_check():
    """API health check."""
    return {
        "status": "healthy",
        "classifier_available": CLASSIFIER_AVAILABLE,
        "disambiguation_available": DISAMBIGUATION_AVAILABLE,
        "current_model": current_model_info,
        "active_sessions": len(active_sessions)
    }

# Classification Endpoints
@app.post("/classify")
async def classify_image(
    file: UploadFile = File(...),
    always_disambiguate: bool = True,
    confidence_threshold: float = 0.65,
    max_iterations: int = 4
):
    """
    Classify an uploaded manuscript image using the current model.
    """
    if not CLASSIFIER_AVAILABLE:
        raise HTTPException(status_code=503, detail="Classifier not available")
    
    if current_classifier is None:
        if current_model_info["status"] == "loading":
            raise HTTPException(
                status_code=503, 
                detail="Model is currently loading. Please try again in a moment."
            )
        elif current_model_info["status"] == "error":
            raise HTTPException(
                status_code=503, 
                detail=f"Model failed to load: {current_model_info.get('error', 'Unknown error')}"
            )
        else:
            raise HTTPException(
                status_code=503, 
                detail="No model loaded. Please load a model first."
            )

    # Generate a session ID
    session_id = str(uuid.uuid4())
    
    # Save the uploaded file
    file_contents = await file.read()
    saved_filename = f"{session_id}_{file.filename}"
    file_path = UPLOAD_DIR / saved_filename
    
    with open(file_path, "wb") as buffer:
        buffer.write(file_contents)
    
    # URL for accessing the uploaded image
    query_image_url = f"/uploads/{saved_filename}"
    
    try:
        # Open the image for classification
        image = Image.open(file_path).convert("RGB")
        
        # Classify the image
        results = current_classifier.classify_image(img=image)
        
        # Create initial response structure
        response = {
            "session_id": session_id,
            "query_image_url": query_image_url,
            "initial_prediction": results
        }
        
        # Determine if disambiguation is needed
        should_disambiguate = (
            always_disambiguate or 
            results["confidence"] < confidence_threshold
        )
        
        if should_disambiguate and DISAMBIGUATION_AVAILABLE:
            # Start disambiguation process
            response.update({
                "status": "disambiguating",
                "current_iteration": 0,
                "max_iterations": max_iterations,
                "reference_images": [
                    {
                        "class_index": 0,
                        "class_name": "St. Gall",
                        "sample_type": "reference",
                        "image_url": "/static/placeholder_stgall.jpg",
                        "filename": "st_gall_sample.jpg"
                    },
                    {
                        "class_index": 1,
                        "class_name": "Hispanic",
                        "sample_type": "reference", 
                        "image_url": "/static/placeholder_hispanic.jpg",
                        "filename": "hispanic_sample.jpg"
                    },
                    {
                        "class_index": 2,
                        "class_name": "Beneventan",
                        "sample_type": "reference",
                        "image_url": "/static/placeholder_beneventan.jpg", 
                        "filename": "beneventan_sample.jpg"
                    },
                    {
                        "class_index": 3,
                        "class_name": "Square",
                        "sample_type": "reference",
                        "image_url": "/static/placeholder_square.jpg",
                        "filename": "square_sample.jpg"
                    }
                ],
                "current_probabilities": [
                    results["confidence_scores"].get("St. Gall", 0),
                    results["confidence_scores"].get("Hispanic", 0),
                    results["confidence_scores"].get("Beneventan", 0),
                    results["confidence_scores"].get("Square", 0)
                ]
            })
            
            # Store session data
            active_sessions[session_id] = {
                "initial_results": results,
                "file_path": str(file_path),
                "query_image_url": query_image_url,
                "max_iterations": max_iterations,
                "current_iteration": 0,
                "model_used": current_model_info.copy()
            }
            
        else:
            # No disambiguation needed
            response.update({
                "status": "complete",
                "final_result": {
                    "final_class_name": results["class_name"],
                    "final_confidence": results["confidence"],
                    "iterations_completed": 0
                }
            })
        
        return response
        
    except Exception as e:
        print(f"❌ Classification error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Classification failed: {e}")

# Disambiguation Endpoints
@app.post("/disambiguate/{session_id}/feedback")
async def submit_disambiguation_feedback(
    session_id: str,
    selected_class: int = 0
):
    """Submit disambiguation feedback and continue the process."""
    if not DISAMBIGUATION_AVAILABLE:
        raise HTTPException(status_code=503, detail="Disambiguation not available")
    
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found")
    
    session_data = active_sessions[session_id]
    
    # Increment iteration
    session_data["current_iteration"] += 1
    current_iteration = session_data["current_iteration"]
    max_iterations = session_data["max_iterations"]
    
    # In a real system, this would update probabilities based on user feedback
    # For demo purposes, we'll simulate this with random adjustments
    
    # Get initial probabilities
    initial_results = session_data["initial_results"]
    probabilities = [
        initial_results["confidence_scores"].get("St. Gall", 0.25),
        initial_results["confidence_scores"].get("Hispanic", 0.25),
        initial_results["confidence_scores"].get("Beneventan", 0.25),
        initial_results["confidence_scores"].get("Square", 0.25)
    ]
    
    # Adjust probabilities based on selected class
    # This is a simplified simulation
    adjusted_probabilities = probabilities.copy()
    
    # Boost selected class
    boost_factor = 0.15  # 15% boost per iteration
    adjusted_probabilities[selected_class] += boost_factor
    
    # Normalize
    total = sum(adjusted_probabilities)
    adjusted_probabilities = [p/total for p in adjusted_probabilities]
    
    # Check if we've reached max iterations
    if current_iteration >= max_iterations:
        # Determine final class
        final_class_index = adjusted_probabilities.index(max(adjusted_probabilities))
        final_class_name = ["St. Gall", "Hispanic", "Beneventan", "Square"][final_class_index]
        final_confidence = adjusted_probabilities[final_class_index]
        
        # Return final result
        return {
            "status": "complete",
            "session_id": session_id,
            "final_result": {
                "final_class_name": final_class_name,
                "final_confidence": final_confidence,
                "iterations_completed": current_iteration
            },
            "current_probabilities": adjusted_probabilities
        }
    
    # Continue disambiguation
    return {
        "status": "disambiguating",
        "session_id": session_id,
        "current_iteration": current_iteration,
        "max_iterations": max_iterations,
        "reference_images": [
            {
                "class_index": 0,
                "class_name": "St. Gall",
                "sample_type": "reference",
                "image_url": "/static/placeholder_stgall.jpg",
                "filename": "st_gall_sample.jpg"
            },
            {
                "class_index": 1,
                "class_name": "Hispanic",
                "sample_type": "reference", 
                "image_url": "/static/placeholder_hispanic.jpg",
                "filename": "hispanic_sample.jpg"
            },
            {
                "class_index": 2,
                "class_name": "Beneventan",
                "sample_type": "reference",
                "image_url": "/static/placeholder_beneventan.jpg", 
                "filename": "beneventan_sample.jpg"
            },
            {
                "class_index": 3,
                "class_name": "Square",
                "sample_type": "reference",
                "image_url": "/static/placeholder_square.jpg",
                "filename": "square_sample.jpg"
            }
        ],
        "current_probabilities": adjusted_probabilities
    }

@app.get("/debug/imports")
async def debug_imports():
    """Debug endpoint to check import status and file structure."""
    return {
        "classifier_available": CLASSIFIER_AVAILABLE,
        "disambiguation_available": DISAMBIGUATION_AVAILABLE,
        "classifier_dir_exists": CLASSIFIER_DIR.exists(),
        "script_dir": str(SCRIPT_DIR),
        "classifier_dir": str(CLASSIFIER_DIR),
        "sys_path": sys.path,
        "python_version": sys.version,
        "current_model": current_model_info,
    }

# Include your beautiful interface from the previous artifact with the fixes for model loading status
@app.get("/interface")
async def serve_interface():
    """Serve the disambiguation interface."""
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>POSSUMM Disambiguation - McGill University Research</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: 'Georgia', 'Times New Roman', serif;
            background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
            min-height: 100vh;
            padding: 20px;
            color: #2c3e50;
        }

        .container {
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            box-shadow: 0 8px 32px rgba(0,0,0,0.12);
            overflow: hidden;
        }

        .header {
            background: linear-gradient(135deg, #dc3545 0%, #b02a37 100%);
            color: white;
            padding: 40px 30px;
            text-align: center;
            position: relative;
        }

        .header::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: #6c757d;
        }

        .header h1 {
            font-size: 2.8em;
            margin-bottom: 15px;
            font-weight: 300;
            letter-spacing: 1px;
        }

        .header p {
            font-size: 1.3em;
            opacity: 0.95;
            font-weight: 300;
        }

        .header .subtitle {
            font-size: 1em;
            margin-top: 10px;
            opacity: 0.8;
            font-style: italic;
        }

        .model-info {
            background: rgba(255, 255, 255, 0.1);
            padding: 15px;
            margin-top: 20px;
            border: 1px solid rgba(255, 255, 255, 0.2);
            font-size: 0.9em;
        }

        .model-info h4 {
            margin-bottom: 8px;
            opacity: 0.9;
        }
        
        .model-status {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            margin-left: 10px;
            font-size: 0.8em;
        }
        
        .status-loaded {
            background-color: #28a745;
            color: white;
        }
        
        .status-loading {
            background-color: #ffc107;
            color: #212529;
            animation: pulse 1.5s infinite;
        }
        
        .status-error {
            background-color: #dc3545;
            color: white;
        }
        
        .status-not-loaded {
            background-color: #6c757d;
            color: white;
        }
        
        @keyframes pulse {
            0% { opacity: 0.6; }
            50% { opacity: 1; }
            100% { opacity: 0.6; }
        }

        .main-content {
            padding: 50px 40px;
        }

        .upload-section {
            text-align: center;
            margin-bottom: 50px;
        }

        .section-title {
            font-size: 1.8em;
            color: #2c3e50;
            margin-bottom: 30px;
            font-weight: 400;
            text-transform: uppercase;
            letter-spacing: 2px;
            position: relative;
        }

        .section-title::after {
            content: '';
            position: absolute;
            bottom: -10px;
            left: 50%;
            transform: translateX(-50%);
            width: 100px;
            height: 2px;
            background: linear-gradient(135deg, #dc3545 0%, #b02a37 100%);
        }

        .upload-area {
            border: 3px dashed #ced4da;
            border-radius: 15px;
            padding: 50px 20px;
            max-width: 800px;
            margin: 0 auto;
            background: #f8f9fa;
            transition: all 0.3s ease;
            position: relative;
        }

        .upload-area:hover, .upload-area.dragover {
            border-color: #dc3545;
            background: #fff;
            transform: translateY(-5px);
            box-shadow: 0 12px 30px rgba(0,0,0,0.1);
        }

        .upload-icon {
            font-size: 4em;
            margin-bottom: 20px;
            color: #6c757d;
        }

        .upload-text {
            font-size: 1.3em;
            color: #6c757d;
            margin-bottom: 30px;
        }

        .file-input {
            display: none;
        }

        .upload-btn {
            background: #dc3545;
            color: white;
            border: none;
            padding: 15px 40px;
            font-size: 1.1em;
            cursor: pointer;
            border-radius: 5px;
            transition: all 0.3s ease;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 500;
        }

        .upload-btn:hover {
            background: #c82333;
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(220, 53, 69, 0.3);
        }

        .progress-section {
            display: none;
            text-align: center;
            padding: 30px;
            margin-bottom: 30px;
        }

        .progress-bar {
            height: 15px;
            background: #e9ecef;
            border-radius: 10px;
            margin-bottom: 15px;
            overflow: hidden;
        }

        .progress-fill {
            height: 100%;
            width: 0%;
            background: linear-gradient(135deg, #dc3545 0%, #b02a37 100%);
            border-radius: 10px;
            transition: width 0.3s ease;
        }

        .status-text {
            font-size: 1.1em;
            color: #6c757d;
        }

        .results-section {
            display: none;
        }

        .initial-result {
            text-align: center;
            padding: 30px;
            margin-bottom: 30px;
            border-radius: 10px;
            background: #f8f9fa;
            box-shadow: 0 5px 15px rgba(0,0,0,0.05);
        }

        .prediction {
            font-size: 2.2em;
            font-weight: 400;
            margin-bottom: 10px;
            color: #2c3e50;
        }

        .confidence {
            font-size: 1.3em;
            color: #6c757d;
        }

        .query-image-section {
            text-align: center;
            margin-bottom: 30px;
        }

        .query-image-section h4 {
            font-size: 1.3em;
            margin-bottom: 15px;
            color: #2c3e50;
            font-weight: 400;
        }

        .query-image {
            max-width: 100%;
            height: auto;
            border-radius: 10px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        }

        .confidence-display {
            display: none;
            margin: 40px auto;
            padding: 20px;
            border-radius: 10px;
            background: #f8f9fa;
            box-shadow: 0 5px 15px rgba(0,0,0,0.05);
            max-width: 800px;
        }

        .confidence-header {
            font-size: 1.5em;
            margin-bottom: 20px;
            color: #2c3e50;
            text-align: center;
            font-weight: 400;
        }

        .confidence-bar-container {
            margin-bottom: 20px;
            display: flex;
            align-items: center;
        }

        .confidence-label {
            width: 120px;
            font-weight: 500;
            font-size: 1.1em;
            color: #2c3e50;
            text-align: right;
            margin-right: 15px;
        }

        .top-prediction {
            font-weight: 700;
            color: #212529;
        }

        .confidence-bar-track {
            flex-grow: 1;
            height: 25px;
            background: #e9ecef;
            border-radius: 15px;
            position: relative;
            overflow: hidden;
        }

        .confidence-bar-fill {
            height: 100%;
            background: #6c757d;
            border-radius: 15px;
            position: relative;
            transition: width 0.8s ease;
        }

        .confidence-bar-fill.leading {
            background: linear-gradient(135deg, #dc3545 0%, #b02a37 100%);
        }

        .confidence-value {
            position: absolute;
            right: 10px;
            top: 50%;
            transform: translateY(-50%);
            color: white;
            font-weight: 500;
            font-size: 0.9em;
            text-shadow: 1px 1px 1px rgba(0,0,0,0.3);
        }

        .confidence-change {
            margin-left: 10px;
            font-size: 0.85em;
            font-weight: 500;
        }

        .increase {
            color: #28a745;
        }

        .decrease {
            color: #dc3545;
        }

        .no-change {
            color: #6c757d;
        }

        .disambiguation-section {
            display: none;
            margin: 40px auto;
            padding: 30px;
            border-radius: 10px;
            background: #fff;
            box-shadow: 0 8px 30px rgba(0,0,0,0.1);
        }

        .disambiguation-header {
            text-align: center;
            margin-bottom: 30px;
        }

        .disambiguation-header h3 {
            font-size: 2em;
            color: #2c3e50;
            font-weight: 400;
            margin-bottom: 15px;
        }

        .iteration-info {
            margin-bottom: 20px;
        }

        .iteration-info h4 {
            font-size: 1.3em;
            color: #2c3e50;
            font-weight: 400;
            margin-bottom: 8px;
        }

        .iteration-info p {
            font-size: 1.1em;
            color: #6c757d;
        }

        .comparison-layout {
            display: flex;
            flex-wrap: wrap;
            gap: 30px;
            margin-bottom: 30px;
        }

        .query-image-section {
            flex: 1;
            min-width: 300px;
        }

        .reference-section {
            flex: 1;
            min-width: 300px;
        }

        .image-viewer-container {
            width: 100%;
            overflow: hidden;
            position: relative;
            border-radius: 10px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.15);
            margin-bottom: 15px;
        }

        .zoom-controls {
            display: flex;
            justify-content: center;
            margin-top: 10px;
            gap: 10px;
        }

        .zoom-btn {
            background: #dc3545;
            color: white;
            border: none;
            width: 40px;
            height: 40px;
            border-radius: 50%;
            font-size: 1.2em;
            cursor: pointer;
            transition: all 0.2s ease;
        }

        .zoom-btn:hover {
            background: #c82333;
            transform: translateY(-2px);
        }

        .zoom-level {
            display: inline-block;
            padding: 10px 15px;
            background: #f8f9fa;
            border-radius: 20px;
            color: #6c757d;
            font-weight: 500;
        }

        .reference-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 30px;
            margin-top: 30px;
        }

        .reference-card {
            border-radius: 10px;
            overflow: hidden;
            background: white;
            box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            padding: 15px;
            transition: all 0.3s ease;
            cursor: pointer;
            border: 3px solid transparent;
            position: relative;
            text-align: center;
        }

        .reference-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 12px 30px rgba(0,0,0,0.15);
        }

        .reference-card.selected {
            border-color: #dc3545;
            box-shadow: 0 12px 30px rgba(220, 53, 69, 0.2);
        }

        .reference-image {
            width: 100%;
            height: 180px;
            object-fit: contain;
            margin-bottom: 15px;
            border-radius: 5px;
        }

        .reference-label {
            font-size: 1.1em;
            color: #2c3e50;
            margin-bottom: 10px;
            font-weight: 500;
        }
        
.reference-type {
            font-size: 0.95em;
            color: #6c757d;
            background: #f8f9fa;
            padding: 8px 15px;
            display: inline-block;
            border: 1px solid #dee2e6;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            font-weight: 500;
        }

        .final-result {
            display: none;
            background: linear-gradient(135deg, #28a745 0%, #20754a 100%);
            color: white;
            padding: 50px;
            text-align: center;
            margin-top: 40px;
            border-radius: 10px;
        }

        .final-result h3 {
            font-size: 2.5em;
            margin-bottom: 20px;
            font-weight: 300;
            text-transform: uppercase;
            letter-spacing: 2px;
        }

        .final-prediction {
            font-size: 2.8em;
            font-weight: 400;
            margin-bottom: 20px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .confidence-change {
            font-size: 1.3em;
            margin-bottom: 25px;
            font-weight: 300;
            text-align: center;
        }

        .iteration-summary {
            font-size: 1.1em;
            opacity: 0.9;
            font-weight: 300;
        }

        .final-result-image {
            max-width: 600px;
            max-height: 400px;
            object-fit: contain;
            margin: 30px auto 0;
            display: block;
            border: 3px solid white;
        }

        .btn-secondary {
            background: #6c757d;
            color: white;
            border: none;
            padding: 15px 30px;
            font-size: 1em;
            cursor: pointer;
            transition: all 0.3s ease;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 500;
        }

        .btn-secondary:hover {
            background: #5a6268;
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(108, 117, 125, 0.3);
        }

        .error {
            background: #f8d7da;
            color: #721c24;
            padding: 20px;
            margin-bottom: 30px;
            border: 1px solid #f5c6cb;
            text-align: center;
            display: none;
        }

        .loading {
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid #f3f3f3;
            border-top: 3px solid #dc3545;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin-left: 10px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>POSSUMM Disambiguation System</h1>
            <p>Paleographic Old Styles Spectrographic Universal Manuscript Mapping</p>
            <div class="subtitle">McGill University - Advanced Character Recognition</div>
            <div class="model-info" id="modelInfo">
                <h4>Current Model</h4>
                <div id="modelName">
                    Loading model status... <div class="loading"></div>
                </div>
            </div>
        </div>

        <div class="main-content">
            <!-- Upload Section -->
            <div class="upload-section" id="uploadSection">
                <h2 class="section-title">Upload Manuscript Image</h2>
                <div class="upload-area" id="uploadArea">
                    <div class="upload-icon">📄</div>
                    <div class="upload-text">
                        Drop your manuscript image here or click to browse
                    </div>
                    <input type="file" id="fileInput" class="file-input" accept="image/*">
                    <button class="upload-btn" onclick="document.getElementById('fileInput').click()">
                        Select Image
                    </button>
                </div>
                <div id="uploadError" class="error"></div>
            </div>

            <!-- Progress Section -->
            <div class="progress-section" id="progressSection" style="display:none;">
                <h2 class="section-title">Processing</h2>
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill"></div>
                </div>
                <div class="status-text" id="statusText">Initializing classification...</div>
            </div>

            <!-- Results Section -->
            <div class="results-section" id="resultsSection" style="display:none;">
                <!-- Initial Classification Result -->
                <div class="initial-result" id="initialResult">
                    <h2 class="section-title">Initial Classification</h2>
                    <div class="prediction" id="initialPrediction">-</div>
                    <div class="confidence" id="initialConfidence">-</div>
                </div>

                <!-- Query Image Display -->
                <div class="query-image-section" id="queryImageSectionSingle" style="display: none;">
                    <h4>Uploaded Image</h4>
                    <img id="queryImageSingle" class="query-image" alt="Query Image">
                </div>

                <!-- Live Confidence Display -->
                <div class="confidence-display" id="confidenceDisplay" style="display: none;">
                    <div class="confidence-header">📊 Live Classification Confidence</div>
                    <div class="confidence-bars" id="confidenceBars">
                    </div>
                </div>

                <!-- Disambiguation Section -->
                <div class="disambiguation-section" id="disambiguationSection" style="display: none;">
                    <div class="disambiguation-header">
                        <h3>Interactive Disambiguation</h3>
                        <div class="iteration-info" id="iterationInfo">
                            <h4>Select the most similar reference image</h4>
                        </div>
                    </div>
                    
                    <!-- Side-by-side comparison layout -->
                    <div class="comparison-layout">
                        <!-- Query Image Display (Left side) -->
                        <div class="query-image-section" id="queryImageSection" style="display: none;">
                            <h4>Your Manuscript Image</h4>
                            <div class="image-viewer-container" id="imageViewerContainer">
                                <img id="queryImage" class="query-image" alt="Query Image">
                            </div>
                            <div class="zoom-controls">
                                <button class="zoom-btn" id="zoomOutBtn" title="Zoom Out">−</button>
                                <div class="zoom-level" id="zoomLevel">100%</div>
                                <button class="zoom-btn" id="zoomInBtn" title="Zoom In">+</button>
                            </div>
                        </div>
                        
                        <!-- Reference Images (Right side) -->
                        <div class="reference-section">
                            <h4>Reference Images</h4>
                            <p>Click the manuscript style that most closely matches your image:</p>
                            <div class="reference-grid" id="referenceGrid">
                                <!-- Reference cards will be added here dynamically -->
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- Final Result -->
                <div class="final-result" id="finalResult">
                    <h3>Final Classification</h3>
                    <div class="final-prediction" id="finalPrediction"></div>
                    <div class="confidence-change" id="confidenceChange"></div>
                    <div class="iteration-summary" id="iterationSummary"></div>
                    <img id="finalResultImage" class="final-result-image" alt="Classified Image">
                    <button class="btn-secondary" onclick="startNewClassification()">
                        Classify Another Image
                    </button>
                </div>
            </div>
        </div>
    </div>

    <script>
        // Global state variables
        let currentSession = null;
        let uploadedFile = null;
        let currentIteration = 0;
        let previousConfidences = null;
        let queryImageUrl = null;
        let modelCheckInterval = null;
        
        // Class information
        const CLASS_INFO = [
            { name: 'St. Gall', className: 'stgall' },
            { name: 'Hispanic', className: 'hispanic' },
            { name: 'Beneventan', className: 'beneventan' },
            { name: 'Square', className: 'square' }
        ];
        
        // Image viewer for zoom functionality
        const imageViewer = {
            scale: 1.0,
            minScale: 0.5,
            maxScale: 3.0,
            
            zoomIn: function() {
                if (this.scale < this.maxScale) {
                    this.scale += 0.1;
                    this.updateView();
                }
            },
            
            zoomOut: function() {
                if (this.scale > this.minScale) {
                    this.scale -= 0.1;
                    this.updateView();
                }
            },
            
            updateView: function() {
                const img = document.getElementById('queryImage');
                img.style.transform = `scale(${this.scale})`;
                
                // Update zoom level display
                const zoomLevelEl = document.getElementById('zoomLevel');
                zoomLevelEl.textContent = `${Math.round(this.scale * 100)}%`;
            }
        };
        
        // Initialize on page load
        document.addEventListener('DOMContentLoaded', function() {
            // Set up zoom controls
            document.getElementById('zoomInBtn').addEventListener('click', () => imageViewer.zoomIn());
            document.getElementById('zoomOutBtn').addEventListener('click', () => imageViewer.zoomOut());
            
            // Start model status checking
            loadModelStatus();
            startModelStatusInterval();
        });

        // Model status checking
        function loadModelStatus() {
            fetch('/model/status')
                .then(response => response.json())
                .then(data => {
                    updateModelInfo(data.current_model);
                })
                .catch(error => {
                    console.error('Error fetching model status:', error);
                    document.getElementById('modelName').innerHTML = 
                        '<span class="model-status status-error">Error</span> Failed to get model status';
                });
        }

        function startModelStatusInterval() {
            // Clear existing interval if any
            if (modelCheckInterval) {
                clearInterval(modelCheckInterval);
            }
            
            // Check model status every 2 seconds if not loaded yet
            modelCheckInterval = setInterval(() => {
                fetch('/model/status')
                    .then(response => response.json())
                    .then(data => {
                        updateModelInfo(data.current_model);
                        
                        // If model is loaded or in error state, stop checking
                        if (data.current_model.status === 'loaded' || data.current_model.status === 'error') {
                            clearInterval(modelCheckInterval);
                            modelCheckInterval = null;
                        }
                    })
                    .catch(error => {
                        console.error('Error fetching model status:', error);
                    });
            }, 2000);
        }

        function updateModelInfo(modelData) {
            const modelNameEl = document.getElementById('modelName');
            
            // Create status badge based on model status
            let statusBadge = '';
            switch(modelData.status) {
                case 'loaded':
                    statusBadge = '<span class="model-status status-loaded">Ready</span>';
                    break;
                case 'loading':
                    statusBadge = '<span class="model-status status-loading">Loading</span>';
                    break;
                case 'error':
                    statusBadge = '<span class="model-status status-error">Error</span>';
                    break;
                default:
                    statusBadge = '<span class="model-status status-not-loaded">Not Loaded</span>';
            }
            
            // Display model name and status
            modelNameEl.innerHTML = `${statusBadge} ${modelData.name}`;
            
            // Update upload section based on model status
            const uploadSection = document.getElementById('uploadSection');
            const uploadError = document.getElementById('uploadError');
            
            if (modelData.status === 'error') {
                uploadError.textContent = `Model error: ${modelData.error || 'Unknown error loading model'}`;
                uploadError.style.display = 'block';
                uploadSection.style.opacity = '0.6';
                document.getElementById('fileInput').disabled = true;
            } else if (modelData.status === 'loading') {
                uploadError.textContent = 'Model is still loading. Please wait...';
                uploadError.style.display = 'block';
                uploadSection.style.opacity = '0.6';
                document.getElementById('fileInput').disabled = true;
            } else if (modelData.status === 'not_loaded') {
                uploadError.textContent = 'No model loaded. Please wait for a model to be loaded.';
                uploadError.style.display = 'block';
                uploadSection.style.opacity = '0.6';
                document.getElementById('fileInput').disabled = true;
            } else {
                // Model loaded successfully
                uploadError.style.display = 'none';
                uploadSection.style.opacity = '1';
                document.getElementById('fileInput').disabled = false;
            }
        }

        // File upload handling
        document.getElementById('fileInput').addEventListener('change', handleFileSelect);
        document.getElementById('uploadArea').addEventListener('click', () => {
            document.getElementById('fileInput').click();
        });

        // Drag and drop functionality
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
            document.getElementById('uploadArea').addEventListener(eventName, preventDefaults, false);
        });

        function preventDefaults(e) {
            e.preventDefault();
            e.stopPropagation();
        }

        ['dragenter', 'dragover'].forEach(eventName => {
            document.getElementById('uploadArea').addEventListener(eventName, highlight, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            document.getElementById('uploadArea').addEventListener(eventName, unhighlight, false);
        });

        function highlight(e) {
            document.getElementById('uploadArea').classList.add('dragover');
        }

        function unhighlight(e) {
            document.getElementById('uploadArea').classList.remove('dragover');
        }

        document.getElementById('uploadArea').addEventListener('drop', handleDrop, false);

        function handleDrop(e) {
            const dt = e.dataTransfer;
            const files = dt.files;
            handleFiles(files);
        }

        function handleFileSelect(e) {
            const files = e.target.files;
            handleFiles(files);
        }

        function handleFiles(files) {
            if (files.length > 0) {
                uploadedFile = files[0];
                startClassification();
            }
        }

        async function startClassification() {
            // Hide any previous error messages
            document.getElementById('uploadError').style.display = 'none';
            
            // Check if model is loaded and ready
            const response = await fetch('/model/status');
            const modelStatus = await response.json();
            
            if (modelStatus.current_model.status !== 'loaded') {
                showError('Model is not ready. Please wait for the model to load.');
                return;
            }
            
            // Show processing UI
            hideSection('uploadSection');
            showSection('progressSection');
            updateProgress(10, 'Preparing upload...');
            
            try {
                // Check if file is an image
                if (!uploadedFile.type.startsWith('image/')) {
                    throw new Error('Please select an image file');
                }
                
                // Create form data and append file
                const formData = new FormData();
                formData.append('file', uploadedFile);
                
                // Add parameters
                formData.append('always_disambiguate', 'true');
                formData.append('confidence_threshold', '0.65');
                formData.append('max_iterations', '4');
                
                updateProgress(30, 'Uploading image...');
                
                // Post to API
                const response = await fetch('/classify', {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    const errorText = await response.text();
                    throw new Error(`Upload failed: ${response.status} - ${errorText}`);
                }

                const result = await response.json();
                console.log('Classification result:', result);
                updateProgress(60, 'Processing results...');

                // Store session info
                currentSession = {
                    sessionId: result.session_id,
                    maxIterations: result.max_iterations || 4,
                    queryImageUrl: result.query_image_url
                };
                queryImageUrl = result.query_image_url;

                updateProgress(80, 'Loading interface...');

                // Show initial results
                showInitialResults(result);

                if (result.status === 'disambiguating') {
                    // Start disambiguation
                    await showDisambiguation(result);
                } else {
                    // Classification complete
                    showFinalResult(result.final_result);
                }

                updateProgress(100, 'Complete!');
                
                // Hide progress after a moment
                setTimeout(() => {
                    hideSection('progressSection');
                }, 1000);

            } catch (error) {
                console.error('Upload error:', error);
                showError(`Upload failed: ${error.message}`);
                hideSection('progressSection');
                showSection('uploadSection');
            }
        }

        function showInitialResults(result) {
            const initial = result.initial_prediction;
            
            document.getElementById('initialPrediction').textContent = initial.display_name;
            document.getElementById('initialConfidence').textContent = 
                `Confidence: ${(initial.confidence * 100).toFixed(1)}%`;

            // Initialize confidence tracking with initial values
            const initialConfidences = [
                initial.confidence_scores['St. Gall'] || 0,
                initial.confidence_scores['Hispanic'] || 0,
                initial.confidence_scores['Beneventan'] || 0,
                initial.confidence_scores['Square'] || 0
            ];
            previousConfidences = initialConfidences;
            
            showSection('resultsSection');
            
            // Show query image in single view
            if (queryImageUrl) {
                document.getElementById('queryImageSingle').src = queryImageUrl;
                showSection('queryImageSectionSingle');
            }
            
            // Update confidence bars
            updateConfidenceDisplay(result.current_probabilities || initialConfidences);
            showSection('confidenceDisplay');
        }

        async function showDisambiguation(result) {
            // Show side-by-side comparison layout
            showSection('disambiguationSection');
            
            // Show query image in the disambiguation section
            if (queryImageUrl) {
                document.getElementById('queryImage').src = queryImageUrl;
                showSection('queryImageSection');
            }
            
            // Display reference images
            displayReferenceImages(result.reference_images);
            
            // Update iteration info
            document.getElementById('iterationInfo').innerHTML = 
                `<h4>Iteration ${currentIteration + 1} of ${result.max_iterations}</h4>
                 <p>Select the reference image that most closely matches your uploaded image</p>`;
        }

        function displayReferenceImages(referenceImages) {
            const grid = document.getElementById('referenceGrid');
            grid.innerHTML = '';
            
            for (const ref of referenceImages) {
                const card = document.createElement('div');
                card.className = 'reference-card';
                
                // Create image
                const img = document.createElement('img');
                img.className = 'reference-image';
                img.alt = ref.class_name;
                img.src = ref.image_url;
                console.log('Loading image:', ref.image_url);
                
                // Handle image load errors
                img.onerror = function() {
                    console.error('Failed to load image:', ref.image_url);
                    this.style.display = 'none';
                    const placeholder = document.createElement('div');
                    placeholder.className = 'image-placeholder';
                    placeholder.style.cssText = `
                        width: 100%;
                        height: 180px;
                        background: #f0f0f0;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        border-radius: 10px;
                        color: #666;
                        font-size: 14px;
                        text-align: center;
                        margin-bottom: 15px;
                    `;
                    placeholder.textContent = `${ref.class_name}\nImage not available`;
                    this.parentNode.insertBefore(placeholder, this);
                };

                img.onload = function() {
                    console.log('Successfully loaded image:', ref.image_url);
                };

                // Create label
                const label = document.createElement('div');
                label.className = 'reference-label';
                label.textContent = `${ref.class_index}: ${ref.class_name}`;

                // Create type badge
                const type = document.createElement('div');
                type.className = 'reference-type';
                type.textContent = `${ref.sample_type} sample`;

                // Create filename info
                const filename = document.createElement('div');
                filename.style.cssText = 'font-size: 0.8em; color: #999; margin-top: 5px; word-break: break-all;';
                filename.textContent = ref.filename;

                // Add click handler
                card.addEventListener('click', () => selectReferenceImage(ref.class_index, card));

                // Add keyboard support
                card.setAttribute('tabindex', '0');
                card.addEventListener('keydown', (e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        selectReferenceImage(ref.class_index, card);
                    }
                });

                // Assemble card
                card.appendChild(img);
                card.appendChild(label);
                card.appendChild(type);
                card.appendChild(filename);

                grid.appendChild(card);
            }

            console.log(`Displayed ${referenceImages.length} reference images`);
        }

        function updateConfidenceDisplay(currentConfidences) {
            const barsContainer = document.getElementById('confidenceBars');
            barsContainer.innerHTML = '';
            
            // Find the leading class
            const maxConfidence = Math.max(...currentConfidences);
            const leadingClassIndex = currentConfidences.indexOf(maxConfidence);
            
            // Create confidence bars for each class
            for (let i = 0; i < currentConfidences.length; i++) {
                const confidence = currentConfidences[i];
                const classInfo = CLASS_INFO[i];
                const percentage = (confidence * 100).toFixed(1);
                const isTop = i === leadingClassIndex;
                
                // Calculate change from previous iteration
                let changeText = '';
                let changeClass = 'no-change';
                
                if (previousConfidences) {
                    const prevConfidence = previousConfidences[i];
                    const change = (confidence - prevConfidence) * 100;
                    
                    if (Math.abs(change) > 0.1) {
                        changeText = `${change > 0 ? '+' : ''}${change.toFixed(1)}%`;
                        changeClass = change > 0 ? 'increase' : 'decrease';
                    }
                }
                
                // Create bar container
                const barContainer = document.createElement('div');
                barContainer.className = 'confidence-bar-container';
                
                // Create label
                const label = document.createElement('div');
                label.className = isTop ? 'confidence-label top-prediction' : 'confidence-label';
                label.textContent = classInfo.name;
                
                // Create track
                const track = document.createElement('div');
                track.className = 'confidence-bar-track';
                
                // Create fill
                const fill = document.createElement('div');
                fill.className = isTop ? 'confidence-bar-fill leading' : 'confidence-bar-fill';
                fill.style.width = percentage + '%';
                
                // Create value
                const value = document.createElement('div');
                value.className = 'confidence-value';
                value.textContent = percentage + '%';
                
                // Assemble
                fill.appendChild(value);
                track.appendChild(fill);
                
                barContainer.appendChild(label);
                barContainer.appendChild(track);
                
                // Add change indicator if available
                if (changeText) {
                    const change = document.createElement('div');
                    change.className = `confidence-change ${changeClass}`;
                    change.textContent = changeText;
                    barContainer.appendChild(change);
                }
                
                barsContainer.appendChild(barContainer);
            }
            
            // Store current confidences for next comparison
            previousConfidences = [...currentConfidences];
            
            // Show confidence display
            showSection('confidenceDisplay');
        }

        async function selectReferenceImage(classIndex, selectedCard) {
            // Update UI to show selection
            const cards = document.querySelectorAll('.reference-card');
            cards.forEach(card => card.classList.remove('selected'));
            selectedCard.classList.add('selected');
            
            try {
                // Send feedback to server
                const response = await fetch(`/disambiguate/${currentSession.sessionId}/feedback?selected_class=${classIndex}`, {
                    method: 'POST'
                });
                
                if (!response.ok) {
                    throw new Error(`Failed to submit feedback: ${response.status}`);
                }
                
                const result = await response.json();
                currentIteration++;
                
                // Update confidence display with new probabilities
                if (result.current_probabilities) {
                    updateConfidenceDisplay(result.current_probabilities);
                }
                
                if (result.status === 'complete') {
                    // Process complete
                    hideSection('disambiguationSection');
                    showFinalResult(result.final_result);
                } else {
                    // Continue disambiguation
                    document.getElementById('iterationInfo').innerHTML = 
                        `<h4>Iteration ${currentIteration + 1} of ${currentSession.maxIterations}</h4>
                         <p>Select the reference image that most closely matches your uploaded image</p>`;
                }
                
            } catch (error) {
                console.error('Feedback error:', error);
                showError(`Failed to process feedback: ${error.message}`);
            }
        }

        function showFinalResult(finalResult) {
            hideSection('disambiguationSection');
            
            const finalDiv = document.getElementById('finalResult');
            const predictionEl = document.getElementById('finalPrediction');
            const changeEl = document.getElementById('confidenceChange');
            const summaryEl = document.getElementById('iterationSummary');
            const finalImageEl = document.getElementById('finalResultImage');
            
            // Set prediction text
            predictionEl.textContent = finalResult.final_class_name;
            
            // Show query image in result
            if (queryImageUrl) {
                finalImageEl.src = queryImageUrl;
                finalImageEl.style.display = 'block';
            } else {
                finalImageEl.style.display = 'none';
            }
            
            // Calculate confidence change
            const initialConfidence = document.getElementById('initialConfidence').textContent;
            const initialPercent = parseFloat(initialConfidence.match(/(\d+\.?\d*)%/)?.[1] || '0');
            const finalPercent = (finalResult.final_confidence * 100);
            const change = finalPercent - initialPercent;
            
            changeEl.textContent = `Final Confidence: ${finalPercent.toFixed(1)}% (${change >= 0 ? '+' : ''}${change.toFixed(1)}%)`;
            
            // Show iteration summary
            const iterations = currentIteration;
            summaryEl.textContent = `Classification completed in ${iterations} disambiguation iteration${iterations !== 1 ? 's' : ''}`;
            
            // Show final result
            finalDiv.style.display = 'block';
        }

        function startNewClassification() {
            // Reset everything
            currentSession = null;
            uploadedFile = null;
            currentIteration = 0;
            previousConfidences = null;
            queryImageUrl = null;
            
            document.getElementById('fileInput').value = '';
            
            // Hide all sections
            hideSection('resultsSection');
            hideSection('progressSection');
            hideSection('queryImageSectionSingle');
            hideSection('queryImageSection');
            hideSection('disambiguationSection');
            hideSection('confidenceDisplay');
            
            // Reset final result
            document.getElementById('finalResult').style.display = 'none';
            
            // Show upload section
            showSection('uploadSection');
        }

        function showSection(sectionId) {
            document.getElementById(sectionId).style.display = 'block';
        }

        function hideSection(sectionId) {
            document.getElementById(sectionId).style.display = 'none';
        }

        function updateProgress(percent, text) {
            document.getElementById('progressFill').style.width = percent + '%';
            document.getElementById('statusText').textContent = text;
        }

        function showError(message) {
            const errorEl = document.getElementById('uploadError');
            errorEl.textContent = message;
            errorEl.style.display = 'block';
        }
    </script>
</body>
</html>
    """
    
    from fastapi.responses import HTMLResponse
    return HTMLResponse(content=html_content)

@app.get("/")
async def root():
    """Root endpoint - redirect to interface."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/interface")

if __name__ == "__main__":
    import uvicorn
    import numpy as np
    
    # Get args for port
    import sys
    args = parser.parse_args() if len(sys.argv) > 1 else argparse.Namespace(test=False, model=None, port=8000)
    
    # Run the server
    uvicorn.run(
        "disambiguation_api:app",
        host="0.0.0.0",
        port=args.port,
        reload=True,
        log_level="info"
    )
