"""
Complete API pipeline for POSSUMM classification with disambiguation.
Handles: Upload → Classify → Disambiguate → Final Result
WITH DYNAMIC MODEL LOADING AND MANAGEMENT!
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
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

# Add classifier directory to path
SCRIPT_DIR = Path(__file__).parent
CLASSIFIER_DIR = SCRIPT_DIR / "classifier"
sys.path.insert(0, str(CLASSIFIER_DIR))

# Import your trained model system
try:
    # Try multiple import paths to find your ModernizedClassifier
    try:
        from classification import ModernizedClassifier
        print("✅ Successfully imported from classification package")
    except ImportError:
        try:
            from classification.modernized_classifier import ModernizedClassifier
            print("✅ Successfully imported from classification.modernized_classifier")
        except ImportError:
            try:
                from modernized_classifier import ModernizedClassifier
                print("✅ Successfully imported from modernized_classifier")
            except ImportError:
                # Try the direct approach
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
    "path": DEFAULT_MODEL_PATH,
    "name": "model_fold1_20250619_201514_final.weights.h5",
    "loaded_at": None,
    "status": "not_loaded"
}

current_classifier = None

# Pydantic models for API
class ClassificationRequest(BaseModel):
    always_disambiguate: bool = True
    confidence_threshold: float = 0.65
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

def load_classifier(model_path: str = None, force_reload: bool = False):
    """
    Load or reload the classifier with specified model.
    """
    global current_classifier, current_model_info
    
    if model_path is None:
        model_path = current_model_info["path"]
    
    # Check if we need to reload
    if (not force_reload and 
        current_classifier is not None and 
        current_model_info["path"] == model_path and 
        current_model_info["status"] == "loaded"):
        print(f"✅ Classifier already loaded with {model_path}")
        return current_classifier
    
    try:
        print(f"🔄 Loading classifier with model: {model_path}")
        
        # Check if model file exists
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Try to use the ModernizedClassifier first
        try:
            print("Trying ModernizedClassifier...")
            new_classifier = ModernizedClassifier(
                model_path=model_path,
                use_features=True,
                confidence_threshold=0.65,
                disambiguation_enabled=False
            )
            print("✅ ModernizedClassifier loaded successfully")
        except Exception as e:
            print(f"ModernizedClassifier failed: {e}")
            print("Trying SimpleClassifier...")
            
            # Import and use SimpleClassifier as fallback
            sys.path.insert(0, str(SCRIPT_DIR))
            from quick_classifier_fix import SimpleClassifier
            
            new_classifier = SimpleClassifier(
                model_path=model_path,
                use_features=True
            )
            print("✅ SimpleClassifier loaded successfully")
        
        # Update global state
        current_classifier = new_classifier
        current_model_info.update({
            "path": model_path,
            "name": os.path.basename(model_path),
            "loaded_at": datetime.now().isoformat(),
            "status": "loaded"
        })
        
        print(f"✅ Successfully loaded model: {current_model_info['name']}")
        return current_classifier
        
    except Exception as e:
        print(f"❌ Failed to load model {model_path}: {e}")
        current_model_info.update({
            "status": "error",
            "error": str(e)
        })
        raise HTTPException(status_code=500, detail=f"Failed to load model: {e}")

@app.on_event("startup")
async def startup_event():
    """Initialize the default model on startup."""
    print(f"🚀 Starting POSSUMM Disambiguation API")
    print(f"📂 Default model: {DEFAULT_MODEL_PATH}")
    
    try:
        load_classifier(DEFAULT_MODEL_PATH)
        print("✅ Startup complete - ready to classify!")
    except Exception as e:
        print(f"⚠️ Could not load default model on startup: {e}")
        print("💡 You can set a different model using the /model/change endpoint")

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
        
        # Load new model
        load_classifier(request.model_path, force_reload=True)
        
        return {
            "message": "Model changed successfully",
            "previous_model": current_model_info["name"],
            "new_model": {
                "path": request.model_path,
                "name": request.model_name or os.path.basename(request.model_path),
                "loaded_at": current_model_info["loaded_at"]
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to change model: {e}")

@app.post("/model/reload")
async def reload_current_model():
    """Reload the current model (useful if model file was updated)."""
    try:
        load_classifier(force_reload=True)
        return {
            "message": "Model reloaded successfully",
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
        try:
            load_classifier()
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"No model loaded: {e}")
    
    try:
        # Generate session ID
        session_id = str(uuid.uuid4())
        
        # Save uploaded file
        file_path = UPLOAD_DIR / f"{session_id}_{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Load image
        img = Image.open(file_path).convert("RGB")
        
        print(f"🔍 Classifying image with model: {current_model_info['name']}")
        
        # Use the ModernizedClassifier which handles dual inputs correctly
        results = current_classifier.classify_image(
            img, 
            save_visualization=False,
            image_path=str(file_path)
        )
        
        # Create static URL for the uploaded image
        static_file_path = STATIC_DIR / f"{session_id}_{file.filename}"
        shutil.copy2(file_path, static_file_path)
        query_image_url = f"/static/{session_id}_{file.filename}"
        
        # Prepare response
        response = {
            "session_id": session_id,
            "query_image_url": query_image_url,
            "initial_prediction": {
                "class_name": results["class_name"],
                "display_name": results["display_name"],
                "class_index": results["class_index"],
                "confidence": results["confidence"],
                "confidence_scores": results["confidence_scores"]
            },
            "model_info": {
                "name": current_model_info["name"],
                "path": current_model_info["path"],
                "loaded_at": current_model_info["loaded_at"]
            },
            "max_iterations": max_iterations
        }
        
        # Check if disambiguation is needed
        needs_disambiguation = (
            always_disambiguate or 
            results["confidence"] < confidence_threshold
        )
        
        if needs_disambiguation and DISAMBIGUATION_AVAILABLE:
            # Start disambiguation process
            print(f"🔄 Starting disambiguation for session {session_id}")
            
            # Create disambiguation session (simplified for now)
            # You can integrate your full disambiguation system here
            
            response.update({
                "status": "disambiguating",
                "current_iteration": 0,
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

@app.get("/debug/imports")
async def debug_imports():
    """Debug endpoint to check import status and file structure."""
    debug_info = {
        "script_dir": str(SCRIPT_DIR),
        "classifier_dir": str(CLASSIFIER_DIR),
        "classifier_available": CLASSIFIER_AVAILABLE,
        "disambiguation_available": DISAMBIGUATION_AVAILABLE,
        "python_path": sys.path[:5],  # First 5 entries
        "current_working_dir": str(Path.cwd()),
        "files_in_script_dir": [],
        "files_in_classifier_dir": []
    }
    
    # Check what files exist
    try:
        if SCRIPT_DIR.exists():
            debug_info["files_in_script_dir"] = [f.name for f in SCRIPT_DIR.iterdir()]
    except Exception as e:
        debug_info["script_dir_error"] = str(e)
    
    try:
        if CLASSIFIER_DIR.exists():
            debug_info["files_in_classifier_dir"] = [f.name for f in CLASSIFIER_DIR.iterdir()]
    except Exception as e:
        debug_info["classifier_dir_error"] = str(e)
    
    return debug_info

@app.get("/health")
async def health_check():
    """Health check endpoint with model status."""
    return {
        "status": "healthy",
        "classifier_available": CLASSIFIER_AVAILABLE,
        "disambiguation_available": DISAMBIGUATION_AVAILABLE,
        "current_model": current_model_info,
        "active_sessions": len(active_sessions)
    }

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
            width: 80px;
            height: 2px;
            background: #dc3545;
        }

        .upload-area {
            border: 3px solid #dee2e6;
            padding: 80px 20px;
            transition: all 0.3s ease;
            cursor: pointer;
            background: #f8f9fa;
            position: relative;
        }

        .upload-area:hover {
            border-color: #dc3545;
            background: #fff5f5;
        }

        .upload-area.dragover {
            border-color: #dc3545;
            background: #ffebee;
            transform: scale(1.02);
        }

        .upload-icon {
            font-size: 4.5em;
            color: #6c757d;
            margin-bottom: 25px;
        }

        .upload-text {
            font-size: 1.3em;
            color: #495057;
            margin-bottom: 25px;
            font-weight: 300;
        }

        .file-input {
            display: none;
        }

        .upload-btn {
            background: linear-gradient(135deg, #dc3545 0%, #b02a37 100%);
            color: white;
            border: none;
            padding: 18px 40px;
            font-size: 1.1em;
            cursor: pointer;
            transition: all 0.3s ease;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 500;
        }

        .upload-btn:hover {
            background: linear-gradient(135deg, #b02a37 0%, #8b1e2b 100%);
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(220, 53, 69, 0.3);
        }

        .progress-section {
            display: none;
            margin-bottom: 50px;
        }

        .progress-bar {
            width: 100%;
            height: 12px;
            background: #e9ecef;
            overflow: hidden;
            margin-bottom: 25px;
        }

        .progress-fill {
            height: 100%;
            background: linear-gradient(90deg, #dc3545 0%, #b02a37 100%);
            width: 0%;
            transition: width 0.3s ease;
        }

        .status-text {
            text-align: center;
            font-size: 1.2em;
            color: #495057;
            font-weight: 300;
        }

        .results-section {
            display: none;
        }

        .initial-result {
            background: #f8f9fa;
            padding: 40px;
            margin-bottom: 40px;
            text-align: center;
            border: 1px solid #dee2e6;
        }

        .prediction {
            font-size: 2.2em;
            font-weight: 400;
            color: #2c3e50;
            margin-bottom: 15px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .confidence {
            font-size: 1.4em;
            color: #6c757d;
            margin-bottom: 25px;
            font-weight: 300;
        }

        .disambiguation-section {
            margin-top: 40px;
        }

        .comparison-layout {
            display: grid;
            grid-template-columns: 1fr 2fr;
            gap: 40px;
            margin-bottom: 40px;
        }

        .query-image-section {
            background: #fff3cd;
            border: 2px solid #ffc107;
            padding: 25px;
            text-align: center;
            position: sticky;
            top: 20px;
            height: fit-content;
        }

        .query-image-section h4 {
            color: #856404;
            margin-bottom: 20px;
            font-size: 1.4em;
            font-weight: 400;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .image-viewer-container {
            width: 100%;
            height: 400px;
            border: 2px solid #6c757d;
            background: #f8f9fa;
            position: relative;
            overflow: hidden;
            cursor: grab;
            margin: 0 auto 15px;
        }

        .image-viewer-container:active {
            cursor: grabbing;
        }

        .query-image {
            max-width: none;
            max-height: none;
            object-fit: contain;
            transition: transform 0.1s ease-out;
            position: absolute;
            top: 50%;
            left: 50%;
            transform-origin: center center;
        }

        .zoom-controls {
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 15px;
            margin-top: 15px;
            padding: 10px;
            background: rgba(255, 255, 255, 0.9);
            border: 1px solid #dee2e6;
        }

        .zoom-btn {
            background: #6c757d;
            color: white;
            border: none;
            width: 35px;
            height: 35px;
            cursor: pointer;
            font-size: 1.2em;
            font-weight: bold;
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .zoom-btn:hover {
            background: #5a6268;
        }

        .zoom-btn:active {
            transform: scale(0.95);
        }

        .zoom-level {
            font-size: 0.9em;
            color: #495057;
            min-width: 60px;
            text-align: center;
            font-weight: 500;
        }

        .reset-view-btn {
            background: #dc3545;
            color: white;
            border: none;
            padding: 6px 12px;
            font-size: 0.8em;
            cursor: pointer;
            transition: all 0.2s ease;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }

        .reset-view-btn:hover {
            background: #b02a37;
        }

        .viewer-instructions {
            font-size: 0.8em;
            color: #856404;
            font-style: italic;
            margin-top: 10px;
            line-height: 1.3;
        }

        .reference-comparison-section {
            display: flex;
            flex-direction: column;
        }

        .confidence-display {
            background: #f8f9fa;
            border: 1px solid #dee2e6;
            padding: 30px;
            margin-bottom: 40px;
        }

        .confidence-header {
            font-size: 1.4em;
            color: #2c3e50;
            margin-bottom: 25px;
            text-align: center;
            font-weight: 400;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .confidence-bars {
            display: flex;
            flex-direction: column;
            gap: 15px;
        }

        .confidence-item {
            display: flex;
            align-items: center;
            gap: 20px;
        }

        .confidence-label {
            min-width: 100px;
            font-weight: 500;
            color: #2c3e50;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            font-size: 0.9em;
        }

        .confidence-bar {
            flex: 1;
            height: 25px;
            background: #e9ecef;
            position: relative;
            overflow: hidden;
        }

        .confidence-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #6c757d 0%, #495057 100%);
            transition: width 0.6s ease;
            position: relative;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 8px;
        }

        .confidence-bar-fill.leading {
            background: linear-gradient(90deg, #dc3545 0%, #b02a37 100%);
        }

        .confidence-value {
            color: white;
            font-size: 0.8em;
            font-weight: bold;
            text-shadow: 0 1px 2px rgba(0,0,0,0.3);
        }

        .confidence-change {
            min-width: 60px;
            text-align: right;
            font-size: 0.8em;
            font-weight: bold;
        }

        .confidence-change.positive {
            color: #28a745;
        }

        .confidence-change.negative {
            color: #dc3545;
        }

        .disambiguation-header {
            text-align: center;
            margin-bottom: 40px;
        }

        .disambiguation-header h3 {
            font-size: 2em;
            color: #2c3e50;
            margin-bottom: 15px;
            font-weight: 400;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .iteration-info {
            background: #e7f3ff;
            padding: 20px;
            margin-bottom: 30px;
            text-align: center;
            border: 1px solid #b3d9ff;
        }

        .iteration-info h4 {
            color: #004085;
            font-weight: 400;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .reference-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 25px;
            margin-bottom: 40px;
        }

        .reference-card {
            background: white;
            border: 3px solid #dee2e6;
            padding: 25px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s ease;
            position: relative;
            overflow: hidden;
        }

        .reference-card:hover {
            border-color: #dc3545;
            transform: translateY(-3px);
            box-shadow: 0 12px 30px rgba(0,0,0,0.15);
        }

        .reference-card.selected {
            border-color: #28a745;
            background: #f8fff9;
            transform: scale(1.03);
        }

        .reference-card.selected::before {
            content: '✓';
            position: absolute;
            top: 10px;
            right: 15px;
            background: #28a745;
            color: white;
            width: 30px;
            height: 30px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            font-size: 16px;
        }

        .reference-image {
            width: 100%;
            height: 250px;
            object-fit: contain;
            margin-bottom: 20px;
            border: 1px solid #dee2e6;
            background: #f8f9fa;
        }

        .reference-label {
            font-size: 1.2em;
            font-weight: 500;
            color: #2c3e50;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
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
            background: linear-gradient(135deg, #28a745 0%, #20754a 100%);
            color: white;
            padding: 50px;
            text-align: center;
            margin-top: 40px;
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
        }

        .loading {
            display: inline-block;
            width: 20px;
            height: 20px;
            border: 3px solid #f3f3f3;
            border-top: 3px solid #dc3545;
            animation: spin 1s linear infinite;
            margin-left: 10px;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .academic-footer {
            background: #2c3e50;
            color: white;
            padding: 30px;
            text-align: center;
            font-size: 0.9em;
            font-weight: 300;
        }

        .footer-content {
            display: flex;
            justify-content: space-between;
            align-items: center;
            max-width: 1000px;
            margin: 0 auto;
            gap: 40px;
        }

        .institution-info {
            text-align: left;
        }

        .institution-info .university {
            font-weight: 500;
            margin-bottom: 5px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .institution-info .department {
            opacity: 0.8;
            font-size: 0.85em;
            line-height: 1.3;
        }

        .funding-info {
            text-align: right;
        }

        .funding-info .funding-header {
            font-weight: 500;
            margin-bottom: 5px;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-size: 0.85em;
        }

        .funding-info .funders {
            opacity: 0.8;
            font-size: 0.85em;
            line-height: 1.3;
        }

        /* Responsive footer */
        @media (max-width: 768px) {
            .footer-content {
                flex-direction: column;
                gap: 20px;
                text-align: center;
            }
            
            .institution-info,
            .funding-info {
                text-align: center;
            }
        }

        /* Responsive adjustments */
        @media (max-width: 768px) {
            .header h1 {
                font-size: 2.2em;
            }
            
            .main-content {
                padding: 30px 20px;
            }
            
            .comparison-layout {
                grid-template-columns: 1fr;
                gap: 20px;
            }
            
            .query-image-section {
                position: static;
            }
            
            .reference-grid {
                grid-template-columns: 1fr;
            }
        }

        @media (max-width: 1024px) {
            .comparison-layout {
                grid-template-columns: 1fr;
                gap: 30px;
            }
            
            .query-image-section {
                position: static;
                margin-bottom: 20px;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>POSSUMM Disambiguation System</h1>
            <p>Computational Paleography Research Platform</p>
            <div class="subtitle">McGill University - Advanced Character Recognition</div>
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
                <div id="uploadError" class="error" style="display: none;"></div>
            </div>

            <!-- Progress Section -->
            <div class="progress-section" id="progressSection">
                <h2 class="section-title">Processing</h2>
                <div class="progress-bar">
                    <div class="progress-fill" id="progressFill"></div>
                </div>
                <div class="status-text" id="statusText">Initializing classification...</div>
            </div>

            <!-- Results Section -->
            <div class="results-section" id="resultsSection">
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
                                <span class="zoom-level" id="zoomLevel">100%</span>
                                <button class="zoom-btn" id="zoomInBtn" title="Zoom In">+</button>
                                <button class="reset-view-btn" id="resetViewBtn" title="Reset View">Reset</button>
                            </div>
                            <div class="viewer-instructions">
                                Scroll to zoom • Click and drag to pan<br>
                                Compare details to reference samples →
                            </div>
                        </div>

                        <!-- Reference Images (Right side) -->
                        <div class="reference-comparison-section">
                            <div class="reference-grid" id="referenceGrid">
                                <!-- Reference images will be populated here -->
                            </div>
                        </div>
                    </div>
                    
                    <div style="text-align: center; margin-top: 30px;">
                        <button class="btn-secondary" onclick="skipIteration()">
                            Skip This Iteration
                        </button>
                    </div>
                </div>

                <!-- Final Result -->
                <div class="final-result" id="finalResult" style="display: none;">
                    <h3>Final Classification Result</h3>
                    <div class="final-prediction" id="finalPrediction">-</div>
                    <div class="confidence-change" id="confidenceChange">-</div>
                    <div class="iteration-summary" id="iterationSummary">-</div>
                    <img id="finalResultImage" class="final-result-image" style="display: none;" alt="Final Result">
                    
                    <div style="margin-top: 30px;">
                        <button class="upload-btn" onclick="startNewClassification()">
                            Classify Another Image
                        </button>
                    </div>
                </div>
            </div>
        </div>

        <div class="academic-footer">
            <div class="footer-content">
                <div class="institution-info">
                    <div class="university">McGill University</div>
                    <div class="department">Schulich School of Music<br>Department of Music Technology & Musicology</div>
                </div>
                <div class="funding-info">
                    <div class="funding-header">Research Funding</div>
                    <div class="funders">Social Sciences and Humanities Research Council of Canada (SSHRC)<br>Fonds de Recherche du Québec – Société et Culture (FRQSC)</div>
                </div>
            </div>
        </div>
    </div>

    <script>
        // Global state - PRESERVE ALL ORIGINAL FUNCTIONALITY
        let currentSession = null;
        let currentIteration = 0;
        let previousConfidences = null; // Track previous confidence levels
        let queryImageUrl = null; // Store the query image URL for final display
        let uploadedFile = null;
        
        // Image viewer state
        let imageViewer = {
            scale: 1,
            translateX: 0,
            translateY: 0,
            isDragging: false,
            lastMouseX: 0,
            lastMouseY: 0,
            minScale: 0.5,
            maxScale: 5,
            originalWidth: 0,
            originalHeight: 0
        };
        
        // API base URL - use relative path since served from same origin
        const API_BASE = '';

        // Class information
        const CLASS_INFO = {
            0: { name: 'St.Gall' },
            1: { name: 'Hispanic' },
            2: { name: 'Beneventan' },
            3: { name: 'Square' }
        };

        // Initialize image viewer controls
        function initializeImageViewer() {
            const container = document.getElementById('imageViewerContainer');
            const image = document.getElementById('queryImage');
            const zoomInBtn = document.getElementById('zoomInBtn');
            const zoomOutBtn = document.getElementById('zoomOutBtn');
            const resetViewBtn = document.getElementById('resetViewBtn');
            
            if (!container || !image) return;

            // Zoom controls
            zoomInBtn.addEventListener('click', () => zoomImage(1.2));
            zoomOutBtn.addEventListener('click', () => zoomImage(0.8));
            resetViewBtn.addEventListener('click', resetImageView);

            // Mouse wheel zoom
            container.addEventListener('wheel', (e) => {
                e.preventDefault();
                const delta = e.deltaY > 0 ? 0.9 : 1.1;
                zoomImage(delta, e.offsetX, e.offsetY);
            });

            // Mouse drag pan
            container.addEventListener('mousedown', startDrag);
            container.addEventListener('mousemove', drag);
            container.addEventListener('mouseup', endDrag);
            container.addEventListener('mouseleave', endDrag);

            // Touch support for mobile
            container.addEventListener('touchstart', handleTouchStart, { passive: false });
            container.addEventListener('touchmove', handleTouchMove, { passive: false });
            container.addEventListener('touchend', handleTouchEnd);

            // Image load handler
            image.addEventListener('load', () => {
                imageViewer.originalWidth = image.naturalWidth;
                imageViewer.originalHeight = image.naturalHeight;
                resetImageView();
            });
        }

        function zoomImage(factor, centerX = null, centerY = null) {
            const container = document.getElementById('imageViewerContainer');
            const image = document.getElementById('queryImage');
            
            if (!container || !image) return;

            const rect = container.getBoundingClientRect();
            const containerCenterX = centerX !== null ? centerX : rect.width / 2;
            const containerCenterY = centerY !== null ? centerY : rect.height / 2;

            const newScale = Math.min(Math.max(imageViewer.scale * factor, imageViewer.minScale), imageViewer.maxScale);
            
            if (newScale !== imageViewer.scale) {
                // Adjust translation to zoom towards the center point
                const scaleChange = newScale / imageViewer.scale;
                imageViewer.translateX = containerCenterX - (containerCenterX - imageViewer.translateX) * scaleChange;
                imageViewer.translateY = containerCenterY - (containerCenterY - imageViewer.translateY) * scaleChange;
                
                imageViewer.scale = newScale;
                updateImageTransform();
                updateZoomLevel();
            }
        }

        function resetImageView() {
            const container = document.getElementById('imageViewerContainer');
            const image = document.getElementById('queryImage');
            
            if (!container || !image) return;

            // Calculate initial scale to fit image in container
            const containerRect = container.getBoundingClientRect();
            const containerWidth = containerRect.width;
            const containerHeight = containerRect.height;
            
            if (imageViewer.originalWidth > 0 && imageViewer.originalHeight > 0) {
                const scaleX = containerWidth / imageViewer.originalWidth;
                const scaleY = containerHeight / imageViewer.originalHeight;
                imageViewer.scale = Math.min(scaleX, scaleY, 1); // Don't scale up initially
            } else {
                imageViewer.scale = 1;
            }
            
            imageViewer.translateX = containerWidth / 2;
            imageViewer.translateY = containerHeight / 2;
            
            updateImageTransform();
            updateZoomLevel();
        }

        function startDrag(e) {
            if (e.button !== 0) return; // Only left mouse button
            imageViewer.isDragging = true;
            imageViewer.lastMouseX = e.clientX;
            imageViewer.lastMouseY = e.clientY;
            e.preventDefault();
        }

        function drag(e) {
            if (!imageViewer.isDragging) return;
            
            const deltaX = e.clientX - imageViewer.lastMouseX;
            const deltaY = e.clientY - imageViewer.lastMouseY;
            
            imageViewer.translateX += deltaX;
            imageViewer.translateY += deltaY;
            
            imageViewer.lastMouseX = e.clientX;
            imageViewer.lastMouseY = e.clientY;
            
            updateImageTransform();
        }

        function endDrag() {
            imageViewer.isDragging = false;
        }

        // Touch support
        let touchStartDistance = 0;
        let touchStartScale = 1;

        function handleTouchStart(e) {
            if (e.touches.length === 1) {
                // Single touch - start drag
                const touch = e.touches[0];
                imageViewer.isDragging = true;
                imageViewer.lastMouseX = touch.clientX;
                imageViewer.lastMouseY = touch.clientY;
            } else if (e.touches.length === 2) {
                // Two touches - start pinch zoom
                const touch1 = e.touches[0];
                const touch2 = e.touches[1];
                touchStartDistance = Math.sqrt(
                    Math.pow(touch2.clientX - touch1.clientX, 2) +
                    Math.pow(touch2.clientY - touch1.clientY, 2)
                );
                touchStartScale = imageViewer.scale;
                imageViewer.isDragging = false;
            }
            e.preventDefault();
        }

        function handleTouchMove(e) {
            if (e.touches.length === 1 && imageViewer.isDragging) {
                // Single touch - drag
                const touch = e.touches[0];
                const deltaX = touch.clientX - imageViewer.lastMouseX;
                const deltaY = touch.clientY - imageViewer.lastMouseY;
                
                imageViewer.translateX += deltaX;
                imageViewer.translateY += deltaY;
                
                imageViewer.lastMouseX = touch.clientX;
                imageViewer.lastMouseY = touch.clientY;
                
                updateImageTransform();
            } else if (e.touches.length === 2) {
                // Two touches - pinch zoom
                const touch1 = e.touches[0];
                const touch2 = e.touches[1];
                const currentDistance = Math.sqrt(
                    Math.pow(touch2.clientX - touch1.clientX, 2) +
                    Math.pow(touch2.clientY - touch1.clientY, 2)
                );
                
                if (touchStartDistance > 0) {
                    const scaleChange = currentDistance / touchStartDistance;
                    const newScale = Math.min(Math.max(touchStartScale * scaleChange, imageViewer.minScale), imageViewer.maxScale);
                    imageViewer.scale = newScale;
                    updateImageTransform();
                    updateZoomLevel();
                }
            }
            e.preventDefault();
        }

        function handleTouchEnd(e) {
            imageViewer.isDragging = false;
            touchStartDistance = 0;
        }

        function updateImageTransform() {
            const image = document.getElementById('queryImage');
            if (!image) return;
            
            image.style.transform = `translate(-50%, -50%) translate(${imageViewer.translateX}px, ${imageViewer.translateY}px) scale(${imageViewer.scale})`;
        }

        function updateZoomLevel() {
            const zoomLevelEl = document.getElementById('zoomLevel');
            if (zoomLevelEl) {
                zoomLevelEl.textContent = `${Math.round(imageViewer.scale * 100)}%`;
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
            try {
                hideSection('uploadSection');
                showSection('progressSection');
                updateProgress(20, 'Uploading image...');

                const formData = new FormData();
                formData.append('file', uploadedFile);
                formData.append('always_disambiguate', 'true');
                formData.append('confidence_threshold', '0.85');
                formData.append('max_iterations', '4');

                updateProgress(40, 'Starting classification...');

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
                    queryImageUrl: result.query_image_url // Store the URL here
                };
                queryImageUrl = result.query_image_url; // Also store it globally for direct access if needed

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

            // Initialize confidence tracking with initial values - handle missing scores
            const initialConfidences = [
                initial.confidence_scores ? (initial.confidence_scores['St.Gall'] || 0) : 0,
                initial.confidence_scores ? (initial.confidence_scores['Hispanic'] || 0) : 0,
                initial.confidence_scores ? (initial.confidence_scores['Beneventan'] || 0) : 0,
                initial.confidence_scores ? (initial.confidence_scores['Square'] || 0) : 0
            ];
            
            console.log('Initial confidences:', initialConfidences);
            previousConfidences = initialConfidences;
            updateConfidenceDisplay(initialConfidences, null); // No previous values for first display
            showSection('confidenceDisplay'); // Show confidence bars immediately

            showSection('resultsSection');
        }

        async function showDisambiguation(result) {
            currentIteration = result.current_iteration || 0;
            
            console.log('Showing disambiguation for iteration:', currentIteration);
            console.log('Current probabilities from API:', result.current_probabilities);
            
            // Show the uploaded image
            if (result.query_image_url) {
                const queryImg = document.getElementById('queryImage');
                queryImg.src = result.query_image_url;
                
                // Initialize image viewer after image loads
                queryImg.onload = function() {
                    initializeImageViewer();
                };
                
                showSection('queryImageSection');
            }
            
            // Update confidence display if we have current probabilities
            if (result.current_probabilities) {
                console.log('Updating confidence display with:', result.current_probabilities);
                console.log('Previous confidences were:', previousConfidences);
                updateConfidenceDisplay(result.current_probabilities, previousConfidences);
                previousConfidences = [...result.current_probabilities]; // Store for next iteration
                showSection('confidenceDisplay');
            }
            
            // Update iteration info
            const iterationInfo = document.getElementById('iterationInfo');
            iterationInfo.innerHTML = 
                `<h4>Iteration ${currentIteration + 1} of ${currentSession.maxIterations}</h4>
                 <p>Select the reference image that most closely matches your uploaded image</p>`;

            const grid = document.getElementById('referenceGrid');
            grid.innerHTML = '';

            result.reference_images.forEach((ref, index) => {
                const card = document.createElement('div');
                card.className = 'reference-card';
                card.onclick = () => selectReferenceImage(index, card);

                const img = document.createElement('img');
                img.className = 'reference-image';
                img.src = ref.image_url;
                img.alt = ref.class_name;
                
                // Handle image load errors
                img.onerror = function() {
                    console.error('Failed to load image:', ref.image_url);
                    this.style.display = 'none';
                    const placeholder = document.createElement('div');
                    placeholder.className = 'image-placeholder';
                    placeholder.style.cssText = `
                        width: 100%;
                        height: 250px;
                        background: #f0f0f0;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        border: 1px solid #dee2e6;
                        color: #666;
                        font-size: 14px;
                        text-align: center;
                        margin-bottom: 20px;
                    `;
                    placeholder.textContent = `${ref.class_name}\nImage not available`;
                    this.parentNode.insertBefore(placeholder, this);
                };

                const label = document.createElement('div');
                label.className = 'reference-label';
                label.textContent = `${ref.class_index}: ${ref.class_name}`;

                const type = document.createElement('div');
                type.className = 'reference-type';
                type.textContent = `${ref.sample_type} sample`;

                // Create filename info
                const filename = document.createElement('div');
                filename.style.cssText = 'font-size: 0.8em; color: #999; margin-top: 5px; word-break: break-all;';
                filename.textContent = ref.filename || '';

                card.appendChild(img);
                card.appendChild(label);
                card.appendChild(type);
                if (ref.filename) card.appendChild(filename);
                grid.appendChild(card);
            });
            
            showSection('disambiguationSection');
        }

        // CRITICAL: Preserve the exact selectReferenceImage function for live feedback
        async function selectReferenceImage(classIndex, cardElement) {
            console.log('=== USER SELECTION ===');
            console.log('Selected class:', classIndex);
            console.log('Session ID:', currentSession.sessionId);
            
            // Highlight selected card
            document.querySelectorAll('.reference-card').forEach(card => {
                card.classList.remove('selected');
            });
            cardElement.classList.add('selected');

            // Show loading state
            cardElement.style.opacity = '0.7';
            
            try {
                console.log('Submitting feedback to API...');
                
                // Submit feedback to API using URL parameters to avoid JSON parsing issues
                const url = `${API_BASE}/disambiguate/${currentSession.sessionId}/feedback?selected_class=${classIndex}`;
                console.log('POST URL:', url);
                
                const response = await fetch(url, {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/x-www-form-urlencoded'
                    }
                });

                console.log('Response status:', response.status);

                if (!response.ok) {
                    const errorText = await response.text();
                    console.error('Response error:', errorText);
                    throw new Error(`Feedback submission failed: ${response.status} - ${errorText}`);
                }

                const result = await response.json();
                console.log('=== API RESPONSE ===');
                console.log('Disambiguation result:', result);

                if (result.status === 'complete') {
                    console.log('Disambiguation complete!');
                    // Update confidence one final time before showing final result
                    if (result.final_result && result.final_result.final_confidence) {
                        // Create final confidence array
                        const finalConfidences = [0, 0, 0, 0];
                        finalConfidences[result.final_result.final_class] = result.final_result.final_confidence;
                        // Set other classes to share remaining probability
                        const remaining = (1 - result.final_result.final_confidence) / 3;
                        for (let i = 0; i < 4; i++) {
                            if (i !== result.final_result.final_class) {
                                finalConfidences[i] = remaining;
                            }
                        }
                        console.log('Final confidences:', finalConfidences);
                        updateConfidenceDisplay(finalConfidences, previousConfidences);
                    }
                    
                    // Show final result
                    showFinalResult(result.final_result);
                } else {
                    console.log('Continuing to next iteration...');
                    console.log('New probabilities:', result.current_probabilities);
                    
                    // Continue with next iteration
                    currentIteration = result.current_iteration;
                    await showDisambiguation(result);
                }

            } catch (error) {
                console.error('=== SELECTION ERROR ===');
                console.error('Selection error:', error);
                showError(`Failed to submit selection: ${error.message}`);
                cardElement.style.opacity = '1';
            }
        }

        // CRITICAL: Live confidence display functionality
        function updateConfidenceDisplay(currentConfidences, previousConfidences) {
            console.log('Updating confidence display:', { currentConfidences, previousConfidences });
            
            const barsContainer = document.getElementById('confidenceBars');
            if (!barsContainer) {
                console.error('Confidence bars container not found');
                return;
            }
            
            barsContainer.innerHTML = '';
            
            const classNames = ['St.Gall', 'Hispanic', 'Beneventan', 'Square'];
            
            currentConfidences.forEach((confidence, index) => {
                // Ensure confidence is a valid number
                const validConfidence = (typeof confidence === 'number' && !isNaN(confidence)) ? confidence : 0;
                const percentage = (validConfidence * 100).toFixed(1);
                
                // Calculate change from previous iteration
                let changeText = '';
                let changeClass = '';
                if (previousConfidences && previousConfidences[index] !== undefined && typeof previousConfidences[index] === 'number') {
                    const change = validConfidence - previousConfidences[index];
                    const changePercent = (change * 100).toFixed(1);
                    if (Math.abs(change) > 0.001) { // Only show if change is significant
                        changeText = `${change > 0 ? '+' : ''}${changePercent}%`;
                        changeClass = change > 0 ? 'positive' : 'negative';
                    }
                }
                
                const item = document.createElement('div');
                item.className = 'confidence-item';
                item.innerHTML = `
                    <div class="confidence-label">${classNames[index]}</div>
                    <div class="confidence-bar">
                        <div class="confidence-bar-fill ${validConfidence === Math.max(...currentConfidences.map(c => typeof c === 'number' && !isNaN(c) ? c : 0)) ? 'leading' : ''}" 
                             style="width: ${percentage}%">
                            <div class="confidence-value">${percentage}%</div>
                        </div>
                    </div>
                    ${changeText ? `<div class="confidence-change ${changeClass}">${changeText}</div>` : ''}
                `;
                
                barsContainer.appendChild(item);
            });
        }

        function showFinalResult(finalResult) {
            console.log('=== SHOWING FINAL RESULT ===');
            console.log('Final result data:', finalResult);
            // Use the queryImageUrl from currentSession for reliability
            const finalQueryImageUrl = currentSession.queryImageUrl;
            console.log('Stored queryImageUrl:', finalQueryImageUrl);

            hideSection('disambiguationSection');

            const finalDiv = document.getElementById('finalResult');
            const predictionEl = document.getElementById('finalPrediction');
            const changeEl = document.getElementById('confidenceChange');
            const summaryEl = document.getElementById('iterationSummary');
            const finalImageEl = document.getElementById('finalResultImage');

            predictionEl.textContent = finalResult.final_class_name;

            // Show the uploaded image in the final result
            if (finalQueryImageUrl) {
                console.log('Setting final result image to:', finalQueryImageUrl);
                finalImageEl.src = finalQueryImageUrl;
                finalImageEl.style.display = 'block';
                finalImageEl.style.maxWidth = '600px';
                finalImageEl.style.height = 'auto';
                finalImageEl.style.objectFit = 'contain';
                finalImageEl.style.display = 'block';
                finalImageEl.style.margin = '20px auto';
            } else {
                console.warn('No queryImageUrl available for final result');
                const queryImg = document.getElementById('queryImage');
                if (queryImg && queryImg.src) {
                    console.log('Using queryImage src as fallback:', queryImg.src);
                    finalImageEl.src = queryImg.src;
                    finalImageEl.style.display = 'block';
                    finalImageEl.style.maxWidth = '600px';
                    finalImageEl.style.height = 'auto';
                    finalImageEl.style.objectFit = 'contain';
                    finalImageEl.style.margin = '20px auto';
                } else {
                    console.warn('No fallback image available either');
                    finalImageEl.style.display = 'none';
                }
            }
            
            // Calculate confidence change if we have initial data
            const initialConfidence = document.getElementById('initialConfidence').textContent;
            const initialPercent = parseFloat(initialConfidence.match(/(\d+\.?\d*)%/)?.[1] || '0');
            const finalPercent = (finalResult.final_confidence * 100);
            const change = finalPercent - initialPercent;
            
            changeEl.textContent = `Final Confidence: ${finalPercent.toFixed(1)}% (${change >= 0 ? '+' : ''}${change.toFixed(1)}%)`;
            
            const iterations = currentIteration;
            summaryEl.textContent = `Classification completed in ${iterations} disambiguation iteration${iterations !== 1 ? 's' : ''}`;

            finalDiv.style.display = 'block';
        }

        function skipIteration() {
            console.log('Skipping iteration...');
            // Could implement skip functionality here if needed
        }

        function startNewClassification() {
            // Reset everything
            currentSession = null;
            uploadedFile = null;
            currentIteration = 0;
            previousConfidences = null;
            queryImageUrl = null;
            document.getElementById('fileInput').value = '';
            
            hideSection('resultsSection');
            hideSection('progressSection');
            hideSection('queryImageSection');
            hideSection('disambiguationSection');
            hideSection('confidenceDisplay');
            document.getElementById('finalResult').style.display = 'none';
            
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
    import numpy as np
    
    # Run the server
    uvicorn.run(
        "disambiguation_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )