#!/usr/bin/env python3
# disambiguation_api.py
"""
Complete API pipeline for POSSUMM classification with disambiguation.
Handles: Upload → Classify → Disambiguate → Final Result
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
from pathlib import Path
from PIL import Image
import uvicorn
import asyncio
import numpy as np
from datetime import datetime

# Import your disambiguation system
try:
    from updated_iterative_disambiguation import (
        DisambiguationConfig,
        DisambiguationIntegratedClassifier,
        BayesianQueryByExample,
        SampleDirectoryManager
    )
    DISAMBIGUATION_AVAILABLE = True
    print("✅ Successfully imported updated disambiguation system")
except ImportError as e:
    print(f"❌ Could not import disambiguation system: {e}")
    DISAMBIGUATION_AVAILABLE = False

# Pydantic models for API
class ClassificationRequest(BaseModel):
    always_disambiguate: bool = True
    confidence_threshold: float = 0.85
    max_iterations: int = 4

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
app = FastAPI(title="POSSUMM Disambiguation API", version="1.0.0")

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

# Configuration
UPLOAD_DIR = Path("uploads")
SAMPLE_DIR = Path("sample_images")
STATIC_DIR = Path("static")

# Ensure directories exist
UPLOAD_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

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

# Global classifier instance
classifier = None

def initialize_classifier():
    """Initialize the disambiguation classifier."""
    global classifier
    
    if not DISAMBIGUATION_AVAILABLE:
        print("Disambiguation system not available, using mock classifier")
        return None
    
    try:
        config = DisambiguationConfig(
            num_classes=4,
            confidence_threshold=0.85,
            max_iterations=10,  # Updated to 10
            images_per_class=1,
            always_disambiguate=True,
            sample_dir=str(SAMPLE_DIR)
        )
        
        classifier = DisambiguationIntegratedClassifier(
            config=config,
            model_path=None,  # Update with your model path
            use_features=True
        )
        
        print("✅ Disambiguation classifier initialized")
        print(f"Confusion matrix shape: {classifier.disambiguation_system.confusion_matrix.shape}")
        print(f"Confusion matrix:\n{classifier.disambiguation_system.confusion_matrix}")
        return classifier
        
    except Exception as e:
        print(f"❌ Failed to initialize classifier: {e}")
        import traceback
        traceback.print_exc()
        return None

class APIDisambiguationSession:
    """
    Manages a disambiguation session for the API.
    """
    
    def __init__(self, session_id: str, classifier, query_image_path: str, config: DisambiguationConfig):
        self.session_id = session_id
        self.classifier = classifier
        self.query_image_path = query_image_path
        self.config = config
        
        # Disambiguation state - use the SAME system as the classifier if available
        if classifier and hasattr(classifier, 'disambiguation_system'):
            print("Using existing disambiguation system from classifier")
            self.disambiguation_system = classifier.disambiguation_system
        else:
            print("Creating new disambiguation system for session")
            self.disambiguation_system = BayesianQueryByExample(
                num_classes=config.num_classes,
                confidence_threshold=config.confidence_threshold,
                max_iterations=config.max_iterations
            )
        
        print(f"Session disambiguation system confusion matrix:")
        print(self.disambiguation_system.confusion_matrix)
        
        self.current_iteration = 0
        self.class_probabilities = None
        self.interaction_history = []
        self.is_complete = False
        self.final_result = None
        
        # Sample manager
        self.sample_manager = None
        if config.sample_dir and os.path.exists(config.sample_dir):
            self.sample_manager = SampleDirectoryManager(config.sample_dir)
    
    def start_disambiguation(self, initial_predictions):
        """Start the disambiguation process."""
        print(f"\n=== STARTING DISAMBIGUATION ===")
        print(f"Initial predictions: {initial_predictions}")
        
        self.class_probabilities = initial_predictions.copy()
        self.current_iteration = 0
        
        print(f"Set class_probabilities to: {self.class_probabilities}")
        print(f"Set current_iteration to: {self.current_iteration}")
        
        return self.get_next_iteration()
    
    def get_next_iteration(self):
        """Get reference images for the current iteration."""
        if self.current_iteration >= self.config.max_iterations:
            return self.finalize_disambiguation()
        
        # Get reference images (one from each class)
        reference_images = self._get_reference_images()
        
        return {
            "iteration": self.current_iteration,
            "reference_images": reference_images,
            "current_probabilities": self.class_probabilities.tolist() if self.class_probabilities is not None else [],
            "is_complete": False
        }
    
    def process_feedback(self, selected_class: int):
        """Process user feedback and update probabilities."""
        print(f"\n=== PROCESSING FEEDBACK ===")
        print(f"Session is_complete: {self.is_complete}")
        print(f"Current iteration: {self.current_iteration}")
        print(f"Max iterations: {self.config.max_iterations}")
        print(f"Selected class: {selected_class}")
        print(f"Current probabilities: {self.class_probabilities}")
        print(f"Current probabilities type: {type(self.class_probabilities)}")
        
        if self.is_complete:
            print("Session already complete, returning error")
            return {"error": "Session already complete"}
        
        if self.current_iteration >= self.config.max_iterations:
            print("Max iterations reached, finalizing")
            return self.finalize_disambiguation()
        
        # Ensure we have numpy array
        if not isinstance(self.class_probabilities, np.ndarray):
            print("Converting probabilities to numpy array")
            self.class_probabilities = np.array(self.class_probabilities)
        
        print(f"About to calculate likelihood for class {selected_class}")
        
        # Update probabilities using Bayesian updating
        try:
            likelihood = self.disambiguation_system.calculate_likelihood_matrix(selected_class)
            print(f"Calculated likelihood: {likelihood}")
            print(f"Likelihood type: {type(likelihood)}")
            
            print("Applying likelihood to probabilities...")
            old_probabilities = self.class_probabilities.copy()
            self.class_probabilities = self.class_probabilities * likelihood
            print(f"After multiplication: {self.class_probabilities}")
            
            # Normalize
            prob_sum = np.sum(self.class_probabilities)
            print(f"Sum of probabilities: {prob_sum}")
            
            if prob_sum > 0:
                self.class_probabilities = self.class_probabilities / prob_sum
                print(f"After normalization: {self.class_probabilities}")
            else:
                print("Sum was zero, resetting to uniform")
                self.class_probabilities = np.array([0.25, 0.25, 0.25, 0.25])
            
            print(f"Probability change from {old_probabilities} to {self.class_probabilities}")
            
        except Exception as e:
            print(f"ERROR in Bayesian update: {e}")
            import traceback
            traceback.print_exc()
            raise e
        
        # Record interaction
        interaction_record = {
            "iteration": self.current_iteration,
            "selected_class": selected_class,
            "selected_class_name": self.disambiguation_system.class_names[selected_class],
            "probabilities_before": old_probabilities.tolist(),
            "probabilities_after": self.class_probabilities.tolist(),
            "max_probability": float(np.max(self.class_probabilities))
        }
        
        self.interaction_history.append(interaction_record)
        print(f"Recorded interaction: {interaction_record}")
        
        # Advance iteration
        self.current_iteration += 1
        print(f"Advanced to iteration {self.current_iteration}")
        
        # Check for convergence
        max_prob = float(np.max(self.class_probabilities))
        print(f"Max probability: {max_prob:.4f}, threshold: {self.config.confidence_threshold}")
        
        if max_prob > self.config.confidence_threshold:
            print("Confidence threshold reached, finalizing")
            return self.finalize_disambiguation()
        
        # Check if we've hit max iterations AFTER incrementing
        if self.current_iteration >= self.config.max_iterations:
            print("Max iterations reached after increment, finalizing")
            return self.finalize_disambiguation()
        
        # Continue with next iteration
        print("Continuing to next iteration...")
        return self.get_next_iteration()
    
    def finalize_disambiguation(self):
        """Finalize the disambiguation and return results."""
        if self.class_probabilities is None:
            raise ValueError("class_probabilities is None. Cannot determine final class.")
        if not isinstance(self.class_probabilities, np.ndarray):
            self.class_probabilities = np.array(self.class_probabilities)
        final_class = int(np.argmax(self.class_probabilities))
        final_confidence = float(self.class_probabilities[final_class])
        
        self.final_result = {
            "final_class": final_class,
            "final_class_name": self.disambiguation_system.class_names[final_class],
            "final_confidence": final_confidence,
            "iterations_completed": len(self.interaction_history),
            "history": self.interaction_history
        }
        
        self.is_complete = True
        
        return {
            "is_complete": True,
            "final_result": self.final_result
        }
    
    def _get_reference_images(self):
        """Get reference images for current iteration."""
        if not self.sample_manager:
            # Return mock references
            class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
            return [
                {
                    "class_index": i,
                    "class_name": name,
                    "image_url": f"/static/mock_{name.lower().replace(' ', '_')}.jpg",
                    "sample_type": "mock",
                    "filename": f"mock_{name.lower().replace(' ', '_')}.jpg"
                }
                for i, name in class_names.items()
            ]
        
        # Get real samples
        samples = self.sample_manager.get_one_from_each_class(
            iteration=self.current_iteration,
            prefer_diverse=True
        )
        
        # Convert to API format with URLs
        api_samples = []
        class_dir_mapping = {
            "St. Gall": "st_gall",
            "Hispanic": "hispanic", 
            "Beneventan": "beneventan",
            "Square": "square"
        }
        
        for sample in samples:
            class_dir = class_dir_mapping.get(sample['class_name'], 'unknown')
            
            # Use the sample serving route
            image_url = f"/sample/{class_dir}/{sample['filename']}"
            
            api_samples.append({
                "class_index": int(sample['class_index']),
                "class_name": sample['class_name'],
                "image_url": image_url,
                "sample_type": sample['sample_type'],
                "filename": sample['filename']
            })
        
        return api_samples

@app.on_event("startup")
async def startup_event():
    """Initialize the classifier on startup."""
    global classifier
    classifier = initialize_classifier()

@app.post("/classify")
async def classify_image(
    file: UploadFile = File(...),
    always_disambiguate: bool = True,
    confidence_threshold: float = 0.85,
    max_iterations: int = 10  # Increased default to 10
):
    """
    Upload an image and start the classification/disambiguation pipeline.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Generate session ID
    session_id = str(uuid.uuid4())
    
    # Save uploaded file
    file_extension = Path(file.filename).suffix
    saved_filename = f"{session_id}{file_extension}"
    file_path = UPLOAD_DIR / saved_filename
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")
    
    # Get initial classification
    try:
        img = Image.open(file_path).convert('RGB')
        
        if classifier:
            # Get initial prediction without disambiguation
            initial_results = classifier.classify_image(
                img,
                save_visualization=False,
                enable_disambiguation=False
            )
            
            initial_predictions = [
                initial_results['confidence_scores']['St. Gall'],
                initial_results['confidence_scores']['Hispanic'],
                initial_results['confidence_scores']['Beneventan'],
                initial_results['confidence_scores']['Square']
            ]
        else:
            # Mock results for testing
            import random
            initial_predictions = [random.random() for _ in range(4)]
            # Normalize
            total = sum(initial_predictions)
            initial_predictions = [p/total for p in initial_predictions]
            
            class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
            max_idx = initial_predictions.index(max(initial_predictions))
            
            initial_results = {
                'class_name': class_names[max_idx],
                'display_name': class_names[max_idx],
                'class_index': max_idx,
                'confidence': max(initial_predictions),
                'confidence_scores': {name: initial_predictions[i] for i, name in class_names.items()}
            }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to classify image: {e}")
    
    # Create disambiguation session
    config = DisambiguationConfig(
        num_classes=4,
        confidence_threshold=confidence_threshold,
        max_iterations=max_iterations,
        always_disambiguate=always_disambiguate,
        sample_dir=str(SAMPLE_DIR)
    )
    
    session = APIDisambiguationSession(
        session_id=session_id,
        classifier=classifier,
        query_image_path=str(file_path),
        config=config
    )
    
    # Store session
    session_data = {
    "session_id": session_id,
    "session_object": session, # Store the APIDisambiguationSession object
    "query_image_url": f"/uploads/{saved_filename}" # Store the URL here
    }
    active_sessions[session_id] = session_data
    
    # Start disambiguation if needed
    should_disambiguate = (
        always_disambiguate or 
        initial_results['confidence'] < confidence_threshold
    )
    
    if should_disambiguate:
        # Start disambiguation
        disambiguation_data = session.start_disambiguation(np.array(initial_predictions))
        
        return {
            "session_id": session_id,
            "status": "disambiguating",
            "initial_prediction": initial_results,
            "current_iteration": disambiguation_data["iteration"],
            "max_iterations": max_iterations,
            "reference_images": disambiguation_data["reference_images"],
            "query_image_url": f"/uploads/{saved_filename}"
        }
    else:
        # No disambiguation needed
        return {
            "session_id": session_id,
            "status": "complete",
            "initial_prediction": initial_results,
            "final_result": initial_results,
            "query_image_url": f"/uploads/{saved_filename}"
        }

@app.post("/disambiguate/{session_id}")
async def submit_disambiguation_feedback(
    session_id: str,
    selected_class: int
):
    """
    Submit user feedback for disambiguation iteration.
    """
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    
    session = active_sessions[session_id]["session_object"] # Get the session object
    
    try:
        result = session.process_feedback(selected_class)
        
        if result.get("is_complete"):
            # Disambiguation complete
            return {
                "status": "complete",
                "final_result": result["final_result"],
                "session_id": session_id
            }
        else:
            # Continue disambiguation
            return {
                "status": "disambiguating",
                "current_iteration": result["iteration"],
                "reference_images": result["reference_images"],
                "current_probabilities": result["current_probabilities"],
                "session_id": session_id
            }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process feedback: {e}")

# Add alternative endpoint for form data
@app.post("/disambiguate/{session_id}/feedback")
async def submit_disambiguation_feedback_form(
    session_id: str,
    selected_class: int = 0
):
    """Alternative endpoint for form-based feedback submission."""
    print(f"\n=== FEEDBACK SUBMISSION DEBUG ===")
    print(f"Session ID: {session_id}")
    print(f"Selected class: {selected_class}")
    print(f"Active sessions: {list(active_sessions.keys())}")
    
    if session_id not in active_sessions:
        print(f"ERROR: Session {session_id} not found in active sessions")
        raise HTTPException(status_code=404, detail="Session not found")
    
    session_data = active_sessions[session_id]
    session = session_data["session_object"] # Get the session object
    print(f"Found session: {session}")
    print(f"Session current iteration: {session.current_iteration}")
    print(f"Session max iterations: {session.config.max_iterations}")
    print(f"Session is complete: {session.is_complete}")
    
    try:
        print("Calling session.process_feedback()...")
        result = session.process_feedback(selected_class)
        print(f"process_feedback returned: {result}")
        
        if result.get("error"):
            print(f"Session returned error: {result['error']}")
            raise HTTPException(status_code=400, detail=result["error"])
        
        if result.get("is_complete"):
            print("Disambiguation complete!")
            return {
                "status": "complete",
                "final_result": result["final_result"],
                "session_id": session_id
            }
        else:
            print("Continuing disambiguation...")
            return {
                "status": "disambiguating",
                "current_iteration": result["iteration"],
                "reference_images": result["reference_images"],
                "current_probabilities": result["current_probabilities"],
                "session_id": session_id
            }
    
    except Exception as e:
        print(f"ERROR in process_feedback: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Failed to process feedback: {e}")

@app.get("/session/{session_id}")
async def get_session_status(session_id: str):
    """
    Get current status of a disambiguation session.
    """
    if session_id not in active_sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    session_data = active_sessions[session_id]
    session = session_data["session_object"] # Get the session object

    return {
        "session_id": session_id,
        "current_iteration": session.current_iteration,
        "max_iterations": session.config.max_iterations,
        "is_complete": session.is_complete,
        "final_result": session.final_result,
        "history": session.interaction_history,
        "query_image_url": session_data["query_image_url"] # Include the query image URL
    }

@app.delete("/session/{session_id}")
async def cleanup_session(session_id: str):
    """
    Clean up a disambiguation session and its files.
    """
    if session_id in active_sessions:
     session_data = active_sessions[session_id]
     session = session_data["session_object"] # Get the session object

    # Clean up uploaded files
     try:
        if os.path.exists(session.query_image_path): # query_image_path is directly on the APIDisambiguationSession object
            os.remove(session.query_image_path)
            
            # Clean up static files for this session
            for static_file in STATIC_DIR.glob(f"{session_id}_*"):
                os.remove(static_file)
     except Exception as e:
        print(f"Error cleaning up files for session {session_id}: {e}")
        
     # Remove from active sessions
     del active_sessions[session_id]
        
     return {"message": "Session cleaned up successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "disambiguation_available": DISAMBIGUATION_AVAILABLE,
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

        .query-image-section {
            background: #fff3cd;
            border: 2px solid #ffc107;
            padding: 25px;
            margin-bottom: 40px;
            text-align: center;
        }

        .query-image-section h4 {
            color: #856404;
            margin-bottom: 20px;
            font-size: 1.4em;
            font-weight: 400;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .query-image {
            max-width: 350px;
            max-height: 250px;
            object-fit: contain;
            margin: 0 auto;
            display: block;
            border: 2px solid #6c757d;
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
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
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
            height: 200px;
            object-fit: cover;
            margin-bottom: 20px;
            border: 1px solid #dee2e6;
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

        .academic-footer .institution {
            font-weight: 500;
            margin-bottom: 5px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }

        .academic-footer .department {
            opacity: 0.8;
        }

        /* Responsive adjustments */
        @media (max-width: 768px) {
            .header h1 {
                font-size: 2.2em;
            }
            
            .main-content {
                padding: 30px 20px;
            }
            
            .reference-grid {
                grid-template-columns: 1fr;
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
                <div class="query-image-section" id="queryImageSection" style="display: none;">
                    <h4>Uploaded Image</h4>
                    <img id="queryImage" class="query-image" alt="Query Image">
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
                    
                    <div class="reference-grid" id="referenceGrid">
                        <!-- Reference images will be populated here -->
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
            <div class="institution">McGill University</div>
            <div class="department">Department of Computer Science & School of Information Studies</div>
        </div>
    </div>

    <script>
        // Global state - PRESERVE ALL ORIGINAL FUNCTIONALITY
        let currentSession = null;
        let currentIteration = 0;
        let previousConfidences = null; // Track previous confidence levels
        let queryImageUrl = null; // Store the query image URL for final display
        let uploadedFile = null;
        
        // API base URL - use relative path since served from same origin
        const API_BASE = '';

        // Class information
        const CLASS_INFO = {
            0: { name: 'St.Gall' },
            1: { name: 'Hispanic' },
            2: { name: 'Beneventan' },
            3: { name: 'Square' }
        };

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

            // Initialize confidence tracking with initial values
            const initialConfidences = [
                initial.confidence_scores['St.Gall'],
                initial.confidence_scores['Hispanic'],
                initial.confidence_scores['Beneventan'],
                initial.confidence_scores['Square']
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
                        height: 200px;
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
                const percentage = (confidence * 100).toFixed(1);
                
                // Calculate change from previous iteration
                let changeText = '';
                let changeClass = '';
                if (previousConfidences && previousConfidences[index] !== undefined) {
                    const change = confidence - previousConfidences[index];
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
                        <div class="confidence-bar-fill ${confidence === Math.max(...currentConfidences) ? 'leading' : ''}" 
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