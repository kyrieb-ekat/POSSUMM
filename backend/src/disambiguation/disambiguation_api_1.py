#!/usr/bin/env python3
# disambiguation_api.py
"""
Complete API pipeline for POSSUMM classification with disambiguation.
Handles: Upload → Classify → Disambiguate → Final Result
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, RedirectResponse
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
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pathlib import Path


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
app.mount("/static", StaticFiles(directory="static"), name="static")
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
active_sessions: Dict[str, 'APIDisambiguationSession'] = {}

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
        # Ensure class_probabilities is a valid numpy array
        if self.class_probabilities is None:
            raise ValueError("class_probabilities is None in finalize_disambiguation")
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
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Generate session ID
    session_id = str(uuid.uuid4())
    
    # Save uploaded file
    filename = file.filename if file.filename else "uploaded_image"
    file_extension = Path(filename).suffix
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
    active_sessions[session_id] = session
    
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
    
    session = active_sessions[session_id]
    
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
    
    session = active_sessions[session_id]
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
    
    session = active_sessions[session_id]
    
    return {
        "session_id": session_id,
        "current_iteration": session.current_iteration,
        "max_iterations": session.config.max_iterations,
        "is_complete": session.is_complete,
        "final_result": session.final_result,
        "history": session.interaction_history
    }

@app.delete("/session/{session_id}")
async def cleanup_session(session_id: str):
    """
    Clean up a disambiguation session and its files.
    """
    if session_id in active_sessions:
        session = active_sessions[session_id]
        
        # Clean up uploaded files
        try:
            if os.path.exists(session.query_image_path):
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

@app.get("/interface", response_class=HTMLResponse)
async def serve_interface():
    """Serve the disambiguation interface HTML page."""
    html_path = Path("static/interface.html")
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))

if __name__ == "__main__":
    import argparse
    import sys
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args() if len(sys.argv) > 1 else argparse.Namespace(port=8000)

    uvicorn.run(
        "disambiguation_api_1:app",   # ← exact module:file you are in
        host="0.0.0.0",
        port=args.port,
        reload=True,
        log_level="info",
    )
