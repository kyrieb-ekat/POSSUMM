# main.py FASTAPI point
# main.py
import base64
import json
import logging
import os
import shutil
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Import POSSUMM modules
from classifier import classify_new_image
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from src.training.iterative_disambiguation import BayesianQueryByExample

from backend.src.training.possumm_config import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    EXAMPLE_IMAGES_PER_CLASS,
    MAX_DISAMBIGUATION_ROUNDS,
    TEMP_DIR,
)

# Setup FastAPI app
app = FastAPI(title="POSSUMM - Medieval Manuscript Classifier")

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # Or "*" for now during local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Templates
templates = Jinja2Templates(directory="templates")

# Ensure upload directory exists
UPLOAD_DIR = Path("static/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Ensure temp directory exists
Path(TEMP_DIR).mkdir(parents=True, exist_ok=True)

# Initialize the Bayesian system
bayesian_system = BayesianQueryByExample(
    num_classes=len(CLASS_NAMES),
    confidence_threshold=CONFIDENCE_THRESHOLD,
    max_iterations=MAX_DISAMBIGUATION_ROUNDS,
)


# Load model
def load_model():
    """Load the most recent POSSUMM model."""
    import os

    import tensorflow as tf

    from backend.src.training.possumm_config import MODELS_DIR

    print(f"🔍 Looking for models in: {MODELS_DIR}")
    print(f"📁 Contents of models dir: {os.listdir(MODELS_DIR)}")

    # Look in dual_pathway subdirectory first
    dual_pathway_dir = os.path.join(MODELS_DIR, "dual_pathway")
    if os.path.exists(dual_pathway_dir):
        models = [
            os.path.join(dual_pathway_dir, f)
            for f in os.listdir(dual_pathway_dir)
            if f.endswith((".keras", ".h5"))
        ]
        if models:
            model_path = max(models, key=os.path.getmtime)
            print(f"Loading model from {model_path}")
            return tf.keras.models.load_model(model_path)

    # Fall back to main models directory
    models = [
        os.path.join(MODELS_DIR, f)
        for f in os.listdir(MODELS_DIR)
        if f.endswith((".keras", ".h5"))
    ]
    if models:
        model_path = max(models, key=os.path.getmtime)
        print(f"Loading model from {model_path}")
        return tf.keras.models.load_model(model_path)

    raise ValueError("No model files found. Please train a model first.")


# Initialize model (lazy loading to reduce startup time)
model = None  # Placeholder for model variable


# Initialize model variable for lazy loading (set to None initially)
def get_model():
    global model
    if model is None:
        model = load_model()
    return model


# Load reference examples
def load_reference_examples():
    """Load reference examples for each class."""
    import os

    from backend.src.training.possumm_config import DATA_DIR

    reference_examples = {}
    reference_dir = DATA_DIR  # No extra 'reference_examples' appended here

    if not os.path.exists(reference_dir):
        print("Warning: Reference examples directory not found")
        print(f"Looking for reference examples in: {reference_dir}")
        return reference_examples

    for class_idx in range(len(CLASS_NAMES)):
        class_dir = os.path.join(reference_dir, str(class_idx))
        if os.path.exists(class_dir):
            examples = [
                os.path.join(class_dir, f)
                for f in os.listdir(class_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            reference_examples[class_idx] = examples
            print(
                f"Loaded {len(examples)} reference examples for {CLASS_NAMES[class_idx]}"
            )
        else:
            reference_examples[class_idx] = []
            print(f"No reference examples found for {CLASS_NAMES[class_idx]}")

    return reference_examples


# Initialize reference examples
reference_examples = {}


# Ensure model and examples are loaded
@app.on_event("startup")
async def startup_event():
    global model, reference_examples
    try:
        model = load_model()
        reference_examples = load_reference_examples()
    except Exception as e:
        print(f"Warning: Failed to load model or examples: {e}")


# Routes
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page."""
    return templates.TemplateResponse("index.html", {"request": request})


import logging
from pathlib import Path

logger = logging.getLogger(__name__)


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload and classify a manuscript image."""
    global model

    # Ensure model is loaded
    if model is None:
        try:
            model = load_model()
            logger.info("Model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            raise HTTPException(
                status_code=500, detail=f"Failed to load model: {str(e)}"
            )

    # Sanitize filename to prevent path traversal
    if not file.filename:
        raise HTTPException(
            status_code=400, detail="Uploaded file must have a filename."
        )
    safe_filename = Path(file.filename).name
    file_path = UPLOAD_DIR / safe_filename

    # Optionally, validate file type (uncomment and customize if needed)
    # if not file.content_type.startswith("image/"):
    #     raise HTTPException(status_code=400, detail="Only image uploads are allowed.")

    try:
        with file_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    finally:
        await file.close()

    # Use the model to get predictions
    try:
        from PIL import Image

        with Image.open(file_path) as img_obj:
            result = classify_new_image(
                model=model,
                # file=file, #if get sequential error again trying to read a sequential object it's because of something here.
                img=img_obj,
                confidence_threshold=CONFIDENCE_THRESHOLD,
                save_visualization=True,
            )
        # result = classifier.classify(file, model)

        # Format the result for the frontend
        class_idx = int(result["class_name"]) if result["class_name"].isdigit() else 0
        class_name = (
            CLASS_NAMES[class_idx]
            if class_idx < len(CLASS_NAMES)
            else result["class_name"]
        )
        description = CLASS_DESCRIPTIONS.get(result["class_name"], "")

        # Format confidence scores
        confidence_scores = []
        for idx, name in enumerate(CLASS_NAMES):
            score = result["confidence_scores"].get(str(idx), 0.0)
            confidence_scores.append(
                {
                    "class_idx": idx,
                    "class_name": name,
                    "score": score,
                    "description": CLASS_DESCRIPTIONS.get(str(idx), ""),
                }
            )

        # Sort by score (descending)
        confidence_scores.sort(key=lambda x: x["score"], reverse=True)

        formatted_result = {
            "class_idx": class_idx,
            "class_name": class_name,
            "description": description,
            "confidence": result["confidence"],
            "confidence_scores": confidence_scores,
            "needs_disambiguation": result["needs_user_input"],
        }

        logger.info(f"Classification completed for file: {safe_filename}")

        return {
            "filename": safe_filename,
            "file_path": f"/static/uploads/{safe_filename}",
            "results": formatted_result,
        }

    except Exception as e:
        logger.error(f"Classification error for file {safe_filename}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Classification error: {str(e)}")


@app.get("/disambiguation/{image_path:path}", response_class=HTMLResponse)
async def disambiguation_page(request: Request, image_path: str):
    """Interactive disambiguation page."""
    # Convert relative URL path to filesystem path
    if image_path.startswith("/static/"):
        image_path = image_path[8:]  # Remove "/static/" prefix

    file_path = Path("static") / image_path

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")

    # Get initial classification
    global model
    if model is None:
        model = load_model()

    result = classify_new_image(
        model,
        str(file_path),
        features_db=None,
        confidence_threshold=CONFIDENCE_THRESHOLD,
    )

    # Get examples for each class
    examples = []
    global reference_examples
    if not reference_examples:
        reference_examples = load_reference_examples()

    for class_idx in range(len(CLASS_NAMES)):
        class_examples = reference_examples.get(class_idx, [])
        if class_examples:
            # Select up to EXAMPLE_IMAGES_PER_CLASS examples
            selected_examples = class_examples[:EXAMPLE_IMAGES_PER_CLASS]

            # Convert paths to URLs
            example_urls = []
            for example_path in selected_examples:
                # Make path relative to static directory
                rel_path = os.path.relpath(example_path, "static")
                example_urls.append(f"/static/{rel_path}")

            examples.append(
                {
                    "class_idx": class_idx,
                    "class_name": CLASS_NAMES[class_idx],
                    "description": CLASS_DESCRIPTIONS.get(str(class_idx), ""),
                    "example_urls": example_urls,
                    "probability": result["confidence_scores"].get(str(class_idx), 0.0),
                }
            )

    # Sort by probability (descending)
    examples.sort(key=lambda x: x["probability"], reverse=True)

    # Prepare context for template
    context = {
        "request": request,
        "image_path": f"/static/{image_path}",
        "initial_probs": result["confidence_scores"],
        "examples": examples,
        "round": 1,
        "max_rounds": MAX_DISAMBIGUATION_ROUNDS,
    }

    return templates.TemplateResponse("disambiguation.html", context)


@app.post("/disambiguation/update")
async def update_disambiguation(
    image_path: str = Form(...),
    selected_class: int = Form(...),
    current_probs: str = Form(...),
    current_round: int = Form(...),
):
    """Update probabilities based on user selection."""
    try:
        # Validate selected_class
        if not (0 <= selected_class < len(CLASS_NAMES)):
            raise HTTPException(
                status_code=400, detail=f"Invalid selected_class: {selected_class}"
            )

        # Parse current probabilities
        probs_dict = json.loads(current_probs)

        # Convert to the format expected by the Bayesian system
        prob_array = np.zeros(len(CLASS_NAMES))
        for k, v in probs_dict.items():
            if k.isdigit() and int(k) < len(CLASS_NAMES):
                prob_array[int(k)] = float(v)

        # Normalize
        if np.sum(prob_array) > 0:
            prob_array = prob_array / np.sum(prob_array)

        # Calculate likelihood
        likelihood = bayesian_system.calculate_likelihood_matrix(selected_class)

        # Apply Bayes' rule
        updated_probs = prob_array * likelihood

        # Normalize
        if np.sum(updated_probs) > 0:
            updated_probs = updated_probs / np.sum(updated_probs)

        # Convert back to dictionary
        updated_probs_dict = {str(i): float(p) for i, p in enumerate(updated_probs)}

        # Check if we've reached high confidence or max rounds
        max_prob = np.max(updated_probs)
        final_class = int(np.argmax(updated_probs))
        is_final = (max_prob >= CONFIDENCE_THRESHOLD) or (
            current_round >= MAX_DISAMBIGUATION_ROUNDS
        )

        if is_final:
            # Save the final classification
            return {
                "final": True,
                "final_class": final_class,
                "final_class_name": CLASS_NAMES[final_class],
                "final_confidence": float(max_prob),
                "redirect_url": f"/results/{image_path}?class={final_class}&confidence={float(max_prob)}",
            }
        else:
            # Continue disambiguation
            return {
                "final": False,
                "updated_probs": updated_probs_dict,
                "current_round": current_round + 1,
            }
    except HTTPException:
        # Just raise HTTP exceptions as is
        raise
    except Exception as e:
        logging.error(f"Error in disambiguation: {e}")
        logging.error(traceback.format_exc())
        raise HTTPException(
            status_code=500, detail=f"Error in disambiguation: {str(e)}"
        )


@app.get("/results/{image_path:path}", response_class=HTMLResponse)
async def results_page(
    request: Request, image_path: str, class_idx: int = None, confidence: float = None
):
    """Results page after disambiguation."""
    # Convert relative URL path to filesystem path
    if image_path.startswith("/static/"):
        image_path = image_path[8:]  # Remove "/static/" prefix

    file_path = Path("static") / image_path

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")

    # If class_idx and confidence are not provided, get them from classification
    if class_idx is None or confidence is None:
        global model
        if model is None:
            model = load_model()

        result = classify_new_image(
            model,
            str(file_path),
            features_db=None,
            confidence_threshold=CONFIDENCE_THRESHOLD,
        )

        class_idx = int(result["class_name"]) if result["class_name"].isdigit() else 0
        confidence = result["confidence"]

    # Prepare context for template
    context = {
        "request": request,
        "image_path": f"/static/{image_path}",
        "class_idx": class_idx,
        "class_name": CLASS_NAMES[class_idx]
        if class_idx < len(CLASS_NAMES)
        else f"Class {class_idx}",
        "description": CLASS_DESCRIPTIONS.get(str(class_idx), ""),
        "confidence": confidence,
        # Add any additional information like resources, references, etc.
    }

    return templates.TemplateResponse("results.html", context)


# Main entry point
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
