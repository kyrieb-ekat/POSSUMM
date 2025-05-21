# classifier.py
import os
from io import BytesIO
from typing import Optional
from fastapi import UploadFile
from PIL import Image, ImageDraw, ImageFont
import numpy as np

# -- Main classifier function --

def classify_new_image(
    img: Image.Image, 
    model=None,
    confidence_threshold: float = 0.7,
    save_visualization: bool = False,
    image_path: Optional[str] = None,
) -> dict:
    """
    Classifies a given PIL image using the provided model.

    Parameters:
    - img: PIL.Image object to classify
    - model: trained Keras model
    - confidence_threshold: below this, user review is requested
    - save_visualization: whether to save annotated image
    - image_path: original file path (used for naming annotated copy)

    Returns:
    - dict with keys:
        - class_name
        - confidence
        - confidence_scores
        - needs_user_input
    """
    if model is None:
        raise ValueError("Model must be provided for classification")

    # Preprocess image
    img_resized = img.resize((224, 224))
    img_array = np.array(img_resized) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_batch)[0]
    top_idx = int(np.argmax(preds))
    top_confidence = float(preds[top_idx])
    class_name = str(top_idx)
    confidence_scores = {str(i): float(prob) for i, prob in enumerate(preds)}
    needs_user_input = top_confidence < confidence_threshold

    # Optional annotation
    if save_visualization and image_path is not None:
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except:
            font = ImageFont.load_default()

        text = f"Class: {class_name} ({top_confidence:.2f})"
        draw.text((10, 10), text, fill="red", font=font)

        vis_path = image_path.replace(".", "_pred.")
        img.save(vis_path)

    return {
        "class_name": class_name,
        "confidence": top_confidence,
        "confidence_scores": confidence_scores,
        "needs_user_input": needs_user_input
    }

# -- UploadFile wrapper for FastAPI --

def classify(
    upload_file: UploadFile,
    model,
    confidence_threshold: float = 0.7,
    save_visualization: bool = False,
) -> dict:
    """
    Converts FastAPI UploadFile to PIL.Image and calls classify_new_image().
    """
    contents = upload_file.file.read()
    image = Image.open(BytesIO(contents)).convert("RGB")

    return classify_new_image(
        image,
        model=model,
        confidence_threshold=confidence_threshold,
        save_visualization=save_visualization,
        image_path=upload_file.filename
    )


# -- Reference image loader --

REFERENCE_DIR = os.path.join(os.path.dirname(__file__), "..", "reference_images")
REFERENCE_DIR = os.path.abspath(REFERENCE_DIR)

def load_reference_images():
    """
    Loads reference images grouped by class folder.
    Returns: dict[str, list[tuple[str, PIL.Image]]]
    """
    ref_images = {}
    for class_folder in os.listdir(REFERENCE_DIR):
        class_path = os.path.join(REFERENCE_DIR, class_folder)
        if not os.path.isdir(class_path):
            continue

        ref_images[class_folder] = []
        for filename in os.listdir(class_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(class_path, filename)
                try:
                    img = Image.open(image_path).convert("RGB")
                    ref_images[class_folder].append((filename, img))
                except Exception as e:
                    print(f"[WARN] Failed to load {image_path}: {e}")
    return ref_images
