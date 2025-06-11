# modernized_classifier.py
"""
Updated classification pipeline for POSSUMM dual-pathway architecture.
Integrates with working_dual_pathway.py model and supports 4-class classification
with confidence-based disambiguation triggering.
"""

import os
import pickle
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf
from fastapi import UploadFile
from PIL import Image, ImageDraw, ImageFont

# Feature extraction imports (you'll need to add these based on your preprocessing)
try:
    from feature_extraction import extract_paleographic_features
except ImportError:
    print("Warning: feature_extraction module not found. Feature extraction disabled.")
    extract_paleographic_features = None

# Model imports
try:
    from working_dual_pathway import create_dual_pathway_model
except ImportError:
    print("Warning: working_dual_pathway module not found")
    create_dual_pathway_model = None

# Disambiguation system
try:
    from training.iterative_disambiguation import BayesianQueryByExample
except ImportError:
    print("Warning: BayesianQueryByExample not found. Disambiguation disabled.")
    BayesianQueryByExample = None

# Disable PIL decompression bomb warning
Image.MAX_IMAGE_PIXELS = None


class ModernizedClassifier:
    """
    Updated classifier for 4-class medieval manuscript classification
    with dual-pathway architecture and confidence-based disambiguation.
    """

    # Updated class mappings for 4-class system (ambiguous excluded)
    CLASS_NAMES = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}

    CLASS_DISPLAY_NAMES = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.65,
        use_features: bool = True,
        num_features: int = 6,
        disambiguation_enabled: bool = True,
        reference_images_dir: Optional[str] = None,
    ):
        """
        Initialize the modernized classifier.

        Args:
            model_path: Path to trained dual-pathway model
            confidence_threshold: Threshold below which disambiguation is triggered
            use_features: Whether to use extracted paleographic features
            num_features: Number of paleographic features expected
            disambiguation_enabled: Whether to enable disambiguation system
            reference_images_dir: Directory containing reference images for disambiguation
        """
        self.confidence_threshold = confidence_threshold
        self.use_features = use_features
        self.num_features = num_features
        self.disambiguation_enabled = disambiguation_enabled
        self.reference_images_dir = reference_images_dir

        # Load the dual-pathway model
        self.model = self._load_model(model_path)

        # Initialize disambiguation system if enabled
        self.disambiguation_system = None
        if disambiguation_enabled and BayesianQueryByExample:
            self.disambiguation_system = BayesianQueryByExample(
                num_classes=4,
                confidence_threshold=confidence_threshold,
                max_iterations=5,
            )

        # Load reference images for disambiguation
        self.reference_images = self._load_reference_images()

        print(f"Modernized classifier initialized:")
        print(f"  Classes: {len(self.CLASS_NAMES)} ({list(self.CLASS_NAMES.values())})")
        print(f"  Confidence threshold: {confidence_threshold}")
        print(f"  Feature extraction: {use_features}")
        print(f"  Disambiguation: {disambiguation_enabled}")

    def _load_model(self, model_path: Optional[str]) -> tf.keras.Model:
        """Load the dual-pathway model."""
        if model_path and os.path.exists(model_path):
            try:
                # Try loading a complete model first
                model = tf.keras.models.load_model(model_path)
                print(f"Loaded complete model from: {model_path}")
                return model
            except Exception as e:
                print(f"Could not load complete model: {e}")

        # Create model architecture and load weights if available
        if create_dual_pathway_model:
            model = create_dual_pathway_model(
                architecture="resnet50",
                use_features=self.use_features,
                num_features=self.num_features,
                num_classes=4,  # 4-class system
                input_shape=(224, 224, 3),
            )

            # Try to load weights if model_path is provided
            if model_path and os.path.exists(model_path):
                try:
                    model.load_weights(model_path)
                    print(f"Loaded model weights from: {model_path}")
                except Exception as e:
                    print(f"Could not load weights: {e}")
                    print("Using model with random weights")
            else:
                print("No model path provided, using model with random weights")

            # Compile the model
            model.compile(
                optimizer="adam",
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
            )

            return model
        else:
            raise ValueError("Could not create or load model")

    def _load_reference_images(self) -> Dict[str, List[Tuple[str, Image.Image]]]:
        """Load reference images for disambiguation."""
        if not self.reference_images_dir or not os.path.exists(
            self.reference_images_dir
        ):
            print("No reference images directory found")
            return {}

        ref_images = {}

        # Updated for 4-class system
        class_folders = ["st_gall", "hispanic", "beneventan", "square"]

        for class_folder in class_folders:
            class_path = os.path.join(self.reference_images_dir, class_folder)
            if not os.path.isdir(class_path):
                continue

            ref_images[class_folder] = []
            for filename in os.listdir(class_path):
                if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                    image_path = os.path.join(class_path, filename)
                    try:
                        img = Image.open(image_path).convert("RGB")
                        ref_images[class_folder].append((filename, img))
                    except Exception as e:
                        print(f"[WARN] Failed to load {image_path}: {e}")

        print(
            f"Loaded reference images: {sum(len(images) for images in ref_images.values())} total"
        )
        return ref_images

    def extract_features(self, img: Image.Image) -> Optional[np.ndarray]:
        """
        Extract paleographic features from the image.

        Args:
            img: PIL Image to extract features from

        Returns:
            Feature vector as numpy array, or None if extraction fails
        """
        if not self.use_features or not extract_paleographic_features:
            return None

        try:
            # Extract the 6 paleographic features used in training
            features = extract_paleographic_features(img)

            # Expected features: staffline_confidence, text_ratio, top_margin,
            # bottom_margin, left_margin, right_margin
            if len(features) != self.num_features:
                print(
                    f"Warning: Expected {self.num_features} features, got {len(features)}"
                )
                return None

            return np.array(features, dtype=np.float32)

        except Exception as e:
            print(f"Feature extraction failed: {e}")
            return None

    def preprocess_image(self, img: Image.Image) -> np.ndarray:
        """
        Preprocess image for model input.

        Args:
            img: PIL Image to preprocess

        Returns:
            Preprocessed image array
        """
        # Resize to model input size
        img_resized = img.resize((224, 224))

        # Convert to array and normalize
        img_array = np.array(img_resized) / 255.0

        # Add batch dimension
        img_batch = np.expand_dims(img_array, axis=0)

        return img_batch

    def predict_with_model(
        self, img: Image.Image
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Get model predictions for the image.

        Args:
            img: PIL Image to classify

        Returns:
            Tuple of (predictions, features) where features may be None
        """
        # Preprocess image
        img_batch = self.preprocess_image(img)

        # Extract features if enabled
        features = None
        if self.use_features:
            features = self.extract_features(img)

        # Make prediction
        if self.use_features and features is not None:
            # Dual-pathway prediction
            features_batch = np.expand_dims(features, axis=0)
            predictions = self.model.predict([img_batch, features_batch], verbose=0)[0]
        else:
            # Single pathway prediction (image only)
            predictions = self.model.predict(img_batch, verbose=0)[0]

        return predictions, features

    def classify_image(
        self,
        img: Image.Image,
        save_visualization: bool = False,
        image_path: Optional[str] = None,
        enable_disambiguation: bool = True,
    ) -> Dict[str, Any]:
        """
        Classify a medieval manuscript image using the dual-pathway model.

        Args:
            img: PIL Image to classify
            save_visualization: Whether to save annotated image
            image_path: Original file path for naming annotated copy
            enable_disambiguation: Whether to trigger disambiguation if confidence is low

        Returns:
            Classification results dictionary
        """
        # Get model predictions
        predictions, features = self.predict_with_model(img)

        # Extract results
        top_idx = int(np.argmax(predictions))
        top_confidence = float(predictions[top_idx])
        class_name = self.CLASS_NAMES[top_idx]
        display_name = self.CLASS_DISPLAY_NAMES[top_idx]

        # Create confidence scores dictionary
        confidence_scores = {}
        for i, prob in enumerate(predictions):
            confidence_scores[self.CLASS_NAMES[i]] = float(prob)

        # Determine if disambiguation is needed
        needs_disambiguation = (
            top_confidence < self.confidence_threshold
            and self.disambiguation_enabled
            and enable_disambiguation
        )

        # Base results
        results = {
            "class_name": class_name,
            "display_name": display_name,
            "class_index": top_idx,
            "confidence": top_confidence,
            "confidence_scores": confidence_scores,
            "needs_disambiguation": needs_disambiguation,
            "features_used": features is not None,
            "pathway": "dual" if features is not None else "single",
        }

        # Add feature information if available
        if features is not None:
            results["extracted_features"] = {
                "staffline_confidence": float(features[0]),
                "text_ratio": float(features[1]),
                "top_margin": float(features[2]),
                "bottom_margin": float(features[3]),
                "left_margin": float(features[4]),
                "right_margin": float(features[5]),
            }

        # Trigger disambiguation if needed
        if needs_disambiguation and self.disambiguation_system:
            print(
                f"Low confidence ({top_confidence:.3f}), triggering disambiguation..."
            )

            try:
                # Run disambiguation process
                final_class, final_confidence, history = self.run_disambiguation(
                    predictions, img
                )

                # Update results with disambiguation outcome
                results.update(
                    {
                        "disambiguation_used": True,
                        "original_prediction": {
                            "class_name": class_name,
                            "confidence": top_confidence,
                        },
                        "final_class_name": self.CLASS_NAMES[final_class],
                        "final_display_name": self.CLASS_DISPLAY_NAMES[final_class],
                        "final_confidence": final_confidence,
                        "disambiguation_iterations": len(history),
                    }
                )

                # Override main results with disambiguation outcome
                results["class_name"] = self.CLASS_NAMES[final_class]
                results["display_name"] = self.CLASS_DISPLAY_NAMES[final_class]
                results["class_index"] = final_class
                results["confidence"] = final_confidence

            except Exception as e:
                print(f"Disambiguation failed: {e}")
                results["disambiguation_used"] = False
                results["disambiguation_error"] = str(e)
        else:
            results["disambiguation_used"] = False

        # Save visualization if requested
        if save_visualization and image_path:
            self._save_visualization(img, results, image_path)

        return results

    def run_disambiguation(
        self, initial_predictions: np.ndarray, query_image: Image.Image
    ) -> Tuple[int, float, List[Dict[str, Any]]]:
        """
        Run the disambiguation process using Bayesian Query-by-Example.

        Args:
            initial_predictions: Initial model predictions
            query_image: Image being classified

        Returns:
            Tuple of (final_class, final_confidence, iteration_history)
        """
        if not self.disambiguation_system:
            raise ValueError("Disambiguation system not initialized")

        def query_callback(iteration: int) -> List[str]:
            """Select reference images for human comparison."""
            # Get top 2 most likely classes
            top_classes = np.argsort(initial_predictions)[-2:][::-1]

            selected_images = []
            for class_idx in top_classes:
                class_name = (
                    list(self.CLASS_NAMES.values())[class_idx].lower().replace(" ", "_")
                )

                if class_name in self.reference_images:
                    # Select 1-2 representative images per class
                    class_images = self.reference_images[class_name]
                    if class_images:
                        # For now, just select the first image
                        # In a real implementation, you'd show these to the user
                        selected_images.extend([img[0] for img in class_images[:1]])

            return selected_images if selected_images else ["no_reference"]

        def feedback_callback(examples: List[str]) -> int:
            """
            Simulate human feedback for disambiguation.
            In a real implementation, this would present images to a human expert.
            """
            # For now, simulate feedback based on highest initial prediction
            # In practice, this would be human input
            return int(np.argmax(initial_predictions))

        # Run disambiguation
        final_class, final_confidence, history = (
            self.disambiguation_system.run_disambiguation(
                initial_predictions, query_callback, feedback_callback
            )
        )

        return final_class, final_confidence, history

    def _save_visualization(
        self, img: Image.Image, results: Dict[str, Any], image_path: str
    ) -> None:
        """Save annotated image with classification results."""
        try:
            # Create a copy for annotation
            annotated_img = img.copy()
            draw = ImageDraw.Draw(annotated_img)

            # Try to load a font
            try:
                font = ImageFont.truetype("arial.ttf", 24)
                small_font = ImageFont.truetype("arial.ttf", 18)
            except:
                font = ImageFont.load_default()
                small_font = ImageFont.load_default()

            # Main prediction text
            confidence = results["confidence"]
            display_name = results["display_name"]
            pathway = results["pathway"]

            main_text = f"{display_name} ({confidence:.2f})"

            # Color coding based on confidence
            if confidence >= 0.8:
                color = "green"
            elif confidence >= self.confidence_threshold:
                color = "orange"
            else:
                color = "red"

            # Draw main prediction
            draw.text((10, 10), main_text, fill=color, font=font)

            # Add pathway information
            pathway_text = f"Pathway: {pathway}"
            draw.text((10, 40), pathway_text, fill="blue", font=small_font)

            # Add disambiguation info if used
            if results.get("disambiguation_used", False):
                disambig_text = "Disambiguation applied"
                draw.text((10, 65), disambig_text, fill="purple", font=small_font)

                if "original_prediction" in results:
                    orig = results["original_prediction"]
                    orig_text = (
                        f"Original: {orig['class_name']} ({orig['confidence']:.2f})"
                    )
                    draw.text((10, 90), orig_text, fill="gray", font=small_font)

            # Save annotated image
            vis_path = image_path.replace(".", "_classified.")
            annotated_img.save(vis_path)
            print(f"Visualization saved to: {vis_path}")

        except Exception as e:
            print(f"Could not save visualization: {e}")


# Updated API functions for compatibility with existing code
def classify_new_image(
    img: Image.Image,
    model=None,
    confidence_threshold: float = 0.65,
    save_visualization: bool = False,
    image_path: Optional[str] = None,
) -> dict:
    """
    Compatibility function for existing API.
    Updated to use ModernizedClassifier.
    """
    # Create classifier instance
    # In practice, you'd want to cache this
    classifier = ModernizedClassifier(
        confidence_threshold=confidence_threshold,
        disambiguation_enabled=False,  # Disable for simple API compatibility
    )

    # Classify image
    results = classifier.classify_image(
        img=img,
        save_visualization=save_visualization,
        image_path=image_path,
        enable_disambiguation=False,
    )

    # Convert to legacy format for compatibility
    legacy_results = {
        "class_name": results["class_name"],
        "confidence": results["confidence"],
        "confidence_scores": results["confidence_scores"],
        "needs_user_input": results["needs_disambiguation"],
    }

    return legacy_results


def classify(
    upload_file: UploadFile,
    model,
    confidence_threshold: float = 0.65,
    save_visualization: bool = False,
) -> dict:
    """
    Compatibility function for FastAPI UploadFile.
    """
    contents = upload_file.file.read()
    image = Image.open(BytesIO(contents)).convert("RGB")

    return classify_new_image(
        image,
        model=model,
        confidence_threshold=confidence_threshold,
        save_visualization=save_visualization,
        image_path=upload_file.filename,
    )


# Reference images loader (updated for 4-class system)
REFERENCE_DIR = os.path.join(os.path.dirname(__file__), "..", "reference_images")
REFERENCE_DIR = os.path.abspath(REFERENCE_DIR)


def load_reference_images():
    """
    Load reference images grouped by class folder.
    Updated for 4-class system.
    """
    ref_images = {}

    # Updated class folders (removed ambiguous)
    expected_classes = ["st_gall", "hispanic", "beneventan", "square"]

    for class_folder in expected_classes:
        class_path = os.path.join(REFERENCE_DIR, class_folder)
        if not os.path.isdir(class_path):
            print(f"Warning: Reference class folder not found: {class_path}")
            continue

        ref_images[class_folder] = []
        for filename in os.listdir(class_path):
            if filename.lower().endswith((".png", ".jpg", ".jpeg")):
                image_path = os.path.join(class_path, filename)
                try:
                    img = Image.open(image_path).convert("RGB")
                    ref_images[class_folder].append((filename, img))
                except Exception as e:
                    print(f"[WARN] Failed to load {image_path}: {e}")

    return ref_images


# Example usage
if __name__ == "__main__":
    print("Testing modernized classifier...")

    # Initialize classifier
    classifier = ModernizedClassifier(
        confidence_threshold=0.65, use_features=True, disambiguation_enabled=True
    )

    print("✅ Modernized classifier initialized successfully!")
    print(f"Model parameters: {classifier.model.count_params():,}")
    print(f"Classes: {list(classifier.CLASS_NAMES.values())}")
