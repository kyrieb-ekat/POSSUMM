from pathlib import Path
import numpy as np
import logging
from interface.query_interface import FeedbackCollector

# Mock model_predict function: returns fixed random probs for demo
def model_predict(image_path: Path) -> np.ndarray:
    # Replace this with your actual model inference code
    probs = np.array([0.3, 0.4, 0.3])
    return probs / probs.sum()

# Mock example_loader for FeedbackCollector
def example_loader(probs: list):
    # In your real case, load representative images for each class weighted by probs
    # Here we just return dummy paths and labels
    example_paths = [Path(f"/path/to/examples/class_{i}.jpg") for i in range(len(probs))]
    labels = [f"Class {chr(65+i)}" for i in range(len(probs))]
    return example_paths, labels

def classify_new_image(
    image_path: Path,
    model_predict,
    feedback_collector,
    confidence_threshold=0.8,
    max_iterations=5,
    logger=None
):
    logger = logger or logging.getLogger(__name__)
    probs = model_predict(image_path)
    logger.info(f"Initial model probs: {probs}")

    iteration = 0
    final_class = np.argmax(probs)

    while probs[final_class] < confidence_threshold and iteration < max_iterations:
        logger.info(f"Low confidence ({probs[final_class]:.2f}), requesting user feedback (iter {iteration+1})")
        user_choice = feedback_collector.get_feedback(probs)
        logger.info(f"User selected: {user_choice}")

        # Simple Bayesian update: boost user choice and renormalize
        updated_probs = np.copy(probs)
        updated_probs[user_choice] += 0.3
        updated_probs = updated_probs / updated_probs.sum()

        probs = updated_probs
        final_class = np.argmax(probs)
        iteration += 1
        logger.info(f"Updated probs: {probs}")

    logger.info(f"Final classification: {final_class} with confidence {probs[final_class]:.2f}")
    return final_class, probs

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("POSSUMM")

    # Create FeedbackCollector
    class_labels = ["Class A", "Class B", "Class C"]
    collector = FeedbackCollector(class_labels, example_loader, logger=logger)

    # Path to user image (replace with actual upload path)
    test_image_path = Path("/path/to/uploaded/image.jpg")

    # Run classification with interactive disambiguation
    final_class, final_probs = classify_new_image(
        test_image_path,
        model_predict,
        collector,
        confidence_threshold=0.75,
        max_iterations=3,
        logger=logger
    )

    print(f"Result: Class {final_class} with probabilities {final_probs}")

    collector.close()
