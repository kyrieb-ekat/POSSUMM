# main.py
import os
from backend.classifier import classify_new_image, load_reference_images

CONFIDENCE_THRESHOLD = 0.75  # Threshold for high-confidence classification

def simulate_user_upload():
    """
    Simulate a user uploading an image.
    Replace this with actual file selection or Flask file upload later.
    """
    return os.path.abspath("sample_uploads/test_neume.png")

def interpret_prediction(probs):
    """
    Interpret class probabilities and determine whether it's confident.
    Returns (best_class, confidence, is_confident)
    """
    best_idx = max(range(len(probs)), key=lambda i: probs[i])
    best_conf = probs[best_idx]
    is_confident = best_conf >= CONFIDENCE_THRESHOLD
    return best_idx, best_conf, is_confident

def display_confidences(probs):
    print("\nClassification Results:")
    for i, prob in enumerate(probs):
        bar = "#" * int(prob * 50)
        print(f"Class {i}: {prob:.2f} | {bar}")

def disambiguation_loop():
    """
    Launch interactive disambiguation.
    """
    print("\nLaunching Disambiguation Protocol...")
    ref_images = load_reference_images()

    # Show sample options (text mode for now)
    print("Please select the sample that most closely resembles your uploaded neume:")
    options = list(ref_images.keys())
    for idx, label in enumerate(options):
        print(f"{idx}: {label}")

    selection = None
    while selection is None:
        try:
            choice = int(input("Enter number of your choice: "))
            if 0 <= choice < len(options):
                selection = options[choice]
            else:
                print("Invalid option.")
        except ValueError:
            print("Please enter a valid number.")

    print(f"You selected: {selection}")
    
    # Simulate reclassification using this new feedback
    print("Recomputing classification using Bayesian update (simulated)...")
    new_probs = [0.1, 0.2, 0.7]  # Placeholder for adjusted result
    display_confidences(new_probs)

    print("✅ Classification complete.")
    return selection

def main():
    # Step 1: Simulate upload
    image_path = simulate_user_upload()
    print(f"Processing uploaded image: {image_path}")

    # Step 2: Classify
    probs = classify_new_image(image_path)

    # Step 3: Interpret result
    best_class, confidence, is_confident = interpret_prediction(probs)
    display_confidences(probs)

    if is_confident:
        print(f"\n✅ Confident classification: Class {best_class} ({confidence:.2f})")
    else:
        print(f"\n⚠️ Low confidence: {confidence:.2f}")
        final_label = disambiguation_loop()
        print(f"Final (user-assisted) classification: {final_label}")

if __name__ == "__main__":
    main()
