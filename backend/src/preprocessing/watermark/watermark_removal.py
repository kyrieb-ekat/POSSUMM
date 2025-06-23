import os

import cv2
from tqdm import tqdm

# === CONFIGURATION ===
input_dir = "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/images"  # Directory of input images
output_dir = "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/cleaned_images"  # Output directory
mask_path = "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/watermark_mask.png"  # Path to your watermark mask

# === SETUP ===
os.makedirs(output_dir, exist_ok=True)
mask = cv2.imread(mask_path, 0)  # Load as grayscale

# Get all image files in the input folder
image_files = [
    f
    for f in os.listdir(input_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
]

# === PROCESSING LOOP ===
for filename in tqdm(image_files, desc="Removing watermarks"):
    input_path = os.path.join(input_dir, filename)
    output_path = os.path.join(output_dir, filename)

    image = cv2.imread(input_path)

    # Check size match
    if image.shape[:2] != mask.shape:
        print(
            f"[!] Skipping {filename}: image size {image.shape[:2]} doesn't match mask {mask.shape}"
        )
        continue

    # Inpaint using Telea method (fast and smooth)
    inpainted = cv2.inpaint(image, mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)

    # Save the cleaned image
    cv2.imwrite(output_path, inpainted)
