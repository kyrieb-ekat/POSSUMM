import os

import cv2
import numpy as np
from tqdm import tqdm  # install with `pip install tqdm` if needed

# === Paths (as you specified) ===
image_folder = (
    "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/images"
)
mask_folder = (
    "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/masks"
)
output_folder = "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/cleaned_images"

# === Ensure output folder exists ===
os.makedirs(output_folder, exist_ok=True)

# === Inpainting settings ===
dilate_kernel = np.ones((7, 7), np.uint8)
inpaint_radius = 3
inpaint_passes = 3

# === Load shared mask once ===
shared_mask_path = os.path.join(mask_folder, "watermark_mask2.png")
shared_mask = cv2.imread(shared_mask_path, 0)

if shared_mask is None:
    raise FileNotFoundError(f"❌ Could not load shared mask: {shared_mask_path}")

# === Get list of image files ===
image_files = [
    f
    for f in os.listdir(image_folder)
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
]

# === Run batch inpainting ===
for filename in tqdm(image_files, desc="Inpainting images"):
    image_path = os.path.join(image_folder, filename)
    out_path = os.path.join(output_folder, filename)

    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Could not load image: {image_path}")
        continue

    # Resize mask to match image if necessary
    if shared_mask.shape != image.shape[:2]:
        mask_resized = cv2.resize(
            shared_mask,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        mask_resized = shared_mask

    # Dilate mask to smooth/expand inpainting area
    mask_dilated = cv2.dilate(mask_resized, dilate_kernel, iterations=1)

    # Multi-pass inpainting
    inpainted = image.copy()
    for _ in range(inpaint_passes):
        inpainted = cv2.inpaint(
            inpainted, mask_dilated, inpaint_radius, cv2.INPAINT_TELEA
        )

    # Save result
    cv2.imwrite(out_path, inpainted)

print("✅ Batch inpainting complete. Output saved to:", output_folder)
