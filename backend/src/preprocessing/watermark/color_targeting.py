import os

import cv2
import numpy as np
from tqdm import tqdm

# === Paths ===
image_folder = (
    "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/images"
)
output_folder = "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/cleaned_images"
os.makedirs(output_folder, exist_ok=True)

# === Aggressive HSV watermark detection ranges ===
range_1_lower = np.array([15, 60, 100])
range_1_upper = np.array([22, 110, 170])

range_2_lower = np.array([14, 45, 100])
range_2_upper = np.array([22, 70, 195])


def get_mode_color(img, mask):
    bg_pixels = img[mask == 0].reshape(-1, 3)
    if len(bg_pixels) == 0:
        return np.array([255, 255, 255], dtype=np.uint8)
    return np.median(bg_pixels, axis=0).astype(np.uint8)


def replace_mask_with_color(img, mask, fill_color):
    result = img.copy()
    result[mask > 0] = fill_color
    return result


# === Process images ===
image_files = [
    f
    for f in os.listdir(image_folder)
    if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff"))
]

for filename in tqdm(image_files, desc="Aggressive HSV watermark removal"):
    image_path = os.path.join(image_folder, filename)
    out_path = os.path.join(output_folder, filename)

    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Could not read image: {filename}")
        continue

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Create both masks
    mask1 = cv2.inRange(hsv, range_1_lower, range_1_upper)
    mask2 = cv2.inRange(hsv, range_2_lower, range_2_upper)
    combined_mask = cv2.bitwise_or(mask1, mask2)

    # Clean up
    kernel = np.ones((3, 3), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
    combined_mask = cv2.dilate(combined_mask, kernel, iterations=1)

    # Sample background
    bg_color = get_mode_color(image, combined_mask)

    # Fill in watermark
    cleaned = replace_mask_with_color(image, combined_mask, bg_color)

    # Save
    cv2.imwrite(out_path, cleaned)

print("✅ Done! Aggressive HSV watermark removal completed.")
