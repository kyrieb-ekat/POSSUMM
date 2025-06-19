import cv2
import numpy as np
import os
from tqdm import tqdm

input_dir = "/Users/kyriebouressa/desktop/possumm/watermark_testing_in/"
output_dir = "/Users/kyriebouressa/desktop/possumm/watermark_testing_out/"
os.makedirs(output_dir, exist_ok=True)

for filename in tqdm(os.listdir(input_dir)):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    path = os.path.join(input_dir, filename)
    img = cv2.imread(path)

    # Step 1: Convert to YCrCb so we can suppress brightness only
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    # Step 2: Apply heavy blur to simulate "background" (includes watermark)
    blur = cv2.GaussianBlur(y, (51, 51), 0)

    # Step 3: Subtract blurred image from original to enhance sharp text
    no_watermark = cv2.addWeighted(y, 1.5, blur, -0.5, 0)

    # Step 4: Merge back and convert to BGR
    merged = cv2.merge([no_watermark, cr, cb])
    cleaned = cv2.cvtColor(merged, cv2.COLOR_YCrCb2BGR)

    out_path = os.path.join(output_dir, filename)
    cv2.imwrite(out_path, cleaned)
