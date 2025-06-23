import cv2
import numpy as np

# Load image
image = cv2.imread(
    "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/images/57v.jpg"
)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Select ROI for watermark area
roi = cv2.selectROI(
    "Select Watermark Area", image, fromCenter=False, showCrosshair=True
)
cv2.destroyWindow("Select Watermark Area")
x, y, w, h = roi
roi_hsv = hsv[y : y + h, x : x + w]


# Create window with trackbars
def nothing(x):
    pass


cv2.namedWindow("HSV + Circle Mask Tuner", cv2.WINDOW_NORMAL)
cv2.resizeWindow("HSV + Circle Mask Tuner", 900, 700)

# HSV sliders
cv2.createTrackbar("H min", "HSV + Circle Mask Tuner", 0, 180, nothing)
cv2.createTrackbar("H max", "HSV + Circle Mask Tuner", 180, 180, nothing)
cv2.createTrackbar("S min", "HSV + Circle Mask Tuner", 0, 255, nothing)
cv2.createTrackbar("S max", "HSV + Circle Mask Tuner", 50, 255, nothing)
cv2.createTrackbar("V min", "HSV + Circle Mask Tuner", 100, 255, nothing)
cv2.createTrackbar("V max", "HSV + Circle Mask Tuner", 220, 255, nothing)

# Circle radius sliders (in pixels)
max_radius = min(w, h) // 2
cv2.createTrackbar(
    "Outer Radius", "HSV + Circle Mask Tuner", max_radius, max_radius, nothing
)
cv2.createTrackbar(
    "Inner Radius", "HSV + Circle Mask Tuner", max_radius // 2, max_radius, nothing
)

print("🎛 Adjust sliders for HSV and circle radii. Press 's' to save mask, 'q' to quit.")

while True:
    # Get HSV values
    h_min = cv2.getTrackbarPos("H min", "HSV + Circle Mask Tuner")
    h_max = cv2.getTrackbarPos("H max", "HSV + Circle Mask Tuner")
    s_min = cv2.getTrackbarPos("S min", "HSV + Circle Mask Tuner")
    s_max = cv2.getTrackbarPos("S max", "HSV + Circle Mask Tuner")
    v_min = cv2.getTrackbarPos("V min", "HSV + Circle Mask Tuner")
    v_max = cv2.getTrackbarPos("V max", "HSV + Circle Mask Tuner")

    outer_r = cv2.getTrackbarPos("Outer Radius", "HSV + Circle Mask Tuner")
    inner_r = cv2.getTrackbarPos("Inner Radius", "HSV + Circle Mask Tuner")

    # Ensure inner radius <= outer radius
    if inner_r > outer_r:
        inner_r = outer_r
        cv2.setTrackbarPos("Inner Radius", "HSV + Circle Mask Tuner", inner_r)

    # Build HSV mask inside ROI
    lower = np.array([h_min, s_min, v_min])
    upper = np.array([h_max, s_max, v_max])
    roi_mask_hsv = cv2.inRange(roi_hsv, lower, upper)

    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    roi_mask_clean = cv2.morphologyEx(roi_mask_hsv, cv2.MORPH_OPEN, kernel)
    roi_mask_clean = cv2.morphologyEx(roi_mask_clean, cv2.MORPH_DILATE, kernel)

    # Create circle masks
    center = (w // 2, h // 2)
    mask_circle = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask_circle, center, outer_r, 255, thickness=-1)  # Outer circle filled
    cv2.circle(mask_circle, center, inner_r, 0, thickness=-1)  # Inner circle cut-out

    # Combine HSV mask with ring mask
    combined_mask = cv2.bitwise_and(roi_mask_clean, mask_circle)

    # Place combined mask back into full image mask
    full_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    full_mask[y : y + h, x : x + w] = combined_mask

    # Preview: overlay mask in red on original
    preview = image.copy()
    preview[full_mask > 0] = [0, 0, 255]

    cv2.imshow("HSV + Circle Mask Tuner", preview)

    key = cv2.waitKey(100)
    if key == ord("s"):
        cv2.imwrite("watermark_mask.png", full_mask)
        print("✅ Mask saved as 'watermark_mask.png'")
    elif key == ord("q"):
        break

cv2.destroyAllWindows()
