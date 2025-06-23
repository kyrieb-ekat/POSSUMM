import cv2
import numpy as np

# Load image
img = cv2.imread(
    "/Users/ekaterina/Documents/POSSUMM/backend/src/preprocessing/watermark/images/57v.jpg"
)
h, w = img.shape[:2]

# Initial zoom state
zoom = 1.0
zoom_step = 0.1
zoom_min = 0.5
zoom_max = 5.0

# Pan offset
offset_x = 0
offset_y = 0
pan_step = 50


# Mouse click callback
def click_callback(event, x, y, flags, param):
    global offset_x, offset_y, zoom
    if event == cv2.EVENT_LBUTTONDOWN:
        # Convert from displayed (zoomed/panned) coordinates back to original image coords
        img_x = int((x + offset_x) / zoom)
        img_y = int((y + offset_y) / zoom)

        if 0 <= img_x < w and 0 <= img_y < h:
            bgr = img[img_y, img_x]
            hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            print(f"🖱️ Clicked at image coords ({img_x}, {img_y})")
            print(f"   BGR: {bgr}  →  HSV: {hsv}")


cv2.namedWindow("Zoom Viewer", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Zoom Viewer", click_callback)

print("🔍 Use +/- to zoom, arrow keys to pan, click to sample HSV, ESC to quit.")

while True:
    # Compute view window
    view_w = int(w / zoom)
    view_h = int(h / zoom)

    # Clamp offsets
    offset_x = max(0, min(offset_x, w - view_w))
    offset_y = max(0, min(offset_y, h - view_h))

    # Crop and resize to simulate zooming
    cropped = img[offset_y : offset_y + view_h, offset_x : offset_x + view_w]
    display = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

    cv2.imshow("Zoom Viewer", display)
    key = cv2.waitKey(20) & 0xFF

    # Zoom controls
    if key == ord("+") or key == ord("="):
        zoom = min(zoom + zoom_step, zoom_max)
    elif key == ord("-") or key == ord("_"):
        zoom = max(zoom - zoom_step, zoom_min)

    # Pan controls
    elif key == 81:  # left arrow
        offset_x -= pan_step
    elif key == 82:  # up arrow
        offset_y -= pan_step
    elif key == 83:  # right arrow
        offset_x += pan_step
    elif key == 84:  # down arrow
        offset_y += pan_step

    # Quit
    elif key == 27:  # ESC
        break

cv2.destroyAllWindows()
