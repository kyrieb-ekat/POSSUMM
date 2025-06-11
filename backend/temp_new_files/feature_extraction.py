# feature_extraction.py
"""
Real-time paleographic feature extraction for POSSUMM classification.
Extracts the same 6 features used during training for consistency.
"""

import logging
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def extract_paleographic_features(img: Image.Image) -> List[float]:
    """
    Extract the 6 paleographic features used in dual-pathway training.

    Features extracted:
    1. staffline_confidence: Strength of horizontal line detection
    2. text_ratio: Ratio of text/ink pixels to total pixels
    3. top_margin: Relative size of top margin
    4. bottom_margin: Relative size of bottom margin
    5. left_margin: Relative size of left margin
    6. right_margin: Relative size of right margin

    Args:
        img: PIL Image in RGB format

    Returns:
        List of 6 feature values as floats
    """
    try:
        # Convert PIL to OpenCV format
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        # Feature 1: Staff line confidence
        staffline_confidence = detect_staffline_confidence(gray)

        # Feature 2: Text ratio
        text_ratio = calculate_text_ratio(gray)

        # Features 3-6: Margin measurements
        margins = calculate_margins(gray)
        top_margin = margins["top"]
        bottom_margin = margins["bottom"]
        left_margin = margins["left"]
        right_margin = margins["right"]

        features = [
            staffline_confidence,
            text_ratio,
            top_margin,
            bottom_margin,
            left_margin,
            right_margin,
        ]

        # Ensure all features are valid floats
        features = [
            float(f) if not np.isnan(f) and not np.isinf(f) else 0.0 for f in features
        ]

        logger.debug(f"Extracted features: {features}")
        return features

    except Exception as e:
        logger.error(f"Feature extraction failed: {e}")
        # Return default features if extraction fails
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def detect_staffline_confidence(gray: np.ndarray) -> float:
    """
    Detect horizontal staff lines and return confidence score.

    Args:
        gray: Grayscale image array

    Returns:
        Confidence score for staff line presence (0.0 to 1.0)
    """
    try:
        height, width = gray.shape

        # Apply binary thresholding to enhance lines
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Invert so text/lines are white
        binary = cv2.bitwise_not(binary)

        # Create horizontal kernel for line detection
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width // 20, 1))

        # Detect horizontal lines
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)

        # Calculate confidence based on detected line pixels
        line_pixels = np.sum(horizontal_lines > 0)
        total_pixels = height * width

        # Normalize and apply reasonable bounds
        confidence = min(line_pixels / (total_pixels * 0.1), 1.0)

        return confidence

    except Exception as e:
        logger.error(f"Staff line detection failed: {e}")
        return 0.0


def calculate_text_ratio(gray: np.ndarray) -> float:
    """
    Calculate the ratio of text/ink pixels to total pixels.

    Args:
        gray: Grayscale image array

    Returns:
        Text ratio (0.0 to 1.0)
    """
    try:
        # Apply Otsu thresholding to separate text from background
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Count dark pixels (text/ink)
        text_pixels = np.sum(binary == 0)
        total_pixels = gray.size

        # Calculate ratio
        text_ratio = text_pixels / total_pixels

        return min(text_ratio, 1.0)

    except Exception as e:
        logger.error(f"Text ratio calculation failed: {e}")
        return 0.0


def calculate_margins(gray: np.ndarray) -> dict:
    """
    Calculate relative margin sizes by detecting content boundaries.

    Args:
        gray: Grayscale image array

    Returns:
        Dictionary with margin ratios for each side
    """
    try:
        height, width = gray.shape

        # Apply thresholding to find content
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Invert so content is white
        binary = cv2.bitwise_not(binary)

        # Find content boundaries by looking for first/last rows/columns with significant content

        # Top margin: find first row with content
        row_sums = np.sum(binary, axis=1)
        content_threshold = width * 0.02  # Require at least 2% of row to have content

        top_content_row = 0
        for i, row_sum in enumerate(row_sums):
            if row_sum > content_threshold:
                top_content_row = i
                break

        # Bottom margin: find last row with content
        bottom_content_row = height - 1
        for i in range(height - 1, -1, -1):
            if row_sums[i] > content_threshold:
                bottom_content_row = i
                break

        # Left margin: find first column with content
        col_sums = np.sum(binary, axis=0)
        content_threshold = height * 0.02

        left_content_col = 0
        for i, col_sum in enumerate(col_sums):
            if col_sum > content_threshold:
                left_content_col = i
                break

        # Right margin: find last column with content
        right_content_col = width - 1
        for i in range(width - 1, -1, -1):
            if col_sums[i] > content_threshold:
                right_content_col = i
                break

        # Calculate margin ratios
        top_margin = top_content_row / height if height > 0 else 0.0
        bottom_margin = (
            (height - bottom_content_row - 1) / height if height > 0 else 0.0
        )
        left_margin = left_content_col / width if width > 0 else 0.0
        right_margin = (width - right_content_col - 1) / width if width > 0 else 0.0

        return {
            "top": min(top_margin, 1.0),
            "bottom": min(bottom_margin, 1.0),
            "left": min(left_margin, 1.0),
            "right": min(right_margin, 1.0),
        }

    except Exception as e:
        logger.error(f"Margin calculation failed: {e}")
        return {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}


def extract_enhanced_features(img: Image.Image) -> dict:
    """
    Extract enhanced feature set for future neume-spotting integration.

    Args:
        img: PIL Image in RGB format

    Returns:
        Dictionary with comprehensive feature analysis
    """
    try:
        # Get basic paleographic features
        basic_features = extract_paleographic_features(img)

        # Convert to OpenCV
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

        # Additional analysis for future neume detection
        contour_analysis = analyze_contours(gray)
        line_analysis = analyze_line_structure(gray)
        texture_analysis = analyze_texture(gray)

        return {
            "basic_features": {
                "staffline_confidence": basic_features[0],
                "text_ratio": basic_features[1],
                "top_margin": basic_features[2],
                "bottom_margin": basic_features[3],
                "left_margin": basic_features[4],
                "right_margin": basic_features[5],
            },
            "contour_analysis": contour_analysis,
            "line_analysis": line_analysis,
            "texture_analysis": texture_analysis,
        }

    except Exception as e:
        logger.error(f"Enhanced feature extraction failed: {e}")
        return {
            "basic_features": {
                f: 0.0
                for f in [
                    "staffline_confidence",
                    "text_ratio",
                    "top_margin",
                    "bottom_margin",
                    "left_margin",
                    "right_margin",
                ]
            },
            "contour_analysis": {},
            "line_analysis": {},
            "texture_analysis": {},
        }


def analyze_contours(gray: np.ndarray) -> dict:
    """
    Analyze contours for potential neume shapes.
    Prepares groundwork for future neume detection integration.

    Args:
        gray: Grayscale image array

    Returns:
        Dictionary with contour analysis metrics
    """
    try:
        # Apply binary thresholding
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Find contours
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            return {"num_contours": 0, "avg_area": 0.0, "neume_candidates": 0}

        # Analyze contour properties
        areas = [cv2.contourArea(c) for c in contours]
        perimeters = [cv2.arcLength(c, True) for c in contours]

        # Filter for potential neume-sized objects
        # Neumes are typically small, compact shapes
        min_area = 10  # Minimum pixels for a neume
        max_area = 1000  # Maximum pixels for a neume

        neume_candidates = 0
        for area, perimeter in zip(areas, perimeters):
            if min_area <= area <= max_area:
                # Check compactness (4π*area/perimeter²)
                if perimeter > 0:
                    compactness = (4 * np.pi * area) / (perimeter**2)
                    if 0.1 <= compactness <= 0.9:  # Reasonable compactness for neumes
                        neume_candidates += 1

        return {
            "num_contours": len(contours),
            "avg_area": np.mean(areas) if areas else 0.0,
            "neume_candidates": neume_candidates,
            "contour_density": len(contours) / (gray.shape[0] * gray.shape[1]),
        }

    except Exception as e:
        logger.error(f"Contour analysis failed: {e}")
        return {
            "num_contours": 0,
            "avg_area": 0.0,
            "neume_candidates": 0,
            "contour_density": 0.0,
        }


def analyze_line_structure(gray: np.ndarray) -> dict:
    """
    Analyze line structure for staff detection and text lines.

    Args:
        gray: Grayscale image array

    Returns:
        Dictionary with line structure metrics
    """
    try:
        # Apply binary thresholding
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = cv2.bitwise_not(binary)  # Invert so lines are white

        height, width = gray.shape

        # Detect horizontal lines (staff lines)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width // 30, 1))
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)

        # Count horizontal line segments
        h_contours, _ = cv2.findContours(
            horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Filter for actual line segments
        line_segments = []
        for contour in h_contours:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            if aspect_ratio > 5:  # Long, thin shapes are likely lines
                line_segments.append((x, y, w, h))

        # Detect vertical lines (rare in manuscripts but can indicate margins)
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, height // 30))
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
        v_contours, _ = cv2.findContours(
            vertical_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        return {
            "horizontal_lines": len(line_segments),
            "vertical_lines": len(v_contours),
            "line_coverage": np.sum(horizontal_lines > 0) / (height * width),
            "avg_line_length": np.mean([w for _, _, w, _ in line_segments])
            if line_segments
            else 0.0,
        }

    except Exception as e:
        logger.error(f"Line structure analysis failed: {e}")
        return {
            "horizontal_lines": 0,
            "vertical_lines": 0,
            "line_coverage": 0.0,
            "avg_line_length": 0.0,
        }


def analyze_texture(gray: np.ndarray) -> dict:
    """
    Analyze texture features that may indicate script style.

    Args:
        gray: Grayscale image array

    Returns:
        Dictionary with texture metrics
    """
    try:
        # Calculate basic texture measures

        # Standard deviation (measure of contrast)
        std_dev = np.std(gray)

        # Edge density using Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size

        # Local binary pattern-like measure
        # Calculate difference with neighboring pixels
        height, width = gray.shape

        if height > 2 and width > 2:
            # Calculate differences with 4-connected neighbors
            diff_up = np.abs(gray[1:, :].astype(int) - gray[:-1, :].astype(int))
            diff_left = np.abs(gray[:, 1:].astype(int) - gray[:, :-1].astype(int))

            texture_variation = (np.mean(diff_up) + np.mean(diff_left)) / 2
        else:
            texture_variation = 0.0

        # Entropy as a measure of information content
        hist, _ = np.histogram(gray, bins=256, range=(0, 256))
        hist = hist + 1e-10  # Avoid log(0)
        prob = hist / np.sum(hist)
        entropy = -np.sum(prob * np.log2(prob))

        return {
            "contrast": float(std_dev),
            "edge_density": float(edge_density),
            "texture_variation": float(texture_variation),
            "entropy": float(entropy),
        }

    except Exception as e:
        logger.error(f"Texture analysis failed: {e}")
        return {
            "contrast": 0.0,
            "edge_density": 0.0,
            "texture_variation": 0.0,
            "entropy": 0.0,
        }


def validate_features(features: List[float]) -> bool:
    """
    Validate that extracted features are reasonable.

    Args:
        features: List of feature values

    Returns:
        True if features pass validation
    """
    if len(features) != 6:
        logger.warning(f"Expected 6 features, got {len(features)}")
        return False

    # Check for invalid values
    for i, feature in enumerate(features):
        if not isinstance(feature, (int, float)):
            logger.warning(f"Feature {i} is not numeric: {feature}")
            return False

        if np.isnan(feature) or np.isinf(feature):
            logger.warning(f"Feature {i} is invalid: {feature}")
            return False

        # Basic range checks (features should be between 0 and 1 for most cases)
        if i == 0:  # staffline_confidence
            if not 0 <= feature <= 1:
                logger.warning(f"Staffline confidence out of range: {feature}")
        elif i == 1:  # text_ratio
            if not 0 <= feature <= 1:
                logger.warning(f"Text ratio out of range: {feature}")
        else:  # margins
            if not 0 <= feature <= 1:
                logger.warning(f"Margin {i - 2} out of range: {feature}")

    return True


# Testing and debugging functions
def visualize_feature_extraction(
    img: Image.Image, save_path: Optional[str] = None
) -> Image.Image:
    """
    Create a visualization of the feature extraction process.

    Args:
        img: Input PIL Image
        save_path: Optional path to save visualization

    Returns:
        PIL Image with feature extraction visualization
    """
    try:
        import matplotlib.patches as patches
        import matplotlib.pyplot as plt

        # Extract features and enhanced analysis
        features = extract_paleographic_features(img)
        enhanced = extract_enhanced_features(img)

        # Convert to OpenCV for analysis visualization
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("POSSUMM Feature Extraction Analysis", fontsize=16)

        # Original image
        axes[0, 0].imshow(img)
        axes[0, 0].set_title("Original Image")
        axes[0, 0].axis("off")

        # Staff line detection
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = cv2.bitwise_not(binary)
        width = gray.shape[1]
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width // 20, 1))
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)

        axes[0, 1].imshow(horizontal_lines, cmap="gray")
        axes[0, 1].set_title(f"Staff Lines (conf: {features[0]:.3f})")
        axes[0, 1].axis("off")

        # Text ratio visualization
        _, text_binary = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        axes[0, 2].imshow(text_binary, cmap="gray")
        axes[0, 2].set_title(f"Text Detection (ratio: {features[1]:.3f})")
        axes[0, 2].axis("off")

        # Margin analysis
        margins = enhanced["basic_features"]
        height, width = gray.shape

        # Draw margin boundaries
        margin_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

        # Calculate pixel boundaries
        top_px = int(margins["top_margin"] * height)
        bottom_px = int((1 - margins["bottom_margin"]) * height)
        left_px = int(margins["left_margin"] * width)
        right_px = int((1 - margins["right_margin"]) * width)

        # Draw margin lines
        cv2.line(margin_vis, (0, top_px), (width, top_px), (255, 0, 0), 2)
        cv2.line(margin_vis, (0, bottom_px), (width, bottom_px), (255, 0, 0), 2)
        cv2.line(margin_vis, (left_px, 0), (left_px, height), (255, 0, 0), 2)
        cv2.line(margin_vis, (right_px, 0), (right_px, height), (255, 0, 0), 2)

        axes[1, 0].imshow(margin_vis)
        axes[1, 0].set_title("Margin Analysis")
        axes[1, 0].axis("off")

        # Feature summary
        feature_names = [
            "Staffline Conf",
            "Text Ratio",
            "Top Margin",
            "Bottom Margin",
            "Left Margin",
            "Right Margin",
        ]

        axes[1, 1].bar(range(len(features)), features)
        axes[1, 1].set_xticks(range(len(features)))
        axes[1, 1].set_xticklabels(feature_names, rotation=45, ha="right")
        axes[1, 1].set_title("Extracted Features")
        axes[1, 1].set_ylabel("Value")

        # Contour analysis
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        contour_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        cv2.drawContours(contour_vis, contours, -1, (0, 255, 0), 1)

        axes[1, 2].imshow(contour_vis)
        axes[1, 2].set_title(f"Contours ({len(contours)} found)")
        axes[1, 2].axis("off")

        plt.tight_layout()

        # Save if requested
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Feature visualization saved to: {save_path}")

        # Convert to PIL Image
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))

        plt.close(fig)

        return Image.fromarray(buf)

    except Exception as e:
        logger.error(f"Feature visualization failed: {e}")
        # Return original image if visualization fails
        return img


# Example usage and testing
if __name__ == "__main__":
    import sys

    print("Testing POSSUMM feature extraction...")

    # Test with a dummy image if no file provided
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        try:
            test_img = Image.open(image_path).convert("RGB")
            print(f"Testing with image: {image_path}")
        except Exception as e:
            print(f"Could not load image {image_path}: {e}")
            sys.exit(1)
    else:
        # Create a test image
        test_array = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
        test_img = Image.fromarray(test_array)
        print("Testing with random image")

    # Extract features
    features = extract_paleographic_features(test_img)

    print("\nExtracted Features:")
    feature_names = [
        "Staffline Confidence",
        "Text Ratio",
        "Top Margin",
        "Bottom Margin",
        "Left Margin",
        "Right Margin",
    ]

    for name, value in zip(feature_names, features):
        print(f"  {name}: {value:.4f}")

    # Validate features
    is_valid = validate_features(features)
    print(f"\nFeature validation: {'✅ PASS' if is_valid else '❌ FAIL'}")

    # Test enhanced features
    enhanced = extract_enhanced_features(test_img)
    print(f"\nEnhanced analysis completed:")
    print(
        f"  Contour candidates: {enhanced['contour_analysis'].get('neume_candidates', 0)}"
    )
    print(f"  Horizontal lines: {enhanced['line_analysis'].get('horizontal_lines', 0)}")
    print(f"  Texture contrast: {enhanced['texture_analysis'].get('contrast', 0):.2f}")

    print("\n✅ Feature extraction test completed successfully!")
