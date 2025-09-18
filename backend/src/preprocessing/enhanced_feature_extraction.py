#!/usr/bin/env python3
"""
Enhanced Feature Extraction for POSSUMM (Revised)
Expands from 6 to 20+ features for improved paleographic analysis.

Key improvements vs previous version:
- Fixed symmetry bug (variable scoping) and simplified implementation.
- Unified binarization via a single helper with explicit "ink=white" convention.
- Feature vector length now always derived from get_feature_order(dataset_type).
- Standardized findContours unpacking logic across the module.
- Replaced hard threshold in ruling detection with percentile-based threshold; optional Hough refinement.
- Scale-aware kernels normalized to a canonical width; documented assumptions.
- Outlier clipping for stroke-width consistency; mild robustness tweaks for staffline regularity.
- Optionalized scikit-image dependency; texture features gracefully degrade if unavailable.
- Added a CLI to process directories and write CSV/Parquet.

Assumptions:
- Page images should be pre-resized to approximately 512×512 (see CANONICAL_WIDTH).
- Grayscale derived from RGB; binarization uses OTSU; INK_IS_WHITE=True.

Requirements:
opencv-python>=4.8
Pillow>=10.0
scipy>=1.11
# Optional, enables texture + nicer I/O:
scikit-image>=0.22
pandas>=2.0
pyarrow>=15.0  # for Parquet
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Union, Optional

import cv2  # type: ignore
import numpy as np
from PIL import Image
from scipy import ndimage

# Optional dependencies
try:
    from skimage.feature import greycomatrix, greycoprops, local_binary_pattern  # type: ignore
    SKIMAGE_AVAILABLE = True
except Exception:
    SKIMAGE_AVAILABLE = False

# I/O optional deps
try:
    import pandas as pd  # type: ignore
    PANDAS_AVAILABLE = True
except Exception:
    PANDAS_AVAILABLE = False

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

# OpenCV build sanity
if not hasattr(cv2, 'THRESH_OTSU'):
    cv2.THRESH_OTSU = 8
assert hasattr(cv2, 'threshold'), (
    "cv2.threshold not found. Ensure OpenCV is installed and no local 'cv2.py' shadows it."
)

# Conventions / scale
INK_IS_WHITE = True
CANONICAL_WIDTH = 512  # page-level features assume pages ~512px wide
EPS = 1e-6

# Configuration for different dataset types
FEATURE_CONFIGS = {
    'global':   dict(num_features=20, focus='document_level', include_layout=True,  include_texture=True, include_contours=False),
    'local':    dict(num_features=16, focus='neume_level',    include_layout=False, include_texture=True, include_contours=True),
    'combined': dict(num_features=24, focus='comprehensive',  include_layout=True,  include_texture=True, include_contours=True),
}

def _scale_kernel(length_px: int, width: int) -> int:
    """Scale a kernel length defined at CANONICAL_WIDTH to the current image width."""
    return max(1, int(round(length_px * (width / CANONICAL_WIDTH))))

def _binarize(gray: np.ndarray, invert: bool = INK_IS_WHITE) -> np.ndarray:
    """Unified OTSU binarization helper."""
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
    return binary

def _contours_only(ret):
    """Handle OpenCV's 2/3 return variants for findContours."""
    if len(ret) == 2:
        return ret[0]
    elif len(ret) == 3:
        return ret[1]
    return ret

def extract_enhanced_paleographic_features(
    img: Image.Image,
    dataset_type: str = 'global',
    return_dict: bool = False
) -> Union[List[float], Dict[str, float]]:
    """
    Extract enhanced paleographic features based on dataset type.

    Args:
        img: PIL Image in RGB format
        dataset_type: 'global', 'local', or 'combined'
        return_dict: If True, returns named dict instead of ordered list
    """
    order = get_feature_order(dataset_type)

    try:
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)  # type: ignore[attr-defined]
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)          # type: ignore[attr-defined]
        h, w = gray.shape

        features: Dict[str, float] = {}

        # CORE (6) - Backward compatible
        core = extract_core_features(gray)
        features.update({
            'staffline_confidence': core[0],
            'text_ratio': core[1],
            'top_margin': core[2],
            'bottom_margin': core[3],
            'left_margin': core[4],
            'right_margin': core[5],
        })

        cfg = FEATURE_CONFIGS.get(dataset_type, FEATURE_CONFIGS['global'])

        # ADVANCED VISUAL (texture)
        if cfg['include_texture']:
            features.update(extract_texture_features(gray))

        # LAYOUT & SPATIAL
        if cfg['include_layout']:
            features.update(extract_layout_features(gray))

        # CONTOUR & SHAPE (primarily local/neume)
        if cfg['include_contours']:
            features.update(extract_contour_features(gray))

        # SCRIPT-SPECIFIC
        features.update(extract_script_features(gray))

        # PALEOGRAPHIC INDICATORS (global/combined)
        if dataset_type in ['global', 'combined']:
            features.update(extract_paleographic_indicators(gray))

        # Sanitize values & align to the declared order
        clean_features: Dict[str, float] = {}
        for k in order:
            v = float(features.get(k, 0.0))
            if np.isnan(v) or np.isinf(v):
                v = 0.0
            clean_features[k] = v

        # Defensive: ensure all ordered keys are present
        # (If more keys exist, they are ignored when returning as list)
        if return_dict:
            return clean_features
        return [clean_features[k] for k in order]

    except Exception as e:
        logger.error(f"Enhanced feature extraction failed: {e}")
        if return_dict:
            return {k: 0.0 for k in order}
        return [0.0 for _ in order]


def extract_core_features(gray: np.ndarray) -> List[float]:
    """Extract the original 6 core features for backward compatibility."""
    staffline_confidence = detect_staffline_confidence(gray)
    text_ratio = calculate_text_ratio(gray)
    margins = calculate_margins(gray)
    return [
        staffline_confidence,
        text_ratio,
        margins['top'],
        margins['bottom'],
        margins['left'],
        margins['right'],
    ]


def extract_texture_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract texture-based features using (optional) GLCM and LBP."""
    if not SKIMAGE_AVAILABLE:
        logger.warning("scikit-image not available; texture features set to 0.0")
        return {'contrast': 0.0, 'homogeneity': 0.0, 'energy': 0.0, 'local_binary_pattern': 0.0}

    try:
        # Downsample for speed
        if max(gray.shape) > 256:
            scale = 256 / max(gray.shape)
            gray_small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        else:
            gray_small = gray

        # GLCM with 16 gray levels
        gray_norm = (gray_small / 16).astype(np.uint8)
        distances = [1, 2]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        glcm = greycomatrix(gray_norm, distances, angles, levels=16, symmetric=True, normed=True)
        contrast = float(greycoprops(glcm, 'contrast').mean())
        homogeneity = float(greycoprops(glcm, 'homogeneity').mean())
        energy = float(greycoprops(glcm, 'energy').mean())

        # LBP (uniform)
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(gray_small, n_points, radius, method='uniform')
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2), density=True)
        lbp_uniformity = float(1.0 - np.sum(lbp_hist[:-1] ** 2))

        return {
            'contrast': contrast,
            'homogeneity': homogeneity,
            'energy': energy,
            'local_binary_pattern': lbp_uniformity,
        }

    except Exception as e:
        logger.warning(f"Texture feature extraction failed: {e}")
        return {'contrast': 0.0, 'homogeneity': 0.0, 'energy': 0.0, 'local_binary_pattern': 0.0}


def extract_layout_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract document layout and spatial features."""
    try:
        h, w = gray.shape
        binary = _binarize(gray, invert=INK_IS_WHITE)

        # Content density: fraction of ink pixels
        content_density = float(np.sum(binary > 0) / (h * w))

        # Symmetry (vertical & horizontal)
        vertical_symmetry = calculate_symmetry(binary, axis=0)
        horizontal_symmetry = calculate_symmetry(binary, axis=1)

        # Line spacing regularity
        line_spacing = analyze_line_spacing_regularity(binary)

        # Margin balance
        margins = calculate_margins(gray)
        mv = np.array([margins['top'], margins['bottom'], margins['left'], margins['right']], dtype=float)
        margin_balance = float(1.0 - (np.std(mv) / (np.mean(mv) + EPS)))

        return {
            'content_density': content_density,
            'vertical_symmetry': vertical_symmetry,
            'horizontal_symmetry': horizontal_symmetry,
            'line_spacing_regularity': line_spacing,
            'margin_balance': margin_balance,
        }

    except Exception as e:
        logger.warning(f"Layout feature extraction failed: {e}")
        return {
            'content_density': 0.0,
            'vertical_symmetry': 0.0,
            'horizontal_symmetry': 0.0,
            'line_spacing_regularity': 0.0,
            'margin_balance': 0.0,
        }


def extract_contour_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract contour/shape-based features."""
    try:
        binary = _binarize(gray, invert=INK_IS_WHITE)
        # For shape measures we often prefer ink as 1; already true with INK_IS_WHITE=True
        ret = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = _contours_only(ret)
        if not contours:
            return {'shape_complexity': 0.0, 'roundness_score': 0.0, 'elongation_ratio': 0.0, 'contour_density': 0.0}

        # Filter small specks
        significant = [c for c in contours if cv2.contourArea(c) > 20]
        if not significant:
            return {'shape_complexity': 0.0, 'roundness_score': 0.0, 'elongation_ratio': 0.0, 'contour_density': 0.0}

        complexities, roundnesses, elongations = [], [], []
        for c in significant:
            area = cv2.contourArea(c)
            perim = cv2.arcLength(c, True) if hasattr(cv2, 'arcLength') else 0.0
            if area > 0 and perim > 0:
                complexities.append((perim ** 2) / (4 * np.pi * area))  # >1 means less circular/more complex
                roundnesses.append((4 * np.pi * area) / (perim ** 2))

            if len(c) >= 5 and hasattr(cv2, 'fitEllipse'):
                (cx, cy), (MA, ma), angle = cv2.fitEllipse(c)
                major_axis, minor_axis = max(MA, ma), min(MA, ma)
                if minor_axis > 0:
                    elongations.append(major_axis / minor_axis)

        h, w = gray.shape
        density = len(significant) / (h * w / 10000.0)  # per 100x100 px

        return {
            'shape_complexity': float(np.mean(complexities)) if complexities else 0.0,
            'roundness_score': float(np.mean(roundnesses)) if roundnesses else 0.0,
            'elongation_ratio': float(np.mean(elongations)) if elongations else 1.0,
            'contour_density': float(density),
        }

    except Exception as e:
        logger.warning(f"Contour feature extraction failed: {e}")
        return {'shape_complexity': 0.0, 'roundness_score': 0.0, 'elongation_ratio': 0.0, 'contour_density': 0.0}


def extract_script_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract features specific to medieval script analysis."""
    try:
        binary = _binarize(gray, invert=INK_IS_WHITE)

        # Ink intensity variability over ink pixels (std / 255)
        ink_pixels = gray[binary > 0]
        ink_variation = float(np.std(ink_pixels) / 255.0) if ink_pixels.size else 0.0

        # Stroke width consistency with outlier clipping
        stroke_consistency = analyze_stroke_width_consistency(binary)

        # Angular content from gray (edges & corners more stable)
        angular_content = analyze_angular_content(gray)

        return {
            'ink_density_variation': ink_variation,
            'stroke_width_consistency': stroke_consistency,
            'angular_content': angular_content,
        }

    except Exception as e:
        logger.warning(f"Script feature extraction failed: {e}")
        return {'ink_density_variation': 0.0, 'stroke_width_consistency': 0.0, 'angular_content': 0.0}


def extract_paleographic_indicators(gray: np.ndarray) -> Dict[str, float]:
    """Extract historical paleographic indicators."""
    try:
        medieval_score = analyze_medieval_characteristics(gray)
        ruling_strength = detect_ruling_patterns(gray)
        return {'medieval_characteristics': medieval_score, 'ruling_pattern': ruling_strength}
    except Exception as e:
        logger.warning(f"Paleographic indicator extraction failed: {e}")
        return {'medieval_characteristics': 0.0, 'ruling_pattern': 0.0}


# === HELPER FUNCTIONS ===

def detect_staffline_confidence(gray: np.ndarray) -> float:
    """Staff line confidence with coverage + spacing regularity."""
    try:
        binary = _binarize(gray, invert=INK_IS_WHITE)
        h, w = gray.shape

        # Horizontal line emphasis
        klen = _scale_kernel(max(1, CANONICAL_WIDTH // 20), w)  # normalized by width
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1))
        horiz_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)

        coverage = float(np.sum(horiz_lines > 0) / (h * w))

        # Row projection & spacing regularity
        proj = np.sum(horiz_lines, axis=1).astype(np.float32)
        proj = ndimage.gaussian_filter1d(proj, sigma=1)
        thr = np.mean(proj) + 1.5 * np.std(proj)
        peaks = np.where((proj[1:-1] > proj[:-2]) & (proj[1:-1] > proj[2:]) & (proj[1:-1] > thr))[0] + 1

        regularity = 0.0
        if peaks.size > 1:
            spacings = np.diff(peaks)
            if spacings.size > 0:
                regularity = float(max(0.0, 1.0 - (np.std(spacings) / (np.mean(spacings) + 1.0))))

        conf = (coverage * 0.7 + regularity * 0.3)
        return float(min(1.0, conf * 5.0))  # scaled

    except Exception as e:
        logger.warning(f"Staffline detection failed: {e}")
        return 0.0


def calculate_text_ratio(gray: np.ndarray) -> float:
    """Ratio of ink pixels to total pixels."""
    try:
        binary = _binarize(gray, invert=INK_IS_WHITE)
        return float(np.sum(binary > 0) / binary.size)
    except Exception:
        return 0.0


def calculate_margins(gray: np.ndarray) -> Dict[str, float]:
    """Relative margin sizes top/bottom/left/right in [0,1]."""
    try:
        binary = _binarize(gray, invert=INK_IS_WHITE)
        h, w = gray.shape
        coords = np.column_stack(np.where(binary > 0))
        if coords.size == 0:
            # neutral margins if no content
            return {'top': 0.5, 'bottom': 0.5, 'left': 0.5, 'right': 0.5}

        top = float(np.min(coords[:, 0]) / h)
        bottom = float((h - np.max(coords[:, 0])) / h)
        left = float(np.min(coords[:, 1]) / w)
        right = float((w - np.max(coords[:, 1])) / w)
        return {'top': top, 'bottom': bottom, 'left': left, 'right': right}

    except Exception:
        return {'top': 0.0, 'bottom': 0.0, 'left': 0.0, 'right': 0.0}


def calculate_symmetry(binary: np.ndarray, axis: int) -> float:
    """
    Symmetry along axis: 0=vertical, 1=horizontal.
    Compares the two halves after flipping one.
    """
    try:
        if axis == 0:  # vertical
            A = binary[:, :binary.shape[1] // 2]
            B = np.fliplr(binary[:, binary.shape[1] - A.shape[1]:])
        else:          # horizontal
            A = binary[:binary.shape[0] // 2, :]
            B = np.flipud(binary[binary.shape[0] - A.shape[0]:, :])

        if A.size == 0 or B.size == 0:
            return 0.0

        # Align shapes if off by 1 row/col
        min_r = min(A.shape[0], B.shape[0])
        min_c = min(A.shape[1], B.shape[1])
        A = A[:min_r, :min_c]
        B = B[:min_r, :min_c]

        return float(np.mean(A == B))
    except Exception:
        return 0.0


def analyze_line_spacing_regularity(binary: np.ndarray) -> float:
    """Estimate line spacing regularity from horizontal projection."""
    try:
        proj = np.sum(binary, axis=1).astype(np.float32)
        smoothed = ndimage.gaussian_filter1d(proj, sigma=2)
        thr = np.mean(smoothed) + 1.25 * np.std(smoothed)

        # Simple peak detection
        peaks = np.where(
            (smoothed[1:-1] > smoothed[:-2]) &
            (smoothed[1:-1] > smoothed[2:]) &
            (smoothed[1:-1] > thr)
        )[0] + 1

        if peaks.size < 2:
            return 0.0
        spacings = np.diff(peaks)
        return float(max(0.0, 1.0 - (np.std(spacings) / (np.mean(spacings) + 1.0))))
    except Exception as e:
        logger.warning(f"Line spacing analysis failed: {e}")
        return 0.0


def analyze_stroke_width_consistency(binary: np.ndarray) -> float:
    """Consistency = 1 - CV of stroke widths (clipped)."""
    try:
        distance = ndimage.distance_transform_edt(binary)
        sw = distance[binary > 0]
        if sw.size == 0:
            return 0.0
        # Clip heavy tails (illumination/initials)
        hi = np.percentile(sw, 99)
        sw = np.clip(sw, 0, hi)
        mean_w = float(np.mean(sw))
        std_w = float(np.std(sw))
        if mean_w <= EPS:
            return 0.0
        return float(max(0.0, 1.0 - (std_w / (mean_w + EPS))))
    except Exception as e:
        logger.warning(f"Stroke width analysis failed: {e}")
        return 0.0


def analyze_angular_content(gray: np.ndarray) -> float:
    """Corner-to-edge ratio as a proxy for angularity (on gray for stability)."""
    try:
        # Light blur for stability
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blur, 50, 150) if hasattr(cv2, 'Canny') else np.zeros_like(gray)
        edge_pixels = int(np.sum(edges > 0))
        if edge_pixels == 0:
            return 0.0

        if hasattr(cv2, 'cornerHarris'):
            float32 = np.float32(blur)
            corners = cv2.cornerHarris(float32, 2, 3, 0.04)
            cmax = corners.max() if corners.size else 0.0
            corner_pixels = int(np.sum(corners > 0.01 * cmax)) if cmax > 0 else 0
        else:
            corner_pixels = 0

        return float(min(1.0, corner_pixels / (edge_pixels + EPS)))
    except Exception as e:
        logger.warning(f"Angular content analysis failed: {e}")
        return 0.0


def analyze_medieval_characteristics(gray: np.ndarray) -> float:
    """Heuristic score aggregating complexity, density variance, stroke variability."""
    try:
        score = 0.0
        binary = _binarize(gray, invert=INK_IS_WHITE)

        # 1) Decorative/complex shapes
        ret = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = _contours_only(ret)
        complex_shapes = 0
        for c in contours:
            area = cv2.contourArea(c)
            if area <= 100:
                continue
            perim = cv2.arcLength(c, True)
            if area > 0 and perim > 0:
                complexity = (perim ** 2) / (4 * np.pi * area)
                if complexity > 4:
                    complex_shapes += 1
        if complex_shapes > 0:
            score += 0.3

        # 2) Regional density variance
        H, W = binary.shape
        step = max(1, min(H, W) // 10)
        densities = []
        for i in range(0, H - step, step):
            for j in range(0, W - step, step):
                region = binary[i:i+step, j:j+step]
                if region.size:
                    densities.append(np.mean(region > 0))
        if len(densities) > 1 and np.std(densities) > 0.1:
            score += 0.4

        # 3) Stroke width variability
        distance = ndimage.distance_transform_edt(binary)
        sw = distance[binary > 0]
        if sw.size:
            sw_cv = np.std(sw) / (np.mean(sw) + 1.0)
            if sw_cv > 0.3:
                score += 0.3

        return float(min(1.0, score))

    except Exception as e:
        logger.warning(f"Medieval characteristics analysis failed: {e}")
        return 0.0


def detect_ruling_patterns(gray: np.ndarray) -> float:
    """Detect faint horizontal ruling via percentile binarization + morphology (+ optional Hough)."""
    try:
        h, w = gray.shape

        # Strong ink (OTSU), weak candidate (percentile on gray)
        strong = _binarize(gray, invert=INK_IS_WHITE)
        t = np.percentile(gray, 85)  # tuneable
        _, weak = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)

        # Candidates present in weak but not in strong
        ruling_candidates = cv2.subtract(weak, strong)

        # Emphasize long horizontals
        klen = _scale_kernel(max(3, CANONICAL_WIDTH // 10), w)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1))
        opened = cv2.morphologyEx(ruling_candidates, cv2.MORPH_OPEN, kernel)

        # Optional Hough refinement to keep near-horizontal line pixels
        if hasattr(cv2, 'HoughLinesP'):
            edges = cv2.Canny(opened, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30,
                                    minLineLength=klen, maxLineGap=5)
            mask = np.zeros_like(opened)
            if lines is not None:
                for x1, y1, x2, y2 in lines[:, 0]:
                    # keep near-horizontal (|dy| small)
                    if abs(y2 - y1) <= 2:  # ~±2 px tolerance
                        cv2.line(mask, (x1, y1), (x2, y2), 255, 1)
            refined = cv2.bitwise_and(opened, mask)
            ruling_pixels = int(np.sum(refined > 0))
        else:
            ruling_pixels = int(np.sum(opened > 0))

        strength = ruling_pixels / float(h * w)
        return float(min(1.0, strength * 10.0))  # scale weak signals

    except Exception as e:
        logger.warning(f"Ruling pattern detection failed: {e}")
        return 0.0


def get_feature_order(dataset_type: str) -> List[str]:
    """Ordered list of feature names for a given dataset type."""
    base = ['staffline_confidence', 'text_ratio', 'top_margin', 'bottom_margin', 'left_margin', 'right_margin']
    texture = ['contrast', 'homogeneity', 'energy', 'local_binary_pattern']
    layout = ['content_density', 'vertical_symmetry', 'horizontal_symmetry', 'line_spacing_regularity', 'margin_balance']
    contour = ['shape_complexity', 'roundness_score', 'elongation_ratio', 'contour_density']
    script = ['ink_density_variation', 'stroke_width_consistency', 'angular_content']
    paleo = ['medieval_characteristics', 'ruling_pattern']

    if dataset_type == 'global':
        return base + texture + layout + script + paleo
    elif dataset_type == 'local':
        return base + texture + contour + script
    else:  # 'combined'
        return base + texture + layout + contour + script + paleo


def get_feature_count(dataset_type: str) -> int:
    """Number of features for a given dataset type."""
    return len(get_feature_order(dataset_type))


# Backward compatibility: original 6
def extract_paleographic_features(img: Image.Image, return_dict: bool = False):
    """
    Backward compatible function that returns original 6 features.
    Use extract_enhanced_paleographic_features for full feature sets.
    """
    order = get_feature_order('global')[:6]
    feats = extract_enhanced_paleographic_features(img, 'global', return_dict=True)
    # feats is dict by force; return as requested
    if return_dict:
        return {k: float(feats.get(k, 0.0)) for k in order}
    return [float(feats.get(k, 0.0)) for k in order]


# === CLI (batch processing) ===
def _load_image(path: Path) -> Optional[Image.Image]:
    try:
        return Image.open(path).convert('RGB')
    except Exception as e:
        logger.warning(f"Failed to open image {path}: {e}")
        return None

def _process_one(path: Path, dataset_type: str) -> Optional[Dict[str, Union[str, float]]]:
    img = _load_image(path)
    if img is None:
        return None
    feats = extract_enhanced_paleographic_features(img, dataset_type, return_dict=True)
    feats_row: Dict[str, Union[str, float]] = {'path': str(path)}
    feats_row.update(feats)
    return feats_row

def _iter_images(input_path: Path):
    if input_path.is_dir():
        exts = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
        for p in sorted(input_path.rglob('*')):
            if p.suffix.lower() in exts:
                yield p
    else:
        yield input_path

def main():
    parser = argparse.ArgumentParser(description="POSSUMM Enhanced Feature Extraction (Revised)")
    parser.add_argument('--input', required=True, type=Path, help='Image file or directory')
    parser.add_argument('--dataset-type', default='global', choices=['global', 'local', 'combined'])
    parser.add_argument('--out', required=True, type=Path, help='Output CSV or Parquet file')
    parser.add_argument('--num-workers', type=int, default=0, help='Parallel workers (0=serial)')
    args = parser.parse_args()

    paths = list(_iter_images(args.input))
    if not paths:
        logger.error("No input images found.")
        return

    logger.info(f"Dataset type: {args.dataset_type} | features: {get_feature_count(args.dataset_type)}")
    logger.info(f"Processing {len(paths)} image(s)...")

    rows: List[Dict[str, Union[str, float]]] = []
    if args.num_workers and args.num_workers > 0:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.num_workers) as ex:
            futs = [ex.submit(_process_one, p, args.dataset_type) for p in paths]
            for f in as_completed(futs):
                row = f.result()
                if row is not None:
                    rows.append(row)
    else:
        for p in paths:
            row = _process_one(p, args.dataset_type)
            if row is not None:
                rows.append(row)

    if not rows:
        logger.error("No features extracted.")
        return

    # Write output
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.suffix.lower() in {'.parquet', '.pq'}:
        if not PANDAS_AVAILABLE:
            logger.error("pandas not available; cannot write Parquet. Install pandas/pyarrow or output CSV instead.")
            return
        try:
            df = pd.DataFrame(rows)
            # Parquet preferred for speed/precision; requires pyarrow or fastparquet
            df.to_parquet(out, index=False)
            logger.info(f"Wrote Parquet: {out}")
        except Exception as e:
            logger.error(f"Failed to write Parquet: {e}")
    else:
        # CSV fallback—works without pandas if needed
        try:
            if PANDAS_AVAILABLE:
                pd.DataFrame(rows).to_csv(out, index=False)
            else:
                # Minimal CSV writer without pandas
                import csv
                keys = list(rows[0].keys())
                with out.open('w', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, fieldnames=keys)
                    w.writeheader()
                    for r in rows:
                        w.writerow(r)
            logger.info(f"Wrote CSV: {out}")
        except Exception as e:
            logger.error(f"Failed to write CSV: {e}")


if __name__ == "__main__":
    # Quick smoke test (random image) remains optional for users.
    # Run the CLI for real batches.
    main()
