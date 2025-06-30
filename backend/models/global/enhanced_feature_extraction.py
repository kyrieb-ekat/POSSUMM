#!/usr/bin/env python3
"""
Enhanced Feature Extraction for POSSUMM
Expands from 6 to 20+ features for improved paleographic analysis.

This module extracts comprehensive features for both global and local analysis:
- Basic geometric features (existing 6)
- Advanced visual features (texture, contrast, etc.)
- Layout and spatial features
- Historical manuscript-specific features
"""

import logging
from typing import Dict, List

import cv2  # type: ignore
import numpy as np
from PIL import Image
from scipy import ndimage

# Patch for OpenCV constant if missing (for some OpenCV builds)
if not hasattr(cv2, 'THRESH_OTSU'):
    cv2.THRESH_OTSU = 8

# Ensure cv2 is the correct OpenCV module and not shadowed by a local file
assert hasattr(cv2, 'threshold'), (
    "cv2.threshold not found. Make sure OpenCV is installed and there is no local file named 'cv2.py'."
)

logger = logging.getLogger(__name__)


# Configuration for different dataset types
FEATURE_CONFIGS = {
    'global': {
        'num_features': 20,
        'focus': 'document_level',
        'include_layout': True,
        'include_texture': True,
        'include_contours': False  # Less relevant for document-level
    },
    'local': {
        'num_features': 16,
        'focus': 'neume_level', 
        'include_layout': False,  # Not relevant for cropped neumes
        'include_texture': True,
        'include_contours': True   # Very relevant for neume shapes
    },
    'combined': {
        'num_features': 24,
        'focus': 'comprehensive',
        'include_layout': True,
        'include_texture': True,
        'include_contours': True
    }
}


from typing import Union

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
        return_dict: If True, returns named dictionary instead of list
        
    Returns:
        List of feature values or dictionary with feature names
    """
    
    config = FEATURE_CONFIGS.get(dataset_type, FEATURE_CONFIGS['global'])
    
    try:
        # Convert PIL to OpenCV format
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)  # type: ignore[attr-defined]
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)  # type: ignore[attr-defined]
        height, width = gray.shape
        
        features = {}
        
        # === CORE FEATURES (6) - Backward compatible ===
        core_features = extract_core_features(gray)
        features.update({
            'staffline_confidence': core_features[0],
            'text_ratio': core_features[1], 
            'top_margin': core_features[2],
            'bottom_margin': core_features[3],
            'left_margin': core_features[4],
            'right_margin': core_features[5]
        })
        
        # === ADVANCED VISUAL FEATURES ===
        if config['include_texture']:
            texture_features = extract_texture_features(gray)
            features.update({
                'contrast': texture_features['contrast'],
                'homogeneity': texture_features['homogeneity'],
                'energy': texture_features['energy'],
                'local_binary_pattern': texture_features['lbp_uniformity']
            })
        
        # === LAYOUT AND SPATIAL FEATURES ===
        if config['include_layout']:
            layout_features = extract_layout_features(gray)
            features.update({
                'content_density': layout_features['content_density'],
                'vertical_symmetry': layout_features['vertical_symmetry'],
                'horizontal_symmetry': layout_features['horizontal_symmetry'],
                'line_spacing_regularity': layout_features['line_spacing'],
                'margin_balance': layout_features['margin_balance']
            })
        
        # === CONTOUR AND SHAPE FEATURES ===
        if config['include_contours']:
            contour_features = extract_contour_features(gray)
            features.update({
                'shape_complexity': contour_features['complexity'],
                'roundness_score': contour_features['roundness'],
                'elongation_ratio': contour_features['elongation'],
                'contour_density': contour_features['density']
            })
        
        # === MANUSCRIPT-SPECIFIC FEATURES ===
        script_features = extract_script_features(gray)
        features.update({
            'ink_density_variation': script_features['ink_variation'],
            'stroke_width_consistency': script_features['stroke_consistency'],
            'angular_content': script_features['angular_content']
        })
        
        # === HISTORICAL PALEOGRAPHY FEATURES ===
        if dataset_type in ['global', 'combined']:
            paleo_features = extract_paleographic_indicators(gray)
            features.update({
                'medieval_characteristics': paleo_features['medieval_score'],
                'ruling_pattern': paleo_features['ruling_strength']
            })
        
        # Ensure all features are valid
        for key, value in features.items():
            if np.isnan(value) or np.isinf(value):
                features[key] = 0.0
            else:
                features[key] = float(value)
        
        # Return format based on request
        if return_dict:
            return features
        else:
            # Return as ordered list based on dataset type
            feature_order = get_feature_order(dataset_type)
            return [features.get(name, 0.0) for name in feature_order]
            
    except Exception as e:
        logger.error(f"Enhanced feature extraction failed: {e}")
        # Return appropriate number of zero features
        num_features = config['num_features']
        if return_dict:
            feature_order = get_feature_order(dataset_type)
            return {name: 0.0 for name in feature_order}
        else:
            return [0.0] * num_features


def extract_core_features(gray: np.ndarray) -> List[float]:
    """Extract the original 6 core features for backward compatibility."""
    
    height, width = gray.shape
    
    # Feature 1: Staff line confidence
    staffline_confidence = detect_staffline_confidence(gray)
    
    # Feature 2: Text ratio
    text_ratio = calculate_text_ratio(gray)
    
    # Features 3-6: Margin measurements
    margins = calculate_margins(gray)
    
    return [
        staffline_confidence,
        text_ratio,
        margins['top'],
        margins['bottom'], 
        margins['left'],
        margins['right']
    ]


def extract_texture_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract texture-based features using GLCM and LBP."""
    
    try:
        # Gray Level Co-occurrence Matrix features
        from skimage.feature import greycomatrix, greycoprops, local_binary_pattern
        
        # Compute GLCM
        distances = [1, 2]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]
        
        # Normalize gray levels to reduce computation
        gray_norm = (gray / 16).astype(np.uint8)
        
        glcm = greycomatrix(gray_norm, distances, angles, levels=16, symmetric=True, normed=True)
        
        # Extract GLCM properties
        contrast = greycoprops(glcm, 'contrast').mean()
        homogeneity = greycoprops(glcm, 'homogeneity').mean()
        energy = greycoprops(glcm, 'energy').mean()
        
        # Local Binary Pattern
        radius = 3
        n_points = 8 * radius
        lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
        
        # Calculate LBP uniformity (measure of texture regularity)
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, 
                                  range=(0, n_points + 2), density=True)
        lbp_uniformity = 1.0 - np.sum(lbp_hist[:-1] ** 2)  # Inverse of concentration
        
        return {
            'contrast': float(contrast),
            'homogeneity': float(homogeneity), 
            'energy': float(energy),
            'lbp_uniformity': float(lbp_uniformity)
        }
        
    except Exception as e:
        logger.warning(f"Texture feature extraction failed: {e}")
        return {
            'contrast': 0.0,
            'homogeneity': 0.0,
            'energy': 0.0,
            'lbp_uniformity': 0.0
        }


def extract_layout_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract document layout and spatial features."""
    
    height, width = gray.shape
    
    try:
        # Binarize image
        _, binary = cv2.threshold(gray, 0, 255, 1 + cv2.THRESH_OTSU)  # type: ignore
        
        # Content density (fraction of image with ink)
        content_density = np.sum(binary > 0) / (height * width)
        
        # Symmetry analysis
        vertical_symmetry = calculate_symmetry(binary, axis=0)
        horizontal_symmetry = calculate_symmetry(binary, axis=1)
        
        # Line spacing regularity
        line_spacing = analyze_line_spacing_regularity(binary)
        
        # Margin balance (how evenly distributed are the margins)
        margins = calculate_margins(gray)
        margin_values = [margins['top'], margins['bottom'], margins['left'], margins['right']]
        margin_balance = 1.0 - (np.std(margin_values) / (np.mean(margin_values) + 1e-6))
        
        return {
            'content_density': float(content_density),
            'vertical_symmetry': float(vertical_symmetry),
            'horizontal_symmetry': float(horizontal_symmetry),
            'line_spacing': float(line_spacing),
            'margin_balance': float(margin_balance)
        }
        
    except Exception as e:
        logger.warning(f"Layout feature extraction failed: {e}")
        return {
            'content_density': 0.0,
            'vertical_symmetry': 0.0,
            'horizontal_symmetry': 0.0,
            'line_spacing': 0.0,
            'margin_balance': 0.0
        }


def extract_contour_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract contour and shape-based features (important for neume analysis)."""
    
    try:
        # Binarize and find contours
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # type: ignore
        contours_info = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]
        
        if not contours:
            return {'complexity': 0.0, 'roundness': 0.0, 'elongation': 0.0, 'density': 0.0}
        
        # Filter significant contours
        significant_contours = [c for c in contours if cv2.contourArea(c) > 20]  # type: ignore
        
        if not significant_contours:
            return {'complexity': 0.0, 'roundness': 0.0, 'elongation': 0.0, 'density': 0.0}
        
        complexities = []
        roundnesses = []
        elongations = []
        
        for contour in significant_contours:
            # Shape complexity (perimeter^2 / area)
            area = cv2.contourArea(contour)  # type: ignore
            if hasattr(cv2, 'arcLength'):
                perimeter = cv2.arcLength(contour, True)
            else:
                logger.warning("cv2.arcLength not found in your OpenCV installation.")
                perimeter = 0.0
            if area > 0 and perimeter > 0:
                complexity = (perimeter ** 2) / (4 * np.pi * area)
                complexities.append(complexity)
            
            # Roundness (4*pi*area / perimeter^2)
            if perimeter > 0:
                roundness = (4 * np.pi * area) / (perimeter ** 2)
                roundnesses.append(roundness)
            
            # Elongation ratio
            if len(contour) >= 5 and hasattr(cv2, 'fitEllipse'):
                ellipse = cv2.fitEllipse(contour)  # type: ignore
                major_axis = max(ellipse[1])
                minor_axis = min(ellipse[1])
                if minor_axis > 0:
                    elongation = major_axis / minor_axis
                    elongations.append(elongation)
        
        # Contour density (number of significant contours per area)
        height, width = gray.shape
        contour_density = len(significant_contours) / (height * width / 10000)  # per 100x100 px
        
        return {
            'complexity': float(np.mean(complexities)) if complexities else 0.0,
            'roundness': float(np.mean(roundnesses)) if roundnesses else 0.0,
            'elongation': float(np.mean(elongations)) if elongations else 1.0,
            'density': float(contour_density)
        }
        
    except Exception as e:
        logger.warning(f"Contour feature extraction failed: {e}")
        return {'complexity': 0.0, 'roundness': 0.0, 'elongation': 0.0, 'density': 0.0}


def extract_script_features(gray: np.ndarray) -> Dict[str, float]:
    """Extract features specific to medieval script analysis."""
    
    try:
        # Binarize
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # type: ignore
        
        # Ink density variation (standard deviation of ink pixel intensities)
        ink_pixels = gray[binary > 0]
        if len(ink_pixels) > 0:
            ink_variation = np.std(ink_pixels) / 255.0
        else:
            ink_variation = 0.0
        
        # Stroke width consistency
        stroke_consistency = analyze_stroke_width_consistency(binary)
        
        # Angular content (how many sharp angles vs curves)
        angular_content = analyze_angular_content(binary)
        
        return {
            'ink_variation': float(ink_variation),
            'stroke_consistency': float(stroke_consistency),
            'angular_content': float(angular_content)
        }
        
    except Exception as e:
        logger.warning(f"Script feature extraction failed: {e}")
        return {
            'ink_variation': 0.0,
            'stroke_consistency': 0.0,
            'angular_content': 0.0
        }


def extract_paleographic_indicators(gray: np.ndarray) -> Dict[str, float]:
    """Extract features specific to historical paleographic analysis."""
    
    try:
        # Medieval characteristics score (presence of typical medieval features)
        medieval_score = analyze_medieval_characteristics(gray)
        
        # Ruling pattern strength (presence of guidelines)
        ruling_strength = detect_ruling_patterns(gray)
        
        return {
            'medieval_score': float(medieval_score),
            'ruling_strength': float(ruling_strength)
        }
        
    except Exception as e:
        logger.warning(f"Paleographic indicator extraction failed: {e}")
        return {
            'medieval_score': 0.0,
            'ruling_strength': 0.0
        }


# === HELPER FUNCTIONS ===

def detect_staffline_confidence(gray: np.ndarray) -> float:
    """Original staffline detection with enhanced accuracy."""
    try:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # type: ignore
        height, width = gray.shape
        
        # Horizontal line detection
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width // 20, 1))
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Calculate confidence based on line coverage and regularity
        line_coverage = np.sum(horizontal_lines > 0) / (height * width)
        
        # Enhanced: Check for regular spacing (typical of staff lines)
        horizontal_projection = np.sum(horizontal_lines, axis=1)
        peaks = []
        for i in range(1, len(horizontal_projection) - 1):
            if horizontal_projection[i] > horizontal_projection[i-1] and horizontal_projection[i] > horizontal_projection[i+1]:
                if horizontal_projection[i] > np.mean(horizontal_projection) * 2:
                    peaks.append(i)
        
        regularity_score = 0.0
        if len(peaks) > 1:
            spacings = np.diff(peaks)
            if len(spacings) > 0:
                regularity_score = 1.0 - (np.std(spacings) / (np.mean(spacings) + 1))
                regularity_score = max(0.0, regularity_score)
        
        confidence = (line_coverage * 0.7 + regularity_score * 0.3)
        return min(1.0, confidence * 5.0)  # Scale appropriately
        
    except Exception as e:
        logger.warning(f"Staffline detection failed: {e}")
        return 0.0


def calculate_text_ratio(gray: np.ndarray) -> float:
    """Calculate ratio of text/ink pixels to total pixels."""
    try:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        text_pixels = np.sum(binary > 0)
        total_pixels = binary.size
        return text_pixels / total_pixels
    except:
        return 0.0


def calculate_margins(gray: np.ndarray) -> Dict[str, float]:
    """Calculate relative margin sizes."""
    try:
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        height, width = gray.shape
        
        # Find bounding box of all content
        coords = np.column_stack(np.where(binary > 0))
        if len(coords) == 0:
            return {'top': 0.5, 'bottom': 0.5, 'left': 0.5, 'right': 0.5}
        
        top_margin = np.min(coords[:, 0]) / height
        bottom_margin = (height - np.max(coords[:, 0])) / height
        left_margin = np.min(coords[:, 1]) / width
        right_margin = (width - np.max(coords[:, 1])) / width
        
        return {
            'top': float(top_margin),
            'bottom': float(bottom_margin),
            'left': float(left_margin),
            'right': float(right_margin)
        }
    except:
        return {'top': 0.0, 'bottom': 0.0, 'left': 0.0, 'right': 0.0}


def calculate_symmetry(binary: np.ndarray, axis: int) -> float:
    """Calculate symmetry along specified axis (0=vertical, 1=horizontal)."""
    try:
        if axis == 0:  # Vertical symmetry
            left_half = binary[:, :binary.shape[1]//2]
            right_half = np.fliplr(binary[:, binary.shape[1]//2:])
        else:  # Horizontal symmetry
            top_half = binary[:binary.shape[0]//2, :]
            bottom_half = np.flipud(binary[binary.shape[0]//2:, :])
        
        # Ensure same dimensions
        min_dim = min(left_half.shape[axis^1] if axis == 0 else left_half.shape[axis], 
                     right_half.shape[axis^1] if axis == 0 else right_half.shape[axis])
        
        if axis == 0:
            left_half = left_half[:, :min_dim]
            right_half = right_half[:, :min_dim]
        else:
            left_half = left_half[:min_dim, :]
            right_half = right_half[:min_dim, :]
        
        # Calculate similarity
        if left_half.size == 0 or right_half.size == 0:
            return 0.0
        
        similarity = np.sum(left_half == right_half) / left_half.size
        return float(similarity)
        
    except Exception as e:
        logger.warning(f"Symmetry calculation failed: {e}")
        return 0.0


def analyze_line_spacing_regularity(binary: np.ndarray) -> float:
    """Analyze regularity of line spacing."""
    try:
        # Horizontal projection to find text lines
        horizontal_proj = np.sum(binary, axis=1)
        
        # Find line centers
        smoothed = ndimage.gaussian_filter1d(horizontal_proj, sigma=2)
        line_centers = []
        
        # Simple peak detection
        threshold = np.mean(smoothed) * 1.5
        in_line = False
        line_start = 0
        
        for i, val in enumerate(smoothed):
            if val > threshold and not in_line:
                line_start = i
                in_line = True
            elif val <= threshold and in_line:
                line_centers.append((line_start + i) // 2)
                in_line = False
        
        if len(line_centers) < 2:
            return 0.0
        
        # Calculate spacing regularity
        spacings = np.diff(line_centers)
        if len(spacings) == 0:
            return 0.0
        
        regularity = 1.0 - (np.std(spacings) / (np.mean(spacings) + 1))
        return max(0.0, float(regularity))
        
    except Exception as e:
        logger.warning(f"Line spacing analysis failed: {e}")
        return 0.0


def analyze_stroke_width_consistency(binary: np.ndarray) -> float:
    """Analyze consistency of stroke widths."""
    try:
        # Distance transform to get stroke widths
        distance = ndimage.distance_transform_edt(binary)
        
        # Get stroke width measurements
        stroke_widths = distance[binary > 0]
        
        if len(stroke_widths) == 0:
            return 0.0
        
        # Calculate consistency (inverse of coefficient of variation)
        mean_width = np.mean(stroke_widths)
        std_width = np.std(stroke_widths)
        
        if mean_width == 0:
            return 0.0
        
        consistency = 1.0 - (std_width / mean_width)
        return max(0.0, float(consistency))
        
    except Exception as e:
        logger.warning(f"Stroke width analysis failed: {e}")
        return 0.0


def analyze_angular_content(binary: np.ndarray) -> float:
    """Analyze amount of angular vs curved content."""
    try:
        # Edge detection
        if hasattr(cv2, 'Canny'):
            edges = cv2.Canny(binary, 50, 150)
        else:
            logger.warning("cv2.Canny not found in your OpenCV installation.")
            edges = np.zeros_like(binary)
        
        # Corner detection
        if hasattr(cv2, 'cornerHarris'):
            corners = cv2.cornerHarris(binary.astype(np.float32), 2, 3, 0.04)
            # Calculate angular content ratio
            corner_pixels = np.sum(corners > 0.01 * corners.max()) if corners.max() > 0 else 0
        else:
            logger.warning("cv2.cornerHarris not found in your OpenCV installation.")
            corner_pixels = 0

        edge_pixels = np.sum(edges > 0)
        
        if edge_pixels == 0:
            return 0.0
        
        angular_ratio = corner_pixels / edge_pixels
        return min(1.0, float(angular_ratio))
        
    except Exception as e:
        logger.warning(f"Angular content analysis failed: {e}")
        return 0.0


def analyze_medieval_characteristics(gray: np.ndarray) -> float:
    """Analyze presence of typical medieval manuscript characteristics."""
    try:
        score = 0.0
        
        # Check for typical medieval features
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 1. Presence of decorative elements (high complexity shapes)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        complex_shapes = sum(1 for c in contours if cv2.contourArea(c) > 100 and 
                           cv2.arcLength(c, True)**2 / (4 * np.pi * cv2.contourArea(c)) > 4)  # type: ignore
        
        if complex_shapes > 0:
            score += 0.3
        
        # 2. Irregular text density (characteristic of handwritten manuscripts)
        regions = [binary[i:i+50, j:j+50] for i in range(0, binary.shape[0]-50, 50) 
                  for j in range(0, binary.shape[1]-50, 50)]
        densities = [np.sum(region) / region.size for region in regions if region.size > 0]
        
        if len(densities) > 1 and np.std(densities) > 0.1:
            score += 0.4
        
        # 3. Presence of varied stroke widths
        distance = ndimage.distance_transform_edt(binary)
        stroke_widths = distance[binary > 0]
        
        if len(stroke_widths) > 0 and np.std(stroke_widths) / (np.mean(stroke_widths) + 1) > 0.3:
            score += 0.3
        
        return min(1.0, float(score))
        
    except Exception as e:
        logger.warning(f"Medieval characteristics analysis failed: {e}")
        return 0.0


def detect_ruling_patterns(gray: np.ndarray) -> float:
    """Detect ruling patterns (guidelines) typical in medieval manuscripts."""
    try:
        # Look for very faint horizontal lines (ruling)
        # Use a lighter threshold to catch faint guidelines
        _, strong_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)  # type: ignore
        _, weak_binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)  # type: ignore
        
        # Ruling would appear in weak but not strong threshold
        ruling_candidates = weak_binary - strong_binary
        
        # Look for horizontal line patterns
        height, width = gray.shape
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width // 10, 1))
        ruling_lines = cv2.morphologyEx(ruling_candidates, cv2.MORPH_OPEN, horizontal_kernel)
        
        ruling_strength = np.sum(ruling_lines > 0) / (height * width)
        return min(1.0, float(ruling_strength * 10))  # Scale up weak signals
        
    except Exception as e:
        logger.warning(f"Ruling pattern detection failed: {e}")
        return 0.0


def get_feature_order(dataset_type: str) -> List[str]:
    """Get the ordered list of feature names for a given dataset type."""
    
    base_features = [
        'staffline_confidence', 'text_ratio', 'top_margin', 
        'bottom_margin', 'left_margin', 'right_margin'
    ]
    
    texture_features = [
        'contrast', 'homogeneity', 'energy', 'local_binary_pattern'
    ]
    
    layout_features = [
        'content_density', 'vertical_symmetry', 'horizontal_symmetry',
        'line_spacing_regularity', 'margin_balance'
    ]
    
    contour_features = [
        'shape_complexity', 'roundness_score', 'elongation_ratio', 'contour_density'
    ]
    
    script_features = [
        'ink_density_variation', 'stroke_width_consistency', 'angular_content'
    ]
    
    paleo_features = [
        'medieval_characteristics', 'ruling_pattern'
    ]
    
    if dataset_type == 'global':
        return base_features + texture_features + layout_features + script_features + paleo_features
    elif dataset_type == 'local':
        return base_features + texture_features + contour_features + script_features
    else:  # combined
        return (base_features + texture_features + layout_features + 
                contour_features + script_features + paleo_features)


def get_feature_count(dataset_type: str) -> int:
    """Get the number of features for a given dataset type."""
    return len(get_feature_order(dataset_type))


# Backward compatibility function
def extract_paleographic_features(img: Image.Image, return_dict: bool = False):
    """
    Backward compatible function that returns original 6 features.
    Use extract_enhanced_paleographic_features for extended feature sets.
    """
    features = extract_enhanced_paleographic_features(img, 'global', return_dict)
    feature_order = get_feature_order('global')[:6]
    if return_dict:
        # Ensure features is a dict
        if isinstance(features, dict):
            return {k: features.get(k, 0.0) for k in feature_order}
        else:
            # If features is a list, map to dict using order
            return {k: features[i] if i < len(features) else 0.0 for i, k in enumerate(feature_order)}
    else:
        # Ensure features is a list before slicing
        if isinstance(features, list):
            return features[:6]
        elif isinstance(features, dict):
            # Convert dict to list using order
            return [features.get(k, 0.0) for k in feature_order]
        else:
            return [0.0] * 6


# Testing function
if __name__ == "__main__":
    import sys
    
    print("Testing Enhanced POSSUMM Feature Extraction...")
    
    # Test with dummy image
    test_array = np.random.randint(0, 255, (400, 600, 3), dtype=np.uint8)
    test_img = Image.fromarray(test_array)
    
    for dataset_type in ['global', 'local', 'combined']:
        print(f"\n=== Testing {dataset_type.upper()} features ===")
        
        features_dict = extract_enhanced_paleographic_features(
            test_img, dataset_type, return_dict=True
        )
        features_list = extract_enhanced_paleographic_features(
            test_img, dataset_type, return_dict=False
        )
        
        print(f"Number of features: {len(features_list)}")
        print(f"Expected features: {get_feature_count(dataset_type)}")
        
        print("Feature names and values:")
        for name, value in list(features_dict.items())[:10]:  # Show first 10
            print(f"  {name}: {value:.4f}")
        
        if len(features_dict) > 10:
            print(f"  ... and {len(features_dict) - 10} more features")
    
    print("\n✅ Enhanced feature extraction test completed!")
    print(f"\nFeature counts by dataset type:")
    for dt in ['global', 'local', 'combined']:
        print(f"  {dt}: {get_feature_count(dt)} features")