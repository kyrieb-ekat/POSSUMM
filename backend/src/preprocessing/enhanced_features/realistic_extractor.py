#!/usr/bin/env python3
"""
Realistic Paleographic Feature Extractor for POSSUMM
30-feature extractor optimized for script tradition analysis with curvelet analysis
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Any, Tuple
import logging
from scipy.fft import fft2, fftshift

from .base_extractor import BaseFeatureExtractor

logger = logging.getLogger(__name__)

class RealisticPaleographicExtractor(BaseFeatureExtractor):
    """
    Realistic feature extractor focused on script tradition characteristics
    30 features for global dataset, 28 for local dataset
    Includes curvelet analysis and removes condition-dependent features
    """
    
    def _load_config(self, **kwargs) -> Dict[str, Any]:
        """Load configuration for realistic extractor"""
        config = {
            'feature_type': 'realistic',
            'description': 'Script-tradition focused paleographic analysis',
            'remove_condition_dependent': True,
            'include_curvelet_analysis': True,
            'focus': 'writing_style_patterns'
        }
        
        if self.dataset_type == 'global':
            config.update({
                'num_features': 30,
                'include_layout': True,
                'include_curvelets': True,
                'include_directional_analysis': True
            })
        else:  # local
            config.update({
                'num_features': 28,
                'include_layout': False,
                'include_curvelets': True,
                'include_directional_analysis': True
            })
        
        # Override with any provided kwargs
        config.update(kwargs)
        return config
    
    def _initialize_feature_names(self) -> List[str]:
        """Initialize feature names for realistic extractor"""
        
        names = [
            # Core features (6)
            'horizontal_line_density', 'ink_density_ratio', 'top_margin', 
            'bottom_margin', 'left_margin', 'right_margin',
            
            # Robust texture features (3) - removed GLCM features
            'edge_density', 'ink_region_intensity_variance', 'lbp_uniformity',
            
            # Component features (6)
            'component_count_normalized', 'average_component_size',
            'component_aspect_ratio_mean', 'component_extent_mean',
            'stroke_consistency_index', 'angular_vs_curved_ratio',
            
            # Spatial pattern features (5)
            'horizontal_projection_regularity', 'vertical_projection_variability',
            'horizontal_structure_strength', 'inter_component_spacing_mean',
            'content_distribution_entropy',
            
            # Stroke features (5)
            'stroke_width_estimation_mean', 'stroke_width_estimation_variance',
            'dominant_stroke_orientation', 'stroke_orientation_variance',
            'curvature_mean',
            
            # Curvelet features (3)
            'curvelet_directional_energy', 'curvelet_scale_consistency',
            'curvelet_orientation_preference'
        ]
        
        # Add layout features for global dataset
        if self.config.get('include_layout', False):
            names.extend([
                'vertical_symmetry_score', 'content_organization_score'
            ])
        
        return names
    
    def extract_features(self, img: Image.Image) -> Dict[str, float]:
        """Extract all realistic paleographic features"""
        
        try:
            # Prepare image
            gray, binary = self._prepare_image(img)
            
            features = {}
            
            # 1. Core structural features (6)
            features.update(self._extract_core_features(gray, binary))
            
            # 2. Robust texture features (3)
            features.update(self._extract_robust_texture_features(gray, binary))
            
            # 3. Connected component analysis (6)
            features.update(self._extract_component_features(binary))
            
            # 4. Spatial pattern analysis (5)
            features.update(self._extract_spatial_patterns(gray, binary))
            
            # 5. Stroke and orientation analysis (5)
            features.update(self._extract_stroke_features(gray, binary))
            
            # 6. Curvelet analysis (3)
            features.update(self._extract_curvelet_features(gray))
            
            # 7. Layout features (2) - global only
            if self.config.get('include_layout', False):
                features.update(self._extract_layout_features(gray, binary))
            
            return self._validate_features(features)
            
        except Exception as e:
            logger.error(f"Realistic feature extraction failed: {e}")
            return {name: 0.0 for name in self.feature_names}
    
    def _extract_core_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract core structural features"""
        
        height, width = gray.shape
        
        # 1. Horizontal line density (was staffline_confidence)
        horizontal_line_density = self._detect_horizontal_lines(gray)
        
        # 2. Ink density ratio (was text_ratio)
        ink_density_ratio = np.sum(binary > 0) / (height * width)
        
        # 3-6. Margin calculations
        margins = self._calculate_margins(binary)
        
        return {
            'horizontal_line_density': horizontal_line_density,
            'ink_density_ratio': ink_density_ratio,
            'top_margin': margins['top'],
            'bottom_margin': margins['bottom'],
            'left_margin': margins['left'],
            'right_margin': margins['right']
        }
    
    def _extract_robust_texture_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract texture features focused on writing style"""
        
        try:
            # 1. Edge density - writing style characteristic
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
            
            # 2. Ink region intensity variance - only within dark regions
            ink_pixels = gray[binary > 0]
            if len(ink_pixels) > 0:
                ink_region_intensity_variance = np.var(ink_pixels) / (255.0**2)
            else:
                ink_region_intensity_variance = 0.0
            
            # 3. Local Binary Pattern uniformity
            lbp_uniformity = self._compute_lbp_uniformity(gray)
            
            return {
                'edge_density': edge_density,
                'ink_region_intensity_variance': ink_region_intensity_variance,
                'lbp_uniformity': lbp_uniformity
            }
            
        except Exception as e:
            logger.warning(f"Texture feature extraction failed: {e}")
            return {
                'edge_density': 0.0,
                'ink_region_intensity_variance': 0.0,
                'lbp_uniformity': 0.5
            }
    
    def _extract_component_features(self, binary: np.ndarray) -> Dict[str, float]:
        """Extract connected component features"""
        
        try:
            # Find connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            
            if num_labels <= 1:
                return {
                    'component_count_normalized': 0.0,
                    'average_component_size': 0.0,
                    'component_aspect_ratio_mean': 1.0,
                    'component_extent_mean': 1.0,
                    'stroke_consistency_index': 1.0,
                    'angular_vs_curved_ratio': 0.5
                }
            
            # Extract component properties
            areas = stats[1:, cv2.CC_STAT_AREA]
            widths = stats[1:, cv2.CC_STAT_WIDTH]
            heights = stats[1:, cv2.CC_STAT_HEIGHT]
            
            # Basic statistics
            total_area = binary.shape[0] * binary.shape[1]
            component_count_normalized = (num_labels - 1) / (total_area / 10000)
            average_component_size = np.mean(areas) if len(areas) > 0 else 0
            
            # Shape analysis
            if len(areas) > 0:
                aspect_ratios = widths / np.maximum(heights, 1)
                component_aspect_ratio_mean = np.mean(aspect_ratios)
                component_extent_mean = np.mean(areas / (widths * heights))
            else:
                component_aspect_ratio_mean = 1.0
                component_extent_mean = 1.0
            
            # Advanced analysis
            stroke_consistency_index = self._compute_stroke_consistency(binary)
            angular_vs_curved_ratio = self._compute_angular_curved_ratio(binary)
            
            return {
                'component_count_normalized': component_count_normalized,
                'average_component_size': average_component_size,
                'component_aspect_ratio_mean': component_aspect_ratio_mean,
                'component_extent_mean': component_extent_mean,
                'stroke_consistency_index': stroke_consistency_index,
                'angular_vs_curved_ratio': angular_vs_curved_ratio
            }
            
        except Exception as e:
            logger.warning(f"Component feature extraction failed: {e}")
            return {
                'component_count_normalized': 0.0,
                'average_component_size': 0.0,
                'component_aspect_ratio_mean': 1.0,
                'component_extent_mean': 1.0,
                'stroke_consistency_index': 1.0,
                'angular_vs_curved_ratio': 0.5
            }
    
    def _extract_spatial_patterns(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract spatial organization patterns"""
        
        try:
            # 1. Horizontal projection regularity
            h_projection = np.sum(binary, axis=1)
            horizontal_regularity = self._measure_projection_regularity(h_projection)
            
            # 2. Vertical projection variability
            v_projection = np.sum(binary, axis=0)
            vertical_variability = self._safe_divide(
                np.std(v_projection), np.mean(v_projection), 0.0
            )
            
            # 3. Horizontal structure strength
            horizontal_structure_strength = self._measure_horizontal_structures(gray)
            
            # 4. Inter-component spacing
            spacing_mean = self._analyze_component_spacing(binary)
            
            # 5. Content distribution entropy
            content_entropy = self._calculate_content_distribution_entropy(binary)
            
            return {
                'horizontal_projection_regularity': horizontal_regularity,
                'vertical_projection_variability': vertical_variability,
                'horizontal_structure_strength': horizontal_structure_strength,
                'inter_component_spacing_mean': spacing_mean,
                'content_distribution_entropy': content_entropy
            }
            
        except Exception as e:
            logger.warning(f"Spatial pattern extraction failed: {e}")
            return {
                'horizontal_projection_regularity': 0.5,
                'vertical_projection_variability': 0.5,
                'horizontal_structure_strength': 0.5,
                'inter_component_spacing_mean': 0.5,
                'content_distribution_entropy': 0.5
            }
    
    def _extract_stroke_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract stroke-related features"""
        
        try:
            # Stroke width analysis
            dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
            stroke_pixels = dist_transform[binary > 0]
            
            if len(stroke_pixels) > 0:
                stroke_width_mean = np.mean(stroke_pixels * 2)
                stroke_width_variance = self._safe_divide(
                    np.var(stroke_pixels * 2), stroke_width_mean**2, 0.0
                )
            else:
                stroke_width_mean = 0.0
                stroke_width_variance = 0.0
            
            # Orientation analysis
            orientation_stats = self._analyze_stroke_orientations(gray)
            
            # Curvature analysis
            curvature_mean = self._analyze_curvature_characteristics(binary)
            
            return {
                'stroke_width_estimation_mean': stroke_width_mean,
                'stroke_width_estimation_variance': stroke_width_variance,
                'dominant_stroke_orientation': orientation_stats['dominant'],
                'stroke_orientation_variance': orientation_stats['variance'],
                'curvature_mean': curvature_mean
            }
            
        except Exception as e:
            logger.warning(f"Stroke feature extraction failed: {e}")
            return {
                'stroke_width_estimation_mean': 0.0,
                'stroke_width_estimation_variance': 0.0,
                'dominant_stroke_orientation': 0.0,
                'stroke_orientation_variance': 0.0,
                'curvature_mean': 0.0
            }
    
    def _extract_curvelet_features(self, gray: np.ndarray) -> Dict[str, float]:
        """Extract curvelet-based directional features"""
        
        try:
            # Implement curvelet-like transform
            curvelet_features = self._compute_curvelet_transform(gray)
            
            return {
                'curvelet_directional_energy': curvelet_features['directional_energy'],
                'curvelet_scale_consistency': curvelet_features['scale_consistency'],
                'curvelet_orientation_preference': curvelet_features['orientation_preference']
            }
            
        except Exception as e:
            logger.warning(f"Curvelet feature extraction failed: {e}")
            return {
                'curvelet_directional_energy': 0.5,
                'curvelet_scale_consistency': 0.5,
                'curvelet_orientation_preference': 0.5
            }
    
    def _extract_layout_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract layout features (global only)"""
        
        try:
            # Symmetry analysis
            vertical_symmetry = self._analyze_vertical_symmetry(binary)
            
            # Content organization
            organization_score = self._measure_content_organization(binary)
            
            return {
                'vertical_symmetry_score': vertical_symmetry,
                'content_organization_score': organization_score
            }
            
        except Exception as e:
            logger.warning(f"Layout feature extraction failed: {e}")
            return {
                'vertical_symmetry_score': 0.5,
                'content_organization_score': 0.5
            }
    
    # Implementation helper methods
    
    def _detect_horizontal_lines(self, gray: np.ndarray) -> float:
        """Detect horizontal line density"""
        try:
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=max(30, gray.shape[1]//10))
            
            if lines is not None:
                horizontal_lines = 0
                for line in lines:
                    rho, theta = line[0]
                    angle = theta * 180 / np.pi
                    if abs(angle) < 10 or abs(angle - 180) < 10:
                        horizontal_lines += 1
                
                expected_lines = gray.shape[0] // 50
                density = min(1.0, horizontal_lines / max(1, expected_lines))
                return density
            return 0.0
        except:
            return 0.0
    
    def _calculate_margins(self, binary: np.ndarray) -> Dict[str, float]:
        """Calculate margin sizes"""
        try:
            height, width = binary.shape
            coords = np.column_stack(np.where(binary > 0))
            if len(coords) == 0:
                return {'top': 0.0, 'bottom': 0.0, 'left': 0.0, 'right': 0.0}
            
            min_row, min_col = coords.min(axis=0)
            max_row, max_col = coords.max(axis=0)
            
            return {
                'top': min_row / height,
                'bottom': (height - max_row - 1) / height,
                'left': min_col / width,
                'right': (width - max_col - 1) / width
            }
        except:
            return {'top': 0.0, 'bottom': 0.0, 'left': 0.0, 'right': 0.0}
    
    def _compute_lbp_uniformity(self, gray: np.ndarray) -> float:
        """Compute Local Binary Pattern uniformity"""
        try:
            kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
            lbp_like = cv2.filter2D(gray, cv2.CV_32F, kernel)
            uniformity = 1.0 - self._safe_divide(
                np.std(lbp_like), np.mean(np.abs(lbp_like)), 0.0
            )
            return self._normalize_to_range(uniformity, 0.0, 1.0)
        except:
            return 0.5
    
    def _compute_stroke_consistency(self, binary: np.ndarray) -> float:
        """Compute stroke width consistency"""
        try:
            dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
            stroke_widths = dist_transform[binary > 0] * 2
            
            if len(stroke_widths) > 0:
                mean_width = np.mean(stroke_widths)
                if mean_width > 0:
                    cv = np.std(stroke_widths) / mean_width
                    consistency = 1.0 / (1.0 + cv)
                    return consistency
            return 0.5
        except:
            return 0.5
    
    def _compute_angular_curved_ratio(self, binary: np.ndarray) -> float:
        """Compute angular vs curved content ratio"""
        try:
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return 0.5
            
            total_corners = 0
            total_perimeter = 0
            
            for contour in contours:
                if len(contour) < 5:
                    continue
                
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                corners = len(approx)
                perimeter = cv2.arcLength(contour, True)
                
                if perimeter > 0:
                    total_corners += corners
                    total_perimeter += perimeter
            
            if total_perimeter > 0:
                angular_density = total_corners / (total_perimeter / 100)
                angular_ratio = min(1.0, angular_density / 10)
                return angular_ratio
            
            return 0.5
        except:
            return 0.5
    
    def _measure_projection_regularity(self, projection: np.ndarray) -> float:
        """Measure regularity of projection"""
        try:
            if len(projection) < 3:
                return 0.0
            
            # Find peaks
            threshold = np.max(projection) * 0.3
            peaks = []
            
            for i in range(1, len(projection)-1):
                if (projection[i] > threshold and 
                    projection[i] > projection[i-1] and 
                    projection[i] > projection[i+1]):
                    peaks.append(i)
            
            if len(peaks) < 2:
                return 0.0
            
            # Calculate spacing regularity
            spacings = np.diff(peaks)
            if len(spacings) < 2:
                return 1.0
            
            mean_spacing = np.mean(spacings)
            if mean_spacing > 0:
                cv = np.std(spacings) / mean_spacing
                regularity = 1.0 / (1.0 + cv)
                return regularity
            return 0.0
        except:
            return 0.0
    
    def _measure_horizontal_structures(self, gray: np.ndarray) -> float:
        """Measure strength of horizontal structures"""
        try:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (gray.shape[1]//20, 1))
            horizontal = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
            strength = self._safe_divide(np.sum(horizontal), np.sum(gray), 0.0)
            return min(1.0, strength * 5)
        except:
            return 0.0
    
    def _analyze_component_spacing(self, binary: np.ndarray) -> float:
        """Analyze spacing between components"""
        try:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            
            if num_labels <= 2:
                return 0.0
            
            centroids = centroids[1:]  # Remove background
            distances = []
            
            for i in range(len(centroids)):
                for j in range(i+1, len(centroids)):
                    dist = np.linalg.norm(centroids[i] - centroids[j])
                    distances.append(dist)
            
            if distances:
                diagonal = np.sqrt(binary.shape[0]**2 + binary.shape[1]**2)
                normalized_distances = np.array(distances) / diagonal
                return np.mean(normalized_distances)
            
            return 0.0
        except:
            return 0.0
    
    def _calculate_content_distribution_entropy(self, binary: np.ndarray) -> float:
        """Calculate entropy of content distribution"""
        try:
            h, w = binary.shape
            grid_size = 8
            cell_h, cell_w = h // grid_size, w // grid_size
            
            densities = []
            for i in range(grid_size):
                for j in range(grid_size):
                    y1, y2 = i * cell_h, (i + 1) * cell_h
                    x1, x2 = j * cell_w, (j + 1) * cell_w
                    cell = binary[y1:y2, x1:x2]
                    density = np.sum(cell > 0) / max(1, cell.size)
                    densities.append(density)
            
            densities = np.array(densities)
            total_density = np.sum(densities)
            if total_density > 0:
                densities = densities / total_density
                densities = densities[densities > 0]
                
                if len(densities) > 0:
                    entropy = -np.sum(densities * np.log2(densities + 1e-10))
                    max_entropy = np.log2(len(densities))
                    return entropy / max_entropy if max_entropy > 0 else 0
            return 0.0
        except:
            return 0.0
    
    def _analyze_stroke_orientations(self, gray: np.ndarray) -> Dict[str, float]:
        """Analyze stroke orientations"""
        try:
            grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            
            angles = np.arctan2(grad_y, grad_x)
            magnitudes = np.sqrt(grad_x**2 + grad_y**2)
            
            # Use strong gradients only
            strong_gradients = magnitudes > np.percentile(magnitudes, 75)
            if np.sum(strong_gradients) > 0:
                weighted_angles = angles[strong_gradients]
                weighted_angles = (weighted_angles * 180 / np.pi) % 180
                
                # Find dominant orientation
                hist, bins = np.histogram(weighted_angles, bins=18, range=(0, 180))
                dominant_bin = np.argmax(hist)
                dominant_orientation = (bins[dominant_bin] + bins[dominant_bin + 1]) / 2
                
                # Calculate variance
                orientation_variance = np.var(weighted_angles) / (180**2)
                
                return {
                    'dominant': dominant_orientation / 180.0,
                    'variance': orientation_variance
                }
            
            return {'dominant': 0.0, 'variance': 0.0}
        except:
            return {'dominant': 0.0, 'variance': 0.0}
    
    def _analyze_curvature_characteristics(self, binary: np.ndarray) -> float:
        """Analyze curvature of contours"""
        try:
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return 0.0
            
            curvatures = []
            for contour in contours:
                if len(contour) < 5:
                    continue
                
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                corners = len(approx)
                perimeter = cv2.arcLength(contour, True)
                
                if perimeter > 0:
                    curvature = corners / perimeter
                    curvatures.append(curvature)
            
            return np.mean(curvatures) if curvatures else 0.0
        except:
            return 0.0
    
    def _compute_curvelet_transform(self, gray: np.ndarray) -> Dict[str, float]:
        """Compute curvelet-like directional analysis"""
        try:
            # Resize for efficient FFT
            h, w = gray.shape
            size = min(256, 2**int(np.log2(min(h, w))))
            gray_resized = cv2.resize(gray, (size, size))
            
            # FFT analysis
            f_transform = fft2(gray_resized)
            f_shift = fftshift(f_transform)
            magnitude_spectrum = np.abs(f_shift)
            
            # Directional analysis
            center = size // 2
            angles = np.linspace(0, 2*np.pi, 9)[:-1]  # 8 directions
            directional_energies = []
            
            for angle in angles:
                wedge_filter = self._create_wedge_filter(size, center, angle, np.pi/8)
                filtered_spectrum = magnitude_spectrum * wedge_filter
                energy = np.sum(filtered_spectrum)
                directional_energies.append(energy)
            
            directional_energies = np.array(directional_energies)
            total_energy = np.sum(directional_energies)
            
            if total_energy > 0:
                directional_energies = directional_energies / total_energy
                
                # Compute features
                directional_energy = np.max(directional_energies)
                scale_consistency = 1.0 - np.std(directional_energies)
                
                # Orientation preference (inverse entropy)
                entropy = -np.sum(directional_energies * np.log2(directional_energies + 1e-10))
                max_entropy = np.log2(len(directional_energies))
                orientation_preference = 1.0 - (entropy / max_entropy)
            else:
                directional_energy = 0.5
                scale_consistency = 0.5
                orientation_preference = 0.5
            
            return {
                'directional_energy': directional_energy,
                'scale_consistency': scale_consistency,
                'orientation_preference': orientation_preference
            }
            
        except Exception as e:
            logger.warning(f"Curvelet transform failed: {e}")
            return {
                'directional_energy': 0.5,
                'scale_consistency': 0.5,
                'orientation_preference': 0.5
            }
    
    def _create_wedge_filter(self, size: int, center: int, angle: float, width: float) -> np.ndarray:
        """Create wedge-shaped filter for directional analysis"""
        y, x = np.ogrid[:size, :size]
        y_centered = y - center
        x_centered = x - center
        
        # Polar coordinates
        angles = np.arctan2(y_centered, x_centered)
        
        # Create wedge
        angle_diff = np.abs(((angles - angle + np.pi) % (2*np.pi)) - np.pi)
        wedge = (angle_diff <= width/2).astype(float)
        
        # Radial weighting
        radii = np.sqrt(x_centered**2 + y_centered**2)
        radial_weight = np.exp(-(radii - size/4)**2 / (2*(size/8)**2))
        
        return wedge * radial_weight
    
    def _analyze_vertical_symmetry(self, binary: np.ndarray) -> float:
        """Analyze vertical (left-right) symmetry"""
        try:
            h, w = binary.shape
            
            left_half = binary[:, :w//2]
            right_half = binary[:, w//2:]
            right_half_flipped = np.fliplr(right_half)
            
            # Match dimensions
            min_width = min(left_half.shape[1], right_half_flipped.shape[1])
            left_half = left_half[:, :min_width]
            right_half_flipped = right_half_flipped[:, :min_width]
            
            if left_half.size > 0 and right_half_flipped.size > 0:
                correlation = np.corrcoef(left_half.flatten(), right_half_flipped.flatten())[0, 1]
                return max(0.0, correlation)
            return 0.0
        except:
            return 0.0
    
    def _measure_content_organization(self, binary: np.ndarray) -> float:
        """Measure overall content organization"""
        try:
            h_projection = np.sum(binary, axis=1)
            v_projection = np.sum(binary, axis=0)
            
            h_regularity = self._measure_projection_regularity(h_projection)
            v_regularity = self._measure_projection_regularity(v_projection)
            
            return (h_regularity + v_regularity) / 2
        except:
            return 0.0


# Convenience function for direct usage
def extract_realistic_paleographic_features(img: Image.Image, dataset_type: str = 'global', 
                                          return_dict: bool = False):
    """
    Extract realistic paleographic features with curvelet analysis
    
    Args:
        img: PIL Image in RGB format
        dataset_type: 'global' or 'local'
        return_dict: Whether to return dict or list
        
    Returns:
        Feature dictionary or list
    """
    extractor = RealisticPaleographicExtractor(dataset_type)
    
    if return_dict:
        return extractor.extract_features(img)
    else:
        return extractor.get_feature_vector(img)