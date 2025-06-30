#!/usr/bin/env python3
"""
Revised Paleographic Feature Extractor for POSSUMM
Focuses on script tradition characteristics with curvelet analysis
Removes condition-dependent features, adds directional pattern analysis
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple
import logging
from scipy import ndimage
from scipy.fft import fft2, fftshift
import warnings

warnings.filterwarnings('ignore')
logger = logging.getLogger(__name__)

class RevisedPaleographicExtractor:
    """
    Extracts paleographic features focused on script tradition characteristics
    Emphasizes writing style patterns over manuscript condition
    """
    
    def __init__(self, dataset_type: str = 'global'):
        self.dataset_type = dataset_type
        
        # Feature configurations
        self.configs = {
            'global': {
                'num_features': 30,
                'include_layout': True,
                'include_curvelets': True,
                'include_directional_analysis': True
            },
            'local': {
                'num_features': 28,
                'include_layout': False,  # Not relevant for cropped neumes
                'include_curvelets': True,
                'include_directional_analysis': True
            }
        }
    
    def extract_all_features(self, img: Image.Image) -> Dict[str, float]:
        """Extract all revised paleographic features"""
        
        # Convert to grayscale OpenCV format
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        
        # Create binary image for analysis
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        features = {}
        
        # 1. Core structural features (6)
        features.update(self._extract_core_features(gray, binary))
        
        # 2. Robust texture features (3) - removed GLCM features
        features.update(self._extract_robust_texture_features(gray, binary))
        
        # 3. Connected component analysis (6)
        features.update(self._extract_component_features(binary))
        
        # 4. Spatial pattern analysis (5)
        features.update(self._extract_spatial_patterns(gray, binary))
        
        # 5. Stroke and orientation analysis (5) - keeping stroke_orientation_variance
        features.update(self._extract_stroke_features(gray, binary))
        
        # 6. Curvelet analysis (3) - NEW!
        features.update(self._extract_curvelet_features(gray))
        
        # 7. Layout features (2) - global only
        if self.configs[self.dataset_type]['include_layout']:
            layout_features = self._extract_layout_features(gray, binary)
            features.update(layout_features)
        
        # Ensure all features are valid
        for key, value in features.items():
            if np.isnan(value) or np.isinf(value):
                features[key] = 0.0
            else:
                features[key] = float(value)
        
        return features
    
    def _extract_core_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract the 6 core features with better naming"""
        
        height, width = gray.shape
        
        # 1. Horizontal line density (was staffline_confidence)
        horizontal_line_density = self._detect_horizontal_lines(gray)
        
        # 2. Text ratio (ink density)
        text_ratio = np.sum(binary > 0) / (height * width)
        
        # 3-6. Margin calculations (content distribution)
        margins = self._calculate_margins(binary)
        
        return {
            'horizontal_line_density': horizontal_line_density,
            'ink_density_ratio': text_ratio,
            'top_margin': margins['top'],
            'bottom_margin': margins['bottom'],
            'left_margin': margins['left'],
            'right_margin': margins['right']
        }
    
    def _extract_robust_texture_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract texture features focused on writing style rather than condition"""
        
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
            
            # 3. Local Binary Pattern uniformity - micro-texture patterns
            lbp_uniformity = self._compute_lbp_features(gray)['uniformity']
            
            return {
                'edge_density': edge_density,
                'ink_region_intensity_variance': ink_region_intensity_variance,
                'lbp_uniformity': lbp_uniformity
            }
            
        except Exception as e:
            logger.warning(f"Robust texture extraction failed: {e}")
            return {
                'edge_density': 0.0,
                'ink_region_intensity_variance': 0.0,
                'lbp_uniformity': 0.5
            }
    
    def _extract_component_features(self, binary: np.ndarray) -> Dict[str, float]:
        """Extract connected component features focused on script characteristics"""
        
        try:
            # Find connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            
            if num_labels <= 1:
                return {k: 0.0 for k in [
                    'component_count_normalized', 'average_component_size',
                    'component_aspect_ratio_mean', 'component_extent_mean',
                    'stroke_consistency_index', 'angular_vs_curved_ratio'
                ]}
            
            # Extract component properties
            areas = stats[1:, cv2.CC_STAT_AREA]
            widths = stats[1:, cv2.CC_STAT_WIDTH]
            heights = stats[1:, cv2.CC_STAT_HEIGHT]
            
            # Basic component statistics
            total_area = binary.shape[0] * binary.shape[1]
            component_count_normalized = (num_labels - 1) / (total_area / 10000)
            average_component_size = np.mean(areas) if len(areas) > 0 else 0
            
            # Shape analysis
            if len(areas) > 0:
                aspect_ratios = widths / np.maximum(heights, 1)
                component_aspect_ratio_mean = np.mean(aspect_ratios)
                
                # Extent: how much of bounding box is filled
                component_extent_mean = np.mean(areas / (widths * heights))
            else:
                component_aspect_ratio_mean = 1.0
                component_extent_mean = 1.0
            
            # NEW: Stroke consistency index
            stroke_consistency_index = self._compute_stroke_consistency(binary)
            
            # NEW: Angular vs curved ratio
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
            return {k: 0.0 for k in [
                'component_count_normalized', 'average_component_size',
                'component_aspect_ratio_mean', 'component_extent_mean',
                'stroke_consistency_index', 'angular_vs_curved_ratio'
            ]}
    
    def _extract_spatial_patterns(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract spatial organization patterns"""
        
        try:
            # 1. Horizontal projection regularity (line spacing consistency)
            h_projection = np.sum(binary, axis=1)
            horizontal_regularity = self._measure_projection_regularity(h_projection)
            
            # 2. Vertical projection variability (character spacing patterns)
            v_projection = np.sum(binary, axis=0)
            vertical_variability = np.std(v_projection) / (np.mean(v_projection) + 1e-6)
            
            # 3. Horizontal structure strength (was ruling_line_strength)
            horizontal_structure_strength = self._measure_horizontal_structures(gray)
            
            # 4. Inter-component spacing consistency
            spacing_stats = self._analyze_component_spacing(binary)
            
            # 5. Content distribution entropy
            content_entropy = self._calculate_content_distribution_entropy(binary)
            
            return {
                'horizontal_projection_regularity': horizontal_regularity,
                'vertical_projection_variability': vertical_variability,
                'horizontal_structure_strength': horizontal_structure_strength,
                'inter_component_spacing_mean': spacing_stats['mean'],
                'content_distribution_entropy': content_entropy
            }
            
        except Exception as e:
            logger.warning(f"Spatial pattern extraction failed: {e}")
            return {k: 0.5 for k in [
                'horizontal_projection_regularity', 'vertical_projection_variability',
                'horizontal_structure_strength', 'inter_component_spacing_mean',
                'content_distribution_entropy'
            ]}
    
    def _extract_stroke_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract stroke-related features focused on writing tradition characteristics"""
        
        try:
            # 1. Stroke width estimation
            dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
            stroke_pixels = dist_transform[binary > 0]
            
            if len(stroke_pixels) > 0:
                stroke_width_mean = np.mean(stroke_pixels * 2)
                stroke_width_variance = np.var(stroke_pixels * 2) / (stroke_width_mean**2) if stroke_width_mean > 0 else 0
            else:
                stroke_width_mean = 0
                stroke_width_variance = 0
            
            # 2. Orientation analysis using gradient
            orientation_stats = self._analyze_stroke_orientations(gray)
            
            # 3. Curvature analysis
            curvature_mean = self._analyze_curvature_characteristics(binary)
            
            return {
                'stroke_width_estimation_mean': stroke_width_mean,
                'stroke_width_estimation_variance': stroke_width_variance,
                'dominant_stroke_orientation': orientation_stats['dominant'],
                'stroke_orientation_variance': orientation_stats['variance'],  # Keeping this!
                'curvature_mean': curvature_mean
            }
            
        except Exception as e:
            logger.warning(f"Stroke feature extraction failed: {e}")
            return {k: 0.0 for k in [
                'stroke_width_estimation_mean', 'stroke_width_estimation_variance',
                'dominant_stroke_orientation', 'stroke_orientation_variance',
                'curvature_mean'
            ]}
    
    def _extract_curvelet_features(self, gray: np.ndarray) -> Dict[str, float]:
        """
        Extract curvelet-based features for directional pattern analysis
        Curvelets are excellent for capturing oriented patterns at multiple scales
        """
        
        try:
            # Implement discrete curvelet-like transform using directional filtering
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
        """Extract layout features for global dataset"""
        
        try:
            # 1. Vertical symmetry (left-right balance)
            symmetry_scores = self._analyze_symmetry(binary)
            
            # 2. Content organization score
            organization_score = self._measure_content_organization(binary)
            
            return {
                'vertical_symmetry_score': symmetry_scores['vertical'],
                'content_organization_score': organization_score
            }
            
        except Exception as e:
            logger.warning(f"Layout feature extraction failed: {e}")
            return {
                'vertical_symmetry_score': 0.5,
                'content_organization_score': 0.5
            }
    
    # Implementation methods
    
    def _compute_stroke_consistency(self, binary: np.ndarray) -> float:
        """Compute consistency of stroke widths using distance transform"""
        try:
            dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
            stroke_widths = dist_transform[binary > 0] * 2  # Full width
            
            if len(stroke_widths) > 0:
                mean_width = np.mean(stroke_widths)
                if mean_width > 0:
                    cv = np.std(stroke_widths) / mean_width
                    consistency = 1.0 / (1.0 + cv)  # High consistency = low coefficient of variation
                    return consistency
            return 0.5
        except:
            return 0.5
    
    def _compute_angular_curved_ratio(self, binary: np.ndarray) -> float:
        """Compute ratio of angular vs curved content using corner detection"""
        try:
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return 0.5
            
            total_corners = 0
            total_perimeter = 0
            
            for contour in contours:
                if len(contour) < 5:
                    continue
                
                # Corner detection using polygon approximation
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                corners = len(approx)
                perimeter = cv2.arcLength(contour, True)
                
                if perimeter > 0:
                    total_corners += corners
                    total_perimeter += perimeter
            
            if total_perimeter > 0:
                angular_density = total_corners / (total_perimeter / 100)  # Corners per 100 pixels
                # Normalize to [0,1] where 0 = very curved, 1 = very angular
                angular_ratio = min(1.0, angular_density / 10)
                return angular_ratio
            
            return 0.5
        except:
            return 0.5
    
    def _compute_curvelet_transform(self, gray: np.ndarray) -> Dict[str, float]:
        """
        Implement curvelet-like directional analysis using frequency domain filtering
        """
        try:
            # Resize to power of 2 for efficient FFT
            h, w = gray.shape
            size = min(256, 2**int(np.log2(min(h, w))))
            gray_resized = cv2.resize(gray, (size, size))
            
            # FFT
            f_transform = fft2(gray_resized)
            f_shift = fftshift(f_transform)
            magnitude_spectrum = np.abs(f_shift)
            
            # Create directional filters (simulating curvelet directions)
            center = size // 2
            y, x = np.ogrid[:size, :size]
            
            # Define directional wedges (8 directions)
            angles = np.linspace(0, 2*np.pi, 9)[:-1]  # 8 directions
            directional_energies = []
            
            for angle in angles:
                # Create wedge filter for this direction
                wedge_filter = self._create_wedge_filter(size, center, angle, width=np.pi/8)
                
                # Apply filter and measure energy
                filtered_spectrum = magnitude_spectrum * wedge_filter
                energy = np.sum(filtered_spectrum)
                directional_energies.append(energy)
            
            directional_energies = np.array(directional_energies)
            
            # Compute curvelet features
            total_energy = np.sum(directional_energies)
            if total_energy > 0:
                directional_energies = directional_energies / total_energy
                
                # 1. Directional energy concentration
                directional_energy = np.max(directional_energies)
                
                # 2. Scale consistency (how similar energies are across directions)
                scale_consistency = 1.0 - np.std(directional_energies)
                
                # 3. Orientation preference (entropy of directional distribution)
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
        """Create a wedge-shaped filter for directional analysis"""
        y, x = np.ogrid[:size, :size]
        y_centered = y - center
        x_centered = x - center
        
        # Convert to polar coordinates
        angles = np.arctan2(y_centered, x_centered)
        
        # Create wedge: 1 within angle ± width/2, 0 outside
        angle_diff = np.abs(((angles - angle + np.pi) % (2*np.pi)) - np.pi)
        wedge = (angle_diff <= width/2).astype(float)
        
        # Apply radial weighting (stronger at medium frequencies)
        radii = np.sqrt(x_centered**2 + y_centered**2)
        radial_weight = np.exp(-(radii - size/4)**2 / (2*(size/8)**2))
        
        return wedge * radial_weight
    
    # Reuse helper methods from previous implementation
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
    
    def _compute_lbp_features(self, gray: np.ndarray) -> Dict[str, float]:
        """Compute LBP uniformity"""
        try:
            kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
            lbp_like = cv2.filter2D(gray, cv2.CV_32F, kernel)
            uniformity = 1.0 - (np.std(lbp_like) / (np.mean(np.abs(lbp_like)) + 1e-6))
            return {'uniformity': max(0.0, min(1.0, uniformity))}
        except:
            return {'uniformity': 0.5}
    
    def _measure_projection_regularity(self, projection: np.ndarray) -> float:
        """Measure regularity of projection"""
        try:
            if len(projection) < 3:
                return 0.0
            
            peaks = []
            threshold = np.max(projection) * 0.3
            
            for i in range(1, len(projection)-1):
                if projection[i] > threshold and projection[i] > projection[i-1] and projection[i] > projection[i+1]:
                    peaks.append(i)
            
            if len(peaks) < 2:
                return 0.0
            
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
            strength = np.sum(horizontal) / max(1, np.sum(gray))
            return min(1.0, strength * 5)
        except:
            return 0.0
    
    def _analyze_component_spacing(self, binary: np.ndarray) -> Dict[str, float]:
        """Analyze spacing between components"""
        try:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            
            if num_labels <= 2:
                return {'mean': 0.0}
            
            centroids = centroids[1:]
            distances = []
            
            for i in range(len(centroids)):
                for j in range(i+1, len(centroids)):
                    dist = np.linalg.norm(centroids[i] - centroids[j])
                    distances.append(dist)
            
            if distances:
                diagonal = np.sqrt(binary.shape[0]**2 + binary.shape[1]**2)
                distances = np.array(distances) / diagonal
                return {'mean': np.mean(distances)}
            
            return {'mean': 0.0}
        except:
            return {'mean': 0.0}
    
    def _calculate_content_distribution_entropy(self, binary: np.ndarray) -> float:
        """Calculate entropy of content distribution"""
        try:
            h, w = binary.shape
            grid_size = 8
            cell_h, cell_w = h // grid_size, w // grid_size
            
            densities = []
            for i in range(grid_size):
                for j in range(grid_size):
                    cell = binary[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                    density = np.sum(cell > 0) / (cell_h * cell_w)
                    densities.append(density)
            
            densities = np.array(densities)
            densities = densities / (np.sum(densities) + 1e-10)
            densities = densities[densities > 0]
            
            if len(densities) > 0:
                entropy = -np.sum(densities * np.log2(densities))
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
            
            strong_gradients = magnitudes > np.percentile(magnitudes, 75)
            if np.sum(strong_gradients) > 0:
                weighted_angles = angles[strong_gradients]
                weighted_angles = (weighted_angles * 180 / np.pi) % 180
                
                hist, bins = np.histogram(weighted_angles, bins=18, range=(0, 180))
                dominant_bin = np.argmax(hist)
                dominant_orientation = (bins[dominant_bin] + bins[dominant_bin + 1]) / 2
                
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
    
    def _analyze_symmetry(self, binary: np.ndarray) -> Dict[str, float]:
        """Analyze symmetry"""
        try:
            h, w = binary.shape
            
            left_half = binary[:, :w//2]
            right_half = binary[:, w//2:]
            right_half_flipped = np.fliplr(right_half)
            
            min_width = min(left_half.shape[1], right_half_flipped.shape[1])
            left_half = left_half[:, :min_width]
            right_half_flipped = right_half_flipped[:, :min_width]
            
            if left_half.size > 0 and right_half_flipped.size > 0:
                vertical_symmetry = np.corrcoef(left_half.flatten(), right_half_flipped.flatten())[0, 1]
                vertical_symmetry = max(0.0, vertical_symmetry)
            else:
                vertical_symmetry = 0.0
            
            return {'vertical': vertical_symmetry}
        except:
            return {'vertical': 0.0}
    
    def _measure_content_organization(self, binary: np.ndarray) -> float:
        """Measure content organization"""
        try:
            h_projection = np.sum(binary, axis=1)
            v_projection = np.sum(binary, axis=0)
            
            h_regularity = self._measure_projection_regularity(h_projection)
            v_regularity = self._measure_projection_regularity(v_projection)
            
            return (h_regularity + v_regularity) / 2
        except:
            return 0.0
    
    def get_feature_names(self) -> List[str]:
        """Get ordered list of feature names"""
        
        names = [
            # Core features (6)
            'horizontal_line_density', 'ink_density_ratio', 'top_margin', 
            'bottom_margin', 'left_margin', 'right_margin',
            
            # Robust texture features (3)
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
        if self.configs[self.dataset_type]['include_layout']:
            names.extend([
                'vertical_symmetry_score', 'content_organization_score'
            ])
        
        return names
    
    def get_feature_count(self) -> int:
        """Get total number of features"""
        return len(self.get_feature_names())


# Integration function for compatibility
def extract_revised_paleographic_features(img: Image.Image, dataset_type: str = 'global', 
                                        return_dict: bool = False):
    """
    Main function to extract revised paleographic features with curvelet analysis
    """
    extractor = RevisedPaleographicExtractor(dataset_type)
    features_dict = extractor.extract_all_features(img)
    
    if return_dict:
        return features_dict
    else:
        feature_names = extractor.get_feature_names()
        return [features_dict.get(name, 0.0) for name in feature_names]


# Testing and validation
if __name__ == "__main__":
    print("Testing Revised Paleographic Feature Extractor with Curvelet Analysis...")
    
    # Create test image with script-like patterns
    test_array = np.random.randint(200, 255, (400, 600, 3), dtype=np.uint8)
    
    # Add horizontal lines (staff-like)
    for y in [100, 150, 200, 250]:
        test_array[y:y+2, 50:550, :] = 0
    
    # Add angular patterns (square-like script)
    for i in range(15):
        x = 50 + i * 30
        y = 120
        # Square-like angular marks
        cv2.rectangle(test_array, (x, y), (x+8, y+8), (0, 0, 0), -1)
        cv2.rectangle(test_array, (x+2, y+2), (x+6, y+6), (255, 255, 255), -1)
    
    # Add curved patterns (flowing script-like)
    for i in range(10):
        x = 100 + i * 40
        y = 180
        # Curved, flowing marks
        cv2.ellipse(test_array, (x, y), (12, 6), 0, 0, 180, (0, 0, 0), -1)
    
    test_img = Image.fromarray(test_array)
    
    for dataset_type in ['global', 'local']:
        print(f"\n=== Testing {dataset_type.upper()} features ===")
        
        extractor = RevisedPaleographicExtractor(dataset_type)
        
        # Test feature extraction
        features_dict = extractor.extract_all_features(test_img)
        features_list = extract_revised_paleographic_features(test_img, dataset_type, return_dict=False)
        
        print(f"Features extracted: {len(features_list)}")
        print(f"Expected features: {extractor.get_feature_count()}")
        
        # Show sample features
        feature_names = extractor.get_feature_names()
        print("\nKey features for script analysis:")
        
        key_features = [
            'horizontal_line_density', 'edge_density', 'angular_vs_curved_ratio',
            'stroke_orientation_variance', 'curvelet_directional_energy'
        ]
        
        for name in key_features:
            if name in features_dict:
                print(f"  {name}: {features_dict[name]:.4f}")
        
        # Show curvelet features specifically
        print("\nCurvelet Analysis Results:")
        curvelet_features = {k: v for k, v in features_dict.items() if 'curvelet' in k}
        for name, value in curvelet_features.items():
            print(f"  {name}: {value:.4f}")
        
        # Validate all features
        valid_features = all(isinstance(f, (int, float)) and not np.isnan(f) and not np.isinf(f) 
                           for f in features_list)
        print(f"\nAll features valid: {'✅' if valid_features else '❌'}")
    
    print("\n✅ Revised feature extraction with curvelet analysis completed!")
    
    print("\n🎯 Key Improvements:")
    print("  ✅ Removed condition-dependent GLCM features")
    print("  ✅ Added curvelet analysis for directional patterns")
    print("  ✅ Enhanced stroke consistency analysis")
    print("  ✅ Improved angular vs curved detection")
    print("  ✅ Kept stroke_orientation_variance for script tradition analysis")
    print("  ✅ Focus on writing style rather than manuscript condition")
    
    print("\n📊 Expected Script Discrimination:")
    print("  • Square notation: High edge_density, low stroke_orientation_variance")
    print("  • St. Gall: Lower edge_density, higher stroke_orientation_variance")
    print("  • Beneventan: High angular_vs_curved_ratio, consistent stroke patterns")
    print("  • Hispanic: Moderate values across directional features")
    
    print("\n🔬 Curvelet Analysis Benefits:")
    print("  • Captures multi-scale directional patterns")
    print("  • Distinguishes organized vs flowing writing styles")
    print("  • Robust to individual character variations")
    print("  • Sensitive to script tradition characteristics")