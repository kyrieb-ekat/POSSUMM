#!/usr/bin/env python3
"""
Realistic Paleographic Feature Extractor for POSSUMM
30-feature extractor optimized for script tradition analysis with curvelet-style analysis
For use on page-level datasets.

Changes in this revision:
- OpenCV findContours made portable via helper (_contours_only)
- Component spacing capped (O(n^2) -> bounded; uses cKDTree when available)
- Horizontal structure strength computed on binary (brightness-invariant)
- Hough thresholds made scale-aware; expected line count normalized
- Consistent binary typing (uint8, {0,255}) for CC/DT
- Minor stability guards and docs (LBP function clarified: not true LBP)
"""

from __future__ import annotations

import logging
from typing import Dict, List, Any, Tuple
import numpy as np
import cv2
from PIL import Image
from scipy.fft import fft2, fftshift

# Optional (for faster spacing via KDTree); falls back gracefully
try:
    from scipy.spatial import cKDTree  # type: ignore
    _HAVE_KDTREE = True
except Exception:
    _HAVE_KDTREE = False

from .base_extractor import BaseFeatureExtractor

logger = logging.getLogger(__name__)

# Scale assumptions for page-level images
_CANONICAL_WIDTH = 512
_EPS = 1e-6


def _scale_kernel_len(len_at_canonical: int, current_width: int) -> int:
    """Scale a kernel/threshold length defined at canonical width to the current width."""
    return max(1, int(round(len_at_canonical * (current_width / float(_CANONICAL_WIDTH)))))


def _contours_only(ret):
    """Return contours from cv2.findContours() across OpenCV 3/4."""
    if len(ret) == 2:
        return ret[0]
    elif len(ret) == 3:
        return ret[1]
    return ret


class RealisticPaleographicExtractor(BaseFeatureExtractor):
    """
    Realistic feature extractor focused on script tradition characteristics.
    30 features for global dataset, 28 for local dataset.
    Includes curvelet-style directional analysis and removes condition-dependent features.
    """

    # ------------------------ Config & names ------------------------

    def _load_config(self, **kwargs) -> Dict[str, Any]:
        config = {
            'feature_type': 'realistic',
            'description': 'Script-tradition focused paleographic analysis',
            'remove_condition_dependent': True,
            'include_curvelet_analysis': True,
            'focus': 'writing_style_patterns',
        }
        if self.dataset_type == 'global':
            config.update({
                'num_features': 30,
                'include_layout': True,
                'include_curvelets': True,
                'include_directional_analysis': True,
            })
        else:  # local
            config.update({
                'num_features': 28,
                'include_layout': False,
                'include_curvelets': True,
                'include_directional_analysis': True,
            })
        config.update(kwargs)
        return config

    def _initialize_feature_names(self) -> List[str]:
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
            'curvelet_orientation_preference',
        ]
        if self.config.get('include_layout', False):
            names.extend(['vertical_symmetry_score', 'content_organization_score'])
        return names

    # ------------------------ Main extraction ------------------------

    def extract_features(self, img: Image.Image) -> Dict[str, float]:
        """Extract all realistic paleographic features."""
        try:
            gray, binary = self._prepare_image(img)
            # Ensure binary is uint8 {0,255} (foreground ink > 0)
            if binary.dtype != np.uint8:
                binary = (binary > 0).astype('uint8') * 255

            features: Dict[str, float] = {}

            # 1. Core (6)
            features.update(self._extract_core_features(gray, binary))

            # 2. Robust texture (3)
            features.update(self._extract_robust_texture_features(gray, binary))

            # 3. Connected components (6)
            features.update(self._extract_component_features(binary))

            # 4. Spatial patterns (5)
            features.update(self._extract_spatial_patterns(gray, binary))

            # 5. Stroke/orientation (5)
            features.update(self._extract_stroke_features(gray, binary))

            # 6. Curvelet-style (3)
            features.update(self._extract_curvelet_features(gray))

            # 7. Layout (2) - global only
            if self.config.get('include_layout', False):
                features.update(self._extract_layout_features(gray, binary))

            return self._validate_features(features)

        except Exception as e:
            logger.error(f"Realistic feature extraction failed: {e}")
            return {name: 0.0 for name in self.feature_names}

    # ------------------------ Blocks ------------------------

    def _extract_core_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        h, w = gray.shape
        horizontal_line_density = self._detect_horizontal_lines(gray)
        ink_density_ratio = float(np.sum(binary > 0) / (h * w))
        margins = self._calculate_margins(binary)
        return {
            'horizontal_line_density': horizontal_line_density,
            'ink_density_ratio': ink_density_ratio,
            'top_margin': margins['top'],
            'bottom_margin': margins['bottom'],
            'left_margin': margins['left'],
            'right_margin': margins['right'],
        }

    def _extract_robust_texture_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Texture proxies focusing on writing style; avoids fragile GLCM."""
        try:
            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.sum(edges > 0) / edges.size)

            ink_pixels = gray[binary > 0]
            ink_region_intensity_variance = float(np.var(ink_pixels) / (255.0 ** 2)) if ink_pixels.size else 0.0

            # NOTE: This is NOT classical LBP. It’s a high-frequency uniformity proxy.
            lbp_uniformity = self._compute_lbp_uniformity(gray)

            return {
                'edge_density': edge_density,
                'ink_region_intensity_variance': ink_region_intensity_variance,
                'lbp_uniformity': lbp_uniformity,
            }
        except Exception as e:
            logger.warning(f"Texture feature extraction failed: {e}")
            return {'edge_density': 0.0, 'ink_region_intensity_variance': 0.0, 'lbp_uniformity': 0.5}

    def _extract_component_features(self, binary: np.ndarray) -> Dict[str, float]:
        try:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            if num_labels <= 1:
                return {
                    'component_count_normalized': 0.0,
                    'average_component_size': 0.0,
                    'component_aspect_ratio_mean': 1.0,
                    'component_extent_mean': 1.0,
                    'stroke_consistency_index': 1.0,
                    'angular_vs_curved_ratio': 0.5,
                }

            areas = stats[1:, cv2.CC_STAT_AREA]
            widths = stats[1:, cv2.CC_STAT_WIDTH]
            heights = stats[1:, cv2.CC_STAT_HEIGHT]

            total_area = float(binary.shape[0] * binary.shape[1])
            component_count_normalized = float((num_labels - 1) / (total_area / 10000.0))
            average_component_size = float(np.mean(areas)) if areas.size else 0.0

            if areas.size:
                aspect_ratios = widths / np.maximum(heights, 1)
                component_aspect_ratio_mean = float(np.mean(aspect_ratios))
                component_extent_mean = float(np.mean(areas / (np.maximum(widths, 1) * np.maximum(heights, 1))))
            else:
                component_aspect_ratio_mean = 1.0
                component_extent_mean = 1.0

            stroke_consistency_index = self._compute_stroke_consistency(binary)
            angular_vs_curved_ratio = self._compute_angular_curved_ratio(binary)

            return {
                'component_count_normalized': component_count_normalized,
                'average_component_size': average_component_size,
                'component_aspect_ratio_mean': component_aspect_ratio_mean,
                'component_extent_mean': component_extent_mean,
                'stroke_consistency_index': stroke_consistency_index,
                'angular_vs_curved_ratio': angular_vs_curved_ratio,
            }

        except Exception as e:
            logger.warning(f"Component feature extraction failed: {e}")
            return {
                'component_count_normalized': 0.0,
                'average_component_size': 0.0,
                'component_aspect_ratio_mean': 1.0,
                'component_extent_mean': 1.0,
                'stroke_consistency_index': 1.0,
                'angular_vs_curved_ratio': 0.5,
            }

    def _extract_spatial_patterns(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        try:
            h_proj = np.sum(binary, axis=1)
            horizontal_regularity = self._measure_projection_regularity(h_proj)

            v_proj = np.sum(binary, axis=0)
            vertical_variability = self._safe_divide(float(np.std(v_proj)), float(np.mean(v_proj)), 0.0)

            horizontal_structure_strength = self._measure_horizontal_structures(binary, gray.shape[1])

            spacing_mean = self._analyze_component_spacing(binary)
            content_entropy = self._calculate_content_distribution_entropy(binary)

            return {
                'horizontal_projection_regularity': horizontal_regularity,
                'vertical_projection_variability': vertical_variability,
                'horizontal_structure_strength': horizontal_structure_strength,
                'inter_component_spacing_mean': spacing_mean,
                'content_distribution_entropy': content_entropy,
            }
        except Exception as e:
            logger.warning(f"Spatial pattern extraction failed: {e}")
            return {
                'horizontal_projection_regularity': 0.5,
                'vertical_projection_variability': 0.5,
                'horizontal_structure_strength': 0.5,
                'inter_component_spacing_mean': 0.5,
                'content_distribution_entropy': 0.5,
            }

    def _extract_stroke_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        try:
            # cv2.distanceTransform expects 8-bit single-channel with nonzero as foreground
            if binary.dtype != np.uint8:
                binary = (binary > 0).astype('uint8') * 255
            dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
            stroke_pixels = dist_transform[binary > 0]

            if stroke_pixels.size:
                sw = stroke_pixels * 2.0
                sw_mean = float(np.mean(sw))
                sw_var_norm = self._safe_divide(float(np.var(sw)), (sw_mean ** 2), 0.0)
            else:
                sw_mean = 0.0
                sw_var_norm = 0.0

            orientation_stats = self._analyze_stroke_orientations(gray)
            curvature_mean = self._analyze_curvature_characteristics(binary)

            return {
                'stroke_width_estimation_mean': sw_mean,
                'stroke_width_estimation_variance': sw_var_norm,
                'dominant_stroke_orientation': orientation_stats['dominant'],
                'stroke_orientation_variance': orientation_stats['variance'],
                'curvature_mean': curvature_mean,
            }

        except Exception as e:
            logger.warning(f"Stroke feature extraction failed: {e}")
            return {
                'stroke_width_estimation_mean': 0.0,
                'stroke_width_estimation_variance': 0.0,
                'dominant_stroke_orientation': 0.0,
                'stroke_orientation_variance': 0.0,
                'curvature_mean': 0.0,
            }

    def _extract_curvelet_features(self, gray: np.ndarray) -> Dict[str, float]:
        try:
            f = self._compute_curvelet_transform(gray)
            return {
                'curvelet_directional_energy': f['directional_energy'],
                'curvelet_scale_consistency': f['scale_consistency'],
                'curvelet_orientation_preference': f['orientation_preference'],
            }
        except Exception as e:
            logger.warning(f"Curvelet feature extraction failed: {e}")
            return {
                'curvelet_directional_energy': 0.5,
                'curvelet_scale_consistency': 0.5,
                'curvelet_orientation_preference': 0.5,
            }

    def _extract_layout_features(self, gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        try:
            vertical_symmetry = self._analyze_vertical_symmetry(binary)
            organization_score = self._measure_content_organization(binary)
            return {
                'vertical_symmetry_score': vertical_symmetry,
                'content_organization_score': organization_score,
            }
        except Exception as e:
            logger.warning(f"Layout feature extraction failed: {e}")
            return {'vertical_symmetry_score': 0.5, 'content_organization_score': 0.5}

    # ------------------------ Helpers ------------------------

    def _detect_horizontal_lines(self, gray: np.ndarray) -> float:
        """Detect horizontal line density using Canny + Hough with scale-aware thresholds."""
        try:
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            th = max(30, gray.shape[1] // 20)  # scale-aware (stricter than //10)
            lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=th)

            if lines is None:
                return 0.0

            horizontal_lines = 0
            for line in lines:
                rho, theta = line[0]
                angle = theta * 180.0 / np.pi
                if abs(angle) < 10.0 or abs(angle - 180.0) < 10.0:
                    horizontal_lines += 1

            # Normalize by expected count scaled to canonical geometry
            expected_lines = max(1, _scale_kernel_len( _CANONICAL_WIDTH // 50, gray.shape[1]))
            density = min(1.0, horizontal_lines / float(expected_lines))
            return float(density)
        except Exception:
            return 0.0

    def _calculate_margins(self, binary: np.ndarray) -> Dict[str, float]:
        try:
            h, w = binary.shape
            coords = np.column_stack(np.where(binary > 0))
            if coords.size == 0:
                return {'top': 0.0, 'bottom': 0.0, 'left': 0.0, 'right': 0.0}

            min_row, min_col = coords.min(axis=0)
            max_row, max_col = coords.max(axis=0)
            return {
                'top': float(min_row / h),
                'bottom': float((h - max_row - 1) / h),
                'left': float(min_col / w),
                'right': float((w - max_col - 1) / w),
            }
        except Exception:
            return {'top': 0.0, 'bottom': 0.0, 'left': 0.0, 'right': 0.0}

    def _compute_lbp_uniformity(self, gray: np.ndarray) -> float:
        """
        High-frequency uniformity proxy (NOT classical LBP).
        Computes a Laplacian-like response uniformity: 1 - std/mean(|response|).
        """
        try:
            kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], dtype=np.float32)
            resp = cv2.filter2D(gray, cv2.CV_32F, kernel)
            denom = float(np.mean(np.abs(resp))) + _EPS
            uniformity = 1.0 - float(np.std(resp) / denom)
            return self._normalize_to_range(uniformity, 0.0, 1.0)
        except Exception:
            return 0.5

    def _compute_stroke_consistency(self, binary: np.ndarray) -> float:
        """Consistency ~ 1 / (1 + CV(stroke widths))."""
        try:
            if binary.dtype != np.uint8:
                binary = (binary > 0).astype('uint8') * 255
            dt = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
            sw = dt[binary > 0] * 2.0
            if sw.size == 0:
                return 0.5
            mean_w = float(np.mean(sw))
            if mean_w <= _EPS:
                return 0.5
            cv = float(np.std(sw) / (mean_w + _EPS))
            return float(1.0 / (1.0 + cv))
        except Exception:
            return 0.5

    def _compute_angular_curved_ratio(self, binary: np.ndarray) -> float:
        """Angular vs curved content via polygonal approximation density."""
        try:
            ret = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = _contours_only(ret)
            if not contours:
                return 0.5

            total_corners = 0.0
            total_perimeter = 0.0
            for c in contours:
                if len(c) < 5:
                    continue
                per = cv2.arcLength(c, True)
                if per <= 0:
                    continue
                eps = 0.02 * per
                approx = cv2.approxPolyDP(c, eps, True)
                total_corners += float(len(approx))
                total_perimeter += float(per)

            if total_perimeter <= 0:
                return 0.5

            angular_density = total_corners / (total_perimeter / 100.0)
            return float(min(1.0, angular_density / 10.0))
        except Exception:
            return 0.5

    def _measure_projection_regularity(self, projection: np.ndarray) -> float:
        """Regularity via spacing CV of simple peaks in a projection profile."""
        try:
            if projection.size < 3:
                return 0.0
            thr = float(np.max(projection)) * 0.3
            peaks: List[int] = []
            for i in range(1, len(projection) - 1):
                if projection[i] > thr and projection[i] > projection[i - 1] and projection[i] > projection[i + 1]:
                    peaks.append(i)
            if len(peaks) < 2:
                return 0.0
            spacings = np.diff(peaks)
            if spacings.size < 2:
                return 1.0
            mean_sp = float(np.mean(spacings))
            if mean_sp <= _EPS:
                return 0.0
            cv = float(np.std(spacings) / (mean_sp + _EPS))
            return float(1.0 / (1.0 + cv))
        except Exception:
            return 0.0

    def _measure_horizontal_structures(self, binary: np.ndarray, width: int) -> float:
        """
        Strength of horizontal structures measured on BINARIZED image
        (brightness-invariant). Uses scale-aware opening kernel.
        """
        try:
            klen = _scale_kernel_len(max(3, _CANONICAL_WIDTH // 20), width)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1))
            horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            strength = float(np.sum(horiz > 0) / (binary.size + _EPS))
            return float(min(1.0, strength * 5.0))
        except Exception:
            return 0.0

    def _analyze_component_spacing(self, binary: np.ndarray) -> float:
        """
        Mean normalized neighbor spacing between components.
        Bounded to avoid O(n^2): samples up to N centroids and uses KDTree if available.
        """
        try:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
            if num_labels <= 2:
                return 0.0
            pts = centroids[1:]  # drop background
            # Bound complexity
            N = 800
            if len(pts) > N:
                rng = np.random.RandomState(0)
                idx = rng.choice(len(pts), size=N, replace=False)
                pts = pts[idx]
            if len(pts) < 2:
                return 0.0

            if _HAVE_KDTREE and len(pts) >= 3:
                tree = cKDTree(pts)
                k = min(5, len(pts) - 1) + 1  # include self
                dists, _ = tree.query(pts, k=k)
                dists = dists[:, 1:]  # drop self
                mean_dist = float(np.mean(dists))
            else:
                # Bounded brute force
                D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
                iu = np.triu_indices(len(pts), 1)
                mean_dist = float(np.mean(D[iu]))

            diag = float(np.hypot(*binary.shape))
            return float(mean_dist / (diag + _EPS))
        except Exception:
            return 0.0

    def _calculate_content_distribution_entropy(self, binary: np.ndarray) -> float:
        try:
            h, w = binary.shape
            grid = 8
            cell_h, cell_w = h // grid, w // grid
            densities: List[float] = []
            for i in range(grid):
                for j in range(grid):
                    y1, y2 = i * cell_h, (i + 1) * cell_h
                    x1, x2 = j * cell_w, (j + 1) * cell_w
                    cell = binary[y1:y2, x1:x2]
                    if cell.size:
                        densities.append(float(np.sum(cell > 0) / cell.size))
            if not densities:
                return 0.0
            d = np.array(densities, dtype=np.float64)
            s = float(np.sum(d))
            if s <= _EPS:
                return 0.0
            p = d / s
            p = p[p > 0]
            if p.size == 0:
                return 0.0
            entropy = float(-np.sum(p * np.log2(p + 1e-10)))
            max_entropy = float(np.log2(len(p)))
            return float(entropy / (max_entropy + _EPS)) if max_entropy > 0 else 0.0
        except Exception:
            return 0.0

    def _analyze_stroke_orientations(self, gray: np.ndarray) -> Dict[str, float]:
        """Dominant orientation (0..1 for 0..180°) and normalized variance."""
        try:
            gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            mag = np.sqrt(gx ** 2 + gy ** 2)
            mask = mag > np.percentile(mag, 75.0)
            if np.sum(mask) == 0:
                return {'dominant': 0.0, 'variance': 0.0}
            ang = (np.degrees(np.arctan2(gy[mask], gx[mask])) % 180.0)
            hist, bins = np.histogram(ang, bins=18, range=(0.0, 180.0))
            # light smoothing to stabilize dominant bin
            hist = np.convolve(hist, [1, 2, 1], mode='same')
            db = int(np.argmax(hist))
            dom = float((bins[db] + bins[db + 1]) / 2.0) / 180.0
            var = float(np.var(ang) / (180.0 ** 2))
            return {'dominant': dom, 'variance': var}
        except Exception:
            return {'dominant': 0.0, 'variance': 0.0}

    def _analyze_curvature_characteristics(self, binary: np.ndarray) -> float:
        """Curvature proxy: corners per unit perimeter across contours."""
        try:
            ret = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = _contours_only(ret)
            if not contours:
                return 0.0

            vals: List[float] = []
            for c in contours:
                if len(c) < 5:
                    continue
                per = cv2.arcLength(c, True)
                if per <= 0:
                    continue
                eps = 0.02 * per
                approx = cv2.approxPolyDP(c, eps, True)
                vals.append(float(len(approx)) / per)
            return float(np.mean(vals)) if vals else 0.0
        except Exception:
            return 0.0

    def _compute_curvelet_transform(self, gray: np.ndarray) -> Dict[str, float]:
        """Curvelet-like directional energy via FFT wedges."""
        try:
            h, w = gray.shape
            size = min(256, 2 ** int(np.log2(min(h, w))))
            if size < 32:
                size = min(h, w)  # fallback
            gray_resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)

            F = fft2(gray_resized)
            F = fftshift(F)
            mag = np.abs(F)

            center = size // 2
            angles = np.linspace(0, 2 * np.pi, 9)[:-1]  # 8 wedges
            energies = []
            for ang in angles:
                W = self._create_wedge_filter(size, center, ang, np.pi / 8)
                energies.append(float(np.sum(mag * W)))

            e = np.array(energies, dtype=np.float64)
            s = float(np.sum(e))
            if s <= _EPS:
                return {'directional_energy': 0.5, 'scale_consistency': 0.5, 'orientation_preference': 0.5}
            e /= s

            directional_energy = float(np.max(e))
            scale_consistency = float(1.0 - np.std(e))
            entropy = float(-np.sum(e * np.log2(e + 1e-10)))
            max_entropy = float(np.log2(e.size))
            orientation_preference = float(1.0 - (entropy / (max_entropy + _EPS)))
            return {
                'directional_energy': directional_energy,
                'scale_consistency': scale_consistency,
                'orientation_preference': orientation_preference,
            }
        except Exception as ex:
            logger.warning(f"Curvelet transform failed: {ex}")
            return {'directional_energy': 0.5, 'scale_consistency': 0.5, 'orientation_preference': 0.5}

    def _create_wedge_filter(self, size: int, center: int, angle: float, width: float) -> np.ndarray:
        y, x = np.ogrid[:size, :size]
        yc = y - center
        xc = x - center
        angs = np.arctan2(yc, xc)
        # angular wedge
        diff = np.abs(((angs - angle + np.pi) % (2 * np.pi)) - np.pi)
        wedge = (diff <= width / 2.0).astype(np.float32)
        # radial weighting (Gaussian ring)
        r = np.sqrt(xc ** 2 + yc ** 2)
        radial = np.exp(-((r - size / 4.0) ** 2) / (2.0 * (size / 8.0) ** 2)).astype(np.float32)
        return wedge * radial

    def _analyze_vertical_symmetry(self, binary: np.ndarray) -> float:
        """Left-right symmetry via correlation of mirrored halves."""
        try:
            h, w = binary.shape
            L = binary[:, :w // 2]
            R = binary[:, w // 2:]
            Rf = np.fliplr(R)
            min_w = min(L.shape[1], Rf.shape[1])
            if min_w <= 0:
                return 0.0
            L = L[:, :min_w].astype(np.float32)
            Rf = Rf[:, :min_w].astype(np.float32)
            if L.size == 0 or Rf.size == 0:
                return 0.0
            # Normalize to zero-mean to avoid trivial correlation with constant regions
            Lm = L - L.mean()
            Rm = Rf - Rf.mean()
            denom = float(np.std(Lm) * np.std(Rm)) + _EPS
            corr = float(np.mean((Lm * Rm)) / denom)
            return max(0.0, corr)
        except Exception:
            return 0.0

    def _measure_content_organization(self, binary: np.ndarray) -> float:
        """Average of horizontal/vertical projection regularities."""
        try:
            h_proj = np.sum(binary, axis=1)
            v_proj = np.sum(binary, axis=0)
            hr = self._measure_projection_regularity(h_proj)
            vr = self._measure_projection_regularity(v_proj)
            return float((hr + vr) / 2.0)
        except Exception:
            return 0.0


# Convenience function for direct usage
def extract_realistic_paleographic_features(
    img: Image.Image,
    dataset_type: str = 'global',
    return_dict: bool = False
):
    """
    Extract realistic paleographic features with curvelet-style analysis.
    """
    extractor = RealisticPaleographicExtractor(dataset_type)
    if return_dict:
        return extractor.extract_features(img)
    else:
        return extractor.get_feature_vector(img)
