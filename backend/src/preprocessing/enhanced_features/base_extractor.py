#!/usr/bin/env python3
"""
Base Feature Extractor for POSSUMM Enhanced Features
Provides abstract interface and common utilities for all feature extractors.

Changes in this revision:
- Added missing Tuple import and precise type hints
- Ensured _prepare_image returns uint8 binary with foreground ink = 255
- Added small helpers for contours portability and binary enforcement
- Slightly stricter validation and safer get_feature_vector mapping
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Union, Optional, Any, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _contours_only(ret):
    """Return contours from cv2.findContours() across OpenCV 3/4."""
    if len(ret) == 2:
        return ret[0]
    elif len(ret) == 3:
        return ret[1]
    return ret


class BaseFeatureExtractor(ABC):
    """
    Abstract base class for all paleographic feature extractors.
    Defines the interface and provides common utilities.
    """

    def __init__(self, dataset_type: str = 'global', **kwargs):
        if dataset_type not in ['global', 'local']:
            raise ValueError(f"dataset_type must be 'global' or 'local', got {dataset_type}")
        self.dataset_type = dataset_type
        self.config = self._load_config(**kwargs)
        self.feature_names = self._initialize_feature_names()

    # ---- Abstract API ----

    @abstractmethod
    def extract_features(self, img: Image.Image) -> Dict[str, float]:
        """Return a dict mapping feature names to float values."""
        raise NotImplementedError

    @abstractmethod
    def _initialize_feature_names(self) -> List[str]:
        """Return the ordered list of feature names for this extractor."""
        raise NotImplementedError

    @abstractmethod
    def _load_config(self, **kwargs) -> Dict[str, Any]:
        """Return configuration dictionary for this extractor."""
        raise NotImplementedError

    # ---- Public helpers ----

    def get_feature_names(self) -> List[str]:
        return list(self.feature_names)

    def get_feature_count(self) -> int:
        return len(self.feature_names)

    def get_feature_vector(self, img: Image.Image) -> List[float]:
        """Extract features and return as ordered list aligned to feature_names."""
        feats = self.extract_features(img)
        out: List[float] = []
        for name in self.feature_names:
            v = feats.get(name, 0.0)
            try:
                v = float(v)
                if np.isnan(v) or np.isinf(v):
                    v = 0.0
            except Exception:
                v = 0.0
            out.append(v)
        return out

    def extract_with_metadata(
        self,
        img: Image.Image,
        additional_metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Extract features with timing and metadata."""
        import time
        from datetime import datetime

        start = time.time()
        error_message = None
        try:
            features_dict = self.extract_features(img)
            features_vector = self.get_feature_vector(img)
            success = True
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            features_dict = {name: 0.0 for name in self.feature_names}
            features_vector = [0.0] * len(self.feature_names)
            success = False
            error_message = str(e)

        result = {
            'features_dict': features_dict,
            'features_vector': features_vector,
            'feature_names': self.feature_names,
            'extractor_type': self.__class__.__name__,
            'dataset_type': self.dataset_type,
            'num_features': len(self.feature_names),
            'extraction_success': success,
            'extraction_time_seconds': float(time.time() - start),
            'extraction_timestamp': datetime.now().isoformat(),
            'image_mode': img.mode,
            'image_size': img.size,
        }
        if error_message:
            result['error_message'] = error_message
        if additional_metadata:
            result.update(additional_metadata)
        return result

    # ---- Shared utilities ----

    def _prepare_image(self, img: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert PIL image to OpenCV grayscale and binary (uint8, foreground ink=255).
        """
        cv_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        # OTSU with inversion so darker ink -> 255 foreground
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        if binary.dtype != np.uint8:
            binary = (binary > 0).astype('uint8') * 255
        return gray, binary

    def _validate_features(self, features: Dict[str, float]) -> Dict[str, float]:
        cleaned: Dict[str, float] = {}
        for key, value in features.items():
            try:
                v = float(value)
                if np.isnan(v) or np.isinf(v):
                    logger.warning(f"Invalid feature value for {key}: {value}, setting to 0.0")
                    v = 0.0
            except Exception:
                logger.warning(f"Non-numeric feature value for {key}: {value}, setting to 0.0")
                v = 0.0
            cleaned[key] = v
        return cleaned

    @staticmethod
    def _safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
        return default if abs(denominator) < 1e-10 else numerator / denominator

    @staticmethod
    def _normalize_to_range(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
        return max(min_val, min(max_val, value))

    def validate_implementation(self) -> bool:
        """
        Light self-test: structure + lengths + numeric values.
        """
        try:
            test_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
            test_img = Image.fromarray(test_array)
            feats = self.extract_features(test_img)
            vec = self.get_feature_vector(test_img)

            if not isinstance(feats, dict):
                logger.error("extract_features must return a dictionary")
                return False
            if len(vec) != len(self.feature_names):
                logger.error(f"Feature vector length {len(vec)} != feature names length {len(self.feature_names)}")
                return False
            for k, v in feats.items():
                try:
                    fv = float(v)
                    if np.isnan(fv) or np.isinf(fv):
                        logger.error(f"Invalid feature value for {k}: {v}")
                        return False
                except Exception:
                    logger.error(f"Non-numeric feature value for {k}: {v}")
                    return False
            logger.info(f"{self.__class__.__name__} validation passed")
            return True
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return False

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(dataset_type='{self.dataset_type}', num_features={len(self.feature_names)})"

    __repr__ = __str__


class FeatureExtractorFactory:
    """Factory for creating feature extractors by name."""
    _extractors: Dict[str, type] = {}

    @classmethod
    def register_extractor(cls, name: str, extractor_class: type):
        if not issubclass(extractor_class, BaseFeatureExtractor):
            raise ValueError("Extractor must inherit from BaseFeatureExtractor")
        cls._extractors[name] = extractor_class

    @classmethod
    def create_extractor(cls, name: str, dataset_type: str = 'global', **kwargs) -> BaseFeatureExtractor:
        if name not in cls._extractors:
            raise ValueError(f"Unknown extractor '{name}'. Available: {list(cls._extractors.keys())}")
        return cls._extractors[name](dataset_type=dataset_type, **kwargs)

    @classmethod
    def list_extractors(cls) -> List[str]:
        return list(cls._extractors.keys())


# Back-compat convenience
def extract_features_with_extractor(
    img: Image.Image,
    extractor_name: str = 'realistic',
    dataset_type: str = 'global',
    return_dict: bool = False,
    **kwargs
) -> Union[List[float], Dict[str, float]]:
    extractor = FeatureExtractorFactory.create_extractor(extractor_name, dataset_type, **kwargs)
    return extractor.extract_features(img) if return_dict else extractor.get_feature_vector(img)
