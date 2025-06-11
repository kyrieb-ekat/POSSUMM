"""POSSUMM Classification Module"""
import sys
import os

# Add current directory to path so modules can find each other
current_dir = os.path.dirname(__file__)
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Add parent directories to find training modules
backend_dir = os.path.join(current_dir, '..', '..')
src_training_dir = os.path.join(backend_dir, 'src', 'training')
if src_training_dir not in sys.path:
    sys.path.append(src_training_dir)

from .modernized_classifier import ModernizedClassifier, classify_new_image, classify
from .feature_extraction import extract_paleographic_features

CLASS_NAMES = {
    0: "St. Gall",
    1: "Hispanic", 
    2: "Beneventan",
    3: "Square"
}
