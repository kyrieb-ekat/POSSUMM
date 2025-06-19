"""
POSSUMM - Paleographical Object Sorting System Using Machine Methods
"""

from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# Add project root to Python path
import sys
sys.path.append(str(PROJECT_ROOT))