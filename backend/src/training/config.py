# config.py - Enhanced Central Configuration with Auto-Detection

import os
import sys
from typing import Any, Dict, List, Tuple, Union

POSSUMM_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# --- Core Parameters ---
IMAGE_SIZE = (224, 224)
NUM_CLASSES = 4  # Excluding ambiguous class
BATCH_SIZE = 32  # Will be optimized dynamically

# --- Auto-Detection System ---
def detect_dataset_type():
    """
    Auto-detect whether to use global or local dataset based on:
    1. Command line arguments
    2. Environment variables  
    3. Current working directory
    4. Fallback to global
    """
    # Method 1: Check command line args (more specific matching)
    if len(sys.argv) > 0:
        script_name = sys.argv[0].lower()
        all_args = ' '.join(sys.argv).lower()
        
        # Look for explicit keywords
        if 'local' in script_name or 'local' in all_args:
            return 'local'
        if 'global' in script_name or 'global' in all_args:
            return 'global'
    
    # Method 2: Check environment variable
    dataset_type = os.environ.get('POSSUMM_DATASET_TYPE', '').lower()
    if dataset_type in ['global', 'local']:
        return dataset_type
    
    # Method 3: Check current directory
    cwd = os.getcwd().lower()
    if 'local' in cwd:
        return 'local'
    if 'global' in cwd:
        return 'global'
    
    # Method 4: Check if local/global directories exist and which has more recent activity
    try:
        possumm_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        global_path = os.path.join(possumm_root, "dataset", "global_dataset", "cropped_raw")
        local_path = os.path.join(possumm_root, "dataset", "local_dataset", "cropped_raw")
        
        if os.path.exists(local_path) and os.path.exists(global_path):
            # Use the one that was modified more recently (likely the one being worked on)
            global_mtime = os.path.getmtime(global_path) if os.path.exists(global_path) else 0
            local_mtime = os.path.getmtime(local_path) if os.path.exists(local_path) else 0
            if local_mtime > global_mtime:
                return 'local'
    except:
        pass
    
    # Default fallback
    return 'global'

def configure_for_dataset_type(dataset_type):
    """Configure all settings for the specified dataset type."""
    global DATASET_TYPE, PROCESSED_DATA_ROOT, TRAIN_DIR, VAL_DIR, TEST_DIR, FEATURES_DB_PATH
    global MODELS_DIR, LOGS_DIR, VISUALIZATION_DIR, OUTPUT_DIR
    global FEATURE_NAMES, EXPECTED_FEATURE_DIM
    global POSSUMM_ROOT

    DATASET_TYPE = dataset_type
    print(f"🔧 Configuring for {dataset_type} dataset...")
    
    # --- Paths Configuration ---
    POSSUMM_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # Dynamic dataset selection
    PROCESSED_DATA_ROOT = os.path.join(
        POSSUMM_ROOT,
        "dataset", 
        f"{DATASET_TYPE}_dataset",
        "cropped_raw"
    )
    
    # Verify the selected path exists
    if not os.path.exists(PROCESSED_DATA_ROOT):
        print(f"⚠️ Warning: {PROCESSED_DATA_ROOT} not found!")
        # Try the alternative
        alt_type = 'local' if DATASET_TYPE == 'global' else 'global'
        alt_path = os.path.join(POSSUMM_ROOT, "dataset", f"{alt_type}_dataset", "cropped_raw")
        if os.path.exists(alt_path):
            print(f"🔄 Switching to {alt_type} dataset at {alt_path}")
            DATASET_TYPE = alt_type
            PROCESSED_DATA_ROOT = alt_path
    
    print(f"📁 Using dataset: {PROCESSED_DATA_ROOT}")
    
    # Standard directory structure
    TRAIN_DIR = os.path.join(PROCESSED_DATA_ROOT, "train")
    VAL_DIR = os.path.join(PROCESSED_DATA_ROOT, "validation") 
    TEST_DIR = os.path.join(PROCESSED_DATA_ROOT, "test")
    FEATURES_DB_PATH = os.path.join(PROCESSED_DATA_ROOT, "features_db.pkl")
    
    # Model and output directories
    MODELS_DIR = os.path.join(POSSUMM_ROOT, "models", DATASET_TYPE)
    LOGS_DIR = os.path.join(POSSUMM_ROOT, "logs", DATASET_TYPE)
    VISUALIZATION_DIR = os.path.join(POSSUMM_ROOT, "visualizations", DATASET_TYPE)
    OUTPUT_DIR = os.path.join(POSSUMM_ROOT, "output_models_logs", DATASET_TYPE)
    
    # Additional directories
    FEEDBACK_DB = os.path.join(POSSUMM_ROOT, "user_feedback.json")
    DATA_DIR = os.path.join(POSSUMM_ROOT, "reference_examples")
    TEMP_DIR = os.path.join(POSSUMM_ROOT, "temp")
    
    # Create all necessary directories
    for directory in [MODELS_DIR, LOGS_DIR, VISUALIZATION_DIR, OUTPUT_DIR, DATA_DIR, TEMP_DIR]:
        os.makedirs(directory, exist_ok=True)
    
    # --- Dataset-Specific Feature Configuration ---
    if DATASET_TYPE == 'global':
        # Global features: document-level analysis
        FEATURE_NAMES = [
            "staffline_confidence",     # Staff line detection
            "text_ratio",              # Text-to-space ratio  
            "top_margin",              # Margin measurements
            "bottom_margin",
            "left_margin", 
            "right_margin",
            "page_density",            # Overall content density
            "line_spacing",            # Distance between content lines
            "global_feature_8",        # Placeholder for additional global features
            "global_feature_9"
        ]
        EXPECTED_FEATURE_DIM = 10
        
    elif DATASET_TYPE == 'local':
        # Local features: neume-level analysis  
        FEATURE_NAMES = [
            "staffline_confidence",     # Basic features (common)
            "text_ratio",
            "top_margin", 
            "bottom_margin",
            "left_margin",
            "right_margin", 
            "neume_density",           # Local-specific features
            "stroke_width"             # Neume stroke characteristics
        ]
        EXPECTED_FEATURE_DIM = 8
    
    print(f"🔧 Feature configuration: {len(FEATURE_NAMES)} features for {DATASET_TYPE} dataset")

# --- Initial Configuration ---
initial_dataset_type = detect_dataset_type()
print(f"🔍 Auto-detected dataset type: {initial_dataset_type}")
configure_for_dataset_type(initial_dataset_type)

# --- Class Configuration (Same for Both) ---
CLASS_NAMES = ["st_gall", "hispanic", "beneventan", "square"]
EXPECTED_CLASSES = ["0", "1", "2", "3"]  # Numeric indices

CLASS_DESCRIPTIONS = {
    "0": "St. Gall notation - Germanic/Swiss manuscripts",
    "1": "Hispanic notation - Iberian manuscripts", 
    "2": "Beneventan notation - Southern Italian manuscripts",
    "3": "Square notation - Later medieval staff notation"
}

# --- Training Parameters (Optimized for M4 Mac Mini) ---
NUM_FOLDS = 5
EPOCHS = 50  # Full training run
LEARNING_RATE = 0.0002 #increased from .0001
MIN_SAMPLES_PER_CLASS = 50

# Early stopping - you wanted 10 patience, which is perfect for 50 epochs
EARLY_STOPPING_PATIENCE = 10
REDUCE_LR_PATIENCE = 5

# M4 Mac Mini optimizations
BATCH_SIZE = 32  # Good balance for M4's memory bandwidth
NUM_WORKERS = 8  # Leave 2 cores for system processes
MIXED_PRECISION = True  # M4 supports this for faster training

# --- Performance Monitoring ---
CHECKPOINT_FREQUENCY = 5  # Save every 5 epochs
LOG_FREQUENCY = 1  # Log every epoch
VALIDATION_FREQUENCY = 2  # Validate every 2 epochs (faster training)

# --- Environment Override Function ---
def load_from_env():
    """Update configuration from environment variables."""
    global BATCH_SIZE, EPOCHS, LEARNING_RATE, DATASET_TYPE, PROCESSED_DATA_ROOT
    global TRAIN_DIR, VAL_DIR, TEST_DIR, FEATURES_DB_PATH
    
    if "POSSUMM_DATASET_TYPE" in os.environ:
        requested_type = os.environ["POSSUMM_DATASET_TYPE"].lower()
        if requested_type in ['global', 'local']:
            configure_for_dataset_type(requested_type)
            print(f"🔄 Environment override: Using {requested_type} dataset")
    
    if "POSSUMM_BATCH_SIZE" in os.environ:
        BATCH_SIZE = int(os.environ["POSSUMM_BATCH_SIZE"])
        
    if "POSSUMM_EPOCHS" in os.environ:
        EPOCHS = int(os.environ["POSSUMM_EPOCHS"])
        
    if "POSSUMM_LEARNING_RATE" in os.environ:
        LEARNING_RATE = float(os.environ["POSSUMM_LEARNING_RATE"])

    print("Configuration loaded.")

# --- Validation Function ---
def validate_config():
    """Validate that all critical paths and settings are correct."""
    issues = []
    
    # Check critical directories
    if not os.path.exists(TRAIN_DIR):
        issues.append(f"Training directory not found: {TRAIN_DIR}")
    if not os.path.exists(VAL_DIR):
        issues.append(f"Validation directory not found: {VAL_DIR}")
    if not os.path.exists(TEST_DIR):
        issues.append(f"Test directory not found: {TEST_DIR}")
    if not os.path.exists(FEATURES_DB_PATH):
        issues.append(f"Features database not found: {FEATURES_DB_PATH}")
    
    # Check class directories
    for class_name in CLASS_NAMES:
        class_train_dir = os.path.join(TRAIN_DIR, class_name)
        if not os.path.exists(class_train_dir):
            issues.append(f"Class training directory not found: {class_train_dir}")
    
    # Report issues
    if issues:
        print("❌ Configuration validation failed:")
        for issue in issues:
            print(f"   • {issue}")
        return False
    else:
        print("✅ Configuration validation passed!")
        return True

# --- Manual Override Functions ---
def switch_to_global():
    """Manually switch to global dataset."""
    configure_for_dataset_type('global')
    print(f"🌍 Switched to global dataset: {PROCESSED_DATA_ROOT}")

def switch_to_local():
    """Manually switch to local dataset."""
    configure_for_dataset_type('local')
    print(f"🎯 Switched to local dataset: {PROCESSED_DATA_ROOT}")

# --- Summary Function ---
def print_config_summary():
    """Print a summary of current configuration."""
    print("\n" + "="*60)
    print("POSSUMM CONFIGURATION SUMMARY") 
    print("="*60)
    print(f"Dataset Type: {DATASET_TYPE.upper()}")
    print(f"Data Root: {PROCESSED_DATA_ROOT}")
    print(f"Classes: {NUM_CLASSES} ({', '.join(CLASS_NAMES)})")
    print(f"Features: {len(FEATURE_NAMES)} ({DATASET_TYPE}-specific)")
    print(f"Training: {EPOCHS} epochs, {NUM_FOLDS} folds, batch {BATCH_SIZE}")
    print(f"Early Stopping: {EARLY_STOPPING_PATIENCE} patience")
    print(f"Models Dir: {MODELS_DIR}")
    print("="*60)

# Auto-load from environment and validate
if __name__ == "__main__":
    load_from_env()
    print_config_summary()
    validate_config()
else:
    # When imported, just load environment overrides
    load_from_env()