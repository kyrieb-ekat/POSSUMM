#!/usr/bin/env python3
"""
Fixed import pattern for POSSUMM analysis script
"""

import os
import sys
import importlib.util
from pathlib import Path

def setup_imports():
    """Set up module imports with better error handling."""
    
    # Get script directory
    script_dir = Path(__file__).parent.absolute()
    
    # Add to Python path if not already there
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    
    # Import modules with detailed error reporting
    modules = {}
    
    # Try importing config
    try:
        import config
        modules['config'] = config
        print("✓ Config module loaded")
    except ImportError as e:
        print(f"✗ Failed to import config: {e}")
        # Try loading as file
        config_path = script_dir / "config.py"
        if config_path.exists():
            try:
                spec = importlib.util.spec_from_file_location("config", config_path)
                config = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(config)
                modules['config'] = config
                print("✓ Config module loaded from file")
            except Exception as e2:
                print(f"✗ Failed to load config.py: {e2}")
                raise ImportError(f"Cannot load config module: {e}, {e2}")
        else:
            raise ImportError(f"config.py not found in {script_dir}")
    
    # Try importing dataset
    try:
        from dataset import create_dataset
        modules['create_dataset'] = create_dataset
        print("✓ Dataset module loaded")
    except ImportError as e:
        print(f"✗ Failed to import dataset: {e}")
        # Try loading as file
        dataset_path = script_dir / "dataset.py"
        if dataset_path.exists():
            try:
                spec = importlib.util.spec_from_file_location("dataset", dataset_path)
                dataset = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(dataset)
                modules['create_dataset'] = dataset.create_dataset
                print("✓ Dataset module loaded from file")
            except Exception as e2:
                print(f"✗ Failed to load dataset.py: {e2}")
                raise ImportError(f"Cannot load dataset module: {e}, {e2}")
        else:
            raise ImportError(f"dataset.py not found in {script_dir}")
    
    # Try importing working_dual_pathway
    try:
        from working_dual_pathway import create_dual_pathway_model
        modules['create_dual_pathway_model'] = create_dual_pathway_model
        print("✓ Dual pathway module loaded")
    except ImportError as e:
        print(f"✗ Failed to import working_dual_pathway: {e}")
        # Try loading as file
        pathway_path = script_dir / "working_dual_pathway.py"
        if pathway_path.exists():
            try:
                spec = importlib.util.spec_from_file_location("working_dual_pathway", pathway_path)
                pathway = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(pathway)
                modules['create_dual_pathway_model'] = pathway.create_dual_pathway_model
                print("✓ Dual pathway module loaded from file")
            except Exception as e2:
                print(f"✗ Failed to load working_dual_pathway.py: {e2}")
                raise ImportError(f"Cannot load working_dual_pathway module: {e}, {e2}")
        else:
            raise ImportError(f"working_dual_pathway.py not found in {script_dir}")
    
    return modules

# Use this at the top of your main script:
if __name__ == "__main__":
    try:
        modules = setup_imports()
        config = modules['config']
        create_dataset = modules['create_dataset']
        create_dual_pathway_model = modules['create_dual_pathway_model']
        
        print("All modules imported successfully!")
        
        # Now run your main analysis code...
        
    except ImportError as e:
        print(f"Import setup failed: {e}")
        sys.exit(1)