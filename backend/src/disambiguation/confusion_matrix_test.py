#!/usr/bin/env python3
# test_confusion_matrix.py
"""
Quick test to check if the confusion matrix update is working.
"""

import numpy as np
import sys
import os

# Add current directory to path
sys.path.append(os.getcwd())

try:
    from updated_iterative_disambiguation import BayesianQueryByExample
    print("✅ Successfully imported BayesianQueryByExample")
    
    # Create an instance
    system = BayesianQueryByExample(num_classes=4)
    print(f"✅ Created instance successfully")
    
    print(f"Confusion matrix shape: {system.confusion_matrix.shape}")
    print(f"Confusion matrix:")
    print(system.confusion_matrix)
    
    # Test likelihood calculation
    likelihood = system.calculate_likelihood_matrix(3)  # Select class 3 (Square)
    print(f"Likelihood for selecting class 3: {likelihood}")
    
    if np.allclose(likelihood, [0.25, 0.25, 0.25, 0.25]):
        print("❌ PROBLEM: Likelihood is uniform - confusion matrix not updated")
    else:
        print("✅ SUCCESS: Likelihood shows learning - confusion matrix is working")
        
except ImportError as e:
    print(f"❌ Import failed: {e}")
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()