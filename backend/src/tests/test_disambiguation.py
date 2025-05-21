"""
Tests for the Bayesian Query-by-Example system.
"""

import unittest
import numpy as np
from pathlib import Path
import tempfile
import logging
from unittest.mock import MagicMock, patch

from training.iterative_disambiguation import BayesianQueryByExample

class TestBayesianQueryByExample(unittest.TestCase):
    """Test cases for BayesianQueryByExample class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.num_classes = 4
        self.system = BayesianQueryByExample(
            num_classes=self.num_classes,
            confidence_threshold=0.9,
            max_iterations=5
        )
        
    def test_initialization(self):
        """Test proper initialization of the system."""
        self.assertEqual(self.system.num_classes, self.num_classes)
        self.assertEqual(self.system.max_iterations, 5)
        self.assertEqual(self.system.confidence_threshold, 0.9)
        
        # Check confusion matrix initialization
        expected_prob = 1.0 / self.num_classes
        self.assertTrue(np.allclose(
            self.system.confusion_matrix,
            np.full((self.num_classes, self.num_classes), expected_prob)
        ))
        
    def test_update_confusion_matrix(self):
        """Test confusion matrix updates correctly."""
        true_classes = np.array([0, 1, 2, 0])
        pred_classes = np.array([0, 1, 1, 1])
        
        self.system.update_confusion_matrix(true_classes, pred_classes)
        
        # Check row normalization
        row_sums = np.sum(self.system.confusion_matrix, axis=1)
        self.assertTrue(np.allclose(row_sums, 1.0))
        
        # Check specific updates
        self.assertGreater(
            self.system.confusion_matrix[0, 0],  # Correct prediction for class 0
            self.system.confusion_matrix[0, 2]   # No predictions for class 2
        )
        
    def test_likelihood_calculation(self):
        """Test likelihood calculation from confusion matrix."""
        # Set up known confusion matrix
        self.system.confusion_matrix = np.array([
            [0.8, 0.1, 0.1],
            [0.1, 0.7, 0.2],
            [0.2, 0.2, 0.6]
        ])[:self.num_classes, :self.num_classes]
        
        likelihood = self.system.calculate_likelihood_matrix(1)  # Select class 1
        
        # Check likelihood shape and normalization
        self.assertEqual(likelihood.shape, (self.num_classes,))
        self.assertTrue(np.all(likelihood >= 0))
        
    def test_run_disambiguation(self):
        """Test full disambiguation process."""
        # Mock callbacks
        query_callback = MagicMock(return_value=["example1.jpg"])
        feedback_callback = MagicMock(return_value=0)  # Always select class 0
        
        # Initial probabilities
        initial_probs = np.ones(self.num_classes) / self.num_classes
        
        # Run disambiguation
        final_class, confidence, history = self.system.run_disambiguation(
            initial_probs,
            query_callback,
            feedback_callback
        )
        
        # Check results
        self.assertIsInstance(final_class, (int, np.integer))
        self.assertGreaterEqual(confidence, 0)
        self.assertLessEqual(confidence, 1)
        self.assertIsInstance(history, list)
        
        # Check callback usage
        self.assertGreater(query_callback.call_count, 0)
        self.assertGreater(feedback_callback.call_count, 0)
        
    def test_early_stopping(self):
        """Test early stopping when confidence threshold is reached."""
        # Set up system with low threshold
        system = BayesianQueryByExample(
            num_classes=self.num_classes,
            confidence_threshold=0.6,
            max_iterations=10
        )
        
        # Set up confusion matrix that will lead to quick convergence
        system.confusion_matrix = np.eye(self.num_classes) * 0.9 + 0.1/self.num_classes
        
        # Mock callbacks
        query_callback = MagicMock(return_value=["example1.jpg"])
        feedback_callback = MagicMock(return_value=0)
        
        # Run disambiguation
        initial_probs = np.ones(self.num_classes) / self.num_classes
        _, _, history = system.run_disambiguation(
            initial_probs,
            query_callback,
            feedback_callback
        )
        
        # Check early stopping
        self.assertLess(len(history), 10)
        
    def test_state_save_load(self):
        """Test saving and loading system state."""
        # Set up known state
        self.system.confusion_matrix = np.random.rand(self.num_classes, self.num_classes)
        self.system.confusion_matrix /= np.sum(self.system.confusion_matrix, axis=1)[:, np.newaxis]
        
        with tempfile.NamedTemporaryFile(suffix='.npy') as tmp:
            # Save state
            self.system.save_state(Path(tmp.name))
            
            # Load state into new instance
            loaded_system = BayesianQueryByExample.load_state(Path(tmp.name))
            
            # Check equality
            self.assertEqual(loaded_system.num_classes, self.system.num_classes)
            self.assertEqual(loaded_system.max_iterations, self.system.max_iterations)
            self.assertTrue(np.allclose(
                loaded_system.confusion_matrix,
                self.system.confusion_matrix
            ))
            
    def test_error_handling(self):
        """Test error handling in various scenarios."""
        # Test invalid class index
        with self.assertRaises(IndexError):
            self.system.calculate_likelihood_matrix(self.num_classes + 1)
            
        # Test invalid probability array
        with self.assertRaises(ValueError):
            self.system.run_disambiguation(
                np.ones(self.num_classes + 1),  # Wrong size
                MagicMock(),
                MagicMock()
            )
            
if __name__ == '__main__':
    unittest.main()