# iterative_disambiguation.py
# Bayesian Query-by-Example system for manuscript classification

import numpy as np
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path

class BayesianQueryByExample:
    """
    Implements an iterative disambiguation system using Bayesian updating
    and query-by-example methodology for manuscript classification.
    """
    
    def __init__(
        self,
        num_classes: int,
        confidence_threshold: float = 0.9,
        max_iterations: int = 5,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the Bayesian Query-by-Example system.
        
        Args:
            num_classes: Number of possible classes
            confidence_threshold: Threshold for early stopping
            max_iterations: Maximum number of interaction rounds
            logger: Optional logger for tracking system behavior
        """
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.logger = logger or logging.getLogger(__name__)
        
        # Initialize confusion matrix with uniform probabilities
        self.confusion_matrix = np.ones((num_classes, num_classes)) / num_classes
        
    def update_confusion_matrix(
        self,
        true_classes: np.ndarray,
        predicted_classes: np.ndarray
    ) -> None:
        """
        Update confusion matrix based on model performance.
        
        Args:
            true_classes: Array of true class labels
            predicted_classes: Array of predicted class labels
        """
        for true_class, pred_class in zip(true_classes, predicted_classes):
            self.confusion_matrix[true_class][pred_class] += 1
            
        # Normalize rows to get probabilities
        row_sums = self.confusion_matrix.sum(axis=1)
        self.confusion_matrix = self.confusion_matrix / row_sums[:, np.newaxis]
        
    def calculate_likelihood_matrix(
        self,
        selected_class: int
    ) -> np.ndarray:
        """
        Calculate likelihood matrix for Bayesian updating.
        
        Args:
            selected_class: The class selected by the user
            
        Returns:
            Array of likelihoods for each possible true class
        """
        # Use confusion matrix row as likelihood
        likelihood = self.confusion_matrix[:, selected_class]
        return likelihood
        
    def run_disambiguation(
        self,
        initial_probabilities: np.ndarray,
        query_callback: callable,
        feedback_callback: callable
    ) -> Tuple[int, float, List[Dict]]:
        """
        Run the iterative disambiguation process.
        
        Args:
            initial_probabilities: Initial class probabilities from model
            query_callback: Function to get examples for user
            feedback_callback: Function to get user selection
            
        Returns:
            Tuple of (final_class, confidence, interaction_history)
        """
        class_probabilities = initial_probabilities.copy()
        interaction_history = []
        
        for iteration in range(self.max_iterations):
            # Get examples to show user
            examples = query_callback(class_probabilities)
            
            # Get user selection
            selected_class = feedback_callback(examples)
            
            # Calculate likelihood and update probabilities
            likelihood = self.calculate_likelihood_matrix(selected_class)
            class_probabilities *= likelihood
            
            # Normalize probabilities
            class_probabilities /= np.sum(class_probabilities)
            
            # Record interaction
            interaction_history.append({
                'iteration': iteration,
                'selected_class': selected_class,
                'probabilities': class_probabilities.copy()
            })
            
            self.logger.info(
                f"Iteration {iteration}: Selected class {selected_class}, "
                f"Max probability: {np.max(class_probabilities):.3f}"
            )
            
            # Check for early stopping
            if np.max(class_probabilities) > self.confidence_threshold:
                break
                
        final_class = np.argmax(class_probabilities)
        final_confidence = class_probabilities[final_class]
        
        return final_class, final_confidence, interaction_history
    
    def save_state(self, path: Path) -> None:
        """
        Save system state for later analysis or resumption.
        
        Args:
            path: Path to save state file
        """
        state = {
            'confusion_matrix': self.confusion_matrix,
            'num_classes': self.num_classes,
            'confidence_threshold': self.confidence_threshold,
            'max_iterations': self.max_iterations
        }
        np.save(path, state)
        
    @classmethod
    def load_state(cls, path: Path) -> 'BayesianQueryByExample':
        """
        Load system state from file.
        
        Args:
            path: Path to state file
            
        Returns:
            New BayesianQueryByExample instance with loaded state
        """
        state = np.load(path, allow_pickle=True).item()
        instance = cls(
            num_classes=state['num_classes'],
            confidence_threshold=state['confidence_threshold'],
            max_iterations=state['max_iterations']
        )
        instance.confusion_matrix = state['confusion_matrix']
        return instance


# Example usage:
if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Initialize system
    system = BayesianQueryByExample(
        num_classes=5,
        confidence_threshold=0.9,
        max_iterations=5
    )
    
    # Example callbacks
    def mock_query_callback(probabilities):
        # In real implementation, this would select and return actual examples
        return ["example1.jpg", "example2.jpg"]
        
    def mock_feedback_callback(examples):
        # In real implementation, this would show UI and get user selection
        return np.random.randint(0, 5)
    
    # Run disambiguation
    initial_probs = np.ones(5) / 5  # Uniform initial probabilities
    final_class, confidence, history = system.run_disambiguation(
        initial_probs,
        mock_query_callback,
        mock_feedback_callback
    )
    
    print(f"Final classification: Class {final_class} with confidence {confidence:.3f}")