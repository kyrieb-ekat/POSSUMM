"""
Interface module for the Bayesian Query-by-Example system.
Provides UI components for user interaction and feedback collection.
"""

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import numpy as np
from pathlib import Path
from typing import List, Tuple, Callable, Optional
import logging

class QueryInterface:
    """
    GUI interface for displaying examples and collecting user feedback.
    """
    
    def __init__(
        self,
        window_title: str = "POSSUMM - Image Classification",
        image_size: Tuple[int, int] = (300, 300),
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the query interface.
        
        Args:
            window_title: Title for the GUI window
            image_size: Size to display images (width, height)
            logger: Optional logger for tracking interactions
        """
        self.image_size = image_size
        self.logger = logger or logging.getLogger(__name__)
        
        # Create main window
        self.root = tk.Tk()
        self.root.title(window_title)
        
        # Configure grid
        self.root.grid_columnconfigure(0, weight=1)
        self.root.grid_rowconfigure(0, weight=1)
        
        # Create main frame
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Image display area
        self.image_frame = ttk.Frame(self.main_frame)
        self.image_frame.grid(row=0, column=0, columnspan=2, pady=10)
        
        # Labels for images
        self.image_labels = []
        
        # Selection buttons
        self.button_frame = ttk.Frame(self.main_frame)
        self.button_frame.grid(row=1, column=0, columnspan=2, pady=10)
        
        # Progress indicator
        self.progress_var = tk.StringVar(value="Ready")
        self.progress_label = ttk.Label(
            self.main_frame,
            textvariable=self.progress_var
        )
        self.progress_label.grid(row=2, column=0, columnspan=2, pady=5)
        
        # Store selection result
        self.selected_class = None
        
    def display_examples(
        self,
        image_paths: List[Path],
        class_labels: List[str]
    ) -> None:
        """
        Display a set of example images with their class labels.
        
        Args:
            image_paths: List of paths to example images
            class_labels: Corresponding class labels for the images
        """
        # Clear existing images
        for label in self.image_labels:
            label.destroy()
        self.image_labels.clear()
        
        # Load and display new images
        for i, (path, label) in enumerate(zip(image_paths, class_labels)):
            try:
                # Load and resize image
                image = Image.open(path)
                image = image.resize(self.image_size, Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(image)
                
                # Create label with image and text
                frame = ttk.Frame(self.image_frame)
                frame.grid(row=0, column=i, padx=5)
                
                img_label = ttk.Label(frame, image=photo)
                img_label.image = photo  # Keep reference
                img_label.grid(row=0, column=0, pady=2)
                
                text_label = ttk.Label(frame, text=label)
                text_label.grid(row=1, column=0)
                
                self.image_labels.append(frame)
                
            except Exception as e:
                self.logger.error(f"Error displaying image {path}: {e}")
                
    def create_selection_buttons(
        self,
        class_labels: List[str],
        callback: Callable[[int], None]
    ) -> None:
        """
        Create buttons for class selection.
        
        Args:
            class_labels: List of class labels
            callback: Function to call with selected class index
        """
        # Clear existing buttons
        for widget in self.button_frame.winfo_children():
            widget.destroy()
            
        # Create new buttons
        for i, label in enumerate(class_labels):
            btn = ttk.Button(
                self.button_frame,
                text=label,
                command=lambda idx=i: self._handle_selection(idx, callback)
            )
            btn.grid(row=0, column=i, padx=5)
            
    def _handle_selection(
        self,
        class_idx: int,
        callback: Callable[[int], None]
    ) -> None:
        """
        Handle class selection from buttons.
        
        Args:
            class_idx: Index of selected class
            callback: Function to call with selection
        """
        self.selected_class = class_idx
        self.progress_var.set(f"Selected class {class_idx}")
        callback(class_idx)
        
    def run(self) -> None:
        """Start the GUI event loop."""
        self.root.mainloop()
        
    def close(self) -> None:
        """Close the GUI window."""
        self.root.destroy()


class FeedbackCollector:
    """
    High-level interface for collecting user feedback during disambiguation.
    """
    
    def __init__(
        self,
        class_labels: List[str],
        example_loader: Callable[[List[float]], Tuple[List[Path], List[str]]],
        image_size: Tuple[int, int] = (300, 300),
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the feedback collector.
        
        Args:
            class_labels: List of class labels
            example_loader: Function to load examples given probabilities
            image_size: Size to display images
            logger: Optional logger
        """
        self.class_labels = class_labels
        self.example_loader = example_loader
        self.logger = logger or logging.getLogger(__name__)
        
        # Create interface
        self.interface = QueryInterface(
            image_size=image_size,
            logger=logger
        )
        
    def get_feedback(
        self,
        probabilities: np.ndarray
    ) -> int:
        """
        Get user feedback for a set of examples.
        
        Args:
            probabilities: Current class probabilities
            
        Returns:
            Selected class index
        """
        # Load examples
        image_paths, labels = self.example_loader(probabilities.tolist())
        
        # Display examples
        self.interface.display_examples(image_paths, labels)
        
        # Create selection buttons
        self.interface.create_selection_buttons(
            self.class_labels,
            lambda x: setattr(self.interface, 'selected_class', x)
        )
        
        # Run interface until selection is made
        self.interface.run()
        
        selected_class = self.interface.selected_class
        self.logger.info(f"User selected class {selected_class}")
        
        return selected_class
        
    def close(self) -> None:
        """Clean up resources."""
        self.interface.close()


# Example usage
if __name__ == "__main__":
    import random
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Mock example loader
    def mock_example_loader(probs):
        # In real usage, this would load actual examples based on probabilities
        return (
            [Path(f"example_{i}.jpg") for i in range(3)],
            ["Class A", "Class B", "Class C"]
        )
    
    # Create feedback collector
    collector = FeedbackCollector(
        class_labels=["Class A", "Class B", "Class C", "Class D"],
        example_loader=mock_example_loader,
        logger=logger
    )
    
    # Test feedback collection
    probs = np.array([0.25, 0.25, 0.25, 0.25])
    selected = collector.get_feedback(probs)
    print(f"Selected class: {selected}")
    
    collector.close()