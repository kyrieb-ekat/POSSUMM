#!/usr/bin/env python3
# visual_disambiguation_gui.py
"""
Visual GUI for POSSUMM disambiguation - shows images for human expert selection.
"""

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import os
from pathlib import Path
from typing import List, Dict, Optional
import threading
import queue

class DisambiguationGUI:
    """
    GUI for visual disambiguation showing 4 reference images for expert selection.
    """
    
    def __init__(self):
        self.root = None
        self.selected_class = None
        self.result_queue = queue.Queue()
        self.image_size = (200, 200)  # Size to display images
        
    def show_images_for_selection(self, examples: List[Dict[str, str]], query_image_path: Optional[str] = None) -> int:
        """
        Show 4 reference images in a popup and get user selection.
        
        Args:
            examples: List of sample dictionaries with image paths and class info
            query_image_path: Optional path to the query image being classified
            
        Returns:
            Selected class index (0-3)
        """
        # Reset selection
        self.selected_class = None
        
        # Create the GUI in main thread
        self._create_gui(examples, query_image_path)
        
        # Wait for user selection
        try:
            selected = self.result_queue.get(timeout=300)  # 5 minute timeout
            return selected
        except queue.Empty:
            print("Timeout waiting for user selection, defaulting to 0")
            return 0
        finally:
            if self.root:
                self.root.destroy()
    
    def _create_gui(self, examples: List[Dict[str, str]], query_image_path: Optional[str] = None):
        """Create and show the GUI."""
        self.root = tk.Tk()
        self.root.title("POSSUMM Disambiguation - Select Best Match")
        self.root.geometry("1000x800")
        self.root.configure(bg='#f0f0f0')
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="20")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(
            main_frame, 
            text="🎯 POSSUMM Disambiguation", 
            font=('Arial', 16, 'bold')
        )
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Instructions
        instruction_text = "Which manuscript style does the query image most closely resemble?\nClick on the reference image that best matches:"
        instruction_label = ttk.Label(
            main_frame, 
            text=instruction_text, 
            font=('Arial', 12),
            justify=tk.CENTER
        )
        instruction_label.grid(row=1, column=0, columnspan=3, pady=(0, 20))
        
        # Query image section (if provided)
        if query_image_path and os.path.exists(query_image_path):
            query_frame = ttk.LabelFrame(main_frame, text="Query Image", padding="10")
            query_frame.grid(row=2, column=0, columnspan=3, pady=(0, 20), sticky=(tk.W, tk.E))
            
            try:
                query_img = self._load_and_resize_image(query_image_path, (150, 150))
                query_photo = ImageTk.PhotoImage(query_img)
                query_label = ttk.Label(query_frame, image=query_photo)
                query_label.image = query_photo  # Keep a reference
                query_label.grid(row=0, column=0, padx=10)
                
                query_info = ttk.Label(
                    query_frame, 
                    text=f"File: {Path(query_image_path).name}",
                    font=('Arial', 10)
                )
                query_info.grid(row=1, column=0, pady=(5, 0))
            except Exception as e:
                print(f"Could not load query image: {e}")
        
        # Reference images section
        ref_frame = ttk.LabelFrame(main_frame, text="Reference Images - Click to Select", padding="15")
        ref_frame.grid(row=3, column=0, columnspan=3, pady=(0, 20), sticky=(tk.W, tk.E))
        
        # Configure grid for 2x2 layout
        for i in range(2):
            ref_frame.columnconfigure(i, weight=1)
            ref_frame.rowconfigure(i, weight=1)
        
        # Load and display the 4 reference images
        self.image_buttons = []
        for i, example in enumerate(examples[:4]):  # Ensure only 4 images
            row = i // 2
            col = i % 2
            
            # Create frame for each image
            img_frame = ttk.Frame(ref_frame, padding="10")
            img_frame.grid(row=row, column=col, padx=20, pady=20, sticky=(tk.W, tk.E, tk.N, tk.S))
            
            try:
                # Load and resize image
                img_path = example['path']
                if os.path.exists(img_path):
                    img = self._load_and_resize_image(img_path, self.image_size)
                    photo = ImageTk.PhotoImage(img)
                    
                    # Create clickable button with image
                    class_idx = int(example['class_index'])
                    img_button = tk.Button(
                        img_frame,
                        image=photo,
                        command=lambda idx=class_idx: self._on_image_click(idx),
                        relief=tk.RAISED,
                        bd=3,
                        cursor="hand2",
                        bg='white'
                    )
                    img_button.image = photo  # Keep a reference
                    img_button.grid(row=0, column=0, pady=(0, 10))
                    
                    # Class label
                    class_label = ttk.Label(
                        img_frame,
                        text=f"{example['class_index']}: {example['class_name']}",
                        font=('Arial', 12, 'bold'),
                        justify=tk.CENTER
                    )
                    class_label.grid(row=1, column=0, pady=(0, 5))
                    
                    # Image info
                    info_text = f"{example['sample_type'].title()} Sample\n{Path(example['path']).name}"
                    info_label = ttk.Label(
                        img_frame,
                        text=info_text,
                        font=('Arial', 9),
                        justify=tk.CENTER,
                        foreground='#666'
                    )
                    info_label.grid(row=2, column=0)
                    
                    self.image_buttons.append(img_button)
                    
                else:
                    # Placeholder for missing image
                    placeholder = tk.Label(
                        img_frame,
                        text=f"Image not found\n{example['class_name']}",
                        width=20,
                        height=10,
                        bg='lightgray',
                        cursor="hand2"
                    )
                    placeholder.bind("<Button-1>", lambda e, idx=int(example['class_index']): self._on_image_click(idx))
                    placeholder.grid(row=0, column=0, pady=(0, 10))
                    
            except Exception as e:
                print(f"Error loading image {example['path']}: {e}")
                # Create error placeholder
                error_label = tk.Label(
                    img_frame,
                    text=f"Error loading\n{example['class_name']}",
                    width=20,
                    height=10,
                    bg='lightcoral',
                    cursor="hand2"
                )
                error_label.bind("<Button-1>", lambda e, idx=int(example['class_index']): self._on_image_click(idx))
                error_label.grid(row=0, column=0, pady=(0, 10))
        
        # Button frame
        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=4, column=0, columnspan=3, pady=20)
        
        # Keyboard shortcuts info
        shortcut_label = ttk.Label(
            button_frame,
            text="Keyboard shortcuts: Press 0, 1, 2, or 3 to select class",
            font=('Arial', 10),
            foreground='#666'
        )
        shortcut_label.grid(row=0, column=0, columnspan=4, pady=(0, 10))
        
        # Number buttons as backup
        for i in range(4):
            if i < len(examples):
                class_name = examples[i]['class_name']
                btn = ttk.Button(
                    button_frame,
                    text=f"{i}: {class_name}",
                    command=lambda idx=i: self._on_image_click(idx),
                    width=15
                )
                btn.grid(row=1, column=i, padx=5)
        
        # Cancel button
        cancel_btn = ttk.Button(
            button_frame,
            text="Cancel (Random)",
            command=self._on_cancel,
            width=15
        )
        cancel_btn.grid(row=2, column=1, columnspan=2, pady=(10, 0))
        
        # Bind keyboard shortcuts
        self.root.bind('<Key>', self._on_key_press)
        self.root.focus_set()  # Ensure window can receive key events
        
        # Center the window
        self.root.update_idletasks()
        self._center_window()
        
        # Show the window and wait
        self.root.mainloop()
    
    def _load_and_resize_image(self, image_path: str, size: tuple) -> Image.Image:
        """Load and resize an image for display."""
        try:
            img = Image.open(image_path)
            
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize while maintaining aspect ratio
            img.thumbnail(size, Image.Resampling.LANCZOS)
            
            # Create a white background and paste the image centered
            background = Image.new('RGB', size, 'white')
            paste_x = (size[0] - img.width) // 2
            paste_y = (size[1] - img.height) // 2
            background.paste(img, (paste_x, paste_y))
            
            return background
            
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Create a placeholder image
            placeholder = Image.new('RGB', size, 'lightgray')
            return placeholder
    
    def _center_window(self):
        """Center the window on the screen."""
        self.root.update_idletasks()
        width = self.root.winfo_width()
        height = self.root.winfo_height()
        x = (self.root.winfo_screenwidth() // 2) - (width // 2)
        y = (self.root.winfo_screenheight() // 2) - (height // 2)
        self.root.geometry(f'{width}x{height}+{x}+{y}')
    
    def _on_image_click(self, class_index: int):
        """Handle image click selection."""
        self.selected_class = class_index
        print(f"User selected class {class_index}")
        
        # Highlight selected button briefly
        if class_index < len(self.image_buttons):
            btn = self.image_buttons[class_index]
            original_bg = btn.cget('bg')
            btn.configure(bg='lightgreen', relief=tk.SUNKEN)
            self.root.after(200, lambda: self._finalize_selection(class_index))
        else:
            self._finalize_selection(class_index)
    
    def _finalize_selection(self, class_index: int):
        """Finalize the selection and close the GUI."""
        self.result_queue.put(class_index)
        if self.root:
            self.root.quit()
    
    def _on_key_press(self, event):
        """Handle keyboard shortcuts."""
        if event.char in '0123':
            class_index = int(event.char)
            self._on_image_click(class_index)
    
    def _on_cancel(self):
        """Handle cancel button - return random selection."""
        import random
        random_selection = random.randint(0, 3)
        print(f"User cancelled, using random selection: {random_selection}")
        self._finalize_selection(random_selection)


# Integration with the disambiguation system
def create_visual_feedback_callback(query_image_path: Optional[str] = None):
    """
    Create a feedback callback that shows visual GUI.
    
    Args:
        query_image_path: Optional path to the query image being classified
        
    Returns:
        Callback function for use with BayesianQueryByExample
    """
    gui = DisambiguationGUI()
    
    def visual_feedback_callback(examples: List[Dict[str, str]]) -> int:
        """
        Visual feedback callback that shows GUI for human selection.
        """
        print(f"\n  🖼️  Showing visual disambiguation interface...")
        print(f"  Four reference images (one from each class):")
        for sample in examples:
            print(f"    {sample['class_index']}: {sample['class_name']} ({sample['sample_type']}) - {sample['filename']}")
        
        # Show GUI and get selection
        selected_class = gui.show_images_for_selection(examples, query_image_path)
        
        class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
        print(f"  👤 Human expert selected: {selected_class} ({class_names.get(selected_class, 'Unknown')})")
        
        return selected_class
    
    return visual_feedback_callback


# Test function with visual interface
def test_visual_disambiguation(sample_dir: str, test_image_path: Optional[str] = None):
    """
    Test disambiguation with visual GUI interface.
    """
    print("🎯 VISUAL DISAMBIGUATION TEST")
    print("=" * 50)
    
    # Import the disambiguation components
    try:
        from updated_iterative_disambiguation import (
            DisambiguationConfig,
            DisambiguationIntegratedClassifier
        )
    except ImportError:
        print("❌ Could not import disambiguation components")
        print("   Make sure updated_iterative_disambiguation.py is available")
        return
    
    # Create test configuration
    config = DisambiguationConfig(
        num_classes=4,
        confidence_threshold=0.85,
        max_iterations=3,
        images_per_class=1,
        always_disambiguate=True,
        sample_dir=sample_dir
    )
    
    # Create a modified classifier that uses visual feedback
    class VisualDisambiguationClassifier(DisambiguationIntegratedClassifier):
        """Modified classifier that uses visual GUI for feedback."""
        
        def __init__(self, config, model_path=None, use_features=True, query_image_path=None):
            super().__init__(config, model_path, use_features)
            self.query_image_path = query_image_path
            
        def feedback_callback(self, examples: List[Dict[str, str]]) -> int:
            """Use visual GUI for feedback instead of simulated selection."""
            visual_callback = create_visual_feedback_callback(self.query_image_path)
            return visual_callback(examples)
    
    # Initialize visual classifier
    classifier = VisualDisambiguationClassifier(
        config=config,
        model_path=None,  # Use random weights for testing
        use_features=True,
        query_image_path=test_image_path
    )
    
    # Load test image
    from PIL import Image
    if test_image_path and os.path.exists(test_image_path):
        print(f"Loading test image: {test_image_path}")
        img = Image.open(test_image_path).convert('RGB')
    else:
        print("Creating mock test image")
        img = Image.new('RGB', (224, 224), color=(128, 128, 128))
        test_image_path = "mock_test_image.jpg"
        img.save(test_image_path)
    
    # Run classification with visual disambiguation
    print(f"\n🔍 STARTING VISUAL DISAMBIGUATION:")
    print(f"   - You will see a popup with 4 reference images")
    print(f"   - Click on the image that best matches the query")
    print(f"   - Or use keyboard shortcuts: 0, 1, 2, 3")
    
    results = classifier.classify_image(
        img,
        save_visualization=True,
        image_path=test_image_path.replace('.jpg', '_visual_test.jpg'),
        enable_disambiguation=True
    )
    
    # Print results
    print(f"\n📊 FINAL RESULTS:")
    print(f"  Final prediction: {results['display_name']}")
    print(f"  Final confidence: {results['confidence']:.3f}")
    print(f"  Disambiguation used: {results.get('disambiguation_used', False)}")
    
    if results.get('disambiguation_used', False):
        details = results['disambiguation_details']
        print(f"  Initial confidence: {details['initial_confidence']:.3f}")
        print(f"  Confidence change: {details['final_confidence'] - details['initial_confidence']:+.3f}")
        print(f"  Iterations: {details['iterations']}")
    
    print("\n✅ Visual disambiguation test completed!")
    return results


if __name__ == "__main__":
    # Test with your sample directory
    sample_directory = "./sample_images"
    test_image = None  # Set to path of test image if you have one
    
    # Run visual test
    test_visual_disambiguation(sample_directory, test_image)