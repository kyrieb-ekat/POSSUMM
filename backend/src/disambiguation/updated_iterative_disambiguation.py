# updated_iterative_disambiguation.py
"""
Enhanced iterative disambiguation system for POSSUMM classification pipeline.
Builds on the original BayesianQueryByExample and integrates with ModernizedClassifier
and sample directories for reference images.
"""

#!/usr/bin/env python3
# Standard library imports
import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Callable
import logging
from pathlib import Path
from PIL import Image
import random
import os
import sys
from dataclasses import dataclass

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

def create_optimal_sample_structure(base_dir: str, organize_by_type: bool = True):
    """
    Create an optimal sample directory structure for disambiguation.
    
    Args:
        base_dir: Base directory for samples
        organize_by_type: Whether to create global/local subdirectories
    """
    base_path = Path(base_dir)
    class_dirs = ["st_gall", "hispanic", "beneventan", "square"]
    
    print(f"Creating optimal sample structure in: {base_path}")
    
    for class_dir in class_dirs:
        class_path = base_path / class_dir
        class_path.mkdir(parents=True, exist_ok=True)
        
        if organize_by_type:
            # Create subdirectories for different types of samples
            (class_path / "global_samples").mkdir(exist_ok=True)
            (class_path / "local_samples").mkdir(exist_ok=True)
            (class_path / "mixed").mkdir(exist_ok=True)
            
            # Create readme files
            with open(class_path / "README.txt", 'w') as f:
                f.write(f"Sample organization for {class_dir.replace('_', ' ').title()}\n")
                f.write("=" * 50 + "\n\n")
                f.write("OPTIMAL SAMPLE STRATEGY:\n\n")
                f.write("global_samples/\n")
                f.write("  - Full manuscript pages\n")
                f.write("  - Complete folios or documents\n")
                f.write("  - Wide shots showing overall layout\n")
                f.write("  - Good for: Script style, page layout, general characteristics\n\n")
                f.write("local_samples/\n")
                f.write("  - Close-up details of notation\n")
                f.write("  - Individual neumes or note groups\n")
                f.write("  - Staff line details\n")
                f.write("  - Good for: Precise notation features, writing style details\n\n")
                f.write("mixed/\n")
                f.write("  - Medium shots showing both text and notation\n")
                f.write("  - Sections of pages with good examples\n")
                f.write("  - Good for: Overall comparison when global/local not available\n\n")
                f.write("RECOMMENDATIONS:\n")
                f.write("- Include 10-20 samples per class minimum\n")
                f.write("- Mix of different manuscripts within each class\n")
                f.write("- Vary image quality (some pristine, some aged/damaged)\n")
                f.write("- Include different periods within each script type\n")
                f.write("- High resolution images work best\n")
    
    print("✅ Sample directory structure created!")
    print("\nBEST PRACTICES FOR SAMPLE SELECTION:")
    print("🎯 OPTIMAL MIX: 50% Global + 30% Local + 20% Mixed")
    print("📸 GLOBAL SAMPLES (Full pages):")
    print("   - Show complete manuscript layout")
    print("   - Include margins, decorations, overall style")
    print("   - Best for initial visual comparison")
    print("📸 LOCAL SAMPLES (Close-ups):")
    print("   - Individual neumes and notation details")
    print("   - Staff line characteristics")
    print("   - Letter forms and writing style")
    print("   - Best for fine-grained disambiguation")
    print("📸 MIXED SAMPLES (Medium shots):")
    print("   - Text + notation sections")
    print("   - Good compromise for space/detail")

def analyze_sample_diversity(sample_dir: str):
    """
    Analyze the diversity and distribution of samples.
    """
    print(f"🔍 ANALYZING SAMPLE DIVERSITY: {sample_dir}")
    print("=" * 50)
    
    manager = SampleDirectoryManager(sample_dir)
    
    total_samples = 0
    recommendations = []
    
    for class_name, samples in manager.class_samples.items():
        class_total = len(samples['all'])
        total_samples += class_total
        
        print(f"\n{class_name}: {class_total} total samples")
        print(f"  Global: {len(samples['global'])}")
        print(f"  Local: {len(samples['local'])}")
        print(f"  Mixed: {len(samples['mixed'])}")
        
        if class_total > 0:
            global_pct = len(samples['global']) / class_total * 100
            local_pct = len(samples['local']) / class_total * 100
            mixed_pct = len(samples['mixed']) / class_total * 100
            
            print(f"  Distribution: {global_pct:.1f}% global, {local_pct:.1f}% local, {mixed_pct:.1f}% mixed")
            
            # Quality assessment
            if class_total < 8:
                recommendations.append(f"❌ {class_name}: Need more samples (have {class_total}, recommend 15+)")
            elif class_total < 15:
                recommendations.append(f"⚠️ {class_name}: Could use more samples (have {class_total}, recommend 15+)")
            else:
                recommendations.append(f"✅ {class_name}: Good sample count ({class_total})")
            
            # Balance assessment
            if len(samples['global']) == 0 and len(samples['local']) == 0:
                recommendations.append(f"💡 {class_name}: Consider organizing into global/local subdirectories")
            elif global_pct < 30:
                recommendations.append(f"📸 {class_name}: Could use more global (full page) samples")
            elif local_pct < 20:
                recommendations.append(f"🔍 {class_name}: Could use more local (detail) samples")
        else:
            recommendations.append(f"❌ {class_name}: No samples found!")
    
    print(f"\n📊 OVERALL ANALYSIS:")
    print(f"Total samples: {total_samples}")
    print(f"Average per class: {total_samples/4:.1f}")
    
    print(f"\n💡 RECOMMENDATIONS:")
    for rec in recommendations:
        print(f"  {rec}")
    
    # Balance check
    class_counts = [len(samples['all']) for samples in manager.class_samples.values()]
    min_count, max_count = min(class_counts), max(class_counts)
    if max_count > min_count * 2:
        print(f"  ⚖️ Class imbalance detected: {min_count}-{max_count} samples per class")
        print(f"     Consider balancing by adding samples to smaller classes")
    
    print(f"\n🎯 OPTIMAL DISAMBIGUATION SETUP:")
    print(f"  ✅ Show 4 images per iteration (one from each class)")
    print(f"  🔄 Cycle through different samples each iteration") 
    print(f"  🎨 Mix global + local views for best discrimination")
    print(f"  📈 More expert clicks = stronger Bayesian update toward that class")

def test_sample_cycling(sample_dir: str, iterations: int = 3):
    """
    Test the sample cycling functionality.
    """
    print(f"🧪 TESTING SAMPLE CYCLING: {iterations} iterations")
    print("=" * 50)
    
    manager = SampleDirectoryManager(sample_dir)
    
    all_shown_samples = set()
    
    for i in range(iterations):
        print(f"\n--- Iteration {i+1} ---")
        samples = manager.get_one_from_each_class(iteration=i, prefer_diverse=True)
        
        iteration_samples = []
        for sample in samples:
            sample_id = f"{sample['class_name']}:{sample['filename']}"
            iteration_samples.append(sample_id)
            all_shown_samples.add(sample_id)
        
        print(f"Samples shown: {len(iteration_samples)}")
        
        # Check for repeats within this iteration
        if len(set(iteration_samples)) < len(iteration_samples):
            print("  ⚠️ Duplicate samples within iteration!")
        else:
            print("  ✅ All unique samples this iteration")
    
    print(f"\nCYCLING ANALYSIS:")
    print(f"  Total unique samples shown: {len(all_shown_samples)}")
    print(f"  Expected minimum: {iterations} (if cycling worked)")
    print(f"  Expected maximum: {iterations * 4} (if no repeats)")
    
    if len(all_shown_samples) >= iterations:
        print("  ✅ Cycling appears to be working")
    else:
        print("  ⚠️ May not have enough samples for proper cycling")

# Enhanced test function that includes sample organization
def run_enhanced_disambiguation_test(sample_dir: str, test_image_path: Optional[str] = None, analyze_first: bool = True):
    """
    Run enhanced disambiguation test with sample analysis.
    """
    print("🎯 ENHANCED DISAMBIGUATION TEST")
    print("=" * 60)
    
    # Analyze samples first
    if analyze_first and os.path.exists(sample_dir):
        analyze_sample_diversity(sample_dir)
        print("\n" + "="*60)
        test_sample_cycling(sample_dir, iterations=3)
        print("\n" + "="*60)
    
    # Test sample directory loading
    if not os.path.exists(sample_dir):
        print(f"❌ Sample directory does not exist: {sample_dir}")
        print("Creating mock samples for testing...")
        sample_dir = create_mock_sample_directory("mock_samples_enhanced")
    
    # Create test configuration for optimal experience
    config = DisambiguationConfig(
        num_classes=4,
        confidence_threshold=0.85,  # Slightly lower for more iterations
        max_iterations=4,           # Allow more iterations to see cycling
        images_per_class=1,         # Always 1 per class (4 total)
        always_disambiguate=True,
        sample_dir=sample_dir
    )
    
    # Initialize classifier
    classifier = DisambiguationIntegratedClassifier(
        config=config,
        model_path=None,  # Use random weights for testing
        use_features=True
    )
    
    # Load test image
    if test_image_path and os.path.exists(test_image_path):
        print(f"Loading test image: {test_image_path}")
        img = Image.open(test_image_path).convert('RGB')
    else:
        print("Creating mock test image")
        img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    
    # Run classification with disambiguation
    print(f"\n🔍 RUNNING DISAMBIGUATION WITH OPTIMAL SETTINGS:")
    print(f"   - 4 images per iteration (one from each class)")
    print(f"   - Cycling through different samples")
    print(f"   - Bayesian updating based on expert selections")
    
    results = classifier.classify_image(
        img,
        save_visualization=True,
        image_path="enhanced_disambiguation_test.jpg",
        enable_disambiguation=True
    )
    
    # Detailed results analysis
    print(f"\n📊 DETAILED RESULTS:")
    print(f"  Final prediction: {results['display_name']}")
    print(f"  Final confidence: {results['confidence']:.3f}")
    print(f"  Disambiguation used: {results.get('disambiguation_used', False)}")
    
    if results.get('disambiguation_used', False):
        details = results['disambiguation_details']
        print(f"  Initial confidence: {details['initial_confidence']:.3f}")
        print(f"  Confidence improvement: {details['final_confidence'] - details['initial_confidence']:+.3f}")
        print(f"  Iterations completed: {details['iterations']}")
        
        # Show iteration breakdown
        history = details.get('history', [])
        print(f"\n📈 ITERATION BREAKDOWN:")
        for h in history:
            samples_shown = len(h.get('examples_shown', []))
            print(f"    Iter {h['iteration']}: Expert selected {h['selected_class_name']} "
                  f"(confidence: {h['max_probability']:.3f}, samples: {samples_shown})")
        
        # Show sample diversity
        all_samples_shown = []
        for h in history:
            examples = h.get('examples_shown', [])
            if isinstance(examples, list) and examples:
                for example in examples:
                    if isinstance(example, dict):
                        all_samples_shown.append(f"{example.get('class_name', 'Unknown')}:{example.get('filename', 'unknown')}")
        
        unique_samples = len(set(all_samples_shown))
        total_samples = len(all_samples_shown)
        print(f"\n🎨 SAMPLE DIVERSITY:")
        print(f"    Total samples shown: {total_samples}")
        print(f"    Unique samples: {unique_samples}")
        print(f"    Cycling effectiveness: {unique_samples/total_samples*100:.1f}%")
    
    print("\n✅ Enhanced disambiguation test completed!")
    return results


if __name__ == "__main__":
    # Example usage with enhanced testing
    sample_directory = "./sample_images"  # Update this path
    test_image = None  # Update with path to test image if available
    
    # Create optimal structure if needed
    if not os.path.exists(sample_directory):
        print("Sample directory not found. Creating optimal structure...")
        create_optimal_sample_structure(sample_directory, organize_by_type=True)
    
    # Run enhanced test
    run_enhanced_disambiguation_test(sample_directory, test_image, analyze_first=True)#!/usr/bin/env python3
# updated_iterative_disambiguation.py
"""
Enhanced iterative disambiguation system for POSSUMM classification pipeline.
Builds on the original BayesianQueryByExample and integrates with ModernizedClassifier
and sample directories for reference images.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Any
import logging
from pathlib import Path
from PIL import Image
import random
import os
import sys
from dataclasses import dataclass

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

@dataclass
class DisambiguationConfig:
    """Configuration for disambiguation system."""
    num_classes: int = 4
    confidence_threshold: float = 0.9
    max_iterations: int = 5
    images_per_class: int = 2
    always_disambiguate: bool = False
    sample_dir: Optional[str] = None

class BayesianQueryByExample:
    """
    Enhanced Bayesian Query-by-Example system for 4-class manuscript classification.
    Based on the original implementation with POSSUMM-specific updates.
    """
    
    def __init__(
        self,
        num_classes: int = 4,
        confidence_threshold: float = 0.9,
        max_iterations: int = 5,
        logger: Optional[logging.Logger] = None
    ):
        """
        Initialize the Bayesian Query-by-Example system.
        """
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        self.max_iterations = max_iterations
        self.logger = logger or logging.getLogger(__name__)
        
        # Initialize confusion matrix with uniform probabilities
        self.confusion_matrix = np.full((num_classes, num_classes), 0.1)  # 10% mistake rate
        np.fill_diagonal(self.confusion_matrix, 0.7)  # 70% correct rate

        # Normalize each row to sum to 1
        row_sums = self.confusion_matrix.sum(axis=1)
        self.confusion_matrix = self.confusion_matrix / row_sums[:, np.newaxis]

        print(f"Initialized confusion matrix:")
        print(self.confusion_matrix)
        
        # POSSUMM class names mapping
        self.class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
        self.class_name_to_idx = {v: k for k, v in self.class_names.items()}
        
    def update_confusion_matrix(
        self,
        true_classes: np.ndarray,
        predicted_classes: np.ndarray
    ) -> None:
        """
        Update confusion matrix based on model performance.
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
        """
        # Use confusion matrix column as likelihood (corrected from original)
        likelihood = self.confusion_matrix[:, selected_class]
        return likelihood
        
    def run_disambiguation(
        self,
        initial_probabilities: np.ndarray,
        query_callback: Callable[[np.ndarray], List[Dict]],
        feedback_callback: Callable[[List[Dict]], int]
    ) -> Tuple[int, float, List[Dict]]:
        """
        Run the iterative disambiguation process with enhanced tracking.
        """
        class_probabilities = initial_probabilities.copy()
        interaction_history = []
        
        self.logger.info(f"Starting disambiguation with initial probabilities: {class_probabilities}")
        
        for iteration in range(self.max_iterations):
            # Get examples to show user (now returns detailed sample info)
            examples = query_callback(class_probabilities)
            
            # Get user selection
            selected_class = feedback_callback(examples)
            
            # Calculate likelihood and update probabilities
            likelihood = self.calculate_likelihood_matrix(selected_class)
            class_probabilities *= likelihood
            
            # Normalize probabilities with safety check
            if np.sum(class_probabilities) > 0:
                class_probabilities /= np.sum(class_probabilities)
            else:
                # Fallback if all probabilities become zero
                class_probabilities = np.ones(self.num_classes) / self.num_classes
                self.logger.warning("All probabilities became zero, resetting to uniform")
            
            # Record interaction with enhanced details
            interaction_history.append({
                'iteration': iteration,
                'selected_class': selected_class,
                'selected_class_name': self.class_names.get(selected_class, f"Class_{selected_class}"),
                'probabilities': class_probabilities.copy(),
                'max_probability': np.max(class_probabilities),
                'examples_shown': examples,  # Now contains detailed sample info
                'probability_change': {
                    'before': initial_probabilities if iteration == 0 else interaction_history[-1]['probabilities'] if interaction_history else initial_probabilities,
                    'after': class_probabilities.copy(),
                    'likelihood_applied': likelihood.copy()
                }
            })
            
            # Enhanced logging
            prob_str = ", ".join([f"{self.class_names[i]}: {prob:.3f}" for i, prob in enumerate(class_probabilities)])
            self.logger.info(
                f"Iteration {iteration}: Selected {selected_class} ({self.class_names.get(selected_class)})\n"
                f"  Updated probabilities: {prob_str}\n"
                f"  Max probability: {np.max(class_probabilities):.3f}"
            )
            
            # Check for early stopping
            if np.max(class_probabilities) > self.confidence_threshold:
                self.logger.info(f"Early stopping: confidence threshold reached")
                break
                
        final_class = int(np.argmax(class_probabilities))
        final_confidence = float(class_probabilities[final_class])
        
        self.logger.info(
            f"Disambiguation complete: Final class {final_class} ({self.class_names.get(final_class)}) "
            f"with confidence {final_confidence:.3f} after {len(interaction_history)} iterations"
        )
        
        return final_class, final_confidence, interaction_history
    
    def save_state(self, path: Path) -> None:
        """Save system state for later analysis or resumption."""
        state = {
            'confusion_matrix': self.confusion_matrix,
            'num_classes': self.num_classes,
            'confidence_threshold': self.confidence_threshold,
            'max_iterations': self.max_iterations,
            'class_names': self.class_names
        }
        # Use pickle to save a dictionary
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(state, f)
        
    @classmethod
    def load_state(cls, path: Path) -> 'BayesianQueryByExample':
        """Load system state from file."""
        state = np.load(path, allow_pickle=True).item()
        instance = cls(
            num_classes=state['num_classes'],
            confidence_threshold=state['confidence_threshold'],
            max_iterations=state['max_iterations']
        )
        instance.confusion_matrix = state['confusion_matrix']
        instance.class_names = state.get('class_names', instance.class_names)
        return instance


class SampleDirectoryManager:
    """
    Enhanced manager for loading and organizing sample images with cycling and diversity.
    """
    
    def __init__(self, sample_base_dir: str):
        """
        Initialize with base directory containing class subdirectories.
        
        For optimal disambiguation, organize samples by type:
        sample_base_dir/
        ├── st_gall/
        │   ├── global_samples/    # Full page/document views
        │   ├── local_samples/     # Close-up detail views
        │   └── mixed/            # Or just put all samples here
        ├── hispanic/
        ├── beneventan/
        └── square/
        """
        self.sample_base_dir = Path(sample_base_dir)
        self.class_dirs = {
            "St. Gall": "st_gall",
            "Hispanic": "hispanic", 
            "Beneventan": "beneventan",
            "Square": "square"
        }
        self.class_samples = self._load_class_samples()
        self.used_samples = {class_name: set() for class_name in self.class_dirs.keys()}
        self.iteration_count = 0
        
    def _load_class_samples(self) -> Dict[str, Dict[str, List[str]]]:
        """
        Load sample images for each class, organized by type (global/local/mixed).
        """
        samples = {}
        
        for class_name, dir_name in self.class_dirs.items():
            class_dir = self.sample_base_dir / dir_name
            samples[class_name] = {
                'global': [],
                'local': [], 
                'mixed': [],
                'all': []
            }
            
            if class_dir.exists():
                image_extensions = ['.jpg', '.jpeg', '.png', '.tiff', '.tif']
                
                # Check for organized subdirectories (your current structure)
                global_dir = class_dir / "global"
                local_dir = class_dir / "local" 
                mixed_dir = class_dir / "mixed"
                
                # Also check alternative naming
                if not global_dir.exists():
                    global_dir = class_dir / "global_samples"
                if not local_dir.exists():
                    local_dir = class_dir / "local_samples"
                
                print(f"  Checking {class_name} subdirectories:")
                print(f"    Global dir: {global_dir} (exists: {global_dir.exists()})")
                print(f"    Local dir: {local_dir} (exists: {local_dir.exists()})")
                print(f"    Mixed dir: {mixed_dir} (exists: {mixed_dir.exists()})")
                
                # Load from subdirectories if they exist
                for subdir, key in [(global_dir, 'global'), (local_dir, 'local'), (mixed_dir, 'mixed')]:
                    if subdir.exists():
                        for ext in image_extensions:
                            # Check both lowercase and uppercase extensions
                            found_images = (
                                list(subdir.glob(f"*{ext}")) + 
                                list(subdir.glob(f"*{ext.upper()}"))
                            )
                            samples[class_name][key].extend([str(img) for img in found_images])
                        
                        print(f"    {key}: found {len(samples[class_name][key])} images")
                
                # Load all images from main class directory (in case some are not in subdirs)
                for ext in image_extensions:
                    all_images = []
                    # Check main directory
                    all_images.extend(list(class_dir.glob(f"*{ext}")))
                    all_images.extend(list(class_dir.glob(f"*{ext.upper()}")))
                    
                    # Check all subdirectories recursively
                    for subdir in [global_dir, local_dir, mixed_dir]:
                        if subdir.exists():
                            all_images.extend(list(subdir.glob(f"*{ext}")))
                            all_images.extend(list(subdir.glob(f"*{ext.upper()}")))
                    
                    samples[class_name]['all'].extend([str(img) for img in all_images])
                
                # Remove duplicates from 'all' list
                samples[class_name]['all'] = list(set(samples[class_name]['all']))
                
                # If no organized subdirectories, treat all as mixed
                if not any(samples[class_name][key] for key in ['global', 'local', 'mixed']):
                    samples[class_name]['mixed'] = samples[class_name]['all'].copy()
                
                total_samples = len(samples[class_name]['all'])
                global_count = len(samples[class_name]['global'])
                local_count = len(samples[class_name]['local'])
                mixed_count = len(samples[class_name]['mixed'])
                
                print(f"Found {total_samples} samples for {class_name}:")
                print(f"  Global: {global_count}, Local: {local_count}, Mixed: {mixed_count}")
                
                # Debug: show a few example files
                if samples[class_name]['all']:
                    print(f"  Example files:")
                    for i, filepath in enumerate(samples[class_name]['all'][:3]):
                        print(f"    {Path(filepath).name}")
                    if len(samples[class_name]['all']) > 3:
                        print(f"    ... and {len(samples[class_name]['all']) - 3} more")
                
            else:
                print(f"Warning: Directory {class_dir} not found for {class_name}")
        
        return samples
    
    def get_one_from_each_class(self, iteration: int = 0, prefer_diverse: bool = True) -> List[Dict[str, str]]:
        """
        Get exactly one sample from each class (4 total) with cycling and diversity.
        
        Args:
            iteration: Current iteration number for cycling
            prefer_diverse: Whether to prefer mix of global/local samples
            
        Returns:
            List of dicts with 'path', 'class_name', 'class_index', 'sample_type'
        """
        selected_samples = []
        class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
        
        # Strategy for sample diversity within a single iteration
        if prefer_diverse and iteration == 0:
            # First iteration: try to show one of each type
            sample_type_order = ['global', 'local', 'mixed', 'mixed']
        else:
            # Subsequent iterations: mix it up
            sample_types = ['global', 'local', 'mixed']
            sample_type_order = [random.choice(sample_types) for _ in range(4)]
        
        for class_idx, (class_name, preferred_type) in enumerate(zip(class_names.values(), sample_type_order)):
            if class_name in self.class_samples:
                sample_info = self._select_sample_for_class(
                    class_name, class_idx, preferred_type, iteration
                )
                if sample_info:
                    selected_samples.append(sample_info)
        
        self.iteration_count += 1
        
        print(f"  Iteration {iteration}: Selected samples by type:")
        for sample in selected_samples:
            print(f"    {sample['class_name']}: {sample['sample_type']} - {Path(sample['path']).name}")
        
        return selected_samples
    
    def _select_sample_for_class(self, class_name: str, class_idx: int, preferred_type: str, iteration: int) -> Optional[Dict[str, str]]:
        """
        Select one sample for a specific class with cycling logic.
        """
        class_samples = self.class_samples[class_name]
        
        # Try preferred type first, then fallback
        type_priority = [preferred_type, 'mixed', 'global', 'local', 'all']
        
        for sample_type in type_priority:
            available_samples = class_samples.get(sample_type, [])
            if not available_samples:
                continue
            
            # Remove already used samples for cycling
            unused_samples = [
                s
                for s in available_samples
                if s not in self.used_samples[class_name]
            ]
            
            # If we've used all samples, reset and start over
            if not unused_samples:
                self.used_samples[class_name].clear()
                unused_samples = available_samples.copy()
            
            if unused_samples:
                # Select sample (can be random or sequential)
                if iteration == 0:
                    # First iteration: try to pick representative samples
                    selected_path = self._pick_representative_sample(unused_samples, class_name)
                else:
                    # Subsequent iterations: random selection
                    selected_path = random.choice(unused_samples)
                return {
                    'path': str(selected_path),
                    'class_name': str(class_name),
                    'class_index': str(class_idx),
                    'sample_type': str(sample_type),
                    'filename': str(Path(selected_path).name)
                }
        
        print(f"Warning: No samples available for {class_name}")
        return None
    
    def _pick_representative_sample(self, samples: List[str], class_name: str) -> str:
        """
        Pick a representative sample for first iteration.
        For now, just picks the first one, but could be enhanced with heuristics.
        """
        # Could enhance this with:
        # - File size heuristics (larger files might be more representative)
        # - Filename patterns (avoid thumbnails, prefer main samples)
        # - Image analysis (prefer higher contrast, more content)
        
        # Simple heuristic: avoid files with 'thumb', 'small', 'crop' in name
        good_samples = [s for s in samples if not any(
            keyword in Path(s).name.lower() 
            for keyword in ['thumb', 'small', 'crop', 'detail']
        )]
        
        return good_samples[0] if good_samples else samples[0]
    
    def get_samples_for_classes(self, class_indices: List[int], num_per_class: int = 1) -> List[str]:
        """
        Legacy method for backward compatibility.
        """
        selected_samples = []
        class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
        
        for class_idx in class_indices:
            class_name = class_names.get(class_idx)
            if class_name and class_name in self.class_samples:
                all_samples = self.class_samples[class_name]['all']
                if all_samples:
                    selected = random.sample(all_samples, min(len(all_samples), num_per_class))
                    selected_samples.extend(selected)
        
        return selected_samples
    
    def reset_cycling(self):
        """Reset the cycling state (useful for new sessions)."""
        self.used_samples = {class_name: set() for class_name in self.class_dirs.keys()}
        self.iteration_count = 0


class DisambiguationIntegratedClassifier:
    """
    Enhanced classifier with disambiguation integration using real sample directories.
    """
    
    def __init__(
        self,
        config: DisambiguationConfig,
        model_path: Optional[str] = None,
        use_features: bool = True,
        num_features: int = 6
    ):
        """Initialize the disambiguation-integrated classifier."""
        # Import here to avoid circular imports
        try:
            from classification import ModernizedClassifier
        except ImportError:
            print("Warning: ModernizedClassifier not found. Using mock classifier.")
            ModernizedClassifier = None
        
        self.config = config
        
        # Initialize base classifier
        if ModernizedClassifier:
            self.base_classifier = ModernizedClassifier(
                model_path=model_path,
                confidence_threshold=0.65,  # Lower threshold, let disambiguation handle high confidence
                use_features=use_features,
                num_features=num_features,
                disambiguation_enabled=False  # We handle it here
            )
        else:
            self.base_classifier = None
            print("Using mock classifier for testing")
        
        # Initialize disambiguation system
        self.disambiguation_system = BayesianQueryByExample(
            num_classes=config.num_classes,
            confidence_threshold=config.confidence_threshold,
            max_iterations=config.max_iterations
        )
        
        # Initialize sample directory manager
        self.sample_manager = None
        if config.sample_dir and os.path.exists(config.sample_dir):
            self.sample_manager = SampleDirectoryManager(config.sample_dir)
            print(f"Loaded sample manager from: {config.sample_dir}")
        else:
            print("Warning: Sample directory not found or not specified")
        
        print(f"Disambiguation-integrated classifier initialized:")
        print(f"  Always disambiguate: {config.always_disambiguate}")
        print(f"  Max iterations: {config.max_iterations}")
        print(f"  Confidence threshold: {config.confidence_threshold}")
        
    def query_callback(self, class_probabilities: np.ndarray) -> List[Dict[str, str]]:
        """
        Select reference images for human comparison - one from each class.
        
        Returns detailed sample information for UI display.
        """
        if self.sample_manager:
            # Get one sample from each class with cycling
            selected_samples = self.sample_manager.get_one_from_each_class(
                iteration=getattr(self, '_current_iteration', 0),
                prefer_diverse=True
            )
            
            print(f"  Showing 4 reference images (one from each class):")
            for sample in selected_samples:
                print(f"    {sample['class_index']}: {sample['class_name']} ({sample['sample_type']}) - {sample['filename']}")
            
            # Store iteration info
            self._current_iteration = getattr(self, '_current_iteration', 0) + 1
            
            return selected_samples
        else:
            # Fallback to mock samples - still one from each class
            class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
            mock_samples = []
            
            for class_idx, class_name in class_names.items():
                iteration = getattr(self, '_current_iteration', 0)
                mock_samples.append({
                    'path': f"mock_{class_name.lower().replace(' ', '_')}_sample_{iteration}.jpg",
                    'class_name': class_name,
                    'class_index': class_idx,
                    'sample_type': 'mock',
                    'filename': f"mock_{class_name.lower().replace(' ', '_')}_sample_{iteration}.jpg"
                })
            
            print(f"  Using mock samples (one from each class):")
            for sample in mock_samples:
                print(f"    {sample['class_index']}: {sample['class_name']} - {sample['filename']}")
            
            self._current_iteration = getattr(self, '_current_iteration', 0) + 1
            return mock_samples
    
    def feedback_callback(self, examples: List[Dict[str, str]]) -> int:
        """
        Get human feedback for disambiguation.
        Now receives detailed sample information for better UI display.
        """
        print(f"\n  🖼️  Four reference images shown to expert:")
        for sample in examples:
            print(f"    {sample['class_index']}: {sample['class_name']} - {sample['filename']} ({sample['sample_type']})")
        
        print(f"\n  📋 Expert should select the class that BEST MATCHES the query image:")
        for idx, name in self.disambiguation_system.class_names.items():
            print(f"    {idx}: {name}")
        
        # Enhanced simulation of expert behavior
        if hasattr(self, '_current_predictions'):
            # Simulate more realistic expert behavior with slight bias toward actual answer
            top_class = np.argmax(self._current_predictions)
            second_class = np.argsort(self._current_predictions)[-2] if len(self._current_predictions) > 1 else top_class
            
            # Probability distribution for expert selection:
            # 70% chance: select top predicted class (expert agrees with model)
            # 20% chance: select second predicted class (expert sees something model missed)  
            # 10% chance: random (expert disagrees completely or sees something subtle)
            rand = random.random()
            if rand < 0.7:
                selected = top_class
                reason = "agrees with model"
            elif rand < 0.9:
                selected = second_class  
                reason = "sees details model missed"
            else:
                selected = random.randint(0, 3)
                reason = "disagrees with model"
            
            print(f"  👤 Expert selects: {int(selected)} ({self.disambiguation_system.class_names[int(selected)]}) - {reason}")
        else:
            # Random fallback
            selected = random.randint(0, 3)
            print(f"  👤 Expert selects: {selected} ({self.disambiguation_system.class_names[selected]}) - random")
        
        return int(selected)
    
    def classify_image(
        self,
        img: Image.Image,
        save_visualization: bool = False,
        image_path: Optional[str] = None,
        enable_disambiguation: bool = True
    ) -> Dict[str, Any]:
        """
        Classify image with integrated disambiguation system.
        """
        if self.base_classifier:
            # Get base classification results
            results = self.base_classifier.classify_image(
                img, save_visualization=False, image_path=image_path, enable_disambiguation=False
            )
            
            # Extract predictions array
            predictions = np.array([
                results['confidence_scores']['St. Gall'],
                results['confidence_scores']['Hispanic'], 
                results['confidence_scores']['Beneventan'],
                results['confidence_scores']['Square']
            ])
        else:
            # Mock results for testing
            predictions = np.random.dirichlet([1, 1, 1, 1])  # Random probabilities
            max_idx = np.argmax(predictions)
            class_names = {0: "St. Gall", 1: "Hispanic", 2: "Beneventan", 3: "Square"}
            
            results = {
                'class_name': class_names[int(max_idx)],
                'display_name': class_names[int(max_idx)],
                'class_index': int(max_idx),
                'confidence': predictions[int(max_idx)],
                'confidence_scores': {name: predictions[i] for i, name in class_names.items()},
                'features_used': True,
                'pathway': 'mock'
            }
        
        # Store predictions for callbacks
        self._current_predictions = predictions
        
        # Determine if disambiguation should be triggered
        should_disambiguate = (
            enable_disambiguation and 
            (self.config.always_disambiguate or results['confidence'] < 0.65)
        )
        
        if should_disambiguate:
            try:
                print(f"\n🔍 TRIGGERING DISAMBIGUATION")
                print(f"   Initial prediction: {results['display_name']} ({results['confidence']:.3f})")
                print(f"   Reason: {'Always disambiguate (testing)' if self.config.always_disambiguate else 'Low confidence'}")
                
                # Run disambiguation
                final_class, final_confidence, history = self.disambiguation_system.run_disambiguation(
                    predictions,
                    self.query_callback,
                    self.feedback_callback
                )
                
                # Update results with disambiguation outcome
                results['disambiguation_used'] = True
                results['disambiguation_details'] = {
                    'initial_confidence': results['confidence'],
                    'final_class': final_class,
                    'final_class_name': self.disambiguation_system.class_names[final_class],
                    'final_display_name': self.disambiguation_system.class_names[final_class],
                    'final_confidence': final_confidence,
                    'iterations': len(history),
                    'history': history,
                    'trigger_reason': 'always_disambiguate' if self.config.always_disambiguate else 'low_confidence',
                    'samples_shown': [h.get('examples_shown', []) for h in history]
                }
                
                # Override main results with disambiguation outcome
                results['class_name'] = self.disambiguation_system.class_names[final_class]
                results['display_name'] = self.disambiguation_system.class_names[final_class]
                results['class_index'] = final_class
                results['confidence'] = final_confidence
                
                print(f"   Final result: {results['display_name']} ({final_confidence:.3f})")
                print(f"   Iterations: {len(history)}")
                
            except Exception as e:
                print(f"❌ Disambiguation failed: {e}")
                import traceback
                traceback.print_exc()
                results['disambiguation_used'] = False
                results['disambiguation_error'] = str(e)
        else:
            results['disambiguation_used'] = False
            results['disambiguation_reason'] = 'High confidence, no disambiguation needed'
        
        # Save visualization if requested
        if save_visualization and image_path:
            self._save_visualization_with_disambiguation(img, results, image_path)
        
        return results
    
    def _save_visualization_with_disambiguation(
        self, img: Image.Image, results: Dict[str, Any], image_path: str
    ) -> None:
        """Save visualization including disambiguation details."""
        if self.base_classifier and hasattr(self.base_classifier, '_save_visualization'):
            self.base_classifier._save_visualization(img, results, image_path)
        
        # Add disambiguation info to text file
        if results.get('disambiguation_used', False):
            base_path = Path(image_path).stem
            disambig_path = Path(image_path).parent / f"{base_path}_disambiguation_log.txt"
            
            with open(disambig_path, 'w') as f:
                f.write("POSSUMM DISAMBIGUATION LOG\n")
                f.write("=" * 40 + "\n\n")
                
                disambig_details = results.get('disambiguation_details', {})
                f.write(f"Initial prediction: {disambig_details.get('initial_confidence', 'N/A'):.3f}\n")
                f.write(f"Final prediction: {disambig_details.get('final_confidence', 'N/A'):.3f}\n")
                f.write(f"Iterations: {disambig_details.get('iterations', 'N/A')}\n")
                f.write(f"Trigger reason: {disambig_details.get('trigger_reason', 'N/A')}\n\n")
                
                history = disambig_details.get('history', [])
                if history:
                    f.write("Iteration History:\n")
                    f.write("-" * 20 + "\n")
                    for h in history:
                        f.write(f"Iteration {h['iteration']}:\n")
                        f.write(f"  Selected: {h['selected_class_name']}\n")
                        f.write(f"  Max probability: {h['max_probability']:.3f}\n")
                        f.write(f"  Samples shown: {len(h.get('examples_shown', []))}\n\n")


# Testing and setup functions
def test_sample_directory_loading(sample_dir: str):
    """Test loading samples from directory."""
    print(f"🧪 Testing sample directory loading from: {sample_dir}")
    
    if not os.path.exists(sample_dir):
        print(f"❌ Sample directory does not exist: {sample_dir}")
        return False
    
    manager = SampleDirectoryManager(sample_dir)
    
    print("Sample counts by class:")
    for class_name, samples in manager.class_samples.items():
        print(f"  {class_name}: {len(samples['all'])} samples")
        if samples['all']:
            print(f"    Example: {Path(samples['all'][0]).name}")
    
    # Test getting samples
    test_samples = manager.get_samples_for_classes([0, 1], 2)
    print(f"\nTest sample selection (classes 0,1, 2 per class): {len(test_samples)} images")
    
    return True

def create_test_config(sample_dir: str, always_disambiguate: bool = True) -> DisambiguationConfig:
    """Create a test configuration."""
    return DisambiguationConfig(
        num_classes=4,
        confidence_threshold=0.9,
        max_iterations=3,
        images_per_class=2,
        always_disambiguate=always_disambiguate,
        sample_dir=sample_dir
    )

def run_disambiguation_test(sample_dir: str, test_image_path: Optional[str] = None):
    """Run a complete disambiguation test."""
    print("🎯 RUNNING DISAMBIGUATION TEST")
    print("=" * 50)
    
    # Test sample directory loading
    if not test_sample_directory_loading(sample_dir):
        return
    
    # Create test configuration
    config = create_test_config(sample_dir, always_disambiguate=True)
    
    # Initialize classifier
    classifier = DisambiguationIntegratedClassifier(
        config=config,
        model_path=None,  # Use random weights for testing
        use_features=True
    )
    
    # Load test image
    if test_image_path and os.path.exists(test_image_path):
        print(f"Loading test image: {test_image_path}")
        img = Image.open(test_image_path).convert('RGB')
    else:
        print("Creating mock test image")
        img = Image.new('RGB', (224, 224), color=(128, 128, 128))
    
    # Run classification with disambiguation
    results = classifier.classify_image(
        img,
        save_visualization=True,
        image_path="disambiguation_test_output.jpg",
        enable_disambiguation=True
    )
    
    # Print results
    print(f"\n📊 FINAL RESULTS:")
    print(f"  Prediction: {results['display_name']}")
    print(f"  Confidence: {results['confidence']:.3f}")
    print(f"  Disambiguation used: {results.get('disambiguation_used', False)}")
    
    if results.get('disambiguation_used', False):
        details = results['disambiguation_details']
        print(f"  Initial confidence: {details['initial_confidence']:.3f}")
        print(f"  Iterations: {details['iterations']}")
        print(f"  Samples shown per iteration: {[len(s) for s in details.get('samples_shown', [])]}")
    
    print("\n✅ Disambiguation test completed!")
    return results


if __name__ == "__main__":
    # Example usage - update these paths for your setup
    sample_directory = "./sample_images"  # Update this path
    test_image = None  # Update with path to test image if available
    
    # Run the test
    run_disambiguation_test(sample_directory, test_image)

if __name__ == "__main__":
    from visual_disambiguation_gui import test_visual_disambiguation
    
    sample_directory = "./sample_images"
    test_image = None  # Add path to real test image if you want
    
    # Run with visual interface
    test_visual_disambiguation(sample_directory, test_image)