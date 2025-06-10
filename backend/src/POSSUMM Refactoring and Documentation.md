# POSSUMM Refactoring Plan & Technical Documentation

## Project Overview

**POSSUMM**: Medieval Musical Script Classification System  
**Architecture**: Dual-pathway Siamese Neural Network (ResNet50-based)  
**Target Scripts**: St. Gall, Hispanic, Beneventan, Square, + Ambiguous  
**Key Innovation**: Human-in-the-loop disambiguation with Bayesian confidence updating

---

## Current System Analysis

### Dataset Characteristics

| Script Type | Global Documents | Local Neume Samples | Training Samples   |
| ----------- | ---------------- | ------------------- | ------------------ |
| St. Gall    | 986              | 8,172               | 8,172 + augmented  |
| Hispanic    | 432              | 10,000              | 10,000 + augmented |
| Beneventan  | 385              | 9,000               | 9,000 + augmented  |
| Square      | 394              | 12,794              | 12,794 + augmented |
| Ambiguous   | 295              | **0**               | **NONE** ⚠️        |

### Architecture Components

- **Document-level pathway**: Analyzes overall manuscript characteristics
- **Neume-level pathway**: Focuses on specific notation elements
- **Confidence threshold**: 65% - below this triggers human disambiguation
- **Bayesian disambiguation**: Query-by-example system with confusion matrix updating
- **Human-in-the-loop**: Iterative refinement until confidence > 90%

---

## Critical Issues Identified

### 🚨 **Priority 1: Training Pipeline Failures**

#### Issue 1.1: Class Imbalance Mismatch

**Current State:**

```python
# Using global document counts for weighting
class_counts = [986, 432, 385, 394, 295]
class_weights = {i: total/(len(class_counts)*count) for i, count in enumerate(class_counts)}
```

**Problem:** Training on local neume samples but weighting by global document counts creates incorrect class balance.

**Impact:** Model will be incorrectly biased toward classes with fewer global documents but more local samples.

**Fix Required:**

```python
# Use actual training sample distribution
actual_training_counts = [8172, 10000, 9000, 12794, 0]  # Note: 0 for Ambiguous
# Calculate weights based on these numbers
```

#### Issue 1.2: Ambiguous Class Training Failure

**Current State:** Ambiguous class included in training with 0 local samples

**Problem:** Will cause training crashes or model instability when encountering Ambiguous class labels with no training data.

**Impact:** Training pipeline will fail or produce unreliable results.

**Immediate Fix:** Remove Ambiguous class from training entirely.

#### Issue 1.3: Data Leakage in K-Fold Validation

**Current State:** K-fold splitting by sample indices

```python
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
for fold, (train_idx, val_idx) in enumerate(kf.split(range(train_size))):
```

**Problem:** Multiple samples from same manuscript can appear in both training and validation sets.

**Impact:** Inflated validation scores that don't reflect real-world performance.

**Fix Required:** Implement GroupKFold by manuscript ID.

---

### ⚠️ **Priority 2: Architecture & Performance Issues**

#### Issue 2.1: Memory Management for Large Images

**Current State:** Processing all images without batch considerations for memory

**Problem:** Medieval manuscript images are typically large; current approach may cause OOM errors.

**Fix Required:** Implement batch processing and memory monitoring.

#### Issue 2.2: Augmentation Strategy Mismatch

**Current State:** Generic computer vision augmentations

```python
'rotation_range': 20,  # Too aggressive for medieval manuscripts
'horizontal_flip': True,  # Inappropriate for text
```

**Problem:** Augmentations don't respect medieval manuscript characteristics.

**Fix Required:** Script-specific, historically appropriate augmentations.

---

### 📊 **Priority 3: Evaluation & Monitoring Gaps**

#### Issue 3.1: Confidence Threshold Mismatch

**Current State:** Training uses 65% threshold, disambiguation uses 90% threshold

**Problem:** Inconsistent confidence thresholds between training pipeline (65%) and disambiguation system (90%) could lead to unexpected behavior.

**Fix Required:** Align thresholds or make them configurable with clear rationale for different values.

#### Issue 3.2: Missing Dual-Pathway Balance Monitoring

**Current State:** No monitoring of relative contribution from document vs. neume pathways

**Problem:** One pathway could dominate, reducing effectiveness of dual architecture.

**Fix Required:** Add pathway contribution monitoring.

---

## Recommended Changes & Implementation Plan

### Phase 1: Critical Fixes (Week 1)

#### 1.1 Fix Class Imbalance Handling

**File:** `training/train_dual_pathway.py`
**Function:** `train_dual_pathway_with_kfold()`

**Current Code:**

```python
class_counts = [986, 432, 385, 394, 295]
class_weights = {i: total/(len(class_counts)*count) for i, count in enumerate(class_counts)}
```

**Replacement:**

```python
def calculate_training_class_weights(self):
    """Calculate weights based on actual training sample distribution."""
    # Actual local sample counts (excluding Ambiguous)
    training_counts = {
        0: 8172,   # St. Gall
        1: 10000,  # Hispanic
        2: 9000,   # Beneventan
        3: 12794,  # Square
        # Ambiguous excluded from training
    }

    max_samples = max(training_counts.values())
    # Apply square root to reduce extreme weighting
    class_weights = {k: np.sqrt(max_samples / v) for k, v in training_counts.items()}

    return class_weights
```

**Testing:** Verify class weight distribution produces balanced training.

#### 1.2 Remove Ambiguous Class from Training

**File:** `preprocessing/manuscript_preprocessor.py`
**Function:** `split_dataset()`

**Change:** Filter out Ambiguous class during dataset creation.
**Rationale:** Reserve Ambiguous samples for confidence threshold testing only.

**Implementation:**

```python
def create_training_dataset(self):
    """Create dataset excluding Ambiguous class."""
    valid_classes = ['st_gall', 'hispanic', 'beneventan', 'square']
    # Filter dataset to only include these classes
```

#### 1.3 Implement Manuscript-Aware K-Fold

**File:** `training/train_dual_pathway.py`
**Function:** `train_dual_pathway_with_kfold()`

**New Implementation:**

```python
from sklearn.model_selection import GroupKFold

def extract_manuscript_groups(self, features_db):
    """Extract manuscript IDs to prevent data leakage."""
    groups = []
    samples = []

    for img_path, features in features_db.items():
        # Extract manuscript ID from path structure
        manuscript_id = self._parse_manuscript_id(img_path)
        groups.append(manuscript_id)
        samples.append(img_path)

    return samples, groups

def train_with_manuscript_aware_kfold(self, ...):
    samples, groups = self.extract_manuscript_groups(features_db)
    gkf = GroupKFold(n_splits=n_folds)

    for fold, (train_idx, val_idx) in enumerate(gkf.split(samples, groups=groups)):
        # Proper manuscript-level splitting
```

**Testing:** Verify no manuscript appears in both train/validation splits.

### Phase 2: Architecture Improvements (Week 2)

#### 2.1 Implement Medieval-Specific Augmentations

**File:** `preprocessing/manuscript_preprocessor.py`
**Function:** `generate_augmentations()`

**Script-Specific Augmentation Strategy:**

```python
def create_script_specific_augmentations(self, script_type):
    """Historically appropriate augmentations for each script."""

    configs = {
        'st_gall': {
            'rotation_range': 2,      # Precise script, minimal rotation
            'brightness_range': [0.95, 1.05],  # Subtle lighting changes
            'width_shift_range': 0.02,
        },
        'hispanic': {
            'rotation_range': 5,      # More variation in binding
            'shear_range': 0.05,      # Account for page curvature
            'zoom_range': 0.05,
        },
        'beneventan': {
            'rotation_range': 3,
            'gaussian_noise': 0.01,   # Parchment texture
        },
        'square': {
            'rotation_range': 1,      # Very geometric notation
            'fill_mode': 'constant',  # Preserve clean edges
            'cval': 255,             # White fill
        }
    }

    return configs[script_type]
```

#### 2.2 Add Memory Management

**File:** `training/train_dual_pathway.py`

**New Class:**

```python
class EnhancedMemoryMonitor(tf.keras.callbacks.Callback):
    def __init__(self, max_memory_gb=8):
        self.max_memory_gb = max_memory_gb

    def on_batch_end(self, batch, logs=None):
        # Monitor GPU and system memory
        # Trigger garbage collection if needed
        # Adjust batch size dynamically if approaching limits
```

### Phase 3: Monitoring & Validation (Week 3)

#### 3.1 Implement Confidence Calibration

**File:** `evaluation/confidence_analysis.py` (new)

**New Functions:**

```python
def analyze_confidence_calibration(model, validation_data):
    """Analyze how well model confidence scores match actual accuracy."""

    def plot_calibration_curve(y_true, y_prob):
        """Plot reliability diagram for confidence calibration."""

    def calculate_expected_calibration_error(y_true, y_prob):
        """Calculate ECE metric for confidence quality."""

    def optimize_confidence_threshold(y_true, y_prob, target_accuracy=0.85):
        """Find optimal threshold for disambiguation trigger."""
```

#### 3.2 Add Dual-Pathway Monitoring

**File:** `training/callbacks.py` (new)

**New Callback:**

```python
class DualPathwayMonitor(tf.keras.callbacks.Callback):
    def __init__(self, validation_data):
        self.validation_data = validation_data

    def on_epoch_end(self, epoch, logs=None):
        if epoch % 5 == 0:
            # Extract intermediate representations from both pathways
            # Calculate pathway contribution scores
            # Monitor gradient flow to each pathway
            # Ensure balanced learning
```

### Phase 4: Ambiguous Class Strategy (Week 4)

#### 4.1 Design Confidence Testing Protocol

**File:** `evaluation/ambiguous_testing.py` (new)

**Strategy:** Use Ambiguous class samples to validate confidence threshold effectiveness.

```python
def test_ambiguous_handling(model, ambiguous_samples, confidence_threshold=0.65):
    """Test how model handles truly ambiguous samples."""

    # Predict on ambiguous samples
    # Measure confidence distribution
    # Validate that most trigger disambiguation (confidence < threshold)
    # Tune threshold based on results
```

#### 4.2 Integrate Disambiguation System

**File:** `training/train_dual_pathway.py`

**Integration point:** Connect trained model to disambiguation protocol:

```python
def integrate_with_disambiguation(self, model, features_db):
    """Integrate trained model with Bayesian disambiguation."""

    # Initialize disambiguation system
    disambiguator = BayesianQueryByExample(
        num_classes=4,  # Excluding Ambiguous class
        confidence_threshold=0.90,  # Higher threshold for final decision
        max_iterations=5
    )

    # Update confusion matrix from validation results
    val_predictions = model.predict(validation_data)
    val_true = get_validation_labels(validation_data)
    disambiguator.update_confusion_matrix(val_true, val_predictions)

    return disambiguator

def create_query_callback(features_db, script_classes):
    """Create callback for selecting representative examples."""
    def query_callback(probabilities):
        # Select most representative examples for top 2-3 classes
        top_classes = np.argsort(probabilities)[-3:]

        examples = {}
        for class_idx in top_classes:
            # Find prototypical examples for this class
            class_samples = get_class_samples(features_db, class_idx)
            representative = select_representative_samples(class_samples, n=3)
            examples[script_classes[class_idx]] = representative

        return examples
    return query_callback
```

---

## Testing & Validation Strategy

### Unit Tests Required

1. **Class weight calculation** - verify correct weights for training distribution
2. **Manuscript grouping** - ensure no data leakage in k-fold splits
3. **Augmentation validation** - verify augmentations preserve script characteristics
4. **Memory management** - test with large image batches

### Integration Tests Required

1. **End-to-end training pipeline** with corrected class handling
2. **Confidence calibration** across different validation sets
3. **Dual-pathway balance** during training process

### Performance Benchmarks

1. **Before/after accuracy** comparison with fixes
2. **Memory usage** profiling during training
3. **Training time** impact of improvements
4. **Confidence calibration quality** metrics

---

## Risk Assessment & Mitigation

### High Risk: Training Pipeline Changes

**Risk:** Major changes to training could destabilize working components.
**Mitigation:**

- Implement changes incrementally
- Maintain backup of current working state
- Test each change independently

### Medium Risk: Performance Impact

**Risk:** Additional monitoring and validation could slow training.
**Mitigation:**

- Make monitoring optional/configurable
- Profile performance impact of each addition
- Optimize critical path operations

### Low Risk: Data Preprocessing Changes

**Risk:** Augmentation changes could reduce model performance.
**Mitigation:**

- A/B test augmentation strategies
- Start with conservative medieval-appropriate settings
- Gradually tune based on validation results

---

## Success Metrics

### Technical Metrics

- [ ] Training completes without class-related errors
- [ ] K-fold validation shows consistent performance across folds
- [ ] Memory usage remains within acceptable bounds
- [ ] Confidence calibration ECE < 0.1

### Performance Metrics

- [ ] Validation accuracy ≥ current baseline
- [ ] Balanced performance across all 4 script classes
- [ ] Confidence scores correlate with actual accuracy
- [ ] Ready for disambiguation protocol integration

### Documentation Metrics

- [ ] All changes documented with rationale
- [ ] Testing procedures established
- [ ] Performance benchmarks recorded
- [ ] Integration pathway for human-in-the-loop defined

---

## Implementation Timeline

| Week | Phase            | Deliverable                     | Success Criteria                  |
| ---- | ---------------- | ------------------------------- | --------------------------------- |
| 1    | Critical Fixes   | Updated training pipeline       | Stable training without crashes   |
| 2    | Architecture     | Medieval-specific augmentations | Maintained/improved accuracy      |
| 3    | Monitoring       | Confidence & pathway analysis   | Calibrated confidence scores      |
| 4    | Integration Prep | Ambiguous class strategy        | Ready for disambiguation protocol |

---

## Next Steps After Refactoring

1. **Implement disambiguation protocol** with Bayesian updating
2. **Develop user interface** for human feedback collection
3. **Conduct user studies** with medieval music scholars
4. **Optimize end-to-end pipeline** for production deployment
5. **Prepare publication** documenting novel human-in-the-loop approach

This refactoring plan addresses the core technical issues while preserving the innovative aspects of your dual-pathway architecture and setting the foundation for your human-in-the-loop disambiguation system.
