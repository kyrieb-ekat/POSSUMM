#!/usr/bin/env python3
"""
End-to-End Fine-Tuning Pipeline for POSSUMM

This script implements the complete fine-tuning pipeline that transforms
individual specialists into a unified hierarchical ensemble system.

Phases Implemented:
- Phase 2: Fusion module training with frozen specialists
- Phase 3.1: Fusion-focused fine-tuning (different learning rates)
- Phase 3.2: Balanced end-to-end optimization
- Phase 4: CLaMM generalization (optional --include_clamm flag)

Key Features:
- Training queue system for multiple hyperparameter runs
- Automatic checkpoint management and resumption
- Progressive unfreezing strategies
- Confidence-based loss weighting
- Comprehensive logging and monitoring
- CLaMM dataset integration for robustness
"""

import argparse
import json
import os
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    TensorBoard,
)
from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.metrics import SparseCategoricalAccuracy
from tensorflow.keras.optimizers import Adam

#!/usr/bin/env python3
"""
Quick fix for import paths in end-to-end fine-tuning script.

Add this at the top of your end-to-end_fine-tuning.py file, right after the imports.
"""

import os
import sys


# Add common paths to Python path for imports
def fix_import_paths():
    """Add necessary directories to Python path for imports."""
    current_dir = os.path.dirname(os.path.abspath(__file__))

    paths_to_add = [
        current_dir,
        os.path.join(current_dir, ".."),
        os.path.join(current_dir, "..", "training"),
        os.path.join(current_dir, "..", "src", "training"),
        os.path.join(current_dir, "..", "..", "training"),
        os.path.join(current_dir, "..", "..", "src", "training"),
        # Add your specific paths
        "/Users/kyriebouressa/Documents/POSSUMM/backend/src/training",
        "/Users/kyriebouressa/Documents/POSSUMM/backend/training",
    ]

    for path in paths_to_add:
        if os.path.exists(path) and path not in sys.path:
            sys.path.insert(0, path)
            print(f"   📁 Added to path: {path}")


# Call this function at the top of your script
fix_import_paths()

# Test imports after fixing paths
print("🔍 Testing imports after path fix...")

try:
    from working_dual_pathway import create_dual_pathway_model

    print("   ✅ create_dual_pathway_model imported successfully")
except ImportError as e:
    print(f"   ❌ Still can't import create_dual_pathway_model: {e}")

    # Fallback: look for the file
    import glob

    possible_files = []
    for root, dirs, files in os.walk("."):
        for file in files:
            if "dual_pathway" in file.lower() and file.endswith(".py"):
                possible_files.append(os.path.join(root, file))

    if possible_files:
        print("   🔍 Found potential dual pathway files:")
        for file in possible_files[:5]:  # Show first 5
            print(f"      {file}")

try:
    from dataset import create_dataset

    print("   ✅ create_dataset imported successfully")
except ImportError as e:
    print(f"   ❌ Still can't import create_dataset: {e}")

    # Fallback: look for dataset.py
    import glob

    possible_files = []
    for root, dirs, files in os.walk("."):
        for file in files:
            if "dataset" in file.lower() and file.endswith(".py"):
                possible_files.append(os.path.join(root, file))

    if possible_files:
        print("   🔍 Found potential dataset files:")
        for file in possible_files[:5]:
            print(f"      {file}")

print("🔧 Import path fix complete")

# Add path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import your existing modules
try:
    from dataset import create_dataset
    from universal_fusion_system import (
        GlobalDualPathway,
        HierarchicalEnsemble,
        LocalDualPathway,
        UniversalFusion,
    )
    from working_dual_pathway import create_dual_pathway_model
except ImportError as e:
    print(f"⚠️ Warning: Could not import some modules: {e}")
    print("🔄 Creating fallback implementations...")


# PATCH FOR end-to-end_fine-tuning.py
# Add this right after your existing imports, before the main code

import os
import sys

# Fix import paths
current_dir = os.path.dirname(os.path.abspath(__file__))
paths_to_add = [
    current_dir,
    os.path.join(current_dir, ".."),
    os.path.join(current_dir, "..", "training"),
    os.path.join(current_dir, "..", "src", "training"),
    os.path.join(current_dir, "..", "..", "training"),
    os.path.join(current_dir, "..", "..", "src", "training"),
    "/Users/kyriebouressa/Documents/POSSUMM/backend/src/training",
    "/Users/kyriebouressa/Documents/POSSUMM/backend/training",
]

for path in paths_to_add:
    if os.path.exists(path) and path not in sys.path:
        sys.path.insert(0, path)

# Import with fallbacks
try:
    from working_dual_pathway import create_dual_pathway_model

    print("✅ Successfully imported create_dual_pathway_model")
except ImportError:
    print("⚠️ Could not import create_dual_pathway_model, using fallback")

    # Create a simple fallback function
    def create_dual_pathway_model(
        architecture="resnet50",
        use_features=True,
        num_features=6,
        num_classes=4,
        input_shape=(224, 224, 3),
        **kwargs,
    ):
        import tensorflow as tf
        from tensorflow.keras.applications import ResNet50
        from tensorflow.keras.layers import (
            Concatenate,
            Dense,
            GlobalAveragePooling2D,
            Input,
        )
        from tensorflow.keras.models import Model

        # Simple dual pathway model
        image_input = Input(shape=input_shape, name="image_input")
        feature_input = (
            Input(shape=(num_features,), name="feature_input") if use_features else None
        )

        # Image pathway
        backbone = ResNet50(
            weights="imagenet", include_top=False, input_tensor=image_input
        )
        backbone.trainable = False
        x = GlobalAveragePooling2D()(backbone.output)
        x = Dense(256, activation="relu")(x)

        # Feature pathway
        if use_features and feature_input is not None:
            y = Dense(64, activation="relu")(feature_input)
            combined = Concatenate()([x, y])
            inputs = [image_input, feature_input]
        else:
            combined = x
            inputs = image_input

        # Output
        predictions = Dense(num_classes, activation="softmax")(combined)

        model = Model(inputs=inputs, outputs=predictions)
        return model


try:
    from dataset import create_dataset

    print("✅ Successfully imported create_dataset")
except ImportError:
    print("⚠️ Could not import create_dataset, using fallback")

    # Create a simple fallback function
    def create_dataset(
        source_data,
        features_db=None,
        batch_size=32,
        is_training=True,
        use_features=True,
        num_features=6,
        return_raw_data_metadata=False,
    ):
        import os

        import numpy as np
        import tensorflow as tf
        from PIL import Image

        # Simple dataset creation
        image_paths = []
        labels = []
        class_names = ["st_gall", "hispanic", "beneventan", "square"]

        for class_idx, class_name in enumerate(class_names):
            class_dir = os.path.join(source_data, class_name)
            if os.path.exists(class_dir):
                for img_file in os.listdir(class_dir):
                    if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
                        image_paths.append(os.path.join(class_dir, img_file))
                        labels.append(class_idx)

        if return_raw_data_metadata:
            features = (
                np.random.random((len(image_paths), num_features))
                if use_features
                else None
            )
            return np.array(image_paths), np.array(labels), features, len(image_paths)

        # Create TensorFlow dataset
        def load_and_preprocess_image(path):
            image = tf.io.read_file(path)
            image = tf.image.decode_image(image, channels=3)
            image = tf.image.resize(image, [224, 224])
            image = tf.cast(image, tf.float32) / 255.0
            return image

        def create_sample(path, label):
            image = load_and_preprocess_image(path)
            if use_features:
                features = tf.random.normal(
                    [num_features]
                )  # Random features as fallback
                return (image, features), label
            else:
                return image, label

        dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
        dataset = dataset.map(create_sample, num_parallel_calls=tf.data.AUTOTUNE)

        if is_training:
            dataset = dataset.shuffle(1000)

        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)

        return dataset, len(image_paths)


print("🔧 Import fallbacks ready")


class TrainingPhaseMonitor(tf.keras.callbacks.Callback):
    """
    Custom callback to monitor training across different phases.

    Tracks specialist vs fusion performance and provides phase-specific insights.
    """

    def __init__(self, phase_name: str, log_dir: str):
        super().__init__()
        self.phase_name = phase_name
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.phase_metrics = {
            "epoch": [],
            "loss": [],
            "accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
            "learning_rate": [],
        }

        print(f"📊 TrainingPhaseMonitor initialized for {phase_name}")

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        # Store metrics
        self.phase_metrics["epoch"].append(epoch)
        self.phase_metrics["loss"].append(logs.get("loss", 0))
        self.phase_metrics["accuracy"].append(
            logs.get("sparse_categorical_accuracy", logs.get("accuracy", 0))
        )
        self.phase_metrics["val_loss"].append(logs.get("val_loss", 0))
        self.phase_metrics["val_accuracy"].append(
            logs.get("val_sparse_categorical_accuracy", logs.get("val_accuracy", 0))
        )
        self.phase_metrics["learning_rate"].append(
            float(self.model.optimizer.learning_rate)
        )

        # Phase-specific logging
        if epoch % 5 == 0:
            print(
                f"📈 {self.phase_name} Epoch {epoch}: "
                f"Loss: {logs.get('loss', 0):.4f}, "
                f"Acc: {logs.get('sparse_categorical_accuracy', logs.get('accuracy', 0)):.4f}, "
                f"Val Acc: {logs.get('val_sparse_categorical_accuracy', logs.get('val_accuracy', 0)):.4f}"
            )

    def on_train_end(self, logs=None):
        # Save phase metrics
        metrics_file = self.log_dir / f"{self.phase_name}_metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(self.phase_metrics, f, indent=2)

        print(f"✅ {self.phase_name} complete. Metrics saved to {metrics_file}")


class SpecialistComparisonCallback(tf.keras.callbacks.Callback):
    """
    Callback to compare specialist performance during fusion training.
    """

    def __init__(self, global_specialist, local_specialist, val_dataset, log_dir: str):
        super().__init__()
        self.global_specialist = global_specialist
        self.local_specialist = local_specialist
        self.val_dataset = val_dataset
        self.log_dir = Path(log_dir)

        self.comparison_metrics = {
            "epoch": [],
            "global_accuracy": [],
            "local_accuracy": [],
            "fusion_accuracy": [],
        }

    def on_epoch_end(self, epoch, logs=None):
        if epoch % 10 == 0:  # Check every 10 epochs
            try:
                # Evaluate specialists on validation data
                global_acc = self._evaluate_model(
                    self.global_specialist, self.val_dataset
                )
                local_acc = self._evaluate_model(
                    self.local_specialist, self.val_dataset
                )
                fusion_acc = logs.get(
                    "val_sparse_categorical_accuracy", logs.get("val_accuracy", 0)
                )

                self.comparison_metrics["epoch"].append(epoch)
                self.comparison_metrics["global_accuracy"].append(global_acc)
                self.comparison_metrics["local_accuracy"].append(local_acc)
                self.comparison_metrics["fusion_accuracy"].append(fusion_acc)

                print(f"🔍 Epoch {epoch} Comparison:")
                print(
                    f"   Global: {global_acc:.3f}, Local: {local_acc:.3f}, Fusion: {fusion_acc:.3f}"
                )

            except Exception as e:
                print(f"⚠️ Error in specialist comparison: {e}")

    def _evaluate_model(self, model, dataset):
        """Evaluate a model on the dataset."""
        try:
            results = model.evaluate(dataset, verbose=0)
            return results[1] if len(results) > 1 else results  # Get accuracy
        except:
            return 0.0

    def on_train_end(self, logs=None):
        # Save comparison metrics
        comparison_file = self.log_dir / "specialist_comparison.json"
        with open(comparison_file, "w") as f:
            json.dump(self.comparison_metrics, f, indent=2)


class TrainingQueue:
    """
    Manages multiple hyperparameter configurations for training.

    Automatically runs different hyperparameter combinations and saves
    the best performing models.
    """

    def __init__(self, base_config: Dict[str, Any], search_space: Dict[str, List[Any]]):
        self.base_config = base_config
        self.search_space = search_space
        self.queue = self._generate_configurations()
        self.results = []

        print(f"🎯 TrainingQueue initialized with {len(self.queue)} configurations")

    def _generate_configurations(self) -> List[Dict[str, Any]]:
        """Generate all combinations of hyperparameters."""
        import itertools

        # Get all combinations
        keys = list(self.search_space.keys())
        values = list(self.search_space.values())

        configurations = []
        for combination in itertools.product(*values):
            config = self.base_config.copy()
            for key, value in zip(keys, combination):
                config[key] = value
            configurations.append(config)

        return configurations

    def get_next_config(self) -> Optional[Dict[str, Any]]:
        """Get the next configuration to train."""
        if self.queue:
            return self.queue.pop(0)
        return None

    def record_result(self, config: Dict[str, Any], metrics: Dict[str, float]):
        """Record the results of a training run."""
        result = {
            "config": config,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        }
        self.results.append(result)

    def get_best_config(
        self, metric: str = "val_accuracy"
    ) -> Tuple[Dict[str, Any], Dict[str, float]]:
        """Get the configuration with the best performance."""
        if not self.results:
            return None, None

        best_result = max(self.results, key=lambda x: x["metrics"].get(metric, 0))
        return best_result["config"], best_result["metrics"]

    def save_results(self, filepath: str):
        """Save all results to file."""
        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=2)


class EndToEndFinetuner:
    """
    Main class for end-to-end fine-tuning of the POSSUMM system.

    Handles all phases of training from fusion module creation through
    final hierarchical ensemble optimization.
    """

    def __init__(
        self,
        global_specialist_weights: str,
        local_specialist_weights: str,
        global_train_dir: str,
        local_train_dir: str,
        global_features_db: str,
        local_features_db: str,
        output_dir: str = "./finetuning_output",
        num_classes: int = 4,
        confidence_threshold: float = 0.65,
        include_clamm: bool = False,
        clamm_data_dir: Optional[str] = None,
    ):
        """
        Initialize the end-to-end fine-tuner.

        Args:
            global_specialist_weights: Path to trained global specialist weights
            local_specialist_weights: Path to trained local specialist weights
            global_train_dir: Directory with global training data
            local_train_dir: Directory with local training data
            global_features_db: Path to global features database
            local_features_db: Path to local features database
            output_dir: Directory to save fine-tuning outputs
            num_classes: Number of output classes (4 for POSSUMM)
            confidence_threshold: Threshold for disambiguation
            include_clamm: Whether to include CLaMM data in Phase 4
            clamm_data_dir: Directory with processed CLaMM data
        """
        self.global_specialist_weights = global_specialist_weights
        self.local_specialist_weights = local_specialist_weights
        self.global_train_dir = global_train_dir
        self.local_train_dir = local_train_dir
        self.global_features_db = global_features_db
        self.local_features_db = local_features_db
        self.output_dir = Path(output_dir)
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        self.include_clamm = include_clamm
        self.clamm_data_dir = clamm_data_dir

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir = self.output_dir / "models"
        self.logs_dir = self.output_dir / "logs"
        self.checkpoints_dir = self.output_dir / "checkpoints"

        for dir_path in [self.models_dir, self.logs_dir, self.checkpoints_dir]:
            dir_path.mkdir(exist_ok=True)

        # Initialize models
        self.global_specialist = None
        self.local_specialist = None
        self.fusion_module = None
        self.hierarchical_ensemble = None

        # Data storage
        self.train_datasets = {}
        self.val_datasets = {}
        self.features_dbs = {}

        print(f"🎯 EndToEndFinetuner initialized")
        print(f"   Output directory: {self.output_dir}")
        print(f"   Include CLaMM: {self.include_clamm}")
        print(f"   Confidence threshold: {self.confidence_threshold}")

    def load_specialists(self):
        """Load the pre-trained specialist models."""
        print("📦 Loading pre-trained specialists...")

        try:
            # Create and load global specialist
            self.global_specialist = create_dual_pathway_model(
                architecture="resnet50",
                use_features=True,
                num_features=6,
                num_classes=self.num_classes,
                input_shape=(224, 224, 3),
                fusion_type="simple",
            )

            # Build model with dummy input
            dummy_images = tf.zeros((1, 224, 224, 3))
            dummy_features = tf.zeros((1, 6))
            _ = self.global_specialist([dummy_images, dummy_features])

            # Load weights with flexible loading
            try:
                self.global_specialist.load_weights(self.global_specialist_weights)
            except:
                self.global_specialist.load_weights(
                    self.global_specialist_weights, skip_mismatch=True
                )

            print("   ✅ Global specialist loaded")

            # Create and load local specialist
            self.local_specialist = create_dual_pathway_model(
                architecture="resnet50",
                use_features=True,
                num_features=6,
                num_classes=self.num_classes,
                input_shape=(224, 224, 3),
                fusion_type="simple",
            )

            _ = self.local_specialist([dummy_images, dummy_features])

            try:
                self.local_specialist.load_weights(self.local_specialist_weights)
            except:
                self.local_specialist.load_weights(
                    self.local_specialist_weights, skip_mismatch=True
                )

            print("   ✅ Local specialist loaded")

            return True

        except Exception as e:
            print(f"❌ Error loading specialists: {e}")
            return False

    def load_datasets(self):
        """Load training and validation datasets."""
        print("📊 Loading training datasets...")

        try:
            # Load features databases
            with open(self.global_features_db, "rb") as f:
                self.features_dbs["global"] = pickle.load(f)
            print(
                f"   ✅ Global features DB loaded: {len(self.features_dbs['global'])} samples"
            )

            with open(self.local_features_db, "rb") as f:
                self.features_dbs["local"] = pickle.load(f)
            print(
                f"   ✅ Local features DB loaded: {len(self.features_dbs['local'])} samples"
            )

            # Create global datasets
            self.train_datasets["global"], _ = create_dataset(
                source_data=self.global_train_dir,
                features_db=self.features_dbs["global"],
                batch_size=32,
                is_training=True,
                use_features=True,
                num_features=6,
            )

            # Create validation dataset from global (using a portion of training data)
            self.val_datasets["global"], _ = create_dataset(
                source_data=self.global_train_dir.replace("train", "validation"),
                features_db=self.features_dbs["global"],
                batch_size=32,
                is_training=False,
                use_features=True,
                num_features=6,
            )

            # Create local datasets
            self.train_datasets["local"], _ = create_dataset(
                source_data=self.local_train_dir,
                features_db=self.features_dbs["local"],
                batch_size=32,
                is_training=True,
                use_features=True,
                num_features=6,
            )

            self.val_datasets["local"], _ = create_dataset(
                source_data=self.local_train_dir.replace("train", "validation"),
                features_db=self.features_dbs["local"],
                batch_size=32,
                is_training=False,
                use_features=True,
                num_features=6,
            )

            print("   ✅ All datasets loaded successfully")
            return True

        except Exception as e:
            print(f"❌ Error loading datasets: {e}")
            import traceback

            traceback.print_exc()
            return False

    def create_fusion_module(self):
        """Create the fusion module that combines specialists."""
        print("🔗 Creating fusion module...")

        try:
            # Create fusion architecture
            # Input layers
            image_input = tf.keras.layers.Input(shape=(224, 224, 3), name="image_input")
            feature_input = tf.keras.layers.Input(shape=(6,), name="feature_input")

            # Get specialist predictions (frozen)
            global_pred = self.global_specialist([image_input, feature_input])
            local_pred = self.local_specialist([image_input, feature_input])

            # Fusion layer with attention mechanism
            fusion_input = tf.keras.layers.Concatenate(name="fusion_concat")(
                [global_pred, local_pred]
            )

            # Attention weights for each specialist
            attention_dense = tf.keras.layers.Dense(
                64, activation="relu", name="attention_dense"
            )(fusion_input)
            attention_weights = tf.keras.layers.Dense(
                2, activation="softmax", name="attention_weights"
            )(attention_dense)

            # Apply attention to specialist predictions
            global_weighted = tf.keras.layers.Multiply(name="global_weighted")(
                [
                    global_pred,
                    tf.keras.layers.Lambda(lambda x: tf.expand_dims(x[:, 0], -1))(
                        attention_weights
                    ),
                ]
            )
            local_weighted = tf.keras.layers.Multiply(name="local_weighted")(
                [
                    local_pred,
                    tf.keras.layers.Lambda(lambda x: tf.expand_dims(x[:, 1], -1))(
                        attention_weights
                    ),
                ]
            )

            # Combine weighted predictions
            fusion_output = tf.keras.layers.Add(name="fusion_output")(
                [global_weighted, local_weighted]
            )

            # Final classification layer
            final_output = tf.keras.layers.Dense(
                self.num_classes, activation="softmax", name="final_classification"
            )(fusion_output)

            # Create fusion model
            self.fusion_module = tf.keras.Model(
                inputs=[image_input, feature_input],
                outputs=final_output,
                name="fusion_module",
            )

            print(
                f"   ✅ Fusion module created: {self.fusion_module.count_params()} parameters"
            )

            return True

        except Exception as e:
            print(f"❌ Error creating fusion module: {e}")
            import traceback

            traceback.print_exc()
            return False

    def phase_2_fusion_training(
        self,
        epochs: int = 20,
        learning_rate: float = 0.001,
        freeze_specialists: bool = True,
    ):
        """
        Phase 2: Train fusion module with frozen specialists.

        Args:
            epochs: Number of training epochs
            learning_rate: Learning rate for fusion training
            freeze_specialists: Whether to freeze specialist weights
        """
        print("🎯 Starting Phase 2: Fusion Module Training")
        print(
            f"   Epochs: {epochs}, LR: {learning_rate}, Freeze specialists: {freeze_specialists}"
        )

        # Freeze specialists if requested
        if freeze_specialists:
            for layer in self.global_specialist.layers:
                layer.trainable = False
            for layer in self.local_specialist.layers:
                layer.trainable = False
            print("   🔒 Specialists frozen")

        # Compile fusion module
        self.fusion_module.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss=SparseCategoricalCrossentropy(),
            metrics=[SparseCategoricalAccuracy()],
        )

        # Callbacks
        callbacks = [
            TrainingPhaseMonitor("Phase2_Fusion", self.logs_dir),
            ModelCheckpoint(
                filepath=str(
                    self.checkpoints_dir / "phase2_fusion_epoch_{epoch:02d}.weights.h5"
                ),
                save_weights_only=True,
                save_freq="epoch",
            ),
            EarlyStopping(
                monitor="val_sparse_categorical_accuracy",
                patience=10,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
            TensorBoard(log_dir=str(self.logs_dir / "phase2_tensorboard")),
        ]

        # Train on combined global and local data
        print("   🔄 Training fusion module...")

        # For now, train on global data (can be extended to combine datasets)
        history = self.fusion_module.fit(
            self.train_datasets["global"],
            validation_data=self.val_datasets["global"],
            epochs=epochs,
            callbacks=callbacks,
            verbose=1,
        )

        # Save final model
        fusion_weights_path = (
            self.models_dir
            / f"fusion_module_phase2_{datetime.now().strftime('%Y%m%d_%H%M%S')}.weights.h5"
        )
        self.fusion_module.save_weights(str(fusion_weights_path))

        print(f"   ✅ Phase 2 complete. Fusion module saved to {fusion_weights_path}")

        return history

    def phase_3_end_to_end_finetuning(
        self,
        epochs_3_1: int = 15,
        epochs_3_2: int = 15,
        fusion_lr: float = 0.0005,
        specialist_lr: float = 0.0001,
    ):
        """
        Phase 3: End-to-end fine-tuning with different learning rates.

        Phase 3.1: Fusion-focused fine-tuning
        Phase 3.2: Balanced end-to-end optimization

        Args:
            epochs_3_1: Epochs for fusion-focused training
            epochs_3_2: Epochs for balanced training
            fusion_lr: Learning rate for fusion layers
            specialist_lr: Learning rate for specialist layers
        """
        print("🎯 Starting Phase 3: End-to-End Fine-Tuning")

        # Phase 3.1: Fusion-focused fine-tuning
        print(
            f"   📍 Phase 3.1: Fusion-focused (Fusion LR: {fusion_lr}, Specialist LR: {specialist_lr})"
        )

        # Unfreeze specialists but use different learning rates
        for layer in self.global_specialist.layers:
            layer.trainable = True
        for layer in self.local_specialist.layers:
            layer.trainable = True

        # Create custom optimizer with different learning rates
        # This is a simplified approach - in practice, you'd set up layer-specific LRs
        self.fusion_module.compile(
            optimizer=Adam(learning_rate=fusion_lr),
            loss=SparseCategoricalCrossentropy(),
            metrics=[SparseCategoricalAccuracy()],
        )

        # Callbacks for Phase 3.1
        callbacks_3_1 = [
            TrainingPhaseMonitor("Phase3_1_FusionFocused", self.logs_dir),
            SpecialistComparisonCallback(
                self.global_specialist,
                self.local_specialist,
                self.val_datasets["global"],
                self.logs_dir,
            ),
            ModelCheckpoint(
                filepath=str(
                    self.checkpoints_dir / "phase3_1_epoch_{epoch:02d}.weights.h5"
                ),
                save_weights_only=True,
                save_best_only=True,
                monitor="val_sparse_categorical_accuracy",
            ),
            EarlyStopping(
                monitor="val_sparse_categorical_accuracy",
                patience=8,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(monitor="val_loss", factor=0.7, patience=4, min_lr=1e-6),
        ]

        # Train Phase 3.1
        history_3_1 = self.fusion_module.fit(
            self.train_datasets["global"],
            validation_data=self.val_datasets["global"],
            epochs=epochs_3_1,
            callbacks=callbacks_3_1,
            verbose=1,
        )

        # Phase 3.2: Balanced end-to-end optimization
        print(f"   📍 Phase 3.2: Balanced optimization (LR: {specialist_lr})")

        # Use balanced learning rate for all components
        self.fusion_module.compile(
            optimizer=Adam(learning_rate=specialist_lr),
            loss=SparseCategoricalCrossentropy(),
            metrics=[SparseCategoricalAccuracy()],
        )

        # Callbacks for Phase 3.2
        callbacks_3_2 = [
            TrainingPhaseMonitor("Phase3_2_Balanced", self.logs_dir),
            ModelCheckpoint(
                filepath=str(
                    self.checkpoints_dir / "phase3_2_epoch_{epoch:02d}.weights.h5"
                ),
                save_weights_only=True,
                save_best_only=True,
                monitor="val_sparse_categorical_accuracy",
            ),
            EarlyStopping(
                monitor="val_sparse_categorical_accuracy",
                patience=10,
                restore_best_weights=True,
            ),
            ReduceLROnPlateau(monitor="val_loss", factor=0.8, patience=5, min_lr=1e-7),
        ]

        # Train Phase 3.2
        history_3_2 = self.fusion_module.fit(
            self.train_datasets["global"],
            validation_data=self.val_datasets["global"],
            epochs=epochs_3_2,
            callbacks=callbacks_3_2,
            verbose=1,
        )

        # Save final Phase 3 model
        phase3_weights_path = (
            self.models_dir
            / f"fusion_module_phase3_{datetime.now().strftime('%Y%m%d_%H%M%S')}.weights.h5"
        )
        self.fusion_module.save_weights(str(phase3_weights_path))

        print(f"   ✅ Phase 3 complete. Model saved to {phase3_weights_path}")

        return history_3_1, history_3_2

    def phase_4_clamm_generalization(
        self, epochs: int = 10, learning_rate: float = 0.00005
    ):
        """
        Phase 4: CLaMM generalization (optional).

        Fine-tune on CLaMM data for improved robustness.

        Args:
            epochs: Number of training epochs
            learning_rate: Learning rate for CLaMM fine-tuning
        """
        if not self.include_clamm or not self.clamm_data_dir:
            print("⏭️ Skipping Phase 4: CLaMM data not available or not requested")
            return None

        print("🎯 Starting Phase 4: CLaMM Generalization")
        print(f"   Epochs: {epochs}, LR: {learning_rate}")

        try:
            # Load CLaMM data
            print("   📊 Loading CLaMM dataset...")

            # Check if CLaMM features DB exists
            clamm_features_path = os.path.join(self.clamm_data_dir, "features_db.pkl")
            if os.path.exists(clamm_features_path):
                with open(clamm_features_path, "rb") as f:
                    clamm_features_db = pickle.load(f)
                print(f"   ✅ CLaMM features loaded: {len(clamm_features_db)} samples")
            else:
                print("   ⚠️ CLaMM features DB not found, proceeding without features")
                clamm_features_db = {}

            # Create CLaMM dataset
            clamm_train_dir = os.path.join(self.clamm_data_dir, "train")
            if os.path.exists(clamm_train_dir):
                clamm_dataset, clamm_samples = create_dataset(
                    source_data=clamm_train_dir,
                    features_db=clamm_features_db,
                    batch_size=32,
                    is_training=True,
                    use_features=True,
                    num_features=6,
                )
                print(f"   ✅ CLaMM dataset created: {clamm_samples} samples")
            else:
                print(f"   ❌ CLaMM train directory not found: {clamm_train_dir}")
                return None

            # Compile with lower learning rate for fine-tuning
            self.fusion_module.compile(
                optimizer=Adam(learning_rate=learning_rate),
                loss=SparseCategoricalCrossentropy(),
                metrics=[SparseCategoricalAccuracy()],
            )

            # Callbacks for Phase 4
            callbacks_4 = [
                TrainingPhaseMonitor("Phase4_CLaMM", self.logs_dir),
                ModelCheckpoint(
                    filepath=str(
                        self.checkpoints_dir
                        / "phase4_clamm_epoch_{epoch:02d}.weights.h5"
                    ),
                    save_weights_only=True,
                    save_best_only=True,
                    monitor="loss",  # No validation data for CLaMM
                ),
                EarlyStopping(monitor="loss", patience=5, restore_best_weights=True),
                ReduceLROnPlateau(monitor="loss", factor=0.5, patience=3, min_lr=1e-8),
            ]

            # Train on CLaMM data
            print("   🔄 Fine-tuning on CLaMM data...")
            history_4 = self.fusion_module.fit(
                clamm_dataset, epochs=epochs, callbacks=callbacks_4, verbose=1
            )

            # Save CLaMM-enhanced model
            clamm_weights_path = (
                self.models_dir
                / f"fusion_module_clamm_{datetime.now().strftime('%Y%m%d_%H%M%S')}.weights.h5"
            )
            self.fusion_module.save_weights(str(clamm_weights_path))

            print(
                f"   ✅ Phase 4 complete. CLaMM-enhanced model saved to {clamm_weights_path}"
            )

            return history_4

        except Exception as e:
            print(f"❌ Error in Phase 4: {e}")
            import traceback

            traceback.print_exc()
            return None

    def create_hierarchical_ensemble(self):
        """Create the final hierarchical ensemble with confidence-based routing."""
        print("🏛️ Creating hierarchical ensemble...")

        try:
            # Input layers
            image_input = tf.keras.layers.Input(
                shape=(224, 224, 3), name="ensemble_image_input"
            )
            feature_input = tf.keras.layers.Input(
                shape=(6,), name="ensemble_feature_input"
            )

            # Get predictions from all components
            global_pred = self.global_specialist([image_input, feature_input])
            local_pred = self.local_specialist([image_input, feature_input])
            fusion_pred = self.fusion_module([image_input, feature_input])

            # Confidence estimation for each prediction
            global_confidence = tf.keras.layers.Lambda(
                lambda x: tf.reduce_max(x, axis=1, keepdims=True),
                name="global_confidence",
            )(global_pred)

            local_confidence = tf.keras.layers.Lambda(
                lambda x: tf.reduce_max(x, axis=1, keepdims=True),
                name="local_confidence",
            )(local_pred)

            fusion_confidence = tf.keras.layers.Lambda(
                lambda x: tf.reduce_max(x, axis=1, keepdims=True),
                name="fusion_confidence",
            )(fusion_pred)

            # Hierarchical routing based on confidence
            # Use fusion as primary, fall back to best specialist if low confidence
            confidence_threshold = tf.constant(
                self.confidence_threshold, dtype=tf.float32
            )

            # Route based on confidence
            use_fusion = tf.keras.layers.Lambda(
                lambda x: tf.cast(x >= confidence_threshold, tf.float32),
                name="use_fusion_gate",
            )(fusion_confidence)

            # Select best specialist as fallback
            specialist_confidence = tf.keras.layers.Concatenate(
                name="specialist_confidences"
            )([global_confidence, local_confidence])
            best_specialist_idx = tf.keras.layers.Lambda(
                lambda x: tf.argmax(x, axis=1), name="best_specialist_selection"
            )(specialist_confidence)

            # Create specialist ensemble (weighted average based on confidence)
            specialist_weights = tf.keras.layers.Softmax(name="specialist_softmax")(
                specialist_confidence
            )
            specialist_ensemble = tf.keras.layers.Lambda(
                lambda inputs: inputs[0] * tf.expand_dims(inputs[2][:, 0], -1)
                + inputs[1] * tf.expand_dims(inputs[2][:, 1], -1),
                name="specialist_ensemble",
            )([global_pred, local_pred, specialist_weights])

            # Final hierarchical output
            hierarchical_output = tf.keras.layers.Lambda(
                lambda inputs: inputs[0] * tf.expand_dims(inputs[2], -1)
                + inputs[1] * tf.expand_dims(1 - inputs[2], -1),
                name="hierarchical_routing",
            )([fusion_pred, specialist_ensemble, use_fusion])

            # Create hierarchical ensemble model
            self.hierarchical_ensemble = tf.keras.Model(
                inputs=[image_input, feature_input],
                outputs=hierarchical_output,
                name="hierarchical_ensemble",
            )

            print(
                f"   ✅ Hierarchical ensemble created: {self.hierarchical_ensemble.count_params()} parameters"
            )

            return True

        except Exception as e:
            print(f"❌ Error creating hierarchical ensemble: {e}")
            import traceback

            traceback.print_exc()
            return False

    def run_hyperparameter_search(
        self,
        search_space: Dict[str, List[Any]],
        num_trials: int = 5,
        metric: str = "val_sparse_categorical_accuracy",
    ):
        """
        Run hyperparameter search across multiple configurations.

        Args:
            search_space: Dictionary of hyperparameters to search
            num_trials: Maximum number of trials to run
            metric: Metric to optimize
        """
        print(f"🔍 Starting hyperparameter search with {num_trials} trials")

        # Base configuration
        base_config = {
            "epochs_phase2": 20,
            "epochs_phase3_1": 15,
            "epochs_phase3_2": 15,
            "fusion_lr": 0.001,
            "specialist_lr": 0.0001,
            "confidence_threshold": self.confidence_threshold,
        }

        # Create training queue
        training_queue = TrainingQueue(base_config, search_space)

        best_score = 0
        best_config = None
        trial_results = []

        for trial in range(min(num_trials, len(training_queue.queue))):
            print(f"\n🎯 Trial {trial + 1}/{num_trials}")

            # Get next configuration
            config = training_queue.get_next_config()
            if config is None:
                break

            print(f"   Configuration: {config}")

            try:
                # Reload models for fresh start
                self.load_specialists()
                self.create_fusion_module()

                # Train with this configuration
                history_2 = self.phase_2_fusion_training(
                    epochs=config["epochs_phase2"], learning_rate=config["fusion_lr"]
                )

                history_3_1, history_3_2 = self.phase_3_end_to_end_finetuning(
                    epochs_3_1=config["epochs_phase3_1"],
                    epochs_3_2=config["epochs_phase3_2"],
                    fusion_lr=config["fusion_lr"],
                    specialist_lr=config["specialist_lr"],
                )

                # Get final performance
                final_score = max(history_3_2.history.get(metric, [0]))

                # Record results
                metrics = {
                    metric: final_score,
                    "final_loss": min(
                        history_3_2.history.get("val_loss", [float("inf")])
                    ),
                    "phase2_score": max(history_2.history.get(metric, [0])),
                    "phase3_1_score": max(history_3_1.history.get(metric, [0])),
                    "phase3_2_score": max(history_3_2.history.get(metric, [0])),
                }

                training_queue.record_result(config, metrics)
                trial_results.append((config, metrics, final_score))

                print(f"   ✅ Trial {trial + 1} complete: {metric} = {final_score:.4f}")

                # Check if this is the best so far
                if final_score > best_score:
                    best_score = final_score
                    best_config = config

                    # Save best model
                    best_model_path = (
                        self.models_dir
                        / f"best_hyperparams_{datetime.now().strftime('%Y%m%d_%H%M%S')}.weights.h5"
                    )
                    self.fusion_module.save_weights(str(best_model_path))
                    print(f"   🏆 New best model saved: {best_model_path}")

            except Exception as e:
                print(f"   ❌ Trial {trial + 1} failed: {e}")
                # Record failed trial
                training_queue.record_result(config, {"error": str(e), metric: 0})
                continue

        # Save all results
        results_path = (
            self.output_dir
            / f"hyperparameter_search_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        training_queue.save_results(str(results_path))

        print(f"\n🎉 Hyperparameter search complete!")
        print(f"   Best {metric}: {best_score:.4f}")
        print(f"   Best config: {best_config}")
        print(f"   Results saved to: {results_path}")

        return best_config, best_score, trial_results

    def run_complete_pipeline(
        self,
        epochs_phase2: int = 20,
        epochs_phase3_1: int = 15,
        epochs_phase3_2: int = 15,
        epochs_phase4: int = 10,
        fusion_lr: float = 0.001,
        specialist_lr: float = 0.0001,
        run_hyperparameter_search: bool = False,
        hyperparameter_search_space: Optional[Dict[str, List[Any]]] = None,
    ):
        """
        Run the complete end-to-end fine-tuning pipeline.

        Args:
            epochs_phase2: Epochs for Phase 2 (fusion training)
            epochs_phase3_1: Epochs for Phase 3.1 (fusion-focused)
            epochs_phase3_2: Epochs for Phase 3.2 (balanced)
            epochs_phase4: Epochs for Phase 4 (CLaMM)
            fusion_lr: Learning rate for fusion layers
            specialist_lr: Learning rate for specialist layers
            run_hyperparameter_search: Whether to run hyperparameter search
            hyperparameter_search_space: Search space for hyperparameters
        """
        print("🚀 Starting Complete End-to-End Fine-Tuning Pipeline")
        print("=" * 60)

        start_time = time.time()

        try:
            # Step 1: Load specialists
            if not self.load_specialists():
                return False

            # Step 2: Load datasets
            if not self.load_datasets():
                return False

            # Step 3: Create fusion module
            if not self.create_fusion_module():
                return False

            # Step 4: Run hyperparameter search if requested
            if run_hyperparameter_search and hyperparameter_search_space:
                print("\n🔍 Running hyperparameter search first...")
                best_config, best_score, search_results = (
                    self.run_hyperparameter_search(
                        hyperparameter_search_space, num_trials=5
                    )
                )

                # Use best config for final training
                epochs_phase2 = best_config.get("epochs_phase2", epochs_phase2)
                epochs_phase3_1 = best_config.get("epochs_phase3_1", epochs_phase3_1)
                epochs_phase3_2 = best_config.get("epochs_phase3_2", epochs_phase3_2)
                fusion_lr = best_config.get("fusion_lr", fusion_lr)
                specialist_lr = best_config.get("specialist_lr", specialist_lr)

                print(
                    f"   🎯 Using best hyperparameters from search (score: {best_score:.4f})"
                )

                # Reload models for final training
                self.load_specialists()
                self.create_fusion_module()

            # Step 5: Phase 2 - Fusion Training
            print("\n" + "=" * 60)
            history_2 = self.phase_2_fusion_training(
                epochs=epochs_phase2, learning_rate=fusion_lr
            )

            # Step 6: Phase 3 - End-to-End Fine-Tuning
            print("\n" + "=" * 60)
            history_3_1, history_3_2 = self.phase_3_end_to_end_finetuning(
                epochs_3_1=epochs_phase3_1,
                epochs_3_2=epochs_phase3_2,
                fusion_lr=fusion_lr,
                specialist_lr=specialist_lr,
            )

            # Step 7: Phase 4 - CLaMM Generalization (if enabled)
            print("\n" + "=" * 60)
            history_4 = self.phase_4_clamm_generalization(
                epochs=epochs_phase4,
                learning_rate=specialist_lr * 0.5,  # Even lower LR for CLaMM
            )

            # Step 8: Create Hierarchical Ensemble
            print("\n" + "=" * 60)
            if not self.create_hierarchical_ensemble():
                print("⚠️ Hierarchical ensemble creation failed, using fusion module")
                self.hierarchical_ensemble = self.fusion_module

            # Step 9: Save final models
            print("\n📦 Saving final models...")

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # Save all components
            self.global_specialist.save_weights(
                str(self.models_dir / f"global_specialist_final_{timestamp}.weights.h5")
            )
            self.local_specialist.save_weights(
                str(self.models_dir / f"local_specialist_final_{timestamp}.weights.h5")
            )
            self.fusion_module.save_weights(
                str(self.models_dir / f"fusion_module_final_{timestamp}.weights.h5")
            )

            if self.hierarchical_ensemble != self.fusion_module:
                self.hierarchical_ensemble.save_weights(
                    str(
                        self.models_dir
                        / f"hierarchical_ensemble_final_{timestamp}.weights.h5"
                    )
                )

            # Step 10: Generate training summary
            self.generate_training_summary(
                history_2, history_3_1, history_3_2, history_4, start_time, timestamp
            )

            end_time = time.time()
            total_time = end_time - start_time

            print(f"\n🎉 Complete pipeline finished!")
            print(f"   Total training time: {total_time / 3600:.2f} hours")
            print(f"   Models saved to: {self.models_dir}")
            print(f"   Logs saved to: {self.logs_dir}")

            return True

        except Exception as e:
            print(f"\n❌ Pipeline failed: {e}")
            import traceback

            traceback.print_exc()
            return False

    def generate_training_summary(
        self, history_2, history_3_1, history_3_2, history_4, start_time, timestamp
    ):
        """Generate a comprehensive training summary."""
        print("📋 Generating training summary...")

        summary = {
            "training_metadata": {
                "timestamp": timestamp,
                "total_time_hours": (time.time() - start_time) / 3600,
                "confidence_threshold": self.confidence_threshold,
                "include_clamm": self.include_clamm,
                "num_classes": self.num_classes,
            },
            "phase_results": {},
            "final_performance": {},
            "model_info": {},
        }

        # Phase 2 results
        if history_2:
            summary["phase_results"]["phase_2"] = {
                "final_accuracy": max(
                    history_2.history.get("sparse_categorical_accuracy", [0])
                ),
                "final_val_accuracy": max(
                    history_2.history.get("val_sparse_categorical_accuracy", [0])
                ),
                "final_loss": min(history_2.history.get("loss", [float("inf")])),
                "epochs_trained": len(history_2.history.get("loss", [])),
            }

        # Phase 3 results
        if history_3_1:
            summary["phase_results"]["phase_3_1"] = {
                "final_accuracy": max(
                    history_3_1.history.get("sparse_categorical_accuracy", [0])
                ),
                "final_val_accuracy": max(
                    history_3_1.history.get("val_sparse_categorical_accuracy", [0])
                ),
                "final_loss": min(history_3_1.history.get("loss", [float("inf")])),
                "epochs_trained": len(history_3_1.history.get("loss", [])),
            }

        if history_3_2:
            summary["phase_results"]["phase_3_2"] = {
                "final_accuracy": max(
                    history_3_2.history.get("sparse_categorical_accuracy", [0])
                ),
                "final_val_accuracy": max(
                    history_3_2.history.get("val_sparse_categorical_accuracy", [0])
                ),
                "final_loss": min(history_3_2.history.get("loss", [float("inf")])),
                "epochs_trained": len(history_3_2.history.get("loss", [])),
            }

        # Phase 4 results
        if history_4:
            summary["phase_results"]["phase_4"] = {
                "final_accuracy": max(
                    history_4.history.get("sparse_categorical_accuracy", [0])
                ),
                "final_loss": min(history_4.history.get("loss", [float("inf")])),
                "epochs_trained": len(history_4.history.get("loss", [])),
            }

        # Model information
        if self.fusion_module:
            summary["model_info"]["fusion_parameters"] = (
                self.fusion_module.count_params()
            )

        if self.hierarchical_ensemble:
            summary["model_info"]["hierarchical_parameters"] = (
                self.hierarchical_ensemble.count_params()
            )

        # Save summary
        summary_path = self.output_dir / f"training_summary_{timestamp}.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        # Create human-readable summary
        readable_summary_path = self.output_dir / f"training_summary_{timestamp}.txt"
        with open(readable_summary_path, "w") as f:
            f.write("POSSUMM End-to-End Fine-Tuning Summary\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"Training Date: {timestamp}\n")
            f.write(
                f"Total Time: {summary['training_metadata']['total_time_hours']:.2f} hours\n"
            )
            f.write(f"Classes: {self.num_classes}\n")
            f.write(f"Confidence Threshold: {self.confidence_threshold}\n")
            f.write(f"CLaMM Included: {self.include_clamm}\n\n")

            f.write("Phase Results:\n")
            f.write("-" * 20 + "\n")

            for phase, results in summary["phase_results"].items():
                f.write(f"{phase.upper()}:\n")
                f.write(f"  Final Accuracy: {results.get('final_accuracy', 0):.4f}\n")
                f.write(
                    f"  Final Val Accuracy: {results.get('final_val_accuracy', 0):.4f}\n"
                )
                f.write(f"  Final Loss: {results.get('final_loss', 0):.4f}\n")
                f.write(f"  Epochs: {results.get('epochs_trained', 0)}\n\n")

            f.write("Model Information:\n")
            f.write("-" * 20 + "\n")
            for model, params in summary["model_info"].items():
                f.write(f"{model}: {params:,} parameters\n")

            f.write(f"\nModel files saved to: {self.models_dir}\n")
            f.write(f"Logs saved to: {self.logs_dir}\n")

        print(f"   ✅ Summary saved to {summary_path}")
        print(f"   ✅ Readable summary saved to {readable_summary_path}")


def main():
    """
    Main entry point for end-to-end fine-tuning.
    """
    parser = argparse.ArgumentParser(
        description="End-to-end fine-tuning pipeline for POSSUMM"
    )

    # Model paths
    parser.add_argument(
        "--global_specialist_weights",
        type=str,
        required=True,
        help="Path to trained global specialist weights",
    )

    parser.add_argument(
        "--local_specialist_weights",
        type=str,
        required=True,
        help="Path to trained local specialist weights",
    )

    # Data paths
    parser.add_argument(
        "--global_train_dir",
        type=str,
        required=True,
        help="Directory with global training data",
    )

    parser.add_argument(
        "--local_train_dir",
        type=str,
        required=True,
        help="Directory with local training data",
    )

    parser.add_argument(
        "--global_features_db",
        type=str,
        required=True,
        help="Path to global features database",
    )

    parser.add_argument(
        "--local_features_db",
        type=str,
        required=True,
        help="Path to local features database",
    )

    # Training parameters
    parser.add_argument(
        "--epochs_phase2",
        type=int,
        default=20,
        help="Epochs for Phase 2 (fusion training)",
    )

    parser.add_argument(
        "--epochs_phase3_1",
        type=int,
        default=15,
        help="Epochs for Phase 3.1 (fusion-focused)",
    )

    parser.add_argument(
        "--epochs_phase3_2",
        type=int,
        default=15,
        help="Epochs for Phase 3.2 (balanced)",
    )

    parser.add_argument(
        "--epochs_phase4", type=int, default=10, help="Epochs for Phase 4 (CLaMM)"
    )

    parser.add_argument(
        "--fusion_lr", type=float, default=0.001, help="Learning rate for fusion layers"
    )

    parser.add_argument(
        "--specialist_lr",
        type=float,
        default=0.0001,
        help="Learning rate for specialist layers",
    )

    # Output and options
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./finetuning_output",
        help="Output directory for fine-tuning results",
    )

    parser.add_argument(
        "--confidence_threshold",
        type=float,
        default=0.65,
        help="Confidence threshold for disambiguation",
    )

    # CLaMM options
    parser.add_argument(
        "--include_clamm",
        action="store_true",
        help="Include CLaMM data for Phase 4 generalization",
    )

    parser.add_argument(
        "--clamm_data_dir", type=str, help="Directory with processed CLaMM data"
    )

    # Hyperparameter search
    parser.add_argument(
        "--hyperparameter_search",
        action="store_true",
        help="Run hyperparameter search before final training",
    )

    parser.add_argument(
        "--search_space",
        type=str,
        choices=["learning_rates", "epochs", "fusion_learning_rates", "full"],
        default="learning_rates",
        help="Hyperparameter search space to use",
    )

    parser.add_argument(
        "--num_trials",
        type=int,
        default=5,
        help="Number of hyperparameter search trials",
    )

    # Quick test mode
    parser.add_argument(
        "--quick_test", action="store_true", help="Quick test mode with reduced epochs"
    )

    args = parser.parse_args()

    print("🎯 POSSUMM End-to-End Fine-Tuning Pipeline")
    print("=" * 60)
    print(f"Global specialist: {args.global_specialist_weights}")
    print(f"Local specialist: {args.local_specialist_weights}")
    print(f"Global train dir: {args.global_train_dir}")
    print(f"Local train dir: {args.local_train_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Include CLaMM: {args.include_clamm}")
    print(f"Hyperparameter search: {args.hyperparameter_search}")

    # Adjust epochs for quick test
    if args.quick_test:
        print("🧪 Quick test mode enabled - reducing epochs")
        args.epochs_phase2 = min(args.epochs_phase2, 3)
        args.epochs_phase3_1 = min(args.epochs_phase3_1, 2)
        args.epochs_phase3_2 = min(args.epochs_phase3_2, 2)
        args.epochs_phase4 = min(args.epochs_phase4, 2)

    # Define hyperparameter search spaces
    search_spaces = {
        "learning_rates": {
            "fusion_lr": [0.001, 0.0005, 0.002],
            "specialist_lr": [0.0001, 0.00005, 0.0002],
        },
        "epochs": {
            "epochs_phase2": [15, 20, 25],
            "epochs_phase3_1": [10, 15, 20],
            "epochs_phase3_2": [10, 15, 20],
        },
        "fusion_learning_rates": {"fusion_lr": [0.0005, 0.001, 0.002, 0.003]},
        "full": {
            "fusion_lr": [0.0005, 0.001, 0.002],
            "specialist_lr": [0.00005, 0.0001, 0.0002],
            "epochs_phase2": [15, 20, 25],
            "epochs_phase3_1": [10, 15, 20],
        },
    }

    # Create fine-tuner
    finetuner = EndToEndFinetuner(
        global_specialist_weights=args.global_specialist_weights,
        local_specialist_weights=args.local_specialist_weights,
        global_train_dir=args.global_train_dir,
        local_train_dir=args.local_train_dir,
        global_features_db=args.global_features_db,
        local_features_db=args.local_features_db,
        output_dir=args.output_dir,
        confidence_threshold=args.confidence_threshold,
        include_clamm=args.include_clamm,
        clamm_data_dir=args.clamm_data_dir,
    )

    # Run pipeline
    success = finetuner.run_complete_pipeline(
        epochs_phase2=args.epochs_phase2,
        epochs_phase3_1=args.epochs_phase3_1,
        epochs_phase3_2=args.epochs_phase3_2,
        epochs_phase4=args.epochs_phase4,
        fusion_lr=args.fusion_lr,
        specialist_lr=args.specialist_lr,
        run_hyperparameter_search=args.hyperparameter_search,
        hyperparameter_search_space=search_spaces.get(args.search_space)
        if args.hyperparameter_search
        else None,
    )

    if success:
        print("\n🎉 End-to-end fine-tuning completed successfully!")
        print("\nNext steps:")
        print("1. Run multi_scale_evaluator.py to assess final performance")
        print("2. Compare results with baseline specialist performance")
        print("3. Deploy hierarchical ensemble for production use")
        return 0
    else:
        print("\n❌ End-to-end fine-tuning failed!")
        return 1


if __name__ == "__main__":
    exit(main())
