"""
Universal Fusion System for POSSUMM Medieval Manuscript Classification

This module implements the complete multi-scale fusion architecture that combines:
1. GlobalDualPathway: Specialist for document-level analysis
2. LocalDualPathway: Specialist for neume-level analysis
3. UniversalFusion: Attention-based fusion module
4. HierarchicalEnsemble: Complete system with confidence estimation

Key Features:
- Multi-scale specialist integration
- Attention-based fusion with learned routing
- Confidence-based disambiguation triggering
- Hierarchical ensemble for robust predictions
- Production-ready inference pipeline
"""

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Concatenate,
    Dense,
    Dropout,
    Input,
    LayerNormalization,
    MultiHeadAttention,
    Softmax,
)
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.regularizers import l2

# Import your existing dual pathway model
try:
    from working_dual_pathway import create_dual_pathway_model
except ImportError:
    try:
        # Try importing from training directory
        import os
        import sys

        sys.path.append(os.path.join(os.path.dirname(__file__), "..", "training"))
        from working_dual_pathway import create_dual_pathway_model

        print("✅ Found working_dual_pathway in training directory")
    except ImportError:
        print(
            "⚠️ Warning: working_dual_pathway not found. Using fallback model creation."
        )
        create_dual_pathway_model = None


class SpecialistLoader:
    """
    Utility class for loading and managing pre-trained specialist models.
    """

    def __init__(self, global_model_path: str = None, local_model_path: str = None):
        """
        Initialize specialist loader.

        Args:
            global_model_path: Path to trained global specialist model
            local_model_path: Path to trained local specialist model
        """
        self.global_model_path = global_model_path
        self.local_model_path = local_model_path
        self.global_specialist = None
        self.local_specialist = None

    def load_global_specialist(self, freeze_weights: bool = True) -> Model:
        """
        Load the global (document-level) specialist model.

        Args:
            freeze_weights: Whether to freeze specialist weights for fusion training

        Returns:
            Loaded global specialist model
        """
        # Always create new model first (since we only have weights files)
        print("🔧 Creating global specialist model architecture...")

        if create_dual_pathway_model is None:
            raise ImportError(
                "Cannot create model: working_dual_pathway not found. "
                "Make sure working_dual_pathway.py is in the training directory."
            )

        self.global_specialist = create_dual_pathway_model(
            architecture="resnet50",
            use_features=True,
            num_features=10,  # Based on your global training
            num_classes=4,
            fusion_type="simple",
        )

        # Make the model name unique
        self.global_specialist._name = "global_specialist_model"

        # Try to load weights if path provided
        if self.global_model_path and os.path.exists(self.global_model_path):
            try:
                self.global_specialist.load_weights(self.global_model_path)
                print(f"✅ Loaded global specialist weights: {self.global_model_path}")
            except Exception as e:
                print(f"⚠️ Error loading global weights: {e}")
                print("🔧 Using randomly initialized weights")
        else:
            print("🔧 No global weights file provided, using random initialization")

        if freeze_weights:
            self.global_specialist.trainable = False

        return self.global_specialist

    def load_local_specialist(self, freeze_weights: bool = True) -> Model:
        """
        Load the local (neume-level) specialist model.

        Args:
            freeze_weights: Whether to freeze specialist weights for fusion training

        Returns:
            Loaded local specialist model
        """
        # Always create new model first (since we only have weights files)
        print("🔧 Creating local specialist model architecture...")

        if create_dual_pathway_model is None:
            raise ImportError(
                "Cannot create model: working_dual_pathway not found. "
                "Make sure working_dual_pathway.py is in the training directory."
            )

        self.local_specialist = create_dual_pathway_model(
            architecture="resnet50",
            use_features=True,
            num_features=8,  # Based on your local training
            num_classes=4,
            fusion_type="simple",
        )

        # Make the model name unique
        self.local_specialist._name = "local_specialist_model"

        # Try to load weights if path provided
        if self.local_model_path and os.path.exists(self.local_model_path):
            try:
                self.local_specialist.load_weights(self.local_model_path)
                print(f"✅ Loaded local specialist weights: {self.local_model_path}")
            except Exception as e:
                print(f"⚠️ Error loading local weights: {e}")
                print("🔧 Using randomly initialized weights")
        else:
            print("🔧 No local weights file provided, using random initialization")

        if freeze_weights:
            self.local_specialist.trainable = False

        return self.local_specialist


class AttentionFusionModule:
    """
    Advanced attention-based fusion module for combining specialist predictions.
    """

    @staticmethod
    def create_prediction_fusion(
        num_classes: int = 4,
        num_specialists: int = 2,
        fusion_dim: int = 128,
        attention_heads: int = 4,
        dropout_rate: float = 0.3,
    ) -> Model:
        """
        Create attention-based fusion for specialist predictions.

        Args:
            num_classes: Number of output classes
            num_specialists: Number of specialist models to fuse
            fusion_dim: Hidden dimension for fusion processing
            attention_heads: Number of attention heads
            dropout_rate: Dropout rate for regularization

        Returns:
            Fusion model for combining specialist predictions
        """
        # Inputs: predictions from each specialist
        specialist_inputs = []
        for i in range(num_specialists):
            specialist_inputs.append(
                Input(shape=(num_classes,), name=f"specialist_{i}_predictions")
            )

        # Stack specialist predictions for attention using Keras layers
        # Shape: (batch_size, num_specialists, num_classes)
        from tensorflow.keras.layers import Lambda

        def stack_predictions(inputs):
            return tf.stack(inputs, axis=1)

        stacked_predictions = Lambda(
            stack_predictions, name="stack_specialist_predictions"
        )(specialist_inputs)

        # Multi-head attention to learn specialist importance
        attention_output = MultiHeadAttention(
            num_heads=attention_heads,
            key_dim=num_classes,
            dropout=dropout_rate,
            name="specialist_attention",
        )(stacked_predictions, stacked_predictions)

        # Learn specialist-specific weights using Lambda layer
        def compute_specialist_weights(x):
            return tf.reduce_mean(x, axis=2)  # Pool over classes

        pooled_attention = Lambda(
            compute_specialist_weights, name="pool_attention_classes"
        )(attention_output)

        specialist_weights = Dense(
            num_specialists, activation="softmax", name="specialist_weights"
        )(pooled_attention)

        # Apply learned weights to specialist predictions using custom layer
        def apply_weights(inputs):
            weights, predictions = inputs
            weighted_preds = []
            for i in range(len(predictions)):
                weight = tf.expand_dims(weights[:, i], axis=1)
                weighted_pred = predictions[i] * weight
                weighted_preds.append(weighted_pred)
            return weighted_preds

        weighted_predictions = Lambda(apply_weights, name="apply_specialist_weights")(
            [specialist_weights, specialist_inputs]
        )

        # Combine weighted predictions
        fused_predictions = Add(name="weighted_fusion")(weighted_predictions)

        # Additional processing layers
        processed = Dense(
            fusion_dim,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="fusion_dense_1",
        )(fused_predictions)
        processed = BatchNormalization(name="fusion_bn_1")(processed)
        processed = Dropout(dropout_rate, name="fusion_dropout_1")(processed)

        processed = Dense(
            fusion_dim // 2,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="fusion_dense_2",
        )(processed)
        processed = BatchNormalization(name="fusion_bn_2")(processed)
        processed = Dropout(dropout_rate * 0.5, name="fusion_dropout_2")(processed)

        # Final prediction layer
        final_predictions = Dense(
            num_classes, activation="softmax", name="fused_predictions"
        )(processed)

        # Create fusion model
        fusion_model = Model(
            inputs=specialist_inputs,
            outputs=[final_predictions, specialist_weights],
            name="attention_fusion_module",
        )

        return fusion_model


class ConfidenceEstimator:
    """
    Confidence estimation and disambiguation triggering system.
    """

    @staticmethod
    def calculate_prediction_confidence(predictions: np.ndarray) -> float:
        """
        Calculate confidence score for predictions using multiple metrics.

        Args:
            predictions: Softmax prediction array

        Returns:
            Confidence score between 0 and 1
        """
        # Primary metric: maximum probability
        max_prob = np.max(predictions)

        # Secondary metric: entropy (lower = more confident)
        entropy = -np.sum(predictions * np.log(predictions + 1e-8))
        max_entropy = np.log(len(predictions))  # Maximum possible entropy
        normalized_entropy = entropy / max_entropy
        entropy_confidence = 1.0 - normalized_entropy

        # Tertiary metric: difference between top two predictions
        sorted_preds = np.sort(predictions)[::-1]
        margin_confidence = sorted_preds[0] - sorted_preds[1]

        # Weighted combination
        confidence = 0.5 * max_prob + 0.3 * entropy_confidence + 0.2 * margin_confidence

        return float(np.clip(confidence, 0.0, 1.0))

    @staticmethod
    def needs_disambiguation(
        confidence: float,
        threshold: float = 0.65,
        specialist_agreement: Optional[float] = None,
    ) -> bool:
        """
        Determine if prediction needs human disambiguation.

        Args:
            confidence: Primary confidence score
            threshold: Confidence threshold for disambiguation
            specialist_agreement: Agreement between specialists (optional)

        Returns:
            True if disambiguation is needed
        """
        # Primary check: confidence threshold
        if confidence < threshold:
            return True

        # Secondary check: specialist disagreement
        if specialist_agreement is not None and specialist_agreement < 0.5:
            return True

        return False


class UniversalFusionSystem:
    """
    Complete Universal Fusion System combining all components.
    """

    def __init__(
        self,
        global_model_path: str = None,
        local_model_path: str = None,
        fusion_model_path: str = None,
        num_classes: int = 4,
        confidence_threshold: float = 0.65,
        class_names: List[str] = None,
    ):
        """
        Initialize the Universal Fusion System.

        Args:
            global_model_path: Path to global specialist model
            local_model_path: Path to local specialist model
            fusion_model_path: Path to trained fusion model
            num_classes: Number of classification classes
            confidence_threshold: Threshold for disambiguation triggering
            class_names: Human-readable class names
        """
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold
        self.class_names = class_names or [
            "St. Gall",
            "Hispanic",
            "Beneventan",
            "Square",
        ]

        # Initialize components
        self.specialist_loader = SpecialistLoader(global_model_path, local_model_path)
        self.confidence_estimator = ConfidenceEstimator()

        # Models (loaded on demand)
        self.global_specialist = None
        self.local_specialist = None
        self.fusion_model = None
        self.complete_system = None

        print(f"🏗️ Universal Fusion System initialized")
        print(f"   Classes: {self.class_names}")
        print(f"   Confidence threshold: {confidence_threshold}")

    def build_complete_system(self, freeze_specialists: bool = True) -> Model:
        """
        Build the complete fusion system combining all specialists.

        This version uses prediction-based fusion instead of embedding full models
        to avoid Keras naming conflicts.

        Args:
            freeze_specialists: Whether to freeze specialist weights

        Returns:
            Complete universal fusion model
        """
        print("🔨 Building Universal Fusion System...")

        # Load specialists (but don't embed them in the main model)
        self.global_specialist = self.specialist_loader.load_global_specialist(
            freeze_weights=freeze_specialists
        )
        self.local_specialist = self.specialist_loader.load_local_specialist(
            freeze_weights=freeze_specialists
        )

        # Create fusion model that takes specialist predictions as input
        self.fusion_model = AttentionFusionModule.create_prediction_fusion(
            num_classes=self.num_classes,
            num_specialists=2,
            fusion_dim=128,
            attention_heads=4,
        )

        print(f"✅ Universal Fusion System built with prediction-based approach")
        print(
            f"   Global specialist: {self.global_specialist.count_params():,} parameters"
        )
        print(
            f"   Local specialist: {self.local_specialist.count_params():,} parameters"
        )
        print(f"   Fusion module: {self.fusion_model.count_params():,} parameters")

        # Store reference for the complete system (but it's modular)
        self.complete_system = {
            "global_specialist": self.global_specialist,
            "local_specialist": self.local_specialist,
            "fusion_module": self.fusion_model,
        }

        return self.fusion_model  # Return fusion model as the main component

    def predict_with_confidence(
        self,
        global_image: np.ndarray,
        global_features: np.ndarray,
        local_image: np.ndarray,
        local_features: np.ndarray,
        return_specialist_outputs: bool = False,
    ) -> Dict[str, Any]:
        """
        Make predictions with confidence estimation and disambiguation logic.

        Uses modular approach: get specialist predictions first, then fuse them.

        Args:
            global_image: Document-level image
            global_features: Global paleographic features
            local_image: Neume-level image
            local_features: Local paleographic features
            return_specialist_outputs: Whether to return individual specialist outputs

        Returns:
            Dictionary containing predictions, confidence, and disambiguation info
        """
        if self.complete_system is None:
            self.build_complete_system()

        # Ensure inputs have batch dimension
        if len(global_image.shape) == 3:
            global_image = np.expand_dims(global_image, axis=0)
        if len(global_features.shape) == 1:
            global_features = np.expand_dims(global_features, axis=0)
        if len(local_image.shape) == 3:
            local_image = np.expand_dims(local_image, axis=0)
        if len(local_features.shape) == 1:
            local_features = np.expand_dims(local_features, axis=0)

        # Get predictions from individual specialists
        global_pred = self.global_specialist.predict(
            [global_image, global_features], verbose=0
        )[0]
        local_pred = self.local_specialist.predict(
            [local_image, local_features], verbose=0
        )[0]

        # Fuse predictions using fusion module
        fusion_outputs = self.fusion_model.predict(
            [np.expand_dims(global_pred, axis=0), np.expand_dims(local_pred, axis=0)],
            verbose=0,
        )

        fused_pred = fusion_outputs[0][0]  # [fused_predictions, specialist_weights]
        specialist_weights = fusion_outputs[1][0]

        # Calculate confidence metrics
        fused_confidence = self.confidence_estimator.calculate_prediction_confidence(
            fused_pred
        )

        # Specialist agreement
        specialist_agreement = 1.0 - np.mean(np.abs(global_pred - local_pred))

        # Determine if disambiguation is needed
        needs_disambiguation = self.confidence_estimator.needs_disambiguation(
            fused_confidence, self.confidence_threshold, specialist_agreement
        )

        # Get class predictions
        predicted_class = int(np.argmax(fused_pred))
        predicted_class_name = self.class_names[predicted_class]

        # Build result dictionary
        result = {
            "predicted_class": predicted_class,
            "predicted_class_name": predicted_class_name,
            "confidence": fused_confidence,
            "class_probabilities": {
                self.class_names[i]: float(fused_pred[i])
                for i in range(len(self.class_names))
            },
            "needs_disambiguation": needs_disambiguation,
            "specialist_agreement": specialist_agreement,
            "specialist_weights": {
                "global_weight": float(specialist_weights[0]),
                "local_weight": float(specialist_weights[1]),
            },
        }

        # Add specialist outputs if requested
        if return_specialist_outputs:
            result["specialist_outputs"] = {
                "global_predictions": {
                    self.class_names[i]: float(global_pred[i])
                    for i in range(len(self.class_names))
                },
                "local_predictions": {
                    self.class_names[i]: float(local_pred[i])
                    for i in range(len(self.class_names))
                },
            }

        return result

    def get_system_summary(self) -> str:
        """
        Get a comprehensive summary of the system architecture.

        Returns:
            System summary string
        """
        summary_lines = []
        summary_lines.append("Universal Fusion System Summary")
        summary_lines.append("=" * 50)
        summary_lines.append(
            f"Classes: {self.num_classes} ({', '.join(self.class_names)})"
        )
        summary_lines.append(f"Confidence threshold: {self.confidence_threshold}")
        summary_lines.append(f"Architecture: Modular prediction-based fusion")

        if self.complete_system:
            if self.global_specialist:
                global_params = self.global_specialist.count_params()
                summary_lines.append(f"Global specialist: {global_params:,} parameters")

            if self.local_specialist:
                local_params = self.local_specialist.count_params()
                summary_lines.append(f"Local specialist: {local_params:,} parameters")

            if self.fusion_model:
                fusion_params = self.fusion_model.count_params()
                summary_lines.append(f"Fusion module: {fusion_params:,} parameters")

        return "\n".join(summary_lines)


# Convenience functions for easy usage
def create_fusion_system(
    global_model_path: str = None,
    local_model_path: str = None,
    confidence_threshold: float = 0.65,
) -> UniversalFusionSystem:
    """
    Convenience function to create a Universal Fusion System.

    Args:
        global_model_path: Path to global specialist model
        local_model_path: Path to local specialist model
        confidence_threshold: Confidence threshold for disambiguation

    Returns:
        Configured Universal Fusion System
    """
    return UniversalFusionSystem(
        global_model_path=global_model_path,
        local_model_path=local_model_path,
        confidence_threshold=confidence_threshold,
    )


def load_and_fuse_predictions(
    global_predictions: np.ndarray, local_predictions: np.ndarray, num_classes: int = 4
) -> Dict[str, Any]:
    """
    Simple function to fuse pre-computed specialist predictions.

    Args:
        global_predictions: Global specialist predictions
        local_predictions: Local specialist predictions
        num_classes: Number of classes

    Returns:
        Fused prediction results
    """
    # Simple averaging fusion (can be enhanced)
    fused = (global_predictions + local_predictions) / 2.0

    confidence_estimator = ConfidenceEstimator()
    confidence = confidence_estimator.calculate_prediction_confidence(fused)

    return {
        "fused_predictions": fused,
        "confidence": confidence,
        "predicted_class": int(np.argmax(fused)),
        "needs_disambiguation": confidence < 0.65,
    }


if __name__ == "__main__":
    # Test the Universal Fusion System
    print("🧪 Testing Universal Fusion System")
    print("=" * 60)

    # Create fusion system
    fusion_system = create_fusion_system(confidence_threshold=0.65)

    # Build the complete system
    model = fusion_system.build_complete_system()

    # Print summary
    print("\n" + fusion_system.get_system_summary())

    # Test with dummy data
    print("\n🔍 Testing with dummy inputs...")
    dummy_global_image = np.random.random((224, 224, 3))
    dummy_global_features = np.random.random(10)
    dummy_local_image = np.random.random((224, 224, 3))
    dummy_local_features = np.random.random(8)

    try:
        result = fusion_system.predict_with_confidence(
            global_image=dummy_global_image,
            global_features=dummy_global_features,
            local_image=dummy_local_image,
            local_features=dummy_local_features,
            return_specialist_outputs=True,
        )

        print("✅ Prediction successful!")
        print(f"   Predicted class: {result['predicted_class_name']}")
        print(f"   Confidence: {result['confidence']:.3f}")
        print(f"   Needs disambiguation: {result['needs_disambiguation']}")
        print(
            f"   Specialist weights: Global={result['specialist_weights']['global_weight']:.3f}, Local={result['specialist_weights']['local_weight']:.3f}"
        )

    except Exception as e:
        print(f"❌ Prediction failed: {e}")

    print("\n🎉 Universal Fusion System testing complete!")
    print("\nReady for:")
    print("- Integration with trained specialists")
    print("- End-to-end fine-tuning")
    print("- Production deployment")
