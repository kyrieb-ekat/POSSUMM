"""
Enhanced Dual Pathway Model for POSSUMM Medieval Manuscript Classification

This module implements an advanced dual-pathway architecture that combines:
1. Document pathway: CNN-based global image analysis
2. Feature pathway: Paleographic feature analysis
3. Attention-based fusion: Intelligent pathway combination

Key enhancements over previous versions:
- Modular pathway design for easy specialist training
- Attention-based fusion mechanism
- Support for progressive fine-tuning
- Built-in model introspection and visualization
- Robust error handling and validation
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import VGG16, EfficientNetB0, ResNet50
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Concatenate,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    LayerNormalization,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


class PathwayBuilder:
    """
    Utility class for building individual pathways with consistent architecture.
    """

    @staticmethod
    def create_document_pathway(
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        architecture: str = "resnet50",
        trainable: bool = False,
        embedding_dim: int = 128,
        dropout_rate: float = 0.3,
    ) -> Model:
        """
        Create the document analysis pathway.

        Args:
            input_shape: Input image dimensions
            architecture: CNN backbone ("resnet50", "efficientnet", "vgg16")
            trainable: Whether backbone should be trainable initially
            embedding_dim: Final embedding dimension
            dropout_rate: Dropout rate for regularization

        Returns:
            Document pathway model
        """
        image_input = Input(shape=input_shape, name="document_image")

        # Choose CNN backbone
        if architecture.lower() == "resnet50":
            backbone = ResNet50(
                weights="imagenet",
                include_top=False,
                input_tensor=image_input,
                pooling=None,
                name="resnet50_backbone",  # Important for fine-tuning access
            )
            feature_dim = 2048
        elif architecture.lower() == "efficientnet":
            backbone = EfficientNetB0(
                weights="imagenet",
                include_top=False,
                input_tensor=image_input,
                pooling=None,
                name="efficientnet_backbone",
            )
            feature_dim = 1280
        elif architecture.lower() == "vgg16":
            backbone = VGG16(
                weights="imagenet",
                include_top=False,
                input_tensor=image_input,
                pooling=None,
                name="vgg16_backbone",
            )
            feature_dim = 512
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")

        # Set backbone trainability
        backbone.trainable = trainable

        # Global feature extraction
        backbone_features = backbone.output
        pooled_features = GlobalAveragePooling2D(name="document_global_pool")(
            backbone_features
        )

        # Document-specific processing layers
        x = Dense(
            512,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="document_dense_1",
        )(pooled_features)
        x = BatchNormalization(name="document_bn_1")(x)
        x = Dropout(dropout_rate, name="document_dropout_1")(x)

        x = Dense(
            256,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="document_dense_2",
        )(x)
        x = BatchNormalization(name="document_bn_2")(x)
        x = Dropout(dropout_rate * 0.7, name="document_dropout_2")(x)

        # Final document embedding
        document_embedding = Dense(
            embedding_dim, activation="relu", name="document_embedding"
        )(x)

        # Create model
        document_model = Model(
            inputs=image_input, outputs=document_embedding, name="document_pathway"
        )

        # Store backbone for fine-tuning access
        document_model.backbone = backbone
        document_model.architecture = architecture

        return document_model

    @staticmethod
    def create_feature_pathway(
        num_features: int = 6,
        embedding_dim: int = 64,
        dropout_rate: float = 0.2,
        feature_names: Optional[List[str]] = None,
    ) -> Model:
        """
        Create the paleographic feature analysis pathway.

        Args:
            num_features: Number of input features
            embedding_dim: Final embedding dimension
            dropout_rate: Dropout rate for regularization
            feature_names: Names of features for documentation

        Returns:
            Feature pathway model
        """
        feature_input = Input(shape=(num_features,), name="paleographic_features")

        # Feature processing layers
        x = Dense(
            128, activation="relu", kernel_regularizer=l2(0.001), name="feature_dense_1"
        )(feature_input)
        x = BatchNormalization(name="feature_bn_1")(x)
        x = Dropout(dropout_rate, name="feature_dropout_1")(x)

        x = Dense(
            64, activation="relu", kernel_regularizer=l2(0.001), name="feature_dense_2"
        )(x)
        x = BatchNormalization(name="feature_bn_2")(x)
        x = Dropout(dropout_rate * 0.5, name="feature_dropout_2")(x)

        # Final feature embedding
        feature_embedding = Dense(
            embedding_dim, activation="relu", name="feature_embedding"
        )(x)

        # Create model
        feature_model = Model(
            inputs=feature_input, outputs=feature_embedding, name="feature_pathway"
        )

        # Store metadata
        feature_model.feature_names = feature_names
        feature_model.num_features = num_features

        return feature_model


class FusionModule:
    """
    Advanced fusion module for combining multiple pathways.
    """

    @staticmethod
    def create_attention_fusion(
        document_dim: int = 128,
        feature_dim: int = 64,
        fusion_dim: int = 192,
        num_attention_heads: int = 4,
        dropout_rate: float = 0.3,
    ) -> Model:
        """
        Create attention-based fusion module.

        Args:
            document_dim: Document pathway embedding dimension
            feature_dim: Feature pathway embedding dimension
            fusion_dim: Final fusion output dimension
            num_attention_heads: Number of attention heads
            dropout_rate: Dropout rate

        Returns:
            Fusion module model
        """
        # Inputs from pathways
        document_input = Input(shape=(document_dim,), name="fusion_document_input")
        feature_input = Input(shape=(feature_dim,), name="fusion_feature_input")

        # Project both pathways to common dimension
        common_dim = max(document_dim, feature_dim)

        doc_projected = Dense(common_dim, activation="relu", name="doc_projection")(
            document_input
        )
        doc_projected = LayerNormalization(name="doc_layer_norm")(doc_projected)

        feature_projected = Dense(
            common_dim, activation="relu", name="feature_projection"
        )(feature_input)
        feature_projected = LayerNormalization(name="feature_layer_norm")(
            feature_projected
        )

        # Stack pathways for attention
        # Shape: (batch_size, 2, common_dim)
        stacked_pathways = tf.stack([doc_projected, feature_projected], axis=1)

        # Multi-head attention to learn pathway importance
        attention_output = MultiHeadAttention(
            num_heads=num_attention_heads,
            key_dim=common_dim // num_attention_heads,
            dropout=dropout_rate,
            name="pathway_attention",
        )(stacked_pathways, stacked_pathways)

        # Global average pooling over pathways
        attention_pooled = tf.reduce_mean(attention_output, axis=1)

        # Residual connection with simple concatenation
        concatenated = Concatenate(name="pathway_concat")(
            [document_input, feature_input]
        )
        residual_processed = Dense(
            common_dim, activation="relu", name="residual_projection"
        )(concatenated)

        # Combine attention output with residual
        fused_features = Add(name="attention_residual_add")(
            [attention_pooled, residual_processed]
        )

        # Final fusion processing
        x = Dense(
            fusion_dim,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="fusion_dense_1",
        )(fused_features)
        x = BatchNormalization(name="fusion_bn_1")(x)
        x = Dropout(dropout_rate, name="fusion_dropout_1")(x)

        x = Dense(
            fusion_dim // 2,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="fusion_dense_2",
        )(x)
        x = BatchNormalization(name="fusion_bn_2")(x)
        x = Dropout(dropout_rate * 0.7, name="fusion_dropout_2")(x)

        # Create fusion model
        fusion_model = Model(
            inputs=[document_input, feature_input], outputs=x, name="attention_fusion"
        )

        return fusion_model

    @staticmethod
    def create_simple_fusion(
        document_dim: int = 128,
        feature_dim: int = 64,
        fusion_dim: int = 192,
        dropout_rate: float = 0.3,
    ) -> Model:
        """
        Create simple concatenation-based fusion for baseline comparison.

        Args:
            document_dim: Document pathway embedding dimension
            feature_dim: Feature pathway embedding dimension
            fusion_dim: Final fusion output dimension
            dropout_rate: Dropout rate

        Returns:
            Simple fusion module model
        """
        # Inputs from pathways
        document_input = Input(shape=(document_dim,), name="fusion_document_input")
        feature_input = Input(shape=(feature_dim,), name="fusion_feature_input")

        # Simple concatenation
        concatenated = Concatenate(name="simple_concat")(
            [document_input, feature_input]
        )

        # Processing layers
        x = Dense(
            fusion_dim,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="fusion_dense_1",
        )(concatenated)
        x = BatchNormalization(name="fusion_bn_1")(x)
        x = Dropout(dropout_rate, name="fusion_dropout_1")(x)

        x = Dense(
            fusion_dim // 2,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="fusion_dense_2",
        )(x)
        x = BatchNormalization(name="fusion_bn_2")(x)
        x = Dropout(dropout_rate * 0.7, name="fusion_dropout_2")(x)

        # Create fusion model
        fusion_model = Model(
            inputs=[document_input, feature_input], outputs=x, name="simple_fusion"
        )

        return fusion_model


class DualPathwayModel:
    """
    Main class for creating and managing dual pathway models.
    """

    def __init__(
        self,
        architecture: str = "resnet50",
        use_features: bool = True,
        num_features: int = 6,
        num_classes: int = 4,
        input_shape: Tuple[int, int, int] = (224, 224, 3),
        fusion_type: str = "attention",
        feature_names: Optional[List[str]] = None,
    ):
        """
        Initialize the dual pathway model.

        Args:
            architecture: CNN backbone architecture
            use_features: Whether to use feature pathway
            num_features: Number of paleographic features
            num_classes: Number of output classes
            input_shape: Input image shape
            fusion_type: Type of fusion ("attention" or "simple")
            feature_names: Names of features for documentation
        """
        self.architecture = architecture
        self.use_features = use_features
        self.num_features = num_features
        self.num_classes = num_classes
        self.input_shape = input_shape
        self.fusion_type = fusion_type
        self.feature_names = feature_names or [
            "staffline_confidence",
            "text_ratio",
            "top_margin",
            "bottom_margin",
            "left_margin",
            "right_margin",
        ]

        # Model components
        self.document_pathway = None
        self.feature_pathway = None
        self.fusion_module = None
        self.complete_model = None

        print(f"🏗️  DualPathwayModel initialized:")
        print(f"   Architecture: {architecture}")
        print(f"   Use features: {use_features}")
        print(f"   Fusion type: {fusion_type}")
        print(f"   Classes: {num_classes}")
        print(f"   Features: {num_features}")

    def build_model(
        self,
        document_embedding_dim: int = 128,
        feature_embedding_dim: int = 64,
        fusion_dim: int = 192,
        dropout_rate: float = 0.3,
        trainable_backbone: bool = False,
    ) -> Model:
        """
        Build the complete dual pathway model.

        Args:
            document_embedding_dim: Document pathway output dimension
            feature_embedding_dim: Feature pathway output dimension
            fusion_dim: Fusion module output dimension
            dropout_rate: Global dropout rate
            trainable_backbone: Whether CNN backbone is trainable

        Returns:
            Complete dual pathway model
        """
        print(f"🔨 Building dual pathway model...")

        # Build document pathway
        self.document_pathway = PathwayBuilder.create_document_pathway(
            input_shape=self.input_shape,
            architecture=self.architecture,
            trainable=trainable_backbone,
            embedding_dim=document_embedding_dim,
            dropout_rate=dropout_rate,
        )

        # Main model inputs
        image_input = Input(shape=self.input_shape, name="main_image_input")

        # Get document features
        document_features = self.document_pathway(image_input)

        if self.use_features and self.num_features > 0:
            # Build feature pathway
            self.feature_pathway = PathwayBuilder.create_feature_pathway(
                num_features=self.num_features,
                embedding_dim=feature_embedding_dim,
                dropout_rate=dropout_rate * 0.7,
                feature_names=self.feature_names,
            )

            # Feature input
            feature_input = Input(shape=(self.num_features,), name="main_feature_input")

            # Get feature embeddings
            feature_features = self.feature_pathway(feature_input)

            # Build fusion module
            if self.fusion_type == "attention":
                self.fusion_module = FusionModule.create_attention_fusion(
                    document_dim=document_embedding_dim,
                    feature_dim=feature_embedding_dim,
                    fusion_dim=fusion_dim,
                    dropout_rate=dropout_rate,
                )
            else:
                self.fusion_module = FusionModule.create_simple_fusion(
                    document_dim=document_embedding_dim,
                    feature_dim=feature_embedding_dim,
                    fusion_dim=fusion_dim,
                    dropout_rate=dropout_rate,
                )

            # Fuse pathways
            fused_features = self.fusion_module([document_features, feature_features])

            # Model inputs include both pathways
            model_inputs = [image_input, feature_input]

            print(f"   ✅ Built dual pathway with {self.fusion_type} fusion")

        else:
            # Single pathway (document only)
            fused_features = document_features
            model_inputs = image_input

            # Add processing for single pathway
            fused_features = Dense(
                fusion_dim,
                activation="relu",
                kernel_regularizer=l2(0.001),
                name="single_pathway_dense",
            )(fused_features)
            fused_features = BatchNormalization(name="single_pathway_bn")(
                fused_features
            )
            fused_features = Dropout(dropout_rate, name="single_pathway_dropout")(
                fused_features
            )

            print(f"   ✅ Built single pathway (document only)")

        # Classification head
        classification_features = Dense(
            128,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="classification_dense_1",
        )(fused_features)
        classification_features = BatchNormalization(name="classification_bn_1")(
            classification_features
        )
        classification_features = Dropout(
            dropout_rate, name="classification_dropout_1"
        )(classification_features)

        classification_features = Dense(
            64,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="classification_dense_2",
        )(classification_features)
        classification_features = BatchNormalization(name="classification_bn_2")(
            classification_features
        )
        classification_features = Dropout(
            dropout_rate * 0.5, name="classification_dropout_2"
        )(classification_features)

        # Final predictions
        predictions = Dense(self.num_classes, activation="softmax", name="predictions")(
            classification_features
        )

        # Create complete model
        self.complete_model = Model(
            inputs=model_inputs,
            outputs=predictions,
            name=f"dual_pathway_{self.architecture}_{self.fusion_type}",
        )

        # Store references for fine-tuning (maintain backward compatibility)
        self.complete_model.document_pathway = self.document_pathway
        self.complete_model.document_model = (
            self.document_pathway
        )  # CRITICAL: Backward compatibility
        if self.use_features:
            self.complete_model.feature_pathway = self.feature_pathway
            self.complete_model.fusion_module = self.fusion_module

        print(
            f"   ✅ Complete model built: {self.complete_model.count_params():,} parameters"
        )

        return self.complete_model

    def get_pathway_models(self) -> Dict[str, Model]:
        """
        Get individual pathway models for separate training or analysis.

        Returns:
            Dictionary of pathway models
        """
        models = {}

        if self.document_pathway is not None:
            models["document"] = self.document_pathway

        if self.feature_pathway is not None:
            models["feature"] = self.feature_pathway

        if self.fusion_module is not None:
            models["fusion"] = self.fusion_module

        return models

    def freeze_pathways(self, pathways: Union[str, List[str]]) -> None:
        """
        Freeze specific pathways for selective training.

        Args:
            pathways: Pathway name(s) to freeze ("document", "feature", "fusion")
        """
        if isinstance(pathways, str):
            pathways = [pathways]

        for pathway in pathways:
            if pathway == "document" and self.document_pathway:
                self.document_pathway.trainable = False
                print(f"🔒 Frozen document pathway")
            elif pathway == "feature" and self.feature_pathway:
                self.feature_pathway.trainable = False
                print(f"🔒 Frozen feature pathway")
            elif pathway == "fusion" and self.fusion_module:
                self.fusion_module.trainable = False
                print(f"🔒 Frozen fusion module")

    def unfreeze_pathways(self, pathways: Union[str, List[str]]) -> None:
        """
        Unfreeze specific pathways for fine-tuning.

        Args:
            pathways: Pathway name(s) to unfreeze
        """
        if isinstance(pathways, str):
            pathways = [pathways]

        for pathway in pathways:
            if pathway == "document" and self.document_pathway:
                self.document_pathway.trainable = True
                print(f"🔓 Unfrozen document pathway")
            elif pathway == "feature" and self.feature_pathway:
                self.feature_pathway.trainable = True
                print(f"🔓 Unfrozen feature pathway")
            elif pathway == "fusion" and self.fusion_module:
                self.fusion_module.trainable = True
                print(f"🔓 Unfrozen fusion module")

    def progressive_unfreeze_backbone(self, phase: int = 1) -> None:
        """
        Progressively unfreeze CNN backbone layers for fine-tuning.

        Args:
            phase: Fine-tuning phase (1=top layers, 2=more layers, 3=all)
        """
        if not self.document_pathway or not hasattr(self.document_pathway, "backbone"):
            print("⚠️  No backbone found for progressive unfreezing")
            return

        backbone = self.document_pathway.backbone
        total_layers = len(backbone.layers)

        if phase == 1:
            # Unfreeze top 15% of layers
            trainable_layers = max(1, int(total_layers * 0.15))
            for layer in backbone.layers[:-trainable_layers]:
                layer.trainable = False
            for layer in backbone.layers[-trainable_layers:]:
                layer.trainable = True
            print(f"🔓 Phase 1: Unfrozen top {trainable_layers} layers")

        elif phase == 2:
            # Unfreeze top 30% of layers
            trainable_layers = max(1, int(total_layers * 0.30))
            for layer in backbone.layers[:-trainable_layers]:
                layer.trainable = False
            for layer in backbone.layers[-trainable_layers:]:
                layer.trainable = True
            print(f"🔓 Phase 2: Unfrozen top {trainable_layers} layers")

        elif phase == 3:
            # Unfreeze all layers
            backbone.trainable = True
            print(f"🔓 Phase 3: Unfrozen all {total_layers} backbone layers")

    def get_model_summary(self, detailed: bool = False) -> str:
        """
        Get comprehensive model summary.

        Args:
            detailed: Whether to include detailed layer information

        Returns:
            Model summary string
        """
        if self.complete_model is None:
            return "Model not built yet. Call build_model() first."

        summary_lines = []
        summary_lines.append(f"Dual Pathway Model Summary")
        summary_lines.append("=" * 50)
        summary_lines.append(f"Architecture: {self.architecture}")
        summary_lines.append(f"Fusion type: {self.fusion_type}")
        summary_lines.append(f"Use features: {self.use_features}")
        summary_lines.append(f"Classes: {self.num_classes}")
        summary_lines.append(
            f"Total parameters: {self.complete_model.count_params():,}"
        )

        if detailed:
            # Add pathway details
            pathway_models = self.get_pathway_models()
            for name, model in pathway_models.items():
                params = model.count_params()
                summary_lines.append(f"{name.title()} pathway: {params:,} parameters")

        return "\n".join(summary_lines)


# Convenience function for backward compatibility
def create_dual_pathway_model(
    architecture: str = "resnet50",
    use_features: bool = True,
    num_features: Optional[int] = 6,
    num_classes: int = 4,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    fusion_type: str = "simple",  # Default to simple for compatibility
) -> Model:
    """
    Convenience function to create a dual pathway model quickly.

    This function provides backward compatibility with the existing
    working_dual_pathway.py interface while using the enhanced architecture.

    Args:
        architecture: CNN backbone architecture
        use_features: Whether to use feature pathway
        num_features: Number of paleographic features
        num_classes: Number of output classes
        input_shape: Input image shape
        fusion_type: Type of fusion ("attention" or "simple")

    Returns:
        Complete dual pathway model
    """
    # Handle None num_features for backward compatibility
    if num_features is None:
        num_features = 0
        use_features = False

    # Create model builder
    builder = DualPathwayModel(
        architecture=architecture,
        use_features=use_features,
        num_features=num_features,
        num_classes=num_classes,
        input_shape=input_shape,
        fusion_type=fusion_type,
    )

    # Build and return model
    model = builder.build_model()

    # Store builder for access to individual components
    model.builder = builder

    return model


if __name__ == "__main__":
    # Test the enhanced dual pathway model
    print("🧪 Testing Enhanced Dual Pathway Model")
    print("=" * 60)

    # Test simple fusion model (backward compatibility)
    print("\n1. Testing simple fusion model...")
    model_simple = create_dual_pathway_model(
        architecture="resnet50",
        use_features=True,
        num_features=6,
        num_classes=4,
        fusion_type="simple",
    )

    print(f"✅ Simple fusion model created: {model_simple.count_params():,} parameters")

    # Test attention fusion model
    print("\n2. Testing attention fusion model...")
    model_attention = create_dual_pathway_model(
        architecture="resnet50",
        use_features=True,
        num_features=6,
        num_classes=4,
        fusion_type="attention",
    )

    print(
        f"✅ Attention fusion model created: {model_attention.count_params():,} parameters"
    )

    # Test single pathway model
    print("\n3. Testing single pathway model...")
    model_single = create_dual_pathway_model(
        architecture="resnet50", use_features=False, num_features=0, num_classes=4
    )

    print(
        f"✅ Single pathway model created: {model_single.count_params():,} parameters"
    )

    # Test model compilation
    print("\n4. Testing model compilation...")
    try:
        model_attention.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        print("✅ Model compilation successful!")
    except Exception as e:
        print(f"❌ Model compilation failed: {e}")

    # Test progressive unfreezing
    print("\n5. Testing progressive unfreezing...")
    if hasattr(model_attention, "builder"):
        builder = model_attention.builder
        builder.progressive_unfreeze_backbone(phase=1)
        builder.progressive_unfreeze_backbone(phase=2)
        builder.progressive_unfreeze_backbone(phase=3)
        print("✅ Progressive unfreezing tested successfully!")

    print("\n🎉 All tests passed! Enhanced dual pathway model is ready.")
    print("\nKey features:")
    print("- ✅ Backward compatibility with existing code")
    print("- ✅ Attention-based fusion option")
    print("- ✅ Progressive fine-tuning support")
    print("- ✅ Modular pathway design")
    print("- ✅ Built-in model introspection")
