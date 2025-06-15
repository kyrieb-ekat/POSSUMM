"""
USE WORKING_DUAL_PATHWAY.PY



Dual Pathway Model Architecture for Medieval Manuscript Classification

This module implements a dual-pathway Siamese-style neural network that combines:
1. Document-level analysis (global features via CNN)
2. Neume-level analysis (local features via extracted features)
3. Fusion module for final classification

The architecture is specifically designed for medieval musical manuscript classification
where both document context and specific notation details are crucial.
"""

from typing import List, Optional, Tuple

import tensorflow as tf
from tensorflow.keras.applications import VGG16, EfficientNetB0, ResNet50
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Concatenate,
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    GlobalAveragePooling2D,
    Input,
    LayerNormalization,
    MaxPooling2D,
    MultiHeadAttention,
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


def create_document_pathway(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    architecture: str = "resnet50",
    trainable: bool = False,
) -> Model:
    """
    Create the document-level pathway for analyzing overall manuscript characteristics.

    Args:
        input_shape: Shape of input images (H, W, C)
        architecture: Backbone CNN architecture ('resnet50', 'efficientnet', 'vgg16')
        trainable: Whether backbone layers should be trainable initially

    Returns:
        Document pathway model outputting feature vector
    """

    # Input layer
    image_input = Input(shape=input_shape, name="document_image")

    # Choose backbone architecture
    if architecture.lower() == "resnet50":
        backbone = ResNet50(
            weights="imagenet",
            include_top=False,
            input_tensor=image_input,
            pooling=None,
            name="resnet50_backbone",  # ADD EXPLICIT NAME FOR FINE-TUNING ACCESS
        )
        feature_dim = 2048
    elif architecture.lower() == "efficientnet":
        backbone = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_tensor=image_input,
            pooling=None,
            name="efficientnet_backbone",  # ADD EXPLICIT NAME
        )
        feature_dim = 1280
    elif architecture.lower() == "vgg16":
        backbone = VGG16(
            weights="imagenet",
            include_top=False,
            input_tensor=image_input,
            pooling=None,
            name="vgg16_backbone",  # ADD EXPLICIT NAME
        )
        feature_dim = 512
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    # Set backbone trainability
    backbone.trainable = trainable

    # Extract features from backbone
    backbone_features = backbone.output

    # Global average pooling
    pooled_features = GlobalAveragePooling2D(name="document_global_pool")(
        backbone_features
    )

    # Document-specific feature processing
    # These layers learn manuscript-specific patterns
    doc_features = Dense(
        512, activation="relu", kernel_regularizer=l2(0.001), name="document_dense_1"
    )(pooled_features)
    doc_features = BatchNormalization(name="document_bn_1")(doc_features)
    doc_features = Dropout(0.3, name="document_dropout_1")(doc_features)

    doc_features = Dense(
        256, activation="relu", kernel_regularizer=l2(0.001), name="document_dense_2"
    )(doc_features)
    doc_features = BatchNormalization(name="document_bn_2")(doc_features)
    doc_features = Dropout(0.2, name="document_dropout_2")(doc_features)

    # Final document representation
    document_embedding = Dense(128, activation="relu", name="document_embedding")(
        doc_features
    )

    # Create model
    document_model = Model(
        inputs=image_input, outputs=document_embedding, name="document_pathway"
    )

    # STORE BACKBONE FOR FINE-TUNING ACCESS
    document_model.backbone = backbone

    return document_model


def create_neume_pathway(
    num_features: int = 6, feature_names: Optional[List[str]] = None
) -> Model:
    """
    Create the neume-level pathway for analyzing specific notation features.

    Args:
        num_features: Number of extracted features
        feature_names: Names of the features for documentation

    Returns:
        Neume pathway model outputting feature vector
    """

    # Input for extracted features
    feature_input = Input(shape=(num_features,), name="neume_features")

    # Feature processing layers
    # These learn to combine and weight the extracted features
    neume_features = Dense(
        64, activation="relu", kernel_regularizer=l2(0.001), name="neume_dense_1"
    )(feature_input)
    neume_features = BatchNormalization(name="neume_bn_1")(neume_features)
    neume_features = Dropout(0.2, name="neume_dropout_1")(neume_features)

    neume_features = Dense(
        32, activation="relu", kernel_regularizer=l2(0.001), name="neume_dense_2"
    )(neume_features)
    neume_features = BatchNormalization(name="neume_bn_2")(neume_features)
    neume_features = Dropout(0.1, name="neume_dropout_2")(neume_features)

    # Neume-specific representation
    neume_embedding = Dense(64, activation="relu", name="neume_embedding")(
        neume_features
    )

    # Create model
    neume_model = Model(
        inputs=feature_input, outputs=neume_embedding, name="neume_pathway"
    )

    return neume_model


def create_attention_fusion(document_dim: int = 128, neume_dim: int = 64) -> Model:
    """
    Create attention-based fusion module to combine document and neume pathways.

    Args:
        document_dim: Dimension of document features
        neume_dim: Dimension of neume features

    Returns:
        Fusion model that combines both pathways
    """

    # Inputs from both pathways
    document_input = Input(shape=(document_dim,), name="fusion_document_input")
    neume_input = Input(shape=(neume_dim,), name="fusion_neume_input")

    # Project both to same dimension for attention
    common_dim = 128

    doc_projected = Dense(common_dim, activation="relu", name="doc_projection")(
        document_input
    )

    neume_projected = Dense(common_dim, activation="relu", name="neume_projection")(
        neume_input
    )

    # Stack for multi-head attention
    # Shape: (batch_size, 2, common_dim)
    stacked_features = tf.stack([doc_projected, neume_projected], axis=1)

    # Multi-head attention to learn pathway importance
    attention_output = MultiHeadAttention(
        num_heads=4, key_dim=32, name="pathway_attention"
    )(stacked_features, stacked_features)

    # Global average pooling over the pathway dimension
    attention_pooled = tf.reduce_mean(attention_output, axis=1)

    # Add residual connection
    # Concatenate original features
    concatenated = Concatenate(name="feature_concat")([document_input, neume_input])
    residual_processed = Dense(
        common_dim, activation="relu", name="residual_projection"
    )(concatenated)

    # Combine attention output with residual
    fused_features = Add(name="attention_residual_add")(
        [attention_pooled, residual_processed]
    )

    # Layer normalization
    fused_features = LayerNormalization(name="fusion_layer_norm")(fused_features)

    # Final fusion processing
    fused_features = Dense(
        256, activation="relu", kernel_regularizer=l2(0.001), name="fusion_dense_1"
    )(fused_features)
    fused_features = BatchNormalization(name="fusion_bn_1")(fused_features)
    fused_features = Dropout(0.3, name="fusion_dropout_1")(fused_features)

    fused_features = Dense(
        128, activation="relu", kernel_regularizer=l2(0.001), name="fusion_dense_2"
    )(fused_features)
    fused_features = BatchNormalization(name="fusion_bn_2")(fused_features)
    fused_features = Dropout(0.2, name="fusion_dropout_2")(fused_features)

    # Create fusion model
    fusion_model = Model(
        inputs=[document_input, neume_input],
        outputs=fused_features,
        name="attention_fusion",
    )

    return fusion_model


def create_dual_pathway_model(
    architecture: str = "resnet50",
    use_features: bool = True,
    num_features: int = 6,
    num_classes: int = 4,
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    feature_names: Optional[List[str]] = None,
    dropout_rate: float = 0.3,
) -> Model:
    """
    Create the complete dual-pathway model for medieval manuscript classification.

    This is the main function that combines document and neume pathways with
    an attention-based fusion mechanism.

    Args:
        architecture: CNN backbone architecture ('resnet50', 'efficientnet', 'vgg16')
        use_features: Whether to use the neume pathway (extracted features)
        num_features: Number of extracted features for neume pathway
        num_classes: Number of output classes (4 for St.Gall, Hispanic, Beneventan, Square)
        input_shape: Shape of input images
        feature_names: Names of extracted features for documentation
        dropout_rate: Dropout rate for final classification layers

    Returns:
        Complete dual-pathway model
    """

    print(f"Creating dual-pathway model:")
    print(f"  Architecture: {architecture}")
    print(f"  Use features: {use_features}")
    print(f"  Input shape: {input_shape}")
    print(f"  Number of classes: {num_classes}")
    print(f"  Number of features: {num_features if use_features else 'N/A'}")

    # Create document pathway (always present)
    document_model = create_document_pathway(
        input_shape=input_shape,
        architecture=architecture,
        trainable=False,  # Start with frozen backbone
    )

    # Model inputs
    image_input = Input(shape=input_shape, name="image_input")

    # Get document features
    document_features = document_model(image_input)

    if use_features:
        # Create neume pathway
        neume_model = create_neume_pathway(
            num_features=num_features, feature_names=feature_names
        )

        # Feature input
        feature_input = Input(shape=(num_features,), name="feature_input")

        # Get neume features
        neume_features = neume_model(feature_input)

        # Create fusion module
        fusion_model = create_attention_fusion(
            document_dim=128,  # Output dim of document pathway
            neume_dim=64,  # Output dim of neume pathway
        )

        # Fuse both pathways
        fused_features = fusion_model([document_features, neume_features])

        # Model inputs include both image and features
        model_inputs = [image_input, feature_input]

        print("  Using dual-pathway architecture with attention fusion")

    else:
        # Use only document pathway
        fused_features = document_features
        model_inputs = image_input

        # Add some processing layers for single pathway
        fused_features = Dense(
            256,
            activation="relu",
            kernel_regularizer=l2(0.001),
            name="single_pathway_dense",
        )(fused_features)
        fused_features = BatchNormalization(name="single_pathway_bn")(fused_features)
        fused_features = Dropout(dropout_rate, name="single_pathway_dropout")(
            fused_features
        )

        print("  Using single document pathway")

    # Final classification layers
    classification_features = Dense(
        64,
        activation="relu",
        kernel_regularizer=l2(0.001),
        name="classification_dense_1",
    )(fused_features)
    classification_features = BatchNormalization(name="classification_bn_1")(
        classification_features
    )
    classification_features = Dropout(dropout_rate, name="classification_dropout_1")(
        classification_features
    )

    classification_features = Dense(
        32,
        activation="relu",
        kernel_regularizer=l2(0.001),
        name="classification_dense_2",
    )(classification_features)
    classification_features = BatchNormalization(name="classification_bn_2")(
        classification_features
    )
    classification_features = Dropout(
        dropout_rate / 2, name="classification_dropout_2"
    )(classification_features)

    # Final output layer
    predictions = Dense(num_classes, activation="softmax", name="predictions")(
        classification_features
    )

    # Create the complete model
    model = Model(
        inputs=model_inputs,
        outputs=predictions,
        name="dual_pathway_manuscript_classifier",
    )

    # STORE DOCUMENT MODEL FOR FINE-TUNING ACCESS
    model.document_model = document_model

    return model


def get_model_summary(model: Model, show_shapes: bool = True) -> str:
    """
    Get a detailed summary of the model architecture.

    Args:
        model: The model to summarize
        show_shapes: Whether to show layer shapes

    Returns:
        String containing model summary
    """
    import io
    import sys

    # Capture model summary
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()

    model.summary(show_trainable=True, expand_nested=True)

    sys.stdout = old_stdout
    summary = buffer.getvalue()

    return summary


def visualize_model_architecture(
    model: Model, save_path: str = "model_architecture.png"
) -> None:
    """
    Create a visualization of the model architecture.

    Args:
        model: The model to visualize
        save_path: Path to save the visualization
    """
    try:
        tf.keras.utils.plot_model(
            model,
            to_file=save_path,
            show_shapes=True,
            show_layer_names=True,
            rankdir="TB",
            expand_nested=True,
            dpi=150,
        )
        print(f"Model architecture saved to: {save_path}")
    except Exception as e:
        print(f"Could not create model visualization: {e}")


# Example usage and testing
if __name__ == "__main__":
    print("Testing dual-pathway model creation...")

    # Test 4-class model with features
    model_with_features = create_dual_pathway_model(
        architecture="resnet50",
        use_features=True,
        num_features=6,
        num_classes=4,
        feature_names=[
            "staffline_confidence",
            "text_ratio",
            "top_margin",
            "bottom_margin",
            "left_margin",
            "right_margin",
        ],
    )

    print("\nModel with features:")
    print(f"Total parameters: {model_with_features.count_params():,}")
    print(
        f"Trainable parameters: {sum([tf.size(w) for w in model_with_features.trainable_weights]):,}"
    )

    # Test single pathway model
    model_single = create_dual_pathway_model(
        architecture="resnet50", use_features=False, num_classes=4
    )

    print("\nSingle pathway model:")
    print(f"Total parameters: {model_single.count_params():,}")
    print(
        f"Trainable parameters: {sum([tf.size(w) for w in model_single.trainable_weights]):,}"
    )

    # Test model compilation
    model_with_features.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    print("\n✅ Model creation and compilation successful!")

    # Visualize if requested
    # visualize_model_architecture(model_with_features, 'dual_pathway_architecture.png')
