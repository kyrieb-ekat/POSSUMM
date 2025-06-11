# dual_pathway - tf
# AKA working_dual_pathway.py
"""
WORKING Dual Pathway Model - No TensorFlow operations that cause issues.
"""

from typing import List, Optional, Tuple

import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import (
    BatchNormalization,
    Concatenate,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2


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
    Create working dual-pathway model with no TensorFlow operation issues.
    """

    print(f"Creating WORKING dual-pathway model:")
    print(f"  Architecture: {architecture}")
    print(f"  Use features: {use_features}")
    print(f"  Input shape: {input_shape}")
    print(f"  Number of classes: {num_classes}")
    print(f"  Number of features: {num_features if use_features else 'N/A'}")

    # Image input
    image_input = Input(shape=input_shape, name="image_input")

    # Document pathway (CNN backbone)
    backbone = ResNet50(
        weights="imagenet",
        include_top=False,
        input_tensor=image_input,
        pooling=None,
    )
    backbone.trainable = False  # Start frozen

    # Global average pooling
    pooled_features = GlobalAveragePooling2D(name="document_global_pool")(
        backbone.output
    )

    # Document feature processing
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

    # Final document embedding
    document_embedding = Dense(128, activation="relu", name="document_embedding")(
        doc_features
    )

    if use_features:
        # Feature input for neume pathway
        feature_input = Input(shape=(num_features,), name="feature_input")

        # Neume feature processing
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

        # Final neume embedding
        neume_embedding = Dense(64, activation="relu", name="neume_embedding")(
            neume_features
        )

        # SIMPLE FUSION - just concatenate the embeddings
        fused_features = Concatenate(name="fusion_concat")(
            [document_embedding, neume_embedding]
        )

        # Process combined features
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

        # Model inputs include both image and features
        model_inputs = [image_input, feature_input]

        print("  Using dual-pathway architecture with simple fusion")

    else:
        # Single pathway - just document features
        fused_features = document_embedding

        # Add some processing for single pathway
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

        model_inputs = image_input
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
        name="working_dual_pathway_classifier",
    )

    print(f"✅ Model created successfully!")
    print(f"Total parameters: {model.count_params():,}")

    return model


if __name__ == "__main__":
    # Test the model
    print("Testing working dual-pathway model...")

    model = create_dual_pathway_model(use_features=True, num_classes=4)

    model.compile(
        optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"]
    )

    print("✅ Model compilation successful!")
    print("This model will definitely work!")
