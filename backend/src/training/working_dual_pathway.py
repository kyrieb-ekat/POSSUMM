from typing import Optional, Tuple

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


def create_dual_pathway_model(
    architecture: str,
    use_features: bool,
    num_features: Optional[int],
    num_classes: int,
    input_shape: Tuple[int, int, int],
) -> tf.keras.Model:
    """
    Creates a dual-pathway model combining a CNN for image data
    and a dense network for numerical features.

    Args:
        architecture (str): The CNN architecture to use (e.g., 'resnet50').
        use_features (bool): Whether to include the feature pathway.
        num_features (Optional[int]): The dimension of the numerical feature vector.
                                      Required if use_features is True.
                                      If 0, the feature pathway will effectively be skipped.
        num_classes (int): The number of output classes.
        input_shape (Tuple[int, int, int]): The shape of the image input (height, width, channels).

    Returns:
        tf.keras.Model: The compiled dual-pathway Keras model.
    """

    # --- Image Pathway ---
    image_input = Input(shape=input_shape, name="image_input")

    if architecture.lower() == "resnet50":
        # Instantiate ResNet50 without pooling here.
        # We'll add GlobalAveragePooling2D explicitly as a separate layer.
        base_cnn_model = ResNet50(
            include_top=False,
            weights="imagenet",
            input_tensor=image_input,  # Use image_input as the direct input to ResNet50
            pooling=None,  # <--- Set pooling to None here
            name="resnet50_backbone",  # <--- This is the crucial name for retrieval
        )
    # elif architecture.lower() == "vgg16":
    #     base_cnn_model = VGG16(
    #         include_top=False,
    #         weights="imagenet",
    #         input_tensor=image_input,
    #         pooling=None, # Set pooling to None
    #         name="vgg16_backbone"
    #     )
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")

    # Freeze the base CNN model for initial training
    base_cnn_model.trainable = False

    # Apply global average pooling *after* the base CNN model
    # This creates a distinct pooling layer that consolidates the features.
    x_image = base_cnn_model.output  # Get the output tensor from the base_cnn_model
    image_features = GlobalAveragePooling2D(name="image_global_average_pooling")(
        x_image
    )

    # --- Feature Pathway ---
    feature_input = None
    x_features = None
    if use_features and num_features and num_features > 0:
        feature_input = Input(shape=(num_features,), name="feature_input")
        # Add dense layers for features
        x_features = Dense(256, activation="relu", name="features_dense_1")(
            feature_input
        )
        x_features = BatchNormalization(name="features_bn_1")(x_features)
        x_features = Dropout(0.5, name="features_dropout_1")(x_features)
        x_features = Dense(128, activation="relu", name="features_dense_2")(x_features)
        x_features = BatchNormalization(name="features_bn_2")(x_features)
        x_features = Dropout(0.5, name="features_dropout_2")(x_features)

    # --- Combining Pathways and Classification Head ---
    inputs_list = [image_input]  # Always start with image input

    if use_features and num_features and num_features > 0:
        # If features are used, concatenate image features and processed numerical features
        combined_features = Concatenate(name="combined_features")(
            [image_features, x_features]
        )
        inputs_list.append(feature_input)  # Add feature input to the list
    else:
        # If no features, the image features alone go to the classification head
        combined_features = image_features

    # Add classification head
    x = Dense(512, activation="relu", name="classification_dense_1")(combined_features)
    x = BatchNormalization(name="classification_bn_1")(x)
    x = Dropout(0.5, name="classification_dropout_1")(x)
    x = Dense(256, activation="relu", name="classification_dense_2")(x)
    x = BatchNormalization(name="classification_bn_2")(x)
    x = Dropout(0.5, name="classification_dropout_2")(x)

    predictions = Dense(num_classes, activation="softmax", name="predictions")(x)

    # Create the model with appropriate inputs (list for dual, single for image only)
    model = tf.keras.Model(
        inputs=inputs_list, outputs=predictions, name="dual_pathway_classifier"
    )

    return model
