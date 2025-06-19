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
