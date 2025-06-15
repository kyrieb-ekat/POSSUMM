import os
from typing import Any, Dict, List, Optional, Tuple, Union

import config  # Still need config for IMAGE_SIZE, CLASS_NAMES
import numpy as np
import tensorflow as tf


# Helper function to load and preprocess images
def load_image_and_preprocess(
    image_path, target_size: Tuple[int, int] = config.IMAGE_SIZE
):
    """
    Loads an image from a given path, decodes it, resizes it, and normalizes pixel values.

    Args:
        image_path (tf.Tensor): The path to the image file.
        target_size (Tuple[int, int]): The desired target size (height, width) for the image.

    Returns:
        tf.Tensor: The preprocessed image tensor.
    """
    img = tf.io.read_file(image_path)
    img = tf.image.decode_jpeg(
        img, channels=3
    )  # Assuming JPEG; adjust for other formats if needed
    img = tf.image.resize(img, target_size)
    img = tf.cast(img, tf.float32) / 255.0  # Normalize to [0, 1]
    return img


# Helper function to extract features from the database
def extract_features_from_db(
    features_db: Dict[str, Any],
    image_paths: List[str],
    expected_feature_dim: Optional[int],
) -> np.ndarray:
    """
    Extracts feature vectors for a list of image paths from the provided features database.

    Args:
        features_db (Dict[str, Any]): The database containing extracted features.
        image_paths (List[str]): A list of image file paths.
        expected_feature_dim (Optional[int]): The expected dimension of the feature vector.

    Returns:
        np.ndarray: A NumPy array containing the feature vectors.
    """
    features_list = []
    # If no expected_feature_dim is provided, and we need to append zeros, this can still be an issue.
    # The calling function (train_dual_pathway_with_kfold) should ensure it passes a valid dimension if use_features is True.
    if expected_feature_dim is None or expected_feature_dim <= 0:
        # If no dimension is expected or it's zero, just return an empty array if features are explicitly not needed
        # This case implies use_features might be False, or features_db is empty.
        return np.empty((len(image_paths), 0), dtype=np.float32)

    for img_path in image_paths:
        found_feature = False
        for db_key in features_db.keys():
            if img_path.endswith(
                db_key
            ):  # Simple check if the path ends with the db key
                features_list.append(
                    features_db[db_key]["features_vector"]
                )  # Assuming 'features_vector' key
                found_feature = True
                break
        if not found_feature:
            print(
                f"Warning: Features for {img_path} not found in DB. Appending zeros of dimension {expected_feature_dim}."
            )
            features_list.append(np.zeros(expected_feature_dim, dtype=np.float32))

    if not features_list:
        return np.empty((0, expected_feature_dim), dtype=np.float32)

    return np.array(features_list, dtype=np.float32)


def verify_data_directories(*dirs: str) -> None:
    """
    Verifies that the provided directories exist.

    Args:
        *dirs: Variable number of directory paths to check.
    """
    for d in dirs:
        if not os.path.isdir(d):
            print(f"Warning: Data directory not found: {d}")


# The unified dataset creation function
def create_dataset(
    source_data: Union[str, Tuple[List[str], List[int], Optional[List[List[float]]]]],
    features_db: Optional[Dict[str, Any]] = None,
    batch_size: int = 32,
    is_training: bool = True,
    use_features: bool = True,
    num_features: Optional[int] = None,  # <--- NEW PARAMETER HERE
    return_raw_data_metadata: bool = False,
) -> Union[
    Tuple[tf.data.Dataset, int],
    Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], int],
]:
    """
    Creates a TensorFlow Dataset, either by loading from a directory
    or from provided lists of image paths, labels, and features.

    Args:
        source_data: Directory path (str) to load from, or a tuple
                     (image_paths_list, labels_list, features_list) to build from.
        features_db: Database of extracted features (required if use_features is True
                     and source_data is a directory path).
        batch_size: Batch size for the dataset.
        is_training: Whether this is for training (enables shuffling and repeating).
        use_features: Whether to include features in the dataset.
        num_features: The expected dimension of the feature vector. Required if use_features is True.
                      If 0, an empty feature pathway will be created.
        return_raw_data_metadata: If True, returns raw numpy arrays of (paths, labels, features, count)
                                  when source_data is a directory path.

    Returns:
        If return_raw_data_metadata is True: Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], int]
        Else: Tuple[tf.data.Dataset, int]
    """

    image_paths_np = None
    labels_np = None
    features_np = None
    total_samples = 0

    # Validate num_features if features are to be used
    if use_features and (
        num_features is None or num_features < 0
    ):  # Allow num_features=0 for empty pathway
        raise ValueError(
            "When use_features is True, num_features must be a non-negative integer."
        )

    # --- Step 1: Load/Prepare Raw Data ---
    if isinstance(source_data, str):  # Loading from directory (initial load)
        image_dir = source_data
        if not os.path.exists(image_dir):
            print(f"Warning: Image directory {image_dir} does not exist.")
            if return_raw_data_metadata:
                # Need a default feature dimension for empty array if use_features is true
                default_feature_dim_for_empty = (
                    num_features if num_features is not None else 0
                )
                return (
                    np.array([]),
                    np.array([]),
                    np.empty((0, default_feature_dim_for_empty), dtype=np.float32),
                    0,
                )
            else:
                dummy_img = tf.zeros(config.IMAGE_SIZE + (3,), dtype=tf.float32)
                dummy_feature = tf.zeros(
                    num_features if num_features is not None else 0, dtype=tf.float32
                )
                if use_features:
                    empty_ds = tf.data.Dataset.from_tensors(
                        ((dummy_img, dummy_feature), 0)
                    ).filter(lambda x, y: False)
                else:
                    empty_ds = tf.data.Dataset.from_tensors((dummy_img, 0)).filter(
                        lambda x, y: False
                    )
                return empty_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), 0

        raw_image_paths = []
        raw_labels = []

        class_names_in_dir = sorted(
            [
                d
                for d in os.listdir(image_dir)
                if os.path.isdir(os.path.join(image_dir, d))
            ]
        )

        expected_class_labels = (
            config.CLASS_NAMES
        )  # <--- CORRECTED: Using config.CLASS_NAMES
        class_to_idx = {name: i for i, name in enumerate(expected_class_labels)}

        for class_name in class_names_in_dir:
            class_path = os.path.join(image_dir, class_name)
            class_idx = class_to_idx.get(class_name)

            if class_idx is None:
                print(
                    f"Skipping directory '{class_name}' as it's not one of the {len(expected_class_labels)} expected classes from config.CLASS_NAMES: {expected_class_labels}."
                )
                continue

            for img_file in os.listdir(class_path):
                if img_file.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
                ):
                    img_full_path = os.path.join(class_path, img_file)
                    raw_image_paths.append(img_full_path)
                    raw_labels.append(class_idx)

        image_paths_np = np.array(raw_image_paths)
        labels_np = np.array(raw_labels, dtype=np.int32)
        total_samples = len(image_paths_np)

        if use_features and features_db:
            features_np = extract_features_from_db(
                features_db, image_paths_np.tolist(), num_features
            )  # <--- PASSED num_features
        elif use_features and num_features is not None:
            # Create an empty feature array of the specified dimension if features are used but no DB
            features_np = np.empty((total_samples, num_features), dtype=np.float32)
        else:  # use_features is False
            features_np = np.empty(
                (total_samples, 0), dtype=np.float32
            )  # Empty features array

        if total_samples == 0:
            print(f"No images found in {image_dir} for dataset creation.")
            default_feature_dim_for_empty = (
                num_features if num_features is not None else 0
            )
            if return_raw_data_metadata:
                return (
                    np.array([]),
                    np.array([]),
                    np.empty((0, default_feature_dim_for_empty), dtype=np.float32),
                    0,
                )
            else:
                dummy_img = tf.zeros(config.IMAGE_SIZE + (3,), dtype=tf.float32)
                dummy_feature = tf.zeros(
                    default_feature_dim_for_empty, dtype=tf.float32
                )
                if use_features:
                    empty_ds = tf.data.Dataset.from_tensors(
                        ((dummy_img, dummy_feature), 0)
                    ).filter(lambda x, y: False)
                else:
                    empty_ds = tf.data.Dataset.from_tensors((dummy_img, 0)).filter(
                        lambda x, y: False
                    )
                return empty_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), 0

        if return_raw_data_metadata:
            return image_paths_np, labels_np, features_np, total_samples

    elif (
        isinstance(source_data, tuple) and len(source_data) >= 2
    ):  # Building from provided lists (for K-fold folds)
        image_paths_list, labels_list = source_data[0], source_data[1]
        features_list = source_data[2] if len(source_data) > 2 else None

        image_paths_np = np.array(image_paths_list)
        labels_np = np.array(labels_list, dtype=np.int32)
        if features_list is not None and len(features_list) > 0:
            features_np = np.array(features_list, dtype=np.float32)
            # Verify passed num_features matches actual features if provided
            if num_features is not None and features_np.shape[1] != num_features:
                print(
                    f"Warning: Provided features have dimension {features_np.shape[1]}, but num_features was set to {num_features}. Using actual dimension."
                )
                num_features = features_np.shape[
                    1
                ]  # Update num_features to match actual
        elif use_features and num_features is not None:
            features_np = np.empty(
                (len(labels_np), num_features), dtype=np.float32
            )  # <--- PASSED num_features
        else:
            features_np = np.empty(
                (len(labels_np), 0), dtype=np.float32
            )  # Default empty features

        total_samples = len(image_paths_np)

        if total_samples == 0:
            print("Warning: Attempted to create dataset from empty lists.")
            dummy_img = tf.zeros(config.IMAGE_SIZE + (3,), dtype=tf.float32)
            dummy_feature = tf.zeros(
                num_features if num_features is not None else 0, dtype=tf.float32
            )
            if use_features:
                empty_ds = tf.data.Dataset.from_tensors(
                    ((dummy_img, dummy_feature), 0)
                ).filter(lambda x, y: False)
            else:
                empty_ds = tf.data.Dataset.from_tensors((dummy_img, 0)).filter(
                    lambda x, y: False
                )
            return empty_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE), 0

    else:
        raise ValueError(
            "source_data must be a directory path (str) or a tuple of (image_paths_list, labels_list, [features_list])"
        )

    # --- Step 2: Build the tf.data.Dataset from processed numpy arrays ---
    path_ds = tf.data.Dataset.from_tensor_slices(image_paths_np)
    image_ds = path_ds.map(
        lambda x: load_image_and_preprocess(x, target_size=config.IMAGE_SIZE),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    label_ds = tf.data.Dataset.from_tensor_slices(labels_np)

    # Use the actual dimension of features_np if it's not zero, otherwise use num_features
    actual_feature_dim_for_ds_creation = (
        features_np.shape[1]
        if features_np.shape[1] > 0
        else (num_features if num_features is not None else 0)
    )

    if (
        use_features and actual_feature_dim_for_ds_creation > 0
    ):  # Check if features are actually present (dimension > 0)
        features_ds = tf.data.Dataset.from_tensor_slices(features_np)
        dataset = tf.data.Dataset.zip(((image_ds, features_ds), label_ds))
        print(
            f"Created dual-pathway dataset with images and {actual_feature_dim_for_ds_creation} features."
        )
    else:
        dataset = tf.data.Dataset.zip((image_ds, label_ds))
        print("Created single-pathway dataset with images only.")

    if is_training:
        dataset = dataset.shuffle(
            buffer_size=total_samples if total_samples > 0 else 1024
        )
        dataset = dataset.repeat()

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return dataset, total_samples
