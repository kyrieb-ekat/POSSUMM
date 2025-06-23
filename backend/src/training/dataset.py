"""
Enhanced Dataset Module for POSSUMM Universal Fusion System

This module provides comprehensive dataset creation and management for the
multi-scale manuscript classification system, supporting both global and local
pathways with robust feature integration.

Key Features:
- Support for global/local/combined dataset types
- Robust feature database integration
- Automatic batch size optimization
- Enhanced error handling and validation
- Performance monitoring and optimization
"""

import os
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import tensorflow as tf

# Import config - ensure this path is correct for your setup
try:
    import config
except ImportError:
    # Fallback config if import fails
    class Config:
        IMAGE_SIZE = (224, 224)
        CLASS_NAMES = ["St. Gall", "Hispanic", "Beneventan", "Square"]
        BATCH_SIZE = 32

    config = Config()


class DatasetManager:
    """
    Enhanced dataset manager for POSSUMM manuscript classification.

    Handles creation and management of datasets for both global and local
    pathways with integrated feature extraction and robust error handling.
    """

    def __init__(
        self,
        use_features: bool = True,
        num_features: Optional[int] = 6,
        dataset_type: str = "combined",
        enable_validation: bool = True,
    ):
        """
        Initialize the dataset manager.

        Args:
            use_features: Whether to include extracted features
            num_features: Expected number of features per sample
            dataset_type: Type of dataset ("global", "local", "combined")
            enable_validation: Enable comprehensive data validation
        """
        self.use_features = use_features
        self.num_features = num_features or 0
        self.dataset_type = dataset_type
        self.enable_validation = enable_validation

        # Cache for performance optimization
        self._dataset_cache = {}
        self._feature_stats = {}

        print(f"📊 DatasetManager initialized:")
        print(f"   Dataset type: {dataset_type}")
        print(f"   Use features: {use_features}")
        print(f"   Feature dimension: {self.num_features}")
        print(f"   Validation enabled: {enable_validation}")

    def load_and_preprocess_image(
        self, image_path: tf.Tensor, target_size: Tuple[int, int] = None
    ) -> tf.Tensor:
        """
        Load and preprocess a single image with robust error handling.

        Args:
            image_path: Path to the image file
            target_size: Target size for resizing (defaults to config.IMAGE_SIZE)

        Returns:
            Preprocessed image tensor
        """
        if target_size is None:
            target_size = config.IMAGE_SIZE

        # Read file with error handling
        img = tf.io.read_file(image_path)

        # Decode image (supports JPEG, PNG)
        img = tf.cond(
            tf.strings.regex_full_match(tf.strings.lower(image_path), r".*\.(png)$"),
            lambda: tf.image.decode_png(img, channels=3),
            lambda: tf.image.decode_jpeg(img, channels=3),
        )

        # Resize to target size
        img = tf.image.resize(img, target_size, method="bicubic")

        # Normalize to [0, 1]
        img = tf.cast(img, tf.float32) / 255.0

        # Add basic augmentation for training (handled at dataset level)
        return img

    def extract_features_from_database(
        self,
        features_db: Dict[str, Any],
        image_paths: List[str],
        validate_features: bool = True,
    ) -> np.ndarray:
        """
        Extract feature vectors from the features database with validation.

        Args:
            features_db: Features database from preprocessing
            image_paths: List of image file paths
            validate_features: Whether to validate feature consistency

        Returns:
            Array of feature vectors
        """
        if not self.use_features or self.num_features == 0:
            return np.empty((len(image_paths), 0), dtype=np.float32)

        features_list = []
        missing_features = []
        invalid_features = []

        for img_path in image_paths:
            found_feature = False

            # Try multiple matching strategies
            for db_key in features_db.keys():
                if (
                    img_path.endswith(db_key)
                    or os.path.basename(img_path) == os.path.basename(db_key)
                    or db_key.endswith(os.path.basename(img_path))
                ):
                    try:
                        feature_data = features_db[db_key]

                        # Extract feature vector
                        if "features_vector" in feature_data:
                            feature_vector = feature_data["features_vector"]
                        else:
                            # Fallback: construct from individual features
                            feature_vector = [
                                feature_data.get("staffline_confidence", 0.0),
                                feature_data.get("layout_features", {}).get(
                                    "text_ratio", 0.0
                                ),
                                feature_data.get("layout_features", {}).get(
                                    "top_margin", 0.0
                                ),
                                feature_data.get("layout_features", {}).get(
                                    "bottom_margin", 0.0
                                ),
                                feature_data.get("layout_features", {}).get(
                                    "left_margin", 0.0
                                ),
                                feature_data.get("layout_features", {}).get(
                                    "right_margin", 0.0
                                ),
                            ]

                        # Validate feature vector
                        feature_vector = np.array(feature_vector, dtype=np.float32)

                        if (
                            validate_features
                            and len(feature_vector) != self.num_features
                        ):
                            if len(feature_vector) < self.num_features:
                                # Pad with zeros
                                padding = np.zeros(
                                    self.num_features - len(feature_vector)
                                )
                                feature_vector = np.concatenate(
                                    [feature_vector, padding]
                                )
                            else:
                                # Truncate to expected size
                                feature_vector = feature_vector[: self.num_features]

                            invalid_features.append(img_path)

                        features_list.append(feature_vector)
                        found_feature = True
                        break

                    except Exception as e:
                        print(f"Warning: Error processing features for {img_path}: {e}")
                        continue

            if not found_feature:
                # Create zero vector for missing features
                zero_vector = np.zeros(self.num_features, dtype=np.float32)
                features_list.append(zero_vector)
                missing_features.append(img_path)

        # Report feature extraction statistics
        if missing_features:
            print(
                f"⚠️  Missing features for {len(missing_features)} samples (filled with zeros)"
            )
            if len(missing_features) <= 5:
                for path in missing_features:
                    print(f"   - {os.path.basename(path)}")

        if invalid_features:
            print(
                f"⚠️  Invalid feature dimensions for {len(invalid_features)} samples (corrected)"
            )

        # Convert to numpy array
        if not features_list:
            return np.empty((0, self.num_features), dtype=np.float32)

        features_array = np.stack(features_list)

        # Store feature statistics for monitoring
        self._feature_stats = {
            "mean": np.mean(features_array, axis=0),
            "std": np.std(features_array, axis=0),
            "min": np.min(features_array, axis=0),
            "max": np.max(features_array, axis=0),
            "missing_count": len(missing_features),
            "total_samples": len(image_paths),
        }

        print(
            f"✅ Extracted {features_array.shape[0]} feature vectors of dimension {features_array.shape[1]}"
        )
        return features_array

    def create_dataset_from_directory(
        self,
        image_dir: str,
        features_db: Optional[Dict[str, Any]] = None,
        batch_size: int = 32,
        is_training: bool = True,
        cache_dataset: bool = True,
    ) -> Tuple[tf.data.Dataset, int]:
        """
        Create dataset from directory structure with enhanced features.

        Args:
            image_dir: Directory containing class subdirectories
            features_db: Features database from preprocessing
            batch_size: Batch size for the dataset
            is_training: Whether this is for training (enables augmentation)
            cache_dataset: Whether to cache the dataset for performance

        Returns:
            Tuple of (dataset, total_samples)
        """
        # Check cache first
        cache_key = f"{image_dir}_{batch_size}_{is_training}_{self.use_features}"
        if cache_dataset and cache_key in self._dataset_cache:
            print(f"📦 Using cached dataset for {image_dir}")
            return self._dataset_cache[cache_key]

        # Validate directory exists
        if not os.path.exists(image_dir):
            print(f"❌ Image directory not found: {image_dir}")
            return self._create_empty_dataset(batch_size), 0

        # Collect image paths and labels
        image_paths = []
        labels = []

        # Get expected classes from config
        expected_classes = [
            name.lower().replace(" ", "_").replace(".", "_")
            for name in config.CLASS_NAMES
        ]
        class_to_idx = {name: idx for idx, name in enumerate(expected_classes)}

        # Scan directory structure
        class_counts = {}
        for class_dir in os.listdir(image_dir):
            class_path = os.path.join(image_dir, class_dir)
            if not os.path.isdir(class_path):
                continue

            class_name = class_dir.lower()
            class_idx = class_to_idx.get(class_name)

            if class_idx is None:
                print(f"⚠️  Skipping unknown class: {class_name}")
                continue

            # Collect image files
            image_files = []
            for file_name in os.listdir(class_path):
                if file_name.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".tiff", ".tif")
                ) and not file_name.startswith("."):
                    image_files.append(os.path.join(class_path, file_name))

            # Add to dataset
            image_paths.extend(image_files)
            labels.extend([class_idx] * len(image_files))
            class_counts[class_name] = len(image_files)

        total_samples = len(image_paths)

        if total_samples == 0:
            print(f"❌ No valid images found in {image_dir}")
            return self._create_empty_dataset(batch_size), 0

        # Print dataset statistics
        print(f"📊 Dataset statistics for {os.path.basename(image_dir)}:")
        print(f"   Total samples: {total_samples}")
        for class_name, count in class_counts.items():
            percentage = (count / total_samples) * 100
            print(f"   {class_name.title()}: {count} ({percentage:.1f}%)")

        # Convert to numpy arrays
        image_paths_np = np.array(image_paths)
        labels_np = np.array(labels, dtype=np.int32)

        # Extract features if enabled
        features_np = None
        if self.use_features and features_db:
            features_np = self.extract_features_from_database(
                features_db, image_paths, validate_features=True
            )
        elif self.use_features:
            features_np = np.zeros((total_samples, self.num_features), dtype=np.float32)
            print("⚠️  No features database provided, using zero vectors")

        # Create TensorFlow dataset
        dataset = self._build_tf_dataset(
            image_paths_np, labels_np, features_np, batch_size, is_training
        )

        # Cache the dataset if requested
        if cache_dataset:
            self._dataset_cache[cache_key] = (dataset, total_samples)

        return dataset, total_samples

    def create_dataset_from_arrays(
        self,
        image_paths: np.ndarray,
        labels: np.ndarray,
        features: Optional[Union[np.ndarray, List]] = None,
        batch_size: int = 32,
        is_training: bool = True,
    ) -> Tuple[tf.data.Dataset, int]:
        """
        Create dataset from numpy arrays (for K-fold splits).

        Args:
            image_paths: Array of image file paths
            labels: Array of class labels
            features: Array of feature vectors (optional) - can be list or numpy array
            batch_size: Batch size for the dataset
            is_training: Whether this is for training

        Returns:
            Tuple of (dataset, total_samples)
        """
        total_samples = len(image_paths)

        if total_samples == 0:
            return self._create_empty_dataset(batch_size), 0

        # Convert features to numpy array if it's a list
        if features is not None:
            if isinstance(features, list):
                features = np.array(features, dtype=np.float32)
            elif isinstance(features, np.ndarray):
                features = features.astype(np.float32)

        # Validate feature dimensions
        if self.use_features and features is not None:
            if features.shape[1] != self.num_features:
                print(
                    f"⚠️  Feature dimension mismatch: expected {self.num_features}, got {features.shape[1]}"
                )
                # Update num_features to match actual data
                self.num_features = features.shape[1]
                print(f"   Updating num_features to {self.num_features}")

        # Create TensorFlow dataset
        dataset = self._build_tf_dataset(
            image_paths, labels, features, batch_size, is_training
        )

        return dataset, total_samples

    def _build_tf_dataset(
        self,
        image_paths: np.ndarray,
        labels: np.ndarray,
        features: Optional[np.ndarray],
        batch_size: int,
        is_training: bool,
    ) -> tf.data.Dataset:
        """
        Build TensorFlow dataset from numpy arrays.

        Args:
            image_paths: Array of image paths
            labels: Array of labels
            features: Array of features (optional)
            batch_size: Batch size
            is_training: Whether for training

        Returns:
            TensorFlow dataset
        """
        # Create path and label datasets
        path_ds = tf.data.Dataset.from_tensor_slices(image_paths)
        label_ds = tf.data.Dataset.from_tensor_slices(labels)

        # Load and preprocess images
        image_ds = path_ds.map(
            self.load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE
        )

        # Handle features
        if self.use_features and features is not None and features.shape[1] > 0:
            feature_ds = tf.data.Dataset.from_tensor_slices(features)
            # Combine image and features
            combined_ds = tf.data.Dataset.zip(((image_ds, feature_ds), label_ds))
            print(f"📊 Created dual-pathway dataset with {features.shape[1]} features")
        else:
            # Image-only dataset
            combined_ds = tf.data.Dataset.zip((image_ds, label_ds))
            print("📊 Created single-pathway (image-only) dataset")

        # Apply training-specific transformations
        if is_training:
            # Shuffle with large buffer
            combined_ds = combined_ds.shuffle(
                buffer_size=min(10000, len(image_paths)), reshuffle_each_iteration=True
            )
            # Repeat indefinitely for training
            combined_ds = combined_ds.repeat()

        # Batch and prefetch
        combined_ds = combined_ds.batch(batch_size, drop_remainder=is_training)
        combined_ds = combined_ds.prefetch(tf.data.AUTOTUNE)

        return combined_ds

    def _create_empty_dataset(self, batch_size: int) -> tf.data.Dataset:
        """Create an empty dataset with correct structure."""
        dummy_img = tf.zeros(config.IMAGE_SIZE + (3,), dtype=tf.float32)
        dummy_label = tf.constant(0, dtype=tf.int32)

        if self.use_features and self.num_features > 0:
            dummy_feature = tf.zeros(self.num_features, dtype=tf.float32)
            empty_ds = tf.data.Dataset.from_tensors(
                ((dummy_img, dummy_feature), dummy_label)
            ).filter(lambda x, y: False)
        else:
            empty_ds = tf.data.Dataset.from_tensors((dummy_img, dummy_label)).filter(
                lambda x, y: False
            )

        return empty_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    def get_feature_statistics(self) -> Dict[str, Any]:
        """Get statistics about extracted features."""
        return self._feature_stats.copy()

    def validate_dataset(self, dataset: tf.data.Dataset, expected_samples: int) -> bool:
        """
        Validate dataset structure and content.

        Args:
            dataset: Dataset to validate
            expected_samples: Expected number of samples

        Returns:
            True if validation passes
        """
        if not self.enable_validation:
            return True

        try:
            # Check dataset structure
            for batch in dataset.take(1):
                if self.use_features:
                    (images, features), labels = batch
                    print(f"✅ Validation: Dual-pathway batch structure")
                    print(f"   Images: {images.shape}")
                    print(f"   Features: {features.shape}")
                    print(f"   Labels: {labels.shape}")

                    # Validate feature dimension
                    if features.shape[-1] != self.num_features:
                        print(
                            f"❌ Feature dimension mismatch: {features.shape[-1]} != {self.num_features}"
                        )
                        return False
                else:
                    images, labels = batch
                    print(f"✅ Validation: Single-pathway batch structure")
                    print(f"   Images: {images.shape}")
                    print(f"   Labels: {labels.shape}")

                # Validate image dimensions
                expected_shape = config.IMAGE_SIZE + (3,)
                if images.shape[1:] != expected_shape:
                    print(
                        f"❌ Image shape mismatch: {images.shape[1:]} != {expected_shape}"
                    )
                    return False

                return True

        except Exception as e:
            print(f"❌ Dataset validation failed: {e}")
            return False

        return True


# Legacy function for backward compatibility - FIXED SIGNATURE
def create_dataset(
    source_data: Union[str, Tuple[List[str], List[int], Optional[List[List[float]]]]],
    features_db: Optional[Dict[str, Any]] = None,
    batch_size: int = 32,
    is_training: bool = True,
    use_features: bool = True,
    num_features: Optional[int] = None,
    return_raw_data_metadata: bool = False,
) -> Union[
    Tuple[tf.data.Dataset, int],
    Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], int],
]:
    """
    Legacy function for backward compatibility with dual_path_training.py.

    Matches the exact signature expected by the training script.
    """
    # Handle num_features
    if num_features is None:
        num_features = 6 if use_features else 0

    manager = DatasetManager(
        use_features=use_features, num_features=num_features, dataset_type="combined"
    )

    # Handle different source_data types
    if isinstance(source_data, str):
        # Directory path - use create_dataset_from_directory
        if return_raw_data_metadata:
            # For raw metadata, we need to load data first
            image_paths = []
            labels = []

            # Collect data similar to original logic
            if not os.path.exists(source_data):
                if return_raw_data_metadata:
                    return (
                        np.array([]),
                        np.array([]),
                        np.empty((0, num_features), dtype=np.float32),
                        0,
                    )
                else:
                    return manager._create_empty_dataset(batch_size), 0

            # Scan directory
            expected_classes = [
                name.lower().replace(" ", "_").replace(".", "_")
                for name in config.CLASS_NAMES
            ]
            class_to_idx = {name: idx for idx, name in enumerate(expected_classes)}

            for class_dir in os.listdir(source_data):
                class_path = os.path.join(source_data, class_dir)
                if not os.path.isdir(class_path):
                    continue

                class_name = class_dir.lower()
                class_idx = class_to_idx.get(class_name)

                if class_idx is None:
                    continue

                for file_name in os.listdir(class_path):
                    if file_name.lower().endswith(
                        (".jpg", ".jpeg", ".png", ".tiff", ".tif")
                    ) and not file_name.startswith("."):
                        image_paths.append(os.path.join(class_path, file_name))
                        labels.append(class_idx)

            # Extract features
            features_array = None
            if use_features and features_db:
                features_array = manager.extract_features_from_database(
                    features_db, image_paths, validate_features=True
                )
            elif use_features:
                features_array = np.zeros(
                    (len(image_paths), num_features), dtype=np.float32
                )
            else:
                features_array = np.empty((len(image_paths), 0), dtype=np.float32)

            return (
                np.array(image_paths),
                np.array(labels, dtype=np.int32),
                features_array,
                len(image_paths),
            )
        else:
            # Regular dataset creation
            return manager.create_dataset_from_directory(
                image_dir=source_data,
                features_db=features_db,
                batch_size=batch_size,
                is_training=is_training,
            )

    else:
        # Tuple of arrays - use create_dataset_from_arrays
        image_paths, labels = source_data[0], source_data[1]
        features = source_data[2] if len(source_data) > 2 else None

        return manager.create_dataset_from_arrays(
            image_paths=np.array(image_paths),
            labels=np.array(labels),
            features=features,
            batch_size=batch_size,
            is_training=is_training,
        )


def verify_data_directories(*dirs: str) -> bool:
    """
    Verify that data directories exist and contain expected structure.

    Args:
        *dirs: Directory paths to verify

    Returns:
        True if all directories are valid
    """
    all_valid = True

    for directory in dirs:
        if not os.path.exists(directory):
            print(f"❌ Directory not found: {directory}")
            all_valid = False
            continue

        # Check for class subdirectories
        class_dirs = [
            d
            for d in os.listdir(directory)
            if os.path.isdir(os.path.join(directory, d))
        ]

        if not class_dirs:
            print(f"⚠️  No class subdirectories found in: {directory}")
            all_valid = False
            continue

        print(f"✅ Valid directory: {directory} ({len(class_dirs)} classes)")

        # Show class distribution
        total_images = 0
        for class_dir in class_dirs:
            class_path = os.path.join(directory, class_dir)
            image_count = len(
                [
                    f
                    for f in os.listdir(class_path)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".tiff", ".tif"))
                ]
            )
            total_images += image_count
            print(f"   {class_dir}: {image_count} images")

        print(f"   Total: {total_images} images")

    return all_valid


if __name__ == "__main__":
    # Test the enhanced dataset functionality
    print("🧪 Testing Enhanced Dataset Manager")
    print("=" * 50)

    # Test dataset manager initialization
    manager = DatasetManager(
        use_features=True,
        num_features=6,
        dataset_type="combined",
        enable_validation=True,
    )

    print("✅ DatasetManager initialized successfully")

    # Test directory verification
    test_dirs = [
        "/Users/kyriebouressa/Documents/POSSUMM/backend/dataset/combined_dataset/train",
        "/Users/kyriebouressa/Documents/POSSUMM/backend/dataset/combined_dataset/validation",
    ]

    print("\n📁 Testing directory verification...")
    verify_data_directories(*test_dirs)

    print("\n✅ Dataset module testing complete!")
