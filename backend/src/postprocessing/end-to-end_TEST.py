#!/usr/bin/env python3
"""
End-to-End Testing Configuration for POSSUMM (without CLaMM data)

This script sets up a test run of the end-to-end fine-tuning pipeline
with proper handling for missing CLaMM dataset and reduced parameters
for quick testing.
"""

import argparse
import os
import sys
from pathlib import Path


def validate_test_environment():
    """
    Validate that we have the minimum required components for testing.
    """
    print("🔍 Validating test environment...")

    required_components = {
        "global_specialist": None,
        "local_specialist": None,
        "global_train_dir": None,
        "local_train_dir": None,
        "global_features_db": None,
        "local_features_db": None,
    }

    # Check for trained models
    models_dir = Path("../src/models/dual_pathway")
    if models_dir.exists():
        model_files = list(models_dir.glob("*.h5")) + list(
            models_dir.glob("*.weights.h5")
        )
        if len(model_files) >= 2:
            required_components["global_specialist"] = str(model_files[0])
            required_components["local_specialist"] = str(
                model_files[1] if len(model_files) > 1 else model_files[0]
            )
            print(f"   ✅ Found model files: {len(model_files)} models")
        else:
            print(f"   ⚠️ Only found {len(model_files)} model files, need at least 2")
    else:
        print(f"   ❌ Models directory not found: {models_dir}")

    # Check for training data directories
    dataset_dirs = [
        "../dataset/global_dataset/train",
        "../dataset/local_dataset/train",
        "/Users/kyriebouressa/Documents/POSSUMM/backend/dataset/combined_dataset/train",
        "./test_data/train",
    ]

    for data_dir in dataset_dirs:
        if Path(data_dir).exists():
            if "global" in data_dir or "combined" in data_dir:
                required_components["global_train_dir"] = data_dir
            elif "local" in data_dir:
                required_components["local_train_dir"] = data_dir
            print(f"   ✅ Found training data: {data_dir}")

    # If no separate global/local, use the same for both
    if (
        required_components["global_train_dir"]
        and not required_components["local_train_dir"]
    ):
        required_components["local_train_dir"] = required_components["global_train_dir"]
        print("   📝 Using same directory for both global and local training")

    # Check for features databases
    features_files = [
        "../dataset/global_dataset/features_db.pkl",
        "../dataset/local_dataset/features_db.pkl",
        "/Users/kyriebouressa/Documents/POSSUMM/backend/dataset/combined_dataset/features_db.pkl",
        "./test_data/features_db.pkl",
    ]

    for features_file in features_files:
        if Path(features_file).exists():
            if "global" in features_file or "combined" in features_file:
                required_components["global_features_db"] = features_file
            elif "local" in features_file:
                required_components["local_features_db"] = features_file
            print(f"   ✅ Found features DB: {features_file}")

    # If no separate global/local features, use the same for both
    if (
        required_components["global_features_db"]
        and not required_components["local_features_db"]
    ):
        required_components["local_features_db"] = required_components[
            "global_features_db"
        ]
        print("   📝 Using same features DB for both global and local")

    # Report validation results
    missing = [k for k, v in required_components.items() if v is None]
    if missing:
        print(f"\n❌ Missing required components: {missing}")
        print("\n📋 To run end-to-end testing, you need:")
        print("   1. At least 2 trained model files (.h5 or .weights.h5)")
        print("   2. Training data directories with images")
        print("   3. Features database files (.pkl)")
        print("\n💡 Consider running dual_path_training.py first to train models")
        return False, required_components
    else:
        print("\n✅ All required components found!")
        return True, required_components


def create_test_command(components, quick_test=True):
    """
    Create the command to run end-to-end fine-tuning with test parameters.
    """
    print("\n🛠️ Creating test command...")

    base_cmd = [
        "python",
        "end-to-end_fine-tuning.py",
        "--global_specialist_weights",
        components["global_specialist"],
        "--local_specialist_weights",
        components["local_specialist"],
        "--global_train_dir",
        components["global_train_dir"],
        "--local_train_dir",
        components["local_train_dir"],
        "--global_features_db",
        components["global_features_db"],
        "--local_features_db",
        components["local_features_db"],
        "--output_dir",
        "./test_finetuning_output",
        "--confidence_threshold",
        "0.65",
    ]

    # Add quick test parameters
    if quick_test:
        base_cmd.extend(
            [
                "--quick_test",  # This flag reduces epochs automatically
                "--epochs_phase2",
                "2",
                "--epochs_phase3_1",
                "2",
                "--epochs_phase3_2",
                "2",
                "--epochs_phase4",
                "1",
                "--fusion_lr",
                "0.001",
                "--specialist_lr",
                "0.0001",
            ]
        )
        print("   🧪 Using quick test parameters (reduced epochs)")

    # Explicitly disable CLaMM
    print("   ⏭️ CLaMM integration disabled (no --include_clamm flag)")

    return base_cmd


def create_minimal_test_data():
    """
    Create minimal test data if none exists.
    """
    print("\n📁 Creating minimal test data structure...")

    test_data_dir = Path("./test_data")
    test_data_dir.mkdir(exist_ok=True)

    # Create train directory structure
    train_dir = test_data_dir / "train"
    for class_name in ["st_gall", "hispanic", "beneventan", "square"]:
        class_dir = train_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        # Create a dummy image file if none exist
        dummy_img_path = class_dir / f"dummy_{class_name}.jpg"
        if not dummy_img_path.exists():
            # Create a simple 224x224 RGB image
            import numpy as np
            from PIL import Image

            dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            Image.fromarray(dummy_img).save(dummy_img_path)
            print(f"      Created dummy image: {dummy_img_path}")

    # Create validation directory
    val_dir = test_data_dir / "validation"
    for class_name in ["st_gall", "hispanic", "beneventan", "square"]:
        class_dir = val_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        # Create a dummy validation image
        dummy_img_path = class_dir / f"val_{class_name}.jpg"
        if not dummy_img_path.exists():
            import numpy as np
            from PIL import Image

            dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            Image.fromarray(dummy_img).save(dummy_img_path)

    # Create minimal features database
    features_db_path = test_data_dir / "features_db.pkl"
    if not features_db_path.exists():
        import pickle

        import numpy as np

        # Create dummy features for test images
        dummy_features_db = {}
        for class_name in ["st_gall", "hispanic", "beneventan", "square"]:
            for img_type in ["dummy", "val"]:
                img_path = f"test_data/train/{class_name}/{img_type}_{class_name}.jpg"
                dummy_features_db[img_path] = {
                    "staffline_confidence": np.random.random(),
                    "layout_features": {
                        "text_ratio": np.random.random(),
                        "top_margin": np.random.random(),
                        "bottom_margin": np.random.random(),
                        "left_margin": np.random.random(),
                        "right_margin": np.random.random(),
                    },
                    "features_vector": np.random.random(6).tolist(),
                    "class": class_name,
                    "class_index": [
                        "st_gall",
                        "hispanic",
                        "beneventan",
                        "square",
                    ].index(class_name),
                    "subset": "train",
                }

        with open(features_db_path, "wb") as f:
            pickle.dump(dummy_features_db, f)

        print(f"   ✅ Created dummy features database: {features_db_path}")

    return str(train_dir), str(features_db_path)


def run_import_tests():
    """
    Test that all required modules can be imported.
    """
    print("\n🔍 Testing module imports...")

    try:
        sys.path.append("../src/postprocessing")
        from end_to_end_finetuning import EndToEndFinetuner

        print("   ✅ EndToEndFinetuner imported successfully")
    except ImportError as e:
        print(f"   ❌ Failed to import EndToEndFinetuner: {e}")
        return False

    try:
        from working_dual_pathway import create_dual_pathway_model

        print("   ✅ create_dual_pathway_model imported successfully")
    except ImportError as e:
        print(f"   ⚠️ Failed to import create_dual_pathway_model: {e}")
        print("      This is expected if working_dual_pathway.py is not in the path")

    try:
        from dataset import create_dataset

        print("   ✅ create_dataset imported successfully")
    except ImportError as e:
        print(f"   ⚠️ Failed to import create_dataset: {e}")
        print("      This is expected if dataset.py is not in the path")

    return True


def main():
    """
    Main function to set up and run end-to-end testing.
    """
    parser = argparse.ArgumentParser(
        description="Test end-to-end POSSUMM pipeline without CLaMM"
    )

    parser.add_argument(
        "--create_dummy_data",
        action="store_true",
        help="Create minimal dummy data for testing",
    )
    parser.add_argument(
        "--full_test", action="store_true", help="Run full test (not quick mode)"
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Just validate environment and show command",
    )

    args = parser.parse_args()

    print("🧪 POSSUMM End-to-End Testing Setup (No CLaMM)")
    print("=" * 60)

    # Test imports
    if not run_import_tests():
        print("\n❌ Import tests failed. Check your Python path and dependencies.")
        return 1

    # Validate environment
    is_valid, components = validate_test_environment()

    # Create dummy data if requested or if no data found
    if args.create_dummy_data or not is_valid:
        print("\n📦 Creating minimal test data...")
        train_dir, features_db = create_minimal_test_data()

        # Update components with dummy data
        if not components["global_train_dir"]:
            components["global_train_dir"] = train_dir
        if not components["local_train_dir"]:
            components["local_train_dir"] = train_dir
        if not components["global_features_db"]:
            components["global_features_db"] = features_db
        if not components["local_features_db"]:
            components["local_features_db"] = features_db

        # Re-validate after creating dummy data
        if not components["global_specialist"] or not components["local_specialist"]:
            print("\n⚠️ Still missing trained models. You need to run training first:")
            print("   python dual_path_training.py --epochs 2 --n_folds 2")
            print("\nOr point to existing model files manually.")
            return 1

    if not is_valid and not args.create_dummy_data:
        return 1

    # Create test command
    test_cmd = create_test_command(components, quick_test=not args.full_test)

    print("\n📋 Test Configuration:")
    print(f"   Global specialist: {components['global_specialist']}")
    print(f"   Local specialist: {components['local_specialist']}")
    print(f"   Training data: {components['global_train_dir']}")
    print(f"   Features DB: {components['global_features_db']}")
    print(f"   CLaMM integration: ❌ Disabled")
    print(f"   Test mode: {'🧪 Quick' if not args.full_test else '🚀 Full'}")

    print(f"\n🛠️ Command to run:")
    print(" ".join(test_cmd))

    if args.dry_run:
        print("\n🧪 Dry run complete. Run without --dry_run to execute.")
        return 0

    # Ask for confirmation
    print(f"\n❓ Proceed with end-to-end testing? (y/N): ", end="")
    try:
        response = input().lower().strip()
        if response not in ["y", "yes"]:
            print("🛑 Testing cancelled.")
            return 0
    except KeyboardInterrupt:
        print("\n🛑 Testing cancelled.")
        return 0

    # Run the test
    print("\n🚀 Starting end-to-end testing...")
    print("=" * 60)

    try:
        import subprocess

        result = subprocess.run(test_cmd, cwd="../src/postprocessing")

        if result.returncode == 0:
            print("\n🎉 End-to-end testing completed successfully!")
            print("\n📊 Check the output directory: ./test_finetuning_output")
            print("   - Model checkpoints")
            print("   - Training logs")
            print("   - Performance metrics")
        else:
            print(
                f"\n❌ End-to-end testing failed with return code {result.returncode}"
            )
            return result.returncode

    except Exception as e:
        print(f"\n❌ Error running end-to-end test: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
