#!/usr/bin/env python3
"""
Simple End-to-End Test for POSSUMM (No CLaMM, No Complex Imports)

This script provides a simple way to test your end-to-end pipeline
without worrying about complex imports. It just runs the script
as a subprocess with the right parameters.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def find_models():
    """Find available model files, including global and local specialists."""
    print("🔍 Looking for trained models...")

    model_dirs = [
        "../models/dual_pathway",
        "../src/models/dual_pathway",
        "./models/dual_pathway",
        "../models",
        "./models",
        "../../models/dual_pathway",
        "../../../models/dual_pathway",
        "../models/global_specialist",
        "../models/local_specialist",
        "./models/global_specialist",
        "./models/local_specialist",
    ]

    found_models = []
    global_models = []
    local_models = []
    other_models = []

    for model_dir in model_dirs:
        if os.path.exists(model_dir):
            for file in os.listdir(model_dir):
                if file.endswith((".h5", ".weights.h5")):
                    full_path = os.path.join(model_dir, file)
                    found_models.append(full_path)

                    # Categorize by type
                    filename_lower = file.lower()
                    if "global" in filename_lower:
                        global_models.append(full_path)
                        print(f"   📁 Found GLOBAL: {full_path}")
                    elif "local" in filename_lower:
                        local_models.append(full_path)
                        print(f"   📁 Found LOCAL: {full_path}")
                    else:
                        other_models.append(full_path)
                        print(f"   📁 Found: {full_path}")

    # Also check for checkpoints in logs directories
    checkpoint_dirs = [
        "../logs",
        "./logs",
        "../checkpoints",
        "./checkpoints",
        "../src/logs",
        "./src/logs",
    ]

    for checkpoint_dir in checkpoint_dirs:
        if os.path.exists(checkpoint_dir):
            for root, dirs, files in os.walk(checkpoint_dir):
                for file in files:
                    if file.endswith((".h5", ".weights.h5")):
                        full_path = os.path.join(root, file)
                        found_models.append(full_path)

                        filename_lower = file.lower()
                        if "global" in filename_lower:
                            global_models.append(full_path)
                            print(f"   📁 Found GLOBAL checkpoint: {full_path}")
                        elif "local" in filename_lower:
                            local_models.append(full_path)
                            print(f"   📁 Found LOCAL checkpoint: {full_path}")
                        else:
                            other_models.append(full_path)
                            print(f"   📁 Found checkpoint: {full_path}")

    # Report what we found
    print(f"\n📊 Model summary:")
    print(f"   Global models: {len(global_models)}")
    print(f"   Local models: {len(local_models)}")
    print(f"   Other models: {len(other_models)}")

    return found_models, global_models, local_models, other_models


def find_datasets():
    """Find available training datasets."""
    print("\n🔍 Looking for training datasets...")

    dataset_dirs = [
        "../dataset/combined_dataset/train",
        "../dataset/global_dataset/train",
        "../dataset/local_dataset/train",
        "./dataset/train",
        "../../../dataset/train",
        "/Users/kyriebouressa/Documents/POSSUMM/backend/dataset/combined_dataset/train",
    ]

    found_datasets = []
    for dataset_dir in dataset_dirs:
        if os.path.exists(dataset_dir):
            # Check if it has class subdirectories
            subdirs = [
                d
                for d in os.listdir(dataset_dir)
                if os.path.isdir(os.path.join(dataset_dir, d))
            ]
            if any(
                class_name in subdirs
                for class_name in ["st_gall", "hispanic", "beneventan", "square"]
            ):
                found_datasets.append(dataset_dir)
                print(f"   📁 Found: {dataset_dir}")
                print(
                    f"      Classes: {[d for d in subdirs if d in ['st_gall', 'hispanic', 'beneventan', 'square']]}"
                )

    return found_datasets


def find_features_db():
    """Find features database files."""
    print("\n🔍 Looking for features databases...")

    features_paths = [
        "../dataset/combined_dataset/features_db.pkl",
        "../dataset/global_dataset/features_db.pkl",
        "../dataset/local_dataset/features_db.pkl",
        "./dataset/features_db.pkl",
        "../../../dataset/features_db.pkl",
        "/Users/kyriebouressa/Documents/POSSUMM/backend/dataset/combined_dataset/features_db.pkl",
    ]

    found_features = []
    for features_path in features_paths:
        if os.path.exists(features_path):
            found_features.append(features_path)
            print(f"   📁 Found: {features_path}")

    return found_features


def find_end_to_end_script():
    """Find the end-to-end fine-tuning script."""
    print("\n🔍 Looking for end-to-end script...")

    script_names = [
        "end-to-end_fine-tuning.py",
        "end_to_end_fine_tuning.py",
        "end_to_end_finetuning.py",
    ]

    search_dirs = [".", "..", "../src/postprocessing"]

    for search_dir in search_dirs:
        for script_name in script_names:
            script_path = os.path.join(search_dir, script_name)
            if os.path.exists(script_path):
                print(f"   📁 Found: {script_path}")
                return script_path

    print("   ❌ No end-to-end script found")
    return None


def create_minimal_test_setup():
    """Create minimal test setup with dummy data."""
    print("\n📦 Creating minimal test setup...")

    # Create test directory structure
    test_dir = Path("./test_minimal")
    test_dir.mkdir(exist_ok=True)

    # Create train directory with class structure
    train_dir = test_dir / "train"
    for class_name in ["st_gall", "hispanic", "beneventan", "square"]:
        class_dir = train_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        # Create a tiny dummy image (just 1 per class for testing)
        dummy_img_path = class_dir / f"test_{class_name}.jpg"
        if not dummy_img_path.exists():
            try:
                import numpy as np
                from PIL import Image

                # Create 224x224 random image
                dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                Image.fromarray(dummy_img).save(dummy_img_path)
                print(f"      Created: {dummy_img_path}")
            except ImportError:
                # Fallback: create empty file
                dummy_img_path.touch()
                print(f"      Created (empty): {dummy_img_path}")

    # Create validation directory
    val_dir = test_dir / "validation"
    for class_name in ["st_gall", "hispanic", "beneventan", "square"]:
        class_dir = val_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        dummy_img_path = class_dir / f"val_{class_name}.jpg"
        if not dummy_img_path.exists():
            try:
                import numpy as np
                from PIL import Image

                dummy_img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                Image.fromarray(dummy_img).save(dummy_img_path)
            except ImportError:
                dummy_img_path.touch()

    # Create minimal features database
    features_db_path = test_dir / "features_db.pkl"
    if not features_db_path.exists():
        try:
            import pickle

            import numpy as np

            dummy_features_db = {}
            for class_name in ["st_gall", "hispanic", "beneventan", "square"]:
                for split in ["train", "validation"]:
                    img_name = (
                        f"test_{class_name}.jpg"
                        if split == "train"
                        else f"val_{class_name}.jpg"
                    )
                    img_path = f"test_minimal/{split}/{class_name}/{img_name}"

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
                        "subset": split,
                    }

            with open(features_db_path, "wb") as f:
                pickle.dump(dummy_features_db, f)

            print(f"   📊 Created features DB: {features_db_path}")

        except ImportError:
            print("   ⚠️ Could not create features DB (pickle/numpy not available)")

    return str(train_dir), str(features_db_path)


def main():
    parser = argparse.ArgumentParser(description="Simple POSSUMM end-to-end test")
    parser.add_argument(
        "--create_test_data", action="store_true", help="Create minimal test data"
    )
    parser.add_argument(
        "--dry_run", action="store_true", help="Show command but don't run"
    )
    parser.add_argument(
        "--quick", action="store_true", default=True, help="Use quick test parameters"
    )
    parser.add_argument(
        "--train_models", action="store_true", help="Train models first if needed"
    )

    args = parser.parse_args()

    print("🧪 Simple POSSUMM End-to-End Test")
    print("=" * 50)

    # Find components with better model categorization
    all_models, global_models, local_models, other_models = find_models()
    datasets = find_datasets()
    features = find_features_db()
    script = find_end_to_end_script()

    # Check what we have
    print(f"\n📊 Found components:")
    print(f"   Total models: {len(all_models)}")
    print(f"   - Global models: {len(global_models)}")
    print(f"   - Local models: {len(local_models)}")
    print(f"   - Other models: {len(other_models)}")
    print(f"   Datasets: {len(datasets)}")
    print(f"   Features DBs: {len(features)}")
    print(f"   Script: {'✅' if script else '❌'}")

    # Create test data if needed or requested
    if args.create_test_data or len(datasets) == 0 or len(features) == 0:
        print("\n🔧 Creating minimal test setup...")
        test_train_dir, test_features_db = create_minimal_test_setup()

        if len(datasets) == 0:
            datasets = [test_train_dir]
        if len(features) == 0:
            features = [test_features_db]

    # Smart model selection
    selected_global = None
    selected_local = None

    if len(global_models) > 0 and len(local_models) > 0:
        # Perfect! We have both global and local models
        selected_global = global_models[0]
        selected_local = local_models[0]
        print(f"\n✅ Perfect! Found both global and local models:")
        print(f"   Global: {selected_global}")
        print(f"   Local: {selected_local}")

    elif len(global_models) > 0:
        # Have global, use other model as local or duplicate
        selected_global = global_models[0]
        if len(other_models) > 0:
            selected_local = other_models[0]
            print(f"\n✅ Found global model, using other model as local:")
        elif len(global_models) > 1:
            selected_local = global_models[1]
            print(f"\n✅ Found multiple global models, using second as local:")
        else:
            selected_local = global_models[0]
            print(f"\n⚠️ Only found global model, will duplicate it as local:")
        print(f"   Global: {selected_global}")
        print(f"   Local: {selected_local}")

    elif len(local_models) > 0:
        # Have local, use other model as global or duplicate
        selected_local = local_models[0]
        if len(other_models) > 0:
            selected_global = other_models[0]
            print(f"\n✅ Found local model, using other model as global:")
        elif len(local_models) > 1:
            selected_global = local_models[1]
            print(f"\n✅ Found multiple local models, using second as global:")
        else:
            selected_global = local_models[0]
            print(f"\n⚠️ Only found local model, will duplicate it as global:")
        print(f"   Global: {selected_global}")
        print(f"   Local: {selected_local}")

    elif len(other_models) >= 2:
        # Have 2+ other models, use first two
        selected_global = other_models[0]
        selected_local = other_models[1]
        print(f"\n✅ Found multiple models, using first two:")
        print(f"   Global: {selected_global}")
        print(f"   Local: {selected_local}")

    elif len(other_models) == 1:
        # Only one model, offer to duplicate or train more
        print(f"\n⚠️ Found only 1 model: {other_models[0]}")
        selected_global = other_models[0]
        selected_local = other_models[0]

        if not args.dry_run:
            print("💡 Options:")
            print("   1. Use same model for both global and local (quick test)")
            print("   2. Train additional models first")
            print(f"\n❓ Use the same model for both? (y/N): ", end="")
            try:
                response = input().lower().strip()
                if response not in ["y", "yes"]:
                    print("🛑 Consider training more models first")
                    return 1
            except KeyboardInterrupt:
                print("\n🛑 Cancelled")
                return 1

        print(f"   Will use same model for both global and local")

    else:
        # No models found at all
        if args.train_models:
            print("\n🚀 No models found, training new models...")
            train_cmd = [
                "python",
                "dual_path_training.py",
                "--epochs",
                "3",
                "--n_folds",
                "2",
                "--use_features",
            ]

            print(f"Command: {' '.join(train_cmd)}")

            if not args.dry_run:
                print("❓ Train models now? This will take some time. (y/N): ", end="")
                try:
                    response = input().lower().strip()
                    if response in ["y", "yes"]:
                        print("🔄 Training models...")
                        result = subprocess.run(train_cmd)
                        if result.returncode == 0:
                            print("✅ Training completed, re-scanning for models...")
                            all_models, global_models, local_models, other_models = (
                                find_models()
                            )
                            if len(all_models) >= 2:
                                selected_global = all_models[0]
                                selected_local = all_models[1]
                            else:
                                print("❌ Training didn't produce enough models")
                                return 1
                        else:
                            print("❌ Training failed")
                            return 1
                    else:
                        print("⏭️ Skipping training")
                        return 1
                except KeyboardInterrupt:
                    print("\n🛑 Cancelled")
                    return 1
        else:
            print("\n❌ No models found!")
            print("💡 Options:")
            print("   1. Train models: python simple_test.py --train_models")
            print("   2. Check if models exist in other directories")
            return 1

    if not script:
        print("\n❌ Could not find end-to-end fine-tuning script")
        print("💡 Make sure end-to-end_fine-tuning.py exists")
        return 1

    # Select components to use
    global_model = selected_global
    local_model = selected_local
    train_dir = datasets[0]
    features_db = features[0]

    # Build command
    cmd = [
        "python",
        script,
        "--global_specialist_weights",
        global_model,
        "--local_specialist_weights",
        local_model,
        "--global_train_dir",
        train_dir,
        "--local_train_dir",
        train_dir,  # Use same for both
        "--global_features_db",
        features_db,
        "--local_features_db",
        features_db,  # Use same for both
        "--output_dir",
        "./test_finetuning_output",
        "--confidence_threshold",
        "0.65",
    ]

    # Add quick test parameters
    if args.quick:
        cmd.extend(
            [
                "--epochs_phase2",
                "2",
                "--epochs_phase3_1",
                "1",
                "--epochs_phase3_2",
                "1",
                "--epochs_phase4",
                "1",
                "--fusion_lr",
                "0.001",
                "--specialist_lr",
                "0.0001",
            ]
        )

    # Note: CLaMM is automatically disabled since we don't add --include_clamm

    print(f"\n🛠️ Test Configuration:")
    print(f"   Global model: {global_model}")
    print(f"   Local model: {local_model}")
    print(f"   Training data: {train_dir}")
    print(f"   Features DB: {features_db}")
    print(f"   CLaMM: ❌ Disabled (no --include_clamm flag)")
    print(f"   Quick mode: {'✅' if args.quick else '❌'}")

    print(f"\n🚀 Command:")
    print(" ".join(cmd))

    if args.dry_run:
        print("\n🧪 Dry run complete")
        return 0

    # Confirm
    print(f"\n❓ Run end-to-end test? (y/N): ", end="")
    try:
        response = input().lower().strip()
        if response not in ["y", "yes"]:
            print("🛑 Test cancelled")
            return 0
    except KeyboardInterrupt:
        print("\n🛑 Test cancelled")
        return 0

    # Run the test
    print("\n🚀 Starting end-to-end test...")
    print("=" * 50)

    try:
        result = subprocess.run(cmd, cwd=".")

        if result.returncode == 0:
            print("\n🎉 End-to-end test completed!")
            print("📊 Check ./test_finetuning_output/ for results")
        else:
            print(f"\n❌ Test failed with return code {result.returncode}")
            return result.returncode

    except KeyboardInterrupt:
        print("\n🛑 Test interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Error running test: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
