#!/usr/bin/env python3
"""
Dry test for POSSUMM config auto-detection system.
Tests all detection methods without running actual training.
"""

import os
import sys
import importlib
from pathlib import Path

def test_config_detection():
    """Test config detection under various scenarios."""
    print("🧪 POSSUMM Config Detection Dry Test")
    print("=" * 60)
    
    # Get the path to config.py
    config_path = Path(__file__).parent / "config.py"
    if not config_path.exists():
        print("❌ config.py not found in current directory")
        return False
    
    # Store original values to restore later
    original_argv = sys.argv.copy()
    original_cwd = os.getcwd()
    original_env = os.environ.get('POSSUMM_DATASET_TYPE', '')
    
    test_results = {}
    
    try:
        print("\n1️⃣ Testing Default Detection (no hints)")
        print("-" * 40)
        
        # Clear environment
        if 'POSSUMM_DATASET_TYPE' in os.environ:
            del os.environ['POSSUMM_DATASET_TYPE']
        sys.argv = ['test_script.py']
        
        # Import config fresh
        if 'config' in sys.modules:
            importlib.reload(sys.modules['config'])
        else:
            import backend.src.training.possumm_config as possumm_config
        
        detected_type = possumm_config.DATASET_TYPE
        print(f"Detected: {detected_type}")
        print(f"Data path: {possumm_config.PROCESSED_DATA_ROOT}")
        print(f"Features: {len(possumm_config.FEATURE_NAMES)} features")
        test_results['default'] = detected_type
        
        print("\n2️⃣ Testing Command Line Detection")
        print("-" * 40)
        
        # Test with 'global' in command line
        sys.argv = ['train_global_model.py', '--epochs', '50']
        importlib.reload(possumm_config)
        global_detected = possumm_config.DATASET_TYPE
        print(f"With 'global' in argv: {global_detected}")
        test_results['argv_global'] = global_detected
        
        # Test with 'local' in command line  
        sys.argv = ['train_local_specialist.py', '--use_features']
        importlib.reload(possumm_config)
        local_detected = possumm_config.DATASET_TYPE
        print(f"With 'local' in argv: {local_detected}")
        test_results['argv_local'] = local_detected
        
        print("\n3️⃣ Testing Environment Variable Detection")
        print("-" * 40)
        
        # Reset argv
        sys.argv = ['test_script.py']
        
        # Test global environment
        os.environ['POSSUMM_DATASET_TYPE'] = 'global'
        importlib.reload(possumm_config)
        env_global = possumm_config.DATASET_TYPE
        print(f"With POSSUMM_DATASET_TYPE=global: {env_global}")
        test_results['env_global'] = env_global
        
        # Test local environment
        os.environ['POSSUMM_DATASET_TYPE'] = 'local'
        importlib.reload(possumm_config)
        env_local = possumm_config.DATASET_TYPE
        print(f"With POSSUMM_DATASET_TYPE=local: {env_local}")
        test_results['env_local'] = env_local
        
        print("\n4️⃣ Testing Directory-Based Detection")
        print("-" * 40)
        
        # Clear environment
        if 'POSSUMM_DATASET_TYPE' in os.environ:
            del os.environ['POSSUMM_DATASET_TYPE']
        
        # Test from a directory with 'global' in the name
        global_test_dir = Path.cwd() / "test_global_training"
        global_test_dir.mkdir(exist_ok=True)
        os.chdir(global_test_dir)
        
        importlib.reload(possumm_config)
        dir_global = possumm_config.DATASET_TYPE
        print(f"From directory with 'global': {dir_global}")
        test_results['dir_global'] = dir_global
        
        # Test from a directory with 'local' in the name
        local_test_dir = Path.cwd().parent / "test_local_training"
        local_test_dir.mkdir(exist_ok=True)
        os.chdir(local_test_dir)
        
        importlib.reload(possumm_config)
        dir_local = possumm_config.DATASET_TYPE
        print(f"From directory with 'local': {dir_local}")
        test_results['dir_local'] = dir_local
        
        # Return to original directory
        os.chdir(original_cwd)
        
        print("\n5️⃣ Testing Manual Override Functions")
        print("-" * 40)
        
        # Clear environment and reload
        if 'POSSUMM_DATASET_TYPE' in os.environ:
            del os.environ['POSSUMM_DATASET_TYPE']
        sys.argv = ['test_script.py']
        importlib.reload(possumm_config)
        
        original_type = possumm_config.DATASET_TYPE
        print(f"Original detection: {original_type}")
        
        # Test manual switch to global
        possumm_config.switch_to_global()
        manual_global = possumm_config.DATASET_TYPE
        print(f"After switch_to_global(): {manual_global}")
        test_results['manual_global'] = manual_global
        
        # Test manual switch to local
        possumm_config.switch_to_local()
        manual_local = possumm_config.DATASET_TYPE
        print(f"After switch_to_local(): {manual_local}")
        test_results['manual_local'] = manual_local
        
        print("\n6️⃣ Testing Feature Configuration")
        print("-" * 40)
        
        # Test global features
        possumm_config.switch_to_global()
        global_features = len(possumm_config.FEATURE_NAMES)
        global_expected = getattr(possumm_config, 'EXPECTED_FEATURE_DIM', global_features)
        print(f"Global features: {global_features} (expected: {global_expected})")
        
        # Test local features
        possumm_config.switch_to_local()
        local_features = len(possumm_config.FEATURE_NAMES)
        local_expected = getattr(possumm_config, 'EXPECTED_FEATURE_DIM', local_features)
        print(f"Local features: {local_features} (expected: {local_expected})")
        
        test_results['global_features'] = global_features
        test_results['local_features'] = local_features
        
        print("\n7️⃣ Testing Path Construction")
        print("-" * 40)
        
        # Test global paths
        possumm_config.switch_to_global()
        print(f"Global data root: {possumm_config.PROCESSED_DATA_ROOT}")
        print(f"Global train dir: {possumm_config.TRAIN_DIR}")
        print(f"Global features DB: {possumm_config.FEATURES_DB_PATH}")
        print(f"Global models dir: {possumm_config.MODELS_DIR}")
        
        global_paths_exist = {
            'data_root': os.path.exists(possumm_config.PROCESSED_DATA_ROOT),
            'train_dir': os.path.exists(possumm_config.TRAIN_DIR),
            'features_db': os.path.exists(possumm_config.FEATURES_DB_PATH),
        }
        
        # Test local paths
        possumm_config.switch_to_local()
        print(f"\nLocal data root: {possumm_config.PROCESSED_DATA_ROOT}")
        print(f"Local train dir: {possumm_config.TRAIN_DIR}")
        print(f"Local features DB: {possumm_config.FEATURES_DB_PATH}")
        print(f"Local models dir: {possumm_config.MODELS_DIR}")
        
        local_paths_exist = {
            'data_root': os.path.exists(possumm_config.PROCESSED_DATA_ROOT),
            'train_dir': os.path.exists(possumm_config.TRAIN_DIR),
            'features_db': os.path.exists(possumm_config.FEATURES_DB_PATH),
        }
        
        print("\n8️⃣ Testing Validation Function")
        print("-" * 40)
        
        # Test validation for both datasets
        possumm_config.switch_to_global()
        print("Global dataset validation:")
        global_valid = possumm_config.validate_config()
        
        possumm_config.switch_to_local()
        print("\nLocal dataset validation:")
        local_valid = possumm_config.validate_config()
        
        print("\n" + "=" * 60)
        print("🔍 DETECTION TEST RESULTS")
        print("=" * 60)
        
        # Check if detection methods work as expected
        all_tests_passed = True
        
        expected_results = {
            'argv_global': 'global',
            'argv_local': 'local', 
            'env_global': 'global',
            'env_local': 'local',
            'dir_global': 'global',
            'dir_local': 'local',
            'manual_global': 'global',
            'manual_local': 'local'
        }
        
        for test_name, expected in expected_results.items():
            actual = test_results.get(test_name, 'UNKNOWN')
            status = "✅" if actual == expected else "❌"
            print(f"{test_name}: {actual} {status}")
            if actual != expected:
                all_tests_passed = False
        
        print(f"\nFeature dimensions:")
        print(f"Global features: {test_results.get('global_features', 'UNKNOWN')} ✅" if test_results.get('global_features', 0) > 0 else "❌")
        print(f"Local features: {test_results.get('local_features', 'UNKNOWN')} ✅" if test_results.get('local_features', 0) > 0 else "❌")
        
        print(f"\nPath validation:")
        print(f"Global paths: {'✅' if global_valid else '❌'}")
        print(f"Local paths: {'✅' if local_valid else '❌'}")
        
        print(f"\nDataset availability:")
        for dataset, paths in [("Global", global_paths_exist), ("Local", local_paths_exist)]:
            available_paths = sum(paths.values())
            total_paths = len(paths)
            status = "✅" if available_paths == total_paths else f"⚠️ ({available_paths}/{total_paths})"
            print(f"{dataset} dataset: {status}")
        
        print("=" * 60)
        
        if all_tests_passed:
            print("🎉 ALL DETECTION TESTS PASSED!")
            print("\nYour config is ready for training. You can:")
            print("1. Use command line: python dual_path_training.py (auto-detects)")
            print("2. Set environment: export POSSUMM_DATASET_TYPE=global")
            print("3. Use manual override: config.switch_to_global()")
            return True
        else:
            print("❌ SOME TESTS FAILED!")
            print("\nCheck the failed tests above and fix config.py")
            return False
            
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        # Restore original state
        sys.argv = original_argv
        os.chdir(original_cwd)
        if original_env:
            os.environ['POSSUMM_DATASET_TYPE'] = original_env
        elif 'POSSUMM_DATASET_TYPE' in os.environ:
            del os.environ['POSSUMM_DATASET_TYPE']
        
        # Clean up test directories
        for test_dir in ["test_global_training", "test_local_training"]:
            try:
                test_path = Path(test_dir)
                if test_path.exists():
                    test_path.rmdir()
            except:
                pass

def quick_detection_test():
    """Quick test just showing current detection."""
    print("🔍 Quick Detection Test")
    print("-" * 30)
    
    try:
        # Import config fresh
        import backend.src.training.possumm_config as possumm_config
        
        print(f"Detected dataset type: {possumm_config.DATASET_TYPE}")
        print(f"Data root: {possumm_config.PROCESSED_DATA_ROOT}")
        print(f"Features: {len(possumm_config.FEATURE_NAMES)}")
        print(f"Models dir: {possumm_config.MODELS_DIR}")
        
        # Check if paths exist
        paths_status = []
        for name, path in [
            ("Data root", possumm_config.PROCESSED_DATA_ROOT),
            ("Train dir", possumm_config.TRAIN_DIR),
            ("Features DB", possumm_config.FEATURES_DB_PATH)
        ]:
            exists = os.path.exists(path)
            status = "✅" if exists else "❌"
            paths_status.append(exists)
            print(f"{name}: {status}")
        
        if all(paths_status):
            print("\n🎉 Detection successful and paths exist!")
        else:
            print("\n⚠️ Detection worked but some paths missing.")
            
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--quick":
        quick_detection_test()
    else:
        test_config_detection()