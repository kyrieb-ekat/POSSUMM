#!/usr/bin/env python3
"""
GPU Setup Verification for POSSUMM Training
Run this to diagnose GPU issues before training.
"""

import tensorflow as tf
import os
import sys

def check_gpu_setup():
    """Comprehensive GPU setup check."""
    print("🔍 POSSUMM GPU Setup Check")
    print("=" * 50)
    
    # 1. Check TensorFlow version
    print(f"TensorFlow version: {tf.__version__}")
    
    # 2. Check for GPU devices
    print("\n📱 GPU Device Detection:")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"✅ Found {len(gpus)} GPU(s):")
        for i, gpu in enumerate(gpus):
            print(f"   GPU {i}: {gpu.name}")
            
            # Try to get GPU details
            try:
                details = tf.config.experimental.get_device_details(gpu)
                print(f"      Details: {details}")
            except:
                print(f"      Details: Not available")
    else:
        print("❌ No GPUs detected")
        print("   This might explain why training is using CPU")
    
    # 3. Check logical devices
    print("\n🧠 Logical Device Configuration:")
    logical_gpus = tf.config.list_logical_devices('GPU')
    if logical_gpus:
        print(f"✅ {len(logical_gpus)} logical GPU(s) configured")
        for gpu in logical_gpus:
            print(f"   {gpu}")
    else:
        print("❌ No logical GPUs configured")
    
    # 4. Test GPU memory
    if gpus:
        print("\n💾 GPU Memory Test:")
        try:
            # Configure memory growth
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print("✅ Memory growth enabled")
            
            # Test memory info
            try:
                memory_info = tf.config.experimental.get_memory_info('GPU:0')
                current_mb = memory_info['current'] / (1024 * 1024)
                peak_mb = memory_info['peak'] / (1024 * 1024)
                print(f"   Current usage: {current_mb:.1f} MB")
                print(f"   Peak usage: {peak_mb:.1f} MB")
            except Exception as e:
                print(f"   Memory info not available: {e}")
                
        except Exception as e:
            print(f"❌ GPU memory configuration failed: {e}")
    
    # 5. Test actual GPU computation
    print("\n🧮 GPU Computation Test:")
    try:
        with tf.device('/GPU:0'):
            # Create test tensors
            a = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            b = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            c = tf.matmul(a, b)
            print("✅ GPU computation successful")
            print(f"   Test result shape: {c.shape}")
            print(f"   Device: {c.device}")
    except Exception as e:
        print(f"❌ GPU computation failed: {e}")
        print("   Falling back to CPU")
        
        # Test CPU as fallback
        try:
            with tf.device('/CPU:0'):
                a = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
                b = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
                c = tf.matmul(a, b)
                print("✅ CPU computation works")
        except Exception as e2:
            print(f"❌ Even CPU computation failed: {e2}")
    
    # 6. Environment variables check
    print("\n🌍 Environment Variables:")
    gpu_env_vars = [
        'CUDA_VISIBLE_DEVICES',
        'TF_GPU_ALLOCATOR',
        'TF_FORCE_GPU_ALLOW_GROWTH',
        'TF_CPP_MIN_LOG_LEVEL'
    ]
    
    for var in gpu_env_vars:
        value = os.environ.get(var, 'Not set')
        print(f"   {var}: {value}")
    
    # 7. Recommendations
    print("\n💡 Recommendations:")
    if not gpus:
        print("   • Install CUDA and cuDNN if you have an NVIDIA GPU")
        print("   • For M1/M2/M3/M4 Macs, install tensorflow-metal:")
        print("     pip install tensorflow-metal")
        print("   • Restart your terminal/IDE after installation")
    elif gpus and not logical_gpus:
        print("   • GPU detected but not configured properly")
        print("   • Try restarting Python interpreter")
        print("   • Check CUDA/cuDNN installation")
    else:
        print("   • GPU setup looks good!")
        print("   • If training still uses CPU, check your training script")

def test_model_training_device():
    """Test what device a simple model trains on."""
    print("\n🏋️ Model Training Device Test:")
    print("-" * 30)
    
    try:
        # Create a simple model
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(64, activation='relu', input_shape=(10,)),
            tf.keras.layers.Dense(32, activation='relu'),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer='adam', loss='binary_crossentropy')
        
        # Create dummy data
        x_train = tf.random.normal((100, 10))
        y_train = tf.random.uniform((100, 1))
        
        print("🔄 Training simple model for 1 epoch...")
        
        # Train for 1 epoch to see device usage
        history = model.fit(x_train, y_train, epochs=1, verbose=1)
        
        print("✅ Model training test completed")
        print("   Check the output above for device information")
        
    except Exception as e:
        print(f"❌ Model training test failed: {e}")

if __name__ == "__main__":
    check_gpu_setup()
    test_model_training_device()
    
    print("\n" + "=" * 50)
    print("🎯 Next Steps:")
    print("1. If GPU issues found, fix them first")
    print("2. If GPU works, check training data")
    print("3. Then investigate the high accuracy issue")
    print("=" * 50)