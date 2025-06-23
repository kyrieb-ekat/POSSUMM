# gpu_utils.py - GPU detection and configuration utilities

import os
import tensorflow as tf
from typing import List, Optional, Tuple, Dict, Any
import logging

def get_available_gpus() -> List[tf.config.PhysicalDevice]:
    """Detect and return available GPU devices.
    
    This function lists all physical GPU devices that TensorFlow can access.
    
    Returns:
        List of available GPU devices
    """
    gpus = tf.config.experimental.list_physical_devices('GPU')
    return gpus

def configure_gpu_memory_growth(gpus: Optional[List[tf.config.PhysicalDevice]] = None) -> bool:
    """Configure GPUs to use memory growth instead of allocating all memory upfront.
    
    By enabling memory growth, TensorFlow will only allocate GPU memory as needed,
    which can help avoid out-of-memory errors when sharing GPUs with other processes.
    
    Args:
        gpus: List of GPU devices to configure (if None, will detect automatically)
        
    Returns:
        True if GPUs were configured successfully, False otherwise
    """
    if gpus is None:
        gpus = get_available_gpus()
        
    if not gpus:
        logging.info("No GPUs detected.")
        return False
        
    try:
        # Enable memory growth for all GPUs
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logging.info(f"Successfully configured {len(gpus)} GPU(s) with memory growth enabled.")
        return True
    except RuntimeError as e:
        logging.error(f"Error configuring GPU memory growth: {e}")
        return False

def set_gpu_memory_limit(memory_limit_mb: int, 
                        gpu_index: int = 0) -> bool:
    """Limit the amount of GPU memory that TensorFlow can allocate.
    
    This is useful when you want to reserve some GPU memory for other processes
    or when you want to simulate a lower-memory environment.
    
    Args:
        memory_limit_mb: Memory limit in megabytes
        gpu_index: Index of the GPU to configure (default: 0)
        
    Returns:
        True if the memory limit was set successfully, False otherwise
    """
    gpus = get_available_gpus()
    
    if not gpus or gpu_index >= len(gpus):
        logging.warning(f"GPU with index {gpu_index} not available for memory limit configuration.")
        return False
        
    try:
        # Convert MB to bytes
        memory_limit_bytes = memory_limit_mb * 1024 * 1024
        
        # Create virtual device configuration
        virtual_devices = [tf.config.LogicalDeviceConfiguration(
            memory_limit=memory_limit_bytes)]
            
        # Apply the virtual device configuration
        tf.config.experimental.set_virtual_device_configuration(
            gpus[gpu_index], virtual_devices)
            
        logging.info(f"Successfully limited GPU {gpu_index} to {memory_limit_mb} MB.")
        return True
    except RuntimeError as e:
        logging.error(f"Error setting GPU memory limit: {e}")
        return False

def get_gpu_info() -> List[Dict[str, Any]]:
    """Get detailed information about available GPUs.
    
    Returns:
        List of dictionaries containing GPU information
    """
    gpus = get_available_gpus()
    gpu_info = []
    
    for i, gpu in enumerate(gpus):
        info = {
            'index': i,
            'name': gpu.name,
            'device_type': gpu.device_type,
        }
        
        # Try to get memory info
        try:
            memory_info = tf.config.experimental.get_memory_info(f'GPU:{i}')
            info['current_memory_mb'] = memory_info['current'] / (1024 * 1024)
            info['peak_memory_mb'] = memory_info['peak'] / (1024 * 1024)
        except (AttributeError, ValueError, RuntimeError):
            info['memory_info'] = 'Not available'
            
        # Try to get device details
        try:
            details = tf.config.experimental.get_device_details(gpu)
            info['details'] = details
        except (AttributeError, ValueError, RuntimeError):
            info['details'] = 'Not available'
            
        gpu_info.append(info)
        
    return gpu_info

def print_gpu_info() -> None:
    """Print information about available GPUs to the console."""
    gpus = get_available_gpus()
    
    if not gpus:
        print("No GPUs detected.")
        return
        
    print(f"\nGPU Information ({len(gpus)} devices found):")
    
    for i, gpu in enumerate(gpus):
        print(f"\nGPU {i}: {gpu.name}")
        
        # Try to get memory info
        try:
            memory_info = tf.config.experimental.get_memory_info(f'GPU:{i}')
            current_mb = memory_info['current'] / (1024 * 1024)
            peak_mb = memory_info['peak'] / (1024 * 1024)
            print(f"  Memory: Current {current_mb:.0f} MB, Peak {peak_mb:.0f} MB")
        except (AttributeError, ValueError, RuntimeError):
            print("  Memory info not available")
        
        # Check if virtual device configuration exists
        try:
            config = tf.config.experimental.get_virtual_device_configuration(gpu)
            if config:
                limit_mb = config[0].memory_limit / (1024 * 1024)
                print(f"  Memory limit: {limit_mb:.0f} MB")
            else:
                print("  No memory limit configured")
        except (AttributeError, ValueError, RuntimeError):
            print("  Virtual device configuration info not available")
            
        # Check memory growth status
        try:
            growth_enabled = tf.config.experimental.get_memory_growth(gpu)
            print(f"  Memory growth: {'Enabled' if growth_enabled else 'Disabled'}")
        except (AttributeError, ValueError, RuntimeError):
            print("  Memory growth status not available")

def select_best_gpu() -> int:
    """Select the GPU with the most available memory.
    
    Returns:
        Index of the GPU with most available memory, or -1 if no GPUs available
    """
    gpus = get_available_gpus()
    
    if not gpus:
        return -1
    
    # If only one GPU, return it
    if len(gpus) == 1:
        return 0
        
    # Try to find GPU with most available memory
    best_gpu = 0
    max_free = 0
    
    for i, _ in enumerate(gpus):
        try:
            memory_info = tf.config.experimental.get_memory_info(f'GPU:{i}')
            # Estimate free memory as difference between peak and current
            free_memory = memory_info['peak'] - memory_info['current']
            
            if free_memory > max_free:
                max_free = free_memory
                best_gpu = i
                
        except (AttributeError, ValueError, RuntimeError):
            # If we can't get memory info, just use the first GPU
            pass
            
    return best_gpu

def set_visible_devices(gpu_indices: List[int]) -> bool:
    """Limit TensorFlow to only use the specified GPUs.
    
    Args:
        gpu_indices: List of GPU indices to make visible to TensorFlow
        
    Returns:
        True if devices were set successfully, False otherwise
    """
    gpus = get_available_gpus()
    
    if not gpus:
        logging.warning("No GPUs detected.")
        return False
        
    # Validate indices
    valid_indices = [i for i in gpu_indices if i < len(gpus)]
    
    if len(valid_indices) != len(gpu_indices):
        invalid = set(gpu_indices) - set(valid_indices)
        logging.warning(f"Some GPU indices are invalid and will be ignored: {invalid}")
        
    if not valid_indices:
        logging.warning("No valid GPU indices provided.")
        return False
        
    # Select the specified GPUs
    visible_gpus = [gpus[i] for i in valid_indices]
    
    try:
        # Set visible devices
        tf.config.experimental.set_visible_devices(visible_gpus, 'GPU')
        logging.info(f"Successfully limited TensorFlow to GPUs: {valid_indices}")
        return True
    except RuntimeError as e:
        logging.error(f"Error setting visible devices: {e}")
        return False