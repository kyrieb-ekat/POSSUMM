#!/usr/bin/env python3
# test_disambiguation_api.py
"""
Test script for the disambiguation API.
"""

import requests
import json
from pathlib import Path
from PIL import Image
import io

def test_api():
    """Test the disambiguation API."""
    BASE_URL = "http://localhost:8000"
    
    print("🧪 Testing POSSUMM Disambiguation API")
    print("=" * 50)
    
    # Test 1: Health check
    print("\n1. Testing health endpoint...")
    try:
        response = requests.get(f"{BASE_URL}/health")
        if response.status_code == 200:
            health_data = response.json()
            print(f"✅ API is healthy")
            print(f"   Disambiguation available: {health_data.get('disambiguation_available', False)}")
            print(f"   Active sessions: {health_data.get('active_sessions', 0)}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ Could not connect to API: {e}")
        print("   Make sure to run: python disambiguation_api.py")
        return
    
    # Test 2: Create a test image
    print("\n2. Creating test image...")
    test_image = Image.new('RGB', (224, 224), color=(150, 100, 200))
    img_buffer = io.BytesIO()
    test_image.save(img_buffer, format='JPEG')
    img_buffer.seek(0)
    
    # Test 3: Upload and classify
    print("\n3. Testing image classification...")
    try:
        files = {'file': ('test_image.jpg', img_buffer, 'image/jpeg')}
        data = {
            'always_disambiguate': True,
            'confidence_threshold': 0.85,
            'max_iterations': 3
        }
        
        response = requests.post(f"{BASE_URL}/classify", files=files, data=data)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Classification successful")
            print(f"   Session ID: {result.get('session_id', 'N/A')}")
            print(f"   Status: {result.get('status', 'N/A')}")
            
            # Print initial prediction
            initial = result.get('initial_prediction', {})
            print(f"   Initial prediction: {initial.get('display_name', 'N/A')} ({initial.get('confidence', 0):.3f})")
            
            if result.get('status') == 'disambiguating':
                print(f"   Current iteration: {result.get('current_iteration', 0)}")
                print(f"   Reference images: {len(result.get('reference_images', []))}")
                
                # Test disambiguation feedback
                session_id = result.get('session_id')
                if session_id:
                    test_disambiguation_feedback(BASE_URL, session_id)
            
        else:
            print(f"❌ Classification failed: {response.status_code}")
            print(f"   Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Classification test failed: {e}")

def test_disambiguation_feedback(base_url: str, session_id: str):
    """Test disambiguation feedback."""
    print(f"\n4. Testing disambiguation feedback...")
    
    # Simulate selecting class 2 (Beneventan)
    selected_class = 2
    
    try:
        response = requests.post(f"{base_url}/disambiguate/{session_id}", 
                               json={"selected_class": selected_class})
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Feedback submitted successfully")
            print(f"   Status: {result.get('status', 'N/A')}")
            
            if result.get('status') == 'complete':
                final_result = result.get('final_result', {})
                print(f"   Final prediction: {final_result.get('final_class_name', 'N/A')}")
                print(f"   Final confidence: {final_result.get('final_confidence', 0):.3f}")
                print(f"   Iterations: {final_result.get('iterations_completed', 0)}")
            else:
                print(f"   Current iteration: {result.get('current_iteration', 0)}")
                print(f"   Reference images: {len(result.get('reference_images', []))}")
                
                # Could continue with more iterations here
                
        else:
            print(f"❌ Feedback failed: {response.status_code}")
            print(f"   Response: {response.text}")
            
    except Exception as e:
        print(f"❌ Feedback test failed: {e}")

def test_session_status(base_url: str, session_id: str):
    """Test session status endpoint."""
    print(f"\n5. Testing session status...")
    
    try:
        response = requests.get(f"{base_url}/session/{session_id}")
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Session status retrieved")
            print(f"   Session ID: {result.get('session_id', 'N/A')}")
            print(f"   Current iteration: {result.get('current_iteration', 0)}")
            print(f"   Is complete: {result.get('is_complete', False)}")
            
        else:
            print(f"❌ Session status failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Session status test failed: {e}")

if __name__ == "__main__":
    test_api()