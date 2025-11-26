#!/usr/bin/env python3
"""
Quick Test Script
Verifies that all modules can be imported and basic functionality works
"""

import sys
import os

def test_imports():
    """Test if all modules can be imported"""
    print("🧪 Testing module imports...")
    
    try:
        import cv2
        print("  ✓ OpenCV")
    except ImportError as e:
        print(f"  ✗ OpenCV: {e}")
        return False
    
    try:
        import numpy
        print("  ✓ NumPy")
    except ImportError as e:
        print(f"  ✗ NumPy: {e}")
        return False
    
    try:
        import scipy
        print("  ✓ SciPy")
    except ImportError as e:
        print(f"  ✗ SciPy: {e}")
        return False
    
    try:
        import yaml
        print("  ✓ PyYAML")
    except ImportError as e:
        print(f"  ✗ PyYAML: {e}")
        return False
    
    try:
        from detector import YOLODetector
        print("  ✓ detector module")
    except ImportError as e:
        print(f"  ✗ detector module: {e}")
        return False
    
    try:
        from tracker import ObjectTracker
        print("  ✓ tracker module")
    except ImportError as e:
        print(f"  ✗ tracker module: {e}")
        return False
    
    try:
        from analytics import DetectionAnalytics
        print("  ✓ analytics module")
    except ImportError as e:
        print(f"  ✗ analytics module: {e}")
        return False
    
    try:
        from config_manager import Config
        print("  ✓ config_manager module")
    except ImportError as e:
        print(f"  ✗ config_manager module: {e}")
        return False
    
    return True

def test_model_files():
    """Check if model files exist"""
    print("\n📁 Checking model files...")
    
    models_dir = "models"
    required_files = {
        "yolov3.weights": "https://pjreddie.com/media/files/yolov3.weights",
        "yolov3.cfg": "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg",
        "coco.names": "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"
    }
    
    all_exist = True
    for filename, url in required_files.items():
        path = os.path.join(models_dir, filename)
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"  ✓ {filename} ({size:,} bytes)")
        else:
            print(f"  ✗ {filename} - Missing!")
            print(f"     Download from: {url}")
            all_exist = False
    
    return all_exist

def test_config():
    """Test configuration loading"""
    print("\n⚙️  Testing configuration...")
    
    try:
        from config_manager import Config
        config = Config("config.yaml")
        
        # Test some basic config values
        conf_thresh = config.get('detection.confidence_threshold')
        nms_thresh = config.get('detection.nms_threshold')
        
        print(f"  ✓ Configuration loaded")
        print(f"    - Confidence threshold: {conf_thresh}")
        print(f"    - NMS threshold: {nms_thresh}")
        print(f"    - Tracking enabled: {config.get('tracking.enabled')}")
        
        return True
    except Exception as e:
        print(f"  ✗ Configuration error: {e}")
        return False

def test_directories():
    """Check if output directories exist"""
    print("\n📂 Checking output directories...")
    
    dirs = ['output', 'output/screenshots', 'output/reports', 'data']
    
    for dir_path in dirs:
        if os.path.exists(dir_path):
            print(f"  ✓ {dir_path}")
        else:
            print(f"  ℹ  {dir_path} - Will be created when needed")
    
    return True

def test_webcam():
    """Test webcam availability"""
    print("\n📹 Testing webcam...")
    
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                height, width = frame.shape[:2]
                print(f"  ✓ Webcam available ({width}x{height})")
                cap.release()
                return True
            else:
                print("  ⚠  Webcam opened but couldn't read frame")
                cap.release()
                return False
        else:
            print("  ✗ Could not open webcam")
            print("    (This is OK if you only want to process images/videos)")
            return False
    except Exception as e:
        print(f"  ✗ Webcam test failed: {e}")
        return False

def main():
    print("="*70)
    print(" Object Recognition Project - System Test")
    print("="*70)
    
    results = {
        'imports': test_imports(),
        'model_files': test_model_files(),
        'config': test_config(),
        'directories': test_directories(),
        'webcam': test_webcam()
    }
    
    print("\n" + "="*70)
    print(" Test Summary")
    print("="*70)
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {test_name.replace('_', ' ').title():<20} {status}")
    
    print("\n" + "="*70)
    
    critical_tests = ['imports', 'model_files', 'config']
    critical_passed = all(results[test] for test in critical_tests)
    
    if critical_passed:
        print("✅ System is ready!")
        print("\nQuick Start:")
        print("  python advanced_detection.py --mode realtime")
        print("  python image_detection.py -i data/your_image.jpg")
        print("  python video_detection.py -i your_video.mp4")
        return 0
    else:
        print("⚠️  Some critical tests failed!")
        print("\nPlease fix the issues above before running the project.")
        if not results['model_files']:
            print("\n💡 Tip: Run these commands to download model files:")
            print("  cd models")
            print("  curl -O https://pjreddie.com/media/files/yolov3.weights")
            print("  curl -O https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg")
            print("  cd ..")
        return 1

if __name__ == "__main__":
    sys.exit(main())
