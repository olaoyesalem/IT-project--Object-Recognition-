#!/bin/bash
# Setup script for Object Recognition Project

echo "=========================================="
echo " Object Recognition Project Setup"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python3 --version

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Download model files
echo ""
echo "=========================================="
echo " Downloading YOLO model files"
echo "=========================================="
echo ""

cd models

# Download yolov3.weights if not already downloaded or is empty
if [ ! -f "yolov3.weights" ] || [ ! -s "yolov3.weights" ]; then
    echo "Downloading yolov3.weights (237 MB)..."
    echo "This may take a few minutes..."
    curl -L -O https://pjreddie.com/media/files/yolov3.weights
    
    if [ $? -eq 0 ]; then
        echo "✓ yolov3.weights downloaded successfully!"
    else
        echo "✗ Failed to download yolov3.weights"
        echo "Please download manually from: https://pjreddie.com/media/files/yolov3.weights"
    fi
else
    echo "✓ yolov3.weights already exists"
fi

# Download yolov3.cfg if not present
if [ ! -f "yolov3.cfg" ]; then
    echo ""
    echo "Downloading yolov3.cfg..."
    curl -L -O https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg
    
    if [ $? -eq 0 ]; then
        echo "✓ yolov3.cfg downloaded successfully!"
    else
        echo "✗ Failed to download yolov3.cfg"
    fi
else
    echo "✓ yolov3.cfg already exists"
fi

# Download coco.names if not present
if [ ! -f "coco.names" ]; then
    echo ""
    echo "Downloading coco.names..."
    curl -L -O https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names
    
    if [ $? -eq 0 ]; then
        echo "✓ coco.names downloaded successfully!"
    else
        echo "✗ Failed to download coco.names"
    fi
else
    echo "✓ coco.names already exists"
fi

cd ..

# Create output directories
echo ""
echo "Creating output directories..."
mkdir -p output/screenshots
mkdir -p output/reports
echo "✓ Directories created"

# Run test script
echo ""
echo "=========================================="
echo " Running system test"
echo "=========================================="
echo ""
python test_system.py

echo ""
echo "=========================================="
echo " Setup Complete!"
echo "=========================================="
echo ""
echo "To get started:"
echo "  1. Activate virtual environment: source venv/bin/activate"
echo "  2. Run real-time detection: python advanced_detection.py --mode realtime"
echo "  3. Process an image: python image_detection.py -i data/your_image.jpg"
echo "  4. Read GETTING_STARTED.md for more info"
echo ""
