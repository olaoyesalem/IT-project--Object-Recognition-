# Getting Started Guide 🚀

This guide will help you get up and running with the Object Recognition project.

## Prerequisites

- Python 3.7 or higher
- pip (Python package installer)
- Webcam (optional, for real-time detection)
- ~250 MB free disk space (for model files)

## Step-by-Step Setup

### 1. Navigate to Project Directory

```bash
cd "/Users/nyxaris/Desktop/IT project/object_recognition"
```

### 2. Create Virtual Environment (Recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
```

On Windows:
```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- opencv-python (4.8.1.78)
- numpy (1.24.3)
- scipy (1.11.3)
- PyYAML (6.0.1)

### 4. Download Model Files

The model files are already partially downloaded. You need the weights file:

```bash
cd models
curl -O https://pjreddie.com/media/files/yolov3.weights
cd ..
```

**Note**: The weights file is ~237 MB and may take a few minutes to download.

Alternative: Download manually from https://pjreddie.com/media/files/yolov3.weights and place in the `models/` directory.

### 5. Verify Installation

Run the test script to verify everything is set up correctly:

```bash
python test_system.py
```

This will check:
- ✓ All Python packages are installed
- ✓ Model files are present
- ✓ Configuration is valid
- ✓ Directories are ready
- ✓ Webcam is available (optional)

## Quick Start Examples

### Example 1: Real-time Detection (Webcam)

```bash
python advanced_detection.py --mode realtime
```

**Controls:**
- Press `q` to quit
- Press `s` to save screenshot
- Press `r` to generate report
- Press `t` to toggle tracking
- Press `a` to toggle trails

### Example 2: Process an Image

First, place an image in the `data/` directory, then:

```bash
python image_detection.py -i data/your_image.jpg
```

### Example 3: Process a Video

```bash
python video_detection.py -i path/to/your_video.mp4 --save-stats
```

### Example 4: Batch Process Images

Place multiple images in the `data/` directory, then:

```bash
python image_detection.py -i data/ -o output/ --no-show
```

## Configuration

### Basic Configuration

Edit `config.yaml` to customize behavior:

```yaml
detection:
  confidence_threshold: 0.5  # 0.0-1.0, higher = more strict
  nms_threshold: 0.4         # 0.0-1.0, lower = more suppression

tracking:
  enabled: true              # Enable object tracking
  show_trails: true          # Show motion trails

analytics:
  enabled: true              # Generate reports
  export_format: "both"      # json, csv, or both
```

### Command-line Overrides

You can override config settings via command-line:

```bash
python advanced_detection.py --mode realtime --confidence 0.6 --no-tracking
```

## Understanding the Output

### Real-time Detection
- **Green boxes**: Detected objects with labels and confidence scores
- **Colored trails**: Object motion paths (if tracking enabled)
- **IDs**: Unique identifiers for tracked objects

### Output Files

#### Screenshots
Saved to: `output/screenshots/`
- Format: `screenshot_YYYYMMDD_HHMMSS.jpg`
- Contains: Annotated frame with all detections

#### Processed Videos
Saved to: `output/`
- Format: `processed_<original_name>.mp4`
- Contains: Annotated video with detections and tracking

#### Analytics Reports
Saved to: `output/reports/`
- `report_*.json`: Complete detection data
- `report_summary_*.csv`: Class counts and statistics
- `report_timeline_*.csv`: Frame-by-frame timeline

#### Example Report Structure
```json
{
  "summary": {
    "overall": {
      "total_frames_analyzed": 450,
      "total_detections": 1234,
      "unique_classes": 8
    },
    "classes": {
      "person": {"count": 567, "percentage": 45.95},
      "car": {"count": 432, "percentage": 35.01}
    }
  },
  "timeline": [...],
  "detections": [...]
}
```

## Troubleshooting

### Issue: "Import cv2 could not be resolved"

**Solution**: Install OpenCV
```bash
pip install opencv-python
```

### Issue: "Model files not found"

**Solution**: Download the model files (see Step 4 above)

### Issue: "Could not open webcam"

**Solutions**:
1. Check if another application is using the webcam
2. On macOS: Check System Preferences → Security & Privacy → Camera
3. Try a different camera index: Edit the code and change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

### Issue: Slow detection speed

**Solutions**:
1. Use YOLOv3-tiny for faster processing:
   - Download yolov3-tiny.weights
   - Update config.yaml
2. Reduce input resolution in config.yaml
3. Process every Nth frame: Set `frame_skip: 2` in config.yaml
4. Use GPU acceleration (requires CUDA-enabled OpenCV)

### Issue: No objects detected

**Solutions**:
1. Lower confidence threshold: `--confidence 0.3`
2. Ensure good lighting
3. Check if object class is in COCO dataset (80 classes)
4. Verify model files are complete (yolov3.weights should be ~237 MB)

## Performance Tips

### For Real-time Detection
- Use YOLOv3-tiny model for faster FPS
- Reduce webcam resolution
- Disable motion trails if not needed
- Use GPU if available

### For Video Processing
- Enable `frame_skip` to process fewer frames
- Use `--quiet` flag to reduce output
- Process at lower resolution

### For Batch Image Processing
- Use `--no-show` to avoid display overhead
- Process multiple images in parallel (manually with multiple terminals)

## Advanced Usage

### Custom Configuration File

Create a custom config file:

```bash
cp config.yaml my_config.yaml
# Edit my_config.yaml
python advanced_detection.py --mode realtime -c my_config.yaml
```

### GPU Acceleration

If you have CUDA-enabled OpenCV:

```yaml
model:
  use_gpu: true
```

### Filter Specific Classes

Only detect people and cars:

```yaml
filters:
  include_classes: ["person", "car"]
```

Exclude certain classes:

```yaml
filters:
  exclude_classes: ["cell phone", "laptop"]
```

## Project Modules

- **detector.py**: Core YOLO detection with error handling
- **tracker.py**: Object tracking across frames
- **analytics.py**: Statistics and report generation
- **config_manager.py**: Configuration management
- **advanced_detection.py**: Full-featured demo script
- **realtime_detection.py**: Simple webcam detection
- **image_detection.py**: Image processing
- **video_detection.py**: Video file processing

## Next Steps

1. ✅ Run the test script: `python test_system.py`
2. ✅ Try real-time detection: `python advanced_detection.py --mode realtime`
3. ✅ Process a sample image: Place an image in `data/` and run `python image_detection.py -i data/your_image.jpg`
4. ✅ Experiment with config.yaml settings
5. ✅ Generate analytics reports
6. ✅ Try video processing

## Support

For issues or questions:
1. Check the main README.md
2. Review the troubleshooting section above
3. Check log file: `object_detection.log`
4. Run test script: `python test_system.py`

## Resources

- [YOLO Official Site](https://pjreddie.com/darknet/yolo/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [COCO Dataset Classes](http://cocodataset.org/)

---

**Happy Detecting! 🎉**
