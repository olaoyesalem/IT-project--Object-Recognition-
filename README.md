# Object Recognition Project 🎯

A **robust and feature-rich** object detection system using OpenCV and YOLOv3 deep learning model. This professional-grade project includes real-time detection, video processing, object tracking, comprehensive analytics, and extensive configuration options.

## 🌟 Key Features

### Detection Capabilities
- **Real-time Object Detection**: Live detection from webcam with FPS counter
- **Image Object Detection**: Process single images or entire directories
- **Video Object Detection**: Process video files with progress tracking
- **80 Object Classes**: Detects 80 different object classes from COCO dataset

### Advanced Features
- **Object Tracking**: Track objects across frames with unique IDs and motion trails
- **Comprehensive Analytics**: Generate detailed statistics, reports, and visualizations
- **Configuration System**: YAML-based configuration for easy parameter management
- **Error Handling & Logging**: Robust error handling with detailed logging
- **Modular Architecture**: Clean, reusable code with separate modules
- **GPU Support**: Optional GPU acceleration for faster processing

### Output & Reporting
- **Visual Output**: Annotated images/videos with bounding boxes and labels
- **Screenshot Capture**: Save frames during real-time detection
- **JSON/CSV Export**: Export detection data and statistics
- **Analytics Reports**: Comprehensive reports with class counts and confidence scores

## 📋 Requirements

- Python 3.7+
- OpenCV (with optional CUDA support for GPU)
- NumPy
- SciPy
- PyYAML
- Webcam (for real-time detection)

## 🚀 Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd object_recognition
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   # venv\Scripts\activate  # On Windows
   ```

3. **Install required packages:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download YOLO model files:**
   
   Download the following files and place them in the `models/` directory:

   - **yolov3.weights** (237 MB):
     ```bash
     cd models
     curl -O https://pjreddie.com/media/files/yolov3.weights
     ```

   - **yolov3.cfg**:
     ```bash
     curl -O https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg
     ```

   - **coco.names**:
     ```bash
     curl -O https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names
     cd ..
     ```

## 📁 Project Structure

```
object_recognition/
├── advanced_detection.py     # 🚀 Advanced demo with all features
├── realtime_detection.py     # Real-time webcam detection (basic)
├── image_detection.py         # Static image detection
├── video_detection.py         # Video file processing
├── detector.py                # Core detector module with error handling
├── tracker.py                 # Object tracking across frames
├── analytics.py               # Analytics and reporting
├── config_manager.py          # Configuration management
├── config.yaml                # ⚙️  Configuration file
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── object_detection.log       # Log file (generated)
├── models/                    # YOLO model files
│   ├── yolov3.weights        # Download separately
│   ├── yolov3.cfg            # Download separately
│   └── coco.names            # Downloaded ✓
├── data/                      # Place your test images here
├── output/                    # Processed images/videos
│   ├── screenshots/          # Screenshots from real-time detection
│   └── reports/              # Analytics reports (JSON/CSV)
└── .gitignore
```

## 🎯 Usage

### 🚀 Advanced Detection (Recommended)

The advanced detection script includes all features: tracking, analytics, and configuration.

**Real-time detection with tracking:**
```bash
python advanced_detection.py --mode realtime
```

**Process video with analytics:**
```bash
python advanced_detection.py --mode video -i path/to/video.mp4
```

**With custom configuration:**
```bash
python advanced_detection.py --mode realtime -c custom_config.yaml
```

**Override specific settings:**
```bash
python advanced_detection.py --mode realtime --confidence 0.6 --no-tracking
```

**Interactive Controls (Real-time mode):**
- `q` - Quit
- `s` - Save screenshot
- `r` - Generate analytics report
- `t` - Toggle tracking on/off
- `a` - Toggle motion trails on/off

### 📹 Video Processing

**Process a video file:**
```bash
python video_detection.py -i path/to/video.mp4 -o output/result.mp4
```

**With statistics export:**
```bash
python video_detection.py -i video.mp4 --save-stats
```

**Quiet mode (no progress output):**
```bash
python video_detection.py -i video.mp4 --quiet
```

### 📸 Image Detection

**Process a single image:**
```bash
python image_detection.py -i path/to/image.jpg -o output/result.jpg
```

**Process all images in a directory:**
```bash
python image_detection.py -i data/ -o output/
```

**Don't display results (batch processing):**
```bash
python image_detection.py -i data/ -o output/ --no-show
```

**Adjust detection parameters:**
```bash
python image_detection.py -i image.jpg --confidence 0.6 --nms 0.3
```

### 🎥 Basic Real-time Detection

**Simple webcam detection (no tracking):**
```bash
python realtime_detection.py
```

### ⚙️ Configuration

Edit `config.yaml` to customize:
- Detection thresholds
- Tracking parameters
- Analytics settings
- Visualization options
- Performance settings
- Output preferences

Example configuration snippet:
```yaml
detection:
  confidence_threshold: 0.5
  nms_threshold: 0.4

tracking:
  enabled: true
  max_disappeared: 30
  show_trails: true

analytics:
  enabled: true
  export_format: "both"  # json, csv, or both
```

## 🔍 Detected Object Classes

The YOLO model can detect 80 different object classes from the COCO dataset, including:

- **People**: person
- **Vehicles**: car, motorcycle, airplane, bus, train, truck, boat
- **Animals**: bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe
- **Outdoor objects**: traffic light, fire hydrant, stop sign, parking meter, bench
- **Sports**: baseball bat, baseball glove, skateboard, surfboard, tennis racket
- **Kitchen**: bottle, wine glass, cup, fork, knife, spoon, bowl
- **Food**: banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake
- **Furniture**: chair, couch, potted plant, bed, dining table, toilet
- **Electronics**: TV, laptop, mouse, remote, keyboard, cell phone
- **Appliances**: microwave, oven, toaster, sink, refrigerator
- And many more...

## 🎨 Features Showcase

### Object Tracking
The tracking system assigns unique IDs to detected objects and follows them across frames:
- Persistent object IDs across frames
- Motion trail visualization
- Handles occlusions and temporary disappearances
- Centroid-based matching algorithm

### Analytics & Reporting
Comprehensive analytics with multiple export formats:
- **Summary Statistics**: Total detections, unique classes, confidence scores
- **Timeline Data**: Frame-by-frame detection records
- **Class Distribution**: Count and percentage of each object class
- **Export Formats**: JSON (detailed), CSV (summary and timeline)

### Configuration System
Flexible YAML-based configuration:
- Centralized parameter management
- Easy experimentation with different settings
- Override via command-line arguments
- Validation and error checking

## 🛠️ Customization

### Adjusting Detection Sensitivity

You can modify the confidence threshold and NMS threshold in `config.yaml` or via command-line:

- **Confidence Threshold** (0.0-1.0): Higher values = fewer but more confident detections
  ```yaml
  detection:
    confidence_threshold: 0.6  # Stricter detection
  ```

- **NMS Threshold** (0.0-1.0): Controls overlapping box suppression
  ```yaml
  detection:
    nms_threshold: 0.3  # More aggressive suppression
  ```

### Tracking Parameters

Adjust tracking behavior:
```yaml
tracking:
  max_disappeared: 30      # Frames before deregistering
  max_distance: 50         # Pixel distance for matching
  trail_length: 10         # Number of trail points
```

### Using Different YOLO Models

You can use other YOLO variants for different performance trade-offs:

- **YOLOv3-tiny**: Faster but less accurate
  - Download from: https://pjreddie.com/media/files/yolov3-tiny.weights
  - Also need: yolov3-tiny.cfg
  - Update `config.yaml` with new filenames

- **YOLOv4**: More accurate but requires different model files
  - Check: https://github.com/AlexeyAB/darknet

### Class Filtering

Filter specific object classes in `config.yaml`:
```yaml
filters:
  include_classes: ["person", "car", "dog"]  # Only detect these
  exclude_classes: ["cell phone"]            # Exclude these
  min_object_size: 20                        # Minimum size in pixels
```

## 📊 Performance Tips

1. **For faster processing**: Use YOLOv3-tiny model
2. **For better accuracy**: Increase confidence threshold
3. **For real-time performance**: Ensure good lighting and stable camera
4. **GPU Acceleration**: Install OpenCV with CUDA support for GPU processing

## 🐛 Troubleshooting

**Issue: "Could not open webcam"**
- Make sure no other application is using the webcam
- Check camera permissions in System Preferences (macOS)

**Issue: Model files not found**
- Ensure all model files are downloaded to the `models/` directory
- Check file names match exactly (case-sensitive)

**Issue: Slow detection**
- Try using YOLOv3-tiny for faster processing
- Reduce input image resolution
- Use a machine with GPU support

**Issue: No objects detected**
- Lower the confidence threshold (--confidence 0.3)
- Ensure good lighting conditions
- Check if the object is in the 80 COCO classes

## 📝 Example Output

### Real-time Detection
```
🚀 Starting Advanced Real-time Detection with Tracking
======================================================================
Loading YOLO model...
Model loaded successfully! 80 classes available.
✓ Object tracking enabled

📹 Webcam opened successfully!

Controls:
  'q' - Quit
  's' - Save screenshot
  'r' - Generate and save report
  't' - Toggle tracking
  'a' - Toggle trails

Frame: 450 | FPS: 28.5 | Objects: 3 | Total Tracked: 7
```

### Video Processing
```
🎬 Processing Video: traffic.mp4
======================================================================
Loading YOLO model...
Model loaded successfully! 80 classes available.

📹 Video Info:
  Resolution: 1920x1080
  FPS: 30
  Total Frames: 900
  Duration: 30.00s
  Output: output/processed_traffic.mp4

⏳ Processing frames...
  Progress: 50.0% | Frame 450/900 | Processing FPS: 15.2 | ETA: 30s

✅ Processing complete!
  Processing time: 59.21s
  Average FPS: 15.2
  Output saved: output/processed_traffic.mp4
```

### Analytics Report
```
======================================================================
 DETECTION ANALYSIS SUMMARY
======================================================================

📊 Overall Statistics:
  Total Frames Analyzed: 900
  Frames with Detections: 875
  Detection Rate: 97.22%
  Total Detections: 2847
  Unique Classes: 8
  Avg Objects/Frame: 3.16

🎯 Detection by Class:
  Class                Count      %          Avg Conf
  --------------------------------------------------
  car                  1523       53.50%     0.8945
  person               892        31.33%     0.9123
  truck                234        8.22%      0.8567
  traffic light        98         3.44%      0.7834
  bus                  45         1.58%      0.9234
  motorcycle           32         1.12%      0.8456
  bicycle              18         0.63%      0.8123
  stop sign            5          0.18%      0.9012

======================================================================

📁 Complete report generated in: output/reports
✓ Analysis exported to output/reports/report_20251119_143025.json
✓ Summary exported to output/reports/report_summary_20251119_143025.csv
✓ Timeline exported to output/reports/report_timeline_20251119_143025.csv
```

## 🎓 Learning Resources

- [YOLO: Real-Time Object Detection](https://pjreddie.com/darknet/yolo/)
- [OpenCV Documentation](https://docs.opencv.org/)
- [COCO Dataset](http://cocodataset.org/)

## 📄 License

This project is open source and available for educational purposes.

## 🤝 Contributing

Feel free to fork this project and submit pull requests with improvements!

## 📧 Contact

For questions or issues, please open an issue in the project repository.

---

**Happy Object Detecting! 🎉**
