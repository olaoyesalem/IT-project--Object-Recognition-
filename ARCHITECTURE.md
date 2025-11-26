# Project Architecture

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    Object Recognition System                     │
│                         (Advanced)                               │
└─────────────────────────────────────────────────────────────────┘
                                │
                ┌───────────────┴───────────────┐
                │                               │
         ┌──────▼──────┐                ┌──────▼──────┐
         │   Input     │                │Configuration│
         │   Sources   │                │   Manager   │
         └──────┬──────┘                └──────┬──────┘
                │                               │
      ┌─────────┼─────────┐                   │
      │         │         │                   │
   ┌──▼──┐   ┌─▼──┐   ┌──▼──┐               │
   │Image│   │Video│   │Webcam│              │
   └──┬──┘   └──┬──┘   └──┬──┘               │
      │         │         │                   │
      └─────────┼─────────┘                   │
                │                             │
         ┌──────▼──────┐◄────────────────────┘
         │   YOLO      │   config.yaml
         │  Detector   │   (detector.py)
         └──────┬──────┘
                │
         ┌──────▼──────┐
         │  Detection  │
         │   Results   │
         └──────┬──────┘
                │
      ┌─────────┼─────────┐
      │         │         │
   ┌──▼──┐   ┌─▼──┐   ┌──▼──┐
   │Track│   │Draw│   │Stats│
   │(opt)│   │Boxes│  │     │
   └──┬──┘   └──┬──┘   └──┬──┘
      │         │         │
      │    ┌────▼────┐    │
      │    │Annotated│    │
      │    │  Output │    │
      │    └────┬────┘    │
      │         │         │
      └─────────┼─────────┘
                │
      ┌─────────┼─────────┐
      │         │         │
   ┌──▼──┐   ┌─▼──┐   ┌──▼───┐
   │Save │   │Display││Reports│
   │File │   │Screen ││JSON/CSV│
   └─────┘   └───────┘└───────┘
```

## Module Architecture

```
┌────────────────────────────────────────────────────────────┐
│                     User Interface Layer                    │
├────────────────────────────────────────────────────────────┤
│  advanced_detection.py  │  realtime_detection.py           │
│  image_detection.py     │  video_detection.py              │
└────────────────────────────────────────────────────────────┘
                           │
┌────────────────────────────────────────────────────────────┐
│                    Application Layer                        │
├────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │   Detector   │  │   Tracker    │  │  Analytics   │    │
│  │ (detector.py)│  │(tracker.py)  │  │(analytics.py)│    │
│  │              │  │              │  │              │    │
│  │ - Load Model │  │ - Track IDs  │  │ - Statistics │    │
│  │ - Detect     │  │ - Centroids  │  │ - Reports    │    │
│  │ - Draw Boxes │  │ - Trails     │  │ - Export     │    │
│  └──────────────┘  └──────────────┘  └──────────────┘    │
│                                                             │
└────────────────────────────────────────────────────────────┘
                           │
┌────────────────────────────────────────────────────────────┐
│                  Configuration Layer                        │
├────────────────────────────────────────────────────────────┤
│  Config Manager (config_manager.py)                         │
│  - Load YAML                                                │
│  - Validate Settings                                        │
│  - Provide Defaults                                         │
│  - Handle Overrides                                         │
└────────────────────────────────────────────────────────────┘
                           │
┌────────────────────────────────────────────────────────────┐
│                      Data Layer                             │
├────────────────────────────────────────────────────────────┤
│  OpenCV    │  NumPy    │  SciPy    │  YOLO Model           │
│  (cv2)     │  (arrays) │(distance) │  (weights/cfg)        │
└────────────────────────────────────────────────────────────┘
```

## Data Flow

### Real-time Detection Flow

```
Webcam
  │
  ▼
Capture Frame ──────────────────────────────┐
  │                                         │
  ▼                                         │
[Detector.detect()]                         │
  │                                         │
  ├─► Detections (boxes, classes, conf)    │
  │                                         │
  ▼                                         │
[Tracker.update()] ◄─── if tracking enabled│
  │                                         │
  ├─► Object IDs                            │
  ├─► Centroids                             │
  └─► Trails                                │
  │                                         │
  ▼                                         │
[Draw on Frame]                             │
  │                                         │
  ├─► Boxes                                 │
  ├─► Labels                                │
  ├─► IDs (if tracking)                     │
  └─► Trails (if tracking)                  │
  │                                         │
  ▼                                         │
Display Frame ──────────────────────────────┘
  │
  ├─► Press 's' → Save Screenshot
  ├─► Press 'r' → Generate Report
  ├─► Press 't' → Toggle Tracking
  ├─► Press 'a' → Toggle Trails
  └─► Press 'q' → Exit + Final Report
```

### Video Processing Flow

```
Video File
  │
  ▼
Open Video
  │
  ▼
Get Properties (fps, resolution, frames)
  │
  ▼
Create Output Video Writer
  │
  ▼
┌─────────────────────────────────┐
│   For Each Frame (loop)         │
│  ┌───────────────────────────┐  │
│  │ Read Frame                │  │
│  │   ▼                       │  │
│  │ Detect Objects            │  │
│  │   ▼                       │  │
│  │ Track Objects (optional)  │  │
│  │   ▼                       │  │
│  │ Draw Annotations          │  │
│  │   ▼                       │  │
│  │ Record Analytics          │  │
│  │   ▼                       │  │
│  │ Write to Output           │  │
│  │   ▼                       │  │
│  │ Show Progress             │  │
│  └───────────────────────────┘  │
└─────────────────────────────────┘
  │
  ▼
Close Video Files
  │
  ▼
Generate Analytics Report
  │
  ├─► JSON (full data)
  ├─► CSV Summary (statistics)
  └─► CSV Timeline (frame-by-frame)
```

## Component Interactions

```
┌─────────────────────────────────────────────────────────────┐
│                      advanced_detection.py                   │
│                    (Main Application)                        │
└─────────────────────────────────────────────────────────────┘
       │         │         │         │
       │         │         │         │
   ┌───▼───┐ ┌──▼───┐ ┌───▼────┐ ┌─▼──────┐
   │Config │ │Detect│ │Tracker │ │Analytics│
   │Manager│ │or    │ │        │ │         │
   └───┬───┘ └──┬───┘ └───┬────┘ └─┬──────┘
       │         │         │         │
       │    ┌────▼────┐    │         │
       │    │  Image  │    │         │
       │    │  Frame  │    │         │
       │    └────┬────┘    │         │
       │         │         │         │
       │    ┌────▼────────┐│         │
       └───►│ Detections  ││         │
            └────┬────────┘│         │
                 │         │         │
            ┌────▼─────────▼───┐     │
            │ Tracked Objects  │     │
            └────┬─────────────┘     │
                 │                   │
            ┌────▼───────────────────▼─┐
            │   Analytics Data         │
            └────┬─────────────────────┘
                 │
            ┌────▼────┐
            │ Reports │
            └─────────┘
```

## Class Hierarchy

```
YOLODetector
├── __init__(models_dir, confidence, nms, use_gpu)
├── load_model(weights, config, names)
├── detect(image, draw_boxes, return_image)
├── get_statistics(detections)
└── save_detections(detections, output_path)

ObjectTracker
├── __init__(max_disappeared, max_distance)
├── register(centroid, class, confidence, box)
├── deregister(object_id)
├── update(detections)
├── get_object_info(object_id)
├── draw_tracks(frame, show_trails, trail_length)
└── get_statistics()

DetectionAnalytics
├── __init__()
├── add_frame_detection(frame_num, timestamp, detections)
├── set_metadata(**kwargs)
├── get_summary()
├── get_timeline()
├── get_object_appearances()
├── export_to_json(output_path)
├── export_summary_to_csv(output_path)
├── export_timeline_to_csv(output_path)
├── print_summary()
└── generate_report(output_dir, base_name)

Config
├── __init__(config_path)
├── load_from_file(config_path)
├── get(key_path, default)
├── set(key_path, value)
├── save_to_file(output_path)
├── get_model_paths()
└── validate()
```

## Configuration Hierarchy

```
config.yaml
├── model
│   ├── models_dir
│   ├── weights
│   ├── config
│   ├── names
│   └── use_gpu
├── detection
│   ├── confidence_threshold
│   └── nms_threshold
├── tracking
│   ├── enabled
│   ├── max_disappeared
│   ├── max_distance
│   ├── show_trails
│   └── trail_length
├── video
│   ├── show_progress
│   ├── frame_skip
│   ├── codec
│   └── save_video
├── analytics
│   ├── enabled
│   ├── save_stats
│   ├── export_format
│   └── output_dir
├── visualization
│   ├── draw_boxes
│   ├── font_scale
│   ├── box_thickness
│   ├── show_confidence
│   ├── show_frame_counter
│   └── show_fps
├── output
│   ├── output_dir
│   ├── save_screenshots
│   └── screenshot_dir
├── logging
│   ├── level
│   ├── log_file
│   ├── console
│   └── file
├── performance
│   ├── input_size
│   ├── multi_threading
│   └── num_threads
└── filters
    ├── include_classes
    ├── exclude_classes
    ├── min_object_size
    └── max_object_size
```

## File Dependencies

```
advanced_detection.py
├── imports: detector, tracker, analytics, config_manager
├── uses: cv2, argparse, sys, os
└── creates: screenshots, reports, logs

detector.py
├── imports: cv2, numpy, logging, json
├── uses: YOLO model files
└── creates: detections, logs

tracker.py
├── imports: numpy, scipy, cv2
├── uses: detections from detector
└── creates: object IDs, trails

analytics.py
├── imports: json, csv, collections
├── uses: detection data
└── creates: JSON/CSV reports

config_manager.py
├── imports: yaml, os, logging
├── uses: config.yaml
└── creates: validated config object
```

---

This architecture demonstrates:
- **Separation of Concerns**: Each module has a specific responsibility
- **Modularity**: Components can be used independently
- **Extensibility**: Easy to add new features
- **Maintainability**: Clear structure and dependencies
- **Scalability**: Can handle various input types and sizes
