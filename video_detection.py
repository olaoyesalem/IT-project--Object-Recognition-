"""
Video Object Detection using OpenCV and YOLOv3
This script detects objects in video files and saves the annotated output
"""

import cv2
import numpy as np
import os
import sys
import argparse
from datetime import datetime
import json

class VideoObjectDetector:
    def __init__(self, confidence_threshold=0.5, nms_threshold=0.4):
        """
        Initialize the video object detector
        
        Args:
            confidence_threshold: Minimum confidence for detection
            nms_threshold: Non-maximum suppression threshold
        """
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.net = None
        self.classes = []
        self.output_layers = []
        self.colors = []
        
    def load_model(self, weights_path, config_path, names_path):
        """Load YOLO model and class names"""
        if not all(os.path.exists(p) for p in [weights_path, config_path, names_path]):
            print("Error: Model files not found!")
            return False
        
        print("Loading YOLO model...")
        self.net = cv2.dnn.readNet(weights_path, config_path)
        
        with open(names_path, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]
        
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        
        self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
        
        print(f"Model loaded! {len(self.classes)} classes available.")
        return True
    
    def detect_objects(self, frame):
        """Detect objects in a frame"""
        height, width, channels = frame.shape
        
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_layers)
        
        class_ids = []
        confidences = []
        boxes = []
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > self.confidence_threshold:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.nms_threshold)
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        detected_objects = []
        
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = str(self.classes[class_ids[i]])
                confidence = confidences[i]
                color = self.colors[class_ids[i]]
                
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), 
                           font, 0.5, color, 2)
                
                detected_objects.append({
                    'class': label,
                    'confidence': confidence,
                    'box': [x, y, w, h]
                })
        
        return frame, detected_objects
    
    def process_video(self, video_path, output_path, show_progress=True, save_stats=False):
        """
        Process a video file
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video
            show_progress: Whether to show processing progress
            save_stats: Whether to save detection statistics
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            print(f"Error: Could not open video {video_path}")
            return False
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"\nVideo Properties:")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {fps}")
        print(f"  Total Frames: {total_frames}")
        print(f"  Duration: {total_frames/fps:.2f} seconds")
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        if not out.isOpened():
            print(f"Error: Could not create output video {output_path}")
            cap.release()
            return False
        
        # Statistics
        stats = {
            'video_path': video_path,
            'output_path': output_path,
            'total_frames': total_frames,
            'processed_frames': 0,
            'objects_detected': {},
            'frame_detections': []
        }
        
        frame_count = 0
        start_time = datetime.now()
        
        print("\nProcessing video...")
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            frame_count += 1
            
            # Detect objects
            annotated_frame, detected_objects = self.detect_objects(frame)
            
            # Update statistics
            for obj in detected_objects:
                class_name = obj['class']
                stats['objects_detected'][class_name] = stats['objects_detected'].get(class_name, 0) + 1
            
            if detected_objects:
                stats['frame_detections'].append({
                    'frame': frame_count,
                    'timestamp': frame_count / fps,
                    'objects': len(detected_objects),
                    'classes': [obj['class'] for obj in detected_objects]
                })
            
            # Add frame counter
            cv2.putText(annotated_frame, f"Frame: {frame_count}/{total_frames}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Objects: {len(detected_objects)}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Write frame
            out.write(annotated_frame)
            
            # Show progress
            if show_progress and frame_count % 30 == 0:
                progress = (frame_count / total_frames) * 100
                elapsed = (datetime.now() - start_time).total_seconds()
                fps_proc = frame_count / elapsed if elapsed > 0 else 0
                eta = (total_frames - frame_count) / fps_proc if fps_proc > 0 else 0
                print(f"  Progress: {progress:.1f}% | Frame: {frame_count}/{total_frames} | "
                      f"Processing FPS: {fps_proc:.1f} | ETA: {eta:.1f}s")
        
        # Cleanup
        stats['processed_frames'] = frame_count
        processing_time = (datetime.now() - start_time).total_seconds()
        
        cap.release()
        out.release()
        
        print(f"\n✓ Video processing complete!")
        print(f"  Output saved to: {output_path}")
        print(f"  Processing time: {processing_time:.2f} seconds")
        print(f"  Average FPS: {frame_count/processing_time:.2f}")
        
        # Display statistics
        print(f"\nDetection Summary:")
        print(f"  Total unique objects detected: {sum(stats['objects_detected'].values())}")
        print(f"  Object types found:")
        for obj_class, count in sorted(stats['objects_detected'].items(), key=lambda x: x[1], reverse=True):
            print(f"    - {obj_class}: {count} occurrences")
        
        # Save statistics
        if save_stats:
            stats_path = output_path.replace('.mp4', '_stats.json')
            with open(stats_path, 'w') as f:
                json.dump(stats, f, indent=2)
            print(f"\n✓ Statistics saved to: {stats_path}")
        
        return True

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Object Detection for Videos")
    parser.add_argument("-i", "--input", required=True, help="Input video path")
    parser.add_argument("-o", "--output", help="Output video path")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold (default: 0.5)")
    parser.add_argument("--nms", type=float, default=0.4, help="NMS threshold (default: 0.4)")
    parser.add_argument("--save-stats", action="store_true", help="Save detection statistics to JSON")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    
    args = parser.parse_args()
    
    # Check if input video exists
    if not os.path.exists(args.input):
        print(f"Error: Video file not found: {args.input}")
        sys.exit(1)
    
    # Generate output path if not provided
    if not args.output:
        base_name = os.path.splitext(os.path.basename(args.input))[0]
        args.output = f"output/detected_{base_name}.mp4"
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    
    # Paths to model files
    models_dir = "models"
    weights_path = os.path.join(models_dir, "yolov3.weights")
    config_path = os.path.join(models_dir, "yolov3.cfg")
    names_path = os.path.join(models_dir, "coco.names")
    
    # Initialize detector
    detector = VideoObjectDetector(
        confidence_threshold=args.confidence,
        nms_threshold=args.nms
    )
    
    # Load model
    if not detector.load_model(weights_path, config_path, names_path):
        print("\nPlease ensure model files are in the 'models' directory")
        sys.exit(1)
    
    # Process video
    success = detector.process_video(
        args.input, 
        args.output, 
        show_progress=not args.quiet,
        save_stats=args.save_stats
    )
    
    if not success:
        sys.exit(1)

if __name__ == "__main__":
    main()
