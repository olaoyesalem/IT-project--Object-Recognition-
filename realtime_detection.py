"""
Real-time Object Detection using OpenCV and YOLOv3
This script captures video from webcam and detects objects in real-time
"""

import cv2
import numpy as np
import os
import sys

class ObjectDetector:
    def __init__(self, confidence_threshold=0.5, nms_threshold=0.4):
        """
        Initialize the object detector
        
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
        """
        Load YOLO model and class names
        
        Args:
            weights_path: Path to YOLO weights file
            config_path: Path to YOLO config file
            names_path: Path to class names file
        """
        # Check if files exist
        if not os.path.exists(weights_path):
            print(f"Error: Weights file not found at {weights_path}")
            print("Please download YOLOv3 weights from:")
            print("https://pjreddie.com/media/files/yolov3.weights")
            return False
            
        if not os.path.exists(config_path):
            print(f"Error: Config file not found at {config_path}")
            return False
            
        if not os.path.exists(names_path):
            print(f"Error: Names file not found at {names_path}")
            return False
        
        # Load YOLO
        print("Loading YOLO model...")
        self.net = cv2.dnn.readNet(weights_path, config_path)
        
        # Load class names
        with open(names_path, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]
        
        # Get output layer names
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        
        # Generate random colors for each class
        self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
        
        print(f"Model loaded successfully! {len(self.classes)} classes available.")
        return True
    
    def detect_objects(self, frame):
        """
        Detect objects in a frame
        
        Args:
            frame: Input image frame
            
        Returns:
            Annotated frame with bounding boxes
        """
        height, width, channels = frame.shape
        
        # Prepare image for YOLO
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        
        # Run forward pass
        outs = self.net.forward(self.output_layers)
        
        # Process detections
        class_ids = []
        confidences = []
        boxes = []
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > self.confidence_threshold:
                    # Object detected
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    # Rectangle coordinates
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply non-maximum suppression
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.nms_threshold)
        
        # Draw bounding boxes
        font = cv2.FONT_HERSHEY_SIMPLEX
        detected_objects = []
        
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                label = str(self.classes[class_ids[i]])
                confidence = confidences[i]
                color = self.colors[class_ids[i]]
                
                # Draw rectangle and label
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10), 
                           font, 0.5, color, 2)
                
                detected_objects.append({
                    'class': label,
                    'confidence': confidence,
                    'box': [x, y, w, h]
                })
        
        return frame, detected_objects

def main():
    """Main function to run real-time object detection"""
    
    # Paths to model files
    models_dir = "models"
    weights_path = os.path.join(models_dir, "yolov3.weights")
    config_path = os.path.join(models_dir, "yolov3.cfg")
    names_path = os.path.join(models_dir, "coco.names")
    
    # Initialize detector
    detector = ObjectDetector(confidence_threshold=0.5, nms_threshold=0.4)
    
    # Load model
    if not detector.load_model(weights_path, config_path, names_path):
        print("\nPlease download the required files:")
        print("1. Download yolov3.weights from: https://pjreddie.com/media/files/yolov3.weights")
        print("2. Download yolov3.cfg from: https://github.com/pjreddie/darknet/blob/master/cfg/yolov3.cfg")
        print("3. Download coco.names from: https://github.com/pjreddie/darknet/blob/master/data/coco.names")
        print(f"\nPlace them in the '{models_dir}' directory")
        sys.exit(1)
    
    # Open webcam
    print("\nStarting webcam...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        sys.exit(1)
    
    print("Press 'q' to quit, 's' to save screenshot")
    screenshot_count = 0
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Detect objects
        annotated_frame, detected_objects = detector.detect_objects(frame)
        
        # Display info
        info_text = f"Objects detected: {len(detected_objects)}"
        cv2.putText(annotated_frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow("Object Detection", annotated_frame)
        
        # Handle key press
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\nExiting...")
            break
        elif key == ord('s'):
            # Save screenshot
            screenshot_count += 1
            filename = f"output/detection_{screenshot_count}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"Screenshot saved: {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Done!")

if __name__ == "__main__":
    main()
