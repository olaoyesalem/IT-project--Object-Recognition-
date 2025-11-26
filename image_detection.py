"""
Object Detection for Static Images using OpenCV and YOLOv3
This script detects objects in images from a file or directory
"""

import cv2
import numpy as np
import os
import sys
import argparse
from pathlib import Path

class ImageObjectDetector:
    def __init__(self, confidence_threshold=0.5, nms_threshold=0.4):
        """
        Initialize the object detector for images
        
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
    
    def detect_objects(self, image):
        """
        Detect objects in an image
        
        Args:
            image: Input image
            
        Returns:
            Annotated image with bounding boxes and list of detected objects
        """
        height, width, channels = image.shape
        
        # Prepare image for YOLO
        blob = cv2.dnn.blobFromImage(image, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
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
                cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
                cv2.putText(image, f"{label} {confidence:.2f}", (x, y - 10), 
                           font, 0.6, color, 2)
                
                detected_objects.append({
                    'class': label,
                    'confidence': confidence,
                    'box': [x, y, w, h]
                })
        
        return image, detected_objects
    
    def process_image(self, image_path, output_path=None, show=True):
        """
        Process a single image
        
        Args:
            image_path: Path to input image
            output_path: Path to save output image (optional)
            show: Whether to display the result
        """
        # Read image
        image = cv2.imread(image_path)
        
        if image is None:
            print(f"Error: Could not read image from {image_path}")
            return
        
        print(f"\nProcessing: {image_path}")
        
        # Detect objects
        annotated_image, detected_objects = self.detect_objects(image)
        
        # Display results
        print(f"Found {len(detected_objects)} objects:")
        for obj in detected_objects:
            print(f"  - {obj['class']}: {obj['confidence']:.2%}")
        
        # Save output if path provided
        if output_path:
            cv2.imwrite(output_path, annotated_image)
            print(f"Saved to: {output_path}")
        
        # Show image
        if show:
            cv2.imshow("Object Detection", annotated_image)
            print("Press any key to continue...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    def process_directory(self, input_dir, output_dir):
        """
        Process all images in a directory
        
        Args:
            input_dir: Directory containing input images
            output_dir: Directory to save output images
        """
        # Supported image formats
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        
        # Get all image files
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(input_dir).glob(f"*{ext}"))
            image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
        
        if not image_files:
            print(f"No images found in {input_dir}")
            return
        
        print(f"\nFound {len(image_files)} images to process")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Process each image
        for i, image_path in enumerate(image_files, 1):
            print(f"\n[{i}/{len(image_files)}] Processing: {image_path.name}")
            
            # Read image
            image = cv2.imread(str(image_path))
            
            if image is None:
                print(f"  Error: Could not read image")
                continue
            
            # Detect objects
            annotated_image, detected_objects = self.detect_objects(image)
            
            # Display results
            print(f"  Found {len(detected_objects)} objects:")
            for obj in detected_objects:
                print(f"    - {obj['class']}: {obj['confidence']:.2%}")
            
            # Save output
            output_path = os.path.join(output_dir, f"detected_{image_path.name}")
            cv2.imwrite(output_path, annotated_image)
            print(f"  Saved to: {output_path}")
        
        print(f"\nAll images processed! Results saved to {output_dir}")

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Object Detection for Images")
    parser.add_argument("-i", "--input", required=True, help="Input image or directory path")
    parser.add_argument("-o", "--output", help="Output image or directory path")
    parser.add_argument("--no-show", action="store_true", help="Don't display results")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold (default: 0.5)")
    parser.add_argument("--nms", type=float, default=0.4, help="NMS threshold (default: 0.4)")
    
    args = parser.parse_args()
    
    # Paths to model files
    models_dir = "models"
    weights_path = os.path.join(models_dir, "yolov3.weights")
    config_path = os.path.join(models_dir, "yolov3.cfg")
    names_path = os.path.join(models_dir, "coco.names")
    
    # Initialize detector
    detector = ImageObjectDetector(
        confidence_threshold=args.confidence, 
        nms_threshold=args.nms
    )
    
    # Load model
    if not detector.load_model(weights_path, config_path, names_path):
        print("\nPlease download the required files:")
        print("1. Download yolov3.weights from: https://pjreddie.com/media/files/yolov3.weights")
        print("2. Download yolov3.cfg from: https://github.com/pjreddie/darknet/blob/master/cfg/yolov3.cfg")
        print("3. Download coco.names from: https://github.com/pjreddie/darknet/blob/master/data/coco.names")
        print(f"\nPlace them in the '{models_dir}' directory")
        sys.exit(1)
    
    # Check if input is file or directory
    if os.path.isfile(args.input):
        # Process single image
        output_path = args.output if args.output else "output/detected_" + os.path.basename(args.input)
        detector.process_image(args.input, output_path, show=not args.no_show)
    elif os.path.isdir(args.input):
        # Process directory
        output_dir = args.output if args.output else "output"
        detector.process_directory(args.input, output_dir)
    else:
        print(f"Error: {args.input} is not a valid file or directory")
        sys.exit(1)

if __name__ == "__main__":
    main()
