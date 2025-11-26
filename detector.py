"""
Unified Object Detection Module
Provides a robust, reusable detector class with error handling and logging
"""

import cv2
import numpy as np
import os
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('object_detection.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


class ObjectDetectionError(Exception):
    """Custom exception for object detection errors"""
    pass


class YOLODetector:
    """
    Robust YOLO-based object detector with comprehensive error handling
    """
    
    def __init__(self, 
                 models_dir: str = "models",
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.4,
                 use_gpu: bool = False):
        """
        Initialize the YOLO detector
        
        Args:
            models_dir: Directory containing model files
            confidence_threshold: Minimum confidence for detection (0.0-1.0)
            nms_threshold: Non-maximum suppression threshold (0.0-1.0)
            use_gpu: Whether to use GPU acceleration (requires OpenCV with CUDA)
        """
        self.models_dir = models_dir
        self.confidence_threshold = self._validate_threshold(confidence_threshold, "confidence")
        self.nms_threshold = self._validate_threshold(nms_threshold, "nms")
        self.use_gpu = use_gpu
        
        self.net = None
        self.classes = []
        self.output_layers = []
        self.colors = []
        self.is_loaded = False
        
        logger.info(f"Initialized YOLODetector with confidence={confidence_threshold}, nms={nms_threshold}")
    
    @staticmethod
    def _validate_threshold(value: float, name: str) -> float:
        """Validate threshold value"""
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} threshold must be between 0.0 and 1.0, got {value}")
        return value
    
    def load_model(self, 
                   weights_name: str = "yolov3.weights",
                   config_name: str = "yolov3.cfg",
                   names_name: str = "coco.names") -> bool:
        """
        Load YOLO model with comprehensive error handling
        
        Args:
            weights_name: Name of weights file
            config_name: Name of config file
            names_name: Name of class names file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Construct file paths
            weights_path = os.path.join(self.models_dir, weights_name)
            config_path = os.path.join(self.models_dir, config_name)
            names_path = os.path.join(self.models_dir, names_name)
            
            # Verify files exist
            missing_files = []
            for path, name in [(weights_path, weights_name), 
                              (config_path, config_name), 
                              (names_path, names_name)]:
                if not os.path.exists(path):
                    missing_files.append(name)
            
            if missing_files:
                logger.error(f"Missing model files: {', '.join(missing_files)}")
                logger.info("Download instructions:")
                logger.info("  yolov3.weights: https://pjreddie.com/media/files/yolov3.weights")
                logger.info("  yolov3.cfg: https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg")
                logger.info("  coco.names: https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names")
                return False
            
            # Load network
            logger.info(f"Loading YOLO model from {weights_path}...")
            self.net = cv2.dnn.readNet(weights_path, config_path)
            
            # Configure GPU if requested
            if self.use_gpu:
                try:
                    self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                    self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                    logger.info("GPU acceleration enabled")
                except Exception as e:
                    logger.warning(f"GPU acceleration not available: {e}. Falling back to CPU.")
                    self.use_gpu = False
            
            # Load class names
            with open(names_path, "r") as f:
                self.classes = [line.strip() for line in f.readlines()]
            
            if not self.classes:
                raise ObjectDetectionError("No classes loaded from names file")
            
            # Get output layers
            layer_names = self.net.getLayerNames()
            unconnected = self.net.getUnconnectedOutLayers()
            
            # Handle both old and new OpenCV versions
            if isinstance(unconnected, np.ndarray):
                if unconnected.ndim == 1:
                    self.output_layers = [layer_names[i - 1] for i in unconnected]
                else:
                    self.output_layers = [layer_names[i[0] - 1] for i in unconnected]
            else:
                self.output_layers = [layer_names[unconnected - 1]]
            
            # Generate colors
            np.random.seed(42)  # For reproducible colors
            self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
            
            self.is_loaded = True
            logger.info(f"Model loaded successfully! {len(self.classes)} classes available.")
            logger.info(f"Output layers: {self.output_layers}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}", exc_info=True)
            return False
    
    def detect(self, 
               image: np.ndarray,
               draw_boxes: bool = True,
               return_image: bool = True) -> Tuple[Optional[np.ndarray], List[Dict]]:
        """
        Detect objects in an image with robust error handling
        
        Args:
            image: Input image (BGR format)
            draw_boxes: Whether to draw bounding boxes on image
            return_image: Whether to return annotated image
            
        Returns:
            Tuple of (annotated_image, detected_objects)
            annotated_image is None if return_image=False
        """
        if not self.is_loaded:
            raise ObjectDetectionError("Model not loaded. Call load_model() first.")
        
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")
        
        try:
            height, width, channels = image.shape
            
            if channels != 3:
                raise ValueError(f"Expected 3-channel image, got {channels}")
            
            # Create a copy if we're drawing boxes
            output_image = image.copy() if draw_boxes and return_image else image
            
            # Prepare image for YOLO
            blob = cv2.dnn.blobFromImage(
                image, 
                1/255.0,  # Scale factor
                (416, 416),  # Target size
                (0, 0, 0),  # Mean subtraction
                swapRB=True, 
                crop=False
            )
            
            # Run detection
            self.net.setInput(blob)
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
                        class_ids.append(int(class_id))
            
            # Apply non-maximum suppression
            indexes = cv2.dnn.NMSBoxes(
                boxes, 
                confidences, 
                self.confidence_threshold, 
                self.nms_threshold
            )
            
            # Build results
            detected_objects = []
            
            if len(indexes) > 0:
                for i in indexes.flatten():
                    x, y, w, h = boxes[i]
                    class_id = class_ids[i]
                    confidence = confidences[i]
                    
                    # Validate class_id
                    if class_id >= len(self.classes):
                        logger.warning(f"Invalid class_id: {class_id}")
                        continue
                    
                    label = self.classes[class_id]
                    color = self.colors[class_id].tolist()
                    
                    detected_objects.append({
                        'class': label,
                        'class_id': class_id,
                        'confidence': confidence,
                        'box': [x, y, w, h],
                        'center': [x + w//2, y + h//2]
                    })
                    
                    # Draw bounding boxes
                    if draw_boxes and return_image:
                        # Rectangle
                        cv2.rectangle(output_image, (x, y), (x + w, y + h), color, 2)
                        
                        # Label background
                        label_text = f"{label} {confidence:.2f}"
                        (text_width, text_height), baseline = cv2.getTextSize(
                            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                        )
                        cv2.rectangle(
                            output_image, 
                            (x, y - text_height - baseline - 5), 
                            (x + text_width, y), 
                            color, 
                            -1
                        )
                        
                        # Label text
                        cv2.putText(
                            output_image, 
                            label_text, 
                            (x, y - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            0.5, 
                            (0, 0, 0), 
                            2
                        )
            
            logger.debug(f"Detected {len(detected_objects)} objects")
            
            return (output_image if return_image else None, detected_objects)
            
        except Exception as e:
            logger.error(f"Detection failed: {e}", exc_info=True)
            raise ObjectDetectionError(f"Detection failed: {e}")
    
    def get_statistics(self, detections: List[List[Dict]]) -> Dict:
        """
        Calculate statistics from multiple detections
        
        Args:
            detections: List of detection results from multiple frames/images
            
        Returns:
            Dictionary containing statistics
        """
        stats = {
            'total_detections': 0,
            'unique_classes': set(),
            'class_counts': {},
            'confidence_stats': {
                'mean': 0.0,
                'min': 1.0,
                'max': 0.0
            }
        }
        
        all_confidences = []
        
        for detection_list in detections:
            stats['total_detections'] += len(detection_list)
            
            for obj in detection_list:
                class_name = obj['class']
                confidence = obj['confidence']
                
                stats['unique_classes'].add(class_name)
                stats['class_counts'][class_name] = stats['class_counts'].get(class_name, 0) + 1
                all_confidences.append(confidence)
        
        # Calculate confidence statistics
        if all_confidences:
            stats['confidence_stats']['mean'] = np.mean(all_confidences)
            stats['confidence_stats']['min'] = np.min(all_confidences)
            stats['confidence_stats']['max'] = np.max(all_confidences)
        
        stats['unique_classes'] = list(stats['unique_classes'])
        
        return stats
    
    def save_detections(self, detections: List[Dict], output_path: str):
        """Save detection results to JSON file"""
        try:
            with open(output_path, 'w') as f:
                json.dump(detections, f, indent=2)
            logger.info(f"Detections saved to {output_path}")
        except Exception as e:
            logger.error(f"Failed to save detections: {e}")
    
    def __repr__(self):
        return (f"YOLODetector(loaded={self.is_loaded}, "
                f"classes={len(self.classes)}, "
                f"confidence={self.confidence_threshold}, "
                f"nms={self.nms_threshold}, "
                f"gpu={self.use_gpu})")
