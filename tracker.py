"""
Object Tracking Module
Implements tracking of detected objects across frames using centroids
"""

import numpy as np
from collections import OrderedDict
from scipy.spatial import distance as dist
import cv2


class ObjectTracker:
    """
    Simple centroid-based object tracker
    Tracks objects across frames and assigns unique IDs
    """
    
    def __init__(self, max_disappeared=30, max_distance=50):
        """
        Initialize the tracker
        
        Args:
            max_disappeared: Maximum number of frames an object can be missing
            max_distance: Maximum distance for matching objects between frames
        """
        self.next_object_id = 0
        self.objects = OrderedDict()  # ID -> centroid
        self.disappeared = OrderedDict()  # ID -> disappeared count
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        
        # Track additional info
        self.object_info = OrderedDict()  # ID -> {class, confidence, history}
    
    def register(self, centroid, class_name, confidence, box):
        """Register a new object"""
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.object_info[self.next_object_id] = {
            'class': class_name,
            'confidence': confidence,
            'box': box,
            'history': [centroid],
            'first_seen': 0,  # Frame number will be updated
            'last_seen': 0
        }
        self.next_object_id += 1
    
    def deregister(self, object_id):
        """Deregister an object"""
        del self.objects[object_id]
        del self.disappeared[object_id]
        del self.object_info[object_id]
    
    def update(self, detections):
        """
        Update tracker with new detections
        
        Args:
            detections: List of detected objects with 'center', 'class', 'confidence', 'box'
            
        Returns:
            OrderedDict of {object_id: {centroid, class, confidence, box}}
        """
        # If no detections, mark all as disappeared
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            return self.objects
        
        # Initialize centroids for current detections
        input_centroids = np.array([det['center'] for det in detections])
        
        # If no existing objects, register all
        if len(self.objects) == 0:
            for i, det in enumerate(detections):
                self.register(
                    input_centroids[i],
                    det['class'],
                    det['confidence'],
                    det['box']
                )
        else:
            # Match existing objects to new detections
            object_ids = list(self.objects.keys())
            object_centroids = np.array(list(self.objects.values()))
            
            # Compute distances between existing and new centroids
            D = dist.cdist(object_centroids, input_centroids)
            
            # Find minimum distance for each object
            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]
            
            used_rows = set()
            used_cols = set()
            
            # Match objects
            for (row, col) in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                
                # Check if distance is acceptable
                if D[row, col] > self.max_distance:
                    continue
                
                object_id = object_ids[row]
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                
                # Update info
                det = detections[col]
                self.object_info[object_id]['class'] = det['class']
                self.object_info[object_id]['confidence'] = det['confidence']
                self.object_info[object_id]['box'] = det['box']
                self.object_info[object_id]['history'].append(input_centroids[col])
                
                # Keep history limited
                if len(self.object_info[object_id]['history']) > 50:
                    self.object_info[object_id]['history'].pop(0)
                
                used_rows.add(row)
                used_cols.add(col)
            
            # Find unmatched objects (disappeared)
            unused_rows = set(range(D.shape[0])) - used_rows
            for row in unused_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            
            # Register new objects
            unused_cols = set(range(D.shape[1])) - used_cols
            for col in unused_cols:
                det = detections[col]
                self.register(
                    input_centroids[col],
                    det['class'],
                    det['confidence'],
                    det['box']
                )
        
        return self.objects
    
    def get_object_info(self, object_id):
        """Get additional info for an object"""
        return self.object_info.get(object_id, None)
    
    def draw_tracks(self, frame, show_trails=True, trail_length=10):
        """
        Draw tracked objects and their trails on frame
        
        Args:
            frame: Image to draw on
            show_trails: Whether to show motion trails
            trail_length: Maximum number of trail points
            
        Returns:
            Annotated frame
        """
        for object_id, centroid in self.objects.items():
            info = self.object_info.get(object_id)
            
            if info is None:
                continue
            
            x, y, w, h = info['box']
            class_name = info['class']
            confidence = info['confidence']
            
            # Generate color based on ID
            color = self._get_color_for_id(object_id)
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw ID and label
            label = f"ID:{object_id} {class_name} {confidence:.2f}"
            
            # Background for text
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )
            cv2.rectangle(
                frame,
                (x, y - text_h - baseline - 5),
                (x + text_w, y),
                color,
                -1
            )
            
            # Text
            cv2.putText(
                frame,
                label,
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )
            
            # Draw centroid
            cv2.circle(frame, (int(centroid[0]), int(centroid[1])), 4, color, -1)
            
            # Draw trails
            if show_trails and len(info['history']) > 1:
                history = info['history'][-trail_length:]
                for i in range(1, len(history)):
                    thickness = int(np.sqrt(trail_length / float(i + 1)) * 2.5)
                    cv2.line(
                        frame,
                        (int(history[i-1][0]), int(history[i-1][1])),
                        (int(history[i][0]), int(history[i][1])),
                        color,
                        thickness
                    )
        
        return frame
    
    @staticmethod
    def _get_color_for_id(object_id):
        """Generate a consistent color for an object ID"""
        np.random.seed(object_id)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        return color
    
    def get_statistics(self):
        """Get current tracking statistics"""
        return {
            'active_objects': len(self.objects),
            'total_tracked': self.next_object_id,
            'disappeared_count': sum(self.disappeared.values())
        }
