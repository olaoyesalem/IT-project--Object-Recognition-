"""
Analytics Module
Provides comprehensive analytics and reporting for object detection results
"""

import json
import csv
from datetime import datetime
from typing import List, Dict, Optional
from collections import defaultdict, Counter
import os


class DetectionAnalytics:
    """
    Analyzes detection results and generates reports
    """
    
    def __init__(self):
        self.detections = []
        self.metadata = {
            'start_time': None,
            'end_time': None,
            'total_frames': 0,
            'source': None
        }
    
    def add_frame_detection(self, frame_number: int, timestamp: float, detections: List[Dict]):
        """Add detection results for a frame"""
        self.detections.append({
            'frame': frame_number,
            'timestamp': timestamp,
            'objects': detections
        })
    
    def set_metadata(self, **kwargs):
        """Set metadata for the analysis"""
        self.metadata.update(kwargs)
    
    def get_summary(self) -> Dict:
        """Generate summary statistics"""
        if not self.detections:
            return {'error': 'No detections to analyze'}
        
        # Count objects by class
        class_counts = Counter()
        confidence_by_class = defaultdict(list)
        total_detections = 0
        frames_with_detections = 0
        
        for frame_data in self.detections:
            objects = frame_data['objects']
            
            if objects:
                frames_with_detections += 1
            
            for obj in objects:
                class_name = obj['class']
                confidence = obj['confidence']
                
                class_counts[class_name] += 1
                confidence_by_class[class_name].append(confidence)
                total_detections += 1
        
        # Calculate statistics
        summary = {
            'metadata': self.metadata,
            'overall': {
                'total_frames_analyzed': len(self.detections),
                'frames_with_detections': frames_with_detections,
                'frames_without_detections': len(self.detections) - frames_with_detections,
                'detection_rate': frames_with_detections / len(self.detections) if self.detections else 0,
                'total_detections': total_detections,
                'unique_classes': len(class_counts),
                'average_objects_per_frame': total_detections / len(self.detections) if self.detections else 0
            },
            'classes': {}
        }
        
        # Per-class statistics
        for class_name, count in class_counts.most_common():
            confidences = confidence_by_class[class_name]
            summary['classes'][class_name] = {
                'count': count,
                'percentage': (count / total_detections * 100) if total_detections > 0 else 0,
                'confidence': {
                    'mean': sum(confidences) / len(confidences),
                    'min': min(confidences),
                    'max': max(confidences)
                }
            }
        
        return summary
    
    def get_timeline(self) -> List[Dict]:
        """Get detection timeline"""
        timeline = []
        
        for frame_data in self.detections:
            classes_in_frame = [obj['class'] for obj in frame_data['objects']]
            class_counts = Counter(classes_in_frame)
            
            timeline.append({
                'frame': frame_data['frame'],
                'timestamp': frame_data['timestamp'],
                'total_objects': len(frame_data['objects']),
                'class_counts': dict(class_counts)
            })
        
        return timeline
    
    def get_object_appearances(self) -> Dict[str, List[Dict]]:
        """Get when and where each class appears"""
        appearances = defaultdict(list)
        
        for frame_data in self.detections:
            for obj in frame_data['objects']:
                appearances[obj['class']].append({
                    'frame': frame_data['frame'],
                    'timestamp': frame_data['timestamp'],
                    'confidence': obj['confidence'],
                    'box': obj['box']
                })
        
        return dict(appearances)
    
    def export_to_json(self, output_path: str):
        """Export full analysis to JSON"""
        data = {
            'summary': self.get_summary(),
            'timeline': self.get_timeline(),
            'detections': self.detections
        }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"✓ Analysis exported to {output_path}")
    
    def export_summary_to_csv(self, output_path: str):
        """Export summary statistics to CSV"""
        summary = self.get_summary()
        
        if 'error' in summary:
            print(f"Error: {summary['error']}")
            return
        
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow(['Class', 'Count', 'Percentage', 'Avg Confidence', 'Min Confidence', 'Max Confidence'])
            
            # Data
            for class_name, stats in summary['classes'].items():
                writer.writerow([
                    class_name,
                    stats['count'],
                    f"{stats['percentage']:.2f}%",
                    f"{stats['confidence']['mean']:.4f}",
                    f"{stats['confidence']['min']:.4f}",
                    f"{stats['confidence']['max']:.4f}"
                ])
        
        print(f"✓ Summary exported to {output_path}")
    
    def export_timeline_to_csv(self, output_path: str):
        """Export timeline to CSV"""
        timeline = self.get_timeline()
        
        if not timeline:
            print("No timeline data to export")
            return
        
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            writer.writerow(['Frame', 'Timestamp', 'Total Objects', 'Classes'])
            
            # Data
            for entry in timeline:
                classes_str = ', '.join([f"{k}:{v}" for k, v in entry['class_counts'].items()])
                writer.writerow([
                    entry['frame'],
                    f"{entry['timestamp']:.2f}s",
                    entry['total_objects'],
                    classes_str
                ])
        
        print(f"✓ Timeline exported to {output_path}")
    
    def print_summary(self):
        """Print a formatted summary to console"""
        summary = self.get_summary()
        
        if 'error' in summary:
            print(f"Error: {summary['error']}")
            return
        
        print("\n" + "="*70)
        print(" DETECTION ANALYSIS SUMMARY")
        print("="*70)
        
        # Overall stats
        overall = summary['overall']
        print(f"\n📊 Overall Statistics:")
        print(f"  Total Frames Analyzed: {overall['total_frames_analyzed']}")
        print(f"  Frames with Detections: {overall['frames_with_detections']}")
        print(f"  Detection Rate: {overall['detection_rate']*100:.2f}%")
        print(f"  Total Detections: {overall['total_detections']}")
        print(f"  Unique Classes: {overall['unique_classes']}")
        print(f"  Avg Objects/Frame: {overall['average_objects_per_frame']:.2f}")
        
        # Per-class stats
        print(f"\n🎯 Detection by Class:")
        print(f"  {'Class':<20} {'Count':<10} {'%':<10} {'Avg Conf':<10}")
        print(f"  {'-'*50}")
        
        for class_name, stats in sorted(
            summary['classes'].items(), 
            key=lambda x: x[1]['count'], 
            reverse=True
        ):
            print(f"  {class_name:<20} {stats['count']:<10} "
                  f"{stats['percentage']:<9.2f}% {stats['confidence']['mean']:<10.4f}")
        
        print("\n" + "="*70 + "\n")
    
    def generate_report(self, output_dir: str, base_name: str = "report"):
        """Generate complete report with multiple formats"""
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Export files
        json_path = os.path.join(output_dir, f"{base_name}_{timestamp}.json")
        csv_summary_path = os.path.join(output_dir, f"{base_name}_summary_{timestamp}.csv")
        csv_timeline_path = os.path.join(output_dir, f"{base_name}_timeline_{timestamp}.csv")
        
        self.export_to_json(json_path)
        self.export_summary_to_csv(csv_summary_path)
        self.export_timeline_to_csv(csv_timeline_path)
        
        # Print summary
        self.print_summary()
        
        print(f"\n📁 Complete report generated in: {output_dir}")
        return {
            'json': json_path,
            'csv_summary': csv_summary_path,
            'csv_timeline': csv_timeline_path
        }
