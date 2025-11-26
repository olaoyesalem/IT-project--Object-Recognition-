"""
Advanced Object Detection Demo
Demonstrates all features: detection, tracking, analytics, and configuration
"""

import cv2
import argparse
import sys
import os
from datetime import datetime

# Import our modules
from detector import YOLODetector
from tracker import ObjectTracker
from analytics import DetectionAnalytics
from config_manager import Config


def run_advanced_realtime(config: Config):
    """Run advanced real-time detection with tracking"""
    print("\n🚀 Starting Advanced Real-time Detection with Tracking")
    print("=" * 70)
    
    # Initialize detector
    detector = YOLODetector(
        models_dir=config.get('model.models_dir'),
        confidence_threshold=config.get('detection.confidence_threshold'),
        nms_threshold=config.get('detection.nms_threshold'),
        use_gpu=config.get('model.use_gpu')
    )
    
    # Load model
    model_paths = config.get_model_paths()
    if not detector.load_model(
        weights_name=config.get('model.weights'),
        config_name=config.get('model.config'),
        names_name=config.get('model.names')
    ):
        print("❌ Failed to load model")
        return False
    
    # Initialize tracker
    tracker = None
    if config.get('tracking.enabled'):
        tracker = ObjectTracker(
            max_disappeared=config.get('tracking.max_disappeared'),
            max_distance=config.get('tracking.max_distance')
        )
        print("✓ Object tracking enabled")
    
    # Initialize analytics
    analytics = DetectionAnalytics()
    analytics.set_metadata(
        start_time=datetime.now().isoformat(),
        source="webcam"
    )
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam")
        return False
    
    print("\n📹 Webcam opened successfully!")
    print("\nControls:")
    print("  'q' - Quit")
    print("  's' - Save screenshot")
    print("  'r' - Generate and save report")
    print("  't' - Toggle tracking")
    print("  'a' - Toggle trails")
    
    frame_count = 0
    screenshot_count = 0
    show_trails = config.get('tracking.show_trails')
    tracking_enabled = config.get('tracking.enabled')
    
    # FPS calculation
    fps_start_time = datetime.now()
    fps_frame_count = 0
    current_fps = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        fps_frame_count += 1
        
        # Calculate FPS every 30 frames
        if fps_frame_count >= 30:
            elapsed = (datetime.now() - fps_start_time).total_seconds()
            current_fps = fps_frame_count / elapsed if elapsed > 0 else 0
            fps_start_time = datetime.now()
            fps_frame_count = 0
        
        # Detect objects
        annotated_frame, detections = detector.detect(
            frame,
            draw_boxes=not tracking_enabled,  # Don't draw if tracking (tracker will draw)
            return_image=True
        )
        
        # Update tracker
        if tracker and tracking_enabled:
            tracker.update(detections)
            annotated_frame = tracker.draw_tracks(
                annotated_frame,
                show_trails=show_trails,
                trail_length=config.get('tracking.trail_length')
            )
            
            # Get tracking stats
            track_stats = tracker.get_statistics()
        
        # Add frame info
        if config.get('visualization.show_frame_counter'):
            cv2.putText(
                annotated_frame,
                f"Frame: {frame_count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
        
        if config.get('visualization.show_fps'):
            cv2.putText(
                annotated_frame,
                f"FPS: {current_fps:.1f}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
        
        # Object count
        obj_count = len(detections) if not tracking_enabled else track_stats['active_objects']
        cv2.putText(
            annotated_frame,
            f"Objects: {obj_count}",
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )
        
        if tracking_enabled and tracker:
            cv2.putText(
                annotated_frame,
                f"Total Tracked: {track_stats['total_tracked']}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
        
        # Record for analytics
        if config.get('analytics.enabled'):
            analytics.add_frame_detection(
                frame_count,
                frame_count / 30.0,  # Approximate timestamp
                detections
            )
        
        # Display
        cv2.imshow("Advanced Object Detection", annotated_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Exiting...")
            break
        elif key == ord('s'):
            screenshot_count += 1
            screenshot_dir = config.get('output.screenshot_dir')
            os.makedirs(screenshot_dir, exist_ok=True)
            filename = f"{screenshot_dir}/screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"📸 Screenshot saved: {filename}")
        elif key == ord('r'):
            print("\n📊 Generating report...")
            if config.get('analytics.enabled'):
                analytics.set_metadata(end_time=datetime.now().isoformat())
                report_dir = config.get('analytics.output_dir')
                analytics.generate_report(report_dir, "realtime_report")
            else:
                print("❌ Analytics disabled in config")
        elif key == ord('t'):
            tracking_enabled = not tracking_enabled
            print(f"🎯 Tracking: {'ON' if tracking_enabled else 'OFF'}")
        elif key == ord('a'):
            show_trails = not show_trails
            print(f"✨ Trails: {'ON' if show_trails else 'OFF'}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    
    # Final analytics
    if config.get('analytics.enabled'):
        print("\n📊 Generating final analytics...")
        analytics.set_metadata(
            end_time=datetime.now().isoformat(),
            total_frames=frame_count
        )
        analytics.print_summary()
        
        if config.get('analytics.save_stats'):
            report_dir = config.get('analytics.output_dir')
            analytics.generate_report(report_dir, "final_report")
    
    print("\n✅ Done!")
    return True


def run_advanced_video(video_path: str, config: Config):
    """Run advanced video processing with all features"""
    print(f"\n🎬 Processing Video: {video_path}")
    print("=" * 70)
    
    # Initialize detector
    detector = YOLODetector(
        models_dir=config.get('model.models_dir'),
        confidence_threshold=config.get('detection.confidence_threshold'),
        nms_threshold=config.get('detection.nms_threshold'),
        use_gpu=config.get('model.use_gpu')
    )
    
    # Load model
    if not detector.load_model(
        weights_name=config.get('model.weights'),
        config_name=config.get('model.config'),
        names_name=config.get('model.names')
    ):
        print("❌ Failed to load model")
        return False
    
    # Initialize tracker
    tracker = ObjectTracker(
        max_disappeared=config.get('tracking.max_disappeared'),
        max_distance=config.get('tracking.max_distance')
    ) if config.get('tracking.enabled') else None
    
    # Initialize analytics
    analytics = DetectionAnalytics()
    analytics.set_metadata(
        start_time=datetime.now().isoformat(),
        source=video_path
    )
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return False
    
    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n📹 Video Info:")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps}")
    print(f"  Total Frames: {total_frames}")
    print(f"  Duration: {total_frames/fps:.2f}s")
    
    # Setup output video
    output_path = None
    out = None
    if config.get('video.save_video'):
        output_dir = config.get('output.output_dir')
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        output_path = f"{output_dir}/processed_{base_name}.mp4"
        
        fourcc = cv2.VideoWriter_fourcc(*config.get('video.codec'))
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"  Output: {output_path}")
    
    frame_count = 0
    start_time = datetime.now()
    
    print("\n⏳ Processing frames...")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        timestamp = frame_count / fps
        
        # Skip frames if configured
        if frame_count % config.get('video.frame_skip') != 0:
            if out:
                out.write(frame)
            continue
        
        # Detect
        annotated_frame, detections = detector.detect(
            frame,
            draw_boxes=not config.get('tracking.enabled'),
            return_image=True
        )
        
        # Track
        if tracker:
            tracker.update(detections)
            annotated_frame = tracker.draw_tracks(
                annotated_frame,
                show_trails=config.get('tracking.show_trails'),
                trail_length=config.get('tracking.trail_length')
            )
        
        # Analytics
        analytics.add_frame_detection(frame_count, timestamp, detections)
        
        # Write frame
        if out:
            out.write(annotated_frame)
        
        # Progress
        if config.get('video.show_progress') and frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            elapsed = (datetime.now() - start_time).total_seconds()
            proc_fps = frame_count / elapsed if elapsed > 0 else 0
            eta = (total_frames - frame_count) / proc_fps if proc_fps > 0 else 0
            print(f"  Progress: {progress:.1f}% | Frame {frame_count}/{total_frames} | "
                  f"Processing FPS: {proc_fps:.1f} | ETA: {eta:.0f}s")
    
    # Cleanup
    cap.release()
    if out:
        out.release()
    
    processing_time = (datetime.now() - start_time).total_seconds()
    
    print(f"\n✅ Processing complete!")
    print(f"  Processing time: {processing_time:.2f}s")
    print(f"  Average FPS: {frame_count/processing_time:.2f}")
    if output_path:
        print(f"  Output saved: {output_path}")
    
    # Generate analytics
    if config.get('analytics.enabled'):
        print("\n📊 Generating analytics...")
        analytics.set_metadata(
            end_time=datetime.now().isoformat(),
            total_frames=frame_count
        )
        analytics.print_summary()
        
        if config.get('analytics.save_stats'):
            report_dir = config.get('analytics.output_dir')
            base_name = os.path.splitext(os.path.basename(video_path))[0]
            analytics.generate_report(report_dir, f"video_report_{base_name}")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Advanced Object Detection with Tracking and Analytics"
    )
    parser.add_argument(
        "-m", "--mode",
        choices=['realtime', 'video'],
        default='realtime',
        help="Detection mode"
    )
    parser.add_argument(
        "-i", "--input",
        help="Input video file (for video mode)"
    )
    parser.add_argument(
        "-c", "--config",
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--confidence",
        type=float,
        help="Override confidence threshold"
    )
    parser.add_argument(
        "--no-tracking",
        action="store_true",
        help="Disable object tracking"
    )
    parser.add_argument(
        "--no-analytics",
        action="store_true",
        help="Disable analytics"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config(args.config)
    
    # Apply overrides
    if args.confidence:
        config.set('detection.confidence_threshold', args.confidence)
    if args.no_tracking:
        config.set('tracking.enabled', False)
    if args.no_analytics:
        config.set('analytics.enabled', False)
    
    # Validate config
    if not config.validate():
        print("⚠️  Configuration validation failed, but continuing...")
    
    print(f"\n⚙️  Configuration: {config}")
    
    # Run appropriate mode
    if args.mode == 'realtime':
        success = run_advanced_realtime(config)
    elif args.mode == 'video':
        if not args.input:
            print("❌ Error: --input required for video mode")
            sys.exit(1)
        if not os.path.exists(args.input):
            print(f"❌ Error: Video file not found: {args.input}")
            sys.exit(1)
        success = run_advanced_video(args.input, config)
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
