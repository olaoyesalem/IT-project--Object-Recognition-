"""
Quick Real-time Object Recognition
----------------------------------
Opens the default webcam, runs YOLOv3 on each frame, and displays the MOST
CONFIDENT object's class name (largest confidence) prominently at the top.

Behavior:
  - Shows single top object label (or 'No object') instead of all boxes.
  - Updates immediately when the top detected object changes.
  - Press 'q' to quit.
  - Press 'b' to toggle drawing all bounding boxes (debug mode).

Requirements: yolov3.weights, yolov3.cfg, coco.names in ./models
"""

import cv2
import numpy as np
import os
import sys
import threading
import time
import argparse
from typing import List, Tuple, Optional


class YOLOQuick:
    def __init__(self,
                 models_dir: str = "models",
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.4,
                 input_size: Tuple[int, int] = (416, 416),
                 use_tiny: bool = False):
        """Simple YOLO wrapper for fast top-object retrieval.

        Args:
            models_dir: Relative or absolute path to directory with weights/cfg/names.
            confidence_threshold: Minimum score to consider a box.
            nms_threshold: IoU threshold for NMS.
            input_size: Network input size (width,height). Smaller -> faster.
        """
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if not os.path.isabs(models_dir):
            models_dir = os.path.join(script_dir, models_dir)
        self.models_dir = models_dir
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.use_tiny = use_tiny
        self.net = None
        self.classes = []  # type: List[str]
        self.output_layers = []  # type: List[str]
        self.box_debug = False

    def _path(self, name: str) -> str:
        return os.path.join(self.models_dir, name)

    def load(self,
             weights_name: Optional[str] = None,
             cfg_name: Optional[str] = None,
             names_name: str = "coco.names") -> bool:
        """Load YOLO model files.

        Automatically falls back to provided alternative names. You can pass
        tiny model names, e.g. ("yolov3-tiny.weights", "yolov3-tiny.cfg").
        """
        # Decide model filenames
        if self.use_tiny and (weights_name is None or cfg_name is None):
            # Try tiny first
            tentative_w = "yolov3-tiny.weights"
            tentative_c = "yolov3-tiny.cfg"
            tiny_w_path = self._path(tentative_w)
            tiny_c_path = self._path(tentative_c)
            if os.path.exists(tiny_w_path) and os.path.exists(tiny_c_path):
                weights_name, cfg_name = tentative_w, tentative_c
            else:
                print("Tiny model not found. Falling back to full YOLOv3. To install tiny run:\n  curl -L -O https://pjreddie.com/media/files/yolov3-tiny.weights\n  curl -L -O https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3-tiny.cfg")
                weights_name, cfg_name = "yolov3.weights", "yolov3.cfg"
        if weights_name is None or cfg_name is None:
            weights_name, cfg_name = "yolov3.weights", "yolov3.cfg"

        weights = self._path(weights_name)
        cfg = self._path(cfg_name)
        names = self._path(names_name)

        missing = [p for p in [weights, cfg, names] if not os.path.exists(p)]
        if missing:
            print("Missing model files:")
            for m in missing:
                print(f"  - {m}")
            print("Download weights: https://pjreddie.com/media/files/yolov3.weights")
            return False
        print("Loading YOLO model (quick mode)...")
        print(f"Model directory: {self.models_dir}")

        self.net = cv2.dnn.readNet(weights, cfg)
        # Backend selection (attempt CUDA, then CPU)
        try:
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA_FP16)
            print("Using CUDA FP16 backend.")
        except Exception:
            try:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                print("Using CPU backend.")
            except Exception:
                pass
        with open(names, "r") as f:
            self.classes = [line.strip() for line in f.readlines()]
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
        print(f"Loaded {len(self.classes)} classes.")
        return True

    def detect_top(self, frame) -> Tuple[Optional[str], Optional[float], list]:
        """Return top (highest confidence) object label and confidence.
        Also returns all detections for optional debug drawing.
        """
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 0.00392, self.input_size, (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_layers)

        boxes = []
        confidences = []
        class_ids = []

        for out in outs:
            for det in out:
                scores = det[5:]
                c_id = int(np.argmax(scores))
                conf = scores[c_id]
                if conf > self.confidence_threshold:
                    center_x = int(det[0] * w)
                    center_y = int(det[1] * h)
                    bw = int(det[2] * w)
                    bh = int(det[3] * h)
                    x = int(center_x - bw / 2)
                    y = int(center_y - bh / 2)
                    boxes.append([x, y, bw, bh])
                    confidences.append(float(conf))
                    class_ids.append(c_id)

        idxs = cv2.dnn.NMSBoxes(boxes, confidences, self.confidence_threshold, self.nms_threshold)

        detections = []
        top_label, top_conf = None, None
        if len(idxs) > 0:
            for i in idxs.flatten():
                label = self.classes[class_ids[i]]
                conf = confidences[i]
                detections.append((label, conf, boxes[i]))
            # Pick highest confidence
            detections.sort(key=lambda d: d[1], reverse=True)
            top_label, top_conf, _ = detections[0]
        return top_label, top_conf, detections


def select_model(detector: YOLOQuick) -> bool:
    # Single call; internal logic in load() handles tiny fallback cleanly now
    return detector.load()


class AsyncCamera:
    """Background camera capture to avoid blocking inference."""
    def __init__(self, src=0, target_size: Tuple[int, int] = (640, 480)):
        self.cap = cv2.VideoCapture(src)
        self.target_size = target_size
        self.lock = threading.Lock()
        self.frame = None
        self.running = False
        self.thread = None

    def start(self):
        if not self.cap.isOpened():
            raise RuntimeError("Could not open webcam")
        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_size[1])
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ret, frm = self.cap.read()
            if not ret:
                continue
            with self.lock:
                self.frame = frm
            # Small sleep prevents CPU spin when inference is slow
            time.sleep(0.001)

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=0.5)
        self.cap.release()


def main():
    parser = argparse.ArgumentParser(description="Fast real-time top object recognition")
    parser.add_argument("--size", type=int, default=320, help="Network input square size (e.g. 224, 320, 416)")
    parser.add_argument("--capture-width", type=int, default=640, help="Camera capture width")
    parser.add_argument("--capture-height", type=int, default=480, help="Camera capture height")
    parser.add_argument("--skip", type=int, default=0, help="Skip N frames between inferences (0 = process every frame)")
    parser.add_argument("--tiny", action="store_true", help="Prefer YOLOv3-tiny if available")
    parser.add_argument("--no-fps", action="store_true", help="Hide FPS display")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--onnx-model", type=str, help="Path to YOLO ONNX model (optional)")
    parser.add_argument("--auto", action="store_true", help="Enable adaptive performance (auto skip/size)")
    args = parser.parse_args()

    NET_INPUT_SIZE = (args.size, args.size)
    FRAME_SKIP = args.skip
    SHOW_FPS = not args.no_fps

    use_onnx = False
    onnx_engine = None

    if args.onnx_model:
        try:
            from onnx_yolo import ONNXYOLO
            names_path = os.path.join("models", "coco.names")
            onnx_engine = ONNXYOLO(args.onnx_model, names_path,
                                   confidence_threshold=args.confidence,
                                   input_size=NET_INPUT_SIZE,
                                   nms_threshold=0.4)
            if onnx_engine.load():
                use_onnx = True
                print("Using ONNX runtime backend.")
            else:
                print("Failed to load ONNX model; falling back to OpenCV DNN.")
        except Exception as e:
            print(f"ONNX backend error: {e}. Falling back to OpenCV DNN.")

    detector = None
    if not use_onnx:
        detector = YOLOQuick(input_size=NET_INPUT_SIZE,
                             confidence_threshold=args.confidence,
                             use_tiny=args.tiny)
        if not select_model(detector):
            sys.exit(1)

    cam = AsyncCamera(0, (args.capture_width, args.capture_height))
    try:
        cam.start()
    except RuntimeError as e:
        print(e)
        sys.exit(1)

    print("Running quick recognition. Keys: q quit | b boxes | f toggle FPS | +/- adjust skip")
    prev_label = None
    font_big = cv2.FONT_HERSHEY_SIMPLEX
    frame_index = 0
    inference_count = 0
    fps_start_time = time.time()
    current_fps = 0.0
    last_inference_time_ms = 0.0

    target_inf_ms = 55.0  # Desired max inference time per processed frame
    adapt_check_interval = 5  # seconds
    last_adapt = time.time()

    while True:
        frame = cam.read()
        if frame is None:
            time.sleep(0.005)
            continue

        # FRAME_SKIP logic
        do_infer = (FRAME_SKIP == 0) or (frame_index % (FRAME_SKIP + 1) == 0)
        if do_infer:
            t0 = time.time()
            if use_onnx:
                dets = onnx_engine.detect(frame)
                # Convert to expected tuple result (top label selection handled below)
                if dets:
                    dets.sort(key=lambda d: d[1], reverse=True)
                    label, conf, top_box = dets[0][0], dets[0][1], dets[0][2]
                    all_dets = dets
                else:
                    label, conf, all_dets = None, None, []
            else:
                label, conf, all_dets = detector.detect_top(frame)
            last_inference_time_ms = (time.time() - t0) * 1000.0
            inference_count += 1
        frame_index += 1

        # FPS update every second
        if time.time() - fps_start_time >= 1.0:
            current_fps = inference_count / (time.time() - fps_start_time)
            fps_start_time = time.time()
            inference_count = 0

        display_text = "No object" if not label else f"{label} ({conf:.2f})"

        # Highlight change
        if label != prev_label and label is not None:
            change_note = f"Changed: {prev_label or 'None'} -> {label}" if prev_label else f"Detected: {label}"
            cv2.putText(frame, change_note, (10, 70), font_big, 0.8, (0, 200, 255), 2)
            prev_label = label

        # Draw top label prominently
        cv2.putText(frame, display_text, (10, 40), font_big, 1.0, (0, 255, 0), 2)
        if SHOW_FPS:
            cv2.putText(frame, f"Inf FPS: {current_fps:.1f}", (10, 110), font_big, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, f"Inf ms: {last_inference_time_ms:.1f}", (10, 140), font_big, 0.6, (0, 200, 200), 2)
            cv2.putText(frame, f"Skip: {FRAME_SKIP}", (10, 170), font_big, 0.6, (200, 200, 0), 2)
            if use_onnx:
                cv2.putText(frame, "ONNX", (10, 200), font_big, 0.6, (0, 150, 255), 2)

        # Adaptive performance tuning
        if args.auto and inference_count > 0 and (time.time() - last_adapt) > adapt_check_interval:
            last_adapt = time.time()
            if last_inference_time_ms > target_inf_ms:
                if FRAME_SKIP < 5:
                    FRAME_SKIP += 1
                    print(f"[AUTO] Increased frame skip to {FRAME_SKIP} (inf {last_inference_time_ms:.1f}ms)")
                elif detector and detector.input_size[0] > 192:
                    new_size = detector.input_size[0] - 64
                    detector.input_size = (new_size, new_size)
                    print(f"[AUTO] Reduced network input size to {new_size}x{new_size}")
            else:
                if FRAME_SKIP > 0:
                    FRAME_SKIP -= 1
                    print(f"[AUTO] Decreased frame skip to {FRAME_SKIP} (inf {last_inference_time_ms:.1f}ms)")

        # Optional all boxes
        if detector.box_debug:
            for lbl, c, (x, y, bw, bh) in all_dets:
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (255, 0, 0), 2)
                cv2.putText(frame, f"{lbl} {c:.2f}", (x, y - 5), font_big, 0.5, (255, 0, 0), 1)

        cv2.imshow("Quick Recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('b'):
            detector.box_debug = not detector.box_debug
            print(f"Bounding boxes: {'ON' if detector.box_debug else 'OFF'}")
        elif key == ord('f'):
            SHOW_FPS = not SHOW_FPS
            print(f"FPS display: {'ON' if SHOW_FPS else 'OFF'}")
        elif key == ord('+') or key == ord('='):
            FRAME_SKIP = min(FRAME_SKIP + 1, 30)
            print(f"Frame skip set to {FRAME_SKIP}")
        elif key == ord('-'):
            FRAME_SKIP = max(FRAME_SKIP - 1, 0)
            print(f"Frame skip set to {FRAME_SKIP}")

    cam.stop()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
