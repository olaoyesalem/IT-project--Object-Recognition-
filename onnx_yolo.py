"""ONNX YOLO Inference Helper

Provides a lightweight wrapper around an ONNX-exported YOLOv3 or YOLOv3-tiny
model using onnxruntime. Expects standard Darknet-to-ONNX conversion output
with three output tensors (for YOLOv3) or two (for tiny) each shaped:
    (batch, anchors*(classes+5), grid_h, grid_w) or flattened variant.

This module implements minimal post-processing: decode predictions, apply
confidence threshold, perform Non-Max Suppression, and return detections
compatible with quick_recognition.py (label, confidence, box).

Note: Conversion instructions (example):
    git clone https://github.com/ultralytics/yolov3
    # Use provided export script or a third-party converter to produce yolov3.onnx
    # Place yolov3.onnx in models/ directory.

You must also have coco.names in the same directory used by quick_recognition.
"""

from __future__ import annotations
import os
import numpy as np
import onnxruntime as ort
from typing import List, Tuple


class ONNXYOLO:
    def __init__(self,
                 model_path: str,
                 names_path: str,
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.4,
                 input_size: Tuple[int, int] = (416, 416)):
        self.model_path = model_path
        self.names_path = names_path
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.input_size = input_size
        self.session = None
        self.classes: List[str] = []
        self.is_tiny = False

    def load(self) -> bool:
        if not os.path.exists(self.model_path):
            print(f"ONNX model not found: {self.model_path}")
            return False
        if not os.path.exists(self.names_path):
            print(f"Class names file not found: {self.names_path}")
            return False
        with open(self.names_path, 'r') as f:
            self.classes = [line.strip() for line in f.readlines()]
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        try:
            self.session = ort.InferenceSession(self.model_path, providers=providers)
        except Exception:
            # Fallback CPU only
            self.session = ort.InferenceSession(self.model_path, providers=['CPUExecutionProvider'])
        outs = [o.name for o in self.session.get_outputs()]
        self.is_tiny = len(outs) < 3  # heuristic
        print(f"ONNX YOLO loaded ({'tiny' if self.is_tiny else 'full'}) with {len(self.classes)} classes.")
        return True

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        # Resize & scale 0-1, transpose to (1,3,H,W)
        ih, iw = self.input_size
        blob = cv2.resize(image, (ih, iw))
        blob = blob[:, :, ::-1].astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))
        return np.expand_dims(blob, 0)

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-x))

    def _nms(self, boxes, confidences, class_ids):
        idxs = []
        if len(boxes) == 0:
            return idxs
        boxes_np = np.array(boxes)
        conf_np = np.array(confidences)
        order = conf_np.argsort()[::-1]
        while order.size > 0:
            i = order[0]
            idxs.append(i)
            if order.size == 1:
                break
            xx1 = np.maximum(boxes_np[i,0], boxes_np[order[1:],0])
            yy1 = np.maximum(boxes_np[i,1], boxes_np[order[1:],1])
            xx2 = np.minimum(boxes_np[i,0]+boxes_np[i,2], boxes_np[order[1:],0]+boxes_np[order[1:],2])
            yy2 = np.minimum(boxes_np[i,1]+boxes_np[i,3], boxes_np[order[1:],1]+boxes_np[order[1:],3])
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            area_i = boxes_np[i,2]*boxes_np[i,3]
            area_rest = boxes_np[order[1:],2]*boxes_np[order[1:],3]
            iou = inter / (area_i + area_rest - inter + 1e-6)
            keep_mask = iou < self.nms_threshold
            order = order[1:][keep_mask]
        return idxs

    def detect(self, frame: np.ndarray) -> List[Tuple[str, float, List[int]]]:
        # Lazy import cv2 to avoid dependency issues if unused
        import cv2  # noqa
        h_img, w_img = frame.shape[:2]
        inp = self._prepare(frame)
        input_name = self.session.get_inputs()[0].name
        raw_outputs = self.session.run(None, {input_name: inp})
        boxes = []
        confidences = []
        class_ids = []
        # Simplified assumption: outputs already concatenated into (batch, boxes, attributes)
        # If multiple outputs, flatten them.
        preds = []
        for out in raw_outputs:
            a = out
            if a.ndim == 4:  # (N, C, H, W) style -> transpose/reshape
                a = np.transpose(a, (0, 2, 3, 1))
            preds.append(a.reshape(a.shape[0], -1, a.shape[-1]))
        preds = np.concatenate(preds, axis=1)  # (1, total_boxes, attrs)
        for det in preds[0]:
            if det.shape[0] < 5 + len(self.classes):
                continue
            bx, by, bw, bh = det[0:4]
            objectness = self._sigmoid(det[4])
            class_scores = self._sigmoid(det[5:]) * objectness
            c_id = int(np.argmax(class_scores))
            conf = class_scores[c_id]
            if conf >= self.confidence_threshold:
                # Convert relative coords (assumed 0-1) to image space if needed
                if bw <= 1.2 and bh <= 1.2:  # Heuristic: treat as normalized
                    x = int((bx - bw/2) * w_img)
                    y = int((by - bh/2) * h_img)
                    bw_px = int(bw * w_img)
                    bh_px = int(bh * h_img)
                else:
                    # Assume pixel units already
                    x = int(bx - bw/2)
                    y = int(by - bh/2)
                    bw_px = int(bw)
                    bh_px = int(bh)
                boxes.append([x, y, bw_px, bh_px])
                confidences.append(float(conf))
                class_ids.append(c_id)
        keep = self._nms(boxes, confidences, class_ids)
        detections = []
        for i in keep:
            label = self.classes[class_ids[i]]
            detections.append((label, confidences[i], boxes[i]))
        return detections
