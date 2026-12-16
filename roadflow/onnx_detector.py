"""ONNX Runtime detector for lightweight web serving."""
import cv2
import numpy as np
import onnxruntime as ort

from roadflow.labels import CLASSES, EXPORT_HEIGHT, EXPORT_WIDTH


class OnnxDetector:
    def __init__(self, checkpoint, threshold=0.5):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(checkpoint), options, providers=["CPUExecutionProvider"])
        self.threshold = threshold

    def predict(self, rgb):
        height, width = rgb.shape[:2]
        ratio = min(EXPORT_WIDTH / width, EXPORT_HEIGHT / height)
        resized_width = max(1, round(width * ratio))
        resized_height = max(1, round(height * ratio))
        pixels = np.zeros((EXPORT_HEIGHT, EXPORT_WIDTH, 3), dtype=np.float32)
        pixels[:resized_height, :resized_width] = cv2.resize(rgb, (resized_width, resized_height)) / 255
        boxes, labels, scores = self.session.run(
            ["boxes", "labels", "scores"], {"pixels": np.ascontiguousarray(pixels.transpose(2, 0, 1))}
        )
        boxes = boxes / np.array([resized_width / width, resized_height / height] * 2)
        boxes = np.clip(boxes, 0, [width, height, width, height])
        return [
            {"box": box.tolist(), "label": CLASSES[int(label)], "score": float(score)}
            for box, label, score in zip(boxes, labels, scores)
            if score >= self.threshold and box[2] > box[0] and box[3] > box[1]
        ]
