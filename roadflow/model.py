from pathlib import Path

import torch
from torchvision.models.detection import (
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_320_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor

CLASSES = ("background", "car", "motorcycle", "bus", "truck")


def build_model(pretrained=False):
    weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights, weights_backbone=None)
    features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(features, len(CLASSES))
    return model


class Detector:
    def __init__(self, checkpoint: Path, threshold=0.5, device="cpu"):
        self.threshold = threshold
        self.device = torch.device(device)
        self.model = build_model().to(self.device)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(state["classes"]) != CLASSES:
            raise ValueError("Checkpoint labels do not match the service labels")
        self.model.load_state_dict(state["weights"])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, rgb):
        output = self.model([to_tensor(rgb).to(self.device)])[0]
        boxes = output["boxes"].cpu().tolist()
        scores = output["scores"].cpu().tolist()
        labels = output["labels"].cpu().tolist()
        return [
            {"box": box, "label": CLASSES[label], "score": score}
            for box, label, score in zip(boxes, labels, scores)
            if score >= self.threshold
        ]
