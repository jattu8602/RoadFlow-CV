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
    original = model.roi_heads.box_predictor
    predictor = FastRCNNPredictor(original.cls_score.in_features, len(CLASSES))
    if weights is not None:
        categories = weights.meta["categories"]
        with torch.no_grad():
            for label, name in enumerate(CLASSES):
                source = 0 if label == 0 else categories.index(name)
                predictor.cls_score.weight[label].copy_(original.cls_score.weight[source])
                predictor.cls_score.bias[label].copy_(original.cls_score.bias[source])
                target_box = slice(4 * label, 4 * (label + 1))
                source_box = slice(4 * source, 4 * (source + 1))
                predictor.bbox_pred.weight[target_box].copy_(original.bbox_pred.weight[source_box])
                predictor.bbox_pred.bias[target_box].copy_(original.bbox_pred.bias[source_box])
    model.roi_heads.box_predictor = predictor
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
