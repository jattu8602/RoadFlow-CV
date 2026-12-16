"""Export the trained checkpoint as a fixed-resolution mobile CPU inference graph."""
import argparse
from pathlib import Path

import torch
from torch import nn

from roadflow.labels import CLASSES, EXPORT_HEIGHT, EXPORT_WIDTH
from roadflow.model import Detector


class ExportableDetector(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        prediction = self.model([pixels])[0]
        return prediction["boxes"], prediction["labels"], prediction["scores"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    detector = ExportableDetector(Detector(args.checkpoint).model).eval()
    coder = detector.model.roi_heads.box_coder

    def decode_vehicle_boxes(regression, proposals):
        # Keep the class dimension explicit when tracing ROI box decoding.
        return coder.decode_single(regression, torch.cat(proposals, dim=0)).reshape(-1, len(CLASSES), 4)

    coder.decode = decode_vehicle_boxes
    example = torch.rand((3, EXPORT_HEIGHT, EXPORT_WIDTH), generator=torch.Generator().manual_seed(42))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(detector, example, args.output, opset_version=17, dynamo=False,
                          input_names=["pixels"], output_names=["boxes", "labels", "scores"],
                          dynamic_axes={name: {0: "detections"} for name in ("boxes", "labels", "scores")})


if __name__ == "__main__":
    main()
