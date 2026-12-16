"""Measure AP and AP50 for a saved checkpoint or the pretrained starting point."""
import argparse
import json
from pathlib import Path

import torch

from roadflow.model import CLASSES, build_model
from roadflow.train import VehicleDataset, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--device", default="cpu")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--pretrained", action="store_true")
    args = parser.parse_args()
    dataset = VehicleDataset(args.images, args.annotations)
    device = torch.device(args.device)
    model = build_model(pretrained=args.pretrained)
    if args.checkpoint is not None:
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if tuple(state["classes"]) != CLASSES:
            raise ValueError("Checkpoint labels do not match")
        model.load_state_dict(state["weights"])
    ap, ap50 = evaluate(model.to(device), dataset, device)
    print(json.dumps({"images": len(dataset), "ap": ap, "ap50": ap50}))


if __name__ == "__main__":
    main()
