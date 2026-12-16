"""Generate tiny synthetic fixtures solely to test the training and serving path."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def make_split(root, name, offsets):
    images = root / name
    images.mkdir(parents=True, exist_ok=True)
    dataset = {"info": {}, "licenses": [], "images": [], "annotations": [],
               "categories": [{"id": 3, "name": "car"}]}
    for index, x in enumerate(offsets, start=1):
        frame = np.zeros((112, 160, 3), dtype=np.uint8)
        filename = f"{name}-{index}.png"
        frame[50:74, x:x + 36] = (32, 160, 240)
        cv2.imwrite(str(images / filename), frame)
        dataset["images"].append({"id": index, "file_name": filename, "width": 160, "height": 112})
        dataset["annotations"].append({"id": index, "image_id": index, "category_id": 3,
                                       "bbox": [x, 50, 36, 24], "area": 864, "iscrowd": 0})
    (root / f"{name}.json").write_text(json.dumps(dataset), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    make_split(args.output, "train", [12, 45, 78])
    make_split(args.output, "val", [30, 90])


if __name__ == "__main__":
    main()
