"""Convert normalized YOLO boxes or polygons into COCO boxes for RoadFlow."""
import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image

from roadflow.model import CLASSES


def convert(images, labels, class_map):
    categories = [{"id": CLASSES.index(name), "name": name} for name in CLASSES[1:] if name in class_map.values()]
    dataset = {"info": {}, "licenses": [], "images": [], "annotations": [], "categories": categories}
    supported = {".jpg", ".jpeg", ".png"}
    for image_id, path in enumerate(sorted(p for p in images.iterdir() if p.suffix.lower() in supported), 1):
        with Image.open(path) as image:
            width, height = image.size
        dataset["images"].append({"id": image_id, "file_name": path.name, "width": width, "height": height})
        for line in (labels / f"{path.stem}.txt").read_text().splitlines():
            if not line.strip():
                continue
            source_id, *coordinates = line.split()
            label = class_map.get(int(source_id))
            if label is None:
                continue
            values = list(map(float, coordinates))
            if len(values) == 4:
                cx, cy, w, h = values
                x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            elif len(values) >= 6 and len(values) % 2 == 0:
                xs, ys = values[::2], values[1::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            else:
                raise ValueError(f"Invalid box or polygon annotation for {path.name}")
            x1, y1 = max(0, x1 * width), max(0, y1 * height)
            x2, y2 = min(width, x2 * width), min(height, y2 * height)
            if x2 <= x1 or y2 <= y1:
                continue
            box = [x1, y1, x2 - x1, y2 - y1]
            dataset["annotations"].append({"id": len(dataset["annotations"]) + 1, "image_id": image_id,
                                           "category_id": CLASSES.index(label), "bbox": box,
                                           "area": box[2] * box[3], "iscrowd": 0})
    if not dataset["annotations"]:
        raise ValueError("No vehicle boxes found. Check the labels and class map.")
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--class-map", required=True, help="Source ID mapping, e.g. 1:bus,2:car,5:truck")
    args = parser.parse_args()
    class_map = {int(key): name for key, name in (pair.split(":") for pair in args.class_map.split(","))}
    if not set(class_map.values()) <= set(CLASSES[1:]):
        parser.error("Only car, motorcycle, bus and truck are supported")
    dataset = convert(args.images, args.labels, class_map)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, indent=2) + "\n")
    counts = Counter(CLASSES[box["category_id"]] for box in dataset["annotations"])
    print(f"{len(dataset['images'])} images, {dict(counts)}")


if __name__ == "__main__":
    main()
