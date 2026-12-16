import argparse
from pathlib import Path

import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import to_tensor

from roadflow.model import CLASSES, build_model


class VehicleDataset(Dataset):
    def __init__(self, images, annotations):
        self.images = images
        self.coco = COCO(str(annotations))
        self.ids = sorted(self.coco.imgs)
        self.label_to_category = {
            CLASSES.index(item["name"]): item["id"]
            for item in self.coco.cats.values()
            if item["name"] in CLASSES[1:]
        }
        self.category_to_label = {category: label for label, category in self.label_to_category.items()}
        if not self.ids or not self.category_to_label:
            raise ValueError("Expected images and at least one category named car, motorcycle, bus, or truck")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        image_info = self.coco.imgs[image_id]
        with Image.open(self.images / image_info["file_name"]) as raw:
            image = raw.convert("RGB")
        boxes, labels = [], []
        for annotation in self.coco.imgToAnns[image_id]:
            label = self.category_to_label.get(annotation["category_id"])
            if label is None or annotation.get("iscrowd"):
                continue
            x, y, w, h = annotation["bbox"]
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(image.width, x + w), min(image.height, y + h)
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(label)
        return to_tensor(image), {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor(image_id),
        }


def collate(batch):
    return tuple(zip(*batch))


@torch.inference_mode()
def evaluate(model, dataset, device):
    model.eval()
    predictions = []
    for image, target in dataset:
        result = model([image.to(device)])[0]
        for box, label, score in zip(
            result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist()
        ):
            category = dataset.label_to_category.get(label)
            if category is None:
                continue
            x1, y1, x2, y2 = box
            predictions.append({
                "image_id": target["image_id"].item(),
                "category_id": category,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": score,
            })
    if not predictions:
        return 0.0, 0.0
    evaluator = COCOeval(dataset.coco, dataset.coco.loadRes(predictions), "bbox")
    evaluator.params.catIds = sorted(dataset.label_to_category.values())
    evaluator.params.imgIds = dataset.ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return float(evaluator.stats[0]), float(evaluator.stats[1])


def main():
    parser = argparse.ArgumentParser(description="Train a vehicle detector from COCO-format boxes")
    for name in ("train-images", "train-annotations", "val-images", "val-annotations", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--from-scratch", action="store_true", help="Skip pretrained weights, useful for offline smoke runs")
    args = parser.parse_args()
    if args.lr <= 0:
        parser.error("learning rate must be positive")
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch-size must be at least 1")
    if args.train_annotations.resolve() == args.val_annotations.resolve():
        parser.error("Use separate training and validation annotations")
    torch.manual_seed(args.seed)
    train = VehicleDataset(args.train_images, args.train_annotations)
    validation = VehicleDataset(args.val_images, args.val_annotations)
    if train.label_to_category.keys() != validation.label_to_category.keys():
        parser.error("Training and validation annotation files must define the same vehicle categories")
    device = torch.device(args.device)
    model = build_model(pretrained=not args.from_scratch).to(device)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.0005)
    best = float("-inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        cumulative_loss = 0.0
        for images, targets in loader:
            inputs = [image.to(device) for image in images]
            labels = [{key: value.to(device) for key, value in target.items() if key != "image_id"}
                      for target in targets]
            loss = sum(model(inputs, labels).values())
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            cumulative_loss += loss.item()
        ap, ap50 = evaluate(model, validation, device)
        if ap < 0:
            raise ValueError("Validation must contain ground-truth vehicle boxes")
        print(f"epoch={epoch} loss={cumulative_loss / len(loader):.4f} val_ap={ap:.4f} val_ap50={ap50:.4f}")
        if ap > best:
            best = ap
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"weights": model.state_dict(), "classes": list(CLASSES),
                        "epoch": epoch, "val_ap": ap, "val_ap50": ap50}, args.output)


if __name__ == "__main__":
    main()
