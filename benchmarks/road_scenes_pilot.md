# Road-scene detection pilot

## Dataset and evaluation

The pilot uses the original train, valid, and test directories of [SobanHM/Road-Objects-Detection-Dataset](https://huggingface.co/datasets/SobanHM/Road-Objects-Detection-Dataset) at revision `33257b0`. The repository's dataset card identifies it as CC BY 4.0. Use the download script for the deterministic seed-42 subset. The image files are kept separately from this Git repository.

| Split | Images | Car boxes | Truck boxes |
| --- | ---: | ---: | ---: |
| Train | 72 | 71 | 1 |
| Validation | 24 | 21 | 1 |
| Test | 32 | 37 | 2 |

No exact image SHA-256 or source filename stem overlapped across the three sampled splits. That check does not establish camera independence or detect all near-duplicates. The pilot evaluates **cars and trucks**. There is too little truck data to draw a reliable class-level conclusion. Buses and motorcycles were outside the pilot evaluation.

The original COCO detector was reduced to RoadFlow's label set by preserving its matching classifier and regression weights. The comparison uses that starting checkpoint and the same model after two epochs of CPU fine-tuning. The validation AP selected the checkpoint, and the same 32 test images were used for both measurements.

| Model | Test AP at IoU 0.50:0.95 | Test AP50 |
| --- | ---: | ---: |
| Pretrained starting point | 0.5078 | 0.8562 |
| Fine-tuned, epoch 2 | 0.7059 | 1.0000 |

These numbers are for a small test sample, not a production accuracy estimate. AP50 of 1.0 applies only to these labeled boxes and this threshold. The training loss was 0.4790 and 0.4913 in epochs 1 and 2. Validation AP was 0.7226 and 0.7508. Checkpoint SHA-256 after this run is `d5ffb53cbf7d21e7288ea59080c24a2e089a0fb4f6cb0466d382cf1374776d66`.

## Video demo and API

The demo uses 4–10 seconds from the [Supervision vehicle clip](https://media.roboflow.com/supervision/video-examples/vehicles.mp4). It resizes to 640×360 and keeps every second frame (75 sampled frames, 12.5 FPS). At a horizontal line position of 55% and detector threshold of 0.5, RoadFlow counted one downward car crossing. A manual review of the same clip also identified one. This check does not estimate general counting accuracy.

FastAPI loaded the same fine-tuned checkpoint and accepted a JPEG from the clip. The HTTP check ran locally. A Cloud Run service has not been deployed.

## Reproduce

From the repository root, install `requirements-dev.txt`, then run:

```bash
python benchmarks/fetch_road_scenes.py data/road-scenes
for split in train valid test; do
  python -m roadflow.prepare_yolo "data/road-scenes/$split/images" \
    "data/road-scenes/$split/labels" "data/road-scenes/$split/coco.json" \
    --class-map 2:car,5:truck
done

python -m roadflow.evaluate data/road-scenes/test/images \
  data/road-scenes/test/coco.json --pretrained

python -m roadflow.train \
  --train-images data/road-scenes/train/images --train-annotations data/road-scenes/train/coco.json \
  --val-images data/road-scenes/valid/images --val-annotations data/road-scenes/valid/coco.json \
  --output models/vehicles.pt --epochs 2 --batch-size 2 --lr 0.001 --seed 42

python -m roadflow.evaluate data/road-scenes/test/images \
  data/road-scenes/test/coco.json --checkpoint models/vehicles.pt
```

Use the same saved checkpoint for the video and the deployment setup in the [README](../README.md).
