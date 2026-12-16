#!/bin/sh
set -eu

data_dir=/tmp/roadflow-build-data
mkdir -p models
if [ ! -s models/vehicles.pt ]; then
  python benchmarks/fetch_road_scenes.py "$data_dir"
  for split in train valid; do
    python -m roadflow.prepare_yolo "$data_dir/$split/images" "$data_dir/$split/labels" \
      "$data_dir/$split/coco.json" --class-map 2:car,5:truck
  done
  python -m roadflow.train \
    --train-images "$data_dir/train/images" --train-annotations "$data_dir/train/coco.json" \
    --val-images "$data_dir/valid/images" --val-annotations "$data_dir/valid/coco.json" \
    --output models/vehicles.pt --epochs 2 --batch-size 2 --lr 0.001 --seed 42
fi
python -m roadflow.export_onnx models/vehicles.pt models/vehicles.onnx
