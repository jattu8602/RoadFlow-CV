# RoadFlow CV

RoadFlow fine-tunes a PyTorch vehicle detector, processes recorded traffic video with OpenCV, and serves the same checkpoint through FastAPI. The tracker counts cars, motorcycles, buses, and trucks crossing one horizontal line, grouped by direction.

## What the starter covers

- Fine-tune TorchVision Faster R-CNN with a MobileNetV3 backbone and a four-class detection head.
- Read COCO-format bounds and evaluate held-out detection performance with COCO AP and AP50.
- Read and write MP4 with OpenCV, associate detections across frames, and export crossing counts.
- Load the training checkpoint in a FastAPI server and package the server as a container for Cloud Run.

The association is a same-class centroid baseline. Occlusions, dense traffic, or fast movement can split tracks or swap IDs. Use its counting errors to guide a comparison against an established tracker.

## Install

Use Python 3.11 or 3.12. On an Apple Silicon Mac, use the native Python interpreter. The commands below use CPU by default. On a CUDA training machine, install its matching Torch and TorchVision wheels and pass `--device cuda`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Run an offline smoke check

This makes a few synthetic rectangles to verify that the full training and checkpoint path works. Its validation results are for diagnostics only.

```bash
python -m roadflow.smoke_data data/smoke
python -m roadflow.train \
  --train-images data/smoke/train --train-annotations data/smoke/train.json \
  --val-images data/smoke/val --val-annotations data/smoke/val.json \
  --epochs 1 --batch-size 1 --from-scratch --output models/smoke.pt
MODEL_CHECKPOINT=models/smoke.pt uvicorn roadflow.api:app --port 8080
```

From another terminal, verify the loaded checkpoint and inference response.

```bash
curl --fail http://localhost:8080/health
curl --fail -H 'Content-Type: image/png' --data-binary @data/smoke/val/val-1.png \
  http://localhost:8080/predict
```

## Fine-tune on real vehicles

Start with annotated vehicle images from a dataset you are allowed to use, such as a vehicle subset of [COCO](https://cocodataset.org/#download). Keep training and validation annotations separate. Each COCO JSON needs standard `images`, `categories`, and `annotations` entries. Class names are `car`, `motorcycle`, `bus`, and `truck`. Other classes are ignored, and both splits must define the same categories. Each validation class should have boxes and enough examples to make results meaningful.

For video-derived images, split by recording or camera before extracting frames. Keep several complete recordings for an independent counting check.

```bash
python -m roadflow.train \
  --train-images data/train/images --train-annotations data/train/instances.json \
  --val-images data/val/images --val-annotations data/val/instances.json \
  --epochs 6 --output models/vehicles.pt

python -m roadflow.video data/traffic.mp4 outputs/annotated.mp4 \
  --checkpoint models/vehicles.pt --line 0.55
```

The default training run loads pretrained TorchVision weights and fine-tunes the model. It saves the checkpoint with the highest validation AP. The video command writes an annotated MP4 and prints a JSON count by class and direction. Label crossings in unseen clips by hand so you can compare count error as well as detection AP.

## Serve the trained checkpoint

After real training produces `models/vehicles.pt`, build and test the Docker image.

```bash
docker build -t roadflow-cv .
docker run --rm -p 8080:8080 roadflow-cv
```

Once you have a Google Cloud project with Cloud Run and build access, deploy the same image configuration from the project directory. This creates billable cloud resources in the selected project and leaves the service authenticated.

```bash
gcloud run deploy roadflow-cv --source . --region asia-south1 \
  --no-allow-unauthenticated --memory 2Gi --cpu 2 --concurrency 1
```

Use the deployed service URL with an identity token and verify `/health` and `/predict`. Keep the model artifact, the evaluation output, and one documented request to the deployed endpoint together. A Dockerfile or an offline smoke test is separate from a completed cloud deployment.

## Open-source path

Compare the baseline counter against [Roboflow Supervision](https://github.com/roboflow/supervision) on the same annotated clips. If you can reproduce a difference around missed detections, line jitter, or overlapping vehicles, isolate it in a small example and check existing reports before opening an issue or proposing a test. Their [contribution guide](https://github.com/roboflow/supervision/blob/develop/.github/CONTRIBUTING.md) explains the workflow.

## Project status

The [road-scene pilot](benchmarks/road_scenes_pilot.md) records a real two-epoch fine-tuning run, a comparison on 32 held-out images, a manual check of the six-second traffic clip, and the local API verification. Synthetic fixtures are kept separate from the pilot results. Wider video validation and authenticated Cloud Run deployment are pending.

## Render deployment

The free Render service uses `Dockerfile.render` and the `/health` readiness endpoint. The build stage recreates the pilot checkpoint from the pinned data subset and training settings, then exports it to ONNX. The runtime needs only ONNX Runtime, OpenCV, and the web server. It does not download dataset images or train on startup. A rebuild runs the same training procedure, but it is not a byte-for-byte copy of the separately saved pilot checkpoint.

The API accepts the same JPEG or PNG request body and returns boxes in source-image coordinates. It letterboxes images to the export graph's 640×360 input. Use `/docs` to inspect the API and `/health` to verify startup. The [pilot benchmark](benchmarks/road_scenes_pilot.md) reports the PyTorch evaluation. The ONNX serving path is independently smoke-tested and its AP is not reported there.

[Deploy on Render](https://dashboard.render.com/blueprint/new?repo=https://github.com/jattu8602/RoadFlow-CV)
