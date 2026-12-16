from contextlib import asynccontextmanager
from functools import partial
import os
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException, Request
import numpy as np
from starlette.concurrency import run_in_threadpool

MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 12_000_000


def load_detector():
    from roadflow.model import Detector

    return Detector(Path(os.getenv("MODEL_CHECKPOINT", "models/vehicles.pt")))


def create_app(loader=load_detector):
    @asynccontextmanager
    async def lifespan(app):
        app.state.detector = loader()
        yield

    app = FastAPI(title="RoadFlow vehicle detection", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ready"}

    @app.post("/predict")
    async def predict(request: Request):
        media_type = request.headers.get("content-type", "").split(";")[0].strip()
        if media_type not in {"image/jpeg", "image/png"}:
            raise HTTPException(415, "Send a JPEG or PNG as the request body")
        payload = bytearray()
        async for chunk in request.stream():
            if len(payload) + len(chunk) > MAX_BYTES:
                raise HTTPException(413, "Image exceeds the 5 MiB upload limit")
            payload.extend(chunk)
        if not payload:
            raise HTTPException(422, "Empty image body")
        frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(422, "Could not decode image")
        height, width = frame.shape[:2]
        if width * height > MAX_PIXELS:
            raise HTTPException(413, "Image exceeds the 12 megapixel limit")
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        detections = await run_in_threadpool(partial(request.app.state.detector.predict, rgb))
        return {"width": width, "height": height, "detections": detections}

    return app


app = create_app()
