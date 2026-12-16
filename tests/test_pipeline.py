import cv2
from fastapi.testclient import TestClient
import numpy as np

from roadflow.api import create_app
from roadflow.video import LineCounter, analyze_video


def detection(y, label="car"):
    return {"box": [10, y - 6, 25, y + 6], "label": label, "score": 0.93}


def test_crossing_counts_once_even_if_vehicle_reverses():
    counter = LineCounter(50, max_distance=45)
    ids = [counter.update([detection(y)])[0] for y in (30, 48, 52, 65, 50, 33)]
    assert len(set(ids)) == 1
    assert dict(counter.totals) == {("car", "down"): 1}


def test_gap_expiry_and_class_matching():
    counter = LineCounter(50, max_distance=45, max_gap=1)
    car = counter.update([detection(38)])[0]
    bus = counter.update([detection(40, "bus")])[0]
    car_after_gap = counter.update([detection(62)])[0]
    assert len({car, bus, car_after_gap}) == 3
    assert not counter.totals


def test_opencv_mp4_round_trip(tmp_path):
    source, target = tmp_path / "in.mp4", tmp_path / "out.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12, (96, 96))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((96, 96, 3), dtype=np.uint8))
    writer.release()

    class MockDetector:
        centers = iter((32, 40, 48, 56, 64))

        def predict(self, frame):
            assert frame.shape == (96, 96, 3)
            return [detection(next(self.centers))]

    assert analyze_video(source, target, MockDetector(), 0.5) == {"frames": 5, "counts": {"car_down": 1}}
    capture = cv2.VideoCapture(str(target))
    assert capture.read()[0]
    capture.release()


def test_api_upload():
    class MockDetector:
        def predict(self, frame):
            return [detection(frame.shape[0] / 2)]

    encoded = cv2.imencode(".png", np.zeros((24, 30, 3), dtype=np.uint8))[1]
    with TestClient(create_app(MockDetector)) as client:
        assert client.get("/health").json() == {"status": "ready"}
        response = client.post("/predict", content=encoded.tobytes(), headers={"Content-Type": "image/png"})
        assert response.status_code == 200
        assert response.json()["width"] == 30
        assert response.json()["detections"][0]["label"] == "car"
        assert client.post("/predict", content=b"bad", headers={"Content-Type": "image/png"}).status_code == 422
        assert client.post("/predict", content=b"bad").status_code == 415
