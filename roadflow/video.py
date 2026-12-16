import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2


@dataclass
class Track:
    label: str
    center: tuple[float, float]
    side: int
    last_frame: int
    counted: bool = False


class LineCounter:
    """Greedy same-class centroid association with one crossing per track."""

    def __init__(self, line_y, max_distance, deadband=5, max_gap=8):
        self.line_y = line_y
        self.max_distance = max_distance
        self.deadband = deadband
        self.max_gap = max_gap
        self.tracks = {}
        self.totals = Counter()
        self.next_id = 1
        self.frame = 0

    def update(self, detections):
        self.frame += 1
        self.tracks = {key: track for key, track in self.tracks.items()
                       if self.frame - track.last_frame <= self.max_gap}
        centers = [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                   for box in (item["box"] for item in detections)]
        candidates = sorted(
            (math.dist(center, track.center), key, index)
            for key, track in self.tracks.items()
            for index, center in enumerate(centers)
            if track.label == detections[index]["label"]
        )
        assigned, used = {}, set()
        for distance, key, index in candidates:
            if distance > self.max_distance:
                break
            if key not in used and index not in assigned:
                assigned[index] = key
                used.add(key)
        ids = []
        for index, (item, center) in enumerate(zip(detections, centers)):
            delta = center[1] - self.line_y
            side = 0 if abs(delta) <= self.deadband else (1 if delta > 0 else -1)
            key = assigned.get(index)
            if key is None:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(item["label"], center, side, self.frame)
            else:
                track = self.tracks[key]
                if side and track.side and side != track.side and not track.counted:
                    self.totals[(track.label, "down" if side > 0 else "up")] += 1
                    track.counted = True
                track.center, track.last_frame = center, self.frame
                track.side = side or track.side
            ids.append(key)
        return ids


def analyze_video(source, output, detector, line_fraction):
    if not 0 < line_fraction < 1:
        raise ValueError("Line fraction must be between 0 and 1")
    if source.resolve() == output.resolve():
        raise ValueError("The output must differ from the source video")
    capture = cv2.VideoCapture(str(source))
    writer = None
    frames = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {source}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if min(width, height) < 1 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Source video has invalid size or frame rate")
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if not writer.isOpened():
            raise ValueError(f"Cannot create video: {output}")
        line_y = round(height * line_fraction)
        counter = LineCounter(line_y, max(12, width * 0.09))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections = detector.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ids = counter.update(detections)
            cv2.line(frame, (0, line_y), (width - 1, line_y), (0, 255, 255), 2)
            for item, track_id in zip(detections, ids):
                x1, y1, x2, y2 = map(round, item["box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 220, 60), 2)
                text = f'{item["label"]} #{track_id} {item["score"]:.2f}'
                cv2.putText(frame, text, (x1, max(y1 - 5, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 220, 60), 1, cv2.LINE_AA)
            writer.write(frame)
            frames += 1
        if not frames:
            raise ValueError("The source video contains no readable frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    return {"frames": frames, "counts": {f"{label}_{direction}": count
                                        for (label, direction), count in sorted(counter.totals.items())}}


def main():
    from roadflow.model import Detector

    parser = argparse.ArgumentParser(description="Annotate an MP4 and count vehicle crossings")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--line", type=float, default=0.55)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be between 0 and 1")
    summary = analyze_video(args.source, args.output, Detector(args.checkpoint, args.threshold), args.line)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
