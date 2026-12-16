from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
import argparse
import json
import random
import time

origin = "https://huggingface.co"
repo = "SobanHM/Road-Objects-Detection-Dataset"
revision = "33257b0"


def get(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=15) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)

def download(base, path):
    target = base / path
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        target.write_bytes(get(f"{origin}/datasets/{repo}/resolve/{revision}/{quote(path)}"))


def main():
    parser = argparse.ArgumentParser(description="Download the pinned RoadFlow road-scene benchmark subset")
    parser.add_argument("output", type=Path)
    base = parser.parse_args().output
    paths = []
    for split, limit in (("train", 72), ("valid", 24), ("test", 32)):
        url = f"{origin}/api/datasets/{repo}/tree/{revision}/{split}/images"
        images = [item["path"] for item in json.loads(get(url)) if item["type"] == "file"]
        selected = random.Random(42).sample(sorted(images), min(limit, len(images)))
        for image in selected:
            paths.append(image)
            paths.append(str(Path(image.replace("/images/", "/labels/")).with_suffix(".txt")))

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda path: download(base, path), paths))
    (base / "selected_paths.json").write_text(json.dumps(paths, indent=2) + "\n")
    print(f"Fetched {len(paths) // 2} annotated road images from {revision}", flush=True)


if __name__ == "__main__":
    main()
