from PIL import Image

from roadflow.prepare_yolo import convert


def test_box_and_polygon_conversion(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    Image.new("RGB", (200, 100)).save(images / "scene.png")
    (labels / "scene.txt").write_text(
        "2 0.5 0.5 0.5 0.5\n"
        "5 0.25 0.25 0.50 0.25 0.50 0.75 0.25 0.75\n"
        "3 0.5 0.5 0.4 0.8\n"
    )
    dataset = convert(images, labels, {2: "car", 5: "truck"})
    assert [row["bbox"] for row in dataset["annotations"]] == [[50, 25, 100, 50], [50, 25, 50, 50]]
    assert [row["name"] for row in dataset["categories"]] == ["car", "truck"]
