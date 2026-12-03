"""Готовит разметку YOLO для восьми типов знаков из исходного ZIP RTSD."""

import argparse
import json
from collections import defaultdict
from pathlib import Path, PureWindowsPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from ultralytics.data.converter import convert_coco


CLASS_CODES = ("5_19_1", "2_1", "5_16", "3_27", "4_1_1", "1_23", "3_20", "2_4")
SPLITS = {"train": "train_anno.json", "val": "val_anno.json"}


def filter_coco(coco):
    old_ids = {category["name"]: category["id"] for category in coco["categories"]}
    # ID 1–8 в COCO станут ID 0–7 в YOLO.
    categories = [{"id": number, "name": code} for number, code in enumerate(CLASS_CODES, start=1)]
    new_ids = {old_ids[category["name"]]: category["id"] for category in categories}

    boxes_by_image = defaultdict(list)
    for box in coco["annotations"]:
        boxes_by_image[box["image_id"]].append(box)

    images = []
    annotations = []
    for image in coco["images"]:
        boxes = boxes_by_image.get(image["id"], [])
        if not boxes or any(box["category_id"] not in new_ids for box in boxes):
            continue

        name = PureWindowsPath(image["file_name"]).name
        images.append({**image, "file_name": name})
        for box in boxes:
            annotations.append({**box, "category_id": new_ids[box["category_id"]]})
    return {**coco, "images": images, "annotations": annotations, "categories": categories}


def prepare_dataset(zip_path, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Папка {output} уже существует. Укажи другой путь через --output.")
    output.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(zip_path) as archive, TemporaryDirectory(dir=output.parent) as temp:
        files = {PureWindowsPath(name).name: name for name in archive.namelist() if not name.endswith("/")}
        annotations_dir = Path(temp) / "annotations"
        annotations_dir.mkdir()
        images_by_split = {}
        for split, json_name in SPLITS.items():
            coco = json.loads(archive.read(files[json_name]))
            filtered = filter_coco(coco)
            images_by_split[split] = [image["file_name"] for image in filtered["images"]]
            with (annotations_dir / f"{split}.json").open("w", encoding="utf-8") as file:
                json.dump(filtered, file, ensure_ascii=False)
            print(f"{split}: {len(filtered['images'])} кадров, {len(filtered['annotations'])} рамок")

        dataset = Path(temp) / "dataset"
        convert_coco(labels_dir=str(annotations_dir), save_dir=str(dataset), cls91to80=False)

        for split, filenames in images_by_split.items():
            image_dir = dataset / "images" / split
            image_dir.mkdir(parents=True)
            for name in filenames:
                with archive.open(files[name]) as source, (image_dir / name).open("wb") as target:
                    copyfileobj(source, target)

        annotations_dir.rename(dataset / "annotations")
        dataset.rename(output)
    print(f"Датасет готов: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Путь к исходному ZIP RTSD")
    parser.add_argument("--output", type=Path, default=Path("dataset_rtsd8"), help="Папка результата")
    args = parser.parse_args()
    prepare_dataset(args.archive, args.output)
