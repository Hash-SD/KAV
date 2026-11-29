"""Konversi dan pratinjau dataset rambu Roboflow COCO."""

import csv
import json
import math
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import mkdtemp

from PIL import Image, ImageDraw, ImageOps
import yaml

SOURCE_SPLITS = ("train", "valid", "test")
TARGET_SPLITS = ("train", "val", "test")
ANNOTATIONS = "_annotations.coco.json"


def find_coco_root(folder):
    for annotation in sorted(folder.rglob(ANNOTATIONS)):
        if annotation.parent.name != "train":
            continue
        candidate = annotation.parent.parent
        if all((candidate / split / ANNOTATIONS).is_file() for split in SOURCE_SPLITS):
            return candidate
    raise FileNotFoundError(f"Tidak ditemukan train/valid/test dengan {ANNOTATIONS} di {folder}")


def locate_source(source, extract_dir):
    if source.is_dir():
        return find_coco_root(source)
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as archive:
            archive.extractall(extract_dir)
        return find_coco_root(extract_dir)
    raise FileNotFoundError(f"Dataset belum ditemukan. Cek unggahan dan nilai SOURCE: {source}")


def load_coco(root):
    records = []
    categories = {}
    class_counts = {split: Counter() for split in SOURCE_SPLITS}
    for split in SOURCE_SPLITS:
        folder = root / split
        payload = json.loads((folder / ANNOTATIONS).read_text(encoding="utf-8-sig"))
        for category in payload["categories"]:
            key, name = category["id"], category["name"]
            if categories.setdefault(key, name) != name:
                raise ValueError(f"Nama kategori tidak konsisten untuk ID {key}")
        images = {image["id"]: image for image in payload["images"]}
        annotations = defaultdict(list)
        for annotation in payload["annotations"]:
            image_id = annotation["image_id"]
            if image_id not in images:
                raise ValueError(f"Anotasi {split} merujuk ke gambar yang tidak ada: {image_id}")
            annotations[image_id].append(annotation)
            class_counts[split][annotation["category_id"]] += 1
        for image_id, image in sorted(images.items()):
            filename = image["file_name"]
            if Path(filename).name != filename or not (folder / filename).is_file():
                raise FileNotFoundError(f"File gambar tidak ditemukan: {folder / filename}")
            records.append((split, image_id, folder / filename, image, annotations[image_id]))

    used_ids = sorted(set().union(*(set(counts) for counts in class_counts.values())))
    return records, {key: categories[key] for key in used_ids}, class_counts


def split_records(records, seed):
    category_frequency = Counter(
        key for _, _, _, _, objects in records for key in {obj["category_id"] for obj in objects}
    )
    groups = defaultdict(list)
    for record in records:
        image_classes = {obj["category_id"] for obj in record[-1]}
        anchor = min(image_classes, key=lambda k: (category_frequency[k], k), default=-1)
        groups[anchor].append(record)

    rng = random.Random(seed)
    splits = {split: [] for split in TARGET_SPLITS}
    for _, group in sorted(groups.items()):
        rng.shuffle(group)
        size = len(group)
        n_val, n_test = round(size * 0.20), round(size * 0.10)
        if size >= 3:
            n_val, n_test = max(1, n_val), max(1, n_test)
        splits["val"].extend(group[:n_val])
        splits["test"].extend(group[n_val:n_val + n_test])
        splits["train"].extend(group[n_val + n_test:])
    return splits


def yolo_bbox(bbox, width, height):
    x, y, w, h = bbox
    if width <= 0 or height <= 0 or w <= 0 or h <= 0 or not all(map(math.isfinite, bbox)):
        raise ValueError(f"Bounding box atau dimensi tidak valid: {bbox}, {width} x {height}")
    edges = (x, y, x + w, y + h)
    left, top, right, bottom = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
    if right <= left or bottom <= top:
        raise ValueError(f"Bounding box tidak beririsan dengan gambar: {bbox}")
    values = (
        (left + right) / (2 * width), (top + bottom) / (2 * height),
        (right - left) / width, (bottom - top) / height,
    )
    clipped = any(abs(a - b) > 1e-8 for a, b in zip(edges, (left, top, right, bottom)))
    return values, clipped


def write_image(source, destination, width, height):
    with Image.open(source) as original:
        if original.format == "JPEG" and original.getexif().get(274, 1) == 1:
            if original.size != (width, height):
                raise ValueError(f"Dimensi gambar berbeda dari COCO: {source.name}")
            shutil.copyfile(source, destination)
            return
        corrected = ImageOps.exif_transpose(original)
        if corrected.size != (width, height):
            raise ValueError(f"Dimensi gambar setelah koreksi EXIF berbeda dari COCO: {source.name}")
        corrected.convert("RGB").save(destination, quality=95)


def prepare_dataset(root, output, seed):
    """Konversi anotasi dan gambar ke direktori dataset YOLO baru."""
    records, categories, original_counts = load_coco(root)
    output = output.resolve()
    output.mkdir(parents=True)
    ids = {coco_id: idx for idx, coco_id in enumerate(categories)}
    names = dict(enumerate(categories.values()))
    counts = {split: Counter() for split in TARGET_SPLITS}
    sizes = {}
    clipped_boxes = 0
    splits = split_records(records, seed)
    with (output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        manifest = csv.writer(stream)
        manifest.writerow(["split", "image", "source_split", "source_image"])
        for split, items in splits.items():
            image_dir, label_dir = output / "images" / split, output / "labels" / split
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            sizes[split] = len(items)
            for source_split, image_id, source, image, objects in items:
                stem = f"{source_split}_{image_id}"
                destination = image_dir / f"{stem}.jpg"
                width, height = image["width"], image["height"]
                rows = []
                for obj in objects:
                    class_id = ids[obj["category_id"]]
                    values, clipped = yolo_bbox(obj["bbox"], width, height)
                    clipped_boxes += clipped
                    rows.append(f"{class_id} " + " ".join(f"{v:.10f}" for v in values))
                    counts[split][class_id] += 1
                write_image(source, destination, width, height)
                (label_dir / f"{stem}.txt").write_text("".join(row + "\n" for row in rows), encoding="utf-8")
                manifest.writerow([split, destination.name, source_split, source.name])
            missing = set(names) - set(counts[split])
            if missing:
                raise ValueError(f"Kelas yang hilang dari {split}: {[names[k] for k in sorted(missing)]}")

    config = {"path": output.as_posix(), **{s: f"images/{s}" for s in TARGET_SPLITS}, "names": names}
    yaml_path = output / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return {"yaml": yaml_path, "names": names, "sizes": sizes, "counts": counts,
            "original_counts": original_counts, "clipped_boxes": clipped_boxes}

def stage_dataset(source: Path, work_root: Path, seed: int) -> dict:
    """Siapkan salinan dataset YOLO di direktori baru pada disk runtime."""
    work_root.mkdir(parents=True, exist_ok=True)
    workspace = Path(mkdtemp(prefix="rambu-", dir=work_root))
    coco_root = locate_source(source, workspace / "coco")
    return prepare_dataset(coco_root, workspace / "yolo", seed)


def sample_image(data_yaml: Path, split: str, seed: int) -> Path:
    """Pilih satu foto secara deterministik dari split hasil konversi."""
    photos = sorted((data_yaml.parent / "images" / split).glob("*.jpg"))
    return random.Random(seed).choice(photos)


def preview_annotations(data_yaml: Path, image_path: Path, names: dict[int, str]) -> Image.Image:
    """Gambar bounding box anotasi pada salinan foto."""
    label_path = data_yaml.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
    with Image.open(image_path) as source:
        preview = source.convert("RGB")
    preview.thumbnail((640, 640))
    width, height = preview.size
    draw = ImageDraw.Draw(preview)
    for row in label_path.read_text(encoding="utf-8").splitlines():
        index, x, y, w, h = row.split()
        x, y, w, h = map(float, (x, y, w, h))
        left, top = (x - w / 2) * width, (y - h / 2) * height
        right, bottom = (x + w / 2) * width, (y + h / 2) * height
        draw.rectangle((left, top, right, bottom), outline="yellow", width=3)
        draw.text(
            (left, max(0, top - 15)), names[int(index)], fill="yellow",
            stroke_width=2, stroke_fill="black",
        )
    return preview
