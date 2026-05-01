"""Prepare the RDD2022 dataset for YOLOv7-tiny training.

This utility converts Pascal VOC XML annotations from RDD2022 into YOLO label files,
builds a train/validation split, and writes a YOLO dataset YAML file.

E6792 Spring 2026
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple
from xml.etree import ElementTree as ET

from .config import CLASS_NAMES, CLASS_TO_INDEX, IMAGE_SUFFIXES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert RDD2022 annotations to YOLO format.")
    parser.add_argument("--rdd-root", required=True, help="Path to the extracted RDD2022 dataset root.")
    parser.add_argument("--output-dir", required=True, help="Path to the prepared YOLO dataset output directory.")
    parser.add_argument(
        "--countries",
        nargs="*",
        default=None,
        help="Optional country folders to include, for example: India Japan Czech.",
    )
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split ratio in [0, 1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for train/validation split.")
    parser.add_argument(
        "--image-mode",
        choices=["hardlink", "copy", "symlink"],
        default="hardlink",
        help="How to place images into the prepared dataset.",
    )
    parser.add_argument(
        "--clear-output",
        action="store_true",
        help="Delete the output directory contents before preparing the dataset.",
    )
    return parser.parse_args()


def normalize_path(path_str: str) -> Path:
    return Path(path_str).expanduser().resolve()


def clear_directory(path: Path) -> None:
    if not path.exists():
        return
    for child in path.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def discover_country_dirs(rdd_root: Path, selected_countries: Sequence[str] | None) -> List[Path]:
    if selected_countries:
        country_dirs = [rdd_root / country for country in selected_countries]
    else:
        country_dirs = [item for item in sorted(rdd_root.iterdir()) if item.is_dir()]

    valid_country_dirs = []
    for country_dir in country_dirs:
        train_dir = country_dir / "train"
        xml_dir = train_dir / "annotations" / "xmls"
        image_dir = train_dir / "images"
        if xml_dir.exists() and image_dir.exists():
            valid_country_dirs.append(country_dir)

    if not valid_country_dirs:
        raise FileNotFoundError(
            "No valid RDD2022 country directories were found. Expected folders like "
            "<country>/train/images and <country>/train/annotations/xmls."
        )

    return valid_country_dirs


def build_image_index(image_dir: Path) -> Dict[str, Path]:
    image_index: Dict[str, Path] = {}
    for image_path in image_dir.iterdir():
        if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES:
            image_index[image_path.stem] = image_path
    return image_index


def parse_xml_annotation(xml_path: Path) -> Tuple[List[str], Counter]:
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    if size is None:
        raise ValueError(f"Missing <size> in annotation: {xml_path}")

    width = int(float(size.findtext("width", default="0")))
    height = int(float(size.findtext("height", default="0")))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in annotation: {xml_path}")

    yolo_lines: List[str] = []
    class_counter: Counter = Counter()

    for obj in root.findall("object"):
        class_name = obj.findtext("name", default="").strip()
        if class_name not in CLASS_TO_INDEX:
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = float(bndbox.findtext("xmin", default="0"))
        ymin = float(bndbox.findtext("ymin", default="0"))
        xmax = float(bndbox.findtext("xmax", default="0"))
        ymax = float(bndbox.findtext("ymax", default="0"))

        xmin = min(max(xmin, 0.0), float(width))
        xmax = min(max(xmax, 0.0), float(width))
        ymin = min(max(ymin, 0.0), float(height))
        ymax = min(max(ymax, 0.0), float(height))

        box_width = xmax - xmin
        box_height = ymax - ymin
        if box_width <= 1.0 or box_height <= 1.0:
            continue

        x_center = xmin + box_width / 2.0
        y_center = ymin + box_height / 2.0

        yolo_lines.append(
            f"{CLASS_TO_INDEX[class_name]} "
            f"{x_center / width:.6f} {y_center / height:.6f} "
            f"{box_width / width:.6f} {box_height / height:.6f}"
        )
        class_counter[class_name] += 1

    return yolo_lines, class_counter


def collect_samples(country_dirs: Iterable[Path]) -> Tuple[List[dict], Counter]:
    samples: List[dict] = []
    total_class_counter: Counter = Counter()

    for country_dir in country_dirs:
        country_name = country_dir.name
        image_dir = country_dir / "train" / "images"
        xml_dir = country_dir / "train" / "annotations" / "xmls"
        image_index = build_image_index(image_dir)

        for xml_path in sorted(xml_dir.glob("*.xml")):
            image_path = image_index.get(xml_path.stem)
            if image_path is None:
                continue

            yolo_lines, class_counter = parse_xml_annotation(xml_path)
            if not yolo_lines:
                continue

            total_class_counter.update(class_counter)
            samples.append(
                {
                    "country": country_name,
                    "image_path": image_path,
                    "image_name": image_path.name,
                    "label_lines": yolo_lines,
                }
            )

    if not samples:
        raise RuntimeError("No valid training samples were found in the selected RDD2022 folders.")

    return samples, total_class_counter


def split_samples(samples: Sequence[dict], val_split: float, seed: int) -> Tuple[List[dict], List[dict]]:
    if not 0.0 <= val_split < 1.0:
        raise ValueError("val_split must be in the range [0, 1).")

    grouped_samples: Dict[str, List[dict]] = defaultdict(list)
    for sample in samples:
        grouped_samples[sample["country"]].append(sample)

    train_samples: List[dict] = []
    val_samples: List[dict] = []
    rng = random.Random(seed)

    for country_name, country_samples in grouped_samples.items():
        shuffled = list(country_samples)
        rng.shuffle(shuffled)

        if len(shuffled) == 1 or val_split == 0.0:
            train_samples.extend(shuffled)
            continue

        val_count = max(1, int(len(shuffled) * val_split))
        val_subset = shuffled[:val_count]
        train_subset = shuffled[val_count:]

        if not train_subset:
            train_subset = val_subset[1:]
            val_subset = val_subset[:1]

        train_samples.extend(train_subset)
        val_samples.extend(val_subset)
        print(f"Country {country_name}: train={len(train_subset)} val={len(val_subset)}")

    return train_samples, val_samples


def ensure_dataset_dirs(output_dir: Path) -> Dict[str, Path]:
    dirs = {
        "train_images": output_dir / "images" / "train",
        "val_images": output_dir / "images" / "val",
        "train_labels": output_dir / "labels" / "train",
        "val_labels": output_dir / "labels" / "val",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def place_image(src_path: Path, dst_path: Path, image_mode: str) -> None:
    if dst_path.exists():
        dst_path.unlink()

    try:
        if image_mode == "hardlink":
            os.link(src_path, dst_path)
        elif image_mode == "symlink":
            os.symlink(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)


def write_split(samples: Sequence[dict], image_dir: Path, label_dir: Path, image_mode: str) -> None:
    for sample in samples:
        image_dst = image_dir / sample["image_name"]
        label_dst = label_dir / f"{Path(sample['image_name']).stem}.txt"

        place_image(sample["image_path"], image_dst, image_mode)
        label_dst.write_text("\n".join(sample["label_lines"]) + "\n", encoding="utf-8")


def write_dataset_yaml(output_dir: Path) -> Path:
    yaml_path = output_dir / "rdd2022.yaml"
    names_literal = ", ".join(f'"{name}"' for name in CLASS_NAMES)
    yaml_content = (
        f"path: {output_dir.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: [{names_literal}]\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    return yaml_path


def write_summary(
    output_dir: Path,
    train_samples: Sequence[dict],
    val_samples: Sequence[dict],
    class_counter: Counter,
) -> Path:
    country_counter = Counter(sample["country"] for sample in train_samples + list(val_samples))
    summary = {
        "classes": CLASS_NAMES,
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "instances_per_class": dict(class_counter),
        "images_per_country": dict(country_counter),
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary_path


def main() -> None:
    args = parse_args()
    rdd_root = normalize_path(args.rdd_root)
    output_dir = normalize_path(args.output_dir)

    if not rdd_root.exists():
        raise FileNotFoundError(f"RDD2022 root does not exist: {rdd_root}")

    if args.clear_output:
        output_dir.mkdir(parents=True, exist_ok=True)
        clear_directory(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    country_dirs = discover_country_dirs(rdd_root, args.countries)
    print("Using country folders:")
    for country_dir in country_dirs:
        print(f"  - {country_dir.name}")

    samples, class_counter = collect_samples(country_dirs)
    train_samples, val_samples = split_samples(samples, args.val_split, args.seed)
    dataset_dirs = ensure_dataset_dirs(output_dir)

    write_split(train_samples, dataset_dirs["train_images"], dataset_dirs["train_labels"], args.image_mode)
    write_split(val_samples, dataset_dirs["val_images"], dataset_dirs["val_labels"], args.image_mode)

    yaml_path = write_dataset_yaml(output_dir)
    summary_path = write_summary(output_dir, train_samples, val_samples, class_counter)

    print(f"Prepared dataset written to: {output_dir}")
    print(f"Dataset YAML: {yaml_path}")
    print(f"Dataset summary: {summary_path}")
    print(f"Train images: {len(train_samples)}")
    print(f"Validation images: {len(val_samples)}")
    print("Instances per class:")
    for class_name in CLASS_NAMES:
        print(f"  - {class_name}: {class_counter.get(class_name, 0)}")


if __name__ == "__main__":
    main()