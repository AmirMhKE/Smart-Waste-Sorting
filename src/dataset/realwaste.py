"""Read RealWaste samples in the order and splits recorded by the shared manifest."""

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TypedDict

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Sample:
    relative_path: str
    class_id: int
    split: str


class DatasetItem(TypedDict):
    image: torch.Tensor
    target: torch.Tensor
    sample_id: str


def read_catalog(manifest: Path, classes_file: Path, metadata_file: Path):
    class_to_id = json.loads(classes_file.read_text(encoding="utf-8"))
    if len(class_to_id) != 9 or set(class_to_id.values()) != set(range(9)):
        raise ValueError("The RealWaste class map must contain IDs 0 through 8 exactly once")
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    if metadata["class_to_id"] != class_to_id:
        raise ValueError("Class map differs from the split metadata")
    # Git on Windows can materialize a CRLF working copy of the canonical LF manifest.
    digest = hashlib.sha256(manifest.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != metadata["manifest_sha256"]:
        raise ValueError("The RealWaste manifest does not match its recorded SHA-256")

    samples = []
    seen = set()
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            relative = row["relative_path"]
            path = PurePosixPath(relative)
            label = row["class_name"]
            class_id = int(row["class_id"])
            split = row["split"]
            if (
                len(path.parts) != 2 or path.as_posix() != relative or path.parts[0] != label
                or path.is_absolute() or ".." in path.parts or "\\" in relative or ":" in relative
            ):
                raise ValueError(f"Invalid dataset path: {relative}")
            if relative in seen or class_to_id.get(label) != class_id or split not in SPLITS:
                raise ValueError(f"Duplicate path, invalid class or invalid split: {relative}")
            seen.add(relative)
            samples.append(Sample(relative, class_id, split))
    if Counter(sample.split for sample in samples) != metadata["split_totals"]:
        raise ValueError("Manifest split counts differ from the metadata")
    return samples, class_to_id


class RealWasteDataset(Dataset[DatasetItem]):
    def __init__(
        self,
        root: Path,
        samples: Sequence[Sample],
        transform: Callable[[Image.Image], torch.Tensor],
    ):
        self.root = root
        self.samples = tuple(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        path = self.root / sample.relative_path
        try:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
        except (OSError, ValueError) as error:
            raise OSError(f"Cannot read RealWaste image: {path}") from error
        return {
            "image": self.transform(image),
            "target": torch.tensor(sample.class_id, dtype=torch.long),
            "sample_id": sample.relative_path,
        }
