"""Build reproducible loaders from the fixed RealWaste manifests."""

import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .calibration import read_roles, validation_groups
from .realwaste import RealWasteDataset, read_catalog
from .transforms import RGBImage, as_rgb, build_transforms


def load_config(path: Path):
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def class_statistics(samples, class_to_id):
    counts = Counter(sample.class_id for sample in samples if sample.split == "train")
    total = sum(counts.values())
    ordered = sorted(class_to_id.items(), key=lambda item: item[1])
    if set(counts) != set(class_to_id.values()):
        raise ValueError("Each RealWaste class must have training samples")
    return {
        label: {"class_id": index, "count": counts[index],
                "candidate_weight": total / (len(ordered) * counts[index])}
        for label, index in ordered
    }


class PrepareImage:
    """Apply the optional Hybrid enhancement before the shared input transform."""

    def __init__(self, transform, enhancement=None):
        self.transform = transform
        self.enhancement = enhancement

    def __call__(self, image: RGBImage) -> torch.Tensor:
        rgb = as_rgb(image)
        if self.enhancement is not None:
            rgb = self.enhancement(rgb)
        return self.transform(rgb)


def build_loaders(config_path: Path, *, dataset_root: Path | None = None, enhancement=None,
                  batch_size: int | None = None, num_workers: int | None = None):
    """Build Train, model-selection, calibration, and Test loaders.

    Config paths are relative to the repository (the parent of configs/).
    A Hybrid enhancement accepts an RGB PIL image and returns PIL or an RGB uint8 array.
    With multiple workers it must be a picklable callable.
    """
    config = load_config(config_path)
    repo = config_path.resolve().parent.parent
    paths = {name: repo / value for name, value in config["paths"].items()}
    if dataset_root is None:
        dataset_root = paths["dataset"]
    samples, class_to_id = read_catalog(paths["manifest"], paths["classes"], paths["metadata"])
    validation = [sample for sample in samples if sample.split == "validation"]
    groups = validation_groups(samples, paths["groups"])
    roles = read_roles(paths["roles"], validation, groups)
    expected_calibration = (len(validation) * config["calibration_percent"] + 50) // 100
    if Counter(roles.values())["calibration"] != expected_calibration:
        raise ValueError("Frozen calibration size differs from the configuration")
    subset_samples = {
        "train": [sample for sample in samples if sample.split == "train"],
        "selection": [
            sample for sample in validation if roles[sample.relative_path] == "selection"
        ],
        "calibration": [
            sample for sample in validation if roles[sample.relative_path] == "calibration"
        ],
        "test": [sample for sample in samples if sample.split == "test"],
    }
    training = config["loader"]
    batch_size = training["batch_size"] if batch_size is None else batch_size
    num_workers = training["num_workers"] if num_workers is None else num_workers
    if batch_size <= 0 or num_workers < 0:
        raise ValueError("Batch size must be positive and number of workers nonnegative")
    transforms = build_transforms(config["train_horizontal_flip"])
    loaders = {}
    for index, (role, subset) in enumerate(subset_samples.items()):
        transform = PrepareImage(transforms[subset[0].split], enhancement)
        loaders[role] = DataLoader(
            RealWasteDataset(dataset_root, subset, transform),
            batch_size=batch_size,
            shuffle=role == "train",
            num_workers=num_workers,
            pin_memory=training["pin_memory_if_cuda"] and torch.cuda.is_available(),
            drop_last=False,
            generator=torch.Generator().manual_seed(config["seed"] + index),
            worker_init_fn=seed_worker,
        )
    return loaders, class_statistics(samples, class_to_id)
