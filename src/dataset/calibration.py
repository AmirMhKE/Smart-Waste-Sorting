"""Reserve calibration samples inside Validation, keeping manifest groups intact."""

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .realwaste import Sample, read_catalog

ROLES = ("selection", "calibration")


def validation_groups(samples: list[Sample], groups_file: Path) -> list[list[str]]:
    by_path = {sample.relative_path: sample for sample in samples}
    seen = set()
    groups = defaultdict(list)
    with groups_file.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            path = row["relative_path"]
            if path in seen or path not in by_path or row["split"] != by_path[path].split:
                raise ValueError(f"Invalid group membership for {path}")
            seen.add(path)
            groups[row["group_id"]].append(path)
    valid_groups = []
    for paths in groups.values():
        splits = {by_path[path].split for path in paths}
        if len(paths) < 2 or len(splits) != 1:
            raise ValueError("A manifest group must contain multiple images in the same split")
        if splits == {"validation"}:
            valid_groups.append(sorted(paths))
    return sorted(valid_groups)


def validate_roles(validation: list[Sample], groups: list[list[str]], roles: dict[str, str]):
    if roles.keys() != {sample.relative_path for sample in validation}:
        raise ValueError("Validation roles must cover exactly the Validation split")
    if set(roles.values()) != set(ROLES):
        raise ValueError("Expected both selection and calibration roles")
    if any(len({roles[path] for path in group}) != 1 for group in groups):
        raise ValueError("A similar-image group crosses Validation roles")
    label_roles = defaultdict(set)
    for sample in validation:
        label_roles[sample.class_id].add(roles[sample.relative_path])
    if any(role_names != set(ROLES) for role_names in label_roles.values()):
        raise ValueError("Each Validation class must be present in both roles")


def read_roles(path: Path, validation: list[Sample], groups: list[list[str]]):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    roles = {row["relative_path"]: row["role"] for row in rows}
    if len(roles) != len(rows):
        raise ValueError("Duplicate validation role paths")
    validate_roles(validation, groups, roles)
    return roles


def assign_roles(
    validation: list[Sample], groups: list[list[str]], percent: int = 30, seed: int = 42,
) -> dict[str, str]:
    if not 0 < percent < 100:
        raise ValueError("Calibration percent must be between zero and 100")
    if not validation:
        raise ValueError("Validation contains no images")
    labels = {sample.relative_path: sample.class_id for sample in validation}
    counts = Counter(labels.values())
    classes = sorted(counts)
    grouped = {path for group in groups for path in group}
    pools = {label: sorted(path for path in labels if labels[path] == label and path not in grouped)
             for label in classes}
    # One binary variable per group, then one integer singleton count per class.
    units = [Counter(labels[path] for path in group) for group in groups]
    units.extend(Counter({label: 1}) for label in classes)
    caps = [1] * len(groups) + [len(pools[label]) for label in classes]
    number_of_units = len(units)
    composition = np.array([[unit[label] for unit in units] for label in classes])
    number_of_classes = len(classes)
    eye = np.eye(number_of_classes)
    target = (len(validation) * percent + 50) // 100
    bounds = Bounds(0, [*caps, *([np.inf] * (2 * number_of_classes))])
    total = np.r_[composition.sum(axis=0), np.zeros(2 * number_of_classes)]
    quota = np.c_[composition * 100, -eye, eye]
    class_presence = np.c_[composition, np.zeros((number_of_classes, 2 * number_of_classes))]
    quotas = [percent * counts[label] for label in classes]
    rng = random.Random(seed)
    # Keep the seeded tie-break below one unit of absolute quota error.
    tie_break = [rng.random() / (2 * len(validation)) for _ in units]
    result = milp(
        [*tie_break, *([1] * (2 * number_of_classes))],
        integrality=[1] * number_of_units + [0] * (2 * number_of_classes),
        bounds=bounds,
        constraints=(
            LinearConstraint(total, target, target),
            LinearConstraint(quota, quotas, quotas),
            LinearConstraint(class_presence, 1, [counts[label] - 1 for label in classes]),
        ),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise ValueError(f"Unable to stratify calibration with intact groups: {result.message}")
    quantities = np.rint(result.x[:number_of_units]).astype(int)
    roles = dict.fromkeys(labels, "selection")
    for group, selected in zip(groups, quantities[:len(groups)], strict=True):
        if selected:
            roles.update(dict.fromkeys(group, "calibration"))
    for label, count in zip(classes, quantities[len(groups):], strict=True):
        pool = pools[label]
        rng.shuffle(pool)
        roles.update(dict.fromkeys(pool[:count], "calibration"))
    validate_roles(validation, groups, roles)
    if Counter(roles.values())["calibration"] != target:
        raise ValueError("Calibration size does not match the requested quota")
    return roles


def write_roles(output: Path, roles: dict[str, str]):
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("relative_path", "role"))
        writer.writerows(sorted(roles.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, default=Path("manifests"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--percent", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    directory = args.manifests
    samples, _ = read_catalog(
        directory / "realwaste_v1.csv", directory / "realwaste_v1_classes.json",
        directory / "realwaste_v1_metadata.json",
    )
    validation = [sample for sample in samples if sample.split == "validation"]
    groups = validation_groups(samples, directory / "realwaste_v1_groups.csv")
    roles = assign_roles(validation, groups, args.percent, args.seed)
    output = args.output or directory / "realwaste_v1_validation_roles.csv"
    write_roles(output, roles)
    print(f"{dict(Counter(roles.values()))} -> {output}")


if __name__ == "__main__":
    main()
