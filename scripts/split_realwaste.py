"""Screen UCI RealWaste for similar images and prepare its shared split."""

import argparse
import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "datasets/raw/realwaste/realwaste-main/RealWaste"
REVIEW = ROOT / "outputs/reports/realwaste_split_review"
MANIFESTS = ROOT / "manifests"
REPORTS = ROOT / "outputs/reports"
SEED = 42
SHARES = {"train": 70, "validation": 15, "test": 15}
CLASS_COUNTS = {
    "Cardboard": 461, "Food Organics": 411, "Glass": 420, "Metal": 790,
    "Miscellaneous Trash": 495, "Paper": 500, "Plastic": 921,
    "Textile Trash": 318, "Vegetation": 436,
}
THRESHOLDS = {"phash_only": 6, "dhash_only": 5, "both": 10}
PAIR_FIELDS = ("pair_id", "path_a", "path_b", "phash_distance", "dhash_distance")
REVIEW_FIELDS = (*PAIR_FIELDS, "decision", "note")
MANIFEST_FIELDS = ("relative_path", "class_name", "class_id", "split")


def image_paths(dataset):
    paths = []
    for label, count in CLASS_COUNTS.items():
        images = sorted((dataset / label).glob("*.jpg"))
        if len(images) != count:
            raise ValueError(f"{label}: expected {count} JPEG paths, found {len(images)}")
        paths.extend(path.relative_to(dataset).as_posix() for path in images)
    if len(list(dataset.rglob("*.jpg"))) != len(paths):
        raise ValueError("Unexpected JPEG paths outside the expected class directories")
    return paths


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def dataset_hashes(dataset, paths, with_perceptual_hashes=False):
    fingerprint = hashlib.sha256()
    perceptual_hashes = []
    for relative_path in paths:
        data = (dataset / relative_path).read_bytes()
        fingerprint.update(relative_path.encode("utf-8") + b"\0")
        fingerprint.update(hashlib.sha256(data).digest())
        if with_perceptual_hashes:
            with Image.open(io.BytesIO(data)) as original:
                gray = ImageOps.exif_transpose(original).convert("L")
                perceptual_hashes.append(image_hashes(gray))
    return fingerprint.hexdigest(), perceptual_hashes


def bits_to_int(bits):
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def image_hashes(gray):
    # pHash records low-frequency structure; dHash records adjacent intensity changes.
    phash_pixels = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    frequencies = dctn(phash_pixels, norm="ortho")[:8, :8].ravel()
    low_frequencies = frequencies > np.median(frequencies[1:])
    low_frequencies[0] = False  # Ignore the DC term (overall brightness).
    dhash_pixels = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    differences = dhash_pixels[:, 1:] > dhash_pixels[:, :-1]
    return bits_to_int(low_frequencies), bits_to_int(differences)


def find_candidates(paths, hashes):
    candidates = []
    for (a, (phash_a, dhash_a)), (b, (phash_b, dhash_b)) in combinations(zip(paths, hashes), 2):
        p_distance = (phash_a ^ phash_b).bit_count()
        d_distance = (dhash_a ^ dhash_b).bit_count()
        if (p_distance <= THRESHOLDS["phash_only"] or d_distance <= THRESHOLDS["dhash_only"]
                or max(p_distance, d_distance) <= THRESHOLDS["both"]):
            candidates.append((a, b, p_distance, d_distance))
    candidates.sort(key=lambda pair: (sum(pair[2:]), max(pair[2:]), pair[:2]))
    return [
        dict(zip(PAIR_FIELDS, (f"P{index:04}", *pair), strict=True))
        for index, pair in enumerate(candidates, 1)
    ]


def write_gallery(dataset, review, candidates):
    from matplotlib.figure import Figure

    pairs_per_page = 12
    for start in range(0, len(candidates), pairs_per_page):
        batch = candidates[start:start + pairs_per_page]
        figure = Figure(figsize=(13, 2.45 * ((len(batch) + 2) // 3)))
        axes = figure.subplots((len(batch) + 2) // 3, 6, squeeze=False).ravel()
        for axis in axes:
            axis.axis("off")
        for index, pair in enumerate(batch):
            for side, field in enumerate(("path_a", "path_b")):
                axis = axes[2 * index + side]
                with Image.open(dataset / pair[field]) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
                    image.thumbnail((360, 360), Image.Resampling.LANCZOS)
                    axis.imshow(image)
                distance = f'p={pair["phash_distance"]}, d={pair["dhash_distance"]}'
                title = f'{pair["pair_id"]} {"A" if side == 0 else "B"}'
                axis.set_title(f'{title} | {distance}\n{Path(pair[field]).stem}', fontsize=7)
        figure.tight_layout(pad=0.8)
        figure.savefig(review / f"pairs_{start // pairs_per_page + 1:03}.png", dpi=125)


def scan(dataset, review):
    paths = image_paths(dataset)
    fingerprint, hashes = dataset_hashes(dataset, paths, with_perceptual_hashes=True)
    candidates = find_candidates(paths, hashes)
    review.mkdir(parents=True, exist_ok=True)
    write_csv(review / "candidates.csv", PAIR_FIELDS, candidates)
    summary = {
        "dataset_sha256": fingerprint, "images": len(paths), "thresholds": THRESHOLDS,
        "candidates": len(candidates),
        "cross_class_candidates": sum(
            Path(pair["path_a"]).parent != Path(pair["path_b"]).parent for pair in candidates
        ),
    }
    write_json(review / "scan.json", summary)
    write_gallery(dataset, review, candidates)
    if not (review / "review_draft.csv").exists():
        write_csv(review / "review_draft.csv", REVIEW_FIELDS, (
            {**pair, "decision": "pending", "note": ""} for pair in candidates
        ))
    print(f"Found {len(candidates)} candidate pairs in {len(paths)} images. Review: {review}")


def reviewed_groups(paths, candidates, decisions):
    if len(decisions) != len(candidates):
        raise ValueError("A decision is required for every candidate pair")
    parents = {path: path for path in paths}

    def root(path):
        while parents[path] != path:
            path = parents[path]
        return path

    for candidate, decision in zip(candidates, decisions, strict=True):
        if any(candidate[key] != decision.get(key) for key in PAIR_FIELDS):
            raise ValueError(f'Mismatched review entry for {candidate["pair_id"]}')
        resolved = decision.get("decision") in {"probable_same", "keep_together", "different"}
        if not resolved or not decision.get("note", "").strip():
            raise ValueError(f'Confirmed decision and note required for {candidate["pair_id"]}')
        if decision["decision"] != "different":
            parents[root(candidate["path_b"])] = root(candidate["path_a"])

    grouped = defaultdict(list)
    for path in paths:
        grouped[root(path)].append(path)
    for decision in decisions:
        same_group = root(decision["path_a"]) == root(decision["path_b"])
        if decision["decision"] == "different" and same_group:
            raise ValueError(f'Review conflicts with a transitive group: {decision["pair_id"]}')
    return [members for members in grouped.values() if len(members) > 1]


def describe_groups(groups, decisions, assigned):
    group_ids = {
        path: f"G{index:04}" for index, group in enumerate(groups, 1) for path in group
    }
    evidence = Counter(
        (group_ids[item["path_a"]], item["decision"])
        for item in decisions if item["decision"] != "different"
    )
    details = []
    for group in groups:
        group_id = group_ids[group[0]]
        likely = evidence[group_id, "probable_same"]
        cautious = evidence[group_id, "keep_together"]
        details.append({
            "group_id": group_id,
            "group_type": "precautionary" if cautious else "probable_same_object",
            "split": assigned[group[0]],
            "probable_same_pairs": likely,
            "precautionary_pairs": cautious,
            "members": group,
        })
    return details


def split_targets(total):
    targets = {split: total * share // 100 for split, share in SHARES.items()}
    priority = sorted(SHARES, key=lambda split: -(total * SHARES[split] % 100))
    for split in priority[:total - sum(targets.values())]:
        targets[split] += 1
    return targets


def label_of(path):
    return path.split("/", 1)[0]


def allocate(paths, groups):
    """Keep groups intact and minimize total deviation from per-class quotas."""
    rng = random.Random(SEED)
    grouped = {path for group in groups for path in group}
    singletons = defaultdict(list)
    for path in paths:
        if path not in grouped:
            singletons[label_of(path)].append(path)
    units = [(Counter(map(label_of, group)), 1) for group in groups]
    units += [(Counter({label: 1}), len(singletons[label])) for label in CLASS_COUNTS]
    class_counts = Counter(map(label_of, paths))
    targets = split_targets(len(paths))
    splits = list(SHARES)
    class_split_pairs = [(label, split) for label in CLASS_COUNTS for split in splits]
    assignments_count = len(units) * len(splits)
    deviation_start = len(units) + len(splits)
    variables = assignments_count + 2 * len(class_split_pairs)
    matrix = np.zeros((deviation_start + len(class_split_pairs), variables))
    rhs = [size for _, size in units] + list(targets.values())
    rhs.extend(class_counts[label] * SHARES[split] for label, split in class_split_pairs)
    class_rows = {pair: deviation_start + index for index, pair in enumerate(class_split_pairs)}
    for index, (counts, _) in enumerate(units):
        for split_index, split in enumerate(splits):
            column = index * len(splits) + split_index
            matrix[index, column] = 1
            matrix[len(units) + split_index, column] = sum(counts.values())
            for label, count in counts.items():
                matrix[class_rows[label, split], column] = 100 * count
    for index in range(len(class_split_pairs)):
        matrix[deviation_start + index, assignments_count + 2 * index] = -1
        matrix[deviation_start + index, assignments_count + 2 * index + 1] = 1

    # The seeded tie-break has total weight < 1, so it cannot change the optimal quota error.
    objective = [rng.random() / (2 * len(paths)) for _ in range(assignments_count)]
    objective.extend([1] * (variables - assignments_count))
    result = milp(
        objective,
        integrality=[1] * assignments_count + [0] * (variables - assignments_count),
        bounds=Bounds(0, np.inf),
        constraints=LinearConstraint(matrix, rhs, rhs),
        options={"mip_rel_gap": 0.0},
    )
    if not result.success:
        raise ValueError(f"Cannot satisfy the split totals with these groups: {result.message}")
    quantities = np.rint(result.x[:assignments_count]).astype(int).reshape(-1, len(splits))
    assigned = {}
    for group, row in zip(groups, quantities[:len(groups)], strict=True):
        split = splits[row.tolist().index(1)]
        assigned.update(dict.fromkeys(group, split))
    pools = (singletons[label] for label in CLASS_COUNTS)
    for pool, row in zip(pools, quantities[len(groups):], strict=True):
        rng.shuffle(pool)
        offset = 0
        for split, count in zip(splits, row, strict=True):
            assigned.update(dict.fromkeys(pool[offset:offset + count], split))
            offset += count
    return assigned


def validate(paths, groups, assigned):
    if set(paths) != assigned.keys() or len(paths) != len(assigned):
        raise ValueError("Each image must appear exactly once")
    if Counter(assigned.values()) != split_targets(len(paths)):
        raise ValueError("Split totals differ from the requested totals")
    if any(len({assigned[path] for path in group}) != 1 for group in groups):
        raise ValueError("A reviewed group crosses split boundaries")
    counts = Counter((label_of(path), split) for path, split in assigned.items())
    if any(not counts[label, split] for label in CLASS_COUNTS for split in SHARES):
        raise ValueError("Every class must be represented in all three splits")
    return counts


def finalize(dataset, review, decisions_file, manifests, reports):
    paths = image_paths(dataset)
    scan_record = json.loads((review / "scan.json").read_text(encoding="utf-8"))
    candidates = read_csv(review / "candidates.csv")
    if scan_record["thresholds"] != THRESHOLDS or scan_record["candidates"] != len(candidates):
        raise ValueError("Review scan configuration or candidate count changed; rerun scan")
    decisions = read_csv(decisions_file) if decisions_file else []
    groups = reviewed_groups(paths, candidates, decisions)
    fingerprint, _ = dataset_hashes(dataset, paths)
    if fingerprint != scan_record["dataset_sha256"]:
        raise ValueError("Dataset contents changed since the review scan")

    assigned = allocate(paths, groups)
    counts = validate(paths, groups, assigned)
    if assigned != allocate(paths, groups):
        raise ValueError("Repeated allocation did not reproduce the same assignments")
    class_ids = {label: index for index, label in enumerate(CLASS_COUNTS)}
    details = describe_groups(groups, decisions, assigned)
    group_counts = Counter(group["group_type"] for group in details)
    member_counts = Counter()
    for group in details:
        member_counts[group["group_type"]] += len(group["members"])
    decision_counts = Counter(item["decision"] for item in decisions)
    manifests.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    manifest_path = manifests / "realwaste_v1.csv"
    write_csv(manifest_path, MANIFEST_FIELDS, (
        {"relative_path": path, "class_name": label_of(path),
         "class_id": class_ids[label_of(path)], "split": assigned[path]} for path in paths
    ))
    group_fields = (
        "group_id", "relative_path", "group_type", "split", "probable_same_pairs",
        "precautionary_pairs",
    )
    write_csv(manifests / "realwaste_v1_groups.csv", group_fields, (
        {**{field: group[field] for field in group_fields if field != "relative_path"},
         "relative_path": path}
        for group in details for path in group["members"]
    ))
    write_json(manifests / "realwaste_v1_classes.json", class_ids)
    write_csv(manifests / "realwaste_v1_review.csv", REVIEW_FIELDS, decisions)
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    write_json(manifests / "realwaste_v1_metadata.json", {
        "seed": SEED, "ratios_percent": SHARES, "class_to_id": class_ids,
        "split_totals": split_targets(len(paths)), "dataset_sha256": fingerprint,
        "manifest_sha256": digest, "thresholds": THRESHOLDS,
        "reviewed_pairs": len(decisions), "split_groups": len(groups),
        "pair_decisions": dict(sorted(decision_counts.items())),
        "group_types": dict(sorted(group_counts.items())),
        "group_members_by_type": dict(sorted(member_counts.items())),
        "path_root": "RealWaste directory containing the nine class directories",
    })
    write_json(reports / "realwaste_split_verification.json", {
        "image_count": len(paths), "manifest_sha256": digest,
        "same_assignments_on_repeat": True, "unique_image_paths": True,
        "all_classes_in_every_split": True, "group_overlap_across_splits": False,
        "expected_totals": split_targets(len(paths)),
        "actual_totals": {
            split: sum(counts[label, split] for label in CLASS_COUNTS) for split in SHARES
        },
    })
    rows = [
        "# گزارش تقسیم RealWaste", "",
        "| کلاس | شناسه | Train | Validation | Test | کل | بیشترین انحراف از سهم هدف |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, class_id in class_ids.items():
        total = CLASS_COUNTS[label]
        values = " | ".join(
            f"{counts[label, split]} ({counts[label, split] / total:.1%})" for split in SHARES
        )
        deviation = max(
            abs(counts[label, split] / total * 100 - share) for split, share in SHARES.items()
        )
        rows.append(f"| {label} | {class_id} | {values} | {total} | {deviation:.2f} واحد درصد |")
    totals = " | ".join(map(str, split_targets(len(paths)).values()))
    rows += [
        f"| کل |  | {totals} | {len(paths)} |  |", "",
        "## بازبینی شباهت و گروه‌بندی", "",
        f"- از {len(decisions)} جفت، {decision_counts['probable_same']} جفت احتمالاً از یک جسم، "
        f"{decision_counts['keep_together']} جفت مبهم و "
        f"{decision_counts['different']} جفت متفاوت ارزیابی شدند.",
        f"- گروه‌های احتمالاً مربوط به یک جسم، {group_counts['probable_same_object']} گروه "
        f"شامل {member_counts['probable_same_object']} تصویر.",
        f"- گروه‌های احتیاطی، {group_counts['precautionary']} گروه "
        f"شامل {member_counts['precautionary']} تصویر. وجود یک پیوند مبهم برای احتیاطی "
        "شمردن کل گروه کافی است.",
        "- موارد احتیاطی شواهد قطعی تکراری‌بودن نیستند. "
        "غربال‌گری ادراکی ممکن است بعضی نماها یا برش‌های بسیار متفاوت از یک جسم را پیدا نکند.",
        "", "## اعتبارسنجی", "",
        f"- seed برابر {SEED}. هر تصویر یک ردیف دارد و هر گروه در یک مجموعه قرار دارد.",
        "- تخصیص در دو اجرای مستقل الگوریتم یکسان بود.",
        f"- SHA-256 فایل Manifest برابر `{digest}`.", "",
        "همهٔ برش‌های یک تصویر اصلی باید split همان ردیف را به ارث ببرند. "
        "برای کالیبراسیون، زیرمجموعه‌ای از Validation در مرحلهٔ بعد تعیین می‌شود.",
    ]
    (reports / "realwaste_split_report.md").write_text(
        "\n".join(rows) + "\n", encoding="utf-8", newline="\n",
    )
    print(f"Validated {len(paths)} assignments. Manifest: {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("scan", "finalize"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--review", type=Path, default=REVIEW)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--manifests", type=Path, default=MANIFESTS)
    parser.add_argument("--reports", type=Path, default=REPORTS)
    args = parser.parse_args()
    for output in (args.review, args.manifests, args.reports):
        if any(output.resolve().is_relative_to(root) for root in (
            (ROOT / "datasets").resolve(), args.dataset.resolve(),
        )):
            parser.error("Choose output directories outside the dataset")
    if args.command == "scan":
        scan(args.dataset, args.review)
    else:
        try:
            finalize(args.dataset, args.review, args.decisions, args.manifests, args.reports)
        except (OSError, ValueError) as error:
            parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
