"""Audit extracted UCI RealWaste images without changing any input files.

Run from the repository root with: python scripts/analyze_realwaste.py
Requires Pillow and Matplotlib. Use --help for optional paths and sampling controls.
"""

import argparse
import csv
import hashlib
import io
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from PIL import Image, ImageOps
from PIL import __version__ as pillow_version

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "Cardboard", "Food Organics", "Glass", "Metal", "Miscellaneous Trash",
    "Paper", "Plastic", "Textile Trash", "Vegetation",
)


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    label: str
    file_hash: str | None = None
    pixel_hash: str | None = None
    format: str | None = None
    size: tuple[int, int] | None = None
    mode: str | None = None
    channels: int | None = None
    error: str | None = None


def inspect_image(path: Path, label: str) -> ImageRecord:
    file_hash = None
    try:
        contents = path.read_bytes()
        file_hash = hashlib.sha256(contents).hexdigest()
        with Image.open(io.BytesIO(contents)) as image:
            image.verify()
        with Image.open(io.BytesIO(contents)) as image:
            image.load()
            pixels = ImageOps.exif_transpose(image)
            if pixels.mode == "P":
                pixels = pixels.convert("RGBA")
            pixel_hash = hashlib.sha256()
            pixel_hash.update(repr((pixels.mode, pixels.size)).encode("ascii"))
            pixel_hash.update(pixels.tobytes())
            return ImageRecord(
                path, label, file_hash, pixel_hash.hexdigest(), image.format,
                image.size, image.mode, len(image.getbands()),
            )
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        return ImageRecord(path, label, file_hash=file_hash, error=str(error))


def duplicate_groups(records: list[ImageRecord], field: str) -> list[list[ImageRecord]]:
    grouped = defaultdict(list)
    for record in records:
        digest = getattr(record, field)
        if digest is not None:
            grouped[digest].append(record)
    return [group for group in grouped.values() if len(group) > 1]


def write_issues(path, dataset, unreadable, file_groups, pixel_groups):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("issue", "group", "class", "path", "cross_class", "detail"))
        for record in unreadable:
            relative_path = record.path.relative_to(dataset).as_posix()
            writer.writerow(("unreadable", "", record.label, relative_path, "", record.error))
        for issue, groups in (("identical_file", file_groups), ("identical_pixels", pixel_groups)):
            for index, group in enumerate(groups, 1):
                cross_class = len({record.label for record in group}) > 1
                for record in group:
                    writer.writerow((
                        issue, index, record.label, record.path.relative_to(dataset).as_posix(),
                        cross_class, "",
                    ))


def plot_distribution(path, counts, valid_counts):
    figure = Figure(figsize=(9, 5))
    axis = figure.subplots()
    readable = [valid_counts[label] for label in CLASSES]
    axis.barh(CLASSES, readable, color="#12756F", label="Readable")
    unreadable = [counts[label] - valid_counts[label] for label in CLASSES]
    if any(unreadable):
        axis.barh(
            CLASSES, unreadable, left=readable, color="#AB433E", label="Unreadable",
        )
        axis.legend()
    for index, label in enumerate(CLASSES):
        axis.annotate(str(counts[label]), (counts[label], index), xytext=(5, 0),
                      textcoords="offset points", va="center")
    axis.set(title="RealWaste class distribution", xlabel="Image files")
    axis.set_xlim(0, max(counts.values()) * 1.12)
    axis.invert_yaxis()
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=160, bbox_inches="tight")


def plot_samples(path, valid, samples_per_class, seed):
    generator = random.Random(seed)
    by_label = defaultdict(list)
    for record in valid:
        by_label[record.label].append(record)
    figure = Figure(figsize=(2.25 * samples_per_class + 1, 2 * len(CLASSES)))
    axes = figure.subplots(len(CLASSES), samples_per_class, squeeze=False)
    for label, row in zip(CLASSES, axes, strict=True):
        pool = by_label[label]
        samples = generator.sample(pool, min(samples_per_class, len(pool)))
        for axis in row:
            axis.axis("off")
        for axis, record in zip(row, samples):
            with Image.open(record.path) as source:
                # Downsize the rendered thumbnail only, preserving the original field of view.
                thumbnail = ImageOps.exif_transpose(source).convert("RGB")
                thumbnail.thumbnail((320, 320), Image.Resampling.LANCZOS)
                axis.imshow(thumbnail)
            axis.set_title(record.path.stem, fontsize=8)
    figure.suptitle(f"RealWaste samples by class | seed {seed}", fontsize=15)
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(path, dpi=140, bbox_inches="tight")


def write_report(path, records, valid, file_groups, pixel_groups, seed, samples):
    counts = Counter(record.label for record in records)
    valid_counts = Counter(record.label for record in valid)
    characteristics = Counter(
        (record.format, record.size, record.mode, record.channels) for record in valid
    )
    lines = [
        "# گزارش تحلیل RealWaste", "",
        "منبع داده [RealWaste در UCI](https://archive.ics.uci.edu/dataset/908/realwaste) "
        "از Single، Iranmanesh و Raad با مجوز CC BY 4.0.", "",
        f"- کلاس‌ها: {sum(counts[label] > 0 for label in CLASSES)}",
        f"- فایل‌های تصویری: {len(records):,}",
        f"- تصاویر قابل خواندن: {len(valid):,}",
        f"- تصاویر خوانده‌نشده یا خراب: {len(records) - len(valid):,}", "",
        "| کلاس | تعداد فایل | قابل خواندن | سهم از کل |", "|---|---:|---:|---:|",
    ]
    for label in CLASSES:
        lines.append(
            f"| {label} | {counts[label]} | {valid_counts[label]} | "
            f"{counts[label] / len(records):.2%} |"
        )
    smallest = min(CLASSES, key=counts.__getitem__)
    largest = max(CLASSES, key=counts.__getitem__)
    if counts[smallest]:
        ratio = counts[largest] / counts[smallest]
        lines += [
            "", f"نسبت بزرگ‌ترین کلاس ({largest}) به کوچک‌ترین ({smallest}) برابر {ratio:.2f} است. "
            "برای ارزیابی، کنار Accuracy از Macro-F1 و Recall هر کلاس استفاده شود "
            "تا خطای کلاس‌های کم‌نمونه دیده شود.",
        ]
    lines += [
        "", "## مشخصات تصاویر قابل خواندن", "",
        "| فرمت واقعی | عرض × ارتفاع | حالت رنگی | کانال | تعداد |", "|---|---|---|---:|---:|",
    ]
    for (image_format, (width, height), mode, channels), count in characteristics.most_common():
        lines.append(f"| {image_format} | {width} × {height} | {mode} | {channels} | {count} |")
    lines += ["", "## تکرار دقیق", ""]
    for title, groups in (
        ("بایت‌های یکسان", file_groups), ("پیکسل‌های یکسان", pixel_groups),
    ):
        cross_class = sum(len({record.label for record in group}) > 1 for group in groups)
        members = sum(map(len, groups))
        lines.append(
            f"- {title}، {len(groups)} گروه و {members} عضو، شامل {cross_class} گروه بین‌کلاسی."
        )
    lines += [
        "",
        "گروه‌های بایتی و پیکسلی می‌توانند هم‌پوشانی داشته باشند. مقایسهٔ دقیق پیکسل شباهت ناشی از "
        "تغییر زاویه، برش یا فشرده‌سازی مجدد را اندازه نمی‌گیرد.",
        "", "## خروجی‌ها و بازتولید", "",
        f"- تصاویر نمونه: حداکثر {samples} تصویر از هر کلاس با seed برابر {seed}.",
        "- [نمودار توزیع](../figures/realwaste_class_distribution.png)",
        "- [گالری نمونه‌ها](../figures/realwaste_class_samples.png)",
        "- [فهرست موارد مسئله‌دار](realwaste_image_issues.csv)",
        f"- Python {sys.version.split()[0]}، Pillow {pillow_version}، "
        f"Matplotlib {matplotlib.__version__}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "datasets/raw/realwaste/realwaste-main/RealWaste",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--samples-per-class", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    if args.samples_per_class < 1:
        parser.error("--samples-per-class must be at least one")
    if output.is_relative_to(dataset) or output.is_relative_to((ROOT / "datasets/raw").resolve()):
        parser.error("--output must be outside the raw dataset")
    missing = [label for label in CLASSES if not (dataset / label).is_dir()]
    if missing:
        parser.error(f"Missing expected class directories in {dataset}: {', '.join(missing)}")
    records = [
        inspect_image(path, label)
        for label in CLASSES
        for path in sorted((dataset / label).rglob("*"))
        if path.is_file()
        and not any(part.startswith(".") for part in path.relative_to(dataset).parts)
    ]
    if not records:
        parser.error(f"No image files found in {dataset}")
    valid = [record for record in records if record.error is None]
    unreadable = [record for record in records if record.error is not None]
    file_groups = duplicate_groups(records, "file_hash")
    pixel_groups = duplicate_groups(valid, "pixel_hash")
    figures = output / "figures"
    reports = output / "reports"
    for directory in (figures, reports):
        if directory.resolve().is_relative_to(dataset):
            parser.error(f"Output directory resolves inside the dataset: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    write_issues(
        reports / "realwaste_image_issues.csv", dataset, unreadable, file_groups, pixel_groups,
    )
    counts = Counter(record.label for record in records)
    valid_counts = Counter(record.label for record in valid)
    plot_distribution(figures / "realwaste_class_distribution.png", counts, valid_counts)
    plot_samples(figures / "realwaste_class_samples.png", valid, args.samples_per_class, args.seed)
    write_report(
        reports / "realwaste_dataset_analysis.md", records, valid, file_groups, pixel_groups,
        args.seed, args.samples_per_class,
    )
    print(f"Audited {len(records)} files, including {len(unreadable)} unreadable files.")
    print(f"Duplicate groups: {len(file_groups)} byte-identical, {len(pixel_groups)} pixel-identical.")
    print(f"Reports and figures: {output}")


if __name__ == "__main__":
    main()
